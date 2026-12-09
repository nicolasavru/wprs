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

//! Unit tests and shared Wayland wire harness for [`crate::server::smithay_handlers`].

mod activation;
mod alpha_modifier;
mod async_encode;
mod background_effect;
mod buffer_encode;
mod fixes;
mod idle_inhibit;
mod idle_notify;
mod keyboard_shortcuts_inhibit;
mod pointer_constraints;
mod pointer_warp;
mod presentation;
mod surface;
mod system_bell;
mod tablet;
mod text_input;
mod toplevel_tag;
mod touch;
mod xdg_dialog;
mod xdg_foreign;
mod xdg_shell;
mod xdg_toplevel_drag;

use std::collections::HashMap;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use wayland_client::Connection;
use wayland_client::Dispatch;
use wayland_client::EventQueue;
use wayland_client::Proxy;
use wayland_client::QueueHandle;
use wayland_client::WEnum;
use wayland_client::backend::protocol::ProtocolError;
use wayland_client::event_created_child;
use wayland_client::protocol::wl_buffer;
use wayland_client::protocol::wl_buffer::WlBuffer;
use wayland_client::protocol::wl_callback;
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_data_device;
use wayland_client::protocol::wl_data_device::WlDataDevice;
use wayland_client::protocol::wl_data_device_manager::WlDataDeviceManager;
use wayland_client::protocol::wl_data_offer::WlDataOffer;
use wayland_client::protocol::wl_data_source;
use wayland_client::protocol::wl_data_source::WlDataSource;
use wayland_client::protocol::wl_fixes::WlFixes;
use wayland_client::protocol::wl_keyboard;
use wayland_client::protocol::wl_output;
use wayland_client::protocol::wl_pointer;
use wayland_client::protocol::wl_region::WlRegion;
use wayland_client::protocol::wl_registry;
use wayland_client::protocol::wl_seat as client_seat;
use wayland_client::protocol::wl_shm;
use wayland_client::protocol::wl_shm_pool::WlShmPool;
use wayland_client::protocol::wl_subcompositor::WlSubcompositor;
use wayland_client::protocol::wl_subsurface::WlSubsurface;
use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
use wayland_client::protocol::wl_touch;
use wayland_protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1;
use wayland_protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1;
use wayland_protocols::ext::background_effect::v1::client::ext_background_effect_surface_v1::ExtBackgroundEffectSurfaceV1;
use wayland_protocols::ext::idle_notify::v1::client::ext_idle_notification_v1;
use wayland_protocols::ext::idle_notify::v1::client::ext_idle_notification_v1::ExtIdleNotificationV1;
use wayland_protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::ExtIdleNotifierV1;
use wayland_protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_surface_v1::WpAlphaModifierSurfaceV1;
use wayland_protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_v1::WpAlphaModifierV1;
use wayland_protocols::wp::idle_inhibit::zv1::client::zwp_idle_inhibit_manager_v1::ZwpIdleInhibitManagerV1;
use wayland_protocols::wp::idle_inhibit::zv1::client::zwp_idle_inhibitor_v1::ZwpIdleInhibitorV1;
use wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1;
use wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1;
use wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1;
use wayland_protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1;
use wayland_protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1::ZwpConfinedPointerV1;
use wayland_protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1;
use wayland_protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1::ZwpLockedPointerV1;
use wayland_protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1;
use wayland_protocols::wp::pointer_warp::v1::client::wp_pointer_warp_v1::WpPointerWarpV1;
use wayland_protocols::wp::presentation_time::client::wp_presentation;
use wayland_protocols::wp::presentation_time::client::wp_presentation::WpPresentation;
use wayland_protocols::wp::presentation_time::client::wp_presentation_feedback;
use wayland_protocols::wp::presentation_time::client::wp_presentation_feedback::WpPresentationFeedback;
use wayland_protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::ZwpTabletPadV2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2::ZwpTabletSeatV2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2::ZwpTabletToolV2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_v2;
use wayland_protocols::wp::tablet::zv2::client::zwp_tablet_v2::ZwpTabletV2;
use wayland_protocols::wp::text_input::zv3::client::zwp_text_input_manager_v3::ZwpTextInputManagerV3;
use wayland_protocols::wp::text_input::zv3::client::zwp_text_input_v3;
use wayland_protocols::wp::text_input::zv3::client::zwp_text_input_v3::ZwpTextInputV3;
use wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport;
use wayland_protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
use wayland_protocols::xdg::activation::v1::client::xdg_activation_token_v1;
use wayland_protocols::xdg::activation::v1::client::xdg_activation_token_v1::XdgActivationTokenV1;
use wayland_protocols::xdg::activation::v1::client::xdg_activation_v1::XdgActivationV1;
use wayland_protocols::xdg::decoration::zv1::client::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1;
use wayland_protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;
use wayland_protocols::xdg::dialog::v1::client::xdg_dialog_v1::XdgDialogV1;
use wayland_protocols::xdg::dialog::v1::client::xdg_wm_dialog_v1::XdgWmDialogV1;
use wayland_protocols::xdg::foreign::zv2::client::zxdg_exported_v2;
use wayland_protocols::xdg::foreign::zv2::client::zxdg_exported_v2::ZxdgExportedV2;
use wayland_protocols::xdg::foreign::zv2::client::zxdg_exporter_v2::ZxdgExporterV2;
use wayland_protocols::xdg::foreign::zv2::client::zxdg_imported_v2;
use wayland_protocols::xdg::foreign::zv2::client::zxdg_imported_v2::ZxdgImportedV2;
use wayland_protocols::xdg::foreign::zv2::client::zxdg_importer_v2::ZxdgImporterV2;
use wayland_protocols::xdg::shell::client::xdg_popup;
use wayland_protocols::xdg::shell::client::xdg_positioner;
use wayland_protocols::xdg::shell::client::xdg_surface;
use wayland_protocols::xdg::shell::client::xdg_toplevel;
use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
use wayland_protocols::xdg::system_bell::v1::client::xdg_system_bell_v1::XdgSystemBellV1;
use wayland_protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1;
use wayland_protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_v1::XdgToplevelDragV1;
use wayland_protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1;
use wayland_protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1;
use wayland_protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_v1::XdgToplevelIconV1;
use wayland_protocols::xdg::toplevel_tag::v1::client::xdg_toplevel_tag_manager_v1::XdgToplevelTagManagerV1;
use wayland_protocols::xdg::xdg_output::zv1::client::zxdg_output_manager_v1::ZxdgOutputManagerV1;
use wayland_protocols::xdg::xdg_output::zv1::client::zxdg_output_v1;
use wayland_protocols::xwayland::keyboard_grab::zv1::client::zwp_xwayland_keyboard_grab_manager_v1::ZwpXwaylandKeyboardGrabManagerV1;
use wayland_protocols::xwayland::keyboard_grab::zv1::client::zwp_xwayland_keyboard_grab_v1::ZwpXwaylandKeyboardGrabV1;

use wprs_proto::serialization::Event;
use wprs_proto::serialization::PriorityReceiver;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::SendType;
use wprs_proto::serialization::Serializer;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::xdg_shell::ToplevelConfigure;
use wprs_proto::serialization::xdg_shell::ToplevelEvent;
use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

#[derive(Debug, Eq, PartialEq)]
pub(super) enum ClientConfigureEvent {
    Decoration(zxdg_toplevel_decoration_v1::Mode),
    Toplevel {
        width: i32,
        height: i32,
        maximized: bool,
        activated: bool,
    },
    Popup {
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    },
    PopupRepositioned(u32),
    PopupDone,
    SurfaceConfigure,
}

#[derive(Debug, Default, Eq, PartialEq)]
pub(super) struct WireOutputSnapshot {
    pub(super) wl_geometry: Option<(i32, i32)>,
    pub(super) wl_mode: Option<(i32, i32, i32, bool)>,
    pub(super) wl_scale: Option<i32>,
    pub(super) wl_name: Option<String>,
    pub(super) xdg_logical_position: Option<(i32, i32)>,
    pub(super) xdg_logical_size: Option<(i32, i32)>,
    pub(super) xdg_name: Option<String>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum WireIdleNotifyEvent {
    Idled,
    Resumed,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum WireKeyboardShortcutsInhibitEvent {
    Active,
    Inactive,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum WirePointerConstraintEvent {
    Locked,
    Unlocked,
    Confined,
    Unconfined,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(super) enum WireTextInputEvent {
    Enter(u32),
    Leave(u32),
    Preedit {
        text: Option<String>,
        cursor_begin: i32,
        cursor_end: i32,
    },
    CommitString(Option<String>),
    DeleteSurrounding {
        before: u32,
        after: u32,
    },
    Done(u32),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum WirePointerFocusEvent {
    Enter(u32),
    Leave(u32),
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum WireTouchEvent {
    Down {
        serial: u32,
        time: u32,
        surface_id: wayland_client::backend::ObjectId,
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

#[derive(Debug, Clone, Eq, PartialEq)]
pub(super) enum WirePresentationOutcome {
    Presented {
        tv_sec: u64,
        tv_nsec: u32,
        refresh: u32,
        seq: u64,
        flags: u32,
    },
    Discarded,
}

#[derive(Debug, Default, Clone, Eq, PartialEq)]
pub(super) struct WirePresentationFeedback {
    pub(super) sync_outputs: Vec<wayland_client::backend::ObjectId>,
    pub(super) outcome: Option<WirePresentationOutcome>,
}

impl WirePresentationFeedback {
    pub(super) fn timestamp_ns(&self) -> Option<u64> {
        match self.outcome {
            Some(WirePresentationOutcome::Presented {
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

#[derive(Debug, Clone, Eq, PartialEq)]
pub(super) enum WireRegistryEvent {
    Global {
        name: u32,
        interface: String,
        version: u32,
    },
    GlobalRemove {
        name: u32,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum WireTabletEvent {
    TabletAdded(u32),
    TabletName(String),
    TabletId(u32, u32),
    TabletPath(String),
    TabletBustype(u32),
    TabletDone,
    TabletRemoved(u32),
    ToolAdded(u32),
    ToolType(u32),
    ToolHardwareSerial(u32, u32),
    ToolHardwareIdWacom(u32, u32),
    ToolCapability(u32),
    ToolDone,
    ToolRemoved(u32),
    ToolProximityIn {
        serial: u32,
        tablet_proto_id: u32,
        surface_proto_id: u32,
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
        pressed: bool,
    },
    ToolFrame(u32),
    PadAdded(u32),
    PadPath(String),
    PadButtons(u32),
    PadDone,
    PadRemoved(u32),
    PadEnter {
        serial: u32,
        tablet_proto_id: u32,
        surface_proto_id: u32,
    },
    PadLeave {
        serial: u32,
        surface_proto_id: u32,
    },
    PadButton {
        time: u32,
        button: u32,
        pressed: bool,
    },
    PadGroupAdded(u32),
    PadGroupButtons(Vec<u32>),
    PadGroupModes(u32),
    PadGroupDone,
    PadGroupModeSwitch {
        time: u32,
        serial: u32,
        mode: u32,
    },
    PadRingAdded(u32),
    PadRingSource(u32),
    PadRingAngle(f64),
    PadRingStop,
    PadRingFrame(u32),
    PadStripAdded(u32),
    PadStripSource(u32),
    PadStripPosition(u32),
    PadStripStop,
    PadStripFrame(u32),
    PadDialAdded(u32),
    PadDialDelta(i32),
    PadDialFrame(u32),
}

#[derive(Default)]
pub(super) struct WireClientData {
    pub(super) registry: Option<wl_registry::WlRegistry>,
    pub(super) compositor: Option<WlCompositor>,
    pub(super) subcompositor: Option<WlSubcompositor>,
    pub(super) shm: Option<wl_shm::WlShm>,
    pub(super) seat_global: Option<(u32, u32)>,
    pub(super) seat_max_version: u32,
    pub(super) seat: Option<client_seat::WlSeat>,
    pub(super) seat_capabilities: Vec<client_seat::Capability>,
    pub(super) pointer: Option<wl_pointer::WlPointer>,
    pub(super) keyboard: Option<wl_keyboard::WlKeyboard>,
    pub(super) touch: Option<wl_touch::WlTouch>,
    pub(super) touch_events: Vec<WireTouchEvent>,
    pub(super) last_pointer_enter_serial: Option<u32>,
    pub(super) last_button_serial: Option<u32>,
    pub(super) pointer_focus_events: Vec<WirePointerFocusEvent>,
    pub(super) pointer_motions: Vec<(f64, f64)>,
    pub(super) key_events: Vec<(u32, bool)>,
    pub(super) xdg_wm_base: Option<XdgWmBase>,
    pub(super) xdg_decoration_manager: Option<ZxdgDecorationManagerV1>,
    pub(super) xdg_output_manager: Option<ZxdgOutputManagerV1>,
    pub(super) toplevel_icon_global: Option<(u32, u32)>,
    pub(super) toplevel_icon_manager: Option<XdgToplevelIconManagerV1>,
    pub(super) toplevel_icon_sizes: Vec<i32>,
    pub(super) toplevel_icon_done: bool,
    pub(super) toplevel_tag_global: Option<(u32, u32)>,
    pub(super) toplevel_tag_manager: Option<XdgToplevelTagManagerV1>,
    pub(super) xdg_dialog_global: Option<(u32, u32)>,
    pub(super) xdg_wm_dialog: Option<XdgWmDialogV1>,
    pub(super) data_device_manager: Option<WlDataDeviceManager>,
    pub(super) data_device: Option<WlDataDevice>,
    pub(super) data_source_drop_performed: usize,
    pub(super) data_source_cancelled: usize,
    pub(super) data_source_finished: usize,
    pub(super) xdg_toplevel_drag_global: Option<(u32, u32)>,
    pub(super) xdg_toplevel_drag_manager: Option<XdgToplevelDragManagerV1>,
    pub(super) xdg_exporter_global: Option<(u32, u32)>,
    pub(super) xdg_exporter: Option<ZxdgExporterV2>,
    pub(super) xdg_importer_global: Option<(u32, u32)>,
    pub(super) xdg_importer: Option<ZxdgImporterV2>,
    pub(super) exported_handles: Vec<(u32, String)>,
    pub(super) imported_destroyed: Vec<u32>,
    pub(super) xdg_activation: Option<XdgActivationV1>,
    pub(super) pointer_constraints_global: Option<(u32, u32)>,
    pub(super) pointer_constraints: Option<ZwpPointerConstraintsV1>,
    pub(super) pointer_warp_global: Option<(u32, u32)>,
    pub(super) pointer_warp: Option<WpPointerWarpV1>,
    pub(super) presentation_global: Option<(u32, u32)>,
    pub(super) presentation: Option<WpPresentation>,
    pub(super) presentation_clock_id: Option<u32>,
    pub(super) fixes_global: Option<(u32, u32)>,
    pub(super) fixes: Option<WlFixes>,
    pub(super) registry_events: Vec<WireRegistryEvent>,
    pub(super) text_input_global: Option<(u32, u32)>,
    pub(super) text_input_manager: Option<ZwpTextInputManagerV3>,
    pub(super) idle_inhibit_global: Option<(u32, u32)>,
    pub(super) idle_inhibit_manager: Option<ZwpIdleInhibitManagerV1>,
    pub(super) idle_notify_global: Option<(u32, u32)>,
    pub(super) idle_notifier: Option<ExtIdleNotifierV1>,
    pub(super) extra_seats: Vec<client_seat::WlSeat>,
    pub(super) keyboard_shortcuts_inhibit_global: Option<(u32, u32)>,
    pub(super) keyboard_shortcuts_inhibit_manager: Option<ZwpKeyboardShortcutsInhibitManagerV1>,
    pub(super) xwayland_keyboard_grab_global: Option<(u32, u32)>,
    pub(super) xwayland_keyboard_grab_manager: Option<ZwpXwaylandKeyboardGrabManagerV1>,
    pub(super) system_bell_global: Option<(u32, u32)>,
    pub(super) system_bell: Option<XdgSystemBellV1>,
    pub(super) alpha_modifier_global: Option<(u32, u32)>,
    pub(super) alpha_modifier: Option<WpAlphaModifierV1>,
    pub(super) background_effect_global: Option<(u32, u32)>,
    pub(super) background_effect_manager: Option<ExtBackgroundEffectManagerV1>,
    pub(super) background_effect_capabilities: Vec<u32>,
    pub(super) tablet_manager_global: Option<(u32, u32)>,
    pub(super) tablet_manager: Option<ZwpTabletManagerV2>,
    pub(super) tablet_proxies: Vec<ZwpTabletV2>,
    pub(super) tool_proxies: Vec<ZwpTabletToolV2>,
    pub(super) pad_proxies: Vec<ZwpTabletPadV2>,
    pub(super) pad_group_proxies: Vec<ZwpTabletPadGroupV2>,
    pub(super) pad_ring_proxies: Vec<ZwpTabletPadRingV2>,
    pub(super) pad_strip_proxies: Vec<ZwpTabletPadStripV2>,
    pub(super) pad_dial_proxies: Vec<ZwpTabletPadDialV2>,
    pub(super) tablet_events: Vec<WireTabletEvent>,
    pub(super) single_pixel_buffer_manager: Option<WpSinglePixelBufferManagerV1>,
    pub(super) viewporter: Option<WpViewporter>,
    pub(super) wl_outputs: HashMap<u32, wl_output::WlOutput>,
    pub(super) xdg_outputs: HashMap<u32, zxdg_output_v1::ZxdgOutputV1>,
    pub(super) output_snapshots: HashMap<u32, WireOutputSnapshot>,
    pub(super) configures: Vec<ClientConfigureEvent>,
    pub(super) toplevel_configure_bounds: Vec<(i32, i32)>,
    pub(super) frame_callbacks_done: Vec<u32>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for WireClientData {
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
            state.registry_events.push(WireRegistryEvent::Global {
                name,
                interface: interface.clone(),
                version,
            });
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor =
                        Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                },
                "wl_subcompositor" => {
                    state.subcompositor =
                        Some(registry.bind::<WlSubcompositor, _, _>(name, version.min(1), qh, ()));
                },
                "wl_shm" => {
                    state.shm =
                        Some(registry.bind::<wl_shm::WlShm, _, _>(name, version.min(1), qh, ()));
                },
                "wl_seat" => {
                    let max_version = if state.seat_max_version == 0 {
                        7
                    } else {
                        state.seat_max_version
                    };
                    let bound = registry.bind::<client_seat::WlSeat, _, _>(
                        name,
                        version.min(max_version),
                        qh,
                        (),
                    );
                    if state.seat.is_none() {
                        state.seat_global = Some((name, version));
                        state.seat = Some(bound);
                    } else {
                        state.extra_seats.push(bound);
                    }
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base =
                        Some(registry.bind::<XdgWmBase, _, _>(name, version.min(6), qh, ()));
                },
                "zxdg_decoration_manager_v1" => {
                    state.xdg_decoration_manager =
                        Some(registry.bind::<ZxdgDecorationManagerV1, _, _>(
                            name,
                            version.min(2),
                            qh,
                            (),
                        ));
                },
                "zxdg_output_manager_v1" => {
                    let manager =
                        registry.bind::<ZxdgOutputManagerV1, _, _>(name, version.min(3), qh, ());
                    for (&global_name, wl_out) in &state.wl_outputs {
                        state
                            .xdg_outputs
                            .entry(global_name)
                            .or_insert_with(|| manager.get_xdg_output(wl_out, qh, global_name));
                    }
                    state.xdg_output_manager = Some(manager);
                },
                "wl_output" => {
                    let wl_out =
                        registry.bind::<wl_output::WlOutput, _, _>(name, version.min(4), qh, name);
                    if let Some(manager) = &state.xdg_output_manager {
                        state
                            .xdg_outputs
                            .insert(name, manager.get_xdg_output(&wl_out, qh, name));
                    }
                    state.wl_outputs.insert(name, wl_out);
                    state.output_snapshots.entry(name).or_default();
                },
                "wp_single_pixel_buffer_manager_v1" => {
                    state.single_pixel_buffer_manager =
                        Some(registry.bind::<WpSinglePixelBufferManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "wp_viewporter" => {
                    state.viewporter =
                        Some(registry.bind::<WpViewporter, _, _>(name, version.min(1), qh, ()));
                },
                "xdg_toplevel_icon_manager_v1" => {
                    state.toplevel_icon_global = Some((name, version));
                    state.toplevel_icon_manager =
                        Some(registry.bind::<XdgToplevelIconManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "xdg_toplevel_tag_manager_v1" => {
                    state.toplevel_tag_global = Some((name, version));
                    state.toplevel_tag_manager =
                        Some(registry.bind::<XdgToplevelTagManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "wl_data_device_manager" => {
                    let mgr =
                        registry.bind::<WlDataDeviceManager, _, _>(name, version.min(3), qh, ());
                    if let Some(seat) = state.seat.as_ref()
                        && state.data_device.is_none()
                    {
                        state.data_device = Some(mgr.get_data_device(seat, qh, ()));
                    }
                    state.data_device_manager = Some(mgr);
                },
                "xdg_wm_dialog_v1" => {
                    state.xdg_dialog_global = Some((name, version));
                    state.xdg_wm_dialog =
                        Some(registry.bind::<XdgWmDialogV1, _, _>(name, version.min(1), qh, ()));
                },
                "xdg_toplevel_drag_manager_v1" => {
                    state.xdg_toplevel_drag_global = Some((name, version));
                    state.xdg_toplevel_drag_manager =
                        Some(registry.bind::<XdgToplevelDragManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "zxdg_exporter_v2" => {
                    state.xdg_exporter_global = Some((name, version));
                    state.xdg_exporter =
                        Some(registry.bind::<ZxdgExporterV2, _, _>(name, version.min(1), qh, ()));
                },
                "zxdg_importer_v2" => {
                    state.xdg_importer_global = Some((name, version));
                    state.xdg_importer =
                        Some(registry.bind::<ZxdgImporterV2, _, _>(name, version.min(1), qh, ()));
                },
                "xdg_activation_v1" => {
                    state.xdg_activation =
                        Some(registry.bind::<XdgActivationV1, _, _>(name, version.min(1), qh, ()));
                },
                "zwp_pointer_constraints_v1" => {
                    state.pointer_constraints_global = Some((name, version));
                    state.pointer_constraints =
                        Some(registry.bind::<ZwpPointerConstraintsV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "wp_pointer_warp_v1" => {
                    state.pointer_warp_global = Some((name, version));
                    state.pointer_warp =
                        Some(registry.bind::<WpPointerWarpV1, _, _>(name, version.min(1), qh, ()));
                },
                "wp_presentation" => {
                    state.presentation_global = Some((name, version));
                    state.presentation =
                        Some(registry.bind::<WpPresentation, _, _>(name, version.min(2), qh, ()));
                },
                "wl_fixes" => {
                    state.fixes_global = Some((name, version));
                    state.fixes =
                        Some(registry.bind::<WlFixes, _, _>(name, version.min(1), qh, ()));
                },
                "zwp_text_input_manager_v3" => {
                    state.text_input_global = Some((name, version));
                    state.text_input_manager = Some(registry.bind::<ZwpTextInputManagerV3, _, _>(
                        name,
                        version.min(1),
                        qh,
                        (),
                    ));
                },
                "zwp_idle_inhibit_manager_v1" => {
                    state.idle_inhibit_global = Some((name, version));
                    state.idle_inhibit_manager =
                        Some(registry.bind::<ZwpIdleInhibitManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "ext_idle_notifier_v1" => {
                    state.idle_notify_global = Some((name, version));
                    state.idle_notifier = Some(registry.bind::<ExtIdleNotifierV1, _, _>(
                        name,
                        version.min(2),
                        qh,
                        (),
                    ));
                },
                "zwp_keyboard_shortcuts_inhibit_manager_v1" => {
                    state.keyboard_shortcuts_inhibit_global = Some((name, version));
                    state.keyboard_shortcuts_inhibit_manager =
                        Some(registry.bind::<ZwpKeyboardShortcutsInhibitManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "zwp_xwayland_keyboard_grab_manager_v1" => {
                    state.xwayland_keyboard_grab_global = Some((name, version));
                    state.xwayland_keyboard_grab_manager =
                        Some(registry.bind::<ZwpXwaylandKeyboardGrabManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "xdg_system_bell_v1" => {
                    state.system_bell_global = Some((name, version));
                    state.system_bell =
                        Some(registry.bind::<XdgSystemBellV1, _, _>(name, version.min(1), qh, ()));
                },
                "wp_alpha_modifier_v1" => {
                    state.alpha_modifier_global = Some((name, version));
                    state.alpha_modifier = Some(registry.bind::<WpAlphaModifierV1, _, _>(
                        name,
                        version.min(1),
                        qh,
                        (),
                    ));
                },
                "ext_background_effect_manager_v1" => {
                    state.background_effect_global = Some((name, version));
                    state.background_effect_manager =
                        Some(registry.bind::<ExtBackgroundEffectManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "zwp_tablet_manager_v2" => {
                    state.tablet_manager_global = Some((name, version));
                    state.tablet_manager = Some(registry.bind::<ZwpTabletManagerV2, _, _>(
                        name,
                        version.min(2),
                        qh,
                        (),
                    ));
                },
                _ => {},
            }
        } else if let wl_registry::Event::GlobalRemove { name } = event {
            state
                .registry_events
                .push(WireRegistryEvent::GlobalRemove { name });
            state.xdg_outputs.remove(&name);
            state.wl_outputs.remove(&name);
            state.output_snapshots.remove(&name);
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, Arc<Mutex<Vec<WireRegistryEvent>>>> for WireClientData {
    fn event(
        _state: &mut Self,
        _registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        log: &Arc<Mutex<Vec<WireRegistryEvent>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => {
                log.lock().unwrap().push(WireRegistryEvent::Global {
                    name,
                    interface,
                    version,
                });
            },
            wl_registry::Event::GlobalRemove { name } => {
                log.lock()
                    .unwrap()
                    .push(WireRegistryEvent::GlobalRemove { name });
            },
            _ => {},
        }
    }
}

impl Dispatch<WlFixes, ()> for WireClientData {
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

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for WireClientData {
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

impl Dispatch<WlCompositor, ()> for WireClientData {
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

impl Dispatch<WlSubcompositor, ()> for WireClientData {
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

impl Dispatch<ClientWlSurface, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlSurface,
        _event: <ClientWlSurface as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSubsurface, ()> for WireClientData {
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

impl Dispatch<XdgWmBase, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        wm_base: &XdgWmBase,
        event: <XdgWmBase as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wayland_protocols::xdg::shell::client::xdg_wm_base::Event::Ping { serial } = event {
            wm_base.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for WireClientData {
    fn event(
        state: &mut Self,
        xdg_surface: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            state
                .configures
                .push(ClientConfigureEvent::SurfaceConfigure);
            xdg_surface.ack_configure(serial);
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel::Event::Configure {
                width,
                height,
                states,
            } => {
                let mut maximized = false;
                let mut activated = false;
                for &chunk in states.as_chunks::<4>().0 {
                    let raw = u32::from_ne_bytes(chunk);
                    if raw == xdg_toplevel::State::Maximized as u32 {
                        maximized = true;
                    } else if raw == xdg_toplevel::State::Activated as u32 {
                        activated = true;
                    }
                }
                state.configures.push(ClientConfigureEvent::Toplevel {
                    width,
                    height,
                    maximized,
                    activated,
                });
            },
            xdg_toplevel::Event::ConfigureBounds { width, height } => {
                state.toplevel_configure_bounds.push((width, height));
            },
            _ => {},
        }
    }
}

impl Dispatch<xdg_positioner::XdgPositioner, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &xdg_positioner::XdgPositioner,
        _event: xdg_positioner::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<xdg_popup::XdgPopup, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &xdg_popup::XdgPopup,
        event: xdg_popup::Event,
        _data: &(),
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
                state.configures.push(ClientConfigureEvent::Popup {
                    x,
                    y,
                    width,
                    height,
                });
            },
            xdg_popup::Event::Repositioned { token } => {
                state
                    .configures
                    .push(ClientConfigureEvent::PopupRepositioned(token));
            },
            xdg_popup::Event::PopupDone => {
                state.configures.push(ClientConfigureEvent::PopupDone);
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_shm::WlShm, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &wl_shm::WlShm,
        _event: wl_shm::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<client_seat::WlSeat, ()> for WireClientData {
    fn event(
        state: &mut Self,
        seat: &client_seat::WlSeat,
        event: client_seat::Event,
        _data: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let client_seat::Event::Capabilities {
            capabilities: wayland_client::WEnum::Value(caps),
        } = event
        {
            if let Some(mgr) = state.data_device_manager.as_ref()
                && state.data_device.is_none()
            {
                state.data_device = Some(mgr.get_data_device(seat, qh, ()));
            }
            state.seat_capabilities.push(caps);
            if caps.contains(client_seat::Capability::Pointer) && state.pointer.is_none() {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
            if caps.contains(client_seat::Capability::Keyboard) && state.keyboard.is_none() {
                state.keyboard = Some(seat.get_keyboard(qh, ()));
            }
            if caps.contains(client_seat::Capability::Touch) {
                if state.touch.is_none() {
                    state.touch = Some(seat.get_touch(qh, ()));
                }
            } else if let Some(touch) = state.touch.take()
                && touch.version() >= wl_touch::REQ_RELEASE_SINCE
            {
                touch.release();
            }
        }
    }
}

impl Dispatch<wl_touch::WlTouch, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &wl_touch::WlTouch,
        event: wl_touch::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let recorded = match event {
            wl_touch::Event::Down {
                serial,
                time,
                surface,
                id,
                x,
                y,
            } => WireTouchEvent::Down {
                serial,
                time,
                surface_id: surface.id(),
                id,
                x,
                y,
            },
            wl_touch::Event::Up { serial, time, id } => WireTouchEvent::Up { serial, time, id },
            wl_touch::Event::Motion { time, id, x, y } => WireTouchEvent::Motion { time, id, x, y },
            wl_touch::Event::Frame => WireTouchEvent::Frame,
            wl_touch::Event::Cancel => WireTouchEvent::Cancel,
            wl_touch::Event::Shape { id, major, minor } => {
                WireTouchEvent::Shape { id, major, minor }
            },
            wl_touch::Event::Orientation { id, orientation } => {
                WireTouchEvent::Orientation { id, orientation }
            },
            _ => return,
        };
        state.touch_events.push(recorded);
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter {
                serial, surface, ..
            } => {
                state.last_pointer_enter_serial = Some(serial);
                state
                    .pointer_focus_events
                    .push(WirePointerFocusEvent::Enter(surface.id().protocol_id()));
            },
            wl_pointer::Event::Leave { surface, .. } => {
                state
                    .pointer_focus_events
                    .push(WirePointerFocusEvent::Leave(surface.id().protocol_id()));
            },
            wl_pointer::Event::Button { serial, .. } => {
                state.last_button_serial = Some(serial);
            },
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                state.pointer_motions.push((surface_x, surface_y));
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wl_keyboard::Event::Key {
            key,
            state: key_state,
            ..
        } = event
        {
            let pressed = matches!(
                key_state,
                wayland_client::WEnum::Value(wl_keyboard::KeyState::Pressed)
            );
            state.key_events.push((key, pressed));
        }
    }
}

impl Dispatch<WlShmPool, ()> for WireClientData {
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

impl Dispatch<WlBuffer, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &WlBuffer,
        _event: <WlBuffer as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlBuffer, Arc<AtomicBool>> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &WlBuffer,
        event: wl_buffer::Event,
        released: &Arc<AtomicBool>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_buffer::Event::Release) {
            released.store(true, Ordering::Release);
        }
    }
}

impl Dispatch<WpSinglePixelBufferManagerV1, ()> for WireClientData {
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

impl Dispatch<WpViewporter, ()> for WireClientData {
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

impl Dispatch<WpViewport, ()> for WireClientData {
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

impl Dispatch<ZxdgDecorationManagerV1, ()> for WireClientData {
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

impl Dispatch<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1,
        event: zxdg_toplevel_decoration_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zxdg_toplevel_decoration_v1::Event::Configure {
            mode: wayland_client::WEnum::Value(mode),
        } = event
        {
            state
                .configures
                .push(ClientConfigureEvent::Decoration(mode));
        }
    }
}

impl Dispatch<ZxdgOutputManagerV1, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ZxdgOutputManagerV1,
        _event: <ZxdgOutputManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_output::WlOutput, u32> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &wl_output::WlOutput,
        event: wl_output::Event,
        global_name: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let entry = state.output_snapshots.entry(*global_name).or_default();
        match event {
            wl_output::Event::Geometry { x, y, .. } => {
                entry.wl_geometry = Some((x, y));
            },
            wl_output::Event::Mode {
                flags: wayland_client::WEnum::Value(flags),
                width,
                height,
                refresh,
            } => {
                if flags.contains(wl_output::Mode::Current) {
                    entry.wl_mode = Some((
                        width,
                        height,
                        refresh,
                        flags.contains(wl_output::Mode::Preferred),
                    ));
                }
            },
            wl_output::Event::Scale { factor } => {
                entry.wl_scale = Some(factor);
            },
            wl_output::Event::Name { name } => {
                entry.wl_name = Some(name);
            },
            _ => {},
        }
    }
}

impl Dispatch<zxdg_output_v1::ZxdgOutputV1, u32> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &zxdg_output_v1::ZxdgOutputV1,
        event: zxdg_output_v1::Event,
        global_name: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let entry = state.output_snapshots.entry(*global_name).or_default();
        match event {
            zxdg_output_v1::Event::LogicalPosition { x, y } => {
                entry.xdg_logical_position = Some((x, y));
            },
            zxdg_output_v1::Event::LogicalSize { width, height } => {
                entry.xdg_logical_size = Some((width, height));
            },
            zxdg_output_v1::Event::Name { name } => {
                entry.xdg_name = Some(name);
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_callback::WlCallback, u32> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &wl_callback::WlCallback,
        event: wl_callback::Event,
        tag: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) {
            state.frame_callbacks_done.push(*tag);
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<Mutex<Option<u32>>>> for WireClientData {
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

impl Dispatch<WpPresentation, ()> for WireClientData {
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

impl Dispatch<WpPresentationFeedback, Arc<Mutex<WirePresentationFeedback>>> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &WpPresentationFeedback,
        event: wp_presentation_feedback::Event,
        record: &Arc<Mutex<WirePresentationFeedback>>,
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
                guard.outcome = Some(WirePresentationOutcome::Presented {
                    tv_sec,
                    tv_nsec,
                    refresh,
                    seq,
                    flags: flags_raw,
                });
            },
            wp_presentation_feedback::Event::Discarded => {
                guard.outcome = Some(WirePresentationOutcome::Discarded);
            },
            _ => {},
        }
    }
}

impl Dispatch<XdgToplevelIconManagerV1, ()> for WireClientData {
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
                state.toplevel_icon_done = true;
            },
            _ => {},
        }
    }
}

impl Dispatch<XdgToplevelIconV1, ()> for WireClientData {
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

impl Dispatch<XdgActivationV1, ()> for WireClientData {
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

impl Dispatch<XdgActivationTokenV1, Arc<Mutex<Option<String>>>> for WireClientData {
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

impl Dispatch<WlRegion, ()> for WireClientData {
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

impl Dispatch<ZwpPointerConstraintsV1, ()> for WireClientData {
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

impl Dispatch<ZwpLockedPointerV1, Arc<Mutex<Vec<WirePointerConstraintEvent>>>> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpLockedPointerV1,
        event: zwp_locked_pointer_v1::Event,
        events: &Arc<Mutex<Vec<WirePointerConstraintEvent>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_locked_pointer_v1::Event::Locked => {
                events
                    .lock()
                    .unwrap()
                    .push(WirePointerConstraintEvent::Locked);
            },
            zwp_locked_pointer_v1::Event::Unlocked => {
                events
                    .lock()
                    .unwrap()
                    .push(WirePointerConstraintEvent::Unlocked);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpConfinedPointerV1, Arc<Mutex<Vec<WirePointerConstraintEvent>>>>
    for WireClientData
{
    fn event(
        _state: &mut Self,
        _proxy: &ZwpConfinedPointerV1,
        event: zwp_confined_pointer_v1::Event,
        events: &Arc<Mutex<Vec<WirePointerConstraintEvent>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_confined_pointer_v1::Event::Confined => {
                events
                    .lock()
                    .unwrap()
                    .push(WirePointerConstraintEvent::Confined);
            },
            zwp_confined_pointer_v1::Event::Unconfined => {
                events
                    .lock()
                    .unwrap()
                    .push(WirePointerConstraintEvent::Unconfined);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTextInputManagerV3, ()> for WireClientData {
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

impl Dispatch<ZwpIdleInhibitManagerV1, ()> for WireClientData {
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

impl Dispatch<ZwpIdleInhibitorV1, ()> for WireClientData {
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

impl Dispatch<ExtIdleNotifierV1, ()> for WireClientData {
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

impl Dispatch<ExtIdleNotificationV1, Arc<Mutex<Vec<WireIdleNotifyEvent>>>> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ExtIdleNotificationV1,
        event: ext_idle_notification_v1::Event,
        events: &Arc<Mutex<Vec<WireIdleNotifyEvent>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            ext_idle_notification_v1::Event::Idled => {
                events.lock().unwrap().push(WireIdleNotifyEvent::Idled);
            },
            ext_idle_notification_v1::Event::Resumed => {
                events.lock().unwrap().push(WireIdleNotifyEvent::Resumed);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpKeyboardShortcutsInhibitManagerV1, ()> for WireClientData {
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

impl Dispatch<ZwpKeyboardShortcutsInhibitorV1, Arc<Mutex<Vec<WireKeyboardShortcutsInhibitEvent>>>>
    for WireClientData
{
    fn event(
        _state: &mut Self,
        _proxy: &ZwpKeyboardShortcutsInhibitorV1,
        event: zwp_keyboard_shortcuts_inhibitor_v1::Event,
        events: &Arc<Mutex<Vec<WireKeyboardShortcutsInhibitEvent>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_keyboard_shortcuts_inhibitor_v1::Event::Active => {
                events
                    .lock()
                    .unwrap()
                    .push(WireKeyboardShortcutsInhibitEvent::Active);
            },
            zwp_keyboard_shortcuts_inhibitor_v1::Event::Inactive => {
                events
                    .lock()
                    .unwrap()
                    .push(WireKeyboardShortcutsInhibitEvent::Inactive);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpXwaylandKeyboardGrabManagerV1, ()> for WireClientData {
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

impl Dispatch<ZwpXwaylandKeyboardGrabV1, ()> for WireClientData {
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

impl Dispatch<XdgSystemBellV1, ()> for WireClientData {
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

impl Dispatch<WpPointerWarpV1, ()> for WireClientData {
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

impl Dispatch<XdgToplevelTagManagerV1, ()> for WireClientData {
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

impl Dispatch<XdgWmDialogV1, ()> for WireClientData {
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

impl Dispatch<XdgDialogV1, ()> for WireClientData {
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

impl Dispatch<WlDataDeviceManager, ()> for WireClientData {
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

impl Dispatch<WlDataDevice, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &WlDataDevice,
        _event: wl_data_device::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }

    event_created_child!(WireClientData, WlDataDevice, [
        wl_data_device::EVT_DATA_OFFER_OPCODE => (WlDataOffer, ()),
    ]);
}

impl Dispatch<WlDataOffer, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &WlDataOffer,
        _event: <WlDataOffer as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlDataSource, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &WlDataSource,
        event: wl_data_source::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_data_source::Event::DndDropPerformed => state.data_source_drop_performed += 1,
            wl_data_source::Event::Cancelled => state.data_source_cancelled += 1,
            wl_data_source::Event::DndFinished => state.data_source_finished += 1,
            _ => {},
        }
    }
}

impl Dispatch<XdgToplevelDragManagerV1, ()> for WireClientData {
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

impl Dispatch<XdgToplevelDragV1, ()> for WireClientData {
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

impl Dispatch<ZxdgExporterV2, ()> for WireClientData {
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

impl Dispatch<ZxdgExportedV2, ()> for WireClientData {
    fn event(
        state: &mut Self,
        proxy: &ZxdgExportedV2,
        event: <ZxdgExportedV2 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zxdg_exported_v2::Event::Handle { handle } = event {
            state
                .exported_handles
                .push((proxy.id().protocol_id(), handle));
        }
    }
}

impl Dispatch<ZxdgImporterV2, ()> for WireClientData {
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

impl Dispatch<ZxdgImportedV2, ()> for WireClientData {
    fn event(
        state: &mut Self,
        proxy: &ZxdgImportedV2,
        event: <ZxdgImportedV2 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zxdg_imported_v2::Event::Destroyed = event {
            state.imported_destroyed.push(proxy.id().protocol_id());
        }
    }
}

impl Dispatch<WpAlphaModifierV1, ()> for WireClientData {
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

impl Dispatch<WpAlphaModifierSurfaceV1, ()> for WireClientData {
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

impl Dispatch<ExtBackgroundEffectManagerV1, ()> for WireClientData {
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

impl Dispatch<ExtBackgroundEffectSurfaceV1, ()> for WireClientData {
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

impl Dispatch<ZwpTextInputV3, Arc<Mutex<Vec<WireTextInputEvent>>>> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpTextInputV3,
        event: zwp_text_input_v3::Event,
        events: &Arc<Mutex<Vec<WireTextInputEvent>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_text_input_v3::Event::Enter { surface } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireTextInputEvent::Enter(surface.id().protocol_id()));
            },
            zwp_text_input_v3::Event::Leave { surface } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireTextInputEvent::Leave(surface.id().protocol_id()));
            },
            zwp_text_input_v3::Event::PreeditString {
                text,
                cursor_begin,
                cursor_end,
            } => {
                events.lock().unwrap().push(WireTextInputEvent::Preedit {
                    text,
                    cursor_begin,
                    cursor_end,
                });
            },
            zwp_text_input_v3::Event::CommitString { text } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireTextInputEvent::CommitString(text));
            },
            zwp_text_input_v3::Event::DeleteSurroundingText {
                before_length,
                after_length,
            } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireTextInputEvent::DeleteSurrounding {
                        before: before_length,
                        after: after_length,
                    });
            },
            zwp_text_input_v3::Event::Done { serial } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireTextInputEvent::Done(serial));
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletManagerV2, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpTabletManagerV2,
        _event: wayland_protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpTabletSeatV2, ()> for WireClientData {
    event_created_child!(WireClientData, ZwpTabletSeatV2, [
        zwp_tablet_seat_v2::EVT_TABLET_ADDED_OPCODE => (ZwpTabletV2, ()),
        zwp_tablet_seat_v2::EVT_TOOL_ADDED_OPCODE => (ZwpTabletToolV2, ()),
        zwp_tablet_seat_v2::EVT_PAD_ADDED_OPCODE => (ZwpTabletPadV2, ()),
    ]);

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
                    .push(WireTabletEvent::TabletAdded(id.id().protocol_id()));
                state.tablet_proxies.push(id);
            },
            zwp_tablet_seat_v2::Event::ToolAdded { id } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolAdded(id.id().protocol_id()));
                state.tool_proxies.push(id);
            },
            zwp_tablet_seat_v2::Event::PadAdded { id } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadAdded(id.id().protocol_id()));
                state.pad_proxies.push(id);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletV2, ()> for WireClientData {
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
                state.tablet_events.push(WireTabletEvent::TabletName(name));
            },
            zwp_tablet_v2::Event::Id { vid, pid } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::TabletId(vid, pid));
            },
            zwp_tablet_v2::Event::Path { path } => {
                state.tablet_events.push(WireTabletEvent::TabletPath(path));
            },
            zwp_tablet_v2::Event::Bustype { bustype } => {
                let raw = match bustype {
                    WEnum::Value(v) => v as u32,
                    WEnum::Unknown(u) => u,
                };
                state
                    .tablet_events
                    .push(WireTabletEvent::TabletBustype(raw));
            },
            zwp_tablet_v2::Event::Done => state.tablet_events.push(WireTabletEvent::TabletDone),
            zwp_tablet_v2::Event::Removed => {
                state
                    .tablet_events
                    .push(WireTabletEvent::TabletRemoved(proxy.id().protocol_id()));
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletToolV2, ()> for WireClientData {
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
                let raw = match tool_type {
                    WEnum::Value(v) => v as u32,
                    WEnum::Unknown(u) => u,
                };
                state.tablet_events.push(WireTabletEvent::ToolType(raw));
            },
            zwp_tablet_tool_v2::Event::HardwareSerial {
                hardware_serial_hi,
                hardware_serial_lo,
            } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolHardwareSerial(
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
                    .push(WireTabletEvent::ToolHardwareIdWacom(
                        hardware_id_hi,
                        hardware_id_lo,
                    ));
            },
            zwp_tablet_tool_v2::Event::Capability { capability } => {
                let raw = match capability {
                    WEnum::Value(v) => v as u32,
                    WEnum::Unknown(u) => u,
                };
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolCapability(raw));
            },
            zwp_tablet_tool_v2::Event::Done => state.tablet_events.push(WireTabletEvent::ToolDone),
            zwp_tablet_tool_v2::Event::Removed => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolRemoved(proxy.id().protocol_id()));
            },
            zwp_tablet_tool_v2::Event::ProximityIn {
                serial,
                tablet,
                surface,
            } => {
                state.tablet_events.push(WireTabletEvent::ToolProximityIn {
                    serial,
                    tablet_proto_id: tablet.id().protocol_id(),
                    surface_proto_id: surface.id().protocol_id(),
                });
            },
            zwp_tablet_tool_v2::Event::ProximityOut => {
                state.tablet_events.push(WireTabletEvent::ToolProximityOut);
            },
            zwp_tablet_tool_v2::Event::Down { serial } => {
                state.tablet_events.push(WireTabletEvent::ToolDown(serial));
            },
            zwp_tablet_tool_v2::Event::Up => state.tablet_events.push(WireTabletEvent::ToolUp),
            zwp_tablet_tool_v2::Event::Motion { x, y } => {
                state.tablet_events.push(WireTabletEvent::ToolMotion(x, y));
            },
            zwp_tablet_tool_v2::Event::Pressure { pressure } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolPressure(pressure));
            },
            zwp_tablet_tool_v2::Event::Distance { distance } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolDistance(distance));
            },
            zwp_tablet_tool_v2::Event::Tilt { tilt_x, tilt_y } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolTilt(tilt_x, tilt_y));
            },
            zwp_tablet_tool_v2::Event::Rotation { degrees } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolRotation(degrees));
            },
            zwp_tablet_tool_v2::Event::Slider { position } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolSlider(position));
            },
            zwp_tablet_tool_v2::Event::Wheel { degrees, clicks } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::ToolWheel(degrees, clicks));
            },
            zwp_tablet_tool_v2::Event::Button {
                serial,
                button,
                state: btn_state,
            } => {
                let pressed = matches!(
                    btn_state,
                    WEnum::Value(zwp_tablet_tool_v2::ButtonState::Pressed)
                );
                state.tablet_events.push(WireTabletEvent::ToolButton {
                    serial,
                    button,
                    pressed,
                });
            },
            zwp_tablet_tool_v2::Event::Frame { time } => {
                state.tablet_events.push(WireTabletEvent::ToolFrame(time));
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadV2, ()> for WireClientData {
    event_created_child!(WireClientData, ZwpTabletPadV2, [
        zwp_tablet_pad_v2::EVT_GROUP_OPCODE => (ZwpTabletPadGroupV2, ()),
    ]);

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
                    .push(WireTabletEvent::PadGroupAdded(pad_group.id().protocol_id()));
                state.pad_group_proxies.push(pad_group);
            },
            zwp_tablet_pad_v2::Event::Path { path } => {
                state.tablet_events.push(WireTabletEvent::PadPath(path));
            },
            zwp_tablet_pad_v2::Event::Buttons { buttons } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadButtons(buttons));
            },
            zwp_tablet_pad_v2::Event::Done => state.tablet_events.push(WireTabletEvent::PadDone),
            zwp_tablet_pad_v2::Event::Removed => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadRemoved(proxy.id().protocol_id()));
            },
            zwp_tablet_pad_v2::Event::Enter {
                serial,
                tablet,
                surface,
            } => {
                state.tablet_events.push(WireTabletEvent::PadEnter {
                    serial,
                    tablet_proto_id: tablet.id().protocol_id(),
                    surface_proto_id: surface.id().protocol_id(),
                });
            },
            zwp_tablet_pad_v2::Event::Leave { serial, surface } => {
                state.tablet_events.push(WireTabletEvent::PadLeave {
                    serial,
                    surface_proto_id: surface.id().protocol_id(),
                });
            },
            zwp_tablet_pad_v2::Event::Button {
                time,
                button,
                state: btn_state,
            } => {
                let pressed = matches!(
                    btn_state,
                    WEnum::Value(zwp_tablet_pad_v2::ButtonState::Pressed)
                );
                state.tablet_events.push(WireTabletEvent::PadButton {
                    time,
                    button,
                    pressed,
                });
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadGroupV2, ()> for WireClientData {
    event_created_child!(WireClientData, ZwpTabletPadGroupV2, [
        zwp_tablet_pad_group_v2::EVT_RING_OPCODE => (ZwpTabletPadRingV2, ()),
        zwp_tablet_pad_group_v2::EVT_STRIP_OPCODE => (ZwpTabletPadStripV2, ()),
        zwp_tablet_pad_group_v2::EVT_DIAL_OPCODE => (ZwpTabletPadDialV2, ()),
    ]);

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
                    .push(WireTabletEvent::PadGroupButtons(decoded));
            },
            zwp_tablet_pad_group_v2::Event::Ring { ring } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadRingAdded(ring.id().protocol_id()));
                state.pad_ring_proxies.push(ring);
            },
            zwp_tablet_pad_group_v2::Event::Strip { strip } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadStripAdded(strip.id().protocol_id()));
                state.pad_strip_proxies.push(strip);
            },
            zwp_tablet_pad_group_v2::Event::Dial { dial } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadDialAdded(dial.id().protocol_id()));
                state.pad_dial_proxies.push(dial);
            },
            zwp_tablet_pad_group_v2::Event::Modes { modes } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadGroupModes(modes));
            },
            zwp_tablet_pad_group_v2::Event::Done => {
                state.tablet_events.push(WireTabletEvent::PadGroupDone);
            },
            zwp_tablet_pad_group_v2::Event::ModeSwitch { time, serial, mode } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadGroupModeSwitch { time, serial, mode });
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadRingV2, ()> for WireClientData {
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
                let raw = match source {
                    WEnum::Value(v) => v as u32,
                    WEnum::Unknown(u) => u,
                };
                state
                    .tablet_events
                    .push(WireTabletEvent::PadRingSource(raw));
            },
            zwp_tablet_pad_ring_v2::Event::Angle { degrees } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadRingAngle(degrees));
            },
            zwp_tablet_pad_ring_v2::Event::Stop => {
                state.tablet_events.push(WireTabletEvent::PadRingStop);
            },
            zwp_tablet_pad_ring_v2::Event::Frame { time } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadRingFrame(time));
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadStripV2, ()> for WireClientData {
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
                let raw = match source {
                    WEnum::Value(v) => v as u32,
                    WEnum::Unknown(u) => u,
                };
                state
                    .tablet_events
                    .push(WireTabletEvent::PadStripSource(raw));
            },
            zwp_tablet_pad_strip_v2::Event::Position { position } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadStripPosition(position));
            },
            zwp_tablet_pad_strip_v2::Event::Stop => {
                state.tablet_events.push(WireTabletEvent::PadStripStop);
            },
            zwp_tablet_pad_strip_v2::Event::Frame { time } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadStripFrame(time));
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadDialV2, ()> for WireClientData {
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
                    .push(WireTabletEvent::PadDialDelta(value120));
            },
            zwp_tablet_pad_dial_v2::Event::Frame { time } => {
                state
                    .tablet_events
                    .push(WireTabletEvent::PadDialFrame(time));
            },
            _ => {},
        }
    }
}

pub(super) struct ExtraWireClient {
    pub(super) conn: Connection,
    pub(super) event_queue: EventQueue<WireClientData>,
    pub(super) qh: QueueHandle<WireClientData>,
    pub(super) client_data: WireClientData,
}

pub(super) struct WaylandTestHarness {
    pub(super) display: Display<WprsServerState>,
    pub(super) event_loop: EventLoop<'static, WprsServerState>,
    pub(super) state: WprsServerState,
    pub(super) conn: Connection,
    pub(super) event_queue: EventQueue<WireClientData>,
    pub(super) qh: QueueHandle<WireClientData>,
    pub(super) client_data: WireClientData,
    pub(super) rx: Option<PriorityReceiver<SendType<Request>>>,
    pub(super) conn_id: Option<u64>,
}

impl WaylandTestHarness {
    pub(super) fn new(connected: bool) -> Self {
        let serializer: Serializer<Request, Event> = Serializer::new_test_server();
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(state.serializer.writer())),
            )
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let event_queue: EventQueue<WireClientData> = conn.new_event_queue();
        let qh = event_queue.handle();
        let registry = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            event_loop,
            state,
            conn,
            event_queue,
            qh,
            client_data: WireClientData {
                registry: Some(registry),
                ..WireClientData::default()
            },
            rx: None,
            conn_id: None,
        };
        harness.roundtrip();
        harness.roundtrip();
        if connected {
            harness.connect_wprsc();
            harness.drain_requests();
        }
        harness
    }

    pub(super) fn connect_wprsc_async(&mut self) {
        if let Some(conn_id) = self.conn_id.take() {
            self.state.serializer.disconnect_test_client(conn_id);
            self.state.handle_event(conn_id, RecvType::Disconnected);
        }
        let (conn_id, rx) = self.state.serializer.connect_test_client();
        self.conn_id = Some(conn_id);
        self.rx = Some(rx);
        self.state.handle_event(
            conn_id,
            RecvType::Connected(wprs_proto::serialization::ClientAttachInfo::default()),
        );
    }

    pub(super) fn connect_wprsc(&mut self) {
        self.connect_wprsc_async();
        self.drain_pending_encode();
    }

    pub(super) fn disconnect_wprsc(&mut self) {
        if let Some(conn_id) = self.conn_id.take() {
            self.state.serializer.disconnect_test_client(conn_id);
            self.state.handle_event(conn_id, RecvType::Disconnected);
        }
        self.rx = None;
    }

    pub(super) fn ack_frame_async(&mut self, seq: u64) {
        let conn_id = self.conn_id.expect("wprsc must be connected");
        self.state
            .handle_event(conn_id, RecvType::Object(Event::FrameAck { seq }));
    }

    pub(super) fn ack_frame(&mut self, seq: u64) {
        self.ack_frame_async(seq);
        self.drain_pending_encode();
    }

    pub(super) fn drain_pending_encode(&mut self) {
        self.state.drain_pending_encode(&mut self.event_loop);
        self.display.flush_clients().unwrap();
    }

    pub(super) fn pump_timers(&mut self, duration: Duration) {
        let deadline = Instant::now() + duration;
        while Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            self.event_loop
                .dispatch(
                    Some(remaining.min(Duration::from_millis(5))),
                    &mut self.state,
                )
                .unwrap();
            self.display.flush_clients().unwrap();
        }
        // Final non-blocking dispatch ensures any timer that expired while
        // preempted past `deadline` still runs before the roundtrip.
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.state)
            .unwrap();
        self.display.flush_clients().unwrap();
        self.roundtrip();
    }

    pub(super) fn pump_timers_until(&mut self, timeout: Duration, cond: impl Fn(&Self) -> bool) {
        let deadline = Instant::now() + timeout;
        loop {
            self.event_loop
                .dispatch(Some(Duration::from_millis(5)), &mut self.state)
                .unwrap();
            self.display.flush_clients().unwrap();
            self.roundtrip();
            if cond(self) || Instant::now() >= deadline {
                return;
            }
        }
    }

    pub(super) fn roundtrip_async(&mut self) {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = self.conn.display().sync(&self.qh, Arc::clone(&done));
        self.conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            self.event_queue
                .blocking_dispatch(&mut self.client_data)
                .unwrap();
        }
    }

    pub(super) fn roundtrip(&mut self) {
        self.roundtrip_async();
        self.drain_pending_encode();
    }

    pub(super) fn add_extra_client(&mut self) -> ExtraWireClient {
        self.add_extra_client_with_seat_version(7)
    }

    pub(super) fn add_extra_client_with_seat_version(
        &mut self,
        seat_max_version: u32,
    ) -> ExtraWireClient {
        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        self.display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(self.state.serializer.writer())),
            )
            .unwrap();
        let conn = Connection::from_socket(client_sock).unwrap();
        let event_queue: EventQueue<WireClientData> = conn.new_event_queue();
        let qh = event_queue.handle();
        let registry = conn.display().get_registry(&qh, ());
        let mut extra = ExtraWireClient {
            conn,
            event_queue,
            qh,
            client_data: WireClientData {
                registry: Some(registry),
                seat_max_version,
                ..WireClientData::default()
            },
        };
        self.roundtrip_extra(&mut extra);
        self.roundtrip_extra(&mut extra);
        extra
    }

    pub(super) fn roundtrip_extra(&mut self, extra: &mut ExtraWireClient) {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = extra.conn.display().sync(&extra.qh, Arc::clone(&done));
        extra.conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            extra
                .event_queue
                .blocking_dispatch(&mut extra.client_data)
                .unwrap();
        }
        self.drain_pending_encode();
    }

    pub(super) fn rebind_toplevel_icon_manager(&mut self) {
        if let Some(manager) = self.client_data.toplevel_icon_manager.take() {
            manager.destroy();
        }
        self.client_data.toplevel_icon_sizes.clear();
        self.client_data.toplevel_icon_done = false;
        let (name, version) = self
            .client_data
            .toplevel_icon_global
            .expect("xdg_toplevel_icon_manager_v1 global must be advertised");
        let registry = self
            .client_data
            .registry
            .as_ref()
            .expect("registry must be bound");
        self.client_data.toplevel_icon_manager = Some(
            registry.bind::<XdgToplevelIconManagerV1, _, _>(name, version.min(1), &self.qh, ()),
        );
        self.roundtrip();
    }

    pub(super) fn try_roundtrip(&mut self) -> Option<ProtocolError> {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = self.conn.display().sync(&self.qh, Arc::clone(&done));
        let _ = self.conn.flush();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if self
                .event_queue
                .blocking_dispatch(&mut self.client_data)
                .is_err()
            {
                return self.conn.protocol_error();
            }
        }
        self.conn.protocol_error()
    }

    pub(super) fn try_roundtrip_extra(
        &mut self,
        extra: &mut ExtraWireClient,
    ) -> Option<ProtocolError> {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = extra.conn.display().sync(&extra.qh, Arc::clone(&done));
        let _ = extra.conn.flush();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if extra
                .event_queue
                .blocking_dispatch(&mut extra.client_data)
                .is_err()
            {
                return extra.conn.protocol_error();
            }
        }
        extra.conn.protocol_error()
    }

    pub(super) fn drain_messages(&self) -> Vec<SendType<Request>> {
        let Some(rx) = &self.rx else {
            return Vec::new();
        };
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            out.push(msg);
        }
        out
    }

    pub(super) fn drain_requests(&self) -> Vec<Request> {
        self.drain_messages()
            .into_iter()
            .filter_map(|msg| match msg {
                SendType::Object(req) => Some(req),
                SendType::RawBuffer(_) | SendType::VideoFrame(_) => None,
            })
            .collect()
    }

    pub(super) fn configure_toplevel(&mut self, surface_id: WlSurfaceId) {
        let conn_id = self
            .conn_id
            .expect("configure_toplevel requires a connected wprsc");
        self.state.handle_event(
            conn_id,
            RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
                ToplevelConfigure {
                    surface_id,
                    new_size: wprs_proto::serialization::geometry::Size { w: None, h: None },
                    suggested_bounds: None,
                    decoration_mode: wprs_proto::serialization::xdg_shell::DecorationMode::Client,
                    state: wprs_proto::serialization::xdg_shell::WindowState::EMPTY,
                    session_restored: false,
                },
            ))),
        );
        self.roundtrip();
    }

    pub(super) fn server_surface_id(&self, surface: &ClientWlSurface) -> WlSurfaceId {
        let protocol_id = surface.id().protocol_id();
        *self
            .state
            .object_map
            .iter()
            .find_map(|(sid, oid)| (oid.protocol_id() == protocol_id).then_some(sid))
            .expect("surface not registered in object_map")
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_output_forwards_multi_monitor_and_fractional_layout() {
    use wprs_proto::serialization::wayland::Mode as SerMode;
    use wprs_proto::serialization::wayland::OutputEvent;
    use wprs_proto::serialization::wayland::OutputInfo;
    use wprs_proto::serialization::wayland::Subpixel as SerSubpixel;
    use wprs_proto::serialization::wayland::Transform as SerTransform;

    let mut h = WaylandTestHarness::new(true);
    assert!(
        h.client_data.xdg_output_manager.is_some(),
        "wprsd must advertise zxdg_output_manager_v1"
    );
    let conn_id = h.conn_id.unwrap();

    let make_output = |id: u32,
                       name: &str,
                       dimensions: (i32, i32),
                       scale_factor: i32,
                       transform: SerTransform,
                       logical_position: (i32, i32),
                       logical_size: (i32, i32)| OutputInfo {
        id,
        model: format!("Model-{id}"),
        make: "Vendor".to_string(),
        // Sway reports `(0, 0)` on `wl_output.geometry` for every monitor.
        location: (0, 0).into(),
        physical_size: (600, 340).into(),
        subpixel: SerSubpixel::HorizontalRgb,
        transform,
        scale_factor,
        mode: SerMode {
            dimensions: dimensions.into(),
            refresh_rate: 60000,
            current: true,
            preferred: true,
        },
        logical_position: Some(logical_position.into()),
        logical_size: Some(logical_size.into()),
        name: Some(name.to_string()),
        description: None,
    };

    let left = make_output(
        1,
        "DP-1",
        (1920, 1080),
        1,
        SerTransform::Normal,
        (0, 0),
        (1920, 1080),
    );
    let middle = make_output(
        2,
        "DP-2",
        (3840, 2160),
        2,
        SerTransform::Normal,
        (1920, 0),
        (2560, 1440),
    );
    let right = make_output(
        3,
        "HDMI-A-1",
        (1920, 1080),
        2,
        SerTransform::_90,
        (4480, 0),
        (720, 1280),
    );

    for output in [left, middle.clone(), right] {
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::Output(OutputEvent::New(output))),
        );
    }
    // Two roundtrips: first discovers `wl_output` globals and sends
    // `get_xdg_output`; second receives initial `zxdg_output_v1` events.
    h.roundtrip();
    h.roundtrip();

    let by_name: HashMap<String, &WireOutputSnapshot> = h
        .client_data
        .output_snapshots
        .values()
        .map(|snap| (snap.wl_name.clone().expect("wl_output.name"), snap))
        .collect();
    assert_eq!(by_name.len(), 3);

    assert_eq!(by_name["1_DP-1"].wl_geometry, Some((0, 0)));
    assert_eq!(by_name["1_DP-1"].wl_mode, Some((1920, 1080, 60000, true)));
    assert_eq!(by_name["1_DP-1"].wl_scale, Some(1));
    assert_eq!(by_name["1_DP-1"].xdg_logical_position, Some((0, 0)));
    assert_eq!(by_name["1_DP-1"].xdg_logical_size, Some((1920, 1080)));
    assert_eq!(by_name["1_DP-1"].xdg_name.as_deref(), Some("1_DP-1"));

    assert_eq!(by_name["2_DP-2"].wl_geometry, Some((1920, 0)));
    assert_eq!(by_name["2_DP-2"].wl_mode, Some((3840, 2160, 60000, true)));
    assert_eq!(by_name["2_DP-2"].wl_scale, Some(2));
    assert_eq!(by_name["2_DP-2"].xdg_logical_position, Some((1920, 0)));
    assert_eq!(by_name["2_DP-2"].xdg_logical_size, Some((2560, 1440)));

    assert_eq!(by_name["3_HDMI-A-1"].wl_geometry, Some((4480, 0)));
    assert_eq!(
        by_name["3_HDMI-A-1"].wl_mode,
        Some((1920, 1080, 60000, true))
    );
    assert_eq!(by_name["3_HDMI-A-1"].wl_scale, Some(2));
    assert_eq!(by_name["3_HDMI-A-1"].xdg_logical_position, Some((4480, 0)));
    assert_eq!(by_name["3_HDMI-A-1"].xdg_logical_size, Some((720, 1280)));

    // Updating position, mode, and fractional scale must update both
    // `wl_output` (preserving `Preferred`) and `zxdg_output_v1`.
    let mut updated_middle = middle;
    updated_middle.mode.dimensions = (2560, 1440).into();
    updated_middle.scale_factor = 1;
    updated_middle.logical_position = Some((1920, 100).into());
    updated_middle.logical_size = Some((2048, 1152).into());
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(OutputEvent::Update(updated_middle.clone()))),
    );
    h.roundtrip();

    let middle_snap = h
        .client_data
        .output_snapshots
        .values()
        .find(|snap| snap.wl_name.as_deref() == Some("2_DP-2"))
        .unwrap();
    assert_eq!(middle_snap.wl_geometry, Some((1920, 100)));
    assert_eq!(middle_snap.wl_mode, Some((2560, 1440, 60000, true)));
    assert_eq!(middle_snap.wl_scale, Some(1));
    assert_eq!(middle_snap.xdg_logical_position, Some((1920, 100)));
    assert_eq!(middle_snap.xdg_logical_size, Some((2048, 1152)));

    // Destroying an output withdraws its global cleanly.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(OutputEvent::Destroy(updated_middle))),
    );
    h.roundtrip();
    assert_eq!(h.client_data.output_snapshots.len(), 2);
    assert!(
        h.client_data
            .output_snapshots
            .values()
            .all(|snap| snap.wl_name.as_deref() != Some("2_DP-2"))
    );
}
