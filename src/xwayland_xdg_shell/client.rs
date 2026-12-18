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
use std::num::NonZeroU32;
use std::os::fd::OwnedFd;
use std::sync::Arc;

use calloop::LoopHandle;
use calloop::RegistrationToken;
use enum_as_inner::EnumAsInner;
use sctk_adwaita::AdwaitaFrame;
use sctk_adwaita::FrameConfig;
use sctk_adwaita::theme::ColorTheme;
use smithay::backend::input::ButtonState;
use smithay::backend::input::InputTime;
use smithay::input::pointer::ButtonEvent;
use smithay::input::pointer::MotionEvent;
use smithay::input::pointer::PointerHandle;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::Resource;
use smithay::utils::Logical;
use smithay::utils::Point as SmithayPoint;
use smithay::utils::Rectangle;
use smithay::utils::SERIAL_COUNTER;
use smithay::wayland::compositor;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::selection::SelectionTarget;
use smithay::wayland::shm::BufferData;
use smithay::xwayland::X11Surface;
use smithay::xwayland::xwm::WmInputModel;
use smithay::xwayland::xwm::WmWindowType;
use smithay_client_toolkit::compositor::CompositorHandler;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::FrameCallbackData;
use smithay_client_toolkit::compositor::SurfaceData;
use smithay_client_toolkit::data_device_manager::data_device::DataDeviceHandler;
use smithay_client_toolkit::data_device_manager::data_offer::DataOfferHandler;
use smithay_client_toolkit::data_device_manager::data_offer::DragOffer;
use smithay_client_toolkit::data_device_manager::data_offer::SelectionOffer;
use smithay_client_toolkit::data_device_manager::data_source::CopyPasteSource;
use smithay_client_toolkit::data_device_manager::data_source::DataSourceHandler;
use smithay_client_toolkit::data_device_manager::DataDeviceManagerState;
use smithay_client_toolkit::data_device_manager::WritePipe;
use smithay_client_toolkit::output::OutputHandler;
use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::primary_selection::selection::PrimarySelectionSource;
use smithay_client_toolkit::primary_selection::PrimarySelectionManagerState;
use smithay_client_toolkit::primary_selection::device::PrimarySelectionDeviceHandler;
use smithay_client_toolkit::primary_selection::offer::PrimarySelectionOffer;
use smithay_client_toolkit::primary_selection::selection::PrimarySelectionSourceHandler;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as ClientObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard::WlKeyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::csd_frame::CursorIcon;
use smithay_client_toolkit::reexports::csd_frame::DecorationsFrame;
use smithay_client_toolkit::reexports::csd_frame::WindowManagerCapabilities;
use smithay_client_toolkit::reexports::csd_frame::WindowState;
use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_dialog_v1::XdgDialogV1;
use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_wm_dialog_v1::XdgWmDialogV1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner::Anchor;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner::ConstraintAdjustment;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner::Gravity;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface::XdgSurface as SctkXdgSurface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use smithay_client_toolkit::registry::ProvidesRegistryState;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::registry_handlers;
use smithay_client_toolkit::seat::keyboard::KeyEvent;
use smithay_client_toolkit::seat::keyboard::KeyboardHandler;
use smithay_client_toolkit::seat::keyboard::Keymap;
use smithay_client_toolkit::seat::keyboard::Keysym;
use smithay_client_toolkit::seat::keyboard::Modifiers;
use smithay_client_toolkit::seat::keyboard::RawModifiers;
use smithay_client_toolkit::seat::keyboard::RepeatInfo;
use smithay_client_toolkit::seat::pointer::PointerData;
use smithay_client_toolkit::seat::pointer::PointerEvent;
use smithay_client_toolkit::seat::pointer::PointerEventKind;
use smithay_client_toolkit::seat::pointer::PointerHandler;
use smithay_client_toolkit::seat::pointer::ThemeSpec;
use smithay_client_toolkit::seat::pointer::ThemedPointer;
use smithay_client_toolkit::seat::Capability;
use smithay_client_toolkit::seat::SeatHandler;
use smithay_client_toolkit::seat::SeatState;
use smithay_client_toolkit::shell::xdg::popup::Popup;
use smithay_client_toolkit::shell::xdg::popup::PopupConfigure;
use smithay_client_toolkit::shell::xdg::popup::PopupHandler;
use smithay_client_toolkit::shell::xdg::window::DecorationMode;
use smithay_client_toolkit::shell::xdg::window::Window;
use smithay_client_toolkit::shell::xdg::window::WindowConfigure;
use smithay_client_toolkit::shell::xdg::window::WindowDecorations;
use smithay_client_toolkit::shell::xdg::window::WindowHandler;
use smithay_client_toolkit::shell::xdg::XdgPositioner;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shell::xdg::XdgSurface;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shm::slot::Buffer;
use smithay_client_toolkit::shm::slot::SlotPool;
use smithay_client_toolkit::shm::Shm;
use smithay_client_toolkit::shm::ShmHandler;
use smithay_client_toolkit::subcompositor::SubcompositorState;
use tracing::Span;
use x11rb::protocol::xproto::Rectangle as X11Rectangle;

use crate::args;
use crate::buffer_pointer::BufferPointer;
use crate::client::proto_conv::FromSctk;
use crate::client::proto_conv::IntoSctk;
use crate::client::xdg_dialog::HostXdgDialog;
use crate::client::xdg_dialog::HostXdgWmDialog;
use crate::client::xdg_dialog::XdgDialogAction;
use crate::client::xdg_dialog::plan_xdg_dialog_update;
use crate::client_utils::FrameDamage;
use crate::client_utils::SeatObject;
use crate::client_utils::SwapchainStep;
use crate::client_utils::advance_two_slot_swapchain;
use crate::client_utils::combine_band_history;
use crate::compositor_utils;
use crate::filtering;
use crate::pipe_pump;
use crate::prelude::*;
use crate::serialization;
use crate::serialization::framing::RowBand;
use crate::serialization::geometry::Point;
use crate::serialization::geometry::Rectangle as SerRectangle;
use crate::serialization::wayland::AxisScroll;
use crate::serialization::wayland::AxisSource;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::KeyState;
use crate::serialization::wayland::OutputInfo;
use crate::serialization::wayland::RawModifiers as SerRawModifiers;
use crate::serialization::xdg_shell::DialogHint;
use crate::server::proto_conv::FromSmithay;
use crate::server::proto_conv::IntoSmithay;
use crate::server::proto_conv::TryFromSmithay;
use crate::xwayland_xdg_shell::MAX_WAYLAND_METADATA_BYTES;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::XWaylandSurface;
use crate::xwayland_xdg_shell::compositor::DecorationBehavior;
use crate::xwayland_xdg_shell::compositor::X11ParentForPopup;
use crate::xwayland_xdg_shell::compositor::clear_seat_focus_and_selection;
use crate::xwayland_xdg_shell::compositor::focus_seat_with_selection;
use crate::xwayland_xdg_shell::compositor::popup_parent_origin;
use crate::xwayland_xdg_shell::decoration::MotifDecorationPolicy;
use crate::xwayland_xdg_shell::decoration::handle_window_frame_pointer_event;
use crate::xwayland_xdg_shell::decoration::should_decorate_toplevel;
use crate::xwayland_xdg_shell::dmabuf::OuterDmabufManager;
use crate::xwayland_xdg_shell::dmabuf::OuterSyncobjManager;
use crate::xwayland_xdg_shell::dnd::XWaylandDndState;
use crate::xwayland_xdg_shell::dnd::XWaylandPointerFocus;
use crate::xwayland_xdg_shell::dnd::should_suppress_leave_button_release;
use crate::xwayland_xdg_shell::dnd::surface_accepts_input;
use crate::xwayland_xdg_shell::input_proxies::BoundedSerialMap;
use crate::xwayland_xdg_shell::input_proxies::OuterPointerConstraintsManager;
use crate::xwayland_xdg_shell::input_proxies::OuterPointerWarpManager;
use crate::xwayland_xdg_shell::input_proxies::OuterRelativePointer;
use crate::xwayland_xdg_shell::input_proxies::OuterRelativePointerManager;
use crate::xwayland_xdg_shell::input_proxies::OuterTouch;
use crate::xwayland_xdg_shell::input_proxies::TouchSlotMapper;
use crate::xwayland_xdg_shell::keyboard_grab::OuterKeyboardShortcutsInhibitManager;
use crate::xwayland_xdg_shell::latin1_to_utf8;
use crate::xwayland_xdg_shell::reconnect::InitialOuterSyncData;
use crate::xwayland_xdg_shell::reconnect::RetainedBuffer;
use crate::xwayland_xdg_shell::sanitize_wayland_mimes;
use crate::xwayland_xdg_shell::sanitize_wayland_string;
use crate::xwayland_xdg_shell::scaling::OuterFractionalScaleManager;
use crate::xwayland_xdg_shell::scaling::OuterViewporter;
use crate::xwayland_xdg_shell::shape::apply_bounding_shape_mask;
use crate::xwayland_xdg_shell::tablet::OuterTabletManager;
use crate::xwayland_xdg_shell::truncate_frame_title;
use crate::xwayland_xdg_shell::window_extras::OuterAlphaModifierManager;
use crate::xwayland_xdg_shell::window_extras::OuterCursorShapeDevice;
use crate::xwayland_xdg_shell::window_extras::OuterCursorShapeManager;
use crate::xwayland_xdg_shell::window_extras::OuterToplevelIcon;
use crate::xwayland_xdg_shell::window_extras::OuterToplevelIconManager;
use crate::xwayland_xdg_shell::window_extras::OuterXdgActivation;
use crate::xwayland_xdg_shell::x11_root_geometry;
use crate::xwayland_xdg_shell::x11_surface_dialog_hint;
use crate::xwayland_xdg_shell::xsurface_from_client_surface;

const DEFAULT_WINDOW_SIZE: (NonZeroU32, NonZeroU32) = (
    NonZeroU32::new(512).expect("default window width must be non-zero"),
    NonZeroU32::new(256).expect("default window height must be non-zero"),
);

fn positive_size(width: i32, height: i32) -> Option<(NonZeroU32, NonZeroU32)> {
    Some((
        NonZeroU32::new(u32::try_from(width).ok()?)?,
        NonZeroU32::new(u32::try_from(height).ok()?)?,
    ))
}

/// Resolves the inner (client-content) size for an X11 toplevel configure.
///
/// Priority order:
/// 1. Host `configure.new_size` (subtracting CSD frame borders when decorated,
///    handling both full and single-axis configures, clamping to `>= 1`).
/// 2. Committed `buffer_metadata` dimensions when positive.
/// 3. `x11_root_geometry(x11_surface).size` when positive (avoids squashing newly
///    mapped X11 windows to [`DEFAULT_WINDOW_SIZE`] when the initial host
///    `configure(0, 0)` arrives before the first Xwayland buffer commit).
/// 4. [`DEFAULT_WINDOW_SIZE`] (`512x256`), logging a warning only when falling
///    all the way through to the default.
pub(crate) fn resolve_toplevel_inner_size(
    configure_size: (Option<NonZeroU32>, Option<NonZeroU32>),
    buffer_size: Option<(i32, i32)>,
    x11_geometry_size: (i32, i32),
    subtract_borders: impl FnOnce(NonZeroU32, NonZeroU32) -> (Option<NonZeroU32>, Option<NonZeroU32>),
) -> (NonZeroU32, NonZeroU32) {
    let fallback_inner_size = || {
        buffer_size
            .and_then(|(w, h)| positive_size(w, h))
            .or_else(|| positive_size(x11_geometry_size.0, x11_geometry_size.1))
            .unwrap_or_else(|| {
                warn!(
                    ?buffer_size,
                    ?x11_geometry_size,
                    "Unable to determine window size from configure, buffer_metadata, or X11 geometry; using default size: {:?}",
                    DEFAULT_WINDOW_SIZE
                );
                DEFAULT_WINDOW_SIZE
            })
    };

    match configure_size {
        (Some(w), Some(h)) => {
            let (inner_w, inner_h) = subtract_borders(w, h);
            (
                inner_w.unwrap_or(NonZeroU32::MIN),
                inner_h.unwrap_or(NonZeroU32::MIN),
            )
        },
        (Some(w), None) => {
            let (_, fallback_h) = fallback_inner_size();
            let (inner_w, _) = subtract_borders(w, fallback_h);
            (inner_w.unwrap_or(NonZeroU32::MIN), fallback_h)
        },
        (None, Some(h)) => {
            let (fallback_w, _) = fallback_inner_size();
            let (_, inner_h) = subtract_borders(fallback_w, h);
            (fallback_w, inner_h.unwrap_or(NonZeroU32::MIN))
        },
        (None, None) => fallback_inner_size(),
    }
}

/// Buffered `wl_pointer.enter` for an `xdg_popup` surface, held until the first
/// `Motion` or `Press` so compositors emitting immediate enter on popup map do
/// not trip GTK2/3's menu-autoclose heuristic.
#[derive(Debug, Clone)]
pub(crate) struct PendingPopupEnter {
    pub(crate) surface_id: ObjectId,
    pub(crate) serial: u32,
    pub(crate) position: (f64, f64),
}

pub(crate) const POPUP_CONSTRAINT_ADJUSTMENT: ConstraintAdjustment =
    ConstraintAdjustment::SlideX.union(ConstraintAdjustment::SlideY);

/// Translates an X11 popup top-left coordinate into an `xdg_positioner` anchor
/// coordinate relative to the parent's `xdg_surface` window geometry.
pub(crate) fn popup_anchor_point(
    popup_x11_loc: Point<i32>,
    parent_x11_loc: Point<i32>,
    parent_frame_offset: Point<i32>,
) -> Point<i32> {
    (
        popup_x11_loc.x - parent_x11_loc.x + parent_frame_offset.x,
        popup_x11_loc.y - parent_x11_loc.y + parent_frame_offset.y,
    )
        .into()
}

/// Inverse of [`popup_anchor_point`]: translates a parent-window-geometry-relative
/// `xdg_popup.configure` position back to X11 root coordinates.
pub(crate) fn popup_configure_to_x11_loc(
    configure_pos: (i32, i32),
    parent_x11_loc: Point<i32>,
    parent_frame_offset: Point<i32>,
) -> Point<i32> {
    (
        parent_x11_loc.x - parent_frame_offset.x + configure_pos.0,
        parent_x11_loc.y - parent_frame_offset.y + configure_pos.1,
    )
        .into()
}

/// Converts a surface-local Wayland pointer position into global X11 root
/// coordinates so Smithay's `ClickGrab` keeps pointer coordinates aligned when
/// dragging from a parent window onto an override-redirect popup.
pub(crate) fn pointer_global_location(
    surface_loc: SmithayPoint<i32, Logical>,
    position: (f64, f64),
) -> SmithayPoint<f64, Logical> {
    (
        f64::from(surface_loc.x) + position.0,
        f64::from(surface_loc.y) + position.1,
    )
        .into()
}

/// Returns whether entering an X11 surface should call `X11Wm::raise_window`.
///
/// Override-redirect popups must never be pushed into `_NET_CLIENT_LIST_STACKING`,
/// and a parent with mapped child popups must not be raised above its own open
/// popup menus.
pub(crate) fn should_raise_window_on_enter(
    is_override_redirect: bool,
    has_mapped_popup_children: bool,
) -> bool {
    !is_override_redirect && !has_mapped_popup_children
}

fn configure_popup_positioner(
    xdg_shell_state: &XdgShell,
    geometry: Rectangle<i32, Logical>,
    parent_x11_loc: Point<i32>,
    parent_frame_offset: Point<i32>,
) -> Result<XdgPositioner> {
    let positioner = XdgPositioner::new(xdg_shell_state).location(loc!())?;
    positioner.set_size(geometry.size.w.max(1), geometry.size.h.max(1));
    let anchor = popup_anchor_point(
        Point::from_smithay(geometry.loc),
        parent_x11_loc,
        parent_frame_offset,
    );
    positioner.set_anchor_rect(anchor.x, anchor.y, 1, 1);
    positioner.set_anchor(Anchor::TopLeft);
    positioner.set_gravity(Gravity::BottomRight);
    // Allow sliding/flipping at screen edges without resizing override-redirect
    // X11 popups, which cannot be resized by the window manager.
    positioner.set_constraint_adjustment(POPUP_CONSTRAINT_ADJUSTMENT);
    if positioner.version() >= xdg_positioner::REQ_SET_REACTIVE_SINCE {
        positioner.set_reactive();
    }
    Ok(positioner)
}

/// Validates `_GTK_FRAME_EXTENTS` (`left, right, top, bottom`) against a
/// surface of logical dimensions `(width, height)`, returning `(0, 0, 0, 0)`
/// whenever the extents are non-positive or would reduce the visible window
/// geometry width or height below 1 pixel.
pub(crate) fn validated_gtk_frame_extents(
    left: i32,
    right: i32,
    top: i32,
    bottom: i32,
    width: i32,
    height: i32,
) -> (i32, i32, i32, i32) {
    let l = left.max(0);
    let r = right.max(0);
    let t = top.max(0);
    let b = bottom.max(0);
    if width <= 0 || height <= 0 || l.saturating_add(r) >= width || t.saturating_add(b) >= height {
        return (0, 0, 0, 0);
    }
    (l, r, t, b)
}

/// Adjusts sanitized `xdg_toplevel` `min_size`/`max_size` bounds by an outer
/// border delta `(dx, dy)` (positive when adding `AdwaitaFrame` borders,
/// negative when subtracting `_GTK_FRAME_EXTENTS` shadow insets), preserving
/// `0` as "unconstrained" and clamping adjusted positive axes to `>= 1`.
pub(crate) fn adjust_xdg_size_hints_delta(
    min_size: Option<(u32, u32)>,
    max_size: Option<(u32, u32)>,
    dx: i32,
    dy: i32,
) -> (Option<(u32, u32)>, Option<(u32, u32)>) {
    let shift = |v: u32, delta: i32| -> u32 {
        if v == 0 {
            0
        } else if delta >= 0 {
            v.saturating_add(delta as u32)
        } else {
            v.saturating_sub(delta.unsigned_abs()).max(1)
        }
    };
    let min = min_size.map(|(w, h)| (shift(w, dx), shift(h, dy)));
    let (min_w, min_h) = min.unwrap_or((0, 0));
    let max = max_size.map(|(w, h)| {
        let mut mw = shift(w, dx);
        let mut mh = shift(h, dy);
        if mw > 0 && mw < min_w {
            mw = min_w;
        }
        if mh > 0 && mh < min_h {
            mh = min_h;
        }
        (mw, mh)
    });
    (min, max)
}

/// Returns whether an X11 popup should request an explicit `xdg_popup.grab`
/// when created with an active implicit-grab serial. Passive/non-interactive
/// windows (tooltips, drag icons, notifications) must never grab input.
pub(crate) fn should_grab_popup(window_type: Option<WmWindowType>) -> bool {
    !matches!(
        window_type,
        Some(WmWindowType::Tooltip | WmWindowType::Dnd | WmWindowType::Notification)
    )
}

pub(crate) fn normalize_mime_set(mimes: &[String]) -> HashSet<String> {
    mimes.iter().cloned().collect()
}

/// Returns `true` when an incoming outer `wl_data_device.selection` offer is
/// the compositor echoing back our own currently active (uncancelled) source.
pub(crate) fn is_own_selection_echo(
    has_active_source: bool,
    own_mimes: Option<&HashSet<String>>,
    offered_mimes: &[String],
) -> bool {
    let Some(own_mimes) = own_mimes else {
        return false;
    };
    has_active_source
        && offered_mimes.len() >= own_mimes.len()
        && normalize_mime_set(offered_mimes) == *own_mimes
}

/// Prepares a host selection offer's MIME list for forwarding to `X11Wm`,
/// sanitizing entries and appending legacy `STRING` whenever UTF-8 or plain
/// text is offered so older X11 clients (`xterm`, `xclip -o`, Tk) can paste.
pub(crate) fn outer_offer_mimes_for_x11(offered_mimes: &[String]) -> Vec<String> {
    let mut mimes = sanitize_wayland_mimes(offered_mimes.iter().map(String::as_str));
    let has_string = mimes.iter().any(|m| m == "STRING");
    let has_plain_text = mimes
        .iter()
        .any(|m| m == "text/plain;charset=utf-8" || m == "text/plain");
    if has_plain_text && !has_string {
        mimes.push("STRING".to_string());
    }
    mimes
}

/// Determines which `xdg-decoration` mode to request from the host Wayland
/// compositor for a toplevel window.
///
/// Under `Auto`, X11 windows that disable titlebar/frame decorations via
/// `_MOTIF_WM_HINTS` (`!policy.wants_wm_decorations`) request
/// `DecorationMode::Client` so SSD compositors don't add chrome, while
/// decorated X11 windows request `DecorationMode::Server` and fall back to
/// `AdwaitaFrame` if the host configures `Client`.
pub(crate) fn desired_decoration_mode(
    behavior: DecorationBehavior,
    policy: MotifDecorationPolicy,
) -> DecorationMode {
    match behavior {
        DecorationBehavior::Auto if policy.wants_wm_decorations => DecorationMode::Server,
        DecorationBehavior::Auto
        | DecorationBehavior::AlwaysEnabled
        | DecorationBehavior::AlwaysDisabled => DecorationMode::Client,
    }
}

pub(crate) fn window_decorations_for_mode(mode: DecorationMode) -> WindowDecorations {
    match mode {
        DecorationMode::Client => WindowDecorations::RequestClient,
        DecorationMode::Server => WindowDecorations::RequestServer,
    }
}

/// Sanitizes X11 `WM_NORMAL_HINTS` min/max sizes for `xdg_toplevel.set_min_size`
/// / `set_max_size`: clamps negatives to `0` and ensures a non-zero max bound is
/// never smaller than the corresponding min bound (which is an xdg-shell
/// protocol error).
pub(crate) fn sanitize_xdg_size_hints(
    min_size: Option<(i32, i32)>,
    max_size: Option<(i32, i32)>,
) -> (Option<(u32, u32)>, Option<(u32, u32)>) {
    let min = min_size.map(|(w, h)| (w.max(0) as u32, h.max(0) as u32));
    let (min_w, min_h) = min.unwrap_or((0, 0));
    let max = max_size.map(|(w, h)| {
        let mut mw = w.max(0) as u32;
        let mut mh = h.max(0) as u32;
        if mw > 0 && mw < min_w {
            mw = min_w;
        }
        if mh > 0 && mh < min_h {
            mh = min_h;
        }
        (mw, mh)
    });
    (min, max)
}

pub(crate) fn is_active_source<S, W>(
    active: Option<&S>,
    source: &W,
    inner: impl FnOnce(&S) -> &W,
) -> bool
where
    W: PartialEq,
{
    active.is_some_and(|active| inner(active) == source)
}

pub(crate) fn clear_if_active_source<S, W>(
    active: &mut Option<S>,
    source: &W,
    inner: impl FnOnce(&S) -> &W,
) -> bool
where
    W: PartialEq,
{
    if is_active_source(active.as_ref(), source, inner) {
        *active = None;
        true
    } else {
        false
    }
}

#[derive(Debug)]
pub struct XwaylandClientState {
    pub qh: QueueHandle<WprsState>,
    pub(crate) conn: Connection,

    // Declared ahead of `keyboard_shortcuts_inhibit_manager`,
    // `data_device_manager_state`, `seat_state`, and `seat_objects` so outer
    // DnD and selection (`wl_data_source` / `wl_data_offer`) proxies drop
    // strictly before outer manager `destroy()`, `wl_data_device.release()`,
    // and `wl_seat.release()`.
    pub(crate) dnd: XWaylandDndState,
    pub(crate) selection_offer: Option<SelectionOffer>,
    pub(crate) selection_source: Option<CopyPasteSource>,
    pub(crate) selection_source_mimes: Option<HashSet<String>>,
    pub(crate) primary_selection_offer: Option<PrimarySelectionOffer>,
    pub(crate) primary_selection_source: Option<PrimarySelectionSource>,
    pub(crate) primary_selection_source_mimes: Option<HashSet<String>>,
    // Per-pointer child proxies declared ahead of their manager globals and
    // `seat_objects` / `seat_state` so they destroy before parents.
    pub(crate) relative_pointer_proxies: HashMap<ClientObjectId, OuterRelativePointer>,
    pub(crate) cursor_shape_devices: HashMap<ClientObjectId, OuterCursorShapeDevice>,
    pub(crate) keyboard_shortcuts_inhibit_manager: Option<OuterKeyboardShortcutsInhibitManager>,
    pub(crate) pointer_constraints_manager: Option<OuterPointerConstraintsManager>,
    pub(crate) relative_pointer_manager: Option<OuterRelativePointerManager>,
    pub(crate) pointer_warp_manager: Option<OuterPointerWarpManager>,
    pub(crate) tablet_manager: Option<OuterTabletManager>,
    pub(crate) xdg_activation: Option<OuterXdgActivation>,
    pub(crate) toplevel_icon_manager: Option<OuterToplevelIconManager>,
    pub(crate) alpha_modifier_manager: Option<OuterAlphaModifierManager>,
    pub(crate) cursor_shape_manager: Option<OuterCursorShapeManager>,
    pub(crate) viewporter: Option<OuterViewporter>,
    pub(crate) fractional_scale_manager: Option<OuterFractionalScaleManager>,
    pub(crate) dmabuf_manager: Option<OuterDmabufManager>,
    pub(crate) syncobj_manager: Option<OuterSyncobjManager>,
    pub(crate) xdg_dialog_manager: Option<HostXdgWmDialog>,
    pub registry_state: RegistryState,
    pub seat_state: SeatState,
    pub output_state: OutputState,
    pub compositor_state: Arc<CompositorState>,
    pub subcompositor_state: Arc<SubcompositorState>,
    pub shm_state: Shm,
    pub xdg_shell_state: XdgShell,
    pub frame_theme: ColorTheme,

    pub(crate) data_device_manager_state: DataDeviceManagerState,
    pub(crate) primary_selection_manager_state: Option<PrimarySelectionManagerState>,

    pub exit: bool,
    pub pool: Option<SlotPool>,

    pub last_enter_serial: u32,
    pub(crate) last_implicit_grab_serial: u32,
    pub(crate) last_implicit_grab_seat: Option<WlSeat>,
    pub(crate) last_pointer_press: Option<(WlSeat, u32)>,
    pub(crate) last_pointer_press_surface: Option<ObjectId>,
    pub(crate) last_pointer_surface: Option<ObjectId>,
    pub(crate) last_keyboard_surface: Option<ObjectId>,
    pub(crate) pending_popup_enter: Option<PendingPopupEnter>,
    pub(crate) touch_slots: TouchSlotMapper<ClientObjectId, ObjectId>,
    pub(crate) pointer_enter_serials: BoundedSerialMap<ClientObjectId>,
    pub(crate) entered_outer_pointer: Option<(ClientObjectId, bool)>,

    pub(crate) seat_objects: Vec<SeatObject<ThemedPointer, (), (), OuterTouch>>,
    pub(crate) cursor_icon: Option<CursorIcon>,
}

impl XwaylandClientState {
    pub fn new(
        globals: &GlobalList,
        qh: QueueHandle<WprsState>,
        conn: Connection,
        event_loop_handle: &LoopHandle<'static, WprsState>,
        registration_tokens: &mut Vec<RegistrationToken>,
    ) -> Result<Self> {
        let shm_state = Shm::bind(globals, &qh).context(loc!(), "wl_shm is not available")?;
        let pool =
            Some(SlotPool::new(256 * 1024, &shm_state).context(loc!(), "failed to create pool")?);
        let compositor_state = Arc::new(
            CompositorState::bind(globals, &qh)
                .context(loc!(), "wl_compositor is not available")?,
        );
        let subcompositor_state = Arc::new(
            SubcompositorState::bind(compositor_state.wl_compositor().clone(), globals, &qh)
                .context(loc!(), "wl_subcompositor is not available")?,
        );
        let xdg_shell_state =
            XdgShell::bind(globals, &qh).context(loc!(), "xdg shell is not available")?;
        let xdg_dialog_manager = HostXdgWmDialog::bind(globals, &xdg_shell_state, &qh);
        // Resolve the Adwaita color scheme once per outer Wayland session so
        // creating windows never re-queries the desktop portal over D-Bus.
        // Unit tests use a deterministic theme without spawning `dbus-send`.
        #[cfg(not(test))]
        let frame_theme = ColorTheme::auto();
        #[cfg(test)]
        let frame_theme = ColorTheme::light();
        let data_device_manager_state = DataDeviceManagerState::bind(globals, &qh)
            .context(loc!(), "data device manager is not available")?;
        let primary_selection_manager_state = match PrimarySelectionManagerState::bind(globals, &qh)
        {
            Ok(state) => Some(state),
            Err(err) => {
                info!("Primary selection manager is not available: {err}.");
                None
            },
        };
        let keyboard_shortcuts_inhibit_manager =
            OuterKeyboardShortcutsInhibitManager::bind(globals, &qh);
        let pointer_constraints_manager = OuterPointerConstraintsManager::bind(globals, &qh);
        let relative_pointer_manager = OuterRelativePointerManager::bind(globals, &qh);
        let pointer_warp_manager = OuterPointerWarpManager::bind(globals, &qh);
        let tablet_manager = OuterTabletManager::bind(globals, &qh);
        let xdg_activation = OuterXdgActivation::bind(globals, &qh);
        let toplevel_icon_manager = OuterToplevelIconManager::bind(globals, &qh);
        let alpha_modifier_manager = OuterAlphaModifierManager::bind(globals, &qh);
        let cursor_shape_manager = OuterCursorShapeManager::bind(globals, &qh);
        let viewporter = OuterViewporter::bind(globals, &qh);
        let fractional_scale_manager = OuterFractionalScaleManager::bind(globals, &qh);
        let dmabuf_manager = OuterDmabufManager::bind(globals, &qh);
        let syncobj_manager = OuterSyncobjManager::bind(globals, &qh);
        let registry_state = RegistryState::new(globals);
        let seat_state = SeatState::new(globals, &qh);
        let output_state = OutputState::new(globals, &qh);
        // Register the DnD calloop source last so any earlier global bind
        // failure returns without leaving registered tokens behind.
        let dnd = XWaylandDndState::new(event_loop_handle, registration_tokens).location(loc!())?;

        Ok(Self {
            qh,
            conn,
            dnd,
            selection_offer: None,
            selection_source: None,
            selection_source_mimes: None,
            primary_selection_offer: None,
            primary_selection_source: None,
            primary_selection_source_mimes: None,
            relative_pointer_proxies: HashMap::new(),
            cursor_shape_devices: HashMap::new(),
            keyboard_shortcuts_inhibit_manager,
            pointer_constraints_manager,
            relative_pointer_manager,
            pointer_warp_manager,
            tablet_manager,
            xdg_activation,
            toplevel_icon_manager,
            alpha_modifier_manager,
            cursor_shape_manager,
            viewporter,
            fractional_scale_manager,
            dmabuf_manager,
            syncobj_manager,
            xdg_dialog_manager,
            registry_state,
            seat_state,
            output_state,
            compositor_state,
            subcompositor_state,
            shm_state,
            xdg_shell_state,
            frame_theme,
            data_device_manager_state,
            primary_selection_manager_state,

            exit: false,
            pool,

            last_enter_serial: 0,
            last_implicit_grab_serial: 0,
            last_implicit_grab_seat: None,
            last_pointer_press: None,
            last_pointer_press_surface: None,
            last_pointer_surface: None,
            last_keyboard_surface: None,
            pending_popup_enter: None,
            touch_slots: TouchSlotMapper::default(),
            pointer_enter_serials: BoundedSerialMap::default(),
            entered_outer_pointer: None,

            seat_objects: Vec::new(),
            cursor_icon: None,
        })
    }

    pub(crate) fn selection_seat(&self) -> Option<&SeatObject<ThemedPointer, (), (), OuterTouch>> {
        if let Some(target) = &self.last_implicit_grab_seat
            && let Some(seat_obj) = self.seat_objects.iter().find(|s| &s.seat == target)
        {
            return Some(seat_obj);
        }
        self.seat_objects.first()
    }

    pub(crate) fn validated_pointer_press_for_surface(
        &self,
        surface_id: &ObjectId,
    ) -> Option<(WlSeat, u32)> {
        if self.last_pointer_press_surface.as_ref() != Some(surface_id) {
            return None;
        }
        self.last_pointer_press.clone()
    }

    pub(crate) fn interactive_grab_seat_and_serial(&self) -> Option<(WlSeat, u32)> {
        if let Some((seat, serial)) = &self.last_pointer_press {
            return Some((seat.clone(), *serial));
        }
        let seat = self
            .last_implicit_grab_seat
            .clone()
            .or_else(|| self.seat_objects.first().map(|s| s.seat.clone()))?;
        Some((seat, self.last_implicit_grab_serial))
    }
}

impl CompositorHandler for WprsState {
    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn scale_factor_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &WlSurface,
        new_factor: i32,
    ) {
        self.sync_surface_outputs(surface);
        let Some(xwayland_surface) =
            xsurface_from_client_surface(&self.surface_bimap, &mut self.surfaces, surface)
        else {
            return;
        };
        if xwayland_surface.preferred_fractional_scale.is_some() {
            return;
        }
        let scale = new_factor.max(1) as f64;
        let committed_size = xwayland_surface.committed_logical_size();
        if let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role {
            let matches_committed = toplevel.frame_matches_size(committed_size);
            if let Some(frame) = toplevel.window_frame.as_mut() {
                frame.set_scaling_factor(scale);
                if toplevel.configured
                    && !frame.is_hidden()
                    && frame.is_dirty()
                    && matches_committed
                    && frame.draw()
                {
                    toplevel.local_window.wl_surface().commit();
                }
            }
        }
    }

    #[instrument(skip(self, _conn, _qh, _new_transform), level = "debug")]
    fn transform_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &WlSurface,
        _new_transform: Transform,
    ) {
        self.sync_surface_outputs(surface);
    }

    #[instrument(skip(self, conn, qh), level = "debug")]
    fn frame(&mut self, conn: &Connection, qh: &QueueHandle<Self>, surface: &WlSurface, time: u32) {
        let Some(compositor_surface_id) = self.surface_bimap.get_by_right(&surface.id()).cloned()
        else {
            return;
        };
        let bounding_rects = self
            .surfaces
            .get(&compositor_surface_id)
            .and_then(|s| s.x11_surface.as_ref())
            .and_then(|x11| {
                self.compositor_state
                    .x11_shape_mirror
                    .as_ref()?
                    .window_shape(x11.window_id())
            })
            .and_then(|(bounding, _)| bounding)
            .map(<[X11Rectangle]>::to_vec);
        let mut flushed_outer = false;
        let mut attached_dmabuf_id = None;
        let inner_wl_surface = {
            let Some(xwayland_surface) = self.surfaces.get_mut(&compositor_surface_id) else {
                return;
            };
            xwayland_surface.frame_callback_pending = false;
            if xwayland_surface.pending_frame_commit
                && xwayland_surface.ready()
                && let Some(client_state) = self.outer.as_mut().map(|outer| &mut outer.client_state)
                && let Some(pool) = client_state.pool.as_mut()
            {
                let has_free_slot = xwayland_surface
                    .buffer
                    .as_ref()
                    .is_none_or(|b| b.has_free_slot(pool));
                if has_free_slot {
                    let upload_ok = if let Some(bounding_rects) = bounding_rects.as_deref()
                        && let Some(unmasked) = xwayland_surface.unmasked_buffer.take()
                    {
                        let res =
                            xwayland_surface.update_shaped_buffer(&unmasked, bounding_rects, pool);
                        xwayland_surface.unmasked_buffer = Some(unmasked);
                        if res.is_ok() {
                            xwayland_surface.damage = FrameDamage::Full;
                        }
                        res
                    } else if let Some(retained) = xwayland_surface.retained_buffer.take() {
                        xwayland_surface.update_buffer_from_retained(retained, pool)
                    } else {
                        Ok(())
                    };
                    xwayland_surface.pending_frame_commit = false;
                    if let Err(err) = upload_ok {
                        warn!("Failed to upload coalesced XWayland frame: {err:#}");
                    } else if xwayland_surface.buffer.is_some() {
                        xwayland_surface.buffer_attached = false;
                        if let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role
                            && toplevel.configured
                            && let Some(frame) = toplevel.window_frame.as_mut()
                            && !frame.is_hidden()
                            && frame.is_dirty()
                        {
                            frame.draw();
                        }
                        let _ = xwayland_surface.sync_outer_viewport(
                            self.compositor_state.xwayland_client_scale(),
                            client_state.viewporter.as_ref(),
                            qh,
                        );
                        xwayland_surface.request_frame(qh);
                        attached_dmabuf_id = xwayland_surface
                            .try_draw_buffer(client_state.syncobj_manager.as_ref(), qh);
                        xwayland_surface.commit();
                        flushed_outer = true;
                    }
                } else {
                    xwayland_surface.request_frame(qh);
                    xwayland_surface.commit();
                    flushed_outer = true;
                }
            }
            xwayland_surface
                .x11_surface
                .as_ref()
                .and_then(X11Surface::wl_surface)
        };
        if let Some(id) = attached_dmabuf_id {
            self.dmabuf_bridge.mark_in_use(id);
        }
        if flushed_outer {
            let _ = conn.flush();
            self.on_compositor_surface_committed_pointer_constraints(&compositor_surface_id);
        }
        if let Some(wl_surface) = inner_wl_surface {
            let elapsed_ms = self.compositor_state.start_time.elapsed().as_millis() as u32;
            compositor::with_states(&wl_surface, |surface_data| {
                for callback in surface_data
                    .cached_state
                    .get::<SurfaceAttributes>()
                    .current()
                    .frame_callbacks
                    .drain(..)
                {
                    callback.done(elapsed_ms);
                }
            });
        }
    }

    fn surface_enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &WlSurface,
        _output: &WlOutput,
    ) {
        self.sync_surface_outputs(surface);
    }

    fn surface_leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &WlSurface,
        _output: &WlOutput,
    ) {
        self.sync_surface_outputs(surface);
    }
}

impl OutputHandler for WprsState {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.expect_client_state_mut().output_state
    }

    #[instrument(skip(self, conn, qh), level = "debug")]
    fn new_output(&mut self, conn: &Connection, qh: &QueueHandle<Self>, output: WlOutput) {
        let Some(output_info) = self.output_state().info(&output) else {
            return;
        };
        let output_id = output_info.id;
        self.stale_cached_output_ids.remove(&output_id);
        let local_output = self
            .compositor_state
            .new_output(OutputInfo::from_sctk(output_info));
        self.enter_surfaces_on_output(output_id, &local_output);
        if !self.stale_cached_output_ids.is_empty()
            && let Some(outer) = self.outer.as_mut()
            && outer.initial_sync_done
            && !outer.pending_output_prune_sync
        {
            outer.pending_output_prune_sync = true;
            let session_id = outer.session_id;
            let _prune_sync = conn.display().sync(qh, InitialOuterSyncData { session_id });
            let _ = conn.flush();
        }
        self.sync_x11_outputs_metadata();
        self.recompute_xwayland_client_scale();
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn update_output(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, output: WlOutput) {
        let Some(output_info) = self.output_state().info(&output) else {
            return;
        };
        self.compositor_state
            .update_output(OutputInfo::from_sctk(output_info));
        self.sync_x11_outputs_metadata();
        self.recompute_xwayland_client_scale();
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn output_destroyed(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, output: WlOutput) {
        let Some(output_info) = self.output_state().info(&output) else {
            return;
        };
        let output_id = output_info.id;
        let removed = self
            .compositor_state
            .destroy_output(OutputInfo::from_sctk(output_info));
        self.remove_output_from_surfaces(output_id, removed.as_ref());
        self.sync_x11_outputs_metadata();
        self.recompute_xwayland_client_scale();
    }
}

impl WindowHandler for WprsState {
    fn request_close(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, window: &Window) {
        let Some(compositor_surface_id) =
            self.surface_bimap.get_by_right(&window.wl_surface().id())
        else {
            return;
        };
        let Some(xwayland_surface) = self.surfaces.get(compositor_surface_id) else {
            return;
        };
        let Some(x11_surface) = xwayland_surface.x11_surface.as_ref() else {
            return;
        };
        x11_surface.close().log_and_ignore(loc!());
    }

    #[instrument(skip(self, _conn, _qh, _serial), level = "debug")]
    fn configure(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        window: &Window,
        configure: WindowConfigure,
        _serial: u32,
    ) {
        let Some(compositor_surface_id) =
            self.surface_bimap.get_by_right(&window.wl_surface().id())
        else {
            warn!("Received configure for already-destroyed window {window:?}.");
            return;
        };

        let output_rects = self.compositor_state.output_logical_rects();
        let maximized_or_fullscreen = configure.is_maximized() || configure.is_fullscreen();
        let client_state = &self
            .outer
            .as_ref()
            .expect("Outer Wayland callback invoked while detached.")
            .client_state;
        let xwayland_surface = self.surfaces.get_mut(compositor_surface_id).unwrap();
        let logical_buffer_size = xwayland_surface.logical_buffer_dims();
        let committed_size = xwayland_surface.committed_logical_size();
        let surface_output_ids = &xwayland_surface.output_ids;

        let preferred_fractional_scale = xwayland_surface.preferred_fractional_scale;
        let xdg_toplevel = match &mut xwayland_surface.role {
            Some(Role::XdgToplevel(xdg_toplevel)) => xdg_toplevel,
            _ => unreachable!(
                "expected role xdg_toplevel, found role {:?}",
                &xwayland_surface.role
            ),
        };
        let x11_surface = &xwayland_surface.x11_surface.as_ref().unwrap();

        x11_surface
            .set_maximized(configure.is_maximized())
            .log_and_ignore(loc!());
        x11_surface
            .set_fullscreen(configure.is_fullscreen())
            .log_and_ignore(loc!());

        xdg_toplevel.last_configure = Some(configure.clone());
        let motif_policy = MotifDecorationPolicy::for_x11_surface(x11_surface);
        xdg_toplevel.sync_decoration_mode(motif_policy);

        let target_size = xdg_toplevel.apply_decoration(
            x11_surface,
            Some(&configure),
            logical_buffer_size,
            committed_size,
            client_state,
            |w, h| {
                crate::xwayland_xdg_shell::compositor::compute_toplevel_x11_location(
                    &output_rects,
                    surface_output_ids,
                    (w, h),
                    maximized_or_fullscreen,
                )
            },
        );
        let size_unchanged = match &target_size {
            Ok(size) => committed_size == Some(*size),
            Err(_) => false,
        };
        target_size.log_and_ignore(loc!());

        if let Some(frame) = xdg_toplevel.window_frame.as_mut() {
            if let Some(pref_scale) = preferred_fractional_scale {
                frame.set_scaling_factor(pref_scale);
            }
            if !frame.is_hidden() && frame.is_dirty() {
                frame.draw();
            }
        }

        // The code below commits the buffer we received but couldn't attach
        // because we hadn't received our initial configure. In the normal
        // configure case, if the inner size changed we wait for Xwayland to
        // repaint and commit the resized buffer atomically with synced frame
        // subsurfaces; when the inner size is unchanged on a mapped toplevel
        // (e.g., focus, state, capability, or decoration-only configure), commit
        // the parent surface immediately so synced frame updates, window
        // geometry, and `ack_configure` apply without waiting on an X11 repaint
        // or pinning old frame buffers.
        let compositor_surface_id = compositor_surface_id.clone();
        if xdg_toplevel.configured {
            if size_unchanged {
                xdg_toplevel.local_window.wl_surface().commit();
                self.on_compositor_surface_committed_pointer_constraints(&compositor_surface_id);
            }
            return;
        }

        xdg_toplevel.configured = true;
        let _ = xwayland_surface.sync_outer_viewport(
            self.compositor_state.xwayland_client_scale(),
            client_state.viewporter.as_ref(),
            &client_state.qh,
        );
        let (committed, dmabuf_id) =
            xwayland_surface.commit_buffer(client_state.syncobj_manager.as_ref(), &client_state.qh);
        if let Some(id) = dmabuf_id {
            self.dmabuf_bridge.mark_in_use(id);
        }
        if committed {
            self.on_compositor_surface_committed_pointer_constraints(&compositor_surface_id);
        }
    }
}

impl PopupHandler for WprsState {
    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn configure(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        popup: &Popup,
        configure: PopupConfigure,
    ) {
        let Some(compositor_surface_id) = self
            .surface_bimap
            .get_by_right(&popup.wl_surface().id())
            .cloned()
        else {
            warn!("Received configure for already-destroyed popup {popup:?}.");
            return;
        };

        let parent_origin = self
            .surfaces
            .get(&compositor_surface_id)
            .and_then(|s| match &s.role {
                Some(Role::XdgPopup(xdg_popup)) => {
                    popup_parent_origin(&self.surfaces, &xdg_popup.parent)
                },
                _ => None,
            });

        let Some(xwayland_surface) = self.surfaces.get_mut(&compositor_surface_id) else {
            return;
        };

        let x11_surface = log_and_return!(xwayland_surface.get_x11_surface()).clone();
        let configured_loc = match parent_origin {
            Some((parent_x11_loc, parent_frame_offset)) => {
                popup_configure_to_x11_loc(configure.position, parent_x11_loc, parent_frame_offset)
            },
            None => configure.position.into(),
        };
        let (is_echo, current_last_geometry) = match &xwayland_surface.role {
            Some(Role::XdgPopup(xdg_popup)) => {
                let echo = configure.position == xdg_popup.requested_anchor_pos
                    && (configure.width, configure.height)
                        == (
                            xdg_popup.last_geometry.size.w.max(1),
                            xdg_popup.last_geometry.size.h.max(1),
                        );
                (echo, xdg_popup.last_geometry)
            },
            _ => unreachable!(
                "expected role xdg_popup, found role {:?}",
                &xwayland_surface.role
            ),
        };
        // Preserve exact X11 popup geometry on echoed configures (avoiding
        // off-by-one coordinate echoes at fractional scales) and pass `None`
        // for override-redirect windows (which Smithay refuses to move).
        let geo = if x11_surface.is_override_redirect() || is_echo {
            None
        } else {
            let width = if configure.width > 0 {
                configure.width
            } else {
                current_last_geometry.size.w.max(1)
            };
            let height = if configure.height > 0 {
                configure.height
            } else {
                current_last_geometry.size.h.max(1)
            };
            Some(Rectangle::new(
                configured_loc.into_smithay(),
                (width, height).into(),
            ))
        };

        x11_surface.configure(geo).log_and_ignore(loc!());

        let xdg_popup = match &mut xwayland_surface.role {
            Some(Role::XdgPopup(xdg_popup)) => xdg_popup,
            _ => unreachable!(
                "expected role xdg_popup, found role {:?}",
                &xwayland_surface.role
            ),
        };
        if x11_surface.is_override_redirect() {
            xdg_popup.configured_x11_loc = configured_loc;
        } else if let Some(geo) = geo {
            xdg_popup.last_geometry = geo;
            xdg_popup.configured_x11_loc = Point::from_smithay(geo.loc);
        }

        // The code below commits the buffer we received but couldn't attach
        // because we hadn't received our initial commit. In the normal
        // configure case, the above code will have sent some X11 configure
        // events and the xwayland can commit in response if so desires.
        if xdg_popup.configured {
            return;
        }

        xdg_popup.configured = true;

        let outer = self
            .outer
            .as_ref()
            .expect("Outer Wayland callback invoked while detached.");
        let _ = xwayland_surface.sync_outer_viewport(
            self.compositor_state.xwayland_client_scale(),
            outer.client_state.viewporter.as_ref(),
            &outer.client_state.qh,
        );
        let (committed, dmabuf_id) = xwayland_surface.commit_buffer(
            outer.client_state.syncobj_manager.as_ref(),
            &outer.client_state.qh,
        );
        if let Some(id) = dmabuf_id {
            self.dmabuf_bridge.mark_in_use(id);
        }
        if committed {
            self.on_compositor_surface_committed_pointer_constraints(&compositor_surface_id);
        }
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn done(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, popup: &Popup) {
        let Some(compositor_surface_id) = self
            .surface_bimap
            .get_by_right(&popup.wl_surface().id())
            .cloned()
        else {
            return;
        };
        let keep_live_or = self
            .surfaces
            .get(&compositor_surface_id)
            .and_then(|s| s.x11_surface.as_ref())
            .is_some_and(|x11| x11.is_override_redirect() && x11.alive());
        if keep_live_or {
            self.detach_outer_popup_role(&compositor_surface_id);
            return;
        }
        if let Some(x11_surface) = self
            .surfaces
            .get(&compositor_surface_id)
            .and_then(|s| s.x11_surface.as_ref())
            && !x11_surface.is_override_redirect()
        {
            x11_surface.close().log_and_ignore(loc!());
        }
        self.remove_surface(&compositor_surface_id);
    }
}

impl SeatHandler for WprsState {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.expect_client_state_mut().seat_state
    }

    fn new_seat(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _seat: WlSeat) {
        self.materialize_all_outer_keyboard_shortcuts_inhibitors();
        self.on_outer_seat_added_tablet();
    }

    fn new_capability(
        &mut self,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
        seat: WlSeat,
        capability: Capability,
    ) {
        let client_state = self.expect_client_state_mut();
        let mut created_seat_object = false;
        let seat_obj = if let Some(seat_obj) = client_state
            .seat_objects
            .iter_mut()
            .find(|s| s.seat == seat)
        {
            seat_obj
        } else {
            created_seat_object = true;
            // create the data device here for this seat
            let data_device_manager = &client_state.data_device_manager_state;
            let data_device = data_device_manager.get_data_device(qh, &seat);

            let primary_selection_device = client_state
                .primary_selection_manager_state
                .as_ref()
                .map(|x| x.get_selection_device(qh, &seat));

            client_state.seat_objects.push(SeatObject {
                keyboard: None,
                pointer: None,
                touch: None,
                data_device,
                primary_selection_device,
                data_control_device: None,
                text_input: None,
                seat: seat.clone(),
            });
            client_state.seat_objects.last_mut().unwrap()
        };

        if capability == Capability::Keyboard && seat_obj.keyboard.is_none() {
            debug!("Set keyboard capability.");
            let keyboard = client_state
                .seat_state
                .get_keyboard(qh, &seat, None)
                .expect("Failed to create keyboard");
            seat_obj.keyboard.replace(keyboard);
        }

        let mut added_pointer = None;
        if capability == Capability::Pointer && seat_obj.pointer.is_none() {
            debug!("Set pointer capability.");
            let themed_pointer = client_state
                .seat_state
                .get_pointer_with_theme::<_, ()>(
                    qh,
                    &seat,
                    client_state.shm_state.wl_shm(),
                    client_state.compositor_state.create_surface(qh),
                    ThemeSpec::default(),
                )
                .expect("Failed to create pointer");
            added_pointer = Some(themed_pointer.pointer().clone());
            seat_obj.pointer.replace(themed_pointer);
        }

        let mut added_touch = false;
        if capability == Capability::Touch && seat_obj.touch.is_none() {
            debug!("Set touch capability.");
            seat_obj.touch = Some(OuterTouch::new(&seat, qh));
            added_touch = true;
        }

        if let Some(pointer) = added_pointer {
            self.on_outer_pointer_added(&pointer);
        }
        if added_touch {
            self.sync_inner_touch_capability();
        }
        if created_seat_object {
            self.republish_pending_x11_selections(false);
        }
    }

    fn remove_capability(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        seat: WlSeat,
        capability: Capability,
    ) {
        match capability {
            Capability::Keyboard => {
                if let Some(seat_obj) = self
                    .expect_client_state_mut()
                    .seat_objects
                    .iter_mut()
                    .find(|s| s.seat == seat)
                    && let Some(k) = seat_obj.keyboard.take()
                    && k.version() >= wl_keyboard::REQ_RELEASE_SINCE
                {
                    k.release();
                }
            },
            Capability::Pointer => {
                let pointer_id = self
                    .expect_client_state()
                    .seat_objects
                    .iter()
                    .find(|s| s.seat == seat)
                    .and_then(|s| s.pointer.as_ref())
                    .map(|p| p.pointer().id());
                if let Some(id) = pointer_id {
                    self.on_outer_pointer_removed(&id);
                }
                if let Some(seat_obj) = self
                    .expect_client_state_mut()
                    .seat_objects
                    .iter_mut()
                    .find(|s| s.seat == seat)
                {
                    // `ThemedPointer::drop` already sends `wl_pointer.release`
                    // when `version() >= 3`.
                    let _ = seat_obj.pointer.take();
                }
            },
            Capability::Touch => {
                let touch_id = self
                    .expect_client_state()
                    .seat_objects
                    .iter()
                    .find(|s| s.seat == seat)
                    .and_then(|s| s.touch.as_ref())
                    .map(OuterTouch::id);
                if let Some(id) = touch_id {
                    self.on_outer_touch_removed(&id);
                }
                if let Some(seat_obj) = self
                    .expect_client_state_mut()
                    .seat_objects
                    .iter_mut()
                    .find(|s| s.seat == seat)
                {
                    let _ = seat_obj.touch.take();
                }
                self.sync_inner_touch_capability();
            },
            _ => {},
        }
    }

    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, seat: WlSeat) {
        // Destroy outer DnD, keyboard-shortcut, pointer-constraint,
        // relative-pointer, cursor-shape, touch, and tablet proxies strictly
        // before releasing `wl_data_device` / `wl_seat`.
        self.on_dnd_seat_removed(&seat);
        self.on_outer_seat_removed_keyboard_shortcuts_inhibit(&seat.id());
        let (pointer_id, touch_id) = self
            .expect_client_state()
            .seat_objects
            .iter()
            .find(|s| s.seat == seat)
            .map_or((None, None), |s| {
                (
                    s.pointer.as_ref().map(|p| p.pointer().id()),
                    s.touch.as_ref().map(OuterTouch::id),
                )
            });
        if let Some(id) = pointer_id {
            self.on_outer_pointer_removed(&id);
        }
        if let Some(id) = touch_id {
            self.on_outer_touch_removed(&id);
        }
        self.on_outer_seat_removed_tablet(&seat.id());
        let client_state = self.expect_client_state_mut();
        client_state.seat_objects.retain(|s| s.seat != seat);
        if seat.version() >= 5 && seat.is_alive() {
            seat.release();
        }
        if client_state
            .last_pointer_press
            .as_ref()
            .is_some_and(|(s, _)| *s == seat)
        {
            client_state.last_pointer_press = None;
            client_state.last_pointer_press_surface = None;
        }
        if client_state.last_implicit_grab_seat.as_ref() == Some(&seat) {
            client_state.last_implicit_grab_seat = None;
        }
        self.sync_inner_touch_capability();
    }
}

impl KeyboardHandler for WprsState {
    fn enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        outer_keyboard: &WlKeyboard,
        surface: &WlSurface,
        serial: u32,
        raw: &[u32],
        _keysyms: &[Keysym],
    ) {
        let keyboard = log_and_return!(
            self.compositor_state
                .seat
                .get_keyboard()
                .ok_or("seat has no keyboard")
        );

        {
            let client_state = self.expect_client_state_mut();
            if serial != 0 {
                client_state.last_implicit_grab_serial = serial;
            }
            if let Some(seat_obj) = client_state
                .seat_objects
                .iter()
                .find(|s| s.keyboard.as_ref() == Some(outer_keyboard))
            {
                client_state.last_implicit_grab_seat = Some(seat_obj.seat.clone());
            }
        }

        let Some(compositor_surface_id) = self.surface_bimap.get_by_right(&surface.id()).cloned()
        else {
            // surface was already destroyed
            return;
        };
        let Some(xwayland_surface) = self.surfaces.get(&compositor_surface_id) else {
            return;
        };
        let x11_surface = log_and_return!(xwayland_surface.get_x11_surface()).clone();
        if x11_surface.is_override_redirect() {
            // Never send X11 `SetInputFocus` / `_NET_WM_STATE_FOCUSED` to an
            // override-redirect popup (clients such as Steam treat focus moving
            // off the main window as dismissal). Keep inner focus on the nearest
            // non-OR ancestor only if Xwayland currently has no focus so grabbed
            // popup menus still receive key events after a grabbed popup enter.
            self.republish_pending_x11_selections(true);
            if keyboard.current_focus().is_none()
                && let Some(ancestor_id) =
                    self.find_non_or_ancestor_surface_id(&compositor_surface_id)
                && let Some(ancestor_x11) = self
                    .surfaces
                    .get(&ancestor_id)
                    .and_then(|s| s.x11_surface.clone())
                && ancestor_x11.input_model() != WmInputModel::None
                && let Some(client) = ancestor_x11.wl_surface().and_then(|s| s.client())
            {
                let dh = self.compositor_state.dh.clone();
                let seat = self.compositor_state.seat.clone();
                let activate = ancestor_x11.clone();
                log_and_return!(focus_seat_with_selection(
                    &dh,
                    &seat,
                    self,
                    &keyboard,
                    ancestor_x11,
                    client,
                    |_| {
                        activate.set_activated(true).log_and_ignore(loc!());
                        Ok(())
                    },
                ));
            }
            return;
        }
        let Some(client) = x11_surface.wl_surface().and_then(|s| s.client()) else {
            return;
        };
        let seq = self.next_focus_seq();
        if let Some(xws) = self.surfaces.get_mut(&compositor_surface_id) {
            xws.last_focused_seq = seq;
        }
        self.expect_client_state_mut().last_keyboard_surface = Some(compositor_surface_id);
        self.republish_pending_x11_selections(true);

        // Clear any stale focus and pressed keys, simulate held keys while
        // unfocused (modifiers first), and deliver selection offers immediately
        // before `wl_keyboard.enter` per wayland.xml.
        let dh = self.compositor_state.dh.clone();
        let seat = self.compositor_state.seat.clone();
        let x11_for_activate = x11_surface.clone();
        log_and_return!(focus_seat_with_selection(
            &dh,
            &seat,
            self,
            &keyboard,
            x11_surface,
            client,
            |state| {
                state.release_all_pressed_keys()?;

                let mut delayed_keycodes = Vec::new();
                for &keycode in raw {
                    if compositor_utils::is_modifier_keycode(keycode) {
                        state.set_key_state(
                            keycode,
                            KeyState::Pressed,
                            SERIAL_COUNTER.next_serial(),
                        )?;
                    } else {
                        delayed_keycodes.push(keycode);
                    }
                }
                for keycode in delayed_keycodes {
                    state.set_key_state(
                        keycode,
                        KeyState::Pressed,
                        SERIAL_COUNTER.next_serial(),
                    )?;
                }

                if x11_for_activate.input_model() != WmInputModel::None {
                    x11_for_activate.set_activated(true).log_and_ignore(loc!());
                }
                Ok(())
            },
        ));
    }

    fn leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        surface: &WlSurface,
        _serial: u32,
    ) {
        let leaving_info = self
            .surface_bimap
            .get_by_right(&surface.id())
            .cloned()
            .and_then(|comp_id| {
                let x11 = self.surfaces.get(&comp_id)?.x11_surface.clone()?;
                let ancestor = if x11.is_override_redirect() {
                    self.find_non_or_ancestor_surface_id(&comp_id)
                        .and_then(|aid| self.surfaces.get(&aid)?.x11_surface.clone())
                } else {
                    None
                };
                Some((x11, ancestor))
            });
        let keyboard = log_and_return!(
            self.compositor_state
                .seat
                .get_keyboard()
                .ok_or("seat has no keyboard")
        );
        let current_focus_win_id = keyboard.current_focus().map(|f| f.window_id());
        let mut should_clear_focus = false;
        if let Some((leaving_x11, ancestor_x11)) = leaving_info {
            let is_or = leaving_x11.is_override_redirect();
            if !is_or {
                leaving_x11.set_activated(false).log_and_ignore(loc!());
            }
            if current_focus_win_id == Some(leaving_x11.window_id()) {
                should_clear_focus = true;
            } else if is_or
                && let Some(ancestor) = ancestor_x11
                && current_focus_win_id == Some(ancestor.window_id())
            {
                ancestor.set_activated(false).log_and_ignore(loc!());
                should_clear_focus = true;
            }
        }

        if should_clear_focus {
            // Release pressed keys and depressed/latched modifiers *before*
            // clearing focus so Xwayland delivers release events to the focused
            // window rather than stranding keys/modifiers.
            self.release_all_pressed_keys().log_and_ignore(loc!());
            self.clear_depressed_and_latched_modifiers();
            let dh = self.compositor_state.dh.clone();
            let seat = self.compositor_state.seat.clone();
            clear_seat_focus_and_selection(&dh, &seat, self);
        }

        // Clear forwarded host selection offers once X11 loses keyboard focus so
        // unfocused X11 apps cannot keep reading the host clipboard/primary
        // selection (leaving X11-owned selections intact).
        if !self.has_active_x11_keyboard_focus() {
            let (had_clipboard_offer, had_primary_offer) =
                self.client_state_mut()
                    .map_or((false, false), |client_state| {
                        (
                            client_state.selection_offer.take().is_some(),
                            client_state.primary_selection_offer.take().is_some(),
                        )
                    });
            if let Some(xwm) = &mut self.compositor_state.xwm {
                if had_clipboard_offer && self.x11_owned_clipboard_mimes.is_none() {
                    xwm.new_selection(SelectionTarget::Clipboard, None)
                        .log_and_ignore(loc!());
                }
                if had_primary_offer && self.x11_owned_primary_mimes.is_none() {
                    xwm.new_selection(SelectionTarget::Primary, None)
                        .log_and_ignore(loc!());
                }
            }
        }
    }

    // INTENTIONALLY NOT LOGGING KEY EVENTS
    #[instrument(
        skip(self, _conn, _qh, keyboard, event),
        fields(event),
        level = "debug"
    )]
    fn press_key(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        keyboard: &WlKeyboard,
        serial: u32,
        event: KeyEvent,
    ) {
        if args::get_log_priv_data() {
            Span::current().record("event", field::debug(&event));
        }
        let client_state = self.expect_client_state_mut();
        client_state.last_implicit_grab_serial = serial;
        if let Some(seat_obj) = client_state
            .seat_objects
            .iter()
            .find(|s| s.keyboard.as_ref() == Some(keyboard))
        {
            client_state.last_implicit_grab_seat = Some(seat_obj.seat.clone());
        }
        log_and_return!(self.set_key_state(
            event.raw_code,
            KeyState::Pressed,
            SERIAL_COUNTER.next_serial(),
        ));
    }

    // INTENTIONALLY NOT LOGGING KEY EVENTS
    #[instrument(
        skip(self, _conn, _qh, keyboard, event),
        fields(event),
        level = "debug"
    )]
    fn repeat_key(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        keyboard: &WlKeyboard,
        serial: u32,
        event: KeyEvent,
    ) {
        if args::get_log_priv_data() {
            Span::current().record("event", field::debug(&event));
        }
        let client_state = self.expect_client_state_mut();
        client_state.last_implicit_grab_serial = serial;
        if let Some(seat_obj) = client_state
            .seat_objects
            .iter()
            .find(|s| s.keyboard.as_ref() == Some(keyboard))
        {
            client_state.last_implicit_grab_seat = Some(seat_obj.seat.clone());
        }
        log_and_return!(self.set_key_state(
            event.raw_code,
            KeyState::Repeated,
            SERIAL_COUNTER.next_serial(),
        ));
    }

    // INTENTIONALLY NOT LOGGING KEY EVENTS
    #[instrument(
        skip(self, _conn, _qh, _keyboard, event),
        fields(event = "<redacted>"),
        level = "debug"
    )]
    fn release_key(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        serial: u32,
        event: KeyEvent,
    ) {
        if args::get_log_priv_data() {
            Span::current().record("event", field::debug(&event));
        }
        log_and_return!(self.set_key_state(
            event.raw_code,
            KeyState::Released,
            SERIAL_COUNTER.next_serial(),
        ));
    }

    fn update_repeat_info(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        info: RepeatInfo,
    ) {
        let keyboard = log_and_return!(
            self.compositor_state
                .seat
                .get_keyboard()
                .ok_or("seat has no keyboard")
        );
        let (rate, delay) = match info {
            RepeatInfo::Repeat { rate, delay } => (rate.get(), delay),
            RepeatInfo::Disable => (0, 0),
        };
        keyboard.change_repeat_info(rate as i32, delay as i32);
    }

    fn update_keymap(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        keymap: Keymap<'_>,
    ) {
        let keyboard = log_and_return!(
            self.compositor_state
                .seat
                .get_keyboard()
                .ok_or("seat has no keyboard")
        );
        log_and_return!(keyboard.set_keymap_from_string(self, keymap.as_string()));
    }

    fn update_modifiers(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        _serial: u32,
        _modifiers: Modifiers,
        raw_modifiers: RawModifiers,
        variant: u32,
    ) {
        let seat = self.compositor_state.seat.clone();
        compositor_utils::sync_keyboard_modifiers(
            &seat,
            self,
            SerRawModifiers::from_sctk(raw_modifiers),
            variant,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_x11_pointer_enter(
    state: &mut WprsState,
    outer_pointer: &WlPointer,
    compositor_pointer: &PointerHandle<WprsState>,
    compositor_surface_id: ObjectId,
    x11_surface: &X11Surface,
    surface_loc: SmithayPoint<i32, Logical>,
    global_loc: SmithayPoint<f64, Logical>,
    serial: u32,
    has_mapped_popup_children: bool,
) {
    let seq = state.next_focus_seq();
    if let Some(xws) = state.surfaces.get_mut(&compositor_surface_id) {
        xws.last_focused_seq = seq;
    }
    let inner_serial = SERIAL_COUNTER.next_serial();
    {
        let client_state = state.expect_client_state_mut();
        client_state.last_enter_serial = serial;
        client_state.last_pointer_surface = Some(compositor_surface_id);
        client_state.dnd.last_global_pointer_loc = global_loc;
        let pointer_id = outer_pointer.id();
        client_state
            .pointer_enter_serials
            .record(inner_serial.into(), serial, pointer_id.clone());
        client_state.entered_outer_pointer = Some((pointer_id, true));
    }
    if should_raise_window_on_enter(
        x11_surface.is_override_redirect(),
        has_mapped_popup_children,
    ) && let Some(xwm) = state.compositor_state.xwm.as_mut()
    {
        xwm.raise_window(x11_surface).log_and_ignore(loc!());
    }
    compositor_pointer.motion(
        state,
        Some((
            XWaylandPointerFocus::X11(x11_surface.clone()),
            surface_loc.to_f64(),
        )),
        &MotionEvent {
            location: global_loc,
            serial: inner_serial,
            time: InputTime::from_millis(0), // unused
        },
    );
}

impl PointerHandler for WprsState {
    #[instrument(skip(self, conn, _qh, pointer), level = "debug")]
    fn pointer_frame(
        &mut self,
        conn: &Connection,
        _qh: &QueueHandle<Self>,
        pointer: &WlPointer,
        events: &[PointerEvent],
    ) {
        let compositor_seat = self.compositor_state.seat.clone();
        let compositor_pointer = compositor_seat.get_pointer().unwrap();
        let has_xwayland_enter = events.iter().any(|event| {
            matches!(event.kind, PointerEventKind::Enter { .. })
                && self
                    .surface_bimap
                    .get_by_right(&event.surface.id())
                    .is_some()
        });
        let mut handled_xwayland_event = false;

        for event in events {
            let Some(compositor_surface_id) = self
                .surface_bimap
                .get_by_right(&event.surface.id())
                .cloned()
            else {
                match event.kind {
                    PointerEventKind::Enter { .. } => {
                        let cs = self.expect_client_state_mut();
                        cs.pending_popup_enter = None;
                        cs.entered_outer_pointer = Some((pointer.id(), false));
                    },
                    PointerEventKind::Leave { .. } => {
                        let cs = self.expect_client_state_mut();
                        if cs.entered_outer_pointer.as_ref().map(|(id, _)| id)
                            == Some(&pointer.id())
                        {
                            cs.entered_outer_pointer = None;
                        }
                    },
                    _ => {},
                }
                handle_window_frame_pointer_event(self, conn, pointer, event)
                    .log_and_ignore(loc!());
                continue;
            };
            let has_mapped_popup_children = self.has_mapped_popup_children(&compositor_surface_id);
            let Some(xwayland_surface) = self.surfaces.get(&compositor_surface_id) else {
                continue;
            };
            let is_popup_surface = matches!(xwayland_surface.role, Some(Role::XdgPopup(_)));
            let has_dmabuf = xwayland_surface.has_dmabuf();
            let Ok(x11_surface) = xwayland_surface.get_x11_surface().cloned() else {
                continue;
            };
            let surface_loc = x11_root_geometry(&x11_surface).loc;
            let global_loc = pointer_global_location(surface_loc, event.position);

            match event.kind {
                PointerEventKind::Enter { serial } => {
                    self.expect_client_state_mut().pending_popup_enter = None;
                    if !surface_accepts_input(&x11_surface, event.position, has_dmabuf) {
                        continue;
                    }
                    if is_popup_surface {
                        self.expect_client_state_mut().pending_popup_enter =
                            Some(PendingPopupEnter {
                                surface_id: compositor_surface_id,
                                serial,
                                position: event.position,
                            });
                        continue;
                    }
                    handled_xwayland_event = true;
                    dispatch_x11_pointer_enter(
                        self,
                        pointer,
                        &compositor_pointer,
                        compositor_surface_id,
                        &x11_surface,
                        surface_loc,
                        global_loc,
                        serial,
                        has_mapped_popup_children,
                    );
                },
                PointerEventKind::Leave { serial: _ } => {
                    {
                        let cs = self.expect_client_state_mut();
                        if cs.entered_outer_pointer.as_ref().map(|(id, _)| id)
                            == Some(&pointer.id())
                        {
                            cs.entered_outer_pointer = None;
                        }
                    }
                    let cancelled_pending = {
                        let client_state = self.expect_client_state_mut();
                        if client_state
                            .pending_popup_enter
                            .as_ref()
                            .is_some_and(|pending| pending.surface_id == compositor_surface_id)
                        {
                            client_state.pending_popup_enter = None;
                            true
                        } else {
                            false
                        }
                    };
                    if self.is_inner_x11_dnd_grab_active() && !self.has_active_outer_drag() {
                        let _ = self.try_flush_pending_outgoing_drag(true);
                    }
                    if should_suppress_leave_button_release(self.has_active_outer_drag()) {
                        // Outer Wayland `start_drag` sends `wl_pointer.leave`
                        // while the host compositor holds the drag grab; keep
                        // pressed buttons and the inner XWM `DnDGrab` intact.
                        continue;
                    }
                    if !has_xwayland_enter
                        || (self.compositor_state.pressed_buttons.is_empty()
                            && self
                                .expect_client_state()
                                .last_pointer_press_surface
                                .as_ref()
                                == Some(&compositor_surface_id))
                    {
                        let client_state = self.expect_client_state_mut();
                        client_state.last_pointer_press = None;
                        client_state.last_pointer_press_surface = None;
                    }
                    let serial = SERIAL_COUNTER.next_serial();
                    if !has_xwayland_enter && !self.compositor_state.pressed_buttons.is_empty() {
                        let time = InputTime::from_millis(
                            self.compositor_state.start_time.elapsed().as_millis() as u32,
                        );
                        let buttons: Vec<u32> =
                            self.compositor_state.pressed_buttons.drain().collect();
                        for button in buttons {
                            handled_xwayland_event = true;
                            compositor_pointer.button(
                                self,
                                &ButtonEvent {
                                    time,
                                    button,
                                    serial,
                                    state: ButtonState::Released,
                                },
                            );
                        }
                    }
                    if !cancelled_pending {
                        handled_xwayland_event = true;
                        let cs = self.expect_client_state_mut();
                        let outer_serial = cs.last_enter_serial;
                        cs.pointer_enter_serials
                            .record(serial.into(), outer_serial, pointer.id());
                        compositor_pointer.motion(
                            self,
                            None,
                            &MotionEvent {
                                location: global_loc,
                                serial,
                                time: InputTime::from_millis(0), // unused
                            },
                        );
                    }
                },
                PointerEventKind::Motion { time } => {
                    handled_xwayland_event = true;
                    let pending_enter = self
                        .expect_client_state_mut()
                        .pending_popup_enter
                        .take()
                        .filter(|pending| pending.surface_id == compositor_surface_id);
                    if let Some(pending) = pending_enter {
                        let enter_global = pointer_global_location(surface_loc, pending.position);
                        dispatch_x11_pointer_enter(
                            self,
                            pointer,
                            &compositor_pointer,
                            compositor_surface_id,
                            &x11_surface,
                            surface_loc,
                            enter_global,
                            pending.serial,
                            has_mapped_popup_children,
                        );
                    }
                    self.expect_client_state_mut().dnd.last_global_pointer_loc = global_loc;
                    if self.on_inner_dnd_probe_motion(
                        global_loc,
                        0.into(),
                        InputTime::from_millis(time),
                    ) {
                        continue;
                    }
                    if !surface_accepts_input(&x11_surface, event.position, has_dmabuf) {
                        continue;
                    }
                    let target_focus = XWaylandPointerFocus::X11(x11_surface);
                    let serial =
                        if compositor_pointer.current_focus().as_ref() == Some(&target_focus) {
                            0.into()
                        } else {
                            let s = SERIAL_COUNTER.next_serial();
                            let cs = self.expect_client_state_mut();
                            let outer_serial = cs.last_enter_serial;
                            cs.pointer_enter_serials
                                .record(s.into(), outer_serial, pointer.id());
                            s
                        };
                    compositor_pointer.motion(
                        self,
                        Some((target_focus, surface_loc.to_f64())),
                        &MotionEvent {
                            location: global_loc,
                            serial,
                            time: InputTime::from_millis(time),
                        },
                    );
                },
                PointerEventKind::Press {
                    time,
                    button,
                    serial,
                } => {
                    handled_xwayland_event = true;
                    let pending_enter = self
                        .expect_client_state_mut()
                        .pending_popup_enter
                        .take()
                        .filter(|pending| pending.surface_id == compositor_surface_id);
                    if let Some(pending) = pending_enter {
                        let enter_global = pointer_global_location(surface_loc, pending.position);
                        dispatch_x11_pointer_enter(
                            self,
                            pointer,
                            &compositor_pointer,
                            compositor_surface_id.clone(),
                            &x11_surface,
                            surface_loc,
                            enter_global,
                            pending.serial,
                            has_mapped_popup_children,
                        );
                    }
                    {
                        let client_state = self.expect_client_state_mut();
                        client_state.last_implicit_grab_serial = serial;
                        client_state.dnd.last_global_pointer_loc = global_loc;
                        if let Some(pointer_data) = pointer.data::<PointerData<()>>() {
                            let seat = pointer_data.seat().clone();
                            client_state.last_implicit_grab_seat = Some(seat.clone());
                            client_state.last_pointer_press = Some((seat, serial));
                            client_state.last_pointer_press_surface = Some(compositor_surface_id);
                        }
                    }
                    self.compositor_state.pressed_buttons.insert(button);
                    compositor_pointer.button(
                        self,
                        &ButtonEvent {
                            time: InputTime::from_millis(time),
                            button,
                            serial: SERIAL_COUNTER.next_serial(),
                            state: ButtonState::Pressed,
                        },
                    );
                },
                PointerEventKind::Release {
                    time,
                    button,
                    serial: _,
                } => {
                    handled_xwayland_event = true;
                    let time = InputTime::from_millis(time);
                    self.compositor_state.pressed_buttons.remove(&button);
                    if self.compositor_state.pressed_buttons.is_empty() {
                        let client_state = self.expect_client_state_mut();
                        client_state.last_pointer_press = None;
                        client_state.last_pointer_press_surface = None;
                    }
                    let serial = SERIAL_COUNTER.next_serial();
                    compositor_pointer.button(
                        self,
                        &ButtonEvent {
                            time,
                            button,
                            serial,
                            state: ButtonState::Released,
                        },
                    );
                    if !compositor_pointer.is_grabbed()
                        && compositor_pointer.current_focus().as_ref()
                            != Some(&XWaylandPointerFocus::X11(x11_surface.clone()))
                        && surface_accepts_input(&x11_surface, event.position, has_dmabuf)
                    {
                        let cs = self.expect_client_state_mut();
                        let outer_serial = cs.last_enter_serial;
                        cs.pointer_enter_serials
                            .record(serial.into(), outer_serial, pointer.id());
                        compositor_pointer.motion(
                            self,
                            Some((XWaylandPointerFocus::X11(x11_surface), surface_loc.to_f64())),
                            &MotionEvent {
                                location: global_loc,
                                serial,
                                time,
                            },
                        );
                    }
                },
                PointerEventKind::Axis {
                    time,
                    horizontal,
                    vertical,
                    source,
                } => {
                    handled_xwayland_event = true;
                    compositor_pointer.axis(
                        self,
                        compositor_utils::build_axis_frame(
                            InputTime::from_millis(time),
                            AxisScroll::from_sctk(horizontal),
                            AxisScroll::from_sctk(vertical),
                            source.map(AxisSource::from_sctk),
                        ),
                    );
                },
            }
        }
        if handled_xwayland_event {
            compositor_pointer.frame(self);
        }
    }
}

impl ShmHandler for WprsState {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.expect_client_state_mut().shm_state
    }
}

pub(crate) fn copy_row_bands_or_full(
    data: BufferPointer<u8>,
    bands: Option<&[RowBand]>,
    stride: usize,
    canvas: &mut [u8],
) {
    if let Some(bands) = bands {
        for band in bands {
            let start = band.y0 as usize * stride;
            let len = (band.y1 - band.y0) as usize * stride;
            let (_, after_start) = data.split_at(start);
            let (band_data, _) = after_start.split_at(len);
            band_data.copy_to_nonoverlapping(&mut canvas[start..start + len]);
        }
    } else {
        data.copy_to_nonoverlapping(canvas);
    }
}

fn write_xwayland_swapchain<P, B>(
    pool: &mut P,
    active_buffer: &mut B,
    back_buffer: &mut Option<(B, Option<Vec<RowBand>>)>,
    cur_bands: Option<&[RowBand]>,
    height: i32,
    is_released: impl FnMut(&mut P, &B) -> bool,
    write_slot: impl FnOnce(&mut P, &B, Option<&[RowBand]>),
    alloc_and_write_full: impl FnOnce(&mut P, bool) -> Result<B>,
) -> Result<()> {
    match advance_two_slot_swapchain(
        pool,
        active_buffer,
        back_buffer,
        cur_bands,
        is_released,
        |prev, cur| combine_band_history(prev, cur, height),
        |cur| cur.map(ToOwned::to_owned),
        alloc_and_write_full,
    )? {
        SwapchainStep::ReusedActive => write_slot(pool, active_buffer, cur_bands),
        SwapchainStep::Swapped { prev_history } => {
            let merged = combine_band_history(prev_history, cur_bands, height);
            write_slot(pool, active_buffer, merged.as_deref());
        },
        SwapchainStep::Allocated => {},
    }
    Ok(())
}

fn create_buffer_with_data(
    metadata: BufferMetadata,
    data: BufferPointer<u8>,
    pool: &mut SlotPool,
) -> Result<Buffer> {
    let (buffer, canvas) = pool
        .create_buffer(
            metadata.width,
            metadata.height,
            metadata.stride,
            metadata.format.into_sctk(),
        )
        .location(loc!())?;
    data.copy_to_nonoverlapping(canvas);
    Ok(buffer)
}

fn create_buffer_with_shaped_data(
    metadata: BufferMetadata,
    src: &[u8],
    force_opaque_alpha: bool,
    bounding_rects: &[X11Rectangle],
    pool: &mut SlotPool,
) -> Result<Buffer> {
    let (buffer, canvas) = pool
        .create_buffer(
            metadata.width,
            metadata.height,
            metadata.stride,
            metadata.format.into_sctk(),
        )
        .location(loc!())?;
    apply_bounding_shape_mask(
        src,
        canvas,
        metadata.width,
        metadata.height,
        metadata.stride,
        force_opaque_alpha,
        bounding_rects,
    );
    Ok(buffer)
}

#[derive(Debug)]
pub struct XWaylandBuffer {
    pub metadata: BufferMetadata,
    pub active_buffer: Buffer,
    /// Previous swapchain slot and the merged row-bands written to
    /// `active_buffer` since this slot was last current (`None` requires a full
    /// copy on next reuse).
    back_buffer: Option<(Buffer, Option<Vec<RowBand>>)>,
}

impl XWaylandBuffer {
    #[instrument(skip_all, level = "debug")]
    pub fn new(
        metadata: BufferMetadata,
        data: BufferPointer<u8>,
        pool: &mut SlotPool,
    ) -> Result<Self> {
        let active_buffer = create_buffer_with_data(metadata, data, pool).location(loc!())?;

        Ok(Self {
            metadata,
            active_buffer,
            back_buffer: None,
        })
    }

    #[instrument(skip_all, level = "debug")]
    pub fn from_slice(
        metadata: BufferMetadata,
        pixels: &[u8],
        pool: &mut SlotPool,
    ) -> Result<Self> {
        let (active_buffer, canvas) = pool
            .create_buffer(
                metadata.width,
                metadata.height,
                metadata.stride,
                metadata.format.into_sctk(),
            )
            .location(loc!())?;
        let byte_len =
            RetainedBuffer::byte_len(metadata).context(loc!(), "Buffer byte size overflow.")?;
        if pixels.len() < byte_len || canvas.len() < byte_len {
            bail!(
                "Buffer slice mismatch: pixels={}, canvas={}, expected={byte_len}.",
                pixels.len(),
                canvas.len()
            );
        }
        canvas[..byte_len].copy_from_slice(&pixels[..byte_len]);

        Ok(Self {
            metadata,
            active_buffer,
            back_buffer: None,
        })
    }

    pub(crate) fn has_free_slot(&self, pool: &mut SlotPool) -> bool {
        if pool.canvas(&self.active_buffer).is_some() {
            return true;
        }
        match &self.back_buffer {
            None => true,
            Some((back, _)) => pool.canvas(back).is_some(),
        }
    }

    #[instrument(skip_all, level = "debug")]
    pub fn write_data(
        &mut self,
        data: BufferPointer<u8>,
        damage: &[SerRectangle<i32>],
        pool: &mut SlotPool,
    ) -> Result<()> {
        let metadata = self.metadata;
        let cur_bands =
            filtering::compute_partial_row_bands(damage, metadata.width, metadata.height);

        write_xwayland_swapchain(
            pool,
            &mut self.active_buffer,
            &mut self.back_buffer,
            cur_bands.as_deref(),
            metadata.height,
            |pool, buf| pool.canvas(buf).is_some(),
            |pool, buf, bands| {
                let canvas = pool.canvas(buf).expect("released slot must provide canvas");
                copy_row_bands_or_full(data, bands, metadata.stride as usize, canvas);
            },
            |pool, back_buffer_held| {
                debug!(back_buffer_held, "creating new buffer");
                create_buffer_with_data(metadata, data, pool)
            },
        )
    }

    pub(crate) fn new_shaped(
        metadata: BufferMetadata,
        src: &[u8],
        force_opaque_alpha: bool,
        bounding_rects: &[X11Rectangle],
        pool: &mut SlotPool,
    ) -> Result<Self> {
        let active_buffer =
            create_buffer_with_shaped_data(metadata, src, force_opaque_alpha, bounding_rects, pool)
                .location(loc!())?;

        Ok(Self {
            metadata,
            active_buffer,
            back_buffer: None,
        })
    }

    pub(crate) fn write_shaped_data(
        &mut self,
        src: &[u8],
        force_opaque_alpha: bool,
        bounding_rects: &[X11Rectangle],
        pool: &mut SlotPool,
    ) -> Result<()> {
        let metadata = self.metadata;
        write_xwayland_swapchain(
            pool,
            &mut self.active_buffer,
            &mut self.back_buffer,
            None,
            metadata.height,
            |pool, buf| pool.canvas(buf).is_some(),
            |pool, buf, _bands| {
                let canvas = pool.canvas(buf).expect("released slot must provide canvas");
                apply_bounding_shape_mask(
                    src,
                    canvas,
                    metadata.width,
                    metadata.height,
                    metadata.stride,
                    force_opaque_alpha,
                    bounding_rects,
                );
            },
            |pool, back_buffer_held| {
                debug!(back_buffer_held, "creating new shaped buffer");
                create_buffer_with_shaped_data(
                    metadata,
                    src,
                    force_opaque_alpha,
                    bounding_rects,
                    pool,
                )
            },
        )
    }
}

impl XWaylandSurface {
    pub(crate) fn update_shaped_buffer(
        &mut self,
        unmasked: &RetainedBuffer,
        bounding_rects: &[X11Rectangle],
        pool: &mut SlotPool,
    ) -> Result<()> {
        let masked_metadata = BufferMetadata {
            format: BufferFormat::Argb8888,
            ..unmasked.metadata
        };
        let force_opaque_alpha = unmasked.metadata.format != BufferFormat::Argb8888;
        if let Some(buffer) = &mut self.buffer
            && buffer.metadata == masked_metadata
        {
            buffer
                .write_shaped_data(&unmasked.pixels, force_opaque_alpha, bounding_rects, pool)
                .location(loc!())?;
        } else {
            self.buffer = Some(
                XWaylandBuffer::new_shaped(
                    masked_metadata,
                    &unmasked.pixels,
                    force_opaque_alpha,
                    bounding_rects,
                    pool,
                )
                .location(loc!())?,
            );
            self.damage = FrameDamage::Full;
        }
        self.retained_buffer = None;
        Ok(())
    }
    #[instrument(skip(data, damage, pool), level = "debug")]
    pub fn update_buffer(
        &mut self,
        metadata: &BufferData,
        data: BufferPointer<u8>,
        damage: &[SerRectangle<i32>],
        pool: &mut SlotPool,
    ) -> Result<()> {
        let metadata =
            serialization::wayland::BufferMetadata::try_from_smithay(metadata).location(loc!())?;
        if let Some(buffer) = &mut self.buffer
            && buffer.metadata == metadata
        {
            debug!("metadata matched, reusing buffer, {metadata:?}");
            buffer.write_data(data, damage, pool).location(loc!())?;
        } else {
            debug!(
                "creating new buffer, old {:?}, new {:?}",
                self.buffer.as_ref().map(|b| b.metadata),
                metadata
            );
            self.buffer = Some(XWaylandBuffer::new(metadata, data, pool).location(loc!())?);
            self.damage = FrameDamage::Full;
        }
        self.retained_buffer = None;

        Ok(())
    }

    pub(crate) fn update_unmasked_buffer(
        &mut self,
        metadata: &BufferData,
        data: BufferPointer<u8>,
        damage: &[SerRectangle<i32>],
    ) -> Result<()> {
        let metadata =
            serialization::wayland::BufferMetadata::try_from_smithay(metadata).location(loc!())?;
        if let Some(unmasked) = &mut self.unmasked_buffer {
            unmasked
                .update_from_buffer_pointer(metadata, data, damage)
                .location(loc!())?;
        } else {
            self.unmasked_buffer =
                Some(RetainedBuffer::from_buffer_pointer(metadata, data).location(loc!())?);
        }
        Ok(())
    }

    pub(crate) fn update_retained_buffer(
        &mut self,
        metadata: &BufferData,
        data: BufferPointer<u8>,
        damage: &[SerRectangle<i32>],
    ) -> Result<()> {
        let metadata =
            serialization::wayland::BufferMetadata::try_from_smithay(metadata).location(loc!())?;
        if let Some(retained) = &mut self.retained_buffer {
            retained
                .update_from_buffer_pointer(metadata, data, damage)
                .location(loc!())?;
        } else {
            self.retained_buffer =
                Some(RetainedBuffer::from_buffer_pointer(metadata, data).location(loc!())?);
        }
        Ok(())
    }

    pub(crate) fn update_buffer_from_retained(
        &mut self,
        retained: RetainedBuffer,
        pool: &mut SlotPool,
    ) -> Result<()> {
        if let Some(buffer) = &mut self.buffer
            && buffer.metadata == retained.metadata
        {
            let full = [SerRectangle::new(
                0,
                0,
                retained.metadata.width,
                retained.metadata.height,
            )];
            buffer
                .write_data(BufferPointer::from_slice(&retained.pixels), &full, pool)
                .location(loc!())?;
        } else {
            self.buffer = Some(
                XWaylandBuffer::from_slice(retained.metadata, &retained.pixels, pool)
                    .location(loc!())?,
            );
            self.damage = FrameDamage::Full;
        }
        Ok(())
    }

    pub fn commit(&self) {
        self.wl_surface().commit();
    }

    pub(crate) fn request_frame(&mut self, qh: &QueueHandle<WprsState>) {
        if self.frame_callback_pending || !self.has_client_surface() {
            return;
        }
        self.wl_surface()
            .frame(qh, FrameCallbackData(self.wl_surface().clone()));
        self.frame_callback_pending = true;
    }

    pub fn get_role(&self) -> Result<&Role> {
        self.role.as_ref().ok_or(anyhow!("Role was None."))
    }

    pub fn get_mut_role(&mut self) -> Result<&mut Role> {
        self.role.as_mut().ok_or(anyhow!("Role was None."))
    }

    pub fn xdg_toplevel(&mut self) -> Result<&mut XWaylandXdgToplevel> {
        self.get_mut_role()?
            .as_xdg_toplevel_mut()
            .ok_or(anyhow!("Role was not XdgToplevel."))
    }

    pub fn xdg_popup(&mut self) -> Result<&mut XWaylandXdgPopup> {
        self.get_mut_role()?
            .as_xdg_popup_mut()
            .ok_or(anyhow!("Role was not XdgPopup."))
    }
}

#[derive(Debug, EnumAsInner)]
pub enum Role {
    Cursor,
    XdgToplevel(XWaylandXdgToplevel),
    XdgPopup(XWaylandXdgPopup),
}

fn surface_scale_factor(surface: &WlSurface) -> f64 {
    surface
        .data::<SurfaceData<()>>()
        .map_or(1, SurfaceData::scale_factor)
        .max(1) as f64
}

fn create_adwaita_frame(
    base_surface: &impl WaylandSurface,
    client_state: &XwaylandClientState,
    title: String,
) -> Result<AdwaitaFrame<WprsState>> {
    let mut frame = AdwaitaFrame::new(
        base_surface,
        &client_state.shm_state,
        client_state.compositor_state.clone(),
        client_state.subcompositor_state.clone(),
        client_state.qh.clone(),
        FrameConfig::new(client_state.frame_theme.clone()),
    )
    .map_err(|e| anyhow!("Failed to create client-side decorations frame: {e:?}."))
    .location(loc!())?;
    frame.set_title(truncate_frame_title(&title));
    let scale = surface_scale_factor(base_surface.wl_surface());
    if scale > 1.0 {
        frame.set_scaling_factor(scale);
    }
    Ok(frame)
}

#[derive(Debug)]
pub struct XWaylandXdgToplevel {
    // Declared ahead of `local_window` so `xdg_dialog_v1.destroy` and all five
    // `AdwaitaFrame` child `wl_subsurface.destroy` requests are always sent
    // strictly before `xdg_toplevel.destroy` / `wl_surface.destroy`.
    pub(crate) dialog: Option<HostXdgDialog>,
    pub(crate) applied_dialog_hint: DialogHint,
    pub(crate) icon: Option<OuterToplevelIcon>,
    pub window_frame: Option<AdwaitaFrame<WprsState>>,
    pub local_window: Window,
    pub(crate) frame_size: Option<(NonZeroU32, NonZeroU32)>,
    pub(crate) frame_wm_capabilities: Option<WindowManagerCapabilities>,
    pub(crate) frame_margin_flat: Option<bool>,
    pub frame_offset: Point<i32>,
    pub(crate) fixed_splash_size: Option<(u32, u32)>,
    pub configured: bool,
    pub decoration_behavior: DecorationBehavior,
    pub requested_decoration_mode: DecorationMode,
    pub last_configure: Option<WindowConfigure>,
}

impl XWaylandXdgToplevel {
    pub(crate) fn frame_matches_size(&self, committed_size: Option<(i32, i32)>) -> bool {
        let Some((committed_w, committed_h)) = committed_size else {
            return false;
        };
        self.frame_size
            .is_some_and(|(w, h)| w.get() as i32 == committed_w && h.get() as i32 == committed_h)
    }

    #[instrument(skip(client_state, x11_location), ret, level = "debug")]
    pub fn enable_decorations(
        &mut self,
        x11_surface: &X11Surface,
        configure: Option<&WindowConfigure>,
        buffer_size: Option<(i32, i32)>,
        committed_size: Option<(i32, i32)>,
        client_state: &XwaylandClientState,
        x11_location: impl FnOnce(i32, i32) -> Point<i32>,
    ) -> Result<(i32, i32)> {
        let motif_policy = MotifDecorationPolicy::for_x11_surface(x11_surface);
        let was_hidden = self
            .window_frame
            .as_ref()
            .is_none_or(DecorationsFrame::is_hidden);
        if self.window_frame.is_none() {
            self.window_frame = Some(
                create_adwaita_frame(&self.local_window, client_state, x11_surface.title())
                    .location(loc!())?,
            );
        }
        let window_frame = self
            .window_frame
            .as_mut()
            .expect("window_frame initialized above");
        window_frame.set_hidden(false);
        if was_hidden {
            window_frame.set_title(truncate_frame_title(&x11_surface.title()));
        }
        window_frame.set_resizable(motif_policy.resizable);

        let base_caps = configure.map_or_else(WindowManagerCapabilities::all, |c| c.capabilities);
        let desired_caps = motif_policy.filter_wm_capabilities(base_caps);
        let caps_changed = self.frame_wm_capabilities != Some(desired_caps);
        if caps_changed {
            window_frame.update_wm_capabilities(desired_caps);
            self.frame_wm_capabilities = Some(desired_caps);
        }

        let mut margin_changed = false;
        if let Some(configure) = configure {
            let margin_flat = configure
                .state
                .intersects(WindowState::MAXIMIZED | WindowState::TILED);
            margin_changed = self.frame_margin_flat != Some(margin_flat);
            self.frame_margin_flat = Some(margin_flat);
            window_frame.update_state(configure.state);
        }

        // configure.new_size has outer_dimensions, we want width and height to
        // be inner dimensions.
        let x11_size = x11_root_geometry(x11_surface).size;
        let (width, height) = resolve_toplevel_inner_size(
            configure.map_or((None, None), |c| c.new_size),
            buffer_size,
            (x11_size.w, x11_size.h),
            |w, h| window_frame.subtract_borders(w, h),
        );

        let size_changed = self.frame_size != Some((width, height));
        let resize_in_flight = committed_size != Some((width.get() as i32, height.get() as i32));
        // TODO: Remove `caps_changed || margin_changed` once upstream
        // `sctk-adwaita` re-arranges button offsets in `update_wm_capabilities`
        // and `update_state` instead of only inside `resize`.
        if was_hidden || size_changed || caps_changed || margin_changed || resize_in_flight {
            window_frame.resize(width, height);
            self.frame_size = Some((width, height));
        }

        // Everything after this wants u32s or i32s.
        let width = width.get();
        let height = height.get();
        let loc = x11_location(width as i32, height as i32);

        // X11's ConfigureNotify wants the outer coordinates but the inner
        // dimensions. And don't worry about border_width. /sigh
        x11_surface
            .configure(Rectangle::new(
                loc.into_smithay(),
                (width as i32, height as i32).into(),
            ))
            .location(loc!())?;

        // Top-left corner of frame relative to the inner surface, so x and y
        // will always be negative. -x and -y are thus the coordinates of the
        // inner top-left corner (assuming the outer coordinates are 0).
        let (x, y) = window_frame.location();
        self.frame_offset = (-x, -y).into();

        let (outer_w, outer_h) = window_frame.add_borders(width, height);

        // set_window_geometry wants the "\"visisble bounds\" from the user's
        // perspective", but excluding things like drop shadows, so outer
        // coordinates and dimensions. *However*, the frame subsurfaces are
        // placed at negative offsets from the main buffer and x and y are in
        // surface-local coordinates, so passing them in directly is what we
        // must do.
        self.local_window
            .xdg_surface()
            .set_window_geometry(x, y, outer_w as i32, outer_h as i32);
        self.sync_size_hints(x11_surface, Some((width as i32, height as i32)));

        Ok((width as i32, height as i32))
    }

    pub(crate) fn apply_undecorated_window_geometry(
        &mut self,
        x11_surface: &X11Surface,
        width: i32,
        height: i32,
    ) {
        let ext = x11_surface.frame_extents();
        let (l, r, t, b) =
            validated_gtk_frame_extents(ext.left, ext.right, ext.top, ext.bottom, width, height);
        self.frame_offset = (-l, -t).into();
        self.local_window
            .xdg_surface()
            .set_window_geometry(l, t, width - l - r, height - t - b);
    }

    #[instrument(skip_all, level = "debug")]
    pub fn disable_decoration(
        &mut self,
        x11_surface: &X11Surface,
        configure: Option<&WindowConfigure>,
        buffer_size: Option<(i32, i32)>,
        x11_location: impl FnOnce(i32, i32) -> Point<i32>,
    ) -> Result<(i32, i32)> {
        // Drop the frame instead of calling `set_hidden(true)`: `sctk-adwaita`'s
        // `SlotPool::resize(1)` is a no-op because `RawPool` only grows, so
        // keeping a hidden frame pins peak SHM, shadow caches, and font mmaps.
        self.window_frame = None;
        self.frame_wm_capabilities = None;
        self.frame_margin_flat = None;
        self.frame_size = None;
        self.frame_offset = (0, 0).into();

        let x11_size = x11_root_geometry(x11_surface).size;
        let (ref_w, ref_h) = buffer_size.unwrap_or((x11_size.w, x11_size.h));
        let ext = x11_surface.frame_extents();
        let (el, er, et, eb) =
            validated_gtk_frame_extents(ext.left, ext.right, ext.top, ext.bottom, ref_w, ref_h);
        let pad_x = el.saturating_add(er) as u32;
        let pad_y = et.saturating_add(eb) as u32;
        let (width, height) = resolve_toplevel_inner_size(
            configure.map_or((None, None), |c| c.new_size),
            buffer_size,
            (x11_size.w, x11_size.h),
            |w, h| {
                (
                    NonZeroU32::new(w.get().saturating_add(pad_x).min(i32::MAX as u32)),
                    NonZeroU32::new(h.get().saturating_add(pad_y).min(i32::MAX as u32)),
                )
            },
        );
        let width = width.get() as i32;
        let height = height.get() as i32;

        let loc = x11_location(width, height);
        x11_surface
            .configure(Rectangle::new(loc.into_smithay(), (width, height).into()))
            .location(loc!())?;

        self.apply_undecorated_window_geometry(x11_surface, width, height);
        self.sync_size_hints(x11_surface, Some((width, height)));

        Ok((width, height))
    }

    pub fn apply_decoration(
        &mut self,
        x11_surface: &X11Surface,
        configure: Option<&WindowConfigure>,
        buffer_size: Option<(i32, i32)>,
        committed_size: Option<(i32, i32)>,
        client_state: &XwaylandClientState,
        x11_location: impl FnOnce(i32, i32) -> Point<i32>,
    ) -> Result<(i32, i32)> {
        let policy = MotifDecorationPolicy::for_x11_surface(x11_surface);
        match self.decoration_behavior {
            DecorationBehavior::Auto if let Some(configure) = configure => {
                if should_decorate_toplevel(
                    self.decoration_behavior,
                    configure.decoration_mode,
                    policy,
                ) {
                    self.enable_decorations(
                        x11_surface,
                        Some(configure),
                        buffer_size,
                        committed_size,
                        client_state,
                        x11_location,
                    )
                } else {
                    self.disable_decoration(x11_surface, Some(configure), buffer_size, x11_location)
                }
            },
            DecorationBehavior::AlwaysEnabled => self.enable_decorations(
                x11_surface,
                configure,
                buffer_size,
                committed_size,
                client_state,
                x11_location,
            ),
            DecorationBehavior::Auto | DecorationBehavior::AlwaysDisabled => {
                self.disable_decoration(x11_surface, configure, buffer_size, x11_location)
            },
        }
    }

    pub(crate) fn sync_frame_motif_policy(&mut self, policy: MotifDecorationPolicy) {
        let Some(frame) = self.window_frame.as_mut() else {
            return;
        };
        frame.set_resizable(policy.resizable);
        let base_caps = self
            .last_configure
            .as_ref()
            .map_or_else(WindowManagerCapabilities::all, |c| c.capabilities);
        let desired_caps = policy.filter_wm_capabilities(base_caps);
        if self.frame_wm_capabilities != Some(desired_caps) {
            frame.update_wm_capabilities(desired_caps);
            self.frame_wm_capabilities = Some(desired_caps);
            // TODO: Remove once upstream `sctk-adwaita` re-arranges button
            // offsets inside `update_wm_capabilities` instead of only in
            // `resize`.
            if let Some((width, height)) = self.frame_size {
                frame.resize(width, height);
            }
        }
    }

    /// Requests the appropriate host `xdg-decoration` mode when the desired
    /// mode changed (avoiding redundant requests and configure loops).
    pub(crate) fn sync_decoration_mode(&mut self, policy: MotifDecorationPolicy) -> bool {
        let desired = desired_decoration_mode(self.decoration_behavior, policy);
        if self.requested_decoration_mode != desired {
            self.requested_decoration_mode = desired;
            self.local_window.request_decoration_mode(Some(desired));
            true
        } else {
            false
        }
    }

    pub(crate) fn apply_floating_self_resize(
        &mut self,
        x11_surface: &X11Surface,
        width: i32,
        height: i32,
    ) {
        let Some(nw) = NonZeroU32::new(width.max(1) as u32) else {
            return;
        };
        let Some(nh) = NonZeroU32::new(height.max(1) as u32) else {
            return;
        };
        if let Some(frame) = self.window_frame.as_mut()
            && !frame.is_hidden()
        {
            frame.resize(nw, nh);
            self.frame_size = Some((nw, nh));
            let (x, y) = frame.location();
            self.frame_offset = (-x, -y).into();
            let (outer_w, outer_h) = frame.add_borders(nw.get(), nh.get());
            self.local_window.xdg_surface().set_window_geometry(
                x,
                y,
                outer_w as i32,
                outer_h as i32,
            );
        } else {
            self.apply_undecorated_window_geometry(x11_surface, width, height);
        }
        self.sync_size_hints(x11_surface, Some((width, height)));
    }

    pub fn sync_size_hints(&self, x11_surface: &X11Surface, surface_size: Option<(i32, i32)>) {
        let (mut min_size, mut max_size) = sanitize_xdg_size_hints(
            x11_surface.min_size().map(|s| (s.w, s.h)),
            x11_surface.max_size().map(|s| (s.w, s.h)),
        );
        if let Some(splash_size) = self.fixed_splash_size {
            if min_size.is_none() {
                min_size = Some(splash_size);
            }
            if max_size.is_none() {
                max_size = Some(splash_size);
            }
        }
        let (dx, dy) = if let Some(frame) = self.window_frame.as_ref().filter(|f| !f.is_hidden()) {
            let (outer_w, outer_h) = frame.add_borders(1, 1);
            (
                i32::try_from(outer_w.saturating_sub(1)).unwrap_or(i32::MAX),
                i32::try_from(outer_h.saturating_sub(1)).unwrap_or(i32::MAX),
            )
        } else {
            let (ref_w, ref_h) = surface_size.unwrap_or_else(|| {
                let sz = x11_surface.last_configure().size;
                (sz.w, sz.h)
            });
            let ext = x11_surface.frame_extents();
            let (l, r, t, b) =
                validated_gtk_frame_extents(ext.left, ext.right, ext.top, ext.bottom, ref_w, ref_h);
            (-l.saturating_add(r), -t.saturating_add(b))
        };
        let (min_size, max_size) = adjust_xdg_size_hints_delta(min_size, max_size, dx, dy);
        self.local_window.set_min_size(min_size);
        self.local_window.set_max_size(max_size);
    }

    pub(crate) fn sync_dialog_hint(
        &mut self,
        desired: DialogHint,
        dialog_manager: Option<&HostXdgWmDialog>,
        qh: &QueueHandle<WprsState>,
    ) -> bool {
        let Some(dialog_manager) = dialog_manager else {
            return false;
        };
        match plan_xdg_dialog_update(self.applied_dialog_hint, desired) {
            XdgDialogAction::Noop => false,
            XdgDialogAction::CreateDialog => {
                assert!(
                    self.dialog.is_none(),
                    "DialogHint::None must not have an active HostXdgDialog",
                );
                self.dialog =
                    Some(dialog_manager.get_xdg_dialog(self.local_window.xdg_toplevel(), qh));
                self.applied_dialog_hint = DialogHint::Dialog;
                true
            },
            XdgDialogAction::CreateModalDialog => {
                assert!(
                    self.dialog.is_none(),
                    "DialogHint::None must not have an active HostXdgDialog",
                );
                let dialog = dialog_manager.get_xdg_dialog(self.local_window.xdg_toplevel(), qh);
                dialog.set_modal();
                self.dialog = Some(dialog);
                self.applied_dialog_hint = DialogHint::Modal;
                true
            },
            XdgDialogAction::SetModal => {
                self.dialog
                    .as_ref()
                    .expect("applied DialogHint::Dialog must have an active HostXdgDialog")
                    .set_modal();
                self.applied_dialog_hint = DialogHint::Modal;
                true
            },
            XdgDialogAction::UnsetModal => {
                self.dialog
                    .as_ref()
                    .expect("applied DialogHint::Modal must have an active HostXdgDialog")
                    .unset_modal();
                self.applied_dialog_hint = DialogHint::Dialog;
                true
            },
            XdgDialogAction::DestroyDialog => {
                self.dialog = None;
                self.applied_dialog_hint = DialogHint::None;
                true
            },
        }
    }

    pub(crate) fn clear_host_dialog(&mut self) {
        self.dialog = None;
        self.applied_dialog_hint = DialogHint::None;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_role(
        surface: &mut XWaylandSurface,
        parent: Option<&XdgToplevel>,
        client_state: &XwaylandClientState,
        decoration_behavior: DecorationBehavior,
        fullscreen: bool,
        splash: bool,
        inherited_title: Option<&str>,
        inherited_class: Option<&str>,
        fullscreen_output: Option<&WlOutput>,
    ) -> Result<()> {
        let local_surface = surface.local_surface.take().location(loc!())?;
        let x11_surface = surface.get_x11_surface().location(loc!())?;
        let motif_policy = MotifDecorationPolicy::for_x11_surface(x11_surface);
        let requested_decoration_mode = desired_decoration_mode(decoration_behavior, motif_policy);
        let local_window = client_state.xdg_shell_state.create_window(
            local_surface,
            window_decorations_for_mode(requested_decoration_mode),
            &client_state.qh,
        );

        let raw_title = x11_surface.title();
        let title_src = if raw_title.is_empty() {
            inherited_title.unwrap_or("")
        } else {
            &raw_title
        };
        local_window.set_title(sanitize_wayland_string(
            title_src,
            MAX_WAYLAND_METADATA_BYTES,
        ));
        let raw_class = x11_surface.class();
        let class_src = if raw_class.is_empty() {
            inherited_class.unwrap_or("")
        } else {
            &raw_class
        };
        let class = sanitize_wayland_string(class_src, MAX_WAYLAND_METADATA_BYTES);
        if !class.is_empty() {
            local_window.set_app_id(class);
        }

        if let Some(parent) = parent {
            local_window.xdg_toplevel().set_parent(Some(parent));
        }

        let root_size = x11_root_geometry(x11_surface).size;
        let fixed_splash_size = (splash && root_size.w > 0 && root_size.h > 0)
            .then_some((root_size.w as u32, root_size.h as u32));
        let (mut min_size, mut max_size) = sanitize_xdg_size_hints(
            x11_surface.min_size().map(|s| (s.w, s.h)),
            x11_surface.max_size().map(|s| (s.w, s.h)),
        );
        if let Some(splash_size) = fixed_splash_size {
            if min_size.is_none() {
                min_size = Some(splash_size);
            }
            if max_size.is_none() {
                max_size = Some(splash_size);
            }
        }
        if min_size.is_some() {
            local_window.set_min_size(min_size);
        }
        if max_size.is_some() {
            local_window.set_max_size(max_size);
        }

        if x11_surface.is_maximized() {
            local_window.set_maximized();
        }
        if fullscreen || x11_surface.is_fullscreen() {
            local_window.set_fullscreen(fullscreen_output);
        }

        let desired_dialog_hint = x11_surface_dialog_hint(x11_surface);
        let mut new_toplevel = Self {
            dialog: None,
            applied_dialog_hint: DialogHint::None,
            icon: None,
            window_frame: None,
            local_window,
            frame_size: None,
            frame_wm_capabilities: None,
            frame_margin_flat: None,
            frame_offset: (0, 0).into(),
            fixed_splash_size,
            configured: false,
            decoration_behavior,
            requested_decoration_mode,
            last_configure: None,
        };
        new_toplevel.sync_dialog_hint(
            desired_dialog_hint,
            client_state.xdg_dialog_manager.as_ref(),
            &client_state.qh,
        );
        new_toplevel.local_window.commit();
        surface.role = Some(Role::XdgToplevel(new_toplevel));
        Ok(())
    }
}

impl WaylandSurface for XWaylandXdgToplevel {
    fn wl_surface(&self) -> &WlSurface {
        self.local_window.wl_surface()
    }
}

impl XdgSurface for XWaylandXdgToplevel {
    fn xdg_surface(&self) -> &SctkXdgSurface {
        self.local_window.xdg_surface()
    }
}

#[derive(Debug)]
pub struct XWaylandXdgPopup {
    pub local_popup: Popup,
    pub parent: ObjectId,
    pub configured: bool,
    pub last_geometry: Rectangle<i32, Logical>,
    pub configured_x11_loc: Point<i32>,
    pub requested_anchor_pos: (i32, i32),
    pub reposition_token: u32,
}

impl XWaylandXdgPopup {
    pub(crate) fn set_role(
        surface: &mut XWaylandSurface,
        parent: &X11ParentForPopup,
        client_state: &XwaylandClientState,
    ) -> Result<()> {
        let (geometry, grab_popup) = {
            let x11_surface = surface.get_x11_surface().location(loc!())?;
            let geometry = x11_root_geometry(x11_surface);
            let grab_popup = should_grab_popup(x11_surface.window_type());
            x11_surface.configure(None).location(loc!())?;
            (geometry, grab_popup)
        };
        let anchor = popup_anchor_point(
            Point::from_smithay(geometry.loc),
            parent.x11_loc,
            parent.frame_offset,
        );
        let positioner = configure_popup_positioner(
            &client_state.xdg_shell_state,
            geometry,
            parent.x11_loc,
            parent.frame_offset,
        )
        .location(loc!())?;

        let local_popup = Popup::from_surface(
            Some(&parent.xdg_surface),
            &positioner,
            &client_state.qh,
            surface.local_surface.take().unwrap(),
            &client_state.xdg_shell_state,
        )
        .location(loc!())?;
        if grab_popup
            && let Some((seat, serial)) = client_state.interactive_grab_seat_and_serial()
            && serial != 0
        {
            local_popup.xdg_popup().grab(&seat, serial);
        }
        local_popup.wl_surface().commit();

        let new_popup = Self {
            local_popup,
            parent: parent.surface_id.clone(),
            configured: false,
            last_geometry: geometry,
            configured_x11_loc: Point::from_smithay(geometry.loc),
            requested_anchor_pos: (anchor.x, anchor.y),
            reposition_token: 0,
        };
        surface.role = Some(Role::XdgPopup(new_popup));
        Ok(())
    }

    pub(crate) fn reposition(
        &mut self,
        xdg_shell_state: &XdgShell,
        geometry: Rectangle<i32, Logical>,
        parent_x11_loc: Point<i32>,
        parent_frame_offset: Point<i32>,
    ) -> Result<()> {
        if geometry == self.last_geometry {
            return Ok(());
        }
        let anchor = popup_anchor_point(
            Point::from_smithay(geometry.loc),
            parent_x11_loc,
            parent_frame_offset,
        );
        let positioner = configure_popup_positioner(
            xdg_shell_state,
            geometry,
            parent_x11_loc,
            parent_frame_offset,
        )
        .location(loc!())?;
        self.reposition_token = self.reposition_token.wrapping_add(1);
        self.last_geometry = geometry;
        self.configured_x11_loc = Point::from_smithay(geometry.loc);
        self.requested_anchor_pos = (anchor.x, anchor.y);
        self.local_popup
            .reposition(&positioner, self.reposition_token);
        Ok(())
    }
}

impl WaylandSurface for XWaylandXdgPopup {
    fn wl_surface(&self) -> &WlSurface {
        self.local_popup.wl_surface()
    }
}

impl XdgSurface for XWaylandXdgPopup {
    fn xdg_surface(&self) -> &SctkXdgSurface {
        self.local_popup.xdg_surface()
    }
}

impl DataDeviceHandler for WprsState {
    #[instrument(skip(self, _conn, _qh, data_device, wl_surface), level = "debug")]
    fn enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        data_device: &WlDataDevice,
        x: f64,
        y: f64,
        wl_surface: &WlSurface,
    ) {
        self.on_outer_data_device_enter(data_device, x, y, wl_surface);
    }

    #[instrument(skip(self, _conn, _qh, data_device), level = "debug")]
    fn leave(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, data_device: &WlDataDevice) {
        self.on_outer_data_device_leave(data_device);
    }

    #[instrument(skip(self, _conn, _qh, data_device), level = "debug")]
    fn motion(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        data_device: &WlDataDevice,
        x: f64,
        y: f64,
    ) {
        self.on_outer_data_device_motion(data_device, x, y);
    }

    #[instrument(skip_all, level = "debug")]
    fn selection(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        data_device: &WlDataDevice,
    ) {
        let offer = {
            let client_state = self.expect_client_state_mut();
            let Some(seat_obj) = client_state
                .seat_objects
                .iter()
                .find(|seat| seat.data_device.inner() == data_device)
            else {
                return;
            };
            seat_obj.data_device.data().selection_offer()
        };
        let Some(offer) = offer else {
            self.expect_client_state_mut().selection_offer = None;
            if let Some(xwm) = &mut self.compositor_state.xwm {
                xwm.new_selection(SelectionTarget::Clipboard, None)
                    .log_and_ignore(loc!());
            }
            return;
        };
        let mime_types = offer.with_mime_types(<[String]>::to_vec);
        let is_own = {
            let client_state = self.expect_client_state();
            is_own_selection_echo(
                client_state.selection_source.is_some(),
                client_state.selection_source_mimes.as_ref(),
                &mime_types,
            )
        };
        if is_own {
            self.x11_clipboard_pending_republish = false;
            return;
        }
        let forwarded = outer_offer_mimes_for_x11(&mime_types);
        self.x11_owned_clipboard_mimes = None;
        self.x11_clipboard_synthesized_utf8 = false;
        self.x11_clipboard_pending_republish = false;
        {
            let client_state = self.expect_client_state_mut();
            client_state.selection_offer = Some(offer);
        }
        if let Some(xwm) = &mut self.compositor_state.xwm {
            xwm.new_selection(SelectionTarget::Clipboard, Some(forwarded))
                .log_and_ignore(loc!());
        }
    }

    #[instrument(skip(self, _conn, _qh, data_device), level = "debug")]
    fn drop_performed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        data_device: &WlDataDevice,
    ) {
        self.on_outer_data_device_drop_performed(data_device);
    }
}

impl DataOfferHandler for WprsState {
    #[instrument(skip(self, _conn, _qh, offer), level = "debug")]
    fn source_actions(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        offer: &mut DragOffer,
        actions: DndAction,
    ) {
        self.on_outer_data_offer_source_actions(offer, actions);
    }

    #[instrument(skip(self, _conn, _qh, offer), level = "debug")]
    fn selected_action(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        offer: &mut DragOffer,
        actions: DndAction,
    ) {
        self.on_outer_data_offer_selected_action(offer, actions);
    }
}

impl DataSourceHandler for WprsState {
    #[instrument(skip(self, _conn, _qh, source), level = "debug")]
    fn accept_mime(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &WlDataSource,
        mime: Option<String>,
    ) {
        self.on_outer_data_source_accept_mime(source, mime);
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn send_request(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &WlDataSource,
        mime: String,
        write_pipe: WritePipe,
    ) {
        let mut write_pipe = Some(write_pipe);
        if self.on_outer_data_source_send_request(source, &mime, &mut write_pipe) {
            return;
        }
        let Some(write_pipe) = write_pipe else {
            return;
        };
        if !is_active_source(
            self.expect_client_state().selection_source.as_ref(),
            source,
            CopyPasteSource::inner,
        ) {
            debug!("ignoring send_request for inactive clipboard data source");
            return;
        }
        self.forward_x11_selection_send(
            SelectionTarget::Clipboard,
            mime,
            OwnedFd::from(write_pipe),
        );
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn cancelled(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, source: &WlDataSource) {
        if self.on_outer_data_source_cancelled(source) {
            return;
        }
        let client_state = self.expect_client_state_mut();
        if clear_if_active_source(
            &mut client_state.selection_source,
            source,
            CopyPasteSource::inner,
        ) {
            client_state.selection_source_mimes = None;
        }
    }

    #[instrument(skip(self, _conn, _qh, source), level = "debug")]
    fn dnd_dropped(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, source: &WlDataSource) {
        self.on_outer_data_source_dnd_dropped(source);
    }

    #[instrument(skip(self, _conn, _qh, source), level = "debug")]
    fn dnd_finished(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, source: &WlDataSource) {
        self.on_outer_data_source_dnd_finished(source);
    }

    #[instrument(skip(self, _conn, _qh, source), level = "debug")]
    fn action(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &WlDataSource,
        action: DndAction,
    ) {
        self.on_outer_data_source_action(source, action);
    }
}

impl PrimarySelectionDeviceHandler for WprsState {
    #[instrument(skip_all, level = "debug")]
    fn selection(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        primary_selection_device: &ZwpPrimarySelectionDeviceV1,
    ) {
        let offer = {
            let client_state = self.expect_client_state();
            if client_state.primary_selection_manager_state.is_none() {
                return;
            }
            let Some(primary_selection_device) = client_state
                .seat_objects
                .iter()
                .filter_map(|seat| seat.primary_selection_device.as_ref())
                .find(|device| device.inner() == primary_selection_device)
            else {
                return;
            };
            primary_selection_device.data().selection_offer()
        };
        let Some(offer) = offer else {
            self.expect_client_state_mut().primary_selection_offer = None;
            if let Some(xwm) = &mut self.compositor_state.xwm {
                xwm.new_selection(SelectionTarget::Primary, None)
                    .log_and_ignore(loc!());
            }
            return;
        };
        let mime_types = offer.with_mime_types(<[String]>::to_vec);
        let is_own = {
            let client_state = self.expect_client_state();
            is_own_selection_echo(
                client_state.primary_selection_source.is_some(),
                client_state.primary_selection_source_mimes.as_ref(),
                &mime_types,
            )
        };
        if is_own {
            self.x11_primary_pending_republish = false;
            return;
        }
        let forwarded = outer_offer_mimes_for_x11(&mime_types);
        self.x11_owned_primary_mimes = None;
        self.x11_primary_synthesized_utf8 = false;
        self.x11_primary_pending_republish = false;
        self.expect_client_state_mut().primary_selection_offer = Some(offer);
        if let Some(xwm) = &mut self.compositor_state.xwm {
            xwm.new_selection(SelectionTarget::Primary, Some(forwarded))
                .log_and_ignore(loc!());
        }
    }
}

impl PrimarySelectionSourceHandler for WprsState {
    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn send_request(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &ZwpPrimarySelectionSourceV1,
        mime: String,
        write_pipe: WritePipe,
    ) {
        if !is_active_source(
            self.expect_client_state().primary_selection_source.as_ref(),
            source,
            PrimarySelectionSource::inner,
        ) {
            debug!("ignoring send_request for inactive primary selection source");
            return;
        }
        self.forward_x11_selection_send(SelectionTarget::Primary, mime, OwnedFd::from(write_pipe));
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn cancelled(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &ZwpPrimarySelectionSourceV1,
    ) {
        let client_state = self.expect_client_state_mut();
        if clear_if_active_source(
            &mut client_state.primary_selection_source,
            source,
            PrimarySelectionSource::inner,
        ) {
            client_state.primary_selection_source_mimes = None;
        }
    }
}

impl WprsState {
    fn forward_x11_selection_send(
        &mut self,
        target: SelectionTarget,
        mime: String,
        write_fd: OwnedFd,
    ) {
        let synthesized = match target {
            SelectionTarget::Clipboard => self.x11_clipboard_synthesized_utf8,
            SelectionTarget::Primary => self.x11_primary_synthesized_utf8,
        };
        if mime == "text/plain;charset=utf-8" && synthesized {
            let Ok((read_fd, write_end)) = pipe_pump::create_nonblocking_read_pipe() else {
                warn!(?target, "Failed to create pipe for X11 STRING transcoding.");
                return;
            };
            let Some(xwm) = &mut self.compositor_state.xwm else {
                return;
            };
            if let Err(err) = xwm.send_selection(target, "STRING".to_string(), write_end) {
                debug!(?target, "Failed to request X11 STRING selection: {err}");
            } else {
                self.start_transcoded_selection_relay(read_fd, write_fd, latin1_to_utf8);
            }
            return;
        }
        if let Some(xwm) = &mut self.compositor_state.xwm {
            xwm.send_selection(target, mime, write_fd)
                .log_and_ignore(loc!());
        }
    }

    pub(crate) fn on_xdg_dialog_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        let Some(client_state) = self.client_state_mut() else {
            return;
        };
        if client_state.xdg_dialog_manager.is_some() {
            return;
        }
        let Some(manager) = HostXdgWmDialog::bind_runtime(&client_state.registry_state, qh, name)
        else {
            return;
        };
        client_state.xdg_dialog_manager = Some(manager);
        let Some(outer) = self.outer.as_ref() else {
            return;
        };
        let manager = outer.client_state.xdg_dialog_manager.as_ref();
        let qh = &outer.client_state.qh;
        let mut changed = false;
        for surface in self.surfaces.values_mut() {
            if let Some(x11_surface) = surface.x11_surface.as_ref()
                && let Some(Role::XdgToplevel(toplevel)) = &mut surface.role
            {
                let desired = x11_surface_dialog_hint(x11_surface);
                changed |= toplevel.sync_dialog_hint(desired, manager, qh);
            }
        }
        if changed {
            let _ = outer.client_state.conn.flush();
        }
    }

    pub(crate) fn on_xdg_dialog_global_removed(&mut self, name: u32) {
        let matches = self
            .client_state()
            .and_then(|cs| cs.xdg_dialog_manager.as_ref())
            .is_some_and(|mgr| mgr.global_name() == name);
        if !matches {
            return;
        }
        // Destroy every per-toplevel `xdg_dialog_v1` proxy strictly BEFORE
        // dropping the outer manager global so a future global re-advertisement
        // can cleanly re-materialize them.
        for surface in self.surfaces.values_mut() {
            if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                toplevel.clear_host_dialog();
            }
        }
        if let Some(outer) = self.outer.as_mut() {
            outer.client_state.xdg_dialog_manager = None;
            let _ = outer.client_state.conn.flush();
        }
    }
}

impl RegistryHandler<WprsState> for HostXdgWmDialog {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == XdgWmDialogV1::interface().name {
            data.on_xdg_dialog_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == XdgWmDialogV1::interface().name {
            data.on_xdg_dialog_global_removed(name);
        }
    }
}

smithay_client_toolkit::reexports::client::delegate_noop!(WprsState: XdgDialogV1);
smithay_client_toolkit::delegate_dispatch2!(WprsState);
smithay_client_toolkit::delegate_registry!(WprsState);

impl ProvidesRegistryState for WprsState {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.expect_client_state_mut().registry_state
    }
    registry_handlers![
        OutputState,
        SeatState,
        OuterKeyboardShortcutsInhibitManager,
        OuterPointerConstraintsManager,
        OuterRelativePointerManager,
        OuterPointerWarpManager,
        OuterTabletManager,
        OuterXdgActivation,
        OuterToplevelIconManager,
        OuterAlphaModifierManager,
        OuterCursorShapeManager,
        OuterViewporter,
        OuterFractionalScaleManager,
        OuterDmabufManager,
        OuterSyncobjManager,
        HostXdgWmDialog,
    ];
}

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;
