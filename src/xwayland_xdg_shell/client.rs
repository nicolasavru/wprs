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

use std::num::NonZeroU32;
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
use smithay::input::pointer::PointerTarget;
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
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource;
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
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::XWaylandSurface;
use crate::xwayland_xdg_shell::compositor::DecorationBehavior;
use crate::xwayland_xdg_shell::compositor::clear_seat_focus_and_selection;
use crate::xwayland_xdg_shell::reconnect::InitialOuterSyncData;
use crate::xwayland_xdg_shell::compositor::focus_seat_with_selection;
use crate::xwayland_xdg_shell::compositor::X11ParentForPopup;
use crate::xwayland_xdg_shell::compositor::popup_parent_origin;
use crate::xwayland_xdg_shell::decoration::MotifDecorationPolicy;
use crate::xwayland_xdg_shell::decoration::handle_window_frame_pointer_event;
use crate::xwayland_xdg_shell::decoration::should_decorate_toplevel;
use crate::xwayland_xdg_shell::dnd::XWaylandDndState;
use crate::xwayland_xdg_shell::dnd::XWaylandPointerFocus;
use crate::xwayland_xdg_shell::dnd::should_suppress_leave_button_release;
use crate::xwayland_xdg_shell::dnd::x11_surface_accepts_input;
use crate::xwayland_xdg_shell::keyboard_grab::OuterKeyboardShortcutsInhibitManager;
use crate::xwayland_xdg_shell::reconnect::RetainedBuffer;
use crate::xwayland_xdg_shell::shape::apply_bounding_shape_mask;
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
/// 3. `x11_surface.geometry().size` when positive (avoids squashing newly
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

pub(crate) const POPUP_CONSTRAINT_ADJUSTMENT: ConstraintAdjustment = ConstraintAdjustment::SlideX
    .union(ConstraintAdjustment::SlideY)
    .union(ConstraintAdjustment::FlipX)
    .union(ConstraintAdjustment::FlipY);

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
    positioner.set_reactive();
    Ok(positioner)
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
    pub(crate) primary_selection_offer: Option<PrimarySelectionOffer>,
    pub(crate) primary_selection_source: Option<PrimarySelectionSource>,
    pub(crate) keyboard_shortcuts_inhibit_manager: Option<OuterKeyboardShortcutsInhibitManager>,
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

    pub(crate) seat_objects: Vec<SeatObject<ThemedPointer>>,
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
            Some(SlotPool::new(3840 * 2160, &shm_state).context(loc!(), "failed to create pool")?);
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
            primary_selection_offer: None,
            primary_selection_source: None,
            keyboard_shortcuts_inhibit_manager,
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

            seat_objects: Vec::new(),
            cursor_icon: None,
        })
    }

    pub(crate) fn interactive_grab_seat_and_serial(&self) -> Option<(WlSeat, u32)> {
        if let Some((seat, serial)) = &self.last_pointer_press {
            return Some((seat.clone(), *serial));
        }
        let seat = self
            .last_implicit_grab_seat
            .clone()
            .or_else(|| self.seat_objects.last().map(|s| s.seat.clone()))?;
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
        let scale = new_factor.max(1) as f64;
        let buffer_attached = xwayland_surface.buffer_attached;
        let committed_size = buffer_attached
            .then(|| {
                xwayland_surface
                    .buffer
                    .as_ref()
                    .map(|b| (b.metadata.width, b.metadata.height))
            })
            .flatten();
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

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &WlSurface,
        time: u32,
    ) {
        if let Some(compositor_surface_id) = self.surface_bimap.get_by_right(&surface.id()) {
            let xwayland_surface = self.surfaces.get(compositor_surface_id).unwrap();
            if let Some(x11_surface) = &xwayland_surface.x11_surface
                && let Some(wl_surface) = x11_surface.wl_surface()
            {
                compositor::with_states(&wl_surface, |surface_data| {
                    for callback in surface_data
                        .cached_state
                        .get::<SurfaceAttributes>()
                        .current()
                        .frame_callbacks
                        .drain(..)
                    {
                        debug!(
                            "Sending callback for client surface {:?}, compositor surface {:?}: {:?}.",
                            surface.id(),
                            xwayland_surface.wl_surface().id(),
                            callback.id()
                        );
                        callback
                            .done(self.compositor_state.start_time.elapsed().as_millis() as u32);
                    }
                });
            }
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
        let output_info = self.output_state().info(&output).unwrap();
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
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn update_output(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, output: WlOutput) {
        let output_info = self.output_state().info(&output).unwrap();
        self.compositor_state
            .update_output(OutputInfo::from_sctk(output_info));
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn output_destroyed(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, output: WlOutput) {
        let output_info = self.output_state().info(&output).unwrap();
        let output_id = output_info.id;
        let removed = self
            .compositor_state
            .destroy_output(OutputInfo::from_sctk(output_info));
        self.remove_output_from_surfaces(output_id, removed.as_ref());
    }
}

impl WindowHandler for WprsState {
    fn request_close(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, window: &Window) {
        let compositor_surface_id = self
            .surface_bimap
            .get_by_right(&window.wl_surface().id())
            .unwrap();
        let xwayland_surface = self.surfaces.get_mut(compositor_surface_id).unwrap();
        let x11_surface = &xwayland_surface.x11_surface.as_ref().unwrap();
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
        let surface_output_ids = &xwayland_surface.output_ids;
        let committed_size = xwayland_surface
            .buffer_attached
            .then(|| {
                xwayland_surface
                    .buffer
                    .as_ref()
                    .map(|buffer| (buffer.metadata.width, buffer.metadata.height))
            })
            .flatten();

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
            xwayland_surface
                .buffer
                .as_ref()
                .map(|buffer| &buffer.metadata),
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

        if let Some(frame) = xdg_toplevel.window_frame.as_mut()
            && !frame.is_hidden()
            && frame.is_dirty()
        {
            frame.draw();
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
        if xdg_toplevel.configured {
            if size_unchanged {
                xdg_toplevel.local_window.wl_surface().commit();
            }
            return;
        }

        xdg_toplevel.configured = true;
        xwayland_surface.commit_buffer(&client_state.qh);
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

        let x11_surface = log_and_return!(xwayland_surface.get_x11_surface());
        let geo = if x11_surface.is_override_redirect() {
            None
        } else {
            let x11_loc = match parent_origin {
                Some((parent_x11_loc, parent_frame_offset)) => popup_configure_to_x11_loc(
                    configure.position,
                    parent_x11_loc,
                    parent_frame_offset,
                ),
                None => configure.position.into(),
            };
            Some(Rectangle::new(
                x11_loc.into_smithay(),
                (configure.width, configure.height).into(),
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
        if let Some(geo) = geo {
            xdg_popup.last_geometry = geo;
        }

        // The code below commits the buffer we received but couldn't attach
        // because we hadn't received our initial commit. In the normal
        // configure case, the above code will have sent some X11 configure
        // events and the xwayland can commit in response if so desires.
        if xdg_popup.configured {
            return;
        }

        xdg_popup.configured = true;

        let qh = self
            .outer
            .as_ref()
            .expect("Outer Wayland callback invoked while detached.")
            .client_state
            .qh
            .clone();
        xwayland_surface.commit_buffer(&qh);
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
            println!("Set keyboard capability");
            let keyboard = client_state
                .seat_state
                .get_keyboard(qh, &seat, None)
                .expect("Failed to create keyboard");
            seat_obj.keyboard.replace(keyboard);
        }

        if capability == Capability::Pointer && seat_obj.pointer.is_none() {
            println!("Set pointer capability");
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
            seat_obj.pointer.replace(themed_pointer);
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
        if let Some(seat_obj) = self
            .expect_client_state_mut()
            .seat_objects
            .iter_mut()
            .find(|s| s.seat == seat)
        {
            match capability {
                Capability::Keyboard if let Some(k) = seat_obj.keyboard.take() => {
                    k.release();
                },
                Capability::Pointer if let Some(p) = seat_obj.pointer.take() => {
                    p.pointer().release();
                },
                _ => {},
            }
        }
    }

    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, seat: WlSeat) {
        // Destroy outer DnD proxies and `zwp_keyboard_shortcuts_inhibitor_v1`
        // proxies strictly before releasing `wl_data_device` / `wl_seat`.
        self.on_dnd_seat_removed(&seat);
        self.on_outer_seat_removed_keyboard_shortcuts_inhibit(&seat.id());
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
    }
}

impl KeyboardHandler for WprsState {
    fn enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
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

        let Some(compositor_surface_id) = self.surface_bimap.get_by_right(&surface.id()).cloned()
        else {
            // surface was already destroyed
            return;
        };
        let Some(xwayland_surface) = self.surfaces.get(&compositor_surface_id) else {
            return;
        };
        let x11_surface = log_and_return!(xwayland_surface.get_x11_surface()).clone();
        let Some(client) = x11_surface.wl_surface().and_then(|s| s.client()) else {
            return;
        };
        {
            let client_state = self.expect_client_state_mut();
            client_state.last_keyboard_surface = Some(compositor_surface_id);
            client_state.last_implicit_grab_serial = serial;
        }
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

                x11_for_activate.set_activated(true).unwrap();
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
        if let Some(xwayland_surface) =
            xsurface_from_client_surface(&self.surface_bimap, &mut self.surfaces, surface)
            && let Ok(x11_surface) = xwayland_surface.get_x11_surface()
        {
            x11_surface.set_activated(false).log_and_ignore(loc!());
        }
        let _ = log_and_return!(
            self.compositor_state
                .seat
                .get_keyboard()
                .ok_or("seat has no keyboard")
        );

        let dh = self.compositor_state.dh.clone();
        let seat = self.compositor_state.seat.clone();
        clear_seat_focus_and_selection(&dh, &seat, self);
        log_and_return!(self.release_all_pressed_keys());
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
                handle_window_frame_pointer_event(self, conn, pointer, event)
                    .log_and_ignore(loc!());
                continue;
            };
            let has_mapped_popup_children = self.has_mapped_popup_children(&compositor_surface_id);
            let Some(xwayland_surface) = self.surfaces.get(&compositor_surface_id) else {
                continue;
            };
            let Ok(x11_surface) = xwayland_surface.get_x11_surface().cloned() else {
                continue;
            };
            let surface_loc = x11_surface.geometry().loc;
            let global_loc = pointer_global_location(surface_loc, event.position);
            handled_xwayland_event = true;

            match event.kind {
                PointerEventKind::Enter { serial } => {
                    if !x11_surface_accepts_input(&x11_surface, event.position) {
                        continue;
                    }
                    {
                        let client_state = self.expect_client_state_mut();
                        client_state.last_enter_serial = serial;
                        client_state.last_pointer_surface = Some(compositor_surface_id);
                        client_state.dnd.last_global_pointer_loc = global_loc;
                    }
                    if should_raise_window_on_enter(
                        x11_surface.is_override_redirect(),
                        has_mapped_popup_children,
                    ) && let Some(xwm) = self.compositor_state.xwm.as_mut()
                    {
                        xwm.raise_window(&x11_surface).log_and_ignore(loc!());
                    }
                    compositor_pointer.motion(
                        self,
                        Some((XWaylandPointerFocus::X11(x11_surface), surface_loc.to_f64())),
                        &MotionEvent {
                            location: global_loc,
                            serial: SERIAL_COUNTER.next_serial(),
                            time: InputTime::from_millis(0), // unused
                        },
                    );
                },
                PointerEventKind::Leave { serial: _ } => {
                    if self.is_inner_x11_dnd_grab_active() && !self.has_active_outer_drag() {
                        let _ = self.try_flush_pending_outgoing_drag(true);
                    }
                    if should_suppress_leave_button_release(self.has_active_outer_drag()) {
                        // Outer Wayland `start_drag` sends `wl_pointer.leave`
                        // while the host compositor holds the drag grab; keep
                        // pressed buttons and the inner XWM `DnDGrab` intact.
                        continue;
                    }
                    let serial = SERIAL_COUNTER.next_serial();
                    if !has_xwayland_enter && !self.compositor_state.pressed_buttons.is_empty() {
                        let time = InputTime::from_millis(
                            self.compositor_state.start_time.elapsed().as_millis() as u32,
                        );
                        let buttons: Vec<u32> =
                            self.compositor_state.pressed_buttons.drain().collect();
                        for button in buttons {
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
                    compositor_pointer.motion(
                        self,
                        None,
                        &MotionEvent {
                            location: global_loc,
                            serial,
                            time: InputTime::from_millis(0), // unused
                        },
                    );
                },
                PointerEventKind::Motion { time } => {
                    self.expect_client_state_mut().dnd.last_global_pointer_loc = global_loc;
                    if self.on_inner_dnd_probe_motion(
                        global_loc,
                        0.into(),
                        InputTime::from_millis(time),
                    ) {
                        continue;
                    }
                    if !x11_surface_accepts_input(&x11_surface, event.position) {
                        continue;
                    }
                    compositor_pointer.motion(
                        self,
                        Some((XWaylandPointerFocus::X11(x11_surface), surface_loc.to_f64())),
                        &MotionEvent {
                            location: global_loc,
                            serial: 0.into(), // unused
                            time: InputTime::from_millis(time),
                        },
                    );
                },
                PointerEventKind::Press {
                    time,
                    button,
                    serial,
                } => {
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
                    let time = InputTime::from_millis(time);
                    self.compositor_state.pressed_buttons.remove(&button);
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
                        && x11_surface_accepts_input(&x11_surface, event.position)
                    {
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
                } => x11_surface.axis(
                    &compositor_seat,
                    self,
                    compositor_utils::build_axis_frame(
                        InputTime::from_millis(time),
                        AxisScroll::from_sctk(horizontal),
                        AxisScroll::from_sctk(vertical),
                        source.map(AxisSource::from_sctk),
                    ),
                ),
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

    pub fn commit(&self) {
        self.wl_surface().commit();
    }

    pub fn frame(&self, qh: &QueueHandle<WprsState>) {
        self.wl_surface()
            .frame(qh, FrameCallbackData(self.wl_surface().clone()));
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
    frame.set_title(title);
    let scale = surface_scale_factor(base_surface.wl_surface());
    if scale > 1.0 {
        frame.set_scaling_factor(scale);
    }
    Ok(frame)
}

#[derive(Debug)]
pub struct XWaylandXdgToplevel {
    // Declared ahead of `local_window` so `xdg_dialog_v1.destroy` is always
    // sent strictly before `xdg_toplevel.destroy` / `wl_surface.destroy`.
    pub(crate) dialog: Option<HostXdgDialog>,
    pub(crate) applied_dialog_hint: DialogHint,
    pub local_window: Window,
    pub window_frame: Option<AdwaitaFrame<WprsState>>,
    pub(crate) frame_size: Option<(NonZeroU32, NonZeroU32)>,
    pub(crate) frame_wm_capabilities: Option<WindowManagerCapabilities>,
    pub(crate) frame_margin_flat: Option<bool>,
    pub frame_offset: Point<i32>,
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
        buffer_metadata: Option<&BufferMetadata>,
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
            window_frame.set_title(x11_surface.title());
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
        let x11_size = x11_surface.geometry().size;
        let (width, height) = resolve_toplevel_inner_size(
            configure.map_or((None, None), |c| c.new_size),
            buffer_metadata.map(|b| (b.width, b.height)),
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

        Ok((width as i32, height as i32))
    }

    #[instrument(skip_all, level = "debug")]
    pub fn disable_decoration(
        &mut self,
        x11_surface: &X11Surface,
        configure: Option<&WindowConfigure>,
        buffer_metadata: Option<&BufferMetadata>,
        x11_location: impl FnOnce(i32, i32) -> Point<i32>,
    ) -> Result<(i32, i32)> {
        if let Some(window_frame) = self.window_frame.as_mut() {
            window_frame.set_hidden(true);
        }
        self.frame_size = None;
        self.frame_offset = (0, 0).into();

        let x11_size = x11_surface.geometry().size;
        let (width, height) = resolve_toplevel_inner_size(
            configure.map_or((None, None), |c| c.new_size),
            buffer_metadata.map(|b| (b.width, b.height)),
            (x11_size.w, x11_size.h),
            |w, h| (Some(w), Some(h)),
        );
        let width = width.get() as i32;
        let height = height.get() as i32;

        let loc = x11_location(width, height);
        x11_surface
            .configure(Rectangle::new(loc.into_smithay(), (width, height).into()))
            .location(loc!())?;

        self.local_window
            .xdg_surface()
            .set_window_geometry(0, 0, width, height);

        Ok((width, height))
    }

    pub fn apply_decoration(
        &mut self,
        x11_surface: &X11Surface,
        configure: Option<&WindowConfigure>,
        buffer_metadata: Option<&BufferMetadata>,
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
                        buffer_metadata,
                        committed_size,
                        client_state,
                        x11_location,
                    )
                } else {
                    self.disable_decoration(
                        x11_surface,
                        Some(configure),
                        buffer_metadata,
                        x11_location,
                    )
                }
            },
            DecorationBehavior::AlwaysEnabled => self.enable_decorations(
                x11_surface,
                configure,
                buffer_metadata,
                committed_size,
                client_state,
                x11_location,
            ),
            DecorationBehavior::Auto | DecorationBehavior::AlwaysDisabled => {
                self.disable_decoration(x11_surface, configure, buffer_metadata, x11_location)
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

    pub fn sync_size_hints(&self, x11_surface: &X11Surface) {
        let (min_size, max_size) = sanitize_xdg_size_hints(
            x11_surface.min_size().map(|s| (s.w, s.h)),
            x11_surface.max_size().map(|s| (s.w, s.h)),
        );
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

    pub fn set_role(
        surface: &mut XWaylandSurface,
        parent: Option<&XdgToplevel>,
        client_state: &XwaylandClientState,
        decoration_behavior: DecorationBehavior,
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

        local_window.set_title(x11_surface.title());
        let class = x11_surface.class();
        if !class.is_empty() {
            local_window.set_app_id(class);
        }

        if let Some(parent) = parent {
            local_window.xdg_toplevel().set_parent(Some(parent));
        }

        let (min_size, max_size) = sanitize_xdg_size_hints(
            x11_surface.min_size().map(|s| (s.w, s.h)),
            x11_surface.max_size().map(|s| (s.w, s.h)),
        );
        if min_size.is_some() {
            local_window.set_min_size(min_size);
        }
        if max_size.is_some() {
            local_window.set_max_size(max_size);
        }

        if x11_surface.is_maximized() {
            local_window.set_maximized();
        }
        if x11_surface.is_fullscreen() {
            local_window.set_fullscreen(None);
        }

        let desired_dialog_hint = x11_surface_dialog_hint(x11_surface);
        let mut new_toplevel = Self {
            dialog: None,
            applied_dialog_hint: DialogHint::None,
            local_window,
            window_frame: None,
            frame_size: None,
            frame_wm_capabilities: None,
            frame_margin_flat: None,
            frame_offset: (0, 0).into(),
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
    pub reposition_token: u32,
}

impl XWaylandXdgPopup {
    pub(crate) fn set_role(
        surface: &mut XWaylandSurface,
        parent: &X11ParentForPopup,
        xdg_shell_state: &XdgShell,
        qh: &QueueHandle<WprsState>,
    ) -> Result<()> {
        let x11_surface = &surface.get_x11_surface().location(loc!())?;
        let geometry = x11_surface.geometry();
        let positioner = configure_popup_positioner(
            xdg_shell_state,
            geometry,
            parent.x11_loc,
            parent.frame_offset,
        )
        .location(loc!())?;

        x11_surface.configure(None).location(loc!())?;

        let local_popup = Popup::from_surface(
            Some(&parent.xdg_surface),
            &positioner,
            qh,
            surface.local_surface.take().unwrap(),
            xdg_shell_state,
        )
        .location(loc!())?;
        local_popup.wl_surface().commit();

        let new_popup = Self {
            local_popup,
            parent: parent.surface_id.clone(),
            configured: false,
            last_geometry: geometry,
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
        let positioner = configure_popup_positioner(
            xdg_shell_state,
            geometry,
            parent_x11_loc,
            parent_frame_offset,
        )
        .location(loc!())?;
        self.reposition_token = self.reposition_token.wrapping_add(1);
        self.last_geometry = geometry;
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
        if mime_types
            .iter()
            .any(|mime| mime == "_xwayland_xdg_shell_marker")
        {
            self.x11_clipboard_pending_republish = false;
            return;
        }
        self.x11_owned_clipboard_mimes = None;
        self.x11_clipboard_pending_republish = false;
        self.expect_client_state_mut().selection_offer = Some(offer);
        if let Some(xwm) = &mut self.compositor_state.xwm {
            xwm.new_selection(SelectionTarget::Clipboard, Some(mime_types))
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
        if let Some(xwm) = &mut self.compositor_state.xwm {
            xwm.send_selection(SelectionTarget::Clipboard, mime, write_pipe.into())
                .log_and_ignore(loc!());
        }
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn cancelled(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, source: &WlDataSource) {
        if self.on_outer_data_source_cancelled(source) {
            return;
        }
        clear_if_active_source(
            &mut self.expect_client_state_mut().selection_source,
            source,
            CopyPasteSource::inner,
        );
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
        if mime_types
            .iter()
            .any(|mime| mime == "_xwayland_xdg_shell_marker")
        {
            self.x11_primary_pending_republish = false;
            return;
        }
        self.x11_owned_primary_mimes = None;
        self.x11_primary_pending_republish = false;
        self.expect_client_state_mut().primary_selection_offer = Some(offer);
        if let Some(xwm) = &mut self.compositor_state.xwm {
            xwm.new_selection(SelectionTarget::Primary, Some(mime_types))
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
        if let Some(xwm) = &mut self.compositor_state.xwm {
            xwm.send_selection(SelectionTarget::Primary, mime, write_pipe.into())
                .log_and_ignore(loc!());
        }
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn cancelled(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &ZwpPrimarySelectionSourceV1,
    ) {
        clear_if_active_source(
            &mut self.expect_client_state_mut().primary_selection_source,
            source,
            PrimarySelectionSource::inner,
        );
    }
}

impl WprsState {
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
        HostXdgWmDialog,
    ];
}

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;
