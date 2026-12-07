use std::num::NonZeroU32;
use std::time::Duration;

use sctk_adwaita::AdwaitaFrame;
use smithay::utils::Logical;
use smithay::utils::Rectangle;
use smithay::utils::Serial;
use smithay::xwayland::X11Surface;
use smithay::xwayland::xwm::MwmDecorationsHint;
use smithay::xwayland::xwm::MwmFunctionsHint;
use smithay::xwayland::xwm::MwmHints;
use smithay_client_toolkit::compositor::SurfaceData;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::csd_frame::CursorIcon;
use smithay_client_toolkit::reexports::csd_frame::DecorationsFrame;
use smithay_client_toolkit::reexports::csd_frame::FrameAction;
use smithay_client_toolkit::reexports::csd_frame::FrameClick;
use smithay_client_toolkit::reexports::csd_frame::ResizeEdge;
use smithay_client_toolkit::reexports::csd_frame::WindowManagerCapabilities;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::ResizeEdge as SctkResizeEdge;
use smithay_client_toolkit::seat::pointer::BTN_LEFT;
use smithay_client_toolkit::seat::pointer::BTN_RIGHT;
use smithay_client_toolkit::seat::pointer::PointerData;
use smithay_client_toolkit::seat::pointer::PointerEvent;
use smithay_client_toolkit::seat::pointer::PointerEventKind;
use smithay_client_toolkit::shell::xdg::window::DecorationMode;
use tracing::warn;

use crate::prelude::*;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::client::Role;
use crate::xwayland_xdg_shell::client::XWaylandSubSurface;
use crate::xwayland_xdg_shell::client::XWaylandXdgToplevel;
use crate::xwayland_xdg_shell::client::XwaylandClientState;
use crate::xwayland_xdg_shell::compositor::DecorationBehavior;
use crate::xwayland_xdg_shell::xsurface_from_client_surface;

/// Window-decoration and window-management capabilities derived from an X11
/// window's `_MOTIF_WM_HINTS` property.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) struct MotifDecorationPolicy {
    pub(crate) wants_wm_decorations: bool,
    pub(crate) resizable: bool,
    pub(crate) movable: bool,
    pub(crate) allow_minimize: bool,
    pub(crate) allow_maximize: bool,
    pub(crate) allow_menu: bool,
    pub(crate) allow_close: bool,
}

const ALL_MWM_DECOR_PARTS: MwmDecorationsHint = MwmDecorationsHint::BORDER
    .union(MwmDecorationsHint::RESIZEH)
    .union(MwmDecorationsHint::TITLE)
    .union(MwmDecorationsHint::MENU)
    .union(MwmDecorationsHint::MINIMIZE)
    .union(MwmDecorationsHint::MAXIMIZE);

const ALL_MWM_FUNCTIONS: MwmFunctionsHint = MwmFunctionsHint::RESIZE
    .union(MwmFunctionsHint::MOVE)
    .union(MwmFunctionsHint::MINIMIZE)
    .union(MwmFunctionsHint::MAXIMIZE)
    .union(MwmFunctionsHint::CLOSE);

fn effective_mwm_decorations(decorations: Option<MwmDecorationsHint>) -> MwmDecorationsHint {
    match decorations {
        None => ALL_MWM_DECOR_PARTS,
        Some(bits) if bits.contains(MwmDecorationsHint::ALL) => {
            ALL_MWM_DECOR_PARTS.difference(bits)
        },
        Some(bits) => bits.intersection(ALL_MWM_DECOR_PARTS),
    }
}

fn effective_mwm_functions(functions: Option<MwmFunctionsHint>) -> MwmFunctionsHint {
    match functions {
        None => ALL_MWM_FUNCTIONS,
        Some(bits) if bits.contains(MwmFunctionsHint::ALL) => ALL_MWM_FUNCTIONS.difference(bits),
        Some(bits) => bits.intersection(ALL_MWM_FUNCTIONS),
    }
}

impl MotifDecorationPolicy {
    /// Evaluates `_MOTIF_WM_HINTS`, honoring Motif `MWM_DECOR_ALL` /
    /// `MWM_FUNC_ALL` exclusion semantics.
    pub(crate) fn from_hints(hints: &MwmHints) -> Self {
        let decor = effective_mwm_decorations(hints.decorations);
        let funcs = effective_mwm_functions(hints.functions);
        Self {
            // Wayland SSD and `AdwaitaFrame` always draw a titlebar, so
            // windows that omit `MWM_DECOR_TITLE` (including `decorations == 0`
            // and border-only windows) stay undecorated under `Auto`.
            wants_wm_decorations: decor.contains(MwmDecorationsHint::TITLE),
            resizable: decor.contains(MwmDecorationsHint::RESIZEH)
                && funcs.contains(MwmFunctionsHint::RESIZE),
            movable: funcs.contains(MwmFunctionsHint::MOVE),
            allow_minimize: decor.contains(MwmDecorationsHint::MINIMIZE)
                && funcs.contains(MwmFunctionsHint::MINIMIZE),
            allow_maximize: decor.contains(MwmDecorationsHint::MAXIMIZE)
                && funcs.contains(MwmFunctionsHint::MAXIMIZE),
            allow_menu: decor.contains(MwmDecorationsHint::MENU),
            allow_close: funcs.contains(MwmFunctionsHint::CLOSE),
        }
    }

    pub(crate) fn for_x11_surface(surface: &X11Surface) -> Self {
        Self::from_hints(&surface.motif_hints())
    }

    pub(crate) fn filter_wm_capabilities(
        &self,
        mut capabilities: WindowManagerCapabilities,
    ) -> WindowManagerCapabilities {
        if !self.allow_minimize {
            capabilities.remove(WindowManagerCapabilities::MINIMIZE);
        }
        if !self.allow_maximize {
            capabilities.remove(WindowManagerCapabilities::MAXIMIZE);
        }
        if !self.allow_menu {
            capabilities.remove(WindowManagerCapabilities::WINDOW_MENU);
        }
        capabilities
    }

    pub(crate) fn allows_frame_action(&self, action: &FrameAction) -> bool {
        match action {
            FrameAction::Move => self.movable,
            FrameAction::Resize(_) => self.resizable,
            FrameAction::Minimize => self.allow_minimize,
            FrameAction::Maximize | FrameAction::UnMaximize => self.allow_maximize,
            FrameAction::ShowMenu(_, _) => self.allow_menu,
            FrameAction::Close => self.allow_close,
            _ => true,
        }
    }
}

/// Determines whether `xwayland-xdg-shell` should draw its `AdwaitaFrame` for
/// a configured `xdg_toplevel` given the host's configured decoration mode.
pub(crate) fn should_decorate_toplevel(
    behavior: DecorationBehavior,
    host_mode: DecorationMode,
    policy: MotifDecorationPolicy,
) -> bool {
    match behavior {
        DecorationBehavior::Auto => {
            host_mode == DecorationMode::Client && policy.wants_wm_decorations
        },
        DecorationBehavior::AlwaysEnabled => true,
        DecorationBehavior::AlwaysDisabled => false,
    }
}

/// Determines whether `xwayland-xdg-shell` should draw an `AdwaitaFrame` on a
/// transient X11 subsurface.
pub(crate) fn should_decorate_subsurface(
    behavior: DecorationBehavior,
    is_override_redirect: bool,
    policy: MotifDecorationPolicy,
) -> bool {
    if is_override_redirect {
        return false;
    }
    match behavior {
        DecorationBehavior::Auto => policy.wants_wm_decorations,
        DecorationBehavior::AlwaysEnabled => true,
        DecorationBehavior::AlwaysDisabled => false,
    }
}

/// Which window edges a grabbed `AdwaitaFrame` border subsurface's surface
/// origin tracks as the subsurface geometry changes.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum SubSurfaceResizeAnchor {
    /// Origin tracks `(geo.loc.x, geo.loc.y)` (`Top` and `Left` parts).
    TopLeft,
    /// Origin tracks `(geo.loc.x + geo.size.w, geo.loc.y)` (`Right` part).
    TopRight,
    /// Origin tracks `(geo.loc.x, geo.loc.y + geo.size.h)` (`Bottom` part).
    BottomLeft,
}

/// Active interactive resize state for a decorated [`XWaylandSubSurface`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubSurfaceResizeState {
    pub edge: ResizeEdge,
    pub anchor: SubSurfaceResizeAnchor,
    pub start_geometry: Rectangle<i32, Logical>,
    pub start_pointer: (f64, f64),
}

pub(crate) fn detect_resize_anchor<S>(
    frame: &mut AdwaitaFrame<S>,
    surface_id: &ObjectId,
    pos: (f64, f64),
) -> SubSurfaceResizeAnchor
where
    AdwaitaFrame<S>: DecorationsFrame,
{
    // `sctk-adwaita` places `Top` at `(-E, -(H+E))`, `Left` at `(-E, -H)`,
    // `Right` at `(width, -H)`, and `Bottom` at `(-E, height)`, and lets both
    // `Left`/`Right` and `Top`/`Bottom` emit corner resize edges. Probe extreme
    // surface-local coordinates to identify which part owns `surface_id`, then
    // restore the real pointer position (border probes never hit header buttons
    // so `dirty` is unchanged).
    let anchor = if frame.click_point_moved(Duration::ZERO, surface_id, -1.0, f64::MAX)
        == Some(CursorIcon::SeResize)
    {
        SubSurfaceResizeAnchor::TopRight
    } else if frame.click_point_moved(Duration::ZERO, surface_id, f64::MAX, -1.0)
        == Some(CursorIcon::SeResize)
    {
        SubSurfaceResizeAnchor::BottomLeft
    } else {
        SubSurfaceResizeAnchor::TopLeft
    };
    let _ = frame.click_point_moved(Duration::ZERO, surface_id, pos.0, pos.1);
    anchor
}

pub(crate) fn resize_edge_cursor(edge: ResizeEdge) -> CursorIcon {
    match edge {
        ResizeEdge::Top => CursorIcon::NResize,
        ResizeEdge::TopRight => CursorIcon::NeResize,
        ResizeEdge::Right => CursorIcon::EResize,
        ResizeEdge::BottomRight => CursorIcon::SeResize,
        ResizeEdge::Bottom => CursorIcon::SResize,
        ResizeEdge::BottomLeft => CursorIcon::SwResize,
        ResizeEdge::Left => CursorIcon::WResize,
        ResizeEdge::TopLeft => CursorIcon::NwResize,
        _ => CursorIcon::Default,
    }
}

/// Computes the target X11 geometry for an interactive [`XWaylandSubSurface`]
/// border drag, compensating for how the grabbed [`AdwaitaFrame`] border
/// subsurface's root origin moves as `cur_geo` changes from `start_geo`.
pub(crate) fn compute_subsurface_resize_geometry(
    start_geo: Rectangle<i32, Logical>,
    cur_geo: Rectangle<i32, Logical>,
    edge: ResizeEdge,
    anchor: SubSurfaceResizeAnchor,
    start_pointer: (f64, f64),
    cur_pointer: (f64, f64),
    min_size: Option<(i32, i32)>,
    max_size: Option<(i32, i32)>,
) -> Rectangle<i32, Logical> {
    // Compute how far the grabbed border subsurface's root origin shifted from
    // `start_geo` to `cur_geo` so `cur_pointer` maps back to total displacement.
    let origin_shift_x = match anchor {
        SubSurfaceResizeAnchor::TopRight => {
            (cur_geo.loc.x + cur_geo.size.w) - (start_geo.loc.x + start_geo.size.w)
        },
        SubSurfaceResizeAnchor::TopLeft | SubSurfaceResizeAnchor::BottomLeft => {
            cur_geo.loc.x - start_geo.loc.x
        },
    };
    let origin_shift_y = match anchor {
        SubSurfaceResizeAnchor::BottomLeft => {
            (cur_geo.loc.y + cur_geo.size.h) - (start_geo.loc.y + start_geo.size.h)
        },
        SubSurfaceResizeAnchor::TopLeft | SubSurfaceResizeAnchor::TopRight => {
            cur_geo.loc.y - start_geo.loc.y
        },
    };

    let total_dx = (cur_pointer.0 - start_pointer.0).round() as i32 + origin_shift_x;
    let total_dy = (cur_pointer.1 - start_pointer.1).round() as i32 + origin_shift_y;

    let min_w = min_size.map_or(1, |(w, _)| w).max(1);
    let min_h = min_size.map_or(1, |(_, h)| h).max(1);
    let max_w = max_size
        .and_then(|(w, _)| (w >= min_w).then_some(w))
        .unwrap_or(i32::MAX);
    let max_h = max_size
        .and_then(|(_, h)| (h >= min_h).then_some(h))
        .unwrap_or(i32::MAX);

    let (new_x, new_w) = match edge {
        ResizeEdge::Left | ResizeEdge::TopLeft | ResizeEdge::BottomLeft => {
            let w = start_geo
                .size
                .w
                .saturating_sub(total_dx)
                .clamp(min_w, max_w);
            (start_geo.loc.x + (start_geo.size.w - w), w)
        },
        ResizeEdge::Right | ResizeEdge::TopRight | ResizeEdge::BottomRight => {
            let w = start_geo
                .size
                .w
                .saturating_add(total_dx)
                .clamp(min_w, max_w);
            (start_geo.loc.x, w)
        },
        _ => (start_geo.loc.x, start_geo.size.w),
    };

    let (new_y, new_h) = match edge {
        ResizeEdge::Top | ResizeEdge::TopLeft | ResizeEdge::TopRight => {
            let h = start_geo
                .size
                .h
                .saturating_sub(total_dy)
                .clamp(min_h, max_h);
            (start_geo.loc.y + (start_geo.size.h - h), h)
        },
        ResizeEdge::Bottom | ResizeEdge::BottomLeft | ResizeEdge::BottomRight => {
            let h = start_geo
                .size
                .h
                .saturating_add(total_dy)
                .clamp(min_h, max_h);
            (start_geo.loc.y, h)
        },
        _ => (start_geo.loc.y, start_geo.size.h),
    };

    Rectangle::new((new_x, new_y).into(), (new_w, new_h).into())
}

fn parent(surface: &WlSurface) -> Option<&WlSurface> {
    surface.data::<SurfaceData<()>>()?.parent_surface()
}

fn surface_tree_root(surface: &WlSurface) -> &WlSurface {
    let mut surface = surface;
    while let Some(parent) = parent(surface) {
        surface = parent;
    }
    surface
}

#[instrument(skip(state, conn, pointer), level = "debug")]
pub fn handle_window_frame_pointer_event(
    state: &mut WprsState,
    conn: &Connection,
    qh: &QueueHandle<WprsState>,
    pointer: &WlPointer,
    event: &PointerEvent,
) -> Result<()> {
    let parent_surface = parent(&event.surface).unwrap_or(surface_tree_root(&event.surface));
    let Some(xwayland_surface) =
        xsurface_from_client_surface(&state.surface_bimap, &mut state.surfaces, parent_surface)
    else {
        info!("frame owner not found");
        return Ok(());
    };

    let Some(outer) = state.outer.as_mut() else {
        return Ok(());
    };
    let Some(x11_surface) = xwayland_surface.x11_surface.as_ref().cloned() else {
        return Ok(());
    };
    match &mut xwayland_surface.role {
        Some(Role::SubSurface(subsurface)) => {
            subsurface
                .handle_pointer_event(
                    &mut outer.client_state,
                    &x11_surface,
                    conn,
                    qh,
                    pointer,
                    event,
                )
                .location(loc!())?;
        },
        Some(Role::XdgToplevel(toplevel)) => {
            toplevel
                .handle_pointer_event(
                    &mut outer.client_state,
                    &x11_surface,
                    conn,
                    qh,
                    pointer,
                    event,
                )
                .location(loc!())?;
        },
        _ => unreachable!(
            "expected role xdg_toplevel or subsurface, found role {:?}",
            &xwayland_surface.role
        ),
    }
    Ok(())
}

pub trait FramedSurface {
    fn frame_action(
        &mut self,
        x11_surface: &X11Surface,
        client_pointer: &WlPointer,
        surface: &WlSurface,
        serial: Serial,
        action: FrameAction,
        position: (f64, f64),
    ) -> Result<()>;

    fn frame(&mut self) -> Option<&mut AdwaitaFrame<WprsState>>;

    fn handle_pointer_event_inner(
        &mut self,
        client_state: &mut XwaylandClientState,
        x11_surface: &X11Surface,
        qh: &QueueHandle<WprsState>,
        pointer: &WlPointer,
        event: &PointerEvent,
    ) -> Result<Option<CursorIcon>>;

    fn handle_pointer_event(
        &mut self,
        client_state: &mut XwaylandClientState,
        x11_surface: &X11Surface,
        conn: &Connection,
        qh: &QueueHandle<WprsState>,
        pointer: &WlPointer,
        event: &PointerEvent,
    ) -> Result<()> {
        let new_cursor = self
            .handle_pointer_event_inner(client_state, x11_surface, qh, pointer, event)
            .location(loc!())?;

        if let (Some(new_cursor), cur_cursor) =
            (new_cursor, client_state.cursor_icon.unwrap_or_default())
        {
            // when entering a surface, the current cursor is always undefined
            if new_cursor != cur_cursor || matches!(event.kind, PointerEventKind::Enter { .. }) {
                client_state.cursor_icon = Some(new_cursor);
                if let Some(themed_pointer) = client_state
                    .seat_objects
                    .last()
                    .and_then(|seat| seat.pointer.as_ref())
                {
                    let _ = themed_pointer.set_cursor(conn, new_cursor);
                }
            }
        }

        if let Some(frame) = self.frame()
            && !frame.is_hidden()
            && frame.is_dirty()
        {
            frame.draw();
        }

        Ok(())
    }
}

impl FramedSurface for XWaylandXdgToplevel {
    fn frame_action(
        &mut self,
        x11_surface: &X11Surface,
        client_pointer: &WlPointer,
        _surface: &WlSurface,
        serial: Serial,
        action: FrameAction,
        _position: (f64, f64),
    ) -> Result<()> {
        if !MotifDecorationPolicy::for_x11_surface(x11_surface).allows_frame_action(&action) {
            return Ok(());
        }
        let window = &self.local_window;
        let pointer_data = client_pointer.data::<PointerData<()>>().unwrap();
        let client_seat = pointer_data.seat();
        match action {
            FrameAction::Close => {
                x11_surface.close().location(loc!())?;
            },
            FrameAction::Minimize => {
                window.set_minimized();
            },
            FrameAction::Maximize => {
                window.set_maximized();
            },
            FrameAction::UnMaximize => {
                window.unset_maximized();
            },
            FrameAction::ShowMenu(x, y) => {
                window.show_window_menu(client_seat, serial.into(), (x, y));
            },
            FrameAction::Resize(edge) => {
                let edge = match edge {
                    ResizeEdge::None => SctkResizeEdge::None,
                    ResizeEdge::Top => SctkResizeEdge::Top,
                    ResizeEdge::Bottom => SctkResizeEdge::Bottom,
                    ResizeEdge::Left => SctkResizeEdge::Left,
                    ResizeEdge::TopLeft => SctkResizeEdge::TopLeft,
                    ResizeEdge::BottomLeft => SctkResizeEdge::BottomLeft,
                    ResizeEdge::Right => SctkResizeEdge::Right,
                    ResizeEdge::TopRight => SctkResizeEdge::TopRight,
                    ResizeEdge::BottomRight => SctkResizeEdge::BottomRight,
                    _ => SctkResizeEdge::None,
                };
                window.resize(client_seat, serial.into(), edge);
            },
            FrameAction::Move => {
                window.move_(client_seat, serial.into());
            },
            _ => {
                warn!("Unknown frame action: {:?}", action);
            },
        }
        Ok(())
    }

    fn frame(&mut self) -> Option<&mut AdwaitaFrame<WprsState>> {
        self.window_frame.as_mut()
    }

    fn handle_pointer_event_inner(
        &mut self,
        client_state: &mut XwaylandClientState,
        x11_surface: &X11Surface,
        _qh: &QueueHandle<WprsState>,
        pointer: &WlPointer,
        event: &PointerEvent,
    ) -> Result<Option<CursorIcon>> {
        let Some(frame) = self.window_frame.as_mut() else {
            return Ok(None);
        };
        let (x, y) = event.position;
        let mut new_cursor = None;
        match event.kind {
            PointerEventKind::Enter { serial } => {
                new_cursor = Some(
                    frame
                        .click_point_moved(Duration::ZERO, &event.surface.id(), x, y)
                        .unwrap_or(CursorIcon::Default),
                );
                client_state.last_enter_serial = serial;
            },
            PointerEventKind::Leave { serial: _ } => {
                // TODO: Remove once upstream `sctk-adwaita` marks the frame
                // dirty in `click_point_left` when leaving a hovered button.
                let _ = frame.click_point_moved(Duration::ZERO, &event.surface.id(), -1.0, -1.0);
                frame.click_point_left();
            },
            PointerEventKind::Motion { time } => {
                new_cursor = frame.click_point_moved(
                    Duration::from_millis(u64::from(time)),
                    &event.surface.id(),
                    x,
                    y,
                );
            },
            PointerEventKind::Press {
                time,
                button,
                serial,
            }
            | PointerEventKind::Release {
                time,
                button,
                serial,
            } => {
                let kind = &event.kind;
                let pressed = matches!(event.kind, PointerEventKind::Press { .. });
                let click = match button {
                    BTN_LEFT => FrameClick::Normal,
                    BTN_RIGHT => FrameClick::Alternate,
                    _ => return Ok(None),
                };

                if let Some(action) =
                    frame.on_click(Duration::from_millis(u64::from(time)), click, pressed)
                {
                    debug!("button: {click:?}, kind: {kind:?}, action {action:?}");

                    self.frame_action(
                        x11_surface,
                        pointer,
                        &event.surface,
                        serial.into(),
                        action,
                        (x, y),
                    )
                    .location(loc!())?;
                }
            },
            PointerEventKind::Axis { .. } => {},
        }

        Ok(new_cursor)
    }
}

impl FramedSurface for XWaylandSubSurface {
    fn frame_action(
        &mut self,
        x11_surface: &X11Surface,
        _client_pointer: &WlPointer,
        surface: &WlSurface,
        _serial: Serial,
        action: FrameAction,
        position: (f64, f64),
    ) -> Result<()> {
        if !MotifDecorationPolicy::for_x11_surface(x11_surface).allows_frame_action(&action) {
            return Ok(());
        }
        match action {
            FrameAction::Close => {
                x11_surface.close().location(loc!())?;
            },
            FrameAction::Resize(edge) => {
                if !matches!(edge, ResizeEdge::None) {
                    let anchor = self
                        .frame
                        .as_mut()
                        .map_or(SubSurfaceResizeAnchor::TopLeft, |frame| {
                            detect_resize_anchor(frame, &surface.id(), position)
                        });
                    self.move_active = false;
                    self.resize_state = Some(SubSurfaceResizeState {
                        edge,
                        anchor,
                        start_geometry: x11_surface.geometry(),
                        start_pointer: position,
                    });
                }
            },
            FrameAction::Move => {
                self.resize_state = None;
                self.move_pointer_location = position;
                self.move_active = true;
            },
            _ => {},
        };

        Ok(())
    }

    fn frame(&mut self) -> Option<&mut AdwaitaFrame<WprsState>> {
        self.frame.as_mut()
    }

    fn handle_pointer_event_inner(
        &mut self,
        client_state: &mut XwaylandClientState,
        x11_surface: &X11Surface,
        qh: &QueueHandle<WprsState>,
        pointer: &WlPointer,
        event: &PointerEvent,
    ) -> Result<Option<CursorIcon>> {
        let Some(frame) = self.frame.as_mut() else {
            return Ok(None);
        };
        let mut new_cursor: Option<CursorIcon> = None;

        let (x, y) = event.position;
        match event.kind {
            PointerEventKind::Enter { serial } => {
                new_cursor = Some(
                    frame
                        .click_point_moved(Duration::ZERO, &event.surface.id(), x, y)
                        .unwrap_or(CursorIcon::Default),
                );
                client_state.last_enter_serial = serial;
            },
            PointerEventKind::Leave { serial: _ } => {
                self.move_active = false;
                self.resize_state = None;
                // TODO: Remove once upstream `sctk-adwaita` marks the frame
                // dirty in `click_point_left` when leaving a hovered button.
                let _ = frame.click_point_moved(Duration::ZERO, &event.surface.id(), -1.0, -1.0);
                frame.click_point_left();
            },
            PointerEventKind::Motion { time } => {
                new_cursor = frame.click_point_moved(
                    Duration::from_millis(u64::from(time)),
                    &event.surface.id(),
                    x,
                    y,
                );

                if let Some(resize_state) = self.resize_state {
                    new_cursor = Some(resize_edge_cursor(resize_state.edge));

                    if !self.pending_frame_callback {
                        let cur_geo = x11_surface.geometry();
                        let new_geo = compute_subsurface_resize_geometry(
                            resize_state.start_geometry,
                            cur_geo,
                            resize_state.edge,
                            resize_state.anchor,
                            resize_state.start_pointer,
                            (x, y),
                            x11_surface.min_size().map(|s| (s.w, s.h)),
                            x11_surface.max_size().map(|s| (s.w, s.h)),
                        );

                        if new_geo != cur_geo {
                            if let Some(frame) = self.frame.as_mut()
                                && !frame.is_hidden()
                            {
                                let width = NonZeroU32::new(new_geo.size.w.max(1) as u32).unwrap();
                                let height = NonZeroU32::new(new_geo.size.h.max(1) as u32).unwrap();
                                if self.frame_size != Some((width, height)) {
                                    frame.resize(width, height);
                                    self.frame_size = Some((width, height));
                                    frame.draw();
                                }
                            }

                            self.move_(new_geo.loc.x, new_geo.loc.y, qh);
                            x11_surface.configure(new_geo).location(loc!())?;
                        }
                    }
                } else if self.move_active {
                    new_cursor = Some(CursorIcon::Move);

                    if !self.pending_frame_callback {
                        let (init_x, init_y) = self.move_pointer_location;
                        let offset_x = (x - init_x).round() as i32;
                        let offset_y = (y - init_y).round() as i32;

                        if (offset_x, offset_y) != (0, 0) {
                            let mut geo = x11_surface.geometry();
                            geo.loc.x += offset_x;
                            geo.loc.y += offset_y;

                            // frame() will cause the compositor to send us a frame callback on the next commit.
                            // So if we commit() the parent and call frame(), then we know that the compositor
                            // has processed our last set_position call, and therefore the next set of motion
                            // coordinates will be relative to it.  Without this, we won't know if the coordinates
                            // receive are relative to our current position or a previous position.
                            self.move_(geo.loc.x, geo.loc.y, qh);

                            x11_surface.configure(geo).location(loc!())?;
                        }
                    }
                }
            },
            PointerEventKind::Press {
                time,
                button,
                serial,
            }
            | PointerEventKind::Release {
                time,
                button,
                serial,
            } => {
                let kind = &event.kind;
                let pressed = matches!(event.kind, PointerEventKind::Press { .. });
                let click = match button {
                    BTN_LEFT => FrameClick::Normal,
                    BTN_RIGHT => FrameClick::Alternate,
                    _ => return Ok(None),
                };

                if !pressed && (self.move_active || self.resize_state.is_some()) {
                    self.move_active = false;
                    self.resize_state = None;
                    return Ok(None);
                }

                if let Some(action) =
                    frame.on_click(Duration::from_millis(u64::from(time)), click, pressed)
                {
                    debug!("button: {click:?}, kind: {kind:?}, action {action:?}");

                    self.frame_action(
                        x11_surface,
                        pointer,
                        &event.surface,
                        serial.into(),
                        action,
                        event.position,
                    )
                    .location(loc!())?;
                } else {
                    self.move_active = false;
                    self.resize_state = None;
                }
            },
            PointerEventKind::Axis { .. } => {},
        }

        Ok(new_cursor)
    }
}

#[cfg(test)]
#[path = "decoration_tests.rs"]
mod tests;
