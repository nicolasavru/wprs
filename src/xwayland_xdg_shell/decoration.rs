use std::time::Duration;

use smithay::utils::Serial;
use smithay::xwayland::X11Surface;
use smithay_client_toolkit::compositor::SurfaceData;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::csd_frame::CursorIcon;
use smithay_client_toolkit::reexports::csd_frame::DecorationsFrame;
use smithay_client_toolkit::reexports::csd_frame::FrameAction;
use smithay_client_toolkit::reexports::csd_frame::FrameClick;
use smithay_client_toolkit::reexports::csd_frame::ResizeEdge;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::ResizeEdge as SctkResizeEdge;
use smithay_client_toolkit::seat::pointer::BTN_LEFT;
use smithay_client_toolkit::seat::pointer::BTN_RIGHT;
use smithay_client_toolkit::seat::pointer::PointerData;
use smithay_client_toolkit::seat::pointer::PointerEvent;
use smithay_client_toolkit::seat::pointer::PointerEventKind;
use tracing::warn;

use crate::prelude::*;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::client::Role;
use crate::xwayland_xdg_shell::client::XWaylandXdgToplevel;
use crate::xwayland_xdg_shell::client::XwaylandClientState;
use crate::xwayland_xdg_shell::xsurface_from_client_surface;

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

    let Some(x11_surface) = xwayland_surface.x11_surface.as_ref().cloned() else {
        return Ok(());
    };
    match &mut xwayland_surface.role {
        Some(Role::XdgToplevel(toplevel)) => {
            toplevel
                .handle_frame_pointer_event(
                    &mut state.client_state,
                    &x11_surface,
                    conn,
                    pointer,
                    event,
                )
                .location(loc!())?;
        },
        _ => unreachable!(
            "expected role xdg_toplevel, found role {:?}",
            &xwayland_surface.role
        ),
    }
    Ok(())
}

impl XWaylandXdgToplevel {
    fn handle_frame_action(
        &mut self,
        x11_surface: &X11Surface,
        client_pointer: &WlPointer,
        serial: Serial,
        action: FrameAction,
    ) -> Result<()> {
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

    fn handle_frame_pointer_event_inner(
        &mut self,
        client_state: &mut XwaylandClientState,
        x11_surface: &X11Surface,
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

                    self.handle_frame_action(x11_surface, pointer, serial.into(), action)
                        .location(loc!())?;
                }
            },
            PointerEventKind::Axis { .. } => {},
        }

        Ok(new_cursor)
    }

    pub(crate) fn handle_frame_pointer_event(
        &mut self,
        client_state: &mut XwaylandClientState,
        x11_surface: &X11Surface,
        conn: &Connection,
        pointer: &WlPointer,
        event: &PointerEvent,
    ) -> Result<()> {
        let new_cursor = self
            .handle_frame_pointer_event_inner(client_state, x11_surface, pointer, event)
            .location(loc!())?;

        if let (Some(new_cursor), cur_cursor) =
            (new_cursor, client_state.cursor_icon.unwrap_or_default())
        {
            // When entering a surface, the current cursor is always undefined.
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

        if let Some(frame) = self.window_frame.as_mut()
            && !frame.is_hidden()
            && frame.is_dirty()
        {
            frame.draw();
        }

        Ok(())
    }
}

#[cfg(test)]
#[path = "decoration_tests.rs"]
mod tests;
