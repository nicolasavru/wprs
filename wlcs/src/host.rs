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

//! Headless in-process Smithay host compositor backing the WLCS harness.

use std::borrow::Cow;
use std::collections::HashMap;
use std::os::fd::BorrowedFd;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use smithay::backend::input::ButtonState;
use smithay::backend::input::InputTime;
use smithay::backend::input::KeyState;
use smithay::backend::input::TouchSlot;
use smithay::backend::renderer::utils::on_commit_buffer_handler;
use smithay::desktop::PopupGrab;
use smithay::desktop::PopupKeyboardGrab;
use smithay::desktop::PopupKind;
use smithay::desktop::PopupManager;
use smithay::desktop::PopupPointerGrab;
use smithay::desktop::PopupUngrabStrategy;
use smithay::desktop::Space;
use smithay::desktop::Window;
use smithay::desktop::WindowSurfaceType;
use smithay::desktop::find_popup_root_surface;
use smithay::desktop::get_popup_toplevel_coords;
use smithay::desktop::utils::send_frames_surface_tree;
use smithay::input::Seat;
use smithay::input::SeatHandler;
use smithay::input::SeatState;
use smithay::input::dnd::DnDGrab;
use smithay::input::dnd::DndFocus;
use smithay::input::dnd::DndGrabHandler;
use smithay::input::dnd::DndTarget;
use smithay::input::dnd::GrabType as DndGrabType;
use smithay::input::dnd::Source as DndSource;
use smithay::input::tablet::TabletSeatHandler;
use smithay::input::keyboard::KeyboardTarget;
use smithay::input::keyboard::KeysymHandle;
use smithay::input::keyboard::ModifiersState;
use smithay::input::pointer::AxisFrame;
use smithay::input::pointer::ButtonEvent;
use smithay::input::pointer::Focus;
use smithay::input::pointer::GestureHoldBeginEvent;
use smithay::input::pointer::GestureHoldEndEvent;
use smithay::input::pointer::GesturePinchBeginEvent;
use smithay::input::pointer::GesturePinchEndEvent;
use smithay::input::pointer::GesturePinchUpdateEvent;
use smithay::input::pointer::GestureSwipeBeginEvent;
use smithay::input::pointer::GestureSwipeEndEvent;
use smithay::input::pointer::GestureSwipeUpdateEvent;
use smithay::input::pointer::GrabStartData as PointerGrabStartData;
use smithay::input::pointer::MotionEvent;
use smithay::input::pointer::PointerGrab;
use smithay::input::pointer::PointerHandle;
use smithay::input::pointer::PointerInnerHandle;
use smithay::input::pointer::PointerTarget;
use smithay::input::pointer::RelativeMotionEvent;
use smithay::input::touch::DownEvent;
use smithay::input::touch::FrameMarker;
use smithay::input::touch::MotionEvent as TouchMotionEvent;
use smithay::input::touch::OrientationEvent;
use smithay::input::touch::ShapeEvent;
use smithay::input::touch::TouchTarget;
use smithay::input::touch::UpEvent;
use smithay::output::Mode as OutputMode;
use smithay::output::Output;
use smithay::output::PhysicalProperties;
use smithay::output::Scale as OutputScale;
use smithay::output::Subpixel;
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as XdgDecorationMode;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_output::WlOutput;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::IsAlive;
use smithay::utils::Logical;
use smithay::utils::Point;
use smithay::utils::Rectangle;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::utils::Size;
use smithay::utils::Transform;
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::RegionAttributes;
use smithay::wayland::compositor::SubsurfaceCachedState;
use smithay::wayland::cursor_shape::CursorShapeManagerState;
use smithay::wayland::fixes::FixesState;
use smithay::wayland::fractional_scale;
use smithay::wayland::fractional_scale::FractionalScaleHandler;
use smithay::wayland::fractional_scale::FractionalScaleManagerState;
use smithay::wayland::output::OutputHandler;
use smithay::wayland::output::OutputManagerState;
use smithay::wayland::pointer_constraints::ConstraintRemove;
use smithay::wayland::pointer_constraints::PointerConstraint;
use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
use smithay::wayland::pointer_constraints::PointerConstraintsState;
use smithay::wayland::pointer_constraints::with_pointer_constraint;
use smithay::wayland::relative_pointer::RelativePointerManagerState;
use smithay::wayland::seat::WaylandFocus;
use smithay::wayland::selection::SelectionHandler;
use smithay::wayland::selection::SelectionSource;
use smithay::wayland::selection::SelectionTarget;
use smithay::wayland::selection::data_device;
use smithay::wayland::selection::data_device::DataDeviceHandler;
use smithay::wayland::selection::data_device::DataDeviceState;
use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
use smithay::wayland::selection::primary_selection;
use smithay::wayland::selection::primary_selection::PrimarySelectionHandler;
use smithay::wayland::selection::primary_selection::PrimarySelectionState;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::PositionerState;
use smithay::wayland::shell::xdg::SurfaceCachedState as XdgSurfaceCachedState;
use smithay::wayland::shell::xdg::ToplevelSurface;
use smithay::wayland::shell::xdg::XdgShellHandler;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shell::xdg::XdgToplevelSurfaceData;
use smithay::wayland::shell::xdg::decoration::XdgDecorationHandler;
use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
use smithay::wayland::shm::ShmHandler;
use smithay::wayland::shm::ShmState;
use smithay::wayland::single_pixel_buffer::SinglePixelBufferState;
use smithay::wayland::viewporter::ViewporterState;

const OUTPUT_WIDTH: i32 = 1920;
const OUTPUT_HEIGHT: i32 = 1080;

#[derive(Default)]
struct HostClientData {
    compositor_state: CompositorClientState,
}

impl ClientData for HostClientData {
    fn initialized(&self, _client_id: ClientId) {}
    fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
}

/// Thin wrapper around `WlSurface` implementing `From<PopupKind>` so Smithay's
/// `PopupManager::grab_popup`, `PopupKeyboardGrab`, and `PopupPointerGrab`
/// operate directly on Wayland surfaces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FocusSurface(pub WlSurface);

impl From<WlSurface> for FocusSurface {
    fn from(surface: WlSurface) -> Self {
        Self(surface)
    }
}

impl From<PopupKind> for FocusSurface {
    fn from(popup: PopupKind) -> Self {
        Self(popup.wl_surface().clone())
    }
}

impl IsAlive for FocusSurface {
    fn alive(&self) -> bool {
        self.0.alive()
    }
}

impl WaylandFocus for FocusSurface {
    fn wl_surface(&self) -> Option<Cow<'_, WlSurface>> {
        Some(Cow::Borrowed(&self.0))
    }

    fn same_client_as(&self, object_id: &ObjectId) -> bool {
        self.0.same_client_as(object_id)
    }
}

impl KeyboardTarget<WlcsHostState> for FocusSurface {
    fn enter(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        keys: Vec<KeysymHandle<'_>>,
        serial: Serial,
    ) {
        KeyboardTarget::enter(&self.0, seat, data, keys, serial);
    }

    fn leave(&self, seat: &Seat<WlcsHostState>, data: &mut WlcsHostState, serial: Serial) {
        KeyboardTarget::leave(&self.0, seat, data, serial);
    }

    fn key(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        key: KeysymHandle<'_>,
        state: KeyState,
        serial: Serial,
        time: InputTime,
    ) {
        KeyboardTarget::key(&self.0, seat, data, key, state, serial, time);
    }

    fn key_repeat(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        key: KeysymHandle<'_>,
        serial: Serial,
        time: InputTime,
    ) {
        KeyboardTarget::key_repeat(&self.0, seat, data, key, serial, time);
    }

    fn modifiers(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        modifiers: ModifiersState,
        serial: Serial,
    ) {
        KeyboardTarget::modifiers(&self.0, seat, data, modifiers, serial);
    }
}

impl PointerTarget<WlcsHostState> for FocusSurface {
    fn enter(&self, seat: &Seat<WlcsHostState>, data: &mut WlcsHostState, event: &MotionEvent) {
        PointerTarget::enter(&self.0, seat, data, event);
    }

    fn motion(&self, seat: &Seat<WlcsHostState>, data: &mut WlcsHostState, event: &MotionEvent) {
        PointerTarget::motion(&self.0, seat, data, event);
    }

    fn relative_motion(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        event: &RelativeMotionEvent,
    ) {
        PointerTarget::relative_motion(&self.0, seat, data, event);
    }

    fn button(&self, seat: &Seat<WlcsHostState>, data: &mut WlcsHostState, event: &ButtonEvent) {
        PointerTarget::button(&self.0, seat, data, event);
    }

    fn axis(&self, seat: &Seat<WlcsHostState>, data: &mut WlcsHostState, frame: AxisFrame) {
        PointerTarget::axis(&self.0, seat, data, frame);
    }

    fn frame(&self, seat: &Seat<WlcsHostState>, data: &mut WlcsHostState) {
        PointerTarget::frame(&self.0, seat, data);
    }

    fn gesture_swipe_begin(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        event: &GestureSwipeBeginEvent,
    ) {
        PointerTarget::gesture_swipe_begin(&self.0, seat, data, event);
    }

    fn gesture_swipe_update(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        event: &GestureSwipeUpdateEvent,
    ) {
        PointerTarget::gesture_swipe_update(&self.0, seat, data, event);
    }

    fn gesture_swipe_end(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        event: &GestureSwipeEndEvent,
    ) {
        PointerTarget::gesture_swipe_end(&self.0, seat, data, event);
    }

    fn gesture_pinch_begin(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        event: &GesturePinchBeginEvent,
    ) {
        PointerTarget::gesture_pinch_begin(&self.0, seat, data, event);
    }

    fn gesture_pinch_update(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        event: &GesturePinchUpdateEvent,
    ) {
        PointerTarget::gesture_pinch_update(&self.0, seat, data, event);
    }

    fn gesture_pinch_end(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        event: &GesturePinchEndEvent,
    ) {
        PointerTarget::gesture_pinch_end(&self.0, seat, data, event);
    }

    fn gesture_hold_begin(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        event: &GestureHoldBeginEvent,
    ) {
        PointerTarget::gesture_hold_begin(&self.0, seat, data, event);
    }

    fn gesture_hold_end(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        event: &GestureHoldEndEvent,
    ) {
        PointerTarget::gesture_hold_end(&self.0, seat, data, event);
    }

    fn leave(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        serial: Serial,
        time: InputTime,
    ) {
        PointerTarget::leave(&self.0, seat, data, serial, time);
    }
}

impl TouchTarget<WlcsHostState> for FocusSurface {
    fn down(&self, seat: &Seat<WlcsHostState>, data: &mut WlcsHostState, event: &DownEvent) {
        TouchTarget::down(&self.0, seat, data, event);
    }

    fn up(&self, seat: &Seat<WlcsHostState>, data: &mut WlcsHostState, event: &UpEvent) {
        TouchTarget::up(&self.0, seat, data, event);
    }

    fn motion(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        event: &TouchMotionEvent,
    ) {
        TouchTarget::motion(&self.0, seat, data, event);
    }

    fn frame(&self, seat: &Seat<WlcsHostState>, data: &mut WlcsHostState, marker: FrameMarker) {
        TouchTarget::frame(&self.0, seat, data, marker);
    }

    fn cancel(&self, seat: &Seat<WlcsHostState>, data: &mut WlcsHostState, marker: FrameMarker) {
        TouchTarget::cancel(&self.0, seat, data, marker);
    }

    fn shape(&self, seat: &Seat<WlcsHostState>, data: &mut WlcsHostState, event: &ShapeEvent) {
        TouchTarget::shape(&self.0, seat, data, event);
    }

    fn orientation(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
        event: &OrientationEvent,
    ) {
        TouchTarget::orientation(&self.0, seat, data, event);
    }

    fn last_frame(
        &self,
        seat: &Seat<WlcsHostState>,
        data: &mut WlcsHostState,
    ) -> Option<FrameMarker> {
        TouchTarget::last_frame(&self.0, seat, data)
    }
}

impl DndFocus<WlcsHostState> for FocusSurface {
    type OfferData<S>
        = <WlSurface as DndFocus<WlcsHostState>>::OfferData<S>
    where
        S: DndSource;

    fn enter<S: DndSource>(
        &self,
        data: &mut WlcsHostState,
        dh: &DisplayHandle,
        source: Arc<S>,
        seat: &Seat<WlcsHostState>,
        location: Point<f64, Logical>,
        serial: &Serial,
    ) -> Option<Self::OfferData<S>> {
        DndFocus::enter(&self.0, data, dh, source, seat, location, serial)
    }

    fn motion<S: DndSource>(
        &self,
        data: &mut WlcsHostState,
        offer: Option<&mut Self::OfferData<S>>,
        seat: &Seat<WlcsHostState>,
        location: Point<f64, Logical>,
        time: InputTime,
    ) {
        DndFocus::motion(&self.0, data, offer, seat, location, time);
    }

    fn leave<S: DndSource>(
        &self,
        data: &mut WlcsHostState,
        offer: Option<&mut Self::OfferData<S>>,
        seat: &Seat<WlcsHostState>,
    ) {
        DndFocus::leave(&self.0, data, offer, seat);
    }

    fn drop<S: DndSource>(
        &self,
        data: &mut WlcsHostState,
        offer: Option<&mut Self::OfferData<S>>,
        seat: &Seat<WlcsHostState>,
    ) {
        DndFocus::drop(&self.0, data, offer, seat);
    }
}

struct MoveSurfaceGrab {
    start_data: PointerGrabStartData<WlcsHostState>,
    window: Window,
    initial_window_location: Point<i32, Logical>,
}

impl PointerGrab<WlcsHostState> for MoveSurfaceGrab {
    fn motion(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        _focus: Option<(FocusSurface, Point<f64, Logical>)>,
        event: &MotionEvent,
    ) {
        handle.motion(data, None, event);
        let delta = event.location - self.start_data.location;
        let new_location = self.initial_window_location + delta.to_i32_round();
        data.space
            .map_element(self.window.clone(), new_location, true);
        data.space.refresh();
    }

    fn relative_motion(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        focus: Option<(FocusSurface, Point<f64, Logical>)>,
        event: &RelativeMotionEvent,
    ) {
        handle.relative_motion(data, focus, event);
    }

    fn button(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &ButtonEvent,
    ) {
        handle.button(data, event);
        if handle.current_pressed().is_empty() {
            handle.unset_grab(self, data, event.serial, event.time, true);
        }
    }

    fn axis(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        details: AxisFrame,
    ) {
        handle.axis(data, details);
    }

    fn frame(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
    ) {
        handle.frame(data);
    }

    fn gesture_swipe_begin(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GestureSwipeBeginEvent,
    ) {
        handle.gesture_swipe_begin(data, event);
    }

    fn gesture_swipe_update(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GestureSwipeUpdateEvent,
    ) {
        handle.gesture_swipe_update(data, event);
    }

    fn gesture_swipe_end(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GestureSwipeEndEvent,
    ) {
        handle.gesture_swipe_end(data, event);
    }

    fn gesture_pinch_begin(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GesturePinchBeginEvent,
    ) {
        handle.gesture_pinch_begin(data, event);
    }

    fn gesture_pinch_update(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GesturePinchUpdateEvent,
    ) {
        handle.gesture_pinch_update(data, event);
    }

    fn gesture_pinch_end(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GesturePinchEndEvent,
    ) {
        handle.gesture_pinch_end(data, event);
    }

    fn gesture_hold_begin(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GestureHoldBeginEvent,
    ) {
        handle.gesture_hold_begin(data, event);
    }

    fn gesture_hold_end(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GestureHoldEndEvent,
    ) {
        handle.gesture_hold_end(data, event);
    }

    fn start_data(&self) -> &PointerGrabStartData<WlcsHostState> {
        &self.start_data
    }

    fn unset(&mut self, _data: &mut WlcsHostState) {}
}

struct ResizeSurfaceGrab {
    start_data: PointerGrabStartData<WlcsHostState>,
    window: Window,
    edges: xdg_toplevel::ResizeEdge,
    initial_rect: Rectangle<i32, Logical>,
}

impl PointerGrab<WlcsHostState> for ResizeSurfaceGrab {
    fn motion(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        _focus: Option<(FocusSurface, Point<f64, Logical>)>,
        event: &MotionEvent,
    ) {
        handle.motion(data, None, event);
        let delta: Point<i32, Logical> = (event.location - self.start_data.location).to_i32_round();
        let mut new_w = self.initial_rect.size.w;
        let mut new_h = self.initial_rect.size.h;
        let mut new_x = self.initial_rect.loc.x;
        let mut new_y = self.initial_rect.loc.y;

        if matches!(
            self.edges,
            xdg_toplevel::ResizeEdge::Right
                | xdg_toplevel::ResizeEdge::TopRight
                | xdg_toplevel::ResizeEdge::BottomRight
        ) {
            new_w = (self.initial_rect.size.w + delta.x).max(1);
        }
        if matches!(
            self.edges,
            xdg_toplevel::ResizeEdge::Left
                | xdg_toplevel::ResizeEdge::TopLeft
                | xdg_toplevel::ResizeEdge::BottomLeft
        ) {
            new_w = (self.initial_rect.size.w - delta.x).max(1);
            new_x = self.initial_rect.loc.x + (self.initial_rect.size.w - new_w);
        }
        if matches!(
            self.edges,
            xdg_toplevel::ResizeEdge::Bottom
                | xdg_toplevel::ResizeEdge::BottomLeft
                | xdg_toplevel::ResizeEdge::BottomRight
        ) {
            new_h = (self.initial_rect.size.h + delta.y).max(1);
        }
        if matches!(
            self.edges,
            xdg_toplevel::ResizeEdge::Top
                | xdg_toplevel::ResizeEdge::TopLeft
                | xdg_toplevel::ResizeEdge::TopRight
        ) {
            new_h = (self.initial_rect.size.h - delta.y).max(1);
            new_y = self.initial_rect.loc.y + (self.initial_rect.size.h - new_h);
        }

        if let Some(toplevel) = self.window.toplevel() {
            toplevel.with_pending_state(|state| {
                state.states.set(xdg_toplevel::State::Resizing);
                state.size = Some(Size::from((new_w, new_h)));
            });
            toplevel.send_pending_configure();
        }
        data.space
            .map_element(self.window.clone(), (new_x, new_y), true);
        data.space.refresh();
    }

    fn relative_motion(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        focus: Option<(FocusSurface, Point<f64, Logical>)>,
        event: &RelativeMotionEvent,
    ) {
        handle.relative_motion(data, focus, event);
    }

    fn button(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &ButtonEvent,
    ) {
        handle.button(data, event);
        if handle.current_pressed().is_empty() {
            handle.unset_grab(self, data, event.serial, event.time, true);
        }
    }

    fn axis(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        details: AxisFrame,
    ) {
        handle.axis(data, details);
    }

    fn frame(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
    ) {
        handle.frame(data);
    }

    fn gesture_swipe_begin(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GestureSwipeBeginEvent,
    ) {
        handle.gesture_swipe_begin(data, event);
    }

    fn gesture_swipe_update(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GestureSwipeUpdateEvent,
    ) {
        handle.gesture_swipe_update(data, event);
    }

    fn gesture_swipe_end(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GestureSwipeEndEvent,
    ) {
        handle.gesture_swipe_end(data, event);
    }

    fn gesture_pinch_begin(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GesturePinchBeginEvent,
    ) {
        handle.gesture_pinch_begin(data, event);
    }

    fn gesture_pinch_update(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GesturePinchUpdateEvent,
    ) {
        handle.gesture_pinch_update(data, event);
    }

    fn gesture_pinch_end(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GesturePinchEndEvent,
    ) {
        handle.gesture_pinch_end(data, event);
    }

    fn gesture_hold_begin(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GestureHoldBeginEvent,
    ) {
        handle.gesture_hold_begin(data, event);
    }

    fn gesture_hold_end(
        &mut self,
        data: &mut WlcsHostState,
        handle: &mut PointerInnerHandle<'_, WlcsHostState>,
        event: &GestureHoldEndEvent,
    ) {
        handle.gesture_hold_end(data, event);
    }

    fn start_data(&self) -> &PointerGrabStartData<WlcsHostState> {
        &self.start_data
    }

    fn unset(&mut self, _data: &mut WlcsHostState) {
        if let Some(toplevel) = self.window.toplevel() {
            toplevel.with_pending_state(|state| {
                state.states.unset(xdg_toplevel::State::Resizing);
            });
            toplevel.send_pending_configure();
        }
    }
}

pub struct WlcsHostState {
    dh: DisplayHandle,
    start_time: Instant,
    space: Space<Window>,
    popups: PopupManager,
    output: Output,
    compositor_state: CompositorState,
    xdg_shell_state: XdgShellState,
    _xdg_decoration_state: XdgDecorationState,
    shm_state: ShmState,
    seat_state: SeatState<Self>,
    seat: Seat<Self>,
    _output_manager_state: OutputManagerState,
    data_device_state: DataDeviceState,
    primary_selection_state: PrimarySelectionState,
    _viewporter_state: ViewporterState,
    _fractional_scale_manager_state: FractionalScaleManagerState,
    _single_pixel_buffer_state: SinglePixelBufferState,
    _cursor_shape_manager_state: CursorShapeManagerState,
    _relative_pointer_manager_state: RelativePointerManagerState,
    _pointer_constraints_state: PointerConstraintsState,
    _fixes_state: FixesState,
    cursor_position_hint: Option<(WlSurface, Point<f64, Logical>)>,
    active_touch_slots: HashMap<u32, TouchSlot>,
    pointer_initialized: bool,
    last_pointer_under: Option<(WlSurface, Point<f64, Logical>)>,
    window_targets: HashMap<usize, Point<i32, Logical>>,
}

impl WlcsHostState {
    fn new(dh: DisplayHandle) -> Self {
        let compositor_state = CompositorState::new_v6::<Self>(&dh);
        let xdg_shell_state = XdgShellState::new::<Self>(&dh);
        let xdg_decoration_state = XdgDecorationState::new::<Self>(&dh);
        let shm_state = ShmState::new::<Self>(&dh, Vec::new());
        let output_manager_state = OutputManagerState::new_with_xdg_output::<Self>(&dh);
        let data_device_state = DataDeviceState::new::<Self>(&dh);
        let primary_selection_state = PrimarySelectionState::new::<Self>(&dh);
        let viewporter_state = ViewporterState::new::<Self>(&dh);
        let fractional_scale_manager_state = FractionalScaleManagerState::new::<Self>(&dh);
        let single_pixel_buffer_state = SinglePixelBufferState::new::<Self>(&dh);
        let cursor_shape_manager_state = CursorShapeManagerState::new::<Self>(&dh);
        let relative_pointer_manager_state = RelativePointerManagerState::new::<Self>(&dh);
        let pointer_constraints_state = PointerConstraintsState::new::<Self>(&dh);
        let fixes_state = FixesState::new::<Self>(&dh);

        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_wl_seat(&dh, "wlcs-seat");
        seat.add_keyboard(Default::default(), 200, 25)
            .expect("Failed to add keyboard to WLCS mock host seat.");
        seat.add_pointer();
        seat.add_touch();

        let output = Output::new(
            "wlcs-output".to_string(),
            PhysicalProperties {
                size: (OUTPUT_WIDTH, OUTPUT_HEIGHT).into(),
                subpixel: Subpixel::Unknown,
                make: "wprs".to_string(),
                model: "wlcs-headless".to_string(),
                serial_number: "0".to_string(),
            },
        );
        let mode = OutputMode {
            size: (OUTPUT_WIDTH, OUTPUT_HEIGHT).into(),
            refresh: 60_000,
        };
        output.change_current_state(
            Some(mode),
            Some(Transform::Normal),
            Some(OutputScale::Integer(1)),
            Some((0, 0).into()),
        );
        output.set_preferred(mode);
        let _global = output.create_global::<Self>(&dh);

        let mut space = Space::default();
        space.map_output(&output, (0, 0));

        Self {
            dh,
            start_time: Instant::now(),
            space,
            popups: PopupManager::default(),
            output,
            compositor_state,
            xdg_shell_state,
            _xdg_decoration_state: xdg_decoration_state,
            shm_state,
            seat_state,
            seat,
            _output_manager_state: output_manager_state,
            data_device_state,
            primary_selection_state,
            _viewporter_state: viewporter_state,
            _fractional_scale_manager_state: fractional_scale_manager_state,
            _single_pixel_buffer_state: single_pixel_buffer_state,
            _cursor_shape_manager_state: cursor_shape_manager_state,
            _relative_pointer_manager_state: relative_pointer_manager_state,
            _pointer_constraints_state: pointer_constraints_state,
            _fixes_state: fixes_state,
            cursor_position_hint: None,
            active_touch_slots: HashMap::new(),
            pointer_initialized: false,
            last_pointer_under: None,
            window_targets: HashMap::new(),
        }
    }

    fn output_geometry(&self) -> Rectangle<i32, Logical> {
        self.space
            .output_geometry(&self.output)
            .expect("WLCS output must remain mapped.")
    }

    fn clamp_to_output(&self, pos: Point<f64, Logical>) -> Point<f64, Logical> {
        let geo = self.output_geometry();
        let min_x = f64::from(geo.loc.x);
        let min_y = f64::from(geo.loc.y);
        let max_x = f64::from(geo.loc.x + geo.size.w) - 1.0 / 256.0;
        let max_y = f64::from(geo.loc.y + geo.size.h) - 1.0 / 256.0;
        Point::from((pos.x.clamp(min_x, max_x), pos.y.clamp(min_y, max_y)))
    }

    fn surface_under(
        &self,
        pos: Point<f64, Logical>,
    ) -> Option<(FocusSurface, Point<f64, Logical>)> {
        self.space.element_under(pos).and_then(|(window, loc)| {
            window
                .surface_under(pos - loc.to_f64(), WindowSurfaceType::ALL)
                .map(|(surface, surface_offset)| {
                    (FocusSurface(surface), (surface_offset + loc).to_f64())
                })
        })
    }

    fn surface_origin(&self, target: &WlSurface) -> Option<Point<f64, Logical>> {
        for window in self.space.elements() {
            let Some(window_loc) = self.space.element_location(window) else {
                continue;
            };
            let render_loc = window_loc - window.geometry().loc;
            if window.wl_surface().as_deref() == Some(target) {
                return Some(render_loc.to_f64());
            }
            if let Some(root) = window.wl_surface() {
                for (popup, popup_loc) in PopupManager::popups_for_surface(&root) {
                    if popup.wl_surface() == target {
                        let offset =
                            render_loc + window.geometry().loc + popup_loc - popup.geometry().loc;
                        return Some(offset.to_f64());
                    }
                }
            }
        }
        None
    }

    fn has_explicit_xdg_geometry(window: &Window) -> bool {
        window.wl_surface().is_some_and(|surface| {
            compositor::with_states(&surface, |states| {
                states
                    .cached_state
                    .get::<XdgSurfaceCachedState>()
                    .current()
                    .geometry
                    .is_some()
            })
        })
    }

    fn sync_window_location(&mut self, window: &Window) {
        let Some(&target) = self.window_targets.get(&window.id()) else {
            return;
        };
        // When an xdg_surface sets an explicit window geometry, `Space`
        // anchors `geometry.loc` at `target`. Without an explicit geometry,
        // `Window::geometry()` falls back to `bbox()`, so a subsurface at
        // negative coordinates would shift `render_location` unless we offset
        // by `window.geometry().loc` to keep the toplevel origin anchored.
        let space_loc = if Self::has_explicit_xdg_geometry(window) {
            target
        } else {
            target + window.geometry().loc
        };
        self.space.relocate_element(window, space_loc);
    }

    fn find_window_by_surface(&self, surface: &WlSurface) -> Option<Window> {
        self.space
            .elements()
            .find(|w| w.wl_surface().as_deref() == Some(surface))
            .cloned()
    }

    fn unconstrain_popup(&self, popup: &PopupSurface) {
        let Ok(root) = find_popup_root_surface(&PopupKind::Xdg(popup.clone())) else {
            return;
        };
        let Some(window) = self.find_window_by_surface(&root) else {
            return;
        };
        let Some(window_geo) = self.space.element_geometry(&window) else {
            return;
        };

        let mut target = self.output_geometry();
        target.loc -= get_popup_toplevel_coords(&PopupKind::Xdg(popup.clone()));
        target.loc -= window_geo.loc;

        popup.with_pending_state(|state| {
            state.geometry = state.positioner.get_unconstrained_geometry(target);
        });
    }

    fn check_pointer_grab(
        &self,
        seat: &Seat<Self>,
        surface: &WlSurface,
        serial: Serial,
    ) -> Option<PointerGrabStartData<Self>> {
        let pointer = seat.get_pointer()?;
        if !pointer.has_grab(serial) {
            return None;
        }
        let start_data = pointer.grab_start_data()?;
        let (focus, _) = start_data.focus.as_ref()?;
        if !focus.same_client_as(&surface.id()) {
            return None;
        }
        Some(start_data)
    }

    fn deactivate_pointer_constraint_on(&self, surface: &WlSurface) {
        let Some(pointer) = self.seat.get_pointer() else {
            return;
        };
        with_pointer_constraint(surface, &pointer, |constraint| {
            if let Some(constraint) = constraint
                && constraint.is_active()
            {
                constraint.deactivate();
            }
        });
    }

    fn has_active_locked_pointer(&self) -> bool {
        let Some(pointer) = self.seat.get_pointer() else {
            return false;
        };
        let Some(focus) = pointer.current_focus() else {
            return false;
        };
        let mut locked = false;
        with_pointer_constraint(&focus.0, &pointer, |constraint| {
            if let Some(constraint) = constraint
                && constraint.is_active()
                && matches!(&*constraint, PointerConstraint::Locked(_))
            {
                locked = true;
            }
        });
        locked
    }

    fn surface_has_keyboard_focus(&self, surface: &WlSurface) -> bool {
        let Some(keyboard) = self.seat.get_keyboard() else {
            return false;
        };
        let Some(focused) = keyboard.current_focus() else {
            return false;
        };
        if focused.0 == *surface {
            return true;
        }
        let mut cur = compositor::get_parent(surface);
        while let Some(parent) = cur {
            if parent == focused.0 {
                return true;
            }
            cur = compositor::get_parent(&parent);
        }
        false
    }

    fn focus_window(&mut self, window: &Window, serial: Serial) {
        self.space.raise_element(window, true);
        for other in self.space.elements() {
            let active = other == window;
            other.set_activated(active);
            if let Some(toplevel) = other.toplevel()
                && toplevel.is_initial_configure_sent()
            {
                toplevel.send_pending_configure();
            }
        }
        let new_surface = window.wl_surface().map(Cow::into_owned);
        let keyboard = self.seat.get_keyboard().expect("seat missing keyboard");
        let prev_focus = keyboard.current_focus();
        if let Some(prev) = prev_focus.as_ref()
            && new_surface.as_ref() != Some(&prev.0)
        {
            self.deactivate_pointer_constraint_on(&prev.0);
        }
        keyboard.set_focus(self, new_surface.map(FocusSurface), serial);
        self.refresh_pointer_focus();
        self.maybe_activate_pointer_constraint();
    }

    fn clear_keyboard_focus(&mut self, serial: Serial) {
        let keyboard = self.seat.get_keyboard().expect("seat missing keyboard");
        if let Some(prev) = keyboard.current_focus() {
            self.deactivate_pointer_constraint_on(&prev.0);
        }
        keyboard.set_focus(self, None, serial);
        for window in self.space.elements() {
            window.set_activated(false);
            if let Some(toplevel) = window.toplevel()
                && toplevel.is_initial_configure_sent()
            {
                toplevel.send_pending_configure();
            }
        }
    }

    fn refresh_pointer_focus(&mut self) {
        if !self.pointer_initialized || self.has_active_locked_pointer() {
            return;
        }
        let Some(pointer) = self.seat.get_pointer() else {
            return;
        };
        if pointer.is_grabbed() {
            return;
        }
        let location = pointer.current_location();
        let next_under = self.surface_under(location);
        let next_key = next_under.as_ref().map(|(s, loc)| (s.0.clone(), *loc));
        if next_key == self.last_pointer_under {
            return;
        }
        self.last_pointer_under = next_key;
        let serial = SERIAL_COUNTER.next_serial();
        let time = InputTime::now();
        pointer.motion(
            self,
            next_under,
            &MotionEvent {
                location,
                serial,
                time,
            },
        );
        pointer.frame(self);
    }

    fn maybe_activate_pointer_constraint(&self) {
        let Some(pointer) = self.seat.get_pointer() else {
            return;
        };
        let location = pointer.current_location();
        let Some((under, surface_loc)) = self.surface_under(location) else {
            return;
        };
        if pointer.current_focus().as_ref() != Some(&under) {
            return;
        }
        if !self.surface_has_keyboard_focus(&under.0) {
            return;
        }
        let local = (location - surface_loc).to_i32_floor();
        with_pointer_constraint(&under.0, &pointer, |constraint| {
            if let Some(constraint) = constraint
                && !constraint.is_active()
                && constraint
                    .region()
                    .is_none_or(|region| region.contains(local))
            {
                constraint.activate();
            }
        });
    }

    fn is_confined_point_allowed(
        &self,
        surface: &WlSurface,
        surface_loc: Point<f64, Logical>,
        region: Option<&RegionAttributes>,
        candidate: Point<f64, Logical>,
    ) -> bool {
        let local = (candidate - surface_loc).to_i32_floor();
        if !region.is_none_or(|r| r.contains(local)) {
            return false;
        }
        self.surface_under(candidate)
            .is_some_and(|(under, _)| under.0 == *surface)
    }

    fn clamp_confined_point(
        &self,
        surface: &WlSurface,
        surface_loc: Point<f64, Logical>,
        region: Option<&RegionAttributes>,
        from: Point<f64, Logical>,
        to: Point<f64, Logical>,
    ) -> Point<f64, Logical> {
        if self.is_confined_point_allowed(surface, surface_loc, region, to) {
            return to;
        }
        let best_x = {
            let candidate = Point::from((to.x, from.y));
            if self.is_confined_point_allowed(surface, surface_loc, region, candidate) {
                to.x
            } else {
                let mut lo = from.x;
                let mut hi = to.x;
                for _ in 0..16 {
                    let mid = 0.5 * (lo + hi);
                    if self.is_confined_point_allowed(
                        surface,
                        surface_loc,
                        region,
                        Point::from((mid, from.y)),
                    ) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let snapped = lo.floor();
                if self.is_confined_point_allowed(
                    surface,
                    surface_loc,
                    region,
                    Point::from((snapped, from.y)),
                ) {
                    snapped
                } else {
                    lo
                }
            }
        };
        let best_y = {
            let candidate = Point::from((best_x, to.y));
            if self.is_confined_point_allowed(surface, surface_loc, region, candidate) {
                to.y
            } else {
                let mut lo = from.y;
                let mut hi = to.y;
                for _ in 0..16 {
                    let mid = 0.5 * (lo + hi);
                    if self.is_confined_point_allowed(
                        surface,
                        surface_loc,
                        region,
                        Point::from((best_x, mid)),
                    ) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let snapped = lo.floor();
                if self.is_confined_point_allowed(
                    surface,
                    surface_loc,
                    region,
                    Point::from((best_x, snapped)),
                ) {
                    snapped
                } else {
                    lo
                }
            }
        };
        Point::from((best_x, best_y))
    }

    fn send_all_frames(&self) {
        let elapsed = self.start_time.elapsed();
        for window in self.space.elements() {
            window.send_frame(&self.output, elapsed, Some(Duration::ZERO), |_, _| {
                Some(self.output.clone())
            });
            if let Some(root) = window.wl_surface() {
                for (popup, _) in PopupManager::popups_for_surface(&root) {
                    send_frames_surface_tree(
                        popup.wl_surface(),
                        &self.output,
                        elapsed,
                        Some(Duration::ZERO),
                        |_, _| Some(self.output.clone()),
                    );
                }
            }
        }
    }

    fn pointer_move_impl(
        &mut self,
        target: Point<f64, Logical>,
        relative_delta: Option<Point<f64, Logical>>,
    ) {
        self.pointer_initialized = true;
        let pointer = self.seat.get_pointer().expect("seat missing pointer");
        let current_location = pointer.current_location();
        let serial = SERIAL_COUNTER.next_serial();
        let time = InputTime::now();

        let current_under = self.surface_under(current_location);
        let mut locked = false;
        let mut confined_info: Option<(WlSurface, Point<f64, Logical>, Option<RegionAttributes>)> =
            None;

        if let Some((under, surface_loc)) = &current_under {
            with_pointer_constraint(&under.0, &pointer, |constraint| match constraint {
                Some(constraint) if constraint.is_active() => {
                    let local = (current_location - *surface_loc).to_i32_floor();
                    if !constraint.region().is_none_or(|r| r.contains(local)) {
                        return;
                    }
                    match &*constraint {
                        PointerConstraint::Locked(_) => {
                            locked = true;
                        },
                        PointerConstraint::Confined(confine) => {
                            confined_info =
                                Some((under.0.clone(), *surface_loc, confine.region().cloned()));
                        },
                    }
                },
                _ => {},
            });
        }

        let delta = relative_delta.unwrap_or_else(|| target - current_location);
        if relative_delta.is_some() || locked {
            pointer.relative_motion(
                self,
                current_under,
                &RelativeMotionEvent {
                    delta,
                    delta_unaccel: delta,
                    time,
                },
            );
        }

        if locked {
            pointer.frame(self);
            return;
        }

        let mut next_location = target;
        if let Some((surface, surface_loc, region)) = &confined_info {
            next_location = self.clamp_confined_point(
                surface,
                *surface_loc,
                region.as_ref(),
                current_location,
                next_location,
            );
        }

        let next_under = self.surface_under(next_location);
        self.last_pointer_under = next_under.as_ref().map(|(s, loc)| (s.0.clone(), *loc));
        pointer.motion(
            self,
            next_under,
            &MotionEvent {
                location: next_location,
                serial,
                time,
            },
        );
        pointer.frame(self);
        self.maybe_activate_pointer_constraint();
    }
}

impl CompositorHandler for WlcsHostState {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client
            .get_data::<HostClientData>()
            .expect("WLCS host client missing HostClientData")
            .compositor_state
    }

    fn commit(&mut self, surface: &WlSurface) {
        on_commit_buffer_handler::<Self>(surface);
        self.popups.commit(surface);

        // TODO: Drop this once upstream Smithay commits direct desync
        // children's `SubsurfaceCachedState` on parent `wl_surface.commit()`
        // per the `wl_subsurface.set_position` specification.
        for child in compositor::get_children(surface) {
            if !compositor::is_sync_subsurface(&child) {
                compositor::with_states(&child, |child_data| {
                    if child_data.cached_state.has::<SubsurfaceCachedState>() {
                        let mut guard = child_data.cached_state.get::<SubsurfaceCachedState>();
                        let loc = guard.pending().location;
                        guard.current().location = loc;
                    }
                });
            }
        }

        compositor::with_states(surface, |states| {
            fractional_scale::with_fractional_scale(states, |fs| {
                fs.set_preferred_scale(1.0);
            });
        });

        let windows: Vec<Window> = self.space.elements().cloned().collect();
        for window in &windows {
            window.on_commit();
            self.sync_window_location(window);
            if let Some(toplevel) = window.toplevel()
                && toplevel.wl_surface() == surface
            {
                let initial_configure_sent = compositor::with_states(surface, |states| {
                    states
                        .data_map
                        .get::<XdgToplevelSurfaceData>()
                        .expect("xdg toplevel missing XdgToplevelSurfaceData")
                        .lock()
                        .unwrap()
                        .initial_configure_sent
                });
                if !initial_configure_sent {
                    toplevel.send_configure();
                }
            }
        }

        if let Some(PopupKind::Xdg(popup)) = self.popups.find_popup(surface)
            && !popup.is_initial_configure_sent()
        {
            let _ = popup.send_configure();
        }

        self.space.refresh();
        self.send_all_frames();
        self.refresh_pointer_focus();
        self.maybe_activate_pointer_constraint();
    }
}

impl BufferHandler for WlcsHostState {
    fn buffer_destroyed(&mut self, _buffer: &WlBuffer) {}
}

impl FractionalScaleHandler for WlcsHostState {
    fn new_fractional_scale(&mut self, surface: WlSurface) {
        compositor::with_states(&surface, |states| {
            fractional_scale::with_fractional_scale(states, |fs| {
                fs.set_preferred_scale(1.0);
            });
        });
    }
}

impl ShmHandler for WlcsHostState {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

impl XdgShellHandler for WlcsHostState {
    fn xdg_shell_state(&mut self) -> &mut XdgShellState {
        &mut self.xdg_shell_state
    }

    fn new_toplevel(&mut self, surface: ToplevelSurface) {
        let window = Window::new_wayland_window(surface);
        self.window_targets.insert(window.id(), (0, 0).into());
        self.space.map_element(window.clone(), (0, 0), true);
        let serial = SERIAL_COUNTER.next_serial();
        self.focus_window(&window, serial);
        self.space.refresh();
    }

    fn toplevel_destroyed(&mut self, surface: ToplevelSurface) {
        self.deactivate_pointer_constraint_on(surface.wl_surface());
        if let Some(window) = self.find_window_by_surface(surface.wl_surface()) {
            self.window_targets.remove(&window.id());
            self.space.unmap_elem(&window);
            self.space.refresh();
        }
        let next_focus = self.space.elements().last().cloned();
        let serial = SERIAL_COUNTER.next_serial();
        if let Some(window) = next_focus {
            self.focus_window(&window, serial);
        } else {
            self.clear_keyboard_focus(serial);
            self.refresh_pointer_focus();
        }
    }

    fn new_popup(&mut self, surface: PopupSurface, _positioner: PositionerState) {
        self.unconstrain_popup(&surface);
        let _ = self.popups.track_popup(PopupKind::Xdg(surface));
    }

    fn popup_destroyed(&mut self, _surface: PopupSurface) {
        self.popups.cleanup();
    }

    fn reposition_request(
        &mut self,
        surface: PopupSurface,
        positioner: PositionerState,
        token: u32,
    ) {
        surface.with_pending_state(|state| {
            state.geometry = positioner.get_geometry();
            state.positioner = positioner;
        });
        self.unconstrain_popup(&surface);
        surface.send_repositioned(token);
    }

    fn move_request(&mut self, surface: ToplevelSurface, seat: WlSeat, serial: Serial) {
        let Some(seat) = Seat::from_resource(&seat) else {
            return;
        };
        let wl_surface = surface.wl_surface();
        let Some(start_data) = self.check_pointer_grab(&seat, wl_surface, serial) else {
            return;
        };
        let Some(window) = self.find_window_by_surface(wl_surface) else {
            return;
        };
        let Some(initial_window_location) = self.space.element_location(&window) else {
            return;
        };
        let Some(pointer) = seat.get_pointer() else {
            return;
        };
        let grab = MoveSurfaceGrab {
            start_data,
            window,
            initial_window_location,
        };
        pointer.set_grab(self, grab, serial, Focus::Clear);
    }

    fn resize_request(
        &mut self,
        surface: ToplevelSurface,
        seat: WlSeat,
        serial: Serial,
        edges: xdg_toplevel::ResizeEdge,
    ) {
        let Some(seat) = Seat::from_resource(&seat) else {
            return;
        };
        let wl_surface = surface.wl_surface();
        let Some(start_data) = self.check_pointer_grab(&seat, wl_surface, serial) else {
            return;
        };
        let Some(window) = self.find_window_by_surface(wl_surface) else {
            return;
        };
        let Some(initial_window_location) = self.space.element_location(&window) else {
            return;
        };
        let initial_window_size = window.geometry().size;
        let Some(pointer) = seat.get_pointer() else {
            return;
        };
        surface.with_pending_state(|state| {
            state.states.set(xdg_toplevel::State::Resizing);
        });
        surface.send_pending_configure();
        let grab = ResizeSurfaceGrab {
            start_data,
            window,
            edges,
            initial_rect: Rectangle::new(initial_window_location, initial_window_size),
        };
        pointer.set_grab(self, grab, serial, Focus::Clear);
    }

    fn maximize_request(&mut self, surface: ToplevelSurface) {
        let output_geo = self.output_geometry();
        surface.with_pending_state(|state| {
            state.states.set(xdg_toplevel::State::Maximized);
            state.size = Some(output_geo.size);
        });
        if surface.is_initial_configure_sent() {
            surface.send_configure();
        }
    }

    fn unmaximize_request(&mut self, surface: ToplevelSurface) {
        surface.with_pending_state(|state| {
            state.states.unset(xdg_toplevel::State::Maximized);
            state.size = None;
        });
        if surface.is_initial_configure_sent() {
            surface.send_configure();
        }
    }

    fn fullscreen_request(&mut self, surface: ToplevelSurface, wl_output: Option<WlOutput>) {
        let output_geo = self.output_geometry();
        surface.with_pending_state(|state| {
            state.states.set(xdg_toplevel::State::Fullscreen);
            state.size = Some(output_geo.size);
            state.fullscreen_output = wl_output;
        });
        if surface.is_initial_configure_sent() {
            surface.send_configure();
        }
    }

    fn unfullscreen_request(&mut self, surface: ToplevelSurface) {
        surface.with_pending_state(|state| {
            state.states.unset(xdg_toplevel::State::Fullscreen);
            state.size = None;
            state.fullscreen_output = None;
        });
        if surface.is_initial_configure_sent() {
            surface.send_configure();
        }
    }

    fn minimize_request(&mut self, _surface: ToplevelSurface) {}

    fn grab(&mut self, surface: PopupSurface, seat: WlSeat, serial: Serial) {
        let Some(seat) = Seat::from_resource(&seat) else {
            return;
        };
        let kind = PopupKind::Xdg(surface);
        let Ok(root_surface) = find_popup_root_surface(&kind) else {
            return;
        };
        let ret: Result<PopupGrab<Self>, _> =
            self.popups
                .grab_popup(FocusSurface(root_surface), kind, &seat, serial);
        if let Ok(mut grab) = ret {
            if let Some(keyboard) = seat.get_keyboard() {
                if keyboard.is_grabbed()
                    && !(keyboard.has_grab(serial)
                        || keyboard.has_grab(grab.previous_serial().unwrap_or(serial)))
                {
                    grab.ungrab(PopupUngrabStrategy::All);
                    return;
                }
                keyboard.set_focus(self, grab.current_grab(), serial);
                keyboard.set_grab(self, PopupKeyboardGrab::new(&grab), serial);
            }
            if let Some(pointer) = seat.get_pointer() {
                if pointer.is_grabbed()
                    && !(pointer.has_grab(serial)
                        || pointer
                            .has_grab(grab.previous_serial().unwrap_or_else(|| grab.serial())))
                {
                    grab.ungrab(PopupUngrabStrategy::All);
                    return;
                }
                pointer.set_grab(self, PopupPointerGrab::new(&grab), serial, Focus::Keep);
            }
        }
    }
}

impl XdgDecorationHandler for WlcsHostState {
    fn new_decoration(&mut self, toplevel: ToplevelSurface) {
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(XdgDecorationMode::ClientSide);
        });
        if toplevel.is_initial_configure_sent() {
            toplevel.send_configure();
        }
    }

    fn request_mode(&mut self, toplevel: ToplevelSurface, mode: XdgDecorationMode) {
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(mode);
        });
        if toplevel.is_initial_configure_sent() {
            toplevel.send_configure();
        }
    }

    fn unset_mode(&mut self, toplevel: ToplevelSurface) {
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(XdgDecorationMode::ClientSide);
        });
        if toplevel.is_initial_configure_sent() {
            toplevel.send_configure();
        }
    }

    fn decoration_destroyed(&mut self, _toplevel: ToplevelSurface) {}
}

impl TabletSeatHandler for WlcsHostState {
    type ToolFocus = WlSurface;
}

impl SeatHandler for WlcsHostState {
    type KeyboardFocus = FocusSurface;
    type PointerFocus = FocusSurface;
    type TouchFocus = FocusSurface;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.seat_state
    }

    fn focus_changed(&mut self, seat: &Seat<Self>, focused: Option<&FocusSurface>) {
        let client = focused.and_then(|s| self.dh.get_client(s.0.id()).ok());
        data_device::set_data_device_focus(&self.dh, seat, client.clone());
        primary_selection::set_primary_focus(&self.dh, seat, client);
    }
}

impl PointerConstraintsHandler for WlcsHostState {
    fn new_constraint(&mut self, surface: &WlSurface, pointer: &PointerHandle<Self>) {
        if !self.surface_has_keyboard_focus(surface) {
            return;
        }
        let Some(current_focus) = pointer.current_focus() else {
            return;
        };
        if current_focus.0 != *surface {
            return;
        }
        let location = pointer.current_location();
        let Some((_, surface_loc)) = self.surface_under(location) else {
            return;
        };
        let local = (location - surface_loc).to_i32_floor();
        with_pointer_constraint(surface, pointer, |constraint| {
            if let Some(constraint) = constraint
                && constraint
                    .region()
                    .is_none_or(|region| region.contains(local))
            {
                constraint.activate();
            }
        });
    }

    fn cursor_position_hint(
        &mut self,
        surface: &WlSurface,
        _pointer: &PointerHandle<Self>,
        location: Point<f64, Logical>,
    ) {
        self.cursor_position_hint = Some((surface.clone(), location));
    }

    fn remove_constraint(
        &mut self,
        _surface: &WlSurface,
        pointer: &PointerHandle<Self>,
        constraint_remove: ConstraintRemove,
    ) {
        let Some((hint_surface, hint_location)) = self.cursor_position_hint.take() else {
            return;
        };
        if let ConstraintRemove::Destroyed(PointerConstraint::Locked(_)) = constraint_remove
            && let Some(origin) = self.surface_origin(&hint_surface)
        {
            let target = self.clamp_to_output(origin + hint_location);
            pointer.set_location(target);
        }
    }
}

impl OutputHandler for WlcsHostState {}

impl SelectionHandler for WlcsHostState {
    type SelectionUserData = ();

    fn new_selection(
        &mut self,
        _ty: SelectionTarget,
        _source: Option<SelectionSource>,
        _seat: Seat<Self>,
    ) {
    }

    fn send_selection(
        &mut self,
        _ty: SelectionTarget,
        _mime_type: String,
        _fd: OwnedFd,
        _seat: Seat<Self>,
        _user_data: &Self::SelectionUserData,
    ) {
    }
}

impl DataDeviceHandler for WlcsHostState {
    fn data_device_state(&mut self) -> &mut DataDeviceState {
        &mut self.data_device_state
    }
}

impl WaylandDndGrabHandler for WlcsHostState {
    fn dnd_requested<S: DndSource>(
        &mut self,
        source: S,
        _icon: Option<WlSurface>,
        seat: Seat<Self>,
        serial: Serial,
        type_: DndGrabType,
    ) {
        match type_ {
            DndGrabType::Pointer => {
                if let Some(pointer) = seat.get_pointer()
                    && let Some(start_data) = pointer.grab_start_data()
                {
                    let grab = DnDGrab::new_pointer(&self.dh, start_data, source, seat);
                    pointer.set_grab(self, grab, serial, Focus::Clear);
                    return;
                }
            },
            DndGrabType::Touch => {
                if let Some(touch) = seat.get_touch()
                    && let Some(start_data) = touch.grab_start_data()
                {
                    let grab = DnDGrab::new_touch(&self.dh, start_data, source, seat);
                    touch.set_grab(self, grab, serial);
                    return;
                }
            },
        }
        source.cancel();
    }
}

impl DndGrabHandler for WlcsHostState {
    fn dropped(
        &mut self,
        _target: Option<DndTarget<'_, Self>>,
        _validated: bool,
        _seat: Seat<Self>,
        _location: Point<f64, Logical>,
    ) {
    }
}

impl PrimarySelectionHandler for WlcsHostState {
    fn primary_selection_state(&mut self) -> &mut PrimarySelectionState {
        &mut self.primary_selection_state
    }
}

smithay::delegate_dispatch2!(WlcsHostState);

/// Complete in-process Smithay mock host compositor owning both `Display` and
/// [`WlcsHostState`].
pub struct WlcsHost {
    display: Display<WlcsHostState>,
    state: WlcsHostState,
}

impl WlcsHost {
    pub fn new() -> Self {
        let display: Display<WlcsHostState> =
            Display::new().expect("Failed to create WLCS mock host Wayland display.");
        let state = WlcsHostState::new(display.handle());
        Self { display, state }
    }

    pub fn poll_fd(&mut self) -> BorrowedFd<'_> {
        self.display.backend().poll_fd()
    }

    pub fn insert_client(&self, stream: UnixStream) -> Client {
        self.display
            .handle()
            .insert_client(stream, Arc::new(HostClientData::default()))
            .expect("Failed to insert wprsc client into WLCS mock host.")
    }

    pub fn dispatch(&mut self) {
        self.display
            .dispatch_clients(&mut self.state)
            .expect("WLCS mock host dispatch_clients failed.");
        self.state.space.refresh();
        self.state.popups.cleanup();
        self.state.send_all_frames();
        self.display
            .flush_clients()
            .expect("WLCS mock host flush_clients failed.");
    }

    pub fn client_has_bound_seat_devices(&self, client: &Client) -> bool {
        let has_pointer = self
            .state
            .seat
            .get_pointer()
            .is_some_and(|p| p.client_pointers(client).next().is_some());
        let has_keyboard = self
            .state
            .seat
            .get_keyboard()
            .is_some_and(|k| k.client_keyboards(client).next().is_some());
        let has_touch = self
            .state
            .seat
            .get_touch()
            .is_some_and(|t| t.client_touch(client).next().is_some());
        has_pointer && has_keyboard && has_touch
    }

    pub fn set_initial_selection_focus(&mut self, client: Client) {
        data_device::set_data_device_focus(&self.state.dh, &self.state.seat, Some(client.clone()));
        primary_selection::set_primary_focus(&self.state.dh, &self.state.seat, Some(client));
    }

    pub fn window_ready_for_surface(&self, host_client: &Client, surface_proto_id: u32) -> bool {
        let Ok(wl_surface) =
            host_client.object_from_protocol_id::<WlSurface>(&self.state.dh, surface_proto_id)
        else {
            return false;
        };
        self.state.find_window_by_surface(&wl_surface).is_some()
    }

    pub fn position_window_absolute(
        &mut self,
        host_client: &Client,
        surface_proto_id: u32,
        x: i32,
        y: i32,
    ) -> bool {
        let Ok(wl_surface) =
            host_client.object_from_protocol_id::<WlSurface>(&self.state.dh, surface_proto_id)
        else {
            return false;
        };
        let Some(window) = self.state.find_window_by_surface(&wl_surface) else {
            return false;
        };
        self.state
            .window_targets
            .insert(window.id(), Point::from((x, y)));
        self.state.sync_window_location(&window);
        self.state.space.refresh();
        self.state.refresh_pointer_focus();
        self.state.maybe_activate_pointer_constraint();
        true
    }

    pub fn pointer_move_absolute(&mut self, x: f64, y: f64) {
        self.state.pointer_move_impl(Point::from((x, y)), None);
    }

    pub fn pointer_move_relative(&mut self, dx: f64, dy: f64) {
        let pointer = self.state.seat.get_pointer().expect("seat missing pointer");
        let delta = Point::from((dx, dy));
        let target = pointer.current_location() + delta;
        self.state.pointer_move_impl(target, Some(delta));
    }

    pub fn pointer_button_down(&mut self, button: u32) {
        let serial = SERIAL_COUNTER.next_serial();
        let pointer = self.state.seat.get_pointer().expect("seat missing pointer");
        if !pointer.is_grabbed() {
            let under_window = self
                .state
                .space
                .element_under(pointer.current_location())
                .map(|(window, _)| window.clone());
            if let Some(window) = under_window {
                self.state.focus_window(&window, serial);
            } else {
                self.state.clear_keyboard_focus(serial);
            }
        }
        pointer.button(
            &mut self.state,
            &ButtonEvent {
                button,
                state: ButtonState::Pressed,
                serial,
                time: InputTime::now(),
            },
        );
        pointer.frame(&mut self.state);
    }

    pub fn pointer_button_up(&mut self, button: u32) {
        let serial = SERIAL_COUNTER.next_serial();
        let pointer = self.state.seat.get_pointer().expect("seat missing pointer");
        pointer.button(
            &mut self.state,
            &ButtonEvent {
                button,
                state: ButtonState::Released,
                serial,
                time: InputTime::now(),
            },
        );
        pointer.frame(&mut self.state);
    }

    pub fn touch_down(&mut self, device_id: u32, x: f64, y: f64) {
        let slot = *self
            .state
            .active_touch_slots
            .entry(device_id)
            .or_insert_with(|| TouchSlot::from(Some(device_id)));
        let location = Point::from((x, y));
        let serial = SERIAL_COUNTER.next_serial();
        let touch = self.state.seat.get_touch().expect("seat missing touch");
        if !touch.is_grabbed()
            && let Some((window, _)) = self
                .state
                .space
                .element_under(location)
                .map(|(w, p)| (w.clone(), p))
        {
            self.state.focus_window(&window, serial);
        }
        let under = self.state.surface_under(location);
        touch.down(
            &mut self.state,
            under,
            &DownEvent {
                slot,
                location,
                serial,
                time: InputTime::now(),
            },
        );
        touch.frame(&mut self.state);
    }

    pub fn touch_move(&mut self, device_id: u32, x: f64, y: f64) {
        let Some(&slot) = self.state.active_touch_slots.get(&device_id) else {
            return;
        };
        let location = Point::from((x, y));
        let touch = self.state.seat.get_touch().expect("seat missing touch");
        let under = self.state.surface_under(location);
        touch.motion(
            &mut self.state,
            under,
            &TouchMotionEvent {
                slot,
                location,
                time: InputTime::now(),
            },
        );
        touch.frame(&mut self.state);
    }

    pub fn touch_up(&mut self, device_id: u32) {
        let Some(slot) = self.state.active_touch_slots.remove(&device_id) else {
            return;
        };
        let serial = SERIAL_COUNTER.next_serial();
        let touch = self.state.seat.get_touch().expect("seat missing touch");
        touch.up(
            &mut self.state,
            &UpEvent {
                slot,
                serial,
                time: InputTime::now(),
            },
        );
        touch.frame(&mut self.state);
    }
}
