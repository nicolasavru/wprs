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

/// Handlers for events from the wprs client.
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::hash_map::Entry;
use std::mem;
use std::num::NonZeroU32;
use std::os::fd::OwnedFd;
use std::time::Instant;

use nix::libc;
use smithay::backend::allocator::Fourcc;
use smithay::backend::input::ButtonState;
use smithay::backend::input::InputTime;
use smithay::backend::input::KeyState as SmithayKeyState;
use smithay::backend::renderer::utils::RendererSurfaceStateUserData;
use smithay::input::keyboard::FilterResult;
use smithay::input::pointer::ButtonEvent;
use smithay::input::pointer::CursorImageStatus as SmithayCursorImageStatus;
use smithay::input::pointer::CursorImageSurfaceData;
use smithay::input::pointer::GestureHoldBeginEvent;
use smithay::input::pointer::GestureHoldEndEvent;
use smithay::input::pointer::GesturePinchBeginEvent;
use smithay::input::pointer::GesturePinchEndEvent;
use smithay::input::pointer::GesturePinchUpdateEvent;
use smithay::input::pointer::GestureSwipeBeginEvent;
use smithay::input::pointer::GestureSwipeEndEvent;
use smithay::input::pointer::GestureSwipeUpdateEvent;
use smithay::input::pointer::MotionEvent;
use smithay::input::pointer::RelativeMotionEvent;
use smithay::output::Output;
use smithay::output::PhysicalProperties;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
#[cfg(feature = "dmabuf")]
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1::TrancheFlags;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_popup;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::Rectangle;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::wayland::compositor;
use smithay::wayland::compositor::BufferAssignment as SmithayBufferAssignment;
use smithay::wayland::compositor::SubsurfaceCachedState;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::compositor::TraversalAction;
use smithay::wayland::dmabuf::DmabufFeedback;
use smithay::wayland::dmabuf::DmabufFeedbackBuilder;
use smithay::wayland::dmabuf::SurfaceDmabufFeedbackState;
use smithay::wayland::fractional_scale::FractionalScaleStateUserData;
use smithay::wayland::shell::xdg::PopupCachedState;
use smithay::wayland::shell::xdg::ToplevelStateSet;
use smithay::wayland::shell::xdg::XdgPopupSurfaceData;

use wprs_proto::args;
use wprs_proto::args::DmabufMode;
use crate::compositor_utils;
use wprs_proto::constants;
use wprs_proto::file_dnd;
use speshka::filtering;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::plan_local_dmabuf_feedback_tranches;
use crate::server::dmabuf::sanitize_local_dmabuf_host_caps;
use crate::server::seat_focus::KeyTransition;
use wprs_proto::pipe_pump;
use wprs_proto::prelude::*;
use wprs_proto::serialization::Capabilities;
use wprs_proto::serialization::ClientAttachInfo;
use wprs_proto::serialization::CompressionMode;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::LogTarget;
use wprs_proto::serialization::OpenUrlResult;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::SendType;
use wprs_proto::serialization::TileCacheConfig;
use wprs_proto::serialization::decide_tile_cache_resume;
use wprs_proto::serialization::geometry::Point;
use wprs_proto::serialization::geometry::Rectangle as WprsRectangle;
use wprs_proto::serialization::wayland::BufferAssignment;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::CursorImage;
use wprs_proto::serialization::wayland::CursorImageStatus;
use wprs_proto::serialization::wayland::CursorShape;
use wprs_proto::serialization::wayland::DataDestinationEvent;
use wprs_proto::serialization::wayland::DataDestinationRequest;
use wprs_proto::serialization::wayland::DataEvent;
use wprs_proto::serialization::wayland::DataRequest;
use wprs_proto::serialization::wayland::DataSourceEvent;
use wprs_proto::serialization::wayland::DataToTransfer;
use wprs_proto::serialization::wayland::IdleNotifyEvent;
use wprs_proto::serialization::wayland::KeyInner;
use wprs_proto::serialization::wayland::KeyState;
use wprs_proto::serialization::wayland::KeyboardEvent;
use wprs_proto::serialization::wayland::LocalDmabufHostCaps;
use wprs_proto::serialization::wayland::OutputEvent;
use wprs_proto::serialization::wayland::OutputInfo;
use wprs_proto::serialization::wayland::PointerConstraintEvent;
use wprs_proto::serialization::wayland::PointerEvent;
use wprs_proto::serialization::wayland::PointerEventKind;
use wprs_proto::serialization::wayland::PointerGestureEvent;
use wprs_proto::serialization::wayland::PointerGestureEventKind;
use wprs_proto::serialization::wayland::PointerGestureKind;
use wprs_proto::serialization::wayland::PointerRelativeMotionEvent;
use wprs_proto::serialization::wayland::RawModifiers;
use wprs_proto::serialization::wayland::RepeatInfo;
use wprs_proto::serialization::wayland::Role;
use wprs_proto::serialization::wayland::SelectionId;
use wprs_proto::serialization::wayland::SelectionKind;
use wprs_proto::serialization::wayland::SelectionMessage;
use wprs_proto::serialization::wayland::SurfaceEvent;
use wprs_proto::serialization::wayland::SurfaceEventPayload;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::TextInputEvent;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::wayland::fractional_scale_to_f64;
use wprs_proto::serialization::xdg_shell::FullscreenState;
use wprs_proto::serialization::xdg_shell::PopupConfigure;
use wprs_proto::serialization::xdg_shell::PopupConfigureKind;
use wprs_proto::serialization::xdg_shell::PopupEvent;
use wprs_proto::serialization::xdg_shell::ToplevelConfigure;
use wprs_proto::serialization::xdg_shell::ToplevelEvent;
use wprs_proto::serialization::xdg_shell::ToplevelRequest;
use wprs_proto::serialization::xdg_shell::ToplevelRequestPayload;
use crate::server::AckOutcome;
use crate::server::ActivePointerGesture;
use crate::server::ClientSession;
use crate::server::DeferredPriority;
use crate::server::DrainedDirtySync;
use crate::server::LockedSurfaceState;
use crate::server::PendingDamage;
use crate::server::TrackedSurfaceState;
use crate::server::WprsServerState;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::DmabufReadRect;
use crate::server::dmabuf::LocalDmabufServerState;
use crate::server::dmabuf::LocalPassthroughDmabufGlobal;
#[cfg(feature = "vulkan")]
use crate::server::dmabuf::ShadowReadbackPurpose;
use crate::server::dmabuf::WprsSyncobjState;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::plan_dmabuf_read_rect;
use crate::server::fallback_fractional_scale;
use crate::proto_conv::ClientSurfaceExt;
use crate::proto_conv::FromSmithay;
use crate::proto_conv::IntoSmithay;
use crate::proto_conv::WlSurfaceIdExt;
use crate::server::smithay_handlers::EncodeBufferOutcome;
use crate::server::smithay_handlers::ScanDamage;
use crate::server::smithay_handlers::get_surface_z_order;
use crate::server::smithay_handlers::sync_subsurface_role;
use crate::server::touch::ServerTouchState;
use wprs_proto::systemd;
use wprs_proto::time::BootTime;
use wprs_proto::url_open;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::tracker::PendingVideoRefresh;

fn committed_wl_buffer(surface_data: &SurfaceData) -> Option<WlBuffer> {
    if let Some(SmithayBufferAssignment::NewBuffer(buffer)) = &surface_data
        .cached_state
        .get::<SurfaceAttributes>()
        .current()
        .buffer
    {
        return Some(buffer.clone());
    }

    surface_data
        .data_map
        .get::<RendererSurfaceStateUserData>()
        .and_then(|state| {
            state
                .lock()
                .unwrap()
                .buffer()
                .map(|buffer| WlBuffer::clone(buffer))
        })
}

/// Orders toplevel indices so every parent toplevel appears before its children
/// (including cross-client `xdg_foreign` parents), preserving input order among
/// independent toplevels and breaking any cycle without infinite recursion.
pub(crate) fn order_toplevels_parents_first(
    nodes: &[(WlSurfaceId, Option<WlSurfaceId>)],
) -> Vec<usize> {
    #[derive(Copy, Clone, Eq, PartialEq)]
    enum Visit {
        Unvisited,
        Visiting,
        Visited,
    }

    let index_by_id: HashMap<WlSurfaceId, usize> = nodes
        .iter()
        .enumerate()
        .map(|(idx, &(id, _))| (id, idx))
        .collect();
    let mut state = vec![Visit::Unvisited; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());
    let mut stack = Vec::new();

    for start in 0..nodes.len() {
        if state[start] != Visit::Unvisited {
            continue;
        }
        let mut current = start;
        loop {
            state[current] = Visit::Visiting;
            stack.push(current);
            let next_parent = nodes[current]
                .1
                .and_then(|parent_id| index_by_id.get(&parent_id).copied())
                .filter(|&parent_idx| state[parent_idx] == Visit::Unvisited);
            match next_parent {
                Some(parent_idx) => current = parent_idx,
                None => break,
            }
        }
        while let Some(idx) = stack.pop() {
            state[idx] = Visit::Visited;
            order.push(idx);
        }
    }

    order
}

pub(crate) enum UnknownSurfaceErr {
    ObjectId(WlSurfaceId),
    Client(ObjectId),
    Surface(Client),
}

fn object_client_surface_from_map(
    dh: &DisplayHandle,
    object_map: &HashMap<WlSurfaceId, ObjectId>,
    surface_id: &WlSurfaceId,
) -> Result<(ObjectId, Client, WlSurface), UnknownSurfaceErr> {
    let object_id = match object_map.get(surface_id) {
        Some(object_id) => object_id.clone(),
        None => {
            return Err(UnknownSurfaceErr::ObjectId(*surface_id));
        },
    };
    let Ok(client) = dh.get_client(object_id.clone()) else {
        return Err(UnknownSurfaceErr::Client(object_id));
    };

    let Ok(surface) = client.object_from_protocol_id(dh, object_id.protocol_id()) else {
        return Err(UnknownSurfaceErr::Surface(client));
    };

    Ok((object_id, client, surface))
}

/// Resolves the root window/toplevel `WlSurfaceId` for `surface` by walking
/// subsurface (`compositor::get_parent`) and `xdg_popup` parent links.
///
/// Must be called outside any `compositor::with_states` callback because
/// Smithay's per-surface state mutex is non-reentrant.
fn window_root_surface_id(
    dh: &DisplayHandle,
    object_map: &HashMap<WlSurfaceId, ObjectId>,
    surface: &WlSurface,
) -> WlSurfaceId {
    const MAX_POPUP_DEPTH: usize = 16;
    let mut cur = surface.clone();
    for _ in 0..MAX_POPUP_DEPTH {
        while let Some(parent) = compositor::get_parent(&cur) {
            cur = parent;
        }
        let (cur_id, popup_parent_id) = compositor::with_states(&cur, |surface_data| {
            let id = WlSurfaceId::from_surface_data(surface_data);
            let popup_parent =
                surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .and_then(|locked| match &locked.0.lock().unwrap().state.role {
                        Some(Role::XdgPopup(popup)) => Some(popup.parent_surface_id),
                        _ => None,
                    });
            (id, popup_parent)
        });
        let Some(parent_id) = popup_parent_id else {
            return cur_id;
        };
        if parent_id == cur_id {
            return cur_id;
        }
        let Ok((_, _, parent_surface)) = object_client_surface_from_map(dh, object_map, &parent_id)
        else {
            return cur_id;
        };
        if !parent_surface.is_alive() {
            return cur_id;
        }
        cur = parent_surface;
    }
    WlSurfaceId::from_surface(&cur)
}

fn deferred_surface_priority(
    dh: &DisplayHandle,
    object_map: &HashMap<WlSurfaceId, ObjectId>,
    surface_id: WlSurfaceId,
    focused_root: Option<WlSurfaceId>,
) -> DeferredPriority {
    let Ok((_, _, surface)) = object_client_surface_from_map(dh, object_map, &surface_id) else {
        return DeferredPriority {
            is_focused_tree: false,
            damage_area_px: u64::MAX,
        };
    };
    if !surface.is_alive() {
        return DeferredPriority {
            is_focused_tree: false,
            damage_area_px: u64::MAX,
        };
    }
    let is_focused_tree =
        focused_root.is_some_and(|root| window_root_surface_id(dh, object_map, &surface) == root);
    let damage_area_px = compositor::with_states(&surface, |surface_data| {
        surface_data
            .data_map
            .get::<LockedSurfaceState>()
            .map_or(u64::MAX, |locked| {
                locked.0.lock().unwrap().pending_damage_area_px()
            })
    });
    DeferredPriority {
        is_focused_tree,
        damage_area_px,
    }
}

fn apply_fallback_fractional_scale(
    surface_data: &SurfaceData,
    surface_id: WlSurfaceId,
    output_ids: &[u32],
    outputs: &HashMap<u32, (Output, GlobalId)>,
    session: Option<&ClientSession>,
) {
    if session
        .and_then(|s| s.preferred_fractional_scale(surface_id))
        .is_some()
    {
        return;
    }
    let Some(user_data) = surface_data.data_map.get::<FractionalScaleStateUserData>() else {
        return;
    };
    let scale = fallback_fractional_scale(output_ids, outputs);
    user_data.borrow_mut().set_preferred_scale(scale);
}

impl WprsServerState {
    pub(crate) fn object_client_surface_from_id(
        &self,
        surface_id: &WlSurfaceId,
    ) -> Result<(ObjectId, Client, WlSurface), UnknownSurfaceErr> {
        object_client_surface_from_map(&self.dh, &self.object_map, surface_id)
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_pointer_frame(&mut self, events: Vec<PointerEvent>) -> Result<()> {
        let pointer = self.seat.get_pointer().location(loc!())?;

        for event in events {
            let res = self
                .object_client_surface_from_id(&event.surface_id)
                .map_err(|err| match err {
                    UnknownSurfaceErr::ObjectId(surface_id) => {
                        anyhow!("Ignoring pointer event for unknown object {surface_id:?}")
                    },
                    UnknownSurfaceErr::Client(object_id) => {
                        anyhow!("Ignoring pointer event for unknown client {object_id:?}")
                    },
                    UnknownSurfaceErr::Surface(client) => {
                        anyhow!("Ignoring pointer event for unknown surface {client:?}")
                    },
                })
                .warn(loc!());

            let surface = match res {
                Ok((_, _, surface)) => surface,
                Err(_) => {
                    // We do not want to propogate this error since we already warned about it.
                    continue;
                },
            };

            let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);

            match event.kind {
                PointerEventKind::Enter { serial } => {
                    debug!("pointer entered at {:?}", event.position);
                    self.deactivate_pointer_constraints_other_than(event.surface_id);
                    if self
                        .session_ref()
                        .active_pointer_gesture
                        .is_some_and(|gesture| gesture.surface_id != event.surface_id)
                    {
                        self.cancel_active_pointer_gesture();
                    }
                    let serial = {
                        let session = self.session_mut();
                        let _ = session.seat_focus.on_pointer_enter(event.surface_id);
                        session.last_pointer_pos =
                            Some((event.surface_id, (event.position.x, event.position.y)));
                        session.last_pointer_enter_serial = Some(serial);
                        session.serial_map.insert(serial)
                    };
                    pointer.motion(
                        self,
                        Some((surface, (0 as f64, 0 as f64).into())),
                        &MotionEvent {
                            location: event.position.into_smithay(),
                            serial,
                            time,
                        },
                    );
                },
                PointerEventKind::Leave { serial } => {
                    debug!("pointer left");
                    self.cancel_active_pointer_gesture();
                    self.deactivate_pointer_constraint_for_surface(event.surface_id);
                    let leave_plan = {
                        let proxy_dnd_active = self.data_device_state.is_proxy_dnd_grab_active();
                        let session = self.session_mut();
                        let plan = session
                            .seat_focus
                            .on_pointer_leave(event.surface_id, proxy_dnd_active);
                        if plan.left_surface.is_some()
                            || session.seat_focus.pointer_focus().is_none()
                        {
                            session.last_pointer_pos = None;
                            if !proxy_dnd_active {
                                session.last_pointer_enter_serial = None;
                            }
                        }
                        plan
                    };
                    for button in leave_plan.release_buttons {
                        debug!("releasing button {}", button);
                        pointer.button(
                            self,
                            &ButtonEvent {
                                time,
                                button,
                                serial: SERIAL_COUNTER.next_serial(),
                                state: ButtonState::Released,
                            },
                        );
                    }

                    let serial = self.session_mut().serial_map.insert(serial);
                    if leave_plan.left_surface.is_some()
                        || self.session_ref().seat_focus.pointer_focus().is_none()
                    {
                        pointer.motion(
                            self,
                            None,
                            &MotionEvent {
                                location: event.position.into_smithay(),
                                serial,
                                time,
                            },
                        );
                    }
                },
                PointerEventKind::Motion => {
                    debug!("pointer moved to {:?}", event.position);
                    if self
                        .session_ref()
                        .active_pointer_gesture
                        .is_some_and(|gesture| gesture.surface_id != event.surface_id)
                    {
                        self.cancel_active_pointer_gesture();
                    }
                    {
                        let cur = (event.position.x, event.position.y);
                        let session = self.session_mut();
                        if !session.seat_focus.pressed_buttons().is_empty()
                            && let Some((prev_sid, (px, py))) = session.last_pointer_pos
                            && prev_sid == event.surface_id
                        {
                            let dx = cur.0 - px;
                            let dy = cur.1 - py;
                            if dx != 0.0 || dy != 0.0 {
                                session.record_pointer_hint(event.surface_id, cur, dx, dy);
                            }
                        }
                        session.last_pointer_pos = Some((event.surface_id, cur));
                    }
                    pointer.motion(
                        self,
                        Some((surface, (0 as f64, 0 as f64).into())),
                        &MotionEvent {
                            location: event.position.into_smithay(),
                            serial: 0.into(), // unused
                            time,
                        },
                    );
                },
                PointerEventKind::Press { serial, button } => {
                    debug!("button {:x} pressed at {:?}", button, event.position);
                    let serial = {
                        let session = self.session_mut();
                        session.last_pointer_pos =
                            Some((event.surface_id, (event.position.x, event.position.y)));
                        session.serial_map.insert(serial)
                    };
                    pointer.button(
                        self,
                        &ButtonEvent {
                            time,
                            button,
                            serial,
                            state: ButtonState::Pressed,
                        },
                    );
                    self.session_mut()
                        .seat_focus
                        .on_pointer_button(button, true);
                },
                PointerEventKind::Release { serial, button } => {
                    debug!("button {:x} released at {:?}", button, event.position);
                    let serial = self.session_mut().serial_map.insert(serial);
                    pointer.button(
                        self,
                        &ButtonEvent {
                            time,
                            button,
                            serial,
                            state: ButtonState::Released,
                        },
                    );
                    self.session_mut()
                        .seat_focus
                        .on_pointer_button(button, false);
                },
                PointerEventKind::Axis {
                    horizontal,
                    vertical,
                    source,
                } => {
                    debug!(
                        "axis event: horizontal {horizontal:?}, vertical {vertical:?}, source {source:?}"
                    );
                    let axis_delta = |a: wprs_proto::serialization::wayland::AxisScroll| -> f64 {
                        if a.absolute != 0.0 {
                            a.absolute
                        } else if a.v120 != 0 {
                            (f64::from(a.v120) / 120.0) * 15.0
                        } else {
                            0.0
                        }
                    };
                    let dx = -axis_delta(horizontal);
                    let dy = -axis_delta(vertical);
                    if dx != 0.0 || dy != 0.0 {
                        self.session_mut().record_pointer_hint(
                            event.surface_id,
                            (event.position.x, event.position.y),
                            dx,
                            dy,
                        );
                    }
                    pointer.axis(
                        self,
                        compositor_utils::build_axis_frame(time, horizontal, vertical, source),
                    );
                },
            }
        }
        pointer.frame(self);

        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_pointer_relative_motion(&mut self, event: PointerRelativeMotionEvent) -> Result<()> {
        if !event.has_finite_floats() {
            warn!("Ignoring relative pointer motion event with non-finite floats.");
            return Ok(());
        }
        if self.session_ref().session_locked {
            return Ok(());
        }
        let pointer = self.seat.get_pointer().location(loc!())?;
        let Some(focused) = pointer.current_focus().filter(Resource::is_alive) else {
            return Ok(());
        };
        // Pass the current focused surface with `(0.0, 0.0)` origin so
        // Smithay's `PointerHandle::relative_motion` preserves `pending_focus`
        // instead of overwriting it with `None`.
        pointer.relative_motion(
            self,
            Some((focused, (0.0, 0.0).into())),
            &RelativeMotionEvent {
                delta: (event.dx, event.dy).into(),
                delta_unaccel: (event.dx_unaccel, event.dy_unaccel).into(),
                time: InputTime::from_micros(event.utime),
            },
        );
        Ok(())
    }

    fn send_pointer_gesture_end(
        &mut self,
        active: ActivePointerGesture,
        serial: Serial,
        time: InputTime,
        cancelled: bool,
    ) {
        let Some(pointer) = self.seat.get_pointer() else {
            return;
        };
        match active.kind {
            PointerGestureKind::Swipe => {
                pointer.gesture_swipe_end(
                    self,
                    &GestureSwipeEndEvent {
                        serial,
                        time,
                        cancelled,
                    },
                );
            },
            PointerGestureKind::Pinch => {
                pointer.gesture_pinch_end(
                    self,
                    &GesturePinchEndEvent {
                        serial,
                        time,
                        cancelled,
                    },
                );
            },
            PointerGestureKind::Hold => {
                pointer.gesture_hold_end(
                    self,
                    &GestureHoldEndEvent {
                        serial,
                        time,
                        cancelled,
                    },
                );
            },
        }
    }

    fn cancel_active_pointer_gesture(&mut self) {
        let Some(active) = self
            .session
            .as_mut()
            .and_then(|session| session.active_pointer_gesture.take())
        else {
            return;
        };
        self.send_pointer_gesture_end(
            active,
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(active.last_time),
            true,
        );
    }

    pub(crate) fn cancel_active_pointer_gesture_for_surface(&mut self, surface_id: WlSurfaceId) {
        let Some(active) = self.session.as_mut().and_then(|session| {
            session
                .active_pointer_gesture
                .take_if(|gesture| gesture.surface_id == surface_id)
        }) else {
            return;
        };
        self.send_pointer_gesture_end(
            active,
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(active.last_time),
            true,
        );
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_pointer_gesture(&mut self, event: PointerGestureEvent) -> Result<()> {
        if !event.has_finite_floats() {
            warn!(
                surface = event.surface_id.0,
                "Ignoring pointer gesture event with non-finite floats.",
            );
            return Ok(());
        }
        let pointer = self.seat.get_pointer().location(loc!())?;
        let time = InputTime::from_millis(event.time);

        match event.kind {
            PointerGestureEventKind::SwipeBegin { serial, fingers }
            | PointerGestureEventKind::PinchBegin { serial, fingers }
            | PointerGestureEventKind::HoldBegin { serial, fingers } => {
                if self.session_ref().session_locked {
                    return Ok(());
                }
                let res = self
                    .object_client_surface_from_id(&event.surface_id)
                    .map_err(|err| match err {
                        UnknownSurfaceErr::ObjectId(surface_id) => {
                            anyhow!("Ignoring pointer gesture for unknown object {surface_id:?}.")
                        },
                        UnknownSurfaceErr::Client(object_id) => {
                            anyhow!("Ignoring pointer gesture for unknown client {object_id:?}.")
                        },
                        UnknownSurfaceErr::Surface(client) => {
                            anyhow!("Ignoring pointer gesture for unknown surface {client:?}.")
                        },
                    })
                    .warn(loc!());
                let Ok((_, _, surface)) = res else {
                    return Ok(());
                };
                if !surface.is_alive() {
                    return Ok(());
                }

                self.cancel_active_pointer_gesture();

                if pointer.current_focus().as_ref() != Some(&surface) {
                    let location = self
                        .session_ref()
                        .last_pointer_pos
                        .filter(|(sid, _)| *sid == event.surface_id)
                        .map_or((0.0, 0.0), |(_, pos)| pos);
                    pointer.motion(
                        self,
                        Some((surface.clone(), (0.0, 0.0).into())),
                        &MotionEvent {
                            location: location.into(),
                            serial: SERIAL_COUNTER.next_serial(),
                            time,
                        },
                    );
                    pointer.frame(self);
                }
                if pointer.current_focus().as_ref() != Some(&surface) {
                    return Ok(());
                }

                let gesture_kind = event.kind.gesture_kind();
                let server_serial = self.session_mut().serial_map.insert(serial);
                self.session_mut().active_pointer_gesture = Some(ActivePointerGesture {
                    kind: gesture_kind,
                    surface_id: event.surface_id,
                    last_time: event.time,
                });

                match gesture_kind {
                    PointerGestureKind::Swipe => {
                        pointer.gesture_swipe_begin(
                            self,
                            &GestureSwipeBeginEvent {
                                serial: server_serial,
                                time,
                                fingers,
                            },
                        );
                    },
                    PointerGestureKind::Pinch => {
                        pointer.gesture_pinch_begin(
                            self,
                            &GesturePinchBeginEvent {
                                serial: server_serial,
                                time,
                                fingers,
                            },
                        );
                    },
                    PointerGestureKind::Hold => {
                        pointer.gesture_hold_begin(
                            self,
                            &GestureHoldBeginEvent {
                                serial: server_serial,
                                time,
                                fingers,
                            },
                        );
                    },
                }
            },
            PointerGestureEventKind::SwipeUpdate { dx, dy } => {
                let Some(active) = self.session_ref().active_pointer_gesture else {
                    return Ok(());
                };
                if active.kind != PointerGestureKind::Swipe || active.surface_id != event.surface_id
                {
                    return Ok(());
                }
                let focus_matches = pointer.current_focus().is_some_and(|focused| {
                    focused.is_alive() && WlSurfaceId::from_surface(&focused) == event.surface_id
                });
                if !focus_matches {
                    self.session_mut().active_pointer_gesture = None;
                    return Ok(());
                }
                if let Some(active_mut) = self.session_mut().active_pointer_gesture.as_mut() {
                    active_mut.last_time = event.time;
                }
                pointer.gesture_swipe_update(
                    self,
                    &GestureSwipeUpdateEvent {
                        time,
                        delta: (dx, dy).into(),
                    },
                );
            },
            PointerGestureEventKind::PinchUpdate {
                dx,
                dy,
                scale,
                rotation,
            } => {
                let Some(active) = self.session_ref().active_pointer_gesture else {
                    return Ok(());
                };
                if active.kind != PointerGestureKind::Pinch || active.surface_id != event.surface_id
                {
                    return Ok(());
                }
                let focus_matches = pointer.current_focus().is_some_and(|focused| {
                    focused.is_alive() && WlSurfaceId::from_surface(&focused) == event.surface_id
                });
                if !focus_matches {
                    self.session_mut().active_pointer_gesture = None;
                    return Ok(());
                }
                if let Some(active_mut) = self.session_mut().active_pointer_gesture.as_mut() {
                    active_mut.last_time = event.time;
                }
                pointer.gesture_pinch_update(
                    self,
                    &GesturePinchUpdateEvent {
                        time,
                        delta: (dx, dy).into(),
                        scale,
                        rotation,
                    },
                );
            },
            PointerGestureEventKind::SwipeEnd { serial, cancelled }
            | PointerGestureEventKind::PinchEnd { serial, cancelled }
            | PointerGestureEventKind::HoldEnd { serial, cancelled } => {
                let gesture_kind = event.kind.gesture_kind();
                let Some(active) = self.session_mut().active_pointer_gesture.take_if(|active| {
                    active.kind == gesture_kind && active.surface_id == event.surface_id
                }) else {
                    return Ok(());
                };
                let server_serial = match serial {
                    Some(host_serial) => self.session_mut().serial_map.insert(host_serial),
                    None => SERIAL_COUNTER.next_serial(),
                };
                self.send_pointer_gesture_end(active, server_serial, time, cancelled);
            },
        }

        Ok(())
    }

    fn send_key_input(
        &mut self,
        keycode: u32,
        key_state: SmithayKeyState,
        serial: Serial,
    ) -> Result<()> {
        let keyboard = self.seat.get_keyboard().location(loc!())?;
        // our keycode is getting offset by 8 for reasons
        // see https://github.com/Smithay/smithay/pull/1536
        let x11_keycode = keycode
            .checked_add(8)
            .context(loc!(), "keycode overflow")?
            .into();
        let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
        keyboard.input::<(), _>(
            self,
            x11_keycode,
            key_state,
            serial,
            time,
            |_, modifiers_state, keysym| {
                if args::get_log_priv_data() {
                    debug!("modifiers_state {modifiers_state:?}, keysym {keysym:?}");
                }
                FilterResult::Forward
            },
        );
        Ok(())
    }

    #[instrument(
        skip(self, keycode, state),
        fields(keycode = "<redacted>", state = "<redacted>"),
        level = "debug"
    )]
    fn set_key_state(&mut self, keycode: u32, state: KeyState, serial: Serial) -> Result<()> {
        if args::get_log_priv_data() {
            debug!("sending key input: code {keycode:?}, state {state:?}");
        }
        // Validate keyboard existence and keycode overflow before mutating
        // `seat_focus` so rejected inputs never leave stale entries.
        let _ = self.seat.get_keyboard().location(loc!())?;
        match self
            .session_mut()
            .seat_focus
            .on_key(keycode, state)
            .map_err(|err| anyhow!("{err}"))
            .location(loc!())?
        {
            KeyTransition::Noop => {},
            KeyTransition::Press => {
                self.send_key_input(keycode, SmithayKeyState::Pressed, serial)?;
            },
            KeyTransition::Release => {
                self.send_key_input(keycode, SmithayKeyState::Released, serial)?;
            },
            KeyTransition::SynthesizeRepeatReleaseThenPress => {
                // TODO: Forward `wl_keyboard::KeyState::Repeated` directly once
                // upstream Smithay supports `wl_seat` v10; until then,
                // synthesize `Released` + `Pressed`.
                self.send_key_input(keycode, SmithayKeyState::Released, serial)?;
                self.send_key_input(keycode, SmithayKeyState::Pressed, serial)?;
            },
        }

        Ok(())
    }

    fn release_pressed_keys(&mut self, pressed_keys: Vec<u32>) -> Result<()> {
        for keycode in pressed_keys {
            self.send_key_input(
                keycode,
                SmithayKeyState::Released,
                SERIAL_COUNTER.next_serial(),
            )
            .location(loc!())?;
        }
        Ok(())
    }

    pub(crate) fn on_seat_surface_destroyed(
        &mut self,
        surface: &WlSurface,
        surface_id: WlSurfaceId,
    ) {
        let proxy_dnd_active = self.data_device_state.is_proxy_dnd_grab_active();
        let plan = self
            .session
            .as_mut()
            .map(|session| {
                session
                    .seat_focus
                    .on_surface_destroyed(surface_id, proxy_dnd_active)
            })
            .unwrap_or_default();
        if let Some(pointer) = self.seat.get_pointer()
            && plan.left_pointer
        {
            let serial = SERIAL_COUNTER.next_serial();
            let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
            for button in plan.release_buttons {
                pointer.button(
                    self,
                    &ButtonEvent {
                        time,
                        button,
                        serial: SERIAL_COUNTER.next_serial(),
                        state: ButtonState::Released,
                    },
                );
            }
            pointer.motion(
                self,
                None,
                &MotionEvent {
                    location: pointer.current_location(),
                    serial,
                    time,
                },
            );
            pointer.frame(self);
        }
        if plan.left_keyboard {
            if let Some(keyboard) = self.seat.get_keyboard()
                && keyboard.current_focus().as_ref() == Some(surface)
            {
                keyboard.set_focus(self, None, SERIAL_COUNTER.next_serial());
            }
            self.release_pressed_keys(plan.release_keys)
                .log_and_ignore(loc!());
        }
    }

    fn reset_input_state(
        &mut self,
        pressed_keys: Vec<u32>,
        pressed_buttons: Vec<u32>,
        active_pointer_gesture: Option<ActivePointerGesture>,
        touch: ServerTouchState,
    ) {
        if let Some(keyboard) = self.seat.get_keyboard() {
            keyboard.set_focus(self, None, SERIAL_COUNTER.next_serial());
            let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
            for keycode in pressed_keys {
                if let Some(x11_keycode) = keycode.checked_add(8) {
                    keyboard.input::<(), _>(
                        self,
                        x11_keycode.into(),
                        SmithayKeyState::Released,
                        SERIAL_COUNTER.next_serial(),
                        time,
                        |_, _, _| FilterResult::Forward,
                    );
                }
            }
        }
        self.data_device_state.set_selection_focus(&self.dh, None);
        let seat = self.seat.clone();
        compositor_utils::sync_keyboard_modifiers(&seat, self, RawModifiers::default(), 0);

        if let Some(active) = active_pointer_gesture {
            self.send_pointer_gesture_end(
                active,
                SERIAL_COUNTER.next_serial(),
                InputTime::from_millis(active.last_time),
                true,
            );
        }

        self.cancel_touch_tracker(touch);

        if let Some(pointer) = self.seat.get_pointer() {
            let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
            for button in pressed_buttons {
                pointer.button(
                    self,
                    &ButtonEvent {
                        time,
                        button,
                        serial: SERIAL_COUNTER.next_serial(),
                        state: ButtonState::Released,
                    },
                );
            }
            pointer.motion(
                self,
                None,
                &MotionEvent {
                    location: (0.0, 0.0).into(),
                    serial: SERIAL_COUNTER.next_serial(),
                    time,
                },
            );
            pointer.frame(self);
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_keyboard_event(&mut self, event: KeyboardEvent) -> Result<()> {
        let keyboard = self.seat.get_keyboard().location(loc!())?;
        match event {
            KeyboardEvent::Enter {
                serial,
                surface_id,
                keycodes,
                keysyms: _,
            } => {
                // Validate the target surface before mutating focus or pressed keys so
                // stale/unknown `Enter` events never leak stuck keys into Smithay.
                let (_, client, surface) = self
                    .object_client_surface_from_id(&surface_id)
                    .map_err(|err| match err {
                        UnknownSurfaceErr::ObjectId(surface_id) => {
                            anyhow!("Ignoring keyboard event for unknown object {surface_id:?}")
                        },
                        UnknownSurfaceErr::Client(object_id) => {
                            anyhow!("Ignoring keyboard event for unknown client {object_id:?}")
                        },
                        UnknownSurfaceErr::Surface(client) => {
                            anyhow!("Ignoring keyboard event for unknown surface {client:?}")
                        },
                    })
                    .warn(loc!())?;

                let enter_plan = self
                    .session_mut()
                    .seat_focus
                    .on_keyboard_enter(surface_id, &keycodes, compositor_utils::is_modifier_keycode)
                    .map_err(|err| anyhow!("{err}"))
                    .location(loc!())?;

                // Clear any stale focus and pressed keys (e.g. if a previous focused
                // surface was destroyed without a host `Leave`) before simulating the
                // entered surface's held keys while unfocused.
                if enter_plan.leave_previous.is_some() || keyboard.is_focused() {
                    keyboard.set_focus(self, None, SERIAL_COUNTER.next_serial());
                }
                self.data_device_state.set_selection_focus(&self.dh, None);
                self.release_pressed_keys(enter_plan.release_keys)
                    .location(loc!())?;

                // We simulate keycodes before focusing since that is what a normal wayland application would see.
                // Modifier keys are already ordered first by `SeatFocusState::on_keyboard_enter`.
                for keycode in enter_plan.press_keys {
                    self.send_key_input(
                        keycode,
                        SmithayKeyState::Pressed,
                        SERIAL_COUNTER.next_serial(),
                    )
                    .location(loc!())?;
                }

                let serial = self.session_mut().serial_map.insert(serial);

                debug!("setting keyboard focus to surface {surface:?}");
                // Send selection offers immediately before `wl_keyboard.enter`
                // per wayland.xml so clients inspecting selection state on
                // focus-in always observe the current offer.
                self.data_device_state
                    .set_selection_focus(&self.dh, Some(client));
                keyboard.set_focus(self, Some(surface), serial);
            },
            KeyboardEvent::Leave { serial } => {
                let leave_plan = self.session_mut().seat_focus.on_keyboard_leave();
                let serial = self.session_mut().serial_map.insert(serial);
                keyboard.set_focus(self, None, serial);
                self.data_device_state.set_selection_focus(&self.dh, None);
                self.release_pressed_keys(leave_plan.release_keys)
                    .location(loc!())?;
            },
            KeyboardEvent::Key(KeyInner {
                serial,
                raw_code,
                state: istate,
            }) => {
                let serial = self.session_mut().serial_map.insert(serial);

                self.set_key_state(raw_code, istate, serial)
                    .location(loc!())?;
            },
            KeyboardEvent::RepeatInfo(info) => match info {
                RepeatInfo::Repeat { rate, delay } => {
                    keyboard.change_repeat_info(
                        i32::try_from(u32::from(rate)).location(loc!())?,
                        i32::try_from(delay).location(loc!())?,
                    );
                },
                RepeatInfo::Disable => {
                    keyboard.change_repeat_info(0, 0);
                },
            },
            KeyboardEvent::Keymap(keymap) => keyboard
                .set_keymap_from_string(self, keymap)
                .location(loc!())?,
            KeyboardEvent::Modifiers {
                serial: _,
                raw_modifiers,
                layout_index,
            } => {
                let seat = self.seat.clone();
                compositor_utils::sync_keyboard_modifiers(&seat, self, raw_modifiers, layout_index);
            },
        }

        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_toplevel_configure(&mut self, configure: &ToplevelConfigure) -> Result<()> {
        if let Some(surface) = self.find_toplevel_surface(configure.surface_id) {
            let surface_id = configure.surface_id;
            debug!("matched surface {surface_id:?}");
            let size = Some(
                (
                    configure.new_size.w.map_or(0i32, |w| u32::from(w) as i32),
                    configure.new_size.h.map_or(0i32, |h| u32::from(h) as i32),
                )
                    .into(),
            );
            let bounds = configure
                .suggested_bounds
                .filter(|bounds| bounds.w != 0 || bounds.h != 0)
                .map(|bounds| {
                    (
                        bounds.w.min(i32::MAX as u32) as i32,
                        bounds.h.min(i32::MAX as u32) as i32,
                    )
                        .into()
                });
            let states: ToplevelStateSet = configure.state.into_smithay();
            let fullscreen_output = if states.contains(xdg_toplevel::State::Fullscreen) {
                let requested_output_id =
                    compositor::with_states(surface.wl_surface(), |surface_data| {
                        surface_data
                            .data_map
                            .get::<LockedSurfaceState>()
                            .and_then(|locked| match &locked.0.lock().unwrap().state.role {
                                Some(Role::XdgToplevel(tl)) => match tl.fullscreen {
                                    Some(FullscreenState::Set(output_id)) => output_id,
                                    _ => None,
                                },
                                _ => None,
                            })
                    });
                requested_output_id
                    .and_then(|id| self.client_wl_output_for_id(surface.wl_surface(), id))
            } else {
                None
            };
            surface.with_pending_state(|ref mut state| {
                state.size = size;
                state.bounds = bounds;
                state.states = states;
                state.fullscreen_output = fullscreen_output;
                state.decoration_mode = Some(configure.decoration_mode.into_smithay());
            });
            self.emit_toplevel_restored_if_pending(surface_id, configure.session_restored);
            surface.send_configure();
            debug!("sent configure to surface {surface:?}");
        }

        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_toplevel(&mut self, toplevel: ToplevelEvent) -> Result<()> {
        match &toplevel {
            ToplevelEvent::Configure(configure) => {
                self.handle_toplevel_configure(configure).location(loc!())?;
            },
            ToplevelEvent::Close(close) => {
                if let Some(surface) = self.find_toplevel_surface(close.surface_id) {
                    surface.send_close();
                }
            },
        }
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_popup_configure(&self, configure: &PopupConfigure) -> Result<()> {
        let surface = self
            .find_popup_surface(configure.surface_id)
            .location(loc!())?;
        let surface_id = configure.surface_id;
        debug!("matched surface {surface_id:?}");
        let geometry = Rectangle::new(
            configure.position.into_smithay(),
            (configure.width, configure.height).into(),
        );
        match configure.kind {
            PopupConfigureKind::Reposition { token } => {
                surface.with_pending_state(|state| {
                    state.geometry = geometry;
                });
                surface.send_repositioned(token);
            },
            PopupConfigureKind::Initial | PopupConfigureKind::Reactive => {
                let can_configure = compositor::with_states(surface.wl_surface(), |states| {
                    let attrs = states
                        .data_map
                        .get::<XdgPopupSurfaceData>()
                        .expect("popup surface missing XdgPopupSurfaceData")
                        .lock()
                        .unwrap();
                    if !attrs.initial_configure_sent {
                        return true;
                    }
                    if surface.xdg_popup().version() < xdg_popup::EVT_REPOSITIONED_SINCE {
                        return false;
                    }
                    states
                        .cached_state
                        .get::<PopupCachedState>()
                        .current()
                        .last_acked
                        .as_ref()
                        .is_some_and(|c| c.state.positioner.reactive)
                });
                if !can_configure {
                    debug!(
                        surface_id = ?configure.surface_id,
                        kind = ?configure.kind,
                        "Ignoring host xdg_popup.configure for already-configured non-reactive or v<3 popup.",
                    );
                    return Ok(());
                }
                surface.with_pending_state(|state| {
                    state.geometry = geometry;
                });
                surface.send_configure().log_and_ignore(loc!());
            },
        }

        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_popup(&mut self, popup: PopupEvent) -> Result<()> {
        match &popup {
            PopupEvent::Configure(configure) => {
                self.handle_popup_configure(configure).location(loc!())?;
            },
            PopupEvent::Done(surface_id) => {
                if let Some(surface) = self.find_popup_surface(*surface_id) {
                    surface.send_popup_done();
                }
            },
        }
        Ok(())
    }

    fn for_each_mapped_surface(
        &self,
        mut f: impl FnMut(&WlSurface, &SurfaceData, &mut TrackedSurfaceState),
    ) {
        for surface_id in self.object_map.keys() {
            let Ok((_, _, surface)) = self.object_client_surface_from_id(surface_id) else {
                continue;
            };
            compositor::with_states(&surface, |surface_data| {
                let mut tracked = surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .expect("surfaces in object_map have LockedSurfaceState")
                    .0
                    .lock()
                    .unwrap();
                f(&surface, surface_data, &mut tracked);
            });
        }
    }

    fn remove_output_from_surfaces(&self, output_id: u32, output: Option<&Output>) {
        self.for_each_mapped_surface(|surface, surface_data, tracked| {
            let surface_state = &mut tracked.state;
            if let Some(output) = output {
                output.leave(surface);
            }
            let had_output = surface_state.output_ids.contains(&output_id);
            surface_state.output_ids.retain(|id| *id != output_id);
            if had_output {
                apply_fallback_fractional_scale(
                    surface_data,
                    surface_state.id,
                    &surface_state.output_ids,
                    &self.outputs,
                    self.active_session(),
                );
            }
            if let Some(Role::XdgToplevel(tl)) = &mut surface_state.role
                && tl.fullscreen == Some(FullscreenState::Set(Some(output_id)))
            {
                tl.fullscreen = Some(FullscreenState::Set(None));
            }
            if tracked.preserved_fullscreen_output_id == Some(output_id) {
                tracked.preserved_fullscreen_output_id = None;
            }
        });
    }

    fn output_matches_identity(local_output: &Output, output: &OutputInfo) -> bool {
        let expected_name = format!("{}_{}", output.id, output.name.as_deref().unwrap_or("None"));
        let props = local_output.physical_properties();
        local_output.name() == expected_name
            && props.size == output.physical_size.into_smithay()
            && props.subpixel == output.subpixel.into_smithay()
            && props.make == output.make
            && props.model == output.model
    }

    fn create_tracked_output(&self, output: OutputInfo) -> (Output, GlobalId) {
        let mut new_output = Output::new(
            format!("{}_{}", output.id, output.name.as_deref().unwrap_or("None")),
            PhysicalProperties {
                size: output.physical_size.into_smithay(),
                subpixel: output.subpixel.into_smithay(),
                make: output.make.clone(),
                model: output.model.clone(),
                serial_number: String::new(),
            },
        );
        compositor_utils::update_output(&mut new_output, output);
        let global_id = new_output.create_global::<Self>(&self.dh);
        (new_output, global_id)
    }

    fn remove_tracked_output(&mut self, output_id: u32) {
        let removed = self.outputs.remove(&output_id);
        self.presentation_pacer.on_output_removed(output_id);
        // Always prune `output_id` even if `Destroy` arrives before
        // `zxdg_output_v1.done` unblocked `OutputEvent::New`.
        self.remove_output_from_surfaces(
            output_id,
            removed.as_ref().map(|(local_output, _)| local_output),
        );
        if let Some((_, global_id)) = removed {
            self.dh.remove_global::<Self>(global_id);
        }
    }

    fn restore_preserved_fullscreen_for_output(&self, output_id: u32) {
        let mut restored_surfaces: Vec<ClientSurface> = Vec::new();
        self.for_each_mapped_surface(|_surface, _, tracked| {
            if tracked.preserved_fullscreen_output_id != Some(output_id) {
                return;
            }
            tracked.preserved_fullscreen_output_id = None;
            let Some(Role::XdgToplevel(tl)) = &mut tracked.state.role else {
                return;
            };
            if tl.fullscreen != Some(FullscreenState::Set(None)) {
                return;
            }
            tl.fullscreen = Some(FullscreenState::Set(Some(output_id)));
            let is_committed = self
                .active_session()
                .is_some_and(|session| session.is_surface_committed(tracked.state.id));
            if is_committed {
                restored_surfaces.push(ClientSurface {
                    client: tracked.state.client,
                    surface: tracked.state.id,
                });
            } else {
                tracked.dirty = true;
            }
        });
        for surface in restored_surfaces {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Toplevel(ToplevelRequest {
                    surface,
                    payload: ToplevelRequestPayload::SetFullscreen(Some(output_id)),
                })));
        }
    }

    fn enter_surfaces_on_output(&self, output_id: u32, output: &Output) {
        self.for_each_mapped_surface(|surface, surface_data, tracked| {
            let surface_state = &tracked.state;
            if surface_state.output_ids.contains(&output_id) {
                output.enter(surface);
                apply_fallback_fractional_scale(
                    surface_data,
                    surface_state.id,
                    &surface_state.output_ids,
                    &self.outputs,
                    self.active_session(),
                );
            }
        });
    }

    fn refresh_fallback_fractional_scales_for_output(&self, output_id: u32) {
        self.for_each_mapped_surface(|_, surface_data, tracked| {
            let surface_state = &tracked.state;
            if surface_state.output_ids.contains(&output_id) {
                apply_fallback_fractional_scale(
                    surface_data,
                    surface_state.id,
                    &surface_state.output_ids,
                    &self.outputs,
                    self.active_session(),
                );
            }
        });
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_output(&mut self, output_event: OutputEvent) -> Result<()> {
        match output_event {
            OutputEvent::New(output) => {
                let output_id = output.id;
                self.pending_stale_outputs.remove(&output_id);
                let (local_output, identity_preserved) = match self.outputs.get_mut(&output_id) {
                    Some((existing_output, _))
                        if Self::output_matches_identity(existing_output, &output) =>
                    {
                        compositor_utils::update_output(existing_output, output);
                        (existing_output.clone(), true)
                    },
                    Some(_) => {
                        // Add the replacement global before removing the old one so
                        // nested compositors never see a transient 0-output gap.
                        let (new_output, new_global_id) = self.create_tracked_output(output);
                        let old = self
                            .outputs
                            .insert(output_id, (new_output.clone(), new_global_id));
                        self.presentation_pacer.on_output_removed(output_id);
                        if let Some((old_output, old_global_id)) = old {
                            self.for_each_mapped_surface(|surface, _, tracked| {
                                old_output.leave(surface);
                                if tracked.preserved_fullscreen_output_id == Some(output_id) {
                                    tracked.preserved_fullscreen_output_id = None;
                                }
                            });
                            self.dh.remove_global::<Self>(old_global_id);
                        }
                        (new_output, false)
                    },
                    None => {
                        let (new_output, global_id) = self.create_tracked_output(output);
                        self.outputs
                            .insert(output_id, (new_output.clone(), global_id));
                        (new_output, false)
                    },
                };
                // Host compositors with `zxdg_output_v1` can emit `wl_surface.enter`
                // (`OutputsChanged`) before `zxdg_output_v1.done` unblocked `OutputEvent::New`.
                self.enter_surfaces_on_output(output_id, &local_output);
                self.refresh_fallback_fractional_scales_for_output(output_id);
                if identity_preserved {
                    self.restore_preserved_fullscreen_for_output(output_id);
                }
            },
            OutputEvent::Update(output) => {
                let output_id = output.id;
                let (local_output, _) = match self.outputs.entry(output_id) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(_) => {
                        warn!("update to unknown display {:?}", output_id);
                        return Ok(());
                    },
                };

                compositor_utils::update_output(local_output, output);
                self.refresh_fallback_fractional_scales_for_output(output_id);
            },
            OutputEvent::Destroy(output) => {
                self.pending_stale_outputs.remove(&output.id);
                self.remove_tracked_output(output.id);
            },
            OutputEvent::SyncComplete => {
                let mut stale_ids: Vec<u32> = self.pending_stale_outputs.drain().collect();
                stale_ids.sort_unstable();
                for stale_id in stale_ids {
                    self.remove_tracked_output(stale_id);
                }
            },
        };

        self.refresh_target_framerate();
        Ok(())
    }

    fn update_all_surface_dmabuf_feedback(&self, feedback: &DmabufFeedback) {
        let surface_ids: Vec<_> = self.object_map.keys().copied().collect();
        for surface_id in surface_ids {
            let Ok((_, _, surface)) = self.object_client_surface_from_id(&surface_id) else {
                continue;
            };
            compositor::with_states(&surface, |states| {
                if let Some(surface_feedback) = SurfaceDmabufFeedbackState::from_states(states) {
                    surface_feedback.set_feedback(feedback);
                }
            });
        }
    }

    fn teardown_local_dmabuf_session_globals(&mut self) {
        #[cfg(feature = "dmabuf")]
        if let Some(backend) = self.dmabuf_backend.as_ref() {
            let hardware_feedback = backend.hardware_default_feedback.clone();
            self.dmabuf_state
                .set_default_feedback(&backend.dmabuf_global, &hardware_feedback);
            self.update_all_surface_dmabuf_feedback(&hardware_feedback);
        }
        if let Some(local_global) = self.local_passthrough_dmabuf_global.take() {
            self.dmabuf_state
                .disable_global::<Self>(&self.dh, &local_global.global);
            self.dmabuf_state
                .destroy_global::<Self>(&self.dh, local_global.global);
        }
        if let Some(local_syncobj) = self.local_passthrough_syncobj_state.take() {
            let global_id = local_syncobj.into_global();
            self.dh.disable_global::<Self>(global_id.clone());
            self.dh.remove_global::<Self>(global_id);
        }
    }

    fn handle_local_dmabuf_host_caps(&mut self, caps: LocalDmabufHostCaps) -> Result<()> {
        if self.dmabuf_mode == DmabufMode::Off {
            debug!("Ignoring LocalDmabufHostCaps because --dmabuf=off.");
            return Ok(());
        }
        let Some(fd_channel) = self
            .session
            .as_ref()
            .and_then(|session| session.local_fd_channel.clone())
        else {
            debug!("Ignoring LocalDmabufHostCaps on non-local session without fd side-channel.");
            return Ok(());
        };

        let sanitized = sanitize_local_dmabuf_host_caps(&caps);
        if sanitized.formats.is_empty() {
            if let Some(session) = self.session.as_mut() {
                session.local_dmabuf = None;
            }
            self.teardown_local_dmabuf_session_globals();
            let _ = self.dh.flush_clients();
            return Ok(());
        }

        #[cfg(feature = "dmabuf")]
        let has_hardware_backend = self.dmabuf_backend.is_some();
        #[cfg(not(feature = "dmabuf"))]
        let has_hardware_backend = false;

        if has_hardware_backend {
            #[cfg(feature = "dmabuf")]
            if let Some(backend) = self.dmabuf_backend.as_ref() {
                let hw_set: HashSet<_> = self.dmabuf_supported_formats.iter().copied().collect();
                let (preferred, fallback) =
                    plan_local_dmabuf_feedback_tranches(&sanitized.formats, &hw_set);
                let pref_device = sanitized
                    .main_device
                    .map(|dev| dev as libc::dev_t)
                    .unwrap_or(backend.main_device);
                let mut builder = DmabufFeedbackBuilder::new(backend.main_device, fallback);
                if !preferred.is_empty() {
                    builder = builder.add_preference_tranche(
                        pref_device,
                        TrancheFlags::Sampling,
                        preferred,
                        3..=6,
                    );
                }
                match builder.build() {
                    Ok(local_feedback) => {
                        self.dmabuf_state
                            .set_default_feedback(&backend.dmabuf_global, &local_feedback);
                        self.update_all_surface_dmabuf_feedback(&local_feedback);
                    },
                    Err(err) => {
                        warn!(
                            ?err,
                            "Failed building local-passthrough dmabuf feedback; keeping hardware default feedback."
                        );
                    },
                }
            }
        } else {
            let new_fourccs: HashSet<Fourcc> = sanitized.formats.iter().map(|f| f.code).collect();
            let can_update_in_place =
                self.local_passthrough_dmabuf_global
                    .as_ref()
                    .is_some_and(|existing| {
                        existing.has_feedback
                            && sanitized.main_device.is_some()
                            && new_fourccs.is_subset(&existing.advertised_fourccs)
                    });
            if can_update_in_place {
                let dev = sanitized.main_device.expect("checked is_some") as libc::dev_t;
                let global = self
                    .local_passthrough_dmabuf_global
                    .as_ref()
                    .expect("checked is_some")
                    .global;
                match DmabufFeedbackBuilder::new(dev, sanitized.formats.clone()).build() {
                    Ok(feedback) => {
                        self.dmabuf_state.set_default_feedback(&global, &feedback);
                        self.update_all_surface_dmabuf_feedback(&feedback);
                    },
                    Err(err) => {
                        warn!(
                            ?err,
                            "Failed updating session local-passthrough dmabuf feedback."
                        );
                    },
                }
            } else {
                if let Some(old) = self.local_passthrough_dmabuf_global.take() {
                    self.dmabuf_state
                        .disable_global::<Self>(&self.dh, &old.global);
                    self.dmabuf_state
                        .destroy_global::<Self>(&self.dh, old.global);
                }
                let created = if let Some(dev) = sanitized.main_device {
                    match DmabufFeedbackBuilder::new(dev as libc::dev_t, sanitized.formats.clone())
                        .build()
                    {
                        Ok(feedback) => {
                            let global = self
                                .dmabuf_state
                                .create_global_with_default_feedback::<Self>(&self.dh, &feedback);
                            Some(LocalPassthroughDmabufGlobal {
                                global,
                                has_feedback: true,
                                advertised_fourccs: new_fourccs,
                            })
                        },
                        Err(err) => {
                            warn!(
                                ?err,
                                "Failed building v4 feedback for local-passthrough dmabuf global; falling back to v3."
                            );
                            let global = self
                                .dmabuf_state
                                .create_global::<Self>(&self.dh, sanitized.formats.clone());
                            Some(LocalPassthroughDmabufGlobal {
                                global,
                                has_feedback: false,
                                advertised_fourccs: new_fourccs,
                            })
                        },
                    }
                } else {
                    let global = self
                        .dmabuf_state
                        .create_global::<Self>(&self.dh, sanitized.formats.clone());
                    Some(LocalPassthroughDmabufGlobal {
                        global,
                        has_feedback: false,
                        advertised_fourccs: new_fourccs,
                    })
                };
                self.local_passthrough_dmabuf_global = created;
            }

            if sanitized.supports_explicit_sync {
                if self.local_passthrough_syncobj_state.is_none() {
                    self.local_passthrough_syncobj_state =
                        Some(WprsSyncobjState::new_passthrough_only::<Self>(&self.dh));
                }
            } else if let Some(old_syncobj) = self.local_passthrough_syncobj_state.take() {
                let global_id = old_syncobj.into_global();
                self.dh.disable_global::<Self>(global_id.clone());
                self.dh.remove_global::<Self>(global_id);
            }
        }

        if let Some(session) = self.session.as_mut() {
            if let Some(existing) = session.local_dmabuf.as_mut() {
                existing.update_host_caps(sanitized.format_set, sanitized.supports_explicit_sync);
            } else {
                session.local_dmabuf = Some(LocalDmabufServerState::new(
                    fd_channel,
                    sanitized.format_set,
                    sanitized.supports_explicit_sync,
                ));
            }
        }
        let _ = self.dh.flush_clients();
        info!(
            formats = sanitized.formats.len(),
            explicit_sync = sanitized.supports_explicit_sync,
            hardware_backend = has_hardware_backend,
            "Activated same-kernel zero-copy dmabuf passthrough for local session."
        );
        Ok(())
    }

    fn handle_local_dmabuf_buffer_released(
        &mut self,
        local_buf_id: u64,
        commit_seq: u64,
    ) -> Result<()> {
        let released = self
            .session
            .as_mut()
            .and_then(|session| session.local_dmabuf.as_mut())
            .is_some_and(|local_dmabuf| local_dmabuf.on_buffer_released(local_buf_id, commit_seq));
        if released {
            let _ = self.dh.flush_clients();
        } else {
            debug!(
                local_buf_id,
                commit_seq, "Ignoring LocalDmabufBufferReleased for unknown or inactive commit."
            );
        }
        Ok(())
    }

    fn end_session_inner(&mut self, notify_detached: bool) {
        self.pending_stale_outputs.clear();
        self.idle_refresh_timer_deadline = None;
        self.idle_refresh_timer_gen = self.idle_refresh_timer_gen.wrapping_add(1);
        self.toplevel_icon_manager_state.clear_host_icon_sizes();
        self.activation_manager_state
            .complete_all_pending_with_fallback();
        self.deactivate_all_pointer_constraints();
        self.deactivate_all_keyboard_shortcuts_inhibitors();
        self.on_idle_notify_disconnected();
        self.on_tablet_disconnected();
        self.clear_text_input_focus();
        self.loopback_forwarder.clear_all();
        if self.session.is_none() {
            self.teardown_local_dmabuf_session_globals();
            return;
        }
        self.pipe_pump.cancel_all(false);
        self.outbound_file_drops.cancel_all();
        self.file_drop_store.clear_all();
        self.clear_host_selections();
        let mut discarded_presentation = false;
        if let Some(in_flight) = &mut self.encode_in_flight {
            in_flight.discard_shadow = true;
            in_flight.mark_discard_video_encoder();
            if in_flight.presentation_feedback.take().is_some() {
                discarded_presentation = true;
            }
        }
        let Some(mut session) = self.session.take() else {
            self.teardown_local_dmabuf_session_globals();
            return;
        };
        if notify_detached {
            self.notify_systemd_status(systemd::STATUS_DETACHED);
        }
        // Drop `session.local_dmabuf` immediately so every held `WlBuffer`
        // receives `wl_buffer.release()` and every `wprsd`-held syncobj
        // `release_point` signals right away before restoring hardware
        // feedback / disabling session-scoped dmabuf & syncobj globals.
        let had_local_dmabuf = session.local_dmabuf.take().is_some();
        self.teardown_local_dmabuf_session_globals();
        if had_local_dmabuf {
            let _ = self.dh.flush_clients();
        }
        #[cfg(feature = "av1")]
        {
            let dropped_encoders = session.video_encoder_pool.clear();
            let had_encoders = !dropped_encoders.is_empty();
            drop(dropped_encoders);
            if had_encoders {
                crate::server::release_freed_heap_memory();
            }
        }
        #[cfg(feature = "vulkan")]
        for (&surface_id, surface_state) in &session.surfaces {
            if surface_state.video_tracker.is_active() {
                self.notify_dmabuf_video_session_dropped(surface_id);
            }
        }
        self.data_device_state.selection.reset_peer_generations();
        let disconnect_focus = session.seat_focus.on_disconnect();
        let remaining_buttons = if self.reset_dnd_state(disconnect_focus.release_buttons.clone()) {
            Vec::new()
        } else {
            disconnect_focus.release_buttons
        };
        self.reset_input_state(
            disconnect_focus.release_keys,
            remaining_buttons,
            session.active_pointer_gesture.take(),
            mem::take(&mut session.touch),
        );
        self.seat.remove_touch();
        self.for_each_mapped_surface(|_, _, tracked| {
            tracked.pending_buffer_delta = None;
            tracked.pending_damage = PendingDamage::None;
        });
        for (surface_id, surface_state) in session.surfaces.drain() {
            if !surface_state.presentation.is_empty() {
                discarded_presentation = true;
            }
            if let Some(held) = surface_state.held_frame_callbacks {
                self.schedule_or_fire_frame_callbacks(
                    held.surface,
                    surface_id,
                    held.callbacks,
                    held.ready_at,
                );
            }
        }
        if discarded_presentation {
            let _ = self.dh.flush_clients();
        }
        // Dropping `session` closes any pending transfer pipes and discards all
        // remaining per-session state (`surfaces`, `frame_backpressure`,
        // `heartbeat`, `sync_tree`, `serial_map`).
    }

    pub(crate) fn end_session(&mut self) {
        self.end_session_inner(true);
    }

    #[instrument(skip_all, level = "debug")]
    pub(crate) fn check_client_stall(&mut self, now: BootTime) -> bool {
        let Some(session) = self.active_session() else {
            return false;
        };
        if !session.heartbeat.is_stalled(now) {
            return false;
        }
        warn!(
            "wprsc connection stalled for >= {:?} without client activity; disconnecting.",
            session.heartbeat.stall_timeout()
        );
        self.serializer.disconnect_active_connection();
        self.end_session();
        true
    }

    #[instrument(skip_all, level = "debug")]
    fn flush_deferred_surface(&mut self, surface_id: WlSurfaceId) {
        let Ok((_, _, surface)) = self.object_client_surface_from_id(&surface_id) else {
            if let Some(session) = self.session.as_mut() {
                session.complete_initial_sync_surface(surface_id);
                let _ = session.take_held_frame_callbacks(surface_id);
                let _ = session.take_deferred_presentation_feedback(surface_id);
            }
            return;
        };
        if !surface.is_alive() {
            if let Some(session) = self.session.as_mut() {
                session.complete_initial_sync_surface(surface_id);
                let _ = session.take_held_frame_callbacks(surface_id);
                let _ = session.take_deferred_presentation_feedback(surface_id);
            }
            return;
        }

        let surface_order = get_surface_z_order(&surface);
        let parent = compositor::get_parent(&surface);
        let sync = parent.is_some() && compositor::is_sync_subsurface(&surface);
        let drained_dirty = if sync {
            DrainedDirtySync::empty()
        } else if let Some(session) = self.session.as_mut() {
            session.sync_tree.drain_dirty_descendants(&surface)
        } else {
            DrainedDirtySync::empty()
        };
        let children_dirty = !drained_dirty.is_empty();

        enum DeferredFlushOutcome {
            Sent,
            Skipped {
                mapped: bool,
            },
            #[cfg(feature = "dmabuf")]
            ReadbackInFlight,
        }

        let res = compositor::with_states(
            &surface,
            |surface_data| -> Result<DeferredFlushOutcome> {
                let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                    return Ok(DeferredFlushOutcome::Skipped { mapped: false });
                };
                let mut tracked_guard = locked_state.0.lock().unwrap();
                let tracked = &mut *tracked_guard;
                if !tracked.has_committed {
                    return Ok(DeferredFlushOutcome::Skipped { mapped: false });
                }

                sync_subsurface_role(
                    &mut tracked.state,
                    matches!(surface_data.role, Some("subsurface")),
                    parent.as_ref().map(WlSurfaceId::from_surface),
                );
                if let Some(Role::SubSurface(subsurface_state)) = &mut tracked.state.role {
                    subsurface_state.sync = sync;
                    subsurface_state.location = Point::from_smithay(
                        surface_data
                            .cached_state
                            .get::<SubsurfaceCachedState>()
                            .pending()
                            .location,
                    );
                }
                tracked.state.z_ordered_children = surface_order;

                let mut local_dmabuf_commit_to_send = None;
                if let Some(BufferAssignment::New(buffer_meta)) = tracked.state.buffer
                    && committed_wl_buffer(surface_data).is_none()
                {
                    if tracked.dmabuf.readback_in_flight.is_some() {
                        #[cfg(feature = "dmabuf")]
                        return Ok(DeferredFlushOutcome::ReadbackInFlight);
                    }
                    if let Some(pending) = tracked.dmabuf.pending_dmabuf.take() {
                        #[cfg(feature = "dmabuf")]
                        let passthrough_acquire = pending.acquire_point.clone();
                        #[cfg(not(feature = "dmabuf"))]
                        let passthrough_acquire = pending.acquire_point;
                        match self.try_send_local_dmabuf_commit(
                            surface_id,
                            &pending.dmabuf,
                            pending.metadata,
                            pending.release,
                            passthrough_acquire,
                            tracked,
                        ) {
                            Ok(commit) => {
                                local_dmabuf_commit_to_send = Some(commit);
                            },
                            Err(release) => {
                                #[cfg(feature = "dmabuf")]
                                if self.dmabuf_backend.is_some() {
                                    #[cfg(feature = "vulkan")]
                                    let video_request = self.plan_dmabuf_hw_video_request(
                                        surface_id,
                                        &tracked.state,
                                        pending.metadata,
                                        tracked,
                                    );
                                    let has_matching_backing =
                                        tracked.dmabuf.has_matching_backing(pending.metadata);
                                    #[cfg(feature = "vulkan")]
                                    let gles_backing_fresh = has_matching_backing
                                        && !tracked.dmabuf.vram_shadow_authoritative;
                                    #[cfg(not(feature = "vulkan"))]
                                    let gles_backing_fresh = has_matching_backing;
                                    #[cfg(feature = "vulkan")]
                                    let force_full = if video_request.is_some() {
                                        false
                                    } else {
                                        !gles_backing_fresh
                                    };
                                    #[cfg(not(feature = "vulkan"))]
                                    let force_full = !gles_backing_fresh;
                                    let readback_damage =
                                        tracked.dmabuf.readback_damage.take_rects();
                                    let read_rect = plan_dmabuf_read_rect(
                                        pending.metadata.width,
                                        pending.metadata.height,
                                        readback_damage.as_deref(),
                                        gles_backing_fresh,
                                    );
                                    let job_id = self.dispatch_dmabuf_readback(
                                        surface_id,
                                        tracked.dmabuf.generation,
                                        pending.dmabuf,
                                        pending.metadata,
                                        read_rect,
                                        force_full,
                                        readback_damage,
                                        pending.acquire_point,
                                        Some(release),
                                        #[cfg(feature = "vulkan")]
                                        video_request,
                                    )?;
                                    tracked.dmabuf.readback_in_flight = Some(job_id);
                                    tracked.dmabuf.had_gpu_readback = true;
                                    return Ok(DeferredFlushOutcome::ReadbackInFlight);
                                } else {
                                    release.release_now();
                                }
                                #[cfg(not(feature = "dmabuf"))]
                                release.release_now();
                            },
                        }
                    } else {
                        #[cfg(feature = "vulkan")]
                        if tracked.dmabuf.vram_shadow_authoritative
                            && self
                                .dmabuf_backend
                                .as_ref()
                                .is_some_and(crate::server::dmabuf::DmabufBackend::vulkan_active)
                        {
                            let job_id = self.dispatch_dmabuf_shadow_readback(
                                surface_id,
                                tracked.dmabuf.generation,
                                buffer_meta,
                                ShadowReadbackPurpose::ReconnectSync,
                            )?;
                            tracked.dmabuf.readback_in_flight = Some(job_id);
                            return Ok(DeferredFlushOutcome::ReadbackInFlight);
                        }
                        #[cfg(not(feature = "vulkan"))]
                        let _ = buffer_meta;
                    }
                }

                let pending_damage_rects = tracked.pending_damage.take_rects();
                let pending_buffer_delta = tracked.pending_buffer_delta.take();
                let (was_committed, icon_dirty) =
                    self.active_session().map_or((false, false), |s| {
                        (
                            s.is_surface_committed(surface_id),
                            s.is_toplevel_icon_dirty(surface_id),
                        )
                    });

                let mut surface_state_to_send = tracked.state.clone_without_buffer();
                surface_state_to_send.buffer_delta = pending_buffer_delta;
                if let Some(Role::XdgToplevel(toplevel_state)) = &mut surface_state_to_send.role {
                    toplevel_state.icon = tracked.pending_icon_update(was_committed, icon_dirty);
                    if !was_committed {
                        toplevel_state.session_binding = self
                            .session_management_state
                            .binding_for_wire(surface_id, true);
                    }
                }

                let mut has_buffer_to_send = false;
                if let Some(commit) = local_dmabuf_commit_to_send {
                    surface_state_to_send.buffer = Some(BufferAssignment::LocalDmabuf(commit));
                    surface_state_to_send.damage = pending_damage_rects;
                    has_buffer_to_send = true;
                } else {
                    match &tracked.state.buffer {
                        Some(BufferAssignment::New(_)) => {
                            let scan_damage = match &pending_damage_rects {
                                Some(rects) => ScanDamage::BufferRects(rects),
                                None => ScanDamage::Full,
                            };
                            #[cfg(feature = "dmabuf")]
                            let encoded = if committed_wl_buffer(surface_data).is_none()
                                && let Some(backing) = tracked.dmabuf.cpu_backing.as_ref()
                            {
                                Some(self.encode_and_send_cpu_buffer(
                                    backing.as_buffer_pointer(),
                                    backing.metadata(),
                                    &mut tracked.state,
                                    scan_damage,
                                ))
                            } else {
                                committed_wl_buffer(surface_data).map(|wl_buffer| {
                                    self.encode_and_send_buffer(
                                        &wl_buffer,
                                        &mut tracked.state,
                                        scan_damage,
                                    )
                                })
                            };
                            #[cfg(not(feature = "dmabuf"))]
                            let encoded = committed_wl_buffer(surface_data).map(|wl_buffer| {
                                self.encode_and_send_buffer(
                                    &wl_buffer,
                                    &mut tracked.state,
                                    scan_damage,
                                )
                            });
                            if let Some(outcome) = encoded {
                                match outcome {
                                    EncodeBufferOutcome::Sent { metadata, damage } => {
                                        surface_state_to_send.buffer =
                                            Some(BufferAssignment::New(metadata));
                                        surface_state_to_send.damage = damage;
                                        has_buffer_to_send = true;
                                    },
                                    EncodeBufferOutcome::SentLocalShm { local_ref, damage } => {
                                        surface_state_to_send.buffer =
                                            Some(BufferAssignment::LocalShm(local_ref));
                                        surface_state_to_send.damage = damage;
                                        has_buffer_to_send = true;
                                    },
                                    EncodeBufferOutcome::Unchanged => {},
                                    EncodeBufferOutcome::Failed(err) => {
                                        return Err(err).location(loc!());
                                    },
                                }
                            } else {
                                warn!(
                                    "surface {:?} had deferred External buffer without committed WlBuffer; clearing buffer",
                                    surface_id
                                );
                                tracked.state.buffer = None;
                                self.invalidate_surface_shadow(surface_id);
                                return Ok(DeferredFlushOutcome::Skipped { mapped: false });
                            }
                        },
                        Some(BufferAssignment::LocalShm(_)) => {
                            unreachable!("tracked.state.buffer on wprsd never stores LocalShm")
                        },
                        Some(BufferAssignment::LocalDmabuf(_)) => {
                            unreachable!("tracked.state.buffer on wprsd never stores LocalDmabuf")
                        },
                        Some(BufferAssignment::SinglePixel(spb)) => {
                            self.invalidate_surface_shadow(surface_id);
                            surface_state_to_send.buffer =
                                Some(BufferAssignment::SinglePixel(*spb));
                            surface_state_to_send.damage = None;
                            has_buffer_to_send = true;
                        },
                        Some(BufferAssignment::Removed) | None => {},
                    }
                }

                if was_committed
                    && !tracked.dirty
                    && !has_buffer_to_send
                    && pending_buffer_delta.is_none()
                    && !children_dirty
                {
                    return Ok(DeferredFlushOutcome::Skipped {
                        mapped: tracked.state.buffer.is_some(),
                    });
                }

                let client_surface = surface_state_to_send.client_surface();
                if matches!(surface_state_to_send.role, Some(Role::XdgToplevel(_))) {
                    self.flush_pending_xdg_toplevel_drag_attach(surface_id);
                }
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Surface(SurfaceRequest {
                        surface: client_surface,
                        payload: SurfaceRequestPayload::Commit(surface_state_to_send),
                    })));
                {
                    let session = self.session_mut();
                    session.mark_surface_committed(surface_id);
                    session.clear_toplevel_icon_dirty(surface_id);
                }
                if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
                    popup_state.grab_serial = None;
                }
                tracked.dirty = false;
                Ok(DeferredFlushOutcome::Sent)
            },
        );

        let connected = self.is_connected();
        match res {
            Ok(DeferredFlushOutcome::Sent) => {
                if let Some(session) = self.session.as_mut() {
                    session.sync_tree.record_commit(
                        &surface,
                        surface_id,
                        sync,
                        true,
                        connected,
                        &session.frame_backpressure,
                    );
                }
                let has_async_encode = self
                    .encode_in_flight
                    .as_ref()
                    .is_some_and(|e| e.surface_id == surface_id);
                self.complete_deferred_callbacks_and_presentation(
                    &surface,
                    surface_id,
                    has_async_encode,
                    true,
                );
            },
            Ok(DeferredFlushOutcome::Skipped { mapped }) => {
                if let Some(session) = self.session.as_mut() {
                    session.complete_initial_sync_surface(surface_id);
                    session.sync_tree.record_commit(
                        &surface,
                        surface_id,
                        sync,
                        false,
                        connected,
                        &session.frame_backpressure,
                    );
                }
                self.complete_deferred_callbacks_and_presentation(
                    &surface, surface_id, false, mapped,
                );
            },
            #[cfg(feature = "dmabuf")]
            Ok(DeferredFlushOutcome::ReadbackInFlight) => {
                if let Some(session) = self.session.as_mut() {
                    session.sync_tree.restore_dirty(drained_dirty);
                }
            },
            Err(err) => {
                if let Some(session) = self.session.as_mut() {
                    session.complete_initial_sync_surface(surface_id);
                    session.sync_tree.restore_dirty(drained_dirty);
                }
                Err::<(), _>(err).log_and_ignore(loc!());
                self.complete_deferred_callbacks_and_presentation(
                    &surface, surface_id, false, false,
                );
            },
        }
    }

    #[instrument(skip_all, level = "debug")]
    pub(crate) fn flush_ready_deferred_sync_ancestors(&mut self) {
        let Some(candidates) = self
            .active_session()
            .map(|session| session.sync_tree.deferred_ancestor_candidates())
        else {
            return;
        };
        for ancestor_id in candidates {
            if self
                .active_session()
                .is_none_or(|session| session.frame_backpressure.is_deferred(ancestor_id))
            {
                continue;
            }
            let Ok((_, _, ancestor)) = self.object_client_surface_from_id(&ancestor_id) else {
                if let Some(session) = self.session.as_mut() {
                    session.sync_tree.clear_deferred_ancestor(ancestor_id);
                }
                continue;
            };
            if !ancestor.is_alive() {
                if let Some(session) = self.session.as_mut() {
                    session.sync_tree.clear_deferred_ancestor(ancestor_id);
                }
                continue;
            }
            let Some(_drained) = self.session.as_mut().and_then(|session| {
                session.sync_tree.try_drain_ready_ancestor(
                    &ancestor,
                    ancestor_id,
                    &session.frame_backpressure,
                )
            }) else {
                continue;
            };
            let surface_order = get_surface_z_order(&ancestor);
            compositor::with_states(&ancestor, |surface_data| {
                let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                    return;
                };
                let mut tracked_guard = locked_state.0.lock().unwrap();
                let tracked = &mut *tracked_guard;
                if !tracked.has_committed {
                    return;
                }
                tracked.state.z_ordered_children = surface_order;
                let surface_state_to_send = tracked.state.clone_without_buffer();
                let client_surface = surface_state_to_send.client_surface();
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Surface(SurfaceRequest {
                        surface: client_surface,
                        payload: SurfaceRequestPayload::Commit(surface_state_to_send),
                    })));
                self.session_mut().mark_surface_committed(ancestor_id);
            });
        }
    }

    fn clear_surface_degraded_quads(&mut self, surface_id: WlSurfaceId) {
        if let Some(session) = self.session.as_mut()
            && let Some(surface_state) = session.surfaces.get_mut(&surface_id)
            && let Some(synced) = surface_state.synced_buffer.as_mut()
        {
            synced.degraded_quads.clear();
        }
    }

    fn run_idle_sharp_refresh(&mut self, surface_id: WlSurfaceId) {
        if !self.is_connected()
            || !self.can_start_encode()
            || self.has_dmabuf_readback_in_flight(surface_id)
        {
            return;
        }
        let tier0_mode = self.session_ref().compression_mode;
        let CompressionMode::Hybrid { .. } = tier0_mode else {
            return;
        };
        let (synced_meta, refresh_rects, optimize_coding) = {
            let session = self.session_ref();
            if session.session_locked
                || session.client_video_only
                || session.is_surface_paused(surface_id)
                || session.frame_backpressure.is_deferred(surface_id)
                || session
                    .frame_backpressure
                    .has_in_flight_for_surface(surface_id)
            {
                return;
            }
            let Some(synced) = session
                .surfaces
                .get(&surface_id)
                .and_then(|s| s.synced_buffer.as_ref())
            else {
                return;
            };
            let rects = synced
                .degraded_quads
                .collect_refresh_rects(synced.metadata.width as u32, synced.metadata.height as u32);
            if rects.is_empty() {
                return;
            }
            (
                synced.metadata,
                rects,
                session.link_estimator.should_optimize_jpeg_coding(),
            )
        };

        let Ok((_, _, surface)) = self.object_client_surface_from_id(&surface_id) else {
            self.clear_surface_degraded_quads(surface_id);
            return;
        };
        if !surface.is_alive() {
            self.clear_surface_degraded_quads(surface_id);
            return;
        }

        let surface_order = get_surface_z_order(&surface);
        let parent = compositor::get_parent(&surface);
        let sync = parent.is_some() && compositor::is_sync_subsurface(&surface);
        let parent_id = parent.as_ref().map(WlSurfaceId::from_surface);

        enum RefreshSurfaceCheck {
            Ready(SurfaceState),
            ClearStale,
            DeferToPendingCommit,
        }

        let check = compositor::with_states(&surface, |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return RefreshSurfaceCheck::ClearStale;
            };
            let tracked = locked_state.0.lock().unwrap();
            if !tracked.has_committed
                || tracked.state.buffer != Some(BufferAssignment::New(synced_meta))
            {
                return RefreshSurfaceCheck::ClearStale;
            }
            if tracked.dirty || tracked.dmabuf.readback_in_flight.is_some() {
                return RefreshSurfaceCheck::DeferToPendingCommit;
            }
            let mut surface_state = tracked.state.clone_without_buffer();
            sync_subsurface_role(
                &mut surface_state,
                matches!(surface_data.role, Some("subsurface")),
                parent_id,
            );
            if let Some(Role::SubSurface(subsurface_state)) = &mut surface_state.role {
                subsurface_state.sync = sync;
                subsurface_state.location = Point::from_smithay(
                    surface_data
                        .cached_state
                        .get::<SubsurfaceCachedState>()
                        .pending()
                        .location,
                );
            }
            if let Some(Role::XdgPopup(popup_state)) = &mut surface_state.role {
                popup_state.grab_serial = None;
            }
            surface_state.z_ordered_children = surface_order;
            RefreshSurfaceCheck::Ready(surface_state)
        });

        let mut surface_state_to_send = match check {
            RefreshSurfaceCheck::Ready(surface_state) => surface_state,
            RefreshSurfaceCheck::ClearStale => {
                self.clear_surface_degraded_quads(surface_id);
                return;
            },
            RefreshSurfaceCheck::DeferToPendingCommit => return,
        };

        let Some(mut synced) = self
            .session_mut()
            .surfaces
            .get_mut(&surface_id)
            .and_then(|s| s.synced_buffer.take())
        else {
            return;
        };
        let compressor = self
            .compressor
            .as_mut()
            .expect("compressor must be owned before shadow refresh");
        let tile_cache = self
            .tile_cache
            .as_mut()
            .expect("tile_cache must be owned before shadow refresh");
        let (header, prepared) = filtering::prepare_shadow_refresh_frame(
            &mut synced.shadow,
            surface_state_to_send.client.0,
            surface_id.0,
            synced.metadata,
            tier0_mode,
            refresh_rects,
            Some(tile_cache),
            compressor,
        );
        let n_tiles = header.tile_rects.len();
        let damage = (n_tiles < constants::SENT_DAMAGE_LIMIT).then(|| {
            header
                .tile_rects
                .iter()
                .map(|r| WprsRectangle::new(r.x as i32, r.y as i32, r.w as i32, r.h as i32))
                .collect()
        });
        let metadata = synced.metadata;
        self.dispatch_prepared_frame(
            header,
            prepared,
            synced,
            tier0_mode,
            0,
            optimize_coding,
            surface_state_to_send.content_type,
            false,
        );

        surface_state_to_send.buffer = Some(BufferAssignment::New(metadata));
        surface_state_to_send.buffer_delta = None;
        surface_state_to_send.damage = damage;
        let client_surface = surface_state_to_send.client_surface();
        self.serializer
            .writer()
            .send(SendType::Object(Request::Surface(SurfaceRequest {
                surface: client_surface,
                payload: SurfaceRequestPayload::Commit(surface_state_to_send),
            })));
        {
            let session = self.session_mut();
            session.mark_surface_committed(surface_id);
            session.idle_refresh_frames += 1;
            session.idle_refresh_tiles += n_tiles as u64;
        }
        if sync {
            self.session_mut().sync_tree.mark_dirty_sync(surface_id);
            let mut ancestor = parent;
            while let Some(cur) = ancestor {
                if !compositor::is_sync_subsurface(&cur) {
                    self.session_mut()
                        .sync_tree
                        .mark_deferred_ancestor(WlSurfaceId::from_surface(&cur));
                    self.flush_ready_deferred_sync_ancestors();
                    break;
                }
                ancestor = compositor::get_parent(&cur);
            }
        }
    }

    #[cfg(any(feature = "av1", feature = "vulkan"))]
    fn run_idle_video_lossless_refresh(&mut self, surface_id: WlSurfaceId) {
        if !self.is_connected()
            || !self.can_start_encode()
            || self.has_dmabuf_readback_in_flight(surface_id)
        {
            return;
        }
        let (synced_meta_opt, pending_refresh) = {
            let session = self.session_ref();
            if session.session_locked
                || session.client_video_only
                || session.is_surface_paused(surface_id)
                || session.frame_backpressure.is_deferred(surface_id)
                || session
                    .frame_backpressure
                    .has_in_flight_for_surface(surface_id)
            {
                return;
            }
            let Some(surface_state) = session.surfaces.get(&surface_id) else {
                return;
            };
            let pending_refresh = surface_state.video_tracker.pending_video_refresh();
            if !surface_state.video_tracker.is_active() && pending_refresh.is_none() {
                return;
            }
            (
                surface_state.synced_buffer.as_ref().map(|s| s.metadata),
                pending_refresh,
            )
        };

        let Ok((_, _, surface)) = self.object_client_surface_from_id(&surface_id) else {
            self.session_mut().clear_surface_video_state(surface_id);
            self.notify_dmabuf_video_session_dropped(surface_id);
            return;
        };
        if !surface.is_alive() {
            self.session_mut().clear_surface_video_state(surface_id);
            self.notify_dmabuf_video_session_dropped(surface_id);
            return;
        }

        let surface_order = get_surface_z_order(&surface);
        let parent = compositor::get_parent(&surface);
        let sync = parent.is_some() && compositor::is_sync_subsurface(&surface);
        let parent_id = parent.as_ref().map(WlSurfaceId::from_surface);

        enum RefreshSurfaceCheck {
            Ready(SurfaceState),
            #[cfg(feature = "vulkan")]
            DispatchedVulkanShadowReadback,
            ClearStale,
            DeferToPendingCommit,
        }

        let check = compositor::with_states(&surface, |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return RefreshSurfaceCheck::ClearStale;
            };
            #[cfg_attr(not(feature = "vulkan"), allow(unused_mut))]
            let mut tracked = locked_state.0.lock().unwrap();
            if !tracked.has_committed {
                return RefreshSurfaceCheck::ClearStale;
            }
            let Some(BufferAssignment::New(tracked_meta)) = tracked.state.buffer else {
                return RefreshSurfaceCheck::ClearStale;
            };
            if tracked.dirty || tracked.dmabuf.readback_in_flight.is_some() {
                return RefreshSurfaceCheck::DeferToPendingCommit;
            }
            #[cfg(feature = "vulkan")]
            if tracked.dmabuf.vram_shadow_authoritative {
                let Some(region) = pending_refresh else {
                    return RefreshSurfaceCheck::ClearStale;
                };
                if !self
                    .dmabuf_backend
                    .as_ref()
                    .is_some_and(crate::server::dmabuf::DmabufBackend::vulkan_active)
                {
                    tracked.dmabuf.vram_shadow_authoritative = false;
                    return RefreshSurfaceCheck::ClearStale;
                }
                let effective_region = if tracked.dmabuf.has_matching_backing(tracked_meta)
                    && synced_meta_opt == Some(tracked_meta)
                {
                    region
                } else {
                    PendingVideoRefresh::FullSurface
                };
                return match self.dispatch_dmabuf_shadow_readback(
                    surface_id,
                    tracked.dmabuf.generation,
                    tracked_meta,
                    ShadowReadbackPurpose::IdleVideoLosslessRefresh(effective_region),
                ) {
                    Ok(job_id) => {
                        tracked.dmabuf.readback_in_flight = Some(job_id);
                        RefreshSurfaceCheck::DispatchedVulkanShadowReadback
                    },
                    Err(err) => {
                        warn!(
                            ?err,
                            surface = surface_id.0,
                            "Failed dispatching VRAM shadow readback for idle lossless refresh."
                        );
                        tracked.dmabuf.vram_shadow_authoritative = false;
                        RefreshSurfaceCheck::ClearStale
                    },
                };
            }
            if synced_meta_opt != Some(tracked_meta) {
                return RefreshSurfaceCheck::ClearStale;
            }
            let mut surface_state = tracked.state.clone_without_buffer();
            sync_subsurface_role(
                &mut surface_state,
                matches!(surface_data.role, Some("subsurface")),
                parent_id,
            );
            if let Some(Role::SubSurface(subsurface_state)) = &mut surface_state.role {
                subsurface_state.sync = sync;
                subsurface_state.location = Point::from_smithay(
                    surface_data
                        .cached_state
                        .get::<SubsurfaceCachedState>()
                        .pending()
                        .location,
                );
            }
            if let Some(Role::XdgPopup(popup_state)) = &mut surface_state.role {
                popup_state.grab_serial = None;
            }
            surface_state.z_ordered_children = surface_order;
            RefreshSurfaceCheck::Ready(surface_state)
        });

        let mut surface_state_to_send = match check {
            RefreshSurfaceCheck::Ready(surface_state) => surface_state,
            #[cfg(feature = "vulkan")]
            RefreshSurfaceCheck::DispatchedVulkanShadowReadback => return,
            RefreshSurfaceCheck::ClearStale => {
                self.session_mut().clear_surface_video_state(surface_id);
                self.notify_dmabuf_video_session_dropped(surface_id);
                return;
            },
            RefreshSurfaceCheck::DeferToPendingCommit => return,
        };

        // Exit video mode and tear down the per-surface encoder immediately to
        // reclaim its memory/threads before sending the native-res lossless refresh.
        self.session_mut().clear_surface_video_state(surface_id);
        self.notify_dmabuf_video_session_dropped(surface_id);
        let Some(pending_refresh) = pending_refresh else {
            return;
        };
        let Some(mut synced) = self
            .session_mut()
            .surfaces
            .get_mut(&surface_id)
            .and_then(|s| s.synced_buffer.take())
        else {
            return;
        };
        let compressor = self
            .compressor
            .as_mut()
            .expect("compressor must be owned before video lossless refresh");
        let tile_cache = self
            .tile_cache
            .as_mut()
            .expect("tile_cache must be owned before video lossless refresh");
        let width_u32 = synced.metadata.width as u32;
        let height_u32 = synced.metadata.height as u32;
        let (header, prepared, damage) = match pending_refresh {
            PendingVideoRefresh::SubRect(rect)
                if !rect.is_full_surface(width_u32, height_u32)
                    && rect.fits_within(width_u32, height_u32) =>
            {
                let (header, prepared) = filtering::prepare_shadow_region_frame(
                    &mut synced.shadow,
                    surface_state_to_send.client.0,
                    surface_id.0,
                    synced.metadata,
                    rect.to_tile_rect(),
                    CompressionMode::Lossless,
                    Some(tile_cache),
                    compressor,
                );
                let damage = (header.tile_rects.len() < constants::SENT_DAMAGE_LIMIT).then(|| {
                    header
                        .tile_rects
                        .iter()
                        .map(|r| WprsRectangle::new(r.x as i32, r.y as i32, r.w as i32, r.h as i32))
                        .collect()
                });
                (header, prepared, damage)
            },
            PendingVideoRefresh::FullSurface | PendingVideoRefresh::SubRect(_) => {
                let (header, prepared) = filtering::prepare_shadow_full_frame(
                    &mut synced.shadow,
                    surface_state_to_send.client.0,
                    surface_id.0,
                    synced.metadata,
                    CompressionMode::Lossless,
                    Some(tile_cache),
                    compressor,
                );
                (header, prepared, None)
            },
        };
        let metadata = synced.metadata;
        self.dispatch_prepared_frame(
            header,
            prepared,
            synced,
            CompressionMode::Lossless,
            0,
            false,
            surface_state_to_send.content_type,
            false,
        );

        surface_state_to_send.buffer = Some(BufferAssignment::New(metadata));
        surface_state_to_send.buffer_delta = None;
        surface_state_to_send.damage = damage;
        let client_surface = surface_state_to_send.client_surface();
        self.serializer
            .writer()
            .send(SendType::Object(Request::Surface(SurfaceRequest {
                surface: client_surface,
                payload: SurfaceRequestPayload::Commit(surface_state_to_send),
            })));
        {
            let session = self.session_mut();
            session.mark_surface_committed(surface_id);
            session.video_idle_lossless_refreshes += 1;
        }
        if sync {
            self.session_mut().sync_tree.mark_dirty_sync(surface_id);
            let mut ancestor = parent;
            while let Some(cur) = ancestor {
                if !compositor::is_sync_subsurface(&cur) {
                    self.session_mut()
                        .sync_tree
                        .mark_deferred_ancestor(WlSurfaceId::from_surface(&cur));
                    self.flush_ready_deferred_sync_ancestors();
                    break;
                }
                ancestor = compositor::get_parent(&cur);
            }
        }
    }

    pub(crate) fn maybe_schedule_or_run_idle_refresh(&mut self, now: Instant) {
        #[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
        enum IdleRefreshKind {
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            VideoLossless,
            HybridSharp,
        }

        if !self.is_connected() {
            self.idle_refresh_timer_deadline = None;
            return;
        }
        let hybrid_delay = (self.adaptive_hybrid.enabled
            && matches!(
                self.session_ref().compression_mode,
                CompressionMode::Hybrid { .. }
            ))
        .then(|| self.adaptive_hybrid.idle_refresh_delay())
        .flatten();

        let earliest = {
            let session = self.session_ref();
            if session.session_locked {
                None
            } else {
                session
                    .surfaces
                    .iter()
                    .filter_map(|(&id, surface_state)| {
                        if surface_state.paused
                            || session.frame_backpressure.is_deferred(id)
                            || session.frame_backpressure.has_in_flight_for_surface(id)
                            || self.has_dmabuf_readback_in_flight(id)
                        {
                            return None;
                        }
                        #[cfg(any(feature = "av1", feature = "vulkan"))]
                        let video_due = (!session.client_video_only)
                            .then(|| {
                                surface_state
                                    .video_tracker
                                    .idle_lossless_refresh_due_at(&self.video_mode)
                                    .map(|due_at| (due_at, IdleRefreshKind::VideoLossless, id))
                            })
                            .flatten();
                        #[cfg(not(any(feature = "av1", feature = "vulkan")))]
                        let video_due: Option<(
                            Instant,
                            IdleRefreshKind,
                            WlSurfaceId,
                        )> = None;
                        let hybrid_due = surface_state.synced_buffer.as_ref().and_then(|synced| {
                            hybrid_delay.and_then(|delay| {
                                (!synced.degraded_quads.is_empty()).then_some((
                                    synced.last_active + delay,
                                    IdleRefreshKind::HybridSharp,
                                    id,
                                ))
                            })
                        });
                        match (video_due, hybrid_due) {
                            (Some(v), Some(h)) => Some(if v.0 <= h.0 { v } else { h }),
                            (Some(v), None) => Some(v),
                            (None, Some(h)) => Some(h),
                            (None, None) => None,
                        }
                    })
                    .min_by_key(|&(due_at, kind, id)| (due_at, kind, id.0))
            }
        };

        let Some((due_at, kind, surface_id)) = earliest else {
            self.idle_refresh_timer_deadline = None;
            return;
        };

        if due_at <= now {
            if self.can_start_encode() {
                self.idle_refresh_timer_deadline = None;
                match kind {
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    IdleRefreshKind::VideoLossless => {
                        self.run_idle_video_lossless_refresh(surface_id);
                    },
                    IdleRefreshKind::HybridSharp => {
                        self.run_idle_sharp_refresh(surface_id);
                    },
                }
            }
            return;
        }

        if self
            .idle_refresh_timer_deadline
            .is_none_or(|existing| due_at < existing)
        {
            self.idle_refresh_timer_gen = self.idle_refresh_timer_gen.wrapping_add(1);
            let expected_gen = self.idle_refresh_timer_gen;
            self.idle_refresh_timer_deadline = Some(due_at);
            let wait = due_at.saturating_duration_since(now);
            self.lh
                .insert_source(Timer::from_duration(wait), move |_, _, state| {
                    if state.idle_refresh_timer_gen == expected_gen {
                        state.idle_refresh_timer_deadline = None;
                        state.maybe_schedule_or_run_idle_refresh(Instant::now());
                    }
                    TimeoutAction::Drop
                })
                .expect("idle refresh timer registration should never fail");
        }
    }

    fn focused_window_root_id(&self) -> Option<WlSurfaceId> {
        let focused = self.seat.get_keyboard()?.current_focus()?;
        if !focused.is_alive() {
            return None;
        }
        Some(window_root_surface_id(&self.dh, &self.object_map, &focused))
    }

    fn pop_next_deferred_surface(&mut self) -> Option<WlSurfaceId> {
        let focused_root = if self.session_ref().frame_backpressure.needs_priority_pop() {
            self.focused_window_root_id()
        } else {
            None
        };
        let dh = &self.dh;
        let object_map = &self.object_map;
        self.session
            .as_mut()
            .expect("active wprsc session must exist")
            .frame_backpressure
            .pop_deferred_prioritized(|surface_id| {
                deferred_surface_priority(dh, object_map, surface_id, focused_root)
            })
    }

    #[instrument(skip_all, level = "debug")]
    pub(crate) fn flush_deferred_surfaces(&mut self) {
        while self.is_connected() && self.can_start_encode() {
            let Some(surface_id) = self.pop_next_deferred_surface() else {
                break;
            };
            if self.session_ref().is_surface_paused(surface_id) {
                continue;
            }
            self.flush_deferred_surface(surface_id);
        }
        self.flush_ready_deferred_sync_ancestors();
        self.maybe_emit_initial_sync_complete();
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_frame_ack(&mut self, seq: u64) -> Result<()> {
        let now = Instant::now();
        {
            let session = self.session_mut();
            match session.frame_backpressure.ack(seq, now) {
                AckOutcome::Unknown => {
                    debug!("ignoring stale or duplicate FrameAck({seq})");
                    return Ok(());
                },
                AckOutcome::Acked { surface_id, sample } => {
                    if let Some(sample) = sample {
                        session.link_estimator.record_delivery(sample);
                    }
                    if let Some(surface_state) = session.surfaces.get_mut(&surface_id) {
                        #[cfg(any(feature = "av1", feature = "vulkan"))]
                        surface_state.video_tracker.note_frame_acked(now);
                        if let Some(synced) = surface_state.synced_buffer.as_mut()
                            && !synced.shadow.is_compressed()
                        {
                            synced.last_active = now;
                        }
                    }
                },
            }
        }
        self.flush_deferred_surfaces();
        self.maybe_schedule_or_run_idle_refresh(now);
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_heartbeat(&self, seq: u64) -> Result<()> {
        self.serializer
            .writer()
            .send(SendType::Object(Request::HeartbeatAck { seq }));
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn sync_surface_tree(&mut self, root: &WlSurface) {
        // Collect the tree first so `get_parent` and `get_surface_z_order`
        // never re-lock `PrivateSurfaceData` while `with_surface_tree_downward`
        // holds ancestor mutexes.
        let mut surfaces = Vec::new();
        compositor::with_surface_tree_downward(
            root,
            (),
            |_, _, _| TraversalAction::DoChildren(()),
            |surface, _, _| surfaces.push(surface.clone()),
            |_, _, _| true,
        );
        for surface in &surfaces {
            let parent_id = compositor::get_parent(surface)
                .as_ref()
                .map(WlSurfaceId::from_surface);
            let sync = parent_id.is_some() && compositor::is_sync_subsurface(surface);
            let z_ordered_children = get_surface_z_order(surface);
            compositor::with_states(surface, |surface_data| {
                let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                    return;
                };
                let mut tracked_guard = locked_state.0.lock().unwrap();
                let tracked = &mut *tracked_guard;
                if !tracked.has_committed {
                    return;
                }
                let mut surface_state = tracked.state.clone();
                sync_subsurface_role(
                    &mut surface_state,
                    matches!(surface_data.role, Some("subsurface")),
                    parent_id,
                );
                if let Some(Role::SubSurface(subsurface_state)) = &mut surface_state.role {
                    subsurface_state.sync = sync;
                    subsurface_state.location = Point::from_smithay(
                        surface_data
                            .cached_state
                            .get::<SubsurfaceCachedState>()
                            .pending()
                            .location,
                    );
                }
                if let Some(Role::XdgPopup(popup_state)) = &mut surface_state.role {
                    // Never replay an explicit grab serial from a prior connection on sync.
                    popup_state.grab_serial = None;
                }
                if let Some(Role::XdgToplevel(toplevel_state)) = &mut surface_state.role {
                    toplevel_state.icon = tracked.pending_icon_update(false, false);
                }
                surface_state.z_ordered_children = z_ordered_children;

                let surface_id = surface_state.id;
                let mut surface_state_to_send = surface_state.clone_without_buffer();

                match &surface_state.buffer {
                    Some(BufferAssignment::New(buffer_meta)) => {
                        let buffer_meta = *buffer_meta;
                        #[cfg(feature = "vulkan")]
                        let has_vram_shadow = tracked.dmabuf.vram_shadow_authoritative;
                        #[cfg(not(feature = "vulkan"))]
                        let has_vram_shadow = false;
                        if committed_wl_buffer(surface_data).is_none()
                            && (tracked.dmabuf.pending_dmabuf.is_some()
                                || tracked.dmabuf.readback_in_flight.is_some()
                                || tracked.dmabuf.cpu_backing.is_some()
                                || tracked.dmabuf.last_local_dmabuf.is_some()
                                || has_vram_shadow)
                        {
                            let is_paused = self.session_ref().is_surface_paused(surface_id);
                            if tracked.dmabuf.readback_in_flight.is_some() {
                                tracked.pending_damage.mark_full();
                                tracked.dirty = true;
                                self.session_mut().record_initial_sync_deferred(surface_id);
                                return;
                            }
                            if tracked.dmabuf.pending_dmabuf.is_some() {
                                if is_paused || !self.can_start_encode() {
                                    tracked.pending_damage.mark_full();
                                    tracked.dirty = true;
                                    if !is_paused {
                                        self.session_mut().frame_backpressure.defer(surface_id);
                                        self.notify_backpressure_defer(Instant::now());
                                    }
                                    self.session_mut().record_initial_sync_deferred(surface_id);
                                    return;
                                }
                                let pending = tracked
                                    .dmabuf
                                    .pending_dmabuf
                                    .take()
                                    .expect("checked pending_dmabuf.is_some()");
                                #[cfg(feature = "dmabuf")]
                                let passthrough_acquire = pending.acquire_point.clone();
                                #[cfg(not(feature = "dmabuf"))]
                                let passthrough_acquire = pending.acquire_point;
                                match self.try_send_local_dmabuf_commit(
                                    surface_id,
                                    &pending.dmabuf,
                                    pending.metadata,
                                    pending.release,
                                    passthrough_acquire,
                                    tracked,
                                ) {
                                    Ok(commit) => {
                                        surface_state_to_send.buffer =
                                            Some(BufferAssignment::LocalDmabuf(commit));
                                    },
                                    Err(release) => {
                                        #[cfg(feature = "dmabuf")]
                                        if self.dmabuf_backend.is_some() {
                                            let has_matching_backing = tracked
                                                .dmabuf
                                                .has_matching_backing(pending.metadata)
                                                && !has_vram_shadow;
                                            let readback_damage =
                                                tracked.dmabuf.readback_damage.take_rects();
                                            let read_rect = plan_dmabuf_read_rect(
                                                pending.metadata.width,
                                                pending.metadata.height,
                                                readback_damage.as_deref(),
                                                has_matching_backing,
                                            );
                                            match self.dispatch_dmabuf_readback(
                                                surface_id,
                                                tracked.dmabuf.generation,
                                                pending.dmabuf,
                                                pending.metadata,
                                                read_rect,
                                                !has_matching_backing,
                                                readback_damage,
                                                pending.acquire_point,
                                                Some(release),
                                                #[cfg(feature = "vulkan")]
                                                None,
                                            ) {
                                                Ok(job_id) => {
                                                    tracked.dmabuf.readback_in_flight =
                                                        Some(job_id);
                                                    tracked.dmabuf.had_gpu_readback = true;
                                                    tracked.pending_damage.mark_full();
                                                    tracked.dirty = true;
                                                    self.session_mut()
                                                        .record_initial_sync_deferred(surface_id);
                                                    return;
                                                },
                                                Err(err) => {
                                                    warn!(
                                                        "skipping unreadable dmabuf during surface sync: {err:?}"
                                                    );
                                                    surface_state_to_send.buffer = None;
                                                },
                                            }
                                        } else {
                                            release.release_now();
                                            surface_state_to_send.buffer = None;
                                        }
                                        #[cfg(not(feature = "dmabuf"))]
                                        {
                                            release.release_now();
                                            surface_state_to_send.buffer = None;
                                        }
                                    },
                                }
                            } else if has_vram_shadow {
                                #[cfg(feature = "vulkan")]
                                if self.dmabuf_backend.as_ref().is_some_and(
                                    crate::server::dmabuf::DmabufBackend::vulkan_active,
                                ) {
                                    if is_paused {
                                        tracked.pending_damage.mark_full();
                                        tracked.dirty = true;
                                        self.session_mut().record_initial_sync_deferred(surface_id);
                                        return;
                                    }
                                    match self.dispatch_dmabuf_shadow_readback(
                                        surface_id,
                                        tracked.dmabuf.generation,
                                        buffer_meta,
                                        ShadowReadbackPurpose::ReconnectSync,
                                    ) {
                                        Ok(job_id) => {
                                            tracked.dmabuf.readback_in_flight = Some(job_id);
                                            tracked.pending_damage.mark_full();
                                            tracked.dirty = true;
                                            self.session_mut()
                                                .record_initial_sync_deferred(surface_id);
                                            return;
                                        },
                                        Err(err) => {
                                            warn!(
                                                "skipping VRAM shadow readback during surface sync: {err:?}"
                                            );
                                            tracked.dmabuf.vram_shadow_authoritative = false;
                                            surface_state_to_send.buffer = None;
                                        },
                                    }
                                } else {
                                    let _ = buffer_meta;
                                    surface_state_to_send.buffer = None;
                                }
                                #[cfg(not(feature = "vulkan"))]
                                {
                                    let _ = buffer_meta;
                                    surface_state_to_send.buffer = None;
                                }
                            } else if let Some(backing) = tracked.dmabuf.cpu_backing.as_ref() {
                                #[cfg(feature = "dmabuf")]
                                {
                                    if is_paused || !self.can_start_encode() {
                                        tracked.pending_damage.mark_full();
                                        tracked.dirty = true;
                                        if !is_paused {
                                            self.session_mut().frame_backpressure.defer(surface_id);
                                            self.notify_backpressure_defer(Instant::now());
                                        }
                                        self.session_mut().record_initial_sync_deferred(surface_id);
                                        return;
                                    }
                                    match self.encode_and_send_cpu_buffer(
                                        backing.as_buffer_pointer(),
                                        backing.metadata(),
                                        &mut surface_state_to_send,
                                        ScanDamage::Full,
                                    ) {
                                        EncodeBufferOutcome::Sent { metadata, .. } => {
                                            surface_state_to_send.buffer =
                                                Some(BufferAssignment::New(metadata));
                                        },
                                        EncodeBufferOutcome::SentLocalShm { local_ref, .. } => {
                                            surface_state_to_send.buffer =
                                                Some(BufferAssignment::LocalShm(local_ref));
                                        },
                                        EncodeBufferOutcome::Unchanged => {
                                            surface_state_to_send.buffer = None;
                                        },
                                        EncodeBufferOutcome::Failed(err) => {
                                            warn!(
                                                "skipping unreadable dmabuf backing during surface sync: {err:?}"
                                            );
                                            surface_state_to_send.buffer = None;
                                        },
                                    }
                                }
                                #[cfg(not(feature = "dmabuf"))]
                                {
                                    let _ = backing;
                                    surface_state_to_send.buffer = None;
                                }
                            } else if let Some((weak_dmabuf, meta)) =
                                tracked.dmabuf.last_local_dmabuf.clone()
                            {
                                // Seamless detach -> remote SSH attach fallback: if the
                                // app's last local-passthrough dmabuf is still alive
                                // and a hardware GLES backend is active, read it back
                                // once into `cpu_backing` without touching the already-
                                // released `WlBuffer`.
                                #[cfg(feature = "dmabuf")]
                                if self.dmabuf_backend.is_some()
                                    && let Some(dmabuf) = weak_dmabuf.upgrade()
                                {
                                    if is_paused {
                                        tracked.pending_damage.mark_full();
                                        tracked.dirty = true;
                                        self.session_mut().record_initial_sync_deferred(surface_id);
                                        return;
                                    }
                                    let read_rect = DmabufReadRect::full(meta.width, meta.height);
                                    match self.dispatch_dmabuf_readback(
                                        surface_id,
                                        tracked.dmabuf.generation,
                                        dmabuf,
                                        meta,
                                        read_rect,
                                        true,
                                        None,
                                        None,
                                        None,
                                        #[cfg(feature = "vulkan")]
                                        None,
                                    ) {
                                        Ok(job_id) => {
                                            tracked.dmabuf.readback_in_flight = Some(job_id);
                                            tracked.dmabuf.had_gpu_readback = true;
                                            tracked.pending_damage.mark_full();
                                            tracked.dirty = true;
                                            self.session_mut()
                                                .record_initial_sync_deferred(surface_id);
                                            return;
                                        },
                                        Err(err) => {
                                            warn!(
                                                "skipping remote fallback dmabuf readback during surface sync: {err:?}"
                                            );
                                            surface_state_to_send.buffer = None;
                                        },
                                    }
                                } else {
                                    surface_state_to_send.buffer = None;
                                }
                                #[cfg(not(feature = "dmabuf"))]
                                {
                                    let _ = (weak_dmabuf, meta);
                                    surface_state_to_send.buffer = None;
                                }
                            }
                        } else {
                            if !self.can_start_encode() {
                                tracked.pending_damage.mark_full();
                                tracked.dirty = true;
                                self.session_mut().frame_backpressure.defer(surface_id);
                                self.notify_backpressure_defer(Instant::now());
                                self.session_mut().record_initial_sync_deferred(surface_id);
                                return;
                            }
                            match committed_wl_buffer(surface_data) {
                                Some(wl_buffer) => {
                                    match self.encode_and_send_buffer(
                                        &wl_buffer,
                                        &mut surface_state_to_send,
                                        ScanDamage::Full,
                                    ) {
                                        EncodeBufferOutcome::Sent { metadata, .. } => {
                                            surface_state_to_send.buffer =
                                                Some(BufferAssignment::New(metadata));
                                        },
                                        EncodeBufferOutcome::SentLocalShm { local_ref, .. } => {
                                            surface_state_to_send.buffer =
                                                Some(BufferAssignment::LocalShm(local_ref));
                                        },
                                        EncodeBufferOutcome::Unchanged => {
                                            surface_state_to_send.buffer = None;
                                        },
                                        EncodeBufferOutcome::Failed(err) => {
                                            warn!(
                                                "skipping unreadable shm buffer during surface sync: {err:?}"
                                            );
                                            surface_state_to_send.buffer = None;
                                        },
                                    }
                                },
                                None => {
                                    warn!(
                                        "surface {:?} had BufferAssignment::New without committed WlBuffer; clearing buffer for sync",
                                        surface_id
                                    );
                                    surface_state_to_send.buffer = None;
                                },
                            }
                        }
                    },
                    Some(BufferAssignment::LocalShm(_)) => {
                        unreachable!("tracked.state.buffer on wprsd never stores LocalShm")
                    },
                    Some(BufferAssignment::LocalDmabuf(_)) => {
                        unreachable!("tracked.state.buffer on wprsd never stores LocalDmabuf")
                    },
                    Some(BufferAssignment::SinglePixel(spb)) => {
                        surface_state_to_send.buffer = Some(BufferAssignment::SinglePixel(*spb));
                    },
                    Some(BufferAssignment::Removed) | None => {},
                }

                if let Some(Role::XdgToplevel(toplevel_state)) = &mut surface_state_to_send.role {
                    toplevel_state.session_binding = self
                        .session_management_state
                        .binding_for_wire(surface_id, true);
                }

                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Surface(SurfaceRequest {
                        surface: surface_state.client_surface(),
                        payload: SurfaceRequestPayload::Commit(surface_state_to_send),
                    })));
                {
                    let session = self.session_mut();
                    session.mark_surface_committed(surface_id);
                    session.clear_toplevel_icon_dirty(surface_id);
                }
                if tracked.state.buffer.is_some() {
                    tracked.dirty = false;
                }
            });
        }
        if let Some(session) = self.session.as_mut() {
            session
                .sync_tree
                .mark_tree_root_if_deferred_sync_descendant(root, &session.frame_backpressure);
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_connect(&mut self, conn_id: u64, attach_info: ClientAttachInfo) -> Result<()> {
        if self.session.is_some() {
            self.end_session_inner(false);
        } else {
            self.reset_input_state(Vec::new(), Vec::new(), None, ServerTouchState::default());
        }
        // Keep existing `wl_output` globals live until the new client's
        // `OutputEvent::New` + `OutputEvent::SyncComplete` batch reconciles
        // them (avoiding tear-down churn on same-client reconnect and
        // transient 0-output drops when switching between multi- and
        // single-monitor clients).
        self.pending_stale_outputs = self.outputs.keys().copied().collect();
        // Clear all previous-session `output_ids` unconditionally (including IDs
        // recorded by `OutputsChanged` before `OutputEvent::New` arrived), and
        // clear any pending popup grab serials or deferred commit state from a
        // previous session.
        self.for_each_mapped_surface(|surface, _, tracked| {
            tracked.pending_buffer_delta = None;
            tracked.pending_damage = PendingDamage::None;
            let surface_state = &mut tracked.state;
            for (local_output, _) in self.outputs.values() {
                local_output.leave(surface);
            }
            surface_state.output_ids.clear();
            match &mut surface_state.role {
                Some(Role::XdgPopup(popup_state)) => {
                    popup_state.grab_serial = None;
                },
                Some(Role::XdgToplevel(toplevel_state)) => {
                    if let Some(FullscreenState::Set(output_id)) = &mut toplevel_state.fullscreen {
                        if let Some(prev_id) = output_id.take() {
                            tracked.preserved_fullscreen_output_id = Some(prev_id);
                        }
                    } else {
                        tracked.preserved_fullscreen_output_id = None;
                    }
                },
                _ => {},
            }
        });
        self.refresh_target_framerate();
        self.reset_dnd_state(Vec::new());
        let hw_video_codecs = self.hw_video_encode_codecs();
        let server_codecs = crate::video::server_video_codecs(&hw_video_codecs);
        let negotiated_video_codecs = crate::video::negotiate_video_codecs(
            &attach_info.supported_video_codecs,
            &server_codecs,
        );
        let local_shm_active = attach_info.local_fd_channel.is_some();
        self.compression_mode = CompressionMode::Lossless;
        self.session = Some(ClientSession::new(
            conn_id,
            BootTime::now(),
            self.adaptive_hybrid.clone(),
            self.compression_mode,
            self.worker_count,
            self.resolve_base_framerate_hz(),
            negotiated_video_codecs.clone(),
            attach_info.local_fd_channel,
            attach_info.video_only,
            #[cfg(feature = "av1")]
            &self.video_mode,
        ));
        self.notify_systemd_status(systemd::STATUS_ATTACHED);
        if let Some(in_flight) = &mut self.encode_in_flight {
            in_flight.discard_shadow = true;
        }

        let target_tile_cache = attach_info.tile_cache_l2.clamped();
        let has_live_cache = self.encode_in_flight.is_none()
            && self
                .tile_cache
                .as_ref()
                .is_some_and(|c| c.is_enabled() && !c.is_reset_pending());
        let tile_cache_resumed = decide_tile_cache_resume(
            has_live_cache,
            self.tile_cache_config,
            target_tile_cache,
            self.tile_cache_session_id,
            self.tile_cache_committed_seq,
            attach_info.cache_resume,
        );
        if tile_cache_resumed {
            self.tile_cache_last_connect_resumed = true;
            let occupied_slots = self
                .tile_cache
                .as_ref()
                .map_or(0, filtering::ServerTileCache::occupied_slots);
            info!(
                conn_id,
                committed_seq = self.tile_cache_committed_seq,
                occupied_slots,
                "Resumed warm RAM tile cache on client reconnect.",
            );
        } else {
            self.reset_tile_cache_session_for_cold_connect(target_tile_cache);
            debug!(
                conn_id,
                ?target_tile_cache,
                client_resume_seq = attach_info.cache_resume.last_applied_seq,
                "Starting cold RAM tile cache session for attached client.",
            );
        }

        self.serializer
            .writer()
            .send(SendType::Object(Request::Capabilities(Capabilities {
                xwayland: self.xwayland_display.is_some(),
                xwayland_display: self.xwayland_display,
                server_instance_id: self.instance_id,
                remote_host_id: self.remote_host_id,
                tile_cache_session_id: self.tile_cache_session_id,
                tile_cache_resumed,
                supported_video_codecs: negotiated_video_codecs,
                local_shm: local_shm_active,
            })));

        let toplevel_surfaces: Vec<WlSurface> = self
            .xdg_shell_state
            .toplevel_surfaces()
            .iter()
            .map(|surface| surface.wl_surface().clone())
            .collect();
        let toplevel_nodes: Vec<(WlSurfaceId, Option<WlSurfaceId>)> = self
            .xdg_shell_state
            .toplevel_surfaces()
            .iter()
            .map(|toplevel| {
                let id = WlSurfaceId::from_surface(toplevel.wl_surface());
                let parent_id = toplevel
                    .parent()
                    .filter(Resource::is_alive)
                    .map(|parent| WlSurfaceId::from_surface(&parent));
                (id, parent_id)
            })
            .collect();
        let toplevel_order = order_toplevels_parents_first(&toplevel_nodes);
        let popup_surfaces: Vec<WlSurface> = self
            .xdg_shell_state
            .popup_surfaces()
            .iter()
            .map(|surface| surface.wl_surface().clone())
            .collect();
        for idx in toplevel_order {
            self.sync_surface_tree(&toplevel_surfaces[idx]);
        }
        for root in &popup_surfaces {
            self.sync_surface_tree(root);
        }

        if let Some(cursor_status) = self.cursor_status.clone() {
            self.send_cursor_status(&cursor_status);
        }
        self.resync_pointer_constraints();
        self.resync_idle_inhibitors();
        self.resync_idle_notifications();
        self.resync_keyboard_shortcuts_inhibitors();
        let _ = self
            .session_management_state
            .prune_stale_inactive_sessions();
        self.session_mut().finish_initial_sync_building();
        self.maybe_emit_initial_sync_complete();

        Ok(())
    }

    pub(crate) fn send_cursor_status(&mut self, image: &SmithayCursorImageStatus) {
        let cursor_image_status = match image {
            SmithayCursorImageStatus::Hidden => CursorImageStatus::Hidden,
            SmithayCursorImageStatus::Surface(surface) => {
                let client_surface = log_and_return!(ClientSurface::from_surface(surface));
                log_and_return!(self.insert_surface(surface));

                let hotspot = compositor::with_states(surface, |surface_data| {
                    let hotspot = surface_data
                        .data_map
                        .get::<CursorImageSurfaceData>()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .hotspot;

                    let mut tracked = surface_data
                        .data_map
                        .get::<LockedSurfaceState>()
                        .unwrap()
                        .0
                        .lock()
                        .unwrap();
                    tracked.state.role = Some(Role::Cursor(Point::from_smithay(hotspot)));
                    tracked.dirty = true;

                    hotspot
                });

                self.sync_surface_if_unsynced(surface);

                CursorImageStatus::Surface {
                    client_surface,
                    hotspot: Point::from_smithay(hotspot),
                }
            },
            SmithayCursorImageStatus::Named(icon) => {
                CursorImageStatus::Named(CursorShape::from_smithay(*icon))
            },
        };

        let serial = self
            .active_session()
            .and_then(|session| session.last_pointer_enter_serial);
        let seq = self.next_cursor_seq;
        self.next_cursor_seq += 1;
        self.serializer
            .writer()
            .send(SendType::Object(Request::CursorImage(CursorImage {
                serial,
                seq,
                status: cursor_image_status,
            })));
    }

    pub(crate) fn sync_surface_if_unsynced(&mut self, surface: &WlSurface) {
        let surface_id = WlSurfaceId::from_surface(surface);
        let encoding_live = self
            .encode_in_flight
            .as_ref()
            .is_some_and(|e| e.surface_id == surface_id && !e.discard_shadow);
        if self.active_session().is_some_and(|session| {
            !session.is_surface_committed(surface_id)
                && !session.has_synced_local_shm(surface_id)
                && !session.has_synced_local_dmabuf(surface_id)
                && !encoding_live
                && !session.frame_backpressure.is_deferred(surface_id)
                && !self.has_dmabuf_readback_in_flight(surface_id)
        }) {
            self.sync_surface_tree(surface);
        }
    }

    pub(crate) fn request_host_selection_read(
        &mut self,
        kind: SelectionKind,
        selection_id: SelectionId,
        mime_type: String,
        fd: OwnedFd,
    ) {
        if !self.is_connected() || self.session_ref().session_locked {
            return;
        }
        if !self.data_device_state.selection.matches_peer_read(
            kind,
            selection_id,
            &mime_type,
            false,
        ) {
            return;
        }
        let transfer_id = self.data_device_state.selection.allocate_transfer_id();
        if self.pipe_pump.start_write(transfer_id, fd) {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Selection(
                    SelectionMessage::Read {
                        kind,
                        selection_id,
                        transfer_id,
                        mime_type,
                    },
                )));
        }
    }

    pub(crate) fn request_host_dnd_transfer(
        &mut self,
        offer_id: u64,
        mime_type: String,
        fd: OwnedFd,
    ) {
        if !self.is_connected() || self.session_ref().session_locked {
            return;
        }
        let transfer_id = self.data_device_state.selection.allocate_transfer_id();
        if self.pipe_pump.start_write(transfer_id, fd) {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Data(
                    DataRequest::DestinationRequest(
                        DataDestinationRequest::DnDRequestDataTransfer {
                            offer_id,
                            mime_type,
                            transfer_id,
                        },
                    ),
                )));
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_selection_event(&mut self, selection_event: SelectionMessage) -> Result<()> {
        match selection_event {
            SelectionMessage::Offer {
                kind,
                selection_id,
                serial: _,
                mime_types,
            } => {
                self.apply_host_selection_offer(kind, selection_id, mime_types);
            },
            SelectionMessage::Read {
                kind,
                selection_id,
                transfer_id,
                mime_type,
            } => {
                let writer = self.serializer.writer();
                let conn_id = self.session_ref().conn_id;
                let locked = self.session_ref().session_locked;
                let source = self
                    .data_device_state
                    .selection
                    .local_handle_for_read(kind, selection_id, &mime_type, locked)
                    .filter(|source| source.is_alive())
                    .cloned();
                let Some(source) = source else {
                    writer.send_on_connection(
                        conn_id,
                        SendType::Object(Request::Selection(SelectionMessage::Data {
                            transfer_id,
                            chunk: DataToTransfer::empty_eof(),
                        })),
                    );
                    return Ok(());
                };
                let (recv_fd, send_fd) = match pipe_pump::create_nonblocking_read_pipe() {
                    Ok(fds) => fds,
                    Err(err) => {
                        writer.send_on_connection(
                            conn_id,
                            SendType::Object(Request::Selection(SelectionMessage::Data {
                                transfer_id,
                                chunk: DataToTransfer::empty_eof(),
                            })),
                        );
                        return Err(err).location(loc!());
                    },
                };
                source.send(mime_type, send_fd);
                _ = self.dh.flush_clients();
                self.pipe_pump
                    .start_read(transfer_id, recv_fd, move |chunk| {
                        debug!(
                            transfer_id = transfer_id.0,
                            len = chunk.data.len(),
                            eof = chunk.eof,
                            "Streaming selection chunk to client."
                        );
                        writer.send_on_connection(
                            conn_id,
                            SendType::Object(Request::Selection(SelectionMessage::Data {
                                transfer_id,
                                chunk,
                            })),
                        )
                    });
            },
            SelectionMessage::Data { transfer_id, chunk } => {
                if self.session_ref().session_locked {
                    return Ok(());
                }
                self.pipe_pump.push_chunk(transfer_id, chunk);
            },
        }
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_data_event(&mut self, data_event: DataEvent) -> Result<()> {
        match data_event {
            DataEvent::SourceEvent(DataSourceEvent::DnDMimeTypeAcceptedByDestination {
                source_id,
                mime_type,
            }) => {
                self.handle_dnd_source_target(source_id, mime_type);
            },
            DataEvent::SourceEvent(DataSourceEvent::DnDSendRequested {
                source_id,
                mime_type,
                transfer_id,
            }) => {
                let writer = self.serializer.writer();
                let conn_id = self.session_ref().conn_id;
                if self.session_ref().session_locked {
                    writer.send_on_connection(
                        conn_id,
                        SendType::Object(Request::Data(DataRequest::TransferData(
                            transfer_id,
                            DataToTransfer::empty_eof(),
                        ))),
                    );
                    return Ok(());
                }
                let file_mime_kind = self
                    .session_ref()
                    .file_dnd_enabled
                    .then(|| file_dnd::file_dnd_mime_kind(&mime_type))
                    .flatten();
                if file_mime_kind.is_some()
                    && !self
                        .data_device_state
                        .is_active_dnd_source_dropped(source_id)
                {
                    debug!(
                        source_id,
                        transfer_id = transfer_id.0,
                        %mime_type,
                        "Rejecting pre-drop file-DnD send request with immediate EOF."
                    );
                    writer.send_on_connection(
                        conn_id,
                        SendType::Object(Request::Data(DataRequest::TransferData(
                            transfer_id,
                            DataToTransfer::empty_eof(),
                        ))),
                    );
                    return Ok(());
                }
                let (recv_fd, send_fd) = match pipe_pump::create_nonblocking_read_pipe() {
                    Ok(fds) => fds,
                    Err(err) => {
                        writer.send_on_connection(
                            conn_id,
                            SendType::Object(Request::Data(DataRequest::TransferData(
                                transfer_id,
                                DataToTransfer::empty_eof(),
                            ))),
                        );
                        return Err(err).location(loc!());
                    },
                };
                if let Err(err) = self
                    .data_device_state
                    .request_client_dnd_send(source_id, mime_type, send_fd)
                {
                    writer.send_on_connection(
                        conn_id,
                        SendType::Object(Request::Data(DataRequest::TransferData(
                            transfer_id,
                            DataToTransfer::empty_eof(),
                        ))),
                    );
                    return Err(err);
                }
                _ = self.dh.flush_clients();
                if let Some(mime_kind) = file_mime_kind {
                    let spawner = self.outbound_file_drops.spawner();
                    self.pipe_pump.start_read_bounded(
                        transfer_id,
                        recv_fd,
                        file_dnd::MAX_FILE_DND_URI_LIST_BYTES,
                        move |outcome| {
                            let stream_writer = writer.clone();
                            file_dnd::dispatch_bounded_file_dnd_uri_list(
                                transfer_id,
                                mime_kind,
                                outcome,
                                &spawner,
                                |chunk| {
                                    writer.send_on_connection(
                                        conn_id,
                                        SendType::Object(Request::Data(DataRequest::TransferData(
                                            transfer_id,
                                            chunk,
                                        ))),
                                    );
                                },
                                move |msg, cancel| {
                                    let is_abort =
                                        matches!(msg, file_dnd::FileDropMessage::Abort { .. });
                                    let wire_msg =
                                        SendType::Object(Request::Data(DataRequest::FileDrop(msg)));
                                    if is_abort {
                                        stream_writer.send_on_connection(conn_id, wire_msg)
                                    } else {
                                        stream_writer.send_on_connection_bulk_paced(
                                            conn_id,
                                            wire_msg,
                                            file_dnd::MAX_QUEUED_FILE_DROP_CHUNKS,
                                            cancel,
                                        )
                                    }
                                },
                            );
                        },
                    );
                } else {
                    self.pipe_pump
                        .start_read(transfer_id, recv_fd, move |chunk| {
                            debug!(
                                transfer_id = transfer_id.0,
                                len = chunk.data.len(),
                                eof = chunk.eof,
                                "Streaming DnD chunk to client."
                            );
                            writer.send_on_connection(
                                conn_id,
                                SendType::Object(Request::Data(DataRequest::TransferData(
                                    transfer_id,
                                    chunk,
                                ))),
                            )
                        });
                }
            },
            DataEvent::SourceEvent(DataSourceEvent::DnDActionSelected { source_id, action }) => {
                self.handle_dnd_source_action(source_id, action)
                    .location(loc!())?;
            },
            DataEvent::SourceEvent(DataSourceEvent::DnDDropPerformed { source_id }) => {
                self.handle_dnd_source_drop_performed(source_id);
            },
            DataEvent::SourceEvent(DataSourceEvent::DnDFinished { source_id }) => {
                self.handle_dnd_source_finished_or_cancelled(source_id, true);
            },
            DataEvent::SourceEvent(DataSourceEvent::DnDCancelled { source_id }) => {
                self.handle_dnd_source_finished_or_cancelled(source_id, false);
            },
            DataEvent::DestinationEvent(DataDestinationEvent::DnDSourceActions {
                offer_id,
                actions,
            }) => {
                self.handle_dnd_offer_source_actions(offer_id, actions)
                    .location(loc!())?;
            },
            DataEvent::DestinationEvent(DataDestinationEvent::DnDActionSelected {
                offer_id,
                action,
            }) => {
                self.handle_dnd_offer_selected_action(offer_id, action)
                    .location(loc!())?;
            },
            DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(drag_enter)) => {
                let (_, _, surface) = self
                    .object_client_surface_from_id(&drag_enter.surface)
                    .map_err(|err| match err {
                        UnknownSurfaceErr::ObjectId(surface_id) => {
                            anyhow!("Ignoring DnDEnter event for unknown object {surface_id:?}")
                        },
                        UnknownSurfaceErr::Client(object_id) => {
                            anyhow!("Ignoring DnDEnter event for unknown client {object_id:?}")
                        },
                        UnknownSurfaceErr::Surface(client) => {
                            anyhow!("Ignoring DnDEnter event for unknown surface {client:?}")
                        },
                    })
                    .warn(loc!())?;
                self.handle_dnd_enter(drag_enter, surface)
                    .location(loc!())?;
            },
            DataEvent::DestinationEvent(DataDestinationEvent::DnDLeave { offer_id }) => {
                debug!("drag leave {offer_id}");
                self.handle_dnd_leave(offer_id);
            },
            DataEvent::DestinationEvent(DataDestinationEvent::DnDMotion { offer_id, loc }) => {
                debug!("drag moved to {loc:?} for offer {offer_id}");
                self.handle_dnd_motion(offer_id, loc.x, loc.y);
            },
            DataEvent::DestinationEvent(DataDestinationEvent::DnDDrop { offer_id }) => {
                debug!("drag dropped for offer {offer_id}");
                self.handle_dnd_drop(offer_id);
            },
            DataEvent::TransferData(transfer_id, data) => {
                if self.session_ref().session_locked {
                    return Ok(());
                }
                self.pipe_pump.push_chunk(transfer_id, data);
            },
            DataEvent::FileDrop(msg) => {
                if !self.session_ref().file_dnd_enabled || self.session_ref().session_locked {
                    return Ok(());
                }
                file_dnd::handle_incoming_file_drop(
                    msg,
                    &mut self.file_drop_store,
                    &mut self.pipe_pump,
                );
            },
        }

        Ok(())
    }

    fn surface_needs_resume_flush(&self, surface_id: WlSurfaceId) -> bool {
        self.object_client_surface_from_id(&surface_id)
            .ok()
            .is_some_and(|(_, _, surface)| {
                surface.is_alive()
                    && compositor::with_states(&surface, |surface_data| {
                        surface_data
                            .data_map
                            .get::<LockedSurfaceState>()
                            .is_some_and(|locked| {
                                let tracked = locked.0.lock().unwrap();
                                tracked.has_committed
                                    && tracked.dirty
                                    && tracked.state.buffer.is_some()
                            })
                    })
            })
    }

    fn resume_surface_if_unpaused(&mut self, surface_id: WlSurfaceId) -> bool {
        if self.session_ref().is_surface_paused(surface_id)
            || self.has_dmabuf_readback_in_flight(surface_id)
        {
            return false;
        }
        if self.surface_needs_resume_flush(surface_id) {
            self.session_mut().frame_backpressure.defer(surface_id);
            true
        } else {
            if let Some(session) = self.session.as_mut() {
                drop(session.take_deferred_presentation_feedback(surface_id));
            }
            self.release_held_frame_callbacks(surface_id);
            false
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_surface_event(&mut self, surface_event: SurfaceEvent) -> Result<()> {
        let outputs = match surface_event.payload {
            SurfaceEventPayload::BufferResyncRequested => {
                // Clear synced shadow state unconditionally before resolving
                // the surface so the next application commit transmits a full
                // frame without triggering an eager retry loop if client
                // `/dev/shm` is full. Also reset the connection-wide tile cache
                // in band so any client decode failure cannot leave slot state
                // diverged across subsequent frames.
                self.invalidate_surface_shadow(surface_event.surface_id);
                self.reset_tile_cache_for_peer();
                return Ok(());
            },
            SurfaceEventPayload::PreferredFractionalScale(scale120) => {
                let (Some(nonzero_scale120), Some(scale)) =
                    (NonZeroU32::new(scale120), fractional_scale_to_f64(scale120))
                else {
                    warn!(
                        surface = surface_event.surface_id.0,
                        "Ignoring invalid zero PreferredFractionalScale event."
                    );
                    return Ok(());
                };
                let (_, _, surface) = self
                    .object_client_surface_from_id(&surface_event.surface_id)
                    .map_err(|err| match err {
                        UnknownSurfaceErr::ObjectId(surface_id) => anyhow!(
                            "Ignoring PreferredFractionalScale({scale120}) event for unknown object {surface_id:?}"
                        ),
                        UnknownSurfaceErr::Client(object_id) => anyhow!(
                            "Ignoring PreferredFractionalScale({scale120}) event for unknown client {object_id:?}"
                        ),
                        UnknownSurfaceErr::Surface(client) => anyhow!(
                            "Ignoring PreferredFractionalScale({scale120}) event for unknown surface {client:?}"
                        ),
                    })
                    .warn(loc!())?;
                if !surface.is_alive() {
                    return Ok(());
                }
                self.session_mut()
                    .set_preferred_fractional_scale(surface_event.surface_id, nonzero_scale120);
                compositor::with_states(&surface, |surface_data| {
                    if let Some(user_data) =
                        surface_data.data_map.get::<FractionalScaleStateUserData>()
                    {
                        user_data.borrow_mut().set_preferred_scale(scale);
                    }
                });
                return Ok(());
            },
            SurfaceEventPayload::Paused(paused) => {
                let surface_id = surface_event.surface_id;
                let was_paused = self.session_mut().set_surface_paused(surface_id, paused);
                if paused {
                    self.session_mut().drop_surface_video_encoder(surface_id);
                    self.notify_dmabuf_video_session_dropped(surface_id);
                    if let Some(in_flight) = &mut self.encode_in_flight
                        && in_flight.surface_id == surface_id
                    {
                        in_flight.mark_discard_video_encoder();
                    }
                } else if was_paused {
                    if self.resume_surface_if_unpaused(surface_id) {
                        self.flush_deferred_surfaces();
                    }
                    self.maybe_schedule_or_run_idle_refresh(Instant::now());
                }
                return Ok(());
            },
            SurfaceEventPayload::OutputsChanged(outputs) => outputs,
        };

        let (_, _, surface) = self
            .object_client_surface_from_id(&surface_event.surface_id)
            .map_err(|err| match err {
                UnknownSurfaceErr::ObjectId(surface_id) => {
                    anyhow!("Ignoring OutputsChanged event for unknown object {surface_id:?}")
                },
                UnknownSurfaceErr::Client(object_id) => {
                    anyhow!("Ignoring OutputsChanged event for unknown client {object_id:?}")
                },
                UnknownSurfaceErr::Surface(client) => {
                    anyhow!("Ignoring OutputsChanged event for unknown surface {client:?}")
                },
            })
            .warn(loc!())?;

        compositor::with_states(&surface, |surface_data| {
            let locked_state = surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .expect("surfaces in object_map have LockedSurfaceState");
            let surface_state = &mut locked_state.0.lock().unwrap().state;

            let new_ids: HashSet<u32> = HashSet::from_iter(outputs.iter().map(|output| output.id));
            let old_ids = HashSet::from_iter(surface_state.output_ids.iter().cloned());

            compositor_utils::update_surface_outputs(&surface, &new_ids, &old_ids, |id| {
                self.outputs.get(id).map(|(output, _)| output)
            });

            surface_state.output_ids = new_ids.iter().cloned().collect();
            apply_fallback_fractional_scale(
                surface_data,
                surface_state.id,
                &surface_state.output_ids,
                &self.outputs,
                self.active_session(),
            );
        });

        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_query_server_info(&mut self, request_id: u64) -> Result<()> {
        let payload_json = serde_json::to_string(&self.collect_info())
            .context(loc!(), "Failed to serialize wprsd info snapshot.")?;
        self.serializer
            .writer()
            .send(SendType::Object(Request::ServerInfo {
                request_id,
                payload_json,
            }));
        Ok(())
    }
    #[instrument(skip(self, filter), fields(request_id, ?target), level = "debug")]
    fn handle_set_log_level(
        &mut self,
        request_id: u64,
        target: LogTarget,
        filter: String,
    ) -> Result<()> {
        let reply = match self.reload_log_filter(target, &filter) {
            Ok(levels) => {
                info!(?target, ?levels, "Client updated wprsd log filter.");
                Request::SetLogLevelResult {
                    request_id,
                    ok: true,
                    stderr: levels.stderr,
                    file: levels.file,
                    error: String::new(),
                }
            },
            Err(err) => {
                warn!(
                    request_id,
                    ?target,
                    "Rejected client SetLogLevel request: {err}",
                );
                Request::SetLogLevelResult {
                    request_id,
                    ok: false,
                    stderr: String::new(),
                    file: None,
                    error: err.to_string(),
                }
            },
        };
        self.serializer.writer().send(SendType::Object(reply));
        Ok(())
    }
    #[instrument(skip_all, level = "debug")]
    fn handle_toplevel_icon_sizes(&mut self, sizes: Vec<u32>) -> Result<()> {
        self.toplevel_icon_manager_state.set_host_icon_sizes(sizes);
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_activation_token_done(
        &mut self,
        request_id: u64,
        token: Option<String>,
    ) -> Result<()> {
        self.activation_manager_state
            .complete_pending_token(request_id, token);
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_local_shm_slot_released(&mut self, pool_id: u32, slot_id: u32) -> Result<()> {
        if let Some(pool) = self.session_mut().local_shm.as_mut() {
            pool.on_slot_released(pool_id, slot_id);
        }
        Ok(())
    }

    #[instrument(skip(self, result), fields(request_id = result.request_id), level = "debug")]
    fn handle_open_url_result(&mut self, result: OpenUrlResult) -> Result<()> {
        let Some(pending) = self
            .session_mut()
            .pending_open_urls
            .remove(&result.request_id)
        else {
            debug!(
                request_id = result.request_id,
                "Ignoring OpenUrlResult for unknown or timed-out request.",
            );
            return Ok(());
        };
        let outcome = match result.error {
            None => {
                if let Some(port) = pending.loopback_port {
                    self.loopback_forwarder.confirm_pending_port(port);
                }
                Ok(())
            },
            Some(msg) => {
                if let Some(port) = pending.loopback_port {
                    self.loopback_forwarder.revoke_pending_port_if_unused(port);
                }
                let sanitized = url_open::sanitize_open_url_error(&msg);
                if sanitized.is_empty() {
                    Err(anyhow!("wprsc rejected or failed to open URL."))
                } else {
                    Err(anyhow!("{sanitized}"))
                }
            },
        };
        pending.reply_tx.send(outcome);
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_loopback_open(&mut self, conn_id: u64, port: u16, prefer_ipv6: bool) -> Result<()> {
        let writer = self.serializer.writer();
        let mut send = |req: Request| writer.send(SendType::Object(req));
        self.loopback_forwarder
            .handle_open(conn_id, port, prefer_ipv6, Instant::now(), &mut send);
        Ok(())
    }

    #[instrument(skip(self, data), fields(conn_id, len = data.len()), level = "debug")]
    fn handle_loopback_data(&mut self, conn_id: u64, data: Vec<u8>) -> Result<()> {
        let writer = self.serializer.writer();
        let mut send = |req: Request| writer.send(SendType::Object(req));
        self.loopback_forwarder
            .handle_data(conn_id, data, Instant::now(), &mut send);
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_loopback_close(&mut self, conn_id: u64, write_eof: bool) -> Result<()> {
        let writer = self.serializer.writer();
        let mut send = |req: Request| writer.send(SendType::Object(req));
        self.loopback_forwarder
            .handle_close(conn_id, write_eof, Instant::now(), &mut send);
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_pointer_constraint(&mut self, event: PointerConstraintEvent) -> Result<()> {
        self.handle_pointer_constraint_event(event);
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_text_input(&mut self, event: TextInputEvent) -> Result<()> {
        self.handle_text_input_event(event);
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_idle_notify(&mut self, event: IdleNotifyEvent) -> Result<()> {
        self.handle_idle_notify_event(event);
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_session_locked(&mut self, locked: bool) -> Result<()> {
        let was_locked = mem::replace(&mut self.session_mut().session_locked, locked);
        if locked == was_locked {
            return Ok(());
        }
        info!(locked, "Client session lock state changed.");
        if locked {
            self.cancel_active_pointer_gesture();
            self.cancel_all_touches();
            self.on_tablet_session_locked();
            for surface_id in self.session_mut().drop_all_video_encoders() {
                self.notify_dmabuf_video_session_dropped(surface_id);
            }
            if let Some(in_flight) = &mut self.encode_in_flight {
                in_flight.mark_discard_video_encoder();
            }
            self.pipe_pump.cancel_all(false);
            self.outbound_file_drops.cancel_all();
            self.file_drop_store.abort_all_in_progress();
            self.clear_host_selections();
            self.cancel_dnd_for_lock();
            self.activation_manager_state
                .complete_all_pending_with_fallback();
            self.deactivate_all_pointer_constraints();
            self.deactivate_all_keyboard_shortcuts_inhibitors();
            self.clear_text_input_focus();
        } else {
            let mut surface_ids: Vec<WlSurfaceId> = self.object_map.keys().copied().collect();
            surface_ids.sort_unstable_by_key(|id| id.0);
            for surface_id in surface_ids {
                self.resume_surface_if_unpaused(surface_id);
            }
            self.flush_deferred_surfaces();
            self.resync_pointer_constraints();
            self.maybe_schedule_or_run_idle_refresh(Instant::now());
            for msg in self.data_device_state.selection.resync_local_offers() {
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Selection(msg)));
            }
        }
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_set_compression_mode(&mut self, mode: CompressionMode) -> Result<()> {
        info!("client set compression mode: {mode:?}");
        self.apply_compression_mode(mode);
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_set_adaptive_hybrid(&mut self, enabled: bool) -> Result<()> {
        info!(enabled, "client set adaptive hybrid");
        self.apply_adaptive_hybrid_enabled(enabled);
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_set_tile_cache_config(&mut self, config: TileCacheConfig) -> Result<()> {
        let clamped = config.clamped();
        info!("Client set tile cache config: {clamped:?} (requested {config:?}).");
        if clamped != self.current_tile_cache_config() {
            self.reconfigure_tile_cache(clamped);
        }
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    pub fn handle_event(&mut self, conn_id: u64, event: RecvType<Event>) {
        match event {
            RecvType::Connected(_) => {
                if !self.serializer.activate_connection(conn_id) {
                    debug!("ignoring Connected from already-disconnected session {conn_id}");
                    return;
                }
            },
            RecvType::Disconnected => {
                if self.session.as_ref().is_some_and(|s| s.conn_id == conn_id) {
                    self.end_session();
                } else {
                    debug!("ignoring Disconnected for non-active session {conn_id}");
                }
                return;
            },
            _ => {
                if !self.serializer.is_active_connection(conn_id) {
                    debug!("ignoring stale event from session {conn_id}");
                    return;
                }
                let session = self.session_mut();
                assert_eq!(
                    session.conn_id, conn_id,
                    "active serializer connection ID diverged from ClientSession"
                );
                session.heartbeat.on_activity(BootTime::now());
            },
        }

        match event {
            RecvType::Connected(attach_info) => self.handle_connect(conn_id, attach_info),
            RecvType::Disconnected => unreachable!("handled above"),
            RecvType::Object(Event::Toplevel(toplevel)) => self.handle_toplevel(toplevel),
            RecvType::Object(Event::Popup(popup)) => self.handle_popup(popup),
            RecvType::Object(Event::KeyboardEvent(event)) => self.handle_keyboard_event(event),
            RecvType::Object(Event::PointerFrame(events)) => self.handle_pointer_frame(events),
            RecvType::Object(Event::PointerRelativeMotion(event)) => {
                self.handle_pointer_relative_motion(event)
            },
            RecvType::Object(Event::PointerGesture(event)) => self.handle_pointer_gesture(event),
            RecvType::Object(Event::PointerConstraint(event)) => {
                self.handle_pointer_constraint(event)
            },
            RecvType::Object(Event::Touch(event)) => self.handle_touch_event(event),
            RecvType::Object(Event::Tablet(event)) => self.handle_tablet_event(event),
            RecvType::Object(Event::TextInput(event)) => self.handle_text_input(event),
            RecvType::Object(Event::IdleNotify(event)) => self.handle_idle_notify(event),
            RecvType::Object(Event::KeyboardShortcutsInhibit(event)) => {
                self.handle_keyboard_shortcuts_inhibit_event(event);
                Ok(())
            },
            RecvType::Object(Event::Output(output_event)) => self.handle_output(output_event),
            RecvType::Object(Event::Selection(selection_event)) => {
                self.handle_selection_event(selection_event)
            },
            RecvType::Object(Event::Data(data_event)) => self.handle_data_event(data_event),
            RecvType::Object(Event::Surface(surface_event)) => {
                self.handle_surface_event(surface_event)
            },
            RecvType::Object(Event::ToplevelIconSizes(sizes)) => {
                self.handle_toplevel_icon_sizes(sizes)
            },
            RecvType::Object(Event::ActivationTokenDone { request_id, token }) => {
                self.handle_activation_token_done(request_id, token)
            },
            RecvType::Object(Event::LocalShmSlotReleased { pool_id, slot_id }) => {
                self.handle_local_shm_slot_released(pool_id, slot_id)
            },
            RecvType::Object(Event::LocalDmabufHostCaps(caps)) => {
                self.handle_local_dmabuf_host_caps(caps)
            },
            RecvType::Object(Event::LocalDmabufBufferReleased {
                local_buf_id,
                commit_seq,
            }) => self.handle_local_dmabuf_buffer_released(local_buf_id, commit_seq),
            RecvType::Object(Event::FrameAck { seq }) => self.handle_frame_ack(seq),
            RecvType::Object(Event::Heartbeat { seq }) => self.handle_heartbeat(seq),
            RecvType::Object(Event::SessionLocked(locked)) => self.handle_session_locked(locked),
            RecvType::Object(Event::SetCompressionMode(mode)) => {
                self.handle_set_compression_mode(mode)
            },
            RecvType::Object(Event::SetAdaptiveHybrid(enabled)) => {
                self.handle_set_adaptive_hybrid(enabled)
            },
            RecvType::Object(Event::SetTileCacheConfig(config)) => {
                self.handle_set_tile_cache_config(config)
            },
            RecvType::Object(Event::SetFileDndEnabled(enabled)) => {
                self.session_mut().file_dnd_enabled = enabled;
                Ok(())
            },
            RecvType::Object(Event::OpenUrlResult(result)) => self.handle_open_url_result(result),
            RecvType::Object(Event::LoopbackOpen {
                conn_id,
                port,
                prefer_ipv6,
            }) => self.handle_loopback_open(conn_id, port, prefer_ipv6),
            RecvType::Object(Event::LoopbackData { conn_id, data }) => {
                self.handle_loopback_data(conn_id, data)
            },
            RecvType::Object(Event::LoopbackClose { conn_id, write_eof }) => {
                self.handle_loopback_close(conn_id, write_eof)
            },
            RecvType::Object(Event::QueryServerInfo { request_id }) => {
                self.handle_query_server_info(request_id)
            },
            RecvType::Object(Event::SetLogLevel {
                request_id,
                target,
                filter,
            }) => self.handle_set_log_level(request_id, target, filter),
            RecvType::RawBuffer(_) | RecvType::VideoFrame(_) => unreachable!(),
        }
        .log_and_ignore(loc!());
        // TODO: maybe send errors back to the client.
    }
}
