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
use std::time::Duration;
use std::time::Instant;

use nix::libc;
use smithay::backend::allocator::Format;
use smithay::backend::allocator::Fourcc;
use smithay::backend::input::ButtonState;
use smithay::backend::input::InputTime;
use smithay::backend::input::KeyState as SmithayKeyState;
use smithay::input::keyboard::FilterResult;
use smithay::input::keyboard::KeyboardHandle;
use smithay::input::keyboard::keysyms;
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
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1::TrancheFlags;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_popup;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_keyboard::WlKeyboard;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::Rectangle;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::wayland::compositor;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::compositor::TraversalAction;
use smithay::wayland::dmabuf::DmabufFeedback;
use smithay::wayland::dmabuf::DmabufFeedbackBuilder;
use smithay::wayland::dmabuf::SurfaceDmabufFeedbackState;
use smithay::wayland::fractional_scale::FractionalScaleStateUserData;
use smithay::wayland::shell::xdg::PopupCachedState;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::ToplevelStateSet;
use smithay::wayland::shell::xdg::ToplevelSurface;
use smithay::wayland::shell::xdg::XdgPopupSurfaceData;

use crate::compositor_utils;
use crate::proto_conv::ClientIdExt;
use crate::proto_conv::ClientSurfaceExt;
use crate::proto_conv::FromSmithay;
use crate::proto_conv::IntoSmithay;
use crate::proto_conv::TryFromSmithay;
use crate::proto_conv::WlSurfaceIdExt;
use crate::serial_map::SerialKind;
use crate::server::AckOutcome;
use crate::server::ActivePointerGesture;
use crate::server::ClientSession;
use crate::server::DeferredPriority;
use crate::server::DrainedDirtySync;
use crate::server::FrameAckTelemetry;
use crate::server::LockedSurfaceState;
use crate::server::PendingDamage;
use crate::server::SessionSurfaceState;
use crate::server::SurfacePriorityClass;
use crate::server::TrackedSurfaceState;
use crate::server::WprsServerState;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::DmabufBackend;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::DmabufReadRect;
use crate::server::dmabuf::LocalDmabufServerState;
use crate::server::dmabuf::LocalPassthroughDmabufGlobal;
use crate::server::dmabuf::PlannedDmabufFeedbackTranche;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::WprsSyncobjState;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::open_drm_render_node_for_syncobj;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::plan_dmabuf_read_rect;
use crate::server::dmabuf::plan_local_dmabuf_feedback_tranches;
use crate::server::dmabuf::sanitize_local_dmabuf_host_caps;
use crate::server::dmabuf::sanitize_local_dmabuf_tranches;
use crate::server::fallback_fractional_scale;
use crate::server::link_estimator::degraded_epoch_tick;
use crate::server::presentation;
#[cfg(feature = "dmabuf")]
use crate::server::release_freed_heap_memory;
use crate::server::seat_focus::KeyTransition;
use crate::server::smithay_handlers::EncodeBufferOutcome;
use crate::server::smithay_handlers::ScanDamage;
use crate::server::smithay_handlers::committed_subsurface_location;
use crate::server::smithay_handlers::get_surface_z_order;
use crate::server::smithay_handlers::sync_subsurface_role;
use crate::server::touch::ServerTouchState;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::tracker::PendingVideoRefresh;
use speshka::filtering;
use wprs_protocol::args;
use wprs_protocol::args::DmabufMode;
use wprs_protocol::constants;
use wprs_protocol::file_dnd;
use wprs_protocol::pipe_pump;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Capabilities;
use wprs_protocol::serialization::ClientAttachInfo;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::HostProtocolCaps;
use wprs_protocol::serialization::LogTarget;
use wprs_protocol::serialization::OpenUrlResult;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::TileCacheConfig;
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::decide_tile_cache_resume;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::geometry::Rectangle as WprsRectangle;
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::CursorImage;
use wprs_protocol::serialization::wayland::CursorImageStatus;
use wprs_protocol::serialization::wayland::CursorShape;
use wprs_protocol::serialization::wayland::DataDestinationEvent;
use wprs_protocol::serialization::wayland::DataDestinationRequest;
use wprs_protocol::serialization::wayland::DataEvent;
use wprs_protocol::serialization::wayland::DataRequest;
use wprs_protocol::serialization::wayland::DataSourceEvent;
use wprs_protocol::serialization::wayland::DataToTransfer;
use wprs_protocol::serialization::wayland::IdleNotifyEvent;
use wprs_protocol::serialization::wayland::KeyInner;
use wprs_protocol::serialization::wayland::KeyState;
use wprs_protocol::serialization::wayland::KeyboardEvent;
use wprs_protocol::serialization::wayland::LocalDmabufHostCaps;
use wprs_protocol::serialization::wayland::LocalDmabufSurfaceFeedback;
use wprs_protocol::serialization::wayland::OutputEvent;
use wprs_protocol::serialization::wayland::OutputInfo;
use wprs_protocol::serialization::wayland::OutputPresentationFeedback;
use wprs_protocol::serialization::wayland::PointerConstraintEvent;
use wprs_protocol::serialization::wayland::PointerEvent;
use wprs_protocol::serialization::wayland::PointerEventKind;
use wprs_protocol::serialization::wayland::PointerGestureEvent;
use wprs_protocol::serialization::wayland::PointerGestureEventKind;
use wprs_protocol::serialization::wayland::PointerGestureKind;
use wprs_protocol::serialization::wayland::PointerRelativeMotionEvent;
use wprs_protocol::serialization::wayland::RawModifiers;
use wprs_protocol::serialization::wayland::RepeatInfo;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::SelectionId;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::SelectionMessage;
use wprs_protocol::serialization::wayland::SurfaceEvent;
use wprs_protocol::serialization::wayland::SurfaceEventPayload;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::TextInputEvent;
use wprs_protocol::serialization::wayland::Transform;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::wayland::fractional_scale_to_f64;
use wprs_protocol::serialization::xdg_shell::FullscreenState;
use wprs_protocol::serialization::xdg_shell::PopupConfigure;
use wprs_protocol::serialization::xdg_shell::PopupConfigureKind;
use wprs_protocol::serialization::xdg_shell::PopupEvent;
use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;
use wprs_protocol::systemd;
use wprs_protocol::time::BootTime;
use wprs_protocol::url_open;

/// Returns whether `keyboard`'s currently focused client holds at least one
/// `wl_keyboard` object and every one of them is bound at version 10 or newer.
fn focused_client_all_keyboards_v10(
    dh: &DisplayHandle,
    keyboard: &KeyboardHandle<WprsServerState>,
) -> bool {
    let Some(client) = keyboard
        .current_focus()
        .and_then(|surface| surface.client())
    else {
        return false;
    };
    let backend = dh.backend_handle();
    let mut object_ids = Vec::new();
    if backend
        .with_all_objects_for(client.id(), |id| object_ids.push(id))
        .is_err()
    {
        return false;
    }
    let mut saw_keyboard = false;
    for id in object_ids {
        let Ok(info) = backend.object_info(id) else {
            continue;
        };
        if info.interface.name == WlKeyboard::interface().name {
            saw_keyboard = true;
            if info.version < 10 {
                return false;
            }
        }
    }
    saw_keyboard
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

/// Default estimated wire bytes per dirty pixel used by Smith's Rule before a
/// surface has completed its first encoded frame.
const DEFAULT_BYTES_PER_DIRTY_PX: f64 = 0.25;

/// Nominal pixel area of a single `128x128` degraded quadrant used to size
/// progressive WAN idle-sharpening batches.
const QUAD_AREA_PX: f64 = 128.0 * 128.0;

struct DeferredPriorityContext {
    kb_root: Option<WlSurfaceId>,
    ptr_root: Option<WlSurfaceId>,
    kb_is_newer: bool,
    cursor_surface_id: Option<WlSurfaceId>,
}

fn is_cursor_surface(
    surface: &WlSurface,
    surface_id: WlSurfaceId,
    cursor_surface_id: Option<WlSurfaceId>,
) -> bool {
    if cursor_surface_id == Some(surface_id) {
        return true;
    }
    compositor::with_states(surface, |surface_data| {
        surface_data.role == Some("cursor")
            || surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .is_some_and(|locked| {
                    matches!(locked.0.lock().unwrap().state.role, Some(Role::Cursor(_)))
                })
    })
}

fn deferred_surface_priority(
    dh: &DisplayHandle,
    object_map: &HashMap<WlSurfaceId, ObjectId>,
    surfaces: &HashMap<WlSurfaceId, SessionSurfaceState>,
    surface_id: WlSurfaceId,
    ctx: &DeferredPriorityContext,
) -> DeferredPriority {
    let Ok((_, _, surface)) = object_client_surface_from_map(dh, object_map, &surface_id) else {
        return DeferredPriority {
            class: SurfacePriorityClass::Background,
            input_recency_rank: 1,
            estimated_wire_bytes: u64::MAX,
        };
    };
    if !surface.is_alive() {
        return DeferredPriority {
            class: SurfacePriorityClass::Background,
            input_recency_rank: 1,
            estimated_wire_bytes: u64::MAX,
        };
    }
    if is_cursor_surface(&surface, surface_id, ctx.cursor_surface_id) {
        return DeferredPriority {
            class: SurfacePriorityClass::Cursor,
            input_recency_rank: 0,
            estimated_wire_bytes: 1,
        };
    }
    let root = window_root_surface_id(dh, object_map, &surface);
    let matches_kb = ctx.kb_root == Some(root);
    let matches_ptr = ctx.ptr_root == Some(root);
    let (class, input_recency_rank) = match (matches_kb, matches_ptr) {
        (true, true) => (SurfacePriorityClass::Interactive, 0),
        (true, false) => (
            SurfacePriorityClass::Interactive,
            u8::from(!ctx.kb_is_newer),
        ),
        (false, true) => (SurfacePriorityClass::Interactive, u8::from(ctx.kb_is_newer)),
        (false, false) => (SurfacePriorityClass::Background, 1),
    };
    let damage_area_px = compositor::with_states(&surface, |surface_data| {
        surface_data
            .data_map
            .get::<LockedSurfaceState>()
            .map_or(u64::MAX, |locked| {
                locked.0.lock().unwrap().pending_damage_area_px()
            })
    });
    let bpp = surfaces
        .get(&surface_id)
        .and_then(|s| s.bytes_per_dirty_px)
        .unwrap_or(DEFAULT_BYTES_PER_DIRTY_PX);
    let estimated_wire_bytes = if damage_area_px == u64::MAX {
        u64::MAX
    } else {
        ((damage_area_px as f64) * bpp).round().max(1.0) as u64
    };
    DeferredPriority {
        class,
        input_recency_rank,
        estimated_wire_bytes,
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

fn build_dmabuf_feedback_from_tranches(
    main_device: libc::dev_t,
    planned: &[PlannedDmabufFeedbackTranche],
    fallback: Vec<Format>,
) -> std::io::Result<DmabufFeedback> {
    let mut builder = DmabufFeedbackBuilder::new(main_device, fallback);
    for tranche in planned {
        let target_device = if tranche.target_device != 0 {
            tranche.target_device as libc::dev_t
        } else {
            main_device
        };
        let flags = if tranche.scanout {
            TrancheFlags::Scanout
        } else {
            TrancheFlags::Sampling
        };
        builder = builder.add_preference_tranche(
            target_device,
            flags,
            tranche.formats.iter().copied(),
            3..=6,
        );
    }
    builder.build()
}

impl WprsServerState {
    pub(crate) fn object_client_surface_from_id(
        &self,
        surface_id: &WlSurfaceId,
    ) -> Result<(ObjectId, Client, WlSurface), UnknownSurfaceErr> {
        object_client_surface_from_map(&self.dh, &self.object_map, surface_id)
    }

    fn local_now_ms(&self) -> u32 {
        self.start_time.elapsed().as_millis() as u32
    }

    fn rebase_input_time(&mut self, host_ms: u32) -> InputTime {
        let now_ms = self.local_now_ms();
        InputTime::from_millis(self.session_mut().input_timestamps.rebase(host_ms, now_ms))
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_pointer_frame(&mut self, events: Vec<PointerEvent>) -> Result<()> {
        if self.session_ref().session_locked {
            return Ok(());
        }
        let pointer = self.seat.get_pointer().location(loc!())?;

        for (idx, &event) in events.iter().enumerate() {
            if !event.has_finite_floats() {
                warn!("Ignoring pointer event with non-finite coordinates.");
                continue;
            }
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

            let (client, surface) = match res {
                Ok((_, client, surface)) => (client, surface),
                Err(_) => {
                    // We do not want to propogate this error since we already warned about it.
                    continue;
                },
            };
            let client_id = ClientId::from_client(&client);

            match event.kind {
                PointerEventKind::Enter { serial } => {
                    if self.data_device_state.has_untargeted_internal_dnd() {
                        self.finish_internal_dnd();
                    }
                    let time = InputTime::from_millis(self.local_now_ms());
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
                        session.last_pointer_input_at = Some(Instant::now());
                        session.last_pointer_enter_serial = Some(serial);
                        session
                            .serial_map
                            .insert(client_id, SerialKind::PointerEnter, serial)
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
                    let time = InputTime::from_millis(self.local_now_ms());
                    debug!("pointer left");
                    self.cancel_active_pointer_gesture();
                    self.deactivate_pointer_constraint_for_surface(event.surface_id);

                    let has_same_frame_enter = events[idx + 1..].iter().any(|next| {
                        matches!(next.kind, PointerEventKind::Enter { .. })
                            && self.object_client_surface_from_id(&next.surface_id).is_ok()
                    });
                    // During a proxied drag/drop or a same-frame `Leave` + `Enter`
                    // surface transition (e.g. moving between a toplevel and a
                    // subsurface while dragging), keep held mouse buttons intact.
                    let preserve_buttons =
                        self.data_device_state.is_proxy_dnd_grab_active() || has_same_frame_enter;
                    let leave_plan = {
                        let session = self.session_mut();
                        let plan = session
                            .seat_focus
                            .on_pointer_leave(event.surface_id, preserve_buttons);
                        if plan.left_surface.is_some()
                            || session.seat_focus.pointer_focus().is_none()
                        {
                            session.last_pointer_pos = None;
                            if !preserve_buttons {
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

                    let serial = self.session_mut().serial_map.insert(
                        client_id,
                        SerialKind::PointerLeave,
                        serial,
                    );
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
                PointerEventKind::Motion { time } => {
                    let time = self.rebase_input_time(time);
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
                                session.record_pointer_drag_hint(event.surface_id, cur, dx, dy);
                            }
                        }
                        session.last_pointer_pos = Some((event.surface_id, cur));
                        session.last_pointer_input_at = Some(Instant::now());
                    }
                    let serial = if pointer.current_focus().as_ref() != Some(&surface) {
                        SERIAL_COUNTER.next_serial()
                    } else {
                        0.into()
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
                PointerEventKind::Press {
                    time,
                    serial,
                    button,
                } => {
                    let time = self.rebase_input_time(time);
                    debug!("button {:x} pressed at {:?}", button, event.position);
                    let serial = {
                        let session = self.session_mut();
                        session.last_pointer_pos =
                            Some((event.surface_id, (event.position.x, event.position.y)));
                        session.last_pointer_input_at = Some(Instant::now());
                        session
                            .serial_map
                            .insert(client_id, SerialKind::PointerButtonPress, serial)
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
                PointerEventKind::Release {
                    time,
                    serial,
                    button,
                } => {
                    let time = self.rebase_input_time(time);
                    debug!("button {:x} released at {:?}", button, event.position);
                    let serial = self.session_mut().serial_map.insert(
                        client_id,
                        SerialKind::PointerButtonRelease,
                        serial,
                    );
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
                    if self.session_ref().seat_focus.pressed_buttons().is_empty()
                        && self.data_device_state.has_untargeted_internal_dnd()
                    {
                        self.finish_internal_dnd();
                    }
                },
                PointerEventKind::Axis {
                    time,
                    horizontal,
                    vertical,
                    source,
                } => {
                    let time = self.rebase_input_time(time);
                    debug!(
                        "axis event: horizontal {horizontal:?}, vertical {vertical:?}, source {source:?}"
                    );
                    let axis_delta = |a: wprs_protocol::serialization::wayland::AxisScroll| -> f64 {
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
                        let session = self.session_mut();
                        session.last_pointer_input_at = Some(Instant::now());
                        session.record_pointer_axis_hint(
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
                let Ok((_, client, surface)) = res else {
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
                let server_serial = self.session_mut().serial_map.insert(
                    ClientId::from_client(&client),
                    SerialKind::PointerGesture,
                    serial,
                );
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
                    Some(host_serial) => {
                        match self.object_client_surface_from_id(&active.surface_id) {
                            Ok((_, client, _)) => self.session_mut().serial_map.insert(
                                ClientId::from_client(&client),
                                SerialKind::PointerGesture,
                                host_serial,
                            ),
                            Err(_) => SERIAL_COUNTER.next_serial(),
                        }
                    },
                    None => SERIAL_COUNTER.next_serial(),
                };
                self.send_pointer_gesture_end(active, server_serial, time, cancelled);
            },
        }

        Ok(())
    }

    fn is_nav_keysym(raw: u32) -> bool {
        matches!(
            raw,
            keysyms::KEY_Up
                | keysyms::KEY_Down
                | keysyms::KEY_Left
                | keysyms::KEY_Right
                | keysyms::KEY_Page_Up
                | keysyms::KEY_Page_Down
                | keysyms::KEY_Home
                | keysyms::KEY_End
                | keysyms::KEY_space
        )
    }

    fn send_key_input(
        &mut self,
        keycode: u32,
        key_state: SmithayKeyState,
        serial: Serial,
        time: InputTime,
        record_nav_scroll: bool,
    ) -> Result<()> {
        let keyboard = self.seat.get_keyboard().location(loc!())?;
        let focused_surface_id = keyboard
            .current_focus()
            .as_ref()
            .map(WlSurfaceId::from_surface);
        // our keycode is getting offset by 8 for reasons
        // see https://github.com/Smithay/smithay/pull/1536
        let x11_keycode = keycode
            .checked_add(8)
            .context(loc!(), "keycode overflow")?
            .into();
        keyboard.input::<(), _>(
            self,
            x11_keycode,
            key_state,
            serial,
            time,
            |server, modifiers_state, keysym| {
                if args::get_log_priv_data() {
                    debug!("modifiers_state {modifiers_state:?}, keysym {keysym:?}");
                }
                if record_nav_scroll
                    && let Some(surface_id) = focused_surface_id
                    && (Self::is_nav_keysym(keysym.modified_sym().raw())
                        || keysym
                            .raw_syms()
                            .iter()
                            .any(|s| Self::is_nav_keysym(s.raw())))
                {
                    server
                        .session_mut()
                        .record_scroll_input(surface_id, Instant::now());
                }
                FilterResult::Forward
            },
        );
        Ok(())
    }

    fn send_key_repeat(&mut self, keycode: u32, serial: Serial, time: InputTime) -> Result<()> {
        let keyboard = self.seat.get_keyboard().location(loc!())?;
        let focused_surface_id = keyboard
            .current_focus()
            .as_ref()
            .map(WlSurfaceId::from_surface);
        let x11_keycode = keycode
            .checked_add(8)
            .context(loc!(), "keycode overflow")?
            .into();
        keyboard.input_repeat::<(), _>(
            self,
            x11_keycode,
            serial,
            time,
            |server, modifiers_state, keysym| {
                if args::get_log_priv_data() {
                    debug!("modifiers_state {modifiers_state:?}, keysym {keysym:?}");
                }
                if let Some(surface_id) = focused_surface_id
                    && (Self::is_nav_keysym(keysym.modified_sym().raw())
                        || keysym
                            .raw_syms()
                            .iter()
                            .any(|s| Self::is_nav_keysym(s.raw())))
                {
                    server
                        .session_mut()
                        .record_scroll_input(surface_id, Instant::now());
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
    fn set_key_state(
        &mut self,
        keycode: u32,
        state: KeyState,
        serial: Serial,
        time: InputTime,
    ) -> Result<()> {
        if args::get_log_priv_data() {
            debug!("sending key input: code {keycode:?}, state {state:?}");
        }
        // Validate keyboard existence and keycode overflow before mutating
        // `seat_focus` so rejected inputs never leave stale entries.
        let keyboard = self.seat.get_keyboard().location(loc!())?;
        match self
            .session_mut()
            .seat_focus
            .on_key(keycode, state)
            .map_err(|err| anyhow!("{err}"))
            .location(loc!())?
        {
            KeyTransition::Noop => {},
            KeyTransition::Press => {
                self.send_key_input(keycode, SmithayKeyState::Pressed, serial, time, true)?;
            },
            KeyTransition::Release => {
                self.send_key_input(keycode, SmithayKeyState::Released, serial, time, false)?;
            },
            KeyTransition::SynthesizeRepeatReleaseThenPress => {
                // TODO(smithay): Drop the `Released` + `Pressed` fallback once
                // Smithay supports per-binding fallback for `wl_keyboard` < 10
                // inside `WlSurface::key_repeat` (which currently skips
                // bindings with version < 10).
                if keyboard.is_compositor_side_repeat_on()
                    && focused_client_all_keyboards_v10(&self.dh, &keyboard)
                {
                    self.send_key_repeat(keycode, serial, time)?;
                } else {
                    self.send_key_input(keycode, SmithayKeyState::Released, serial, time, false)?;
                    self.send_key_input(keycode, SmithayKeyState::Pressed, serial, time, true)?;
                }
            },
        }

        Ok(())
    }

    fn release_pressed_keys(&mut self, pressed_keys: Vec<u32>) -> Result<()> {
        let time = InputTime::from_millis(self.local_now_ms());
        for keycode in pressed_keys {
            self.send_key_input(
                keycode,
                SmithayKeyState::Released,
                SERIAL_COUNTER.next_serial(),
                time,
                false,
            )
            .location(loc!())?;
        }
        Ok(())
    }

    pub(crate) fn on_seat_surface_destroyed(
        &mut self,
        surface: &WlSurface,
        surface_id: Option<WlSurfaceId>,
    ) {
        let transferred_keyboard = self.transfer_keyboard_focus_to_parent_if_focused(surface);
        let proxy_dnd_active = self.data_device_state.is_proxy_dnd_grab_active();
        let plan = surface_id
            .and_then(|sid| {
                self.session.as_mut().map(|session| {
                    session
                        .seat_focus
                        .on_surface_destroyed(sid, proxy_dnd_active)
                })
            })
            .unwrap_or_default();
        if let Some(pointer) = self.seat.get_pointer()
            && (plan.left_pointer || pointer.current_focus().as_ref() == Some(surface))
        {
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
                    serial: SERIAL_COUNTER.next_serial(),
                    time,
                },
            );
            pointer.frame(self);
        }
        if !transferred_keyboard {
            let keyboard_focused = self
                .seat
                .get_keyboard()
                .is_some_and(|keyboard| keyboard.current_focus().as_ref() == Some(surface));
            if plan.left_keyboard || keyboard_focused {
                if let Some(keyboard) = self.seat.get_keyboard()
                    && keyboard.current_focus().as_ref() == Some(surface)
                {
                    keyboard.set_focus(self, None, SERIAL_COUNTER.next_serial());
                }
                if plan.left_keyboard {
                    self.release_pressed_keys(plan.release_keys)
                        .log_and_ignore(loc!());
                }
            }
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
        if self.session_ref().session_locked
            && !matches!(
                event,
                KeyboardEvent::Keymap(_) | KeyboardEvent::RepeatInfo(_)
            )
        {
            return Ok(());
        }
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
                let enter_time = InputTime::from_millis(self.local_now_ms());
                for keycode in enter_plan.press_keys {
                    self.send_key_input(
                        keycode,
                        SmithayKeyState::Pressed,
                        SERIAL_COUNTER.next_serial(),
                        enter_time,
                        true,
                    )
                    .location(loc!())?;
                }

                let serial = {
                    let client_id = ClientId::from_client(&client);
                    let session = self.session_mut();
                    session.last_keyboard_input_at = Some(Instant::now());
                    session
                        .serial_map
                        .insert(client_id, SerialKind::KeyboardEnter, serial)
                };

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
                let prev_client_id = keyboard
                    .current_focus()
                    .and_then(|surface| surface.client())
                    .map(|client| ClientId::from_client(&client));
                let serial = match prev_client_id {
                    Some(cid) => {
                        self.session_mut()
                            .serial_map
                            .insert(cid, SerialKind::KeyboardLeave, serial)
                    },
                    None => SERIAL_COUNTER.next_serial(),
                };
                keyboard.set_focus(self, None, serial);
                self.data_device_state.set_selection_focus(&self.dh, None);
                self.release_pressed_keys(leave_plan.release_keys)
                    .location(loc!())?;
            },
            KeyboardEvent::Key(KeyInner {
                serial,
                time,
                raw_code,
                state: istate,
            }) => {
                let focused_client_id = keyboard
                    .current_focus()
                    .and_then(|surface| surface.client())
                    .map(|client| ClientId::from_client(&client));
                let serial = {
                    let session = self.session_mut();
                    session.last_keyboard_input_at = Some(Instant::now());
                    match focused_client_id {
                        Some(cid) => {
                            session
                                .serial_map
                                .insert(cid, SerialKind::KeyboardKey, serial)
                        },
                        None => SERIAL_COUNTER.next_serial(),
                    }
                };
                let time = self.rebase_input_time(time);

                self.set_key_state(raw_code, istate, serial, time)
                    .location(loc!())?;
            },
            KeyboardEvent::RepeatInfo(info) => match info {
                RepeatInfo::Repeat { rate, delay } => {
                    // TODO(smithay): Combine into one atomic update once
                    // Smithay exposes it. Disabling `compositor_side_repeat`
                    // first emits an extra idempotent `(0, 0)` when leaving
                    // `CompositorSide`, avoiding a transient `(0, delay)` to
                    // v10 clients before the new rate takes effect.
                    keyboard.set_compositor_side_repeat(false);
                    keyboard.change_repeat_info(
                        i32::try_from(u32::from(rate)).location(loc!())?,
                        i32::try_from(delay).location(loc!())?,
                    );
                },
                RepeatInfo::Disable => {
                    keyboard.set_compositor_side_repeat(false);
                    keyboard.change_repeat_info(0, 0);
                },
                RepeatInfo::CompositorSide => {
                    // Send `rate = 0` to v4..v9 clients too so they do not
                    // double-repeat alongside synthesized `Released`+`Pressed`.
                    keyboard.change_repeat_info(0, 0);
                    keyboard.set_compositor_side_repeat(true);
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
            let capabilities = configure.capabilities.into_smithay();
            surface.with_pending_state(|ref mut state| {
                state.size = size;
                state.bounds = bounds;
                state.states = states;
                state.capabilities = capabilities;
                state.fullscreen_output = fullscreen_output;
                state.decoration_mode = Some(configure.decoration_mode.into_smithay());
            });
            self.emit_toplevel_restored_if_pending(surface_id, configure.session_restored);
            let server_serial = surface.send_configure();
            if let (Some(session), Some(client)) =
                (self.session.as_mut(), surface.wl_surface().client())
            {
                session.serial_map.insert_mapped(
                    server_serial,
                    ClientId::from_client(&client),
                    SerialKind::Configure,
                    configure.serial,
                );
            }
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
    fn handle_popup_configure(&mut self, configure: &PopupConfigure) -> Result<()> {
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
                compositor::with_states(surface.wl_surface(), |states| {
                    if let Some(locked) = states.data_map.get::<LockedSurfaceState>() {
                        locked.0.lock().unwrap().deferred_reactive_popup_configure = None;
                    }
                });
                surface.with_pending_state(|state| {
                    state.geometry = geometry;
                });
                let server_serial = surface.send_repositioned(token);
                if let (Some(session), Some(client)) =
                    (self.session.as_mut(), surface.wl_surface().client())
                {
                    session.serial_map.insert_mapped(
                        server_serial,
                        ClientId::from_client(&client),
                        SerialKind::Configure,
                        configure.serial,
                    );
                }
            },
            PopupConfigureKind::Initial | PopupConfigureKind::Reactive => {
                enum ReactiveDecision {
                    SendNow,
                    StashUntilAck,
                    Ignore,
                }
                let decision = compositor::with_states(surface.wl_surface(), |states| {
                    let attrs = states
                        .data_map
                        .get::<XdgPopupSurfaceData>()
                        .expect("popup surface missing XdgPopupSurfaceData")
                        .lock()
                        .unwrap();
                    if !attrs.initial_configure_sent {
                        return ReactiveDecision::SendNow;
                    }
                    if surface.xdg_popup().version() < xdg_popup::EVT_REPOSITIONED_SINCE {
                        return ReactiveDecision::Ignore;
                    }
                    let mut cached = states.cached_state.get::<PopupCachedState>();
                    if let Some(last_acked) = cached.current().last_acked.as_ref() {
                        if last_acked.state.positioner.reactive {
                            return ReactiveDecision::SendNow;
                        }
                        return ReactiveDecision::Ignore;
                    }
                    if configure.kind == PopupConfigureKind::Reactive
                        && attrs.current_server_state().positioner.reactive
                    {
                        if let Some(locked) = states.data_map.get::<LockedSurfaceState>() {
                            locked.0.lock().unwrap().deferred_reactive_popup_configure = Some((
                                wprs_protocol::serialization::geometry::Rectangle::from_smithay(
                                    geometry,
                                ),
                                configure.serial,
                            ));
                        }
                        return ReactiveDecision::StashUntilAck;
                    }
                    ReactiveDecision::Ignore
                });
                match decision {
                    ReactiveDecision::SendNow => {},
                    ReactiveDecision::StashUntilAck => {
                        debug!(
                            surface_id = ?configure.surface_id,
                            "Stashing host reactive popup configure until initial configure is acked+committed.",
                        );
                        return Ok(());
                    },
                    ReactiveDecision::Ignore => {
                        debug!(
                            surface_id = ?configure.surface_id,
                            kind = ?configure.kind,
                            "Ignoring host xdg_popup.configure for already-configured non-reactive or v<3 popup.",
                        );
                        return Ok(());
                    },
                }
                compositor::with_states(surface.wl_surface(), |states| {
                    if let Some(locked) = states.data_map.get::<LockedSurfaceState>() {
                        locked.0.lock().unwrap().deferred_reactive_popup_configure = None;
                    }
                });
                surface.with_pending_state(|state| {
                    state.geometry = geometry;
                });
                if let Ok(server_serial) = surface.send_configure().log(loc!())
                    && let (Some(session), Some(client)) =
                        (self.session.as_mut(), surface.wl_surface().client())
                {
                    session.serial_map.insert_mapped(
                        server_serial,
                        ClientId::from_client(&client),
                        SerialKind::Configure,
                        configure.serial,
                    );
                }
            },
        }

        Ok(())
    }

    /// Flushes a host `PopupConfigureKind::Reactive` geometry stashed before
    /// the client acked+committed the popup's initial configure.
    pub(crate) fn flush_deferred_reactive_popup_configure(&mut self, popup: &PopupSurface) {
        let pending = compositor::with_states(popup.wl_surface(), |states| {
            let mut tracked = states
                .data_map
                .get::<LockedSurfaceState>()?
                .0
                .lock()
                .unwrap();
            let (deferred_geom, host_serial) = tracked.deferred_reactive_popup_configure?;
            let mut cached = states.cached_state.get::<PopupCachedState>();
            let last_acked = cached.current().last_acked.as_ref()?;
            tracked.deferred_reactive_popup_configure = None;
            if !last_acked.state.positioner.reactive {
                return None;
            }
            let deferred_smithay = deferred_geom.into_smithay();
            (last_acked.state.geometry != deferred_smithay)
                .then_some((deferred_smithay, host_serial))
        });
        if let Some((geometry, host_serial)) = pending {
            popup.with_pending_state(|state| {
                state.geometry = geometry;
            });
            if let Ok(server_serial) = popup.send_configure().log(loc!())
                && let (Some(session), Some(client)) =
                    (self.session.as_mut(), popup.wl_surface().client())
            {
                session.serial_map.insert_mapped(
                    server_serial,
                    ClientId::from_client(&client),
                    SerialKind::Configure,
                    host_serial,
                );
            }
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_popup(&mut self, popup: PopupEvent) -> Result<()> {
        match &popup {
            PopupEvent::Configure(configure) => {
                self.handle_popup_configure(configure).location(loc!())?;
            },
            PopupEvent::Done(surface_id) => {
                if let Some(surface) = self.find_popup_surface(*surface_id) {
                    compositor::with_states(surface.wl_surface(), |data| {
                        if let Some(locked) = data.data_map.get::<LockedSurfaceState>() {
                            let mut tracked = locked.0.lock().unwrap();
                            tracked.grabbed_popup = false;
                            if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
                                popup_state.grab_serial = None;
                            }
                        }
                    });
                    surface.send_popup_done();
                }
            },
        }
        Ok(())
    }

    pub(crate) fn for_each_mapped_surface(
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
        if let Some((output, global_id)) = removed {
            output.cleanup();
            self.retire_output_global(output, global_id);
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
        const MAX_CLIENT_OUTPUTS: usize = 32;
        match output_event {
            OutputEvent::New(output) => {
                if !output.has_valid_wire_strings() {
                    warn!(
                        output_id = output.id,
                        "Ignoring OutputEvent::New with invalid wire strings."
                    );
                    return Ok(());
                }
                let output_id = output.id;
                self.pending_stale_outputs.remove(&output_id);
                let (local_output, can_restore_fullscreen) = match self.outputs.get_mut(&output_id)
                {
                    Some((existing_output, _))
                        if Self::output_matches_identity(existing_output, &output) =>
                    {
                        compositor_utils::update_output(existing_output, output);
                        (existing_output.clone(), true)
                    },
                    Some(_) => {
                        // Add the replacement global before retiring the old one so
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
                            old_output.cleanup();
                            self.retire_output_global(old_output, old_global_id);
                        }
                        (new_output, false)
                    },
                    None => {
                        if self.outputs.len() >= MAX_CLIENT_OUTPUTS {
                            warn!(
                                output_id,
                                max = MAX_CLIENT_OUTPUTS,
                                "Ignoring OutputEvent::New: client output limit reached."
                            );
                            return Ok(());
                        }
                        let (new_output, global_id) = self.create_tracked_output(output);
                        self.outputs
                            .insert(output_id, (new_output.clone(), global_id));
                        (new_output, true)
                    },
                };
                // Host compositors with `zxdg_output_v1` can emit `wl_surface.enter`
                // (`OutputsChanged`) before `zxdg_output_v1.done` unblocked `OutputEvent::New`.
                self.enter_surfaces_on_output(output_id, &local_output);
                self.refresh_fallback_fractional_scales_for_output(output_id);
                if can_restore_fullscreen {
                    self.restore_preserved_fullscreen_for_output(output_id);
                }
            },
            OutputEvent::Update(output) => {
                if !output.has_valid_wire_strings() {
                    warn!(
                        output_id = output.id,
                        "Ignoring OutputEvent::Update with invalid wire strings."
                    );
                    return Ok(());
                }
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
                self.refresh_target_framerate();
                self.dispatch_initial_sync();
                return Ok(());
            },
        };

        self.refresh_target_framerate();
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn handle_output_presentation_feedback(
        &mut self,
        feedback: OutputPresentationFeedback,
    ) -> Result<()> {
        if !feedback.has_valid_timestamp() {
            warn!(
                output_id = feedback.output_id,
                tv_nsec = feedback.tv_nsec,
                "Ignoring OutputPresentationFeedback with invalid tv_nsec."
            );
            return Ok(());
        }
        let now_ns = presentation::monotonic_now_ns();
        let half_rtt_ns = self
            .active_session()
            .and_then(|s| s.link_estimator.min_rtt())
            .map_or(0, |rtt| {
                u64::try_from(rtt.as_nanos() / 2).unwrap_or(u64::MAX)
            });
        let estimated_host_vblank_ns = now_ns
            .saturating_sub(u64::from(feedback.age_ns))
            .saturating_sub(half_rtt_ns);
        let fallback_refresh_mhz = self
            .outputs
            .get(&feedback.output_id)
            .and_then(|(output, _)| output.current_mode())
            .map(|mode| mode.refresh);
        self.presentation_pacer.observe_host_presentation(
            feedback,
            estimated_host_vblank_ns,
            fallback_refresh_mhz,
        );
        Ok(())
    }

    fn update_all_surface_dmabuf_feedback(
        &self,
        feedback: &DmabufFeedback,
        respect_overrides: bool,
    ) {
        let surface_ids: Vec<_> = self.object_map.keys().copied().collect();
        for surface_id in surface_ids {
            if respect_overrides
                && self.active_session().is_some_and(|session| {
                    session
                        .dmabuf_surface_feedback_overrides
                        .contains_key(&surface_id)
                })
            {
                continue;
            }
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
            self.update_all_surface_dmabuf_feedback(&hardware_feedback, false);
        }
        if let Some(local_global) = self.local_passthrough_dmabuf_global.take() {
            self.retire_dmabuf_global(local_global.global);
        }
        if let Some(local_syncobj) = self.local_passthrough_syncobj_state.take() {
            self.retire_global(local_syncobj.into_global());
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
                session.dmabuf_surface_feedback_overrides.clear();
            }
            self.teardown_local_dmabuf_session_globals();
            let _ = self.dh.flush_clients();
            return Ok(());
        }

        #[cfg(feature = "dmabuf")]
        let has_hardware_backend = self.dmabuf_backend.is_some();
        #[cfg(not(feature = "dmabuf"))]
        let has_hardware_backend = false;

        let effective_explicit_sync = if has_hardware_backend {
            #[cfg(feature = "dmabuf")]
            let has_hw_syncobj = if let Some(backend) = self.dmabuf_backend.as_ref() {
                let hw_set: HashSet<_> = self.dmabuf_supported_formats.iter().copied().collect();
                #[allow(clippy::unnecessary_cast)]
                let fallback_dev = sanitized.main_device.unwrap_or(backend.main_device as u64);
                let (planned, fallback) = plan_local_dmabuf_feedback_tranches(
                    &sanitized.tranches,
                    &sanitized.formats,
                    fallback_dev,
                    &hw_set,
                );
                match build_dmabuf_feedback_from_tranches(backend.main_device, &planned, fallback) {
                    Ok(local_feedback) => {
                        self.dmabuf_state
                            .set_default_feedback(&backend.dmabuf_global, &local_feedback);
                        self.update_all_surface_dmabuf_feedback(&local_feedback, true);
                    },
                    Err(err) => {
                        warn!(
                            ?err,
                            "Failed building local-passthrough dmabuf feedback; keeping hardware default feedback."
                        );
                    },
                }
                backend.drm_syncobj_state.is_some()
            } else {
                false
            };
            #[cfg(not(feature = "dmabuf"))]
            let has_hw_syncobj = false;
            sanitized.supports_explicit_sync && has_hw_syncobj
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
                let dev_u64 = sanitized.main_device.expect("checked is_some");
                let dev = dev_u64 as libc::dev_t;
                let (planned, fallback) = plan_local_dmabuf_feedback_tranches(
                    &sanitized.tranches,
                    &sanitized.formats,
                    dev_u64,
                    &HashSet::new(),
                );
                let global = self
                    .local_passthrough_dmabuf_global
                    .as_ref()
                    .expect("checked is_some")
                    .global;
                match build_dmabuf_feedback_from_tranches(dev, &planned, fallback) {
                    Ok(feedback) => {
                        self.dmabuf_state.set_default_feedback(&global, &feedback);
                        self.update_all_surface_dmabuf_feedback(&feedback, true);
                        if let Some(existing) = self.local_passthrough_dmabuf_global.as_mut() {
                            existing.main_device = Some(dev_u64);
                            existing.fallback_formats = sanitized.formats.clone();
                        }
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
                    self.retire_dmabuf_global(old.global);
                }
                let created = if let Some(dev_u64) = sanitized.main_device {
                    let (planned, fallback) = plan_local_dmabuf_feedback_tranches(
                        &sanitized.tranches,
                        &sanitized.formats,
                        dev_u64,
                        &HashSet::new(),
                    );
                    match build_dmabuf_feedback_from_tranches(
                        dev_u64 as libc::dev_t,
                        &planned,
                        fallback,
                    ) {
                        Ok(feedback) => {
                            let global = self
                                .dmabuf_state
                                .create_global_with_default_feedback::<Self>(&self.dh, &feedback);
                            Some(LocalPassthroughDmabufGlobal {
                                global,
                                has_feedback: true,
                                main_device: Some(dev_u64),
                                fallback_formats: sanitized.formats.clone(),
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
                                main_device: None,
                                fallback_formats: sanitized.formats.clone(),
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
                        main_device: None,
                        fallback_formats: sanitized.formats.clone(),
                        advertised_fourccs: new_fourccs,
                    })
                };
                self.local_passthrough_dmabuf_global = created;
            }

            if sanitized.supports_explicit_sync {
                if self.local_passthrough_syncobj_state.is_none() {
                    #[cfg(feature = "dmabuf")]
                    if let Some(drm_device_fd) =
                        open_drm_render_node_for_syncobj(self.dmabuf_render_node.as_deref())
                    {
                        self.local_passthrough_syncobj_state = Some(
                            WprsSyncobjState::new_hardware::<Self>(&self.dh, drm_device_fd),
                        );
                    } else {
                        info!(
                            "Disabling wp_linux_drm_syncobj_manager_v1 in passthrough-only mode: no accessible syncobj-capable DRM render node to validate syncobj FDs or signal release points on teardown."
                        );
                    }
                    #[cfg(not(feature = "dmabuf"))]
                    info!(
                        "Disabling wp_linux_drm_syncobj_manager_v1 in passthrough-only mode: built without `dmabuf` DRM syncobj support."
                    );
                }
            } else if let Some(old_syncobj) = self.local_passthrough_syncobj_state.take() {
                self.retire_global(old_syncobj.into_global());
            }
            sanitized.supports_explicit_sync && self.local_passthrough_syncobj_state.is_some()
        };

        if let Some(session) = self.session.as_mut() {
            if let Some(existing) = session.local_dmabuf.as_mut() {
                existing.update_host_caps(sanitized.format_set, effective_explicit_sync);
            } else {
                session.local_dmabuf = Some(LocalDmabufServerState::new(
                    fd_channel,
                    sanitized.format_set,
                    effective_explicit_sync,
                ));
            }
        }
        let _ = self.dh.flush_clients();
        info!(
            formats = sanitized.formats.len(),
            tranches = sanitized.tranches.len(),
            explicit_sync = effective_explicit_sync,
            hardware_backend = has_hardware_backend,
            "Activated same-kernel zero-copy dmabuf passthrough for local session."
        );
        Ok(())
    }

    fn handle_local_dmabuf_surface_feedback(
        &mut self,
        surface_fb: LocalDmabufSurfaceFeedback,
    ) -> Result<()> {
        if self.dmabuf_mode == DmabufMode::Off {
            return Ok(());
        }
        if self
            .active_session()
            .and_then(|session| session.local_dmabuf.as_ref())
            .is_none()
        {
            return Ok(());
        }
        let Ok((_, _, surface)) = self.object_client_surface_from_id(&surface_fb.surface_id) else {
            return Ok(());
        };
        if !surface.is_alive() {
            return Ok(());
        }
        let main_dev_override = surface_fb.main_device.filter(|&dev| dev != 0);
        let (sanitized_tranches, sanitized_formats, _) =
            sanitize_local_dmabuf_tranches(&surface_fb.tranches, main_dev_override);
        if sanitized_tranches.is_empty() {
            return Ok(());
        }

        #[cfg(feature = "dmabuf")]
        let hw_feedback = self.dmabuf_backend.as_ref().and_then(|backend| {
            let hw_set: HashSet<_> = self.dmabuf_supported_formats.iter().copied().collect();
            #[allow(clippy::unnecessary_cast)]
            let fallback_dev = main_dev_override.unwrap_or(backend.main_device as u64);
            let (planned, fallback) = plan_local_dmabuf_feedback_tranches(
                &sanitized_tranches,
                &sanitized_formats,
                fallback_dev,
                &hw_set,
            );
            let planned_formats: HashSet<Format> = planned
                .iter()
                .flat_map(|tranche| tranche.formats.iter().copied())
                .collect();
            build_dmabuf_feedback_from_tranches(backend.main_device, &planned, fallback)
                .ok()
                .map(|feedback| (feedback, planned_formats))
        });
        #[cfg(not(feature = "dmabuf"))]
        let hw_feedback = {
            let _ = sanitized_formats;
            None
        };

        let built_feedback = hw_feedback.or_else(|| {
            let local_global = self.local_passthrough_dmabuf_global.as_ref()?;
            if !local_global.has_feedback {
                return None;
            }
            let main_dev = local_global.main_device.or(main_dev_override)?;
            let filtered_tranches: Vec<_> = sanitized_tranches
                .into_iter()
                .filter_map(|mut tranche| {
                    tranche
                        .formats
                        .retain(|fmt| local_global.advertised_fourccs.contains(&fmt.code));
                    (!tranche.formats.is_empty()).then_some(tranche)
                })
                .collect();
            let (planned, _) = plan_local_dmabuf_feedback_tranches(
                &filtered_tranches,
                &local_global.fallback_formats,
                main_dev,
                &HashSet::new(),
            );
            let planned_formats: HashSet<Format> = planned
                .iter()
                .flat_map(|tranche| tranche.formats.iter().copied())
                .collect();
            build_dmabuf_feedback_from_tranches(
                main_dev as libc::dev_t,
                &planned,
                local_global.fallback_formats.clone(),
            )
            .ok()
            .map(|feedback| (feedback, planned_formats))
        });

        let Some((feedback, planned_formats)) = built_feedback else {
            return Ok(());
        };
        if let Some(session) = self.session.as_mut() {
            session
                .dmabuf_surface_feedback_overrides
                .insert(surface_fb.surface_id, feedback.clone());
            #[cfg(feature = "vulkan")]
            session
                .nv12_feedback_surfaces
                .remove(&surface_fb.surface_id);
            if let Some(local_dmabuf) = session.local_dmabuf.as_mut() {
                local_dmabuf.set_surface_formats(surface_fb.surface_id, planned_formats);
            }
        }
        compositor::with_states(&surface, |states| {
            if let Some(surface_feedback) = SurfaceDmabufFeedbackState::from_states(states) {
                surface_feedback.set_feedback(&feedback);
            }
        });
        let _ = self.dh.flush_clients();
        Ok(())
    }

    fn handle_local_dmabuf_buffer_released(
        &mut self,
        local_buf_id: u64,
        commit_seq: u64,
        release_sync_abandoned: bool,
    ) -> Result<()> {
        let released = self
            .session
            .as_mut()
            .and_then(|session| session.local_dmabuf.as_mut())
            .is_some_and(|local_dmabuf| {
                local_dmabuf.on_buffer_released(local_buf_id, commit_seq, release_sync_abandoned)
            });
        if released {
            let _ = self.dh.flush_clients();
        } else {
            debug!(
                local_buf_id,
                commit_seq,
                release_sync_abandoned,
                "Ignoring LocalDmabufBufferReleased for unknown or inactive commit."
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
        #[cfg(feature = "dmabuf")]
        if self
            .dmabuf_backend
            .as_ref()
            .is_some_and(DmabufBackend::clear_recycled_readback_buffer)
        {
            release_freed_heap_memory();
        }
        self.loopback_forwarder.clear_all();
        if self.session.is_none() {
            self.teardown_local_dmabuf_session_globals();
            return;
        }
        self.pipe_pump.cancel_all(false);
        self.outbound_file_drops.cancel_all();
        self.file_drop_store.clear_all();
        self.clear_host_selections();
        self.data_device_state.selection.reset_peer_generations();
        self.release_all_pending_barriers();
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
        session.link_estimator.set_force_fast_link(false);
        if notify_detached {
            self.notify_systemd_status(systemd::STATUS_DETACHED);
        }
        self.sync_link_limits();
        // Drop `session.local_dmabuf` immediately so every held `WlBuffer`
        // receives `wl_buffer.release()` and every `wprsd`-held syncobj
        // `release_point` signals right away before restoring hardware
        // feedback / disabling session-scoped dmabuf & syncobj globals.
        let had_local_dmabuf = session.local_dmabuf.take().is_some();
        #[cfg(feature = "vulkan")]
        let had_nv12_feedback = !session.nv12_feedback_surfaces.is_empty();
        #[cfg(not(feature = "vulkan"))]
        let had_nv12_feedback = false;
        #[cfg(feature = "vulkan")]
        if let Some(backend) = self.dmabuf_backend.as_ref() {
            for (&id, surface_state) in &session.surfaces {
                if surface_state.video_tracker.is_active()
                    || surface_state
                        .video_tracker
                        .pending_video_refresh()
                        .is_some()
                {
                    backend.notify_video_session_dropped(id);
                }
            }
        }
        self.teardown_local_dmabuf_session_globals();
        if had_local_dmabuf || had_nv12_feedback {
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
        if let Some(keyboard) = self.seat.get_keyboard() {
            keyboard.set_compositor_side_repeat(false);
        }
        self.seat.remove_touch();
        let in_flight_sid = self.encode_in_flight.as_ref().map(|e| e.surface_id);
        let mut compressor_ref = self.compressor.take();
        self.for_each_mapped_surface(|_, surface_data, tracked| {
            let surface_id = WlSurfaceId::from_surface_data(surface_data);
            tracked.pending_buffer_delta = None;
            tracked.pending_damage = PendingDamage::None;
            tracked.deferred_reactive_popup_configure = None;
            if matches!(tracked.state.buffer, Some(BufferAssignment::New(_)))
                && tracked.committed_wl_buffer_released
                && tracked.shm_resync_snapshot.is_none()
            {
                let mut snap = if in_flight_sid != Some(surface_id) {
                    session
                        .surfaces
                        .get_mut(&surface_id)
                        .and_then(|s| s.synced_buffer.take())
                        .map(|mut synced| {
                            if synced.shadow.was_opaque_override()
                                && let Some(comp) = compressor_ref.as_mut()
                            {
                                let byte_len = (synced.metadata.height as usize)
                                    .saturating_mul(synced.metadata.stride as usize);
                                synced.shadow.normalize_alpha_to_opaque(comp, byte_len);
                            }
                            (synced.metadata, synced.shadow)
                        })
                } else {
                    None
                };
                if snap.is_none()
                    && let Some(local_shm) = session.local_shm.as_ref()
                    && let Some((meta, pixels)) = local_shm.snapshot_surface(surface_id)
                {
                    snap = Some((meta, speshka::filtering::ShadowBuffer::from_pixels(pixels)));
                }
                if snap.is_none()
                    && let Some(wl_buf) = tracked
                        .committed_wl_buffer
                        .as_ref()
                        .filter(|b| b.is_alive())
                {
                    let _ = compositor_utils::with_buffer_contents(wl_buf, |data, spec| {
                        if let Ok(meta) = BufferMetadata::try_from_smithay(&spec) {
                            let mut pixels = vec![0u8; data.len()];
                            data.copy_to_nonoverlapping(&mut pixels);
                            snap =
                                Some((meta, speshka::filtering::ShadowBuffer::from_pixels(pixels)));
                        }
                    });
                }
                tracked.shm_resync_snapshot = snap;
            }
        });
        self.compressor = compressor_ref;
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
        for (output, _) in self.outputs.values() {
            output.cleanup();
        }
        // On a genuine detach (not immediate displacement handover), answer any
        // committed xdg-shell surface that never received its initial configure
        // before disconnect so newly launched apps do not stall while detached.
        if notify_detached {
            let mut sent_fallback_configure = false;
            let toplevels: Vec<ToplevelSurface> =
                self.toplevel_surfaces.values().cloned().collect();
            for toplevel in &toplevels {
                let (committed_awaiting, is_mapped) =
                    compositor::with_states(toplevel.wl_surface(), |data| {
                        data.data_map
                            .get::<LockedSurfaceState>()
                            .map_or((false, false), |locked| {
                                let tracked = locked.0.lock().unwrap();
                                let active =
                                    tracked.has_committed && !tracked.last_commit_unmapped_xdg;
                                let mapped = active
                                    && (tracked.state.buffer.is_some()
                                        || tracked
                                            .state
                                            .z_ordered_children
                                            .iter()
                                            .any(|c| c.id != tracked.state.id));
                                (active, mapped)
                            })
                    });
                if !toplevel.is_initial_configure_sent() {
                    if committed_awaiting {
                        self.send_detached_toplevel_configure(toplevel);
                        sent_fallback_configure = true;
                    }
                } else if is_mapped {
                    // Mark mapped toplevels `Suspended` (and clear `Activated`)
                    // while detached so remote toolkits pause frame clocks and
                    // animations until a client attaches and sends its live configure.
                    toplevel.with_pending_state(|state| {
                        state.states.set(xdg_toplevel::State::Suspended);
                        state.states.unset(xdg_toplevel::State::Activated);
                    });
                    toplevel.send_configure();
                    sent_fallback_configure = true;
                }
            }
            let popups: Vec<PopupSurface> = self.popup_surfaces.values().cloned().collect();
            for popup in &popups {
                let (was_grabbed, committed_awaiting) =
                    compositor::with_states(popup.wl_surface(), |data| {
                        data.data_map
                            .get::<LockedSurfaceState>()
                            .map_or((false, false), |locked| {
                                let mut tracked = locked.0.lock().unwrap();
                                let grabbed = mem::take(&mut tracked.grabbed_popup);
                                if grabbed
                                    && let Some(Role::XdgPopup(popup_state)) =
                                        &mut tracked.state.role
                                {
                                    popup_state.grab_serial = None;
                                }
                                (
                                    grabbed,
                                    tracked.has_committed && !tracked.last_commit_unmapped_xdg,
                                )
                            })
                    });
                if was_grabbed {
                    popup.send_popup_done();
                    sent_fallback_configure = true;
                    continue;
                }
                if !popup.is_initial_configure_sent() && committed_awaiting {
                    popup.send_configure().log_and_ignore(loc!());
                    sent_fallback_configure = true;
                }
            }
            if sent_fallback_configure {
                self.dh.flush_clients().log_and_ignore(loc!());
            }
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
        let subsurface_location = committed_subsurface_location(surface_id, parent.as_ref());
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
                    subsurface_state.location = subsurface_location;
                }
                tracked.state.z_ordered_children = surface_order;

                let mut local_dmabuf_commit_to_send = None;
                if matches!(tracked.state.buffer, Some(BufferAssignment::New(_)))
                    && tracked.committed_wl_buffer.is_none()
                {
                    if tracked.dmabuf.readback_in_flight.is_some() {
                        #[cfg(feature = "dmabuf")]
                        return Ok(DeferredFlushOutcome::ReadbackInFlight);
                    }
                    if let Some(pending) = tracked.dmabuf.pending_dmabuf.take() {
                        match self.try_send_local_dmabuf_commit(
                            surface_id,
                            &pending.dmabuf,
                            pending.metadata,
                            pending.release,
                            pending.acquire_point,
                            tracked,
                        ) {
                            Ok(commit) => {
                                local_dmabuf_commit_to_send = Some(commit);
                            },
                            Err((release, acquire_point)) => {
                                #[cfg(feature = "dmabuf")]
                                if let Some(backend) = self.dmabuf_backend.as_ref() {
                                    #[cfg(feature = "vulkan")]
                                    let vulkan_active = backend.vulkan_active();
                                    #[cfg(not(feature = "vulkan"))]
                                    let _ = backend;
                                    #[cfg(feature = "vulkan")]
                                    let video_request = if vulkan_active {
                                        self.plan_dmabuf_hw_video_request(
                                            surface_id,
                                            &tracked.state,
                                            pending.metadata,
                                            tracked,
                                            pending.nv12_color,
                                        )
                                    } else {
                                        None
                                    };
                                    #[cfg(feature = "vulkan")]
                                    if video_request.is_some() {
                                        self.sync_surface_nv12_dmabuf_feedback(surface_id, true);
                                    }
                                    let has_matching_backing =
                                        tracked.dmabuf.has_matching_backing(pending.metadata);
                                    let has_gles_backing =
                                        tracked.dmabuf.has_matching_cpu_backing(pending.metadata);
                                    #[cfg(feature = "vulkan")]
                                    let force_full = if video_request.is_some() {
                                        false
                                    } else {
                                        !has_matching_backing
                                    };
                                    #[cfg(not(feature = "vulkan"))]
                                    let force_full = !has_matching_backing;
                                    let readback_damage =
                                        tracked.dmabuf.readback_damage.take_rects();
                                    let read_rect = plan_dmabuf_read_rect(
                                        pending.metadata.width,
                                        pending.metadata.height,
                                        readback_damage.as_deref(),
                                        has_gles_backing,
                                    );
                                    let job_id = self.dispatch_dmabuf_readback(
                                        surface_id,
                                        tracked.dmabuf.generation,
                                        pending.dmabuf,
                                        acquire_point,
                                        pending.metadata,
                                        read_rect,
                                        force_full,
                                        readback_damage,
                                        Some(release),
                                        #[cfg(feature = "vulkan")]
                                        pending.nv12_color,
                                        #[cfg(feature = "vulkan")]
                                        tracked.state.color_description,
                                        #[cfg(feature = "vulkan")]
                                        video_request,
                                        #[cfg(feature = "vulkan")]
                                        false,
                                    )?;
                                    tracked.dmabuf.readback_in_flight = Some(job_id);
                                    tracked.dmabuf.had_gpu_readback = true;
                                    return Ok(DeferredFlushOutcome::ReadbackInFlight);
                                } else {
                                    drop(acquire_point);
                                    release.release_now();
                                }
                                #[cfg(not(feature = "dmabuf"))]
                                {
                                    drop(acquire_point);
                                    release.release_now();
                                }
                            },
                        }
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
                            let mut encoded_from_snapshot = false;
                            let mut encoded_from_wl_buffer = false;
                            #[cfg(feature = "dmabuf")]
                            let encoded = if tracked.committed_wl_buffer.is_none()
                                && let Some(backing) = tracked.dmabuf.cpu_backing.as_mut()
                            {
                                if let Some(compressor) = self.compressor.as_mut() {
                                    backing.ensure_raw(compressor);
                                }
                                Some(self.encode_and_send_cpu_buffer(
                                    backing.as_buffer_pointer(),
                                    backing.metadata(),
                                    &mut tracked.state,
                                    scan_damage,
                                ))
                            } else if let Some(outcome) = {
                                #[cfg(feature = "vulkan")]
                                {
                                    if tracked.committed_wl_buffer.is_none()
                                        && let Some(vk_meta) = tracked.dmabuf.vulkan_shadow_meta
                                    {
                                        if !tracked.dmabuf.vulkan_shadow_desynced
                                            && let Some(out) = self
                                                .encode_and_send_existing_synced_shadow(
                                                    surface_id,
                                                    vk_meta,
                                                    &mut tracked.state,
                                                )
                                        {
                                            Some(out)
                                        } else if self.dmabuf_backend.is_some() {
                                            let job_id = self.dispatch_vulkan_shadow_readback(
                                                surface_id,
                                                tracked.dmabuf.generation,
                                                vk_meta,
                                            )?;
                                            tracked.dmabuf.readback_in_flight = Some(job_id);
                                            tracked.pending_damage.mark_full();
                                            tracked.pending_buffer_delta = pending_buffer_delta;
                                            tracked.dirty = true;
                                            return Ok(DeferredFlushOutcome::ReadbackInFlight);
                                        } else {
                                            None
                                        }
                                    } else if tracked.committed_wl_buffer.is_none()
                                        && let Some((weak_dmabuf, direct_meta, nv12_color)) =
                                            tracked.dmabuf.last_direct_video_dmabuf.clone()
                                    {
                                        if self.dmabuf_backend.is_some()
                                            && let Some(dmabuf) = weak_dmabuf.upgrade()
                                        {
                                            let read_rect = DmabufReadRect::full(
                                                direct_meta.width,
                                                direct_meta.height,
                                            );
                                            let job_id = self.dispatch_dmabuf_readback(
                                                surface_id,
                                                tracked.dmabuf.generation,
                                                dmabuf,
                                                None,
                                                direct_meta,
                                                read_rect,
                                                true,
                                                None,
                                                None,
                                                nv12_color,
                                                tracked.state.color_description,
                                                None,
                                                false,
                                            )?;
                                            tracked.dmabuf.readback_in_flight = Some(job_id);
                                            tracked.dmabuf.had_gpu_readback = true;
                                            tracked.pending_damage.mark_full();
                                            tracked.pending_buffer_delta = pending_buffer_delta;
                                            tracked.dirty = true;
                                            return Ok(DeferredFlushOutcome::ReadbackInFlight);
                                        }
                                        None
                                    } else {
                                        None
                                    }
                                }
                                #[cfg(not(feature = "vulkan"))]
                                {
                                    None
                                }
                            } {
                                Some(outcome)
                            } else if let Some((meta, shadow)) =
                                tracked.shm_resync_snapshot.as_mut()
                            {
                                encoded_from_snapshot = true;
                                if let Some(compressor) = self.compressor.as_mut() {
                                    shadow.ensure_raw(compressor);
                                }
                                Some(self.encode_and_send_cpu_buffer(
                                    speshka::buffer_pointer::BufferPointer::from_slice(
                                        shadow.pixels(),
                                    ),
                                    *meta,
                                    &mut tracked.state,
                                    scan_damage,
                                ))
                            } else {
                                tracked
                                    .committed_wl_buffer
                                    .clone()
                                    .filter(Resource::is_alive)
                                    .map(|wl_buffer| {
                                        encoded_from_wl_buffer = true;
                                        self.encode_and_send_buffer(
                                            &wl_buffer,
                                            &mut tracked.state,
                                            scan_damage,
                                        )
                                    })
                            };
                            #[cfg(not(feature = "dmabuf"))]
                            let encoded = if let Some((meta, shadow)) =
                                tracked.shm_resync_snapshot.as_mut()
                            {
                                encoded_from_snapshot = true;
                                if let Some(compressor) = self.compressor.as_mut() {
                                    shadow.ensure_raw(compressor);
                                }
                                Some(self.encode_and_send_cpu_buffer(
                                    speshka::buffer_pointer::BufferPointer::from_slice(
                                        shadow.pixels(),
                                    ),
                                    *meta,
                                    &mut tracked.state,
                                    scan_damage,
                                ))
                            } else {
                                tracked
                                    .committed_wl_buffer
                                    .clone()
                                    .filter(Resource::is_alive)
                                    .map(|wl_buffer| {
                                        encoded_from_wl_buffer = true;
                                        self.encode_and_send_buffer(
                                            &wl_buffer,
                                            &mut tracked.state,
                                            scan_damage,
                                        )
                                    })
                            };
                            if let Some(outcome) = encoded {
                                match outcome {
                                    EncodeBufferOutcome::Sent { metadata, damage } => {
                                        if encoded_from_wl_buffer {
                                            tracked.release_committed_wl_buffer();
                                        }
                                        if encoded_from_snapshot {
                                            tracked.shm_resync_snapshot = None;
                                        }
                                        surface_state_to_send.buffer =
                                            Some(BufferAssignment::New(metadata));
                                        surface_state_to_send.damage = damage;
                                        has_buffer_to_send = true;
                                    },
                                    EncodeBufferOutcome::SentLocalShm { local_ref, damage } => {
                                        if encoded_from_wl_buffer {
                                            tracked.release_committed_wl_buffer();
                                        }
                                        if encoded_from_snapshot {
                                            tracked.shm_resync_snapshot = None;
                                        }
                                        surface_state_to_send.buffer =
                                            Some(BufferAssignment::LocalShm(local_ref));
                                        surface_state_to_send.damage = damage;
                                        has_buffer_to_send = true;
                                    },
                                    EncodeBufferOutcome::Unchanged => {
                                        if encoded_from_wl_buffer {
                                            tracked.release_committed_wl_buffer();
                                        }
                                        if encoded_from_snapshot {
                                            tracked.shm_resync_snapshot = None;
                                        }
                                    },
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
                        payload: SurfaceRequestPayload::Commit(Box::new(surface_state_to_send)),
                    })));
                self.mark_surface_committed_and_flush_activations(surface_id);
                self.session_mut().clear_toplevel_icon_dirty(surface_id);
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
                        payload: SurfaceRequestPayload::Commit(Box::new(surface_state_to_send)),
                    })));
                self.mark_surface_committed_and_flush_activations(ancestor_id);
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

    fn run_idle_sharp_refresh(&mut self, surface_id: WlSurfaceId, now: Instant, delay: Duration) {
        if !self.is_connected()
            || !self.can_start_encode_for(SurfacePriorityClass::Background)
            || self.has_dmabuf_readback_in_flight(surface_id)
        {
            return;
        }
        let tier0_mode = self.session_ref().compression_mode;
        let CompressionMode::Hybrid { .. } = tier0_mode else {
            return;
        };
        if self.is_surface_id_or_ancestor_paused(surface_id) {
            return;
        }
        let (synced_meta, now_tick, optimize_coding, is_wan, budget, avg_bpp, pointer_pos) = {
            let session = self.session_ref();
            if session.session_locked
                || session.client_video_only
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
            let Some(synced) = surface_state.synced_buffer.as_ref() else {
                return;
            };
            if synced.degraded_quads.is_empty() {
                return;
            }
            (
                synced.metadata,
                degraded_epoch_tick(now.saturating_duration_since(session.connected_at)),
                session.link_estimator.should_optimize_jpeg_coding(),
                session.link_estimator.is_wan_constrained(),
                session.link_estimator.in_flight_wire_byte_budget(),
                surface_state
                    .bytes_per_dirty_px
                    .unwrap_or(DEFAULT_BYTES_PER_DIRTY_PX),
                session.last_pointer_pos,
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
        let subsurface_location = committed_subsurface_location(surface_id, parent.as_ref());

        enum RefreshSurfaceCheck {
            Ready(SurfaceState, Option<WlBuffer>),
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
            if tracked.dirty {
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
                subsurface_state.location = subsurface_location;
            }
            if let Some(Role::XdgPopup(popup_state)) = &mut surface_state.role {
                popup_state.grab_serial = None;
            }
            surface_state.z_ordered_children = surface_order;
            RefreshSurfaceCheck::Ready(surface_state, tracked.committed_wl_buffer.clone())
        });

        let (mut surface_state_to_send, committed_wl_buffer) = match check {
            RefreshSurfaceCheck::Ready(surface_state, committed_wl_buffer) => {
                (surface_state, committed_wl_buffer)
            },
            RefreshSurfaceCheck::ClearStale => {
                self.clear_surface_degraded_quads(surface_id);
                return;
            },
            RefreshSurfaceCheck::DeferToPendingCommit => return,
        };

        let (max_quads, focus_px) = if is_wan {
            let avg_quad_bytes = (QUAD_AREA_PX * avg_bpp).max(1024.0);
            let cap = ((budget.unwrap_or(108_000).max(108_000) as f64 / 3.0) / avg_quad_bytes)
                .round()
                .clamp(4.0, 16.0) as usize;
            let focus_logical = self
                .text_input_manager_state
                .active_cursor_rectangle_for(surface_id)
                .map(|rect| {
                    (
                        f64::from(rect.loc.x) + f64::from(rect.size.w) * 0.5,
                        f64::from(rect.loc.y) + f64::from(rect.size.h) * 0.5,
                    )
                })
                .or_else(|| {
                    pointer_pos
                        .filter(|&(sid, _)| sid == surface_id)
                        .map(|(_, p)| p)
                });
            let focus = focus_logical
                .and_then(|pt| {
                    compositor_utils::surface_point_to_buffer(
                        pt,
                        surface_state_to_send.buffer_scale,
                        surface_state_to_send
                            .buffer_transform
                            .unwrap_or(Transform::Normal)
                            .into_smithay(),
                        surface_state_to_send.viewport_state.as_ref(),
                        (synced_meta.width, synced_meta.height),
                    )
                })
                .map_or(
                    (
                        f64::from(synced_meta.width) * 0.5,
                        f64::from(synced_meta.height) * 0.5,
                    ),
                    |(fx, fy)| (f64::from(fx), f64::from(fy)),
                );
            (Some(cap), Some(focus))
        } else {
            (None, None)
        };
        let refresh_rects = {
            let Some(synced) = self
                .session_ref()
                .surfaces
                .get(&surface_id)
                .and_then(|s| s.synced_buffer.as_ref())
            else {
                return;
            };
            synced.degraded_quads.collect_eligible_refresh_rects(
                synced_meta.width as u32,
                synced_meta.height as u32,
                now_tick,
                delay,
                focus_px,
                max_quads,
            )
        };
        if refresh_rects.is_empty() {
            return;
        }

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
        // When `degraded_quads` holds Hybrid `±1..2` LSB dither-suppressed
        // quadrants, `synced.shadow` intentionally retained `prev_shifted` to
        // stay bit-aligned with the client; sync exact pixels from the live
        // committed `wl_shm` buffer and encode the idle settle losslessly.
        let mut dither_synced_from_buf = false;
        if synced
            .degraded_quads
            .has_dither_suppressed_in(&refresh_rects)
            && let Some(wl_buf) = committed_wl_buffer.as_ref().filter(|b| b.is_alive())
        {
            match compositor_utils::with_buffer_contents(wl_buf, |data, spec| {
                if BufferMetadata::try_from_smithay(&spec).ok() == Some(synced.metadata) {
                    filtering::sync_shadow_rects_from_buffer(
                        &mut synced.shadow,
                        synced.metadata,
                        data,
                        &refresh_rects,
                        compressor,
                    );
                    dither_synced_from_buf = true;
                }
            }) {
                Ok(()) => {},
                Err(err) => {
                    warn!(
                        ?err,
                        "Failed to read committed wl_shm buffer for idle dither refresh."
                    );
                },
            }
        }
        let refresh_mode = if dither_synced_from_buf {
            CompressionMode::Lossless
        } else {
            tier0_mode
        };
        let (header, prepared) = filtering::prepare_shadow_refresh_frame(
            &mut synced.shadow,
            surface_state_to_send.client.0,
            surface_id.0,
            synced.metadata,
            refresh_mode,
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
            refresh_mode,
            0,
            optimize_coding && !dither_synced_from_buf,
            surface_state_to_send.content_type,
            None,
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
                payload: SurfaceRequestPayload::Commit(Box::new(surface_state_to_send)),
            })));
        self.mark_surface_committed_and_flush_activations(surface_id);
        {
            let session = self.session_mut();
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
            || !self.can_start_encode_for(SurfacePriorityClass::Background)
            || self.has_dmabuf_readback_in_flight(surface_id)
        {
            return;
        }
        if self.is_surface_id_or_ancestor_paused(surface_id) {
            return;
        }
        let (synced_meta, pending_refresh) = {
            let session = self.session_ref();
            if session.session_locked
                || session.client_video_only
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
            self.drop_dmabuf_video_session(surface_id);
            return;
        };
        if !surface.is_alive() {
            self.session_mut().clear_surface_video_state(surface_id);
            self.drop_dmabuf_video_session(surface_id);
            return;
        }

        let surface_order = get_surface_z_order(&surface);
        let parent = compositor::get_parent(&surface);
        let sync = parent.is_some() && compositor::is_sync_subsurface(&surface);
        let parent_id = parent.as_ref().map(WlSurfaceId::from_surface);
        let subsurface_location = committed_subsurface_location(surface_id, parent.as_ref());

        enum RefreshSurfaceCheck {
            ReadyCpu(SurfaceState),
            #[cfg(feature = "vulkan")]
            DispatchedGpuReadback,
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
            if tracked.dirty || tracked.dmabuf.pending_dmabuf.is_some() {
                return RefreshSurfaceCheck::DeferToPendingCommit;
            }

            #[cfg(feature = "vulkan")]
            if let Some(region) = pending_refresh {
                if let Some(vk_meta) = tracked.dmabuf.vulkan_shadow_meta
                    && tracked.state.buffer == Some(BufferAssignment::New(vk_meta))
                    && (tracked.dmabuf.vulkan_shadow_desynced || synced_meta != Some(vk_meta))
                {
                    if self.dmabuf_backend.is_some() {
                        match self.dispatch_vulkan_shadow_region_readback(
                            surface_id,
                            tracked.dmabuf.generation,
                            vk_meta,
                            region,
                        ) {
                            Ok(job_id) => {
                                tracked.dmabuf.readback_in_flight = Some(job_id);
                                return RefreshSurfaceCheck::DispatchedGpuReadback;
                            },
                            Err(err) => {
                                warn!(
                                    ?err,
                                    surface = surface_id.0,
                                    "Failed dispatching Vulkan VRAM shadow region readback for idle lossless refresh."
                                );
                            },
                        }
                    }
                    return RefreshSurfaceCheck::ClearStale;
                }
                if let Some((weak_dmabuf, direct_meta, nv12_color)) =
                    tracked.dmabuf.last_direct_video_dmabuf.clone()
                    && tracked.state.buffer == Some(BufferAssignment::New(direct_meta))
                {
                    if self.dmabuf_backend.is_some()
                        && let Some(dmabuf) = weak_dmabuf.upgrade()
                    {
                        let read_rect = DmabufReadRect::full(direct_meta.width, direct_meta.height);
                        match self.dispatch_dmabuf_readback(
                            surface_id,
                            tracked.dmabuf.generation,
                            dmabuf,
                            None,
                            direct_meta,
                            read_rect,
                            true,
                            None,
                            None,
                            nv12_color,
                            tracked.state.color_description,
                            None,
                            true,
                        ) {
                            Ok(job_id) => {
                                tracked.dmabuf.readback_in_flight = Some(job_id);
                                tracked.dmabuf.had_gpu_readback = true;
                                return RefreshSurfaceCheck::DispatchedGpuReadback;
                            },
                            Err(err) => {
                                warn!(
                                    ?err,
                                    surface = surface_id.0,
                                    "Failed dispatching direct-video dmabuf readback for idle lossless refresh."
                                );
                            },
                        }
                    }
                    return RefreshSurfaceCheck::ClearStale;
                }
            }

            let Some(synced_meta) = synced_meta else {
                return RefreshSurfaceCheck::ClearStale;
            };
            if tracked.state.buffer != Some(BufferAssignment::New(synced_meta)) {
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
                subsurface_state.location = subsurface_location;
            }
            if let Some(Role::XdgPopup(popup_state)) = &mut surface_state.role {
                popup_state.grab_serial = None;
            }
            surface_state.z_ordered_children = surface_order;
            RefreshSurfaceCheck::ReadyCpu(surface_state)
        });

        let mut surface_state_to_send = match check {
            RefreshSurfaceCheck::ReadyCpu(surface_state) => surface_state,
            #[cfg(feature = "vulkan")]
            RefreshSurfaceCheck::DispatchedGpuReadback => return,
            RefreshSurfaceCheck::ClearStale => {
                self.session_mut().clear_surface_video_state(surface_id);
                self.drop_dmabuf_video_session(surface_id);
                return;
            },
            RefreshSurfaceCheck::DeferToPendingCommit => return,
        };

        // Exit video mode and tear down the per-surface encoder immediately to
        // reclaim its memory/threads before sending the native-res lossless refresh.
        self.session_mut().clear_surface_video_state(surface_id);
        self.drop_dmabuf_video_session(surface_id);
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
            None,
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
                payload: SurfaceRequestPayload::Commit(Box::new(surface_state_to_send)),
            })));
        self.mark_surface_committed_and_flush_activations(surface_id);
        self.session_mut().video_idle_lossless_refreshes += 1;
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
                        let hybrid_due = hybrid_delay.and_then(|delay| {
                            surface_state
                                .synced_buffer
                                .as_ref()?
                                .degraded_quads
                                .earliest_due_at(session.connected_at, now, delay)
                                .map(|due_at| (due_at, IdleRefreshKind::HybridSharp, id))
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
            if self.can_start_encode_for(SurfacePriorityClass::Background) {
                self.idle_refresh_timer_deadline = None;
                match kind {
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    IdleRefreshKind::VideoLossless => {
                        self.run_idle_video_lossless_refresh(surface_id);
                    },
                    IdleRefreshKind::HybridSharp => {
                        if let Some(delay) = hybrid_delay {
                            self.run_idle_sharp_refresh(surface_id, now, delay);
                        }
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

    fn pointer_window_root_id(&self) -> Option<WlSurfaceId> {
        let (surface_id, _) = self.session.as_ref()?.last_pointer_pos?;
        let (_, _, surface) =
            object_client_surface_from_map(&self.dh, &self.object_map, &surface_id).ok()?;
        if !surface.is_alive() {
            return None;
        }
        Some(window_root_surface_id(&self.dh, &self.object_map, &surface))
    }

    fn active_cursor_surface_id(&self) -> Option<WlSurfaceId> {
        match &self.cursor_status {
            Some(SmithayCursorImageStatus::Surface(surface)) if surface.is_alive() => {
                Some(WlSurfaceId::from_surface(surface))
            },
            _ => None,
        }
    }

    fn deferred_priority_context(&self) -> DeferredPriorityContext {
        let (kb_at, ptr_at) = self.session.as_ref().map_or((None, None), |session| {
            (
                session.last_keyboard_input_at,
                session.last_pointer_input_at,
            )
        });
        let kb_is_newer = match (kb_at, ptr_at) {
            (Some(k), Some(p)) => k >= p,
            (Some(_) | None, None) => true,
            (None, Some(_)) => false,
        };
        DeferredPriorityContext {
            kb_root: self.focused_window_root_id(),
            ptr_root: self.pointer_window_root_id(),
            kb_is_newer,
            cursor_surface_id: self.active_cursor_surface_id(),
        }
    }

    /// Resolves `surface`'s scheduling class. Must be called outside any
    /// `compositor::with_states` callback because Smithay's per-surface mutex
    /// is non-reentrant.
    pub(crate) fn surface_priority_class(&self, surface: &WlSurface) -> SurfacePriorityClass {
        let surface_id = WlSurfaceId::from_surface(surface);
        if is_cursor_surface(surface, surface_id, self.active_cursor_surface_id()) {
            return SurfacePriorityClass::Cursor;
        }
        let kb_root = self.focused_window_root_id();
        let ptr_root = self.pointer_window_root_id();
        if kb_root.is_none() && ptr_root.is_none() {
            return SurfacePriorityClass::Background;
        }
        let root = window_root_surface_id(&self.dh, &self.object_map, surface);
        if kb_root == Some(root) || ptr_root == Some(root) {
            SurfacePriorityClass::Interactive
        } else {
            SurfacePriorityClass::Background
        }
    }

    fn pop_next_deferred_surface(&mut self) -> Option<WlSurfaceId> {
        if self.session_ref().frame_backpressure.deferred_len() == 0 {
            return None;
        }
        let ctx = self.deferred_priority_context();
        let has_multi = self.has_multiple_mapped_surfaces();
        let dh = &self.dh;
        let object_map = &self.object_map;
        let session = self
            .session
            .as_mut()
            .expect("active wprsc session must exist");
        let budget = session.link_estimator.in_flight_wire_byte_budget();
        let surfaces = &session.surfaces;
        session
            .frame_backpressure
            .pop_deferred_for_credit(budget, has_multi, |surface_id| {
                deferred_surface_priority(dh, object_map, surfaces, surface_id, &ctx)
            })
    }

    pub(crate) fn flush_paused_initial_sync_surface(&mut self, surface_id: WlSurfaceId) {
        let Ok((_, _, surface)) = self.object_client_surface_from_id(&surface_id) else {
            if let Some(session) = self.session.as_mut() {
                session.complete_initial_sync_surface(surface_id);
            }
            return;
        };
        if !surface.is_alive() {
            if let Some(session) = self.session.as_mut() {
                session.complete_initial_sync_surface(surface_id);
            }
            return;
        }
        let surface_order = get_surface_z_order(&surface);
        let parent = compositor::get_parent(&surface);
        let parent_id = parent.as_ref().map(WlSurfaceId::from_surface);
        let sync = parent_id.is_some() && compositor::is_sync_subsurface(&surface);
        let subsurface_location = committed_subsurface_location(surface_id, parent.as_ref());
        compositor::with_states(&surface, |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return;
            };
            let mut tracked = locked_state.0.lock().unwrap();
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
                subsurface_state.location = subsurface_location;
            }
            if let Some(Role::XdgPopup(popup_state)) = &mut surface_state.role {
                popup_state.grab_serial = None;
            }
            if let Some(Role::XdgToplevel(toplevel_state)) = &mut surface_state.role {
                toplevel_state.icon = tracked.pending_icon_update(false, false);
            }
            surface_state.z_ordered_children = surface_order;
            let surface_state_to_send = surface_state.clone_without_buffer();
            if tracked.state.buffer.is_some() {
                tracked.pending_damage.mark_full();
                tracked.dirty = true;
            }
            if matches!(surface_state_to_send.role, Some(Role::XdgToplevel(_))) {
                self.flush_pending_xdg_toplevel_drag_attach(surface_id);
            }
            self.serializer
                .writer()
                .send(SendType::Object(Request::Surface(SurfaceRequest {
                    surface: surface_state.client_surface(),
                    payload: SurfaceRequestPayload::Commit(Box::new(surface_state_to_send)),
                })));
            self.mark_surface_committed_and_flush_activations(surface_id);
            self.session_mut().clear_toplevel_icon_dirty(surface_id);
        });
        if let Some(session) = self.session.as_mut() {
            session.complete_initial_sync_surface(surface_id);
        }
    }

    fn flush_paused_initial_sync_surfaces(&mut self) {
        if !self.is_connected() {
            return;
        }
        let pending = self.session_ref().initial_sync_deferred_surfaces();
        let paused: Vec<WlSurfaceId> = pending
            .into_iter()
            .filter(|&surface_id| self.is_surface_id_or_ancestor_paused(surface_id))
            .collect();
        if paused.is_empty() {
            return;
        }
        for surface_id in paused {
            self.session_mut()
                .frame_backpressure
                .remove_deferred(surface_id);
            self.flush_paused_initial_sync_surface(surface_id);
        }
        self.flush_ready_deferred_sync_ancestors();
        self.maybe_emit_initial_sync_complete();
    }

    #[instrument(skip_all, level = "debug")]
    pub(crate) fn flush_deferred_surfaces(&mut self) {
        while self.is_connected() && self.encode_in_flight.is_none() {
            let Some(surface_id) = self.pop_next_deferred_surface() else {
                break;
            };
            if self.is_surface_id_or_ancestor_paused(surface_id) {
                if self.session_ref().is_initial_sync_deferred(surface_id) {
                    self.flush_paused_initial_sync_surface(surface_id);
                }
                continue;
            }
            self.flush_deferred_surface(surface_id);
        }
        self.flush_ready_deferred_sync_ancestors();
        self.maybe_emit_initial_sync_complete();
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_frame_ack(
        &mut self,
        seq: u64,
        queue_depth: u16,
        decode_us: u32,
        client_recv_us: u32,
        cache_state_digest: u64,
    ) -> Result<()> {
        let now = Instant::now();
        let pacing_delay = self.serializer.take_frame_pacing_delay(seq);
        let telemetry = FrameAckTelemetry {
            queue_depth,
            decode_us,
            client_recv_us: Some(client_recv_us),
            pacing_delay,
        };
        let acked_cache_seq = {
            let session = self.session_mut();
            match session.frame_backpressure.ack(seq, now, telemetry) {
                AckOutcome::Unknown => {
                    debug!("ignoring stale or duplicate FrameAck({seq})");
                    return Ok(());
                },
                AckOutcome::Acked {
                    surface_id,
                    sample,
                    touches_video_region,
                } => {
                    if let Some(sample) = sample {
                        session.link_estimator.record_delivery(sample);
                    }
                    #[cfg(not(any(feature = "av1", feature = "vulkan")))]
                    let _ = touches_video_region;
                    if let Some(surface_state) = session.surfaces.get_mut(&surface_id) {
                        #[cfg(any(feature = "av1", feature = "vulkan"))]
                        if touches_video_region {
                            surface_state.video_tracker.note_frame_acked(now);
                        }
                        if let Some(synced) = surface_state.synced_buffer.as_mut()
                            && !synced.shadow.is_compressed()
                        {
                            synced.last_active = now;
                        }
                    }
                    session.frame_cache_seqs.remove(&seq).unwrap_or(0)
                },
            }
        };
        if acked_cache_seq != 0 {
            self.verify_and_prune_tile_cache_ack(acked_cache_seq, cache_state_digest);
        }
        _ = self.maybe_poll_transport_link_stats(now);
        self.sync_link_limits();
        self.flush_deferred_surfaces();
        self.maybe_schedule_or_run_idle_refresh(now);
        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_heartbeat(&mut self, seq: u64, last_rtt_us: Option<u32>) -> Result<()> {
        let now = Instant::now();
        let mut link_updated = false;
        if let Some(rtt_us) = last_rtt_us {
            self.session_mut()
                .link_estimator
                .record_heartbeat_rtt(Duration::from_micros(u64::from(rtt_us)), now);
            link_updated = true;
        }
        if self.maybe_poll_transport_link_stats(now) {
            link_updated = true;
        }
        if link_updated {
            self.sync_link_limits();
        }
        let uplink_congested = self.session_ref().link_estimator.is_uplink_congested();
        self.serializer
            .writer()
            .send(SendType::Object(Request::HeartbeatAck {
                seq,
                uplink_congested,
            }));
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
            let parent = compositor::get_parent(surface);
            let parent_id = parent.as_ref().map(WlSurfaceId::from_surface);
            let sync = parent_id.is_some() && compositor::is_sync_subsurface(surface);
            let subsurface_location =
                committed_subsurface_location(WlSurfaceId::from_surface(surface), parent.as_ref());
            let z_ordered_children = get_surface_z_order(surface);
            let priority_class = self.surface_priority_class(surface);
            let is_paused =
                self.is_surface_or_ancestor_paused(surface, WlSurfaceId::from_surface(surface));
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
                    subsurface_state.location = subsurface_location;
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

                if is_paused {
                    if tracked.state.buffer.is_some() {
                        tracked.pending_damage.mark_full();
                        tracked.dirty = true;
                    }
                } else {
                    match &surface_state.buffer {
                        Some(BufferAssignment::New(_)) => {
                            let class = if matches!(surface_state.role, Some(Role::Cursor(_))) {
                                SurfacePriorityClass::Cursor
                            } else {
                                priority_class
                            };
                            #[cfg(feature = "vulkan")]
                            let has_vulkan_shadow = tracked.dmabuf.vulkan_shadow_meta.is_some();
                            #[cfg(not(feature = "vulkan"))]
                            let has_vulkan_shadow = false;
                            #[cfg(feature = "vulkan")]
                            let has_direct_video_dmabuf =
                                tracked.dmabuf.last_direct_video_dmabuf.is_some();
                            #[cfg(not(feature = "vulkan"))]
                            let has_direct_video_dmabuf = false;
                            if tracked.committed_wl_buffer.is_none()
                                && (tracked.dmabuf.pending_dmabuf.is_some()
                                    || tracked.dmabuf.readback_in_flight.is_some()
                                    || tracked.dmabuf.cpu_backing.is_some()
                                    || has_vulkan_shadow
                                    || has_direct_video_dmabuf
                                    || tracked.dmabuf.last_local_dmabuf.is_some())
                            {
                                if tracked.dmabuf.readback_in_flight.is_some() {
                                    tracked.pending_damage.mark_full();
                                    tracked.dirty = true;
                                    self.session_mut().record_initial_sync_deferred(surface_id);
                                    return;
                                }
                                if tracked.dmabuf.pending_dmabuf.is_some() {
                                    if !self.can_start_encode_for(class) {
                                        tracked.pending_damage.mark_full();
                                        tracked.dirty = true;
                                        self.session_mut().frame_backpressure.defer(surface_id);
                                        self.notify_backpressure_defer(Instant::now());
                                        self.session_mut().record_initial_sync_deferred(surface_id);
                                        return;
                                    }
                                    let pending = tracked
                                        .dmabuf
                                        .pending_dmabuf
                                        .take()
                                        .expect("checked pending_dmabuf.is_some()");
                                    match self.try_send_local_dmabuf_commit(
                                        surface_id,
                                        &pending.dmabuf,
                                        pending.metadata,
                                        pending.release,
                                        pending.acquire_point,
                                        tracked,
                                    ) {
                                        Ok(commit) => {
                                            surface_state_to_send.buffer =
                                                Some(BufferAssignment::LocalDmabuf(commit));
                                        },
                                        Err((release, acquire_point)) => {
                                            #[cfg(feature = "dmabuf")]
                                            if self.dmabuf_backend.is_some() {
                                                let has_matching_backing = tracked
                                                    .dmabuf
                                                    .has_matching_backing(pending.metadata);
                                                let has_gles_backing = tracked
                                                    .dmabuf
                                                    .has_matching_cpu_backing(pending.metadata);
                                                let readback_damage =
                                                    tracked.dmabuf.readback_damage.take_rects();
                                                let read_rect = plan_dmabuf_read_rect(
                                                    pending.metadata.width,
                                                    pending.metadata.height,
                                                    readback_damage.as_deref(),
                                                    has_gles_backing,
                                                );
                                                match self.dispatch_dmabuf_readback(
                                                    surface_id,
                                                    tracked.dmabuf.generation,
                                                    pending.dmabuf,
                                                    acquire_point,
                                                    pending.metadata,
                                                    read_rect,
                                                    !has_matching_backing,
                                                    readback_damage,
                                                    Some(release),
                                                    #[cfg(feature = "vulkan")]
                                                    pending.nv12_color,
                                                    #[cfg(feature = "vulkan")]
                                                    tracked.state.color_description,
                                                    #[cfg(feature = "vulkan")]
                                                    None,
                                                    #[cfg(feature = "vulkan")]
                                                    false,
                                                ) {
                                                    Ok(job_id) => {
                                                        tracked.dmabuf.readback_in_flight =
                                                            Some(job_id);
                                                        tracked.dmabuf.had_gpu_readback = true;
                                                        tracked.pending_damage.mark_full();
                                                        tracked.dirty = true;
                                                        self.session_mut()
                                                            .record_initial_sync_deferred(
                                                                surface_id,
                                                            );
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
                                                drop(acquire_point);
                                                release.release_now();
                                                surface_state_to_send.buffer = None;
                                            }
                                            #[cfg(not(feature = "dmabuf"))]
                                            {
                                                drop(acquire_point);
                                                release.release_now();
                                                surface_state_to_send.buffer = None;
                                            }
                                        },
                                    }
                                } else if let Some(backing) = tracked.dmabuf.cpu_backing.as_mut() {
                                    #[cfg(feature = "dmabuf")]
                                    {
                                        if !self.can_start_encode_for(class) {
                                            tracked.pending_damage.mark_full();
                                            tracked.dirty = true;
                                            self.session_mut().frame_backpressure.defer(surface_id);
                                            self.notify_backpressure_defer(Instant::now());
                                            self.session_mut()
                                                .record_initial_sync_deferred(surface_id);
                                            return;
                                        }
                                        if let Some(compressor) = self.compressor.as_mut() {
                                            backing.ensure_raw(compressor);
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
                                            EncodeBufferOutcome::SentLocalShm {
                                                local_ref, ..
                                            } => {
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
                                } else if has_vulkan_shadow {
                                    #[cfg(feature = "vulkan")]
                                    {
                                        if !self.can_start_encode_for(class) {
                                            tracked.pending_damage.mark_full();
                                            tracked.dirty = true;
                                            self.session_mut().frame_backpressure.defer(surface_id);
                                            self.notify_backpressure_defer(Instant::now());
                                            self.session_mut()
                                                .record_initial_sync_deferred(surface_id);
                                            return;
                                        }
                                        let vk_meta = tracked
                                            .dmabuf
                                            .vulkan_shadow_meta
                                            .expect("checked has_vulkan_shadow above");
                                        if self.dmabuf_backend.is_some() {
                                            match self.dispatch_vulkan_shadow_readback(
                                                surface_id,
                                                tracked.dmabuf.generation,
                                                vk_meta,
                                            ) {
                                                Ok(job_id) => {
                                                    tracked.dmabuf.readback_in_flight =
                                                        Some(job_id);
                                                    tracked.pending_damage.mark_full();
                                                    tracked.dirty = true;
                                                    self.session_mut()
                                                        .record_initial_sync_deferred(surface_id);
                                                    return;
                                                },
                                                Err(err) => {
                                                    warn!(
                                                        "skipping unreadable Vulkan shadow during surface sync: {err:?}"
                                                    );
                                                    surface_state_to_send.buffer = None;
                                                },
                                            }
                                        } else {
                                            surface_state_to_send.buffer = None;
                                        }
                                    }
                                } else if has_direct_video_dmabuf {
                                    #[cfg(feature = "vulkan")]
                                    {
                                        if !self.can_start_encode_for(class) {
                                            tracked.pending_damage.mark_full();
                                            tracked.dirty = true;
                                            self.session_mut().frame_backpressure.defer(surface_id);
                                            self.notify_backpressure_defer(Instant::now());
                                            self.session_mut()
                                                .record_initial_sync_deferred(surface_id);
                                            return;
                                        }
                                        let Some((weak_dmabuf, direct_meta, nv12_color)) =
                                            tracked.dmabuf.last_direct_video_dmabuf.clone()
                                        else {
                                            unreachable!("checked has_direct_video_dmabuf above");
                                        };
                                        if self.dmabuf_backend.is_some()
                                            && let Some(dmabuf) = weak_dmabuf.upgrade()
                                        {
                                            let read_rect = DmabufReadRect::full(
                                                direct_meta.width,
                                                direct_meta.height,
                                            );
                                            match self.dispatch_dmabuf_readback(
                                                surface_id,
                                                tracked.dmabuf.generation,
                                                dmabuf,
                                                None,
                                                direct_meta,
                                                read_rect,
                                                true,
                                                None,
                                                None,
                                                nv12_color,
                                                tracked.state.color_description,
                                                None,
                                                false,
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
                                                        "skipping unreadable direct-video dmabuf during surface sync: {err:?}"
                                                    );
                                                    surface_state_to_send.buffer = None;
                                                },
                                            }
                                        } else {
                                            surface_state_to_send.buffer = None;
                                        }
                                    }
                                } else if let Some((weak_dmabuf, meta, acquire_point)) =
                                    tracked.dmabuf.last_local_dmabuf.clone()
                                {
                                    // Seamless detach -> remote SSH attach fallback: if the
                                    // app's last local-passthrough dmabuf is still alive
                                    // and a hardware GLES backend is active, read it back
                                    // once into `cpu_backing` (waiting on acquire fences)
                                    // without touching the already-released `WlBuffer`.
                                    #[cfg(feature = "dmabuf")]
                                    if self.dmabuf_backend.is_some()
                                        && let Some(dmabuf) = weak_dmabuf.upgrade()
                                    {
                                        let read_rect =
                                            DmabufReadRect::full(meta.width, meta.height);
                                        match self.dispatch_dmabuf_readback(
                                            surface_id,
                                            tracked.dmabuf.generation,
                                            dmabuf,
                                            acquire_point,
                                            meta,
                                            read_rect,
                                            true,
                                            None,
                                            None,
                                            #[cfg(feature = "vulkan")]
                                            None,
                                            #[cfg(feature = "vulkan")]
                                            tracked.state.color_description,
                                            #[cfg(feature = "vulkan")]
                                            None,
                                            #[cfg(feature = "vulkan")]
                                            false,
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
                                        let _ = (weak_dmabuf, meta, acquire_point);
                                        surface_state_to_send.buffer = None;
                                    }
                                }
                            } else {
                                if !self.can_start_encode_for(class) {
                                    tracked.pending_damage.mark_full();
                                    tracked.dirty = true;
                                    self.session_mut().frame_backpressure.defer(surface_id);
                                    self.notify_backpressure_defer(Instant::now());
                                    self.session_mut().record_initial_sync_deferred(surface_id);
                                    return;
                                }
                                let mut encoded_from_snapshot = false;
                                let mut encoded_from_wl_buffer = false;
                                let outcome = if let Some((meta, shadow)) =
                                    tracked.shm_resync_snapshot.as_mut()
                                {
                                    encoded_from_snapshot = true;
                                    if let Some(compressor) = self.compressor.as_mut() {
                                        shadow.ensure_raw(compressor);
                                    }
                                    Some(self.encode_and_send_cpu_buffer(
                                        speshka::buffer_pointer::BufferPointer::from_slice(
                                            shadow.pixels(),
                                        ),
                                        *meta,
                                        &mut surface_state_to_send,
                                        ScanDamage::Full,
                                    ))
                                } else if let Some(wl_buffer) = tracked
                                    .committed_wl_buffer
                                    .clone()
                                    .filter(Resource::is_alive)
                                {
                                    encoded_from_wl_buffer = true;
                                    Some(self.encode_and_send_buffer(
                                        &wl_buffer,
                                        &mut surface_state_to_send,
                                        ScanDamage::Full,
                                    ))
                                } else {
                                    None
                                };
                                match outcome {
                                    Some(EncodeBufferOutcome::Sent { metadata, .. }) => {
                                        if encoded_from_wl_buffer {
                                            tracked.release_committed_wl_buffer();
                                        }
                                        if encoded_from_snapshot {
                                            tracked.shm_resync_snapshot = None;
                                        }
                                        surface_state_to_send.buffer =
                                            Some(BufferAssignment::New(metadata));
                                    },
                                    Some(EncodeBufferOutcome::SentLocalShm {
                                        local_ref, ..
                                    }) => {
                                        if encoded_from_wl_buffer {
                                            tracked.release_committed_wl_buffer();
                                        }
                                        if encoded_from_snapshot {
                                            tracked.shm_resync_snapshot = None;
                                        }
                                        surface_state_to_send.buffer =
                                            Some(BufferAssignment::LocalShm(local_ref));
                                    },
                                    Some(EncodeBufferOutcome::Unchanged) => {
                                        if encoded_from_wl_buffer {
                                            tracked.release_committed_wl_buffer();
                                        }
                                        if encoded_from_snapshot {
                                            tracked.shm_resync_snapshot = None;
                                        }
                                        surface_state_to_send.buffer = None;
                                    },
                                    Some(EncodeBufferOutcome::Failed(err)) => {
                                        warn!(
                                            "skipping unreadable shm buffer during surface sync: {err:?}"
                                        );
                                        surface_state_to_send.buffer = None;
                                    },
                                    None => {
                                        warn!(
                                            "surface {:?} had BufferAssignment::New without committed WlBuffer or snapshot; clearing buffer for sync",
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
                            surface_state_to_send.buffer =
                                Some(BufferAssignment::SinglePixel(*spb));
                        },
                        Some(BufferAssignment::Removed) | None => {},
                    }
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
                        payload: SurfaceRequestPayload::Commit(Box::new(surface_state_to_send)),
                    })));
                self.mark_surface_committed_and_flush_activations(surface_id);
                {
                    let session = self.session_mut();
                    session.clear_toplevel_icon_dirty(surface_id);
                    session.complete_initial_sync_surface(surface_id);
                }
                if !is_paused && tracked.state.buffer.is_some() {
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

    fn dispatch_initial_sync(&mut self) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if session.initial_sync_dispatched {
            return;
        }
        session.initial_sync_dispatched = true;

        // Clear any stale fullscreen output_id that the newly connected client
        // did not advertise before `OutputEvent::SyncComplete`.
        self.for_each_mapped_surface(|_, _, tracked| {
            if let Some(Role::XdgToplevel(toplevel_state)) = &mut tracked.state.role
                && let Some(FullscreenState::Set(output_id)) = &mut toplevel_state.fullscreen
                && let Some(id) = *output_id
                && !self.outputs.contains_key(&id)
            {
                *output_id = None;
            }
        });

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
        let popup_nodes: Vec<(WlSurfaceId, Option<WlSurfaceId>)> = self
            .xdg_shell_state
            .popup_surfaces()
            .iter()
            .map(|popup| {
                let id = WlSurfaceId::from_surface(popup.wl_surface());
                let parent_id = popup
                    .get_parent_surface()
                    .filter(Resource::is_alive)
                    .map(|parent| WlSurfaceId::from_surface(&parent));
                (id, parent_id)
            })
            .collect();
        let popup_order = order_toplevels_parents_first(&popup_nodes);
        for idx in toplevel_order {
            self.sync_surface_tree(&toplevel_surfaces[idx]);
        }
        for idx in popup_order {
            self.sync_surface_tree(&popup_surfaces[idx]);
        }

        if !self.session_ref().session_locked {
            if let Some(cursor_status) = self.cursor_status.clone() {
                self.send_cursor_status(&cursor_status);
            }
            self.resync_pointer_constraints();
            self.resync_idle_inhibitors();
            self.resync_keyboard_shortcuts_inhibitors();
        }
        self.resync_idle_notifications();
        let _ = self
            .session_management_state
            .prune_stale_inactive_sessions();
        self.schedule_app_sessions_persist();
        self.session_mut().finish_initial_sync_building();
        self.maybe_emit_initial_sync_complete();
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
            tracked.grabbed_popup = false;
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
        let target_tile_cache = attach_info.tile_cache_l2.clamped();
        // Always reap an already-finished encode job before deciding resume;
        // block briefly only when a reconnecting peer actually presents a
        // matching `(session_id, config)` resume token while Phase B is still
        // unwinding its dropped tile channel. Cold connects stay non-blocking
        // and queue `PendingTileCacheOp::Reconfigure` as before.
        self.drain_completed_encodes();
        let may_resume_warm = self.tile_cache_session_id != [0u8; 16]
            && attach_info.cache_resume.session_id == self.tile_cache_session_id
            && attach_info.cache_resume.last_applied_seq > 0
            && target_tile_cache.is_enabled()
            && target_tile_cache == self.tile_cache_config;
        if may_resume_warm && self.encode_in_flight.is_some() {
            self.wait_for_in_flight_encode();
        }
        self.reset_dnd_state(Vec::new());
        let hw_video_codecs = self.hw_video_encode_codecs();
        let server_codecs = crate::video::server_video_codecs(&hw_video_codecs);
        let negotiated_video_codecs: Vec<VideoCodec> = crate::video::negotiate_video_codecs(
            &server_codecs,
            &attach_info.supported_video_codecs,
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
        self.session_mut()
            .link_estimator
            .set_force_fast_link(attach_info.is_vsock);
        self.notify_systemd_status(systemd::STATUS_ATTACHED);
        if let Some(in_flight) = &mut self.encode_in_flight {
            in_flight.discard_shadow = true;
        }
        self.sync_link_limits();

        let has_live_cache = self.encode_in_flight.is_none()
            && self
                .tile_cache
                .as_ref()
                .is_some_and(|c| c.is_enabled() && !c.is_reset_pending());
        let expected_digest = if has_live_cache {
            self.tile_cache.as_ref().and_then(|c| {
                c.expected_resume_digest_at(attach_info.cache_resume.last_applied_seq)
            })
        } else {
            None
        };
        let tile_cache_resumed = decide_tile_cache_resume(
            has_live_cache,
            self.tile_cache_config,
            target_tile_cache,
            self.tile_cache_session_id,
            expected_digest,
            attach_info.cache_resume,
        );
        if tile_cache_resumed {
            let target_seq = attach_info.cache_resume.last_applied_seq;
            let prior_seq = self.tile_cache_committed_seq;
            let cache = self
                .tile_cache
                .as_mut()
                .expect("Validated live tile cache must be owned on warm resume.");
            let did_rollback = target_seq < cache.committed_seq();
            if did_rollback {
                cache
                    .rollback_to_seq(target_seq)
                    .expect("Validated WAL target_seq must roll back cleanly.");
                assert_eq!(
                    cache.state_digest(),
                    attach_info.cache_resume.state_digest,
                    "Post-rollback ServerTileCache state_digest must match peer resume token.",
                );
            }
            cache.prune_wal_through(target_seq);
            self.tile_cache_committed_seq = cache.committed_seq();
            self.tile_cache_next_seq = self.tile_cache_committed_seq;
            self.tile_cache_last_connect_resumed = true;
            let occupied_slots = cache.occupied_slots();
            #[cfg(feature = "vulkan")]
            if did_rollback {
                self.reset_vulkan_tile_cache_mirror(self.tile_cache_config);
            }
            info!(
                conn_id,
                prior_seq,
                resumed_seq = self.tile_cache_committed_seq,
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
                xwayland_xauthority: self.xwayland_xauthority.clone(),
                server_instance_id: self.instance_id,
                remote_host_id: self.remote_host_id,
                tile_cache_session_id: self.tile_cache_session_id,
                tile_cache_resumed,
                supported_video_codecs: negotiated_video_codecs,
                local_shm: local_shm_active,
            })));

        // Defer initial surface sync and extension resync until the client's
        // first `OutputEvent::SyncComplete` arrives so `SetCompressionMode`,
        // `SessionLocked(true)`, and `OutputEvent::New` take effect first.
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
                    let allow_local_files = match self
                        .data_device_state
                        .active_dnd_source_client(source_id)
                        .ok_or_else(|| anyhow!("active DnD source client missing"))
                        .and_then(|client| {
                            client
                                .get_credentials(&self.dh)
                                .map_err(|err| anyhow!("failed to read SO_PEERCRED: {err}"))
                        })
                        .and_then(|creds| {
                            file_dnd::verify_peer_credentials_for_file_dnd(creds.uid, creds.pid)
                        }) {
                        Ok(()) => true,
                        Err(err) => {
                            warn!(
                                source_id,
                                transfer_id = transfer_id.0,
                                "Disabling local file DnD for untrusted or sandboxed client: {err}"
                            );
                            false
                        },
                    };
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
                                allow_local_files,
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
                if !drag_enter.loc.x.is_finite() || !drag_enter.loc.y.is_finite() {
                    warn!("Ignoring DnDEnter event with non-finite location.");
                    return Ok(());
                }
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
                if !loc.x.is_finite() || !loc.y.is_finite() {
                    warn!("Ignoring DnDMotion event with non-finite location.");
                    return Ok(());
                }
                debug!("drag moved to {loc:?} for offer {offer_id}");
                self.handle_dnd_motion(offer_id, loc.x, loc.y);
            },
            DataEvent::DestinationEvent(DataDestinationEvent::DnDDrop { offer_id }) => {
                debug!("drag dropped for offer {offer_id}");
                self.handle_dnd_drop(offer_id);
            },
            DataEvent::DestinationEvent(DataDestinationEvent::InternalDnDEnter {
                surface,
                loc,
            }) => {
                if !loc.x.is_finite() || !loc.y.is_finite() {
                    warn!("Ignoring InternalDnDEnter event with non-finite location.");
                    return Ok(());
                }
                if let Ok((_, _, wl_surface)) = self.object_client_surface_from_id(&surface) {
                    self.handle_internal_dnd_enter(wl_surface, loc.x, loc.y);
                } else {
                    warn!("Ignoring InternalDnDEnter event for unknown surface {surface:?}.");
                }
            },
            DataEvent::DestinationEvent(DataDestinationEvent::InternalDnDMotion { loc }) => {
                if !loc.x.is_finite() || !loc.y.is_finite() {
                    warn!("Ignoring InternalDnDMotion event with non-finite location.");
                    return Ok(());
                }
                self.handle_internal_dnd_motion(loc.x, loc.y);
            },
            DataEvent::DestinationEvent(DataDestinationEvent::InternalDnDDrop) => {
                self.handle_internal_dnd_drop();
            },
            DataEvent::DestinationEvent(DataDestinationEvent::InternalDnDLeave) => {
                self.handle_internal_dnd_leave();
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
                                    && (tracked.state.buffer.is_some()
                                        || !tracked.state.z_ordered_children.is_empty())
                            })
                    })
            })
    }

    fn resume_surface_if_unpaused(&mut self, surface_id: WlSurfaceId) -> bool {
        if self.is_surface_id_or_ancestor_paused(surface_id)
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
            self.session_mut().complete_initial_sync_surface(surface_id);
            self.release_held_frame_callbacks(surface_id);
            self.maybe_emit_initial_sync_complete();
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
            SurfaceEventPayload::VideoKeyframeRequested => {
                #[cfg(any(feature = "av1", feature = "vulkan"))]
                if let Some(surface_state) = self
                    .session_mut()
                    .surfaces
                    .get_mut(&surface_event.surface_id)
                {
                    surface_state.video_tracker.request_keyframe();
                }
                #[cfg(not(any(feature = "av1", feature = "vulkan")))]
                debug!(
                    surface = surface_event.surface_id.0,
                    "Ignoring VideoKeyframeRequested because this build lacks video features."
                );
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
            SurfaceEventPayload::PreferredBufferScale(scale) => {
                if scale < 1 {
                    warn!(
                        surface = surface_event.surface_id.0,
                        scale, "Ignoring invalid PreferredBufferScale event."
                    );
                    return Ok(());
                }
                let Ok((_, _, surface)) =
                    self.object_client_surface_from_id(&surface_event.surface_id)
                else {
                    return Ok(());
                };
                if !surface.is_alive() {
                    return Ok(());
                }
                let (scale, transform) = self
                    .session_mut()
                    .set_preferred_buffer_scale(surface_event.surface_id, scale);
                compositor::with_states(&surface, |surface_data| {
                    compositor::send_surface_state(
                        &surface,
                        surface_data,
                        scale,
                        transform.into_smithay(),
                    );
                });
                return Ok(());
            },
            SurfaceEventPayload::PreferredBufferTransform(transform) => {
                let Ok((_, _, surface)) =
                    self.object_client_surface_from_id(&surface_event.surface_id)
                else {
                    return Ok(());
                };
                if !surface.is_alive() {
                    return Ok(());
                }
                let (scale, transform) = self
                    .session_mut()
                    .set_preferred_buffer_transform(surface_event.surface_id, transform);
                compositor::with_states(&surface, |surface_data| {
                    compositor::send_surface_state(
                        &surface,
                        surface_data,
                        scale,
                        transform.into_smithay(),
                    );
                });
                return Ok(());
            },
            SurfaceEventPayload::Paused(paused) => {
                let surface_id = surface_event.surface_id;
                let was_paused = self.session_mut().set_surface_paused(surface_id, paused);
                let subtree_ids = self.collect_surface_subtree_ids(surface_id);
                if paused {
                    let mut discarded_presentation = false;
                    for id in subtree_ids {
                        self.session_mut().drop_surface_video_encoder(id);
                        self.drop_dmabuf_video_session(id);
                        if let Some(in_flight) = &mut self.encode_in_flight
                            && in_flight.surface_id == id
                        {
                            in_flight.mark_discard_video_encoder();
                        }
                        if self.discard_surface_presentation_feedbacks(id) {
                            discarded_presentation = true;
                        }
                        self.release_pending_barriers_for_surface(id);
                    }
                    if discarded_presentation {
                        let _ = self.dh.flush_clients();
                    }
                    self.flush_paused_initial_sync_surfaces();
                } else if was_paused {
                    let mut any_deferred = false;
                    for id in subtree_ids {
                        any_deferred |= self.resume_surface_if_unpaused(id);
                    }
                    if any_deferred {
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
    fn handle_host_protocol_caps(&mut self, caps: HostProtocolCaps) -> Result<()> {
        self.session_mut().host_protocol_caps_received = true;
        self.apply_host_protocol_caps(caps);
        Ok(())
    }

    #[instrument(skip(self), fields(?caps), level = "debug")]
    fn handle_color_manager_host_caps(
        &mut self,
        caps: wprs_protocol::serialization::wayland::ColorManagerHostCaps,
    ) -> Result<()> {
        self.color_management_state
            .update_host_caps(&mut self.dh, caps);
        Ok(())
    }

    #[instrument(skip(self), fields(?codecs), level = "debug")]
    fn handle_update_video_decode_codecs(&mut self, codecs: Vec<VideoCodec>) -> Result<()> {
        let hw_video_codecs = self.hw_video_encode_codecs();
        let server_codecs = crate::video::server_video_codecs(&hw_video_codecs);
        let negotiated = crate::video::negotiate_video_codecs(&server_codecs, &codecs);
        let surface_ids: Vec<WlSurfaceId> = {
            let session = self.session_mut();
            session.negotiated_video_codecs = negotiated.clone();
            session.peer_supports_av1 = negotiated.contains(&VideoCodec::Av1);
            if negotiated.is_empty() {
                session.client_video_only = false;
            }
            let ids: Vec<WlSurfaceId> = session.surfaces.keys().copied().collect();
            for &id in &ids {
                session.drop_surface_video_encoder(id);
                #[cfg(any(feature = "av1", feature = "vulkan"))]
                if let Some(surface) = session.surfaces.get_mut(&id) {
                    if negotiated.is_empty() {
                        surface.video_tracker.reset_all();
                    } else {
                        surface.video_tracker.request_keyframe();
                    }
                }
            }
            ids
        };
        for id in surface_ids {
            self.drop_dmabuf_video_session(id);
        }
        if let Some(in_flight) = &mut self.encode_in_flight {
            in_flight.mark_discard_video_encoder();
        }
        info!(
            ?codecs,
            ?negotiated,
            "Updated negotiated video decode codecs after client capability downgrade."
        );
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
            // Clear host selections and DnD strictly BEFORE `reset_input_state`
            // drops `selection_focus`, so the currently focused client receives
            // `wl_data_device.selection(NULL)` before `wl_keyboard.leave`.
            self.pipe_pump.cancel_all(false);
            self.outbound_file_drops.cancel_all();
            self.file_drop_store.abort_all_in_progress();
            self.clear_host_selections();
            self.cancel_dnd_for_lock();
            let (lock_focus, active_pointer_gesture, touch, stashed_create_token_ids) = {
                let session = self.session_mut();
                session.last_pointer_pos = None;
                session.last_pointer_enter_serial = None;
                let stashed_ids = session.clear_pending_activations_for_lock();
                (
                    session.seat_focus.on_session_locked(),
                    session.active_pointer_gesture.take(),
                    mem::take(&mut session.touch),
                    stashed_ids,
                )
            };
            for request_id in stashed_create_token_ids {
                self.activation_manager_state
                    .complete_pending_token(request_id, None);
            }
            self.reset_input_state(
                lock_focus.release_keys,
                lock_focus.release_buttons,
                active_pointer_gesture,
                touch,
            );
            self.on_tablet_session_locked();
            for id in self.session_mut().drop_all_video_encoders() {
                self.drop_dmabuf_video_session(id);
            }
            if let Some(in_flight) = &mut self.encode_in_flight {
                in_flight.mark_discard_video_encoder();
            }
            self.activation_manager_state
                .complete_all_pending_with_fallback();
            self.deactivate_all_pointer_constraints();
            self.deactivate_all_keyboard_shortcuts_inhibitors();
            self.clear_text_input_focus();
            self.flush_paused_initial_sync_surfaces();
        } else {
            if self.session_ref().initial_sync_dispatched {
                let mut surface_ids: Vec<WlSurfaceId> = self.object_map.keys().copied().collect();
                surface_ids.sort_unstable_by_key(|id| id.0);
                for surface_id in surface_ids {
                    self.resume_surface_if_unpaused(surface_id);
                }
                self.flush_deferred_surfaces();
                if let Some(cursor_status) = self.cursor_status.clone() {
                    self.send_cursor_status(&cursor_status);
                }
                self.resync_pointer_constraints();
                self.resync_idle_inhibitors();
                self.resync_keyboard_shortcuts_inhibitors();
            }
            for msg in self.data_device_state.selection.resync_local_offers() {
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Selection(msg)));
            }
            self.maybe_schedule_or_run_idle_refresh(Instant::now());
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
            RecvType::Object(Event::Output(output_event)) => self.handle_output(*output_event),
            RecvType::Object(Event::OutputPresentationFeedback(feedback)) => {
                self.handle_output_presentation_feedback(feedback)
            },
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
            RecvType::Object(Event::HostProtocolCaps(caps)) => self.handle_host_protocol_caps(caps),
            RecvType::Object(Event::ColorManagerHostCaps(caps)) => {
                self.handle_color_manager_host_caps(*caps)
            },
            RecvType::Object(Event::UpdateVideoDecodeCodecs(codecs)) => {
                self.handle_update_video_decode_codecs(codecs)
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
            RecvType::Object(Event::LocalDmabufSurfaceFeedback(fb)) => {
                self.handle_local_dmabuf_surface_feedback(fb)
            },
            RecvType::Object(Event::LocalDmabufBufferReleased {
                local_buf_id,
                commit_seq,
                release_sync_abandoned,
            }) => self.handle_local_dmabuf_buffer_released(
                local_buf_id,
                commit_seq,
                release_sync_abandoned,
            ),
            RecvType::Object(Event::FrameAck {
                seq,
                queue_depth,
                decode_us,
                client_recv_us,
                cache_state_digest,
            }) => self.handle_frame_ack(
                seq,
                queue_depth,
                decode_us,
                client_recv_us,
                cache_state_digest,
            ),
            RecvType::Object(Event::Heartbeat { seq, last_rtt_us }) => {
                self.handle_heartbeat(seq, last_rtt_us)
            },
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
