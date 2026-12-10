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
use std::collections::HashSet;
use std::collections::hash_map::Entry;
use std::fs::File;
use std::io::Read;
use std::io::Write;
use std::mem;
use std::thread;

use nix::fcntl::OFlag;
use nix::unistd;
use smithay::backend::input::ButtonState;
use smithay::backend::input::InputTime;
use smithay::backend::input::KeyState as SmithayKeyState;
use smithay::input::dnd::DnDGrab;
use smithay::input::dnd::DndAction as SmithayDndAction;
use smithay::input::dnd::SourceMetadata;
use smithay::input::keyboard::FilterResult;
use smithay::input::keyboard::KeysymHandle;
use smithay::input::keyboard::Layout;
use smithay::input::keyboard::ModifiersState;
use smithay::input::keyboard::XkbContext;
use smithay::input::pointer::ButtonEvent;
use smithay::input::pointer::Focus;
use smithay::input::pointer::MotionEvent;
use smithay::output::Output;
use smithay::output::PhysicalProperties;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_popup;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::Rectangle;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::wayland::compositor;
use smithay::wayland::compositor::SubsurfaceCachedState;
use smithay::wayland::compositor::TraversalAction;
use smithay::wayland::selection::data_device;
use smithay::wayland::selection::primary_selection;
use smithay::wayland::shell::xdg::PopupCachedState;
use smithay::wayland::shell::xdg::XdgPopupSurfaceData;

use crate::args;
use crate::compositor_utils;
use crate::prelude::*;
use crate::serialization::Capabilities;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::geometry::Point;
use crate::serialization::wayland::BufferAssignment;
use crate::serialization::wayland::DataDestinationEvent;
use crate::serialization::wayland::DataEvent;
use crate::serialization::wayland::DataRequest;
use crate::serialization::wayland::DataSource;
use crate::serialization::wayland::DataSourceEvent;
use crate::serialization::wayland::DataToTransfer;
use crate::serialization::wayland::KeyInner;
use crate::serialization::wayland::KeyState;
use crate::serialization::wayland::KeyboardEvent;
use crate::serialization::wayland::OutputEvent;
use crate::serialization::wayland::PointerEvent;
use crate::serialization::wayland::PointerEventKind;
use crate::serialization::wayland::RepeatInfo;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SurfaceEvent;
use crate::serialization::wayland::SurfaceEventPayload;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::PopupConfigure;
use crate::serialization::xdg_shell::PopupConfigureKind;
use crate::serialization::xdg_shell::PopupEvent;
use crate::serialization::xdg_shell::ToplevelConfigure;
use crate::serialization::xdg_shell::ToplevelEvent;
use crate::server::ClientSession;
use crate::server::LockedSurfaceState;
use crate::server::WprsServerState;
use crate::server::proto_conv::FromSmithay;
use crate::server::proto_conv::IntoSmithay;
use crate::server::proto_conv::WlSurfaceIdExt;
use crate::server::smithay_handlers::DndGrab;
use crate::server::smithay_handlers::RemoteDndSource;
use crate::server::smithay_handlers::get_surface_z_order;
use crate::server::smithay_handlers::is_client_disconnected;
use crate::server::smithay_handlers::sync_subsurface_role;

enum UnknownSurfaceErr {
    ObjectId(WlSurfaceId),
    Client(ObjectId),
    Surface(Client),
}

impl WprsServerState {
    fn object_client_surface_from_id(
        &self,
        surface_id: &WlSurfaceId,
    ) -> Result<(ObjectId, Client, WlSurface), UnknownSurfaceErr> {
        let object_id = match self.object_map.get(surface_id) {
            Some(object_id) => object_id.clone(),
            None => {
                return Err(UnknownSurfaceErr::ObjectId(*surface_id));
            },
        };
        let Ok(client) = self.dh.get_client(object_id.clone()) else {
            return Err(UnknownSurfaceErr::Client(object_id));
        };

        let Ok(surface) = client.object_from_protocol_id(&self.dh, object_id.protocol_id()) else {
            return Err(UnknownSurfaceErr::Surface(client));
        };

        Ok((object_id, client, surface))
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
                    let serial = self.session_mut().serial_map.insert(serial);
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

                    // During drag/drop, we will stop receiving pointer events (i.e. we will get a pointer leave)
                    // and get data_device events instead. To prevent dropping early, we shouldn't release
                    // these keys yet.
                    let pressed_buttons = {
                        let session = self.session_mut();
                        if session.dnd_source.is_none() {
                            mem::take(&mut session.pressed_buttons)
                        } else {
                            HashSet::new()
                        }
                    };
                    for button in pressed_buttons {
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
                    pointer.motion(
                        self,
                        None,
                        &MotionEvent {
                            location: event.position.into_smithay(),
                            serial,
                            time,
                        },
                    );
                },
                PointerEventKind::Motion => {
                    debug!("pointer moved to {:?}", event.position);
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
                    let serial = self.session_mut().serial_map.insert(serial);
                    pointer.button(
                        self,
                        &ButtonEvent {
                            time,
                            button,
                            serial,
                            state: ButtonState::Pressed,
                        },
                    );
                    self.session_mut().pressed_buttons.insert(button);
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
                    self.session_mut().pressed_buttons.remove(&button);
                },
                PointerEventKind::Axis {
                    horizontal,
                    vertical,
                    source,
                } => {
                    debug!(
                        "axis event: horizontal {horizontal:?}, vertical {vertical:?}, source {source:?}"
                    );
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

    #[instrument(
        skip(self, keycode, state),
        fields(keycode = "<redacted>", state = "<redacted>"),
        level = "debug"
    )]
    fn set_key_state(&mut self, keycode: u32, state: KeyState, serial: Serial) -> Result<()> {
        let keyboard = self.seat.get_keyboard().location(loc!())?;

        if args::get_log_priv_data() {
            debug!("sending key input: code {keycode:?}, state {state:?}");
        }

        fn filter(
            _: &mut WprsServerState,
            modifiers_state: &ModifiersState,
            keysym: KeysymHandle,
        ) -> FilterResult<()> {
            if args::get_log_priv_data() {
                debug!("modifiers_state {modifiers_state:?}, keysym {keysym:?}");
            }
            FilterResult::Forward
        }

        // our keycode is getting offset by 8 for reasons
        // see https://github.com/Smithay/smithay/pull/1536
        let x11_keycode = (keycode + 8).into();
        let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
        match state {
            KeyState::Pressed => {
                keyboard.input::<(), _>(
                    self,
                    x11_keycode,
                    SmithayKeyState::Pressed,
                    serial,
                    time,
                    filter,
                );
                self.session_mut().pressed_keys.insert(keycode);
            },
            KeyState::Released => {
                keyboard.input::<(), _>(
                    self,
                    x11_keycode,
                    SmithayKeyState::Released,
                    serial,
                    time,
                    filter,
                );
                self.session_mut().pressed_keys.remove(&keycode);
            },
            KeyState::Repeated => {
                // Map repeated to released + pressed since Smithay keystates
                // don't support repetition.
                keyboard.input::<(), _>(
                    self,
                    x11_keycode,
                    SmithayKeyState::Released,
                    serial,
                    time,
                    filter,
                );
                keyboard.input::<(), _>(
                    self,
                    x11_keycode,
                    SmithayKeyState::Pressed,
                    serial,
                    time,
                    filter,
                );
            },
        }

        Ok(())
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
                // see linux/input-event-codes.h for keycodes
                let modifier_keycodes = HashSet::from([
                    /* KEY_LEFTCTRL */ 29, /* KEY_RIGHTCTRL */ 97,
                    /* KEY_LEFTALT */ 56, /* KEY_RIGHTALT */ 100,
                    /* KEY_LEFTMETA	*/ 125, /* KEY_RIGHTMETA */ 126,
                    /* KEY_LEFTSHIFT */ 42, /* KEY_RIGHTSHIFT */ 54,
                ]);

                // We simulate keycodes before focusing since that is what a normal wayland application would see.
                // Process modifier keys first so that they apply to other held keys.
                let mut delayed_keycodes = Vec::new();
                for keycode in keycodes {
                    if modifier_keycodes.contains(&keycode) {
                        self.set_key_state(
                            keycode,
                            KeyState::Pressed,
                            SERIAL_COUNTER.next_serial(),
                        )
                        .location(loc!())?;
                    } else {
                        delayed_keycodes.push(keycode);
                    }
                }
                for keycode in delayed_keycodes {
                    self.set_key_state(keycode, KeyState::Pressed, SERIAL_COUNTER.next_serial())
                        .location(loc!())?;
                }

                let serial = self.session_mut().serial_map.insert(serial);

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

                debug!("setting keyboard focus to surface {surface:?}");
                keyboard.set_focus(self, Some(surface), serial);
                data_device::set_data_device_focus(&self.dh, &self.seat, Some(client.clone()));
                primary_selection::set_primary_focus(&self.dh, &self.seat, Some(client));
            },
            KeyboardEvent::Leave { serial } => {
                let serial = self.session_mut().serial_map.insert(serial);
                keyboard.set_focus(self, None, serial);
                data_device::set_data_device_focus(&self.dh, &self.seat, None);
                primary_selection::set_primary_focus(&self.dh, &self.seat, None);

                let pressed_keys: Vec<u32> =
                    self.session_mut().pressed_keys.iter().copied().collect();
                for keycode in pressed_keys {
                    self.set_key_state(keycode, KeyState::Released, SERIAL_COUNTER.next_serial())
                        .location(loc!())?;
                }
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
                RepeatInfo::Disable => {},
            },
            KeyboardEvent::Keymap(keymap) => keyboard
                .set_keymap_from_string(self, keymap)
                .location(loc!())?,
            KeyboardEvent::Modifiers {
                modifier_state,
                layout_index,
            } => {
                keyboard.with_xkb_state(self, |mut context: XkbContext| {
                    context.set_layout(Layout(layout_index));
                });

                // see linux/input-event-codes.h for keycodes
                let mod_state = keyboard.modifier_state();
                for (new_modifier, current_modifier, keycode) in [
                    (
                        modifier_state.caps_lock,
                        mod_state.caps_lock,
                        /* KEY_CAPSLOCK */ 58,
                    ),
                    (
                        modifier_state.num_lock,
                        mod_state.num_lock,
                        /* KEY_NUMLOCK */ 69,
                    ),
                ] {
                    if new_modifier != current_modifier {
                        self.set_key_state(
                            keycode,
                            KeyState::Pressed,
                            SERIAL_COUNTER.next_serial(),
                        )
                        .location(loc!())?;
                        self.set_key_state(
                            keycode,
                            KeyState::Released,
                            SERIAL_COUNTER.next_serial(),
                        )
                        .location(loc!())?;
                    }
                }
            },
        }

        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_toplevel_configure(&self, configure: &ToplevelConfigure) -> Result<()> {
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
            surface.with_pending_state(|ref mut state| {
                state.size = size;
                state.bounds = bounds;
                state.states = configure.state.into_smithay();
                // TODO: probably set this, see also other TODO related to
                // fullscreen output.
                state.fullscreen_output = None;
                state.decoration_mode = Some(configure.decoration_mode.into_smithay());
            });
            surface.send_configure();
            debug!("sent configure to surface {surface:?}");
        }

        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_toplevel(&mut self, toplevel: ToplevelEvent) -> Result<()> {
        let surface_id = match &toplevel {
            ToplevelEvent::Configure(configure) => configure.surface_id,
            ToplevelEvent::Close(close) => close.surface_id,
        };
        // Drop stale in-flight host events targeting an uncommitted
        // `xdg_toplevel` (for example, before initial commit on a reused
        // `wl_surface`).
        if !self.session_mut().is_surface_committed(surface_id) {
            return Ok(());
        }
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
            PopupConfigureKind::Reposition { .. } => {
                surface.with_pending_state(|state| {
                    state.geometry = geometry;
                });
                surface.send_configure().log_and_ignore(loc!());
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
        }
        Ok(())
    }

    fn for_each_mapped_surface(&self, mut f: impl FnMut(&WlSurface, &mut SurfaceState)) {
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
                f(&surface, &mut tracked.state);
            });
        }
    }

    fn remove_output_from_surfaces(&self, output_id: u32, output: Option<&Output>) {
        self.for_each_mapped_surface(|surface, surface_state| {
            if let Some(output) = output {
                output.leave(surface);
            }
            surface_state.output_ids.retain(|id| *id != output_id);
        });
    }

    fn enter_surfaces_on_output(&self, output_id: u32, output: &Output) {
        self.for_each_mapped_surface(|surface, surface_state| {
            if surface_state.output_ids.contains(&output_id) {
                output.enter(surface);
            }
        });
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_output(&mut self, output_event: OutputEvent) -> Result<()> {
        match output_event {
            OutputEvent::New(output) => {
                let output_id = output.id;
                let (local_output, _) = self.outputs.entry(output_id).or_insert_with_key(|id| {
                    let new_output = Output::new(
                        format!(
                            "{}_{}",
                            id,
                            output.name.clone().unwrap_or("None".to_string())
                        ),
                        PhysicalProperties {
                            size: output.physical_size.into_smithay(),
                            subpixel: output.subpixel.into_smithay(),
                            make: output.make.clone(),
                            model: output.model.clone(),
                            serial_number: String::new(),
                        },
                    );
                    let global_id = new_output.create_global::<Self>(&self.dh);
                    (new_output, global_id)
                });

                compositor_utils::update_output(local_output, output);
                let local_output = local_output.clone();
                // Host compositors with `zxdg_output_v1` can emit `wl_surface.enter`
                // (`OutputsChanged`) before `zxdg_output_v1.done` unblocks `OutputEvent::New`.
                self.enter_surfaces_on_output(output_id, &local_output);
            },
            OutputEvent::Update(output) => {
                let (local_output, _) = match self.outputs.entry(output.id) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(_) => {
                        warn!("update to unknown display {:?}", output.id);
                        return Ok(());
                    },
                };

                compositor_utils::update_output(local_output, output);
            },
            OutputEvent::Destroy(output) => {
                let removed = self.outputs.remove(&output.id);
                // Always prune `output.id` even if `Destroy` arrives before
                // `zxdg_output_v1.done` unblocked `OutputEvent::New`.
                self.remove_output_from_surfaces(
                    output.id,
                    removed.as_ref().map(|(local_output, _)| local_output),
                );
                if let Some((_, global_id)) = removed {
                    self.dh.remove_global::<Self>(global_id);
                }
            },
        };

        Ok(())
    }

    pub(crate) fn end_session(&mut self) {
        let Some(mut session) = self.session.take() else {
            return;
        };
        if let Some(source) = session.dnd_source.take() {
            source.cancel();
        }
        let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
        if let Some(keyboard) = self.seat.get_keyboard() {
            for keycode in mem::take(&mut session.pressed_keys) {
                let x11_keycode = (keycode + 8).into();
                keyboard.input::<(), _>(
                    self,
                    x11_keycode,
                    SmithayKeyState::Released,
                    SERIAL_COUNTER.next_serial(),
                    time,
                    |_, _, _| FilterResult::Forward,
                );
            }
        }
        if let Some(pointer) = self.seat.get_pointer() {
            for button in mem::take(&mut session.pressed_buttons) {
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
            pointer.frame(self);
        }
        // Dropping `session` closes any pending transfer pipes and discards all
        // remaining per-session state (`surfaces`, `serial_map`).
    }

    fn sync_surface_tree(&mut self, root: &WlSurface) {
        // Collect the tree first so `get_parent` and `get_surface_z_order`
        // never re-lock `PrivateSurfaceData` while `with_surface_tree_downward`
        // holds ancestor mutexes. Collect in `post_filter` rather than the
        // Z-order callback so all descendants (both `place_above` and
        // `place_below`) are emitted strictly before their parent, and skip
        // dead surfaces in the loop below because `post_filter` still runs on
        // a dead root after `PrivateSurfaceData::cleanup` drains `children`.
        let mut surfaces = Vec::new();
        compositor::with_surface_tree_downward(
            root,
            (),
            |_, _, _| TraversalAction::DoChildren(()),
            |_, _, _| {},
            |surface, _, _| {
                surfaces.push(surface.clone());
                true
            },
        );
        for surface in &surfaces {
            if !surface.is_alive() || is_client_disconnected(surface) {
                continue;
            }
            // Skip uncommitted surfaces before querying `get_parent` or
            // `get_surface_z_order` so we do not mint `WlSurfaceId`s on
            // unexposed descendants (which `CompositorHandler::destroyed`
            // treats as wire-exposed placeholders).
            let has_committed = compositor::with_states(surface, |surface_data| {
                surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .is_some_and(|locked| locked.0.lock().unwrap().has_committed)
            });
            if !has_committed {
                continue;
            }
            let parent_id = compositor::get_parent(surface)
                .as_ref()
                .map(WlSurfaceId::from_surface);
            let sync = parent_id.is_some() && compositor::is_sync_subsurface(surface);
            let z_ordered_children = get_surface_z_order(surface);
            compositor::with_states(surface, |surface_data| {
                let locked_state = surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .expect("LockedSurfaceState checked above");
                let mut tracked = locked_state.0.lock().unwrap();
                let surface_state = &mut tracked.state;
                sync_subsurface_role(
                    surface_state,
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
                surface_state.z_ordered_children = z_ordered_children;

                let mut surface_state_to_send = surface_state.clone_without_buffer();
                let raw_buffer_to_send =
                    matches!(surface_state.buffer, Some(BufferAssignment::New(_))).then(|| {
                        surface_state_to_send
                            .update_with_external_buffer(&surface_state.buffer)
                            .unwrap()
                    });
                let client_surface = surface_state.client_surface();
                let surface_id = surface_state.id;
                if surface_state.buffer.is_some() {
                    tracked.dirty = false;
                }
                drop(tracked);

                if let Some(raw_buffer_to_send) = raw_buffer_to_send {
                    self.serializer
                        .writer()
                        .send(SendType::RawBuffer(raw_buffer_to_send));
                }

                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Surface(SurfaceRequest {
                        surface: client_surface,
                        payload: SurfaceRequestPayload::Commit(surface_state_to_send),
                    })));
                self.session_mut().mark_surface_committed(surface_id);
            });
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_connect(&mut self) -> Result<()> {
        let old_outputs: Vec<_> = self.outputs.drain().collect();
        // Clear all previous-session `output_ids` unconditionally (including IDs
        // recorded by `OutputsChanged` before `OutputEvent::New` arrived).
        self.for_each_mapped_surface(|surface, surface_state| {
            for (_, (local_output, _)) in &old_outputs {
                local_output.leave(surface);
            }
            surface_state.output_ids.clear();
        });
        for (_, (_, global_id)) in old_outputs {
            self.dh.remove_global::<Self>(global_id);
        }
        self.end_session();
        self.session = Some(ClientSession::new());
        self.serializer.set_other_end_connected(true);

        self.serializer
            .writer()
            .send(SendType::Object(Request::Capabilities(Capabilities {
                xwayland: self.xwayland_enabled,
            })));

        let roots: Vec<WlSurface> = self
            .xdg_shell_state
            .toplevel_surfaces()
            .iter()
            .filter(|surface| surface.alive())
            .map(|surface| surface.wl_surface().clone())
            .chain(
                self.xdg_shell_state
                    .popup_surfaces()
                    .iter()
                    .filter(|surface| surface.alive())
                    .map(|surface| surface.wl_surface().clone()),
            )
            .collect();
        for root in &roots {
            self.sync_surface_tree(root);
        }

        Ok(())
    }

    #[allow(clippy::verbose_file_reads)]
    #[instrument(skip_all, level = "debug")]
    fn handle_data_event(&mut self, data_event: DataEvent) -> Result<()> {
        match data_event {
            DataEvent::SourceEvent(DataSourceEvent::DnDMimeTypeAcceptedByDestination(
                mime_type,
            )) => {
                if let Some(source) = &self.session_mut().dnd_source {
                    source.accepted(mime_type);
                }
            },
            DataEvent::SourceEvent(DataSourceEvent::MimeTypeSendRequestedByDestination(
                source,
                mime,
            )) => {
                let (recv_fd, send_fd) = unistd::pipe2(OFlag::O_CLOEXEC).location(loc!())?; // TODO: handle error
                let mut f = File::from(recv_fd);

                {
                    let writer = self.serializer.writer().into_inner();
                    // The data source application will write to the other end
                    // of read_pipe at its convenience and then close the file
                    // descriptor, so spawn off a thread to perform that read
                    // and send the data to the client whenever the read is
                    // completed. The thread will then terminate
                    thread::spawn(move || {
                        debug!("in receive read thread");
                        let mut buf = Vec::new();
                        let bytes_read = f.read_to_end(&mut buf);
                        debug!("read selection ({bytes_read:?} bytes): {buf:?}");
                        writer
                            .send(SendType::Object(Request::Data(DataRequest::TransferData(
                                source,
                                DataToTransfer(buf),
                            ))))
                            // This should be infallible, writer is an
                            // InfallibleWriter, but we can't prove that to the
                            // compiler for thread lifetime reasons.
                            .unwrap();
                    });
                }

                match source {
                    DataSource::Selection => {
                        data_device::request_data_device_client_selection(
                            &self.seat, mime, send_fd,
                        )
                        .location(loc!())?;
                    },
                    DataSource::Primary => {
                        primary_selection::request_primary_client_selection(
                            &self.seat, mime, send_fd,
                        )
                        .location(loc!())?;
                    },
                    DataSource::DnD => {
                        self.session_mut()
                            .dnd_source
                            .as_ref()
                            .location(loc!())?
                            .send(&mime, send_fd);
                    },
                }
            },
            DataEvent::SourceEvent(DataSourceEvent::DnDActionSelected(action)) => {
                if let Some(source) = &self.session_mut().dnd_source {
                    let action = match action {
                        0 => SmithayDndAction::None,
                        1 => SmithayDndAction::Copy,
                        2 => SmithayDndAction::Move,
                        4 => SmithayDndAction::Ask,
                        _ => {
                            return Err(anyhow!("invalid dnd source action {action}"))
                                .location(loc!());
                        },
                    };
                    source.choose_action(action);
                }
            },
            DataEvent::SourceEvent(DataSourceEvent::DnDDropPerformed) => {
                if let Some(source) = &self.session_mut().dnd_source {
                    source.drop_performed();
                }
            },
            DataEvent::SourceEvent(
                DataSourceEvent::DnDFinished | DataSourceEvent::DnDCancelled,
            ) => {
                if let Some(source) = self.session_mut().dnd_source.take() {
                    if data_event == DataEvent::SourceEvent(DataSourceEvent::DnDFinished) {
                        source.finished();
                    } else {
                        source.cancel();
                    }

                    let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
                    let pointer = self.seat.get_pointer().location(loc!())?;

                    // unfocus window so we don't re-enter it while releasing buttons
                    pointer.motion(
                        self,
                        None,
                        &MotionEvent {
                            location: (0.0, 0.0).into(),
                            serial: 0.into(), // unused
                            time,
                        },
                    );
                    let pressed_buttons: HashSet<u32> =
                        mem::take(&mut self.session_mut().pressed_buttons);
                    for button in pressed_buttons {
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
                }
            },
            // TODO: remove? after taking another pass at data device code.
            // DestinationEvent(DnDActionsOfferedBySource(_)) => {
            //     // handled by start_dnd
            // },
            DataEvent::DestinationEvent(DataDestinationEvent::DnDActionSelected(_action)) => {
                // TODO: remove? after taking another pass at data device code.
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

                let serial = self.session_mut().serial_map.insert(drag_enter.serial);
                let pointer = self.seat.get_pointer().location(loc!())?;
                let grab = DndGrab::new(
                    Some((surface, (0 as f64, 0 as f64).into())),
                    0,
                    drag_enter.loc.into(),
                );
                pointer.set_grab(self, grab, serial, Focus::Keep);
                let drag_start_data = pointer.grab_start_data().location(loc!())?;
                debug!("DRAG GRAB: pointer.grab_start_data {:?}", drag_start_data);

                let mut metadata = SourceMetadata {
                    mime_types: drag_enter.mime_types,
                    ..Default::default()
                };
                if drag_enter.source_actions & 1 != 0 {
                    metadata.dnd_actions.push(SmithayDndAction::Copy);
                }
                if drag_enter.source_actions & 2 != 0 {
                    metadata.dnd_actions.push(SmithayDndAction::Move);
                }
                if drag_enter.source_actions & 4 != 0 {
                    metadata.dnd_actions.push(SmithayDndAction::Ask);
                }
                let source = RemoteDndSource {
                    metadata,
                    writer: self.serializer.writer().into_inner(),
                    dnd_pipe: self.session_mut().dnd_pipe.clone(),
                };
                let dnd_grab =
                    DnDGrab::new_pointer(&self.dh, drag_start_data, source, self.seat.clone());
                pointer.set_grab(self, dnd_grab, serial, Focus::Keep);
            },
            DataEvent::DestinationEvent(DataDestinationEvent::DnDLeave) => {
                let pointer = self.seat.get_pointer().location(loc!())?;
                debug!("drag leave");
                if let Some(_grab_start_data) = pointer.grab_start_data() {
                    pointer.motion(
                        self,
                        None,
                        &MotionEvent {
                            location: (0.0, 0.0).into(),
                            serial: 0.into(), // unused
                            time: InputTime::from_millis(
                                self.start_time.elapsed().as_millis() as u32
                            ),
                        },
                    );
                }
            },
            DataEvent::DestinationEvent(DataDestinationEvent::DnDMotion(drag_motion)) => {
                let pointer = self.seat.get_pointer().location(loc!())?;
                debug!("drag moved to {:?}", drag_motion);
                if let Some(grab_start_data) = pointer.grab_start_data() {
                    pointer.motion(
                        self,
                        Some((
                            grab_start_data.focus.location(loc!())?.0,
                            (0 as f64, 0 as f64).into(),
                        )),
                        &MotionEvent {
                            location: drag_motion.into_smithay(),
                            serial: 0.into(), // unused
                            time: InputTime::from_millis(
                                self.start_time.elapsed().as_millis() as u32
                            ),
                        },
                    );
                }
            },
            DataEvent::DestinationEvent(DataDestinationEvent::DnDDrop) => {
                let pointer = self.seat.get_pointer().location(loc!())?;
                debug!("drag dropped");
                let serial = SERIAL_COUNTER.next_serial();
                let time = InputTime::from_millis(self.start_time.elapsed().as_millis() as u32);
                pointer.unset_grab(self, serial, time);
                pointer.button(
                    self,
                    &ButtonEvent {
                        time,
                        button: 0,
                        serial,
                        state: ButtonState::Released,
                    },
                );
            },
            DataEvent::DestinationEvent(DataDestinationEvent::SelectionSet(source, metadata)) => {
                match source {
                    DataSource::Selection => data_device::set_data_device_selection(
                        &self.dh,
                        &self.seat,
                        metadata.mime_types,
                        (),
                    ),
                    DataSource::Primary => primary_selection::set_primary_selection(
                        &self.dh,
                        &self.seat,
                        metadata.mime_types,
                        (),
                    ),
                    DataSource::DnD => {},
                };
            },
            DataEvent::TransferData(source, data) => {
                let session = self.session_mut();
                let fd = match source {
                    DataSource::Selection => session.selection_pipe.take().location(loc!())?,
                    DataSource::Primary => {
                        session.primary_selection_pipe.take().location(loc!())?
                    },
                    DataSource::DnD => session.dnd_pipe.lock().unwrap().take().location(loc!())?,
                };
                let mut f = File::from(fd);
                // If data is large, the write may block if the reader (the
                // application requesting the data) isn't reading it quickly
                // enough, so do the write in a separate thread to avoid
                // blocking the event loop. The thread will then terminate.
                thread::spawn(move || {
                    f.write_all(&data.0).log_and_ignore(loc!());
                });
            },
        }

        Ok(())
    }

    #[instrument(skip_all, level = "debug")]
    fn handle_surface_event(&mut self, surface_event: SurfaceEvent) -> Result<()> {
        let (_, _, surface) = self
            .object_client_surface_from_id(&surface_event.surface_id)
            .map_err(|err| match err {
                UnknownSurfaceErr::ObjectId(surface_id) => anyhow!(
                    "Ignoring {:?} event for unknown object {surface_id:?}",
                    surface_event.payload
                ),
                UnknownSurfaceErr::Client(object_id) => anyhow!(
                    "Ignoring {:?} event for unknown client {object_id:?}",
                    surface_event.payload
                ),
                UnknownSurfaceErr::Surface(client) => anyhow!(
                    "Ignoring {:?} event for unknown surface {client:?}",
                    surface_event.payload
                ),
            })
            .warn(loc!())?;

        match surface_event.payload {
            SurfaceEventPayload::OutputsChanged(outputs) => {
                compositor::with_states(&surface, |surface_data| {
                    let locked_state = surface_data
                        .data_map
                        .get::<LockedSurfaceState>()
                        .expect("surfaces in object_map have LockedSurfaceState");
                    let surface_state = &mut locked_state.0.lock().unwrap().state;

                    let new_ids: HashSet<u32> =
                        HashSet::from_iter(outputs.iter().map(|output| output.id));
                    let old_ids = HashSet::from_iter(surface_state.output_ids.iter().cloned());

                    compositor_utils::update_surface_outputs(&surface, &new_ids, &old_ids, |id| {
                        self.outputs.get(id).map(|(output, _)| output)
                    });

                    surface_state.output_ids = new_ids.iter().cloned().collect();
                });
            },
        }

        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    pub fn handle_event(&mut self, event: RecvType<Event>) {
        if !matches!(event, RecvType::Connected) && self.active_session().is_none() {
            if self.session.is_some() {
                self.end_session();
            }
            debug!("ignoring event with no active wprsc session: {event:?}");
            return;
        }

        match event {
            RecvType::Connected => self.handle_connect(),
            RecvType::Object(Event::Toplevel(toplevel)) => self.handle_toplevel(toplevel),
            RecvType::Object(Event::Popup(popup)) => self.handle_popup(popup),
            RecvType::Object(Event::KeyboardEvent(event)) => self.handle_keyboard_event(event),
            RecvType::Object(Event::PointerFrame(events)) => self.handle_pointer_frame(events),
            RecvType::Object(Event::Output(output_event)) => self.handle_output(output_event),
            RecvType::Object(Event::Data(data_event)) => self.handle_data_event(data_event),
            RecvType::Object(Event::Surface(surface_event)) => {
                self.handle_surface_event(surface_event)
            },
            RecvType::RawBuffer(_) => unreachable!(),
        }
        .log_and_ignore(loc!());
        // TODO: maybe send errors back to the client.
    }
}
