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

/// Handlers for events from Smithay.
use std::mem;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use crossbeam_channel::Sender;
use smithay::backend::renderer::utils::on_commit_buffer_handler;
use smithay::input::pointer::AxisFrame;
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
use smithay::input::pointer::GrabStartData;
use smithay::input::pointer::MotionEvent;
use smithay::input::pointer::PointerGrab;
use smithay::input::pointer::PointerInnerHandle;
use smithay::input::pointer::RelativeMotionEvent;
use smithay::input::Seat;
use smithay::input::SeatHandler;
use smithay::input::SeatState;
use smithay::input::dnd::DndAction as SmithayDndAction;
use smithay::input::dnd::DndGrabHandler;
use smithay::input::dnd::GrabType;
use smithay::input::dnd::Source as SmithayDndSource;
use smithay::input::dnd::SourceMetadata as SmithaySourceMetadata;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as XdgDecorationMode;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration::Mode as KdeDecorationMode;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration::OrgKdeKwinServerDecoration;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::protocol::wl_buffer;
use smithay::reexports::wayland_server::protocol::wl_data_device_manager::DndAction;
use smithay::reexports::wayland_server::protocol::wl_output;
use smithay::reexports::wayland_server::protocol::wl_seat;
use smithay::reexports::wayland_server::protocol::wl_shm;
use smithay::reexports::wayland_server::protocol::wl_surface;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum;
use smithay::utils::IsAlive;
use smithay::utils::Logical;
use smithay::utils::Point;
use smithay::utils::Serial;
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor;
use smithay::wayland::compositor::BufferAssignment as SmithayBufferAssignment;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::SubsurfaceCachedState;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::output::OutputHandler;
use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
use smithay::wayland::selection::data_device::DataDeviceHandler;
use smithay::wayland::selection::data_device::DataDeviceState;
use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
use smithay::wayland::selection::SelectionHandler;
use smithay::wayland::selection::SelectionSource;
use smithay::wayland::selection::SelectionTarget;
use smithay::wayland::selection::primary_selection::PrimarySelectionHandler;
use smithay::wayland::selection::primary_selection::PrimarySelectionState;
use smithay::wayland::shell::kde::decoration::KdeDecorationHandler;
use smithay::wayland::shell::kde::decoration::KdeDecorationState;
use smithay::wayland::shell::xdg::Configure;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::PositionerState;
use smithay::wayland::shell::xdg::SurfaceCachedState;
use smithay::wayland::shell::xdg::ToplevelSurface;
use smithay::wayland::shell::xdg::XdgShellHandler;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shell::xdg::XdgToplevelSurfaceData;
use smithay::wayland::shell::xdg::decoration::XdgDecorationHandler;
use smithay::wayland::shm::ShmHandler;
use smithay::wayland::shm::ShmState;
use smithay::wayland::viewporter::ViewportCachedState;

use crate::channel_utils::DiscardingSender;
use crate::compositor_utils;
use crate::prelude::*;
use crate::serialization;
use crate::serialization::wayland::BufferAssignment;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::CursorImage;
use crate::serialization::wayland::CursorImageStatus;
use crate::serialization::wayland::DataDestinationRequest;
use crate::serialization::wayland::DataRequest;
use crate::serialization::wayland::DataSource;
use crate::serialization::wayland::DataSourceRequest;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SourceMetadata;
use crate::serialization::wayland::SubSurfaceState;
use crate::serialization::wayland::SubsurfacePosition;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::Transform;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::DecorationMode;
use crate::serialization::xdg_shell::Move;
use crate::serialization::xdg_shell::PopupRequest;
use crate::serialization::xdg_shell::PopupRequestPayload;
use crate::serialization::xdg_shell::Resize;
use crate::serialization::xdg_shell::ToplevelRequest;
use crate::serialization::xdg_shell::ToplevelRequestPayload;
use crate::serialization::xdg_shell::XdgPopupState;
use crate::serialization::xdg_shell::XdgPositioner;
use crate::serialization::xdg_shell::XdgSurfaceState;
use crate::serialization::xdg_shell::XdgToplevelState;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::server::LockedSurfaceState;
use crate::server::WprsServerState;

impl BufferHandler for WprsServerState {
    #[instrument(skip(self), level = "debug")]
    fn buffer_destroyed(&mut self, buffer: &wl_buffer::WlBuffer) {}
}

impl WprsServerState {
    fn send_toplevel_request(&self, toplevel: &ToplevelSurface, payload: ToplevelRequestPayload) {
        let surface = toplevel.wl_surface();
        if !surface.is_alive() {
            return;
        }
        let Some(client) = surface.client() else {
            return;
        };
        self.serializer
            .writer()
            .send(SendType::Object(Request::Toplevel(ToplevelRequest {
                surface: ClientSurface {
                    client: serialization::ClientId::new(&client),
                    surface: WlSurfaceId::new(surface),
                },
                payload,
            })))
    }

    pub fn update_state_and_send_toplevel_request<F>(
        &mut self,
        surface: &ToplevelSurface,
        mut toplevel_state_mutator: F,
        payload_to_send: ToplevelRequestPayload,
    ) where
        F: FnMut(&mut XdgToplevelState),
    {
        // Skip dead surfaces: `new_toplevel` returns early without inserting
        // `LockedSurfaceState` when `surface` is already destroyed.
        if !surface.wl_surface().is_alive() {
            return;
        }

        // Changing maximized/fullscreen is not idempotent, and can be ignored be the compositor,
        // so we must send every request we receive.  However, in case we need to resync the client surface
        // (e.g. if the client reconnects or a toplevel request is sent before the initial commit)
        // we also keep track of the current state.
        compositor::with_states(surface.wl_surface(), |surface_data| {
            let locked_state = surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .expect("LockedSurfaceState inserted in new_toplevel");
            let surface_state = &mut locked_state.0.lock().unwrap();

            if let Some(Role::XdgToplevel(toplevel_state)) = &mut surface_state.role {
                toplevel_state_mutator(toplevel_state);
            }
        });

        self.send_toplevel_request(surface, payload_to_send);
    }
}

impl XdgShellHandler for WprsServerState {
    fn xdg_shell_state(&mut self) -> &mut XdgShellState {
        &mut self.xdg_shell_state
    }

    #[instrument(skip(self), level = "debug")]
    fn new_toplevel(&mut self, toplevel: ToplevelSurface) {
        log_and_return!(self.insert_surface(toplevel.wl_surface()));
        self.toplevel_surfaces
            .entry(toplevel.wl_surface().id())
            .or_insert_with(|| toplevel.clone());
        compositor::with_states(toplevel.wl_surface(), |surface_data| {
            let surface_state = &mut surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .unwrap()
                .0
                .lock()
                .unwrap();
            surface_state.role = Some(Role::XdgToplevel(Default::default()));
        });

        toplevel.with_pending_state(|state| {
            state.states.set(xdg_toplevel::State::Activated);
        });
        toplevel.send_configure();
    }

    #[instrument(skip(self), level = "debug")]
    fn toplevel_destroyed(&mut self, toplevel: ToplevelSurface) {
        let surface_obj_id = toplevel.wl_surface().id();
        if self
            .toplevel_surfaces
            .get(&surface_obj_id)
            .is_some_and(|existing| existing.xdg_toplevel() == toplevel.xdg_toplevel())
        {
            self.toplevel_surfaces.remove(&surface_obj_id);
            if let Some(remaining) = self
                .xdg_shell_state
                .toplevel_surfaces()
                .iter()
                .find(|t| t.wl_surface().id() == surface_obj_id)
                .cloned()
            {
                self.toplevel_surfaces.insert(surface_obj_id, remaining);
            }
        }
        // If `is_alive()` returns false, the surface was already destroyed and an
        // appropriate message was already sent (or `new_toplevel` returned early
        // without inserting `LockedSurfaceState`), so we don't need to worry
        // about destroying the toplevel.
        if toplevel.wl_surface().is_alive() {
            compositor::with_states(toplevel.wl_surface(), |surface_data| {
                surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .expect("LockedSurfaceState inserted in new_toplevel")
                    .0
                    .lock()
                    .unwrap()
                    .role = None;
            });

            self.send_toplevel_request(&toplevel, ToplevelRequestPayload::Destroyed);
        }
    }

    #[instrument(skip(self))]
    fn new_popup(&mut self, popup: PopupSurface, positioner: PositionerState) {
        log_and_return!(self.insert_surface(popup.wl_surface()));
        self.popup_surfaces
            .entry(popup.wl_surface().id())
            .or_insert_with(|| popup.clone());

        // Uses with_states internally and with_states is not reentrant.
        let popup_state = log_and_return!(XdgPopupState::new(&popup, &positioner));
        compositor::with_states(popup.wl_surface(), |surface_data| {
            let surface_state = &mut surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .unwrap()
                .0
                .lock()
                .unwrap();
            surface_state.role = Some(Role::XdgPopup(popup_state));
        });

        // TODO: this sometimes sends duplicate configures and causes "The popup
        // positioner is not reactive" errors, but without this popups break
        // completely.
        popup.send_configure().log_and_ignore(loc!());
    }

    #[instrument(skip(self), level = "debug")]
    fn popup_destroyed(&mut self, popup: PopupSurface) {
        let surface_obj_id = popup.wl_surface().id();
        if self
            .popup_surfaces
            .get(&surface_obj_id)
            .is_some_and(|existing| existing.xdg_popup() == popup.xdg_popup())
        {
            self.popup_surfaces.remove(&surface_obj_id);
            if let Some(remaining) = self
                .xdg_shell_state
                .popup_surfaces()
                .iter()
                .find(|p| p.wl_surface().id() == surface_obj_id)
                .cloned()
            {
                self.popup_surfaces.insert(surface_obj_id, remaining);
            }
        }
        // If `is_alive()` returns false, the surface was already destroyed and an
        // appropriate message was already sent (or `new_popup` returned early
        // without inserting `LockedSurfaceState`), so we don't need to worry
        // about destroying the popup.
        if popup.wl_surface().is_alive()
            && let Some(client) = popup.wl_surface().client()
        {
            // Uses with_states internally and with_states is not reentrant.
            compositor::with_states(popup.wl_surface(), |surface_data| {
                surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .expect("LockedSurfaceState inserted in new_popup")
                    .0
                    .lock()
                    .unwrap()
                    .role = None;
            });

            self.serializer
                .writer()
                .send(SendType::Object(Request::Popup(PopupRequest {
                    surface: ClientSurface {
                        client: serialization::ClientId::new(&client),
                        surface: WlSurfaceId::new(popup.wl_surface()),
                    },
                    payload: PopupRequestPayload::Destroyed,
                })));
        }
    }

    fn grab(&mut self, _surface: PopupSurface, _seat: wl_seat::WlSeat, _serial: Serial) {
        // TODO: this works in sway but breaks popups in mutter
        // "This means it requests to be sent a popup_done event when the pointer leaves the grab area.", do we need to do something here?
        // maybe mutter is denying the grab? maybe because we're passing 0 as the serial?

        // let mut surface_state = self
        //     .surfaces
        //     .get_mut(&serialization::wayland::WlSurfaceId::new(surface.wl_surface()))
        //     .unwrap();
        // surface_state.xdg_popup().unwrap().grab_requested = true;
    }

    fn ack_configure(&mut self, _surface: wl_surface::WlSurface, _configure: Configure) {}

    fn maximize_request(&mut self, surface: ToplevelSurface) {
        self.update_state_and_send_toplevel_request(
            &surface,
            |toplevel_state| toplevel_state.maximized = Some(true),
            ToplevelRequestPayload::SetMaximized,
        );
    }

    fn unmaximize_request(&mut self, surface: ToplevelSurface) {
        self.update_state_and_send_toplevel_request(
            &surface,
            |toplevel_state| toplevel_state.maximized = Some(false),
            ToplevelRequestPayload::UnsetMaximized,
        );
    }

    fn fullscreen_request(
        &mut self,
        surface: ToplevelSurface,
        _output: Option<wl_output::WlOutput>,
    ) {
        // TODO: do anything with output? Probably not, but also depends on how
        // exactly we handle output enter/exit events and updating outputs
        // between client reconnections.
        self.update_state_and_send_toplevel_request(
            &surface,
            |toplevel_state| toplevel_state.fullscreen = Some(true),
            ToplevelRequestPayload::SetFullscreen,
        );
    }

    fn unfullscreen_request(&mut self, surface: ToplevelSurface) {
        self.update_state_and_send_toplevel_request(
            &surface,
            |toplevel_state| toplevel_state.fullscreen = Some(false),
            ToplevelRequestPayload::UnsetFullscreen,
        );
    }

    fn minimize_request(&mut self, surface: ToplevelSurface) {
        self.send_toplevel_request(&surface, ToplevelRequestPayload::SetMinimized);
    }

    fn move_request(&mut self, surface: ToplevelSurface, _seat: wl_seat::WlSeat, serial: Serial) {
        let Some(client_serial) = self
            .session
            .as_ref()
            .and_then(|session| session.serial_map.get(serial))
        else {
            warn!("Received move request with unknown serial {serial:?}.");
            return;
        };

        self.send_toplevel_request(
            &surface,
            ToplevelRequestPayload::Move(Move {
                serial: client_serial,
            }),
        );
    }

    fn resize_request(
        &mut self,
        surface: ToplevelSurface,
        _seat: wl_seat::WlSeat,
        serial: Serial,
        edges: xdg_toplevel::ResizeEdge,
    ) {
        let Some(client_serial) = self
            .session
            .as_ref()
            .and_then(|session| session.serial_map.get(serial))
        else {
            warn!("Received resize request with unknown serial {serial:?}.");
            return;
        };

        self.send_toplevel_request(
            &surface,
            ToplevelRequestPayload::Resize(Resize {
                serial: client_serial,
                edge: edges.into(),
            }),
        );
    }

    fn reposition_request(&mut self, popup: PopupSurface, positioner: PositionerState, token: u32) {
        let surface = popup.wl_surface();
        if !surface.is_alive() {
            return;
        }

        popup.send_repositioned(token);

        let xdg_positioner = XdgPositioner::new(&positioner);
        compositor::with_states(surface, |surface_data| {
            let locked_state = surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .expect("LockedSurfaceState inserted in new_popup");
            let surface_state = &mut locked_state.0.lock().unwrap();

            if let Some(Role::XdgPopup(popup_state)) = &mut surface_state.role {
                popup_state.positioner = xdg_positioner;
            } else {
                error!("reposition called on surface that wasn't a popup");
                return;
            }

            let surface_state_to_send = surface_state.clone_without_buffer();
            let surface = surface_state_to_send.client_surface();
            self.serializer
                .writer()
                .send(SendType::Object(Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(surface_state_to_send),
                })));
        });
    }

    // TODO: show_window_menu
}

impl SelectionHandler for WprsServerState {
    type SelectionUserData = ();

    #[instrument(skip(self, _seat), level = "debug")]
    fn new_selection(
        &mut self,
        ty: SelectionTarget,
        source: Option<SelectionSource>,
        _seat: Seat<Self>,
    ) {
        if let Some(source) = source {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                    DataSourceRequest::SetSelection(
                        match ty {
                            SelectionTarget::Clipboard => DataSource::Selection,
                            SelectionTarget::Primary => DataSource::Primary,
                        },
                        SourceMetadata::from_mime_types(source.mime_types()),
                    ),
                ))));
        }
    }

    #[instrument(skip(self, fd, _seat, _user_data), level = "debug")]
    fn send_selection(
        &mut self,
        ty: SelectionTarget,
        mime_type: String,
        fd: OwnedFd,
        _seat: Seat<Self>,
        _user_data: &Self::SelectionUserData,
    ) {
        let Some(session) = self.active_session_mut() else {
            return;
        };
        let data_source = match ty {
            SelectionTarget::Clipboard => {
                session.selection_pipe = Some(fd);

                DataSource::Selection
            },
            SelectionTarget::Primary => {
                session.primary_selection_pipe = Some(fd);

                DataSource::Primary
            },
        };

        self.serializer
            .writer()
            .send(SendType::Object(Request::Data(
                DataRequest::DestinationRequest(DataDestinationRequest::RequestDataTransfer(
                    data_source,
                    mime_type,
                )),
            )));
    }
}

impl DataDeviceHandler for WprsServerState {
    fn data_device_state(&mut self) -> &mut DataDeviceState {
        &mut self.data_device_state
    }
}

impl PrimarySelectionHandler for WprsServerState {
    fn primary_selection_state(&mut self) -> &mut PrimarySelectionState {
        &mut self.primary_selection_state
    }
}

impl DndGrabHandler for WprsServerState {}

impl WaylandDndGrabHandler for WprsServerState {
    #[instrument(skip(self, source, _seat, _serial, _type), level = "debug")]
    fn dnd_requested<S: SmithayDndSource>(
        &mut self,
        source: S,
        icon: Option<WlSurface>,
        _seat: Seat<Self>,
        _serial: Serial,
        _type: GrabType,
    ) {
        let Some(source_metadata) = source.metadata() else {
            source.cancel();
            return;
        };
        let Some(session) = self.active_session_mut() else {
            source.cancel();
            return;
        };
        debug!("START DRAG: {source_metadata:?}");
        session.dnd_source = Some(Arc::new(source));
        self.serializer
            .writer()
            .send(SendType::Object(Request::Data(DataRequest::SourceRequest(
                DataSourceRequest::StartDrag(
                    source_metadata.into(),
                    icon.as_ref()
                        .and_then(|surface| ClientSurface::new(surface).log(loc!()).ok()),
                ),
            ))));
    }
}

pub(crate) struct RemoteDndSource {
    pub(crate) metadata: SmithaySourceMetadata,
    pub(crate) writer: DiscardingSender<Sender<SendType<Request>>>,
    pub(crate) dnd_pipe: Arc<Mutex<Option<OwnedFd>>>,
}

impl IsAlive for RemoteDndSource {
    fn alive(&self) -> bool {
        true
    }
}

impl SmithayDndSource for RemoteDndSource {
    fn metadata(&self) -> Option<SmithaySourceMetadata> {
        Some(self.metadata.clone())
    }

    fn accepted(&self, mime_type: Option<String>) {
        let _ = self.writer.send(SendType::Object(Request::Data(
            DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType(mime_type)),
        )));
    }

    fn choose_action(&self, action: SmithayDndAction) {
        let wl_action = match action {
            SmithayDndAction::None => DndAction::None,
            SmithayDndAction::Copy => DndAction::Copy,
            SmithayDndAction::Move => DndAction::Move,
            SmithayDndAction::Ask => DndAction::Ask,
        };
        let _ = self.writer.send(SendType::Object(Request::Data(
            DataRequest::DestinationRequest(DataDestinationRequest::DnDSetDestinationActions(
                wl_action.into(),
            )),
        )));
    }

    fn send(&self, mime_type: &str, fd: OwnedFd) {
        *self.dnd_pipe.lock().unwrap() = Some(fd);
        let _ = self.writer.send(SendType::Object(Request::Data(
            DataRequest::DestinationRequest(DataDestinationRequest::RequestDataTransfer(
                DataSource::DnD,
                mime_type.to_owned(),
            )),
        )));
    }

    fn drop_performed(&self) {}

    fn cancel(&self) {}

    fn finished(&self) {
        let _ = self.writer.send(SendType::Object(Request::Data(
            DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish),
        )));
    }
}

impl CompositorHandler for WprsServerState {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client.get_data::<ClientState>().unwrap().compositor_state
    }

    #[instrument(skip(self), level = "debug")]
    fn commit(&mut self, surface: &WlSurface) {
        commit(surface, self).log_and_ignore(loc!());
    }
}

#[instrument(ret, level = "debug")]
pub fn get_child_positions(surface: &WlSurface) -> Vec<SubsurfacePosition> {
    compositor::get_children(surface)
        .iter()
        .map(|child| {
            compositor::with_states(child, |surface_data| SubsurfacePosition {
                id: WlSurfaceId::from_surface_data(surface_data),
                position: surface_data
                    .cached_state
                    .get::<SubsurfaceCachedState>()
                    .pending()
                    .location
                    .into(),
            })
        })
        .collect()
}

#[instrument(skip_all, level = "debug")]
pub fn commit(surface: &WlSurface, state: &mut WprsServerState) -> Result<()> {
    let surface_order = get_child_positions(surface);

    // TODO: https://github.com/Smithay/smithay/issues/538 - move into commit.
    let parent = compositor::get_parent(surface);
    let sync = parent.is_some() && compositor::is_sync_subsurface(surface);
    let parent_id = parent.as_ref().map(WlSurfaceId::new);
    let surface_id = WlSurfaceId::new(surface);

    // In the normal case Smithay's `Transaction::apply` commits synchronized
    // descendants before their desynchronized parent: each sync descendant
    // sends its buffer/Commit and marks `sync_tree`, and the desync parent
    // checks for dirty descendants here to force `Commit(parent)` so `wprsc`'s
    // `commit_sync_children` flushes them, clearing those marks only once
    // `commit_impl` actually sends. (Smithay 385347e8 can still apply a parent
    // first if it held a cached sync commit before `set_desync`, leaving the
    // child marked in `sync_tree` until the next parent commit.)
    let children_dirty = !sync
        && state
            .session
            .as_ref()
            .is_some_and(|session| session.sync_tree.has_dirty_descendants(surface));

    state.insert_surface(surface).location(loc!())?;
    let sent = compositor::with_states(surface, |surface_data| {
        commit_impl(
            surface,
            surface_data,
            state,
            sync,
            parent_id,
            surface_order,
            children_dirty,
        )
    })
    .location(loc!())?;
    if let Some(session) = state.session.as_mut() {
        if children_dirty && sent {
            session.sync_tree.clear_dirty_descendants(surface);
        }
        session
            .sync_tree
            .record_commit_outcome(surface_id, sync, sent);
    }
    on_commit_buffer_handler::<WprsServerState>(surface);
    Ok(())
}

// TODO: maybe make these methods on the relevant states

#[instrument(skip_all, level = "debug")]
pub fn set_regions(surface_attributes: &SurfaceAttributes, surface_state: &mut SurfaceState) {
    surface_state.input_region = surface_attributes.input_region.as_ref().map(Into::into);
    surface_state.opaque_region = surface_attributes.opaque_region.as_ref().map(Into::into);
}

#[instrument(skip_all, level = "debug")]
pub fn set_transformation(
    surface_attributes: &SurfaceAttributes,
    surface_state: &mut SurfaceState,
) {
    surface_state.buffer_scale = surface_attributes.buffer_scale;
    surface_state.buffer_transform = Some(surface_attributes.buffer_transform.into());
}

pub fn set_viewport_state(viewport_state: &ViewportCachedState, surface_state: &mut SurfaceState) {
    surface_state.viewport_state = Some(viewport_state.into());
}

#[instrument(skip_all, level = "debug")]
pub fn set_xdg_surface_attributes(surface_data: &SurfaceData, surface_state: &mut SurfaceState) {
    if surface_data.cached_state.has::<SurfaceCachedState>() {
        let mut guard = surface_data.cached_state.get::<SurfaceCachedState>();
        let surface_cached_state = guard.current();

        let xdg_surface_state = XdgSurfaceState {
            window_geometry: surface_cached_state
                .geometry
                .as_ref()
                .map(|geometry| (*geometry).into()),
            max_size: surface_cached_state.max_size.into(),
            min_size: surface_cached_state.min_size.into(),
        };
        surface_state.xdg_surface_state = Some(xdg_surface_state);
    }
}

#[instrument(skip_all, level = "debug")]
pub fn set_xdg_toplevel_attributes(
    surface_data: &SurfaceData,
    toplevel_state: &mut XdgToplevelState,
) -> Result<()> {
    let toplevel_attributes = surface_data
        .data_map
        .get::<XdgToplevelSurfaceData>()
        .location(loc!())?
        .lock()
        .unwrap();
    // Be careful about not moving objects out of
    // toplevel_attributes here.
    toplevel_state.parent = toplevel_attributes.parent.as_ref().map(WlSurfaceId::new);
    toplevel_state.title.clone_from(&toplevel_attributes.title);
    toplevel_state
        .app_id
        .clone_from(&toplevel_attributes.app_id);

    // toplevel_state.maximized = toplevel_attributes
    //     .current
    //     .states
    //     .contains(xdg_toplevel::State::Maximized);

    // match toplevel_attributes.current.decoration_mode {
    //     Some(
    // }

    // dbg!("TOPLEVEL ATTRIBUTES", &toplevel_attributes);
    Ok(())
}

#[allow(clippy::iter_with_drain)]
#[instrument(skip(state), level = "debug")]
pub fn commit_impl(
    surface: &WlSurface,
    surface_data: &SurfaceData,
    state: &mut WprsServerState,
    sync: bool,
    parent_id: Option<WlSurfaceId>,
    surface_order: Vec<SubsurfacePosition>,
    children_dirty: bool,
) -> Result<bool> {
    let surface_state = &mut surface_data
        .data_map
        .get::<LockedSurfaceState>()
        .location(loc!())?
        .0
        .lock()
        .unwrap();
    let prev_without_buffer = surface_state.clone_without_buffer();

    if matches!(surface_data.role, Some("subsurface")) && surface_state.role.is_none() {
        // TODO: figure out why some subsurfaces don't have parents. Probably a
        // race condition related to commits and other events.
        // let parent = parent.unwrap();  // every subsurface has a parent
        if let Some(parent_id) = parent_id {
            surface_state.role = Some(Role::SubSurface(SubSurfaceState::new(parent_id)));
        } else {
            debug!("NO PARENT FOR SUBSURFACE {:?}", surface_state)
        }
    }

    surface_state.z_ordered_children = surface_order;

    // TODO: get actual surface position, for now put it at the end
    surface_state.z_ordered_children.push(SubsurfacePosition {
        id: WlSurfaceId::from_surface_data(surface_data),
        position: (0, 0).into(),
    });

    let mut guard = surface_data.cached_state.get::<ViewportCachedState>();
    let viewport_state = guard.current();

    let mut guard = surface_data.cached_state.get::<SurfaceAttributes>();
    let surface_attributes = guard.current();
    let mut frame_callbacks = mem::take(&mut surface_attributes.frame_callbacks);

    if !frame_callbacks.is_empty() {
        let surface = surface.clone();
        state
            .lh
            .insert_source(
                Timer::from_duration(
                    state
                        .frame_interval
                        // "The server should give some time for the client to
                        // draw and commit after sending the frame callback
                        // events to let it hit the next output refresh."
                        .saturating_sub(Duration::from_millis(2)),
                ),
                move |_, _, state| {
                    if !surface.is_alive() {
                        return TimeoutAction::Drop;
                    }

                    if state.is_connected() {
                        // We can't use into_iter() because we can't move
                        // frame_callbacks because this is a FnMut. However, this
                        // works because this branch will only ever be taken once.
                        for callback in frame_callbacks.drain(..) {
                            debug!(
                                "Sending callback for surface {:?}: {:?}",
                                surface.id(),
                                callback.id()
                            );
                            callback.done(state.start_time.elapsed().as_millis() as u32);
                        }
                        TimeoutAction::Drop
                    } else {
                        TimeoutAction::ToDuration(state.frame_interval)
                    }
                },
            )
            .expect("timer registration should never fail");
    }

    set_regions(surface_attributes, surface_state);
    set_transformation(surface_attributes, surface_state);
    set_viewport_state(viewport_state, surface_state);
    set_xdg_surface_attributes(surface_data, surface_state);

    match &mut surface_state.role {
        Some(Role::Cursor(_)) => {},
        Some(Role::SubSurface(subsurface_state)) => {
            subsurface_state.sync = sync;
            subsurface_state.location = surface_data
                .cached_state
                .get::<SubsurfaceCachedState>()
                .pending()
                .location
                .into();
        },
        Some(Role::XdgToplevel(toplevel_state)) => {
            set_xdg_toplevel_attributes(surface_data, toplevel_state).location(loc!())?;
        },
        Some(Role::XdgPopup(_)) => {},
        None => {},
    }

    // This needs to be a clone_without_buffer, the extra copy of the buffer
    // data arc will cause a deadlock otherwise.
    let mut surface_state_to_send = surface_state.clone_without_buffer();

    // TODO: make a function and dedupe with compositor.rs.
    debug!("buffer assignment: {:?}", &surface_attributes.buffer);
    match &surface_attributes.buffer {
        Some(SmithayBufferAssignment::NewBuffer(buffer)) => {
            match compositor_utils::with_buffer_contents(buffer, |data, spec| {
                surface_state.set_buffer(&spec, data, &mut state.compressor)
            }) {
                Ok(Ok(())) => {},
                Ok(Err(err)) => {
                    buffer.post_error(wl_shm::Error::InvalidStride, err.root_cause().to_string());
                    buffer.release();
                    surface_attributes.buffer = None;
                    return Err(err).location(loc!());
                },
                Err(err) => {
                    surface_attributes.buffer = None;
                    return Err(err).location(loc!());
                },
            }

            let raw_buffer_to_send = surface_state_to_send
                .update_with_external_buffer(&surface_state.buffer)
                .location(loc!())?;

            state
                .serializer
                .writer()
                .send(SendType::RawBuffer(raw_buffer_to_send));
        },
        Some(SmithayBufferAssignment::Removed) => {
            surface_state.buffer = None;
            surface_state_to_send.buffer = Some(BufferAssignment::Removed);
        },
        None => {
            if (surface_state_to_send == prev_without_buffer) && !children_dirty {
                return Ok(false);
            }
        },
    }

    let buffer_size = surface_state
        .buffer
        .as_ref()
        .and_then(BufferAssignment::as_new)
        .map(|buffer| (buffer.metadata.width, buffer.metadata.height));
    let raw_damage = mem::take(&mut surface_attributes.damage);
    let damage = compositor_utils::damage_to_buffer_rects(
        &raw_damage,
        surface_state.buffer_scale,
        surface_state
            .buffer_transform
            .unwrap_or(Transform::Normal)
            .into(),
        surface_state.viewport_state.as_ref(),
        buffer_size,
    );
    surface_state_to_send.damage = Some(damage);

    let surface = surface_state_to_send.client_surface();
    state
        .serializer
        .writer()
        .send(SendType::Object(Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(surface_state_to_send),
        })));
    Ok(true)
}

impl ShmHandler for WprsServerState {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

impl SeatHandler for WprsServerState {
    type KeyboardFocus = WlSurface;
    type PointerFocus = WlSurface;
    type TouchFocus = WlSurface;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.seat_state
    }

    #[instrument(skip(self, _seat), level = "debug")]
    fn cursor_image(&mut self, _seat: &Seat<Self>, image: SmithayCursorImageStatus) {
        // TODO: move to a fn on serialization::CursorImaveStatus
        let cursor_image_status = {
            match image {
                SmithayCursorImageStatus::Hidden => CursorImageStatus::Hidden,
                SmithayCursorImageStatus::Surface(surface) => {
                    self.insert_surface(&surface).log_and_ignore(loc!());

                    let hotspot = compositor::with_states(&surface, |surface_data| {
                        let hotspot = surface_data
                            .data_map
                            .get::<CursorImageSurfaceData>()
                            .unwrap()
                            .lock()
                            .unwrap()
                            .hotspot;

                        let surface_state = &mut surface_data
                            .data_map
                            .get::<LockedSurfaceState>()
                            .unwrap()
                            .0
                            .lock()
                            .unwrap();
                        surface_state.role = Some(Role::Cursor(hotspot.into()));

                        hotspot
                    });

                    CursorImageStatus::Surface {
                        client_surface: log_and_return!(ClientSurface::new(&surface)),
                        hotspot: hotspot.into(),
                    }
                },
                SmithayCursorImageStatus::Named(name) => {
                    CursorImageStatus::Named(name.name().to_string())
                },
            }
        };

        // TODO: expose serial to this function, then remove last_enter_serial
        // on client.
        self.serializer
            .writer()
            .send(SendType::Object(Request::CursorImage(CursorImage {
                serial: 0,
                status: cursor_image_status,
            })));
    }
}

impl WprsServerState {
    fn set_decoration_mode(&self, surface: &WlSurface, mode: Option<DecorationMode>) {
        compositor::with_states(surface, |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return;
            };
            let surface_state = &mut locked_state.0.lock().unwrap();

            // even though the kde server decoration protocol can send decorations for any surface, only send them
            // for XdgTopLevel since that's what wprs currently expects
            if let Some(Role::XdgToplevel(toplevel_state)) = &mut surface_state.role {
                toplevel_state.decoration_mode = mode;
            }
        });
    }
}

impl XdgDecorationHandler for WprsServerState {
    #[instrument(skip(self), level = "debug")]
    fn new_decoration(&mut self, toplevel: ToplevelSurface) {}

    #[instrument(skip(self), level = "debug")]
    fn request_mode(&mut self, toplevel: ToplevelSurface, mode: XdgDecorationMode) {
        let mode: Option<DecorationMode> = mode.try_into().log(loc!()).ok();
        if mode.is_some() {
            self.set_decoration_mode(toplevel.wl_surface(), mode);
        };
    }

    #[instrument(skip(self), level = "debug")]
    fn unset_mode(&mut self, toplevel: ToplevelSurface) {
        self.set_decoration_mode(toplevel.wl_surface(), None);
    }

    #[instrument(skip(self), level = "debug")]
    fn decoration_destroyed(&mut self, toplevel: ToplevelSurface) {
        self.set_decoration_mode(toplevel.wl_surface(), Some(DecorationMode::Client));
    }
}

impl KdeDecorationHandler for WprsServerState {
    fn kde_decoration_state(&self) -> &KdeDecorationState {
        &self.kde_decoration_state
    }

    #[instrument(skip(self, _surface, _decoration), level = "debug")]
    fn new_decoration(&mut self, _surface: &WlSurface, _decoration: &OrgKdeKwinServerDecoration) {}

    #[instrument(skip(self, decoration), level = "debug")]
    fn request_mode(
        &mut self,
        surface: &WlSurface,
        decoration: &OrgKdeKwinServerDecoration,
        mode: WEnum<KdeDecorationMode>,
    ) {
        let mode = mode.into_result().log(loc!()).ok();
        if let Some(mode) = mode {
            decoration.mode(mode);
        }

        let mode: Option<DecorationMode> = mode.and_then(|m| m.try_into().log(loc!()).ok());
        if mode.is_some() {
            self.set_decoration_mode(surface, mode);
        };
    }

    #[instrument(skip(self, _decoration), level = "debug")]
    fn release(&mut self, _decoration: &OrgKdeKwinServerDecoration, surface: &WlSurface) {
        self.set_decoration_mode(surface, None);
    }
}

pub(crate) struct DndGrab {
    start_data: GrabStartData<WprsServerState>,
}

impl DndGrab {
    pub fn new(
        focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        button: u32,
        location: (f64, f64),
    ) -> Self {
        Self {
            start_data: GrabStartData {
                focus,
                button,
                location: location.into(),
            },
        }
    }
}

impl PointerGrab<WprsServerState> for DndGrab {
    fn start_data(&self) -> &GrabStartData<WprsServerState> {
        &self.start_data
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn motion(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        event: &MotionEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn relative_motion(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        focus: Option<(
            <WprsServerState as SeatHandler>::PointerFocus,
            Point<f64, Logical>,
        )>,
        event: &RelativeMotionEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn button(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &ButtonEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn axis(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        details: AxisFrame,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn frame(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_swipe_begin(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureSwipeBeginEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_swipe_update(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureSwipeUpdateEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_swipe_end(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureSwipeEndEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_pinch_begin(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GesturePinchBeginEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_pinch_update(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GesturePinchUpdateEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_pinch_end(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GesturePinchEndEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_hold_begin(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureHoldBeginEvent,
    ) {
    }

    #[instrument(skip(self, _data, _handle), level = "debug")]
    fn gesture_hold_end(
        &mut self,
        _data: &mut WprsServerState,
        _handle: &mut PointerInnerHandle<'_, WprsServerState>,
        event: &GestureHoldEndEvent,
    ) {
    }

    #[instrument(skip(self, _data), level = "debug")]
    fn unset(&mut self, _data: &mut WprsServerState) {}
}

pub struct ClientState {
    id: serialization::ClientId,
    compositor_state: CompositorClientState,
    pub writer: DiscardingSender<Sender<SendType<Request>>>,
}

impl ClientState {
    pub fn new(writer: DiscardingSender<Sender<SendType<Request>>>) -> Self {
        Self {
            id: serialization::ClientId::next(),
            compositor_state: CompositorClientState::default(),
            writer,
        }
    }

    pub fn id(&self) -> serialization::ClientId {
        self.id
    }
}

impl ClientData for ClientState {
    #[instrument(skip(self), fields(id = self.id.0), level = "debug")]
    fn initialized(&self, client_id: BackendClientId) {}

    #[instrument(skip(self), fields(id = self.id.0), level = "debug")]
    fn disconnected(&self, client_id: BackendClientId, reason: DisconnectReason) {
        self.writer
            .send(SendType::Object(Request::ClientDisconnected(self.id)))
            // This should be infallible, writer is an InfallibleWriter,
            // but we can't put an InfallibleWriter into ClientState
            // for ClientData trait API reasons.
            .unwrap();
    }
}

impl PointerConstraintsHandler for WprsServerState {}

impl OutputHandler for WprsServerState {}

smithay::delegate_dispatch2!(WprsServerState);

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io;
    use std::num::NonZeroU32;
    use std::os::fd::AsFd;
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use crossbeam_channel::Receiver;
    use nix::fcntl;
    use nix::fcntl::FcntlArg;
    use nix::fcntl::SealFlag;
    use nix::sys::memfd;
    use nix::sys::memfd::MFdFlags;
    use nix::unistd;
    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_protocols::xdg::shell::client::xdg_popup;
    use smithay::reexports::wayland_protocols::xdg::shell::client::xdg_positioner;
    use smithay::reexports::wayland_protocols::xdg::shell::client::xdg_surface;
    use smithay::reexports::wayland_protocols::xdg::shell::client::xdg_toplevel;
    use smithay::reexports::wayland_protocols::xdg::shell::client::xdg_wm_base;
    use smithay::reexports::wayland_protocols_misc::server_decoration::client::org_kde_kwin_server_decoration;
    use smithay::reexports::wayland_protocols_misc::server_decoration::client::org_kde_kwin_server_decoration_manager;
    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
    use smithay::wayland::compositor;
    use smithay::wayland::compositor::CompositorClientState;
    use smithay::wayland::compositor::CompositorHandler;
    use smithay::wayland::compositor::CompositorState;
    use smithay::wayland::shm::BufferAccessError;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::QueueHandle;
    use smithay_client_toolkit::reexports::client::backend::WaylandError;
    use smithay_client_toolkit::reexports::client::delegate_noop;
    use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_callback;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_output;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool;
    use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_subsurface;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface;
    use smithay_client_toolkit::shell::xdg::window::WindowConfigure;

    use super::*;
    use crate::serialization::ClientId as WireClientId;
    use crate::serialization::Event;
    use crate::serialization::RecvType;
    use crate::serialization::Serializer;
    use crate::serialization::wayland::Mode;
    use crate::serialization::wayland::Output;
    use crate::serialization::wayland::OutputEvent;
    use crate::serialization::wayland::OutputInfo;
    use crate::serialization::wayland::Subpixel;
    use crate::serialization::wayland::SurfaceEvent;
    use crate::serialization::wayland::SurfaceEventPayload;
    use crate::serialization::xdg_shell::PopupConfigure;
    use crate::serialization::xdg_shell::PopupConfigureKind;
    use crate::serialization::xdg_shell::PopupEvent;
    use crate::serialization::xdg_shell::ToplevelClose;
    use crate::serialization::xdg_shell::ToplevelConfigure;
    use crate::serialization::xdg_shell::ToplevelEvent;

    #[derive(Default)]
    struct ShmTestClient {
        compositor: Option<wl_compositor::WlCompositor>,
        shm: Option<wl_shm::WlShm>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for ShmTestClient {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
            event: wl_registry::Event,
            _: &(),
            _: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
            else {
                return;
            };
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "wl_shm" => {
                    state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for ShmTestClient {
        fn event(
            _: &mut Self,
            _: &wl_callback::WlCallback,
            event: wl_callback::Event,
            done: &Arc<AtomicBool>,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_callback::Event::Done { .. }) {
                done.store(true, Ordering::Release);
            }
        }
    }

    delegate_noop!(ShmTestClient: ignore wl_compositor::WlCompositor);
    delegate_noop!(ShmTestClient: ignore wl_surface::WlSurface);
    delegate_noop!(ShmTestClient: ignore wl_shm::WlShm);
    delegate_noop!(ShmTestClient: ignore wl_shm_pool::WlShmPool);
    delegate_noop!(ShmTestClient: ignore wl_buffer::WlBuffer);

    struct ConnectedShmClient {
        conn: Connection,
        queue: EventQueue<ShmTestClient>,
        qh: QueueHandle<ShmTestClient>,
        _registry: wl_registry::WlRegistry,
        data: ShmTestClient,
    }

    impl ConnectedShmClient {
        fn compositor(&self) -> &wl_compositor::WlCompositor {
            self.data.compositor.as_ref().unwrap()
        }

        fn shm(&self) -> &wl_shm::WlShm {
            self.data.shm.as_ref().unwrap()
        }
    }

    struct ShmTestHarness {
        display: Display<WprsServerState>,
        _event_loop: EventLoop<'static, WprsServerState>,
        state: WprsServerState,
        rx: Receiver<SendType<Request>>,
    }

    impl ShmTestHarness {
        fn new() -> Self {
            let display: Display<WprsServerState> = Display::new().unwrap();
            let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
            let (mut serializer, rx) = Serializer::new_test();
            serializer.set_other_end_connected(true);
            let state = WprsServerState::new(
                display.handle(),
                event_loop.handle(),
                serializer,
                true,
                Duration::from_millis(16),
                false,
            )
            .unwrap();
            Self {
                display,
                _event_loop: event_loop,
                state,
                rx,
            }
        }

        fn connect_client(&mut self) -> ConnectedShmClient {
            let (srv, cli) = UnixStream::pair().unwrap();
            let writer = self.state.serializer.writer().into_inner();
            self.display
                .handle()
                .insert_client(srv, Arc::new(ClientState::new(writer)))
                .unwrap();
            let conn = Connection::from_socket(cli).unwrap();
            let queue: EventQueue<ShmTestClient> = conn.new_event_queue();
            let qh = queue.handle();
            let registry = conn.display().get_registry(&qh, ());
            let mut connected = ConnectedShmClient {
                conn,
                queue,
                qh,
                _registry: registry,
                data: ShmTestClient::default(),
            };
            self.roundtrip(&mut connected);
            connected
        }

        fn pump_server(&mut self) {
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
        }

        fn roundtrip(&mut self, cli: &mut ConnectedShmClient) {
            let done = Arc::new(AtomicBool::new(false));
            let _cb = cli.conn.display().sync(&cli.qh, Arc::clone(&done));
            cli.conn.flush().unwrap();
            self.pump_server();
            for _ in 0..64 {
                if let Some(guard) = cli.conn.prepare_read() {
                    match guard.read() {
                        Ok(_) => {},
                        Err(WaylandError::Io(err)) if err.kind() == io::ErrorKind::WouldBlock => {},
                        Err(err) => panic!("Wayland read failed during roundtrip: {err}."),
                    }
                }
                cli.queue.dispatch_pending(&mut cli.data).unwrap();
                self.pump_server();
                if done.load(Ordering::Acquire) {
                    return;
                }
            }
            panic!("Roundtrip did not complete within 64 iterations.");
        }

        fn sole_surface(&self) -> WlSurface {
            assert_eq!(self.state.object_map.len(), 1);
            let obj_id = self.state.object_map.values().next().unwrap().clone();
            WlSurface::from_id(&self.display.handle(), obj_id).unwrap()
        }
    }

    fn create_memfd(size: usize, allow_sealing: bool) -> OwnedFd {
        let mut flags = MFdFlags::MFD_CLOEXEC;
        if allow_sealing {
            flags |= MFdFlags::MFD_ALLOW_SEALING;
        }
        let fd = memfd::memfd_create(c"wprs-shm-test", flags).unwrap();
        unistd::ftruncate(&fd, size as i64).unwrap();
        fd
    }

    struct MiniServer {
        compositor_state: CompositorState,
        committed: Vec<(WireClientId, WlSurfaceId, u32)>,
    }

    impl CompositorHandler for MiniServer {
        fn compositor_state(&mut self) -> &mut CompositorState {
            &mut self.compositor_state
        }

        fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
            &client.get_data::<ClientState>().unwrap().compositor_state
        }

        fn commit(&mut self, surface: &ServerWlSurface) {
            let cs = ClientSurface::new(surface).unwrap();
            let data_id = compositor::with_states(surface, WlSurfaceId::from_surface_data);
            assert_eq!(data_id, cs.surface);
            self.committed
                .push((cs.client, cs.surface, surface.id().protocol_id()));
        }
    }

    smithay::delegate_dispatch2!(MiniServer);

    #[derive(Default)]
    struct MiniClient {
        compositor: Option<wl_compositor::WlCompositor>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for MiniClient {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
            event: wl_registry::Event,
            _: &(),
            _: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
                && interface == "wl_compositor"
            {
                state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for MiniClient {
        fn event(
            _: &mut Self,
            _: &wl_callback::WlCallback,
            event: wl_callback::Event,
            done: &Arc<AtomicBool>,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_callback::Event::Done { .. }) {
                done.store(true, Ordering::Release);
            }
        }
    }

    delegate_noop!(MiniClient: ignore wl_compositor::WlCompositor);
    delegate_noop!(MiniClient: ignore wl_surface::WlSurface);

    fn roundtrip(
        display: &mut Display<MiniServer>,
        server: &mut MiniServer,
        conn: &Connection,
        queue: &mut EventQueue<MiniClient>,
        client: &mut MiniClient,
    ) {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            queue.dispatch_pending(client).unwrap();
            display.dispatch_clients(server).unwrap();
            display.flush_clients().unwrap();
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn commit_impl_posts_invalid_stride_and_clears_buffer_on_unaligned_shm_stride() {
        let mut harness = ShmTestHarness::new();

        // Direct `commit` call verifies `commit_impl` clears `surface_attributes.buffer`
        // itself while the surface is still alive (before disconnect cleanup runs),
        // and queues `wl_shm::Error::InvalidStride` on `wl_buffer`.
        let mut cli = harness.connect_client();
        let surface = cli.compositor().create_surface(&cli.qh, ());
        surface.commit();
        harness.roundtrip(&mut cli);
        let _ = harness.rx.try_iter().count();
        let server_surface = harness.sole_surface();

        let fd = create_memfd(4096, false);
        let pool = cli.shm().create_pool(fd.as_fd(), 4096, &cli.qh, ());
        let bad_buf = pool.create_buffer(0, 1, 1, 5, wl_shm::Format::Xrgb8888, &cli.qh, ());
        surface.attach(Some(&bad_buf), 0, 0);
        harness.roundtrip(&mut cli);
        compositor::with_states(&server_surface, |data| {
            let mut guard = data.cached_state.get::<SurfaceAttributes>();
            let pending_buf = guard.pending().buffer.take();
            assert!(matches!(
                pending_buf,
                Some(SmithayBufferAssignment::NewBuffer(_))
            ));
            guard.current().buffer = pending_buf;
        });

        let err = commit(&server_surface, &mut harness.state)
            .expect_err("unaligned stride must return Err");
        assert!(
            err.root_cause().to_string().contains("not a multiple of 4"),
            "unexpected error: {err:#}"
        );
        assert!(
            server_surface.is_alive(),
            "surface must still be alive so buffer clearing is verified before disconnect cleanup"
        );
        let buffer_cleared = compositor::with_states(&server_surface, |data| {
            data.cached_state
                .get::<SurfaceAttributes>()
                .current()
                .buffer
                .is_none()
        });
        assert!(
            buffer_cleared,
            "rejected unaligned-stride buffer must not remain wedged in surface_attributes.buffer"
        );
        let emitted: Vec<_> = harness.rx.try_iter().collect();
        assert!(
            matches!(
                emitted.as_slice(),
                [SendType::Object(Request::ClientDisconnected(_))]
            ),
            "rejected unaligned-stride commit must emit only ClientDisconnected (no RawBuffer/Commit): {emitted:?}"
        );

        harness.display.flush_clients().unwrap();
        if let Some(guard) = cli.conn.prepare_read() {
            let _ = guard.read();
        }
        let _ = cli.queue.dispatch_pending(&mut cli.data);
        let proto_err = cli
            .conn
            .protocol_error()
            .expect("client must receive wl_shm::Error::InvalidStride protocol error");
        assert_eq!(proto_err.code, wl_shm::Error::InvalidStride as u32);
        assert_eq!(proto_err.object_interface, "wl_buffer");
        assert!(
            proto_err.message.contains("not a multiple of 4"),
            "unexpected protocol error message: {}",
            proto_err.message
        );

        // Full Wayland wire commit path also delivers `wl_shm::Error::InvalidStride`
        // without forwarding any RawBuffer or Commit messages.
        let mut wire_cli = harness.connect_client();
        let _ = harness.rx.try_iter().count();
        let wire_fd = create_memfd(4096, false);
        let wire_pool = wire_cli
            .shm()
            .create_pool(wire_fd.as_fd(), 4096, &wire_cli.qh, ());
        let wire_bad_buf =
            wire_pool.create_buffer(0, 1, 1, 5, wl_shm::Format::Xrgb8888, &wire_cli.qh, ());
        let wire_surface = wire_cli.compositor().create_surface(&wire_cli.qh, ());
        wire_surface.attach(Some(&wire_bad_buf), 0, 0);
        wire_surface.commit();
        wire_cli.conn.flush().unwrap();

        harness.pump_server();
        let emitted: Vec<_> = harness.rx.try_iter().collect();
        assert!(
            !emitted.iter().any(|msg| matches!(
                msg,
                SendType::RawBuffer(_)
                    | SendType::Object(Request::Surface(SurfaceRequest {
                        payload: SurfaceRequestPayload::Commit(_),
                        ..
                    }))
            )),
            "rejected wire commit must not emit RawBuffer or Commit messages: {emitted:?}"
        );
        if let Some(guard) = wire_cli.conn.prepare_read() {
            let _ = guard.read();
        }
        let _ = wire_cli.queue.dispatch_pending(&mut wire_cli.data);
        let wire_err = wire_cli
            .conn
            .protocol_error()
            .expect("wire client must receive wl_shm::Error::InvalidStride protocol error");
        assert_eq!(wire_err.code, wl_shm::Error::InvalidStride as u32);
        assert_eq!(wire_err.object_interface, "wl_buffer");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn commit_impl_clears_buffer_without_panicking_on_bad_map() {
        let mut harness = ShmTestHarness::new();
        let mut cli = harness.connect_client();

        let surface = cli.compositor().create_surface(&cli.qh, ());
        surface.commit();
        harness.roundtrip(&mut cli);
        let _ = harness.rx.try_iter().count();
        let server_surface = harness.sole_surface();

        let fd = create_memfd(4096, true);
        let pool = cli.shm().create_pool(fd.as_fd(), 4096, &cli.qh, ());
        let buf = pool.create_buffer(0, 1, 1, 4, wl_shm::Format::Xrgb8888, &cli.qh, ());
        surface.attach(Some(&buf), 0, 0);
        harness.roundtrip(&mut cli);
        let pending_buf = compositor::with_states(&server_surface, |data| {
            data.cached_state
                .get::<SurfaceAttributes>()
                .pending()
                .buffer
                .take()
        });
        assert!(
            matches!(pending_buf, Some(SmithayBufferAssignment::NewBuffer(_))),
            "expected attached wl_buffer in pending surface attributes"
        );

        fcntl::fcntl(&fd, FcntlArg::F_ADD_SEALS(SealFlag::F_SEAL_FUTURE_WRITE)).unwrap();
        pool.resize(8192);
        cli.conn.flush().unwrap();
        harness
            .display
            .dispatch_clients(&mut harness.state)
            .unwrap();
        let _ = harness.rx.try_iter().count();

        let err = compositor::with_states(&server_surface, |surface_data| {
            surface_data
                .cached_state
                .get::<SurfaceAttributes>()
                .current()
                .buffer = pending_buf;
            commit_impl(
                &server_surface,
                surface_data,
                &mut harness.state,
                false,
                None,
                Vec::new(),
                false,
            )
        })
        .expect_err("commit_impl with nullified shm pool map must return Err(BadMap)");
        assert!(
            err.chain().any(|cause| matches!(
                cause.downcast_ref::<BufferAccessError>(),
                Some(BufferAccessError::BadMap)
            )),
            "expected BufferAccessError::BadMap in error chain, got: {err:#}"
        );

        let buffer_cleared = compositor::with_states(&server_surface, |data| {
            data.cached_state
                .get::<SurfaceAttributes>()
                .current()
                .buffer
                .is_none()
        });
        assert!(
            buffer_cleared,
            "BadMap commit must clear surface_attributes.buffer without panicking"
        );
        assert!(
            harness.rx.try_iter().next().is_none(),
            "BadMap commit must not emit RawBuffer or Commit messages"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_monotonic_client_and_surface_ids_across_clients_and_protocol_reuse() {
        let mut display: Display<MiniServer> = Display::new().unwrap();
        let mut dh = display.handle();
        let mut server = MiniServer {
            compositor_state: CompositorState::new::<MiniServer>(&dh),
            committed: Vec::new(),
        };

        let (tx, rx) = crossbeam_channel::unbounded();
        let writer = DiscardingSender {
            sender: tx,
            actually_send: Arc::new(AtomicBool::new(true)),
        };

        let (srv_a, cli_a) = UnixStream::pair().unwrap();
        let (srv_b, cli_b) = UnixStream::pair().unwrap();
        dh.insert_client(srv_a, Arc::new(ClientState::new(writer.clone())))
            .unwrap();
        dh.insert_client(srv_b, Arc::new(ClientState::new(writer)))
            .unwrap();

        let conn_a = Connection::from_socket(cli_a).unwrap();
        let mut queue_a: EventQueue<MiniClient> = conn_a.new_event_queue();
        let qh_a = queue_a.handle();
        let mut data_a = MiniClient::default();
        let _reg_a = conn_a.display().get_registry(&qh_a, ());
        roundtrip(
            &mut display,
            &mut server,
            &conn_a,
            &mut queue_a,
            &mut data_a,
        );

        let conn_b = Connection::from_socket(cli_b).unwrap();
        let mut queue_b: EventQueue<MiniClient> = conn_b.new_event_queue();
        let qh_b = queue_b.handle();
        let mut data_b = MiniClient::default();
        let reg_b = conn_b.display().get_registry(&qh_b, ());
        roundtrip(
            &mut display,
            &mut server,
            &conn_b,
            &mut queue_b,
            &mut data_b,
        );

        let comp_a = data_a.compositor.clone().unwrap();
        let comp_b = data_b.compositor.clone().unwrap();

        let surf_a1 = comp_a.create_surface(&qh_a, ());
        surf_a1.commit();
        roundtrip(
            &mut display,
            &mut server,
            &conn_a,
            &mut queue_a,
            &mut data_a,
        );

        let surf_b1 = comp_b.create_surface(&qh_b, ());
        surf_b1.commit();
        roundtrip(
            &mut display,
            &mut server,
            &conn_b,
            &mut queue_b,
            &mut data_b,
        );

        let (client_a_id, surf_a1_id, proto_a1) = server.committed[0];
        let (client_b_id, surf_b1_id, proto_b1) = server.committed[1];
        assert!(client_a_id.0 > 0 && client_b_id.0 > client_a_id.0);
        assert!(surf_a1_id.0 > 0 && surf_b1_id.0 > surf_a1_id.0);
        assert_eq!(proto_a1, proto_b1);

        // Re-committing surf_a1 keeps the exact same monotonic WlSurfaceId.
        surf_a1.commit();
        roundtrip(
            &mut display,
            &mut server,
            &conn_a,
            &mut queue_a,
            &mut data_a,
        );
        assert_eq!(server.committed[2], (client_a_id, surf_a1_id, proto_a1));

        // Destroying surf_a1 and creating a new surface reuses protocol ID but allocates a fresh WlSurfaceId.
        surf_a1.destroy();
        roundtrip(
            &mut display,
            &mut server,
            &conn_a,
            &mut queue_a,
            &mut data_a,
        );
        let surf_a2 = comp_a.create_surface(&qh_a, ());
        assert_eq!(surf_a2.id().protocol_id(), proto_a1);
        surf_a2.commit();
        roundtrip(
            &mut display,
            &mut server,
            &conn_a,
            &mut queue_a,
            &mut data_a,
        );
        let (client_a2_id, surf_a2_id, proto_a2) = server.committed[3];
        assert_eq!(client_a2_id, client_a_id);
        assert_eq!(proto_a2, proto_a1);
        assert!(surf_a2_id.0 > surf_b1_id.0);

        // Disconnecting client B emits ClientDisconnected with client B's monotonic ClientId.
        drop(surf_b1);
        drop(comp_b);
        drop(reg_b);
        drop(qh_b);
        drop(queue_b);
        drop(data_b);
        drop(conn_b);
        display.dispatch_clients(&mut server).unwrap();
        display.flush_clients().unwrap();

        let disconnected: Vec<WireClientId> = rx
            .try_iter()
            .filter_map(|msg| match msg {
                SendType::Object(Request::ClientDisconnected(id)) => Some(id),
                _ => None,
            })
            .collect();
        assert_eq!(disconnected, vec![client_b_id]);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    #[should_panic(expected = "Wayland client missing ClientState")]
    fn test_client_id_new_panics_without_client_state() {
        struct NoClientState;
        impl ClientData for NoClientState {
            fn initialized(&self, _client_id: BackendClientId) {}
            fn disconnected(&self, _client_id: BackendClientId, _reason: DisconnectReason) {}
        }

        let display: Display<()> = Display::new().unwrap();
        let (server_sock, _client_sock) = UnixStream::pair().unwrap();
        let client = display
            .handle()
            .insert_client(server_sock, Arc::new(NoClientState))
            .unwrap();
        let _ = WireClientId::new(&client);
    }

    #[derive(Default)]
    struct FullClient {
        compositor: Option<wl_compositor::WlCompositor>,
        shm: Option<wl_shm::WlShm>,
        subcompositor: Option<wl_subcompositor::WlSubcompositor>,
        seat: Option<wl_seat::WlSeat>,
        xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
        kde_deco_mgr:
            Option<org_kde_kwin_server_decoration_manager::OrgKdeKwinServerDecorationManager>,
        output_names: HashMap<u32, String>,
        removed_globals: Vec<u32>,
        surface_enters: Vec<(u32, u32)>,
        surface_leaves: Vec<(u32, u32)>,
        toplevel_configures: Vec<(u32, i32, i32)>,
        toplevel_closes: Vec<u32>,
        popup_configures: Vec<(u32, i32, i32, i32, i32)>,
    }

    impl FullClient {
        fn clear_xdg_events(&mut self) {
            self.toplevel_configures.clear();
            self.toplevel_closes.clear();
            self.popup_configures.clear();
        }

        fn clear_output_events(&mut self) {
            self.removed_globals.clear();
            self.surface_enters.clear();
            self.surface_leaves.clear();
        }

        fn output_global_by_name(&self, expected: &str) -> u32 {
            let mut matches = self
                .output_names
                .iter()
                .filter_map(|(&global, name)| (name == expected).then_some(global));
            let global = matches
                .next()
                .unwrap_or_else(|| panic!("Missing wl_output global named {expected:?}."));
            assert!(
                matches.next().is_none(),
                "Duplicate wl_output global named {expected:?}."
            );
            global
        }
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for FullClient {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
            event: wl_registry::Event,
            _: &(),
            _: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            match event {
                wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                } => match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "wl_shm" => {
                        state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "wl_subcompositor" => {
                        state.subcompositor = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "wl_seat" => {
                        state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "org_kde_kwin_server_decoration_manager" => {
                        state.kde_deco_mgr = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "wl_output" => {
                        let _: wl_output::WlOutput = registry.bind(name, version.min(4), qh, name);
                    },
                    _ => {},
                },
                wl_registry::Event::GlobalRemove { name } => {
                    state.removed_globals.push(name);
                    state.output_names.remove(&name);
                },
                _ => {},
            }
        }
    }

    impl Dispatch<wl_output::WlOutput, u32> for FullClient {
        fn event(
            state: &mut Self,
            _: &wl_output::WlOutput,
            event: wl_output::Event,
            &global_name: &u32,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let wl_output::Event::Name { name } = event {
                state.output_names.insert(global_name, name);
            }
        }
    }

    impl Dispatch<wl_surface::WlSurface, ()> for FullClient {
        fn event(
            state: &mut Self,
            surface: &wl_surface::WlSurface,
            event: wl_surface::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            match event {
                wl_surface::Event::Enter { output } => {
                    let global_name = *output.data::<u32>().unwrap();
                    state
                        .surface_enters
                        .push((surface.id().protocol_id(), global_name));
                },
                wl_surface::Event::Leave { output } => {
                    let global_name = *output.data::<u32>().unwrap();
                    state
                        .surface_leaves
                        .push((surface.id().protocol_id(), global_name));
                },
                _ => {},
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for FullClient {
        fn event(
            _: &mut Self,
            _: &wl_callback::WlCallback,
            event: wl_callback::Event,
            done: &Arc<AtomicBool>,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_callback::Event::Done { .. }) {
                done.store(true, Ordering::Release);
            }
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, ()> for FullClient {
        fn event(
            _: &mut Self,
            xdg_surface: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                xdg_surface.ack_configure(serial);
            }
        }
    }

    impl Dispatch<xdg_toplevel::XdgToplevel, ()> for FullClient {
        fn event(
            state: &mut Self,
            toplevel: &xdg_toplevel::XdgToplevel,
            event: xdg_toplevel::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            match event {
                xdg_toplevel::Event::Configure { width, height, .. } => {
                    state
                        .toplevel_configures
                        .push((toplevel.id().protocol_id(), width, height));
                },
                xdg_toplevel::Event::Close => {
                    state.toplevel_closes.push(toplevel.id().protocol_id());
                },
                _ => {},
            }
        }
    }

    impl Dispatch<xdg_popup::XdgPopup, ()> for FullClient {
        fn event(
            state: &mut Self,
            popup: &xdg_popup::XdgPopup,
            event: xdg_popup::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if let xdg_popup::Event::Configure {
                x,
                y,
                width,
                height,
            } = event
            {
                state
                    .popup_configures
                    .push((popup.id().protocol_id(), x, y, width, height));
            }
        }
    }

    delegate_noop!(FullClient: ignore wl_buffer::WlBuffer);
    delegate_noop!(FullClient: ignore wl_compositor::WlCompositor);
    delegate_noop!(FullClient: ignore wl_seat::WlSeat);
    delegate_noop!(FullClient: ignore wl_shm::WlShm);
    delegate_noop!(FullClient: ignore wl_shm_pool::WlShmPool);
    delegate_noop!(FullClient: ignore wl_subcompositor::WlSubcompositor);
    delegate_noop!(FullClient: ignore wl_subsurface::WlSubsurface);
    delegate_noop!(FullClient: ignore xdg_wm_base::XdgWmBase);
    delegate_noop!(FullClient: ignore xdg_positioner::XdgPositioner);
    delegate_noop!(FullClient: ignore org_kde_kwin_server_decoration_manager::OrgKdeKwinServerDecorationManager);
    delegate_noop!(FullClient: ignore org_kde_kwin_server_decoration::OrgKdeKwinServerDecoration);

    struct ConnectedClient {
        conn: Connection,
        queue: EventQueue<FullClient>,
        qh: QueueHandle<FullClient>,
        _registry: wl_registry::WlRegistry,
        data: FullClient,
    }

    impl ConnectedClient {
        fn compositor(&self) -> &wl_compositor::WlCompositor {
            self.data.compositor.as_ref().unwrap()
        }

        fn subcompositor(&self) -> &wl_subcompositor::WlSubcompositor {
            self.data.subcompositor.as_ref().unwrap()
        }

        fn seat(&self) -> &wl_seat::WlSeat {
            self.data.seat.as_ref().unwrap()
        }

        fn xdg_wm_base(&self) -> &xdg_wm_base::XdgWmBase {
            self.data.xdg_wm_base.as_ref().unwrap()
        }

        fn kde_deco_mgr(
            &self,
        ) -> &org_kde_kwin_server_decoration_manager::OrgKdeKwinServerDecorationManager {
            self.data.kde_deco_mgr.as_ref().unwrap()
        }

        fn make_positioner(&self) -> xdg_positioner::XdgPositioner {
            let pos = self.xdg_wm_base().create_positioner(&self.qh, ());
            pos.set_size(10, 10);
            pos.set_anchor_rect(0, 0, 10, 10);
            pos
        }

        fn make_1x1_buffer(&self) -> wl_buffer::WlBuffer {
            let fd = memfd::memfd_create(c"wprs-test-shm", MFdFlags::MFD_CLOEXEC).unwrap();
            unistd::ftruncate(&fd, 4).unwrap();
            let pool = self
                .data
                .shm
                .as_ref()
                .unwrap()
                .create_pool(fd.as_fd(), 4, &self.qh, ());
            let buf = pool.create_buffer(0, 1, 1, 4, wl_shm::Format::Argb8888, &self.qh, ());
            pool.destroy();
            buf
        }
    }

    struct ServerHarness {
        display: Display<WprsServerState>,
        _event_loop: EventLoop<'static, WprsServerState>,
        state: WprsServerState,
        rx: Receiver<SendType<Request>>,
    }

    impl ServerHarness {
        fn new() -> Self {
            let display: Display<WprsServerState> = Display::new().unwrap();
            let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
            let (serializer, rx) = Serializer::new_test();
            let mut state = WprsServerState::new(
                display.handle(),
                event_loop.handle(),
                serializer,
                true,
                Duration::from_millis(16),
                false,
            )
            .unwrap();
            state.handle_event(RecvType::Connected);
            let _ = rx.try_iter().count();
            Self {
                display,
                _event_loop: event_loop,
                state,
                rx,
            }
        }

        fn connect_client(&mut self) -> ConnectedClient {
            let (srv, cli) = UnixStream::pair().unwrap();
            let writer = self.state.serializer.writer().into_inner();
            self.display
                .handle()
                .insert_client(srv, Arc::new(ClientState::new(writer)))
                .unwrap();
            let conn = Connection::from_socket(cli).unwrap();
            let queue: EventQueue<FullClient> = conn.new_event_queue();
            let qh = queue.handle();
            let registry = conn.display().get_registry(&qh, ());
            let mut connected = ConnectedClient {
                conn,
                queue,
                qh,
                _registry: registry,
                data: FullClient::default(),
            };
            self.roundtrip(&mut connected);
            connected
        }

        fn roundtrip(&mut self, cli: &mut ConnectedClient) {
            let done = Arc::new(AtomicBool::new(false));
            let _cb = cli.conn.display().sync(&cli.qh, Arc::clone(&done));
            cli.conn.flush().unwrap();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            for _ in 0..64 {
                if let Some(guard) = cli.conn.prepare_read() {
                    match guard.read() {
                        Ok(_) => {},
                        Err(WaylandError::Io(err)) if err.kind() == io::ErrorKind::WouldBlock => {},
                        Err(err) => panic!("Wayland read failed during roundtrip: {err}."),
                    }
                }
                cli.queue.dispatch_pending(&mut cli.data).unwrap();
                self.display.dispatch_clients(&mut self.state).unwrap();
                self.display.flush_clients().unwrap();
                if done.load(Ordering::Acquire) {
                    return;
                }
            }
            panic!("Roundtrip did not complete within 64 iterations.");
        }

        fn drain_requests(&self) -> Vec<Request> {
            self.rx
                .try_iter()
                .filter_map(|msg| match msg {
                    SendType::Object(req) => Some(req),
                    SendType::RawBuffer(_) => None,
                })
                .collect()
        }

        fn drain_surface_role_requests(&self) -> Vec<Request> {
            self.drain_requests()
                .into_iter()
                .filter(|req| {
                    matches!(
                        req,
                        Request::Surface(_) | Request::Toplevel(_) | Request::Popup(_)
                    )
                })
                .collect()
        }

        fn drain_committed_surface_ids(&self) -> Vec<WlSurfaceId> {
            self.drain_requests()
                .into_iter()
                .filter_map(|req| match req {
                    Request::Surface(SurfaceRequest {
                        surface,
                        payload: SurfaceRequestPayload::Commit(_),
                    }) => Some(surface.surface),
                    _ => None,
                })
                .collect()
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_handle_connect_skips_uncommitted_child_subsurface() {
        let mut harness = ServerHarness::new();
        let mut cli = harness.connect_client();

        let parent = cli.compositor().create_surface(&cli.qh, ());
        let xdg_surface = cli.xdg_wm_base().get_xdg_surface(&parent, &cli.qh, ());
        let _toplevel = xdg_surface.get_toplevel(&cli.qh, ());
        parent.commit();

        // Attach a child subsurface without committing it so it has no LockedSurfaceState.
        let child = cli.compositor().create_surface(&cli.qh, ());
        let _subsurface = cli
            .subcompositor()
            .get_subsurface(&child, &parent, &cli.qh, ());
        harness.roundtrip(&mut cli);
        let _ = harness.drain_requests();

        let parent_id =
            WlSurfaceId::new(harness.state.xdg_shell_state.toplevel_surfaces()[0].wl_surface());

        harness.state.handle_event(RecvType::Connected);

        assert_eq!(harness.drain_committed_surface_ids(), vec![parent_id]);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_kde_decoration_on_uncommitted_surface_does_not_panic() {
        let mut harness = ServerHarness::new();
        let mut cli = harness.connect_client();

        let bare_surface = cli.compositor().create_surface(&cli.qh, ());
        let deco = cli.kde_deco_mgr().create(&bare_surface, &cli.qh, ());
        deco.request_mode(org_kde_kwin_server_decoration::Mode::Server);
        deco.release();
        harness.roundtrip(&mut cli);

        assert!(harness.state.object_map.is_empty());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_dead_surface_xdg_requests_do_not_panic_or_leak() {
        let mut harness = ServerHarness::new();
        let mut cli = harness.connect_client();

        // Part A: destroy wl_surface before get_toplevel, then send toplevel requests and destroy.
        let dead_tl_surf = cli.compositor().create_surface(&cli.qh, ());
        let dead_tl_xdg = cli
            .xdg_wm_base()
            .get_xdg_surface(&dead_tl_surf, &cli.qh, ());
        harness.roundtrip(&mut cli);
        dead_tl_surf.destroy();
        harness.roundtrip(&mut cli);
        let _ = harness.drain_requests();

        let dead_tl = dead_tl_xdg.get_toplevel(&cli.qh, ());
        dead_tl.set_maximized();
        dead_tl.set_minimized();
        harness.roundtrip(&mut cli);
        assert!(harness.state.object_map.is_empty());
        assert!(harness.state.toplevel_surfaces.is_empty());

        dead_tl.destroy();
        dead_tl_xdg.destroy();
        harness.roundtrip(&mut cli);

        assert!(harness.state.object_map.is_empty());
        assert!(harness.state.toplevel_surfaces.is_empty());
        let emitted = harness.drain_surface_role_requests();
        assert!(
            emitted.is_empty(),
            "unexpected zombie requests: {emitted:?}"
        );

        // Part B: destroy wl_surface before get_popup, then send reposition and destroy.
        let parent = cli.compositor().create_surface(&cli.qh, ());
        let parent_xdg = cli.xdg_wm_base().get_xdg_surface(&parent, &cli.qh, ());
        let _parent_tl = parent_xdg.get_toplevel(&cli.qh, ());
        parent.commit();
        harness.roundtrip(&mut cli);
        let base_map_len = harness.state.object_map.len();
        assert_eq!(base_map_len, 1);
        let parent_id = *harness.state.object_map.keys().next().unwrap();

        let dead_pop_surf = cli.compositor().create_surface(&cli.qh, ());
        let dead_pop_xdg = cli
            .xdg_wm_base()
            .get_xdg_surface(&dead_pop_surf, &cli.qh, ());
        harness.roundtrip(&mut cli);
        dead_pop_surf.destroy();
        harness.roundtrip(&mut cli);
        let _ = harness.drain_requests();

        let pos = cli.make_positioner();
        let dead_pop = dead_pop_xdg.get_popup(Some(&parent_xdg), &pos, &cli.qh, ());
        dead_pop.reposition(&pos, 1);
        harness.roundtrip(&mut cli);
        assert_eq!(harness.state.object_map.len(), base_map_len);
        assert!(harness.state.popup_surfaces.is_empty());

        dead_pop.destroy();
        dead_pop_xdg.destroy();
        harness.roundtrip(&mut cli);

        assert_eq!(harness.state.object_map.len(), base_map_len);
        assert!(harness.state.popup_surfaces.is_empty());
        let emitted = harness.drain_surface_role_requests();
        assert!(
            emitted.is_empty(),
            "unexpected zombie requests: {emitted:?}"
        );

        // Part C: destroy live toplevel/popup wl_surface before role object; no zombie wire messages.
        let live_tl_surf = cli.compositor().create_surface(&cli.qh, ());
        let live_tl_xdg = cli
            .xdg_wm_base()
            .get_xdg_surface(&live_tl_surf, &cli.qh, ());
        let live_tl = live_tl_xdg.get_toplevel(&cli.qh, ());
        live_tl_surf.commit();

        let live_pop_surf = cli.compositor().create_surface(&cli.qh, ());
        let live_pop_xdg = cli
            .xdg_wm_base()
            .get_xdg_surface(&live_pop_surf, &cli.qh, ());
        let live_pop = live_pop_xdg.get_popup(Some(&parent_xdg), &pos, &cli.qh, ());
        live_pop_surf.commit();
        harness.roundtrip(&mut cli);
        assert_eq!(harness.state.toplevel_surfaces.len(), 2);
        assert_eq!(harness.state.popup_surfaces.len(), 1);
        let live_tl_id = *harness
            .state
            .object_map
            .iter()
            .find_map(|(id, obj_id)| {
                (*id != parent_id && harness.state.toplevel_surfaces.contains_key(obj_id))
                    .then_some(id)
            })
            .unwrap();
        let live_pop_id = *harness
            .state
            .object_map
            .iter()
            .find_map(|(id, obj_id)| {
                harness
                    .state
                    .popup_surfaces
                    .contains_key(obj_id)
                    .then_some(id)
            })
            .unwrap();

        live_tl_surf.destroy();
        live_pop_surf.destroy();
        harness.roundtrip(&mut cli);
        // `surface_destruction_callback` must drop both index entries immediately,
        // before the orphaned role objects are destroyed.
        assert_eq!(harness.state.toplevel_surfaces.len(), 1);
        assert!(harness.state.popup_surfaces.is_empty());
        assert!(harness.state.find_toplevel_surface(parent_id).is_some());
        assert!(harness.state.find_toplevel_surface(live_tl_id).is_none());
        assert!(harness.state.find_popup_surface(live_pop_id).is_none());
        let _ = harness.drain_requests();

        // Reconnecting while orphaned role objects outlive their destroyed
        // `wl_surface`s must not resurrect either dead surface from `XdgShellState`.
        harness.state.handle_event(RecvType::Connected);
        assert_eq!(harness.drain_committed_surface_ids(), vec![parent_id]);

        live_tl.set_maximized();
        live_tl.set_minimized();
        live_tl.destroy();
        live_tl_xdg.destroy();
        live_pop.reposition(&pos, 2);
        live_pop.destroy();
        live_pop_xdg.destroy();
        harness.roundtrip(&mut cli);

        assert_eq!(harness.state.toplevel_surfaces.len(), 1);
        assert!(harness.state.popup_surfaces.is_empty());
        let emitted = harness.drain_surface_role_requests();
        assert!(
            emitted.is_empty(),
            "unexpected zombie requests: {emitted:?}"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_dirty_sync_subsurfaces_flush_bufferless_parent_commit() {
        let mut harness = ServerHarness::new();
        let mut cli = harness.connect_client();

        let parent = cli.compositor().create_surface(&cli.qh, ());
        let xdg_surface = cli.xdg_wm_base().get_xdg_surface(&parent, &cli.qh, ());
        let _toplevel = xdg_surface.get_toplevel(&cli.qh, ());

        let child = cli.compositor().create_surface(&cli.qh, ());
        let _child_sub = cli
            .subcompositor()
            .get_subsurface(&child, &parent, &cli.qh, ());

        let grandchild = cli.compositor().create_surface(&cli.qh, ());
        let grandchild_sub = cli
            .subcompositor()
            .get_subsurface(&grandchild, &child, &cli.qh, ());

        // Frame 1: map the full 3-level tree and drain initial commits.
        grandchild.commit();
        child.commit();
        parent.commit();
        harness.roundtrip(&mut cli);
        let _ = harness.drain_requests();

        let parent_wl = harness.state.xdg_shell_state.toplevel_surfaces()[0]
            .wl_surface()
            .clone();
        let child_wl = compositor::get_children(&parent_wl).pop().unwrap();
        let grandchild_wl = compositor::get_children(&child_wl).pop().unwrap();
        let parent_id = WlSurfaceId::new(&parent_wl);
        let child_id = WlSurfaceId::new(&child_wl);
        let grandchild_id = WlSurfaceId::new(&grandchild_wl);

        assert!(
            !harness
                .state
                .session_mut()
                .sync_tree
                .is_dirty_sync(child_id)
        );
        assert!(
            !harness
                .state
                .session_mut()
                .sync_tree
                .is_dirty_sync(grandchild_id)
        );

        // Frame 2: dirty sync child forces unchanged bufferless parent commit.
        child.set_buffer_scale(2);
        child.commit();
        parent.commit();
        harness.roundtrip(&mut cli);
        assert_eq!(
            harness.drain_committed_surface_ids(),
            vec![child_id, parent_id]
        );
        assert!(
            !harness
                .state
                .session_mut()
                .sync_tree
                .is_dirty_sync(child_id)
        );

        // Frame 3: clean unchanged bufferless parent commit is deduplicated.
        parent.commit();
        harness.roundtrip(&mut cli);
        assert!(harness.drain_committed_surface_ids().is_empty());

        // Frame 4: dirty sync grandchild forces bufferless parent commit without
        // re-sending the unchanged intermediate sync child.
        grandchild.set_buffer_scale(2);
        grandchild.commit();
        parent.commit();
        harness.roundtrip(&mut cli);
        assert_eq!(
            harness.drain_committed_surface_ids(),
            vec![grandchild_id, parent_id]
        );
        assert!(
            !harness
                .state
                .session_mut()
                .sync_tree
                .is_dirty_sync(grandchild_id)
        );

        // Frame 5: destroying grandchild's wl_subsurface after its commit was
        // already merged into child's pending transaction resets Smithay's sync
        // flag to true while clearing parent; committing parent applies
        // grandchild without leaking a dirty_sync mark for the detached surface.
        grandchild.set_buffer_scale(3);
        grandchild.commit();
        child.commit();
        grandchild_sub.destroy();
        parent.commit();
        harness.roundtrip(&mut cli);
        assert_eq!(
            harness.drain_committed_surface_ids(),
            vec![grandchild_id, child_id, parent_id]
        );
        assert!(
            !harness
                .state
                .session_mut()
                .sync_tree
                .is_dirty_sync(grandchild_id)
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_indexed_xdg_shell_lookups_track_create_destroy_and_reuse() {
        let mut harness = ServerHarness::new();
        assert!(harness.state.seat.get_keyboard().is_some());
        assert!(harness.state.seat.get_pointer().is_some());
        let mut cli = harness.connect_client();

        // Unknown surface IDs return None.
        let unknown_id = WlSurfaceId(999_999);
        assert!(harness.state.find_toplevel_surface(unknown_id).is_none());
        assert!(harness.state.find_popup_surface(unknown_id).is_none());

        // Creating an xdg_toplevel indexes it immediately (before commit).
        let tl_surf = cli.compositor().create_surface(&cli.qh, ());
        let tl_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_surf, &cli.qh, ());
        let tl = tl_xdg.get_toplevel(&cli.qh, ());
        harness.roundtrip(&mut cli);
        assert_eq!(harness.state.toplevel_surfaces.len(), 1);
        let tl_id = *harness.state.object_map.keys().next().unwrap();
        let tl_handle = harness.state.find_toplevel_surface(tl_id).unwrap();
        assert!(harness.state.find_popup_surface(tl_id).is_none());

        // Creating a reactive popup indexes it cleanly; ack + mapped buffer commit
        // enables reactive configures in Smithay (`PopupSurface::send_configure`).
        let pos = cli.make_positioner();
        pos.set_reactive();
        let pop_surf = cli.compositor().create_surface(&cli.qh, ());
        let pop_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_surf, &cli.qh, ());
        let pop = pop_xdg.get_popup(Some(&tl_xdg), &pos, &cli.qh, ());
        harness.roundtrip(&mut cli);
        let pop_buf = cli.make_1x1_buffer();
        pop_surf.attach(Some(&pop_buf), 0, 0);
        pop_surf.commit();
        harness.roundtrip(&mut cli);
        assert_eq!(harness.state.popup_surfaces.len(), 1);
        let pop_id = *harness
            .state
            .object_map
            .keys()
            .find(|&&id| id != tl_id)
            .unwrap();
        let pop_handle = harness.state.find_popup_surface(pop_id).unwrap();

        // Dispatch client_handlers.rs xdg events for live surfaces and verify delivery.
        cli.data.clear_xdg_events();
        let make_toplevel_configure = |surface_id| {
            let mut configure = WindowConfigure::default();
            configure.new_size = (NonZeroU32::new(640), NonZeroU32::new(480));
            RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
                ToplevelConfigure::from_smithay(&surface_id, configure),
            )))
        };
        let make_toplevel_close = |surface_id| {
            RecvType::Object(Event::Toplevel(ToplevelEvent::Close(ToplevelClose {
                surface_id,
            })))
        };
        let make_popup_configure = |surface_id| {
            RecvType::Object(Event::Popup(PopupEvent::Configure(PopupConfigure {
                surface_id,
                position: (12, 34).into(),
                width: 120,
                height: 60,
                kind: PopupConfigureKind::Reactive,
            })))
        };

        harness.state.handle_event(make_toplevel_configure(tl_id));
        harness.state.handle_event(make_toplevel_close(tl_id));
        harness.state.handle_event(make_popup_configure(pop_id));
        harness.roundtrip(&mut cli);
        assert_eq!(
            cli.data.toplevel_configures,
            vec![(tl.id().protocol_id(), 640, 480)]
        );
        assert_eq!(cli.data.toplevel_closes, vec![tl.id().protocol_id()]);
        assert_eq!(
            cli.data.popup_configures,
            vec![(pop.id().protocol_id(), 12, 34, 120, 60)]
        );

        // Unknown surface IDs produce no wire events.
        cli.data.clear_xdg_events();
        harness
            .state
            .handle_event(make_toplevel_configure(unknown_id));
        harness.state.handle_event(make_toplevel_close(unknown_id));
        harness.state.handle_event(make_popup_configure(unknown_id));
        harness.roundtrip(&mut cli);
        assert!(cli.data.toplevel_configures.is_empty());
        assert!(cli.data.toplevel_closes.is_empty());
        assert!(cli.data.popup_configures.is_empty());

        // Role-only destroy (keeping wl_surface alive) removes index entries via *_destroyed.
        pop.destroy();
        pop_xdg.destroy();
        harness.roundtrip(&mut cli);
        assert!(harness.state.object_map.contains_key(&pop_id));
        assert!(harness.state.popup_surfaces.is_empty());
        assert!(harness.state.find_popup_surface(pop_id).is_none());

        cli.data.clear_xdg_events();
        harness.state.handle_event(make_popup_configure(pop_id));
        harness.roundtrip(&mut cli);
        assert!(cli.data.popup_configures.is_empty());

        tl.destroy();
        tl_xdg.destroy();
        harness.roundtrip(&mut cli);
        assert!(harness.state.object_map.contains_key(&tl_id));
        assert!(harness.state.toplevel_surfaces.is_empty());
        assert!(harness.state.find_toplevel_surface(tl_id).is_none());

        cli.data.clear_xdg_events();
        harness.state.handle_event(make_toplevel_configure(tl_id));
        harness.state.handle_event(make_toplevel_close(tl_id));
        harness.roundtrip(&mut cli);
        assert!(cli.data.toplevel_configures.is_empty());
        assert!(cli.data.toplevel_closes.is_empty());

        // Re-roling the surviving wl_surfaces installs distinct live handles under the same IDs.
        let tl_reused_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_surf, &cli.qh, ());
        let tl_reused = tl_reused_xdg.get_toplevel(&cli.qh, ());
        let pop_reused_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_surf, &cli.qh, ());
        let pop_reused = pop_reused_xdg.get_popup(Some(&tl_reused_xdg), &pos, &cli.qh, ());
        harness.roundtrip(&mut cli);
        assert_eq!(harness.state.toplevel_surfaces.len(), 1);
        assert_eq!(harness.state.popup_surfaces.len(), 1);
        let tl_reused_handle = harness.state.find_toplevel_surface(tl_id).unwrap();
        let pop_reused_handle = harness.state.find_popup_surface(pop_id).unwrap();
        assert_ne!(tl_reused_handle.xdg_toplevel(), tl_handle.xdg_toplevel());
        assert_eq!(
            tl_reused_handle.xdg_toplevel().id().protocol_id(),
            tl_reused.id().protocol_id()
        );
        assert_ne!(pop_reused_handle.xdg_popup(), pop_handle.xdg_popup());
        assert_eq!(
            pop_reused_handle.xdg_popup().id().protocol_id(),
            pop_reused.id().protocol_id()
        );

        // Duplicate same-role xdg_surfaces on one wl_surface keep the oldest handle,
        // ignore non-indexed destroys, and backfill on indexed destroy (popups).
        let pop_dup_b_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_surf, &cli.qh, ());
        let pop_dup_b = pop_dup_b_xdg.get_popup(Some(&tl_reused_xdg), &pos, &cli.qh, ());
        harness.roundtrip(&mut cli);
        assert_eq!(
            harness
                .state
                .find_popup_surface(pop_id)
                .unwrap()
                .xdg_popup(),
            pop_reused_handle.xdg_popup()
        );
        pop_dup_b.destroy();
        pop_dup_b_xdg.destroy();
        harness.roundtrip(&mut cli);
        assert_eq!(
            harness
                .state
                .find_popup_surface(pop_id)
                .unwrap()
                .xdg_popup(),
            pop_reused_handle.xdg_popup()
        );
        let pop_dup_c_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_surf, &cli.qh, ());
        let pop_dup_c = pop_dup_c_xdg.get_popup(Some(&tl_reused_xdg), &pos, &cli.qh, ());
        harness.roundtrip(&mut cli);
        pop_reused.destroy();
        pop_reused_xdg.destroy();
        harness.roundtrip(&mut cli);
        let pop_promoted_handle = harness.state.find_popup_surface(pop_id).unwrap();
        assert_ne!(
            pop_promoted_handle.xdg_popup(),
            pop_reused_handle.xdg_popup()
        );
        assert_eq!(
            pop_promoted_handle.xdg_popup().id().protocol_id(),
            pop_dup_c.id().protocol_id()
        );
        pop_dup_c.destroy();
        pop_dup_c_xdg.destroy();
        pop_surf.destroy();
        harness.roundtrip(&mut cli);
        assert!(harness.state.popup_surfaces.is_empty());
        assert!(harness.state.find_popup_surface(pop_id).is_none());

        // Same duplicate-role oldest-wins, identity-guard, and backfill checks for toplevels.
        let tl_dup_b_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_surf, &cli.qh, ());
        let tl_dup_b = tl_dup_b_xdg.get_toplevel(&cli.qh, ());
        harness.roundtrip(&mut cli);
        assert_eq!(
            harness
                .state
                .find_toplevel_surface(tl_id)
                .unwrap()
                .xdg_toplevel(),
            tl_reused_handle.xdg_toplevel()
        );
        tl_dup_b.destroy();
        tl_dup_b_xdg.destroy();
        harness.roundtrip(&mut cli);
        assert_eq!(
            harness
                .state
                .find_toplevel_surface(tl_id)
                .unwrap()
                .xdg_toplevel(),
            tl_reused_handle.xdg_toplevel()
        );
        let tl_dup_c_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_surf, &cli.qh, ());
        let tl_dup_c = tl_dup_c_xdg.get_toplevel(&cli.qh, ());
        harness.roundtrip(&mut cli);
        tl_reused.destroy();
        tl_reused_xdg.destroy();
        harness.roundtrip(&mut cli);
        let tl_promoted_handle = harness.state.find_toplevel_surface(tl_id).unwrap();
        assert_ne!(
            tl_promoted_handle.xdg_toplevel(),
            tl_reused_handle.xdg_toplevel()
        );
        assert_eq!(
            tl_promoted_handle.xdg_toplevel().id().protocol_id(),
            tl_dup_c.id().protocol_id()
        );
        tl_dup_c.destroy();
        tl_dup_c_xdg.destroy();
        tl_surf.destroy();
        harness.roundtrip(&mut cli);
        assert!(harness.state.toplevel_surfaces.is_empty());
        assert!(harness.state.find_toplevel_surface(tl_id).is_none());

        // Creating a fresh wl_surface allocates a new WlSurfaceId and resolves cleanly.
        let tl2_surf = cli.compositor().create_surface(&cli.qh, ());
        let tl2_xdg = cli.xdg_wm_base().get_xdg_surface(&tl2_surf, &cli.qh, ());
        let _tl2 = tl2_xdg.get_toplevel(&cli.qh, ());
        harness.roundtrip(&mut cli);
        assert_eq!(harness.state.toplevel_surfaces.len(), 1);
        let tl2_id = *harness.state.object_map.keys().next().unwrap();
        assert_ne!(tl2_id, tl_id);
        assert!(harness.state.find_toplevel_surface(tl2_id).is_some());
        assert!(harness.state.find_toplevel_surface(tl_id).is_none());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_move_and_resize_serial_lookup_is_nondestructive() {
        let mut harness = ServerHarness::new();
        let mut cli = harness.connect_client();

        let surf = cli.compositor().create_surface(&cli.qh, ());
        let xdg = cli.xdg_wm_base().get_xdg_surface(&surf, &cli.qh, ());
        let tl = xdg.get_toplevel(&cli.qh, ());
        harness.roundtrip(&mut cli);

        let server_serial = harness.state.session_mut().serial_map.insert(777);
        let known_serial = u32::from(server_serial);
        let unknown_serial = known_serial.wrapping_add(1);
        let _ = harness.drain_requests();

        tl._move(cli.seat(), known_serial);
        tl.resize(
            cli.seat(),
            known_serial,
            xdg_toplevel::ResizeEdge::BottomRight,
        );
        // Reusing the serial after resize verifies resize_request is also non-destructive.
        tl._move(cli.seat(), known_serial);
        tl._move(cli.seat(), unknown_serial);
        tl.resize(
            cli.seat(),
            unknown_serial,
            xdg_toplevel::ResizeEdge::BottomRight,
        );
        harness.roundtrip(&mut cli);

        let payloads: Vec<ToplevelRequestPayload> = harness
            .drain_requests()
            .into_iter()
            .filter_map(|req| match req {
                Request::Toplevel(req) => Some(req.payload),
                _ => None,
            })
            .collect();
        assert_eq!(
            payloads,
            vec![
                ToplevelRequestPayload::Move(Move { serial: 777 }),
                ToplevelRequestPayload::Resize(Resize {
                    serial: 777,
                    edge: xdg_toplevel::ResizeEdge::BottomRight.into(),
                }),
                ToplevelRequestPayload::Move(Move { serial: 777 }),
            ]
        );
    }

    fn test_output_info(id: u32, name: &str) -> OutputInfo {
        OutputInfo {
            id,
            model: "TestModel".to_string(),
            make: "TestMake".to_string(),
            location: (0, 0).into(),
            physical_size: (300, 200).into(),
            subpixel: Subpixel::Unknown,
            transform: Transform::Normal,
            scale_factor: 1,
            mode: Mode {
                dimensions: (1920, 1080).into(),
                refresh_rate: 60_000,
                current: true,
                preferred: true,
            },
            name: Some(name.to_string()),
            description: None,
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_output_sync_lifecycle_and_out_of_order_races() {
        let mut harness = ServerHarness::new();
        let mut cli = harness.connect_client();

        let surf = cli.compositor().create_surface(&cli.qh, ());
        let xdg = cli.xdg_wm_base().get_xdg_surface(&surf, &cli.qh, ());
        let _tl = xdg.get_toplevel(&cli.qh, ());
        surf.commit();
        harness.roundtrip(&mut cli);
        let surf_proto_id = surf.id().protocol_id();
        let surf_id = *harness.state.object_map.keys().next().unwrap();

        // 1. OutputsChanged arrives before OutputEvent::New (zxdg_output_v1 race):
        // output 10 must backfill wl_surface.enter once OutputEvent::New(10) binds.
        // 2. Output 20 is also in OutputsChanged but Destroy(20) arrives before New(20):
        // output 20 must be pruned so a subsequent New(20) does not enter the surface.
        harness
            .state
            .handle_event(RecvType::Object(Event::Surface(SurfaceEvent {
                surface_id: surf_id,
                payload: SurfaceEventPayload::OutputsChanged(vec![
                    Output { id: 10 },
                    Output { id: 20 },
                ]),
            })));
        harness
            .state
            .handle_event(RecvType::Object(Event::Output(OutputEvent::Destroy(
                test_output_info(20, "out20"),
            ))));
        harness
            .state
            .handle_event(RecvType::Object(Event::Output(OutputEvent::New(
                test_output_info(10, "out10"),
            ))));
        harness
            .state
            .handle_event(RecvType::Object(Event::Output(OutputEvent::New(
                test_output_info(20, "out20"),
            ))));
        // Two roundtrips: first receives wl_registry.global and queues bind,
        // second delivers wl_output.name and wl_surface.enter from bind.
        harness.roundtrip(&mut cli);
        harness.roundtrip(&mut cli);

        let global_10 = cli.data.output_global_by_name("10_out10");
        let global_20 = cli.data.output_global_by_name("20_out20");
        assert_eq!(cli.data.surface_enters, vec![(surf_proto_id, global_10)]);
        assert!(cli.data.surface_leaves.is_empty());
        cli.data.clear_output_events();

        // 3. Destroying active output 10 emits wl_surface.leave + global_remove
        // and prunes output 10 so re-adding ID 10 does not spuriously re-enter.
        harness
            .state
            .handle_event(RecvType::Object(Event::Output(OutputEvent::Destroy(
                test_output_info(10, "out10"),
            ))));
        harness.roundtrip(&mut cli);
        assert_eq!(cli.data.surface_leaves, vec![(surf_proto_id, global_10)]);
        assert_eq!(cli.data.removed_globals, vec![global_10]);
        cli.data.clear_output_events();

        harness
            .state
            .handle_event(RecvType::Object(Event::Output(OutputEvent::New(
                test_output_info(10, "out10_readded"),
            ))));
        harness.roundtrip(&mut cli);
        harness.roundtrip(&mut cli);
        let global_10_readded = cli.data.output_global_by_name("10_out10_readded");
        assert!(cli.data.surface_enters.is_empty());
        cli.data.clear_output_events();

        // 4. Reconnect (RecvType::Connected) leaves live outputs, removes old
        // wl_output globals, and clears pending pre-New output_ids so reused IDs
        // in the new session do not falsely re-enter.
        harness
            .state
            .handle_event(RecvType::Object(Event::Surface(SurfaceEvent {
                surface_id: surf_id,
                payload: SurfaceEventPayload::OutputsChanged(vec![
                    Output { id: 10 },
                    Output { id: 30 },
                ]),
            })));
        harness.roundtrip(&mut cli);
        assert_eq!(
            cli.data.surface_enters,
            vec![(surf_proto_id, global_10_readded)]
        );
        cli.data.clear_output_events();

        harness.state.handle_event(RecvType::Connected);
        harness.roundtrip(&mut cli);
        assert_eq!(
            cli.data.surface_leaves,
            vec![(surf_proto_id, global_10_readded)]
        );
        let mut removed = cli.data.removed_globals.clone();
        removed.sort_unstable();
        let mut expected_removed = vec![global_20, global_10_readded];
        expected_removed.sort_unstable();
        assert_eq!(removed, expected_removed);
        cli.data.clear_output_events();

        // Reusing output IDs 10 and 30 in the new session must not re-enter.
        harness
            .state
            .handle_event(RecvType::Object(Event::Output(OutputEvent::New(
                test_output_info(10, "out10_next"),
            ))));
        harness
            .state
            .handle_event(RecvType::Object(Event::Output(OutputEvent::New(
                test_output_info(30, "out30_next"),
            ))));
        harness.roundtrip(&mut cli);
        harness.roundtrip(&mut cli);
        let _ = cli.data.output_global_by_name("10_out10_next");
        let _ = cli.data.output_global_by_name("30_out30_next");
        assert!(cli.data.surface_enters.is_empty());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_handle_connect_emits_place_above_and_place_below_subsurfaces_before_parent() {
        let mut harness = ServerHarness::new();
        let mut cli = harness.connect_client();

        let tl_parent = cli.compositor().create_surface(&cli.qh, ());
        let tl_xdg = cli.xdg_wm_base().get_xdg_surface(&tl_parent, &cli.qh, ());
        let _tl = tl_xdg.get_toplevel(&cli.qh, ());

        let tl_above = cli.compositor().create_surface(&cli.qh, ());
        let tl_above_sub = cli
            .subcompositor()
            .get_subsurface(&tl_above, &tl_parent, &cli.qh, ());
        tl_above_sub.place_above(&tl_parent);

        let tl_below = cli.compositor().create_surface(&cli.qh, ());
        let tl_below_sub = cli
            .subcompositor()
            .get_subsurface(&tl_below, &tl_parent, &cli.qh, ());
        tl_below_sub.place_below(&tl_parent);

        let tl_grandchild = cli.compositor().create_surface(&cli.qh, ());
        let tl_grandchild_sub =
            cli.subcompositor()
                .get_subsurface(&tl_grandchild, &tl_below, &cli.qh, ());
        tl_grandchild_sub.place_below(&tl_below);

        tl_grandchild.commit();
        tl_above.commit();
        tl_below.commit();
        tl_parent.commit();

        let pos = cli.make_positioner();
        let pop_parent = cli.compositor().create_surface(&cli.qh, ());
        let pop_xdg = cli.xdg_wm_base().get_xdg_surface(&pop_parent, &cli.qh, ());
        let _pop = pop_xdg.get_popup(Some(&tl_xdg), &pos, &cli.qh, ());

        let pop_above = cli.compositor().create_surface(&cli.qh, ());
        let pop_above_sub =
            cli.subcompositor()
                .get_subsurface(&pop_above, &pop_parent, &cli.qh, ());
        pop_above_sub.place_above(&pop_parent);

        let pop_below = cli.compositor().create_surface(&cli.qh, ());
        let pop_below_sub =
            cli.subcompositor()
                .get_subsurface(&pop_below, &pop_parent, &cli.qh, ());
        pop_below_sub.place_below(&pop_parent);

        pop_above.commit();
        pop_below.commit();
        pop_parent.commit();
        harness.roundtrip(&mut cli);
        let _ = harness.drain_requests();

        let surface_id_of = |surf: &wl_surface::WlSurface| {
            let proto_id = surf.id().protocol_id();
            *harness
                .state
                .object_map
                .iter()
                .find_map(|(id, obj_id)| (obj_id.protocol_id() == proto_id).then_some(id))
                .unwrap()
        };
        let tl_parent_id = surface_id_of(&tl_parent);
        let tl_above_id = surface_id_of(&tl_above);
        let tl_below_id = surface_id_of(&tl_below);
        let tl_grandchild_id = surface_id_of(&tl_grandchild);
        let pop_parent_id = surface_id_of(&pop_parent);
        let pop_above_id = surface_id_of(&pop_above);
        let pop_below_id = surface_id_of(&pop_below);

        harness.state.handle_event(RecvType::Connected);
        let emitted = harness.drain_committed_surface_ids();
        let pos_of = |id| {
            emitted
                .iter()
                .position(|&seen| seen == id)
                .unwrap_or_else(|| {
                    panic!("Surface {id:?} missing from reconnect commits: {emitted:?}.")
                })
        };

        assert!(
            pos_of(tl_grandchild_id) < pos_of(tl_below_id),
            "Nested place_below grandchild must precede its parent subsurface: {emitted:?}."
        );
        assert!(
            pos_of(tl_above_id) < pos_of(tl_parent_id),
            "place_above toplevel child must precede parent: {emitted:?}."
        );
        assert!(
            pos_of(tl_below_id) < pos_of(tl_parent_id),
            "place_below toplevel child must precede parent: {emitted:?}."
        );
        assert!(
            pos_of(pop_above_id) < pos_of(pop_parent_id),
            "place_above popup child must precede parent: {emitted:?}."
        );
        assert!(
            pos_of(pop_below_id) < pos_of(pop_parent_id),
            "place_below popup child must precede parent: {emitted:?}."
        );
    }
}
