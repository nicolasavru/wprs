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
use crate::server::DrainedDirtySync;
use crate::server::LockedSurfaceState;
use crate::server::WprsServerState;

impl BufferHandler for WprsServerState {
    #[instrument(skip(self), level = "debug")]
    fn buffer_destroyed(&mut self, buffer: &wl_buffer::WlBuffer) {}
}

impl WprsServerState {
    fn send_toplevel_request(&self, toplevel: &ToplevelSurface, payload: ToplevelRequestPayload) {
        let surface = toplevel.wl_surface();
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
        // If client() returns None, the surface was already destroyed and an
        // appropriate message would have been sent to the client, so we don't
        // need to worry about destroying the toplevel,
        if toplevel.wl_surface().client().is_some() {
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
        // If client() returns None, the surface was already destroyed and an
        // appropriate message would have been sent to the client, so we don't
        // need to worry about destroying the popup,
        if let Some(client) = popup.wl_surface().client() {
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
        };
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
        popup.send_repositioned(token);

        let surface = popup.wl_surface();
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

    // Smithay's `Transaction::apply` commits synchronized descendants before
    // their desynchronized parent: each sync descendant sends its buffer/Commit
    // and marks `sync_tree`, and the desync parent drains those marks here to
    // force `Commit(parent)` so `wprsc`'s `commit_sync_children` flushes them.
    let drained_dirty = if sync {
        DrainedDirtySync::empty()
    } else if let Some(session) = state.session.as_mut() {
        session.sync_tree.drain_dirty_descendants(surface)
    } else {
        DrainedDirtySync::empty()
    };
    let children_dirty = !drained_dirty.is_empty();

    let res = state
        .insert_surface(surface)
        .location(loc!())
        .and_then(|()| {
            compositor::with_states(surface, |surface_data| {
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
            .location(loc!())
        });
    let sent = match res {
        Ok(sent) => sent,
        Err(err) => {
            // Restore drained descendant marks so an errored parent commit does
            // not leave already-applied sync children unflushed.
            if let Some(session) = state.session.as_mut() {
                session.sync_tree.restore_dirty(drained_dirty);
            }
            return Err(err);
        },
    };
    if let Some(session) = state.session.as_mut() {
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
            compositor_utils::with_buffer_contents(buffer, |data, spec| {
                surface_state.set_buffer(&spec, data, &mut state.compressor)
            })
            .location(loc!())?
            .location(loc!())?;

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
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
    use smithay::wayland::compositor;
    use smithay::wayland::compositor::CompositorClientState;
    use smithay::wayland::compositor::CompositorHandler;
    use smithay::wayland::compositor::CompositorState;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::QueueHandle;
    use smithay_client_toolkit::reexports::client::delegate_noop;
    use smithay_client_toolkit::reexports::client::protocol::wl_callback;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface;

    use super::*;
    use crate::serialization::ClientId as WireClientId;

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

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_indexed_xdg_shell_lookups_track_create_destroy_and_reuse() {
        use smithay::reexports::calloop::EventLoop;
        use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_popup;
        use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner;
        use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
        use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
        use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;

        use crate::serialization::Serializer;

        #[derive(Default)]
        struct XdgClient {
            compositor: Option<wl_compositor::WlCompositor>,
            wm_base: Option<xdg_wm_base::XdgWmBase>,
        }

        impl Dispatch<wl_registry::WlRegistry, ()> for XdgClient {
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
                {
                    if interface == "wl_compositor" {
                        state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                    } else if interface == "xdg_wm_base" {
                        state.wm_base = Some(registry.bind(name, version.min(5), qh, ()));
                    }
                }
            }
        }

        impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for XdgClient {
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

        delegate_noop!(XdgClient: ignore wl_compositor::WlCompositor);
        delegate_noop!(XdgClient: ignore wl_surface::WlSurface);
        delegate_noop!(XdgClient: ignore xdg_wm_base::XdgWmBase);
        delegate_noop!(XdgClient: ignore xdg_positioner::XdgPositioner);
        delegate_noop!(XdgClient: ignore xdg_surface::XdgSurface);
        delegate_noop!(XdgClient: ignore xdg_toplevel::XdgToplevel);
        delegate_noop!(XdgClient: ignore xdg_popup::XdgPopup);

        let rt = |display: &mut Display<WprsServerState>,
                  state: &mut WprsServerState,
                  conn: &Connection,
                  queue: &mut EventQueue<XdgClient>,
                  client: &mut XdgClient| {
            let done = Arc::new(AtomicBool::new(false));
            let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
            conn.flush().unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
            while !done.load(Ordering::Acquire) {
                if let Some(guard) = conn.prepare_read() {
                    let _ = guard.read();
                }
                queue.dispatch_pending(client).unwrap();
                display.dispatch_clients(state).unwrap();
                display.flush_clients().unwrap();
            }
        };

        let mut display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let (serializer, _rx) = Serializer::new_test();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            false,
            Duration::from_millis(16),
            false,
        )
        .unwrap();
        assert!(state.seat.get_keyboard().is_some());
        assert!(state.seat.get_pointer().is_some());

        let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
        let writer = state.serializer.writer().into_inner();
        display
            .handle()
            .insert_client(srv_sock, Arc::new(ClientState::new(writer)))
            .unwrap();

        let conn = Connection::from_socket(cli_sock).unwrap();
        let mut queue: EventQueue<XdgClient> = conn.new_event_queue();
        let qh = queue.handle();
        let mut client = XdgClient::default();
        let _reg = conn.display().get_registry(&qh, ());
        rt(&mut display, &mut state, &conn, &mut queue, &mut client);

        let comp = client.compositor.clone().unwrap();
        let wm = client.wm_base.clone().unwrap();

        // Unknown surface IDs return None in O(1).
        assert!(state.find_toplevel_surface(WlSurfaceId(999_999)).is_none());
        assert!(state.find_popup_surface(WlSurfaceId(999_999)).is_none());

        // Creating an xdg_toplevel indexes it immediately (before commit).
        let tl_surf = comp.create_surface(&qh, ());
        let tl_xdg = wm.get_xdg_surface(&tl_surf, &qh, ());
        let tl = tl_xdg.get_toplevel(&qh, ());
        rt(&mut display, &mut state, &conn, &mut queue, &mut client);
        assert_eq!(state.toplevel_surfaces.len(), 1);
        let tl_id = *state.object_map.keys().next().unwrap();
        assert!(state.find_toplevel_surface(tl_id).is_some());
        assert!(state.find_popup_surface(tl_id).is_none());

        // Creating a popup indexes it cleanly too.
        let pos = wm.create_positioner(&qh, ());
        pos.set_size(100, 50);
        pos.set_anchor_rect(0, 0, 10, 10);
        let pop_surf = comp.create_surface(&qh, ());
        let pop_xdg = wm.get_xdg_surface(&pop_surf, &qh, ());
        let pop = pop_xdg.get_popup(Some(&tl_xdg), &pos, &qh, ());
        rt(&mut display, &mut state, &conn, &mut queue, &mut client);
        assert_eq!(state.popup_surfaces.len(), 1);
        let pop_id = *state.object_map.keys().find(|&&id| id != tl_id).unwrap();
        assert!(state.find_popup_surface(pop_id).is_some());

        // Destroying popup & toplevel removes them from the index.
        pop.destroy();
        pop_xdg.destroy();
        pop_surf.destroy();
        rt(&mut display, &mut state, &conn, &mut queue, &mut client);
        assert!(state.popup_surfaces.is_empty());
        assert!(state.find_popup_surface(pop_id).is_none());

        tl.destroy();
        tl_xdg.destroy();
        tl_surf.destroy();
        rt(&mut display, &mut state, &conn, &mut queue, &mut client);
        assert!(state.toplevel_surfaces.is_empty());
        assert!(state.find_toplevel_surface(tl_id).is_none());

        // Reusing a fresh toplevel allocates a new WlSurfaceId and resolves cleanly.
        let tl2_surf = comp.create_surface(&qh, ());
        let tl2_xdg = wm.get_xdg_surface(&tl2_surf, &qh, ());
        let _tl2 = tl2_xdg.get_toplevel(&qh, ());
        rt(&mut display, &mut state, &conn, &mut queue, &mut client);
        assert_eq!(state.toplevel_surfaces.len(), 1);
        let tl2_id = *state.object_map.keys().next().unwrap();
        assert_ne!(tl2_id, tl_id);
        assert!(state.find_toplevel_surface(tl2_id).is_some());
        assert!(state.find_toplevel_surface(tl_id).is_none());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_move_and_resize_serial_lookup_is_nondestructive() {
        use smithay::reexports::calloop::EventLoop;
        use smithay_client_toolkit::reexports::client::protocol::wl_seat as cli_wl_seat;
        use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
        use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
        use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;

        use crate::serialization::Event;
        use crate::serialization::RecvType;
        use crate::serialization::Serializer;

        #[derive(Default)]
        struct SerialClient {
            compositor: Option<wl_compositor::WlCompositor>,
            wm_base: Option<xdg_wm_base::XdgWmBase>,
            seat: Option<cli_wl_seat::WlSeat>,
        }

        impl Dispatch<wl_registry::WlRegistry, ()> for SerialClient {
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
                {
                    match interface.as_str() {
                        "wl_compositor" => {
                            state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                        },
                        "xdg_wm_base" => {
                            state.wm_base = Some(registry.bind(name, version.min(5), qh, ()));
                        },
                        "wl_seat" => {
                            state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                        },
                        _ => {},
                    }
                }
            }
        }

        impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for SerialClient {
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

        delegate_noop!(SerialClient: ignore wl_compositor::WlCompositor);
        delegate_noop!(SerialClient: ignore wl_surface::WlSurface);
        delegate_noop!(SerialClient: ignore xdg_wm_base::XdgWmBase);
        delegate_noop!(SerialClient: ignore xdg_surface::XdgSurface);
        delegate_noop!(SerialClient: ignore xdg_toplevel::XdgToplevel);
        delegate_noop!(SerialClient: ignore cli_wl_seat::WlSeat);

        let rt = |display: &mut Display<WprsServerState>,
                  state: &mut WprsServerState,
                  conn: &Connection,
                  queue: &mut EventQueue<SerialClient>,
                  client: &mut SerialClient| {
            let done = Arc::new(AtomicBool::new(false));
            let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
            conn.flush().unwrap();
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
            while !done.load(Ordering::Acquire) {
                if let Some(guard) = conn.prepare_read() {
                    let _ = guard.read();
                }
                queue.dispatch_pending(client).unwrap();
                display.dispatch_clients(state).unwrap();
                display.flush_clients().unwrap();
            }
        };

        let mut display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let (serializer, rx) = Serializer::new_test();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            false,
            Duration::from_millis(16),
            false,
        )
        .unwrap();
        state.handle_event(RecvType::Object(Event::WprsClientConnect));

        let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
        let writer = state.serializer.writer().into_inner();
        display
            .handle()
            .insert_client(srv_sock, Arc::new(ClientState::new(writer)))
            .unwrap();

        let conn = Connection::from_socket(cli_sock).unwrap();
        let mut queue: EventQueue<SerialClient> = conn.new_event_queue();
        let qh = queue.handle();
        let mut client = SerialClient::default();
        let _reg = conn.display().get_registry(&qh, ());
        rt(&mut display, &mut state, &conn, &mut queue, &mut client);

        let comp = client.compositor.clone().unwrap();
        let wm = client.wm_base.clone().unwrap();
        let seat = client.seat.clone().unwrap();

        let surf = comp.create_surface(&qh, ());
        let xdg = wm.get_xdg_surface(&surf, &qh, ());
        let tl = xdg.get_toplevel(&qh, ());
        rt(&mut display, &mut state, &conn, &mut queue, &mut client);

        let server_serial = state.session_mut().serial_map.insert(777);
        while rx.try_recv().is_ok() {}

        tl._move(&seat, u32::from(server_serial));
        tl.resize(
            &seat,
            u32::from(server_serial),
            xdg_toplevel::ResizeEdge::BottomRight,
        );
        rt(&mut display, &mut state, &conn, &mut queue, &mut client);

        let payloads: Vec<ToplevelRequestPayload> = rx
            .try_iter()
            .filter_map(|msg| match msg {
                SendType::Object(Request::Toplevel(req)) => Some(req.payload),
                _ => None,
            })
            .collect();
        assert_eq!(payloads.len(), 2);
        assert!(matches!(
            payloads[0],
            ToplevelRequestPayload::Move(Move { serial: 777 })
        ));
        assert!(matches!(
            payloads[1],
            ToplevelRequestPayload::Resize(Resize { serial: 777, .. })
        ));
    }
}
