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

//! Compositor surface commit and subsurface handlers.

use std::mem;
use std::time::Duration;

use smithay::backend::renderer::utils::on_commit_buffer_handler;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_shm;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::compositor;
use smithay::wayland::compositor::BufferAssignment as SmithayBufferAssignment;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::SubsurfaceCachedState;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::viewporter::ViewportCachedState;

use super::ClientState;
use super::xdg_shell::set_xdg_surface_attributes;
use super::xdg_shell::set_xdg_toplevel_attributes;
use crate::compositor_utils;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::geometry::Point;
use crate::serialization::wayland::BufferAssignment;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::Region;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SubSurfaceState;
use crate::serialization::wayland::SubsurfacePosition;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::Transform;
use crate::serialization::wayland::ViewportState;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::LockedSurfaceState;
use crate::server::WprsServerState;
use crate::server::proto_conv::ClientIdExt;
use crate::server::proto_conv::FromSmithay;
use crate::server::proto_conv::IntoSmithay;
use crate::server::proto_conv::SurfaceStateExt;
use crate::server::proto_conv::WlSurfaceIdExt;

impl CompositorHandler for WprsServerState {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client.get_data::<ClientState>().unwrap().compositor_state
    }

    fn new_surface(&mut self, surface: &WlSurface) {
        // Capture `ClientId` while `surface.client()` is still live so
        // `destroyed` can clean up uncommitted wire-exposed placeholders
        // (whose `Resource::client()` returns `None` once destroyed).
        let client = surface
            .client()
            .expect("wl_compositor.create_surface dispatches from a live client");
        let client_id = ClientId::from_client(&client);
        compositor::with_states(surface, |surface_data| {
            surface_data
                .data_map
                .insert_if_missing_threadsafe(|| client_id);
        });
    }

    #[instrument(skip(self), level = "debug")]
    fn commit(&mut self, surface: &WlSurface) {
        commit(surface, self).log_and_ignore(loc!());
    }

    fn destroyed(&mut self, surface: &WlSurface) {
        // Surfaces inserted via `insert_surface` (committed, xdg_shell, and
        // cursor surfaces) install `LockedSurfaceState` and emit `Destroyed`
        // via `surface_destruction_callback`. Uncommitted surfaces with a
        // minted `WlSurfaceId` (e.g., placeholder subsurface children/parents,
        // DnD icons, or descendants walked by
        // `SyncTreeTracker::drain_dirty_descendants`) emit `Destroyed` here so
        // placeholders do not leak on `wprsc` until client disconnect; `wprsc`
        // ignores unknown IDs.
        let uncommitted_exposed = compositor::with_states(surface, |surface_data| {
            if surface_data.data_map.get::<LockedSurfaceState>().is_some() {
                return None;
            }
            let surface_id = *surface_data.data_map.get::<WlSurfaceId>()?;
            let client = *surface_data
                .data_map
                .get::<ClientId>()
                .expect("ClientId inserted in new_surface");
            Some(ClientSurface {
                client,
                surface: surface_id,
            })
        });
        if let Some(client_surface) = uncommitted_exposed {
            self.serializer
                .writer()
                .send(SendType::Object(Request::Surface(SurfaceRequest {
                    surface: client_surface,
                    payload: SurfaceRequestPayload::Destroyed,
                })));
        }
    }
}

#[instrument(ret, level = "debug")]
pub fn get_child_positions(surface: &WlSurface) -> Vec<SubsurfacePosition> {
    compositor::get_children(surface)
        .iter()
        .map(|child| {
            compositor::with_states(child, |surface_data| SubsurfacePosition {
                id: WlSurfaceId::from_surface_data(surface_data),
                position: Point::from_smithay(
                    surface_data
                        .cached_state
                        .get::<SubsurfaceCachedState>()
                        .pending()
                        .location,
                ),
            })
        })
        .collect()
}

pub(crate) fn get_surface_z_order(surface: &WlSurface) -> Vec<SubsurfacePosition> {
    let mut surface_order = get_child_positions(surface);
    // TODO: get actual surface position, for now put it at the end
    surface_order.push(SubsurfacePosition {
        id: WlSurfaceId::from_surface(surface),
        position: (0, 0).into(),
    });
    surface_order
}

pub(crate) fn sync_subsurface_role(
    surface_state: &mut SurfaceState,
    is_subsurface_role: bool,
    parent_id: Option<WlSurfaceId>,
) {
    if !is_subsurface_role {
        return;
    }

    match parent_id {
        Some(parent_id) => match &mut surface_state.role {
            Some(Role::SubSurface(subsurface_state)) => {
                subsurface_state.parent = parent_id;
            },
            _ => {
                surface_state.role = Some(Role::SubSurface(SubSurfaceState::new(parent_id)));
            },
        },
        None => {
            debug!("NO PARENT FOR SUBSURFACE {:?}", surface_state);
            surface_state.role = None;
        },
    }
}

#[instrument(skip_all, level = "debug")]
pub fn commit(surface: &WlSurface, state: &mut WprsServerState) -> Result<()> {
    let surface_order = get_surface_z_order(surface);

    // TODO: https://github.com/Smithay/smithay/issues/538 - move into commit.
    let parent = compositor::get_parent(surface);
    // Smithay resets `SubsurfaceState::sync` to `true` when `wl_subsurface` is
    // destroyed while clearing `parent`; a parentless surface has no ancestor
    // to flush it.
    let sync = parent.is_some() && compositor::is_sync_subsurface(surface);
    let parent_id = parent.as_ref().map(WlSurfaceId::from_surface);
    let surface_id = WlSurfaceId::from_surface(surface);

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
    surface_state.input_region = surface_attributes
        .input_region
        .as_ref()
        .map(Region::from_smithay);
    surface_state.opaque_region = surface_attributes
        .opaque_region
        .as_ref()
        .map(Region::from_smithay);
}

#[instrument(skip_all, level = "debug")]
pub fn set_transformation(
    surface_attributes: &SurfaceAttributes,
    surface_state: &mut SurfaceState,
) {
    surface_state.buffer_scale = surface_attributes.buffer_scale;
    surface_state.buffer_transform =
        Some(Transform::from_smithay(surface_attributes.buffer_transform));
}

pub fn set_viewport_state(viewport_state: &ViewportCachedState, surface_state: &mut SurfaceState) {
    surface_state.viewport_state = Some(ViewportState::from_smithay(viewport_state));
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
    let tracked = &mut surface_data
        .data_map
        .get::<LockedSurfaceState>()
        .location(loc!())?
        .0
        .lock()
        .unwrap();
    let connected = state.is_connected();
    let surface_id = tracked.state.id;
    let was_committed = state
        .active_session()
        .is_some_and(|session| session.is_surface_committed(surface_id));
    let was_dirty = tracked.dirty;
    let had_buffer_before = tracked.has_committed && tracked.state.buffer.is_some();
    let prev_without_buffer = connected.then(|| tracked.state.clone_without_buffer());
    let surface_state = &mut tracked.state;

    sync_subsurface_role(
        surface_state,
        matches!(surface_data.role, Some("subsurface")),
        parent_id,
    );

    surface_state.z_ordered_children = surface_order;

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
            subsurface_state.location = Point::from_smithay(
                surface_data
                    .cached_state
                    .get::<SubsurfaceCachedState>()
                    .pending()
                    .location,
            );
        },
        Some(Role::XdgToplevel(toplevel_state)) => {
            set_xdg_toplevel_attributes(surface_data, toplevel_state).location(loc!())?;
        },
        Some(Role::XdgPopup(_)) => {},
        None => {},
    }

    // TODO: make a function and dedupe with compositor.rs.
    debug!("buffer assignment: {:?}", &surface_attributes.buffer);
    let mut has_new_buffer = false;
    let mut buffer_removed = false;
    match &surface_attributes.buffer {
        Some(SmithayBufferAssignment::NewBuffer(buffer)) => {
            match compositor_utils::with_buffer_contents(buffer, |data, spec| {
                surface_state.set_smithay_buffer(&spec, data, &mut state.compressor)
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
            has_new_buffer = true;
        },
        Some(SmithayBufferAssignment::Removed) => {
            surface_state.buffer = None;
            buffer_removed = had_buffer_before;
        },
        None => {},
    }

    let raw_damage = mem::take(&mut surface_attributes.damage);
    let unmapped_xdg_surface = buffer_removed
        && matches!(
            surface_state.role,
            Some(Role::XdgToplevel(_) | Role::XdgPopup(_))
        );
    tracked.has_committed = true;

    let Some(prev_without_buffer) = prev_without_buffer else {
        if unmapped_xdg_surface {
            tracked.dirty = true;
        }
        return Ok(false);
    };

    // This needs to be a clone_without_buffer, the extra copy of the buffer
    // data arc will cause a deadlock otherwise.
    let mut surface_state_to_send = tracked.state.clone_without_buffer();
    if buffer_removed {
        surface_state_to_send.buffer = Some(BufferAssignment::Removed);
    }
    if !has_new_buffer
        && !buffer_removed
        && was_committed
        && !was_dirty
        && surface_state_to_send == prev_without_buffer
        && !children_dirty
    {
        return Ok(false);
    }

    if has_new_buffer {
        let raw_buffer_to_send = surface_state_to_send
            .update_with_external_buffer(&tracked.state.buffer)
            .location(loc!())?;

        state
            .serializer
            .writer()
            .send(SendType::RawBuffer(raw_buffer_to_send));
    }

    let buffer_size = tracked
        .state
        .buffer
        .as_ref()
        .and_then(BufferAssignment::as_new)
        .map(|buffer| (buffer.metadata.width, buffer.metadata.height));
    let damage = compositor_utils::damage_to_buffer_rects(
        &raw_damage,
        tracked.state.buffer_scale,
        tracked
            .state
            .buffer_transform
            .unwrap_or(Transform::Normal)
            .into_smithay(),
        tracked.state.viewport_state.as_ref(),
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
    if let Some(session) = state.active_session_mut() {
        session.mark_surface_committed(surface_id);
    }
    // Keep `dirty = true` after an `xdg_shell` unmap (`attach(NULL)`) so the
    // subsequent bufferless remap commit is not deduplicated away.
    tracked.dirty = unmapped_xdg_surface;
    Ok(true)
}
