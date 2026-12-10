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

//! Handlers for events from Smithay.

pub(crate) mod idle_inhibit;
pub(crate) mod idle_notify;
pub mod keyboard_shortcuts_inhibit;
pub mod pointer_constraints;
mod pointer_warp;
mod seat;
pub(crate) mod session_management;
mod surface;
mod system_bell;
pub(crate) mod tablet;
#[cfg(test)]
mod tests;
pub mod text_input;
pub(crate) mod toplevel_icon;
mod toplevel_tag;
pub(crate) mod xdg_activation;
pub(crate) mod xdg_dialog;
pub(crate) mod xdg_foreign;
mod xdg_shell;
pub(crate) mod xdg_toplevel_drag;

pub use idle_inhibit::IdleInhibitManagerState;
pub use idle_notify::IdleNotifyManagerState;
pub use keyboard_shortcuts_inhibit::KeyboardShortcutsInhibitManagerState;
pub use pointer_constraints::PointerConstraintsManagerState;
pub use session_management::SessionManagementState;
use smithay::backend::allocator::Buffer;
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::output::Output;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::protocol::wl_buffer;
use smithay::reexports::wayland_server::protocol::wl_output;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::dmabuf::DmabufGlobal;
use smithay::wayland::dmabuf::DmabufHandler;
use smithay::wayland::dmabuf::DmabufState;
use smithay::wayland::dmabuf::ImportNotifier;
use smithay::wayland::dmabuf::get_dmabuf;
use smithay::wayland::output::OutputHandler;
use smithay::wayland::shm::ShmHandler;
use smithay::wayland::shm::ShmState;
pub use surface::CommitOutcome;
pub(crate) use surface::EncodeBufferOutcome;
pub(crate) use surface::ScanDamage;
pub use surface::commit;
pub use surface::commit_impl;
pub(crate) use surface::committed_subsurface_location;
pub(crate) use surface::get_surface_z_order;
pub use surface::set_alpha_multiplier;
pub use surface::set_blur_region;
pub use surface::set_content_type;
pub use surface::set_regions;
pub use surface::set_transformation;
pub use surface::set_viewport_state;
pub(crate) use surface::sync_subsurface_role;
pub use tablet::TabletManagerState;
pub use text_input::TextInputManagerState;
pub use toplevel_icon::XdgToplevelIconManagerState;
use wprs_proto::prelude::*;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::SendType;
use wprs_proto::serialization::SerializerWriter;
pub use xdg_activation::XdgActivationManagerState;
pub use xdg_dialog::XdgDialogManagerState;
pub use xdg_foreign::XdgForeignManagerState;
pub use xdg_shell::set_xdg_surface_attributes;
pub use xdg_shell::set_xdg_toplevel_attributes;
pub use xdg_toplevel_drag::XdgToplevelDragManagerState;

use crate::server::WprsServerState;
use crate::server::dmabuf;
use crate::server::dmabuf::WprsSyncobjHandler;
use crate::server::dmabuf::WprsSyncobjState;

pub struct ClientState {
    id: ClientId,
    compositor_state: CompositorClientState,
    pub writer: SerializerWriter<Request>,
}

impl ClientState {
    pub fn new(writer: SerializerWriter<Request>) -> Self {
        Self {
            id: ClientId::next(),
            compositor_state: CompositorClientState::default(),
            writer,
        }
    }

    pub fn id(&self) -> ClientId {
        self.id
    }
}

impl ClientData for ClientState {
    #[instrument(skip(self), fields(id = self.id.0), level = "debug")]
    fn initialized(&self, client_id: BackendClientId) {}

    #[instrument(skip(self), fields(id = self.id.0), level = "debug")]
    fn disconnected(&self, client_id: BackendClientId, reason: DisconnectReason) {
        self.writer
            .send(SendType::Object(Request::ClientDisconnected(self.id)));
    }
}

impl BufferHandler for WprsServerState {
    #[instrument(skip(self), level = "debug")]
    fn buffer_destroyed(&mut self, buffer: &wl_buffer::WlBuffer) {
        self.toplevel_icon_manager_state.on_buffer_destroyed(buffer);
        if let Ok(dmabuf) = get_dmabuf(buffer) {
            let weak = dmabuf.weak();
            #[cfg(feature = "vulkan")]
            if let Some(backend) = self.dmabuf_backend.as_ref() {
                backend.notify_buffer_destroyed(weak.clone());
            }
            if let Some(local_buf_id) = self
                .session
                .as_mut()
                .and_then(|session| session.local_dmabuf.as_mut())
                .and_then(|local_dmabuf| local_dmabuf.on_buffer_destroyed(&weak))
            {
                self.serializer.writer().send(SendType::Object(
                    Request::LocalDmabufDestroyBuffer { local_buf_id },
                ));
            }
        }
    }
}

impl ShmHandler for WprsServerState {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

impl DmabufHandler for WprsServerState {
    fn dmabuf_state(&mut self) -> &mut DmabufState {
        &mut self.dmabuf_state
    }

    #[instrument(skip(self, _global, dmabuf, notifier), level = "debug")]
    fn dmabuf_imported(
        &mut self,
        _global: &DmabufGlobal,
        dmabuf: Dmabuf,
        notifier: ImportNotifier,
    ) {
        let local_passthrough_ok = self
            .session
            .as_ref()
            .and_then(|session| session.local_dmabuf.as_ref())
            .is_some_and(|local_dmabuf| local_dmabuf.supports_dmabuf(&dmabuf))
            && dmabuf::dmabuf_buffer_metadata(&dmabuf).is_ok();
        let import_ok = local_passthrough_ok
            || dmabuf::validate_dmabuf_import(&dmabuf, &self.dmabuf_supported_formats).is_ok();
        if import_ok {
            if let Err(err) = notifier.successful::<Self>() {
                debug!(
                    ?err,
                    "Client disconnected before dmabuf import notification completed."
                );
            }
        } else {
            debug!(
                format = ?dmabuf.format(),
                size = ?dmabuf.size(),
                "Rejected zwp_linux_dmabuf_v1 buffer import."
            );
            notifier.failed();
        }
    }
}

impl WprsSyncobjHandler for WprsServerState {
    fn wprs_syncobj_state(&mut self) -> Option<&mut WprsSyncobjState> {
        #[cfg(feature = "dmabuf")]
        if let Some(syncobj) = self
            .dmabuf_backend
            .as_mut()
            .and_then(|backend| backend.drm_syncobj_state.as_mut())
        {
            return Some(syncobj);
        }
        self.local_passthrough_syncobj_state.as_mut()
    }

    fn on_syncobj_timeline_destroyed(&mut self, server_timeline_id: u64) {
        if let Some(timeline_id) = self
            .session
            .as_mut()
            .and_then(|session| session.local_dmabuf.as_mut())
            .and_then(|local_dmabuf| local_dmabuf.on_timeline_destroyed(server_timeline_id))
        {
            self.serializer
                .writer()
                .send(SendType::Object(Request::LocalDmabufDestroyTimeline {
                    timeline_id,
                }));
        }
    }
}

impl WprsServerState {
    pub(crate) fn output_id_for_wl_output(&self, wl_output: &wl_output::WlOutput) -> Option<u32> {
        let output = Output::from_resource(wl_output)?;
        self.outputs
            .iter()
            .find_map(|(&id, (candidate, _))| (*candidate == output).then_some(id))
    }

    pub(crate) fn client_wl_output_for_id(
        &self,
        surface: &WlSurface,
        output_id: u32,
    ) -> Option<wl_output::WlOutput> {
        let client = surface.client()?;
        self.outputs
            .get(&output_id)
            .and_then(|(output, _)| output.client_outputs(&client).next())
    }
}

impl OutputHandler for WprsServerState {}

smithay::delegate_dispatch2!(WprsServerState);
