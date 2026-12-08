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
pub(crate) mod keyboard_shortcuts_inhibit;
pub(crate) mod pointer_constraints;
mod pointer_warp;
mod seat;
pub(crate) mod session_management;
mod surface;
mod system_bell;
pub(crate) mod tablet;
#[cfg(test)]
mod tests;
pub(crate) mod text_input;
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
#[cfg(feature = "dmabuf")]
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
#[cfg(feature = "dmabuf")]
use smithay::wayland::dmabuf::DmabufGlobal;
#[cfg(feature = "dmabuf")]
use smithay::wayland::dmabuf::DmabufHandler;
#[cfg(feature = "dmabuf")]
use smithay::wayland::dmabuf::DmabufState;
#[cfg(feature = "dmabuf")]
use smithay::wayland::dmabuf::ImportNotifier;
#[cfg(feature = "dmabuf")]
use smithay::wayland::drm_syncobj::DrmSyncobjHandler;
#[cfg(feature = "dmabuf")]
use smithay::wayland::drm_syncobj::DrmSyncobjState;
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
pub use xdg_activation::XdgActivationManagerState;
pub use xdg_dialog::XdgDialogManagerState;
pub use xdg_foreign::XdgForeignManagerState;
pub use xdg_shell::set_xdg_surface_attributes;
pub use xdg_shell::set_xdg_toplevel_attributes;
pub use xdg_toplevel_drag::XdgToplevelDragManagerState;

use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::SerializerWriter;
use crate::server::WprsServerState;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf;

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
    }
}

impl ShmHandler for WprsServerState {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

#[cfg(feature = "dmabuf")]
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
        match dmabuf::validate_dmabuf_import(&dmabuf, &self.dmabuf_supported_formats) {
            Ok(_) => {
                if let Err(err) = notifier.successful::<Self>() {
                    debug!(
                        ?err,
                        "Client disconnected before dmabuf import notification completed."
                    );
                }
            },
            Err(err) => {
                debug!(?err, "Rejected zwp_linux_dmabuf_v1 buffer import.");
                notifier.failed();
            },
        }
    }
}

#[cfg(feature = "dmabuf")]
impl DrmSyncobjHandler for WprsServerState {
    fn drm_syncobj_state(&mut self) -> Option<&mut DrmSyncobjState> {
        self.dmabuf_backend
            .as_mut()
            .and_then(|backend| backend.drm_syncobj_state.as_mut())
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
