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

mod data_device;
mod seat;
mod surface;
#[cfg(test)]
mod tests;
mod xdg_shell;

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use crossbeam_channel::Sender;
pub(crate) use data_device::DndGrab;
pub(crate) use data_device::RemoteDndSource;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::protocol::wl_buffer;
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::output::OutputHandler;
use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
use smithay::wayland::shm::ShmHandler;
use smithay::wayland::shm::ShmState;
pub use surface::commit;
pub use surface::commit_impl;
pub use surface::get_child_positions;
pub(crate) use surface::get_surface_z_order;
pub(crate) use surface::is_client_disconnected;
pub use surface::set_regions;
pub use surface::set_transformation;
pub use surface::set_viewport_state;
pub(crate) use surface::sync_subsurface_role;
pub use xdg_shell::set_xdg_surface_attributes;
pub use xdg_shell::set_xdg_toplevel_attributes;

use crate::channel_utils::DiscardingSender;
use crate::prelude::*;
use crate::serialization;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::server::WprsServerState;

pub struct ClientState {
    id: serialization::ClientId,
    compositor_state: CompositorClientState,
    pub writer: DiscardingSender<Sender<SendType<Request>>>,
    disconnected: AtomicBool,
}

impl ClientState {
    pub fn new(writer: DiscardingSender<Sender<SendType<Request>>>) -> Self {
        Self {
            id: serialization::ClientId::next(),
            compositor_state: CompositorClientState::default(),
            writer,
            disconnected: AtomicBool::new(false),
        }
    }

    pub fn id(&self) -> serialization::ClientId {
        self.id
    }

    pub(crate) fn is_disconnected(&self) -> bool {
        self.disconnected.load(Ordering::Acquire)
    }
}

impl ClientData for ClientState {
    #[instrument(skip(self), fields(id = self.id.0), level = "debug")]
    fn initialized(&self, client_id: BackendClientId) {}

    #[instrument(skip(self), fields(id = self.id.0), level = "debug")]
    fn disconnected(&self, client_id: BackendClientId, reason: DisconnectReason) {
        if self.disconnected.swap(true, Ordering::AcqRel) {
            return;
        }
        self.writer
            .send(SendType::Object(Request::ClientDisconnected(self.id)))
            // This should be infallible, writer is an InfallibleWriter,
            // but we can't put an InfallibleWriter into ClientState
            // for ClientData trait API reasons.
            .unwrap();
    }
}

impl BufferHandler for WprsServerState {
    #[instrument(skip(self), level = "debug")]
    fn buffer_destroyed(&mut self, buffer: &wl_buffer::WlBuffer) {}
}

impl ShmHandler for WprsServerState {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

impl PointerConstraintsHandler for WprsServerState {}

impl OutputHandler for WprsServerState {}

smithay::delegate_dispatch2!(WprsServerState);
