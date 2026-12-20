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

pub(crate) mod color_management;
pub(crate) mod color_representation;
mod cursor_shape;
pub(crate) mod fifo_commit_timing;
#[cfg(test)]
mod fixes_tests;
pub(crate) mod idle_inhibit;
pub(crate) mod idle_notify;
pub(crate) mod keyboard_shortcuts_inhibit;
#[cfg(test)]
mod output_hotplug_tests;
pub(crate) mod pointer_constraints;
mod pointer_warp;
#[cfg(test)]
mod presentation_tests;
mod seat;
pub(crate) mod session_management;
mod surface;
mod system_bell;
pub(crate) mod tablet;
pub(crate) mod tearing_control;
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

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

pub use color_management::ColorManagementState;
pub use color_representation::ColorRepresentationManagerState;
pub use cursor_shape::WprsCursorShapeManagerState;
pub use fifo_commit_timing::CommitTimingManagerState;
pub use fifo_commit_timing::FifoManagerState;
pub use idle_inhibit::IdleInhibitManagerState;
pub use idle_notify::IdleNotifyManagerState;
pub use keyboard_shortcuts_inhibit::KeyboardShortcutsInhibitManagerState;
pub use pointer_constraints::PointerConstraintsManagerState;
pub use session_management::SessionManagementState;
use smithay::backend::allocator::Buffer;
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::reexports::calloop::ping::Ping;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::protocol::wl_buffer;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::dmabuf::DmabufFeedback;
use smithay::wayland::dmabuf::DmabufGlobal;
use smithay::wayland::dmabuf::DmabufHandler;
use smithay::wayland::dmabuf::DmabufState;
use smithay::wayland::dmabuf::ImportNotifier;
use smithay::wayland::dmabuf::get_dmabuf;
use smithay::wayland::output::OutputHandler;
use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
use smithay::wayland::shm::ShmHandler;
use smithay::wayland::shm::ShmState;
pub(crate) use surface::EncodeBufferOutcome;
pub(crate) use surface::ScanDamage;
pub use surface::commit;
pub(crate) use surface::committed_subsurface_location;
pub(crate) use surface::get_surface_z_order;
#[cfg(test)]
pub(crate) use surface::is_viewport_source_within_buffer;
pub use surface::set_alpha_multiplier;
pub use surface::set_blur_region;
pub use surface::set_content_type;
pub use surface::set_presentation_hint;
pub use surface::set_regions;
pub use surface::set_transformation;
pub use surface::set_viewport_state;
pub(crate) use surface::sync_subsurface_role;
pub use tablet::TabletManagerState;
pub use tearing_control::TearingControlManagerState;
pub use text_input::TextInputManagerState;
pub use toplevel_icon::XdgToplevelIconManagerState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::SerializerWriter;
use wprs_protocol::serialization::wayland::WlSurfaceId;
pub use xdg_activation::XdgActivationManagerState;
pub use xdg_dialog::XdgDialogManagerState;
pub use xdg_foreign::XdgForeignManagerState;
pub use xdg_shell::set_xdg_surface_attributes;
pub use xdg_shell::set_xdg_toplevel_attributes;
pub use xdg_toplevel_drag::XdgToplevelDragManagerState;

use crate::proto_conv::WlSurfaceIdExt;
use crate::server::WprsServerState;
use crate::server::dmabuf;
use crate::server::dmabuf::WprsSyncobjHandler;
use crate::server::dmabuf::WprsSyncobjState;

pub struct ClientState {
    id: serialization::ClientId,
    pub(crate) compositor_state: CompositorClientState,
    pub writer: SerializerWriter<Request>,
    disconnected: AtomicBool,
    dead_clients: Option<(Arc<Mutex<Vec<BackendClientId>>>, Ping)>,
}

impl ClientState {
    pub fn new(writer: SerializerWriter<Request>) -> Self {
        Self {
            id: serialization::ClientId::next(),
            compositor_state: CompositorClientState::default(),
            writer,
            disconnected: AtomicBool::new(false),
            dead_clients: None,
        }
    }

    pub fn new_with_dead_client_queue(
        writer: SerializerWriter<Request>,
        queue: Arc<Mutex<Vec<BackendClientId>>>,
        ping: Ping,
    ) -> Self {
        Self {
            dead_clients: Some((queue, ping)),
            ..Self::new(writer)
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
        if self.disconnected.swap(true, Ordering::AcqRel) {
            return;
        }
        self.writer
            .send(SendType::Object(Request::ClientDisconnected(self.id)));
        if let Some((queue, ping)) = &self.dead_clients {
            queue.lock().unwrap().push(client_id);
            ping.ping();
        }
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

impl PointerConstraintsHandler for WprsServerState {}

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
        let format_supported = self
            .session
            .as_ref()
            .and_then(|session| session.local_dmabuf.as_ref())
            .is_some_and(|local_dmabuf| local_dmabuf.supports_dmabuf(&dmabuf))
            || self.dmabuf_supported_formats.contains(&dmabuf.format());
        match dmabuf::validate_dmabuf_import_strict(&dmabuf, format_supported) {
            Ok(_) => {
                if let Err(err) = notifier.successful::<Self>() {
                    debug!(
                        ?err,
                        "Client disconnected before dmabuf import notification completed."
                    );
                }
            },
            Err(err) => {
                debug!(
                    format = ?dmabuf.format(),
                    size = ?dmabuf.size(),
                    ?err,
                    "Rejected zwp_linux_dmabuf_v1 buffer import."
                );
                notifier.failed();
            },
        }
    }

    fn new_surface_feedback(
        &mut self,
        surface: &WlSurface,
        _global: &DmabufGlobal,
    ) -> Option<DmabufFeedback> {
        let surface_id = WlSurfaceId::from_surface(surface);
        self.active_session()
            .and_then(|session| session.dmabuf_surface_feedback_overrides.get(&surface_id))
            .cloned()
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

impl OutputHandler for WprsServerState {}

smithay::delegate_dispatch2!(WprsServerState);
