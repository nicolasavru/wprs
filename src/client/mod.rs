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

use std::collections::HashMap;
use std::collections::HashSet;
use std::num::NonZeroU32;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::time::Duration;

use bimap::BiMap;
use enum_as_inner::EnumAsInner;
use smithay::reexports::calloop::LoopHandle;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1;
use smithay::reexports::wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport;
use smithay::reexports::wayland_protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::FrameCallbackData;
use smithay_client_toolkit::compositor::Surface;
use smithay_client_toolkit::data_device_manager::DataDeviceManagerState;
use smithay_client_toolkit::data_device_manager::data_device::DataDevice;
use smithay_client_toolkit::data_device_manager::data_offer::DragOffer;
use smithay_client_toolkit::data_device_manager::data_offer::SelectionOffer;
use smithay_client_toolkit::data_device_manager::data_source::CopyPasteSource;
use smithay_client_toolkit::data_device_manager::data_source::DragSource;
use smithay_client_toolkit::output::OutputData;
use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::primary_selection::PrimarySelectionManagerState;
use smithay_client_toolkit::primary_selection::offer::PrimarySelectionOffer;
use smithay_client_toolkit::primary_selection::selection::PrimarySelectionSource;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as SctkObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor::WlSubcompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::ext::data_control::v1::client::ext_data_control_source_v1::ExtDataControlSourceV1;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_manager_v1::WpContentTypeManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_v1::WpContentTypeV1;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::WpCursorShapeDeviceV1;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1::WpFractionalScaleV1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols_wlr::data_control::v1::client::zwlr_data_control_source_v1::ZwlrDataControlSourceV1;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::registry::SimpleGlobal;
use smithay_client_toolkit::seat::SeatState;
use smithay_client_toolkit::seat::pointer::CursorIcon;
use smithay_client_toolkit::seat::pointer::PointerData;
use smithay_client_toolkit::seat::pointer::PointerThemeError;
use smithay_client_toolkit::seat::pointer::ThemedPointer;
use smithay_client_toolkit::seat::pointer::cursor_shape::CursorShapeManager;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shell::xdg::XdgSurface;
use smithay_client_toolkit::shm::Shm;
use smithay_client_toolkit::shm::slot::Buffer as SlotBuffer;
use smithay_client_toolkit::shm::slot::SlotPool;

use crate::client_utils::FrameDamage;
use crate::client_utils::SeatObject;
use crate::filtering;
use crate::pipe_pump::PipePump;
use crate::pipe_pump::PipePumpHost;
use crate::prelude::*;
use crate::selection;
use crate::selection::ClearOutcome;
use crate::selection::DataControlProtocol;
use crate::selection::SelectionCoordinator;
use crate::selection::SelectionOwner;
use crate::selection::SetLocalOutcome;
use crate::serialization::Capabilities;
use crate::serialization::ClientId;
use crate::serialization::Event;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::Serializer;
use crate::serialization::geometry::Point;
use crate::serialization::wayland::Buffer;
use crate::serialization::wayland::BufferAssignment;
use crate::serialization::wayland::BufferData;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::ContentType;
use crate::serialization::wayland::CursorImage;
use crate::serialization::wayland::CursorImageStatus;
use crate::serialization::wayland::CursorShape;
use crate::serialization::wayland::Region;
use crate::serialization::wayland::SelectionKind;
use crate::serialization::wayland::SelectionMessage;
use crate::serialization::wayland::SubsurfacePosition;
use crate::serialization::wayland::UncompressedBufferData;
use crate::serialization::wayland::ViewportState;
use crate::serialization::wayland::WlSurfaceId;
use crate::vec4u8::Vec4u8s;

mod data_control;
pub mod proto_conv;
pub mod server_handlers;
pub mod smithay_handlers;
mod subsurface;
#[cfg(test)]
mod tests;
mod xdg_shell;

use data_control::HostDataControlDevice;
use data_control::HostDataControlManager;
use data_control::HostDataControlOffer;
use data_control::HostDataControlSource;
use proto_conv::CursorShapeExt;
use proto_conv::IntoSctk;
use proto_conv::RegionExt;
use smithay_handlers::FractionalScaleData;
use smithay_handlers::SubCompositorData;
use subsurface::RemoteSubSurface;
use xdg_shell::RemoteXdgPopup;
use xdg_shell::RemoteXdgToplevel;

type ObjectBimap = BiMap<ClientSurface, SctkObjectId>;

#[derive(Default)]
pub struct ClientOptions {
    pub title_prefix: String,
}

#[derive(Debug, Default)]
pub struct CapabilitiesLatch {
    state: Mutex<Option<Capabilities>>,
    ready: Condvar,
}

impl CapabilitiesLatch {
    pub fn set(&self, caps: Capabilities) -> Result<()> {
        let mut guard = self.state.lock().unwrap();
        if guard.is_some() {
            bail!("attempted to set capabilities more than once");
        }
        *guard = Some(caps);
        self.ready.notify_all();
        Ok(())
    }

    pub fn get(&self, timeout: Duration) -> Option<Capabilities> {
        let guard = self.state.lock().unwrap();
        let (guard, _) = self
            .ready
            .wait_timeout_while(guard, timeout, |caps| caps.is_none())
            .unwrap();
        guard.clone()
    }
}

/// Host Wayland compositor globals bound by `wprsc`.
pub(crate) struct WaylandGlobals {
    pub(crate) registry_state: RegistryState,
    pub(crate) seat_state: SeatState,
    pub(crate) output_state: OutputState,
    pub(crate) compositor_state: CompositorState,
    pub(crate) subcompositor: WlSubcompositor,
    pub(crate) shm_state: Shm,
    pub(crate) xdg_shell_state: XdgShell,
    pub(crate) wp_viewporter: Option<SimpleGlobal<WpViewporter, 1>>,
    pub(crate) wp_content_type_manager: Option<SimpleGlobal<WpContentTypeManagerV1, 1>>,
    pub(crate) wp_fractional_scale_manager: Option<SimpleGlobal<WpFractionalScaleManagerV1, 1>>,
    pub(crate) cursor_shape_manager: Option<CursorShapeManager>,
    pub(crate) data_device_manager_state: DataDeviceManagerState,
    pub(crate) primary_selection_manager_state: Option<PrimarySelectionManagerState>,
    pub(crate) data_control_manager: Option<HostDataControlManager>,
}

impl WaylandGlobals {
    fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Result<Self> {
        Ok(Self {
            registry_state: RegistryState::new(globals),
            seat_state: SeatState::new(globals, qh),
            output_state: OutputState::new(globals, qh),
            compositor_state: CompositorState::bind(globals, qh)
                .context(loc!(), "wl_compositor is not available")?,
            subcompositor: globals
                .bind(qh, 1..=1, SubCompositorData)
                .context(loc!(), "wl_subcompositor is not available")?,
            shm_state: Shm::bind(globals, qh).context(loc!(), "wl_shm is not available")?,
            xdg_shell_state: XdgShell::bind(globals, qh)
                .context(loc!(), "xdg shell is not available")?,
            wp_viewporter: SimpleGlobal::<WpViewporter, 1>::bind(globals, qh)
                .context(loc!(), "wp_viewporter is not available")
                .warn(loc!())
                .ok(),
            wp_content_type_manager: SimpleGlobal::<WpContentTypeManagerV1, 1>::bind(globals, qh)
                .context(loc!(), "wp_content_type_manager_v1 is not available")
                .warn(loc!())
                .ok(),
            wp_fractional_scale_manager: SimpleGlobal::<WpFractionalScaleManagerV1, 1>::bind(
                globals, qh,
            )
            .context(loc!(), "wp_fractional_scale_manager_v1 is not available")
            .warn(loc!())
            .ok(),
            cursor_shape_manager: CursorShapeManager::bind(globals, qh)
                .context(loc!(), "wp_cursor_shape_manager_v1 is not available")
                .warn(loc!())
                .ok(),
            data_device_manager_state: DataDeviceManagerState::bind(globals, qh)
                .context(loc!(), "data device manager is not available")?,
            primary_selection_manager_state: match PrimarySelectionManagerState::bind(globals, qh) {
                Ok(state) => Some(state),
                Err(err) => {
                    info!("Primary selection manager is not available: {err}.");
                    None
                },
            },
            data_control_manager: HostDataControlManager::bind(globals, qh),
        })
    }

    pub(crate) fn fractional_scale_manager(&self) -> Option<&WpFractionalScaleManagerV1> {
        self.wp_fractional_scale_manager
            .as_ref()
            .and_then(|global| global.get().ok())
    }
}

/// Validates and deduplicates host `wp_fractional_scale_v1.preferred_scale`
/// notifications (`scale120 / 120`) for a single [`RemoteSurface`].
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub(crate) struct FractionalScaleTracker {
    last_sent_scale120: Option<NonZeroU32>,
}

impl FractionalScaleTracker {
    /// Records a host `preferred_scale(scale120)` event.
    ///
    /// Returns `Some(scale120)` only when `scale120 > 0` and differs from the
    /// last forwarded value; returns `None` for invalid `0` or unchanged
    /// repeats.
    pub(crate) fn on_preferred_scale(&mut self, scale120: u32) -> Option<u32> {
        let valid = NonZeroU32::new(scale120)?;
        if self.last_sent_scale120 == Some(valid) {
            return None;
        }
        self.last_sent_scale120 = Some(valid);
        Some(scale120)
    }
}

/// Host Wayland pointer handle using `wp_cursor_shape_v1` when advertised by
/// the host compositor, or falling back to SCTK's xcursor-themed pointer.
#[derive(Debug)]
pub(crate) enum HostPointer {
    Shape {
        pointer: WlPointer,
        shape_device: WpCursorShapeDeviceV1,
    },
    Themed(ThemedPointer),
}

impl HostPointer {
    pub(crate) fn pointer(&self) -> &WlPointer {
        match self {
            Self::Shape { pointer, .. } => pointer,
            Self::Themed(themed) => themed.pointer(),
        }
    }

    pub(crate) fn latest_enter_serial(&self) -> Option<u32> {
        self.pointer()
            .data::<PointerData<()>>()
            .and_then(PointerData::latest_enter_serial)
    }

    pub(crate) fn set_shape(
        &self,
        conn: &Connection,
        serial: u32,
        shape: CursorShape,
    ) -> Result<()> {
        match self {
            Self::Shape { shape_device, .. } => {
                shape_device.set_shape(serial, shape.to_wp_shape(shape_device.version()));
                Ok(())
            },
            Self::Themed(themed) => match themed.set_cursor(conn, shape.into_sctk()) {
                Ok(()) | Err(PointerThemeError::MissingEnterSerial) => Ok(()),
                Err(PointerThemeError::CursorNotFound) => {
                    if shape != CursorShape::Default {
                        match themed.set_cursor(conn, CursorIcon::Default) {
                            Ok(()) | Err(PointerThemeError::MissingEnterSerial) => return Ok(()),
                            Err(PointerThemeError::CursorNotFound) => {},
                            Err(err) => return Err(err).location(loc!()),
                        }
                    }
                    warn!(
                        ?shape,
                        "Cursor shape not found in host xcursor theme; leaving cursor unchanged."
                    );
                    Ok(())
                },
                Err(err) => Err(err).location(loc!()),
            },
        }
    }

    pub(crate) fn set_surface(&self, serial: u32, surface: &WlSurface, hotspot: Point<i32>) {
        self.pointer()
            .set_cursor(serial, Some(surface), hotspot.x, hotspot.y);
    }

    pub(crate) fn hide(&self, serial: u32) {
        self.pointer().set_cursor(serial, None, 0, 0);
    }
}

impl Drop for HostPointer {
    fn drop(&mut self) {
        if let Self::Shape {
            pointer,
            shape_device,
        } = self
        {
            shape_device.destroy();
            if pointer.version() >= 3 {
                pointer.release();
            }
        }
    }
}

/// Host seat objects, input serials, pressed pointer button state, and cursor state.
#[derive(Default)]
pub(crate) struct InputState {
    pub(crate) seat_objects: Vec<SeatObject<HostPointer, HostDataControlDevice>>,
    pub(crate) last_enter_serial: Option<u32>,
    pub(crate) last_implicit_grab_serial: Option<u32>,
    pub(crate) last_mouse_down_serial: Option<u32>,
    pub(crate) pressed_buttons: HashSet<u32>,
    pub(crate) current_cursor_image: Option<CursorImage>,
}

impl InputState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn selection_serial(
        &self,
        kind: SelectionKind,
        peer_serial: Option<u32>,
    ) -> Option<u32> {
        selection::resolve_selection_serial(
            kind,
            peer_serial,
            self.last_implicit_grab_serial,
            self.last_mouse_down_serial,
        )
    }

    pub(crate) fn data_device_for(&self, data_device: &WlDataDevice) -> Option<&DataDevice> {
        self.seat_objects
            .iter()
            .find(|seat| seat.data_device.inner() == data_device)
            .map(|seat| &seat.data_device)
    }

    pub(crate) fn clear_cursor_for_client(&mut self, client_id: ClientId) {
        self.current_cursor_image.take_if(|img| {
            matches!(
                &img.status,
                CursorImageStatus::Surface { client_surface, .. }
                    if client_surface.client == client_id
            )
        });
    }

    pub(crate) fn clear_cursor_for_surface(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        self.current_cursor_image.take_if(|img| {
            matches!(
                &img.status,
                CursorImageStatus::Surface { client_surface, .. }
                    if client_surface.client == client_id
                        && client_surface.surface == surface_id
            )
        });
    }
}

/// Active selection offer received from the host compositor.
pub(crate) enum HostSelectionOffer {
    Clipboard(SelectionOffer),
    Primary(PrimarySelectionOffer),
    DataControl(HostDataControlOffer),
}

impl HostSelectionOffer {
    pub(crate) fn is_data_control(&self) -> bool {
        matches!(self, Self::DataControl(_))
    }

    pub(crate) fn receive(&self, mime_type: String) -> Option<OwnedFd> {
        match self {
            Self::Clipboard(offer) => offer.receive(mime_type).ok().map(OwnedFd::from),
            Self::Primary(offer) => offer.receive(mime_type).ok().map(OwnedFd::from),
            Self::DataControl(offer) => offer.receive(mime_type),
        }
    }
}

/// Active proxy selection source registered on the host compositor for a
/// selection owned by a remote app.
pub(crate) enum HostSelectionSource {
    Clipboard(CopyPasteSource),
    Primary(PrimarySelectionSource),
    DataControl(HostDataControlSource),
}

impl HostSelectionSource {
    pub(crate) fn is_data_control(&self) -> bool {
        matches!(self, Self::DataControl(_))
    }

    pub(crate) fn matches_data_source(&self, source: &WlDataSource) -> bool {
        matches!(self, Self::Clipboard(s) if s.inner() == source)
    }

    pub(crate) fn matches_primary_source(&self, source: &ZwpPrimarySelectionSourceV1) -> bool {
        matches!(self, Self::Primary(s) if s.inner() == source)
    }

    pub(crate) fn matches_ext_data_control(&self, source: &ExtDataControlSourceV1) -> bool {
        matches!(self, Self::DataControl(s) if s.matches_ext(source))
    }

    pub(crate) fn matches_wlr_data_control(&self, source: &ZwlrDataControlSourceV1) -> bool {
        matches!(self, Self::DataControl(s) if s.matches_wlr(source))
    }
}

/// Clipboard, primary selection, and drag-and-drop state.
pub(crate) struct SelectionState {
    pub(crate) coordinator: SelectionCoordinator<HostSelectionOffer, HostSelectionSource>,
    pub(crate) dnd_source: Option<(u64, DragSource)>,
    pub(crate) dnd_source_dropped: bool,
    pub(crate) next_dnd_offer_id: u64,
    pub(crate) active_dnd_offer: Option<(u64, DragOffer)>,
    pub(crate) dropped_dnd_offers: HashMap<u64, DragOffer>,
}

impl SelectionState {
    pub(crate) fn new() -> Self {
        Self {
            coordinator: SelectionCoordinator::new(),
            dnd_source: None,
            dnd_source_dropped: false,
            next_dnd_offer_id: 1,
            active_dnd_offer: None,
            dropped_dnd_offers: HashMap::new(),
        }
    }

    pub(crate) fn dnd_source_id_for(&self, source: &WlDataSource) -> Option<u64> {
        self.dnd_source
            .as_ref()
            .filter(|(_, dnd_source)| dnd_source.inner() == source)
            .map(|(source_id, _)| *source_id)
    }

    pub(crate) fn take_dnd_source_matching(&mut self, source: &WlDataSource) -> Option<u64> {
        self.dnd_source
            .take_if(|(_, dnd_source)| dnd_source.inner() == source)
            .map(|(source_id, _)| {
                self.dnd_source_dropped = false;
                source_id
            })
    }

    pub(crate) fn dnd_offer_by_id(&self, offer_id: u64) -> Option<&DragOffer> {
        if let Some((active_id, offer)) = &self.active_dnd_offer
            && *active_id == offer_id
        {
            return Some(offer);
        }
        self.dropped_dnd_offers.get(&offer_id)
    }

    pub(crate) fn take_dnd_offer_by_id(&mut self, offer_id: u64) -> Option<DragOffer> {
        if let Some((_, offer)) = self.active_dnd_offer.take_if(|(id, _)| *id == offer_id) {
            return Some(offer);
        }
        self.dropped_dnd_offers.remove(&offer_id)
    }

    pub(crate) fn dnd_offer_id_for(&self, offer: &DragOffer) -> Option<u64> {
        if let Some((active_id, active_offer)) = &self.active_dnd_offer
            && active_offer.inner() == offer.inner()
        {
            return Some(*active_id);
        }
        self.dropped_dnd_offers
            .iter()
            .find_map(|(&id, dropped)| (dropped.inner() == offer.inner()).then_some(id))
    }
}

pub(crate) fn find_output(output_state: &OutputState, output_id: u32) -> Option<WlOutput> {
    output_state.outputs().find(|output| {
        output
            .data::<OutputData>()
            .is_some_and(|data| data.with_output_info(|info| info.id == output_id))
    })
}

pub struct WprsClientState {
    qh: QueueHandle<Self>,
    conn: Connection,
    pub capabilities: Arc<CapabilitiesLatch>,

    globals: WaylandGlobals,
    pool: SlotPool,
    input: InputState,
    selection: SelectionState,
    pub(crate) pipe_pump: PipePump<Self>,

    serializer: Serializer<Event, Request>,
    remote_display: RemoteDisplay,
    // left: remote object IDs, right: local "native" object IDs
    pub object_bimap: ObjectBimap,

    title_prefix: String,
    buffer_cache: Option<UncompressedBufferData>,
}

impl PipePumpHost for WprsClientState {
    fn pipe_pump_mut(&mut self) -> &mut PipePump<Self> {
        &mut self.pipe_pump
    }
}

impl WprsClientState {
    pub fn new(
        qh: QueueHandle<Self>,
        globals: GlobalList,
        conn: Connection,
        serializer: Serializer<Event, Request>,
        lh: LoopHandle<'static, Self>,
        options: ClientOptions,
    ) -> Result<Self> {
        let globals = WaylandGlobals::bind(&globals, &qh).location(loc!())?;

        // size doesn't really matter, the pool will be automatically grown as
        // necessary.
        let pool = SlotPool::new(3840 * 2160, &globals.shm_state)
            .context(loc!(), "failed to create pool")?;

        let mut state = Self {
            qh,
            conn,
            capabilities: Arc::default(),
            globals,
            pool,
            input: InputState::new(),
            selection: SelectionState::new(),
            pipe_pump: PipePump::new(lh),
            serializer,
            remote_display: RemoteDisplay::new(),
            object_bimap: BiMap::new(),
            title_prefix: options.title_prefix,
            buffer_cache: None,
        };
        let initial_seats: Vec<WlSeat> = state.globals.seat_state.seats().collect();
        for seat in initial_seats {
            state.ensure_seat_object(seat);
        }
        Ok(state)
    }

    /// Ensures `seat` has an entry in `self.input.seat_objects` with its
    /// `wl_data_device`, optional `zwp_primary_selection_device_v1`, and
    /// optional host data-control device, returning its index.
    pub(crate) fn primary_seat(&self) -> Option<WlSeat> {
        self.input
            .seat_objects
            .last()
            .map(|seat_obj| seat_obj.seat.clone())
            .or_else(|| self.globals.seat_state.seats().next())
    }

    pub(crate) fn ensure_seat_object(&mut self, seat: WlSeat) -> usize {
        if let Some(idx) = self.input.seat_objects.iter().position(|s| s.seat == seat) {
            return idx;
        }
        let data_device = self
            .globals
            .data_device_manager_state
            .get_data_device(&self.qh, &seat);
        let primary_selection_device = self
            .globals
            .primary_selection_manager_state
            .as_ref()
            .map(|mgr| mgr.get_selection_device(&self.qh, &seat));
        let data_control_device = self
            .globals
            .data_control_manager
            .as_ref()
            .map(|mgr| mgr.get_data_device(&self.qh, &seat));
        self.input.seat_objects.push(SeatObject {
            seat,
            keyboard: None,
            pointer: None,
            data_device,
            primary_selection_device,
            data_control_device,
        });
        self.input.seat_objects.len() - 1
    }

    /// Returns the active host data-control protocol on the primary seat, if
    /// bound and not revoked by `finished`.
    pub fn active_data_control_protocol(&self) -> Option<DataControlProtocol> {
        self.input
            .seat_objects
            .last()
            .and_then(|seat| seat.data_control_device.as_ref())
            .map(HostDataControlDevice::protocol)
    }

    pub(crate) fn send_selection_message(&self, msg: SelectionMessage) {
        self.serializer
            .writer()
            .send(SendType::Object(Event::Selection(msg)));
    }

    /// Processes a host compositor selection advertisement or clear for `kind`.
    pub(crate) fn on_host_selection_offer(
        &mut self,
        kind: SelectionKind,
        offer: Option<(HostSelectionOffer, Vec<String>)>,
    ) {
        match offer {
            Some((host_offer, mime_types)) => {
                match self
                    .selection
                    .coordinator
                    .set_local(kind, mime_types, None, host_offer, false)
                {
                    SetLocalOutcome::IgnoredEcho => {},
                    SetLocalOutcome::Updated {
                        previous: _,
                        outbound_offer,
                    } => {
                        if let Some(msg) = outbound_offer {
                            self.send_selection_message(msg);
                        }
                    },
                }
            },
            None => {
                if let ClearOutcome::Cleared {
                    previous: _,
                    outbound_offer: Some(msg),
                } = self.selection.coordinator.clear_local_if_owned(kind, false)
                {
                    self.send_selection_message(msg);
                }
            },
        }
    }

    /// Handles a host compositor `send` callback on a proxied selection source.
    ///
    /// Returns `true` if `source` matched the active peer proxy for `kind`
    /// (whether or not the transfer was forwarded), so callers can distinguish
    /// selection sources from DnD sources.
    pub(crate) fn on_host_source_send_request(
        &mut self,
        kind: SelectionKind,
        mime_type: String,
        fd: OwnedFd,
        matches_source: impl Fn(&HostSelectionSource) -> bool,
    ) -> bool {
        let is_active_peer = matches!(
            self.selection.coordinator.slot(kind),
            SelectionOwner::Peer { handle, .. } if matches_source(handle)
        );
        if !is_active_peer {
            return false;
        }
        if let Some(selection_id) = self.selection.coordinator.peer_read_selection_id(
            kind,
            &mime_type,
            false,
            matches_source,
        ) {
            let transfer_id = self.selection.coordinator.allocate_transfer_id();
            self.pipe_pump.start_write(transfer_id, fd);
            self.send_selection_message(SelectionMessage::Read {
                kind,
                selection_id,
                transfer_id,
                mime_type,
            });
        }
        true
    }

    /// Handles a host compositor `cancelled` callback on a proxied selection
    /// source without clobbering any newer superseding proxy source.
    pub(crate) fn on_host_source_cancelled(
        &mut self,
        kind: SelectionKind,
        matches_source: impl FnOnce(&HostSelectionSource) -> bool,
    ) -> bool {
        self.selection
            .coordinator
            .take_peer_if(kind, matches_source)
            .is_some()
    }

    pub(crate) fn is_active_data_control_device(
        &self,
        predicate: impl Fn(&HostDataControlDevice) -> bool,
    ) -> bool {
        self.input
            .seat_objects
            .iter()
            .any(|seat| seat.data_control_device.as_ref().is_some_and(&predicate))
    }

    pub(crate) fn on_host_data_control_source_send(
        &mut self,
        mime_type: String,
        fd: OwnedFd,
        matches_source: impl Fn(&HostSelectionSource) -> bool,
    ) {
        for kind in SelectionKind::ALL {
            let is_active = matches!(
                self.selection.coordinator.slot(kind),
                SelectionOwner::Peer { handle, .. } if matches_source(handle)
            );
            if is_active {
                self.on_host_source_send_request(kind, mime_type, fd, matches_source);
                return;
            }
        }
        debug!("Ignoring data-control send request for inactive selection source.");
    }

    pub(crate) fn on_host_data_control_source_cancelled(
        &mut self,
        matches_source: impl Fn(&HostSelectionSource) -> bool,
    ) -> bool {
        for kind in SelectionKind::ALL {
            if self.on_host_source_cancelled(kind, &matches_source) {
                return true;
            }
        }
        false
    }

    /// Revokes a host data-control device upon receiving its `finished` event,
    /// falling back to `wl_data_device` / `zwp_primary_selection_device_v1` for
    /// that seat.
    pub(crate) fn on_host_data_control_finished(
        &mut self,
        matches_device: impl Fn(&HostDataControlDevice) -> bool,
    ) -> bool {
        let Some(seat_idx) = self.input.seat_objects.iter().position(|seat| {
            seat.data_control_device
                .as_ref()
                .is_some_and(&matches_device)
        }) else {
            return false;
        };
        let Some(revoked) = self.input.seat_objects[seat_idx].data_control_device.take() else {
            return false;
        };
        let protocol = revoked.protocol();
        warn!(
            ?protocol,
            "Host data-control device finished; falling back to wl_data_device / primary selection.",
        );

        for kind in SelectionKind::ALL {
            if !protocol.handles(kind) {
                continue;
            }
            _ = self
                .selection
                .coordinator
                .take_peer_if(kind, HostSelectionSource::is_data_control);

            let was_dc_local = matches!(
                self.selection.coordinator.slot(kind),
                SelectionOwner::Local { handle, .. } if handle.is_data_control()
            );
            if was_dc_local {
                let fallback = match kind {
                    SelectionKind::Clipboard => self.input.seat_objects[seat_idx]
                        .data_device
                        .data()
                        .selection_offer()
                        .map(|offer| {
                            let mimes = offer.with_mime_types(<[String]>::to_vec);
                            (HostSelectionOffer::Clipboard(offer), mimes)
                        }),
                    SelectionKind::Primary => self.input.seat_objects[seat_idx]
                        .primary_selection_device
                        .as_ref()
                        .and_then(|dev| dev.data().selection_offer())
                        .map(|offer| {
                            let mimes = offer.with_mime_types(<[String]>::to_vec);
                            (HostSelectionOffer::Primary(offer), mimes)
                        }),
                }
                .filter(|(_, mimes)| !selection::is_echo_offer(mimes));

                if let Some(offer) = fallback {
                    self.on_host_selection_offer(kind, Some(offer));
                } else if let ClearOutcome::Cleared {
                    previous: _,
                    outbound_offer: Some(msg),
                } = self.selection.coordinator.clear_local_if(
                    kind,
                    false,
                    HostSelectionOffer::is_data_control,
                ) {
                    self.send_selection_message(msg);
                }
            }
        }
        drop(revoked);
        true
    }
}

#[derive(Debug)]
pub struct RemoteBuffer {
    pub metadata: BufferMetadata,
    pub data: Vec4u8s,
    pub active_buffer: SlotBuffer,
    pub dirty: bool,
}

impl RemoteBuffer {
    #[allow(clippy::missing_panics_doc)]
    pub fn new(buffer_msg: Buffer, pool: &mut SlotPool) -> Result<Self> {
        buffer_msg.metadata.validate().location(loc!())?;
        let active_buffer = pool
            .create_buffer(
                buffer_msg.metadata.width,
                buffer_msg.metadata.height,
                buffer_msg.metadata.stride,
                buffer_msg.metadata.format.into_sctk(),
            )
            .location(loc!())?
            .0;

        let data = buffer_msg.data.into_uncompressed().unwrap().0;
        Ok(Self {
            metadata: buffer_msg.metadata,
            data,
            active_buffer,
            dirty: true,
        })
    }

    fn update_data(&mut self, buffer: Buffer) {
        self.data = buffer.data.into_uncompressed().unwrap().0;
        self.dirty = true;
    }

    #[instrument(skip_all, level = "debug")]
    fn write_data(&mut self, pool: &mut SlotPool) -> Result<()> {
        let canvas = match pool.canvas(&self.active_buffer) {
            Some(canvas) => canvas,
            None => {
                // This should be rare, but if the compositor has not
                // released the previous_button_state buffer, we need
                // double-buffering.
                debug!("creating new buffer");
                self.active_buffer = pool
                    .create_buffer(
                        self.metadata.width,
                        self.metadata.height,
                        self.metadata.stride,
                        self.metadata.format.into_sctk(),
                    )
                    .location(loc!())?
                    .0;
                pool.canvas(&self.active_buffer).location(loc!())?
            },
        };
        filtering::unfilter(&self.data, canvas);
        Ok(())
    }
}

#[derive(Debug, EnumAsInner)]
pub enum Role {
    Cursor,
    SubSurface(RemoteSubSurface),
    XdgToplevel(RemoteXdgToplevel),
    XdgPopup(RemoteXdgPopup),
}

impl WaylandSurface for RemoteSurface {
    fn wl_surface(&self) -> &WlSurface {
        match &self.role {
            None | Some(Role::Cursor) => self.local_surface.as_ref().unwrap().wl_surface(),
            Some(Role::SubSurface(remote_subsurface)) => {
                remote_subsurface.local_surface.wl_surface()
            },
            Some(Role::XdgToplevel(remote_xdg_toplevel)) => {
                remote_xdg_toplevel.local_window.wl_surface()
            },
            Some(Role::XdgPopup(remote_xdg_popup)) => remote_xdg_popup.local_popup.wl_surface(),
        }
    }
}

impl WaylandSurface for RemoteXdgToplevel {
    fn wl_surface(&self) -> &WlSurface {
        self.local_window.wl_surface()
    }
}

impl XdgSurface for RemoteXdgToplevel {
    fn xdg_surface(&self) -> &xdg_surface::XdgSurface {
        self.local_window.xdg_surface()
    }
}

impl WaylandSurface for RemoteXdgPopup {
    fn wl_surface(&self) -> &WlSurface {
        self.local_popup.wl_surface()
    }
}

impl XdgSurface for RemoteXdgPopup {
    fn xdg_surface(&self) -> &xdg_surface::XdgSurface {
        self.local_popup.xdg_surface()
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum ZOrderMove {
    PlaceAbove {
        surface: WlSurfaceId,
        sibling: WlSurfaceId,
    },
    PlaceBelow {
        surface: WlSurfaceId,
        sibling: WlSurfaceId,
    },
}

fn reorder_children_list(
    self_id: WlSurfaceId,
    z_ordered_children: &mut Vec<SubsurfacePosition>,
    new_order: &[SubsurfacePosition],
) -> Vec<ZOrderMove> {
    debug!(
        "REORDER_CHILDREN, {:?}, {:?}, {:?}",
        &self_id, &z_ordered_children, &new_order
    );

    let present_ids: HashSet<WlSurfaceId> = z_ordered_children.iter().map(|c| c.id).collect();
    let mut seen = HashSet::with_capacity(z_ordered_children.len());
    let mut target: Vec<SubsurfacePosition> = new_order
        .iter()
        .copied()
        .filter(|elem| present_ids.contains(&elem.id) && seen.insert(elem.id))
        .collect();
    // Preserve any existing entries omitted from `new_order` so `target` is
    // always a permutation of `z_ordered_children`.
    for &existing in z_ordered_children.iter() {
        if seen.insert(existing.id) {
            target.push(existing);
        }
    }

    let Some(parent_idx) = target.iter().position(|elem| elem.id == self_id) else {
        *z_ordered_children = target;
        return Vec::new();
    };

    let mut moves = Vec::new();
    if !z_ordered_children
        .iter()
        .map(|c| c.id)
        .eq(target.iter().map(|c| c.id))
    {
        // Both `z_ordered_children` and `target` are ordered bottom-to-top.
        // Sweep upward from `self_id` using `place_above`, then downward below
        // `self_id` using `place_below`, so `self_id` is never moved and every
        // direct child lands in its exact stacking position.
        for idx in (parent_idx + 1)..target.len() {
            let anchor_id = target[idx - 1].id;
            let elem = target[idx];
            let anchor_pos = z_ordered_children
                .iter()
                .position(|c| c.id == anchor_id)
                .unwrap();
            let elem_pos = z_ordered_children
                .iter()
                .position(|c| c.id == elem.id)
                .unwrap();
            if elem_pos != anchor_pos + 1 {
                let item = z_ordered_children.remove(elem_pos);
                let new_anchor_pos = z_ordered_children
                    .iter()
                    .position(|c| c.id == anchor_id)
                    .unwrap();
                z_ordered_children.insert(new_anchor_pos + 1, item);
                moves.push(ZOrderMove::PlaceAbove {
                    surface: elem.id,
                    sibling: anchor_id,
                });
            }
        }

        for idx in (0..parent_idx).rev() {
            let anchor_id = target[idx + 1].id;
            let elem = target[idx];
            let anchor_pos = z_ordered_children
                .iter()
                .position(|c| c.id == anchor_id)
                .unwrap();
            let elem_pos = z_ordered_children
                .iter()
                .position(|c| c.id == elem.id)
                .unwrap();
            if elem_pos + 1 != anchor_pos {
                let item = z_ordered_children.remove(elem_pos);
                let new_anchor_pos = z_ordered_children
                    .iter()
                    .position(|c| c.id == anchor_id)
                    .unwrap();
                z_ordered_children.insert(new_anchor_pos, item);
                moves.push(ZOrderMove::PlaceBelow {
                    surface: elem.id,
                    sibling: anchor_id,
                });
            }
        }
    }

    *z_ordered_children = target;
    moves
}

#[derive(Debug)]
pub struct RemoteSurface {
    pub client: ClientId,
    pub id: WlSurfaceId,
    pub buffer: Option<RemoteBuffer>,
    // None when the surface is owned by a role object (e.g., a Window).
    pub local_surface: Option<Surface>,
    pub role: Option<Role>,
    pub opaque_region: Option<Region>,
    pub input_region: Option<Region>,
    pub z_ordered_children: Vec<SubsurfacePosition>,
    pub frame_callback_completed: bool,
    pub frame_damage: FrameDamage,
    pub pending_buffer_delta: Option<Point<i32>>,
    /// True once a non-null buffer has been attached and committed to this
    /// host `wl_surface` since creation or the last `BufferAssignment::Removed`
    /// unmap.
    pub(crate) has_committed_buffer: bool,
    pub viewport: Option<WpViewport>,
    pub current_viewport_state: Option<ViewportState>,
    pub content_type_obj: Option<WpContentTypeV1>,
    pub current_content_type: ContentType,
    pub fractional_scale_obj: Option<WpFractionalScaleV1>,
    pub(crate) fractional_scale_tracker: FractionalScaleTracker,
}

impl RemoteSurface {
    pub fn new(
        client_id: ClientId,
        id: WlSurfaceId,
        compositor_state: &CompositorState,
        wp_fractional_scale_manager: Option<&WpFractionalScaleManagerV1>,
        qh: &QueueHandle<WprsClientState>,
        object_bimap: &mut ObjectBimap,
    ) -> Result<Self> {
        let local_surface = Surface::new(compositor_state, qh).location(loc!())?;
        let wl_surface = local_surface.wl_surface();

        object_bimap.insert(
            ClientSurface {
                client: client_id,
                surface: id,
            },
            wl_surface.id(),
        );
        let fractional_scale_obj = wp_fractional_scale_manager.map(|manager| {
            manager.get_fractional_scale(
                wl_surface,
                qh,
                FractionalScaleData {
                    client_id,
                    surface_id: id,
                },
            )
        });

        Ok(Self {
            client: client_id,
            id,
            buffer: None,
            local_surface: Some(local_surface),
            role: None,
            opaque_region: None,
            input_region: None,
            z_ordered_children: vec![SubsurfacePosition {
                id,
                position: (0, 0).into(),
            }],
            frame_callback_completed: true,
            frame_damage: FrameDamage::Empty,
            pending_buffer_delta: None,
            has_committed_buffer: false,
            viewport: None,
            current_viewport_state: None,
            content_type_obj: None,
            current_content_type: ContentType::None,
            fractional_scale_obj,
            fractional_scale_tracker: FractionalScaleTracker::default(),
        })
    }

    fn reorder_children(&mut self, new_order: &[SubsurfacePosition]) -> Vec<ZOrderMove> {
        reorder_children_list(self.id, &mut self.z_ordered_children, new_order)
    }

    pub fn write_data(&mut self, pool: &mut SlotPool) -> Result<()> {
        if let Some(buffer) = &mut self.buffer {
            buffer.write_data(pool).location(loc!())?;
        }
        Ok(())
    }

    #[instrument(skip(self, pool), level = "debug")]
    fn set_buffer(&mut self, new_buffer: Buffer, pool: &mut SlotPool) -> Result<()> {
        let buffer = match &mut self.buffer {
            // Surface was previously committed.
            Some(buffer) => {
                // Only buffer data was updated, we can reuse the buffer.
                if buffer.metadata == new_buffer.metadata {
                    buffer.update_data(new_buffer);
                    buffer
                } else {
                    // Buffer was resized or format changed, need to
                    // create a new one.
                    self.frame_damage = FrameDamage::Full;
                    *buffer = RemoteBuffer::new(new_buffer, pool).location(loc!())?;
                    buffer
                }
            },
            // First commit for surface with a buffer.
            None => {
                self.frame_damage = FrameDamage::Full;
                self.buffer = Some(RemoteBuffer::new(new_buffer, pool).location(loc!())?);
                self.buffer.as_mut().unwrap() // we just set this to Some
            },
        };

        if buffer.dirty {
            buffer.write_data(pool).location(loc!())?;
        }
        Ok(())
    }

    #[instrument(skip(self), level = "debug")]
    fn clear_buffer(&mut self) {
        let wl_surface = self.wl_surface().clone();
        self.buffer = None;
        self.frame_damage = FrameDamage::Empty;
        self.pending_buffer_delta = None;
        self.has_committed_buffer = false;
        wl_surface.attach(None, 0, 0);
        // Unmapping a surface (`attach(NULL)`) can prevent a pending frame
        // callback on the prior frame from ever firing; unblock future commits
        // (including remap commits).
        self.frame_callback_completed = true;
    }

    pub(crate) fn add_buffer_delta(&mut self, delta: Option<Point<i32>>) {
        let Some(delta) = delta else {
            return;
        };
        if delta.x == 0 && delta.y == 0 {
            return;
        }
        match &mut self.pending_buffer_delta {
            Some(pending) => {
                pending.x = pending.x.saturating_add(delta.x);
                pending.y = pending.y.saturating_add(delta.y);
            },
            None => {
                self.pending_buffer_delta = Some(delta);
            },
        }
    }

    #[instrument(skip(self, pool), level = "debug")]
    pub fn apply_buffer(
        &mut self,
        new_buffer: Option<BufferAssignment>,
        buffer_cache: &mut Option<UncompressedBufferData>,
        pool: &mut SlotPool,
    ) -> Result<()> {
        match new_buffer {
            Some(BufferAssignment::New(mut new_buffer)) => {
                if !new_buffer.data.is_external() {
                    return Err(anyhow!(
                        "Received buffer from surface state.  This means that somehow the buffer is being sent with the commit message, instead of inside the buffer message."
                    ));
                }

                if let Some(buffer_data) = buffer_cache.take() {
                    new_buffer.data = BufferData::Uncompressed(buffer_data);
                }
                // else use the data in new_buffer as the buffer is data is
                // still sent inline on connection.

                if new_buffer.data.is_external() {
                    // TODO: do we want to log a warning and let the rest of the
                    // commit work? Unclear that it matters.
                    return Err(anyhow!(
                        "Received buffer commit with empty data. This can happen if wprsc reattaches between wprsd sending a buffer message and a commit message."
                    ));
                }

                self.set_buffer(new_buffer, pool).location(loc!())?;
            },
            Some(BufferAssignment::Removed) => {
                self.clear_buffer();
            },
            None => {},
        }
        Ok(())
    }

    pub(crate) fn flush_pending_window_geometry(&mut self) {
        if !self.has_committed_buffer {
            return;
        }
        match &mut self.role {
            Some(Role::XdgToplevel(toplevel)) => toplevel.flush_pending_window_geometry(),
            Some(Role::XdgPopup(popup)) => popup.flush_pending_window_geometry(),
            _ => {},
        }
    }

    fn draw_buffer_impl(&mut self, frame_qh: Option<&QueueHandle<WprsClientState>>) -> Result<()> {
        let wl_surface = &self.wl_surface().clone();
        let buffer_delta = self
            .pending_buffer_delta
            .take()
            .filter(|delta| delta.x != 0 || delta.y != 0);
        let use_surface_offset = wl_surface.version() >= 5;
        let attached = if let Some(buffer) = &mut self.buffer
            && buffer.dirty
        {
            if let Some(delta) = (!use_surface_offset).then_some(buffer_delta).flatten() {
                buffer.active_buffer.activate().context(
                    loc!(),
                    "attaching a buffer failed, this probably means we're leaking buffers",
                )?;
                wl_surface.attach(Some(buffer.active_buffer.wl_buffer()), delta.x, delta.y);
            } else {
                buffer.active_buffer.attach_to(wl_surface).context(
                    loc!(),
                    "attaching a buffer failed, this probably means we're leaking buffers",
                )?;
            }
            self.frame_damage.apply_and_clear(wl_surface);
            buffer.dirty = false;
            true
        } else {
            false
        };
        if let Some(delta) = buffer_delta {
            if use_surface_offset {
                wl_surface.offset(delta.x, delta.y);
            } else if !attached
                && let Some(buffer) = &self.buffer
                && buffer.active_buffer.activate().is_ok()
            {
                wl_surface.attach(Some(buffer.active_buffer.wl_buffer()), delta.x, delta.y);
            }
        }
        if attached {
            self.has_committed_buffer = true;
        }
        self.flush_pending_window_geometry();
        if attached && let Some(qh) = frame_qh {
            self.frame(qh);
            self.frame_callback_completed = false;
        }
        self.commit();
        Ok(())
    }

    pub fn draw_buffer(&mut self) -> Result<()> {
        self.draw_buffer_impl(None)
    }

    pub fn draw_buffer_send_frame(&mut self, qh: &QueueHandle<WprsClientState>) -> Result<()> {
        self.draw_buffer_impl(Some(qh))
    }

    pub fn set_transformation(&mut self, scale: i32, transform: Option<Transform>) {
        self.wl_surface().set_buffer_scale(scale);
        if let Some(transform) = transform {
            self.wl_surface().set_buffer_transform(transform);
        }
    }

    pub fn set_viewport_state(
        &mut self,
        viewport_state: Option<ViewportState>,
        wp_viewporter: &Option<SimpleGlobal<WpViewporter, 1>>,
        qh: &QueueHandle<WprsClientState>,
    ) {
        let Some(wp_viewporter) = wp_viewporter else {
            return;
        };
        let Ok(wp_viewporter) = wp_viewporter.get() else {
            return;
        };

        // None still has to clear a viewport we set earlier.
        let viewport_state = viewport_state.unwrap_or(ViewportState {
            src: None,
            dst: None,
        });

        // skip if the viewport state hasn't changed
        if self.current_viewport_state == Some(viewport_state) {
            return;
        }

        // Don't create a viewport object just to unset a viewport we never set.
        if self.viewport.is_none() && viewport_state.src.is_none() && viewport_state.dst.is_none() {
            self.current_viewport_state = Some(viewport_state);
            return;
        }

        let wl_surface = self.wl_surface().clone();
        let viewport = self
            .viewport
            .get_or_insert_with(|| wp_viewporter.get_viewport(&wl_surface, qh, ()));

        // wp_viewport keeps the previous source/destination until explicitly
        // unset with the -1 sentinels.
        match viewport_state.src {
            Some(src) => viewport.set_source(src.loc.x, src.loc.y, src.size.w, src.size.h),
            None => viewport.set_source(-1.0, -1.0, -1.0, -1.0),
        }
        match viewport_state.dst {
            Some(dst) => viewport.set_destination(dst.w, dst.h),
            None => viewport.set_destination(-1, -1),
        }
        self.current_viewport_state = Some(viewport_state);
    }

    pub fn set_content_type(
        &mut self,
        content_type: ContentType,
        wp_content_type_manager: &Option<SimpleGlobal<WpContentTypeManagerV1, 1>>,
        qh: &QueueHandle<WprsClientState>,
    ) {
        let Some(wp_content_type_manager) = wp_content_type_manager else {
            return;
        };
        let Ok(wp_content_type_manager) = wp_content_type_manager.get() else {
            return;
        };

        // Skip unchanged transitions (including initial `ContentType::None` so
        // no `wp_content_type_v1` object is created unnecessarily).
        if self.current_content_type == content_type {
            return;
        }

        let wl_surface = self.wl_surface().clone();
        let content_type_obj = self.content_type_obj.get_or_insert_with(|| {
            wp_content_type_manager.get_surface_content_type(&wl_surface, qh, ())
        });
        content_type_obj.set_content_type(content_type.into_sctk());
        self.current_content_type = content_type;
    }

    pub fn set_input_region(
        &mut self,
        region: Option<Region>,
        compositor_state: &CompositorState,
    ) -> Result<()> {
        if self.input_region == region {
            return Ok(());
        }

        self.input_region = region;

        if let Some(region) = &self.input_region {
            self.wl_surface().set_input_region(Some(
                region
                    .create_compositor_region(compositor_state)
                    .location(loc!())?
                    .wl_region(),
            ));
        } else {
            self.wl_surface().set_input_region(None);
        }
        Ok(())
    }

    pub fn set_opaque_region(
        &mut self,
        region: Option<Region>,
        compositor_state: &CompositorState,
    ) -> Result<()> {
        if self.opaque_region == region {
            return Ok(());
        }

        self.opaque_region = region;

        if let Some(region) = &self.opaque_region {
            self.wl_surface().set_opaque_region(Some(
                region
                    .create_compositor_region(compositor_state)
                    .location(loc!())?
                    .wl_region(),
            ));
        } else {
            self.wl_surface().set_opaque_region(None);
        }
        Ok(())
    }

    pub fn commit(&mut self) {
        self.wl_surface().commit();
    }

    pub fn frame(&self, qh: &QueueHandle<WprsClientState>) {
        self.wl_surface()
            .frame(qh, FrameCallbackData(self.wl_surface().clone()));
    }

    pub fn get_role(&self) -> Result<&Role> {
        self.role.as_ref().context(loc!(), "Role was None.")
    }

    pub fn get_mut_role(&mut self) -> Result<&mut Role> {
        self.role.as_mut().context(loc!(), "Role was None.")
    }

    pub fn xdg_surface(&self) -> Option<xdg_surface::XdgSurface> {
        match &self.role {
            Some(Role::XdgToplevel(toplevel)) => Some(toplevel.xdg_surface().clone()),
            Some(Role::XdgPopup(popup)) => Some(popup.xdg_surface().clone()),
            _ => None,
        }
    }

    pub fn xdg_toplevel(&self) -> Result<&RemoteXdgToplevel> {
        self.get_role()
            .location(loc!())?
            .as_xdg_toplevel()
            .context(loc!(), "Role was not XdgToplevel.")
    }

    pub fn xdg_popup(&self) -> Result<&RemoteXdgPopup> {
        self.get_role()
            .location(loc!())?
            .as_xdg_popup()
            .context(loc!(), "Role was not XdgPopup.")
    }

    pub fn xdg_popup_mut(&mut self) -> Result<&mut RemoteXdgPopup> {
        self.get_mut_role()
            .location(loc!())?
            .as_xdg_popup_mut()
            .context(loc!(), "Role was not XdgPopup.")
    }
}

impl Drop for RemoteSurface {
    fn drop(&mut self) {
        if let Some(viewport) = &self.viewport {
            viewport.destroy();
        }
        if let Some(content_type_obj) = &self.content_type_obj {
            content_type_obj.destroy();
        }
        if let Some(fractional_scale_obj) = &self.fractional_scale_obj {
            fractional_scale_obj.destroy();
        }
    }
}

#[derive(Debug)]
pub struct RemoteClient {
    pub id: ClientId,
    pub surfaces: HashMap<WlSurfaceId, RemoteSurface>,
}

impl RemoteClient {
    pub fn new(id: ClientId) -> Self {
        Self {
            id,
            surfaces: HashMap::new(),
        }
    }

    pub fn surface(&mut self, id: &WlSurfaceId) -> Result<&mut RemoteSurface> {
        self.surfaces
            .get_mut(id)
            .with_context(loc!(), || format!("Unknown surface id: {id:?}"))
    }
}

#[derive(Debug)]
pub struct RemoteDisplay {
    pub clients: HashMap<ClientId, RemoteClient>,
}

impl RemoteDisplay {
    pub fn new() -> Self {
        Self {
            clients: HashMap::new(),
        }
    }

    pub fn client(&mut self, id: &ClientId) -> &mut RemoteClient {
        self.clients.entry(*id).or_insert(RemoteClient::new(*id))
    }
}

impl Default for RemoteDisplay {
    fn default() -> Self {
        Self::new()
    }
}
