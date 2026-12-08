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

use std::fs::File;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use crate::serialization::PriorityReceiver;
use nix::fcntl::OFlag;
use nix::unistd;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_device_v1 as client_ext_dc_device;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_device_v1::ExtDataControlDeviceV1 as ClientExtDcDevice;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_manager_v1::ExtDataControlManagerV1 as ClientExtDcManager;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_offer_v1 as client_ext_dc_offer;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_offer_v1::ExtDataControlOfferV1 as ClientExtDcOffer;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_source_v1 as client_ext_dc_source;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_source_v1::ExtDataControlSourceV1 as ClientExtDcSource;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_manager_v1::ZwpPrimarySelectionDeviceManagerV1 as ClientPrimaryManager;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_v1 as client_primary_device;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1 as ClientPrimaryDevice;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1 as client_primary_offer;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1 as ClientPrimaryOffer;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_source_v1 as client_primary_source;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1 as ClientPrimarySource;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_device_v1 as client_wlr_dc_device;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_device_v1::ZwlrDataControlDeviceV1 as ClientWlrDcDevice;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_manager_v1::ZwlrDataControlManagerV1 as ClientWlrDcManager;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_offer_v1 as client_wlr_dc_offer;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_offer_v1::ZwlrDataControlOfferV1 as ClientWlrDcOffer;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_source_v1 as client_wlr_dc_source;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_source_v1::ZwlrDataControlSourceV1 as ClientWlrDcSource;
use smithay::reexports::wayland_server::Display;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum as ClientWEnum;
use smithay_client_toolkit::reexports::client::backend::ObjectId as ClientObjectId;
use smithay_client_toolkit::reexports::client::event_created_child;
use smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device as client_data_device;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice as ClientWlDataDevice;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction as ClientDndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::WlDataDeviceManager as ClientWlDataDeviceManager;
use smithay_client_toolkit::reexports::client::protocol::wl_data_offer as client_data_offer;
use smithay_client_toolkit::reexports::client::protocol::wl_data_offer::WlDataOffer as ClientWlDataOffer;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source as client_data_source;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource as ClientWlDataSource;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard as client_keyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard::WlKeyboard as ClientWlKeyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer as client_pointer;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer as ClientWlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat as ClientWlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;

use super::*;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Serializer;
use crate::serialization::wayland::DataDestinationEvent;
use crate::serialization::wayland::DataEvent;
use crate::serialization::wayland::DataSourceEvent;
use crate::serialization::wayland::DataToTransfer;
use crate::serialization::wayland::KeyboardEvent;
use crate::serialization::wayland::PointerEvent;
use crate::serialization::wayland::PointerEventKind;
use crate::serialization::wayland::SelectionId;
use crate::serialization::wayland::SelectionKind;
use crate::serialization::wayland::SelectionMessage;
use crate::serialization::wayland::TransferId;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::smithay_handlers::ClientState;

#[derive(Debug, PartialEq)]
enum RecordedEvent {
    PointerEnter(u32),
    PointerLeave(u32),
    PointerMotion(f64, f64),
    PointerButton {
        serial: u32,
        button: u32,
        pressed: bool,
    },
    KeyboardEnter(ClientObjectId),
    KeyboardLeave(ClientObjectId),
    SourceTarget(Option<String>),
    SourceAction(ClientDndAction),
    SourceDropPerformed,
    SourceFinished,
    SourceCancelled,
    SourceSend(String),
    OfferMime(String),
    OfferSourceActions(ClientDndAction),
    OfferAction(ClientDndAction),
    DeviceEnter {
        serial: u32,
        has_offer: bool,
        x: f64,
        y: f64,
    },
    DeviceMotion(f64, f64),
    DeviceDrop,
    DeviceLeave,
    DeviceSelection(bool),
    PrimarySelection(bool),
    PrimaryOfferMime(String),
    PrimarySourceSend(String),
    PrimarySourceCancelled,
    ExtDcSelection(bool),
    ExtDcPrimarySelection(bool),
    ExtDcOfferMime(String),
    ExtDcSourceSend(String),
    ExtDcSourceCancelled,
    ExtDcFinished,
    WlrDcSelection(bool),
    WlrDcPrimarySelection(bool),
    WlrDcOfferMime(String),
    WlrDcSourceSend(String),
    WlrDcSourceCancelled,
    WlrDcFinished,
}

#[derive(Default)]
struct WireClientData {
    compositor: Option<WlCompositor>,
    seat: Option<ClientWlSeat>,
    data_device_manager: Option<ClientWlDataDeviceManager>,
    primary_manager: Option<ClientPrimaryManager>,
    ext_dc_manager: Option<ClientExtDcManager>,
    wlr_dc_manager: Option<ClientWlrDcManager>,
    wlr_dc_max_version: u32,
    events: Vec<RecordedEvent>,
    last_offer: Option<ClientWlDataOffer>,
    last_primary_offer: Option<ClientPrimaryOffer>,
    last_ext_clip_offer: Option<ClientExtDcOffer>,
    last_ext_primary_offer: Option<ClientExtDcOffer>,
    last_wlr_clip_offer: Option<ClientWlrDcOffer>,
    last_wlr_primary_offer: Option<ClientWlrDcOffer>,
    send_fds: Vec<(String, OwnedFd)>,
    primary_send_fds: Vec<(String, OwnedFd)>,
    ext_dc_send_fds: Vec<(String, OwnedFd)>,
    wlr_dc_send_fds: Vec<(String, OwnedFd)>,
}

impl ClientDispatch<WlRegistry, ()> for WireClientData {
    fn event(
        state: &mut Self,
        registry: &WlRegistry,
        event: wl_registry::Event,
        _data: &(),
        _conn: &Connection,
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
                    state.compositor = Some(registry.bind(name, version.min(5), qh, ()));
                },
                "wl_seat" => {
                    state.seat = Some(registry.bind(name, version.min(8), qh, ()));
                },
                "wl_data_device_manager" => {
                    state.data_device_manager = Some(registry.bind(name, version.min(3), qh, ()));
                },
                "zwp_primary_selection_device_manager_v1" => {
                    state.primary_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "ext_data_control_manager_v1" => {
                    state.ext_dc_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "zwlr_data_control_manager_v1" => {
                    let cap = if state.wlr_dc_max_version == 0 {
                        2
                    } else {
                        state.wlr_dc_max_version
                    };
                    state.wlr_dc_manager = Some(registry.bind(name, version.min(cap), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl ClientDispatch<WlCallback, Arc<AtomicBool>> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &WlCallback,
        _event: <WlCallback as Proxy>::Event,
        done: &Arc<AtomicBool>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        done.store(true, Ordering::Release);
    }
}

impl ClientDispatch<WlCompositor, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &WlCompositor,
        _event: <WlCompositor as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlSurface, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlSurface,
        _event: <ClientWlSurface as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlSeat, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlSeat,
        _event: <ClientWlSeat as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlKeyboard, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientWlKeyboard,
        event: client_keyboard::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_keyboard::Event::Enter { surface, .. } => {
                state
                    .events
                    .push(RecordedEvent::KeyboardEnter(surface.id()));
            },
            client_keyboard::Event::Leave { surface, .. } => {
                state
                    .events
                    .push(RecordedEvent::KeyboardLeave(surface.id()));
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientWlPointer, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientWlPointer,
        event: client_pointer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_pointer::Event::Enter { serial, .. } => {
                state.events.push(RecordedEvent::PointerEnter(serial));
            },
            client_pointer::Event::Leave { serial, .. } => {
                state.events.push(RecordedEvent::PointerLeave(serial));
            },
            client_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                state
                    .events
                    .push(RecordedEvent::PointerMotion(surface_x, surface_y));
            },
            client_pointer::Event::Button {
                serial,
                button,
                state: ClientWEnum::Value(btn_state),
                ..
            } => {
                state.events.push(RecordedEvent::PointerButton {
                    serial,
                    button,
                    pressed: btn_state == client_pointer::ButtonState::Pressed,
                });
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientWlDataDeviceManager, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlDataDeviceManager,
        _event: <ClientWlDataDeviceManager as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlDataSource, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientWlDataSource,
        event: client_data_source::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_data_source::Event::Target { mime_type } => {
                state.events.push(RecordedEvent::SourceTarget(mime_type));
            },
            client_data_source::Event::Send { mime_type, fd } => {
                state
                    .events
                    .push(RecordedEvent::SourceSend(mime_type.clone()));
                state.send_fds.push((mime_type, fd));
            },
            client_data_source::Event::Cancelled => {
                state.events.push(RecordedEvent::SourceCancelled);
            },
            client_data_source::Event::DndDropPerformed => {
                state.events.push(RecordedEvent::SourceDropPerformed);
            },
            client_data_source::Event::DndFinished => {
                state.events.push(RecordedEvent::SourceFinished);
            },
            client_data_source::Event::Action {
                dnd_action: ClientWEnum::Value(action),
            } => {
                state.events.push(RecordedEvent::SourceAction(action));
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientWlDataOffer, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientWlDataOffer,
        event: client_data_offer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_data_offer::Event::Offer { mime_type } => {
                state.events.push(RecordedEvent::OfferMime(mime_type));
            },
            client_data_offer::Event::SourceActions {
                source_actions: ClientWEnum::Value(actions),
            } => {
                state
                    .events
                    .push(RecordedEvent::OfferSourceActions(actions));
            },
            client_data_offer::Event::Action {
                dnd_action: ClientWEnum::Value(action),
            } => {
                state.events.push(RecordedEvent::OfferAction(action));
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientWlDataDevice, ()> for WireClientData {
    event_created_child!(WireClientData, ClientWlDataDevice, [
        client_data_device::EVT_DATA_OFFER_OPCODE => (ClientWlDataOffer, ()),
    ]);

    fn event(
        state: &mut Self,
        _proxy: &ClientWlDataDevice,
        event: client_data_device::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_data_device::Event::DataOffer { id } => {
                state.last_offer = Some(id);
            },
            client_data_device::Event::Enter {
                serial, x, y, id, ..
            } => {
                let has_offer = id.is_some();
                if let Some(offer) = id {
                    state.last_offer = Some(offer);
                }
                state.events.push(RecordedEvent::DeviceEnter {
                    serial,
                    has_offer,
                    x,
                    y,
                });
            },
            client_data_device::Event::Leave => {
                state.events.push(RecordedEvent::DeviceLeave);
            },
            client_data_device::Event::Motion { x, y, .. } => {
                state.events.push(RecordedEvent::DeviceMotion(x, y));
            },
            client_data_device::Event::Drop => {
                state.events.push(RecordedEvent::DeviceDrop);
            },
            client_data_device::Event::Selection { id } => {
                let has_offer = id.is_some();
                if let Some(offer) = id {
                    state.last_offer = Some(offer);
                }
                state.events.push(RecordedEvent::DeviceSelection(has_offer));
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientPrimaryManager, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ClientPrimaryManager,
        _event: <ClientPrimaryManager as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientPrimarySource, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientPrimarySource,
        event: client_primary_source::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_primary_source::Event::Send { mime_type, fd } => {
                state
                    .events
                    .push(RecordedEvent::PrimarySourceSend(mime_type.clone()));
                state.primary_send_fds.push((mime_type, fd));
            },
            client_primary_source::Event::Cancelled => {
                state.events.push(RecordedEvent::PrimarySourceCancelled);
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientPrimaryOffer, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientPrimaryOffer,
        event: client_primary_offer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let client_primary_offer::Event::Offer { mime_type } = event {
            state
                .events
                .push(RecordedEvent::PrimaryOfferMime(mime_type));
        }
    }
}

impl ClientDispatch<ClientPrimaryDevice, ()> for WireClientData {
    event_created_child!(WireClientData, ClientPrimaryDevice, [
        client_primary_device::EVT_DATA_OFFER_OPCODE => (ClientPrimaryOffer, ()),
    ]);

    fn event(
        state: &mut Self,
        _proxy: &ClientPrimaryDevice,
        event: client_primary_device::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_primary_device::Event::DataOffer { offer } => {
                state.last_primary_offer = Some(offer);
            },
            client_primary_device::Event::Selection { id } => {
                let has_offer = id.is_some();
                if let Some(offer) = id {
                    state.last_primary_offer = Some(offer);
                }
                state
                    .events
                    .push(RecordedEvent::PrimarySelection(has_offer));
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientExtDcManager, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ClientExtDcManager,
        _event: <ClientExtDcManager as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientExtDcSource, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientExtDcSource,
        event: client_ext_dc_source::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_ext_dc_source::Event::Send { mime_type, fd } => {
                state
                    .events
                    .push(RecordedEvent::ExtDcSourceSend(mime_type.clone()));
                state.ext_dc_send_fds.push((mime_type, fd));
            },
            client_ext_dc_source::Event::Cancelled => {
                state.events.push(RecordedEvent::ExtDcSourceCancelled);
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientExtDcOffer, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientExtDcOffer,
        event: client_ext_dc_offer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let client_ext_dc_offer::Event::Offer { mime_type } = event {
            state.events.push(RecordedEvent::ExtDcOfferMime(mime_type));
        }
    }
}

impl ClientDispatch<ClientExtDcDevice, ()> for WireClientData {
    event_created_child!(WireClientData, ClientExtDcDevice, [
        client_ext_dc_device::EVT_DATA_OFFER_OPCODE => (ClientExtDcOffer, ()),
    ]);

    fn event(
        state: &mut Self,
        _proxy: &ClientExtDcDevice,
        event: client_ext_dc_device::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_ext_dc_device::Event::DataOffer { .. } => {},
            client_ext_dc_device::Event::Selection { id } => {
                let has_offer = id.is_some();
                state.last_ext_clip_offer = id;
                state.events.push(RecordedEvent::ExtDcSelection(has_offer));
            },
            client_ext_dc_device::Event::PrimarySelection { id } => {
                let has_offer = id.is_some();
                state.last_ext_primary_offer = id;
                state
                    .events
                    .push(RecordedEvent::ExtDcPrimarySelection(has_offer));
            },
            client_ext_dc_device::Event::Finished => {
                state.events.push(RecordedEvent::ExtDcFinished);
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientWlrDcManager, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlrDcManager,
        _event: <ClientWlrDcManager as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlrDcSource, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientWlrDcSource,
        event: client_wlr_dc_source::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_wlr_dc_source::Event::Send { mime_type, fd } => {
                state
                    .events
                    .push(RecordedEvent::WlrDcSourceSend(mime_type.clone()));
                state.wlr_dc_send_fds.push((mime_type, fd));
            },
            client_wlr_dc_source::Event::Cancelled => {
                state.events.push(RecordedEvent::WlrDcSourceCancelled);
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientWlrDcOffer, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientWlrDcOffer,
        event: client_wlr_dc_offer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let client_wlr_dc_offer::Event::Offer { mime_type } = event {
            state.events.push(RecordedEvent::WlrDcOfferMime(mime_type));
        }
    }
}

impl ClientDispatch<ClientWlrDcDevice, ()> for WireClientData {
    event_created_child!(WireClientData, ClientWlrDcDevice, [
        client_wlr_dc_device::EVT_DATA_OFFER_OPCODE => (ClientWlrDcOffer, ()),
    ]);

    fn event(
        state: &mut Self,
        _proxy: &ClientWlrDcDevice,
        event: client_wlr_dc_device::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_wlr_dc_device::Event::DataOffer { .. } => {},
            client_wlr_dc_device::Event::Selection { id } => {
                let has_offer = id.is_some();
                state.last_wlr_clip_offer = id;
                state.events.push(RecordedEvent::WlrDcSelection(has_offer));
            },
            client_wlr_dc_device::Event::PrimarySelection { id } => {
                let has_offer = id.is_some();
                state.last_wlr_primary_offer = id;
                state
                    .events
                    .push(RecordedEvent::WlrDcPrimarySelection(has_offer));
            },
            client_wlr_dc_device::Event::Finished => {
                state.events.push(RecordedEvent::WlrDcFinished);
            },
            _ => {},
        }
    }
}

struct HeadlessDataControlClient {
    conn: Connection,
    event_queue: EventQueue<WireClientData>,
    qh: QueueHandle<WireClientData>,
    data: WireClientData,
    ext_device: Option<ClientExtDcDevice>,
    wlr_device: Option<ClientWlrDcDevice>,
}

struct WireClient {
    conn: Connection,
    event_queue: EventQueue<WireClientData>,
    qh: QueueHandle<WireClientData>,
    data: WireClientData,
    _pointer: ClientWlPointer,
    _keyboard: ClientWlKeyboard,
    data_device: ClientWlDataDevice,
    primary_device: ClientPrimaryDevice,
    surface: ClientWlSurface,
    surface_id: WlSurfaceId,
}

struct DndHarness {
    display: Display<WprsServerState>,
    event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    connected: bool,
}

impl DndHarness {
    fn new(connected: bool) -> Self {
        let serializer = Serializer::new_test_server();
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();
        let rx = PriorityReceiver::empty();
        let mut harness = Self {
            display,
            event_loop,
            state,
            rx,
            conn_id: 0,
            connected: false,
        };
        if connected {
            harness.connect_wprsc();
            harness.drain_requests();
        }
        harness
    }

    fn connect_wprsc(&mut self) {
        self.connected = true;
        let (conn_id, rx) = self.state.serializer.connect_test_client();
        self.conn_id = conn_id;
        self.rx = rx;
        self.state.handle_event(
            conn_id,
            RecvType::Connected(crate::serialization::ClientAttachInfo::default()),
        );
        self.state.handle_event(
            conn_id,
            crate::serialization::RecvType::Object(crate::serialization::Event::Output(
                crate::serialization::wayland::OutputEvent::SyncComplete,
            )),
        );
    }

    fn add_client(&mut self) -> WireClient {
        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        self.display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(self.state.serializer.writer())),
            )
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let mut event_queue: EventQueue<WireClientData> = conn.new_event_queue();
        let qh = event_queue.handle();
        let _registry = conn.display().get_registry(&qh, ());
        let mut data = WireClientData::default();
        Self::roundtrip_parts(
            &mut self.display,
            &mut self.state,
            &conn,
            &mut event_queue,
            &qh,
            &mut data,
        );

        let seat = data.seat.clone().unwrap();
        let pointer = seat.get_pointer(&qh, ());
        let keyboard = seat.get_keyboard(&qh, ());
        let data_device =
            data.data_device_manager
                .as_ref()
                .unwrap()
                .get_data_device(&seat, &qh, ());
        let primary_device = data
            .primary_manager
            .as_ref()
            .unwrap()
            .get_device(&seat, &qh, ());
        let existing_surfaces: std::collections::HashSet<WlSurfaceId> =
            self.state.object_map.keys().copied().collect();
        let surface = data.compositor.as_ref().unwrap().create_surface(&qh, ());
        surface.commit();
        Self::roundtrip_parts(
            &mut self.display,
            &mut self.state,
            &conn,
            &mut event_queue,
            &qh,
            &mut data,
        );
        data.events.clear();
        let surface_id = *self
            .state
            .object_map
            .keys()
            .find(|sid| !existing_surfaces.contains(*sid))
            .expect("new client surface must be registered in object_map");

        WireClient {
            conn,
            event_queue,
            qh,
            data,
            _pointer: pointer,
            _keyboard: keyboard,
            data_device,
            primary_device,
            surface,
            surface_id,
        }
    }

    fn create_surface(&mut self, client: &mut WireClient) -> (ClientWlSurface, WlSurfaceId) {
        let existing_surfaces: std::collections::HashSet<WlSurfaceId> =
            self.state.object_map.keys().copied().collect();
        let surface = client
            .data
            .compositor
            .as_ref()
            .unwrap()
            .create_surface(&client.qh, ());
        surface.commit();
        self.roundtrip(client);
        let surface_id = *self
            .state
            .object_map
            .keys()
            .find(|sid| !existing_surfaces.contains(*sid))
            .expect("new client surface must be registered in object_map");
        (surface, surface_id)
    }

    fn roundtrip_parts(
        display: &mut Display<WprsServerState>,
        state: &mut WprsServerState,
        conn: &Connection,
        event_queue: &mut EventQueue<WireClientData>,
        qh: &QueueHandle<WireClientData>,
        data: &mut WireClientData,
    ) {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(qh, Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            event_queue.blocking_dispatch(data).unwrap();
        }
    }

    fn add_headless_data_control_client(
        &mut self,
        bind_ext: bool,
        bind_wlr_version: Option<u32>,
    ) -> HeadlessDataControlClient {
        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        self.display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(self.state.serializer.writer())),
            )
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let mut event_queue: EventQueue<WireClientData> = conn.new_event_queue();
        let qh = event_queue.handle();
        let _registry = conn.display().get_registry(&qh, ());
        let mut data = WireClientData {
            wlr_dc_max_version: bind_wlr_version.unwrap_or(2),
            ..Default::default()
        };
        Self::roundtrip_parts(
            &mut self.display,
            &mut self.state,
            &conn,
            &mut event_queue,
            &qh,
            &mut data,
        );

        let seat = data.seat.clone().unwrap();
        let ext_device = bind_ext.then(|| {
            data.ext_dc_manager
                .as_ref()
                .expect("wprsd must advertise ext_data_control_manager_v1")
                .get_data_device(&seat, &qh, ())
        });
        let wlr_device = bind_wlr_version.map(|expected_ver| {
            let mgr = data
                .wlr_dc_manager
                .as_ref()
                .expect("wprsd must advertise zwlr_data_control_manager_v1");
            assert_eq!(mgr.version(), expected_ver);
            mgr.get_data_device(&seat, &qh, ())
        });
        Self::roundtrip_parts(
            &mut self.display,
            &mut self.state,
            &conn,
            &mut event_queue,
            &qh,
            &mut data,
        );

        HeadlessDataControlClient {
            conn,
            event_queue,
            qh,
            data,
            ext_device,
            wlr_device,
        }
    }

    fn roundtrip_dc(&mut self, client: &mut HeadlessDataControlClient) {
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.state)
            .unwrap();
        Self::roundtrip_parts(
            &mut self.display,
            &mut self.state,
            &client.conn,
            &mut client.event_queue,
            &client.qh,
            &mut client.data,
        );
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.state)
            .unwrap();
    }

    fn roundtrip(&mut self, client: &mut WireClient) {
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.state)
            .unwrap();
        Self::roundtrip_parts(
            &mut self.display,
            &mut self.state,
            &client.conn,
            &mut client.event_queue,
            &client.qh,
            &mut client.data,
        );
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.state)
            .unwrap();
    }

    fn pump_until_thread_done<T>(&mut self, handle: std::thread::JoinHandle<T>) -> T {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !handle.is_finished() {
            assert!(
                Instant::now() < deadline,
                "timed out pumping calloop while waiting for helper thread",
            );
            self.event_loop
                .dispatch(Some(Duration::from_millis(1)), &mut self.state)
                .unwrap();
        }
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.state)
            .unwrap();
        handle.join().unwrap()
    }

    fn send_event(&mut self, event: Event) {
        assert!(self.connected, "wprsc not connected");
        self.state
            .handle_event(self.conn_id, RecvType::Object(event));
    }

    fn drain_requests(&self) -> Vec<Request> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    }

    fn recv_request_timeout(&mut self, timeout: Duration) -> Request {
        let deadline = Instant::now() + timeout;
        loop {
            while let Ok(msg) = self.rx.try_recv() {
                if let SendType::Object(req) = msg {
                    return req;
                }
            }
            assert!(Instant::now() < deadline, "timed out waiting for request");
            self.event_loop
                .dispatch(Some(Duration::from_millis(1)), &mut self.state)
                .unwrap();
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_remote_to_remote_dnd_full_lifecycle_and_concurrent_transfer() {
    let mut h = DndHarness::new(true);
    let mut src_client = h.add_client();
    let mut dst_client = h.add_client();
    let src_surface_id = src_client.surface_id;
    let dst_surface_id = dst_client.surface_id;

    // 1. Pointer enters and presses BTN_LEFT on source surface.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id: src_surface_id,
            position: (10.0, 20.0).into(),
            kind: PointerEventKind::Enter { serial: 100 },
        },
        PointerEvent {
            surface_id: src_surface_id,
            position: (10.0, 20.0).into(),
            kind: PointerEventKind::Press {
                time: 0,
                button: 0x110,
                serial: 101,
            },
        },
    ]));
    h.roundtrip(&mut src_client);
    let press_serial = src_client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                button: 0x110,
                pressed: true,
            } => Some(serial),
            _ => None,
        })
        .expect("source client should receive press serial");
    src_client.data.events.clear();
    h.drain_requests();

    // 2. Source client creates data source + drag icon and starts drag.
    let source = src_client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&src_client.qh, ());
    source.offer("text/plain".to_string());
    source.offer("text/uri-list".to_string());
    source.set_actions(ClientDndAction::Copy | ClientDndAction::Move);
    let icon = src_client
        .data
        .compositor
        .as_ref()
        .unwrap()
        .create_surface(&src_client.qh, ());
    src_client.data_device.start_drag(
        Some(&source),
        &src_client.surface,
        Some(&icon),
        press_serial,
    );
    h.roundtrip(&mut src_client);

    assert!(h.state.data_device_state.is_proxy_dnd_grab_active());
    assert!(
        src_client
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::PointerLeave(_))),
        "starting drag grab must clear pointer focus with wl_pointer.leave"
    );
    src_client.data.events.clear();
    let reqs = h.drain_requests();
    let start_drag = reqs
        .into_iter()
        .find_map(|r| match r {
            Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(sd))) => Some(sd),
            _ => None,
        })
        .expect("wprsd must emit StartDrag");
    assert_eq!(start_drag.serial, 101);
    assert_eq!(start_drag.origin.surface, src_surface_id);
    assert!(start_drag.icon.is_some());
    assert_eq!(
        start_drag.source.mime_types,
        vec!["text/plain".to_string(), "text/uri-list".to_string()]
    );
    assert_eq!(
        start_drag.source.dnd_actions,
        u32::from(DndAction::Copy | DndAction::Move)
    );
    let source_id = start_drag.source_id;

    // Host sends wl_pointer.leave once it grabs the drag; wprsd must keep
    // pressed_buttons intact while ProxyDndGrab is active.
    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: src_surface_id,
        position: (10.0, 20.0).into(),
        kind: PointerEventKind::Leave { serial: 102 },
    }]));
    assert!(
        h.state
            .active_session()
            .unwrap()
            .pressed_buttons
            .contains(&0x110)
    );

    // 3. Host enters destination surface -> destination gets offer + enter.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 50,
            serial: 200,
            surface: dst_surface_id,
            loc: (25.5, 40.0).into(),
            source_actions: (DndAction::Copy | DndAction::Move).into(),
            selected_action: DndAction::None.into(),
            mime_types: vec!["text/plain".to_string(), "text/uri-list".to_string()],
            local_source_id: None,
        }),
    )));
    h.roundtrip(&mut dst_client);

    let enter_serial = dst_client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::DeviceEnter {
                serial,
                has_offer: true,
                x,
                y,
            } => {
                assert_eq!((x, y), (25.5, 40.0));
                Some(serial)
            },
            _ => None,
        })
        .expect("dst should receive DeviceEnter");
    assert_ne!(enter_serial, 0);
    assert!(
        dst_client
            .data
            .events
            .contains(&RecordedEvent::OfferMime("text/plain".to_string()))
    );
    assert!(
        dst_client
            .data
            .events
            .contains(&RecordedEvent::OfferMime("text/uri-list".to_string()))
    );
    assert!(
        dst_client
            .data
            .events
            .contains(&RecordedEvent::OfferSourceActions(
                ClientDndAction::Copy | ClientDndAction::Move
            ))
    );
    dst_client.data.events.clear();

    // 4. Destination accepts MIME + sets actions -> forwarded to host.
    let offer = dst_client.data.last_offer.clone().unwrap();
    offer.accept(enter_serial, Some("text/plain".to_string()));
    offer.set_actions(
        ClientDndAction::Copy | ClientDndAction::Move,
        ClientDndAction::Move,
    );
    h.roundtrip(&mut dst_client);
    let dst_reqs = h.drain_requests();
    assert_eq!(
        dst_reqs,
        vec![
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDAcceptMimeType {
                    offer_id: 50,
                    mime_type: Some("text/plain".to_string()),
                },
            )),
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDSetDestinationActions {
                    offer_id: 50,
                    dnd_actions: (DndAction::Copy | DndAction::Move).into(),
                    preferred_action: DndAction::Move.into(),
                },
            )),
        ]
    );

    // 5. Host echoes target + action to source and action + motion to dst.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDMimeTypeAcceptedByDestination {
            source_id,
            mime_type: Some("text/plain".to_string()),
        },
    )));
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDActionSelected {
            source_id,
            action: DndAction::Move.into(),
        },
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDActionSelected {
            offer_id: 50,
            action: DndAction::Move.into(),
        },
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDMotion {
            offer_id: 50,
            loc: (30.0, 45.0).into(),
        },
    )));
    h.roundtrip(&mut src_client);
    h.roundtrip(&mut dst_client);

    assert_eq!(
        src_client.data.events,
        vec![
            RecordedEvent::SourceTarget(Some("text/plain".to_string())),
            RecordedEvent::SourceAction(ClientDndAction::Move),
        ]
    );
    assert_eq!(
        dst_client.data.events,
        vec![
            RecordedEvent::OfferAction(ClientDndAction::Move),
            RecordedEvent::DeviceMotion(30.0, 45.0),
        ]
    );
    src_client.data.events.clear();
    dst_client.data.events.clear();

    // 6. Drop occurs -> both sides notified, ProxyDndGrab unset so normal
    // pointer input works immediately afterwards.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 50 },
    )));
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDDropPerformed { source_id },
    )));
    h.roundtrip(&mut src_client);
    h.roundtrip(&mut dst_client);

    assert!(!h.state.data_device_state.is_proxy_dnd_grab_active());
    assert_eq!(
        dst_client.data.events,
        vec![RecordedEvent::DeviceDrop, RecordedEvent::DeviceLeave]
    );
    assert_eq!(
        src_client.data.events,
        vec![RecordedEvent::SourceDropPerformed]
    );
    src_client.data.events.clear();
    dst_client.data.events.clear();

    // Normal pointer input resumes without being swallowed by a stuck grab.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id: dst_surface_id,
            position: (5.0, 6.0).into(),
            kind: PointerEventKind::Enter { serial: 300 },
        },
        PointerEvent {
            surface_id: dst_surface_id,
            position: (5.0, 6.0).into(),
            kind: PointerEventKind::Press {
                time: 0,
                button: 0x110,
                serial: 301,
            },
        },
        PointerEvent {
            surface_id: dst_surface_id,
            position: (5.0, 6.0).into(),
            kind: PointerEventKind::Release {
                time: 0,
                button: 0x110,
                serial: 302,
            },
        },
    ]));
    h.roundtrip(&mut dst_client);
    assert!(
        dst_client
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::PointerEnter(_)))
    );
    assert!(dst_client.data.events.iter().any(|e| matches!(
        e,
        RecordedEvent::PointerButton {
            button: 0x110,
            pressed: true,
            ..
        }
    )));
    assert!(dst_client.data.events.iter().any(|e| matches!(
        e,
        RecordedEvent::PointerButton {
            button: 0x110,
            pressed: false,
            ..
        }
    )));
    dst_client.data.events.clear();

    // 7. Concurrent multi-MIME receive on destination (replied out-of-order).
    let (r1, w1) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    let (r2, w2) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    offer.receive("text/plain".to_string(), w1.as_fd());
    offer.receive("text/uri-list".to_string(), w2.as_fd());
    drop((w1, w2));
    h.roundtrip(&mut dst_client);

    let xfer_reqs = h.drain_requests();
    assert_eq!(xfer_reqs.len(), 2);
    let (tid1, tid2) = match (&xfer_reqs[0], &xfer_reqs[1]) {
        (
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDRequestDataTransfer {
                    offer_id: 50,
                    mime_type: m1,
                    transfer_id: t1,
                },
            )),
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDRequestDataTransfer {
                    offer_id: 50,
                    mime_type: m2,
                    transfer_id: t2,
                },
            )),
        ) => {
            assert_eq!(m1, "text/plain");
            assert_eq!(m2, "text/uri-list");
            assert_ne!(t1, t2);
            (*t1, *t2)
        },
        other => panic!("unexpected transfer requests: {other:?}"),
    };
    // Deliver out of order: tid2 first, then tid1.
    h.send_event(Event::Data(DataEvent::TransferData(
        tid2,
        DataToTransfer::final_chunk(b"file:///tmp/a.txt\r\n".to_vec()),
    )));
    h.send_event(Event::Data(DataEvent::TransferData(
        tid1,
        DataToTransfer::final_chunk(b"hello dnd".to_vec()),
    )));
    let mut buf1 = Vec::new();
    let mut buf2 = Vec::new();
    File::from(r1).read_to_end(&mut buf1).unwrap();
    File::from(r2).read_to_end(&mut buf2).unwrap();
    assert_eq!(buf1, b"hello dnd");
    assert_eq!(buf2, b"file:///tmp/a.txt\r\n");

    // 8. Concurrent multi-MIME send from source client.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDSendRequested {
            source_id,
            mime_type: "text/plain".to_string(),
            transfer_id: TransferId(701),
        },
    )));
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDSendRequested {
            source_id,
            mime_type: "text/uri-list".to_string(),
            transfer_id: TransferId(702),
        },
    )));
    h.roundtrip(&mut src_client);
    assert_eq!(src_client.data.send_fds.len(), 2);
    for (mime, fd) in src_client.data.send_fds.drain(..) {
        let payload = if mime == "text/plain" {
            &b"src-plain"[..]
        } else {
            &b"file:///src"[..]
        };
        File::from(fd).write_all(payload).unwrap();
    }
    let mut got = HashMap::new();
    for _ in 0..2 {
        match h.recv_request_timeout(Duration::from_secs(2)) {
            Request::Data(DataRequest::TransferData(tid, chunk)) => {
                assert!(chunk.eof);
                got.insert(tid, chunk.data);
            },
            other => panic!("expected TransferData, got {other:?}"),
        }
    }
    assert_eq!(got.get(&TransferId(701)).unwrap(), b"src-plain");
    assert_eq!(got.get(&TransferId(702)).unwrap(), b"file:///src");

    // 9. Destination finishes -> host replies DnDFinished -> source gets
    // ONLY dnd_finished (no spurious cancelled!).
    offer.finish();
    offer.destroy();
    h.roundtrip(&mut dst_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDFinish { offer_id: 50 },
        ))]
    );

    src_client.data.events.clear();
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDFinished { source_id },
    )));
    h.roundtrip(&mut src_client);
    assert_eq!(src_client.data.events, vec![RecordedEvent::SourceFinished]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dnd_ask_action_post_drop_accept_cancel_and_invalid_finish() {
    let mut h = DndHarness::new(true);
    let mut dst_client = h.add_client();
    let dst_surface_id = dst_client.surface_id;

    // Subcase A: Drop with Ask -> synchronous post-drop set_actions(Move) +
    // accept + finish() in a single flush (Dolphin popup menu).
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 10,
            serial: 100,
            surface: dst_surface_id,
            loc: (10.0, 10.0).into(),
            source_actions: (DndAction::Copy | DndAction::Move | DndAction::Ask).into(),
            selected_action: DndAction::Ask.into(),
            mime_types: vec!["text/uri-list".to_string()],
            local_source_id: None,
        }),
    )));
    h.roundtrip(&mut dst_client);
    let offer1 = dst_client.data.last_offer.clone().unwrap();
    let enter_serial = dst_client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::DeviceEnter { serial, .. } => Some(serial),
            _ => None,
        })
        .unwrap();
    offer1.accept(enter_serial, Some("text/uri-list".to_string()));
    offer1.set_actions(
        ClientDndAction::Copy | ClientDndAction::Move | ClientDndAction::Ask,
        ClientDndAction::Ask,
    );
    h.roundtrip(&mut dst_client);
    h.drain_requests();

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDActionSelected {
            offer_id: 10,
            action: DndAction::Ask.into(),
        },
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 10 },
    )));
    h.roundtrip(&mut dst_client);
    assert!(!h.state.data_device_state.is_proxy_dnd_grab_active());

    // Single flush post-drop resolution: set_actions(Move, Move) + finish()
    // before host DnDActionSelected round-trip completes.
    offer1.set_actions(ClientDndAction::Move, ClientDndAction::Move);
    offer1.accept(enter_serial, Some("text/uri-list".to_string()));
    offer1.finish();
    offer1.destroy();
    h.roundtrip(&mut dst_client);
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDSetDestinationActions {
                    offer_id: 10,
                    dnd_actions: DndAction::Move.into(),
                    preferred_action: DndAction::Move.into(),
                },
            )),
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDAcceptMimeType {
                    offer_id: 10,
                    mime_type: Some("text/uri-list".to_string()),
                },
            )),
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDFinish { offer_id: 10 },
            )),
        ]
    );

    // Subcase B: Drop with Ask -> user cancels popup -> offer.destroy()
    // without finish() emits DnDCancel so the source doesn't hang.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 11,
            serial: 101,
            surface: dst_surface_id,
            loc: (10.0, 10.0).into(),
            source_actions: (DndAction::Copy | DndAction::Move | DndAction::Ask).into(),
            selected_action: DndAction::Ask.into(),
            mime_types: vec!["text/uri-list".to_string()],
            local_source_id: None,
        }),
    )));
    h.roundtrip(&mut dst_client);
    let offer2 = dst_client.data.last_offer.clone().unwrap();
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 11 },
    )));
    h.roundtrip(&mut dst_client);
    h.drain_requests();

    offer2.destroy();
    h.roundtrip(&mut dst_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDCancel { offer_id: 11 },
        ))]
    );

    // Subcase C: Post-drop set_actions(None, None) + finish() must be
    // rejected with `wl_data_offer::Error::InvalidFinish`, not allowed via
    // stale `host_selected_action`.
    let mut bad_client = h.add_client();
    let bad_surface_id = bad_client.surface_id;
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 12,
            serial: 102,
            surface: bad_surface_id,
            loc: (10.0, 10.0).into(),
            source_actions: (DndAction::Copy | DndAction::Move).into(),
            selected_action: DndAction::Copy.into(),
            mime_types: vec!["text/plain".to_string()],
            local_source_id: None,
        }),
    )));
    h.roundtrip(&mut bad_client);
    let offer3 = bad_client.data.last_offer.clone().unwrap();
    offer3.accept(1, Some("text/plain".to_string()));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 12 },
    )));
    h.roundtrip(&mut bad_client);
    h.drain_requests();

    offer3.set_actions(ClientDndAction::None, ClientDndAction::None);
    offer3.finish();
    bad_client.conn.flush().unwrap();
    h.display.dispatch_clients(&mut h.state).unwrap();
    h.display.flush_clients().unwrap();
    let err = bad_client
        .event_queue
        .blocking_dispatch(&mut bad_client.data)
        .unwrap_err();
    let err_str = format!("{err:?}");
    assert!(
        err_str.contains("InvalidFinish")
            || (err_str.contains("wl_data_offer") && err_str.contains("code: 0")),
        "expected InvalidFinish protocol error, got {err_str}"
    );
    assert!(
        !h.drain_requests().iter().any(|r| matches!(
            r,
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDFinish { .. }
            ))
        )),
        "rejected finish must not emit DnDFinish"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_host_to_remote_hover_and_leave_releases_grab() {
    let mut h = DndHarness::new(true);
    let mut dst_client = h.add_client();
    let dst_surface_id = dst_client.surface_id;

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 1,
            serial: 50,
            surface: dst_surface_id,
            loc: (12.0, 34.0).into(),
            source_actions: DndAction::Copy.into(),
            selected_action: DndAction::Copy.into(),
            mime_types: vec!["text/plain".to_string()],
            local_source_id: None,
        }),
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDMotion {
            offer_id: 1,
            loc: (20.0, 40.0).into(),
        },
    )));
    h.roundtrip(&mut dst_client);
    assert!(h.state.data_device_state.is_proxy_dnd_grab_active());
    dst_client.data.events.clear();

    // Drag leaves without dropping.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDLeave { offer_id: 1 },
    )));
    h.roundtrip(&mut dst_client);
    assert_eq!(dst_client.data.events, vec![RecordedEvent::DeviceLeave]);
    assert!(!h.state.data_device_state.is_proxy_dnd_grab_active());
    dst_client.data.events.clear();

    // Subsequent normal pointer enter/motion/button works immediately.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id: dst_surface_id,
            position: (15.0, 25.0).into(),
            kind: PointerEventKind::Enter { serial: 51 },
        },
        PointerEvent {
            surface_id: dst_surface_id,
            position: (16.0, 26.0).into(),
            kind: PointerEventKind::Motion { time: 0 },
        },
    ]));
    h.roundtrip(&mut dst_client);
    assert!(
        dst_client
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::PointerEnter(_)))
    );
    assert!(
        dst_client
            .data
            .events
            .contains(&RecordedEvent::PointerMotion(16.0, 26.0))
    );
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_start_drag_rejection_source_destroy_and_reconnect_cleanup() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let surface_id = client.surface_id;
    h.drain_requests();

    // 1. start_drag without an implicit grab must immediately emit
    // `wl_data_source.cancelled` (fixes Smithay#1887 / Electron hang).
    let bad_source = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    client
        .data_device
        .start_drag(Some(&bad_source), &client.surface, None, 9999);
    h.roundtrip(&mut client);
    assert_eq!(client.data.events, vec![RecordedEvent::SourceCancelled]);
    assert!(h.drain_requests().is_empty());
    client.data.events.clear();

    // 2. Client destroying active WlDataSource mid-drag sends CancelDrag
    // and unsets ProxyDndGrab.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Enter { serial: 10 },
        },
        PointerEvent {
            surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Press {
                time: 0,
                button: 0x110,
                serial: 11,
            },
        },
    ]));
    h.roundtrip(&mut client);
    let press_serial = client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                pressed: true,
                ..
            } => Some(serial),
            _ => None,
        })
        .unwrap();
    client.data.events.clear();

    let source = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    source.offer("text/plain".to_string());
    source.set_actions(ClientDndAction::Copy);
    client
        .data_device
        .start_drag(Some(&source), &client.surface, None, press_serial);
    h.roundtrip(&mut client);
    let source_id = h
        .drain_requests()
        .into_iter()
        .find_map(|r| match r {
            Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(sd))) => {
                Some(sd.source_id)
            },
            _ => None,
        })
        .unwrap();
    assert!(h.state.data_device_state.is_proxy_dnd_grab_active());

    source.destroy();
    h.roundtrip(&mut client);
    assert!(!h.state.data_device_state.is_proxy_dnd_grab_active());
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::CancelDrag(source_id),
        ))]
    );

    // 3. Stale send request for cancelled source immediately replies with
    // empty TransferData so wprsc closes the host write pipe.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDSendRequested {
            source_id,
            mime_type: "text/plain".to_string(),
            transfer_id: TransferId(88),
        },
    )));
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::TransferData(
            TransferId(88),
            DataToTransfer::empty_eof(),
        ))]
    );

    // 4. Reconnect mid-drag cancels source, leaves incoming DnD, unsets
    // grab, and closes pending receive pipes with EOF.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Enter { serial: 20 },
        },
        PointerEvent {
            surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Press {
                time: 0,
                button: 0x110,
                serial: 21,
            },
        },
    ]));
    h.roundtrip(&mut client);
    let press_serial2 = client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                pressed: true,
                ..
            } => Some(serial),
            _ => None,
        })
        .unwrap();
    client.data.events.clear();

    let source2 = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    source2.offer("text/plain".to_string());
    source2.set_actions(ClientDndAction::Copy);
    client
        .data_device
        .start_drag(Some(&source2), &client.surface, None, press_serial2);
    h.roundtrip(&mut client);
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 77,
            serial: 22,
            surface: surface_id,
            loc: (5.0, 5.0).into(),
            source_actions: DndAction::Copy.into(),
            selected_action: DndAction::Copy.into(),
            mime_types: vec!["text/plain".to_string()],
            local_source_id: None,
        }),
    )));
    h.roundtrip(&mut client);
    let offer = client.data.last_offer.clone().unwrap();
    let (read_fd, write_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    offer.receive("text/plain".to_string(), write_fd.as_fd());
    drop(write_fd);
    h.roundtrip(&mut client);
    client.data.events.clear();

    h.connect_wprsc();
    h.roundtrip(&mut client);
    assert!(!h.state.data_device_state.is_proxy_dnd_grab_active());
    assert!(client.data.events.contains(&RecordedEvent::SourceCancelled));
    assert!(client.data.events.contains(&RecordedEvent::DeviceLeave));
    let mut buf = Vec::new();
    File::from(read_fd).read_to_end(&mut buf).unwrap();
    assert!(buf.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_internal_drag_without_source_delivers_drop_and_restores_pointer() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let surface_id = client.surface_id;
    h.drain_requests();

    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id,
            position: (10.0, 10.0).into(),
            kind: PointerEventKind::Enter { serial: 1 },
        },
        PointerEvent {
            surface_id,
            position: (10.0, 10.0).into(),
            kind: PointerEventKind::Press {
                time: 0,
                button: 0x110,
                serial: 2,
            },
        },
    ]));
    h.roundtrip(&mut client);
    let press_serial = client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                pressed: true,
                ..
            } => Some(serial),
            _ => None,
        })
        .unwrap();
    client.data.events.clear();
    h.drain_requests();

    let mut other_client = h.add_client();
    let other_surface_id = other_client.surface_id;
    let icon = client
        .data
        .compositor
        .as_ref()
        .unwrap()
        .create_surface(&client.qh, ());
    h.drain_requests();

    client
        .data_device
        .start_drag(None, &client.surface, Some(&icon), press_serial);
    h.roundtrip(&mut client);
    let reqs = h.drain_requests();
    assert!(
        reqs.iter().any(|r| matches!(
            r,
            Request::Data(DataRequest::SourceRequest(
                DataSourceRequest::StartInternalDrag {
                    origin,
                    icon: Some(_),
                    serial: 2,
                }
            )) if origin.surface == surface_id
        )),
        "internal drag without source must forward StartInternalDrag with icon and mapped serial: {reqs:?}"
    );

    // Foreign client's surface is rejected during an internal drag.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::InternalDnDEnter {
            surface: other_surface_id,
            loc: (5.0, 6.0).into(),
        },
    )));
    h.roundtrip(&mut other_client);
    assert!(
        !other_client
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::DeviceEnter { .. }))
    );

    // Originating client's surface receives a non-zero enter serial, motion, drop, and leave.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::InternalDnDEnter {
            surface: surface_id,
            loc: (20.0, 30.0).into(),
        },
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::InternalDnDMotion {
            loc: (25.0, 35.0).into(),
        },
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::InternalDnDDrop,
    )));
    h.roundtrip(&mut client);

    assert!(client.data.events.iter().any(|e| matches!(
        e,
        RecordedEvent::DeviceEnter {
            serial,
            has_offer: false,
            x,
            y,
            ..
        } if *serial != 0 && (*x, *y) == (20.0, 30.0)
    )));
    assert!(
        client
            .data
            .events
            .contains(&RecordedEvent::DeviceMotion(25.0, 35.0))
    );
    assert!(client.data.events.contains(&RecordedEvent::DeviceDrop));
    assert!(client.data.events.contains(&RecordedEvent::DeviceLeave));

    // Disconnect mid-internal-drag cancels with `leave()` and NO spurious `drop()`.
    client.data.events.clear();
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id,
            position: (10.0, 10.0).into(),
            kind: PointerEventKind::Enter { serial: 10 },
        },
        PointerEvent {
            surface_id,
            position: (10.0, 10.0).into(),
            kind: PointerEventKind::Press {
                time: 100,
                button: 0x110,
                serial: 11,
            },
        },
    ]));
    h.roundtrip(&mut client);
    let press2 = client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                pressed: true,
                ..
            } => Some(serial),
            _ => None,
        })
        .unwrap();
    client.data.events.clear();
    client
        .data_device
        .start_drag(None, &client.surface, None, press2);
    h.roundtrip(&mut client);
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::InternalDnDEnter {
            surface: surface_id,
            loc: (12.0, 14.0).into(),
        },
    )));
    h.roundtrip(&mut client);
    client.data.events.clear();
    h.state.end_session();
    h.roundtrip(&mut client);
    assert!(client.data.events.contains(&RecordedEvent::DeviceLeave));
    assert!(!client.data.events.contains(&RecordedEvent::DeviceDrop));
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_clipboard_selection_and_concurrent_receive() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let surface_id = client.surface_id;
    h.drain_requests();

    // Give client keyboard focus and a button press so we also verify mapped
    // host serial forwarding on `wl_data_device.set_selection`.
    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 1,
        surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Enter { serial: 40 },
        },
        PointerEvent {
            surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Press {
                time: 0,
                button: 0x110,
                serial: 41,
            },
        },
    ]));
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Clipboard,
        selection_id: SelectionId(10),
        serial: None,
        mime_types: vec!["text/plain".to_string(), "text/html".to_string()],
    }));
    h.roundtrip(&mut client);
    assert!(
        client
            .data
            .events
            .contains(&RecordedEvent::DeviceSelection(true))
    );
    let press_serial = client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                pressed: true,
                ..
            } => Some(serial),
            _ => None,
        })
        .unwrap();
    let offer = client.data.last_offer.clone().unwrap();

    let (r1, w1) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    let (r2, w2) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    offer.receive("text/plain".to_string(), w1.as_fd());
    offer.receive("text/html".to_string(), w2.as_fd());
    drop((w1, w2));
    h.roundtrip(&mut client);

    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 2);
    let (tid1, tid2) = match (&reqs[0], &reqs[1]) {
        (
            Request::Selection(SelectionMessage::Read {
                kind: SelectionKind::Clipboard,
                selection_id: SelectionId(10),
                transfer_id: t1,
                ..
            }),
            Request::Selection(SelectionMessage::Read {
                kind: SelectionKind::Clipboard,
                selection_id: SelectionId(10),
                transfer_id: t2,
                ..
            }),
        ) => (*t1, *t2),
        other => panic!("unexpected requests: {other:?}"),
    };
    h.send_event(Event::Selection(SelectionMessage::Data {
        transfer_id: tid1,
        chunk: DataToTransfer::final_chunk(b"plain-clip".to_vec()),
    }));
    h.send_event(Event::Selection(SelectionMessage::Data {
        transfer_id: tid2,
        chunk: DataToTransfer::final_chunk(b"<b>html</b>".to_vec()),
    }));
    let mut buf1 = Vec::new();
    let mut buf2 = Vec::new();
    File::from(r1).read_to_end(&mut buf1).unwrap();
    File::from(r2).read_to_end(&mut buf2).unwrap();
    assert_eq!(buf1, b"plain-clip");
    assert_eq!(buf2, b"<b>html</b>");

    // Client sets selection -> forwarded with mapped host serial `Some(41)`,
    // and host can read from the active `selection_id` while stale IDs get
    // immediate `empty_eof`.
    let source = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    source.offer("text/plain".to_string());
    client
        .data_device
        .set_selection(Some(&source), press_serial);
    h.roundtrip(&mut client);
    let client_sel_id = match h.drain_requests().as_slice() {
        [
            Request::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id,
                serial,
                mime_types,
            }),
        ] => {
            assert_eq!(*serial, Some(41));
            assert_eq!(mime_types, &vec!["text/plain".to_string()]);
            *selection_id
        },
        other => panic!("expected clipboard Offer, got {other:?}"),
    };

    // Stale selection_id read replies immediately with empty EOF without
    // touching the client's source.
    h.send_event(Event::Selection(SelectionMessage::Read {
        kind: SelectionKind::Clipboard,
        selection_id: SelectionId(client_sel_id.0 + 99),
        transfer_id: TransferId(899),
        mime_type: "text/plain".to_string(),
    }));
    assert_eq!(
        h.drain_requests(),
        vec![Request::Selection(SelectionMessage::Data {
            transfer_id: TransferId(899),
            chunk: DataToTransfer::empty_eof(),
        })]
    );
    assert!(client.data.send_fds.is_empty());

    h.send_event(Event::Selection(SelectionMessage::Read {
        kind: SelectionKind::Clipboard,
        selection_id: client_sel_id,
        transfer_id: TransferId(900),
        mime_type: "text/plain".to_string(),
    }));
    h.roundtrip(&mut client);
    assert_eq!(client.data.send_fds.len(), 1);
    let (mime, fd) = client.data.send_fds.pop().unwrap();
    assert_eq!(mime, "text/plain");
    File::from(fd).write_all(b"from-client").unwrap();
    assert_eq!(
        h.recv_request_timeout(Duration::from_secs(2)),
        Request::Selection(SelectionMessage::Data {
            transfer_id: TransferId(900),
            chunk: DataToTransfer::final_chunk(b"from-client".to_vec()),
        })
    );
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsd_primary_selection_bidirectional_and_mapped_serial() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let surface_id = client.surface_id;
    h.drain_requests();

    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 1,
        surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id,
            position: (12.0, 14.0).into(),
            kind: PointerEventKind::Enter { serial: 70 },
        },
        PointerEvent {
            surface_id,
            position: (12.0, 14.0).into(),
            kind: PointerEventKind::Press {
                time: 0,
                button: 0x110,
                serial: 71,
            },
        },
    ]));
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Primary,
        selection_id: SelectionId(5),
        serial: None,
        mime_types: vec!["text/plain;charset=utf-8".to_string()],
    }));
    h.roundtrip(&mut client);
    assert!(
        client
            .data
            .events
            .contains(&RecordedEvent::PrimarySelection(true))
    );
    let press_serial = client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                pressed: true,
                ..
            } => Some(serial),
            _ => None,
        })
        .unwrap();

    // Remote client reads host primary selection.
    let offer = client.data.last_primary_offer.clone().unwrap();
    let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    offer.receive("text/plain;charset=utf-8".to_string(), w_fd.as_fd());
    drop(w_fd);
    h.roundtrip(&mut client);
    let tid = match h.drain_requests().as_slice() {
        [
            Request::Selection(SelectionMessage::Read {
                kind: SelectionKind::Primary,
                selection_id: SelectionId(5),
                transfer_id,
                mime_type,
            }),
        ] => {
            assert_eq!(mime_type, "text/plain;charset=utf-8");
            *transfer_id
        },
        other => panic!("expected primary Read, got {other:?}"),
    };
    h.send_event(Event::Selection(SelectionMessage::Data {
        transfer_id: tid,
        chunk: DataToTransfer::final_chunk(b"host-primary".to_vec()),
    }));
    let mut got = Vec::new();
    File::from(r_fd).read_to_end(&mut got).unwrap();
    assert_eq!(got, b"host-primary");

    // Remote client sets primary selection -> mapped host serial 71 forwarded.
    let source = client
        .data
        .primary_manager
        .as_ref()
        .unwrap()
        .create_source(&client.qh, ());
    source.offer("text/plain;charset=utf-8".to_string());
    client
        .primary_device
        .set_selection(Some(&source), press_serial);
    h.roundtrip(&mut client);
    let client_sel_id = match h.drain_requests().as_slice() {
        [
            Request::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Primary,
                selection_id,
                serial,
                mime_types,
            }),
        ] => {
            assert_eq!(*serial, Some(71));
            assert_eq!(mime_types, &vec!["text/plain;charset=utf-8".to_string()]);
            *selection_id
        },
        other => panic!("expected primary Offer, got {other:?}"),
    };

    h.send_event(Event::Selection(SelectionMessage::Read {
        kind: SelectionKind::Primary,
        selection_id: client_sel_id,
        transfer_id: TransferId(501),
        mime_type: "text/plain;charset=utf-8".to_string(),
    }));
    h.roundtrip(&mut client);
    let (mime, send_fd) = client.data.primary_send_fds.pop().unwrap();
    assert_eq!(mime, "text/plain;charset=utf-8");
    File::from(send_fd).write_all(b"client-primary").unwrap();
    assert_eq!(
        h.recv_request_timeout(Duration::from_secs(2)),
        Request::Selection(SelectionMessage::Data {
            transfer_id: TransferId(501),
            chunk: DataToTransfer::final_chunk(b"client-primary".to_vec()),
        })
    );

    // Destroying the active primary source emits an empty clear Offer.
    source.destroy();
    h.roundtrip(&mut client);
    assert!(matches!(
        h.drain_requests().as_slice(),
        [Request::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            mime_types,
            ..
        })] if mime_types.is_empty()
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsd_chunked_clipboard_roundtrip_broken_pipe_and_disconnect() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let chunk_sz = crate::serialization::wayland::DATA_TRANSFER_CHUNK_BYTES;

    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 1,
        surface_id: client.surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.roundtrip(&mut client);
    h.drain_requests();

    // 1. Receive side (`SelectionMessage::Data` -> remote client pipe):
    // empty, small, exact 64 KiB, 256 KiB + 11 B, and 1 MiB.
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Clipboard,
        selection_id: SelectionId(20),
        serial: None,
        mime_types: vec!["text/plain".to_string()],
    }));
    h.roundtrip(&mut client);
    let offer = client.data.last_offer.clone().unwrap();

    let recv_cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        b"small".to_vec(),
        (0..chunk_sz)
            .map(|i| (i.wrapping_mul(13) % 251) as u8)
            .collect(),
        (0..(4 * chunk_sz + 11))
            .map(|i| (i.wrapping_mul(17) ^ (i >> 5)) as u8)
            .collect(),
        (0..(16 * chunk_sz))
            .map(|i| (i.wrapping_mul(31) % 256) as u8)
            .collect(),
    ];
    for expected in recv_cases {
        let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
        offer.receive("text/plain".to_string(), w_fd.as_fd());
        drop(w_fd);
        h.roundtrip(&mut client);
        let tid = match h.drain_requests().as_slice() {
            [Request::Selection(SelectionMessage::Read { transfer_id, .. })] => *transfer_id,
            other => panic!("expected SelectionMessage::Read, got {other:?}"),
        };

        let reader_thread = std::thread::spawn(move || {
            let mut got = Vec::new();
            File::from(r_fd).read_to_end(&mut got).unwrap();
            got
        });
        if expected.is_empty() {
            h.send_event(Event::Selection(SelectionMessage::Data {
                transfer_id: tid,
                chunk: DataToTransfer::empty_eof(),
            }));
        } else {
            for slice in expected.chunks(chunk_sz) {
                h.send_event(Event::Selection(SelectionMessage::Data {
                    transfer_id: tid,
                    chunk: DataToTransfer::chunk(slice.to_vec(), false),
                }));
                h.event_loop
                    .dispatch(Some(Duration::ZERO), &mut h.state)
                    .unwrap();
            }
            h.send_event(Event::Selection(SelectionMessage::Data {
                transfer_id: tid,
                chunk: DataToTransfer::empty_eof(),
            }));
        }
        assert_eq!(h.pump_until_thread_done(reader_thread), expected);
        assert!(h.state.pipe_pump.is_empty());
    }

    // BrokenPipe: remote client drops its read end early; remaining chunks
    // are discarded cleanly and `pipe_pump` clears immediately.
    let (r_bp, w_bp) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    offer.receive("text/plain".to_string(), w_bp.as_fd());
    drop(w_bp);
    drop(r_bp);
    h.roundtrip(&mut client);
    let bp_tid = match h.drain_requests().as_slice() {
        [Request::Selection(SelectionMessage::Read { transfer_id, .. })] => *transfer_id,
        other => panic!("expected SelectionMessage::Read, got {other:?}"),
    };
    h.send_event(Event::Selection(SelectionMessage::Data {
        transfer_id: bp_tid,
        chunk: DataToTransfer::chunk(vec![0xAA; chunk_sz], false),
    }));
    h.send_event(Event::Selection(SelectionMessage::Data {
        transfer_id: bp_tid,
        chunk: DataToTransfer::chunk(vec![0xBB; chunk_sz], false),
    }));
    h.send_event(Event::Selection(SelectionMessage::Data {
        transfer_id: bp_tid,
        chunk: DataToTransfer::empty_eof(),
    }));
    assert!(h.state.pipe_pump.is_empty());

    // Disconnect mid-stream closes pending streaming pipe so remote client
    // gets EOF instead of hanging.
    let (r_disc, w_disc) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    offer.receive("text/plain".to_string(), w_disc.as_fd());
    drop(w_disc);
    h.roundtrip(&mut client);
    let disc_tid = match h.drain_requests().as_slice() {
        [Request::Selection(SelectionMessage::Read { transfer_id, .. })] => *transfer_id,
        other => panic!("expected SelectionMessage::Read, got {other:?}"),
    };
    h.send_event(Event::Selection(SelectionMessage::Data {
        transfer_id: disc_tid,
        chunk: DataToTransfer::chunk(b"partial-before-disc".to_vec(), false),
    }));
    h.connect_wprsc();
    h.drain_requests();
    let mut got_disc = Vec::new();
    File::from(r_disc).read_to_end(&mut got_disc).unwrap();
    assert_eq!(got_disc, b"partial-before-disc");
    assert!(h.state.pipe_pump.is_empty());

    // 2. Send side (`SelectionMessage::Read` -> remote client writes pipe ->
    // wprsd streams `<= 64 KiB` `SelectionMessage::Data` via non-blocking calloop):
    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 2,
        surface_id: client.surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.roundtrip(&mut client);
    h.drain_requests();

    let source = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    source.offer("text/plain".to_string());
    client.data_device.set_selection(Some(&source), 1);
    h.roundtrip(&mut client);
    let client_sel_id = match h.drain_requests().as_slice() {
        [Request::Selection(SelectionMessage::Offer { selection_id, .. })] => *selection_id,
        other => panic!("expected Offer, got {other:?}"),
    };

    let send_cases: Vec<(TransferId, Vec<u8>, usize)> = vec![
        (TransferId(910), Vec::new(), 1),
        (TransferId(911), b"short".to_vec(), 1),
        (TransferId(912), vec![0x55u8; chunk_sz], 2),
        (
            TransferId(913),
            (0..(4 * chunk_sz + 7))
                .map(|i| (i.wrapping_mul(37) % 256) as u8)
                .collect(),
            5,
        ),
    ];
    for (tid, payload, expected_chunks) in send_cases {
        h.send_event(Event::Selection(SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: client_sel_id,
            transfer_id: tid,
            mime_type: "text/plain".to_string(),
        }));
        h.roundtrip(&mut client);
        let (_, fd) = client.data.send_fds.pop().unwrap();
        let payload_clone = payload.clone();
        let writer_thread = std::thread::spawn(move || {
            File::from(fd).write_all(&payload_clone).unwrap();
        });
        let mut reassembled = Vec::new();
        let mut seen = 0usize;
        loop {
            match h.recv_request_timeout(Duration::from_secs(2)) {
                Request::Selection(SelectionMessage::Data {
                    transfer_id: got_tid,
                    chunk,
                }) => {
                    assert_eq!(got_tid, tid);
                    assert!(chunk.data.len() <= chunk_sz);
                    seen += 1;
                    reassembled.extend_from_slice(&chunk.data);
                    if chunk.eof {
                        break;
                    }
                },
                other => panic!("expected SelectionMessage::Data, got {other:?}"),
            }
        }
        writer_thread.join().unwrap();
        assert_eq!(seen, expected_chunks);
        assert_eq!(reassembled, payload);
        assert!(h.state.pipe_pump.is_empty());
    }

    // Reconnect while an old-session reader is active must cancel and drop the
    // read pipe immediately and NEVER leak old chunks into the new session.
    h.send_event(Event::Selection(SelectionMessage::Read {
        kind: SelectionKind::Clipboard,
        selection_id: client_sel_id,
        transfer_id: TransferId(999),
        mime_type: "text/plain".to_string(),
    }));
    h.roundtrip(&mut client);
    let (_, fd) = client.data.send_fds.pop().unwrap();
    h.connect_wprsc();
    h.drain_requests();
    assert!(h.state.pipe_pump.is_empty());
    let mut src_file = File::from(fd);
    let big = vec![0x99u8; 4 * chunk_sz];
    assert!(
        src_file.write_all(&big).is_err(),
        "reconnecting must immediately close old-session selection read pipe"
    );
    assert!(
        h.drain_requests().into_iter().all(|r| !matches!(
            r,
            Request::Selection(SelectionMessage::Data {
                transfer_id: TransferId(999),
                ..
            })
        )),
        "old-session clipboard chunks must not leak into new connection"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsd_ext_data_control_headless_clipboard_primary_relay_cancel_and_disconnect() {
    let mut h = DndHarness::new(true);
    let mut regular = h.add_client();
    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 1,
        surface_id: regular.surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.roundtrip(&mut regular);
    regular.data.events.clear();
    h.drain_requests();

    // 1. Headless `ext_data_control_v1` client (no surface, no focus) receives
    //    initial empty selection + primary_selection events on bind.
    let mut ext_client = h.add_headless_data_control_client(true, None);
    assert_eq!(
        ext_client.data.events,
        vec![
            RecordedEvent::ExtDcSelection(false),
            RecordedEvent::ExtDcPrimarySelection(false),
        ]
    );
    ext_client.data.events.clear();

    let mut wlr_watcher = h.add_headless_data_control_client(false, Some(2));
    assert_eq!(
        wlr_watcher.data.events,
        vec![
            RecordedEvent::WlrDcSelection(false),
            RecordedEvent::WlrDcPrimarySelection(false),
        ]
    );
    wlr_watcher.data.events.clear();

    // 2. Host offers clipboard & primary -> headless data-control clients
    //    receive both immediately without focus and can read bytes.
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Clipboard,
        selection_id: SelectionId(100),
        serial: None,
        mime_types: vec!["text/plain".to_string()],
    }));
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Primary,
        selection_id: SelectionId(101),
        serial: None,
        mime_types: vec!["text/plain;charset=utf-8".to_string()],
    }));
    h.roundtrip_dc(&mut ext_client);
    h.roundtrip_dc(&mut wlr_watcher);
    assert!(
        ext_client
            .data
            .events
            .contains(&RecordedEvent::ExtDcSelection(true))
    );
    assert!(
        ext_client
            .data
            .events
            .contains(&RecordedEvent::ExtDcPrimarySelection(true))
    );
    assert!(
        wlr_watcher
            .data
            .events
            .contains(&RecordedEvent::WlrDcSelection(true))
    );
    assert!(
        wlr_watcher
            .data
            .events
            .contains(&RecordedEvent::WlrDcPrimarySelection(true))
    );

    let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    ext_client
        .data
        .last_ext_clip_offer
        .as_ref()
        .unwrap()
        .receive("text/plain".to_string(), w_fd.as_fd());
    drop(w_fd);
    h.roundtrip_dc(&mut ext_client);
    let host_read_tid = match h.drain_requests().as_slice() {
        [
            Request::Selection(SelectionMessage::Read {
                kind: SelectionKind::Clipboard,
                selection_id: SelectionId(100),
                transfer_id,
                mime_type,
            }),
        ] => {
            assert_eq!(mime_type, "text/plain");
            *transfer_id
        },
        other => panic!("expected Clipboard Read, got {other:?}"),
    };
    h.send_event(Event::Selection(SelectionMessage::Data {
        transfer_id: host_read_tid,
        chunk: DataToTransfer::final_chunk(b"host-to-ext-dc".to_vec()),
    }));
    let mut got = Vec::new();
    File::from(r_fd).read_to_end(&mut got).unwrap();
    assert_eq!(got, b"host-to-ext-dc");

    // 3. Headless `ext_data_control_v1` client sets BOTH clipboard and primary
    //    with zero focus and zero serials -> emits wire Offers with serial=None,
    //    updates focused regular client and wlr watcher, and serves all readers.
    ext_client.data.events.clear();
    wlr_watcher.data.events.clear();
    regular.data.events.clear();

    let ext_clip_src = ext_client
        .data
        .ext_dc_manager
        .as_ref()
        .unwrap()
        .create_data_source(&ext_client.qh, ());
    ext_clip_src.offer("text/plain".to_string());
    ext_client
        .ext_device
        .as_ref()
        .unwrap()
        .set_selection(Some(&ext_clip_src));

    let ext_prim_src = ext_client
        .data
        .ext_dc_manager
        .as_ref()
        .unwrap()
        .create_data_source(&ext_client.qh, ());
    ext_prim_src.offer("text/plain".to_string());
    ext_client
        .ext_device
        .as_ref()
        .unwrap()
        .set_primary_selection(Some(&ext_prim_src));

    h.roundtrip_dc(&mut ext_client);
    h.roundtrip(&mut regular);
    h.roundtrip_dc(&mut wlr_watcher);

    let reqs = h.drain_requests();
    let (clip_sel_id, prim_sel_id) = match reqs.as_slice() {
        [
            Request::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id: clip_id,
                serial: None,
                mime_types: clip_mimes,
            }),
            Request::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Primary,
                selection_id: prim_id,
                serial: None,
                mime_types: prim_mimes,
            }),
        ] => {
            assert_eq!(clip_mimes, &vec!["text/plain".to_string()]);
            assert_eq!(prim_mimes, &vec!["text/plain".to_string()]);
            (*clip_id, *prim_id)
        },
        other => panic!("expected Clipboard + Primary Offers, got {other:?}"),
    };
    assert!(
        regular
            .data
            .events
            .contains(&RecordedEvent::DeviceSelection(true))
    );
    assert!(
        regular
            .data
            .events
            .contains(&RecordedEvent::PrimarySelection(true))
    );
    assert!(
        wlr_watcher
            .data
            .events
            .contains(&RecordedEvent::WlrDcSelection(true))
    );
    assert!(
        wlr_watcher
            .data
            .events
            .contains(&RecordedEvent::WlrDcPrimarySelection(true))
    );

    // Local remote-to-remote paste: wlr watcher reads ext_client's clipboard!
    let (r_local, w_local) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    wlr_watcher
        .data
        .last_wlr_clip_offer
        .as_ref()
        .unwrap()
        .receive("text/plain".to_string(), w_local.as_fd());
    drop(w_local);
    h.roundtrip_dc(&mut wlr_watcher);
    h.roundtrip_dc(&mut ext_client);
    let (mime, send_fd) = ext_client.data.ext_dc_send_fds.pop().unwrap();
    assert_eq!(mime, "text/plain");
    File::from(send_fd)
        .write_all(b"ext-dc-to-wlr-local")
        .unwrap();
    let mut local_got = Vec::new();
    File::from(r_local).read_to_end(&mut local_got).unwrap();
    assert_eq!(local_got, b"ext-dc-to-wlr-local");

    // Host reads ext_client's clipboard and primary over wire Read -> Data.
    for (kind, sel_id, tid, payload) in [
        (
            SelectionKind::Clipboard,
            clip_sel_id,
            TransferId(301),
            &b"ext-dc-clip-wire"[..],
        ),
        (
            SelectionKind::Primary,
            prim_sel_id,
            TransferId(302),
            &b"ext-dc-prim-wire"[..],
        ),
    ] {
        h.send_event(Event::Selection(SelectionMessage::Read {
            kind,
            selection_id: sel_id,
            transfer_id: tid,
            mime_type: "text/plain".to_string(),
        }));
        h.roundtrip_dc(&mut ext_client);
        let (_, fd) = ext_client.data.ext_dc_send_fds.pop().unwrap();
        File::from(fd).write_all(payload).unwrap();
        assert_eq!(
            h.recv_request_timeout(Duration::from_secs(2)),
            Request::Selection(SelectionMessage::Data {
                transfer_id: tid,
                chunk: DataToTransfer::final_chunk(payload.to_vec()),
            })
        );
    }

    // 4. Focused regular client taking clipboard cancels ext_client's source.
    ext_client.data.events.clear();
    let reg_src = regular
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&regular.qh, ());
    reg_src.offer("text/plain".to_string());
    regular.data_device.set_selection(Some(&reg_src), 1);
    h.roundtrip(&mut regular);
    h.roundtrip_dc(&mut ext_client);
    assert!(
        ext_client
            .data
            .events
            .contains(&RecordedEvent::ExtDcSourceCancelled),
        "replacing ext_data_control source must send cancelled"
    );
    h.drain_requests();

    // 5. Replacing regular source from ext_client cancels regular source, and
    //    disconnecting ext_client clears clipboard + emits wire clear + broadcasts NULL.
    regular.data.events.clear();
    let ext_clip_src2 = ext_client
        .data
        .ext_dc_manager
        .as_ref()
        .unwrap()
        .create_data_source(&ext_client.qh, ());
    ext_clip_src2.offer("text/plain".to_string());
    ext_client
        .ext_device
        .as_ref()
        .unwrap()
        .set_selection(Some(&ext_clip_src2));
    h.roundtrip_dc(&mut ext_client);
    h.roundtrip(&mut regular);
    assert!(
        regular
            .data
            .events
            .contains(&RecordedEvent::SourceCancelled),
        "ext_data_control set_selection must cancel replaced wl_data_source"
    );
    regular.data.events.clear();
    wlr_watcher.data.events.clear();
    h.drain_requests();

    // Disconnect ext_client cleanly without explicit destroy -> clears both
    // owned Clipboard (`ext_clip_src2`) and Primary (`ext_prim_src`).
    drop(ext_clip_src);
    drop(ext_clip_src2);
    drop(ext_prim_src);
    drop(ext_client);
    h.roundtrip(&mut regular);
    h.roundtrip_dc(&mut wlr_watcher);
    let clear_reqs = h.drain_requests();
    assert!(
        clear_reqs.iter().any(|r| matches!(
            r,
            Request::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                mime_types,
                ..
            }) if mime_types.is_empty()
        )),
        "disconnecting ext_data_control owner must clear Clipboard on wire: {clear_reqs:?}"
    );
    assert!(
        clear_reqs.iter().any(|r| matches!(
            r,
            Request::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Primary,
                mime_types,
                ..
            }) if mime_types.is_empty()
        )),
        "disconnecting ext_data_control owner must clear Primary on wire: {clear_reqs:?}"
    );
    assert!(
        regular
            .data
            .events
            .contains(&RecordedEvent::DeviceSelection(false))
    );
    assert!(
        regular
            .data
            .events
            .contains(&RecordedEvent::PrimarySelection(false))
    );
    assert!(
        wlr_watcher
            .data
            .events
            .contains(&RecordedEvent::WlrDcSelection(false))
    );
    assert!(
        wlr_watcher
            .data
            .events
            .contains(&RecordedEvent::WlrDcPrimarySelection(false))
    );
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsd_wlr_data_control_v2_and_v1_primary_gating() {
    let mut h = DndHarness::new(true);

    let mut wlr_v2 = h.add_headless_data_control_client(false, Some(2));
    let mut wlr_v1 = h.add_headless_data_control_client(false, Some(1));

    // v2 receives both selection and primary_selection on bind; v1 receives
    // ONLY selection and MUST NOT receive primary_selection.
    assert_eq!(
        wlr_v2.data.events,
        vec![
            RecordedEvent::WlrDcSelection(false),
            RecordedEvent::WlrDcPrimarySelection(false),
        ]
    );
    assert_eq!(
        wlr_v1.data.events,
        vec![RecordedEvent::WlrDcSelection(false)]
    );
    wlr_v2.data.events.clear();
    wlr_v1.data.events.clear();

    // v2 sets both Clipboard and Primary; v1 receives ONLY Clipboard update.
    let clip_src = wlr_v2
        .data
        .wlr_dc_manager
        .as_ref()
        .unwrap()
        .create_data_source(&wlr_v2.qh, ());
    clip_src.offer("text/plain".to_string());
    wlr_v2
        .wlr_device
        .as_ref()
        .unwrap()
        .set_selection(Some(&clip_src));

    let prim_src = wlr_v2
        .data
        .wlr_dc_manager
        .as_ref()
        .unwrap()
        .create_data_source(&wlr_v2.qh, ());
    prim_src.offer("text/plain".to_string());
    wlr_v2
        .wlr_device
        .as_ref()
        .unwrap()
        .set_primary_selection(Some(&prim_src));

    h.roundtrip_dc(&mut wlr_v2);
    h.roundtrip_dc(&mut wlr_v1);
    assert!(
        wlr_v1
            .data
            .events
            .contains(&RecordedEvent::WlrDcSelection(true))
    );
    assert!(
        !wlr_v1
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::WlrDcPrimarySelection(_))),
        "zwlr_data_control_v1 v1 client must never receive primary_selection events"
    );

    // v1 client can read Clipboard from v2 owner cleanly.
    let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    wlr_v1
        .data
        .last_wlr_clip_offer
        .as_ref()
        .unwrap()
        .receive("text/plain".to_string(), w_fd.as_fd());
    drop(w_fd);
    h.roundtrip_dc(&mut wlr_v1);
    h.roundtrip_dc(&mut wlr_v2);
    let (_, fd) = wlr_v2.data.wlr_dc_send_fds.pop().unwrap();
    File::from(fd).write_all(b"wlr-v2-to-v1").unwrap();
    let mut got = Vec::new();
    File::from(r_fd).read_to_end(&mut got).unwrap();
    assert_eq!(got, b"wlr-v2-to-v1");

    // Explicit clear via v2 `set_selection(None)` + `set_primary_selection(None)`
    // cancels both sources and emits wire clears.
    wlr_v2.data.events.clear();
    h.drain_requests();
    wlr_v2.wlr_device.as_ref().unwrap().set_selection(None);
    wlr_v2
        .wlr_device
        .as_ref()
        .unwrap()
        .set_primary_selection(None);
    h.roundtrip_dc(&mut wlr_v2);
    assert_eq!(
        wlr_v2
            .data
            .events
            .iter()
            .filter(|e| matches!(e, RecordedEvent::WlrDcSourceCancelled))
            .count(),
        2
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_data_control_protocol_errors() {
    let mut h = DndHarness::new(true);

    // 1. `ext_data_control_v1`: `offer()` after `set_selection` -> InvalidOffer (1).
    {
        let mut bad = h.add_headless_data_control_client(true, None);
        let src = bad
            .data
            .ext_dc_manager
            .as_ref()
            .unwrap()
            .create_data_source(&bad.qh, ());
        src.offer("text/plain".to_string());
        bad.ext_device.as_ref().unwrap().set_selection(Some(&src));
        src.offer("text/html".to_string());
        bad.conn.flush().unwrap();
        h.display.dispatch_clients(&mut h.state).unwrap();
        h.display.flush_clients().unwrap();
        let err = format!(
            "{:?}",
            bad.event_queue
                .blocking_dispatch(&mut bad.data)
                .unwrap_err()
        );
        assert!(
            err.contains("InvalidOffer") || err.contains("code: 1"),
            "expected ext InvalidOffer protocol error, got {err}"
        );
    }

    // 2. `ext_data_control_v1`: reusing a source -> UsedSource (1).
    {
        let mut bad = h.add_headless_data_control_client(true, None);
        let src = bad
            .data
            .ext_dc_manager
            .as_ref()
            .unwrap()
            .create_data_source(&bad.qh, ());
        src.offer("text/plain".to_string());
        bad.ext_device.as_ref().unwrap().set_selection(Some(&src));
        bad.ext_device
            .as_ref()
            .unwrap()
            .set_primary_selection(Some(&src));
        bad.conn.flush().unwrap();
        h.display.dispatch_clients(&mut h.state).unwrap();
        h.display.flush_clients().unwrap();
        let err = format!(
            "{:?}",
            bad.event_queue
                .blocking_dispatch(&mut bad.data)
                .unwrap_err()
        );
        assert!(
            err.contains("UsedSource") || err.contains("code: 1"),
            "expected ext UsedSource protocol error, got {err}"
        );
    }

    // 3. `zwlr_data_control_v1`: `offer()` after `set_selection` -> InvalidOffer (1)
    //    and reusing a source -> UsedSource (1).
    {
        let mut bad = h.add_headless_data_control_client(false, Some(2));
        let src = bad
            .data
            .wlr_dc_manager
            .as_ref()
            .unwrap()
            .create_data_source(&bad.qh, ());
        src.offer("text/plain".to_string());
        bad.wlr_device.as_ref().unwrap().set_selection(Some(&src));
        src.offer("text/html".to_string());
        bad.conn.flush().unwrap();
        h.display.dispatch_clients(&mut h.state).unwrap();
        h.display.flush_clients().unwrap();
        let err = format!(
            "{:?}",
            bad.event_queue
                .blocking_dispatch(&mut bad.data)
                .unwrap_err()
        );
        assert!(
            err.contains("InvalidOffer") || err.contains("code: 1"),
            "expected wlr InvalidOffer protocol error, got {err}"
        );
    }
    {
        let mut bad = h.add_headless_data_control_client(false, Some(2));
        let src = bad
            .data
            .wlr_dc_manager
            .as_ref()
            .unwrap()
            .create_data_source(&bad.qh, ());
        src.offer("text/plain".to_string());
        bad.wlr_device.as_ref().unwrap().set_selection(Some(&src));
        bad.wlr_device.as_ref().unwrap().set_selection(Some(&src));
        bad.conn.flush().unwrap();
        h.display.dispatch_clients(&mut h.state).unwrap();
        h.display.flush_clients().unwrap();
        let err = format!(
            "{:?}",
            bad.event_queue
                .blocking_dispatch(&mut bad.data)
                .unwrap_err()
        );
        assert!(
            err.contains("UsedSource") || err.contains("code: 1"),
            "expected wlr UsedSource protocol error, got {err}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_selection_before_keyboard_enter_missed_leave_and_surface_destruction() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let (surface2, surface2_id) = h.create_surface(&mut client);
    let (surface3, _surface3_id) = h.create_surface(&mut client);

    // 1. Host advertises clipboard & primary while unfocused: client receives
    //    nothing yet, then receives BOTH `wl_data_device.selection` and
    //    `zwp_primary_selection_device_v1.selection` strictly BEFORE
    //    `wl_keyboard.enter`.
    client.data.events.clear();
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Clipboard,
        selection_id: SelectionId(101),
        serial: None,
        mime_types: vec!["text/plain;charset=utf-8".to_string()],
    }));
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Primary,
        selection_id: SelectionId(102),
        serial: None,
        mime_types: vec!["text/x-primary".to_string()],
    }));
    h.roundtrip(&mut client);
    assert!(
        client.data.events.is_empty(),
        "Unfocused client must not receive selection offers before enter: {:?}",
        client.data.events,
    );

    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 10,
        surface_id: client.surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.roundtrip(&mut client);
    let clip_idx = client
        .data
        .events
        .iter()
        .position(|e| *e == RecordedEvent::DeviceSelection(true))
        .expect("wl_data_device.selection must be delivered on enter.");
    let prim_idx = client
        .data
        .events
        .iter()
        .position(|e| *e == RecordedEvent::PrimarySelection(true))
        .expect("zwp_primary_selection_device_v1.selection must be delivered on enter.");
    let enter_idx = client
        .data
        .events
        .iter()
        .position(|e| *e == RecordedEvent::KeyboardEnter(client.surface.id()))
        .expect("wl_keyboard.enter must be delivered.");
    assert!(
        clip_idx < enter_idx,
        "wl_data_device.selection must arrive strictly before wl_keyboard.enter: {:?}",
        client.data.events,
    );
    assert!(
        prim_idx < enter_idx,
        "zwp_primary_selection_device_v1.selection must arrive strictly before wl_keyboard.enter: {:?}",
        client.data.events,
    );

    // 2. Missed `Leave` -> `KeyboardEvent::Enter` on a second surface of the
    //    same client: fresh selection offers must still be re-sent strictly
    //    before `wl_keyboard.enter`.
    client.data.events.clear();
    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 11,
        surface_id: surface2_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.roundtrip(&mut client);
    let clip_idx2 = client
        .data
        .events
        .iter()
        .position(|e| *e == RecordedEvent::DeviceSelection(true))
        .expect("Missed-leave enter must still re-send wl_data_device.selection.");
    let prim_idx2 = client
        .data
        .events
        .iter()
        .position(|e| *e == RecordedEvent::PrimarySelection(true))
        .expect("Missed-leave enter must still re-send primary selection.");
    let enter_idx2 = client
        .data
        .events
        .iter()
        .position(|e| *e == RecordedEvent::KeyboardEnter(surface2.id()))
        .expect("wl_keyboard.enter for surface2 must be delivered.");
    assert!(
        clip_idx2 < enter_idx2,
        "Missed-leave wl_data_device.selection must arrive before wl_keyboard.enter: {:?}",
        client.data.events,
    );
    assert!(
        prim_idx2 < enter_idx2,
        "Missed-leave primary selection must arrive before wl_keyboard.enter: {:?}",
        client.data.events,
    );

    // 3. Destroying an unrelated unfocused surface (`surface3`) must NOT
    //    disturb the focused client's `selection_focus`.
    client.data.events.clear();
    surface3.destroy();
    h.roundtrip(&mut client);
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Clipboard,
        selection_id: SelectionId(103),
        serial: None,
        mime_types: vec!["text/html".to_string()],
    }));
    h.roundtrip(&mut client);
    assert!(
        client
            .data
            .events
            .contains(&RecordedEvent::OfferMime("text/html".to_string())),
        "Destroying unrelated surface must preserve focused client's selection_focus: {:?}",
        client.data.events,
    );
    assert!(
        client
            .data
            .events
            .contains(&RecordedEvent::DeviceSelection(true)),
        "Focused client must still receive live selection updates after unrelated surface destroy.",
    );

    // 4. Destroying the focused surface (`surface2`) must clear
    //    `selection_focus` so updates while unfocused are NOT pushed, and a
    //    subsequent `Enter` on another surface of the same client delivers the
    //    fresh selection strictly before `wl_keyboard.enter`.
    client.data.events.clear();
    surface2.destroy();
    h.roundtrip(&mut client);
    client.data.events.clear();

    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Clipboard,
        selection_id: SelectionId(104),
        serial: None,
        mime_types: vec!["text/x-while-unfocused".to_string()],
    }));
    h.roundtrip(&mut client);
    assert!(
        !client.data.events.iter().any(|e| matches!(
            e,
            RecordedEvent::DeviceSelection(_) | RecordedEvent::OfferMime(_)
        )),
        "Unfocused client after focused surface destruction must not receive pushed selections: {:?}",
        client.data.events,
    );

    client.data.events.clear();
    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 12,
        surface_id: client.surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.roundtrip(&mut client);
    let mime_idx3 = client
        .data
        .events
        .iter()
        .position(|e| *e == RecordedEvent::OfferMime("text/x-while-unfocused".to_string()))
        .expect("Fresh clipboard MIME must arrive on re-enter after focused surface destroy.");
    let clip_idx3 = client
        .data
        .events
        .iter()
        .position(|e| *e == RecordedEvent::DeviceSelection(true))
        .expect("Fresh wl_data_device.selection must arrive on re-enter.");
    let prim_idx3 = client
        .data
        .events
        .iter()
        .position(|e| *e == RecordedEvent::PrimarySelection(true))
        .expect("Fresh primary selection must arrive on re-enter.");
    let enter_idx3 = client
        .data
        .events
        .iter()
        .position(|e| *e == RecordedEvent::KeyboardEnter(client.surface.id()))
        .expect("wl_keyboard.enter must arrive on re-enter.");
    assert!(
        mime_idx3 < clip_idx3 && clip_idx3 < enter_idx3 && prim_idx3 < enter_idx3,
        "Fresh clipboard & primary selections must arrive strictly before wl_keyboard.enter: {:?}",
        client.data.events,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_session_locked_clears_host_clipboard_without_clobbering_client_clipboard() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();

    // Focus client so it receives clipboard and primary selection offers.
    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 1,
        surface_id: client.surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.roundtrip(&mut client);
    h.drain_requests();

    // 1. Host clipboard & primary active -> `SessionLocked(true)` clears both
    //    and cancels any active pipes.
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Clipboard,
        selection_id: SelectionId(30),
        serial: None,
        mime_types: vec!["text/plain".to_string()],
    }));
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Primary,
        selection_id: SelectionId(31),
        serial: None,
        mime_types: vec!["text/plain".to_string()],
    }));
    h.roundtrip(&mut client);
    assert!(client.data.last_offer.is_some());
    assert!(client.data.last_primary_offer.is_some());

    let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    h.state.pipe_pump.start_write(TransferId(42), w_fd);
    assert!(!h.state.pipe_pump.is_empty());

    h.send_event(Event::SessionLocked(true));
    h.roundtrip(&mut client);
    assert!(h.state.pipe_pump.is_empty());
    let mut got = Vec::new();
    assert_eq!(File::from(r_fd).read_to_end(&mut got).unwrap(), 0);
    assert!(
        client
            .data
            .events
            .contains(&RecordedEvent::DeviceSelection(false)),
        "Host clipboard offer must be cleared on SessionLocked(true).",
    );
    assert!(
        client
            .data
            .events
            .contains(&RecordedEvent::PrimarySelection(false)),
        "Host primary offer must be cleared on SessionLocked(true).",
    );
    client.data.events.clear();

    // Offer arriving while locked is ignored as defense-in-depth.
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Clipboard,
        selection_id: SelectionId(32),
        serial: None,
        mime_types: vec!["text/plain".to_string()],
    }));
    h.roundtrip(&mut client);
    assert!(
        !client
            .data
            .events
            .contains(&RecordedEvent::DeviceSelection(true)),
        "Selection Offer arriving while locked must not advertise a host offer.",
    );

    // 2. Unlock, let the remote client own both clipboard and primary, then
    //    lock again: client-owned selections must NOT be clobbered or cancelled.
    h.send_event(Event::SessionLocked(false));
    h.roundtrip(&mut client);

    let source = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    source.offer("text/plain".to_string());
    client.data_device.set_selection(Some(&source), 1);
    let primary_source = client
        .data
        .primary_manager
        .as_ref()
        .unwrap()
        .create_source(&client.qh, ());
    primary_source.offer("text/plain".to_string());
    client
        .primary_device
        .set_selection(Some(&primary_source), 1);
    h.roundtrip(&mut client);
    client.data.events.clear();

    h.send_event(Event::SessionLocked(true));
    h.roundtrip(&mut client);
    assert!(
        !client.data.events.contains(&RecordedEvent::SourceCancelled),
        "SessionLocked(true) must not cancel a remote-app-owned clipboard selection.",
    );
    assert!(
        !client
            .data
            .events
            .contains(&RecordedEvent::PrimarySourceCancelled),
        "SessionLocked(true) must not cancel a remote-app-owned primary selection.",
    );
    assert!(
        !client
            .data
            .events
            .contains(&RecordedEvent::DeviceSelection(false)),
        "Remote-app-owned clipboard offer must remain intact on SessionLocked(true).",
    );
    assert!(
        !client
            .data
            .events
            .contains(&RecordedEvent::PrimarySelection(false)),
        "Remote-app-owned primary offer must remain intact on SessionLocked(true).",
    );

    drop((source, primary_source, client));
    let _ = h.display.dispatch_clients(&mut h.state);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_selection_focus_loss_clears_offer_rejects_stale_read_and_caps_mimes() {
    use std::io::Read;

    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let mut dc = h.add_headless_data_control_client(true, Some(2));
    client.data.events.clear();
    dc.data.events.clear();

    // Host offers clipboard and primary selections; focus client to deliver offers.
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Clipboard,
        selection_id: SelectionId(200),
        serial: None,
        mime_types: vec!["text/plain".to_string()],
    }));
    h.send_event(Event::Selection(SelectionMessage::Offer {
        kind: SelectionKind::Primary,
        selection_id: SelectionId(201),
        serial: None,
        mime_types: vec!["text/plain".to_string()],
    }));
    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 10,
        surface_id: client.surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.roundtrip(&mut client);
    h.roundtrip_dc(&mut dc);

    let stale_clip = client.data.last_offer.clone().unwrap();
    let stale_primary = client.data.last_primary_offer.clone().unwrap();
    client.data.events.clear();
    while h.rx.try_recv().is_ok() {}

    // Losing keyboard focus revokes both clipboard and primary selection with `None`.
    h.send_event(Event::KeyboardEvent(KeyboardEvent::Leave { serial: 11 }));
    h.roundtrip(&mut client);
    assert!(
        client
            .data
            .events
            .contains(&RecordedEvent::DeviceSelection(false)),
        "Focus loss must send wl_data_device.selection(None): {:?}",
        client.data.events,
    );
    assert!(
        client
            .data
            .events
            .contains(&RecordedEvent::PrimarySelection(false)),
        "Focus loss must send zwp_primary_selection_device_v1.selection(None): {:?}",
        client.data.events,
    );

    // Calling `receive` on the retained stale offers closes the pipe immediately
    // with EOF and does not forward `SelectionMessage::Read`.
    let (r_clip, w_clip) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    let (r_prim, w_prim) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    stale_clip.receive("text/plain".to_string(), w_clip.as_fd());
    stale_primary.receive("text/plain".to_string(), w_prim.as_fd());
    drop((w_clip, w_prim));
    h.roundtrip(&mut client);

    let mut buf = Vec::new();
    std::fs::File::from(r_clip).read_to_end(&mut buf).unwrap();
    assert!(buf.is_empty());
    std::fs::File::from(r_prim).read_to_end(&mut buf).unwrap();
    assert!(buf.is_empty());
    assert!(
        !h.rx.try_iter().any(|msg| matches!(
            msg,
            SendType::Object(Request::Selection(SelectionMessage::Read { .. }))
        )),
        "Unfocused stale selection offer must not trigger SelectionMessage::Read.",
    );

    // Data-control clients remain enabled and can read while unfocused.
    let (_r_dc, w_dc) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    dc.data
        .last_ext_clip_offer
        .as_ref()
        .unwrap()
        .receive("text/plain".to_string(), w_dc.as_fd());
    drop(w_dc);
    h.roundtrip_dc(&mut dc);
    assert!(
        h.rx.try_iter().any(|msg| matches!(
            msg,
            SendType::Object(Request::Selection(SelectionMessage::Read { .. }))
        )),
        "Unfocused ext_data_control_v1 read must remain allowed.",
    );

    // Cap MIME count at `MAX_MIME_TYPES` and drop oversized/control-char MIMEs
    // across all four `Offer` handlers.
    let oversized = "x".repeat(selection::MAX_MIME_TYPE_LEN + 1);
    let feed_mimes = |mut offer: Box<dyn FnMut(String)>| {
        offer(String::new());
        offer("bad\x07mime".to_string());
        offer(oversized.clone());
        for i in 0..(selection::MAX_MIME_TYPES + 16) {
            offer(format!("text/x-cap-{i}"));
        }
    };

    let wl_src = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    let wl_src_c = wl_src.clone();
    feed_mimes(Box::new(move |m| wl_src_c.offer(m)));

    let prim_src = client
        .data
        .primary_manager
        .as_ref()
        .unwrap()
        .create_source(&client.qh, ());
    let prim_src_c = prim_src.clone();
    feed_mimes(Box::new(move |m| prim_src_c.offer(m)));

    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 12,
        surface_id: client.surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.roundtrip(&mut client);
    client.data_device.set_selection(Some(&wl_src), 1);
    client.primary_device.set_selection(Some(&prim_src), 1);
    h.roundtrip(&mut client);

    let ext_src = dc
        .data
        .ext_dc_manager
        .as_ref()
        .unwrap()
        .create_data_source(&dc.qh, ());
    let ext_src_c = ext_src.clone();
    feed_mimes(Box::new(move |m| ext_src_c.offer(m)));
    dc.ext_device
        .as_ref()
        .unwrap()
        .set_selection(Some(&ext_src));

    let wlr_src = dc
        .data
        .wlr_dc_manager
        .as_ref()
        .unwrap()
        .create_data_source(&dc.qh, ());
    let wlr_src_c = wlr_src.clone();
    feed_mimes(Box::new(move |m| wlr_src_c.offer(m)));
    dc.wlr_device
        .as_ref()
        .unwrap()
        .set_selection(Some(&wlr_src));
    h.roundtrip_dc(&mut dc);

    let offers: Vec<Vec<String>> = h
        .rx
        .try_iter()
        .filter_map(|msg| match msg {
            SendType::Object(Request::Selection(SelectionMessage::Offer {
                mime_types, ..
            })) if !mime_types.is_empty() => Some(mime_types),
            _ => None,
        })
        .collect();
    assert_eq!(offers.len(), 4);
    for mimes in offers {
        assert_eq!(mimes.len(), selection::MAX_MIME_TYPES);
        assert!(mimes.iter().all(|m| selection::is_valid_mime_type(m)));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_selection_rejection_cancels_source_primary_focus_and_v3_errors() {
    use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction as ClientDndAction;

    let mut h = DndHarness::new(true);
    let mut c1 = h.add_client();
    let mut c2 = h.add_client();

    // 1. Unfocused clipboard & primary `set_selection` both send `cancelled`.
    let clip_src = c1
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&c1.qh, ());
    c1.data_device.set_selection(Some(&clip_src), 1);
    let prim_src = c1
        .data
        .primary_manager
        .as_ref()
        .unwrap()
        .create_source(&c1.qh, ());
    c1.primary_device.set_selection(Some(&prim_src), 1);
    h.roundtrip(&mut c1);
    assert!(c1.data.events.contains(&RecordedEvent::SourceCancelled));
    assert!(
        c1.data
            .events
            .contains(&RecordedEvent::PrimarySourceCancelled)
    );
    c1.data.events.clear();

    // 2. Primary selection succeeds with pointer focus alone (no keyboard focus).
    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: c1.surface_id,
        position: (5.0, 5.0).into(),
        kind: PointerEventKind::Enter { serial: 20 },
    }]));
    h.roundtrip(&mut c1);
    let prim_ok = c1
        .data
        .primary_manager
        .as_ref()
        .unwrap()
        .create_source(&c1.qh, ());
    prim_ok.offer("text/plain".to_owned());
    h.drain_requests();
    c1.primary_device.set_selection(Some(&prim_ok), 0xBEEF);
    h.roundtrip(&mut c1);
    assert!(
        !c1.data
            .events
            .contains(&RecordedEvent::PrimarySourceCancelled)
    );
    assert!(h.drain_requests().iter().any(|r| matches!(
        r,
        Request::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            ..
        })
    )));

    // 3. Foreign serial on focused clipboard client is rejected and cancelled.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id: c2.surface_id,
            position: (1.0, 1.0).into(),
            kind: PointerEventKind::Enter { serial: 29 },
        },
        PointerEvent {
            surface_id: c2.surface_id,
            position: (1.0, 1.0).into(),
            kind: PointerEventKind::Press {
                time: 10,
                button: 0x110,
                serial: 30,
            },
        },
    ]));
    h.roundtrip(&mut c2);
    let foreign_serial = c2
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton { serial, .. } => Some(serial),
            _ => None,
        })
        .unwrap();
    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 31,
        surface_id: c1.surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.roundtrip(&mut c1);
    c1.data.events.clear();
    let clip_foreign = c1
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&c1.qh, ());
    c1.data_device
        .set_selection(Some(&clip_foreign), foreign_serial);
    h.roundtrip(&mut c1);
    assert!(c1.data.events.contains(&RecordedEvent::SourceCancelled));

    // 4. `wl_data_source` v3 protocol errors: duplicate `set_actions`, `set_actions`
    //    then `set_selection`, and reused source in `start_drag`.
    {
        let mut bad = h.add_client();
        let src = bad
            .data
            .data_device_manager
            .as_ref()
            .unwrap()
            .create_data_source(&bad.qh, ());
        src.set_actions(ClientDndAction::Copy);
        src.set_actions(ClientDndAction::Move);
        bad.conn.flush().unwrap();
        h.display.dispatch_clients(&mut h.state).unwrap();
        h.display.flush_clients().unwrap();
        let err = format!(
            "{:?}",
            bad.event_queue
                .blocking_dispatch(&mut bad.data)
                .unwrap_err()
        );
        assert!(
            err.contains("InvalidSource") || err.contains("code: 1"),
            "{err}"
        );
    }
    {
        let mut bad = h.add_client();
        let src = bad
            .data
            .data_device_manager
            .as_ref()
            .unwrap()
            .create_data_source(&bad.qh, ());
        src.set_actions(ClientDndAction::Copy);
        bad.data_device.set_selection(Some(&src), 1);
        bad.conn.flush().unwrap();
        h.display.dispatch_clients(&mut h.state).unwrap();
        h.display.flush_clients().unwrap();
        let err = format!(
            "{:?}",
            bad.event_queue
                .blocking_dispatch(&mut bad.data)
                .unwrap_err()
        );
        assert!(
            err.contains("InvalidSource") || err.contains("code: 1"),
            "{err}"
        );
    }
    {
        let mut bad = h.add_client();
        let src = bad
            .data
            .data_device_manager
            .as_ref()
            .unwrap()
            .create_data_source(&bad.qh, ());
        bad.data_device
            .start_drag(Some(&src), &bad.surface, None, 1);
        bad.data_device
            .start_drag(Some(&src), &bad.surface, None, 2);
        bad.conn.flush().unwrap();
        h.display.dispatch_clients(&mut h.state).unwrap();
        h.display.flush_clients().unwrap();
        let err = format!(
            "{:?}",
            bad.event_queue
                .blocking_dispatch(&mut bad.data)
                .unwrap_err()
        );
        assert!(
            err.contains("UsedSource") || err.contains("code: 1"),
            "{err}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_same_host_dnd_short_circuits_receive_locally_wire() {
    use std::io::Write;
    use std::os::fd::AsFd;

    use nix::fcntl::OFlag;
    use nix::unistd;
    use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction as ClientDndAction;

    let mut h = DndHarness::new(true);
    let mut src_client = h.add_client();
    let mut dst_client = h.add_client();

    // Deliver pointer enter + press on `src_client` so `start_drag` serial validates.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id: src_client.surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Enter { serial: 300 },
        },
        PointerEvent {
            surface_id: src_client.surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Press {
                time: 10,
                button: 0x110,
                serial: 301,
            },
        },
    ]));
    h.roundtrip(&mut src_client);
    let press_serial = src_client
        .data
        .events
        .iter()
        .rev()
        .find_map(|ev| match *ev {
            RecordedEvent::PointerButton {
                serial,
                pressed: true,
                ..
            } => Some(serial),
            _ => None,
        })
        .expect("src_client must observe button press serial");

    let source = src_client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&src_client.qh, ());
    source.offer("application/x-moz-tabbrowser-tab".to_string());
    source.set_actions(ClientDndAction::Move | ClientDndAction::Copy);
    src_client
        .data_device
        .start_drag(Some(&source), &src_client.surface, None, press_serial);
    h.roundtrip(&mut src_client);

    let source_id = h
        .drain_requests()
        .into_iter()
        .find_map(|req| match req {
            Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(sd))) => {
                Some(sd.source_id)
            },
            _ => None,
        })
        .expect("wprsd must emit StartDrag");

    // 1. Matching `local_source_id: Some(source_id)` short-circuits `offer.receive`
    //    directly into `source.send` without emitting `DnDRequestDataTransfer`.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 90,
            serial: 302,
            surface: dst_client.surface_id,
            loc: (20.0, 30.0).into(),
            source_actions: (DndAction::Move | DndAction::Copy).into(),
            selected_action: DndAction::Move.into(),
            mime_types: vec!["application/x-moz-tabbrowser-tab".to_string()],
            local_source_id: Some(source_id),
        }),
    )));
    h.roundtrip(&mut dst_client);

    let offer = dst_client
        .data
        .last_offer
        .clone()
        .expect("dst_client must receive DnD offer");
    let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    offer.receive("application/x-moz-tabbrowser-tab".to_string(), w_fd.as_fd());
    drop(w_fd);
    h.roundtrip(&mut dst_client);
    h.roundtrip(&mut src_client);

    let wire_reqs = h.drain_requests();
    assert!(
        !wire_reqs.iter().any(|r| matches!(
            r,
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDRequestDataTransfer { .. }
            ))
        )),
        "Same-host DnD receive must not emit DnDRequestDataTransfer: {wire_reqs:?}",
    );
    let (sent_mime, send_fd) = src_client
        .data
        .send_fds
        .pop()
        .expect("Local DnD source must receive direct send(mime, fd)");
    assert_eq!(sent_mime, "application/x-moz-tabbrowser-tab");
    let mut writer_file = std::fs::File::from(send_fd);
    writer_file.write_all(b"tab-payload-42").unwrap();
    drop(writer_file);
    let payload = std::io::read_to_string(std::fs::File::from(r_fd)).unwrap();
    assert_eq!(payload, "tab-payload-42");

    // 2. Non-matching `local_source_id: Some(999)` falls back to normal host
    //    `DnDRequestDataTransfer`.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 91,
            serial: 303,
            surface: dst_client.surface_id,
            loc: (22.0, 32.0).into(),
            source_actions: DndAction::Copy.into(),
            selected_action: DndAction::Copy.into(),
            mime_types: vec!["application/x-moz-tabbrowser-tab".to_string()],
            local_source_id: Some(source_id + 999),
        }),
    )));
    h.roundtrip(&mut dst_client);
    let offer2 = dst_client.data.last_offer.clone().unwrap();
    let (_r_fd2, w_fd2) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    offer2.receive(
        "application/x-moz-tabbrowser-tab".to_string(),
        w_fd2.as_fd(),
    );
    drop(w_fd2);
    h.roundtrip(&mut dst_client);
    let fallback_reqs = h.drain_requests();
    assert!(
        fallback_reqs.iter().any(|r| matches!(
            r,
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDRequestDataTransfer { offer_id: 91, .. }
            ))
        )),
        "Mismatched local_source_id must fall back to host DnDRequestDataTransfer: {fallback_reqs:?}",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_c4_pre_drop_file_uri_receive_stages_until_drop_and_closes_on_leave_or_destroy() {
    use nix::fcntl::FcntlArg;
    use nix::fcntl::fcntl;

    let mut h = DndHarness::new(true);
    h.state.session_mut().file_dnd_enabled = true;
    let mut dst_client = h.add_client();
    let dst_surface_id = dst_client.surface_id;

    let set_nonblocking = |fd: &OwnedFd| {
        let flags = fcntl(fd, FcntlArg::F_GETFL).unwrap();
        let mut oflags = OFlag::from_bits_truncate(flags);
        oflags.insert(OFlag::O_NONBLOCK);
        fcntl(fd, FcntlArg::F_SETFL(oflags)).unwrap();
    };

    // Subcase A: Chromium/Electron hover `receive("text/uri-list", fd)` ->
    // zero wire requests before drop -> duplicate hover receive closes old fd ->
    // `DnDDrop` fulfills the latest held fd.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 70,
            serial: 700,
            surface: dst_surface_id,
            loc: (10.0, 10.0).into(),
            source_actions: DndAction::Copy.into(),
            selected_action: DndAction::Copy.into(),
            mime_types: vec![
                "text/uri-list".to_string(),
                "x-special/gnome-copied-files".to_string(),
            ],
            local_source_id: None,
        }),
    )));
    h.roundtrip(&mut dst_client);
    h.drain_requests();

    let offer_a = dst_client.data.last_offer.clone().unwrap();
    let (r_old, w_old) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    set_nonblocking(&r_old);
    offer_a.receive("text/uri-list".to_string(), w_old.as_fd());
    drop(w_old);
    h.roundtrip(&mut dst_client);

    // Zero wire transfer requests must leave `wprsd` before `DnDDrop`.
    assert!(
        h.drain_requests().is_empty(),
        "C4: pre-drop text/uri-list receive must not initiate host transfer before drop"
    );
    let mut probe = [0u8; 16];
    let mut r_old_file = File::from(r_old);
    assert_eq!(
        r_old_file.read(&mut probe).unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock,
        "C4: pre-drop text/uri-list pipe must stay open (pending) before drop"
    );

    // Second pre-drop receive for the same MIME replaces the slot (cap 1/MIME)
    // and closes the superseded pipe cleanly with 0-byte EOF.
    let (r_held, w_held) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    set_nonblocking(&r_held);
    offer_a.receive("text/uri-list".to_string(), w_held.as_fd());
    drop(w_held);
    h.roundtrip(&mut dst_client);
    assert!(h.drain_requests().is_empty());
    assert_eq!(
        r_old_file.read(&mut probe).unwrap(),
        0,
        "C4: superseded pre-drop pipe must receive clean 0-byte EOF"
    );
    let mut r_held_file = File::from(r_held);
    assert_eq!(
        r_held_file.read(&mut probe).unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );

    // Explicit `DnDDrop` emits `DnDRequestDataTransfer` and delivers host data onto `r_held`.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 70 },
    )));
    h.roundtrip(&mut dst_client);
    let reqs = h.drain_requests();
    let transfer_id = reqs
        .iter()
        .find_map(|req| match req {
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDRequestDataTransfer {
                    offer_id: 70,
                    mime_type,
                    transfer_id,
                },
            )) if mime_type == "text/uri-list" => Some(*transfer_id),
            _ => None,
        })
        .expect("C4: DnDDrop must emit DnDRequestDataTransfer for deferred pre-drop receive");

    let expected = b"file:///tmp/staged.txt\r\n";
    h.send_event(Event::Data(DataEvent::TransferData(
        transfer_id,
        DataToTransfer::final_chunk(expected.to_vec()),
    )));
    h.event_loop
        .dispatch(Some(Duration::from_millis(10)), &mut h.state)
        .unwrap();
    let mut received = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match r_held_file.read(&mut probe) {
            Ok(0) => break,
            Ok(n) => received.extend_from_slice(&probe[..n]),
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(Instant::now() < deadline, "timed out reading deferred pipe");
                h.event_loop
                    .dispatch(Some(Duration::from_millis(10)), &mut h.state)
                    .unwrap();
            },
            Err(err) => panic!("unexpected read error: {err}"),
        }
    }
    assert_eq!(received, expected);
    offer_a.destroy();
    h.roundtrip(&mut dst_client);
    h.drain_requests();

    // Subcase B: Hover `receive("text/uri-list", fd)` followed by `DnDLeave`
    // without drop closes `fd` cleanly with 0-byte EOF and zero host requests.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 71,
            serial: 701,
            surface: dst_surface_id,
            loc: (12.0, 12.0).into(),
            source_actions: DndAction::Copy.into(),
            selected_action: DndAction::Copy.into(),
            mime_types: vec!["text/uri-list".to_string()],
            local_source_id: None,
        }),
    )));
    h.roundtrip(&mut dst_client);
    h.drain_requests();

    let offer_b = dst_client.data.last_offer.clone().unwrap();
    let (r_leave, w_leave) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    set_nonblocking(&r_leave);
    offer_b.receive("text/uri-list".to_string(), w_leave.as_fd());
    drop(w_leave);
    h.roundtrip(&mut dst_client);
    assert!(h.drain_requests().is_empty());

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDLeave { offer_id: 71 },
    )));
    h.roundtrip(&mut dst_client);
    assert!(
        h.drain_requests().is_empty(),
        "C4: DnDLeave must never trigger host file transfer"
    );
    let mut r_leave_file = File::from(r_leave);
    assert_eq!(
        r_leave_file.read(&mut probe).unwrap(),
        0,
        "C4: DnDLeave must close deferred pre-drop pipe with 0-byte EOF"
    );
    offer_b.destroy();
    h.roundtrip(&mut dst_client);
    h.drain_requests();

    // Subcase C: Destroying the offer before drop also closes deferred fd cleanly.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 72,
            serial: 702,
            surface: dst_surface_id,
            loc: (14.0, 14.0).into(),
            source_actions: DndAction::Copy.into(),
            selected_action: DndAction::Copy.into(),
            mime_types: vec!["text/uri-list".to_string()],
            local_source_id: None,
        }),
    )));
    h.roundtrip(&mut dst_client);
    h.drain_requests();

    let offer_c = dst_client.data.last_offer.clone().unwrap();
    let (r_destroy, w_destroy) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    set_nonblocking(&r_destroy);
    offer_c.receive("text/uri-list".to_string(), w_destroy.as_fd());
    drop(w_destroy);
    offer_c.destroy();
    h.roundtrip(&mut dst_client);
    assert!(h.drain_requests().is_empty());
    let mut r_destroy_file = File::from(r_destroy);
    assert_eq!(
        r_destroy_file.read(&mut probe).unwrap(),
        0,
        "C4: wl_data_offer.destroy must close deferred pre-drop pipe with 0-byte EOF"
    );
}
