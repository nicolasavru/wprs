// Copyright 2026 Google LLC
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

//! Host `ext_data_control_v1` and `zwlr_data_control_v1` client wrappers and
//! Wayland dispatch handlers for `wprsc`.
//!
//! When the host compositor advertises either protocol, `wprsc` binds a
//! per-seat data-control device to synchronize host clipboard and primary
//! selections in the background without requiring window focus or input
//! serials, falling back automatically to `wl_data_device` /
//! `zwp_primary_selection_device_v1` if unavailable or revoked via `finished`.

use std::os::fd::AsFd;
use std::os::fd::OwnedFd;
use std::sync::Mutex;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::event_created_child;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::protocols::ext::data_control::v1::client::ext_data_control_device_v1;
use smithay_client_toolkit::reexports::protocols::ext::data_control::v1::client::ext_data_control_device_v1::ExtDataControlDeviceV1;
use smithay_client_toolkit::reexports::protocols::ext::data_control::v1::client::ext_data_control_manager_v1::ExtDataControlManagerV1;
use smithay_client_toolkit::reexports::protocols::ext::data_control::v1::client::ext_data_control_offer_v1;
use smithay_client_toolkit::reexports::protocols::ext::data_control::v1::client::ext_data_control_offer_v1::ExtDataControlOfferV1;
use smithay_client_toolkit::reexports::protocols::ext::data_control::v1::client::ext_data_control_source_v1;
use smithay_client_toolkit::reexports::protocols::ext::data_control::v1::client::ext_data_control_source_v1::ExtDataControlSourceV1;
use smithay_client_toolkit::reexports::protocols_wlr::data_control::v1::client::zwlr_data_control_device_v1;
use smithay_client_toolkit::reexports::protocols_wlr::data_control::v1::client::zwlr_data_control_device_v1::ZwlrDataControlDeviceV1;
use smithay_client_toolkit::reexports::protocols_wlr::data_control::v1::client::zwlr_data_control_manager_v1::ZwlrDataControlManagerV1;
use smithay_client_toolkit::reexports::protocols_wlr::data_control::v1::client::zwlr_data_control_offer_v1;
use smithay_client_toolkit::reexports::protocols_wlr::data_control::v1::client::zwlr_data_control_offer_v1::ZwlrDataControlOfferV1;
use smithay_client_toolkit::reexports::protocols_wlr::data_control::v1::client::zwlr_data_control_source_v1;
use smithay_client_toolkit::reexports::protocols_wlr::data_control::v1::client::zwlr_data_control_source_v1::ZwlrDataControlSourceV1;

use crate::client::HostSelectionOffer;
use crate::client::WprsClientState;
use wprs_protocol::pipe_pump;
use wprs_protocol::prelude::*;
use wprs_protocol::selection::DataControlProtocol;
use wprs_protocol::serialization::wayland::SelectionKind;

/// User data attached to an active host data-control offer accumulating its
/// advertised MIME types before `selection` / `primary_selection` fires.
#[derive(Debug, Default)]
pub(crate) struct DataControlOfferData {
    mime_types: Mutex<Vec<String>>,
}

impl DataControlOfferData {
    fn mime_types(&self) -> Vec<String> {
        self.mime_types.lock().unwrap().clone()
    }
}

/// User data attached to a per-seat host data-control device holding
/// offers announced by `data_offer` that have not yet been committed by a
/// `selection` or `primary_selection` event.
#[derive(Debug, Default)]
pub(crate) struct DataControlDeviceData {
    pending_offers: Mutex<Vec<HostDataControlOffer>>,
}

impl DataControlDeviceData {
    fn push_pending(&self, offer: HostDataControlOffer) {
        self.pending_offers.lock().unwrap().push(offer);
    }

    fn take_pending_ext(&self, offer: ExtDataControlOfferV1) -> HostDataControlOffer {
        let mut pending = self.pending_offers.lock().unwrap();
        if let Some(pos) = pending
            .iter()
            .position(|existing| matches!(existing, HostDataControlOffer::Ext(o) if o == &offer))
        {
            pending.swap_remove(pos)
        } else {
            HostDataControlOffer::Ext(offer)
        }
    }

    fn take_pending_wlr(&self, offer: ZwlrDataControlOfferV1) -> HostDataControlOffer {
        let mut pending = self.pending_offers.lock().unwrap();
        if let Some(pos) = pending
            .iter()
            .position(|existing| matches!(existing, HostDataControlOffer::Wlr(o) if o == &offer))
        {
            pending.swap_remove(pos)
        } else {
            HostDataControlOffer::Wlr(offer)
        }
    }

    fn clear_pending(&self) {
        self.pending_offers.lock().unwrap().clear();
    }
}

/// Host compositor data-control manager global (`ext_data_control_manager_v1`
/// preferred, falling back to `zwlr_data_control_manager_v1` v2 or v1).
#[derive(Debug)]
pub(crate) enum HostDataControlManager {
    Ext(ExtDataControlManagerV1),
    Wlr(ZwlrDataControlManagerV1),
}

impl HostDataControlManager {
    /// Probes the host registry and binds the highest-priority data-control
    /// manager global available.
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let (ext_ver, wlr_ver) = globals.contents().with_list(|list| {
            let ext_ver = list
                .iter()
                .find(|g| g.interface == ExtDataControlManagerV1::interface().name)
                .map(|g| g.version);
            let wlr_ver = list
                .iter()
                .find(|g| g.interface == ZwlrDataControlManagerV1::interface().name)
                .map(|g| g.version);
            (ext_ver, wlr_ver)
        });

        match DataControlProtocol::select(ext_ver, wlr_ver)? {
            DataControlProtocol::ExtV1 => {
                match globals.bind::<ExtDataControlManagerV1, _, _>(qh, 1..=1, ()) {
                    Ok(mgr) => {
                        info!(
                            "Bound host ext_data_control_manager_v1 for background selection sync."
                        );
                        return Some(Self::Ext(mgr));
                    },
                    Err(err) => {
                        warn!("Failed to bind ext_data_control_manager_v1: {err}");
                        DataControlProtocol::select(None, wlr_ver)?;
                    },
                }
                match globals.bind::<ZwlrDataControlManagerV1, _, _>(qh, 1..=2, ()) {
                    Ok(mgr) => {
                        info!(
                            version = mgr.version(),
                            "Fell back to host zwlr_data_control_manager_v1 for background selection sync.",
                        );
                        Some(Self::Wlr(mgr))
                    },
                    Err(err) => {
                        warn!("Failed to bind zwlr_data_control_manager_v1: {err}");
                        None
                    },
                }
            },
            DataControlProtocol::WlrV2 | DataControlProtocol::WlrV1 => {
                match globals.bind::<ZwlrDataControlManagerV1, _, _>(qh, 1..=2, ()) {
                    Ok(mgr) => {
                        info!(
                            version = mgr.version(),
                            "Bound host zwlr_data_control_manager_v1 for background selection sync.",
                        );
                        Some(Self::Wlr(mgr))
                    },
                    Err(err) => {
                        warn!("Failed to bind zwlr_data_control_manager_v1: {err}");
                        None
                    },
                }
            },
        }
    }

    pub(crate) fn get_data_device(
        &self,
        qh: &QueueHandle<WprsClientState>,
        seat: &WlSeat,
    ) -> HostDataControlDevice {
        match self {
            Self::Ext(mgr) => HostDataControlDevice::Ext(mgr.get_data_device(
                seat,
                qh,
                DataControlDeviceData::default(),
            )),
            Self::Wlr(mgr) => HostDataControlDevice::Wlr(mgr.get_data_device(
                seat,
                qh,
                DataControlDeviceData::default(),
            )),
        }
    }

    pub(crate) fn create_data_source(
        &self,
        qh: &QueueHandle<WprsClientState>,
        mime_types: &[String],
    ) -> HostDataControlSource {
        match self {
            Self::Ext(mgr) => {
                let source = mgr.create_data_source(qh, ());
                for mime in mime_types {
                    source.offer(mime.clone());
                }
                HostDataControlSource::Ext(source)
            },
            Self::Wlr(mgr) => {
                let source = mgr.create_data_source(qh, ());
                for mime in mime_types {
                    source.offer(mime.clone());
                }
                HostDataControlSource::Wlr(source)
            },
        }
    }
}

impl Drop for HostDataControlManager {
    fn drop(&mut self) {
        match self {
            Self::Ext(mgr) => {
                if mgr.is_alive() {
                    mgr.destroy();
                }
            },
            Self::Wlr(mgr) => {
                if mgr.is_alive() {
                    mgr.destroy();
                }
            },
        }
    }
}

/// Per-seat host data-control device bound by `wprsc`.
#[derive(Debug)]
pub(crate) enum HostDataControlDevice {
    Ext(ExtDataControlDeviceV1),
    Wlr(ZwlrDataControlDeviceV1),
}

impl HostDataControlDevice {
    pub(crate) fn protocol(&self) -> DataControlProtocol {
        match self {
            Self::Ext(_) => DataControlProtocol::ExtV1,
            Self::Wlr(device) => DataControlProtocol::select(None, Some(device.version()))
                .expect("bound zwlr_data_control_device_v1 must have version >= 1"),
        }
    }

    pub(crate) fn handles(&self, kind: SelectionKind) -> bool {
        self.protocol().handles(kind)
    }

    pub(crate) fn matches_ext(&self, device: &ExtDataControlDeviceV1) -> bool {
        matches!(self, Self::Ext(current) if current == device)
    }

    pub(crate) fn matches_wlr(&self, device: &ZwlrDataControlDeviceV1) -> bool {
        matches!(self, Self::Wlr(current) if current == device)
    }

    pub(crate) fn set_selection(
        &self,
        kind: SelectionKind,
        source: Option<&HostDataControlSource>,
    ) {
        match (self, kind, source) {
            (Self::Ext(dev), SelectionKind::Clipboard, Some(HostDataControlSource::Ext(src))) => {
                dev.set_selection(Some(src));
            },
            (Self::Ext(dev), SelectionKind::Clipboard, None) => {
                dev.set_selection(None);
            },
            (Self::Ext(dev), SelectionKind::Primary, Some(HostDataControlSource::Ext(src))) => {
                dev.set_primary_selection(Some(src));
            },
            (Self::Ext(dev), SelectionKind::Primary, None) => {
                dev.set_primary_selection(None);
            },
            (Self::Wlr(dev), SelectionKind::Clipboard, Some(HostDataControlSource::Wlr(src))) => {
                dev.set_selection(Some(src));
            },
            (Self::Wlr(dev), SelectionKind::Clipboard, None) => {
                dev.set_selection(None);
            },
            (Self::Wlr(dev), SelectionKind::Primary, Some(HostDataControlSource::Wlr(src))) => {
                assert!(
                    self.handles(SelectionKind::Primary),
                    "set_primary_selection requires zwlr_data_control_v1 v2"
                );
                dev.set_primary_selection(Some(src));
            },
            (Self::Wlr(dev), SelectionKind::Primary, None) => {
                assert!(
                    self.handles(SelectionKind::Primary),
                    "set_primary_selection requires zwlr_data_control_v1 v2"
                );
                dev.set_primary_selection(None);
            },
            _ => unreachable!("mismatched data-control device and source protocol"),
        }
    }
}

impl Drop for HostDataControlDevice {
    fn drop(&mut self) {
        match self {
            Self::Ext(device) => {
                if device.is_alive() {
                    device.destroy();
                }
            },
            Self::Wlr(device) => {
                if device.is_alive() {
                    device.destroy();
                }
            },
        }
    }
}

/// Active host selection offer received through a data-control device.
///
/// Automatically sends the Wayland `destroy` destructor request when replaced,
/// cleared, or ignored as an echo offer.
#[derive(Debug)]
pub(crate) enum HostDataControlOffer {
    Ext(ExtDataControlOfferV1),
    Wlr(ZwlrDataControlOfferV1),
}

impl HostDataControlOffer {
    pub(crate) fn receive(&self, mime_type: String) -> Option<OwnedFd> {
        let (read_fd, write_fd) = match pipe_pump::create_nonblocking_read_pipe() {
            Ok(fds) => fds,
            Err(err) => {
                warn!("Failed to create pipe for data-control offer receive: {err}");
                return None;
            },
        };
        match self {
            Self::Ext(offer) => {
                if !offer.is_alive() {
                    return None;
                }
                offer.receive(mime_type, write_fd.as_fd());
            },
            Self::Wlr(offer) => {
                if !offer.is_alive() {
                    return None;
                }
                offer.receive(mime_type, write_fd.as_fd());
            },
        }
        Some(read_fd)
    }
}

impl Drop for HostDataControlOffer {
    fn drop(&mut self) {
        match self {
            Self::Ext(offer) => {
                if offer.is_alive() {
                    offer.destroy();
                }
            },
            Self::Wlr(offer) => {
                if offer.is_alive() {
                    offer.destroy();
                }
            },
        }
    }
}

/// Active proxy selection source registered on a host data-control device.
#[derive(Debug)]
pub(crate) enum HostDataControlSource {
    Ext(ExtDataControlSourceV1),
    Wlr(ZwlrDataControlSourceV1),
}

impl HostDataControlSource {
    pub(crate) fn matches_ext(&self, source: &ExtDataControlSourceV1) -> bool {
        matches!(self, Self::Ext(current) if current == source)
    }

    pub(crate) fn matches_wlr(&self, source: &ZwlrDataControlSourceV1) -> bool {
        matches!(self, Self::Wlr(current) if current == source)
    }
}

impl Drop for HostDataControlSource {
    fn drop(&mut self) {
        match self {
            Self::Ext(source) => {
                if source.is_alive() {
                    source.destroy();
                }
            },
            Self::Wlr(source) => {
                if source.is_alive() {
                    source.destroy();
                }
            },
        }
    }
}

impl Dispatch<ExtDataControlOfferV1, DataControlOfferData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        _state: &mut Self,
        _offer: &ExtDataControlOfferV1,
        event: ext_data_control_offer_v1::Event,
        data: &DataControlOfferData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let ext_data_control_offer_v1::Event::Offer { mime_type } = event {
            data.mime_types.lock().unwrap().push(mime_type);
        }
    }
}

impl Dispatch<ExtDataControlSourceV1, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        source: &ExtDataControlSourceV1,
        event: ext_data_control_source_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            ext_data_control_source_v1::Event::Send { mime_type, fd } => {
                state.on_host_data_control_source_send(mime_type, fd, |h| {
                    h.matches_ext_data_control(source)
                });
            },
            ext_data_control_source_v1::Event::Cancelled => {
                let handled = state
                    .on_host_data_control_source_cancelled(|h| h.matches_ext_data_control(source));
                if !handled && source.is_alive() {
                    source.destroy();
                }
            },
            _ => {},
        }
    }
}

impl Dispatch<ExtDataControlDeviceV1, DataControlDeviceData> for WprsClientState {
    event_created_child!(WprsClientState, ExtDataControlDeviceV1, [
        ext_data_control_device_v1::EVT_DATA_OFFER_OPCODE => (ExtDataControlOfferV1, DataControlOfferData::default()),
    ]);

    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        device: &ExtDataControlDeviceV1,
        event: ext_data_control_device_v1::Event,
        data: &DataControlDeviceData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            ext_data_control_device_v1::Event::DataOffer { id } => {
                if state.is_active_data_control_device(|dev| dev.matches_ext(device)) {
                    data.push_pending(HostDataControlOffer::Ext(id));
                } else if id.is_alive() {
                    id.destroy();
                }
            },
            ext_data_control_device_v1::Event::Selection { id } => {
                let offer = id.map(|offer_proxy| {
                    let mimes = offer_proxy
                        .data::<DataControlOfferData>()
                        .map(DataControlOfferData::mime_types)
                        .unwrap_or_default();
                    let owned = data.take_pending_ext(offer_proxy);
                    (HostSelectionOffer::DataControl(owned), mimes)
                });
                if state.is_active_data_control_device(|dev| dev.matches_ext(device)) {
                    state.on_host_selection_offer(SelectionKind::Clipboard, offer);
                }
            },
            ext_data_control_device_v1::Event::PrimarySelection { id } => {
                let offer = id.map(|offer_proxy| {
                    let mimes = offer_proxy
                        .data::<DataControlOfferData>()
                        .map(DataControlOfferData::mime_types)
                        .unwrap_or_default();
                    let owned = data.take_pending_ext(offer_proxy);
                    (HostSelectionOffer::DataControl(owned), mimes)
                });
                if state.is_active_data_control_device(|dev| dev.matches_ext(device)) {
                    state.on_host_selection_offer(SelectionKind::Primary, offer);
                }
            },
            ext_data_control_device_v1::Event::Finished => {
                data.clear_pending();
                if !state.on_host_data_control_finished(|dev| dev.matches_ext(device))
                    && device.is_alive()
                {
                    device.destroy();
                }
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwlrDataControlOfferV1, DataControlOfferData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        _state: &mut Self,
        _offer: &ZwlrDataControlOfferV1,
        event: zwlr_data_control_offer_v1::Event,
        data: &DataControlOfferData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zwlr_data_control_offer_v1::Event::Offer { mime_type } = event {
            data.mime_types.lock().unwrap().push(mime_type);
        }
    }
}

impl Dispatch<ZwlrDataControlSourceV1, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        source: &ZwlrDataControlSourceV1,
        event: zwlr_data_control_source_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_data_control_source_v1::Event::Send { mime_type, fd } => {
                state.on_host_data_control_source_send(mime_type, fd, |h| {
                    h.matches_wlr_data_control(source)
                });
            },
            zwlr_data_control_source_v1::Event::Cancelled => {
                let handled = state
                    .on_host_data_control_source_cancelled(|h| h.matches_wlr_data_control(source));
                if !handled && source.is_alive() {
                    source.destroy();
                }
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwlrDataControlDeviceV1, DataControlDeviceData> for WprsClientState {
    event_created_child!(WprsClientState, ZwlrDataControlDeviceV1, [
        zwlr_data_control_device_v1::EVT_DATA_OFFER_OPCODE => (ZwlrDataControlOfferV1, DataControlOfferData::default()),
    ]);

    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        device: &ZwlrDataControlDeviceV1,
        event: zwlr_data_control_device_v1::Event,
        data: &DataControlDeviceData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_data_control_device_v1::Event::DataOffer { id } => {
                if state.is_active_data_control_device(|dev| dev.matches_wlr(device)) {
                    data.push_pending(HostDataControlOffer::Wlr(id));
                } else if id.is_alive() {
                    id.destroy();
                }
            },
            zwlr_data_control_device_v1::Event::Selection { id } => {
                let offer = id.map(|offer_proxy| {
                    let mimes = offer_proxy
                        .data::<DataControlOfferData>()
                        .map(DataControlOfferData::mime_types)
                        .unwrap_or_default();
                    let owned = data.take_pending_wlr(offer_proxy);
                    (HostSelectionOffer::DataControl(owned), mimes)
                });
                if state.is_active_data_control_device(|dev| dev.matches_wlr(device)) {
                    state.on_host_selection_offer(SelectionKind::Clipboard, offer);
                }
            },
            zwlr_data_control_device_v1::Event::PrimarySelection { id } => {
                let offer = id.map(|offer_proxy| {
                    let mimes = offer_proxy
                        .data::<DataControlOfferData>()
                        .map(DataControlOfferData::mime_types)
                        .unwrap_or_default();
                    let owned = data.take_pending_wlr(offer_proxy);
                    (HostSelectionOffer::DataControl(owned), mimes)
                });
                if state.is_active_data_control_device(|dev| {
                    dev.matches_wlr(device) && dev.handles(SelectionKind::Primary)
                }) {
                    state.on_host_selection_offer(SelectionKind::Primary, offer);
                }
            },
            zwlr_data_control_device_v1::Event::Finished => {
                data.clear_pending();
                if !state.on_host_data_control_finished(|dev| dev.matches_wlr(device))
                    && device.is_alive()
                {
                    device.destroy();
                }
            },
            _ => {},
        }
    }
}
