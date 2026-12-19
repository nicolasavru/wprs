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

//! Custom `wp_cursor_shape_v1` global supporting both `wl_pointer` and
//! `wprsd`'s custom `zwp_tablet_tool_v2` resources.

use smithay::input::SeatHandler;
use smithay::input::WeakSeat;
use smithay::input::pointer::CursorImageStatus as SmithayCursorImageStatus;
use smithay::input::pointer::PointerHandle;
use smithay::reexports::wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_device_v1;
use smithay::reexports::wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_device_v1::Shape;
use smithay::reexports::wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_device_v1::WpCursorShapeDeviceV1;
use smithay::reexports::wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_manager_v1;
use smithay::reexports::wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2::ZwpTabletToolV2;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum;
use smithay::reexports::wayland_server::Weak;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::protocol::wl_pointer::WlPointer;
use smithay::utils::Serial;
use smithay::wayland::seat::WaylandFocus;

use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::CursorShape;
use crate::server::WprsServerState;
use crate::proto_conv::ClientIdExt;
use crate::proto_conv::FromSmithay;
use crate::proto_conv::IntoSmithay;
use crate::server::smithay_handlers::tablet::TabletToolResourceData;
use crate::serial_map::SerialKind;

const MAX_CURSOR_SHAPE_MANAGER_VERSION: u32 = 2;

/// Marker user data for the `wp_cursor_shape_manager_v1` global.
pub struct CursorShapeGlobalData;

/// Per-resource user data for `wp_cursor_shape_device_v1`.
pub enum CursorShapeDeviceData {
    Inert,
    Pointer {
        seat: WeakSeat<WprsServerState>,
        pointer: Weak<WlPointer>,
    },
    TabletTool(Weak<ZwpTabletToolV2>),
}

// TODO(smithay): Replace with `smithay::wayland::cursor_shape::CursorShapeManagerState`
// once upstream decouples `get_tablet_tool_v2` from `TabletToolUserData` (and
// posts `invalid_shape` on unknown / v2-on-v1 shape values) or `wprsd` migrates
// to Smithay's `TabletManagerState`.
/// Server-side `wp_cursor_shape_manager_v1` (v2) global state.
pub struct WprsCursorShapeManagerState {
    global: GlobalId,
}

impl WprsCursorShapeManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, WpCursorShapeManagerV1, _>(
            MAX_CURSOR_SHAPE_MANAGER_VERSION,
            CursorShapeGlobalData,
        );
        Self { global }
    }

    pub(crate) fn into_global(self) -> GlobalId {
        self.global
    }
}

impl GlobalDispatch<WpCursorShapeManagerV1, CursorShapeGlobalData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpCursorShapeManagerV1>,
        _global_data: &CursorShapeGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<WpCursorShapeManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _manager: &WpCursorShapeManagerV1,
        request: wp_cursor_shape_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_cursor_shape_manager_v1::Request::GetPointer {
                cursor_shape_device,
                pointer,
            } => {
                let device_data = if pointer.is_alive()
                    && PointerHandle::<Self>::from_resource(&pointer)
                        .is_some_and(|handle| state.seat.get_pointer() == Some(handle))
                {
                    CursorShapeDeviceData::Pointer {
                        seat: state.seat.downgrade(),
                        pointer: pointer.downgrade(),
                    }
                } else {
                    CursorShapeDeviceData::Inert
                };
                data_init.init(cursor_shape_device, device_data);
            },
            wp_cursor_shape_manager_v1::Request::GetTabletToolV2 {
                cursor_shape_device,
                tablet_tool,
            } => {
                let device_data = if tablet_tool.is_alive() {
                    CursorShapeDeviceData::TabletTool(tablet_tool.downgrade())
                } else {
                    CursorShapeDeviceData::Inert
                };
                data_init.init(cursor_shape_device, device_data);
            },
            wp_cursor_shape_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<WpCursorShapeDeviceV1, CursorShapeDeviceData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        client: &Client,
        resource: &WpCursorShapeDeviceV1,
        request: wp_cursor_shape_device_v1::Request,
        data: &CursorShapeDeviceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let wp_cursor_shape_device_v1::Request::SetShape { serial, shape } = request else {
            return;
        };
        let WEnum::Value(shape) = shape else {
            resource.post_error(
                wp_cursor_shape_device_v1::Error::InvalidShape,
                "Invalid cursor shape.",
            );
            return;
        };
        if resource.version() < 2 && matches!(shape, Shape::DndAsk | Shape::AllResize) {
            resource.post_error(
                wp_cursor_shape_device_v1::Error::InvalidShape,
                "Cursor shape requires wp_cursor_shape_v1 version 2.",
            );
            return;
        }
        let wire_shape = CursorShape::from_smithay(shape);
        match data {
            CursorShapeDeviceData::Inert => {},
            CursorShapeDeviceData::Pointer { seat, pointer } => {
                let (Some(seat), Ok(_pointer)) = (seat.upgrade(), pointer.upgrade()) else {
                    return;
                };
                let Some(handle) = seat.get_pointer() else {
                    return;
                };
                let in_grab = handle
                    .grab_start_data()
                    .and_then(|start| start.focus)
                    .is_some_and(|(focus, _)| focus.same_client_as(&resource.id()));
                let has_focus = handle
                    .current_focus()
                    .is_some_and(|focus| focus.same_client_as(&resource.id()));
                let client_id = ClientId::from_client(client);
                let matches_enter_serial = state.active_session().is_some_and(|session| {
                    session
                        .serial_map
                        .get_for_client(Serial::from(serial), client_id)
                        .is_some_and(|entry| {
                            entry.kind == SerialKind::PointerEnter
                                && Some(entry.host_serial) == session.last_pointer_enter_serial
                        })
                });
                if !in_grab && !(has_focus && matches_enter_serial) {
                    return;
                }
                state.cursor_image(
                    &seat,
                    SmithayCursorImageStatus::Named(wire_shape.into_smithay()),
                );
            },
            CursorShapeDeviceData::TabletTool(weak_tool) => {
                let Ok(tool) = weak_tool.upgrade() else {
                    return;
                };
                let Some(tool_data) = tool.data::<TabletToolResourceData>() else {
                    return;
                };
                state.handle_tablet_tool_set_cursor_shape(client, tool_data.id, serial, wire_shape);
            },
        }
    }
}
