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

//! Shared dual-display wire harness (`TestHostServer` <-> `WprsState` <->
//! synthetic inner `Xwayland` client) for `xwayland-xdg-shell` protocol proxy
//! tests.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::io;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_protocols::wp::alpha_modifier::v1::server::wp_alpha_modifier_surface_v1 as srv_alpha_surf;
use smithay::reexports::wayland_protocols::wp::alpha_modifier::v1::server::wp_alpha_modifier_v1 as srv_alpha_mgr;
use smithay::reexports::wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_device_v1 as srv_cursor_dev;
use smithay::reexports::wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_manager_v1 as srv_cursor_mgr;
use smithay::reexports::wayland_protocols::wp::fractional_scale::v1::server::wp_fractional_scale_manager_v1 as srv_frac_mgr;
use smithay::reexports::wayland_protocols::wp::fractional_scale::v1::server::wp_fractional_scale_v1 as srv_frac;
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_buffer_params_v1 as srv_params;
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1 as srv_feedback;
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_v1 as srv_dmabuf;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_manager_v1 as srv_sync_mgr;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_surface_v1 as srv_sync_surf;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_timeline_v1 as srv_sync_tl;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_confined_pointer_v1 as srv_confined;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_locked_pointer_v1 as srv_locked;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1 as srv_constraints;
use smithay::reexports::wayland_protocols::wp::pointer_warp::v1::server::wp_pointer_warp_v1 as srv_warp;
use smithay::reexports::wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_manager_v1 as srv_rel_mgr;
use smithay::reexports::wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_v1 as srv_rel_ptr;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_manager_v2 as srv_tablet_mgr;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_dial_v2 as srv_pad_dial;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_group_v2 as srv_pad_group;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2 as srv_pad_ring;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2 as srv_pad_strip;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2 as srv_pad;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_seat_v2 as srv_tablet_seat;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2 as srv_tablet_tool;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2 as srv_tablet;
use smithay::reexports::wayland_protocols::wp::viewporter::server::wp_viewport as srv_viewport;
use smithay::reexports::wayland_protocols::wp::viewporter::server::wp_viewporter as srv_viewporter;
use smithay::reexports::wayland_protocols::xdg::activation::v1::server::xdg_activation_token_v1 as srv_act_tok;
use smithay::reexports::wayland_protocols::xdg::activation::v1::server::xdg_activation_v1 as srv_act;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_surface as srv_xdg_surf;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel as srv_xdg_top;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base as srv_xdg_wm;
use smithay::reexports::wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_manager_v1 as srv_icon_mgr;
use smithay::reexports::wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_v1 as srv_icon;
use smithay::reexports::wayland_server::Client as ServerClient;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch as ServerDispatch;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as ServerClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId as CompositorObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer as srv_buffer;
use smithay::reexports::wayland_server::protocol::wl_callback as srv_callback;
use smithay::reexports::wayland_server::protocol::wl_compositor as srv_compositor;
use smithay::reexports::wayland_server::protocol::wl_data_device as srv_data_dev;
use smithay::reexports::wayland_server::protocol::wl_data_device_manager as srv_ddm;
use smithay::reexports::wayland_server::protocol::wl_data_source as srv_data_src;
use smithay::reexports::wayland_server::protocol::wl_keyboard as srv_keyboard;
use smithay::reexports::wayland_server::protocol::wl_output as srv_output;
use smithay::reexports::wayland_server::protocol::wl_pointer as srv_pointer;
use smithay::reexports::wayland_server::protocol::wl_region as srv_region;
use smithay::reexports::wayland_server::protocol::wl_seat as srv_seat;
use smithay::reexports::wayland_server::protocol::wl_shm as srv_shm;
use smithay::reexports::wayland_server::protocol::wl_shm_pool as srv_shm_pool;
use smithay::reexports::wayland_server::protocol::wl_subcompositor as srv_subcompositor;
use smithay::reexports::wayland_server::protocol::wl_surface as srv_surface;
use smithay::reexports::wayland_server::protocol::wl_touch as srv_touch;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::WaylandError;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor as InnerWlCompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as InnerWlSurface;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::xdg::window::DecorationMode;

use crate::serialization::xdg_shell::DialogHint;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::XWaylandSurface;
use crate::xwayland_xdg_shell::client::Role;
use crate::xwayland_xdg_shell::client::XWaylandXdgToplevel;
use crate::xwayland_xdg_shell::compositor::DecorationBehavior;
use crate::xwayland_xdg_shell::compositor::TestXWaylandClientData;

pub(crate) struct DummyClientData;

impl ClientData for DummyClientData {
    fn initialized(&self, _client_id: ServerClientId) {}
    fn disconnected(&self, _client_id: ServerClientId, _reason: DisconnectReason) {}
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TestHostConfig {
    pub(crate) seat_caps: u32,
    pub(crate) seat_count: usize,
    pub(crate) pointer_constraints: bool,
    pub(crate) relative_pointer: bool,
    pub(crate) pointer_warp: bool,
    pub(crate) tablet_version: Option<u32>,
    pub(crate) xdg_activation: bool,
    pub(crate) toplevel_icon: bool,
    pub(crate) alpha_modifier: bool,
    pub(crate) cursor_shape_version: Option<u32>,
    pub(crate) viewporter: bool,
    pub(crate) fractional_scale: bool,
    pub(crate) output_scales: Vec<i32>,
    pub(crate) dmabuf_version: Option<u32>,
    pub(crate) syncobj: bool,
    pub(crate) dmabuf_fail_create: bool,
    pub(crate) dmabuf_v3_formats: Vec<u32>,
    pub(crate) dmabuf_v3_modifiers: Vec<(u32, u32, u32)>,
}

impl TestHostConfig {
    pub(crate) fn minimal() -> Self {
        Self {
            seat_caps: u32::from(srv_seat::Capability::Pointer)
                | u32::from(srv_seat::Capability::Keyboard),
            seat_count: 1,
            ..Self::default()
        }
    }

    pub(crate) fn all_commit1() -> Self {
        Self {
            seat_caps: u32::from(srv_seat::Capability::Pointer)
                | u32::from(srv_seat::Capability::Keyboard)
                | u32::from(srv_seat::Capability::Touch),
            seat_count: 1,
            pointer_constraints: true,
            relative_pointer: true,
            pointer_warp: true,
            tablet_version: Some(2),
            xdg_activation: true,
            toplevel_icon: true,
            alpha_modifier: true,
            cursor_shape_version: Some(2),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum HostEvent {
    SurfaceCommit(u32),
    SurfaceSetBufferScale {
        surface: u32,
        scale: i32,
    },
    SurfaceAttach {
        surface: u32,
        buffer: Option<u32>,
    },
    SurfaceDamageBuffer {
        surface: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    },
    SurfaceFrame(u32),
    SurfaceDestroy(u32),
    PointerSetCursor {
        serial: u32,
        surface: Option<u32>,
        hx: i32,
        hy: i32,
    },
    PointerRelease(u32),
    TouchRelease(u32),
    SeatRelease(u32),
    LockPointer {
        id: u32,
        surface: u32,
        has_region: bool,
        lifetime: u32,
    },
    ConfinePointer {
        id: u32,
        surface: u32,
        has_region: bool,
        lifetime: u32,
    },
    LockedSetCursorHint {
        id: u32,
        x: f64,
        y: f64,
    },
    LockedSetRegion {
        id: u32,
        has_region: bool,
    },
    LockedDestroy(u32),
    ConfinedSetRegion {
        id: u32,
        has_region: bool,
    },
    ConfinedDestroy(u32),
    RelativePointerGet(u32),
    RelativePointerDestroy(u32),
    WarpPointer {
        surface: u32,
        pointer: u32,
        x: f64,
        y: f64,
        serial: u32,
    },
    TabletSeatGet(u32),
    TabletSeatDestroy(u32),
    TabletDestroy(u32),
    TabletToolSetCursor {
        serial: u32,
        surface: Option<u32>,
        hx: i32,
        hy: i32,
    },
    TabletToolDestroy(u32),
    TabletPadSetFeedback {
        button: u32,
        description: String,
        serial: u32,
    },
    TabletPadDestroy(u32),
    TabletPadGroupDestroy(u32),
    TabletPadRingSetFeedback {
        description: String,
        serial: u32,
    },
    TabletPadRingDestroy(u32),
    TabletPadStripSetFeedback {
        description: String,
        serial: u32,
    },
    TabletPadStripDestroy(u32),
    TabletPadDialSetFeedback {
        description: String,
        serial: u32,
    },
    TabletPadDialDestroy(u32),
    ActivationTokenSetSerial {
        id: u32,
        serial: u32,
    },
    ActivationTokenSetSurface {
        id: u32,
        surface: u32,
    },
    ActivationTokenSetAppId {
        id: u32,
        app_id: String,
    },
    ActivationTokenCommit(u32),
    ActivationTokenDestroy(u32),
    ActivationActivate {
        token: String,
        surface: u32,
    },
    IconCreate(u32),
    IconAddBuffer {
        icon: u32,
        buffer: u32,
        scale: i32,
    },
    IconSet {
        toplevel: u32,
        icon: Option<u32>,
    },
    IconDestroy(u32),
    BufferDestroy(u32),
    ToplevelDestroy(u32),
    AlphaSurfaceGet {
        id: u32,
        surface: u32,
    },
    AlphaSetMultiplier {
        id: u32,
        factor: u32,
    },
    AlphaSurfaceDestroy(u32),
    CursorShapeGetPointer(u32),
    CursorShapeSet {
        serial: u32,
        shape: u32,
    },
    CursorShapeDestroy(u32),
    ViewportGet {
        id: u32,
        surface: u32,
    },
    ViewportSetSource {
        id: u32,
        x: f64,
        y: f64,
        w: f64,
        h: f64,
    },
    ViewportSetDestination {
        id: u32,
        w: i32,
        h: i32,
    },
    ViewportDestroy(u32),
    FractionalScaleGet {
        id: u32,
        surface: u32,
    },
    FractionalScaleDestroy(u32),
    DmabufParamsAdd {
        params: u32,
        plane_idx: u32,
        offset: u32,
        stride: u32,
        modifier_hi: u32,
        modifier_lo: u32,
    },
    DmabufParamsCreate {
        params: u32,
        w: i32,
        h: i32,
        format: u32,
        flags: u32,
        immed: bool,
    },
    DmabufParamsDestroy(u32),
    DmabufFeedbackGet {
        id: u32,
        surface: Option<u32>,
    },
    DmabufFeedbackDestroy(u32),
    SyncobjImportTimeline(u32),
    SyncobjTimelineDestroy(u32),
    SyncobjGetSurface {
        id: u32,
        surface: u32,
    },
    SyncobjSetAcquire {
        id: u32,
        timeline: u32,
        point_hi: u32,
        point_lo: u32,
    },
    SyncobjSetRelease {
        id: u32,
        timeline: u32,
        point_hi: u32,
        point_lo: u32,
    },
    SyncobjSurfaceDestroy(u32),
}

fn wenum_raw<T: Into<u32>>(v: WEnum<T>) -> u32 {
    match v {
        WEnum::Value(x) => x.into(),
        WEnum::Unknown(x) => x,
    }
}

#[derive(Default)]
pub(crate) struct TestHostServer {
    pub(crate) config: TestHostConfig,
    pub(crate) events: Vec<HostEvent>,
    pub(crate) seat_globals: Vec<GlobalId>,
    pub(crate) pointer_constraints_global: Option<GlobalId>,
    pub(crate) relative_pointer_global: Option<GlobalId>,
    pub(crate) pointer_warp_global: Option<GlobalId>,
    pub(crate) tablet_global: Option<GlobalId>,
    pub(crate) alpha_modifier_global: Option<GlobalId>,
    pub(crate) toplevel_icon_global: Option<GlobalId>,
    pub(crate) cursor_shape_global: Option<GlobalId>,
    pub(crate) activation_global: Option<GlobalId>,
    pub(crate) viewporter_global: Option<GlobalId>,
    pub(crate) fractional_scale_global: Option<GlobalId>,
    pub(crate) dmabuf_global: Option<GlobalId>,
    pub(crate) syncobj_global: Option<GlobalId>,
    pub(crate) seats: Vec<srv_seat::WlSeat>,
    pub(crate) pointers: Vec<srv_pointer::WlPointer>,
    pub(crate) touches: Vec<srv_touch::WlTouch>,
    pub(crate) surfaces: Vec<srv_surface::WlSurface>,
    pub(crate) locked_pointers: Vec<srv_locked::ZwpLockedPointerV1>,
    pub(crate) confined_pointers: Vec<srv_confined::ZwpConfinedPointerV1>,
    pub(crate) relative_pointers: Vec<srv_rel_ptr::ZwpRelativePointerV1>,
    pub(crate) tablet_seats: Vec<srv_tablet_seat::ZwpTabletSeatV2>,
    pub(crate) activation_tokens: Vec<srv_act_tok::XdgActivationTokenV1>,
    pub(crate) icon_managers: Vec<srv_icon_mgr::XdgToplevelIconManagerV1>,
    pub(crate) fractional_scales: Vec<(u32, srv_frac::WpFractionalScaleV1)>,
    pub(crate) outputs: Vec<srv_output::WlOutput>,
    pub(crate) dmabuf_buffers: Vec<srv_buffer::WlBuffer>,
    pub(crate) dmabuf_feedbacks: Vec<(Option<u32>, srv_feedback::ZwpLinuxDmabufFeedbackV1)>,
    pub(crate) frame_callbacks: Vec<(u32, srv_callback::WlCallback)>,
}

impl TestHostServer {
    pub(crate) fn find_surface(&self, pid: u32) -> Option<srv_surface::WlSurface> {
        self.surfaces
            .iter()
            .find(|s| s.id().protocol_id() == pid && s.is_alive())
            .cloned()
    }
}

macro_rules! impl_noop_global {
    ($iface:ty) => {
        impl GlobalDispatch<$iface, ()> for TestHostServer {
            fn bind(
                _state: &mut Self,
                _dh: &DisplayHandle,
                _client: &ServerClient,
                resource: New<$iface>,
                _global_data: &(),
                data_init: &mut DataInit<'_, Self>,
            ) {
                data_init.init(resource, ());
            }
        }
    };
}

macro_rules! impl_noop_dispatch {
    ($iface:ty) => {
        impl ServerDispatch<$iface, ()> for TestHostServer {
            fn request(
                _state: &mut Self,
                _client: &ServerClient,
                _resource: &$iface,
                _request: <$iface as Resource>::Request,
                _data: &(),
                _dh: &DisplayHandle,
                _data_init: &mut DataInit<'_, Self>,
            ) {
            }
        }
    };
}

impl GlobalDispatch<srv_shm::WlShm, ()> for TestHostServer {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<srv_shm::WlShm>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let shm = data_init.init(resource, ());
        shm.format(srv_shm::Format::Argb8888);
        shm.format(srv_shm::Format::Xrgb8888);
    }
}

impl ServerDispatch<srv_shm::WlShm, ()> for TestHostServer {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_shm::WlShm,
        request: srv_shm::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_shm::Request::CreatePool { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<srv_shm_pool::WlShmPool, ()> for TestHostServer {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_shm_pool::WlShmPool,
        request: srv_shm_pool::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_shm_pool::Request::CreateBuffer { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<srv_buffer::WlBuffer, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_buffer::WlBuffer,
        request: srv_buffer::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_buffer::Request::Destroy) {
            state
                .events
                .push(HostEvent::BufferDestroy(resource.id().protocol_id()));
        }
    }
}

impl_noop_global!(srv_compositor::WlCompositor);
impl ServerDispatch<srv_compositor::WlCompositor, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_compositor::WlCompositor,
        request: srv_compositor::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_compositor::Request::CreateSurface { id } => {
                let s = data_init.init(id, ());
                state.surfaces.push(s);
            },
            srv_compositor::Request::CreateRegion { id } => {
                data_init.init(id, ());
            },
            _ => {},
        }
    }
}

impl_noop_dispatch!(srv_region::WlRegion);

impl ServerDispatch<srv_surface::WlSurface, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_surface::WlSurface,
        request: srv_surface::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_surface::Request::Attach { buffer, .. } => {
                state.events.push(HostEvent::SurfaceAttach {
                    surface: resource.id().protocol_id(),
                    buffer: buffer.map(|b| b.id().protocol_id()),
                });
            },
            srv_surface::Request::SetBufferScale { scale } => {
                state.events.push(HostEvent::SurfaceSetBufferScale {
                    surface: resource.id().protocol_id(),
                    scale,
                });
            },
            srv_surface::Request::DamageBuffer {
                x,
                y,
                width,
                height,
            } => {
                state.events.push(HostEvent::SurfaceDamageBuffer {
                    surface: resource.id().protocol_id(),
                    x,
                    y,
                    w: width,
                    h: height,
                });
            },
            srv_surface::Request::Frame { callback } => {
                let cb = data_init.init(callback, ());
                let pid = resource.id().protocol_id();
                state.events.push(HostEvent::SurfaceFrame(pid));
                state.frame_callbacks.push((pid, cb));
            },
            srv_surface::Request::Commit => {
                state
                    .events
                    .push(HostEvent::SurfaceCommit(resource.id().protocol_id()));
            },
            srv_surface::Request::Destroy => {
                state
                    .events
                    .push(HostEvent::SurfaceDestroy(resource.id().protocol_id()));
            },
            _ => {},
        }
    }
}

impl_noop_global!(srv_subcompositor::WlSubcompositor);
impl_noop_dispatch!(srv_subcompositor::WlSubcompositor);
impl_noop_dispatch!(srv_callback::WlCallback);

impl_noop_global!(srv_xdg_wm::XdgWmBase);
impl ServerDispatch<srv_xdg_wm::XdgWmBase, ()> for TestHostServer {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_xdg_wm::XdgWmBase,
        request: srv_xdg_wm::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_xdg_wm::Request::GetXdgSurface { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<srv_xdg_surf::XdgSurface, ()> for TestHostServer {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_xdg_surf::XdgSurface,
        request: srv_xdg_surf::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_xdg_surf::Request::GetToplevel { id } = request {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<srv_xdg_top::XdgToplevel, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_xdg_top::XdgToplevel,
        request: srv_xdg_top::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_xdg_top::Request::Destroy) {
            state
                .events
                .push(HostEvent::ToplevelDestroy(resource.id().protocol_id()));
        }
    }
}

impl_noop_global!(srv_ddm::WlDataDeviceManager);
impl ServerDispatch<srv_ddm::WlDataDeviceManager, ()> for TestHostServer {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_ddm::WlDataDeviceManager,
        request: srv_ddm::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_ddm::Request::CreateDataSource { id } => {
                data_init.init(id, ());
            },
            srv_ddm::Request::GetDataDevice { id, .. } => {
                data_init.init(id, ());
            },
            _ => {},
        }
    }
}
impl_noop_dispatch!(srv_data_dev::WlDataDevice);
impl_noop_dispatch!(srv_data_src::WlDataSource);

impl GlobalDispatch<srv_seat::WlSeat, ()> for TestHostServer {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<srv_seat::WlSeat>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let seat = data_init.init(resource, ());
        if let Some(caps) = srv_seat::Capability::from_bits(state.config.seat_caps) {
            seat.capabilities(caps);
        }
        state.seats.push(seat);
    }
}

impl ServerDispatch<srv_seat::WlSeat, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_seat::WlSeat,
        request: srv_seat::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_seat::Request::GetPointer { id } => {
                state.pointers.push(data_init.init(id, ()));
            },
            srv_seat::Request::GetKeyboard { id } => {
                data_init.init(id, ());
            },
            srv_seat::Request::GetTouch { id } => {
                state.touches.push(data_init.init(id, ()));
            },
            srv_seat::Request::Release => {
                state
                    .events
                    .push(HostEvent::SeatRelease(resource.id().protocol_id()));
            },
            _ => {},
        }
    }
}
impl_noop_dispatch!(srv_keyboard::WlKeyboard);

impl ServerDispatch<srv_pointer::WlPointer, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_pointer::WlPointer,
        request: srv_pointer::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_pointer::Request::SetCursor {
                serial,
                surface,
                hotspot_x,
                hotspot_y,
            } => {
                state.events.push(HostEvent::PointerSetCursor {
                    serial,
                    surface: surface.map(|s| s.id().protocol_id()),
                    hx: hotspot_x,
                    hy: hotspot_y,
                });
            },
            srv_pointer::Request::Release => {
                state
                    .events
                    .push(HostEvent::PointerRelease(resource.id().protocol_id()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<srv_touch::WlTouch, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_touch::WlTouch,
        request: srv_touch::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_touch::Request::Release) {
            state
                .events
                .push(HostEvent::TouchRelease(resource.id().protocol_id()));
        }
    }
}

impl_noop_global!(srv_constraints::ZwpPointerConstraintsV1);
impl ServerDispatch<srv_constraints::ZwpPointerConstraintsV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_constraints::ZwpPointerConstraintsV1,
        request: srv_constraints::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_constraints::Request::LockPointer {
                id,
                surface,
                region,
                lifetime,
                ..
            } => {
                let res = data_init.init(id, ());
                state.events.push(HostEvent::LockPointer {
                    id: res.id().protocol_id(),
                    surface: surface.id().protocol_id(),
                    has_region: region.is_some(),
                    lifetime: wenum_raw(lifetime),
                });
                state.locked_pointers.push(res);
            },
            srv_constraints::Request::ConfinePointer {
                id,
                surface,
                region,
                lifetime,
                ..
            } => {
                let res = data_init.init(id, ());
                state.events.push(HostEvent::ConfinePointer {
                    id: res.id().protocol_id(),
                    surface: surface.id().protocol_id(),
                    has_region: region.is_some(),
                    lifetime: wenum_raw(lifetime),
                });
                state.confined_pointers.push(res);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<srv_locked::ZwpLockedPointerV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_locked::ZwpLockedPointerV1,
        request: srv_locked::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let id = resource.id().protocol_id();
        match request {
            srv_locked::Request::SetCursorPositionHint {
                surface_x,
                surface_y,
            } => {
                state.events.push(HostEvent::LockedSetCursorHint {
                    id,
                    x: surface_x,
                    y: surface_y,
                });
            },
            srv_locked::Request::SetRegion { region } => {
                state.events.push(HostEvent::LockedSetRegion {
                    id,
                    has_region: region.is_some(),
                });
            },
            srv_locked::Request::Destroy => state.events.push(HostEvent::LockedDestroy(id)),
            _ => {},
        }
    }
}

impl ServerDispatch<srv_confined::ZwpConfinedPointerV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_confined::ZwpConfinedPointerV1,
        request: srv_confined::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let id = resource.id().protocol_id();
        match request {
            srv_confined::Request::SetRegion { region } => {
                state.events.push(HostEvent::ConfinedSetRegion {
                    id,
                    has_region: region.is_some(),
                });
            },
            srv_confined::Request::Destroy => state.events.push(HostEvent::ConfinedDestroy(id)),
            _ => {},
        }
    }
}

impl_noop_global!(srv_rel_mgr::ZwpRelativePointerManagerV1);
impl ServerDispatch<srv_rel_mgr::ZwpRelativePointerManagerV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_rel_mgr::ZwpRelativePointerManagerV1,
        request: srv_rel_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_rel_mgr::Request::GetRelativePointer { id, .. } = request {
            let res = data_init.init(id, ());
            state
                .events
                .push(HostEvent::RelativePointerGet(res.id().protocol_id()));
            state.relative_pointers.push(res);
        }
    }
}

impl ServerDispatch<srv_rel_ptr::ZwpRelativePointerV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_rel_ptr::ZwpRelativePointerV1,
        request: srv_rel_ptr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_rel_ptr::Request::Destroy) {
            state.events.push(HostEvent::RelativePointerDestroy(
                resource.id().protocol_id(),
            ));
        }
    }
}

impl_noop_global!(srv_warp::WpPointerWarpV1);
impl ServerDispatch<srv_warp::WpPointerWarpV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_warp::WpPointerWarpV1,
        request: srv_warp::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_warp::Request::WarpPointer {
            surface,
            pointer,
            x,
            y,
            serial,
        } = request
        {
            state.events.push(HostEvent::WarpPointer {
                surface: surface.id().protocol_id(),
                pointer: pointer.id().protocol_id(),
                x,
                y,
                serial,
            });
        }
    }
}

impl_noop_global!(srv_tablet_mgr::ZwpTabletManagerV2);
impl ServerDispatch<srv_tablet_mgr::ZwpTabletManagerV2, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_tablet_mgr::ZwpTabletManagerV2,
        request: srv_tablet_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_tablet_mgr::Request::GetTabletSeat { tablet_seat, .. } = request {
            let res = data_init.init(tablet_seat, ());
            state
                .events
                .push(HostEvent::TabletSeatGet(res.id().protocol_id()));
            state.tablet_seats.push(res);
        }
    }
}

impl ServerDispatch<srv_tablet_seat::ZwpTabletSeatV2, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_tablet_seat::ZwpTabletSeatV2,
        request: srv_tablet_seat::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_tablet_seat::Request::Destroy) {
            state
                .events
                .push(HostEvent::TabletSeatDestroy(resource.id().protocol_id()));
        }
    }
}

impl ServerDispatch<srv_tablet::ZwpTabletV2, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_tablet::ZwpTabletV2,
        request: srv_tablet::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_tablet::Request::Destroy) {
            state.events.push(HostEvent::TabletDestroy(
                Resource::id(resource).protocol_id(),
            ));
        }
    }
}

impl ServerDispatch<srv_tablet_tool::ZwpTabletToolV2, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_tablet_tool::ZwpTabletToolV2,
        request: srv_tablet_tool::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_tablet_tool::Request::SetCursor {
                serial,
                surface,
                hotspot_x,
                hotspot_y,
            } => {
                state.events.push(HostEvent::TabletToolSetCursor {
                    serial,
                    surface: surface.map(|s| s.id().protocol_id()),
                    hx: hotspot_x,
                    hy: hotspot_y,
                });
            },
            srv_tablet_tool::Request::Destroy => {
                state
                    .events
                    .push(HostEvent::TabletToolDestroy(resource.id().protocol_id()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<srv_pad::ZwpTabletPadV2, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_pad::ZwpTabletPadV2,
        request: srv_pad::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_pad::Request::SetFeedback {
                button,
                description,
                serial,
            } => {
                state.events.push(HostEvent::TabletPadSetFeedback {
                    button,
                    description,
                    serial,
                });
            },
            srv_pad::Request::Destroy => {
                state
                    .events
                    .push(HostEvent::TabletPadDestroy(resource.id().protocol_id()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<srv_pad_group::ZwpTabletPadGroupV2, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_pad_group::ZwpTabletPadGroupV2,
        request: srv_pad_group::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_pad_group::Request::Destroy) {
            state.events.push(HostEvent::TabletPadGroupDestroy(
                resource.id().protocol_id(),
            ));
        }
    }
}

impl ServerDispatch<srv_pad_ring::ZwpTabletPadRingV2, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_pad_ring::ZwpTabletPadRingV2,
        request: srv_pad_ring::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_pad_ring::Request::SetFeedback {
                description,
                serial,
            } => {
                state.events.push(HostEvent::TabletPadRingSetFeedback {
                    description,
                    serial,
                });
            },
            srv_pad_ring::Request::Destroy => {
                state
                    .events
                    .push(HostEvent::TabletPadRingDestroy(resource.id().protocol_id()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<srv_pad_strip::ZwpTabletPadStripV2, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_pad_strip::ZwpTabletPadStripV2,
        request: srv_pad_strip::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_pad_strip::Request::SetFeedback {
                description,
                serial,
            } => {
                state.events.push(HostEvent::TabletPadStripSetFeedback {
                    description,
                    serial,
                });
            },
            srv_pad_strip::Request::Destroy => {
                state.events.push(HostEvent::TabletPadStripDestroy(
                    resource.id().protocol_id(),
                ));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<srv_pad_dial::ZwpTabletPadDialV2, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_pad_dial::ZwpTabletPadDialV2,
        request: srv_pad_dial::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_pad_dial::Request::SetFeedback {
                description,
                serial,
            } => {
                state.events.push(HostEvent::TabletPadDialSetFeedback {
                    description,
                    serial,
                });
            },
            srv_pad_dial::Request::Destroy => {
                state
                    .events
                    .push(HostEvent::TabletPadDialDestroy(resource.id().protocol_id()));
            },
            _ => {},
        }
    }
}

impl_noop_global!(srv_act::XdgActivationV1);
impl ServerDispatch<srv_act::XdgActivationV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_act::XdgActivationV1,
        request: srv_act::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_act::Request::GetActivationToken { id } => {
                state.activation_tokens.push(data_init.init(id, ()));
            },
            srv_act::Request::Activate { token, surface } => {
                state.events.push(HostEvent::ActivationActivate {
                    token,
                    surface: surface.id().protocol_id(),
                });
            },
            _ => {},
        }
    }
}

impl ServerDispatch<srv_act_tok::XdgActivationTokenV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_act_tok::XdgActivationTokenV1,
        request: srv_act_tok::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let id = resource.id().protocol_id();
        match request {
            srv_act_tok::Request::SetSerial { serial, .. } => {
                state
                    .events
                    .push(HostEvent::ActivationTokenSetSerial { id, serial });
            },
            srv_act_tok::Request::SetSurface { surface } => {
                state.events.push(HostEvent::ActivationTokenSetSurface {
                    id,
                    surface: surface.id().protocol_id(),
                });
            },
            srv_act_tok::Request::SetAppId { app_id } => {
                state
                    .events
                    .push(HostEvent::ActivationTokenSetAppId { id, app_id });
            },
            srv_act_tok::Request::Commit => {
                state.events.push(HostEvent::ActivationTokenCommit(id));
            },
            srv_act_tok::Request::Destroy => {
                state.events.push(HostEvent::ActivationTokenDestroy(id));
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<srv_icon_mgr::XdgToplevelIconManagerV1, ()> for TestHostServer {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<srv_icon_mgr::XdgToplevelIconManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        mgr.icon_size(64);
        mgr.done();
        state.icon_managers.push(mgr);
    }
}

impl ServerDispatch<srv_icon_mgr::XdgToplevelIconManagerV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_icon_mgr::XdgToplevelIconManagerV1,
        request: srv_icon_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_icon_mgr::Request::CreateIcon { id } => {
                let res = data_init.init(id, ());
                state
                    .events
                    .push(HostEvent::IconCreate(res.id().protocol_id()));
            },
            srv_icon_mgr::Request::SetIcon { toplevel, icon } => {
                state.events.push(HostEvent::IconSet {
                    toplevel: toplevel.id().protocol_id(),
                    icon: icon.map(|i| i.id().protocol_id()),
                });
            },
            _ => {},
        }
    }
}

impl ServerDispatch<srv_icon::XdgToplevelIconV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_icon::XdgToplevelIconV1,
        request: srv_icon::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let id = resource.id().protocol_id();
        match request {
            srv_icon::Request::AddBuffer { buffer, scale } => {
                state.events.push(HostEvent::IconAddBuffer {
                    icon: id,
                    buffer: buffer.id().protocol_id(),
                    scale,
                });
            },
            srv_icon::Request::Destroy => state.events.push(HostEvent::IconDestroy(id)),
            _ => {},
        }
    }
}

impl_noop_global!(srv_alpha_mgr::WpAlphaModifierV1);
impl ServerDispatch<srv_alpha_mgr::WpAlphaModifierV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_alpha_mgr::WpAlphaModifierV1,
        request: srv_alpha_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_alpha_mgr::Request::GetSurface { id, surface } = request {
            let res = data_init.init(id, ());
            state.events.push(HostEvent::AlphaSurfaceGet {
                id: res.id().protocol_id(),
                surface: surface.id().protocol_id(),
            });
        }
    }
}

impl ServerDispatch<srv_alpha_surf::WpAlphaModifierSurfaceV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_alpha_surf::WpAlphaModifierSurfaceV1,
        request: srv_alpha_surf::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let id = resource.id().protocol_id();
        match request {
            srv_alpha_surf::Request::SetMultiplier { factor } => {
                state
                    .events
                    .push(HostEvent::AlphaSetMultiplier { id, factor });
            },
            srv_alpha_surf::Request::Destroy => {
                state.events.push(HostEvent::AlphaSurfaceDestroy(id));
            },
            _ => {},
        }
    }
}

impl_noop_global!(srv_cursor_mgr::WpCursorShapeManagerV1);
impl ServerDispatch<srv_cursor_mgr::WpCursorShapeManagerV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_cursor_mgr::WpCursorShapeManagerV1,
        request: srv_cursor_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_cursor_mgr::Request::GetPointer {
            cursor_shape_device,
            ..
        } = request
        {
            let res = data_init.init(cursor_shape_device, ());
            state
                .events
                .push(HostEvent::CursorShapeGetPointer(res.id().protocol_id()));
        }
    }
}

impl ServerDispatch<srv_cursor_dev::WpCursorShapeDeviceV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_cursor_dev::WpCursorShapeDeviceV1,
        request: srv_cursor_dev::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_cursor_dev::Request::SetShape { serial, shape } => {
                state.events.push(HostEvent::CursorShapeSet {
                    serial,
                    shape: wenum_raw(shape),
                });
            },
            srv_cursor_dev::Request::Destroy => {
                state
                    .events
                    .push(HostEvent::CursorShapeDestroy(resource.id().protocol_id()));
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<srv_output::WlOutput, i32> for TestHostServer {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<srv_output::WlOutput>,
        scale: &i32,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let out = data_init.init(resource, ());
        let idx = state.outputs.len();
        out.name(format!("OUT-{idx}"));
        out.geometry(
            (idx as i32) * 1920,
            0,
            300,
            200,
            srv_output::Subpixel::None,
            "Test".to_string(),
            "Monitor".to_string(),
            srv_output::Transform::Normal,
        );
        out.mode(
            srv_output::Mode::Current | srv_output::Mode::Preferred,
            1920,
            1080,
            60_000,
        );
        out.scale(*scale);
        out.done();
        state.outputs.push(out);
    }
}
impl_noop_dispatch!(srv_output::WlOutput);

impl_noop_global!(srv_viewporter::WpViewporter);
impl ServerDispatch<srv_viewporter::WpViewporter, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_viewporter::WpViewporter,
        request: srv_viewporter::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_viewporter::Request::GetViewport { id, surface } = request {
            let res = data_init.init(id, ());
            state.events.push(HostEvent::ViewportGet {
                id: res.id().protocol_id(),
                surface: surface.id().protocol_id(),
            });
        }
    }
}

impl ServerDispatch<srv_viewport::WpViewport, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_viewport::WpViewport,
        request: srv_viewport::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let id = resource.id().protocol_id();
        match request {
            srv_viewport::Request::SetSource {
                x,
                y,
                width,
                height,
            } => state.events.push(HostEvent::ViewportSetSource {
                id,
                x,
                y,
                w: width,
                h: height,
            }),
            srv_viewport::Request::SetDestination { width, height } => {
                state.events.push(HostEvent::ViewportSetDestination {
                    id,
                    w: width,
                    h: height,
                })
            },
            srv_viewport::Request::Destroy => state.events.push(HostEvent::ViewportDestroy(id)),
            _ => {},
        }
    }
}

impl_noop_global!(srv_frac_mgr::WpFractionalScaleManagerV1);
impl ServerDispatch<srv_frac_mgr::WpFractionalScaleManagerV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_frac_mgr::WpFractionalScaleManagerV1,
        request: srv_frac_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_frac_mgr::Request::GetFractionalScale { id, surface } = request {
            let res = data_init.init(id, ());
            let surf_pid = surface.id().protocol_id();
            state.events.push(HostEvent::FractionalScaleGet {
                id: res.id().protocol_id(),
                surface: surf_pid,
            });
            state.fractional_scales.push((surf_pid, res));
        }
    }
}

impl ServerDispatch<srv_frac::WpFractionalScaleV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_frac::WpFractionalScaleV1,
        request: srv_frac::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_frac::Request::Destroy) {
            state.events.push(HostEvent::FractionalScaleDestroy(
                resource.id().protocol_id(),
            ));
        }
    }
}

impl GlobalDispatch<srv_dmabuf::ZwpLinuxDmabufV1, ()> for TestHostServer {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<srv_dmabuf::ZwpLinuxDmabufV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let bound = data_init.init(resource, ());
        for &fmt in &state.config.dmabuf_v3_formats {
            bound.format(fmt);
        }
        for &(fmt, hi, lo) in &state.config.dmabuf_v3_modifiers {
            bound.modifier(fmt, hi, lo);
        }
    }
}

impl ServerDispatch<srv_dmabuf::ZwpLinuxDmabufV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_dmabuf::ZwpLinuxDmabufV1,
        request: srv_dmabuf::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_dmabuf::Request::CreateParams { params_id } => {
                let _ = data_init.init(params_id, ());
            },
            srv_dmabuf::Request::GetDefaultFeedback { id } => {
                let fb = data_init.init(id, ());
                state.events.push(HostEvent::DmabufFeedbackGet {
                    id: fb.id().protocol_id(),
                    surface: None,
                });
                state.dmabuf_feedbacks.push((None, fb));
            },
            srv_dmabuf::Request::GetSurfaceFeedback { id, surface } => {
                let fb = data_init.init(id, ());
                let surf_pid = surface.id().protocol_id();
                state.events.push(HostEvent::DmabufFeedbackGet {
                    id: fb.id().protocol_id(),
                    surface: Some(surf_pid),
                });
                state.dmabuf_feedbacks.push((Some(surf_pid), fb));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<srv_params::ZwpLinuxBufferParamsV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        client: &ServerClient,
        resource: &srv_params::ZwpLinuxBufferParamsV1,
        request: srv_params::Request,
        _data: &(),
        dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let params_pid = resource.id().protocol_id();
        match request {
            srv_params::Request::Add {
                plane_idx,
                offset,
                stride,
                modifier_hi,
                modifier_lo,
                ..
            } => state.events.push(HostEvent::DmabufParamsAdd {
                params: params_pid,
                plane_idx,
                offset,
                stride,
                modifier_hi,
                modifier_lo,
            }),
            srv_params::Request::Create {
                width,
                height,
                format,
                flags,
            } => {
                state.events.push(HostEvent::DmabufParamsCreate {
                    params: params_pid,
                    w: width,
                    h: height,
                    format,
                    flags: wenum_raw(flags),
                    immed: false,
                });
                if state.config.dmabuf_fail_create {
                    resource.failed();
                } else {
                    let buf = client
                        .create_resource::<srv_buffer::WlBuffer, (), Self>(dh, 1, ())
                        .unwrap();
                    resource.created(&buf);
                    state.dmabuf_buffers.push(buf);
                }
            },
            srv_params::Request::CreateImmed {
                buffer_id,
                width,
                height,
                format,
                flags,
            } => {
                let buf = data_init.init(buffer_id, ());
                state.events.push(HostEvent::DmabufParamsCreate {
                    params: params_pid,
                    w: width,
                    h: height,
                    format,
                    flags: wenum_raw(flags),
                    immed: true,
                });
                state.dmabuf_buffers.push(buf);
            },
            srv_params::Request::Destroy => {
                state
                    .events
                    .push(HostEvent::DmabufParamsDestroy(params_pid));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<srv_feedback::ZwpLinuxDmabufFeedbackV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_feedback::ZwpLinuxDmabufFeedbackV1,
        request: srv_feedback::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_feedback::Request::Destroy) {
            state.events.push(HostEvent::DmabufFeedbackDestroy(
                resource.id().protocol_id(),
            ));
        }
    }
}

impl_noop_global!(srv_sync_mgr::WpLinuxDrmSyncobjManagerV1);
impl ServerDispatch<srv_sync_mgr::WpLinuxDrmSyncobjManagerV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &srv_sync_mgr::WpLinuxDrmSyncobjManagerV1,
        request: srv_sync_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_sync_mgr::Request::GetSurface { id, surface } => {
                let res = data_init.init(id, ());
                state.events.push(HostEvent::SyncobjGetSurface {
                    id: res.id().protocol_id(),
                    surface: surface.id().protocol_id(),
                });
            },
            srv_sync_mgr::Request::ImportTimeline { id, .. } => {
                let res = data_init.init(id, ());
                state
                    .events
                    .push(HostEvent::SyncobjImportTimeline(res.id().protocol_id()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<srv_sync_tl::WpLinuxDrmSyncobjTimelineV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_sync_tl::WpLinuxDrmSyncobjTimelineV1,
        request: srv_sync_tl::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_sync_tl::Request::Destroy) {
            state.events.push(HostEvent::SyncobjTimelineDestroy(
                resource.id().protocol_id(),
            ));
        }
    }
}

impl ServerDispatch<srv_sync_surf::WpLinuxDrmSyncobjSurfaceV1, ()> for TestHostServer {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &srv_sync_surf::WpLinuxDrmSyncobjSurfaceV1,
        request: srv_sync_surf::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let id = resource.id().protocol_id();
        match request {
            srv_sync_surf::Request::SetAcquirePoint {
                timeline,
                point_hi,
                point_lo,
            } => state.events.push(HostEvent::SyncobjSetAcquire {
                id,
                timeline: timeline.id().protocol_id(),
                point_hi,
                point_lo,
            }),
            srv_sync_surf::Request::SetReleasePoint {
                timeline,
                point_hi,
                point_lo,
            } => state.events.push(HostEvent::SyncobjSetRelease {
                id,
                timeline: timeline.id().protocol_id(),
                point_hi,
                point_lo,
            }),
            srv_sync_surf::Request::Destroy => {
                state.events.push(HostEvent::SyncobjSurfaceDestroy(id));
            },
            _ => {},
        }
    }
}

fn build_outer_host(
    config: TestHostConfig,
) -> (
    Display<TestHostServer>,
    TestHostServer,
    Connection,
    GlobalList,
    EventQueue<WprsState>,
) {
    let mut display: Display<TestHostServer> = Display::new().unwrap();
    let mut dh = display.handle();
    dh.create_global::<TestHostServer, srv_shm::WlShm, _>(1, ());
    dh.create_global::<TestHostServer, srv_compositor::WlCompositor, _>(6, ());
    dh.create_global::<TestHostServer, srv_subcompositor::WlSubcompositor, _>(1, ());
    dh.create_global::<TestHostServer, srv_xdg_wm::XdgWmBase, _>(5, ());
    dh.create_global::<TestHostServer, srv_ddm::WlDataDeviceManager, _>(3, ());
    let mut seat_globals = Vec::new();
    for _ in 0..config.seat_count {
        seat_globals.push(dh.create_global::<TestHostServer, srv_seat::WlSeat, _>(7, ()));
    }
    let pointer_constraints_global = config.pointer_constraints.then(|| {
        dh.create_global::<TestHostServer, srv_constraints::ZwpPointerConstraintsV1, _>(1, ())
    });
    let relative_pointer_global = config.relative_pointer.then(|| {
        dh.create_global::<TestHostServer, srv_rel_mgr::ZwpRelativePointerManagerV1, _>(1, ())
    });
    let pointer_warp_global = config
        .pointer_warp
        .then(|| dh.create_global::<TestHostServer, srv_warp::WpPointerWarpV1, _>(1, ()));
    let tablet_global = config
        .tablet_version
        .map(|v| dh.create_global::<TestHostServer, srv_tablet_mgr::ZwpTabletManagerV2, _>(v, ()));
    let activation_global = config
        .xdg_activation
        .then(|| dh.create_global::<TestHostServer, srv_act::XdgActivationV1, _>(1, ()));
    let toplevel_icon_global = config.toplevel_icon.then(|| {
        dh.create_global::<TestHostServer, srv_icon_mgr::XdgToplevelIconManagerV1, _>(1, ())
    });
    let alpha_modifier_global = config
        .alpha_modifier
        .then(|| dh.create_global::<TestHostServer, srv_alpha_mgr::WpAlphaModifierV1, _>(1, ()));
    let cursor_shape_global = config.cursor_shape_version.map(|v| {
        dh.create_global::<TestHostServer, srv_cursor_mgr::WpCursorShapeManagerV1, _>(v, ())
    });
    let viewporter_global = config
        .viewporter
        .then(|| dh.create_global::<TestHostServer, srv_viewporter::WpViewporter, _>(1, ()));
    let fractional_scale_global = config.fractional_scale.then(|| {
        dh.create_global::<TestHostServer, srv_frac_mgr::WpFractionalScaleManagerV1, _>(1, ())
    });
    let dmabuf_global = config
        .dmabuf_version
        .map(|v| dh.create_global::<TestHostServer, srv_dmabuf::ZwpLinuxDmabufV1, _>(v, ()));
    let syncobj_global = config.syncobj.then(|| {
        dh.create_global::<TestHostServer, srv_sync_mgr::WpLinuxDrmSyncobjManagerV1, _>(1, ())
    });
    for &scale in &config.output_scales {
        dh.create_global::<TestHostServer, srv_output::WlOutput, _>(4, scale);
    }

    let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
    dh.insert_client(srv_sock, Arc::new(DummyClientData))
        .unwrap();
    let mut host = TestHostServer {
        config,
        seat_globals,
        pointer_constraints_global,
        relative_pointer_global,
        pointer_warp_global,
        tablet_global,
        alpha_modifier_global,
        toplevel_icon_global,
        cursor_shape_global,
        activation_global,
        viewporter_global,
        fractional_scale_global,
        dmabuf_global,
        syncobj_global,
        ..TestHostServer::default()
    };

    let conn = Connection::from_socket(cli_sock).unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    let bg = thread::spawn(move || {
        while !done_bg.load(Ordering::Acquire) {
            display.dispatch_clients(&mut host).unwrap();
            display.flush_clients().unwrap();
            thread::sleep(Duration::from_millis(1));
        }
        display.dispatch_clients(&mut host).unwrap();
        display.flush_clients().unwrap();
        (display, host)
    });
    let (globals, queue) = registry_queue_init::<WprsState>(&conn).unwrap();
    done.store(true, Ordering::Release);
    let (display, host) = bg.join().unwrap();
    (display, host, conn, globals, queue)
}

fn drain_client_queue<D>(conn: &Connection, queue: &mut EventQueue<D>, data: &mut D) {
    let _ = conn.flush();
    let _ = queue.dispatch_pending(data);
    for _ in 0..8 {
        if let Some(guard) = queue.prepare_read() {
            match guard.read() {
                Ok(_) => {},
                Err(WaylandError::Io(e)) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
        let Ok(n) = queue.dispatch_pending(data) else {
            break;
        };
        if n == 0 {
            break;
        }
    }
}

pub(crate) struct BridgeHarness {
    pub(crate) outer_display: Display<TestHostServer>,
    pub(crate) outer_host: TestHostServer,
    pub(crate) outer_conn: Connection,
    pub(crate) outer_queue: EventQueue<WprsState>,
    pub(crate) inner_display: Display<WprsState>,
    pub(crate) _event_loop: EventLoop<'static, WprsState>,
    pub(crate) state: WprsState,
    next_session_id: u64,
}

impl BridgeHarness {
    pub(crate) fn new(config: TestHostConfig) -> Self {
        let (outer_display, outer_host, outer_conn, globals, outer_queue) =
            build_outer_host(config);
        let inner_display: Display<WprsState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsState> = EventLoop::try_new().unwrap();
        let state = WprsState::new_for_test(
            inner_display.handle(),
            globals,
            outer_queue.handle(),
            outer_conn.clone(),
            event_loop.handle(),
            DecorationBehavior::Auto,
        )
        .unwrap();
        let mut harness = Self {
            outer_display,
            outer_host,
            outer_conn,
            outer_queue,
            inner_display,
            _event_loop: event_loop,
            state,
            next_session_id: 2,
        };
        harness.sync_outer();
        harness
    }

    pub(crate) fn connect_inner_socket(&mut self, is_xwayland: bool) -> UnixStream {
        let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
        cli_sock.set_nonblocking(true).unwrap();
        if is_xwayland {
            self.inner_display
                .handle()
                .insert_client(srv_sock, Arc::new(TestXWaylandClientData::default()))
                .unwrap();
        } else {
            self.inner_display
                .handle()
                .insert_client(srv_sock, Arc::new(DummyClientData))
                .unwrap();
        }
        cli_sock
    }

    pub(crate) fn sync_outer(&mut self) {
        let _ = self.outer_conn.flush();
        for _ in 0..6 {
            let _ = self.outer_display.dispatch_clients(&mut self.outer_host);
            let _ = self.outer_display.flush_clients();
            drain_client_queue(&self.outer_conn, &mut self.outer_queue, &mut self.state);
            let _ = self.outer_conn.flush();
        }
    }

    pub(crate) fn pump<D>(
        &mut self,
        inner_conn: &Connection,
        inner_queue: &mut EventQueue<D>,
        inner_data: &mut D,
    ) {
        for _ in 0..6 {
            let _ = inner_conn.flush();
            let _ = self.inner_display.dispatch_clients(&mut self.state);
            let _ = self.outer_conn.flush();
            let _ = self.outer_display.dispatch_clients(&mut self.outer_host);
            let _ = self.outer_display.flush_clients();
            drain_client_queue(&self.outer_conn, &mut self.outer_queue, &mut self.state);
            let _ = self.inner_display.flush_clients();
            drain_client_queue(inner_conn, inner_queue, inner_data);
        }
    }

    pub(crate) fn disconnect_outer(&mut self) {
        self.state.detach_outer_session();
        let _ = self.outer_conn.flush();
        let _ = self.outer_display.dispatch_clients(&mut self.outer_host);
        let _ = self.outer_display.flush_clients();
        let _ = self.inner_display.flush_clients();
    }

    pub(crate) fn reconnect_outer(&mut self, config: TestHostConfig) {
        let (outer_display, outer_host, outer_conn, globals, outer_queue) =
            build_outer_host(config);
        self.outer_display = outer_display;
        self.outer_host = outer_host;
        self.outer_conn = outer_conn.clone();
        self.outer_queue = outer_queue;
        let sid = self.next_session_id;
        self.next_session_id += 1;
        self.state
            .attach_outer_session_without_source(
                globals,
                self.outer_queue.handle(),
                outer_conn,
                sid,
            )
            .unwrap();
        self.sync_outer();
    }

    /// Creates an inner `wl_surface` and pairs it with a newly allocated outer
    /// `wl_surface` in `state.surfaces` and `state.surface_bimap`.
    pub(crate) fn create_paired_surface<D>(
        &mut self,
        inner_comp: &InnerWlCompositor,
        inner_qh: &QueueHandle<D>,
        inner_conn: &Connection,
        inner_queue: &mut EventQueue<D>,
        inner_data: &mut D,
    ) -> (InnerWlSurface, CompositorObjectId, u32)
    where
        D: smithay_client_toolkit::reexports::client::Dispatch<InnerWlSurface, ()> + 'static,
    {
        let inner_surf = inner_comp.create_surface(inner_qh, ());
        inner_surf.commit();
        self.pump(inner_conn, inner_queue, inner_data);
        let comp_id = self
            .state
            .surfaces
            .keys()
            .find(|id| id.protocol_id() == inner_surf.id().protocol_id())
            .cloned()
            .expect("Committed inner wl_surface must exist in WprsState::surfaces.");
        let outer_pid = self.attach_outer_surface_to(&comp_id, false);
        self.pump(inner_conn, inner_queue, inner_data);
        (inner_surf, comp_id, outer_pid)
    }

    pub(crate) fn attach_outer_surface_to(
        &mut self,
        comp_id: &CompositorObjectId,
        as_toplevel: bool,
    ) -> u32 {
        let comp_surf = self.state.compositor_surface_from_id(comp_id).unwrap();
        let cs = &self.state.outer.as_ref().unwrap().client_state;
        let mut xws = XWaylandSurface::new(
            &comp_surf,
            &cs.compositor_state,
            &cs.qh,
            &mut self.state.surface_bimap,
        )
        .unwrap();
        if as_toplevel {
            let local_surf = xws.local_surface.take().unwrap();
            let window = cs.xdg_shell_state.create_window(
                local_surf,
                smithay_client_toolkit::shell::xdg::window::WindowDecorations::None,
                &cs.qh,
            );
            let pid = window.wl_surface().id().protocol_id();
            xws.role = Some(Role::XdgToplevel(XWaylandXdgToplevel {
                dialog: None,
                applied_dialog_hint: DialogHint::None,
                icon: None,
                local_window: window,
                window_frame: None,
                frame_size: None,
                frame_wm_capabilities: None,
                frame_margin_flat: None,
                frame_offset: (0, 0).into(),
                fixed_splash_size: None,
                configured: true,
                decoration_behavior: DecorationBehavior::Auto,
                requested_decoration_mode: DecorationMode::Server,
                last_configure: None,
            }));
            self.state.surfaces.insert(comp_id.clone(), xws);
            pid
        } else {
            let pid = xws.wl_surface().id().protocol_id();
            self.state.surfaces.insert(comp_id.clone(), xws);
            pid
        }
    }
}
