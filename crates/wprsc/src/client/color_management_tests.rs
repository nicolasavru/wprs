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

//! Unit and mock-host wire tests for `wprsc`'s `wp_color_management_v1`
//! client integration (`CM4`).

use std::os::unix::net::UnixStream;
use std::sync::Arc;

use smithay_client_toolkit::reexports::calloop::EventLoop;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::shell::WaylandSurface;
use wayland_protocols::wp::color_management::v1::server::wp_color_management_output_v1;
use wayland_protocols::wp::color_management::v1::server::wp_color_management_output_v1::WpColorManagementOutputV1;
use wayland_protocols::wp::color_management::v1::server::wp_color_management_surface_v1;
use wayland_protocols::wp::color_management::v1::server::wp_color_management_surface_v1::WpColorManagementSurfaceV1;
use wayland_protocols::wp::color_management::v1::server::wp_color_manager_v1;
use wayland_protocols::wp::color_management::v1::server::wp_color_manager_v1::WpColorManagerV1;
use wayland_protocols::wp::color_management::v1::server::wp_image_description_creator_params_v1;
use wayland_protocols::wp::color_management::v1::server::wp_image_description_creator_params_v1::WpImageDescriptionCreatorParamsV1;
use wayland_protocols::wp::color_management::v1::server::wp_image_description_info_v1::WpImageDescriptionInfoV1;
use wayland_protocols::wp::color_management::v1::server::wp_image_description_v1;
use wayland_protocols::wp::color_management::v1::server::wp_image_description_v1::WpImageDescriptionV1;
use wayland_protocols::xdg::shell::server::xdg_surface;
use wayland_protocols::xdg::shell::server::xdg_surface::XdgSurface;
use wayland_protocols::xdg::shell::server::xdg_toplevel;
use wayland_protocols::xdg::shell::server::xdg_toplevel::XdgToplevel;
use wayland_protocols::xdg::shell::server::xdg_wm_base;
use wayland_protocols::xdg::shell::server::xdg_wm_base::XdgWmBase;
use wayland_server::Client;
use wayland_server::DataInit;
use wayland_server::Dispatch;
use wayland_server::Display;
use wayland_server::DisplayHandle;
use wayland_server::GlobalDispatch;
use wayland_server::New;
use wayland_server::Resource;
use wayland_server::backend::ClientData;
use wayland_server::backend::ClientId as BackendClientId;
use wayland_server::backend::DisconnectReason;
use wayland_server::protocol::wl_compositor;
use wayland_server::protocol::wl_compositor::WlCompositor;
use wayland_server::protocol::wl_data_device_manager;
use wayland_server::protocol::wl_data_device_manager::WlDataDeviceManager;
use wayland_server::protocol::wl_output;
use wayland_server::protocol::wl_output::WlOutput;
use wayland_server::protocol::wl_shm;
use wayland_server::protocol::wl_shm::WlShm;
use wayland_server::protocol::wl_shm_pool;
use wayland_server::protocol::wl_shm_pool::WlShmPool;
use wayland_server::protocol::wl_subcompositor;
use wayland_server::protocol::wl_subcompositor::WlSubcompositor;
use wayland_server::protocol::wl_surface;
use wayland_server::protocol::wl_surface::WlSurface;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Event as WireEvent;
use wprs_protocol::serialization::HostProtocolCaps;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request as WireRequest;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_PARAMETRIC;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_WINDOWS_SCRGB;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::ColorManagerHostCaps;
use wprs_protocol::serialization::wayland::ColorRenderIntent;
use wprs_protocol::serialization::wayland::ParametricImageDescription;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::SurfaceColorDescription;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::XdgToplevelState;

use super::HostColorManagementAction;
use super::plan_host_color_management_update;
use crate::client::ClientOptions;
use crate::client::WprsClientState;

#[test]
fn test_plan_host_color_management_update_transitions_and_caps_fallback() {
    let full = ColorManagerHostCaps::server_supported();
    let scrgb = SurfaceColorDescription {
        image_description: ParametricImageDescription::WindowsScRgb,
        render_intent: ColorRenderIntent::Perceptual,
    };
    let p3 = SurfaceColorDescription {
        image_description: ParametricImageDescription::display_p3_sdr(),
        render_intent: ColorRenderIntent::Relative,
    };

    // Unset -> unset is a no-op.
    assert_eq!(
        plan_host_color_management_update(&full, None, None, None),
        HostColorManagementAction::Noop
    );
    // Unset -> scRGB stages creation.
    assert_eq!(
        plan_host_color_management_update(&full, None, None, Some(scrgb)),
        HostColorManagementAction::CreateAndStage(scrgb)
    );
    // Already pending same target -> deduplicated no-op.
    assert_eq!(
        plan_host_color_management_update(&full, None, Some(scrgb), Some(scrgb)),
        HostColorManagementAction::Noop
    );
    // Already applied same target with nothing pending -> no-op.
    assert_eq!(
        plan_host_color_management_update(&full, Some(scrgb), None, Some(scrgb)),
        HostColorManagementAction::Noop
    );
    // Switching applied target to Display-P3 -> stages new description.
    assert_eq!(
        plan_host_color_management_update(&full, Some(scrgb), None, Some(p3)),
        HostColorManagementAction::CreateAndStage(p3)
    );
    // Clearing applied target -> Unset.
    assert_eq!(
        plan_host_color_management_update(&full, Some(scrgb), None, None),
        HostColorManagementAction::Unset
    );
    // Clearing while only pending (never applied yet) -> Unset to cancel pending.
    assert_eq!(
        plan_host_color_management_update(&full, None, Some(scrgb), None),
        HostColorManagementAction::Unset
    );

    // Unsupported host capability falls back cleanly to Noop (when unset) or
    // Unset (when a previously applied description is replaced by an unsupported one).
    let mut no_scrgb = full;
    no_scrgb.supported_features &= !COLOR_FEATURE_WINDOWS_SCRGB;
    assert_eq!(
        plan_host_color_management_update(&no_scrgb, None, None, Some(scrgb)),
        HostColorManagementAction::Noop
    );
    assert_eq!(
        plan_host_color_management_update(&no_scrgb, Some(p3), None, Some(scrgb)),
        HostColorManagementAction::Unset
    );
    assert_ne!(no_scrgb.supported_features & COLOR_FEATURE_PARAMETRIC, 0);
}

#[derive(Debug, Eq, PartialEq)]
enum MockHostEvent {
    GetSurface { surface_id: u32 },
    SetImageDescription { surface_id: u32, desc_tag: u64 },
    UnsetImageDescription { surface_id: u32 },
    CmSurfaceDestroy { surface_id: u32 },
    SurfaceCommit { surface_id: u32 },
    SurfaceDestroy { surface_id: u32 },
    OutputGetImageDescription,
}

#[derive(Default)]
struct MockHostClientData;

impl ClientData for MockHostClientData {
    fn initialized(&self, _client_id: BackendClientId) {}
    fn disconnected(&self, _client_id: BackendClientId, _reason: DisconnectReason) {}
}

struct MockCmHost {
    events: Vec<MockHostEvent>,
    active_cm_surfaces: std::collections::HashSet<u32>,
    pending_infos: Vec<(WpImageDescriptionInfoV1, MockDescKind)>,
    next_desc_id: u64,
    fail_windows_bt2100: bool,
}

impl MockCmHost {
    fn new() -> Self {
        Self {
            events: Vec::new(),
            active_cm_surfaces: std::collections::HashSet::new(),
            pending_infos: Vec::new(),
            next_desc_id: 100,
            fail_windows_bt2100: true,
        }
    }

    fn flush_pending_infos(&mut self) {
        for (info, kind) in self.pending_infos.drain(..) {
            if matches!(kind, MockDescKind::OutputPreferredP3) {
                info.primaries_named(wp_color_manager_v1::Primaries::DisplayP3);
                info.tf_named(wp_color_manager_v1::TransferFunction::Gamma22);
                info.done();
            }
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_desc_id;
        self.next_desc_id += 1;
        id
    }
}

#[derive(Copy, Clone)]
enum MockDescKind {
    OutputPreferredP3,
    SurfaceReady(u64),
    Failed,
}

impl GlobalDispatch<WlCompositor, ()> for MockCmHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WlCompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<WlCompositor, ()> for MockCmHost {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WlCompositor,
        request: wl_compositor::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_compositor::Request::CreateSurface { id } = request {
            data_init.init(id, ());
        }
    }
}

impl Dispatch<WlSurface, ()> for MockCmHost {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &WlSurface,
        request: wl_surface::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wl_surface::Request::Commit => {
                state.events.push(MockHostEvent::SurfaceCommit {
                    surface_id: resource.id().protocol_id(),
                });
            },
            wl_surface::Request::Destroy => {
                state.events.push(MockHostEvent::SurfaceDestroy {
                    surface_id: resource.id().protocol_id(),
                });
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<WlOutput, ()> for MockCmHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WlOutput>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let out = data_init.init(resource, ());
        out.geometry(
            0,
            0,
            344,
            194,
            wl_output::Subpixel::HorizontalRgb,
            "MockMake".to_string(),
            "MockModel".to_string(),
            wl_output::Transform::Normal,
        );
        out.mode(
            wl_output::Mode::Current | wl_output::Mode::Preferred,
            1920,
            1080,
            60_000,
        );
        out.scale(1);
        out.name("DP-1".to_string());
        out.done();
    }
}

impl Dispatch<WlOutput, ()> for MockCmHost {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WlOutput,
        _request: wl_output::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<WlShm, ()> for MockCmHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WlShm>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<WlShm, ()> for MockCmHost {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WlShm,
        request: wl_shm::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_shm::Request::CreatePool { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl Dispatch<WlShmPool, ()> for MockCmHost {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WlShmPool,
        _request: wl_shm_pool::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<XdgWmBase, ()> for MockCmHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgWmBase>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<XdgWmBase, ()> for MockCmHost {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &XdgWmBase,
        request: xdg_wm_base::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let xdg_wm_base::Request::GetXdgSurface { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl Dispatch<XdgSurface, ()> for MockCmHost {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &XdgSurface,
        request: xdg_surface::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let xdg_surface::Request::GetToplevel { id } = request {
            data_init.init(id, ());
        }
    }
}

impl Dispatch<XdgToplevel, ()> for MockCmHost {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &XdgToplevel,
        _request: xdg_toplevel::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<WlDataDeviceManager, ()> for MockCmHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WlDataDeviceManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<WlDataDeviceManager, ()> for MockCmHost {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WlDataDeviceManager,
        _request: wl_data_device_manager::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<WlSubcompositor, ()> for MockCmHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WlSubcompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<WlSubcompositor, ()> for MockCmHost {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WlSubcompositor,
        _request: wl_subcompositor::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<WpColorManagerV1, ()> for MockCmHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpColorManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        mgr.supported_intent(wp_color_manager_v1::RenderIntent::Perceptual);
        mgr.supported_intent(wp_color_manager_v1::RenderIntent::Relative);
        mgr.supported_feature(wp_color_manager_v1::Feature::Parametric);
        mgr.supported_feature(wp_color_manager_v1::Feature::WindowsScrgb);
        mgr.supported_feature(wp_color_manager_v1::Feature::WindowsBt2100);
        mgr.supported_feature(wp_color_manager_v1::Feature::SetLuminances);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::Gamma22);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::Srgb);
        mgr.supported_tf_named(wp_color_manager_v1::TransferFunction::St2084Pq);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::Srgb);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::DisplayP3);
        mgr.supported_primaries_named(wp_color_manager_v1::Primaries::Bt2020);
        mgr.done();
    }
}

impl Dispatch<WpColorManagerV1, ()> for MockCmHost {
    fn request(
        state: &mut Self,
        _client: &Client,
        manager: &WpColorManagerV1,
        request: wp_color_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_color_manager_v1::Request::GetOutput { id, .. } => {
                data_init.init(id, ());
            },
            wp_color_manager_v1::Request::GetSurface { id, surface } => {
                let surface_id = surface.id().protocol_id();
                if !state.active_cm_surfaces.insert(surface_id) {
                    manager.post_error(
                        wp_color_manager_v1::Error::SurfaceExists,
                        "duplicate wp_color_management_surface_v1",
                    );
                    return;
                }
                state.events.push(MockHostEvent::GetSurface { surface_id });
                data_init.init(id, surface_id);
            },
            wp_color_manager_v1::Request::CreateParametricCreator { obj } => {
                data_init.init(obj, ());
            },
            wp_color_manager_v1::Request::CreateWindowsScrgb { image_description } => {
                let id = state.alloc_id();
                let desc = data_init.init(image_description, MockDescKind::SurfaceReady(id));
                desc.ready2((id >> 32) as u32, id as u32);
            },
            wp_color_manager_v1::Request::CreateWindowsBt2100 { image_description } => {
                if state.fail_windows_bt2100 {
                    let desc = data_init.init(image_description, MockDescKind::Failed);
                    desc.failed(
                        wp_image_description_v1::Cause::Unsupported,
                        "simulated host failure".to_string(),
                    );
                } else {
                    let id = state.alloc_id();
                    let desc = data_init.init(image_description, MockDescKind::SurfaceReady(id));
                    desc.ready2((id >> 32) as u32, id as u32);
                }
            },
            _ => {},
        }
    }
}

impl Dispatch<WpColorManagementOutputV1, ()> for MockCmHost {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &WpColorManagementOutputV1,
        request: wp_color_management_output_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wp_color_management_output_v1::Request::GetImageDescription { image_description } =
            request
        {
            state.events.push(MockHostEvent::OutputGetImageDescription);
            let id = state.alloc_id();
            let desc = data_init.init(image_description, MockDescKind::OutputPreferredP3);
            desc.ready2((id >> 32) as u32, id as u32);
        }
    }
}

impl Dispatch<WpColorManagementSurfaceV1, u32> for MockCmHost {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &WpColorManagementSurfaceV1,
        request: wp_color_management_surface_v1::Request,
        surface_id: &u32,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_color_management_surface_v1::Request::SetImageDescription {
                image_description,
                ..
            } => {
                let tag = match image_description.data::<MockDescKind>() {
                    Some(MockDescKind::SurfaceReady(id)) => *id,
                    _ => panic!("client must never pass failed/non-ready description"),
                };
                state.events.push(MockHostEvent::SetImageDescription {
                    surface_id: *surface_id,
                    desc_tag: tag,
                });
            },
            wp_color_management_surface_v1::Request::UnsetImageDescription => {
                state.events.push(MockHostEvent::UnsetImageDescription {
                    surface_id: *surface_id,
                });
            },
            wp_color_management_surface_v1::Request::Destroy => {
                state.active_cm_surfaces.remove(surface_id);
                state.events.push(MockHostEvent::CmSurfaceDestroy {
                    surface_id: *surface_id,
                });
            },
            _ => {},
        }
    }
}

impl Dispatch<WpImageDescriptionCreatorParamsV1, ()> for MockCmHost {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &WpImageDescriptionCreatorParamsV1,
        request: wp_image_description_creator_params_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wp_image_description_creator_params_v1::Request::Create { image_description } =
            request
        {
            let id = state.alloc_id();
            let desc = data_init.init(image_description, MockDescKind::SurfaceReady(id));
            desc.ready2((id >> 32) as u32, id as u32);
        }
    }
}

impl Dispatch<WpImageDescriptionV1, MockDescKind> for MockCmHost {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &WpImageDescriptionV1,
        request: wp_image_description_v1::Request,
        kind: &MockDescKind,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wp_image_description_v1::Request::GetInformation { information } = request {
            let info = data_init.init(information, ());
            state.pending_infos.push((info, *kind));
        }
    }
}

impl Dispatch<WpImageDescriptionInfoV1, ()> for MockCmHost {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WpImageDescriptionInfoV1,
        _request: wayland_protocols::wp::color_management::v1::server::wp_image_description_info_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

fn setup_mock_cm_host() -> (
    Display<MockCmHost>,
    MockCmHost,
    Connection,
    GlobalList,
    EventQueue<WprsClientState>,
) {
    let mut display: Display<MockCmHost> = Display::new().unwrap();
    let mut dh = display.handle();
    dh.create_global::<MockCmHost, WlCompositor, ()>(6, ());
    dh.create_global::<MockCmHost, WlSubcompositor, ()>(1, ());
    dh.create_global::<MockCmHost, WlShm, ()>(1, ());
    dh.create_global::<MockCmHost, XdgWmBase, ()>(5, ());
    dh.create_global::<MockCmHost, WlDataDeviceManager, ()>(3, ());
    dh.create_global::<MockCmHost, WlOutput, ()>(4, ());
    dh.create_global::<MockCmHost, WpColorManagerV1, ()>(3, ());

    let mut host = MockCmHost::new();
    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    dh.insert_client(server_sock, Arc::new(MockHostClientData))
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let (globals, eq) = std::thread::scope(|s| {
        let conn_cl = conn.clone();
        let h = s.spawn(move || registry_queue_init::<WprsClientState>(&conn_cl).unwrap());
        while !h.is_finished() {
            display.dispatch_clients(&mut host).unwrap();
            display.flush_clients().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        h.join().unwrap()
    });
    (display, host, conn, globals, eq)
}

fn sync_mock_host(
    display: &mut Display<MockCmHost>,
    host: &mut MockCmHost,
    conn: &Connection,
    eq: &mut EventQueue<WprsClientState>,
    client: &mut WprsClientState,
) {
    let _ = conn.flush();
    for _ in 0..8 {
        display.dispatch_clients(host).unwrap();
        host.flush_pending_infos();
        display.flush_clients().unwrap();
        let _ = eq.dispatch_pending(client);
        if let Some(guard) = conn.prepare_read() {
            let _ = guard.read();
        }
        let _ = eq.dispatch_pending(client);
        let _ = conn.flush();
    }
    assert!(
        conn.protocol_error().is_none(),
        "unexpected host protocol error: {:?}",
        conn.protocol_error()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_host_color_management_wire_lifecycle_reuse_failed_recovery_and_output_preferred() {
    let (mut display, mut host, conn, globals, mut eq) = setup_mock_cm_host();
    let event_loop: EventLoop<'static, WprsClientState> = EventLoop::try_new().unwrap();
    let (serializer, rx) = Serializer::<WireEvent, WireRequest>::new_test_client();
    let mut client = WprsClientState::new(
        eq.handle(),
        globals,
        conn.clone(),
        serializer,
        event_loop.handle(),
        ClientOptions::default(),
    )
    .unwrap();
    client.initial_output_sync_sent = true;

    sync_mock_host(&mut display, &mut host, &conn, &mut eq, &mut client);

    // 1. Verify host caps + output preferred Display-P3 description were parsed
    //    and forwarded to `wprsd` alongside `HostProtocolCaps::COLOR_MANAGEMENT`.
    let mgr = client
        .globals
        .color_management_manager
        .as_ref()
        .expect("wp_color_manager_v1 must be bound");
    assert!(mgr.is_ready());
    let caps = mgr.caps();
    assert_eq!(
        caps.preferred_description,
        Some(ParametricImageDescription::display_p3_sdr())
    );
    assert!(
        host.events
            .contains(&MockHostEvent::OutputGetImageDescription)
    );

    let mut saw_caps_flag = false;
    let mut saw_cm_caps_with_p3 = false;
    while let Ok(item) = rx.try_recv() {
        if let SendType::Object(ev) = item {
            match ev {
                WireEvent::HostProtocolCaps(bits)
                    if bits.contains(HostProtocolCaps::COLOR_MANAGEMENT) =>
                {
                    saw_caps_flag = true;
                },
                WireEvent::ColorManagerHostCaps(c)
                    if c.preferred_description
                        == Some(ParametricImageDescription::display_p3_sdr()) =>
                {
                    saw_cm_caps_with_p3 = true;
                },
                _ => {},
            }
        }
    }
    assert!(
        saw_caps_flag,
        "HostProtocolCaps must include COLOR_MANAGEMENT"
    );
    assert!(
        saw_cm_caps_with_p3,
        "ColorManagerHostCaps must report output preferred Display-P3"
    );

    // 2. Commit a remote surface with `WindowsScRgb` -> creates ONE
    //    `wp_color_management_surface_v1` and stages + applies on `ready2`.
    let cs = ClientSurface {
        client: ClientId(7),
        surface: WlSurfaceId(42),
    };
    let mut st1 = SurfaceState::new(cs.client, cs.surface, None);
    st1.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    st1.color_description = Some(SurfaceColorDescription {
        image_description: ParametricImageDescription::WindowsScRgb,
        render_intent: ColorRenderIntent::Perceptual,
    });
    client.handle_request(RecvType::Object(WireRequest::Surface(SurfaceRequest {
        surface: cs,
        payload: SurfaceRequestPayload::Commit(Box::new(st1)),
    })));
    sync_mock_host(&mut display, &mut host, &conn, &mut eq, &mut client);

    let host_sid = client
        .remote_display
        .clients
        .get(&cs.client)
        .unwrap()
        .surfaces
        .get(&cs.surface)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        host.events
            .iter()
            .filter(|e| **e
                == MockHostEvent::GetSurface {
                    surface_id: host_sid
                })
            .count(),
        1
    );
    assert_eq!(
        host.events
            .iter()
            .filter(|e| matches!(e, MockHostEvent::SetImageDescription { surface_id, .. } if *surface_id == host_sid))
            .count(),
        1
    );

    // 3. Update SAME surface to Display-P3 -> reuses the SAME
    //    `wp_color_management_surface_v1` (zero second `get_surface`!) and
    //    applies the new description on `ready2`.
    let mut st2 = SurfaceState::new(cs.client, cs.surface, None);
    st2.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    st2.color_description = Some(SurfaceColorDescription {
        image_description: ParametricImageDescription::display_p3_sdr(),
        render_intent: ColorRenderIntent::Relative,
    });
    client.handle_request(RecvType::Object(WireRequest::Surface(SurfaceRequest {
        surface: cs,
        payload: SurfaceRequestPayload::Commit(Box::new(st2)),
    })));
    sync_mock_host(&mut display, &mut host, &conn, &mut eq, &mut client);
    assert_eq!(
        host.events
            .iter()
            .filter(|e| **e
                == MockHostEvent::GetSurface {
                    surface_id: host_sid
                })
            .count(),
        1,
        "must reuse single wp_color_management_surface_v1 without SurfaceExists"
    );
    assert_eq!(
        host.events
            .iter()
            .filter(|e| matches!(e, MockHostEvent::SetImageDescription { surface_id, .. } if *surface_id == host_sid))
            .count(),
        2
    );

    // 4. Request `WindowsBt2100` (which mock host fails with `failed`) ->
    //    recovers cleanly without protocol error or stuck pending state,
    //    leaving prior Display-P3 applied and allowing a subsequent update.
    let mut st3 = SurfaceState::new(cs.client, cs.surface, None);
    st3.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    st3.color_description = Some(SurfaceColorDescription {
        image_description: ParametricImageDescription::WindowsBt2100,
        render_intent: ColorRenderIntent::Perceptual,
    });
    client.handle_request(RecvType::Object(WireRequest::Surface(SurfaceRequest {
        surface: cs,
        payload: SurfaceRequestPayload::Commit(Box::new(st3)),
    })));
    sync_mock_host(&mut display, &mut host, &conn, &mut eq, &mut client);
    assert_eq!(
        host.events
            .iter()
            .filter(|e| matches!(e, MockHostEvent::SetImageDescription { surface_id, .. } if *surface_id == host_sid))
            .count(),
        2,
        "failed host description must not call set_image_description"
    );
    let surf_after_fail = client
        .remote_display
        .clients
        .get(&cs.client)
        .unwrap()
        .surfaces
        .get(&cs.surface)
        .unwrap();
    assert_eq!(surf_after_fail.pending_color_description, None);
    assert_eq!(
        surf_after_fail.applied_color_description,
        Some(SurfaceColorDescription {
            image_description: ParametricImageDescription::display_p3_sdr(),
            render_intent: ColorRenderIntent::Relative,
        })
    );

    // 5. Commit with `None` -> calls `unset_image_description`.
    let mut st4 = SurfaceState::new(cs.client, cs.surface, None);
    st4.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    client.handle_request(RecvType::Object(WireRequest::Surface(SurfaceRequest {
        surface: cs,
        payload: SurfaceRequestPayload::Commit(Box::new(st4)),
    })));
    sync_mock_host(&mut display, &mut host, &conn, &mut eq, &mut client);
    assert!(host.events.contains(&MockHostEvent::UnsetImageDescription {
        surface_id: host_sid,
    }));

    // 6. Destroy surface -> `wp_color_management_surface_v1.destroy` MUST
    //    precede `wl_surface.destroy`.
    client.handle_request(RecvType::Object(WireRequest::Surface(SurfaceRequest {
        surface: cs,
        payload: SurfaceRequestPayload::Destroyed,
    })));
    sync_mock_host(&mut display, &mut host, &conn, &mut eq, &mut client);

    let cm_destroy_idx = host
        .events
        .iter()
        .position(|e| {
            *e == MockHostEvent::CmSurfaceDestroy {
                surface_id: host_sid,
            }
        })
        .expect("wp_color_management_surface_v1 must be destroyed");
    let wl_destroy_idx = host
        .events
        .iter()
        .position(|e| {
            *e == MockHostEvent::SurfaceDestroy {
                surface_id: host_sid,
            }
        })
        .expect("wl_surface must be destroyed");
    assert!(
        cm_destroy_idx < wl_destroy_idx,
        "wp_color_management_surface_v1.destroy ({cm_destroy_idx}) must precede wl_surface.destroy ({wl_destroy_idx})"
    );
}
