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

//! Server wire tests for `wp_color_management_v1` (v1..=v3) parametric and
//! Windows HDR passthrough (`CM4`).

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::backend::protocol::ProtocolError;
use wayland_client::Connection;
use wayland_client::Dispatch;
use wayland_client::EventQueue;
use wayland_client::QueueHandle;
use wayland_client::WEnum;
use wayland_client::protocol::wl_callback;
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_output::WlOutput;
use wayland_client::protocol::wl_registry;
use wayland_client::protocol::wl_surface::WlSurface;
use wayland_protocols::wp::color_management::v1::client::wp_color_management_output_v1;
use wayland_protocols::wp::color_management::v1::client::wp_color_management_output_v1::WpColorManagementOutputV1;
use wayland_protocols::wp::color_management::v1::client::wp_color_management_surface_feedback_v1;
use wayland_protocols::wp::color_management::v1::client::wp_color_management_surface_feedback_v1::WpColorManagementSurfaceFeedbackV1;
use wayland_protocols::wp::color_management::v1::client::wp_color_management_surface_v1::WpColorManagementSurfaceV1;
use wayland_protocols::wp::color_management::v1::client::wp_color_manager_v1;
use wayland_protocols::wp::color_management::v1::client::wp_color_manager_v1::WpColorManagerV1;
use wayland_protocols::wp::color_management::v1::client::wp_image_description_creator_icc_v1::WpImageDescriptionCreatorIccV1;
use wayland_protocols::wp::color_management::v1::client::wp_image_description_creator_params_v1::WpImageDescriptionCreatorParamsV1;
use wayland_protocols::wp::color_management::v1::client::wp_image_description_info_v1;
use wayland_protocols::wp::color_management::v1::client::wp_image_description_info_v1::WpImageDescriptionInfoV1;
use wayland_protocols::wp::color_management::v1::client::wp_image_description_reference_v1::WpImageDescriptionReferenceV1;
use wayland_protocols::wp::color_management::v1::client::wp_image_description_v1;
use wayland_protocols::wp::color_management::v1::client::wp_image_description_v1::WpImageDescriptionV1;
use wayland_protocols::xdg::shell::client::xdg_surface::XdgSurface;
use wayland_protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
use wprs_protocol::serialization::ClientAttachInfo;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::HostProtocolCaps;
use wprs_protocol::serialization::PriorityReceiver;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_PARAMETRIC;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_WINDOWS_BT2100;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_WINDOWS_SCRGB;
use wprs_protocol::serialization::wayland::ColorLuminances;
use wprs_protocol::serialization::wayland::ColorManagerHostCaps;
use wprs_protocol::serialization::wayland::ColorMasteringLuminance;
use wprs_protocol::serialization::wayland::ColorPrimariesNamed;
use wprs_protocol::serialization::wayland::ColorPrimariesSpec;
use wprs_protocol::serialization::wayland::ColorRenderIntent;
use wprs_protocol::serialization::wayland::ColorTransferFunctionNamed;
use wprs_protocol::serialization::wayland::ColorTransferFunctionSpec;
use wprs_protocol::serialization::wayland::Mode as SerMode;
use wprs_protocol::serialization::wayland::OutputEvent;
use wprs_protocol::serialization::wayland::OutputInfo;
use wprs_protocol::serialization::wayland::ParametricImageDescription;
use wprs_protocol::serialization::wayland::Subpixel as SerSubpixel;
use wprs_protocol::serialization::wayland::SurfaceColorDescription;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::Transform as SerTransform;

use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

#[derive(Default)]
struct CmClientData {
    max_bind_version: u32,
    compositor: Option<WlCompositor>,
    xdg_wm_base: Option<XdgWmBase>,
    output: Option<WlOutput>,
    color_manager_global: Option<(u32, u32)>,
    color_manager: Option<WpColorManagerV1>,
    supported_intents: Vec<wp_color_manager_v1::RenderIntent>,
    supported_features: Vec<wp_color_manager_v1::Feature>,
    supported_tfs: Vec<wp_color_manager_v1::TransferFunction>,
    supported_primaries: Vec<wp_color_manager_v1::Primaries>,
    manager_done: bool,
    ready_ids: Vec<u64>,
    failed_causes: Vec<wp_image_description_v1::Cause>,
    output_changed_count: usize,
    preferred_changed_ids: Vec<u64>,
    info_primaries_named: Vec<wp_color_manager_v1::Primaries>,
    info_tf_named: Vec<wp_color_manager_v1::TransferFunction>,
    info_luminances: Vec<(u32, u32, u32)>,
    info_done_count: usize,
}

impl Dispatch<wl_registry::WlRegistry, ()> for CmClientData {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _data: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "wl_output" => {
                    state.output = Some(registry.bind(name, version.min(4), qh, ()));
                },
                "wp_color_manager_v1" => {
                    state.color_manager_global = Some((name, version));
                    let bind_ver = version.min(state.max_bind_version.max(1));
                    state.color_manager = Some(registry.bind(name, bind_ver, qh, ()));
                },
                _ => {},
            },
            wl_registry::Event::GlobalRemove { name }
                if state
                    .color_manager_global
                    .is_some_and(|(gname, _)| gname == name) =>
            {
                state.color_manager_global = None;
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for CmClientData {
    fn event(
        _state: &mut Self,
        _proxy: &wl_callback::WlCallback,
        event: wl_callback::Event,
        done: &Arc<AtomicBool>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) {
            done.store(true, Ordering::Release);
        }
    }
}

impl Dispatch<WpColorManagerV1, ()> for CmClientData {
    fn event(
        state: &mut Self,
        _proxy: &WpColorManagerV1,
        event: wp_color_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wp_color_manager_v1::Event::SupportedIntent {
                render_intent: WEnum::Value(v),
            } => {
                state.supported_intents.push(v);
            },
            wp_color_manager_v1::Event::SupportedFeature {
                feature: WEnum::Value(v),
            } => {
                state.supported_features.push(v);
            },
            wp_color_manager_v1::Event::SupportedTfNamed {
                tf: WEnum::Value(v),
            } => {
                state.supported_tfs.push(v);
            },
            wp_color_manager_v1::Event::SupportedPrimariesNamed {
                primaries: WEnum::Value(v),
            } => {
                state.supported_primaries.push(v);
            },
            wp_color_manager_v1::Event::Done => {
                state.manager_done = true;
            },
            _ => {},
        }
    }
}

impl Dispatch<WpColorManagementOutputV1, ()> for CmClientData {
    fn event(
        state: &mut Self,
        _proxy: &WpColorManagementOutputV1,
        event: wp_color_management_output_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(
            event,
            wp_color_management_output_v1::Event::ImageDescriptionChanged
        ) {
            state.output_changed_count += 1;
        }
    }
}

impl Dispatch<WpColorManagementSurfaceFeedbackV1, ()> for CmClientData {
    fn event(
        state: &mut Self,
        _proxy: &WpColorManagementSurfaceFeedbackV1,
        event: wp_color_management_surface_feedback_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wp_color_management_surface_feedback_v1::Event::PreferredChanged { identity } => {
                state.preferred_changed_ids.push(u64::from(identity));
            },
            wp_color_management_surface_feedback_v1::Event::PreferredChanged2 {
                identity_hi,
                identity_lo,
            } => {
                state
                    .preferred_changed_ids
                    .push((u64::from(identity_hi) << 32) | u64::from(identity_lo));
            },
            _ => {},
        }
    }
}

impl Dispatch<WpImageDescriptionV1, ()> for CmClientData {
    fn event(
        state: &mut Self,
        _proxy: &WpImageDescriptionV1,
        event: wp_image_description_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wp_image_description_v1::Event::Ready { identity } => {
                state.ready_ids.push(u64::from(identity));
            },
            wp_image_description_v1::Event::Ready2 {
                identity_hi,
                identity_lo,
            } => {
                state
                    .ready_ids
                    .push((u64::from(identity_hi) << 32) | u64::from(identity_lo));
            },
            wp_image_description_v1::Event::Failed {
                cause: WEnum::Value(c),
                ..
            } => {
                state.failed_causes.push(c);
            },
            _ => {},
        }
    }
}

impl Dispatch<WpImageDescriptionInfoV1, ()> for CmClientData {
    fn event(
        state: &mut Self,
        _proxy: &WpImageDescriptionInfoV1,
        event: wp_image_description_info_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wp_image_description_info_v1::Event::PrimariesNamed {
                primaries: WEnum::Value(v),
            } => {
                state.info_primaries_named.push(v);
            },
            wp_image_description_info_v1::Event::TfNamed {
                tf: WEnum::Value(v),
            } => {
                state.info_tf_named.push(v);
            },
            wp_image_description_info_v1::Event::Luminances {
                min_lum,
                max_lum,
                reference_lum,
            } => {
                state
                    .info_luminances
                    .push((min_lum, max_lum, reference_lum));
            },
            wp_image_description_info_v1::Event::Done => {
                state.info_done_count += 1;
            },
            _ => {},
        }
    }
}

wayland_client::delegate_noop!(CmClientData: ignore WlCompositor);
wayland_client::delegate_noop!(CmClientData: ignore XdgWmBase);
wayland_client::delegate_noop!(CmClientData: ignore XdgSurface);
wayland_client::delegate_noop!(CmClientData: ignore XdgToplevel);
wayland_client::delegate_noop!(CmClientData: ignore WlOutput);
wayland_client::delegate_noop!(CmClientData: ignore WlSurface);
wayland_client::delegate_noop!(CmClientData: ignore WpColorManagementSurfaceV1);
wayland_client::delegate_noop!(CmClientData: ignore WpImageDescriptionCreatorIccV1);
wayland_client::delegate_noop!(CmClientData: ignore WpImageDescriptionCreatorParamsV1);
wayland_client::delegate_noop!(CmClientData: ignore WpImageDescriptionReferenceV1);

struct CmWireHarness {
    display: Display<WprsServerState>,
    event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Option<Connection>,
    queue: Option<EventQueue<CmClientData>>,
    qh: QueueHandle<CmClientData>,
    client_data: CmClientData,
}

impl Drop for CmWireHarness {
    fn drop(&mut self) {
        drop(std::mem::take(&mut self.client_data));
        self.queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl CmWireHarness {
    fn new(
        host_caps: HostProtocolCaps,
        cm_caps: Option<ColorManagerHostCaps>,
        max_bind_version: u32,
    ) -> Self {
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let serializer = Serializer::new_test_server();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();
        let (conn_id, rx) = state.serializer.connect_test_client();
        state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
        state.handle_event(
            conn_id,
            RecvType::Object(Event::Output(Box::new(OutputEvent::New(OutputInfo {
                id: 1,
                model: "MockModel".to_string(),
                make: "MockMake".to_string(),
                location: (0, 0).into(),
                physical_size: (600, 340).into(),
                subpixel: SerSubpixel::HorizontalRgb,
                transform: SerTransform::Normal,
                scale_factor: 1,
                mode: SerMode {
                    dimensions: (1920, 1080).into(),
                    refresh_rate: 60_000,
                    current: true,
                    preferred: true,
                },
                logical_position: Some((0, 0).into()),
                logical_size: Some((1920, 1080).into()),
                name: Some("DP-1".to_string()),
                description: None,
            })))),
        );
        state.handle_event(
            conn_id,
            RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
        );
        if let Some(cm) = cm_caps {
            state.handle_event(
                conn_id,
                RecvType::Object(Event::ColorManagerHostCaps(Box::new(cm))),
            );
        }
        state.handle_event(
            conn_id,
            RecvType::Object(Event::HostProtocolCaps(host_caps)),
        );

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(state.serializer.writer())),
            )
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let queue = conn.new_event_queue();
        let qh = queue.handle();
        let _reg = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            event_loop,
            state,
            rx,
            conn_id,
            conn: Some(conn),
            queue: Some(queue),
            qh,
            client_data: CmClientData {
                max_bind_version,
                ..Default::default()
            },
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn drain_requests(&mut self) -> Vec<Request> {
        let mut out = Vec::new();
        while let Ok(item) = self.rx.try_recv() {
            if let SendType::Object(req) = item {
                out.push(req);
            }
        }
        out
    }

    fn roundtrip(&mut self) {
        let err = self.try_roundtrip();
        assert!(err.is_none(), "unexpected protocol error: {err:?}");
    }

    fn try_roundtrip(&mut self) -> Option<ProtocolError> {
        let conn = self.conn.as_ref().expect("connection active");
        let queue = self.queue.as_mut().expect("event queue active");
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&self.qh, Arc::clone(&done));
        let _ = conn.flush();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.state)
            .unwrap();
        self.display.flush_clients().unwrap();
        for _ in 0..64 {
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            let _ = queue.dispatch_pending(&mut self.client_data);
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.event_loop
                .dispatch(Some(Duration::ZERO), &mut self.state)
                .unwrap();
            self.display.flush_clients().unwrap();
            if let Some(err) = conn.protocol_error() {
                return Some(err);
            }
            if done.load(Ordering::Acquire) {
                return None;
            }
        }
        panic!("Wayland roundtrip did not complete");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_color_management_global_gating_version_filtering_and_preferred_updates() {
    // Host WITHOUT `COLOR_MANAGEMENT` capability must NOT advertise `wp_color_manager_v1`.
    let no_cm = CmWireHarness::new(HostProtocolCaps::from_bits_truncate(0), None, 3);
    assert!(no_cm.client_data.color_manager_global.is_none());
    assert!(no_cm.client_data.color_manager.is_none());
    drop(no_cm);

    // Host WITH `COLOR_MANAGEMENT` + v1 bind filters out v2/v3-only items.
    let full_caps = ColorManagerHostCaps::server_supported();
    let v1 = CmWireHarness::new(HostProtocolCaps::COLOR_MANAGEMENT, Some(full_caps), 1);
    assert_eq!(v1.client_data.color_manager_global.map(|(_, v)| v), Some(3));
    assert!(v1.client_data.manager_done);
    assert!(
        !v1.client_data
            .supported_features
            .contains(&wp_color_manager_v1::Feature::WindowsBt2100)
    );
    assert!(
        !v1.client_data
            .supported_features
            .contains(&wp_color_manager_v1::Feature::IccV2V4)
    );
    assert!(
        !v1.client_data
            .supported_intents
            .contains(&wp_color_manager_v1::RenderIntent::AbsoluteNoAdaptation)
    );
    assert!(
        !v1.client_data
            .supported_tfs
            .contains(&wp_color_manager_v1::TransferFunction::CompoundPower24)
    );
    drop(v1);

    // Host WITH `COLOR_MANAGEMENT` + v3 bind exposes `WindowsBt2100` and propagates
    // preferred description updates to both output & surface feedback objects.
    let mut h = CmWireHarness::new(HostProtocolCaps::COLOR_MANAGEMENT, Some(full_caps), 3);
    assert!(h.client_data.manager_done);
    assert!(
        h.client_data
            .supported_features
            .contains(&wp_color_manager_v1::Feature::WindowsBt2100)
    );
    assert!(
        h.client_data
            .supported_features
            .contains(&wp_color_manager_v1::Feature::WindowsScrgb)
    );
    assert!(
        !h.client_data
            .supported_features
            .contains(&wp_color_manager_v1::Feature::IccV2V4)
    );

    let comp = h.client_data.compositor.clone().unwrap();
    let mgr = h.client_data.color_manager.clone().unwrap();
    let wl_out = h.client_data.output.clone().unwrap();
    let surf = comp.create_surface(&h.qh, ());
    let cm_out = mgr.get_output(&wl_out, &h.qh, ());
    let cm_fb = mgr.get_surface_feedback(&surf, &h.qh, ());
    h.roundtrip();

    // Update host preferred description to Display-P3 -> notifies output & feedback.
    let mut updated_caps = full_caps;
    updated_caps.preferred_description = Some(ParametricImageDescription::display_p3_sdr());
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::ColorManagerHostCaps(Box::new(updated_caps))),
    );
    h.roundtrip();
    assert_eq!(h.client_data.output_changed_count, 1);
    assert_eq!(h.client_data.preferred_changed_ids.len(), 1);

    // Querying preferred description info returns Display-P3 + sRGB transfer.
    let pref_desc = cm_fb.get_preferred_parametric(&h.qh, ());
    h.roundtrip();
    let _info = pref_desc.get_information(&h.qh, ());
    h.roundtrip();
    assert_eq!(
        h.client_data.info_primaries_named,
        vec![wp_color_manager_v1::Primaries::DisplayP3]
    );
    assert_eq!(
        h.client_data.info_tf_named,
        vec![wp_color_manager_v1::TransferFunction::Gamma22]
    );
    assert_eq!(h.client_data.info_done_count, 1);

    let out_desc = cm_out.get_image_description(&h.qh, ());
    h.roundtrip();
    out_desc.destroy();
    pref_desc.destroy();
    cm_fb.destroy();
    cm_out.destroy();
    surf.destroy();
    h.roundtrip();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_color_management_windows_scrgb_bt2100_parametric_and_surface_commit() {
    let mut h = CmWireHarness::new(
        HostProtocolCaps::COLOR_MANAGEMENT,
        Some(ColorManagerHostCaps::server_supported()),
        3,
    );
    let comp = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let mgr = h.client_data.color_manager.clone().unwrap();
    let surf = comp.create_surface(&h.qh, ());
    let xdg_surf = wm_base.get_xdg_surface(&surf, &h.qh, ());
    let xdg_tl = xdg_surf.get_toplevel(&h.qh, ());
    let cm_surf = mgr.get_surface(&surf, &h.qh, ());
    h.roundtrip();
    h.drain_requests();

    // 1. `windows_scrgb` latches onto `SurfaceState.color_description` on commit.
    let scrgb = mgr.create_windows_scrgb(&h.qh, ());
    h.roundtrip();
    assert_eq!(h.client_data.ready_ids.len(), 1);
    cm_surf.set_image_description(&scrgb, wp_color_manager_v1::RenderIntent::Perceptual);
    surf.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    let committed = reqs.iter().find_map(|r| match r {
        Request::Surface(sr) => match &sr.payload {
            SurfaceRequestPayload::Commit(st) => Some(st.color_description),
            _ => None,
        },
        _ => None,
    });
    assert_eq!(
        committed,
        Some(Some(SurfaceColorDescription {
            image_description: ParametricImageDescription::WindowsScRgb,
            render_intent: ColorRenderIntent::Perceptual,
        }))
    );

    // 2. `windows_bt2100` (v3) updates committed color description.
    let bt2100 = mgr.create_windows_bt2100(&h.qh, ());
    h.roundtrip();
    cm_surf.set_image_description(&bt2100, wp_color_manager_v1::RenderIntent::Relative);
    surf.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    let committed = reqs.iter().find_map(|r| match r {
        Request::Surface(sr) => match &sr.payload {
            SurfaceRequestPayload::Commit(st) => Some(st.color_description),
            _ => None,
        },
        _ => None,
    });
    assert_eq!(
        committed,
        Some(Some(SurfaceColorDescription {
            image_description: ParametricImageDescription::WindowsBt2100,
            render_intent: ColorRenderIntent::Relative,
        }))
    );

    // 3. Parametric BT.2020 PQ with luminances & mastering metadata.
    let creator = mgr.create_parametric_creator(&h.qh, ());
    creator.set_primaries_named(wp_color_manager_v1::Primaries::Bt2020);
    creator.set_tf_named(wp_color_manager_v1::TransferFunction::St2084Pq);
    creator.set_luminances(50, 1000, 203);
    creator.set_mastering_luminance(50, 1000);
    creator.set_max_cll(1000);
    creator.set_max_fall(400);
    let pq_desc = creator.create(&h.qh, ());
    h.roundtrip();
    cm_surf.set_image_description(&pq_desc, wp_color_manager_v1::RenderIntent::Perceptual);
    surf.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    let committed = reqs.iter().find_map(|r| match r {
        Request::Surface(sr) => match &sr.payload {
            SurfaceRequestPayload::Commit(st) => Some(st.color_description),
            _ => None,
        },
        _ => None,
    });
    assert_eq!(
        committed,
        Some(Some(SurfaceColorDescription {
            image_description: ParametricImageDescription::Parametric {
                primaries: ColorPrimariesSpec::Named(ColorPrimariesNamed::Bt2020),
                transfer_function: ColorTransferFunctionSpec::Named(
                    ColorTransferFunctionNamed::St2084Pq,
                ),
                luminances: Some(ColorLuminances {
                    min_lum: 50,
                    max_lum: 1000,
                    reference_lum: 203,
                }),
                mastering_primaries: None,
                mastering_luminance: Some(ColorMasteringLuminance {
                    min_lum: 50,
                    max_lum: 1000,
                }),
                max_cll: Some(1000),
                max_fall: Some(400),
            },
            render_intent: ColorRenderIntent::Perceptual,
        }))
    );

    // 4. `unset_image_description` clears committed state to `None`.
    cm_surf.unset_image_description();
    surf.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    let committed = reqs.iter().find_map(|r| match r {
        Request::Surface(sr) => match &sr.payload {
            SurfaceRequestPayload::Commit(st) => Some(st.color_description),
            _ => None,
        },
        _ => None,
    });
    assert_eq!(committed, Some(None));

    // 5. Destroying `wp_color_management_surface_v1` allows cleanly re-creating it.
    cm_surf.destroy();
    h.roundtrip();
    let cm_surf2 = mgr.get_surface(&surf, &h.qh, ());
    h.roundtrip();
    cm_surf2.destroy();
    pq_desc.destroy();
    bt2100.destroy();
    scrgb.destroy();
    xdg_tl.destroy();
    xdg_surf.destroy();
    surf.destroy();
    h.roundtrip();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_color_management_protocol_errors_and_failed_descriptions() {
    let caps = ColorManagerHostCaps::server_supported();

    // 1. `create_icc_creator` is rejected with `UnsupportedFeature` (zero ICC).
    {
        let mut h = CmWireHarness::new(HostProtocolCaps::COLOR_MANAGEMENT, Some(caps), 3);
        let mgr = h.client_data.color_manager.clone().unwrap();
        let _icc = mgr.create_icc_creator(&h.qh, ());
        let err = h
            .try_roundtrip()
            .expect("expected UnsupportedFeature error");
        assert_eq!(
            err.code,
            wp_color_manager_v1::Error::UnsupportedFeature as u32
        );
    }

    // 2. Duplicate `get_surface` on same `wl_surface` posts `SurfaceExists`.
    {
        let mut h = CmWireHarness::new(HostProtocolCaps::COLOR_MANAGEMENT, Some(caps), 3);
        let comp = h.client_data.compositor.clone().unwrap();
        let mgr = h.client_data.color_manager.clone().unwrap();
        let surf = comp.create_surface(&h.qh, ());
        let _cm1 = mgr.get_surface(&surf, &h.qh, ());
        let _cm2 = mgr.get_surface(&surf, &h.qh, ());
        let err = h.try_roundtrip().expect("expected SurfaceExists error");
        assert_eq!(err.code, wp_color_manager_v1::Error::SurfaceExists as u32);
    }

    // 3. `set_luminances` with `min_lum / 10_000 >= max_lum` posts `InvalidLuminance`.
    {
        let mut h = CmWireHarness::new(HostProtocolCaps::COLOR_MANAGEMENT, Some(caps), 3);
        let mgr = h.client_data.color_manager.clone().unwrap();
        let creator = mgr.create_parametric_creator(&h.qh, ());
        creator.set_primaries_named(wp_color_manager_v1::Primaries::Srgb);
        creator.set_tf_named(wp_color_manager_v1::TransferFunction::Srgb);
        creator.set_luminances(1_000_000, 100, 80);
        let err = h.try_roundtrip().expect("expected InvalidLuminance error");
        assert_eq!(
            err.code,
            wayland_protocols::wp::color_management::v1::client::wp_image_description_creator_params_v1::Error::InvalidLuminance
                as u32
        );
    }

    // 4. Collinear custom primaries produce non-fatal `Failed`, and calling
    //    `get_information` on a failed description posts `NotReady`.
    {
        let mut h = CmWireHarness::new(HostProtocolCaps::COLOR_MANAGEMENT, Some(caps), 3);
        let mgr = h.client_data.color_manager.clone().unwrap();
        let creator = mgr.create_parametric_creator(&h.qh, ());
        creator.set_primaries(0, 0, 100_000, 100_000, 200_000, 200_000, 312_700, 329_000);
        creator.set_tf_named(wp_color_manager_v1::TransferFunction::Srgb);
        let failed_desc = creator.create(&h.qh, ());
        h.roundtrip();
        assert_eq!(
            h.client_data.failed_causes,
            vec![wp_image_description_v1::Cause::Unsupported]
        );
        let _info = failed_desc.get_information(&h.qh, ());
        let err = h.try_roundtrip().expect("expected NotReady error");
        assert_eq!(err.code, wp_image_description_v1::Error::NotReady as u32);
    }

    // 5. `set_image_description` with a failed description posts `ImageDescription`.
    {
        let mut h = CmWireHarness::new(HostProtocolCaps::COLOR_MANAGEMENT, Some(caps), 3);
        let comp = h.client_data.compositor.clone().unwrap();
        let mgr = h.client_data.color_manager.clone().unwrap();
        let surf = comp.create_surface(&h.qh, ());
        let cm_surf = mgr.get_surface(&surf, &h.qh, ());
        let creator = mgr.create_parametric_creator(&h.qh, ());
        creator.set_primaries(0, 0, 100_000, 100_000, 200_000, 200_000, 312_700, 329_000);
        creator.set_tf_named(wp_color_manager_v1::TransferFunction::Srgb);
        let failed_desc = creator.create(&h.qh, ());
        h.roundtrip();
        assert_eq!(h.client_data.failed_causes.len(), 1);
        cm_surf.set_image_description(&failed_desc, wp_color_manager_v1::RenderIntent::Perceptual);
        let err = h.try_roundtrip().expect("expected ImageDescription error");
        assert_eq!(
            err.code,
            wayland_protocols::wp::color_management::v1::client::wp_color_management_surface_v1::Error::ImageDescription
                as u32
        );
    }

    // 6. Calling `create_windows_scrgb` when host did not advertise it posts `UnsupportedFeature`.
    {
        let mut no_scrgb = caps;
        no_scrgb.supported_features &=
            !(COLOR_FEATURE_WINDOWS_SCRGB | COLOR_FEATURE_WINDOWS_BT2100);
        assert_ne!(no_scrgb.supported_features & COLOR_FEATURE_PARAMETRIC, 0);
        let mut h = CmWireHarness::new(HostProtocolCaps::COLOR_MANAGEMENT, Some(no_scrgb), 3);
        let mgr = h.client_data.color_manager.clone().unwrap();
        let _desc = mgr.create_windows_scrgb(&h.qh, ());
        let err = h
            .try_roundtrip()
            .expect("expected UnsupportedFeature error");
        assert_eq!(
            err.code,
            wp_color_manager_v1::Error::UnsupportedFeature as u32
        );
    }
}
