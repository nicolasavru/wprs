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

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::protocol::wl_output::Transform as SmithayWlTransform;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_output;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
use smithay_client_toolkit::reexports::protocols::xdg::xdg_output::zv1::client::zxdg_output_manager_v1::ZxdgOutputManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::xdg_output::zv1::client::zxdg_output_v1;

use super::*;
use crate::serialization::wayland::Mode as SerMode;
use crate::serialization::wayland::Subpixel as SerSubpixel;

fn rect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Logical> {
    Rectangle::new((x, y).into(), (w, h).into())
}

#[test]
fn test_compute_toplevel_x11_location_single_multi_negative_and_maximized() {
    let empty: HashSet<u32> = HashSet::new();

    // Detached / zero outputs still produces a valid `(0, 0)` origin.
    assert_eq!(
        compute_toplevel_x11_location(&[], &empty, (800, 600), false),
        (0, 0).into()
    );

    // Single 1920x1080 monitor: floating window is centered so popups/drags
    // have positive room on every side; maximized/full-size/oversized clamp
    // cleanly to `(0, 0)`.
    let single = [(1, rect(0, 0, 1920, 1080))];
    assert_eq!(
        compute_toplevel_x11_location(&single, &empty, (800, 600), false),
        (560, 240).into()
    );
    assert_eq!(
        compute_toplevel_x11_location(&single, &empty, (800, 600), true),
        (0, 0).into()
    );
    assert_eq!(
        compute_toplevel_x11_location(&single, &empty, (1920, 1080), false),
        (0, 0).into()
    );
    assert_eq!(
        compute_toplevel_x11_location(&single, &empty, (2400, 1400), false),
        (0, 0).into()
    );

    // Multi-monitor: surface on monitor 2 lands on monitor 2; surface with
    // no entered outputs picks the leftmost monitor deterministically.
    let dual = [(2, rect(1920, 0, 2560, 1440)), (1, rect(0, 0, 1920, 1080))];
    assert_eq!(
        compute_toplevel_x11_location(&dual, &empty, (800, 600), false),
        (560, 240).into()
    );
    let on_second = HashSet::from([2]);
    assert_eq!(
        compute_toplevel_x11_location(&dual, &on_second, (800, 600), false),
        (2800, 420).into()
    );
    assert_eq!(
        compute_toplevel_x11_location(&dual, &on_second, (800, 600), true),
        (1920, 0).into()
    );

    // Negative logical position is shifted into non-negative X11 root space.
    let negative_left = [(1, rect(-1920, 0, 1920, 1080)), (2, rect(0, 0, 2560, 1440))];
    let on_first = HashSet::from([1]);
    assert_eq!(
        compute_toplevel_x11_location(&negative_left, &on_first, (800, 600), false),
        (560, 240).into()
    );
    assert_eq!(
        compute_toplevel_x11_location(&negative_left, &on_second, (800, 600), true),
        (1920, 0).into()
    );
}

#[test]
fn test_toplevel_needs_output_reposition() {
    let dual = [(1, rect(0, 0, 1920, 1080)), (2, rect(1920, 0, 2560, 1440))];
    let geo_on_m1 = rect(560, 240, 800, 600);
    assert!(!toplevel_needs_output_reposition(
        &dual,
        &HashSet::new(),
        geo_on_m1
    ));
    assert!(!toplevel_needs_output_reposition(
        &dual,
        &HashSet::from([1]),
        geo_on_m1
    ));
    // Straddling both monitors still matches monitor 1: do not jump.
    assert!(!toplevel_needs_output_reposition(
        &dual,
        &HashSet::from([1, 2]),
        geo_on_m1
    ));
    // Strictly on monitor 2: reposition into monitor 2.
    assert!(toplevel_needs_output_reposition(
        &dual,
        &HashSet::from([2]),
        geo_on_m1
    ));
    // Unknown output ID does not trigger a spurious reposition.
    assert!(!toplevel_needs_output_reposition(
        &dual,
        &HashSet::from([99]),
        geo_on_m1
    ));
}

#[derive(Default)]
struct TestClientState {
    compositor_state: CompositorClientState,
}

impl ClientData for TestClientState {
    fn initialized(&self, _client_id: ClientId) {}
    fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
}

struct MiniServer {
    compositor_state: CompositorState,
    _output_manager_state: OutputManagerState,
    outputs: HashMap<u32, (Output, GlobalId)>,
    last_commit: Option<(i32, SmithayWlTransform)>,
}

impl CompositorHandler for MiniServer {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client
            .get_data::<TestClientState>()
            .unwrap()
            .compositor_state
    }

    fn commit(&mut self, surface: &WlSurface) {
        compositor::with_states(surface, |data| {
            let mut guard = data.cached_state.get::<SurfaceAttributes>();
            let attrs = guard.current();
            self.last_commit = Some((attrs.buffer_scale, attrs.buffer_transform));
        });
    }
}

impl OutputHandler for MiniServer {}

smithay::delegate_dispatch2!(MiniServer);

#[derive(Debug, Default)]
struct ObservedOutput {
    mode: Option<(i32, i32)>,
    physical: Option<(i32, i32)>,
    scale: Option<i32>,
    name: Option<String>,
    xdg_pos: Option<(i32, i32)>,
    xdg_size: Option<(i32, i32)>,
}

#[derive(Default)]
struct MiniClient {
    compositor: Option<WlCompositor>,
    xdg_output_manager: Option<ZxdgOutputManagerV1>,
    wl_outputs: HashMap<u32, wl_output::WlOutput>,
    xdg_outputs: HashMap<u32, zxdg_output_v1::ZxdgOutputV1>,
    observed: HashMap<u32, ObservedOutput>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for MiniClient {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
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
                    state.compositor =
                        Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                },
                "zxdg_output_manager_v1" => {
                    let mgr =
                        registry.bind::<ZxdgOutputManagerV1, _, _>(name, version.min(3), qh, ());
                    for (&id, wl_out) in &state.wl_outputs {
                        state
                            .xdg_outputs
                            .entry(id)
                            .or_insert_with(|| mgr.get_xdg_output(wl_out, qh, id));
                    }
                    state.xdg_output_manager = Some(mgr);
                },
                "wl_output" => {
                    let wl_out =
                        registry.bind::<wl_output::WlOutput, _, _>(name, version.min(4), qh, name);
                    if let Some(mgr) = &state.xdg_output_manager {
                        state
                            .xdg_outputs
                            .insert(name, mgr.get_xdg_output(&wl_out, qh, name));
                    }
                    state.wl_outputs.insert(name, wl_out);
                    state.observed.entry(name).or_default();
                },
                _ => {},
            }
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for MiniClient {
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

impl Dispatch<WlCompositor, ()> for MiniClient {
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

impl Dispatch<ClientWlSurface, ()> for MiniClient {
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

impl Dispatch<ZxdgOutputManagerV1, ()> for MiniClient {
    fn event(
        _state: &mut Self,
        _proxy: &ZxdgOutputManagerV1,
        _event: <ZxdgOutputManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_output::WlOutput, u32> for MiniClient {
    fn event(
        state: &mut Self,
        _proxy: &wl_output::WlOutput,
        event: wl_output::Event,
        id: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let entry = state.observed.entry(*id).or_default();
        match event {
            wl_output::Event::Geometry {
                physical_width,
                physical_height,
                ..
            } => {
                entry.physical = Some((physical_width, physical_height));
            },
            wl_output::Event::Mode {
                flags: WEnum::Value(flags),
                width,
                height,
                ..
            } if flags.contains(wl_output::Mode::Current) => {
                entry.mode = Some((width, height));
            },
            wl_output::Event::Scale { factor } => entry.scale = Some(factor),
            wl_output::Event::Name { name } => entry.name = Some(name),
            _ => {},
        }
    }
}

impl Dispatch<zxdg_output_v1::ZxdgOutputV1, u32> for MiniClient {
    fn event(
        state: &mut Self,
        _proxy: &zxdg_output_v1::ZxdgOutputV1,
        event: zxdg_output_v1::Event,
        id: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let entry = state.observed.entry(*id).or_default();
        match event {
            zxdg_output_v1::Event::LogicalPosition { x, y } => entry.xdg_pos = Some((x, y)),
            zxdg_output_v1::Event::LogicalSize { width, height } => {
                entry.xdg_size = Some((width, height));
            },
            _ => {},
        }
    }
}

fn roundtrip(
    display: &mut Display<MiniServer>,
    server: &mut MiniServer,
    conn: &Connection,
    queue: &mut EventQueue<MiniClient>,
    client: &mut MiniClient,
) {
    let done = Arc::new(AtomicBool::new(false));
    let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
    conn.flush().unwrap();
    display.dispatch_clients(server).unwrap();
    display.flush_clients().unwrap();
    while !done.load(Ordering::Acquire) {
        queue.blocking_dispatch(client).unwrap();
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xwayland_compositor_outputs_and_surface_scale_wire() {
    let mut display: Display<MiniServer> = Display::new().unwrap();
    let mut dh = display.handle();
    let mut server = MiniServer {
        compositor_state: CompositorState::new::<MiniServer>(&dh),
        _output_manager_state: OutputManagerState::new_with_xdg_output::<MiniServer>(&dh),
        outputs: HashMap::new(),
        last_commit: None,
    };

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    dh.insert_client(server_sock, Arc::new(TestClientState::default()))
        .unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let mut queue: EventQueue<MiniClient> = conn.new_event_queue();
    let qh = queue.handle();
    let _registry = conn.display().get_registry(&qh, ());
    let mut client = MiniClient::default();

    // Advertise two real outputs (including fractional scale) through
    // `create_or_update_output` — must NOT inflate dimensions by 3x.
    let out_1 = OutputInfo {
        id: 1,
        model: "Laptop".to_string(),
        make: "Vendor".to_string(),
        location: (0, 0).into(),
        physical_size: (300, 190).into(),
        subpixel: SerSubpixel::HorizontalRgb,
        transform: SerTransform::Normal,
        scale_factor: 1,
        mode: SerMode {
            dimensions: (1920, 1200).into(),
            refresh_rate: 60000,
            current: true,
            preferred: true,
        },
        logical_position: Some((0, 0).into()),
        logical_size: Some((1920, 1200).into()),
        name: Some("eDP-1".to_string()),
        description: None,
    };
    let out_2 = OutputInfo {
        id: 2,
        model: "External4K".to_string(),
        make: "Vendor".to_string(),
        location: (0, 0).into(),
        physical_size: (600, 340).into(),
        subpixel: SerSubpixel::HorizontalRgb,
        transform: SerTransform::Normal,
        scale_factor: 2,
        mode: SerMode {
            dimensions: (3840, 2160).into(),
            refresh_rate: 60000,
            current: true,
            preferred: true,
        },
        logical_position: Some((1920, 0).into()),
        logical_size: Some((2560, 1440).into()),
        name: Some("DP-1".to_string()),
        description: None,
    };
    let o1 = create_or_update_output::<MiniServer>(&mut server.outputs, &dh, out_1);
    let o2 = create_or_update_output::<MiniServer>(&mut server.outputs, &dh, out_2);
    assert_eq!(output_logical_rect(&o1), Some(rect(0, 0, 1920, 1200)));
    assert_eq!(output_logical_rect(&o2), Some(rect(1920, 0, 2560, 1440)));

    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

    assert!(client.xdg_output_manager.is_some());
    let by_name: HashMap<String, &ObservedOutput> = client
        .observed
        .values()
        .map(|o| (o.name.clone().expect("wl_output.name"), o))
        .collect();
    assert_eq!(by_name["1_eDP-1"].mode, Some((1920, 1200)));
    assert_eq!(by_name["1_eDP-1"].physical, Some((300, 190)));
    assert_eq!(by_name["1_eDP-1"].scale, Some(1));
    assert_eq!(by_name["1_eDP-1"].xdg_pos, Some((0, 0)));
    assert_eq!(by_name["1_eDP-1"].xdg_size, Some((1920, 1200)));

    assert_eq!(by_name["2_DP-1"].mode, Some((3840, 2160)));
    assert_eq!(by_name["2_DP-1"].physical, Some((600, 340)));
    assert_eq!(by_name["2_DP-1"].scale, Some(2));
    assert_eq!(by_name["2_DP-1"].xdg_pos, Some((1920, 0)));
    assert_eq!(by_name["2_DP-1"].xdg_size, Some((2560, 1440)));

    // Verify `XWaylandSurface::sync_buffer_scale_and_transform` clamps
    // invalid scales and safely queues state while `local_surface` is None.
    let mut pre_surface = XWaylandSurface::default();
    assert!(!pre_surface.has_client_surface());
    pre_surface.sync_buffer_scale_and_transform(0, SctkTransform::_90);
    assert_eq!(pre_surface.buffer_scale, 1);
    assert_eq!(pre_surface.buffer_transform, SctkTransform::_90);
    pre_surface.sync_buffer_scale_and_transform(2, SctkTransform::_180);
    assert_eq!(pre_surface.buffer_scale, 2);
    assert_eq!(pre_surface.buffer_transform, SctkTransform::_180);

    // Verify real wire transmission of scale + transform when a client
    // surface exists.
    let wl_surface = client.compositor.as_ref().unwrap().create_surface(&qh, ());
    wl_surface.set_buffer_scale(pre_surface.buffer_scale);
    wl_surface.set_buffer_transform(pre_surface.buffer_transform);
    wl_surface.commit();
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert_eq!(server.last_commit, Some((2, SmithayWlTransform::_180)));
}
