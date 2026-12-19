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
use crate::types::Mode as SerMode;
use crate::types::Rectangle as SerRect;
use crate::types::RectangleKind;
use crate::types::RegionRect;
use crate::types::Subpixel as SerSubpixel;
use crate::xwayland_xdg_shell::normalize_surface_opaque_region;
use crate::xwayland_xdg_shell::resolve_surface_input_region;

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

#[test]
fn test_format_xwayland_spawn_error() {
    let addr_in_use = io::Error::new(
        io::ErrorKind::AddrInUse,
        "Could not find a free socket for the XServer.",
    );
    let msg_display = format_xwayland_spawn_error(Some(100), &addr_in_use);
    assert!(msg_display.contains(":100"), "message: {msg_display}");
    assert!(
        msg_display.contains("/tmp/.X11-unix/X100"),
        "message: {msg_display}"
    );
    assert!(
        msg_display.contains("/tmp/.X100-lock"),
        "message: {msg_display}"
    );
    assert!(msg_display.contains("stale"), "message: {msg_display}");
    assert!(
        msg_display.contains("--display") && msg_display.contains("--xwayland-display"),
        "message: {msg_display}"
    );

    let msg_auto_in_use = format_xwayland_spawn_error(None, &addr_in_use);
    assert!(
        msg_auto_in_use.contains("no free X11 display socket"),
        "message: {msg_auto_in_use}"
    );
    assert!(
        msg_auto_in_use.contains("--display") && msg_auto_in_use.contains("--xwayland-display"),
        "message: {msg_auto_in_use}"
    );

    let not_found = io::Error::new(io::ErrorKind::NotFound, "No such file or directory");
    let msg_other_display = format_xwayland_spawn_error(Some(105), &not_found);
    assert!(
        msg_other_display.contains(":105")
            && msg_other_display.contains("No such file or directory"),
        "message: {msg_other_display}"
    );
    assert!(
        !msg_other_display.contains("already in use"),
        "message: {msg_other_display}"
    );

    let perm_denied = io::Error::new(io::ErrorKind::PermissionDenied, "Permission denied");
    let msg_other_none = format_xwayland_spawn_error(None, &perm_denied);
    assert!(
        msg_other_none.contains("Failed to start Xwayland:")
            && msg_other_none.contains("Permission denied"),
        "message: {msg_other_none}"
    );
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

#[test]
#[cfg_attr(miri, ignore)]
fn test_surface_destruction_hook_removes_entry_wire() {
    use std::sync::atomic::AtomicUsize;

    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;

    struct HookServer {
        compositor_state: CompositorState,
        tracked: HashSet<ObjectId>,
        destroyed_count: Arc<AtomicUsize>,
    }

    impl CompositorHandler for HookServer {
        fn compositor_state(&mut self) -> &mut CompositorState {
            &mut self.compositor_state
        }

        fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
            &client
                .get_data::<TestClientState>()
                .unwrap()
                .compositor_state
        }

        fn new_surface(&mut self, surface: &ServerWlSurface) {
            self.tracked.insert(surface.id());
            compositor::add_destruction_hook(surface, |state: &mut Self, surface| {
                state.tracked.remove(&surface.id());
                state.destroyed_count.fetch_add(1, Ordering::Relaxed);
            });
        }

        fn commit(&mut self, _surface: &ServerWlSurface) {}
    }

    smithay::delegate_dispatch2!(HookServer);

    let mut display: Display<HookServer> = Display::new().unwrap();
    let mut dh = display.handle();
    let destroyed_count = Arc::new(AtomicUsize::new(0));
    let mut server = HookServer {
        compositor_state: CompositorState::new::<HookServer>(&dh),
        tracked: HashSet::new(),
        destroyed_count: Arc::clone(&destroyed_count),
    };

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    dh.insert_client(server_sock, Arc::new(TestClientState::default()))
        .unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let mut queue: EventQueue<MiniClient> = conn.new_event_queue();
    let qh = queue.handle();
    let _registry = conn.display().get_registry(&qh, ());
    let mut client = MiniClient::default();

    let do_roundtrip = |display: &mut Display<HookServer>,
                        server: &mut HookServer,
                        conn: &Connection,
                        queue: &mut EventQueue<MiniClient>,
                        client: &mut MiniClient| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            queue.blocking_dispatch(client).unwrap();
        }
    };

    do_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let wl_surface = client.compositor.as_ref().unwrap().create_surface(&qh, ());
    wl_surface.commit();
    do_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert_eq!(server.tracked.len(), 1);
    assert_eq!(destroyed_count.load(Ordering::Relaxed), 0);

    wl_surface.destroy();
    do_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert!(server.tracked.is_empty());
    assert_eq!(destroyed_count.load(Ordering::Relaxed), 1);
}

#[test]
fn test_select_x11_parent_id_priority_and_edge_cases() {
    let win_a = ParentCandidate {
        id: 1u32,
        x11_window_id: 101,
        pid: Some(1000),
        geometry: rect(560, 240, 800, 600),
        role: CandidateRole::Toplevel,
    };
    let win_b_same_pos_other_app = ParentCandidate {
        id: 2u32,
        x11_window_id: 102,
        pid: Some(2000),
        geometry: rect(560, 240, 800, 600),
        role: CandidateRole::Toplevel,
    };
    let win_a2_monitor2 = ParentCandidate {
        id: 3u32,
        x11_window_id: 103,
        pid: Some(1000),
        geometry: rect(2800, 420, 800, 600),
        role: CandidateRole::Toplevel,
    };
    let popup_a = ParentCandidate {
        id: 4u32,
        x11_window_id: 104,
        pid: Some(1000),
        geometry: rect(700, 350, 200, 180),
        role: CandidateRole::Popup,
    };
    let candidates = [win_a, win_b_same_pos_other_app, win_a2_monitor2, popup_a];

    // 1. Explicit WM_TRANSIENT_FOR always wins (unless self).
    assert_eq!(
        select_x11_parent_id(
            99,
            Some(101),
            Some(1000),
            rect(2900, 500, 150, 100),
            Some(3),
            Some(2),
            &candidates,
        ),
        Some(1)
    );
    // Self-transient does not return self.
    assert_eq!(
        select_x11_parent_id(
            1,
            Some(101),
            Some(1000),
            rect(600, 300, 150, 100),
            Some(2),
            Some(1),
            &candidates,
        ),
        Some(4)
    );
    // Unmapped/roleless WM_TRANSIENT_FOR (unknown window id) falls back cleanly.
    assert_eq!(
        select_x11_parent_id(
            99,
            Some(9999),
            Some(2000),
            rect(620, 310, 150, 100),
            Some(2),
            Some(1),
            &candidates,
        ),
        Some(2)
    );

    // 2. Stale pointer on another app (PID 2000) must NOT steal a menu
    // spawned by PID 1000: falls back to keyboard focus / PID match.
    assert_eq!(
        select_x11_parent_id(
            99,
            None,
            Some(1000),
            rect(620, 310, 150, 100),
            Some(2),
            Some(1),
            &candidates,
        ),
        Some(1)
    );
    assert_eq!(
        select_x11_parent_id(
            99,
            None,
            Some(1000),
            rect(2850, 480, 150, 100),
            Some(2),
            Some(2),
            &candidates,
        ),
        Some(3)
    );

    // 3. Keyboard-triggered context menu on monitor 1 (win_a) while pointer
    // hovers a second window of the SAME PID on monitor 2 (win_a2_monitor2):
    // proximity check picks win_a instead of monitor 2!
    assert_eq!(
        select_x11_parent_id(
            99,
            None,
            Some(1000),
            rect(620, 310, 150, 100),
            Some(3),
            Some(1),
            &candidates,
        ),
        Some(1)
    );

    // 4. Popup mapped at (0, 0) before initial ConfigureNotify still picks
    // the focused same-PID window (last_pointer first).
    assert_eq!(
        select_x11_parent_id(
            99,
            None,
            Some(1000),
            rect(0, 0, 150, 100),
            Some(3),
            Some(1),
            &candidates,
        ),
        Some(3)
    );

    // 5. Nested submenu spawned while pointer is inside `popup_a` parents
    // to `popup_a` rather than the toplevel behind it.
    assert_eq!(
        select_x11_parent_id(
            99,
            None,
            Some(1000),
            rect(895, 380, 140, 120),
            Some(4),
            Some(1),
            &candidates,
        ),
        Some(4)
    );

    // 6. PID-less client (e.g. forwarded X11 app without _NET_WM_PID) uses
    // live pointer/keyboard focus, then geometry fallback.
    assert_eq!(
        select_x11_parent_id(
            99,
            None,
            None,
            rect(600, 300, 100, 80),
            Some(2),
            Some(1),
            &candidates,
        ),
        Some(2)
    );
    assert_eq!(
        select_x11_parent_id(
            99,
            None,
            None,
            rect(2850, 480, 100, 80),
            None,
            None,
            &candidates,
        ),
        Some(3)
    );

    // 7. Strict PID isolation (XWS-3): a child with a known PID and NO matching
    // same-PID candidate must return None instead of attaching to another app.
    assert_eq!(
        select_x11_parent_id(
            99,
            None,
            Some(9999),
            rect(600, 300, 100, 80),
            Some(2),
            Some(1),
            &candidates,
        ),
        None
    );
}

#[test]
fn test_normalize_output_origin_desktop_bounds_and_resource_manager_merge() {
    assert_eq!(normalize_output_origin(std::iter::empty()), (0, 0));
    assert_eq!(normalize_output_origin([(-1920, 0), (0, 0)]), (-1920, 0));
    assert_eq!(normalize_output_origin([(1920, 0)]), (1920, 0));
    assert_eq!(
        normalize_output_origin([(100, -200), (300, 50)]),
        (100, -200)
    );

    assert_eq!(desktop_bounding_size(&[]), None);
    let dual = [(1, rect(0, 0, 1920, 1080)), (2, rect(1920, 0, 2560, 1440))];
    assert_eq!(desktop_bounding_size(&dual), Some((4480, 1440)));

    let merged = crate::xwayland_xdg_shell::xsettings::merge_resource_manager(
        "! comment\nXTerm*background:\tblack\nXft.dpi:\t96\nXft.dpi:\t144\n",
        &[
            ("Xft.dpi", "120"),
            ("Xft.hintstyle", "hintslight\ninjected"),
        ],
    );
    assert_eq!(
        merged,
        "! comment\nXTerm*background:\tblack\nXft.dpi:\t120\nXft.hintstyle:\thintslightinjected\n"
    );
}

#[test]
fn test_would_create_parent_cycle() {
    // Chain: 4 -> 3 -> 2 -> 1 -> None; sibling: 5 -> 1 -> None.
    let parents: HashMap<u32, u32> = HashMap::from([(2, 1), (3, 2), (4, 3), (5, 1)]);
    let parent_of = |id: &u32| parents.get(id);

    // Self-parenting is always a cycle.
    assert!(would_create_parent_cycle(&1, &1, parent_of));
    assert!(would_create_parent_cycle(&4, &4, parent_of));

    // Ancestor -> descendant links create cycles at any depth.
    assert!(would_create_parent_cycle(&1, &2, parent_of));
    assert!(would_create_parent_cycle(&1, &4, parent_of));
    assert!(would_create_parent_cycle(&2, &4, parent_of));
    assert!(would_create_parent_cycle(&1, &5, parent_of));

    // Acyclic attachments (sibling, deeper child, new leaf) are allowed.
    assert!(!would_create_parent_cycle(&5, &4, parent_of));
    assert!(!would_create_parent_cycle(&4, &5, parent_of));
    assert!(!would_create_parent_cycle(&99, &4, parent_of));
    assert!(!would_create_parent_cycle(&99, &1, parent_of));

    // Pre-existing cycle in candidate's chain hits the depth bound and is
    // rejected safely rather than looping forever.
    let cyclic: HashMap<u32, u32> = HashMap::from([(10, 11), (11, 10)]);
    assert!(would_create_parent_cycle(&99, &10, |id| cyclic.get(id)));

    // Chain deeper than the 64-hop bound is also treated as unsafe.
    let deep: HashMap<u32, u32> = (1..=70).map(|i| (i + 1, i)).collect();
    assert!(would_create_parent_cycle(&999, &71, |id| deep.get(id)));
}

#[cfg(not(miri))]
#[test]
fn test_xwayland_compositor_initial_keyboard_repeat_info_wire() {
    use calloop::EventLoop;
    use smithay_client_toolkit::reexports::client::protocol::wl_keyboard;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat;

    #[derive(Default)]
    struct RepeatInfoClient {
        seat: Option<wl_seat::WlSeat>,
        keyboard: Option<wl_keyboard::WlKeyboard>,
        repeat_infos: Vec<(i32, i32)>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for RepeatInfoClient {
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
                && interface == "wl_seat"
            {
                state.seat =
                    Some(registry.bind::<wl_seat::WlSeat, _, _>(name, version.min(9), qh, ()));
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for RepeatInfoClient {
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

    impl Dispatch<wl_seat::WlSeat, ()> for RepeatInfoClient {
        fn event(
            state: &mut Self,
            seat: &wl_seat::WlSeat,
            event: wl_seat::Event,
            _data: &(),
            _conn: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(caps),
            } = event
                && caps.contains(wl_seat::Capability::Keyboard)
                && state.keyboard.is_none()
            {
                state.keyboard = Some(seat.get_keyboard(qh, ()));
            }
        }
    }

    impl Dispatch<wl_keyboard::WlKeyboard, ()> for RepeatInfoClient {
        fn event(
            state: &mut Self,
            _proxy: &wl_keyboard::WlKeyboard,
            event: wl_keyboard::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let wl_keyboard::Event::RepeatInfo { rate, delay } = event {
                state.repeat_infos.push((rate, delay));
            }
        }
    }

    let do_roundtrip = |display: &mut Display<WprsState>,
                        state: &mut WprsState,
                        conn: &Connection,
                        queue: &mut EventQueue<RepeatInfoClient>,
                        client: &mut RepeatInfoClient| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            queue.blocking_dispatch(client).unwrap();
        }
    };

    let mut display: Display<WprsState> = Display::new().unwrap();
    let event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
    let mut state = WprsState::new_detached_for_test(
        display.handle(),
        event_loop.handle(),
        DecorationBehavior::Auto,
    )
    .unwrap();

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(server_sock, Arc::new(TestXWaylandClientData::default()))
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut queue: EventQueue<RepeatInfoClient> = conn.new_event_queue();
    let qh = queue.handle();
    let _registry = conn.display().get_registry(&qh, ());
    let mut client = RepeatInfoClient::default();

    // Roundtrip 1 binds `wl_seat`; roundtrip 2 receives keyboard capability and
    // calls `get_keyboard`; roundtrip 3 delivers initial `repeat_info`.
    do_roundtrip(&mut display, &mut state, &conn, &mut queue, &mut client);
    do_roundtrip(&mut display, &mut state, &conn, &mut queue, &mut client);
    assert!(client.keyboard.is_some());
    do_roundtrip(&mut display, &mut state, &conn, &mut queue, &mut client);

    assert_eq!(client.repeat_infos, vec![(25, 600)]);
}

#[test]
fn test_resolve_surface_input_region_and_normalize_opaque_region() {
    let rect_a = SerRegion::from_rects([RegionRect {
        kind: RectangleKind::Add,
        rect: SerRect::new(10, 20, 100, 50),
    }]);
    let rect_b = SerRegion::from_rects([RegionRect {
        kind: RectangleKind::Add,
        rect: SerRect::new(5, 5, 40, 30),
    }]);
    let empty = SerRegion::new();
    let subtract_only = SerRegion::from_rects([RegionRect {
        kind: RectangleKind::Subtract,
        rect: SerRect::new(0, 0, 50, 50),
    }]);
    let zero_area_add = SerRegion::from_rects([RegionRect {
        kind: RectangleKind::Add,
        rect: SerRect::new(0, 0, 0, 50),
    }]);

    // Infinite `None` vs explicit empty click-through `Some(empty)` remain distinct.
    assert_eq!(resolve_surface_input_region(None, None, false), None);
    assert_eq!(
        resolve_surface_input_region(Some(empty.clone()), None, false),
        Some(empty.clone())
    );
    assert_eq!(
        resolve_surface_input_region(Some(rect_a.clone()), None, false),
        Some(rect_a.clone())
    );

    // Active X11 SHAPE input region takes precedence over inner input region.
    assert_eq!(
        resolve_surface_input_region(Some(rect_a.clone()), Some(rect_b.clone()), false),
        Some(rect_b.clone())
    );
    assert_eq!(
        resolve_surface_input_region(None, Some(empty.clone()), false),
        Some(empty.clone())
    );

    // X11 DnD icons always resolve to an empty click-through region.
    assert_eq!(
        resolve_surface_input_region(None, None, true),
        Some(empty.clone())
    );
    assert_eq!(
        resolve_surface_input_region(Some(rect_a.clone()), Some(rect_b), true),
        Some(empty.clone())
    );

    // Opaque regions without positive-area `Add` rectangles collapse to `None`,
    // and any active X11 bounding shape clears opaque region to `None`.
    assert_eq!(normalize_surface_opaque_region(None, false), None);
    assert_eq!(normalize_surface_opaque_region(Some(empty), false), None);
    assert_eq!(
        normalize_surface_opaque_region(Some(subtract_only), false),
        None
    );
    assert_eq!(
        normalize_surface_opaque_region(Some(zero_area_add), false),
        None
    );
    assert_eq!(
        normalize_surface_opaque_region(Some(rect_a.clone()), false),
        Some(rect_a.clone())
    );
    assert_eq!(normalize_surface_opaque_region(Some(rect_a), true), None);
}

#[cfg(not(miri))]
#[test]
fn test_commit_inner_tracks_input_and_opaque_regions_wire() {
    use calloop::EventLoop;
    use smithay_client_toolkit::reexports::client::protocol::wl_region::WlRegion as ClientWlRegion;

    #[derive(Default)]
    struct RegionClient {
        compositor: Option<WlCompositor>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for RegionClient {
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
                && interface == "wl_compositor"
            {
                state.compositor =
                    Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for RegionClient {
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

    impl Dispatch<WlCompositor, ()> for RegionClient {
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

    impl Dispatch<ClientWlSurface, ()> for RegionClient {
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

    impl Dispatch<ClientWlRegion, ()> for RegionClient {
        fn event(
            _state: &mut Self,
            _proxy: &ClientWlRegion,
            _event: <ClientWlRegion as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    let do_roundtrip = |display: &mut Display<WprsState>,
                        state: &mut WprsState,
                        conn: &Connection,
                        queue: &mut EventQueue<RegionClient>,
                        client: &mut RegionClient| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            queue.blocking_dispatch(client).unwrap();
        }
    };

    let mut display: Display<WprsState> = Display::new().unwrap();
    let event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
    let mut state = WprsState::new_detached_for_test(
        display.handle(),
        event_loop.handle(),
        DecorationBehavior::Auto,
    )
    .unwrap();

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(server_sock, Arc::new(TestXWaylandClientData::default()))
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut queue: EventQueue<RegionClient> = conn.new_event_queue();
    let qh = queue.handle();
    let _registry = conn.display().get_registry(&qh, ());
    let mut client = RegionClient::default();

    do_roundtrip(&mut display, &mut state, &conn, &mut queue, &mut client);
    let comp = client.compositor.clone().unwrap();
    let surf = comp.create_surface(&qh, ());

    // 1. Commit custom input + opaque regions with add + subtract ops.
    let in_reg = comp.create_region(&qh, ());
    in_reg.add(10, 20, 100, 60);
    in_reg.subtract(20, 30, 10, 10);
    let op_reg = comp.create_region(&qh, ());
    op_reg.add(0, 0, 80, 40);
    surf.set_input_region(Some(&in_reg));
    surf.set_opaque_region(Some(&op_reg));
    in_reg.destroy();
    op_reg.destroy();
    surf.commit();
    do_roundtrip(&mut display, &mut state, &conn, &mut queue, &mut client);

    assert_eq!(state.surfaces.len(), 1);
    let tracked = state.surfaces.values().next().unwrap();
    assert_eq!(
        tracked.input_region,
        Some(SerRegion::from_rects([
            RegionRect {
                kind: RectangleKind::Add,
                rect: SerRect::new(10, 20, 100, 60),
            },
            RegionRect {
                kind: RectangleKind::Subtract,
                rect: SerRect::new(20, 30, 10, 10),
            },
        ]))
    );
    assert_eq!(
        tracked.opaque_region,
        Some(SerRegion::from_rects([RegionRect {
            kind: RectangleKind::Add,
            rect: SerRect::new(0, 0, 80, 40),
        }]))
    );

    // 2. Empty `input_region` stays `Some(empty)` (click-through) while empty
    //    `opaque_region` collapses to `None`.
    let empty_in = comp.create_region(&qh, ());
    let empty_op = comp.create_region(&qh, ());
    surf.set_input_region(Some(&empty_in));
    surf.set_opaque_region(Some(&empty_op));
    empty_in.destroy();
    empty_op.destroy();
    surf.commit();
    do_roundtrip(&mut display, &mut state, &conn, &mut queue, &mut client);

    let tracked = state.surfaces.values().next().unwrap();
    assert_eq!(tracked.input_region, Some(SerRegion::new()));
    assert_eq!(tracked.opaque_region, None);

    // 3. `set_input_region(None)` restores infinite `None`.
    surf.set_input_region(None);
    surf.commit();
    do_roundtrip(&mut display, &mut state, &conn, &mut queue, &mut client);

    let tracked = state.surfaces.values().next().unwrap();
    assert_eq!(tracked.input_region, None);
    assert_eq!(tracked.opaque_region, None);
}

#[test]
fn test_encode_xauth_cookie_entry_format() {
    let cookie = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC,
        0xFE,
    ];
    let entry = encode_xauth_cookie_entry(cookie);
    assert_eq!(&entry[0..2], &[0xFF, 0xFF]); // FamilyWild
    assert_eq!(&entry[2..4], &[0x00, 0x00]); // empty address
    assert_eq!(&entry[4..6], &[0x00, 0x00]); // empty display number
    assert_eq!(&entry[6..8], &18u16.to_be_bytes());
    assert_eq!(&entry[8..26], b"MIT-MAGIC-COOKIE-1");
    assert_eq!(&entry[26..28], &16u16.to_be_bytes());
    assert_eq!(&entry[28..44], &cookie);
    assert_eq!(entry.len(), 44);
}

#[test]
#[cfg(not(miri))]
fn test_xauthority_file_mode_0600_cleanup_and_live_xwayland_auth_and_wmname() {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;
    use std::process::Command;
    use std::process::Stdio;
    use std::time::Duration;
    use std::time::Instant;

    use calloop::EventLoop;
    use smithay::reexports::wayland_server::Display;
    use x11rb::connection::Connection;
    use x11rb::protocol::xproto::AtomEnum;
    use x11rb::protocol::xproto::ConnectionExt;
    use x11rb::rust_connection::DefaultStream;
    use x11rb::rust_connection::RustConnection;

    let tmp_dir = std::env::temp_dir().join(format!(
        "wprs-xauth-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let xauth = XauthorityFile::create_in(&tmp_dir).unwrap();
    let auth_path = xauth.path().to_path_buf();
    let cookie = xauth.cookie();
    let mode = std::fs::symlink_metadata(&auth_path)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);
    assert_eq!(
        std::fs::read(&auth_path).unwrap(),
        encode_xauth_cookie_entry(cookie)
    );

    if Command::new("Xwayland")
        .arg("-help")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
    {
        let mut event_loop: EventLoop<WprsState> = EventLoop::try_new().unwrap();
        let mut display: Display<WprsState> = Display::new().unwrap();
        let mut state = WprsState::new_detached_with_xauth(
            display.handle(),
            event_loop.handle(),
            DecorationBehavior::AlwaysDisabled,
            XwaylandOptions {
                display: None,
                env: [] as [(&OsStr, &OsStr); 0],
                listen_fds: Vec::new(),
            },
            Some(xauth),
        )
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while state.compositor_state.x11_display_number.is_none() {
            assert!(Instant::now() < deadline, "Timed out waiting for Xwayland.");
            display.dispatch_clients(&mut state).unwrap();
            event_loop
                .dispatch(Some(Duration::from_millis(10)), &mut state)
                .unwrap();
            display.flush_clients().unwrap();
        }
        let dpy = state.compositor_state.x11_display_number.unwrap();
        let sock_path = format!("/tmp/.X11-unix/X{dpy}");
        let sock_mode = std::fs::symlink_metadata(&sock_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            sock_mode, 0o600,
            "X11 socket {sock_path} must be mode 0600."
        );

        // Authenticated connection succeeds and `_NET_SUPPORTING_WM_CHECK` stays
        // a non-root child window whose `_NET_WM_NAME` is updated to "LG3D" (F14).
        let (conn, screen_num) = connect_x11_display(dpy, Some(cookie)).unwrap();
        let root = conn.setup().roots[screen_num].root;
        let check_atom = conn
            .intern_atom(false, b"_NET_SUPPORTING_WM_CHECK")
            .unwrap()
            .reply()
            .unwrap()
            .atom;
        let name_atom = conn
            .intern_atom(false, b"_NET_WM_NAME")
            .unwrap()
            .reply()
            .unwrap()
            .atom;
        let utf8_atom = conn
            .intern_atom(false, b"UTF8_STRING")
            .unwrap()
            .reply()
            .unwrap()
            .atom;
        let check_win = conn
            .get_property(false, root, check_atom, AtomEnum::WINDOW, 0, 1)
            .unwrap()
            .reply()
            .unwrap()
            .value32()
            .unwrap()
            .next()
            .unwrap();
        assert_ne!(
            check_win, root,
            "_NET_SUPPORTING_WM_CHECK must not be root."
        );
        assert_ne!(check_win, x11rb::NONE);
        let wm_name = conn
            .get_property(false, check_win, name_atom, utf8_atom, 0, 16)
            .unwrap()
            .reply()
            .unwrap()
            .value;
        assert_eq!(wm_name, b"LG3D");
        assert!(
            state.compositor_state.x11_shape_mirror.is_some(),
            "SHAPE mirror must authenticate via Xauthority cookie."
        );
        assert!(
            state.compositor_state.x11_aux.is_some(),
            "Auxiliary X11 connection must authenticate via Xauthority cookie."
        );

        // Add two outputs with a negative-left layout and verify inner
        // normalization to (0, 0) plus `_NET_DESKTOP_GEOMETRY`, `_NET_WORKAREA`,
        // and `RESOURCE_MANAGER` `Xft.dpi`.
        let make_out = |id: u32, x: i32, w: i32, h: i32, scale: i32| OutputInfo {
            id,
            model: "M".to_string(),
            make: "W".to_string(),
            location: (x, 0).into(),
            physical_size: (0, 0).into(),
            subpixel: SerSubpixel::Unknown,
            transform: crate::types::Transform::Normal,
            scale_factor: scale,
            mode: SerMode {
                dimensions: (w, h).into(),
                refresh_rate: 60_000,
                preferred: true,
                current: true,
            },
            logical_position: Some((x, 0).into()),
            logical_size: Some((w / scale, h / scale).into()),
            name: Some(format!("OUT-{id}")),
            description: None,
        };
        let o1 = state
            .compositor_state
            .new_output(make_out(1, -1920, 1920, 1080, 1));
        let o2 = state
            .compositor_state
            .new_output(make_out(2, 0, 2560, 1440, 2));
        assert_eq!(o1.current_location(), (0, 0).into());
        assert_eq!(o2.current_location(), (1920, 0).into());
        state.sync_x11_outputs_metadata();
        let geom_atom = conn
            .intern_atom(false, b"_NET_DESKTOP_GEOMETRY")
            .unwrap()
            .reply()
            .unwrap()
            .atom;
        let work_atom = conn
            .intern_atom(false, b"_NET_WORKAREA")
            .unwrap()
            .reply()
            .unwrap()
            .atom;
        let geom: Vec<u32> = conn
            .get_property(false, root, geom_atom, AtomEnum::CARDINAL, 0, 4)
            .unwrap()
            .reply()
            .unwrap()
            .value32()
            .unwrap()
            .collect();
        let work: Vec<u32> = conn
            .get_property(false, root, work_atom, AtomEnum::CARDINAL, 0, 4)
            .unwrap()
            .reply()
            .unwrap()
            .value32()
            .unwrap()
            .collect();
        assert_eq!(geom, vec![3200, 1080]);
        assert_eq!(work, vec![0, 0, 3200, 1080]);
        let rm_bytes = conn
            .get_property(
                false,
                root,
                AtomEnum::RESOURCE_MANAGER,
                AtomEnum::STRING,
                0,
                4096,
            )
            .unwrap()
            .reply()
            .unwrap()
            .value;
        let rm_str = String::from_utf8_lossy(&rm_bytes);
        // Without outer `wp_viewporter`, `xwayland_client_scale` stays `1.0` so
        // X11 clients are not double-scaled by the host compositor.
        assert!(
            rm_str.contains("Xft.dpi:\t96\n"),
            "RESOURCE_MANAGER={rm_str:?}"
        );

        // Once compositor-side `client_scale = 2.0` is active, both root
        // geometry metadata and `Xft.dpi` reflect `2.0x`.
        state.compositor_state.xwayland_client_scale = 2.0;
        state.sync_x11_outputs_metadata();
        let geom_2x: Vec<u32> = conn
            .get_property(false, root, geom_atom, AtomEnum::CARDINAL, 0, 4)
            .unwrap()
            .reply()
            .unwrap()
            .value32()
            .unwrap()
            .collect();
        let work_2x: Vec<u32> = conn
            .get_property(false, root, work_atom, AtomEnum::CARDINAL, 0, 4)
            .unwrap()
            .reply()
            .unwrap()
            .value32()
            .unwrap()
            .collect();
        assert_eq!(geom_2x, vec![6400, 2160]);
        assert_eq!(work_2x, vec![0, 0, 6400, 2160]);
        let rm_bytes_2x = conn
            .get_property(
                false,
                root,
                AtomEnum::RESOURCE_MANAGER,
                AtomEnum::STRING,
                0,
                4096,
            )
            .unwrap()
            .reply()
            .unwrap()
            .value;
        let rm_str_2x = String::from_utf8_lossy(&rm_bytes_2x);
        assert!(
            rm_str_2x.contains("Xft.dpi:\t192\n"),
            "RESOURCE_MANAGER={rm_str_2x:?}"
        );

        // Unauthenticated connection (empty cookie) is rejected.
        let raw = UnixStream::connect(&sock_path).unwrap();
        let (stream, _) = DefaultStream::from_unix_stream(raw).unwrap();
        assert!(
            RustConnection::connect_to_stream_with_auth_info(stream, 0, Vec::new(), Vec::new())
                .is_err(),
            "Xwayland with -auth must reject unauthenticated client connections."
        );

        drop(conn);
        drop(state);
        drop(event_loop);
    } else {
        drop(xauth);
    }

    assert!(
        !auth_path.exists(),
        "Xauthority file must be deleted on drop."
    );
    let _ = std::fs::remove_dir(&tmp_dir);
}

#[test]
fn test_decode_xauth_cookie_entry_roundtrip_and_malformed_inputs() {
    let cookie = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32,
        0x10,
    ];
    let encoded = encode_xauth_cookie_entry(cookie);
    assert_eq!(decode_xauth_cookie_entry(&encoded).unwrap(), cookie);

    // Skips unrelated auth schemes before finding a valid 16-byte cookie.
    let mut multi = Vec::new();
    multi.extend_from_slice(&0x0100u16.to_be_bytes());
    multi.extend_from_slice(&4u16.to_be_bytes());
    multi.extend_from_slice(b"host");
    multi.extend_from_slice(&1u16.to_be_bytes());
    multi.extend_from_slice(b"0");
    multi.extend_from_slice(&10u16.to_be_bytes());
    multi.extend_from_slice(b"OTHER-AUTH");
    multi.extend_from_slice(&4u16.to_be_bytes());
    multi.extend_from_slice(b"1234");
    multi.extend_from_slice(&encoded);
    assert_eq!(decode_xauth_cookie_entry(&multi).unwrap(), cookie);

    // Empty, truncated, and wrong-length cookies fail cleanly.
    assert!(decode_xauth_cookie_entry(&[]).is_err());
    for trunc_len in 1..encoded.len() {
        assert!(
            decode_xauth_cookie_entry(&encoded[..trunc_len]).is_err(),
            "Expected truncated entry of len {trunc_len} to fail."
        );
    }

    let mut bad_len = Vec::new();
    bad_len.extend_from_slice(&0xFFFFu16.to_be_bytes());
    bad_len.extend_from_slice(&0u16.to_be_bytes());
    bad_len.extend_from_slice(&0u16.to_be_bytes());
    bad_len.extend_from_slice(&(b"MIT-MAGIC-COOKIE-1".len() as u16).to_be_bytes());
    bad_len.extend_from_slice(b"MIT-MAGIC-COOKIE-1");
    bad_len.extend_from_slice(&8u16.to_be_bytes());
    bad_len.extend_from_slice(&[0u8; 8]);
    assert!(decode_xauth_cookie_entry(&bad_len).is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xauthority_from_existing_preserves_file_on_drop() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "wprs-xauth-existing-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let owner = XauthorityFile::create_in(&tmp_dir).unwrap();
    let auth_path = owner.path().to_path_buf();
    let borrowed = XauthorityFile::from_existing(auth_path.clone()).unwrap();
    assert_eq!(borrowed.cookie(), owner.cookie());
    assert_eq!(borrowed.path(), owner.path());

    drop(borrowed);
    assert!(
        auth_path.exists(),
        "Externally loaded XauthorityFile must not unlink the file on drop."
    );

    drop(owner);
    assert!(
        !auth_path.exists(),
        "Owning XauthorityFile must unlink the file on drop."
    );
    let _ = std::fs::remove_dir(&tmp_dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_validate_inherited_listen_fd_checks_range_and_socket_type() {
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixListener;

    for invalid in [-1, 0, 1, 2] {
        assert!(validate_inherited_listen_fd(invalid).is_err());
    }

    let (pipe_r, _pipe_w) = crate::pipe_pump::create_nonblocking_read_pipe().unwrap();
    assert!(
        validate_inherited_listen_fd(pipe_r.as_raw_fd()).is_err(),
        "Pipe descriptor must be rejected as --listenfd."
    );

    let tmp_sock = std::env::temp_dir().join(format!(
        "wprs-listenfd-val-{}-{:?}.sock",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_file(&tmp_sock);
    let listener = UnixListener::bind(&tmp_sock).unwrap();
    assert!(validate_inherited_listen_fd(listener.as_raw_fd()).is_ok());
    drop(listener);
    let _ = std::fs::remove_file(&tmp_sock);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_prebound_xwayland_listenfd_and_external_xauth() {
    use std::ffi::OsStr;
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;
    use std::os::unix::net::UnixStream;
    use std::process::Command;
    use std::process::Stdio;
    use std::time::Duration;
    use std::time::Instant;

    use nix::fcntl::FcntlArg;
    use nix::fcntl::FdFlag;
    use nix::fcntl::fcntl;
    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_server::Display;
    use x11rb::rust_connection::DefaultStream;
    use x11rb::rust_connection::RustConnection;

    if Command::new("Xwayland")
        .arg("-help")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_err()
    {
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!(
        "wprs-prebound-xw-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let owner_xauth = XauthorityFile::create_in(&tmp_dir).unwrap();
    let auth_path = owner_xauth.path().to_path_buf();
    let cookie = owner_xauth.cookie();

    let mut chosen = None;
    for candidate in 500u32..600u32 {
        let lock_path = PathBuf::from(format!("/tmp/.X{candidate}-lock"));
        let Ok(mut lock_file) = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        else {
            continue;
        };
        if writeln!(lock_file, "{:>10}", std::process::id()).is_err() {
            let _ = std::fs::remove_file(&lock_path);
            continue;
        }
        let sock_path = PathBuf::from(format!("/tmp/.X11-unix/X{candidate}"));
        let _ = std::fs::remove_file(&sock_path);
        match UnixListener::bind(&sock_path) {
            Ok(listener) => {
                std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600))
                    .unwrap();
                chosen = Some((candidate, lock_path, sock_path, listener));
                break;
            },
            Err(_) => {
                let _ = std::fs::remove_file(&lock_path);
            },
        }
    }
    let Some((dpy, lock_path, sock_path, listener)) = chosen else {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return;
    };

    // Parent clears FD_CLOEXEC on the prebound listen socket (matching wprsd).
    fcntl(&listener, FcntlArg::F_SETFD(FdFlag::empty())).unwrap();
    let listen_fd = listener.as_raw_fd();

    let borrowed_xauth = XauthorityFile::from_existing(auth_path.clone()).unwrap();
    let mut event_loop: EventLoop<WprsState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsState> = Display::new().unwrap();
    let mut state = WprsState::new_detached_with_xauth(
        display.handle(),
        event_loop.handle(),
        DecorationBehavior::AlwaysDisabled,
        XwaylandOptions {
            display: Some(dpy),
            env: [] as [(&OsStr, &OsStr); 0],
            listen_fds: vec![listen_fd],
        },
        Some(borrowed_xauth),
    )
    .unwrap();
    state.set_xwayland_exit_signal(event_loop.get_signal());

    // Restore FD_CLOEXEC in the parent after child spawn.
    fcntl(&listener, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC)).unwrap();

    let deadline = Instant::now() + Duration::from_secs(10);
    while state.compositor_state.x11_display_number.is_none() {
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for prebound Xwayland."
        );
        display.dispatch_clients(&mut state).unwrap();
        event_loop
            .dispatch(Some(Duration::from_millis(10)), &mut state)
            .unwrap();
        display.flush_clients().unwrap();
    }
    assert_eq!(state.compositor_state.x11_display_number, Some(dpy));

    let (conn, _screen_num) = connect_x11_display(dpy, Some(cookie)).unwrap();
    drop(conn);

    let raw = UnixStream::connect(&sock_path).unwrap();
    let (stream, _) = DefaultStream::from_unix_stream(raw).unwrap();
    assert!(
        RustConnection::connect_to_stream_with_auth_info(stream, 0, Vec::new(), Vec::new())
            .is_err(),
        "Prebound Xwayland with -auth must reject unauthenticated clients."
    );

    drop(state);
    drop(event_loop);
    assert!(
        auth_path.exists(),
        "Externally managed Xauthority file must survive xwayland-xdg-shell teardown."
    );
    drop(listener);
    let _ = std::fs::remove_file(&sock_path);
    let _ = std::fs::remove_file(&lock_path);
    drop(owner_xauth);
    let _ = std::fs::remove_dir(&tmp_dir);
}
