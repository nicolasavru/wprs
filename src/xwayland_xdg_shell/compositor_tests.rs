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
use crate::serialization::geometry::Rectangle as SerRect;
use crate::serialization::wayland::Mode as SerMode;
use crate::serialization::wayland::RectangleKind;
use crate::serialization::wayland::RegionRect;
use crate::serialization::wayland::Subpixel as SerSubpixel;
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
    use smithay::input::SeatHandler;
    use smithay::input::SeatState;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
    use smithay_client_toolkit::reexports::client::protocol::wl_keyboard;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat;

    struct SeatTestServer {
        compositor_state: CompositorState,
        seat_state: SeatState<Self>,
    }

    impl CompositorHandler for SeatTestServer {
        fn compositor_state(&mut self) -> &mut CompositorState {
            &mut self.compositor_state
        }

        fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
            &client
                .get_data::<TestClientState>()
                .unwrap()
                .compositor_state
        }

        fn commit(&mut self, _surface: &WlSurface) {}
    }

    impl PointerConstraintsHandler for SeatTestServer {}

    impl SeatHandler for SeatTestServer {
        type KeyboardFocus = ServerWlSurface;
        type PointerFocus = ServerWlSurface;
        type TouchFocus = ServerWlSurface;

        fn seat_state(&mut self) -> &mut SeatState<Self> {
            &mut self.seat_state
        }
    }

    smithay::delegate_dispatch2!(SeatTestServer);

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

    let do_roundtrip = |display: &mut Display<SeatTestServer>,
                        state: &mut SeatTestServer,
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

    let mut display: Display<SeatTestServer> = Display::new().unwrap();
    let compositor_state = CompositorState::new::<SeatTestServer>(&display.handle());
    let (seat_state, _seat) = init_default_seat::<SeatTestServer>(&display.handle()).unwrap();
    let mut state = SeatTestServer {
        compositor_state,
        seat_state,
    };

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(server_sock, Arc::new(TestClientState::default()))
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
    use smithay::input::SeatHandler;
    use smithay::input::SeatState;
    use smithay::input::dnd::DndGrabHandler;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
    use smithay::wayland::selection::SelectionHandler;
    use smithay::wayland::selection::data_device::DataDeviceHandler;
    use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
    use smithay::wayland::shell::xdg::PopupSurface;
    use smithay::wayland::shell::xdg::PositionerState;
    use smithay::wayland::shell::xdg::ToplevelSurface;
    use smithay::wayland::shell::xdg::XdgShellHandler;
    use smithay::wayland::shell::xdg::XdgShellState;
    use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
    use smithay_client_toolkit::reexports::client::protocol::wl_region::WlRegion as ClientWlRegion;

    struct MinimalOuterHost {
        compositor_state: CompositorState,
        shm_state: ShmState,
        seat_state: SeatState<Self>,
        xdg_shell_state: XdgShellState,
        data_device_state: DataDeviceState,
    }

    impl CompositorHandler for MinimalOuterHost {
        fn compositor_state(&mut self) -> &mut CompositorState {
            &mut self.compositor_state
        }

        fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
            &client
                .get_data::<TestClientState>()
                .unwrap()
                .compositor_state
        }

        fn commit(&mut self, _surface: &WlSurface) {}
    }

    impl BufferHandler for MinimalOuterHost {
        fn buffer_destroyed(&mut self, _buffer: &WlBuffer) {}
    }

    impl ShmHandler for MinimalOuterHost {
        fn shm_state(&self) -> &ShmState {
            &self.shm_state
        }
    }

    impl SeatHandler for MinimalOuterHost {
        type KeyboardFocus = ServerWlSurface;
        type PointerFocus = ServerWlSurface;
        type TouchFocus = ServerWlSurface;

        fn seat_state(&mut self) -> &mut SeatState<Self> {
            &mut self.seat_state
        }
    }

    impl XdgShellHandler for MinimalOuterHost {
        fn xdg_shell_state(&mut self) -> &mut XdgShellState {
            &mut self.xdg_shell_state
        }

        fn new_toplevel(&mut self, _surface: ToplevelSurface) {}

        fn new_popup(&mut self, _surface: PopupSurface, _positioner: PositionerState) {}

        fn grab(
            &mut self,
            _surface: PopupSurface,
            _seat: smithay::reexports::wayland_server::protocol::wl_seat::WlSeat,
            _serial: smithay::utils::Serial,
        ) {
        }

        fn reposition_request(
            &mut self,
            _surface: PopupSurface,
            _positioner: PositionerState,
            _token: u32,
        ) {
        }
    }

    impl SelectionHandler for MinimalOuterHost {
        type SelectionUserData = ();
    }

    impl DndGrabHandler for MinimalOuterHost {}
    impl WaylandDndGrabHandler for MinimalOuterHost {}

    impl DataDeviceHandler for MinimalOuterHost {
        fn data_device_state(&mut self) -> &mut DataDeviceState {
            &mut self.data_device_state
        }
    }

    impl PointerConstraintsHandler for MinimalOuterHost {}
    smithay::delegate_dispatch2!(MinimalOuterHost);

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

    let (outer_server_sock, outer_client_sock) = UnixStream::pair().unwrap();
    let stop_outer = Arc::new(AtomicBool::new(false));
    let stop_outer_thread = Arc::clone(&stop_outer);
    let outer_thread = std::thread::spawn(move || {
        let mut outer_display: Display<MinimalOuterHost> = Display::new().unwrap();
        let mut dh = outer_display.handle();
        let mut host = MinimalOuterHost {
            compositor_state: CompositorState::new::<MinimalOuterHost>(&dh),
            shm_state: ShmState::new::<MinimalOuterHost>(&dh, Vec::new()),
            seat_state: SeatState::new(),
            xdg_shell_state: XdgShellState::new::<MinimalOuterHost>(&dh),
            data_device_state: DataDeviceState::new::<MinimalOuterHost>(&dh),
        };
        dh.insert_client(outer_server_sock, Arc::new(TestClientState::default()))
            .unwrap();
        while !stop_outer_thread.load(Ordering::Acquire) {
            let _ = outer_display.dispatch_clients(&mut host);
            let _ = outer_display.flush_clients();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let _ = outer_display.dispatch_clients(&mut host);
    });

    let outer_conn = Connection::from_socket(outer_client_sock).unwrap();
    let (globals, event_queue) = registry_queue_init::<WprsState>(&outer_conn).unwrap();
    let mut display: Display<WprsState> = Display::new().unwrap();
    let event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
    let mut state = WprsState::new_for_test(
        display.handle(),
        globals,
        event_queue.handle(),
        outer_conn,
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
    let registry = conn.display().get_registry(&qh, ());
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

    drop((surf, comp, registry, client, qh, queue, conn));
    let _ = display.dispatch_clients(&mut state);
    drop((state, event_queue));
    stop_outer.store(true, Ordering::Release);
    outer_thread.join().unwrap();
}
