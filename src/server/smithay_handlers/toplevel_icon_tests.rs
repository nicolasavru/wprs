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

use std::io::Write;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::serialization::PriorityReceiver;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::protocol::ProtocolError;
use smithay_client_toolkit::reexports::client::delegate_noop;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool::WlShmPool;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
use smithay_client_toolkit::reexports::protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_v1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_v1::XdgToplevelIconV1;

use crate::client::proto_conv::ToplevelConfigureExt;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::Serializer;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::DEFAULT_TOPLEVEL_ICON_SIZES;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::ToplevelIcon;
use crate::serialization::wayland::ToplevelIconBuffer;
use crate::serialization::wayland::ToplevelIconUpdate;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::ToplevelConfigure;
use crate::serialization::xdg_shell::ToplevelEvent;
use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

#[derive(Default)]
struct IconWireClient {
    registry: Option<wl_registry::WlRegistry>,
    compositor: Option<WlCompositor>,
    shm: Option<wl_shm::WlShm>,
    xdg_wm_base: Option<XdgWmBase>,
    single_pixel_buffer_manager: Option<WpSinglePixelBufferManagerV1>,
    toplevel_icon_global: Option<(u32, u32)>,
    toplevel_icon_manager: Option<XdgToplevelIconManagerV1>,
    toplevel_icon_sizes: Vec<i32>,
    toplevel_icon_done: bool,
}

impl Dispatch<wl_registry::WlRegistry, ()> for IconWireClient {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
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
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "wl_shm" => {
                    state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(registry.bind(name, version.min(5), qh, ()));
                },
                "wp_single_pixel_buffer_manager_v1" => {
                    state.single_pixel_buffer_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                },
                "xdg_toplevel_icon_manager_v1" => {
                    state.toplevel_icon_global = Some((name, version));
                    state.toplevel_icon_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for IconWireClient {
    fn event(
        _: &mut Self,
        _: &wl_callback::WlCallback,
        event: wl_callback::Event,
        done: &Arc<AtomicBool>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) {
            done.store(true, Ordering::Release);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for IconWireClient {
    fn event(
        _: &mut Self,
        proxy: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            proxy.ack_configure(serial);
        }
    }
}

impl Dispatch<XdgToplevelIconManagerV1, ()> for IconWireClient {
    fn event(
        state: &mut Self,
        _: &XdgToplevelIconManagerV1,
        event: xdg_toplevel_icon_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel_icon_manager_v1::Event::IconSize { size } => {
                state.toplevel_icon_sizes.push(size);
            },
            xdg_toplevel_icon_manager_v1::Event::Done => {
                state.toplevel_icon_done = true;
            },
            _ => {},
        }
    }
}

delegate_noop!(IconWireClient: ignore WlCompositor);
delegate_noop!(IconWireClient: ignore ClientWlSurface);
delegate_noop!(IconWireClient: ignore wl_shm::WlShm);
delegate_noop!(IconWireClient: ignore WlShmPool);
delegate_noop!(IconWireClient: ignore WlBuffer);
delegate_noop!(IconWireClient: ignore XdgWmBase);
delegate_noop!(IconWireClient: ignore xdg_toplevel::XdgToplevel);
delegate_noop!(IconWireClient: ignore WpSinglePixelBufferManagerV1);
delegate_noop!(IconWireClient: ignore XdgToplevelIconV1);

struct IconTestHarness {
    display: Display<WprsServerState>,
    event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    conn: Option<Connection>,
    event_queue: Option<EventQueue<IconWireClient>>,
    qh: QueueHandle<IconWireClient>,
    client_data: IconWireClient,
    rx: PriorityReceiver<SendType<Request>>,
    conn_id: u64,
}

impl Drop for IconTestHarness {
    fn drop(&mut self) {
        // Drop client proxies and connection before dispatching server EOF so
        // Smithay releases `WlSurface` self-cycles in `PrivateSurfaceData`.
        drop(std::mem::take(&mut self.client_data));
        self.event_queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl IconTestHarness {
    fn new(connected: bool) -> Self {
        let display: Display<WprsServerState> = Display::new().unwrap();
        let mut dh = display.handle();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let serializer = Serializer::new_test_server();
        let mut state = WprsServerState::new(
            dh.clone(),
            event_loop.handle(),
            serializer,
            false,
            Duration::ZERO,
            false,
            None,
        )
        .unwrap();
        let (conn_id, rx) = if connected {
            let (conn_id, rx) = state.serializer.connect_test_client();
            state.handle_event(
                conn_id,
                RecvType::Connected(crate::serialization::ClientAttachInfo::default()),
            );
            state.handle_event(
                conn_id,
                crate::serialization::RecvType::Object(crate::serialization::Event::Output(
                    crate::serialization::wayland::OutputEvent::SyncComplete,
                )),
            );
            (conn_id, rx)
        } else {
            (0, PriorityReceiver::empty())
        };

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        dh.insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let event_queue: EventQueue<IconWireClient> = conn.new_event_queue();
        let qh = event_queue.handle();
        let registry = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            event_loop,
            state,
            conn: Some(conn),
            event_queue: Some(event_queue),
            qh,
            client_data: IconWireClient {
                registry: Some(registry),
                ..IconWireClient::default()
            },
            rx,
            conn_id,
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn connect_wprsc(&mut self) {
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
        self.state.drain_pending_encode(&mut self.event_loop);
        self.display.flush_clients().unwrap();
    }

    fn disconnect_wprsc(&mut self) {
        let conn_id = self.conn_id;
        self.state.serializer.disconnect_test_client(conn_id);
        self.state.handle_event(conn_id, RecvType::Disconnected);
    }

    fn roundtrip(&mut self) {
        if let Some(err) = self.try_roundtrip() {
            panic!("Wayland protocol error during roundtrip: {err:?}");
        }
        self.state.drain_pending_encode(&mut self.event_loop);
        self.display.flush_clients().unwrap();
    }

    fn try_roundtrip(&mut self) -> Option<ProtocolError> {
        let conn = self.conn.as_ref().expect("connection active");
        let event_queue = self.event_queue.as_mut().expect("event queue active");
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&self.qh, Arc::clone(&done));
        let _ = conn.flush();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            if let Some(err) = conn.protocol_error() {
                return Some(err);
            }
            if let Some(guard) = conn.prepare_read()
                && guard.read().is_err()
            {
                return conn.protocol_error();
            }
            if event_queue.dispatch_pending(&mut self.client_data).is_err() {
                return conn.protocol_error();
            }
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
        }
        conn.protocol_error()
    }

    fn rebind_toplevel_icon_manager(&mut self) {
        if let Some(manager) = self.client_data.toplevel_icon_manager.take() {
            manager.destroy();
        }
        self.client_data.toplevel_icon_sizes.clear();
        self.client_data.toplevel_icon_done = false;
        let (name, version) = self
            .client_data
            .toplevel_icon_global
            .expect("xdg_toplevel_icon_manager_v1 global must be advertised");
        let registry = self
            .client_data
            .registry
            .as_ref()
            .expect("registry must be bound");
        self.client_data.toplevel_icon_manager = Some(
            registry.bind::<XdgToplevelIconManagerV1, _, _>(name, version.min(1), &self.qh, ()),
        );
        self.roundtrip();
    }

    fn server_surface_id(&self, surface: &ClientWlSurface) -> WlSurfaceId {
        let proto_id = surface.id().protocol_id();
        *self
            .state
            .object_map
            .iter()
            .find_map(|(sid, oid)| (oid.protocol_id() == proto_id).then_some(sid))
            .expect("surface must be tracked in object_map")
    }

    fn configure_toplevel(&mut self, sid: WlSurfaceId) {
        let mut cfg = smithay_client_toolkit::shell::xdg::window::WindowConfigure::default();
        cfg.state = smithay_client_toolkit::reexports::csd_frame::WindowState::ACTIVATED;
        self.state.handle_event(
            self.conn_id,
            RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
                ToplevelConfigure::from_sctk_configure(&sid, cfg, 1),
            ))),
        );
        self.roundtrip();
    }

    fn drain_requests(&self) -> Vec<Request> {
        let mut reqs = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let SendType::Object(req) = msg {
                reqs.push(req);
            }
        }
        reqs
    }
}

fn create_test_shm_buffer_with_bytes(
    shm: &wl_shm::WlShm,
    qh: &QueueHandle<IconWireClient>,
    width: i32,
    height: i32,
    stride: i32,
    format: wl_shm::Format,
    bytes: &[u8],
) -> (WlShmPool, WlBuffer) {
    static NEXT_SHM_ID: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_SHM_ID.fetch_add(1, Ordering::Relaxed);
    let shm_path = std::env::temp_dir().join(format!(
        "wprs_icon_shm_test_{}_{seq}.bin",
        std::process::id(),
    ));
    let mut shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    let _ = std::fs::remove_file(&shm_path);
    shm_file.write_all(bytes).unwrap();
    let pool = shm.create_pool(shm_file.as_fd(), bytes.len() as i32, qh, ());
    let buffer = pool.create_buffer(0, width, height, stride, format, qh, ());
    (pool, buffer)
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_toplevel_icon_sizes_and_double_buffered_forwarding_wire() {
    let mut h = IconTestHarness::new(true);
    assert!(h.client_data.toplevel_icon_done);
    assert_eq!(
        h.client_data.toplevel_icon_sizes,
        DEFAULT_TOPLEVEL_ICON_SIZES
            .into_iter()
            .map(|s| s as i32)
            .collect::<Vec<_>>(),
    );

    // Host reports custom preferred sizes; subsequent binds receive them.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::ToplevelIconSizes(vec![24, 48, 24, 0])),
    );
    h.rebind_toplevel_icon_manager();
    assert!(h.client_data.toplevel_icon_done);
    assert_eq!(h.client_data.toplevel_icon_sizes, vec![24, 48]);

    // Host reports empty preferred sizes; subsequent binds receive only `done`.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::ToplevelIconSizes(Vec::new())),
    );
    h.rebind_toplevel_icon_manager();
    assert!(h.client_data.toplevel_icon_done);
    assert!(h.client_data.toplevel_icon_sizes.is_empty());

    // Disconnect clears host sizes and falls back to defaults.
    h.disconnect_wprsc();
    h.rebind_toplevel_icon_manager();
    assert!(h.client_data.toplevel_icon_done);
    assert_eq!(
        h.client_data.toplevel_icon_sizes,
        DEFAULT_TOPLEVEL_ICON_SIZES
            .into_iter()
            .map(|s| s as i32)
            .collect::<Vec<_>>(),
    );
    h.connect_wprsc();
    h.drain_requests();

    // Create a committed, configured toplevel.
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
    let toplevel = xdg_surf.get_toplevel(&h.qh, ());
    surface.commit();
    h.roundtrip();
    let surface_id = h.server_surface_id(&surface);
    h.configure_toplevel(surface_id);
    h.drain_requests();

    // 4x4 ARGB8888 with padded stride (24 bytes/row instead of 16).
    let mut padded_4x4 = Vec::with_capacity(4 * 24);
    let mut expected_4x4 = Vec::with_capacity(4 * 16);
    for row in 0..4u8 {
        for col in 0..4u8 {
            let px = [row * 16 + col, col * 32, row * 48, 0xCC];
            padded_4x4.extend_from_slice(&px);
            expected_4x4.extend_from_slice(&px);
        }
        padded_4x4.extend_from_slice(&[0xEE; 8]);
    }
    let (_pool_a, buf_a) = create_test_shm_buffer_with_bytes(
        &shm,
        &h.qh,
        4,
        4,
        24,
        wl_shm::Format::Argb8888,
        &padded_4x4,
    );

    // 8x8 @ scale 2 XRGB8888: add stale buffer first, then override it and
    // destroy the superseded buffer before destroying the icon.
    let stale_8x8 = vec![0x11u8; 8 * 8 * 4];
    let (_pool_b1, buf_b1) = create_test_shm_buffer_with_bytes(
        &shm,
        &h.qh,
        8,
        8,
        32,
        wl_shm::Format::Xrgb8888,
        &stale_8x8,
    );
    let final_8x8: Vec<u8> = (0..(8 * 8 * 4)).map(|i| (i * 7 + 3) as u8).collect();
    let (_pool_b2, buf_b2) = create_test_shm_buffer_with_bytes(
        &shm,
        &h.qh,
        8,
        8,
        32,
        wl_shm::Format::Xrgb8888,
        &final_8x8,
    );

    let icon = icon_mgr.create_icon(&h.qh, ());
    icon.set_name("org.example.app".to_string());
    icon.add_buffer(&buf_a, 1);
    icon.add_buffer(&buf_b1, 2);
    icon.add_buffer(&buf_b2, 2);
    // Superseded buffer can be destroyed while the icon is still alive.
    buf_b1.destroy();
    icon_mgr.set_icon(&toplevel, Some(&icon));
    // Client may destroy the icon and its remaining buffers immediately after
    // `set_icon`, even before `wl_surface.commit()`.
    icon.destroy();
    buf_a.destroy();
    buf_b2.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "set_icon must remain double-buffered until wl_surface.commit()"
    );

    let expected_icon = ToplevelIcon {
        name: Some("org.example.app".to_string()),
        buffers: vec![
            ToplevelIconBuffer {
                size: 4,
                scale: 1,
                format: BufferFormat::Argb8888,
                data: expected_4x4,
            },
            ToplevelIconBuffer {
                size: 8,
                scale: 2,
                format: BufferFormat::Xrgb8888,
                data: final_8x8,
            },
        ],
    };

    surface.commit();
    h.roundtrip();
    let commit_reqs = h.drain_requests();
    assert!(
        commit_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == surface_id
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.icon == ToplevelIconUpdate::Set(expected_icon.clone())
                )
        )),
        "expected Set(icon) commit after wl_surface.commit(), got {commit_reqs:?}"
    );

    // Subsequent ordinary frame commit carries `Unchanged`, not icon bytes.
    let frame_bytes = vec![0x42u8; 4 * 4 * 4];
    let (_pool_frame, buf_frame) = create_test_shm_buffer_with_bytes(
        &shm,
        &h.qh,
        4,
        4,
        16,
        wl_shm::Format::Argb8888,
        &frame_bytes,
    );
    surface.attach(Some(&buf_frame), 0, 0);
    surface.commit();
    h.roundtrip();
    let frame_reqs = h.drain_requests();
    assert!(
        frame_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == surface_id
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.icon == ToplevelIconUpdate::Unchanged
                )
        )),
        "ordinary frame commits must emit ToplevelIconUpdate::Unchanged, got {frame_reqs:?}"
    );

    // Reconnect replays the stored icon via `sync_surface_tree`.
    h.connect_wprsc();
    let sync_reqs = h.drain_requests();
    assert!(
        sync_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == surface_id
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.icon == ToplevelIconUpdate::Set(expected_icon.clone())
                )
        )),
        "reconnect sync must replay the toplevel icon, got {sync_reqs:?}"
    );

    // Empty icon resets to default (`Clear`).
    let empty_icon = icon_mgr.create_icon(&h.qh, ());
    icon_mgr.set_icon(&toplevel, Some(&empty_icon));
    empty_icon.destroy();
    surface.commit();
    h.roundtrip();
    let empty_clear_reqs = h.drain_requests();
    assert!(
        empty_clear_reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == surface_id
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.icon == ToplevelIconUpdate::Clear
                )
        )),
        "empty icon must emit ToplevelIconUpdate::Clear, got {empty_clear_reqs:?}"
    );

    // Name-only icon followed by explicit `set_icon(None)` clear.
    let named_icon = icon_mgr.create_icon(&h.qh, ());
    named_icon.set_name("org.example.named".to_string());
    icon_mgr.set_icon(&toplevel, Some(&named_icon));
    named_icon.destroy();
    surface.commit();
    h.roundtrip();
    let named_reqs = h.drain_requests();
    assert!(named_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == surface_id
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl))
                    if tl.icon == ToplevelIconUpdate::Set(ToplevelIcon {
                        name: Some("org.example.named".to_string()),
                        buffers: Vec::new(),
                    })
            )
    )));

    icon_mgr.set_icon(&toplevel, None);
    surface.commit();
    h.roundtrip();
    let clear_reqs = h.drain_requests();
    assert!(clear_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == surface_id
            && matches!(
                &st.role,
                Some(Role::XdgToplevel(tl)) if tl.icon == ToplevelIconUpdate::Clear
            )
    )));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_toplevel_icon_protocol_errors_wire() {
    let assert_icon_error = |expected: xdg_toplevel_icon_v1::Error,
                             trigger: &dyn Fn(&mut IconTestHarness)| {
        let mut h = IconTestHarness::new(false);
        trigger(&mut h);
        let err = h
            .try_roundtrip()
            .expect("expected xdg_toplevel_icon_v1 protocol error");
        assert_eq!(err.object_interface, "xdg_toplevel_icon_v1");
        assert_eq!(err.code, expected as u32, "unexpected error: {err:?}");
    };

    // 1. `set_name` after `set_icon` -> `Immutable`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::Immutable, &|h| {
        let compositor = h.client_data.compositor.clone().unwrap();
        let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let surface = compositor.create_surface(&h.qh, ());
        let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
        let toplevel = xdg_surf.get_toplevel(&h.qh, ());
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon.set_name("first".to_string());
        icon_mgr.set_icon(&toplevel, Some(&icon));
        icon.set_name("second".to_string());
    });

    // 2. `add_buffer` after `set_icon` -> `Immutable`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::Immutable, &|h| {
        let compositor = h.client_data.compositor.clone().unwrap();
        let shm = h.client_data.shm.clone().unwrap();
        let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let surface = compositor.create_surface(&h.qh, ());
        let xdg_surf = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
        let toplevel = xdg_surf.get_toplevel(&h.qh, ());
        let (_pool, buf) = create_test_shm_buffer_with_bytes(
            &shm,
            &h.qh,
            4,
            4,
            16,
            wl_shm::Format::Argb8888,
            &[0u8; 64],
        );
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon_mgr.set_icon(&toplevel, Some(&icon));
        icon.add_buffer(&buf, 1);
    });

    // 3. Non-shm buffer (`wp_single_pixel_buffer_v1`) -> `InvalidBuffer`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::InvalidBuffer, &|h| {
        let spb_mgr = h.client_data.single_pixel_buffer_manager.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let spb_buf = spb_mgr.create_u32_rgba_buffer(0, 0, 0, u32::MAX, &h.qh, ());
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon.add_buffer(&spb_buf, 1);
    });

    // 4. Non-square shm buffer -> `InvalidBuffer`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::InvalidBuffer, &|h| {
        let shm = h.client_data.shm.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let (_pool, buf) = create_test_shm_buffer_with_bytes(
            &shm,
            &h.qh,
            8,
            4,
            32,
            wl_shm::Format::Argb8888,
            &[0u8; 8 * 4 * 4],
        );
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon.add_buffer(&buf, 1);
    });

    // 5. Non-positive scale (`0` and `-1`) -> `InvalidBuffer`.
    for bad_scale in [0, -1] {
        assert_icon_error(xdg_toplevel_icon_v1::Error::InvalidBuffer, &|h| {
            let shm = h.client_data.shm.clone().unwrap();
            let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
            let (_pool, buf) = create_test_shm_buffer_with_bytes(
                &shm,
                &h.qh,
                4,
                4,
                16,
                wl_shm::Format::Argb8888,
                &[0u8; 64],
            );
            let icon = icon_mgr.create_icon(&h.qh, ());
            icon.add_buffer(&buf, bad_scale);
        });
    }

    // 6. Dimension not divisible by scale -> `InvalidBuffer`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::InvalidBuffer, &|h| {
        let shm = h.client_data.shm.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let (_pool, buf) = create_test_shm_buffer_with_bytes(
            &shm,
            &h.qh,
            6,
            6,
            24,
            wl_shm::Format::Argb8888,
            &[0u8; 6 * 6 * 4],
        );
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon.add_buffer(&buf, 4);
    });

    // 7. Destroying a live `wl_buffer` while still attached to a live icon -> `NoBuffer`.
    assert_icon_error(xdg_toplevel_icon_v1::Error::NoBuffer, &|h| {
        let shm = h.client_data.shm.clone().unwrap();
        let icon_mgr = h.client_data.toplevel_icon_manager.clone().unwrap();
        let (_pool, buf) = create_test_shm_buffer_with_bytes(
            &shm,
            &h.qh,
            4,
            4,
            16,
            wl_shm::Format::Argb8888,
            &[0u8; 64],
        );
        let icon = icon_mgr.create_icon(&h.qh, ());
        icon.add_buffer(&buf, 1);
        buf.destroy();
    });
}
