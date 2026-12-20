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

use std::collections::BTreeMap;
use std::ffi::CStr;
use std::os::fd::FromRawFd;
use std::os::unix::net::UnixStream;
use std::ptr;
use std::slice;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;

use crate::wlcs_server_integration;

#[derive(Default)]
struct RegistryCollector {
    globals: BTreeMap<String, u32>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for RegistryCollector {
    fn event(
        state: &mut Self,
        _registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name: _,
            interface,
            version,
        } = event
        {
            state
                .globals
                .entry(interface)
                .and_modify(|v| *v = (*v).max(version))
                .or_insert(version);
        }
    }
}

#[test]
fn ffi_lifecycle_and_descriptor_match_live_registry() {
    // SAFETY: `create_server` accepts `(0, null)` per its `# Safety` contract
    // and transfers ownership of the returned `WlcsDisplayServer` to this test.
    let server = unsafe { (wlcs_server_integration.create_server)(0, ptr::null()) };
    assert!(!server.is_null());

    // SAFETY: `server` is non-null, live, and exclusively owned by this test.
    unsafe { ((*server).start)(server) };

    // SAFETY: `server` is live; `get_descriptor` returns a `'static` immutable
    // descriptor pointer whose `supported_extensions` slice has `num_extensions`
    // initialized elements.
    let descriptor_exts: BTreeMap<String, u32> = unsafe {
        let desc = &*((*server).get_descriptor)(server);
        assert_eq!(desc.version, 1);
        let exts = slice::from_raw_parts(desc.supported_extensions, desc.num_extensions);
        exts.iter()
            .map(|e| {
                let name = CStr::from_ptr(e.name)
                    .to_str()
                    .expect("extension name must be valid UTF-8")
                    .to_string();
                (name, e.version)
            })
            .collect()
    };

    // SAFETY: `server` is live and started; `create_client_socket` returns a
    // freshly allocated owned fd (`>= 0`) on success.
    let fd = unsafe { ((*server).create_client_socket)(server) };
    assert!(fd >= 0, "create_client_socket failed: {fd}");
    // SAFETY: `fd >= 0` was just returned as an owned Unix stream socket by
    // `create_client_socket`, transferring exclusive fd ownership to `stream`.
    let stream = unsafe { UnixStream::from_raw_fd(fd) };

    let conn = Connection::from_socket(stream).expect("failed to wrap client socket");
    let mut queue = conn.new_event_queue::<RegistryCollector>();
    let _registry = conn.display().get_registry(&queue.handle(), ());
    let mut collector = RegistryCollector::default();
    queue
        .roundtrip(&mut collector)
        .expect("registry roundtrip against live WLCS server failed");

    // Exercise pointer and touch FFI entry points end-to-end (including null
    // guard paths).
    // SAFETY: `server` is live; `create_pointer` transfers ownership of the
    // returned `WlcsPointer` to this test.
    let pointer = unsafe { ((*server).create_pointer)(server) };
    assert!(!pointer.is_null());
    // SAFETY: `pointer` is live and exclusively owned by this test until
    // `destroy_pointer(pointer)` frees it.
    unsafe {
        let destroy_pointer = (*pointer).destroy;
        ((*pointer).move_absolute)(pointer, 100 * 256, 200 * 256);
        ((*pointer).move_relative)(pointer, 10 * 256, -5 * 256);
        ((*pointer).button_down)(pointer, 0x110);
        ((*pointer).button_up)(pointer, 0x110);
        destroy_pointer(pointer);
        destroy_pointer(ptr::null_mut());
    }

    // SAFETY: `server` is live; `create_touch` transfers ownership of the
    // returned `WlcsTouch` to this test.
    let touch = unsafe { ((*server).create_touch)(server) };
    assert!(!touch.is_null());
    // SAFETY: `touch` is live and exclusively owned by this test until
    // `destroy_touch(touch)` frees it.
    unsafe {
        let destroy_touch = (*touch).destroy;
        ((*touch).touch_down)(touch, 50, 60);
        ((*touch).touch_move)(touch, 70, 80);
        ((*touch).touch_up)(touch);
        destroy_touch(touch);
        destroy_touch(ptr::null_mut());
    }

    drop(queue);
    drop(conn);

    // SAFETY: `server` is live and exclusively owned; `stop` followed by
    // `destroy_server` cleanly tears down and frees it.
    unsafe {
        ((*server).stop)(server);
        (wlcs_server_integration.destroy_server)(server);
        (wlcs_server_integration.destroy_server)(ptr::null_mut());
    }

    assert_eq!(
        descriptor_exts, collector.globals,
        "SUPPORTED_EXTENSIONS in wlcs/src/ffi.rs must match live wprsd wl_registry globals"
    );
}

#[test]
fn toplevel_commit_position_and_pointer_roundtrip() {
    use std::io::Write;
    use std::os::fd::AsFd;
    use std::time::Duration;
    use std::time::Instant;

    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::WEnum;
    use smithay_client_toolkit::reexports::client::delegate_noop;
    use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_pointer;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;

    use crate::server::ClientSocketKey;
    use crate::server::WlcsServer;

    #[derive(Default)]
    struct ClientData {
        compositor: Option<wl_compositor::WlCompositor>,
        shm: Option<wl_shm::WlShm>,
        xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
        seat: Option<wl_seat::WlSeat>,
        pointer: Option<wl_pointer::WlPointer>,
        configured: bool,
        pointer_enters: Vec<(f64, f64)>,
        pointer_motions: Vec<(f64, f64)>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for ClientData {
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
                        state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "wl_shm" => {
                        state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "wl_seat" => {
                        state.seat = Some(registry.bind(name, version.min(9), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<xdg_wm_base::XdgWmBase, ()> for ClientData {
        fn event(
            _state: &mut Self,
            wm_base: &xdg_wm_base::XdgWmBase,
            event: xdg_wm_base::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_wm_base::Event::Ping { serial } = event {
                wm_base.pong(serial);
            }
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, ()> for ClientData {
        fn event(
            state: &mut Self,
            xdg_surface: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                xdg_surface.ack_configure(serial);
                state.configured = true;
            }
        }
    }

    impl Dispatch<wl_seat::WlSeat, ()> for ClientData {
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
                && caps.contains(wl_seat::Capability::Pointer)
                && state.pointer.is_none()
            {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
        }
    }

    impl Dispatch<wl_pointer::WlPointer, ()> for ClientData {
        fn event(
            state: &mut Self,
            _pointer: &wl_pointer::WlPointer,
            event: wl_pointer::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                wl_pointer::Event::Enter {
                    surface_x,
                    surface_y,
                    ..
                } => state.pointer_enters.push((surface_x, surface_y)),
                wl_pointer::Event::Motion {
                    surface_x,
                    surface_y,
                    ..
                } => state.pointer_motions.push((surface_x, surface_y)),
                _ => {},
            }
        }
    }

    delegate_noop!(ClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(ClientData: ignore wl_shm::WlShm);
    delegate_noop!(ClientData: ignore wl_shm_pool::WlShmPool);
    delegate_noop!(ClientData: ignore wl_buffer::WlBuffer);
    delegate_noop!(ClientData: ignore wl_surface::WlSurface);
    delegate_noop!(ClientData: ignore xdg_toplevel::XdgToplevel);

    let mut server = WlcsServer::new();
    server.start();
    let fd = server
        .create_client_socket()
        .expect("create_client_socket must succeed");
    // SAFETY: `fd` was returned as an owned socket fd by `create_client_socket`.
    let stream = unsafe { UnixStream::from_raw_fd(fd) };
    let key = ClientSocketKey::from_fd(stream.as_fd()).expect("fstat on client socket must work");

    let conn = Connection::from_socket(stream).expect("failed to wrap client socket");
    let mut queue = conn.new_event_queue::<ClientData>();
    let qh = queue.handle();
    let mut data = ClientData::default();
    let _registry = conn.display().get_registry(&qh, ());
    queue.roundtrip(&mut data).expect("first roundtrip failed");
    queue.roundtrip(&mut data).expect("second roundtrip failed");

    let compositor = data.compositor.clone().expect("missing wl_compositor");
    let shm = data.shm.clone().expect("missing wl_shm");
    let xdg_wm_base = data.xdg_wm_base.clone().expect("missing xdg_wm_base");

    let surface = compositor.create_surface(&qh, ());
    let xdg_surface = xdg_wm_base.get_xdg_surface(&surface, &qh, ());
    let _toplevel = xdg_surface.get_toplevel(&qh, ());
    surface.commit();

    let deadline = Instant::now() + Duration::from_secs(5);
    while !data.configured {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for xdg_surface.configure"
        );
        queue.roundtrip(&mut data).expect("configure roundtrip");
    }

    let width = 100;
    let height = 80;
    let stride = width * 4;
    let len = (stride * height) as usize;
    let path = std::env::temp_dir().join(format!(
        "wprs_wlcs_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before UNIX_EPOCH")
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .expect("failed to create temp shm file");
    file.write_all(&vec![0x7fu8; len])
        .expect("failed to populate temp shm file");
    std::fs::remove_file(&path).expect("failed to unlink temp shm file");

    let pool = shm.create_pool(file.as_fd(), len as i32, &qh, ());
    let buffer = pool.create_buffer(0, width, height, stride, wl_shm::Format::Argb8888, &qh, ());
    surface.attach(Some(&buffer), 0, 0);
    surface.damage_buffer(0, 0, width, height);
    surface.commit();
    queue.roundtrip(&mut data).expect("buffer commit roundtrip");

    server.position_window_absolute(key, surface.id().protocol_id(), 120, 240);
    let mut pointer = server
        .create_pointer()
        .expect("create_pointer must succeed");
    pointer.move_absolute(145.0, 275.0);
    pointer.move_relative(5.0, 10.0);
    queue.roundtrip(&mut data).expect("pointer roundtrip");

    assert_eq!(data.pointer_enters, vec![(25.0, 35.0)]);
    assert_eq!(data.pointer_motions, vec![(30.0, 45.0)]);

    pointer.destroy();
    drop(queue);
    drop(conn);
    server.stop();
}

#[test]
fn initial_map_frame_callback_arrives_after_output_enter() {
    use std::io::Write;
    use std::os::fd::AsFd;
    use std::time::Duration;
    use std::time::Instant;

    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::delegate_noop;
    use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_callback;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_output;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
    use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;

    use crate::server::WlcsServer;

    #[derive(Default)]
    struct ClientData {
        compositor: Option<wl_compositor::WlCompositor>,
        shm: Option<wl_shm::WlShm>,
        xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
        outputs: Vec<wl_output::WlOutput>,
        configured: bool,
        frame_done: bool,
        entered_outputs: Vec<u32>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for ClientData {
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
                        state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "wl_shm" => {
                        state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "xdg_wm_base" => {
                        state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "wl_output" => {
                        state
                            .outputs
                            .push(registry.bind(name, version.min(4), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<xdg_wm_base::XdgWmBase, ()> for ClientData {
        fn event(
            _state: &mut Self,
            wm_base: &xdg_wm_base::XdgWmBase,
            event: xdg_wm_base::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_wm_base::Event::Ping { serial } = event {
                wm_base.pong(serial);
            }
        }
    }

    impl Dispatch<xdg_surface::XdgSurface, ()> for ClientData {
        fn event(
            state: &mut Self,
            xdg_surface: &xdg_surface::XdgSurface,
            event: xdg_surface::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let xdg_surface::Event::Configure { serial } = event {
                xdg_surface.ack_configure(serial);
                state.configured = true;
            }
        }
    }

    impl Dispatch<wl_surface::WlSurface, ()> for ClientData {
        fn event(
            state: &mut Self,
            _surface: &wl_surface::WlSurface,
            event: wl_surface::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let wl_surface::Event::Enter { output } = event {
                state.entered_outputs.push(output.id().protocol_id());
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, ()> for ClientData {
        fn event(
            state: &mut Self,
            _cb: &wl_callback::WlCallback,
            event: wl_callback::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_callback::Event::Done { .. }) {
                state.frame_done = true;
            }
        }
    }

    delegate_noop!(ClientData: ignore wl_compositor::WlCompositor);
    delegate_noop!(ClientData: ignore wl_shm::WlShm);
    delegate_noop!(ClientData: ignore wl_shm_pool::WlShmPool);
    delegate_noop!(ClientData: ignore wl_buffer::WlBuffer);
    delegate_noop!(ClientData: ignore wl_output::WlOutput);
    delegate_noop!(ClientData: ignore xdg_toplevel::XdgToplevel);

    let mut server = WlcsServer::new();
    server.start();
    let fd = server
        .create_client_socket()
        .expect("create_client_socket must succeed");
    // SAFETY: `fd` was returned as an owned socket fd by `create_client_socket`.
    let stream = unsafe { UnixStream::from_raw_fd(fd) };

    let conn = Connection::from_socket(stream).expect("failed to wrap client socket");
    let mut queue = conn.new_event_queue::<ClientData>();
    let qh = queue.handle();
    let mut data = ClientData::default();
    let _registry = conn.display().get_registry(&qh, ());
    queue.roundtrip(&mut data).expect("first roundtrip failed");
    queue.roundtrip(&mut data).expect("second roundtrip failed");
    assert!(!data.outputs.is_empty(), "expected at least one wl_output");

    let compositor = data.compositor.clone().expect("missing wl_compositor");
    let shm = data.shm.clone().expect("missing wl_shm");
    let xdg_wm_base = data.xdg_wm_base.clone().expect("missing wl_wm_base");

    let surface = compositor.create_surface(&qh, ());
    let xdg_surface = xdg_wm_base.get_xdg_surface(&surface, &qh, ());
    let _toplevel = xdg_surface.get_toplevel(&qh, ());
    surface.commit();

    let deadline = Instant::now() + Duration::from_secs(5);
    while !data.configured {
        assert!(Instant::now() < deadline, "timed out waiting for configure");
        queue.roundtrip(&mut data).expect("configure roundtrip");
    }

    let width = 100;
    let height = 100;
    let stride = width * 4;
    let len = (stride * height) as usize;
    let path = std::env::temp_dir().join(format!(
        "wprs_wlcs_enter_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before UNIX_EPOCH")
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .expect("failed to create temp shm file");
    file.write_all(&vec![0x7fu8; len])
        .expect("failed to populate temp shm file");
    std::fs::remove_file(&path).expect("failed to unlink temp shm file");

    let pool = shm.create_pool(file.as_fd(), len as i32, &qh, ());
    let buffer = pool.create_buffer(0, width, height, stride, wl_shm::Format::Argb8888, &qh, ());
    let _frame_cb = surface.frame(&qh, ());
    surface.attach(Some(&buffer), 0, 0);
    surface.damage_buffer(0, 0, width, height);
    surface.commit();
    conn.flush().expect("flush initial map commit");

    let deadline = Instant::now() + Duration::from_secs(5);
    while !data.frame_done {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for frame done"
        );
        queue.blocking_dispatch(&mut data).expect("frame dispatch");
    }

    assert!(
        !data.entered_outputs.is_empty(),
        "wl_surface.enter(wl_output) must arrive before initial map wl_surface.frame.done"
    );

    drop(queue);
    drop(conn);
    server.stop();
}
