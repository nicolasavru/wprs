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

//! Real Wayland protocol integration tests for [`WaylandPromptController`]
//! driving an in-process mock `wayland-server` compositor.

use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use fidofwd::font::PROMPT_HEIGHT;
use fidofwd::font::PROMPT_WIDTH;
use fidofwd::font::cancel_button_rect;
use fidofwd::prompt::BTN_LEFT;
use fidofwd::prompt::KEY_ESC;
use fidofwd::prompt::PROMPT_APP_ID;
use fidofwd::prompt::PROMPT_TITLE;
use fidofwd::prompt::PromptController;
use fidofwd::prompt::PromptRequest;
use fidofwd::prompt::WaylandPromptController;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use wayland_client::Connection;
use wayland_protocols::xdg::shell::server::xdg_surface;
use wayland_protocols::xdg::shell::server::xdg_toplevel;
use wayland_protocols::xdg::shell::server::xdg_wm_base;
use wayland_protocols_wlr::layer_shell::v1::server::zwlr_layer_shell_v1;
use wayland_protocols_wlr::layer_shell::v1::server::zwlr_layer_surface_v1;
use wayland_server::Client;
use wayland_server::DataInit;
use wayland_server::Dispatch;
use wayland_server::Display;
use wayland_server::DisplayHandle;
use wayland_server::GlobalDispatch;
use wayland_server::New;
use wayland_server::Resource;
use wayland_server::WEnum;
use wayland_server::backend::ClientData;
use wayland_server::backend::ClientId;
use wayland_server::backend::DisconnectReason;
use wayland_server::protocol::wl_buffer;
use wayland_server::protocol::wl_compositor;
use wayland_server::protocol::wl_keyboard;
use wayland_server::protocol::wl_output;
use wayland_server::protocol::wl_pointer;
use wayland_server::protocol::wl_seat;
use wayland_server::protocol::wl_shm;
use wayland_server::protocol::wl_shm_pool;
use wayland_server::protocol::wl_surface;

struct MockClientData;

impl ClientData for MockClientData {
    fn initialized(&self, _client_id: ClientId) {}

    fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
}

#[derive(Debug, Default, Clone)]
struct CompositorSnapshot {
    layer_used: bool,
    layer_value: Option<u32>,
    layer_namespace: Option<String>,
    layer_anchor: Option<u32>,
    layer_keyboard_interactivity: Option<u32>,
    layer_size: Option<(u32, u32)>,
    xdg_used: bool,
    xdg_title: Option<String>,
    xdg_app_id: Option<String>,
    xdg_min_size: Option<(i32, i32)>,
    xdg_max_size: Option<(i32, i32)>,
    configured: bool,
    buffer_commits: usize,
    surface_destroyed: bool,
    has_keyboard: bool,
    has_pointer: bool,
}

enum ServerInject {
    KeyPress(u32),
    PointerClick { x: f64, y: f64 },
    Shutdown,
}

struct MockCompositor {
    snapshot: Arc<Mutex<CompositorSnapshot>>,
    surface: Option<wl_surface::WlSurface>,
    pending_has_buffer: bool,
    layer_surface: Option<zwlr_layer_surface_v1::ZwlrLayerSurfaceV1>,
    xdg_surface: Option<xdg_surface::XdgSurface>,
    xdg_toplevel: Option<xdg_toplevel::XdgToplevel>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    pointer: Option<wl_pointer::WlPointer>,
    serial: u32,
}

impl MockCompositor {
    fn next_serial(&mut self) -> u32 {
        self.serial += 1;
        self.serial
    }
}

impl GlobalDispatch<wl_compositor::WlCompositor, ()> for MockCompositor {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<wl_compositor::WlCompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<wl_compositor::WlCompositor, ()> for MockCompositor {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &wl_compositor::WlCompositor,
        request: wl_compositor::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_compositor::Request::CreateSurface { id } = request {
            let surf = data_init.init(id, ());
            state.surface = Some(surf);
        }
    }
}

impl Dispatch<wl_surface::WlSurface, ()> for MockCompositor {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &wl_surface::WlSurface,
        request: wl_surface::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wl_surface::Request::Attach { buffer, .. } => {
                state.pending_has_buffer = buffer.is_some();
            },
            wl_surface::Request::Commit => {
                let mut snap = state.snapshot.lock().unwrap();
                if !snap.configured {
                    snap.configured = true;
                    drop(snap);
                    let serial = state.next_serial();
                    if let Some(layer) = &state.layer_surface {
                        layer.configure(serial, 0, 0);
                    } else if let (Some(xdg_surf), Some(toplevel)) =
                        (&state.xdg_surface, &state.xdg_toplevel)
                    {
                        toplevel.configure(0, 0, Vec::new());
                        xdg_surf.configure(serial);
                    }
                } else if state.pending_has_buffer {
                    snap.buffer_commits += 1;
                    state.pending_has_buffer = false;
                }
            },
            wl_surface::Request::Destroy => {
                state.snapshot.lock().unwrap().surface_destroyed = true;
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<wl_shm::WlShm, ()> for MockCompositor {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<wl_shm::WlShm>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let shm = data_init.init(resource, ());
        shm.format(wl_shm::Format::Argb8888);
    }
}

impl Dispatch<wl_shm::WlShm, ()> for MockCompositor {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_shm::WlShm,
        request: wl_shm::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_shm::Request::CreatePool { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl Dispatch<wl_shm_pool::WlShmPool, ()> for MockCompositor {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_shm_pool::WlShmPool,
        request: wl_shm_pool::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_shm_pool::Request::CreateBuffer { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl Dispatch<wl_buffer::WlBuffer, ()> for MockCompositor {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_buffer::WlBuffer,
        _request: wl_buffer::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<wl_output::WlOutput, ()> for MockCompositor {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<wl_output::WlOutput>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let out = data_init.init(resource, ());
        if out.version() >= 2 {
            out.done();
        }
    }
}

impl Dispatch<wl_output::WlOutput, ()> for MockCompositor {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_output::WlOutput,
        _request: wl_output::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<wl_seat::WlSeat, ()> for MockCompositor {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<wl_seat::WlSeat>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let seat = data_init.init(resource, ());
        seat.capabilities(wl_seat::Capability::Keyboard | wl_seat::Capability::Pointer);
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for MockCompositor {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &wl_seat::WlSeat,
        request: wl_seat::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wl_seat::Request::GetKeyboard { id } => {
                let kb = data_init.init(id, ());
                state.keyboard = Some(kb);
                state.snapshot.lock().unwrap().has_keyboard = true;
            },
            wl_seat::Request::GetPointer { id } => {
                let ptr = data_init.init(id, ());
                state.pointer = Some(ptr);
                state.snapshot.lock().unwrap().has_pointer = true;
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for MockCompositor {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_keyboard::WlKeyboard,
        _request: wl_keyboard::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for MockCompositor {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_pointer::WlPointer,
        _request: wl_pointer::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<zwlr_layer_shell_v1::ZwlrLayerShellV1, ()> for MockCompositor {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<zwlr_layer_shell_v1::ZwlrLayerShellV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<zwlr_layer_shell_v1::ZwlrLayerShellV1, ()> for MockCompositor {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &zwlr_layer_shell_v1::ZwlrLayerShellV1,
        request: zwlr_layer_shell_v1::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwlr_layer_shell_v1::Request::GetLayerSurface {
            id,
            layer,
            namespace,
            ..
        } = request
        {
            let surf = data_init.init(id, ());
            state.layer_surface = Some(surf);
            let mut snap = state.snapshot.lock().unwrap();
            snap.layer_used = true;
            snap.layer_value = match layer {
                WEnum::Value(val) => Some(val as u32),
                WEnum::Unknown(raw) => Some(raw),
            };
            snap.layer_namespace = Some(namespace);
        }
    }
}

impl Dispatch<zwlr_layer_surface_v1::ZwlrLayerSurfaceV1, ()> for MockCompositor {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &zwlr_layer_surface_v1::ZwlrLayerSurfaceV1,
        request: zwlr_layer_surface_v1::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let mut snap = state.snapshot.lock().unwrap();
        match request {
            zwlr_layer_surface_v1::Request::SetSize { width, height } => {
                snap.layer_size = Some((width, height));
            },
            zwlr_layer_surface_v1::Request::SetAnchor { anchor } => {
                snap.layer_anchor = Some(match anchor {
                    WEnum::Value(val) => val.bits(),
                    WEnum::Unknown(raw) => raw,
                });
            },
            zwlr_layer_surface_v1::Request::SetKeyboardInteractivity {
                keyboard_interactivity,
            } => {
                snap.layer_keyboard_interactivity = Some(match keyboard_interactivity {
                    WEnum::Value(val) => val as u32,
                    WEnum::Unknown(raw) => raw,
                });
            },
            zwlr_layer_surface_v1::Request::Destroy => {
                snap.surface_destroyed = true;
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<xdg_wm_base::XdgWmBase, ()> for MockCompositor {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<xdg_wm_base::XdgWmBase>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for MockCompositor {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &xdg_wm_base::XdgWmBase,
        request: xdg_wm_base::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let xdg_wm_base::Request::GetXdgSurface { id, .. } = request {
            let surf = data_init.init(id, ());
            state.xdg_surface = Some(surf);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for MockCompositor {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &xdg_surface::XdgSurface,
        request: xdg_surface::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let xdg_surface::Request::GetToplevel { id } = request {
            let toplevel = data_init.init(id, ());
            state.xdg_toplevel = Some(toplevel);
            state.snapshot.lock().unwrap().xdg_used = true;
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for MockCompositor {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &xdg_toplevel::XdgToplevel,
        request: xdg_toplevel::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let mut snap = state.snapshot.lock().unwrap();
        match request {
            xdg_toplevel::Request::SetTitle { title } => snap.xdg_title = Some(title),
            xdg_toplevel::Request::SetAppId { app_id } => snap.xdg_app_id = Some(app_id),
            xdg_toplevel::Request::SetMinSize { width, height } => {
                snap.xdg_min_size = Some((width, height));
            },
            xdg_toplevel::Request::SetMaxSize { width, height } => {
                snap.xdg_max_size = Some((width, height));
            },
            xdg_toplevel::Request::Destroy => {
                snap.surface_destroyed = true;
            },
            _ => {},
        }
    }
}

struct MockServerHandle {
    snapshot: Arc<Mutex<CompositorSnapshot>>,
    inject_tx: mpsc::Sender<ServerInject>,
    thread: Option<thread::JoinHandle<()>>,
}

impl MockServerHandle {
    fn start(advertise_layer_shell: bool) -> (Self, UnixStream) {
        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        let snapshot = Arc::new(Mutex::new(CompositorSnapshot::default()));
        let snap_clone = Arc::clone(&snapshot);
        let (inject_tx, inject_rx) = mpsc::channel::<ServerInject>();

        let thread = thread::spawn(move || {
            let mut display: Display<MockCompositor> = Display::new().unwrap();
            let mut dh = display.handle();
            dh.create_global::<MockCompositor, wl_compositor::WlCompositor, _>(4, ());
            dh.create_global::<MockCompositor, wl_shm::WlShm, _>(1, ());
            dh.create_global::<MockCompositor, wl_output::WlOutput, _>(2, ());
            dh.create_global::<MockCompositor, wl_seat::WlSeat, _>(7, ());
            if advertise_layer_shell {
                dh.create_global::<MockCompositor, zwlr_layer_shell_v1::ZwlrLayerShellV1, _>(4, ());
            } else {
                dh.create_global::<MockCompositor, xdg_wm_base::XdgWmBase, _>(2, ());
            }

            dh.insert_client(server_sock, Arc::new(MockClientData))
                .unwrap();

            let mut state = MockCompositor {
                snapshot: snap_clone,
                surface: None,
                pending_has_buffer: false,
                layer_surface: None,
                xdg_surface: None,
                xdg_toplevel: None,
                keyboard: None,
                pointer: None,
                serial: 0,
            };

            let mut running = true;
            while running {
                while let Ok(cmd) = inject_rx.try_recv() {
                    match cmd {
                        ServerInject::KeyPress(keycode) => {
                            if let (Some(kb), Some(surf)) =
                                (state.keyboard.clone(), state.surface.clone())
                            {
                                let s1 = state.next_serial();
                                kb.enter(s1, &surf, Vec::new());
                                let s2 = state.next_serial();
                                kb.key(s2, 100, keycode, wl_keyboard::KeyState::Pressed);
                            }
                        },
                        ServerInject::PointerClick { x, y } => {
                            if let (Some(ptr), Some(surf)) =
                                (state.pointer.clone(), state.surface.clone())
                            {
                                let s1 = state.next_serial();
                                ptr.enter(s1, &surf, x, y);
                                ptr.motion(101, x, y);
                                let s2 = state.next_serial();
                                ptr.button(s2, 102, BTN_LEFT, wl_pointer::ButtonState::Pressed);
                                ptr.frame();
                            }
                        },
                        ServerInject::Shutdown => {
                            running = false;
                        },
                    }
                }
                let _ = display.flush_clients();
                let mut fds = [PollFd::new(display.as_fd(), PollFlags::POLLIN)];
                let _ = nix::poll::poll(&mut fds, PollTimeout::from(5u16));
                let _ = display.dispatch_clients(&mut state);
                let _ = display.flush_clients();
            }
        });

        (
            Self {
                snapshot,
                inject_tx,
                thread: Some(thread),
            },
            client_sock,
        )
    }

    fn wait_for<F: Fn(&CompositorSnapshot) -> bool>(&self, timeout: Duration, pred: F) {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if pred(&self.snapshot.lock().unwrap()) {
                return;
            }
            thread::sleep(Duration::from_millis(5));
        }
        panic!(
            "timed out waiting for Wayland compositor snapshot; last={:?}",
            *self.snapshot.lock().unwrap(),
        );
    }
}

impl Drop for MockServerHandle {
    fn drop(&mut self) {
        let _ = self.inject_tx.send(ServerInject::Shutdown);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn sample_request() -> PromptRequest {
    PromptRequest {
        cid: 0x1234_5678,
        title: PROMPT_TITLE.to_string(),
        rp_id: Some("github.com".to_string()),
        subtitle: Some("Sign in / authenticate".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_shell_overlay_and_escape_cancel() {
        let (server, client_sock) = MockServerHandle::start(true);
        let mut sock_slot = Some(client_sock);
        let mut controller = WaylandPromptController::with_connector(move || {
            let stream = sock_slot
                .take()
                .ok_or_else(|| anyhow::anyhow!("socket already consumed"))?;
            Ok(Connection::from_socket(stream)?)
        });

        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_flag = Arc::clone(&cancelled);
        controller.show(
            sample_request(),
            Box::new(move || cancel_flag.store(true, Ordering::SeqCst)),
        );

        server.wait_for(Duration::from_secs(3), |s| {
            s.layer_used && s.buffer_commits >= 1 && s.has_keyboard
        });
        {
            let snap = server.snapshot.lock().unwrap();
            assert!(snap.layer_used);
            assert!(!snap.xdg_used);
            assert_eq!(
                snap.layer_value,
                Some(zwlr_layer_shell_v1::Layer::Overlay as u32),
            );
            assert_eq!(snap.layer_namespace.as_deref(), Some(PROMPT_APP_ID));
            assert_eq!(snap.layer_anchor, Some(0)); // centered
            assert_eq!(
                snap.layer_keyboard_interactivity,
                Some(zwlr_layer_surface_v1::KeyboardInteractivity::OnDemand as u32),
            );
            assert_eq!(snap.layer_size, Some((PROMPT_WIDTH, PROMPT_HEIGHT)));
        }

        // Pressing Escape must trigger cancel callback and destroy surface.
        server
            .inject_tx
            .send(ServerInject::KeyPress(KEY_ESC))
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while !cancelled.load(Ordering::SeqCst) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(cancelled.load(Ordering::SeqCst));
        server.wait_for(Duration::from_secs(3), |s| s.surface_destroyed);
        controller.close();
    }

    #[test]
    fn xdg_toplevel_fallback_and_pointer_cancel_button() {
        let (server, client_sock) = MockServerHandle::start(false);
        let mut sock_slot = Some(client_sock);
        let mut controller = WaylandPromptController::with_connector(move || {
            let stream = sock_slot
                .take()
                .ok_or_else(|| anyhow::anyhow!("socket already consumed"))?;
            Ok(Connection::from_socket(stream)?)
        });

        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_flag = Arc::clone(&cancelled);
        controller.show(
            sample_request(),
            Box::new(move || cancel_flag.store(true, Ordering::SeqCst)),
        );

        server.wait_for(Duration::from_secs(3), |s| {
            s.xdg_used && s.buffer_commits >= 1 && s.has_pointer
        });
        {
            let snap = server.snapshot.lock().unwrap();
            assert!(snap.xdg_used);
            assert!(!snap.layer_used);
            assert_eq!(snap.xdg_app_id.as_deref(), Some(PROMPT_APP_ID));
            assert_eq!(snap.xdg_title.as_deref(), Some(PROMPT_TITLE));
            assert_eq!(
                snap.xdg_min_size,
                Some((PROMPT_WIDTH as i32, PROMPT_HEIGHT as i32)),
            );
            assert_eq!(snap.xdg_min_size, snap.xdg_max_size);
        }

        // Clicking outside the Cancel button must NOT cancel.
        server
            .inject_tx
            .send(ServerInject::PointerClick { x: 10.0, y: 10.0 })
            .unwrap();
        thread::sleep(Duration::from_millis(30));
        assert!(!cancelled.load(Ordering::SeqCst));

        // Clicking inside the Cancel button rect MUST cancel and tear down surface.
        let rect = cancel_button_rect(PROMPT_WIDTH, PROMPT_HEIGHT);
        server
            .inject_tx
            .send(ServerInject::PointerClick {
                x: f64::from(rect.x + rect.width / 2),
                y: f64::from(rect.y + rect.height / 2),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while !cancelled.load(Ordering::SeqCst) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(cancelled.load(Ordering::SeqCst));
        server.wait_for(Duration::from_secs(3), |s| s.surface_destroyed);
        controller.close();
    }

    #[test]
    fn programmatic_close_wakes_immediately_without_cancelling() {
        let (server, client_sock) = MockServerHandle::start(true);
        let mut sock_slot = Some(client_sock);
        let mut controller = WaylandPromptController::with_connector(move || {
            let stream = sock_slot
                .take()
                .ok_or_else(|| anyhow::anyhow!("socket already consumed"))?;
            Ok(Connection::from_socket(stream)?)
        });

        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_flag = Arc::clone(&cancelled);
        controller.show(
            sample_request(),
            Box::new(move || cancel_flag.store(true, Ordering::SeqCst)),
        );

        server.wait_for(Duration::from_secs(3), |s| s.buffer_commits >= 1);

        let start = Instant::now();
        controller.close();
        let elapsed = start.elapsed();

        assert!(
            elapsed < Duration::from_millis(500),
            "programmatic close should wake calloop immediately, took {elapsed:?}",
        );
        assert!(!cancelled.load(Ordering::SeqCst));
        server.wait_for(Duration::from_secs(3), |s| s.surface_destroyed);
    }

    #[test]
    fn in_place_prompt_update_redraws_and_replaces_cancel_callback() {
        let (server, client_sock) = MockServerHandle::start(true);
        let mut sock_slot = Some(client_sock);
        let mut controller = WaylandPromptController::with_connector(move || {
            let stream = sock_slot
                .take()
                .ok_or_else(|| anyhow::anyhow!("socket already consumed"))?;
            Ok(Connection::from_socket(stream)?)
        });

        let first_cancelled = Arc::new(AtomicBool::new(false));
        let first_flag = Arc::clone(&first_cancelled);
        controller.show(
            sample_request(),
            Box::new(move || first_flag.store(true, Ordering::SeqCst)),
        );
        server.wait_for(Duration::from_secs(3), |s| {
            s.buffer_commits >= 1 && s.has_keyboard
        });

        // Update the open prompt in place with a new rpId and callback.
        let second_cancelled = Arc::new(AtomicBool::new(false));
        let second_flag = Arc::clone(&second_cancelled);
        controller.show(
            PromptRequest {
                cid: 0x8765_4321,
                title: PROMPT_TITLE.to_string(),
                rp_id: Some("updated.example.org".to_string()),
                subtitle: Some("Register: carol@example.org".to_string()),
            },
            Box::new(move || second_flag.store(true, Ordering::SeqCst)),
        );
        server.wait_for(Duration::from_secs(3), |s| s.buffer_commits >= 2);

        server
            .inject_tx
            .send(ServerInject::KeyPress(KEY_ESC))
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while !second_cancelled.load(Ordering::SeqCst) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(!first_cancelled.load(Ordering::SeqCst));
        assert!(second_cancelled.load(Ordering::SeqCst));
        controller.close();
    }
}
