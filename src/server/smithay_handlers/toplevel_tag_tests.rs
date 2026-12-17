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

//! Server wire tests for `xdg_toplevel_tag_v1`.

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::Resource;
use smithay::wayland::xdg_toplevel_tag::XdgToplevelTagHandler;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::protocol::ProtocolError;
use smithay_client_toolkit::reexports::client::delegate_noop;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_tag::v1::client::xdg_toplevel_tag_manager_v1::XdgToplevelTagManagerV1;

use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::Serializer;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::ToplevelRequest;
use crate::serialization::xdg_shell::ToplevelRequestPayload;
use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

#[derive(Default)]
struct TagWireClientData {
    registry: Option<wl_registry::WlRegistry>,
    compositor: Option<wl_compositor::WlCompositor>,
    xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
    toplevel_tag_global: Option<(u32, u32)>,
    toplevel_tag_manager: Option<XdgToplevelTagManagerV1>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for TagWireClientData {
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
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "xdg_toplevel_tag_manager_v1" => {
                    state.toplevel_tag_global = Some((name, version));
                    state.toplevel_tag_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for TagWireClientData {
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

delegate_noop!(TagWireClientData: ignore wl_compositor::WlCompositor);
delegate_noop!(TagWireClientData: ignore wl_surface::WlSurface);
delegate_noop!(TagWireClientData: ignore xdg_wm_base::XdgWmBase);
delegate_noop!(TagWireClientData: ignore xdg_surface::XdgSurface);
delegate_noop!(TagWireClientData: ignore xdg_toplevel::XdgToplevel);
delegate_noop!(TagWireClientData: ignore XdgToplevelTagManagerV1);

struct TagWireHarness {
    display: Display<WprsServerState>,
    _event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: crate::serialization::PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Connection,
    queue: EventQueue<TagWireClientData>,
    qh: QueueHandle<TagWireClientData>,
    client_data: TagWireClientData,
}

impl TagWireHarness {
    fn new(connected: bool) -> Self {
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let serializer = Serializer::new_test_server();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            false,
            Duration::from_millis(16),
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
            (0, crate::serialization::PriorityReceiver::empty())
        };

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
        let reg = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            _event_loop: event_loop,
            state,
            rx,
            conn_id,
            conn,
            queue,
            qh,
            client_data: TagWireClientData {
                registry: Some(reg),
                ..TagWireClientData::default()
            },
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn roundtrip(&mut self) {
        let err = self.try_roundtrip();
        assert!(err.is_none(), "unexpected protocol error: {err:?}");
    }

    fn try_roundtrip(&mut self) -> Option<ProtocolError> {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = self.conn.display().sync(&self.qh, Arc::clone(&done));
        for _ in 0..64 {
            let _ = self.conn.flush();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = self.queue.prepare_read() {
                let _ = guard.read();
            }
            let _ = self.queue.dispatch_pending(&mut self.client_data);
            if let Some(err) = self.conn.protocol_error() {
                return Some(err);
            }
            if done.load(Ordering::Acquire) {
                return None;
            }
        }
        panic!("roundtrip did not finish");
    }

    fn drain_requests(&self) -> Vec<Request> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    }

    fn server_surface_id(&self, surface: &wl_surface::WlSurface) -> WlSurfaceId {
        let proto_id = surface.id().protocol_id();
        self.state
            .object_map
            .iter()
            .find_map(|(&sid, oid)| (oid.protocol_id() == proto_id).then_some(sid))
            .expect("surface must be indexed in object_map")
    }

    fn disconnect_wprsc(&mut self) {
        let conn_id = self.conn_id;
        self.state.serializer.disconnect_test_client(conn_id);
        self.state.handle_event(conn_id, RecvType::Disconnected);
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
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_toplevel_tag_v1_pre_commit_live_dedup_clear_destroy_and_reconnect_wire() {
    let mut h = TagWireHarness::new(true);
    let (global_name, global_version) = h
        .client_data
        .toplevel_tag_global
        .expect("wprsd must advertise xdg_toplevel_tag_manager_v1.");
    assert_eq!(
        global_version, 1,
        "wprsd must advertise xdg_toplevel_tag_manager_v1 at version 1."
    );
    let tag_mgr = h
        .client_data
        .toplevel_tag_manager
        .clone()
        .expect("wprsd must bind xdg_toplevel_tag_manager_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    // 1. Pre-commit `set_toplevel_tag` and `set_toplevel_description` are
    //    stored on `TrackedSurfaceState` without emitting live wire requests or
    //    extra `object_map` entries, and arrive on the initial commit.
    let surface_a = compositor.create_surface(&h.qh, ());
    let xdg_a = xdg_wm_base.get_xdg_surface(&surface_a, &h.qh, ());
    let tl_a = xdg_a.get_toplevel(&h.qh, ());
    h.roundtrip();
    let sid_a = h.server_surface_id(&surface_a);
    let object_map_len_before = h.state.object_map.len();
    h.drain_requests();

    tag_mgr.set_toplevel_tag(&tl_a, "settings".to_string());
    tag_mgr.set_toplevel_description(&tl_a, "Application Settings".to_string());
    // Repeated identical values pre-commit are deduplicated.
    tag_mgr.set_toplevel_tag(&tl_a, "settings".to_string());
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Pre-commit tag/description updates must not emit wire traffic before initial commit."
    );
    assert_eq!(h.state.object_map.len(), object_map_len_before);

    // Pre-commit set + clear before initial commit delivers `None`.
    let surface_b = compositor.create_surface(&h.qh, ());
    let xdg_b = xdg_wm_base.get_xdg_surface(&surface_b, &h.qh, ());
    let tl_b = xdg_b.get_toplevel(&h.qh, ());
    tag_mgr.set_toplevel_tag(&tl_b, "ephemeral".to_string());
    tag_mgr.set_toplevel_tag(&tl_b, String::new());
    tag_mgr.set_toplevel_description(&tl_b, String::new());
    surface_a.commit();
    surface_b.commit();
    h.roundtrip();
    let sid_b = h.server_surface_id(&surface_b);

    let init_reqs = h.drain_requests();
    let cs_a = init_reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid_a => {
                let Some(Role::XdgToplevel(tl)) = &st.role else {
                    panic!("Expected XdgToplevel role on surface_a, got {:?}", st.role);
                };
                assert_eq!(tl.tag.as_deref(), Some("settings"));
                assert_eq!(tl.description.as_deref(), Some("Application Settings"));
                Some(*surface)
            },
            _ => None,
        })
        .expect("Initial commit for surface_a must include pre-commit tag and description.");
    assert!(
        init_reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid_b
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.tag.is_none() && tl.description.is_none()
                )
        )),
        "Pre-commit set-then-clear on surface_b must deliver tag=None, description=None: {init_reqs:?}"
    );

    // 2. Post-commit updates are immediate (no `wl_surface.commit()` needed),
    //    deduplicated, and empty strings clear to `None`.
    tag_mgr.set_toplevel_tag(&tl_a, "settings".to_string());
    tag_mgr.set_toplevel_description(&tl_a, "Application Settings".to_string());
    tag_mgr.set_toplevel_tag(&tl_b, String::new());
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Identical values and clearing an already-unset tag must be deduplicated."
    );

    tag_mgr.set_toplevel_tag(&tl_a, "e-mail composer".to_string());
    tag_mgr.set_toplevel_description(&tl_a, "Compose E-Mail".to_string());
    tag_mgr.set_toplevel_tag(&tl_a, "e-mail composer".to_string());
    tag_mgr.set_toplevel_tag(&tl_a, String::new());
    tag_mgr.set_toplevel_tag(&tl_a, String::new());
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::Toplevel(ToplevelRequest {
                surface: cs_a,
                payload: ToplevelRequestPayload::SetTag(Some("e-mail composer".to_string())),
            }),
            Request::Toplevel(ToplevelRequest {
                surface: cs_a,
                payload: ToplevelRequestPayload::SetDescription(Some("Compose E-Mail".to_string())),
            }),
            Request::Toplevel(ToplevelRequest {
                surface: cs_a,
                payload: ToplevelRequestPayload::SetTag(None),
            }),
        ]
    );

    // Subsequent unchanged bufferless commit after live updates emits nothing.
    surface_a.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "No-op bufferless commit after live tag updates must not re-send Surface commit."
    );

    // 3. Manager `destroy()` has no other effects: previously set tag and
    //    description remain stored and resync on reconnect.
    tag_mgr.destroy();
    assert!(
        h.try_roundtrip().is_none(),
        "Destroying xdg_toplevel_tag_manager_v1 must not trigger a protocol error."
    );

    // Re-bind a fresh manager and update while detached; reconnect syncs the
    // latest stored values automatically.
    let tag_mgr_2 = h
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind::<XdgToplevelTagManagerV1, _, _>(global_name, 1, &h.qh, ());
    h.disconnect_wprsc();
    tag_mgr_2.set_toplevel_tag(&tl_a, "detached-tag".to_string());
    tag_mgr_2.set_toplevel_description(&tl_a, String::new());
    tag_mgr_2.set_toplevel_description(&tl_b, "Detached B".to_string());
    h.roundtrip();

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    assert!(
        resync_reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid_a
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl))
                        if tl.tag.as_deref() == Some("detached-tag") && tl.description.is_none()
                )
        )),
        "Reconnect resync must reflect detached tag update and description clear on surface_a: {resync_reqs:?}"
    );
    assert!(
        resync_reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid_b
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl))
                        if tl.tag.is_none() && tl.description.as_deref() == Some("Detached B")
                )
        )),
        "Reconnect resync must reflect detached description update on surface_b: {resync_reqs:?}"
    );

    // 4. Dead `xdg_toplevel` (`!is_alive()`) is ignored cleanly, and recreating
    //    a fresh `xdg_toplevel` on the same `wl_surface` does not inherit stale
    //    tags from the destroyed toplevel.
    let server_tl_b = h
        .state
        .xdg_shell_state
        .toplevel_surfaces()
        .iter()
        .find(|ts| ts.wl_surface().id() == h.state.object_map[&sid_b])
        .expect("surface_b must be in known_toplevels")
        .xdg_toplevel()
        .clone();
    assert!(server_tl_b.is_alive());

    tl_b.destroy();
    h.roundtrip();
    h.drain_requests();
    assert!(!server_tl_b.is_alive());
    XdgToplevelTagHandler::set_tag(&mut h.state, server_tl_b.clone(), "dead-tag".to_string());
    XdgToplevelTagHandler::set_description(&mut h.state, server_tl_b, "dead-desc".to_string());
    assert!(
        h.drain_requests().is_empty(),
        "Tag/description calls for a dead xdg_toplevel must be ignored."
    );

    let tl_b2 = xdg_b.get_toplevel(&h.qh, ());
    surface_b.commit();
    h.roundtrip();
    let recreate_reqs = h.drain_requests();
    assert!(
        recreate_reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid_b
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.tag.is_none() && tl.description.is_none()
                )
        )),
        "Recreated xdg_toplevel on the same wl_surface must start with clean tag/description: {recreate_reqs:?}"
    );

    tl_b2.destroy();
    xdg_b.destroy();
    surface_b.destroy();
    tl_a.destroy();
    xdg_a.destroy();
    surface_a.destroy();
    tag_mgr_2.destroy();
    assert!(h.try_roundtrip().is_none());
}
