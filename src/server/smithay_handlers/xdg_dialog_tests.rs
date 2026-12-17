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
use std::time::Duration;

use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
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
use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_dialog_v1;
use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_wm_dialog_v1;
use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_wm_dialog_v1::XdgWmDialogV1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;

use super::*;
use crate::serialization::RecvType;
use crate::serialization::Serializer;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::server::smithay_handlers::ClientState;

#[test]
fn test_xdg_dialog_registry_lifecycle_already_used_recreate_and_inert_after_toplevel_destroy() {
    let mut reg: XdgDialogRegistry<u32, &'static str> = XdgDialogRegistry::new();
    assert_eq!(reg.live_dialog_count(), 0);
    assert!(!reg.has_dialog_for_toplevel(&10));

    // Create a dialog for toplevel 10; duplicate creation is rejected.
    let h1 = reg
        .create(10, "tl-10")
        .expect("First dialog on toplevel 10 must succeed.");
    assert_eq!(reg.live_dialog_count(), 1);
    assert!(reg.has_dialog_for_toplevel(&10));
    assert_eq!(reg.target(h1), Some(&"tl-10"));
    assert_eq!(reg.create(10, "tl-10-dup"), None);

    // Explicit destroy removes the mapping (idempotent) and permits re-creation.
    assert_eq!(reg.destroy_dialog(h1), Some("tl-10"));
    assert_eq!(reg.destroy_dialog(h1), None);
    assert_eq!(reg.live_dialog_count(), 0);
    assert!(!reg.has_dialog_for_toplevel(&10));
    assert_eq!(reg.target(h1), None);

    let h2 = reg
        .create(10, "tl-10-second")
        .expect("Recreating dialog after destroy must succeed.");
    assert_ne!(h1, h2);
    assert_eq!(reg.live_dialog_count(), 1);

    // Destroying the toplevel detaches h2 so h2 becomes strictly inert even if
    // the client later reuses key 10 for a brand-new toplevel.
    assert_eq!(reg.on_toplevel_destroyed(&10), Some("tl-10-second"));
    assert_eq!(reg.on_toplevel_destroyed(&10), None);
    assert_eq!(reg.live_dialog_count(), 0);
    assert_eq!(reg.target(h2), None);

    let h3 = reg
        .create(10, "tl-10-reused")
        .expect("New toplevel reusing key 10 must be allowed to create a dialog.");
    assert_eq!(reg.live_dialog_count(), 1);

    // Late destroy on stale inert handle h2 must not affect h3.
    assert_eq!(reg.destroy_dialog(h2), None);
    assert_eq!(reg.live_dialog_count(), 1);
    assert_eq!(reg.target(h3), Some(&"tl-10-reused"));

    assert_eq!(reg.destroy_dialog(h3), Some("tl-10-reused"));
    assert_eq!(reg.live_dialog_count(), 0);
}

#[derive(Default)]
struct DialogWireClientData {
    registry: Option<wl_registry::WlRegistry>,
    compositor: Option<wl_compositor::WlCompositor>,
    xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
    xdg_dialog_global: Option<(u32, u32)>,
    xdg_wm_dialog: Option<XdgWmDialogV1>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for DialogWireClientData {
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
                "xdg_wm_dialog_v1" => {
                    state.xdg_dialog_global = Some((name, version));
                    state.xdg_wm_dialog = Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for DialogWireClientData {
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

delegate_noop!(DialogWireClientData: ignore wl_compositor::WlCompositor);
delegate_noop!(DialogWireClientData: ignore wl_surface::WlSurface);
delegate_noop!(DialogWireClientData: ignore xdg_wm_base::XdgWmBase);
delegate_noop!(DialogWireClientData: ignore xdg_surface::XdgSurface);
delegate_noop!(DialogWireClientData: ignore xdg_toplevel::XdgToplevel);
delegate_noop!(DialogWireClientData: ignore XdgWmDialogV1);
delegate_noop!(DialogWireClientData: ignore xdg_dialog_v1::XdgDialogV1);

struct DialogWireHarness {
    display: Display<WprsServerState>,
    _event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: crate::serialization::PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Connection,
    queue: EventQueue<DialogWireClientData>,
    qh: QueueHandle<DialogWireClientData>,
    client_data: DialogWireClientData,
}

impl DialogWireHarness {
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
            client_data: DialogWireClientData {
                registry: Some(reg),
                ..DialogWireClientData::default()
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
fn test_xdg_dialog_v1_lifecycle_pre_commit_live_dedup_destroy_recreate_inert_and_reconnect_wire() {
    let mut h = DialogWireHarness::new(true);
    let (global_name, global_version) = h
        .client_data
        .xdg_dialog_global
        .expect("wprsd must advertise xdg_wm_dialog_v1.");
    assert_eq!(
        global_version, 1,
        "wprsd must advertise xdg_wm_dialog_v1 at version 1."
    );
    let wm_dialog = h
        .client_data
        .xdg_wm_dialog
        .clone()
        .expect("wprsd must bind xdg_wm_dialog_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    // 1. Pre-commit dialog creation / set_modal / destroy stays on
    //    `TrackedSurfaceState` without emitting live wire traffic or extra
    //    `object_map` entries, and arrives on initial commit (both with and
    //    without a parent toplevel).
    let parent_surface = compositor.create_surface(&h.qh, ());
    let parent_xdg = xdg_wm_base.get_xdg_surface(&parent_surface, &h.qh, ());
    let parent_tl = parent_xdg.get_toplevel(&h.qh, ());
    parent_surface.commit();

    let surf_modal = compositor.create_surface(&h.qh, ());
    let xdg_modal = xdg_wm_base.get_xdg_surface(&surf_modal, &h.qh, ());
    let tl_modal = xdg_modal.get_toplevel(&h.qh, ());
    tl_modal.set_parent(Some(&parent_tl));

    let surf_modeless = compositor.create_surface(&h.qh, ());
    let xdg_modeless = xdg_wm_base.get_xdg_surface(&surf_modeless, &h.qh, ());
    let tl_modeless = xdg_modeless.get_toplevel(&h.qh, ());

    let surf_cleared = compositor.create_surface(&h.qh, ());
    let xdg_cleared = xdg_wm_base.get_xdg_surface(&surf_cleared, &h.qh, ());
    let tl_cleared = xdg_cleared.get_toplevel(&h.qh, ());
    h.roundtrip();
    let sid_parent = h.server_surface_id(&parent_surface);
    let sid_modal = h.server_surface_id(&surf_modal);
    let sid_modeless = h.server_surface_id(&surf_modeless);
    let sid_cleared = h.server_surface_id(&surf_cleared);
    let object_map_len_before = h.state.object_map.len();
    h.drain_requests();

    let dlg_modal = wm_dialog.get_xdg_dialog(&tl_modal, &h.qh, ());
    dlg_modal.set_modal();
    dlg_modal.set_modal();

    let dlg_modeless = wm_dialog.get_xdg_dialog(&tl_modeless, &h.qh, ());
    dlg_modeless.unset_modal();

    let dlg_ephemeral = wm_dialog.get_xdg_dialog(&tl_cleared, &h.qh, ());
    dlg_ephemeral.set_modal();
    dlg_ephemeral.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Pre-commit xdg_dialog_v1 operations must not emit wire traffic before initial commit."
    );
    assert_eq!(h.state.object_map.len(), object_map_len_before);
    assert_eq!(h.state.xdg_dialog_manager_state.live_dialog_count(), 2);

    surf_modal.commit();
    surf_modeless.commit();
    surf_cleared.commit();
    h.roundtrip();

    let init_reqs = h.drain_requests();
    let client_id = init_reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid_modal => {
                let Some(Role::XdgToplevel(tl)) = &st.role else {
                    panic!("Expected XdgToplevel role on surf_modal, got {:?}", st.role);
                };
                assert_eq!(
                    tl.parent,
                    Some(ClientSurface {
                        client: surface.client,
                        surface: sid_parent,
                    })
                );
                assert_eq!(tl.dialog_hint, DialogHint::Modal);
                Some(surface.client)
            },
            _ => None,
        })
        .expect("Initial commit for surf_modal must include DialogHint::Modal.");
    assert!(
        init_reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid_modeless
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl))
                        if tl.parent.is_none() && tl.dialog_hint == DialogHint::Dialog
                )
        )),
        "Initial commit for surf_modeless without parent must still carry DialogHint::Dialog: {init_reqs:?}"
    );
    assert!(
        init_reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid_cleared
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.dialog_hint == DialogHint::None
                )
        )),
        "Pre-commit create+set_modal+destroy must deliver DialogHint::None: {init_reqs:?}"
    );

    let cs_modal = ClientSurface {
        client: client_id,
        surface: sid_modal,
    };
    let cs_modeless = ClientSurface {
        client: client_id,
        surface: sid_modeless,
    };
    let cs_cleared = ClientSurface {
        client: client_id,
        surface: sid_cleared,
    };

    // 2. Live updates are immediate (no wl_surface.commit()), deduplicated,
    //    and xdg_dialog_v1.destroy() resets to None and allows immediate
    //    re-creation on the same xdg_toplevel.
    dlg_modal.set_modal();
    dlg_modeless.unset_modal();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Repeated identical modal state requests must be deduplicated."
    );

    dlg_modal.unset_modal();
    dlg_modal.unset_modal();
    dlg_modal.set_modal();
    dlg_modal.destroy();
    let dlg_modal_2 = wm_dialog.get_xdg_dialog(&tl_modal, &h.qh, ());
    dlg_modal_2.set_modal();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::Toplevel(ToplevelRequest {
                surface: cs_modal,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
            }),
            Request::Toplevel(ToplevelRequest {
                surface: cs_modal,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
            }),
            Request::Toplevel(ToplevelRequest {
                surface: cs_modal,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::None),
            }),
            Request::Toplevel(ToplevelRequest {
                surface: cs_modal,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
            }),
            Request::Toplevel(ToplevelRequest {
                surface: cs_modal,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
            }),
        ]
    );

    // Unchanged bufferless commit after live dialog updates emits nothing.
    surf_modal.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "No-op bufferless commit after live dialog updates must not re-send Surface commit."
    );

    // 3. `xdg_wm_dialog_v1.destroy()` leaves existing `xdg_dialog_v1` objects
    //    fully operational per spec.
    dlg_modeless.set_modal();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            surface: cs_modeless,
            payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
        })]
    );

    wm_dialog.destroy();
    dlg_modeless.unset_modal();
    assert!(
        h.try_roundtrip().is_none(),
        "Destroying xdg_wm_dialog_v1 must not affect live xdg_dialog_v1 objects."
    );
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            surface: cs_modeless,
            payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
        })]
    );

    // 4. Detached updates persist on `TrackedSurfaceState` and resync cleanly
    //    when `wprsc` reconnects.
    let wm_dialog_2 = h
        .client_data
        .registry
        .as_ref()
        .unwrap()
        .bind::<XdgWmDialogV1, _, _>(global_name, 1, &h.qh, ());
    h.disconnect_wprsc();
    dlg_modeless.set_modal();
    dlg_modal_2.unset_modal();
    let dlg_cleared_2 = wm_dialog_2.get_xdg_dialog(&tl_cleared, &h.qh, ());
    h.roundtrip();

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    for (sid, expected) in [
        (sid_parent, DialogHint::None),
        (sid_modal, DialogHint::Dialog),
        (sid_modeless, DialogHint::Modal),
        (sid_cleared, DialogHint::Dialog),
    ] {
        assert!(
            resync_reqs.iter().any(|req| matches!(
                req,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(st),
                }) if surface.surface == sid
                    && matches!(&st.role, Some(Role::XdgToplevel(tl)) if tl.dialog_hint == expected)
            )),
            "Reconnect resync for {sid:?} must carry {expected:?}: {resync_reqs:?}"
        );
    }

    // 5. Destroying `xdg_toplevel` while its `xdg_dialog_v1` still exists makes
    //    that `xdg_dialog_v1` strictly inert: a recreated `xdg_toplevel` on the
    //    same `wl_surface` starts with `DialogHint::None`, can create its own
    //    `xdg_dialog_v1`, and late requests on the old inert dialog cannot
    //    mutate or suppress callbacks on the new toplevel.
    tl_cleared.destroy();
    h.roundtrip();
    h.drain_requests();
    assert_eq!(h.state.xdg_dialog_manager_state.live_dialog_count(), 2);

    // Late requests on inert `dlg_cleared_2` before recreating toplevel emit nothing.
    dlg_cleared_2.set_modal();
    dlg_cleared_2.unset_modal();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Inert xdg_dialog_v1 after xdg_toplevel.destroy must not emit wire requests."
    );

    let tl_cleared_2 = xdg_cleared.get_toplevel(&h.qh, ());
    surf_cleared.commit();
    h.roundtrip();
    let recreate_reqs = h.drain_requests();
    assert!(
        recreate_reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid_cleared
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.dialog_hint == DialogHint::None
                )
        )),
        "Recreated xdg_toplevel must start with DialogHint::None: {recreate_reqs:?}"
    );

    let dlg_cleared_new = wm_dialog_2.get_xdg_dialog(&tl_cleared_2, &h.qh, ());
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            surface: cs_cleared,
            payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
        })]
    );

    // Late `set_modal` and `destroy` on the OLD inert `dlg_cleared_2` must
    // neither emit wire traffic nor corrupt the live `dlg_cleared_new`.
    dlg_cleared_2.set_modal();
    dlg_cleared_2.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Old inert xdg_dialog_v1 must not affect a recreated toplevel on the same wl_surface."
    );

    // Live `dlg_cleared_new` still transitions cleanly to Modal and None.
    dlg_cleared_new.set_modal();
    dlg_cleared_new.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::Toplevel(ToplevelRequest {
                surface: cs_cleared,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
            }),
            Request::Toplevel(ToplevelRequest {
                surface: cs_cleared,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::None),
            }),
        ]
    );

    // Clean teardown leaves zero live dialogs.
    dlg_modal_2.destroy();
    dlg_modeless.destroy();
    tl_cleared_2.destroy();
    xdg_cleared.destroy();
    surf_cleared.destroy();
    tl_modeless.destroy();
    xdg_modeless.destroy();
    surf_modeless.destroy();
    tl_modal.destroy();
    xdg_modal.destroy();
    surf_modal.destroy();
    parent_tl.destroy();
    parent_xdg.destroy();
    parent_surface.destroy();
    wm_dialog_2.destroy();
    assert!(h.try_roundtrip().is_none());
    assert_eq!(h.state.xdg_dialog_manager_state.live_dialog_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_dialog_v1_already_used_protocol_error_wire() {
    let mut h = DialogWireHarness::new(true);
    let wm_dialog = h
        .client_data
        .xdg_wm_dialog
        .clone()
        .expect("wprsd must bind xdg_wm_dialog_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surface = xdg_wm_base.get_xdg_surface(&surface, &h.qh, ());
    let toplevel = xdg_surface.get_toplevel(&h.qh, ());
    let dialog_1 = wm_dialog.get_xdg_dialog(&toplevel, &h.qh, ());
    h.roundtrip();
    assert_eq!(h.state.xdg_dialog_manager_state.live_dialog_count(), 1);

    // Second `get_xdg_dialog` on the same `xdg_toplevel` must raise
    // `xdg_wm_dialog_v1::Error::AlreadyUsed`.
    let dialog_2 = wm_dialog.get_xdg_dialog(&toplevel, &h.qh, ());
    let err = h
        .try_roundtrip()
        .expect("Duplicate get_xdg_dialog on the same xdg_toplevel must raise AlreadyUsed.");
    assert_eq!(err.object_interface, "xdg_wm_dialog_v1");
    assert_eq!(err.code, xdg_wm_dialog_v1::Error::AlreadyUsed as u32);

    // Dropping the errored client cleans up all live dialog registry entries
    // via `Dispatch::destroyed` / `toplevel_destroyed`.
    drop((
        dialog_1,
        dialog_2,
        toplevel,
        xdg_surface,
        surface,
        wm_dialog,
        compositor,
        xdg_wm_base,
    ));
    let DialogWireHarness {
        mut display,
        mut state,
        conn,
        queue,
        qh,
        client_data,
        ..
    } = h;
    drop((client_data, qh, queue, conn));
    display.dispatch_clients(&mut state).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(state.xdg_dialog_manager_state.live_dialog_count(), 0);
}
