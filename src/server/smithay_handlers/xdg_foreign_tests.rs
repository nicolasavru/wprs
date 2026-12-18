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

//! Pure unit tests for [`XdgForeignRegistry`] and server wire tests for
//! `xdg_foreign` (`zxdg_exporter_v2` / `zxdg_importer_v2`).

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
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_exported_v2;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_exported_v2::ZxdgExportedV2;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_exporter_v2;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_exporter_v2::ZxdgExporterV2;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_imported_v2;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_imported_v2::ZxdgImportedV2;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_importer_v2::ZxdgImporterV2;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;

use super::DestroyedImport;
use super::RevokedExport;
use super::XdgForeignRegistry;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::Serializer;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::xdg_shell::ToplevelRequest;
use crate::serialization::xdg_shell::ToplevelRequestPayload;
use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

#[test]
fn test_export_generates_unique_hex_handles_and_supports_multiple_exports_per_surface() {
    let mut reg: XdgForeignRegistry<u32, &'static str, &'static str> = XdgForeignRegistry::new();
    let (e1, h1) = reg.export_surface(10, "surf-10");
    let (e2, h2) = reg.export_surface(10, "surf-10");

    assert_ne!(e1, e2);
    assert_ne!(h1, h2);
    assert_eq!(h1.len(), 32);
    assert_eq!(h2.len(), 32);
    assert!(h1.bytes().all(|b| b.is_ascii_hexdigit()));
    assert!(h2.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(reg.live_export_count(), 2);
    assert_eq!(reg.export_for_handle(&h1), Some((e1, &"surf-10")));
    assert_eq!(reg.export_for_handle(&h2), Some((e2, &"surf-10")));

    // Revoking one export leaves the sibling export of the same surface intact.
    assert_eq!(
        reg.revoke_export(e1),
        Some(RevokedExport {
            imports: Vec::new(),
            invalidated_children: Vec::new(),
        }),
    );
    assert_eq!(reg.revoke_export(e1), None);
    assert_eq!(reg.export_for_handle(&h1), None);
    assert_eq!(reg.export_for_handle(&h2), Some((e2, &"surf-10")));
    assert_eq!(reg.live_export_count(), 1);
}

#[test]
fn test_generate_foreign_handle_csprng_non_zero_and_unique() {
    let mut seen = std::collections::HashSet::new();
    for _ in 0..32 {
        let handle = super::generate_foreign_handle();
        assert_eq!(handle.len(), 32);
        assert!(
            handle
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        );
        assert_ne!(handle, "0".repeat(32));
        assert!(seen.insert(handle));
    }
}

#[test]
fn test_multiple_imports_and_multiple_children_invalidated_on_revoke_and_import_destroy() {
    let mut reg: XdgForeignRegistry<u32, &'static str, &'static str> = XdgForeignRegistry::new();
    let (export_id, handle) = reg.export_surface(1, "parent-1");

    assert_eq!(reg.import_handle("nonexistent", "bad"), None);

    let imp1 = reg.import_handle(&handle, "imp-1").unwrap();
    let imp2 = reg.import_handle(&handle, "imp-2").unwrap();
    assert_eq!(reg.live_import_count(), 2);
    assert_eq!(reg.parent_for_import(imp1), Some((&1, &"parent-1")));
    assert_eq!(reg.parent_for_import(imp2), Some((&1, &"parent-1")));

    // `imp1` parents two children; `imp2` parents a third child.
    assert!(reg.record_child(imp1, 20));
    assert!(reg.record_child(imp1, 10));
    assert!(reg.record_child(imp2, 30));
    assert_eq!(reg.active_child_relationship_count(), 3);

    // Destroying `imp1` invalidates only `imp1`'s children (in deterministic
    // sorted key order) and is idempotent.
    assert_eq!(
        reg.destroy_import(imp1),
        Some(DestroyedImport {
            exported_surface: "parent-1",
            invalidated_children: vec![10, 20],
        }),
    );
    assert_eq!(reg.destroy_import(imp1), None);
    assert!(!reg.record_child(imp1, 99));
    assert_eq!(reg.live_import_count(), 1);
    assert_eq!(reg.active_child_relationship_count(), 1);

    // Revoking the export notifies `imp2` and invalidates child 30.
    assert_eq!(
        reg.revoke_export(export_id),
        Some(RevokedExport {
            imports: vec!["imp-2"],
            invalidated_children: vec![(30, "parent-1")],
        }),
    );
    assert_eq!(reg.live_export_count(), 0);
    assert_eq!(reg.live_import_count(), 0);
    assert_eq!(reg.active_child_relationship_count(), 0);
    assert_eq!(reg.import_handle(&handle, "late"), None);
}

#[test]
fn test_child_reattribution_and_native_detach_prevent_stale_invalidation() {
    let mut reg: XdgForeignRegistry<u32, &'static str, &'static str> = XdgForeignRegistry::new();
    let (e1, h1) = reg.export_surface(1, "p1");
    let (e2, h2) = reg.export_surface(2, "p2");

    let imp1 = reg.import_handle(&h1, "imp-1").unwrap();
    let imp2 = reg.import_handle(&h2, "imp-2").unwrap();

    // Child 10 starts under `imp1`, then re-parents under `imp2`.
    assert!(reg.record_child(imp1, 10));
    assert!(reg.record_child(imp2, 10));
    assert_eq!(reg.active_child_relationship_count(), 1);

    // Revoking `e1` must notify `imp1` without clearing child 10.
    assert_eq!(
        reg.revoke_export(e1),
        Some(RevokedExport {
            imports: vec!["imp-1"],
            invalidated_children: Vec::new(),
        }),
    );
    assert_eq!(reg.active_child_relationship_count(), 1);

    // Native `xdg_toplevel.set_parent` detaches child 10 from `imp2`.
    assert!(reg.detach_child(&10));
    assert!(!reg.detach_child(&10));
    assert_eq!(reg.active_child_relationship_count(), 0);

    // Revoking `e2` notifies `imp2` without touching child 10.
    assert_eq!(
        reg.revoke_export(e2),
        Some(RevokedExport {
            imports: vec!["imp-2"],
            invalidated_children: Vec::new(),
        }),
    );
    assert_eq!(reg.live_export_count(), 0);
    assert_eq!(reg.live_import_count(), 0);
}

#[test]
fn test_surface_destroyed_detaches_child_and_revokes_all_exports_in_chain() {
    // Chain: surface 1 -> surface 2 -> surface 3 (surface 2 is both child of 1
    // and exported twice as parent of 3 and 4).
    let mut reg: XdgForeignRegistry<u32, &'static str, &'static str> = XdgForeignRegistry::new();
    let (e1, h1) = reg.export_surface(1, "s1");
    let (_, h2a) = reg.export_surface(2, "s2");
    let (_, h2b) = reg.export_surface(2, "s2");

    let imp1 = reg.import_handle(&h1, "imp-1").unwrap();
    let imp2a = reg.import_handle(&h2a, "imp-2a").unwrap();
    let imp2b = reg.import_handle(&h2b, "imp-2b").unwrap();

    assert!(reg.record_child(imp1, 2));
    assert!(reg.record_child(imp2a, 3));
    assert!(reg.record_child(imp2b, 4));

    // Destroying middle surface 2 detaches it from `imp1` and revokes both
    // exports of surface 2.
    assert_eq!(
        reg.on_surface_destroyed(&2),
        RevokedExport {
            imports: vec!["imp-2a", "imp-2b"],
            invalidated_children: vec![(3, "s2"), (4, "s2")],
        },
    );
    assert_eq!(reg.live_export_count(), 1);
    assert_eq!(reg.live_import_count(), 1);
    assert_eq!(reg.active_child_relationship_count(), 0);

    // Revoking e1 later notifies `imp1` with no stale child 2.
    assert_eq!(
        reg.revoke_export(e1),
        Some(RevokedExport {
            imports: vec!["imp-1"],
            invalidated_children: Vec::new(),
        }),
    );
    assert_eq!(reg.live_export_count(), 0);
    assert_eq!(reg.live_import_count(), 0);
}

#[derive(Default)]
struct ForeignWireClientData {
    _registry: Option<wl_registry::WlRegistry>,
    compositor: Option<wl_compositor::WlCompositor>,
    xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
    xdg_exporter_global: Option<(u32, u32)>,
    xdg_exporter: Option<ZxdgExporterV2>,
    xdg_importer_global: Option<(u32, u32)>,
    xdg_importer: Option<ZxdgImporterV2>,
    exported_handles: Vec<(u32, String)>,
    imported_destroyed: Vec<u32>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for ForeignWireClientData {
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
                "zxdg_exporter_v2" => {
                    state.xdg_exporter_global = Some((name, version));
                    state.xdg_exporter = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "zxdg_importer_v2" => {
                    state.xdg_importer_global = Some((name, version));
                    state.xdg_importer = Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for ForeignWireClientData {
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

impl Dispatch<ZxdgExportedV2, ()> for ForeignWireClientData {
    fn event(
        state: &mut Self,
        proxy: &ZxdgExportedV2,
        event: <ZxdgExportedV2 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zxdg_exported_v2::Event::Handle { handle } = event {
            state
                .exported_handles
                .push((proxy.id().protocol_id(), handle));
        }
    }
}

impl Dispatch<ZxdgImportedV2, ()> for ForeignWireClientData {
    fn event(
        state: &mut Self,
        proxy: &ZxdgImportedV2,
        event: <ZxdgImportedV2 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zxdg_imported_v2::Event::Destroyed = event {
            state.imported_destroyed.push(proxy.id().protocol_id());
        }
    }
}

delegate_noop!(ForeignWireClientData: ignore wl_compositor::WlCompositor);
delegate_noop!(ForeignWireClientData: ignore wl_surface::WlSurface);
delegate_noop!(ForeignWireClientData: ignore xdg_wm_base::XdgWmBase);
delegate_noop!(ForeignWireClientData: ignore xdg_surface::XdgSurface);
delegate_noop!(ForeignWireClientData: ignore xdg_toplevel::XdgToplevel);
delegate_noop!(ForeignWireClientData: ignore ZxdgExporterV2);
delegate_noop!(ForeignWireClientData: ignore ZxdgImporterV2);

struct ExtraForeignClient {
    conn: Connection,
    queue: EventQueue<ForeignWireClientData>,
    qh: QueueHandle<ForeignWireClientData>,
    client_data: ForeignWireClientData,
}

struct ForeignWireHarness {
    display: Display<WprsServerState>,
    _event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: crate::serialization::PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Option<Connection>,
    queue: Option<EventQueue<ForeignWireClientData>>,
    qh: QueueHandle<ForeignWireClientData>,
    client_data: ForeignWireClientData,
}

impl Drop for ForeignWireHarness {
    fn drop(&mut self) {
        // Close the client socket and dispatch EOF before `display` drops so
        // Smithay clears `PrivateSurfaceData`'s self-referential `children`
        // entries instead of leaking `WlSurface`s under LeakSanitizer.
        drop(std::mem::take(&mut self.client_data));
        self.queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl ForeignWireHarness {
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
            conn: Some(conn),
            queue: Some(queue),
            qh,
            client_data: ForeignWireClientData {
                _registry: Some(reg),
                ..ForeignWireClientData::default()
            },
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn add_extra_client(&mut self) -> ExtraForeignClient {
        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        self.display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(self.state.serializer.writer())),
            )
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let queue = conn.new_event_queue();
        let qh = queue.handle();
        let reg = conn.display().get_registry(&qh, ());
        let mut extra = ExtraForeignClient {
            conn,
            queue,
            qh,
            client_data: ForeignWireClientData {
                _registry: Some(reg),
                ..ForeignWireClientData::default()
            },
        };
        self.roundtrip_extra(&mut extra);
        self.roundtrip_extra(&mut extra);
        extra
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
        for _ in 0..64 {
            let _ = conn.flush();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = queue.prepare_read() {
                let _ = guard.read();
            }
            let _ = queue.dispatch_pending(&mut self.client_data);
            if let Some(err) = conn.protocol_error() {
                return Some(err);
            }
            if done.load(Ordering::Acquire) {
                return None;
            }
        }
        panic!("ForeignWireHarness::try_roundtrip timed out");
    }

    fn roundtrip_extra(&mut self, extra: &mut ExtraForeignClient) {
        let err = self.try_roundtrip_extra(extra);
        assert!(err.is_none(), "unexpected protocol error: {err:?}");
    }

    fn try_roundtrip_extra(&mut self, extra: &mut ExtraForeignClient) -> Option<ProtocolError> {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = extra.conn.display().sync(&extra.qh, Arc::clone(&done));
        for _ in 0..64 {
            let _ = extra.conn.flush();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = extra.queue.prepare_read() {
                let _ = guard.read();
            }
            let _ = extra.queue.dispatch_pending(&mut extra.client_data);
            if let Some(err) = extra.conn.protocol_error() {
                return Some(err);
            }
            if done.load(Ordering::Acquire) {
                return None;
            }
        }
        panic!("ForeignWireHarness::try_roundtrip_extra timed out");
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

    fn disconnect_wprsc(&mut self) {
        let conn_id = self.conn_id;
        self.state.serializer.disconnect_test_client(conn_id);
        self.state.handle_event(conn_id, RecvType::Disconnected);
        self.drain_requests();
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

fn extract_committed_surface(requests: &[Request]) -> ClientSurface {
    requests
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            }) => Some(*surface),
            _ => None,
        })
        .expect("Expected a SurfaceRequestPayload::Commit in wire requests.")
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_foreign_v2_cross_client_pre_commit_live_multi_import_revoke_and_reconnect_ordering() {
    let mut h = ForeignWireHarness::new(true);
    let mut importer_client = h.add_extra_client();

    assert_eq!(
        h.client_data.xdg_exporter_global.map(|(_, v)| v),
        Some(1),
        "wprsd must advertise zxdg_exporter_v2 at version 1."
    );
    assert_eq!(
        h.client_data.xdg_importer_global.map(|(_, v)| v),
        Some(1),
        "wprsd must advertise zxdg_importer_v2 at version 1."
    );
    assert_eq!(
        importer_client
            .client_data
            .xdg_exporter_global
            .map(|(_, v)| v),
        Some(1)
    );
    assert_eq!(
        importer_client
            .client_data
            .xdg_importer_global
            .map(|(_, v)| v),
        Some(1)
    );

    let exporter = h.client_data.xdg_exporter.clone().unwrap();
    let comp_a = h.client_data.compositor.clone().unwrap();
    let xdg_a = h.client_data.xdg_wm_base.clone().unwrap();

    let importer = importer_client.client_data.xdg_importer.clone().unwrap();
    let comp_b = importer_client.client_data.compositor.clone().unwrap();
    let xdg_b = importer_client.client_data.xdg_wm_base.clone().unwrap();

    // 1. Create and commit Client B's child `C_live` FIRST (before Client A's
    //    parent `P` exists) so creation order is reversed for reconnect test.
    let c_live_surf = comp_b.create_surface(&importer_client.qh, ());
    let c_live_xdg = xdg_b.get_xdg_surface(&c_live_surf, &importer_client.qh, ());
    let _c_live_tl = c_live_xdg.get_toplevel(&importer_client.qh, ());
    c_live_surf.commit();
    h.roundtrip_extra(&mut importer_client);
    let c_live_cs = extract_committed_surface(&h.drain_requests());

    // 2. Create and commit Client A's parent `P`, then export it.
    let p_surf = comp_a.create_surface(&h.qh, ());
    let p_xdg = xdg_a.get_xdg_surface(&p_surf, &h.qh, ());
    let _p_tl = p_xdg.get_toplevel(&h.qh, ());
    p_surf.commit();
    h.roundtrip();
    let p_cs = extract_committed_surface(&h.drain_requests());
    assert_ne!(
        p_cs.client, c_live_cs.client,
        "Exporter and importer must be distinct remote Wayland clients."
    );

    let exported = exporter.export_toplevel(&p_surf, &h.qh, ());
    h.roundtrip();
    let (_, handle) = h
        .client_data
        .exported_handles
        .pop()
        .expect("zxdg_exporter_v2.export_toplevel must immediately emit handle.");
    assert_eq!(handle.len(), 32);
    assert_eq!(h.state.xdg_foreign_state.live_export_count(), 1);
    assert!(
        h.drain_requests().is_empty(),
        "Exporting a toplevel alone must not emit wire traffic."
    );

    // 3. Invalid/unknown handle immediately sends `zxdg_imported_v2.destroyed`,
    //    and subsequent `set_parent_of` on it is an inert no-op.
    let bad_import =
        importer.import_toplevel("no-such-handle".to_string(), &importer_client.qh, ());
    let bad_import_id = bad_import.id().protocol_id();
    bad_import.set_parent_of(&c_live_surf);
    h.roundtrip_extra(&mut importer_client);
    assert_eq!(
        importer_client.client_data.imported_destroyed,
        vec![bad_import_id]
    );
    importer_client.client_data.imported_destroyed.clear();
    assert!(
        h.drain_requests().is_empty(),
        "Inert set_parent_of on invalid handle must emit no wire requests."
    );
    bad_import.destroy();
    h.roundtrip_extra(&mut importer_client);

    // 4. Import the handle TWICE on Client B (`imp1` and `imp2`).
    let imp1 = importer.import_toplevel(handle.clone(), &importer_client.qh, ());
    let imp2 = importer.import_toplevel(handle.clone(), &importer_client.qh, ());
    let imp1_id = imp1.id().protocol_id();
    let imp2_id = imp2.id().protocol_id();
    h.roundtrip_extra(&mut importer_client);
    assert!(importer_client.client_data.imported_destroyed.is_empty());
    assert_eq!(h.state.xdg_foreign_state.live_import_count(), 2);

    // 5. Live post-commit `set_parent_of(C_live)` emits immediate `SetParent`
    //    without a commit on `C_live`; duplicate calls are deduplicated.
    imp1.set_parent_of(&c_live_surf);
    imp1.set_parent_of(&c_live_surf);
    h.roundtrip_extra(&mut importer_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            surface: c_live_cs,
            payload: ToplevelRequestPayload::SetParent(Some(p_cs)),
        })]
    );

    // 6. Second child `C_second` under `imp1` + pre-commit child `C_pre` under
    //    `imp2`: pre-commit `set_parent_of` emits zero wire traffic before
    //    initial commit, and initial commit carries `parent: Some(p_cs)`.
    let c_second_surf = comp_b.create_surface(&importer_client.qh, ());
    let c_second_xdg = xdg_b.get_xdg_surface(&c_second_surf, &importer_client.qh, ());
    let _c_second_tl = c_second_xdg.get_toplevel(&importer_client.qh, ());
    c_second_surf.commit();
    h.roundtrip_extra(&mut importer_client);
    let c_second_cs = extract_committed_surface(&h.drain_requests());
    imp1.set_parent_of(&c_second_surf);
    h.roundtrip_extra(&mut importer_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            surface: c_second_cs,
            payload: ToplevelRequestPayload::SetParent(Some(p_cs)),
        })]
    );

    let c_pre_surf = comp_b.create_surface(&importer_client.qh, ());
    let c_pre_xdg = xdg_b.get_xdg_surface(&c_pre_surf, &importer_client.qh, ());
    let _c_pre_tl = c_pre_xdg.get_toplevel(&importer_client.qh, ());
    imp2.set_parent_of(&c_pre_surf);
    h.roundtrip_extra(&mut importer_client);
    assert!(
        h.drain_requests().is_empty(),
        "Pre-commit set_parent_of must not emit wire traffic before initial commit."
    );
    assert_eq!(
        h.state.xdg_foreign_state.active_child_relationship_count(),
        3
    );

    c_pre_surf.commit();
    h.roundtrip_extra(&mut importer_client);
    let pre_reqs = h.drain_requests();
    let c_pre_cs = pre_reqs
        .iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) => {
                let Some(Role::XdgToplevel(tl)) = &st.role else {
                    panic!("Expected XdgToplevel role, got {:?}", st.role);
                };
                assert_eq!(tl.parent, Some(p_cs));
                Some(*surface)
            },
            _ => None,
        })
        .expect("Initial commit for C_pre must include cross-client parent.");

    // 7. Reconnect resync must emit parent `P` strictly BEFORE `C_live`,
    //    `C_second`, and `C_pre` even though `C_live` was created before `P`.
    h.disconnect_wprsc();
    h.connect_wprsc();
    let resync_commits: Vec<(ClientSurface, Option<ClientSurface>)> = h
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) => {
                let parent = match st.role {
                    Some(Role::XdgToplevel(tl)) => tl.parent,
                    _ => None,
                };
                Some((surface, parent))
            },
            _ => None,
        })
        .collect();
    let p_idx = resync_commits
        .iter()
        .position(|&(cs, _)| cs == p_cs)
        .expect("Parent P missing from reconnect resync.");
    for child_cs in [c_live_cs, c_second_cs, c_pre_cs] {
        let child_idx = resync_commits
            .iter()
            .position(|&(cs, parent)| cs == child_cs && parent == Some(p_cs))
            .expect("Foreign child missing expected parent in reconnect resync.");
        assert!(
            p_idx < child_idx,
            "Parent P (idx {p_idx}) must sync strictly before foreign child {child_cs:?} (idx {child_idx}): {resync_commits:?}"
        );
    }

    // 8. Destroying `imp1` clears BOTH `C_live` and `C_second`, does NOT send
    //    `destroyed` back to `imp1`, and leaves `imp2` + `C_pre` intact.
    imp1.destroy();
    h.roundtrip_extra(&mut importer_client);
    assert!(importer_client.client_data.imported_destroyed.is_empty());
    let imp1_reqs = h.drain_requests();
    assert_eq!(imp1_reqs.len(), 2);
    assert!(imp1_reqs.contains(&Request::Toplevel(ToplevelRequest {
        surface: c_live_cs,
        payload: ToplevelRequestPayload::SetParent(None),
    })));
    assert!(imp1_reqs.contains(&Request::Toplevel(ToplevelRequest {
        surface: c_second_cs,
        payload: ToplevelRequestPayload::SetParent(None),
    })));
    assert_eq!(h.state.xdg_foreign_state.live_import_count(), 1);
    assert_eq!(
        h.state.xdg_foreign_state.active_child_relationship_count(),
        1
    );
    let _ = imp1_id;

    // 9. Revoking `exported` sends `zxdg_imported_v2.destroyed` to `imp2`,
    //    clears `C_pre`'s parent, and rejects subsequent imports of `handle`.
    exported.destroy();
    h.roundtrip();
    h.roundtrip_extra(&mut importer_client);
    assert_eq!(
        importer_client.client_data.imported_destroyed,
        vec![imp2_id]
    );
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            surface: c_pre_cs,
            payload: ToplevelRequestPayload::SetParent(None),
        })]
    );
    assert_eq!(h.state.xdg_foreign_state.live_export_count(), 0);
    assert_eq!(h.state.xdg_foreign_state.live_import_count(), 0);
    assert_eq!(
        h.state.xdg_foreign_state.active_child_relationship_count(),
        0
    );

    importer_client.client_data.imported_destroyed.clear();
    let late_import = importer.import_toplevel(handle, &importer_client.qh, ());
    let late_id = late_import.id().protocol_id();
    h.roundtrip_extra(&mut importer_client);
    assert_eq!(
        importer_client.client_data.imported_destroyed,
        vec![late_id]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_foreign_v2_exported_toplevel_destroy_and_abrupt_disconnect() {
    let mut h = ForeignWireHarness::new(true);
    let mut exporter_client = h.add_extra_client();

    let comp_exp = exporter_client.client_data.compositor.clone().unwrap();
    let xdg_exp = exporter_client.client_data.xdg_wm_base.clone().unwrap();
    let exporter = exporter_client.client_data.xdg_exporter.clone().unwrap();

    let comp_imp = h.client_data.compositor.clone().unwrap();
    let xdg_imp = h.client_data.xdg_wm_base.clone().unwrap();
    let importer = h.client_data.xdg_importer.clone().unwrap();

    // Child C1 and C2 on primary client (importer).
    let c1_surf = comp_imp.create_surface(&h.qh, ());
    let c1_xdg = xdg_imp.get_xdg_surface(&c1_surf, &h.qh, ());
    let _c1_tl = c1_xdg.get_toplevel(&h.qh, ());
    c1_surf.commit();
    h.roundtrip();
    let c1_cs = extract_committed_surface(&h.drain_requests());

    let c2_surf = comp_imp.create_surface(&h.qh, ());
    let c2_xdg = xdg_imp.get_xdg_surface(&c2_surf, &h.qh, ());
    let _c2_tl = c2_xdg.get_toplevel(&h.qh, ());
    c2_surf.commit();
    h.roundtrip();
    let c2_cs = extract_committed_surface(&h.drain_requests());

    // Exporter creates P1 and P2, exports both (keeps both `zxdg_exported_v2` alive).
    let p1_surf = comp_exp.create_surface(&exporter_client.qh, ());
    let p1_xdg = xdg_exp.get_xdg_surface(&p1_surf, &exporter_client.qh, ());
    let p1_tl = p1_xdg.get_toplevel(&exporter_client.qh, ());
    p1_surf.commit();
    h.roundtrip_extra(&mut exporter_client);
    let p1_cs = extract_committed_surface(&h.drain_requests());

    let p2_surf = comp_exp.create_surface(&exporter_client.qh, ());
    let p2_xdg = xdg_exp.get_xdg_surface(&p2_surf, &exporter_client.qh, ());
    let _p2_tl = p2_xdg.get_toplevel(&exporter_client.qh, ());
    p2_surf.commit();
    h.roundtrip_extra(&mut exporter_client);
    let p2_cs = extract_committed_surface(&h.drain_requests());

    let exp1 = exporter.export_toplevel(&p1_surf, &exporter_client.qh, ());
    let exp2 = exporter.export_toplevel(&p2_surf, &exporter_client.qh, ());
    h.roundtrip_extra(&mut exporter_client);
    assert_eq!(exporter_client.client_data.exported_handles.len(), 2);
    let h1 = exporter_client.client_data.exported_handles[0].1.clone();
    let h2 = exporter_client.client_data.exported_handles[1].1.clone();

    let imp1 = importer.import_toplevel(h1, &h.qh, ());
    let imp2 = importer.import_toplevel(h2, &h.qh, ());
    let imp1_id = imp1.id().protocol_id();
    let imp2_id = imp2.id().protocol_id();
    imp1.set_parent_of(&c1_surf);
    imp2.set_parent_of(&c2_surf);
    h.roundtrip();
    h.drain_requests();

    // 1. Destroying P1's `xdg_toplevel` (while `zxdg_exported_v2` and
    //    `wl_surface` stay alive) must send `destroyed` to `imp1` and emit
    //    `SetParent(None)` for `C1` strictly BEFORE `ToplevelRequest::Destroyed`
    //    for `P1`.
    p1_tl.destroy();
    h.roundtrip_extra(&mut exporter_client);
    h.roundtrip();
    assert_eq!(h.client_data.imported_destroyed, vec![imp1_id]);
    let p1_teardown = h.drain_requests();
    let clear_pos = p1_teardown
        .iter()
        .position(|req| {
            *req == Request::Toplevel(ToplevelRequest {
                surface: c1_cs,
                payload: ToplevelRequestPayload::SetParent(None),
            })
        })
        .expect("Destroying exported xdg_toplevel must clear foreign child parent.");
    let destroy_pos = p1_teardown
        .iter()
        .position(|req| {
            *req == Request::Toplevel(ToplevelRequest {
                surface: p1_cs,
                payload: ToplevelRequestPayload::Destroyed,
            })
        })
        .expect("Destroying P1 must emit ToplevelRequestPayload::Destroyed.");
    assert!(
        clear_pos < destroy_pos,
        "Foreign child SetParent(None) must precede parent Destroyed: {p1_teardown:?}"
    );
    assert_eq!(h.state.xdg_foreign_state.live_export_count(), 1);
    assert_eq!(h.state.xdg_foreign_state.live_import_count(), 1);

    // 2. Abrupt disconnect of exporter client revokes P2's export, notifies
    //    `imp2`, clears `C2`'s parent strictly before P2's surface destroy,
    //    and leaves zero leaked registry entries.
    h.client_data.imported_destroyed.clear();
    drop(exp1);
    drop(exp2);
    drop(p2_surf);
    drop(exporter_client);
    h.roundtrip();
    assert_eq!(h.client_data.imported_destroyed, vec![imp2_id]);
    let disconnect_reqs = h.drain_requests();
    let c2_clear_pos = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::Toplevel(ToplevelRequest {
                surface: c2_cs,
                payload: ToplevelRequestPayload::SetParent(None),
            })
        })
        .expect("Abrupt exporter disconnect must clear C2's parent.");
    let p2_destroy_pos = disconnect_reqs
        .iter()
        .position(|req| {
            matches!(
                req,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Destroyed,
                }) if *surface == p2_cs
            ) || matches!(
                req,
                Request::Toplevel(ToplevelRequest {
                    surface,
                    payload: ToplevelRequestPayload::Destroyed,
                }) if *surface == p2_cs
            )
        })
        .expect("Abrupt exporter disconnect must destroy P2.");
    assert!(
        c2_clear_pos < p2_destroy_pos,
        "C2 SetParent(None) must precede P2 destruction on disconnect: {disconnect_reqs:?}"
    );
    assert_eq!(h.state.xdg_foreign_state.live_export_count(), 0);
    assert_eq!(h.state.xdg_foreign_state.live_import_count(), 0);
    assert_eq!(
        h.state.xdg_foreign_state.active_child_relationship_count(),
        0
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_foreign_v2_native_set_parent_override_and_reattribution() {
    let mut h = ForeignWireHarness::new(true);
    let mut importer_client = h.add_extra_client();

    let comp_a = h.client_data.compositor.clone().unwrap();
    let xdg_a = h.client_data.xdg_wm_base.clone().unwrap();
    let exporter = h.client_data.xdg_exporter.clone().unwrap();

    let comp_b = importer_client.client_data.compositor.clone().unwrap();
    let xdg_b = importer_client.client_data.xdg_wm_base.clone().unwrap();
    let importer = importer_client.client_data.xdg_importer.clone().unwrap();

    // Exporter creates P and exports it twice (E1, E2).
    let p_surf = comp_a.create_surface(&h.qh, ());
    let p_xdg = xdg_a.get_xdg_surface(&p_surf, &h.qh, ());
    let _p_tl = p_xdg.get_toplevel(&h.qh, ());
    p_surf.commit();
    h.roundtrip();
    let p_cs = extract_committed_surface(&h.drain_requests());

    let e1 = exporter.export_toplevel(&p_surf, &h.qh, ());
    let e2 = exporter.export_toplevel(&p_surf, &h.qh, ());
    h.roundtrip();
    let h1 = h.client_data.exported_handles[0].1.clone();
    let h2 = h.client_data.exported_handles[1].1.clone();
    assert_ne!(h1, h2);

    // Importer creates local parent L and child C.
    let l_surf = comp_b.create_surface(&importer_client.qh, ());
    let l_xdg = xdg_b.get_xdg_surface(&l_surf, &importer_client.qh, ());
    let l_tl = l_xdg.get_toplevel(&importer_client.qh, ());
    l_surf.commit();
    h.roundtrip_extra(&mut importer_client);
    let l_cs = extract_committed_surface(&h.drain_requests());

    let c_surf = comp_b.create_surface(&importer_client.qh, ());
    let c_xdg = xdg_b.get_xdg_surface(&c_surf, &importer_client.qh, ());
    let c_tl = c_xdg.get_toplevel(&importer_client.qh, ());
    c_surf.commit();
    h.roundtrip_extra(&mut importer_client);
    let c_cs = extract_committed_surface(&h.drain_requests());

    // 1. Parent C via imp1 (E1), then re-parent via imp2 (E2) for the same P:
    //    no duplicate wire traffic, and revoking E1 must NOT clear C!
    let imp1 = importer.import_toplevel(h1, &importer_client.qh, ());
    let imp2 = importer.import_toplevel(h2, &importer_client.qh, ());
    imp1.set_parent_of(&c_surf);
    h.roundtrip_extra(&mut importer_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            surface: c_cs,
            payload: ToplevelRequestPayload::SetParent(Some(p_cs)),
        })]
    );

    imp2.set_parent_of(&c_surf);
    h.roundtrip_extra(&mut importer_client);
    assert!(
        h.drain_requests().is_empty(),
        "Re-attributing to same parent via second export must not emit duplicate SetParent."
    );

    e1.destroy();
    h.roundtrip();
    h.roundtrip_extra(&mut importer_client);
    assert!(
        h.drain_requests().is_empty(),
        "Revoking superseded export E1 must NOT clear C's parent."
    );
    assert_eq!(importer_client.client_data.imported_destroyed.len(), 1);

    // 2. Override C's foreign parent with native `xdg_toplevel.set_parent(Some(L))`:
    //    emits live `SetParent(Some(L))` and detaches from E2 so revoking E2
    //    does NOT clobber C's local parent L.
    c_tl.set_parent(Some(&l_tl));
    h.roundtrip_extra(&mut importer_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            surface: c_cs,
            payload: ToplevelRequestPayload::SetParent(Some(l_cs)),
        })]
    );

    e2.destroy();
    h.roundtrip();
    h.roundtrip_extra(&mut importer_client);
    assert!(
        h.drain_requests().is_empty(),
        "Revoking E2 after native set_parent override must NOT clear C's local parent."
    );

    // 3. Clearing via native `set_parent(None)` emits live `SetParent(None)`.
    c_tl.set_parent(None);
    h.roundtrip_extra(&mut importer_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            surface: c_cs,
            payload: ToplevelRequestPayload::SetParent(None),
        })]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_foreign_v2_protocol_errors_non_toplevel_and_cycles() {
    // 1. `export_toplevel` on a plain `wl_surface` (no role) -> `invalid_surface`.
    {
        let mut h = ForeignWireHarness::new(true);
        let comp = h.client_data.compositor.clone().unwrap();
        let exporter = h.client_data.xdg_exporter.clone().unwrap();
        let plain = comp.create_surface(&h.qh, ());
        let _exported = exporter.export_toplevel(&plain, &h.qh, ());
        let err = h
            .try_roundtrip()
            .expect("Exporting a plain wl_surface must raise invalid_surface.");
        assert_eq!(err.code, zxdg_exporter_v2::Error::InvalidSurface as u32);
        assert!(h.client_data.exported_handles.is_empty());
        assert_eq!(h.state.xdg_foreign_state.live_export_count(), 0);
    }

    // 2. `export_toplevel` on a `wl_surface` whose `xdg_toplevel` was destroyed
    //    -> `invalid_surface`.
    {
        let mut h = ForeignWireHarness::new(true);
        let comp = h.client_data.compositor.clone().unwrap();
        let xdg = h.client_data.xdg_wm_base.clone().unwrap();
        let exporter = h.client_data.xdg_exporter.clone().unwrap();
        let surf = comp.create_surface(&h.qh, ());
        let xdg_surf = xdg.get_xdg_surface(&surf, &h.qh, ());
        let tl = xdg_surf.get_toplevel(&h.qh, ());
        h.roundtrip();
        tl.destroy();
        h.roundtrip();
        let _exported = exporter.export_toplevel(&surf, &h.qh, ());
        let err = h
            .try_roundtrip()
            .expect("Exporting a surface after xdg_toplevel.destroy must raise invalid_surface.");
        assert_eq!(err.code, zxdg_exporter_v2::Error::InvalidSurface as u32);
        assert_eq!(h.state.xdg_foreign_state.live_export_count(), 0);
    }

    // 3. `set_parent_of` on a plain `wl_surface` -> `zxdg_imported_v2::invalid_surface`.
    {
        let mut h = ForeignWireHarness::new(true);
        let mut importer_client = h.add_extra_client();
        let comp_a = h.client_data.compositor.clone().unwrap();
        let xdg_a = h.client_data.xdg_wm_base.clone().unwrap();
        let exporter = h.client_data.xdg_exporter.clone().unwrap();
        let p_surf = comp_a.create_surface(&h.qh, ());
        let p_xdg = xdg_a.get_xdg_surface(&p_surf, &h.qh, ());
        let _p_tl = p_xdg.get_toplevel(&h.qh, ());
        let _exported = exporter.export_toplevel(&p_surf, &h.qh, ());
        h.roundtrip();
        let handle = h.client_data.exported_handles.pop().unwrap().1;

        let comp_b = importer_client.client_data.compositor.clone().unwrap();
        let importer = importer_client.client_data.xdg_importer.clone().unwrap();
        let plain = comp_b.create_surface(&importer_client.qh, ());
        let imp = importer.import_toplevel(handle, &importer_client.qh, ());
        imp.set_parent_of(&plain);
        let err = h
            .try_roundtrip_extra(&mut importer_client)
            .expect("set_parent_of on non-toplevel must raise invalid_surface.");
        assert_eq!(err.code, zxdg_imported_v2::Error::InvalidSurface as u32);
        assert_eq!(
            h.state.xdg_foreign_state.active_child_relationship_count(),
            0
        );
    }

    // 4. Self-cycle (same client exports A, imports A, calls set_parent_of(A))
    //    -> `zxdg_imported_v2::invalid_surface`.
    {
        let mut h = ForeignWireHarness::new(true);
        let comp = h.client_data.compositor.clone().unwrap();
        let xdg = h.client_data.xdg_wm_base.clone().unwrap();
        let exporter = h.client_data.xdg_exporter.clone().unwrap();
        let importer = h.client_data.xdg_importer.clone().unwrap();
        let surf = comp.create_surface(&h.qh, ());
        let xdg_surf = xdg.get_xdg_surface(&surf, &h.qh, ());
        let _tl = xdg_surf.get_toplevel(&h.qh, ());
        let _exported = exporter.export_toplevel(&surf, &h.qh, ());
        h.roundtrip();
        let handle = h.client_data.exported_handles.pop().unwrap().1;

        let imp = importer.import_toplevel(handle, &h.qh, ());
        imp.set_parent_of(&surf);
        let err = h
            .try_roundtrip()
            .expect("Self-parent cycle via xdg_foreign must raise invalid_surface.");
        assert_eq!(err.code, zxdg_imported_v2::Error::InvalidSurface as u32);
    }

    // 5. Cross-client 2-hop cycle (A -> B, then B -> A) -> `zxdg_imported_v2::invalid_surface`.
    {
        let mut h = ForeignWireHarness::new(true);
        let mut client_b = h.add_extra_client();

        let comp_a = h.client_data.compositor.clone().unwrap();
        let xdg_a = h.client_data.xdg_wm_base.clone().unwrap();
        let exp_a = h.client_data.xdg_exporter.clone().unwrap();
        let imp_a = h.client_data.xdg_importer.clone().unwrap();

        let comp_b = client_b.client_data.compositor.clone().unwrap();
        let xdg_b = client_b.client_data.xdg_wm_base.clone().unwrap();
        let exp_b = client_b.client_data.xdg_exporter.clone().unwrap();
        let imp_b = client_b.client_data.xdg_importer.clone().unwrap();

        let a_surf = comp_a.create_surface(&h.qh, ());
        let a_xdg = xdg_a.get_xdg_surface(&a_surf, &h.qh, ());
        let _a_tl = a_xdg.get_toplevel(&h.qh, ());
        let _exp_a_obj = exp_a.export_toplevel(&a_surf, &h.qh, ());
        h.roundtrip();
        let handle_a = h.client_data.exported_handles.pop().unwrap().1;

        let b_surf = comp_b.create_surface(&client_b.qh, ());
        let b_xdg = xdg_b.get_xdg_surface(&b_surf, &client_b.qh, ());
        let _b_tl = b_xdg.get_toplevel(&client_b.qh, ());
        let imp_of_a = imp_b.import_toplevel(handle_a, &client_b.qh, ());
        imp_of_a.set_parent_of(&b_surf);
        let _exp_b_obj = exp_b.export_toplevel(&b_surf, &client_b.qh, ());
        h.roundtrip_extra(&mut client_b);
        let handle_b = client_b.client_data.exported_handles.pop().unwrap().1;

        let imp_of_b = imp_a.import_toplevel(handle_b, &h.qh, ());
        imp_of_b.set_parent_of(&a_surf);
        let err = h
            .try_roundtrip()
            .expect("Cross-client 2-hop parent cycle must raise invalid_surface.");
        assert_eq!(err.code, zxdg_imported_v2::Error::InvalidSurface as u32);
    }
}
