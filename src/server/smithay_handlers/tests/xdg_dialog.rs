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

//! Server wire tests for `xdg_dialog_v1`.

use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_wm_dialog_v1;
use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_wm_dialog_v1::XdgWmDialogV1;

use super::WaylandTestHarness;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::xdg_shell::DialogHint;
use crate::serialization::xdg_shell::ToplevelRequest;
use crate::serialization::xdg_shell::ToplevelRequestPayload;

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_dialog_v1_lifecycle_pre_commit_live_dedup_destroy_recreate_inert_and_reconnect_wire() {
    let mut h = WaylandTestHarness::new(true);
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
    let conn_id = h.conn_id.unwrap();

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
                client,
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if *surface == sid_modal => {
                let Some(Role::XdgToplevel(tl)) = &st.role else {
                    panic!("Expected XdgToplevel role on surf_modal, got {:?}", st.role);
                };
                assert_eq!(
                    tl.parent,
                    Some(ClientSurface {
                        client: *client,
                        surface: sid_parent,
                    })
                );
                assert_eq!(tl.dialog_hint, DialogHint::Modal);
                Some(*client)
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
                ..
            }) if *surface == sid_modeless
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
                ..
            }) if *surface == sid_cleared
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl)) if tl.dialog_hint == DialogHint::None
                )
        )),
        "Pre-commit create+set_modal+destroy must deliver DialogHint::None: {init_reqs:?}"
    );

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
                client: client_id,
                surface: sid_modal,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
            }),
            Request::Toplevel(ToplevelRequest {
                client: client_id,
                surface: sid_modal,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
            }),
            Request::Toplevel(ToplevelRequest {
                client: client_id,
                surface: sid_modal,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::None),
            }),
            Request::Toplevel(ToplevelRequest {
                client: client_id,
                surface: sid_modal,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
            }),
            Request::Toplevel(ToplevelRequest {
                client: client_id,
                surface: sid_modal,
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

    // 3. `SessionLocked(true)` keeps benign dialog hint updates flowing.
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    dlg_modeless.set_modal();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            client: client_id,
            surface: sid_modeless,
            payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
        })]
    );
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));
    h.roundtrip();
    h.drain_requests();

    // 4. `xdg_wm_dialog_v1.destroy()` leaves existing `xdg_dialog_v1` objects
    //    fully operational per spec.
    wm_dialog.destroy();
    dlg_modeless.unset_modal();
    assert!(
        h.try_roundtrip().is_none(),
        "Destroying xdg_wm_dialog_v1 must not affect live xdg_dialog_v1 objects."
    );
    assert_eq!(
        h.drain_requests(),
        vec![Request::Toplevel(ToplevelRequest {
            client: client_id,
            surface: sid_modeless,
            payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
        })]
    );

    // 5. Detached updates persist on `TrackedSurfaceState` and resync cleanly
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
                    ..
                }) if *surface == sid
                    && matches!(&st.role, Some(Role::XdgToplevel(tl)) if tl.dialog_hint == expected)
            )),
            "Reconnect resync for {sid:?} must carry {expected:?}: {resync_reqs:?}"
        );
    }

    // 6. Destroying `xdg_toplevel` while its `xdg_dialog_v1` still exists makes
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
                ..
            }) if *surface == sid_cleared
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
            client: client_id,
            surface: sid_cleared,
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
                client: client_id,
                surface: sid_cleared,
                payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
            }),
            Request::Toplevel(ToplevelRequest {
                client: client_id,
                surface: sid_cleared,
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
    let mut h = WaylandTestHarness::new(true);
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
    let WaylandTestHarness {
        mut display,
        mut state,
        conn,
        event_queue,
        qh,
        client_data,
        ..
    } = h;
    drop((client_data, qh, event_queue, conn));
    display.dispatch_clients(&mut state).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(state.xdg_dialog_manager_state.live_dialog_count(), 0);
}
