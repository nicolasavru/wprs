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

//! Server wire tests for `zwp_idle_inhibit_v1`.

use super::WaylandTestHarness;
use crate::serialization::Request;
use crate::serialization::wayland::IdleInhibitRequest;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;

#[test]
#[cfg_attr(miri, ignore)]
fn test_idle_inhibit_global_v1_refcounting_immediate_and_surface_destroy_wire() {
    let mut h = WaylandTestHarness::new(true);
    assert_eq!(
        h.client_data
            .idle_inhibit_global
            .map(|(_, version)| version),
        Some(1),
        "wprsd must advertise zwp_idle_inhibit_manager_v1 at version 1."
    );
    let mgr = h
        .client_data
        .idle_inhibit_manager
        .clone()
        .expect("wprsd must advertise zwp_idle_inhibit_manager_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();

    // Committed surface `a` and uncommitted surface `b`.
    let surface_a = compositor.create_surface(&h.qh, ());
    surface_a.commit();
    let surface_b = compositor.create_surface(&h.qh, ());
    h.roundtrip();
    let sid_a = h.server_surface_id(&surface_a);
    h.drain_requests();

    // 1. First inhibitor on `surface_a` takes effect immediately without commit (0 -> 1).
    let inh_a1 = mgr.create_inhibitor(&surface_a, &h.qh, ());
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 1);
    let cs_a = match &reqs[0] {
        Request::IdleInhibit(IdleInhibitRequest { surface, inhibit }) => {
            assert_eq!(surface.surface, sid_a);
            assert!(*inhibit);
            *surface
        },
        other => panic!("Expected IdleInhibit(true), got {other:?}"),
    };
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 1);

    // 2. Second inhibitor on `surface_a` (1 -> 2) emits no duplicate wire message.
    let inh_a2 = mgr.create_inhibitor(&surface_a, &h.qh, ());
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Second inhibitor on already-inhibited surface must not re-emit IdleInhibit."
    );
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 2);

    // 3. Destroying first inhibitor (2 -> 1) keeps inhibition active.
    inh_a1.destroy();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Destroying 1 of 2 inhibitors must not uninhibit surface."
    );
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 1);

    // 4. Destroying second inhibitor (1 -> 0) emits IdleInhibit(false).
    inh_a2.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: false,
        })]
    );
    assert_eq!(h.state.inhibited_surface_count(), 0);
    assert_eq!(h.state.live_idle_inhibitor_count(), 0);

    // 5. Re-inhibiting `surface_a` (0 -> 1) emits IdleInhibit(true) again.
    let inh_a3 = mgr.create_inhibitor(&surface_a, &h.qh, ());
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: true,
        })]
    );

    // 6. Creating an inhibitor on uncommitted `surface_b` emits immediately,
    //    and destroying `surface_b` while its inhibitor is still alive emits
    //    `IdleInhibit(false)` strictly BEFORE `Surface(Destroyed)`.
    let inh_b = mgr.create_inhibitor(&surface_b, &h.qh, ());
    h.roundtrip();
    let sid_b = h.server_surface_id(&surface_b);
    let reqs_b = h.drain_requests();
    assert_eq!(reqs_b.len(), 1);
    let cs_b = match &reqs_b[0] {
        Request::IdleInhibit(IdleInhibitRequest { surface, inhibit }) => {
            assert_eq!(surface.surface, sid_b);
            assert!(*inhibit);
            *surface
        },
        other => panic!("Expected IdleInhibit(true) for uncommitted surface, got {other:?}"),
    };
    assert_eq!(h.state.inhibited_surface_count(), 2);
    assert_eq!(h.state.live_idle_inhibitor_count(), 2);

    surface_b.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::IdleInhibit(IdleInhibitRequest {
                surface: cs_b,
                inhibit: false,
            }),
            Request::Surface(SurfaceRequest {
                client: cs_b.client,
                surface: sid_b,
                payload: SurfaceRequestPayload::Destroyed,
            }),
        ]
    );
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 1);

    // Late destroy of `inh_b` after surface destruction is a clean no-op.
    inh_b.destroy();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 1);

    inh_a3.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: false,
        })]
    );
    assert_eq!(h.state.inhibited_surface_count(), 0);
    assert_eq!(h.state.live_idle_inhibitor_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_idle_inhibit_client_disconnect_and_wprsc_reconnect_resync_wire() {
    let mut h = WaylandTestHarness::new(true);
    let mgr = h.client_data.idle_inhibit_manager.clone().unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let surface_1 = compositor.create_surface(&h.qh, ());
    let xdg_1 = xdg_wm_base.get_xdg_surface(&surface_1, &h.qh, ());
    let _tl_1 = xdg_1.get_toplevel(&h.qh, ());
    surface_1.commit();

    let surface_2 = compositor.create_surface(&h.qh, ());
    let xdg_2 = xdg_wm_base.get_xdg_surface(&surface_2, &h.qh, ());
    let _tl_2 = xdg_2.get_toplevel(&h.qh, ());
    surface_2.commit();
    h.roundtrip();
    let sid_1 = h.server_surface_id(&surface_1);
    let sid_2 = h.server_surface_id(&surface_2);
    h.drain_requests();

    let inh_1a = mgr.create_inhibitor(&surface_1, &h.qh, ());
    let _inh_1b = mgr.create_inhibitor(&surface_1, &h.qh, ());
    let inh_2 = mgr.create_inhibitor(&surface_2, &h.qh, ());
    h.roundtrip();
    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 2);
    let cs_1 = match &reqs[0] {
        Request::IdleInhibit(IdleInhibitRequest { surface, inhibit }) => {
            assert_eq!(surface.surface, sid_1);
            assert!(*inhibit);
            *surface
        },
        other => panic!("Expected IdleInhibit(true) for surface_1, got {other:?}"),
    };
    assert!(matches!(
        reqs[1],
        Request::IdleInhibit(IdleInhibitRequest { surface, inhibit: true })
            if surface.surface == sid_2
    ));
    assert_eq!(h.state.inhibited_surface_count(), 2);
    assert_eq!(h.state.live_idle_inhibitor_count(), 3);

    // Extra client creates an inhibitor (without destroying it) and disconnects
    // abruptly: `Dispatch::destroyed` / surface destruction must clean up its
    // inhibitor cleanly without leaking counts in `wprsd`.
    let mut extra = h.add_extra_client();
    let extra_compositor = extra.client_data.compositor.clone().unwrap();
    let extra_mgr = extra.client_data.idle_inhibit_manager.clone().unwrap();
    let extra_surface = extra_compositor.create_surface(&extra.qh, ());
    let _extra_inh_1 = extra_mgr.create_inhibitor(&extra_surface, &extra.qh, ());
    let _extra_inh_2 = extra_mgr.create_inhibitor(&extra_surface, &extra.qh, ());
    h.roundtrip_extra(&mut extra);
    let extra_reqs = h.drain_requests();
    assert_eq!(extra_reqs.len(), 1);
    let cs_extra = match &extra_reqs[0] {
        Request::IdleInhibit(IdleInhibitRequest {
            surface,
            inhibit: true,
        }) => *surface,
        other => panic!("Expected IdleInhibit(true) for extra client, got {other:?}"),
    };
    assert_eq!(h.state.inhibited_surface_count(), 3);
    assert_eq!(h.state.live_idle_inhibitor_count(), 5);

    drop(extra);
    h.display.dispatch_clients(&mut h.state).unwrap();
    h.display.flush_clients().unwrap();
    let disconnect_reqs = h.drain_requests();
    assert!(
        disconnect_reqs.contains(&Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_extra,
            inhibit: false,
        })),
        "Abrupt client disconnect must emit IdleInhibit(false): {disconnect_reqs:?}"
    );
    let uninhibit_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::IdleInhibit(IdleInhibitRequest {
                surface: cs_extra,
                inhibit: false,
            })
        })
        .unwrap();
    let surf_destroy_idx = disconnect_reqs
        .iter()
        .position(|req| {
            *req == Request::Surface(SurfaceRequest {
                client: cs_extra.client,
                surface: cs_extra.surface,
                payload: SurfaceRequestPayload::Destroyed,
            })
        })
        .unwrap();
    assert!(
        disconnect_reqs.contains(&Request::ClientDisconnected(cs_extra.client)),
        "Abrupt client disconnect must emit ClientDisconnected: {disconnect_reqs:?}"
    );
    assert!(
        uninhibit_idx < surf_destroy_idx,
        "IdleInhibit(false) must precede Surface(Destroyed) on client disconnect: {disconnect_reqs:?}"
    );
    assert_eq!(h.state.inhibited_surface_count(), 2);
    assert_eq!(h.state.live_idle_inhibitor_count(), 3);

    // Disconnect `wprsc`, mutate inhibitors while detached (`surface_1`: 2 -> 1,
    // `surface_2`: 1 -> 0), then reconnect `wprsc` and verify resync replays
    // ONLY `surface_1` after `Surface(Commit)`.
    h.disconnect_wprsc();
    inh_1a.destroy();
    inh_2.destroy();
    h.roundtrip();
    assert_eq!(h.state.inhibited_surface_count(), 1);
    assert_eq!(h.state.live_idle_inhibitor_count(), 1);

    h.connect_wprsc();
    let resync_reqs = h.drain_requests();
    let commit_1_idx = resync_reqs
        .iter()
        .position(|req| {
            matches!(
                req,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                    ..
                }) if *surface == sid_1
            )
        })
        .expect("Reconnect resync must emit Surface(Commit) for surface_1.");
    let idle_resyncs: Vec<(usize, IdleInhibitRequest)> = resync_reqs
        .iter()
        .enumerate()
        .filter_map(|(idx, req)| match *req {
            Request::IdleInhibit(r) => Some((idx, r)),
            _ => None,
        })
        .collect();
    assert_eq!(
        idle_resyncs.len(),
        1,
        "Reconnect resync must replay only live inhibited surface_1: {resync_reqs:?}"
    );
    assert_eq!(
        idle_resyncs[0].1,
        IdleInhibitRequest {
            surface: cs_1,
            inhibit: true,
        }
    );
    assert!(
        commit_1_idx < idle_resyncs[0].0,
        "Surface(Commit) must precede IdleInhibit resync: {resync_reqs:?}"
    );
}
