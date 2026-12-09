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

use std::collections::HashSet;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
use smithay::wayland::compositor;
use speshka::filtering;
use wayland_client::Connection;
use wayland_client::EventQueue;
use wayland_client::Proxy;
use wayland_client::protocol::wl_shm;
use wprs_proto::constants;
use wprs_proto::serialization::ClientId as WireClientId;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::SendType;
use wprs_proto::serialization::wayland::BufferAssignment;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::ContentType;
use wprs_proto::serialization::wayland::Role;
use wprs_proto::serialization::wayland::SubSurfaceState;
use wprs_proto::serialization::wayland::SubsurfacePosition;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::WlSurfaceId;

use super::WaylandTestHarness;
use super::WireClientData;
use super::WirePointerFocusEvent;
use crate::proto_conv::ClientIdExt;
use crate::proto_conv::ClientSurfaceExt;
use crate::proto_conv::WlSurfaceIdExt;
use crate::server::smithay_handlers::ClientState;
use crate::server::smithay_handlers::sync_subsurface_role;

fn make_surface_state(id: u64, role: Option<Role>) -> SurfaceState {
    SurfaceState {
        client: WireClientId(1),
        id: WlSurfaceId(id),
        buffer: None,
        role,
        buffer_delta: None,
        buffer_scale: 1,
        buffer_transform: None,
        opaque_region: None,
        input_region: None,
        z_ordered_children: Vec::new(),
        damage: None,
        output_ids: Vec::new(),
        viewport_state: None,
        content_type: ContentType::None,
        alpha_multiplier: None,
        blur_region: None,
        xdg_surface_state: None,
    }
}

#[test]
fn test_sync_subsurface_role() {
    let p1 = WlSurfaceId(10);
    let p2 = WlSurfaceId(20);

    // Initial attach creates `Role::SubSurface`.
    let mut state = make_surface_state(1, None);
    sync_subsurface_role(&mut state, true, Some(p1));
    assert_eq!(
        state.role,
        Some(Role::SubSurface(SubSurfaceState {
            parent: p1,
            location: (0, 0).into(),
            sync: true,
        }))
    );

    // Reparenting updates `parent` in place.
    sync_subsurface_role(&mut state, true, Some(p2));
    assert_eq!(
        state.role,
        Some(Role::SubSurface(SubSurfaceState {
            parent: p2,
            location: (0, 0).into(),
            sync: true,
        }))
    );

    // Detached subsurface clears `role` to `None`.
    sync_subsurface_role(&mut state, true, None);
    assert_eq!(state.role, None);

    // Non-subsurface roles are untouched.
    let mut toplevel = make_surface_state(2, Some(Role::XdgToplevel(Default::default())));
    sync_subsurface_role(&mut toplevel, false, None);
    assert!(matches!(toplevel.role, Some(Role::XdgToplevel(_))));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_subsurface_reparent_and_detach_wire() {
    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let p1 = compositor.create_surface(&h.qh, ());
    let p2 = compositor.create_surface(&h.qh, ());
    let child = compositor.create_surface(&h.qh, ());

    // Attach `child` to `p1` (desync, offset (10, 20)) and commit both.
    // Because `wl_subsurface.set_position` is double-buffered on the parent's
    // commit, `child.commit()` before `p1.commit()` still reports `(0, 0)`,
    // while `p1.commit()` carries `(10, 20)` in `z_ordered_children`.
    let sub1 = subcompositor.get_subsurface(&child, &p1, &h.qh, ());
    sub1.set_desync();
    sub1.set_position(10, 20);
    child.commit();
    p1.commit();
    h.roundtrip();

    let p1_id = h.server_surface_id(&p1);
    let child_id = h.server_surface_id(&child);
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && st.role == Some(Role::SubSurface(SubSurfaceState {
                parent: p1_id,
                location: (0, 0).into(),
                sync: false,
            }))
    )));
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == p1_id
            && st.z_ordered_children.contains(&SubsurfacePosition {
                id: child_id,
                position: (10, 20).into(),
            })
    )));

    // Destroy `p1` BEFORE `sub1` (orphans `child`, leaving `child` desync
    // and parentless): `child`'s next commit must clear `role` to `None`
    // and must not leak `child_id` into `dirty_sync_surfaces`.
    p1.destroy();
    child.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Destroyed,
        }) if surface.surface == p1_id
    )));
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id && st.role.is_none()
    )));
    assert!(!h.state.session_ref().sync_tree.is_dirty_sync(child_id));

    // Destroy old inert `sub1` and reparent the reused `child` onto `p2`
    // (default sync=true, offset (30, 40)), like Firefox reusing a tooltip
    // child surface across tooltip windows.
    sub1.destroy();
    let sub2 = subcompositor.get_subsurface(&child, &p2, &h.qh, ());
    sub2.set_position(30, 40);
    child.commit();
    p2.commit();
    h.roundtrip();

    let p2_id = h.server_surface_id(&p2);
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && matches!(
                st.role,
                Some(Role::SubSurface(SubSurfaceState {
                    parent,
                    sync: true,
                    ..
                })) if parent == p2_id
            )
    )));
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == p2_id
            && st.z_ordered_children.contains(&SubsurfacePosition {
                id: child_id,
                position: (30, 40).into(),
            })
    )));

    // Direct reparent from live `p2` to toplevel `p3` without an
    // intermediate detached commit on `child` must update `parent` to `p3`
    // and survive reconnect `sync_surface_tree`.
    let p3 = compositor.create_surface(&h.qh, ());
    let p3_xdg = xdg_wm_base.get_xdg_surface(&p3, &h.qh, ());
    let _p3_toplevel = p3_xdg.get_toplevel(&h.qh, ());
    sub2.destroy();
    let _sub3 = subcompositor.get_subsurface(&child, &p3, &h.qh, ());
    child.commit();
    p3.commit();
    h.roundtrip();

    let p3_id = h.server_surface_id(&p3);
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && matches!(
                st.role,
                Some(Role::SubSurface(SubSurfaceState { parent, .. })) if parent == p3_id
            )
    )));

    // Reconnect: `sync_surface_tree` must send live `parent == p3_id` and
    // live `z_ordered_children` without deadlocking `PrivateSurfaceData`.
    h.connect_wprsc();
    let sync_reqs = h.drain_requests();
    assert!(sync_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == p3_id
            && st.z_ordered_children.iter().any(|c| c.id == child_id)
    )));
    assert!(sync_reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && matches!(
                st.role,
                Some(Role::SubSurface(SubSurfaceState { parent, .. })) if parent == p3_id
            )
    )));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_subsurface_parent_z_order_and_nested_subsurfaces_wire() {
    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let p = compositor.create_surface(&h.qh, ());
    let p_xdg = wm_base.get_xdg_surface(&p, &h.qh, ());
    let _p_toplevel = p_xdg.get_toplevel(&h.qh, ());
    let c1 = compositor.create_surface(&h.qh, ());
    let c2 = compositor.create_surface(&h.qh, ());
    let c3 = compositor.create_surface(&h.qh, ());
    let gc = compositor.create_surface(&h.qh, ());

    let sub_c1 = subcompositor.get_subsurface(&c1, &p, &h.qh, ());
    sub_c1.set_position(10, 20);
    let sub_c2 = subcompositor.get_subsurface(&c2, &p, &h.qh, ());
    sub_c2.set_position(30, 40);
    let sub_c3 = subcompositor.get_subsurface(&c3, &p, &h.qh, ());
    sub_c3.set_position(50, 60);
    // Nested grandchild under `c1` must NOT appear in `p`'s direct z-order.
    let sub_gc = subcompositor.get_subsurface(&gc, &c1, &h.qh, ());
    sub_gc.set_position(7, 8);

    gc.commit();
    c1.commit();
    c2.commit();
    c3.commit();
    p.commit();
    h.roundtrip();

    let p_id = h.server_surface_id(&p);
    let c1_id = h.server_surface_id(&c1);
    let c2_id = h.server_surface_id(&c2);
    let c3_id = h.server_surface_id(&c3);
    let gc_id = h.server_surface_id(&gc);
    let sp = |id, x, y| SubsurfacePosition {
        id,
        position: (x, y).into(),
    };

    let last_z_order = |reqs: &[Request], target_sid: WlSurfaceId| {
        reqs.iter()
            .rev()
            .find_map(|req| match req {
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(state),
                }) if surface.surface == target_sid => Some(state.z_ordered_children.clone()),
                _ => None,
            })
            .expect("expected Commit for surface")
    };

    // 1. Default stacking order: new subsurfaces stack above parent bottom-to-top.
    let reqs = h.drain_requests();
    assert_eq!(
        last_z_order(&reqs, p_id),
        vec![
            sp(p_id, 0, 0),
            sp(c1_id, 10, 20),
            sp(c2_id, 30, 40),
            sp(c3_id, 50, 60),
        ]
    );
    assert_eq!(
        last_z_order(&reqs, c1_id),
        vec![sp(c1_id, 0, 0), sp(gc_id, 7, 8)]
    );

    // 2. Place `c1` below `p`, `c2` below `c1`, and `gc` below `c1`.
    sub_c1.place_below(&p);
    sub_c2.place_below(&c1);
    sub_gc.place_below(&c1);
    c1.commit();
    p.commit();
    h.roundtrip();

    let reqs = h.drain_requests();
    assert_eq!(
        last_z_order(&reqs, p_id),
        vec![
            sp(c2_id, 30, 40),
            sp(c1_id, 10, 20),
            sp(p_id, 0, 0),
            sp(c3_id, 50, 60),
        ]
    );
    assert_eq!(
        last_z_order(&reqs, c1_id),
        vec![sp(gc_id, 7, 8), sp(c1_id, 0, 0)]
    );

    // 3. Reorder siblings across parent: `c3` below `p`, `c1` above `p` ->
    //    `[c2, c3, p, c1]`.
    sub_c3.place_below(&p);
    sub_c1.place_above(&p);
    p.commit();
    h.roundtrip();

    let reqs = h.drain_requests();
    let expected_p_order = vec![
        sp(c2_id, 30, 40),
        sp(c3_id, 50, 60),
        sp(p_id, 0, 0),
        sp(c1_id, 10, 20),
    ];
    assert_eq!(last_z_order(&reqs, p_id), expected_p_order);

    // 4. Reconnect `sync_surface_tree` preserves exact stacking order for
    //    both parent and nested child without mixing grandchildren.
    h.connect_wprsc();
    let sync_reqs = h.drain_requests();
    assert_eq!(last_z_order(&sync_reqs, p_id), expected_p_order);
    assert_eq!(
        last_z_order(&sync_reqs, c1_id),
        vec![sp(gc_id, 7, 8), sp(c1_id, 0, 0)]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_buffer_delta_forwarded_once_and_not_replayed_wire() {
    use std::io::Seek;
    use std::io::Write;

    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let surface = compositor.create_surface(&h.qh, ());
    let shm_path = std::env::temp_dir().join(format!(
        "wprs_delta_shm_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    shm_file.write_all(&[0x11; 16]).unwrap();
    _ = std::fs::remove_file(&shm_path);
    let pool = shm.create_pool(shm_file.as_fd(), 16, &h.qh, ());
    let buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &h.qh, ());

    // 1. Commit with non-zero `wl_surface.offset(-12, 7)` forwards `buffer_delta`.
    surface.attach(Some(&buf), 0, 0);
    surface.offset(-12, 7);
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    let reqs = h.drain_requests();
    let first_commit = reqs
        .iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid => Some(st),
            _ => None,
        })
        .expect("first commit must be forwarded");
    assert_eq!(first_commit.buffer_delta, Some((-12, 7).into()));

    // 2. Next commit with updated pixels and NO offset must NOT replay `(-12, 7)`.
    shm_file.rewind().unwrap();
    shm_file.write_all(&[0x22; 16]).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    let second_commit = reqs
        .iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid => Some(st),
            _ => None,
        })
        .expect("second commit with new pixels must be forwarded");
    assert_eq!(second_commit.buffer_delta, None);

    // 3. Unchanged-pixel commit with a non-zero offset is NOT deduplicated away.
    surface.attach(Some(&buf), 0, 0);
    surface.offset(4, -3);
    surface.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    let third_commit = reqs
        .iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            }) if surface.surface == sid => Some(st),
            _ => None,
        })
        .expect("offset-only commit must not be deduplicated");
    assert_eq!(third_commit.buffer, None);
    assert_eq!(third_commit.buffer_delta, Some((4, -3).into()));

    // 4. Subsequent zero-offset / delta-less bufferless commit is deduplicated.
    surface.offset(0, 0);
    surface.commit();
    h.roundtrip();
    assert!(h.drain_requests().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_frame_backpressure_coalescing_fair_fifo_pixels_and_reconnect_wire() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    use speshka::filtering::ValidatedTileStream;
    use speshka::sharding_compression::ShardingDecompressor;
    use wprs_proto::serialization::framing::CompressedTileStream;

    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();

    let width = 16usize;
    let height = 16usize;
    let stride = width * 4;
    let byte_len = height * stride;

    let make_shm_surface = |tag: &str, h: &mut WaylandTestHarness| {
        let path = std::env::temp_dir().join(format!(
            "wprs_bp_test_{tag}_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        let pixels = vec![0x10u8; byte_len];
        file.write_all(&pixels).unwrap();
        _ = std::fs::remove_file(&path);
        let pool = shm.create_pool(file.as_fd(), byte_len as i32, &h.qh, ());
        let buf = pool.create_buffer(
            0,
            width as i32,
            height as i32,
            stride as i32,
            wl_shm::Format::Argb8888,
            &h.qh,
            (),
        );
        let surf = compositor.create_surface(&h.qh, ());
        (surf, pool, buf, file, pixels)
    };

    let paint_rect = |pixels: &mut [u8], x: usize, y: usize, w: usize, hh: usize, px: [u8; 4]| {
        for row in y..(y + hh) {
            for col in x..(x + w) {
                let off = row * stride + col * 4;
                pixels[off..off + 4].copy_from_slice(&px);
            }
        }
    };

    let mut decompressor = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut tile_cache = filtering::ClientTileCache::new();
    let mut s1_canvas = vec![0u8; byte_len];
    let mut s2_canvas = vec![0u8; byte_len];
    let decode_into = |streaming: wprs_proto::serialization::framing::StreamingCompressedTiles,
                       canvas: &mut [u8],
                       decompressor: &mut ShardingDecompressor,
                       tile_cache: &mut filtering::ClientTileCache|
     -> u64 {
        let mut wire = Vec::new();
        streaming.framed_write(&mut wire).unwrap();
        let (tx, rx) = crossbeam_channel::bounded(1);
        let reader = std::thread::spawn(move || {
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
                tx.send(stream).unwrap();
                Ok(())
            })
            .unwrap();
        });
        let stream = rx.recv().unwrap();
        let seq = stream.header.frame_seq;
        let validated = ValidatedTileStream::new(stream).unwrap();
        filtering::decompress_and_unfilter_streaming(
            validated,
            decompressor,
            canvas,
            Some(tile_cache),
        )
        .unwrap();
        reader.join().unwrap();
        seq
    };

    let (s1, _p1, b1, mut f1, mut px1) = make_shm_surface("s1", &mut h);
    let (s2, _p2, b2, mut f2, mut px2) = make_shm_surface("s2", &mut h);

    // 1. First `MAX_IN_FLIGHT_FRAMES` commits consume all credits immediately.
    let mut in_flight_seqs = Vec::new();
    for step in 0..constants::MAX_IN_FLIGHT_FRAMES {
        paint_rect(
            &mut px1,
            0,
            0,
            width,
            height,
            [0x20 + step as u8, 0x30, 0x40, 0xFF],
        );
        f1.rewind().unwrap();
        f1.write_all(&px1).unwrap();
        s1.attach(Some(&b1), 0, 0);
        s1.commit();
        h.roundtrip();
    }
    let sid1 = h.server_surface_id(&s1);
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let seq = decode_into(rb, &mut s1_canvas, &mut decompressor, &mut tile_cache);
            in_flight_seqs.push(seq);
        }
    }
    assert_eq!(in_flight_seqs.len(), constants::MAX_IN_FLIGHT_FRAMES);
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        constants::MAX_IN_FLIGHT_FRAMES
    );
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 0);
    assert_eq!(s1_canvas, px1);

    // 2. Rapidly commit 12 more frames on S1 (with disjoint partial damage rects
    //    and accumulated buffer_delta) interleaved with commits on S2 without
    //    any FrameAck -> zero extra RawBuffers sent, both coalesced in FIFO order!
    for i in 0..6u8 {
        paint_rect(&mut px1, 0, 0, 8, 8, [0xA0 + i, 0x11, 0x22, 0xFF]);
        f1.rewind().unwrap();
        f1.write_all(&px1).unwrap();
        s1.attach(Some(&b1), 0, 0);
        s1.damage_buffer(0, 0, 8, 8);
        if i == 0 {
            s1.offset(3, -1);
        }
        s1.commit();

        paint_rect(&mut px2, 0, 0, width, height, [0x50 + i, 0x60, 0x70, 0xFF]);
        f2.rewind().unwrap();
        f2.write_all(&px2).unwrap();
        s2.attach(Some(&b2), 0, 0);
        s2.commit();

        paint_rect(&mut px1, 8, 8, 8, 8, [0xB0 + i, 0x33, 0x44, 0xFF]);
        f1.rewind().unwrap();
        f1.write_all(&px1).unwrap();
        s1.attach(Some(&b1), 0, 0);
        s1.damage_buffer(8, 8, 8, 8);
        if i == 5 {
            s1.offset(-1, 5);
        }
        s1.commit();
        h.roundtrip();
    }
    let sid2 = h.server_surface_id(&s2);
    assert!(
        h.drain_messages().is_empty(),
        "no frames or commits should be emitted while credits are exhausted"
    );
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        constants::MAX_IN_FLIGHT_FRAMES
    );
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 2);

    // 3. Stale/unknown FrameAck is ignored and does not flush anything.
    h.ack_frame(99_999);
    assert!(h.drain_messages().is_empty());
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        constants::MAX_IN_FLIGHT_FRAMES
    );

    // 4. Ack 1st credit -> S1 flushes FIRST (FIFO) with exact coalesced pixels
    //    from BOTH partial damage rects and summed `buffer_delta == (2, 4)`.
    h.ack_frame(in_flight_seqs.remove(0));
    let msgs = h.drain_messages();
    let mut s1_flushed_seq = None;
    let mut s1_flushed_delta = None;
    for msg in msgs {
        match msg {
            SendType::RawBuffer(rb) => {
                assert_eq!(rb.header.surface, sid1.0);
                s1_flushed_seq = Some(decode_into(
                    rb,
                    &mut s1_canvas,
                    &mut decompressor,
                    &mut tile_cache,
                ));
            },
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) => {
                assert_eq!(surface.surface, sid1);
                s1_flushed_delta = st.buffer_delta;
            },
            other => panic!("unexpected message on S1 flush: {other:?}"),
        }
    }
    in_flight_seqs.push(s1_flushed_seq.expect("S1 must flush RawBuffer"));
    assert_eq!(s1_flushed_delta, Some((2, 4).into()));
    assert_eq!(
        s1_canvas, px1,
        "coalesced S1 pixels must match final frame bit-for-bit"
    );
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 1);

    // 5. Ack 2nd credit -> S2 flushes NEXT (fair FIFO!) with exact final pixels.
    h.ack_frame(in_flight_seqs.remove(0));
    let msgs = h.drain_messages();
    let mut s2_flushed_seq = None;
    for msg in msgs {
        if let SendType::RawBuffer(rb) = msg {
            assert_eq!(rb.header.surface, sid2.0);
            s2_flushed_seq = Some(decode_into(
                rb,
                &mut s2_canvas,
                &mut decompressor,
                &mut tile_cache,
            ));
        }
    }
    in_flight_seqs.push(s2_flushed_seq.expect("S2 must flush RawBuffer"));
    assert_eq!(
        s2_canvas, px2,
        "coalesced S2 pixels must match final frame bit-for-bit"
    );
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 0);

    // 6. Unmap (`attach(None)`) on a deferred surface removes it from deferred
    //    queue and immediately forwards `BufferAssignment::Removed`.
    paint_rect(&mut px1, 0, 0, width, height, [0xCC, 0xCC, 0xCC, 0xFF]);
    f1.rewind().unwrap();
    f1.write_all(&px1).unwrap();
    s1.attach(Some(&b1), 0, 0);
    s1.commit();
    h.roundtrip();
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid1));
    assert!(h.drain_messages().is_empty());

    s1.attach(None, 0, 0);
    s1.commit();
    h.roundtrip();
    assert!(!h.state.session_ref().frame_backpressure.is_deferred(sid1));
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == sid1 && matches!(st.buffer, Some(BufferAssignment::Removed))
    )));

    // 7. Destroying a deferred surface removes it cleanly from deferred queue.
    paint_rect(&mut px2, 0, 0, width, height, [0xDD, 0xDD, 0xDD, 0xFF]);
    f2.rewind().unwrap();
    f2.write_all(&px2).unwrap();
    s2.attach(Some(&b2), 0, 0);
    s2.commit();
    h.roundtrip();
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid2));
    s2.destroy();
    h.roundtrip();
    assert!(!h.state.session_ref().frame_backpressure.is_deferred(sid2));
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Destroyed,
        }) if surface.surface == sid2
    )));

    // 8. Deferred sync subsurface: parent commits while sync child is deferred,
    //    then acking a credit flushes child AND emits a bufferless parent Commit
    //    so `wprsc` applies the sync child.
    let parent = compositor.create_surface(&h.qh, ());
    let (child, _pc, bc, mut fc, mut pxc) = make_shm_surface("sync_child", &mut h);
    let _sub = subcompositor.get_subsurface(&child, &parent, &h.qh, ());
    paint_rect(&mut pxc, 0, 0, width, height, [0x77, 0x88, 0x99, 0xFF]);
    fc.rewind().unwrap();
    fc.write_all(&pxc).unwrap();
    child.attach(Some(&bc), 0, 0);
    child.commit();
    parent.commit();
    h.roundtrip();
    let pid = h.server_surface_id(&parent);
    let cid = h.server_surface_id(&child);
    assert!(h.state.session_ref().frame_backpressure.is_deferred(cid));
    assert!(h.state.session_ref().sync_tree.is_deferred_ancestor(pid));
    h.drain_messages();

    h.ack_frame(in_flight_seqs.remove(0));
    let msgs = h.drain_messages();
    let mut saw_child_buf = false;
    let mut saw_child_commit = false;
    let mut saw_parent_flush_commit = false;
    for msg in msgs {
        match msg {
            SendType::RawBuffer(rb) if rb.header.surface == cid.0 => {
                saw_child_buf = true;
                in_flight_seqs.push(rb.header.frame_seq);
            },
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            })) if surface.surface == cid => {
                saw_child_commit = true;
            },
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) if surface.surface == pid && st.buffer.is_none() => {
                saw_parent_flush_commit = true;
            },
            _ => {},
        }
    }
    assert!(saw_child_buf && saw_child_commit && saw_parent_flush_commit);
    assert!(!h.state.session_ref().sync_tree.is_deferred_ancestor(pid));

    // 9. Reconnect resets credits and caps initial `sync_surface_tree` across
    //    `MAX_IN_FLIGHT_FRAMES + 2` buffered toplevels.
    h.disconnect_wprsc();
    let mut toplevels = Vec::new();
    for idx in 0..(constants::MAX_IN_FLIGHT_FRAMES + 2) {
        let (surf, pool, buf, mut file, mut px) = make_shm_surface(&format!("tl_{idx}"), &mut h);
        let xdg_surf = wm_base.get_xdg_surface(&surf, &h.qh, ());
        let tl = xdg_surf.get_toplevel(&h.qh, ());
        surf.commit();
        h.roundtrip();
        paint_rect(
            &mut px,
            0,
            0,
            width,
            height,
            [0x10 + idx as u8, 0x20, 0x30, 0xFF],
        );
        file.rewind().unwrap();
        file.write_all(&px).unwrap();
        surf.attach(Some(&buf), 0, 0);
        surf.commit();
        toplevels.push((surf, xdg_surf, tl, pool, buf, file));
    }
    h.roundtrip();

    h.connect_wprsc();
    let sync_msgs = h.drain_messages();
    let mut sync_seqs: Vec<u64> = sync_msgs
        .iter()
        .filter_map(|m| match m {
            SendType::RawBuffer(rb) => Some(rb.header.frame_seq),
            SendType::Object(_) | SendType::VideoFrame(_) => None,
        })
        .collect();
    assert_eq!(sync_seqs.len(), constants::MAX_IN_FLIGHT_FRAMES);
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        constants::MAX_IN_FLIGHT_FRAMES
    );
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 2);

    // Acking two synced frames flushes the remaining 2 deferred toplevels.
    for _ in 0..2 {
        h.ack_frame(sync_seqs.remove(0));
        let flushed_rbs: Vec<u64> = h
            .drain_messages()
            .into_iter()
            .filter_map(|m| match m {
                SendType::RawBuffer(rb) => Some(rb.header.frame_seq),
                SendType::Object(_) | SendType::VideoFrame(_) => None,
            })
            .collect();
        assert_eq!(flushed_rbs.len(), 1);
        sync_seqs.extend(flushed_rbs);
    }
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wl_surface_frame_pacing_deferred_detached_and_disconnect_wire() {
    use std::io::Seek;
    use std::io::Write;

    let mut h = WaylandTestHarness::new(true);
    // Use a short frame interval so timer tests finish in milliseconds.
    h.state.frame_interval = Duration::from_millis(5);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let path = std::env::temp_dir().join(format!(
        "wprs_frame_pace_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.write_all(&[0x11; 16]).unwrap();
    _ = std::fs::remove_file(&path);
    let pool = shm.create_pool(file.as_fd(), 16, &h.qh, ());
    let buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &h.qh, ());
    let surface = compositor.create_surface(&h.qh, ());

    let mut in_flight_seqs = Vec::new();
    let commit_frame =
        |h: &mut WaylandTestHarness, file: &mut std::fs::File, fill: u8, cb_tag: u32| {
            file.rewind().unwrap();
            file.write_all(&[fill; 16]).unwrap();
            surface.attach(Some(&buf), 0, 0);
            let _cb = surface.frame(&h.qh, cb_tag);
            surface.commit();
            h.roundtrip();
        };

    // 1. Unthrottled commits consume credits and fire `wl_surface.frame` callbacks.
    for i in 0..constants::MAX_IN_FLIGHT_FRAMES {
        commit_frame(&mut h, &mut file, 0x20 + i as u8, 100 + i as u32);
    }
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            in_flight_seqs.push(rb.header.frame_seq);
        }
    }
    assert_eq!(in_flight_seqs.len(), constants::MAX_IN_FLIGHT_FRAMES);
    h.pump_timers_until(Duration::from_secs(2), |h| {
        h.client_data.frame_callbacks_done.len() >= constants::MAX_IN_FLIGHT_FRAMES
    });
    assert_eq!(h.client_data.frame_callbacks_done, vec![100, 101, 102]);
    h.client_data.frame_callbacks_done.clear();

    // 2. Backpressured commit is deferred and HOLDS its `wl_surface.frame` callback.
    commit_frame(&mut h, &mut file, 0x40, 200);
    assert!(h.drain_messages().is_empty());
    h.pump_timers(Duration::from_millis(25));
    assert!(
        h.client_data.frame_callbacks_done.is_empty(),
        "frame callback must remain held while surface is deferred"
    );

    // 3. Acking a credit flushes the surface and releases its held frame callback.
    h.ack_frame(in_flight_seqs.remove(0));
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            in_flight_seqs.push(rb.header.frame_seq);
        }
    }
    h.pump_timers_until(Duration::from_secs(2), |h| {
        !h.client_data.frame_callbacks_done.is_empty()
    });
    assert_eq!(h.client_data.frame_callbacks_done, vec![200]);
    h.client_data.frame_callbacks_done.clear();

    // 4. Disconnecting while a surface is deferred releases its held callback
    //    so apps never freeze on detach.
    commit_frame(&mut h, &mut file, 0x50, 300);
    h.pump_timers(Duration::from_millis(20));
    assert!(h.client_data.frame_callbacks_done.is_empty());

    h.disconnect_wprsc();
    h.pump_timers_until(Duration::from_secs(2), |h| {
        !h.client_data.frame_callbacks_done.is_empty()
    });
    assert_eq!(h.client_data.frame_callbacks_done, vec![300]);
    h.client_data.frame_callbacks_done.clear();

    // 5. Detached commits fire `wl_surface.frame` normally.
    commit_frame(&mut h, &mut file, 0x60, 400);
    h.pump_timers_until(Duration::from_secs(2), |h| {
        !h.client_data.frame_callbacks_done.is_empty()
    });
    assert_eq!(h.client_data.frame_callbacks_done, vec![400]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_monotonic_client_and_surface_ids_across_clients_and_protocol_reuse() {
    let mut h = WaylandTestHarness::new(true);

    // Connect a second independent Wayland client to the same `wprsd` display.
    let (server_sock_b, client_sock_b) = UnixStream::pair().unwrap();
    h.display
        .handle()
        .insert_client(
            server_sock_b,
            Arc::new(ClientState::new(h.state.serializer.writer())),
        )
        .unwrap();
    let conn_b = Connection::from_socket(client_sock_b).unwrap();
    let mut event_queue_b: EventQueue<WireClientData> = conn_b.new_event_queue();
    let qh_b = event_queue_b.handle();
    let mut client_data_b = WireClientData::default();
    let registry_b = conn_b.display().get_registry(&qh_b, ());

    let roundtrip_b = |h: &mut WaylandTestHarness,
                       conn_b: &Connection,
                       queue_b: &mut EventQueue<WireClientData>,
                       data_b: &mut WireClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn_b.display().sync(&queue_b.handle(), Arc::clone(&done));
        conn_b.flush().unwrap();
        h.display.dispatch_clients(&mut h.state).unwrap();
        h.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            queue_b.blocking_dispatch(data_b).unwrap();
        }
        h.drain_pending_encode();
    };
    roundtrip_b(&mut h, &conn_b, &mut event_queue_b, &mut client_data_b);
    roundtrip_b(&mut h, &conn_b, &mut event_queue_b, &mut client_data_b);

    let compositor_a = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base_a = h.client_data.xdg_wm_base.clone().unwrap();
    let compositor_b = client_data_b.compositor.clone().unwrap();
    let xdg_wm_base_b = client_data_b.xdg_wm_base.clone().unwrap();

    // 1. Both clients create a toplevel surface with identical Wayland protocol
    //    IDs and must receive distinct, non-zero, strictly monotonic
    //    `ClientId`s and `WlSurfaceId`s.
    let surf_a1 = compositor_a.create_surface(&h.qh, ());
    let xdg_a1 = xdg_wm_base_a.get_xdg_surface(&surf_a1, &h.qh, ());
    let tl_a1 = xdg_a1.get_toplevel(&h.qh, ());
    let surf_b1 = compositor_b.create_surface(&qh_b, ());
    let xdg_b1 = xdg_wm_base_b.get_xdg_surface(&surf_b1, &qh_b, ());
    let tl_b1 = xdg_b1.get_toplevel(&qh_b, ());
    let shared_proto_id = surf_a1.id().protocol_id();
    assert_eq!(
        surf_b1.id().protocol_id(),
        shared_proto_id,
        "both clients must allocate the same Wayland protocol object ID"
    );

    surf_a1.commit();
    h.roundtrip();
    let (client_a_id, surf_a1_id) = h
        .drain_requests()
        .into_iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            }) => Some((surface.client, surface.surface)),
            _ => None,
        })
        .expect("client A commit must emit SurfaceRequest::Commit");

    surf_b1.commit();
    roundtrip_b(&mut h, &conn_b, &mut event_queue_b, &mut client_data_b);
    let (client_b_id, surf_b1_id) = h
        .drain_requests()
        .into_iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            }) => Some((surface.client, surface.surface)),
            _ => None,
        })
        .expect("client B commit must emit SurfaceRequest::Commit");

    assert!(client_a_id.0 > 0);
    assert!(client_b_id.0 > client_a_id.0);
    assert!(surf_a1_id.0 > 0);
    assert!(surf_b1_id.0 > surf_a1_id.0);

    // 2. Repeated `ClientId::new`, `WlSurfaceId::new`, `from_surface_data`, and
    //    `ClientSurface::new` calls on the same handles return identical IDs.
    {
        let oid_a = h.state.object_map[&surf_a1_id].clone();
        let server_client_a = h.state.dh.get_client(oid_a.clone()).unwrap();
        let server_surf_a: ServerWlSurface = server_client_a
            .object_from_protocol_id(&h.state.dh, oid_a.protocol_id())
            .unwrap();
        assert_eq!(WireClientId::from_client(&server_client_a), client_a_id);
        assert_eq!(WlSurfaceId::from_surface(&server_surf_a), surf_a1_id);
        assert_eq!(
            compositor::with_states(&server_surf_a, WlSurfaceId::from_surface_data),
            surf_a1_id
        );
        assert_eq!(
            ClientSurface::from_surface(&server_surf_a).unwrap(),
            ClientSurface {
                client: client_a_id,
                surface: surf_a1_id,
            }
        );

        let oid_b = h.state.object_map[&surf_b1_id].clone();
        let server_client_b = h.state.dh.get_client(oid_b.clone()).unwrap();
        let server_surf_b: ServerWlSurface = server_client_b
            .object_from_protocol_id(&h.state.dh, oid_b.protocol_id())
            .unwrap();
        assert_eq!(WireClientId::from_client(&server_client_b), client_b_id);
        assert_eq!(WlSurfaceId::from_surface(&server_surf_b), surf_b1_id);
        assert_eq!(
            compositor::with_states(&server_surf_b, WlSurfaceId::from_surface_data),
            surf_b1_id
        );
        assert_eq!(
            ClientSurface::from_surface(&server_surf_b).unwrap(),
            ClientSurface {
                client: client_b_id,
                surface: surf_b1_id,
            }
        );
    }

    // IDs remain stable across `wprsc` disconnect and reconnect sync.
    h.disconnect_wprsc();
    h.connect_wprsc();
    let resynced: HashSet<(WireClientId, WlSurfaceId)> = h
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            }) => Some((surface.client, surface.surface)),
            _ => None,
        })
        .collect();
    assert_eq!(
        resynced,
        HashSet::from([(client_a_id, surf_a1_id), (client_b_id, surf_b1_id)])
    );

    // 3. Destroying `surf_a1` and recreating a new surface on client A reuses
    //    the Wayland protocol object ID, yet allocates a strictly newer
    //    monotonic `WlSurfaceId`.
    tl_a1.destroy();
    xdg_a1.destroy();
    surf_a1.destroy();
    h.roundtrip();
    assert!(h.drain_requests().iter().any(|req| matches!(
        req,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Destroyed,
        }) if *surface
            == ClientSurface {
                client: client_a_id,
                surface: surf_a1_id,
            }
    )));

    let surf_a2 = compositor_a.create_surface(&h.qh, ());
    assert_eq!(
        surf_a2.id().protocol_id(),
        shared_proto_id,
        "client A must reuse the destroyed surface's protocol object ID"
    );
    let xdg_a2 = xdg_wm_base_a.get_xdg_surface(&surf_a2, &h.qh, ());
    let _tl_a2 = xdg_a2.get_toplevel(&h.qh, ());
    surf_a2.commit();
    h.roundtrip();
    let (client_a2_id, surf_a2_id) = h
        .drain_requests()
        .into_iter()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            }) => Some((surface.client, surface.surface)),
            _ => None,
        })
        .expect("recreated surface must emit SurfaceRequest::Commit");
    assert_eq!(client_a2_id, client_a_id);
    assert!(surf_a2_id.0 > surf_b1_id.0);
    assert_ne!(surf_a2_id, surf_a1_id);

    // 4. Disconnecting client B emits `Request::ClientDisconnected` with the
    //    exact monotonic `ClientId` previously reported in its requests.
    drop(tl_b1);
    drop(xdg_b1);
    drop(surf_b1);
    drop(xdg_wm_base_b);
    drop(compositor_b);
    drop(registry_b);
    drop(qh_b);
    drop(event_queue_b);
    drop(client_data_b);
    drop(conn_b);
    h.display.dispatch_clients(&mut h.state).unwrap();
    h.display.flush_clients().unwrap();
    let disconnected_ids: Vec<WireClientId> = h
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::ClientDisconnected(id) => Some(id),
            _ => None,
        })
        .collect();
    assert_eq!(disconnected_ids, vec![client_b_id]);
}

#[test]
#[cfg_attr(miri, ignore)]
#[should_panic(expected = "Wayland client missing ClientState")]
fn test_client_id_new_panics_without_client_state() {
    struct NoClientState;
    impl ClientData for NoClientState {
        fn initialized(&self, _client_id: BackendClientId) {}
        fn disconnected(&self, _client_id: BackendClientId, _reason: DisconnectReason) {}
    }

    let display: Display<()> = Display::new().unwrap();
    let (server_sock, _client_sock) = UnixStream::pair().unwrap();
    let client = display
        .handle()
        .insert_client(server_sock, Arc::new(NoClientState))
        .unwrap();
    let _ = WireClientId::from_client(&client);
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_client_session_remove_surface_returns_held_callbacks_and_disconnect_resets_session() {
    use std::fs::File;
    use std::io::Read;
    use std::io::Seek;
    use std::io::Write;
    use std::time::Instant;

    use nix::fcntl::OFlag;
    use nix::unistd;
    use wprs_proto::serialization::Event;
    use wprs_proto::serialization::RecvType;
    use wprs_proto::serialization::wayland::AxisScroll;
    use wprs_proto::serialization::wayland::KeyInner;
    use wprs_proto::serialization::wayland::KeyState;
    use wprs_proto::serialization::wayland::KeyboardEvent;
    use wprs_proto::serialization::wayland::PointerEvent;
    use wprs_proto::serialization::wayland::PointerEventKind;
    use wprs_proto::serialization::wayland::SelectionId;
    use wprs_proto::serialization::wayland::SelectionKind;
    use wprs_proto::serialization::wayland::SelectionMessage;

    let mut h = WaylandTestHarness::new(true);
    h.state.frame_interval = Duration::ZERO;
    let conn1 = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let path = std::env::temp_dir().join(format!(
        "wprs_session_reset_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    file.write_all(&[0x11; 16]).unwrap();
    _ = std::fs::remove_file(&path);
    let pool = shm.create_pool(file.as_fd(), 16, &h.qh, ());
    let buf = pool.create_buffer(0, 2, 2, 8, wl_shm::Format::Argb8888, &h.qh, ());
    let surface = compositor.create_surface(&h.qh, ());

    // Exhaust all frame credits so the next commit defers and holds a real
    // `WlCallback` on `surface`.
    for i in 0..constants::MAX_IN_FLIGHT_FRAMES {
        file.rewind().unwrap();
        file.write_all(&[0x20 + i as u8; 16]).unwrap();
        surface.attach(Some(&buf), 0, 0);
        surface.commit();
        h.roundtrip();
    }
    let sid = h.server_surface_id(&surface);
    h.drain_messages();

    // Deferred commit populates `held_frame_callbacks`, `frame_backpressure`,
    // and keeps `synced_buffer` + `committed`. Also populate `pending_pointer_hint`,
    // `last_pointer_pos`, `dirty_sync`, and `deferred_sync_ancestor`.
    file.rewind().unwrap();
    file.write_all(&[0x55; 16]).unwrap();
    let _cb1 = surface.frame(&h.qh, 701);
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();

    h.state.handle_event(
        conn1,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid,
                position: (10.0, 15.0).into(),
                kind: PointerEventKind::Enter { serial: 500 },
            },
            PointerEvent {
                surface_id: sid,
                position: (10.0, 15.0).into(),
                kind: PointerEventKind::Axis {
                    horizontal: AxisScroll {
                        absolute: 12.0,
                        ..Default::default()
                    },
                    vertical: AxisScroll::default(),
                    source: None,
                },
            },
        ])),
    );
    {
        let session = h.state.session_mut();
        session.sync_tree.mark_dirty_sync(sid);
        session.sync_tree.mark_deferred_ancestor(sid);
    }

    // 1. `ClientSession::remove_surface` atomically clears all per-surface
    //    fields + sync-tree marks + deferred queue + matching `last_pointer_pos`
    //    and returns the held frame callbacks for release.
    let removed = h.state.session_mut().remove_surface(sid);
    assert!(removed.was_committed);
    assert!(removed.was_deferred);
    let held = removed
        .held_frame_callbacks
        .expect("remove_surface must return held frame callbacks");
    assert_eq!(held.callbacks.len(), 1);
    assert!(!h.state.session_ref().surfaces.contains_key(&sid));
    assert!(!h.state.session_ref().sync_tree.is_dirty_sync(sid));
    assert!(!h.state.session_ref().sync_tree.is_deferred_ancestor(sid));
    assert!(!h.state.session_ref().frame_backpressure.is_deferred(sid));
    assert_eq!(h.state.session_ref().last_pointer_pos, None);

    h.state
        .schedule_or_fire_frame_callbacks(held.surface, sid, held.callbacks, held.ready_at);
    h.roundtrip();
    assert_eq!(h.client_data.frame_callbacks_done, vec![701]);
    h.client_data.frame_callbacks_done.clear();

    // 2. Populate every session-scoped subsystem (per-surface state, deferred
    //    callback, pointer/keyboard state, serial map, pending receive pipe),
    //    then disconnect -> `session` becomes `None` with zero stale state.
    file.rewind().unwrap();
    file.write_all(&[0x66; 16]).unwrap();
    let _cb2 = surface.frame(&h.qh, 702);
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();

    h.state.handle_event(
        conn1,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid,
                position: (4.0, 8.0).into(),
                kind: PointerEventKind::Enter { serial: 600 },
            },
            PointerEvent {
                surface_id: sid,
                position: (4.0, 8.0).into(),
                kind: PointerEventKind::Press {
                    serial: 601,
                    button: 0x110,
                },
            },
        ])),
    );
    h.state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 602,
            surface_id: sid,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    h.state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            serial: 603,
            raw_code: 30,
            state: KeyState::Pressed,
        }))),
    );
    h.state.handle_event(
        conn1,
        RecvType::Object(Event::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(1),
            serial: None,
            mime_types: vec!["text/plain".to_string()],
        })),
    );
    let (pipe_read, pipe_write) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    h.state.request_host_selection_read(
        SelectionKind::Clipboard,
        SelectionId(1),
        "text/plain".to_string(),
        pipe_write,
    );
    h.roundtrip();
    let old_button_serial = h
        .client_data
        .last_button_serial
        .expect("pointer button press must produce server serial");
    assert!(!h.state.session_ref().seat_focus.pressed_keys().is_empty());
    assert!(
        !h.state
            .session_ref()
            .seat_focus
            .pressed_buttons()
            .is_empty()
    );
    assert!(!h.state.pipe_pump.is_empty());
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid));

    h.disconnect_wprsc();
    assert!(h.state.session.is_none());
    assert!(h.state.pipe_pump.is_empty());
    let kbd = h.state.seat.get_keyboard().unwrap();
    assert!(kbd.pressed_keys().is_empty());
    assert!(kbd.current_focus().is_none());
    assert!(
        !h.state
            .check_client_stall(wprs_proto::time::BootTime::now() + constants::STALL_TIMEOUT * 2)
    );
    assert_eq!(
        h.state
            .compress_dormant_shadows(Instant::now() + constants::DORMANT_SHADOW_IDLE_TIMEOUT * 2),
        0
    );

    // Held frame callback was released and pending receive pipe was closed.
    h.roundtrip();
    assert_eq!(h.client_data.frame_callbacks_done, vec![702]);
    let mut pipe_bytes = Vec::new();
    File::from(pipe_read).read_to_end(&mut pipe_bytes).unwrap();
    assert!(pipe_bytes.is_empty());

    // 3. Subsequent reconnect starts with a completely fresh `ClientSession`.
    h.connect_wprsc();
    let session = h
        .state
        .session
        .as_ref()
        .expect("reconnect must allocate a fresh ClientSession");
    assert!(session.conn_id > conn1);
    assert!(session.surfaces.is_empty());
    assert_eq!(session.frame_backpressure.in_flight_count(), 0);
    assert_eq!(session.frame_backpressure.deferred_len(), 0);
    assert_eq!(session.last_pointer_pos, None);
    assert!(session.serial_map.get(old_button_serial.into()).is_none());
    assert!(session.seat_focus.pressed_keys().is_empty());
    assert!(session.seat_focus.pressed_buttons().is_empty());
    assert!(
        !session
            .heartbeat
            .is_stalled(wprs_proto::time::BootTime::now())
    );
    assert!(h.state.pipe_pump.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_single_pixel_buffer_release_shadow_invalidation_pause_and_reconnect_wire() {
    use std::io::Write;

    use wprs_proto::serialization::Event;
    use wprs_proto::serialization::RecvType;
    use wprs_proto::serialization::wayland::SinglePixelBuffer;
    use wprs_proto::serialization::wayland::SurfaceEvent;
    use wprs_proto::serialization::wayland::SurfaceEventPayload;

    let mut h = WaylandTestHarness::new(true);
    h.state.frame_interval = Duration::ZERO;
    let conn_id = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let viewporter = h.client_data.viewporter.clone().unwrap();
    let spb_mgr = h
        .client_data
        .single_pixel_buffer_manager
        .clone()
        .expect("wprsd must advertise wp_single_pixel_buffer_manager_v1");
    assert_eq!(spb_mgr.version(), 1);

    // Create a toplevel with `wp_viewport.set_destination(320, 240)` and an
    // initial `wl_shm` frame so a shadow buffer exists in `ClientSession`.
    let surface = compositor.create_surface(&h.qh, ());
    let xdg_surface = wm_base.get_xdg_surface(&surface, &h.qh, ());
    let _xdg_toplevel = xdg_surface.get_toplevel(&h.qh, ());
    let viewport = viewporter.get_viewport(&surface, &h.qh, ());
    viewport.set_destination(320, 240);
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    h.configure_toplevel(sid);
    h.drain_messages();

    let shm_path = std::env::temp_dir().join(format!(
        "wprs_spb_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut shm_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&shm_path)
        .unwrap();
    shm_file.write_all(&[0x42; 64]).unwrap();
    _ = std::fs::remove_file(&shm_path);
    let pool = shm.create_pool(shm_file.as_fd(), 64, &h.qh, ());
    let shm_buf = pool.create_buffer(0, 4, 4, 16, wl_shm::Format::Argb8888, &h.qh, ());

    surface.attach(Some(&shm_buf), 0, 0);
    surface.damage_buffer(0, 0, 4, 4);
    surface.commit();
    h.roundtrip();
    let shm_msgs = h.drain_messages();
    let mut shm_raw_count = 0usize;
    for msg in shm_msgs {
        if let SendType::RawBuffer(rb) = msg {
            shm_raw_count += 1;
            h.ack_frame(rb.header.frame_seq);
        }
    }
    assert_eq!(shm_raw_count, 1);
    assert!(h.state.session_ref().has_synced_buffer(sid));

    // 1. Commit a translucent single-pixel buffer: must release `wl_buffer`
    //    immediately, clear the stale `ShadowBuffer`, emit zero `RawBuffer`s,
    //    and forward `BufferAssignment::SinglePixel` + `viewport_state`.
    let color1 = SinglePixelBuffer {
        r: 0x8000_0000,
        g: 0x4000_0000,
        b: 0x2000_0000,
        a: 0x8000_0000,
    };
    let released1 = Arc::new(AtomicBool::new(false));
    let spb1 = spb_mgr.create_u32_rgba_buffer(
        color1.r,
        color1.g,
        color1.b,
        color1.a,
        &h.qh,
        Arc::clone(&released1),
    );
    surface.attach(Some(&spb1), 0, 0);
    surface.commit();
    h.roundtrip();
    assert!(
        released1.load(Ordering::Acquire),
        "wprsd must immediately release single-pixel wl_buffer after commit"
    );
    assert!(
        !h.state.session_ref().has_synced_buffer(sid),
        "Switching from wl_shm to SinglePixel must clear stale ShadowBuffer"
    );
    let msgs = h.drain_messages();
    assert!(
        !msgs
            .iter()
            .any(|m| matches!(m, SendType::RawBuffer(_) | SendType::VideoFrame(_))),
        "Single-pixel commit must emit zero RawBuffer or VideoFrame messages"
    );
    let spb1_commit = msgs
        .into_iter()
        .find_map(|m| match m {
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) if surface.surface == sid => Some(st),
            _ => None,
        })
        .expect("SinglePixel commit must emit SurfaceRequest::Commit");
    assert_eq!(
        spb1_commit.buffer,
        Some(BufferAssignment::SinglePixel(color1))
    );
    assert_eq!(
        spb1_commit.viewport_state.and_then(|vp| vp.dst),
        Some((320, 240).into()),
    );

    // 2. Switching back to the EXACT SAME `wl_shm` bytes must NOT diff against
    //    a stale shadow (must send a fresh full `RawBuffer`).
    surface.attach(Some(&shm_buf), 0, 0);
    surface.damage_buffer(0, 0, 4, 4);
    surface.commit();
    h.roundtrip();
    let mut returned_raw_count = 0usize;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            assert!(
                !rb.header.incremental,
                "Returning from SinglePixel to identical wl_shm must send a full frame"
            );
            returned_raw_count += 1;
            h.ack_frame(rb.header.frame_seq);
        }
    }
    assert_eq!(returned_raw_count, 1);
    assert!(h.state.session_ref().has_synced_buffer(sid));

    // 3. Pause surface (`Paused(true)`), commit a new single-pixel buffer with
    //    a `wl_surface.frame` callback -> must hold commit + frame callback
    //    until `Paused(false)` flushes `BufferAssignment::SinglePixel`.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::Paused(true),
        })),
    );
    let color2 = SinglePixelBuffer {
        r: 0,
        g: u32::MAX,
        b: 0,
        a: u32::MAX,
    };
    let released2 = Arc::new(AtomicBool::new(false));
    let spb2 = spb_mgr.create_u32_rgba_buffer(
        color2.r,
        color2.g,
        color2.b,
        color2.a,
        &h.qh,
        Arc::clone(&released2),
    );
    let _cb = surface.frame(&h.qh, 901);
    surface.attach(Some(&spb2), 0, 0);
    surface.commit();
    h.roundtrip();
    assert!(released2.load(Ordering::Acquire));
    assert!(
        h.drain_messages().is_empty(),
        "Paused SinglePixel commit must not be sent while paused"
    );
    assert!(
        h.client_data.frame_callbacks_done.is_empty(),
        "Paused SinglePixel commit must hold wl_surface.frame callback"
    );

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::Paused(false),
        })),
    );
    h.roundtrip();
    let resumed_msgs = h.drain_messages();
    assert!(
        !resumed_msgs
            .iter()
            .any(|m| matches!(m, SendType::RawBuffer(_) | SendType::VideoFrame(_)))
    );
    assert!(resumed_msgs.iter().any(|m| matches!(
        m,
        SendType::Object(Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        })) if surface.surface == sid && st.buffer == Some(BufferAssignment::SinglePixel(color2))
    )));
    assert_eq!(h.client_data.frame_callbacks_done, vec![901]);

    // 4. Reconnect resync replays `BufferAssignment::SinglePixel(color2)` +
    //    `viewport_state` cleanly with zero `RawBuffer`.
    h.connect_wprsc();
    let resync_msgs = h.drain_messages();
    assert!(
        !resync_msgs
            .iter()
            .any(|m| matches!(m, SendType::RawBuffer(_) | SendType::VideoFrame(_)))
    );
    let resync_commit = resync_msgs
        .into_iter()
        .find_map(|m| match m {
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) if surface.surface == sid => Some(st),
            _ => None,
        })
        .expect("Reconnect resync must replay SinglePixel surface");
    assert_eq!(
        resync_commit.buffer,
        Some(BufferAssignment::SinglePixel(color2))
    );
    assert_eq!(
        resync_commit.viewport_state.and_then(|vp| vp.dst),
        Some((320, 240).into()),
    );

    spb1.destroy();
    spb2.destroy();
    viewport.destroy();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_subsurface_set_position_double_buffered_on_parent_commit_wire() {
    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();

    // 1. Desync child commit must not apply a pending `set_position` before the
    //    parent commits.
    let parent = compositor.create_surface(&h.qh, ());
    let child = compositor.create_surface(&h.qh, ());
    let sub = subcompositor.get_subsurface(&child, &parent, &h.qh, ());
    sub.set_desync();
    parent.commit();
    h.roundtrip();
    let parent_id = h.server_surface_id(&parent);
    h.drain_requests();

    sub.set_position(15, 25);
    child.commit();
    h.roundtrip();

    let child_id = h.server_surface_id(&child);
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && st.role == Some(Role::SubSurface(SubSurfaceState {
                parent: parent_id,
                location: (0, 0).into(),
                sync: false,
            }))
    )));

    // Committing `parent` latches `(15, 25)` into `parent`'s committed child
    // positions and subsequent `child` commits report `(15, 25)`.
    parent.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == parent_id
            && st.z_ordered_children.contains(&SubsurfacePosition {
                id: child_id,
                position: (15, 25).into(),
            })
    )));

    // Trigger an observable state change on `child` so `child.commit()` isn't
    // deduplicated away.
    child.set_buffer_scale(2);
    child.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == child_id
            && st.role == Some(Role::SubSurface(SubSurfaceState {
                parent: parent_id,
                location: (15, 25).into(),
                sync: false,
            }))
    )));

    // 2. Multilevel sync chain `gp -> mid -> leaf`: committing only `gp`
    //    without committing `mid` must NOT apply `sub_leaf.set_position(40, 50)`.
    let gp = compositor.create_surface(&h.qh, ());
    let mid = compositor.create_surface(&h.qh, ());
    let leaf = compositor.create_surface(&h.qh, ());
    let _sub_mid = subcompositor.get_subsurface(&mid, &gp, &h.qh, ());
    let sub_leaf = subcompositor.get_subsurface(&leaf, &mid, &h.qh, ());
    leaf.commit();
    mid.commit();
    gp.commit();
    h.roundtrip();
    let mid_id = h.server_surface_id(&mid);
    let leaf_id = h.server_surface_id(&leaf);
    h.drain_requests();

    sub_leaf.set_position(40, 50);
    leaf.commit();
    gp.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(
        !reqs.iter().any(|r| matches!(
            r,
            Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(st),
                ..
            }) if st.z_ordered_children.contains(&SubsurfacePosition {
                id: leaf_id,
                position: (40, 50).into(),
            })
        )),
        "grandparent commit without mid commit must not latch leaf position: {reqs:?}"
    );

    // Committing `mid` then `gp` applies `sub_leaf.set_position(40, 50)`.
    mid.commit();
    gp.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    assert!(reqs.iter().any(|r| matches!(
        r,
        Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(st),
        }) if surface.surface == mid_id
            && st.z_ordered_children.contains(&SubsurfacePosition {
                id: leaf_id,
                position: (40, 50).into(),
            })
    )));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_viewport_bad_size_and_bufferless_scale_out_of_buffer_wire() {
    use std::io::Write;

    use wayland_protocols::wp::viewporter::client::wp_viewport;

    let make_shm_buffer = |h: &WaylandTestHarness, tag: &str, w: i32, hh: i32| {
        let shm = h.client_data.shm.clone().unwrap();
        let stride = w * 4;
        let len = (stride * hh) as usize;
        let path = std::env::temp_dir().join(format!(
            "wprs_vp_test_{tag}_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        file.write_all(&vec![0x33u8; len]).unwrap();
        _ = std::fs::remove_file(&path);
        let pool = shm.create_pool(file.as_fd(), len as i32, &h.qh, ());
        let buf = pool.create_buffer(0, w, hh, stride, wl_shm::Format::Argb8888, &h.qh, ());
        (pool, buf, file)
    };

    // 1. Fractional source size without destination after an initial buffer
    //    commit must raise `wp_viewport::Error::BadSize` and must NOT forward
    //    the invalid commit to `wprsc`.
    {
        let mut h = WaylandTestHarness::new(true);
        let compositor = h.client_data.compositor.clone().unwrap();
        let viewporter = h.client_data.viewporter.clone().unwrap();
        let surface = compositor.create_surface(&h.qh, ());
        let (_pool, buf, _file) = make_shm_buffer(&h, "bad_size", 4, 4);

        surface.attach(Some(&buf), 0, 0);
        surface.commit();
        h.roundtrip();
        h.drain_requests();

        let vp = viewporter.get_viewport(&surface, &h.qh, ());
        vp.set_source(0.0, 0.0, 2.5, 2.0);
        surface.commit();
        let err = h
            .try_roundtrip()
            .expect("fractional source without destination must trigger wp_viewport::BadSize");
        assert_eq!(err.object_interface, "wp_viewport");
        assert_eq!(err.code, wp_viewport::Error::BadSize as u32);
        let reqs = h.drain_requests();
        assert!(
            !reqs.iter().any(|r| matches!(
                r,
                Request::Surface(SurfaceRequest {
                    payload: SurfaceRequestPayload::Commit(_),
                    ..
                })
            )),
            "invalid BadSize commit must not be forwarded to wprsc: {reqs:?}"
        );
    }

    // 2. Bufferless `set_buffer_scale(2)` shrinking logical buffer size below
    //    the active viewport source rectangle must raise
    //    `wp_viewport::Error::OutOfBuffer` and must NOT forward to `wprsc`.
    {
        let mut h = WaylandTestHarness::new(true);
        let compositor = h.client_data.compositor.clone().unwrap();
        let viewporter = h.client_data.viewporter.clone().unwrap();
        let surface = compositor.create_surface(&h.qh, ());
        let (_pool, buf, _file) = make_shm_buffer(&h, "oob_scale", 8, 4);

        surface.attach(Some(&buf), 0, 0);
        surface.commit();
        h.roundtrip();

        let vp = viewporter.get_viewport(&surface, &h.qh, ());
        vp.set_source(2.0, 0.0, 4.0, 4.0);
        vp.set_destination(4, 4);
        surface.commit();
        h.roundtrip();
        h.drain_requests();

        surface.set_buffer_scale(2);
        surface.commit();
        let err = h.try_roundtrip().expect(
            "bufferless set_buffer_scale shrinking below viewport source must trigger OutOfBuffer",
        );
        assert_eq!(err.object_interface, "wp_viewport");
        assert_eq!(err.code, wp_viewport::Error::OutOfBuffer as u32);
        let reqs = h.drain_requests();
        assert!(
            !reqs.iter().any(|r| matches!(
                r,
                Request::Surface(SurfaceRequest {
                    payload: SurfaceRequestPayload::Commit(_),
                    ..
                })
            )),
            "invalid OutOfBuffer commit must not be forwarded to wprsc: {reqs:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pointer_leave_emitted_synchronously_when_focused_surface_destroyed_wire() {
    use wprs_proto::serialization::Event;
    use wprs_proto::serialization::RecvType;
    use wprs_proto::serialization::wayland::PointerEvent;
    use wprs_proto::serialization::wayland::PointerEventKind;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();

    let s1 = compositor.create_surface(&h.qh, ());
    let s2 = compositor.create_surface(&h.qh, ());
    s1.commit();
    s2.commit();
    h.roundtrip();

    let sid1 = h.server_surface_id(&s1);
    let sid2 = h.server_surface_id(&s2);
    let s1_proto = s1.id().protocol_id();
    let s2_proto = s2.id().protocol_id();

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: sid1,
            position: (12.0, 18.0).into(),
            kind: PointerEventKind::Enter { serial: 1 },
        }])),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.pointer_focus_events,
        vec![WirePointerFocusEvent::Enter(s1_proto)]
    );
    assert!(
        h.state
            .seat
            .get_pointer()
            .unwrap()
            .current_focus()
            .is_some()
    );
    h.client_data.pointer_focus_events.clear();

    // Destroying the pointer-focused surface must synchronously emit
    // `wl_pointer.leave` and clear Smithay's pointer focus.
    s1.destroy();
    h.roundtrip();
    assert_eq!(
        h.client_data.pointer_focus_events,
        vec![WirePointerFocusEvent::Leave(s1_proto)]
    );
    assert!(
        h.state
            .seat
            .get_pointer()
            .unwrap()
            .current_focus()
            .is_none()
    );
    h.client_data.pointer_focus_events.clear();

    // Subsequent enter on `s2` must emit only `Enter(s2)` with no stale leave.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: sid2,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Enter { serial: 2 },
        }])),
    );
    h.roundtrip();
    assert_eq!(
        h.client_data.pointer_focus_events,
        vec![WirePointerFocusEvent::Enter(s2_proto)]
    );
}
