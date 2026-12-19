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

//! Mock-host Wayland wire tests for host-colored `xdg_toplevel_icon_v1` badges.

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::shell::WaylandSurface;
use wprs_protocol::host_color::BorderWidth;
use wprs_protocol::host_color::HostColor;
use wprs_protocol::host_color::Rgba8;
use wprs_protocol::host_color::derive_host_color;
use wprs_protocol::serialization::Capabilities;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::DisconnectReason;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland;
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::SinglePixelBuffer;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::ToplevelIcon;
use wprs_protocol::serialization::wayland::ToplevelIconBuffer;
use wprs_protocol::serialization::wayland::ToplevelIconUpdate;
use wprs_protocol::serialization::wayland::ViewportState;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell;

use super::ClientDndHarness;
use super::HostBorderLifecycleEvent;
use super::HostXdgReq;
use super::make_client_surface_state;
use crate::client::ClientOptions;
use crate::client::icon_badge::composite_icon_badge;

fn commit_and_sync(h: &mut ClientDndHarness, state: SurfaceState) {
    let surface = state.client_surface();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(Box::new(state)),
        })));
    h.sync();
}

fn proto_id_of(h: &mut ClientDndHarness, client_id: ClientId, sid: WlSurfaceId) -> u32 {
    h.client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id()
}

fn fill_icon_pixels(size: u32, bgra: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((size as usize) * (size as usize) * 4);
    for _ in 0..(size as usize) * (size as usize) {
        out.extend_from_slice(&bgra);
    }
    out
}

fn pixel_at(pixels: &[u8], size: u32, x: u32, y: u32) -> [u8; 4] {
    let offset = ((y as usize) * (size as usize) + (x as usize)) * 4;
    pixels[offset..offset + 4].try_into().unwrap()
}

fn expected_badged_icon(icon: &ToplevelIcon, color: Rgba8) -> ToplevelIcon {
    let mut out = ToplevelIcon {
        name: None,
        buffers: icon.buffers.clone(),
    };
    for buf in &mut out.buffers {
        composite_icon_badge(&mut buf.data, buf.size, buf.format, color);
    }
    out
}

fn make_sample_buffer_icon() -> ToplevelIcon {
    ToplevelIcon {
        name: Some("org.example.app".to_string()),
        buffers: vec![
            ToplevelIconBuffer {
                size: 32,
                scale: 1,
                format: BufferFormat::Argb8888,
                data: fill_icon_pixels(32, [0x10, 0x20, 0x30, 0xc0]),
            },
            ToplevelIconBuffer {
                size: 64,
                scale: 2,
                format: BufferFormat::Xrgb8888,
                data: fill_icon_pixels(64, [0x40, 0x50, 0x60, 0xff]),
            },
        ],
    }
}

fn make_toplevel_icon_state(
    client_id: ClientId,
    sid: WlSurfaceId,
    icon: ToplevelIconUpdate,
) -> SurfaceState {
    make_client_surface_state(
        client_id,
        sid,
        Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
            icon,
            ..Default::default()
        })),
    )
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_icon_badge_disabled_by_default_forwards_verbatim() {
    let (mut h, sizes) = ClientDndHarness::new_with_toplevel_icon_and_options(
        Some(vec![32, 64]),
        false,
        ClientOptions::default(),
    );
    assert_eq!(sizes, Some(vec![32, 64]));

    let client_id = ClientId(1);
    let sid = WlSurfaceId(800);
    let icon = make_sample_buffer_icon();
    commit_and_sync(
        &mut h,
        make_toplevel_icon_state(client_id, sid, ToplevelIconUpdate::Set(icon.clone())),
    );

    let proto_id = proto_id_of(&mut h, client_id, sid);
    assert_eq!(h.host.toplevel_icon_created, 1);
    assert_eq!(h.host.toplevel_icon_sets, vec![(proto_id, Some(icon))]);
    assert_eq!(h.host.toplevel_icon_buffer_destroyed_before_icon, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_icon_badge_fixed_buffers_name_only_no_icon_diff_skip_and_teardown() {
    let badge_color = Rgba8::rgb(0xe5, 0x39, 0x35);
    let (mut h, _) = ClientDndHarness::new_with_toplevel_icon_and_options(
        Some(vec![32, 64]),
        false,
        ClientOptions {
            icon_badge_color: HostColor::Fixed(badge_color),
            ..ClientOptions::default()
        },
    );

    let client_id = ClientId(1);
    let sid_no_icon = WlSurfaceId(810);
    let sid_badged = WlSurfaceId(811);
    let sid_name_only = WlSurfaceId(812);

    // 1. Toplevel with no icon must NOT synthesize a fake icon.
    commit_and_sync(
        &mut h,
        make_toplevel_icon_state(client_id, sid_no_icon, ToplevelIconUpdate::Unchanged),
    );
    assert_eq!(h.host.toplevel_icon_created, 0);
    assert!(h.host.toplevel_icon_sets.is_empty());

    // 2. Buffer-bearing icon (ARGB8888 + XRGB8888, multiple sizes/scales) gets
    //    badged pixels in bottom-right corner and omits `set_name`.
    let raw_icon = make_sample_buffer_icon();
    let expected = expected_badged_icon(&raw_icon, badge_color);
    commit_and_sync(
        &mut h,
        make_toplevel_icon_state(
            client_id,
            sid_badged,
            ToplevelIconUpdate::Set(raw_icon.clone()),
        ),
    );
    let badged_proto = proto_id_of(&mut h, client_id, sid_badged);
    assert_eq!(h.host.toplevel_icon_created, 1);
    assert_eq!(h.host.toplevel_icon_sets.len(), 1);
    let (set_proto, set_icon) = &h.host.toplevel_icon_sets[0];
    assert_eq!(*set_proto, badged_proto);
    let set_icon = set_icon.as_ref().expect("badged icon must be present");
    assert_eq!(set_icon.name, None, "badging must omit set_name");
    assert_eq!(*set_icon, expected);
    // Spot-check top-left untouched and bottom-right center badged on both scales.
    assert_eq!(
        pixel_at(&set_icon.buffers[0].data, 32, 0, 0),
        [0x10, 0x20, 0x30, 0xc0]
    );
    assert_eq!(
        pixel_at(&set_icon.buffers[0].data, 32, 24, 24),
        badge_color.to_premultiplied_bgra8()
    );
    assert_eq!(
        pixel_at(&set_icon.buffers[1].data, 64, 0, 0),
        [0x40, 0x50, 0x60, 0xff]
    );
    assert_eq!(
        pixel_at(&set_icon.buffers[1].data, 64, 48, 48),
        badge_color.to_premultiplied_bgra8()
    );

    // 3. Steady-state unchanged commits (both `Unchanged` and re-sent identical
    //    `Set`) must NOT recreate `xdg_toplevel_icon_v1`.
    commit_and_sync(
        &mut h,
        make_toplevel_icon_state(client_id, sid_badged, ToplevelIconUpdate::Unchanged),
    );
    commit_and_sync(
        &mut h,
        make_toplevel_icon_state(client_id, sid_badged, ToplevelIconUpdate::Set(raw_icon)),
    );
    assert_eq!(h.host.toplevel_icon_created, 1);
    assert_eq!(h.host.toplevel_icon_sets.len(), 1);

    // 4. Name-only icon keeps `set_name` untouched with zero buffers.
    let name_only = ToplevelIcon {
        name: Some("org.example.theme-only".to_string()),
        buffers: Vec::new(),
    };
    commit_and_sync(
        &mut h,
        make_toplevel_icon_state(
            client_id,
            sid_name_only,
            ToplevelIconUpdate::Set(name_only.clone()),
        ),
    );
    let name_only_proto = proto_id_of(&mut h, client_id, sid_name_only);
    assert_eq!(h.host.toplevel_icon_created, 2);
    assert_eq!(
        h.host.toplevel_icon_sets.last(),
        Some(&(name_only_proto, Some(name_only)))
    );

    // 5. Clearing destroys host icon strictly before its `wl_buffer`s.
    commit_and_sync(
        &mut h,
        make_toplevel_icon_state(client_id, sid_badged, ToplevelIconUpdate::Clear),
    );
    assert_eq!(h.host.toplevel_icon_destroyed, 1);
    assert_eq!(h.host.toplevel_icon_buffer_destroyed_before_icon, 0);
    assert_eq!(
        h.host.toplevel_icon_sets.last(),
        Some(&(badged_proto, None))
    );

    // 6. Full client drop maintains strict teardown order.
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(host.toplevel_icon_manager_destroyed, 1);
    assert_eq!(host.toplevel_icon_buffer_destroyed_before_icon, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_icon_badge_zero_alpha_fixed_is_noop_keeping_name_and_pixels() {
    let transparent = Rgba8::new(0x1e, 0x88, 0xe5, 0x00);
    let (mut h, _) = ClientDndHarness::new_with_toplevel_icon_and_options(
        Some(vec![32]),
        false,
        ClientOptions {
            icon_badge_color: HostColor::Fixed(transparent),
            ..ClientOptions::default()
        },
    );
    let client_id = ClientId(1);
    let sid = WlSurfaceId(820);
    let icon = make_sample_buffer_icon();
    commit_and_sync(
        &mut h,
        make_toplevel_icon_state(client_id, sid, ToplevelIconUpdate::Set(icon.clone())),
    );
    let proto_id = proto_id_of(&mut h, client_id, sid);
    assert_eq!(h.host.toplevel_icon_sets, vec![(proto_id, Some(icon))]);
    assert_eq!(h.host.toplevel_icon_buffer_destroyed_before_icon, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_icon_badge_auto_capabilities_refresh_matches_border_no_double_badge_and_reconnect() {
    let prefix = "[host-icon-test] ";
    let initial_color = derive_host_color([0u8; 16], [0u8; 16], prefix);
    let mut remote_host_id = [0x10u8; 16];
    let mut updated_color = initial_color;
    for byte in 1u8..=255 {
        remote_host_id[0] = byte;
        let candidate = derive_host_color(remote_host_id, [0u8; 16], prefix);
        if candidate != initial_color {
            updated_color = candidate;
            break;
        }
    }
    assert_ne!(updated_color, initial_color);

    let (mut h, _) = ClientDndHarness::new_with_toplevel_icon_and_options(
        Some(vec![32, 64]),
        true,
        ClientOptions {
            title_prefix: prefix.to_owned(),
            border_color: HostColor::Auto,
            border_width: BorderWidth::new(2).unwrap(),
            icon_badge_color: HostColor::Auto,
            ..ClientOptions::default()
        },
    );

    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(830);
    let name_only_id = WlSurfaceId(831);
    let raw_icon = make_sample_buffer_icon();
    let name_only_icon = ToplevelIcon {
        name: Some("org.example.theme".to_string()),
        buffers: Vec::new(),
    };

    // 1. Set icons and map before `Capabilities` arrives -> uses fallback color
    //    derived from `title_prefix`.
    commit_and_sync(
        &mut h,
        make_toplevel_icon_state(client_id, tl_id, ToplevelIconUpdate::Set(raw_icon.clone())),
    );
    let tl_proto = proto_id_of(&mut h, client_id, tl_id);
    h.host.xdg_toplevels[&tl_proto].configure(240, 160, Vec::new());
    h.host.xdg_surfaces[&tl_proto].configure(1);
    h.sync();

    let mut mapped_state =
        make_toplevel_icon_state(client_id, tl_id, ToplevelIconUpdate::Unchanged);
    mapped_state.buffer = Some(BufferAssignment::SinglePixel(SinglePixelBuffer {
        r: 0,
        g: 0,
        b: 0,
        a: u32::MAX,
    }));
    mapped_state.viewport_state = Some(ViewportState {
        src: None,
        dst: Some(Size::from((240, 160))),
    });
    mapped_state.xdg_surface_state = Some(xdg_shell::XdgSurfaceState {
        window_geometry: Some(Rectangle::new(0, 0, 240, 160)),
        min_size: (0, 0).into(),
        max_size: (0, 0).into(),
    });
    commit_and_sync(&mut h, mapped_state.clone());
    h.fire_frame_callbacks();

    commit_and_sync(
        &mut h,
        make_toplevel_icon_state(
            client_id,
            name_only_id,
            ToplevelIconUpdate::Set(name_only_icon.clone()),
        ),
    );
    let name_only_proto = proto_id_of(&mut h, client_id, name_only_id);

    assert_eq!(h.host.toplevel_icon_created, 2);
    assert_eq!(
        h.host.toplevel_icon_sets[0],
        (
            tl_proto,
            Some(expected_badged_icon(&raw_icon, initial_color))
        )
    );
    assert_eq!(
        h.host.toplevel_icon_sets[1],
        (name_only_proto, Some(name_only_icon))
    );

    let border_strips: Vec<u32> = h
        .host
        .border_lifecycle
        .iter()
        .filter_map(|ev| match *ev {
            HostBorderLifecycleEvent::SubsurfaceCreate {
                surface_id,
                parent_id,
            } if parent_id == tl_proto => Some(surface_id),
            _ => None,
        })
        .collect();
    assert_eq!(border_strips.len(), 4);

    // 2. `Capabilities` arrives with `remote_host_id` -> refreshes buffer-bearing
    //    icon cleanly from ORIGINAL unbadged pixels (no double-badging!), leaves
    //    name-only icon untouched, commits parent surface, and matches the exact
    //    updated border color.
    h.host.committed_buffers.clear();
    h.host.xdg_reqs.clear();
    let server_instance_id = [0x77u8; 16];
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            server_instance_id,
            remote_host_id,
            ..Capabilities::default()
        })));
    h.sync();

    assert_eq!(
        h.host.toplevel_icon_created, 3,
        "only the buffer-bearing icon should be rebuilt on Capabilities color update"
    );
    assert_eq!(h.host.toplevel_icon_destroyed, 1);
    assert_eq!(h.host.toplevel_icon_buffer_destroyed_before_icon, 0);
    let expected_updated_icon = expected_badged_icon(&raw_icon, updated_color);
    assert_eq!(
        h.host.toplevel_icon_sets.last(),
        Some(&(tl_proto, Some(expected_updated_icon))),
        "Capabilities refresh must re-composite from original unbadged pixels without double-badging"
    );
    assert!(
        h.host.xdg_reqs.contains(&HostXdgReq::SurfaceCommit {
            surface_id: tl_proto
        }),
        "Capabilities refresh must commit parent surface"
    );

    let [ur, ug, ub, ua] = updated_color.to_single_pixel_rgba32();
    let updated_spb = SinglePixelBuffer {
        r: ur,
        g: ug,
        b: ub,
        a: ua,
    };
    for &strip_id in &border_strips {
        assert!(
            h.host
                .committed_buffers
                .contains(&(strip_id, Some(updated_spb))),
            "border strip {strip_id} must share the exact same host color as the icon badge"
        );
    }

    // 3. In-place reconnect preservation keeps `applied_icon` and diff-skips
    //    recreating the icon when the server replays the same original icon.
    let _ = h
        .client
        .reset_for_disconnect_with_auto_reconnect(DisconnectReason::PeerClosed, true);
    h.sync();
    assert_eq!(h.client.preserved_surface_count(), 1);

    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            server_instance_id,
            remote_host_id,
            ..Capabilities::default()
        })));
    let mut rebind_state = mapped_state;
    rebind_state.role = Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
        icon: ToplevelIconUpdate::Set(raw_icon),
        ..Default::default()
    }));
    commit_and_sync(&mut h, rebind_state);
    h.client
        .handle_request(RecvType::Object(Request::InitialSyncComplete));
    h.sync();

    assert_eq!(
        h.host.toplevel_icon_created, 3,
        "replaying the same original icon on reconnect must diff-skip without re-badging"
    );
    assert_eq!(h.host.toplevel_icon_buffer_destroyed_before_icon, 0);
}
