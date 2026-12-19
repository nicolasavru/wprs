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

use speshka::format::BufferFormat;
use speshka::format::BufferMetadata;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::RectangleKind;
use wprs_protocol::serialization::wayland::Region;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::SinglePixelBuffer;
use wprs_protocol::serialization::wayland::SubSurfaceState;
use wprs_protocol::serialization::wayland::SubsurfacePosition;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::ViewportState;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::XdgPopupState;
use wprs_protocol::serialization::xdg_shell::XdgPositioner;
use wprs_protocol::serialization::xdg_shell::XdgSurfaceState;
use wprs_protocol::serialization::xdg_shell::XdgToplevelState;

use crate::surface::MAX_SURFACES;
use crate::surface::SurfaceKey;
use crate::surface::SurfaceStore;

#[test]
fn toplevel_subsurface_z_order_popup_composite_and_hit_test() {
    let mut store = SurfaceStore::new();
    let client = ClientId(1);
    let root_id = WlSurfaceId(10);
    let under_id = WlSurfaceId(11);
    let over_id = WlSurfaceId(12);
    let popup_id = WlSurfaceId(13);

    // Underlay subsurface.
    let mut under_state = SurfaceState::new(client, under_id, None);
    under_state.role = Some(Role::SubSurface(SubSurfaceState {
        parent: root_id,
        location: Point { x: 5, y: 10 },
        sync: true,
    }));
    store
        .apply_commit(
            ClientSurface {
                client,
                surface: under_id,
            },
            under_state,
            800,
            600,
            false,
        )
        .unwrap();
    store
        .ensure_pixel_buffer(
            SurfaceKey::new(client, under_id),
            BufferMetadata {
                width: 10,
                height: 8,
                stride: 40,
                format: BufferFormat::Argb8888,
            },
        )
        .unwrap();

    // Overlay subsurface using SinglePixelBuffer.
    let mut over_state = SurfaceState::new(
        client,
        over_id,
        Some(BufferAssignment::SinglePixel(SinglePixelBuffer {
            r: u32::MAX,
            g: 0,
            b: 0,
            a: u32::MAX / 2,
        })),
    );
    over_state.role = Some(Role::SubSurface(SubSurfaceState {
        parent: root_id,
        location: Point { x: 20, y: 30 },
        sync: false,
    }));
    let over_out = store
        .apply_commit(
            ClientSurface {
                client,
                surface: over_id,
            },
            over_state,
            800,
            600,
            false,
        )
        .unwrap();
    assert!(over_out.single_pixel_updated);

    // Toplevel with explicit z_ordered_children: [under, self, over].
    let mut root_state = SurfaceState::new(client, root_id, None);
    root_state.role = Some(Role::XdgToplevel(XdgToplevelState {
        title: Some("Terminal".to_string()),
        app_id: Some("foot".to_string()),
        ..Default::default()
    }));
    root_state.z_ordered_children = vec![
        SubsurfacePosition {
            id: under_id,
            position: Point { x: 5, y: 10 },
        },
        SubsurfacePosition {
            id: root_id,
            position: Point { x: 0, y: 0 },
        },
        SubsurfacePosition {
            id: over_id,
            position: Point { x: 20, y: 30 },
        },
    ];
    let root_out = store
        .apply_commit(
            ClientSurface {
                client,
                surface: root_id,
            },
            root_state,
            800,
            600,
            false,
        )
        .unwrap();
    assert!(root_out.needs_initial_toplevel_configure);
    store
        .ensure_pixel_buffer(
            SurfaceKey::new(client, root_id),
            BufferMetadata {
                width: 40,
                height: 30,
                stride: 160,
                format: BufferFormat::Xrgb8888,
            },
        )
        .unwrap();

    // Popup anchored at (10, 10) with bottom-right gravity.
    let mut popup_state = SurfaceState::new(client, popup_id, None);
    popup_state.role = Some(Role::XdgPopup(XdgPopupState {
        parent_surface_id: root_id,
        positioner: XdgPositioner {
            width: 12,
            height: 8,
            anchor_rect: Rectangle::new(10, 10, 1, 1),
            anchor_edges: 8,
            gravity: 8,
            constraint_adjustment: 0,
            offset: Point { x: 2, y: 3 },
            reactive: false,
            parent_size: None,
            parent_configure: None,
        },
        grab_serial: None,
        reposition_token: None,
    }));
    let popup_out = store
        .apply_commit(
            ClientSurface {
                client,
                surface: popup_id,
            },
            popup_state,
            800,
            600,
            false,
        )
        .unwrap();
    let popup_cfg = popup_out.popup_configure.expect("initial popup configure");
    assert_eq!(popup_cfg.position, Point { x: 13, y: 14 });
    assert_eq!((popup_cfg.width, popup_cfg.height), (12, 8));
    store
        .ensure_pixel_buffer(
            SurfaceKey::new(client, popup_id),
            BufferMetadata {
                width: 12,
                height: 8,
                stride: 48,
                format: BufferFormat::Argb8888,
            },
        )
        .unwrap();

    let layers = store.composite_layers();
    let ids: Vec<&str> = layers.iter().map(|l| l.surface_id.as_str()).collect();
    assert_eq!(ids, vec!["11", "10", "12", "13"]);
    assert!(!layers[0].is_popup);
    assert!(layers[3].is_popup);
    assert_eq!((layers[3].x, layers[3].y), (13, 14));

    let (hit_id, lx, ly, is_popup) = store.hit_test(16.5, 18.25).unwrap();
    assert_eq!(hit_id, popup_id);
    assert!((lx - 3.5).abs() < 1e-9);
    assert!((ly - 4.25).abs() < 1e-9);
    assert!(is_popup);

    let (hit_id, lx, ly, is_popup) = store.hit_test(30.0, 20.0).unwrap();
    assert_eq!(hit_id, root_id);
    assert_eq!((lx, ly), (30.0, 20.0));
    assert!(!is_popup);
}

#[test]
fn opaque_region_covers_argb_surface_and_rejects_partial_or_subtracted() {
    let mut store = SurfaceStore::new();
    let client = ClientId(1);
    let sid = WlSurfaceId(20);
    let key = SurfaceKey::new(client, sid);

    let mut state = SurfaceState::new(client, sid, None);
    state.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    state.opaque_region = Some(Region::from_rects([(
        RectangleKind::Add,
        Rectangle::new(0, 0, 20, 10),
    )]));
    store
        .apply_commit(
            ClientSurface {
                client,
                surface: sid,
            },
            state,
            800,
            600,
            false,
        )
        .unwrap();
    store
        .ensure_pixel_buffer(
            key,
            BufferMetadata {
                width: 20,
                height: 10,
                stride: 80,
                format: BufferFormat::Argb8888,
            },
        )
        .unwrap();

    // Full opaque_region overrides Argb8888 format to opaque=true (`32.2.A`).
    let layers = store.composite_layers();
    assert_eq!(layers.len(), 1);
    assert!(layers[0].opaque);

    // Subtracting a corner makes it non-opaque again.
    let mut state2 = SurfaceState::new(client, sid, None);
    state2.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    state2.opaque_region = Some(Region::from_rects([
        (RectangleKind::Add, Rectangle::new(0, 0, 20, 10)),
        (RectangleKind::Subtract, Rectangle::new(0, 0, 4, 4)),
    ]));
    store
        .apply_commit(
            ClientSurface {
                client,
                surface: sid,
            },
            state2,
            800,
            600,
            false,
        )
        .unwrap();
    assert!(!store.composite_layers()[0].opaque);
}

#[test]
fn window_geometry_offsets_toplevel_and_anchors_popup_and_viewport_uv() {
    let mut store = SurfaceStore::new();
    let client = ClientId(1);
    let root_id = WlSurfaceId(30);
    let popup_id = WlSurfaceId(31);

    // CSD toplevel with 24px shadow margin (`window_geometry.loc = (24, 24)`)
    // and viewport source crop covering the right half.
    let mut root_state = SurfaceState::new(client, root_id, None);
    root_state.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    root_state.xdg_surface_state = Some(XdgSurfaceState {
        window_geometry: Some(Rectangle::new(24, 24, 300, 200)),
        max_size: Size { w: 0, h: 0 },
        min_size: Size { w: 0, h: 0 },
    });
    root_state.viewport_state = Some(ViewportState {
        src: Some(Rectangle {
            loc: Point { x: 10.0, y: 5.0 },
            size: Size { w: 20.0, h: 10.0 },
        }),
        dst: Some(Size { w: 300, h: 200 }),
    });
    store
        .apply_commit(
            ClientSurface {
                client,
                surface: root_id,
            },
            root_state,
            800,
            600,
            false,
        )
        .unwrap();
    store
        .ensure_pixel_buffer(
            SurfaceKey::new(client, root_id),
            BufferMetadata {
                width: 40,
                height: 20,
                stride: 160,
                format: BufferFormat::Xrgb8888,
            },
        )
        .unwrap();

    // Popup at window-geometry (50, 60) should land at stage (50, 60) even
    // though root buffer is offset to (-24, -24).
    let mut popup_state = SurfaceState::new(client, popup_id, None);
    popup_state.role = Some(Role::XdgPopup(XdgPopupState {
        parent_surface_id: root_id,
        positioner: XdgPositioner {
            width: 8,
            height: 4,
            anchor_rect: Rectangle::new(50, 60, 0, 0),
            anchor_edges: 5,
            gravity: 8,
            constraint_adjustment: 0,
            offset: Point { x: 0, y: 0 },
            reactive: false,
            parent_size: None,
            parent_configure: None,
        },
        grab_serial: None,
        reposition_token: None,
    }));
    store
        .apply_commit(
            ClientSurface {
                client,
                surface: popup_id,
            },
            popup_state,
            800,
            600,
            false,
        )
        .unwrap();
    store
        .ensure_pixel_buffer(
            SurfaceKey::new(client, popup_id),
            BufferMetadata {
                width: 8,
                height: 4,
                stride: 32,
                format: BufferFormat::Argb8888,
            },
        )
        .unwrap();

    let layers = store.composite_layers();
    assert_eq!(layers.len(), 2);
    assert_eq!((layers[0].x, layers[0].y), (-24, -24));
    assert!((layers[0].u0 - 0.25).abs() < 1e-6);
    assert!((layers[0].v0 - 0.25).abs() < 1e-6);
    assert!((layers[0].u1 - 0.75).abs() < 1e-6);
    assert!((layers[0].v1 - 0.75).abs() < 1e-6);
    assert_eq!((layers[1].x, layers[1].y), (50, 60));
}

#[test]
fn modal_child_toplevel_and_post_sync_toplevel_auto_activate() {
    let mut store = SurfaceStore::new();
    let client = ClientId(1);
    let root_id = WlSurfaceId(1);
    let dialog_id = WlSurfaceId(2);
    let new_app_id = WlSurfaceId(3);

    let mut root = SurfaceState::new(client, root_id, None);
    root.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    store
        .apply_commit(
            ClientSurface {
                client,
                surface: root_id,
            },
            root,
            800,
            600,
            false,
        )
        .unwrap();
    assert_eq!(
        store.active_toplevel(),
        Some(SurfaceKey::new(client, root_id))
    );

    // Modal child of active toplevel auto-activates even during initial sync.
    let mut dialog = SurfaceState::new(client, dialog_id, None);
    dialog.role = Some(Role::XdgToplevel(XdgToplevelState {
        parent: Some(ClientSurface {
            client,
            surface: root_id,
        }),
        title: Some("Save As".to_string()),
        ..Default::default()
    }));
    let out = store
        .apply_commit(
            ClientSurface {
                client,
                surface: dialog_id,
            },
            dialog,
            800,
            600,
            false,
        )
        .unwrap();
    assert_eq!(
        out.auto_activated_toplevel,
        Some(SurfaceKey::new(client, dialog_id))
    );
    assert_eq!(
        store.active_toplevel(),
        Some(SurfaceKey::new(client, dialog_id))
    );

    // Independent toplevel mapped AFTER initial sync auto-activates.
    let mut new_app = SurfaceState::new(client, new_app_id, None);
    new_app.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    let out2 = store
        .apply_commit(
            ClientSurface {
                client,
                surface: new_app_id,
            },
            new_app,
            800,
            600,
            true,
        )
        .unwrap();
    assert_eq!(
        out2.auto_activated_toplevel,
        Some(SurfaceKey::new(client, new_app_id))
    );
    assert_eq!(
        store.active_toplevel(),
        Some(SurfaceKey::new(client, new_app_id))
    );
}

#[test]
fn surface_store_enforces_surface_count_and_pixel_memory_caps() {
    let mut store = SurfaceStore::new();
    for i in 0..MAX_SURFACES {
        store
            .ensure_surface(SurfaceKey::new(ClientId(1), WlSurfaceId(i as u64 + 1)))
            .unwrap();
    }
    let overflow = store.ensure_surface(SurfaceKey::new(ClientId(1), WlSurfaceId(9999)));
    assert!(overflow.is_err());

    // Clear and verify pixel buffer accounting reclaims memory on clear/remove.
    store.clear();
    let key = SurfaceKey::new(ClientId(1), WlSurfaceId(1));
    store
        .ensure_pixel_buffer(
            key,
            BufferMetadata {
                width: 16,
                height: 16,
                stride: 64,
                format: BufferFormat::Xrgb8888,
            },
        )
        .unwrap();
    assert_eq!(store.total_pixel_bytes(), 16 * 16 * 4);
    store.clear_surface_pixels(key);
    assert_eq!(store.total_pixel_bytes(), 0);
}
