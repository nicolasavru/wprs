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
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::geometry::Point;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland::BufferAssignment;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::Role;
use wprs_proto::serialization::wayland::SinglePixelBuffer;
use wprs_proto::serialization::wayland::SubSurfaceState;
use wprs_proto::serialization::wayland::SubsurfacePosition;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::xdg_shell::XdgPopupState;
use wprs_proto::serialization::xdg_shell::XdgPositioner;
use wprs_proto::serialization::xdg_shell::XdgToplevelState;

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
    store.apply_commit(
        ClientSurface {
            client,
            surface: under_id,
        },
        under_state,
        800,
        600,
    );
    store
        .ensure_surface(SurfaceKey::new(client, under_id))
        .ensure_pixel_buffer(BufferMetadata {
            width: 50,
            height: 40,
            stride: 200,
            format: BufferFormat::Argb8888,
        })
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
    let over_out = store.apply_commit(
        ClientSurface {
            client,
            surface: over_id,
        },
        over_state,
        800,
        600,
    );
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
    let root_out = store.apply_commit(
        ClientSurface {
            client,
            surface: root_id,
        },
        root_state,
        800,
        600,
    );
    assert!(root_out.needs_initial_toplevel_configure);
    store
        .ensure_surface(SurfaceKey::new(client, root_id))
        .ensure_pixel_buffer(BufferMetadata {
            width: 400,
            height: 300,
            stride: 1600,
            format: BufferFormat::Xrgb8888,
        })
        .unwrap();

    // Popup anchored at (100, 100) with bottom-right gravity.
    let mut popup_state = SurfaceState::new(client, popup_id, None);
    popup_state.role = Some(Role::XdgPopup(XdgPopupState {
        parent_surface_id: root_id,
        positioner: XdgPositioner {
            width: 120,
            height: 80,
            anchor_rect: Rectangle::new(100, 100, 10, 10),
            anchor_edges: 8, // BottomRight
            gravity: 8,      // BottomRight
            constraint_adjustment: 0,
            offset: Point { x: 2, y: 3 },
            reactive: false,
            parent_size: None,
            parent_configure: None,
        },
        grab_serial: None,
        reposition_token: None,
    }));
    let popup_out = store.apply_commit(
        ClientSurface {
            client,
            surface: popup_id,
        },
        popup_state,
        800,
        600,
    );
    let popup_cfg = popup_out.popup_configure.expect("initial popup configure");
    assert_eq!(popup_cfg.position, Point { x: 112, y: 113 });
    assert_eq!((popup_cfg.width, popup_cfg.height), (120, 80));
    store
        .ensure_surface(SurfaceKey::new(client, popup_id))
        .ensure_pixel_buffer(BufferMetadata {
            width: 120,
            height: 80,
            stride: 480,
            format: BufferFormat::Argb8888,
        })
        .unwrap();

    let layers = store.composite_layers();
    let ids: Vec<&str> = layers.iter().map(|l| l.surface_id.as_str()).collect();
    assert_eq!(ids, vec!["11", "10", "12", "13"]);
    assert!(!layers[0].is_popup);
    assert!(layers[3].is_popup);
    assert_eq!((layers[3].x, layers[3].y), (112, 113));

    // Hit-test inside popup returns popup-local coords.
    let (hit_id, lx, ly, is_popup) = store.hit_test(120.5, 130.25).unwrap();
    assert_eq!(hit_id, popup_id);
    assert!((lx - 8.5).abs() < 1e-9);
    assert!((ly - 17.25).abs() < 1e-9);
    assert!(is_popup);

    // Hit-test on root outside popup/overlay returns root.
    let (hit_id, lx, ly, is_popup) = store.hit_test(300.0, 200.0).unwrap();
    assert_eq!(hit_id, root_id);
    assert_eq!((lx, ly), (300.0, 200.0));
    assert!(!is_popup);
}
