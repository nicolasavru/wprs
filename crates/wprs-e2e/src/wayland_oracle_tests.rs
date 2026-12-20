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

use wayland_client::protocol::wl_subcompositor;
use wayland_client::protocol::wl_subsurface;
use wayland_client::protocol::wl_surface;
use wayland_protocols::wp::color_management::v1::client::wp_color_management_surface_v1;
use wayland_protocols::wp::color_management::v1::client::wp_color_manager_v1;
use wayland_protocols::wp::color_representation::v1::client::wp_color_representation_manager_v1;
use wayland_protocols::wp::color_representation::v1::client::wp_color_representation_surface_v1;
use wayland_protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_manager_v1;
use wayland_protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1;
use wayland_protocols::wp::viewporter::client::wp_viewport;
use wayland_protocols::wp::viewporter::client::wp_viewporter;
use wayland_protocols::xdg::shell::client::xdg_popup;
use wayland_protocols::xdg::shell::client::xdg_surface;
use wayland_protocols::xdg::shell::client::xdg_toplevel;
use wayland_protocols::xdg::shell::client::xdg_wm_base;
use wprsc::xdg_session_protocol::client::xdg_session_manager_v1;
use wprsc::xdg_session_protocol::client::xdg_session_v1;

use super::BufferKind;
use super::BufferSpec;
use super::PositionerSpec;
use super::SeatDevice;
use super::SessionInvariantError;
use super::SyncobjPoint;
use super::ViewportSourceFixed;
use super::WaylandHostError;
use super::WaylandHostOracle;

fn valid_positioner() -> PositionerSpec {
    PositionerSpec {
        width: 100,
        height: 50,
        anchor_w: 10,
        anchor_h: 10,
    }
}

#[test]
fn test_wl_surface_and_subsurface_named_errors() {
    let mut o = WaylandHostOracle::new();
    o.create_surface(1);
    o.create_surface(2);
    o.create_surface(3);

    assert_eq!(
        o.set_buffer_scale(1, 0),
        Err(WaylandHostError::WlSurface(wl_surface::Error::InvalidScale)),
    );
    assert_eq!(
        o.set_buffer_transform(1, 8),
        Err(WaylandHostError::WlSurface(
            wl_surface::Error::InvalidTransform
        )),
    );
    assert_eq!(
        o.attach(
            1,
            Some(BufferSpec {
                width: 10,
                height: 10
            }),
            1,
            0,
            true
        ),
        Err(WaylandHostError::WlSurface(
            wl_surface::Error::InvalidOffset
        )),
    );

    // Non-multiple of buffer_scale triggers wl_surface::Error::InvalidSize.
    o.set_buffer_scale(1, 2).unwrap();
    o.attach(
        1,
        Some(BufferSpec {
            width: 11,
            height: 10,
        }),
        0,
        0,
        true,
    )
    .unwrap();
    assert_eq!(
        o.commit(1),
        Err(WaylandHostError::WlSurface(wl_surface::Error::InvalidSize)),
    );

    // Subsurface self-parent, cycle, bad parent, bad sibling, and defunct role.
    assert_eq!(
        o.get_subsurface(2, 99),
        Err(WaylandHostError::WlSubcompositor(
            wl_subcompositor::Error::BadParent
        )),
    );
    assert_eq!(
        o.get_subsurface(2, 2),
        Err(WaylandHostError::WlSubcompositor(
            wl_subcompositor::Error::BadSurface
        )),
    );
    o.get_subsurface(2, 1).unwrap();
    assert_eq!(
        o.get_subsurface(1, 2),
        Err(WaylandHostError::WlSubcompositor(
            wl_subcompositor::Error::BadSurface
        )),
    );
    assert_eq!(
        o.place_subsurface(2, 3),
        Err(WaylandHostError::WlSubsurface(
            wl_subsurface::Error::BadSurface
        )),
    );
    assert_eq!(
        o.destroy_surface(2),
        Err(WaylandHostError::WlSurface(
            wl_surface::Error::DefunctRoleObject
        )),
    );
    o.destroy_subsurface(2).unwrap();
    o.destroy_surface(2).unwrap();
}

#[test]
fn test_xdg_wm_base_surface_toplevel_and_popup_named_errors() {
    let mut o = WaylandHostOracle::new();
    o.create_surface(1);
    o.create_surface(2);
    o.create_surface(3);
    o.create_surface(4);

    // NotConstructed & AlreadyConstructed.
    o.get_xdg_surface(1).unwrap();
    assert_eq!(
        o.ack_configure(1, 1),
        Err(WaylandHostError::XdgSurface(
            xdg_surface::Error::NotConstructed
        )),
    );
    assert_eq!(
        o.set_window_geometry(1, 0, 0, 100, 100),
        Err(WaylandHostError::XdgSurface(
            xdg_surface::Error::NotConstructed
        )),
    );
    o.get_toplevel(1).unwrap();
    assert_eq!(
        o.get_toplevel(1),
        Err(WaylandHostError::XdgSurface(
            xdg_surface::Error::AlreadyConstructed
        )),
    );
    assert_eq!(
        o.get_xdg_surface(1),
        Err(WaylandHostError::XdgWmBase(xdg_wm_base::Error::Role)),
    );
    assert_eq!(
        o.destroy_xdg_wm_base(),
        Err(WaylandHostError::XdgWmBase(
            xdg_wm_base::Error::DefunctSurfaces
        )),
    );

    // UnconfiguredBuffer, InvalidSerial, InvalidSize, and WindowGeometryWhileUnmapped.
    o.attach(
        1,
        Some(BufferSpec {
            width: 100,
            height: 100,
        }),
        0,
        0,
        true,
    )
    .unwrap();
    assert_eq!(
        o.commit(1),
        Err(WaylandHostError::XdgSurface(
            xdg_surface::Error::UnconfiguredBuffer
        )),
    );
    o.send_xdg_configure(1, 42);
    assert_eq!(o.pending_configure_count(1), 1);
    assert_eq!(
        o.ack_configure(1, 99),
        Err(WaylandHostError::XdgSurface(
            xdg_surface::Error::InvalidSerial
        )),
    );
    o.ack_configure(1, 42).unwrap();
    assert_eq!(o.pending_configure_count(1), 0);
    assert_eq!(
        o.set_window_geometry(1, 0, 0, 0, 100),
        Err(WaylandHostError::XdgSurface(
            xdg_surface::Error::InvalidSize
        )),
    );
    // Unmap then attempt set_window_geometry while unmapped.
    o.attach(1, None, 0, 0, true).unwrap();
    o.commit(1).unwrap();
    assert_eq!(
        o.set_window_geometry(1, 0, 0, 100, 100),
        Err(WaylandHostError::SessionInvariant(
            SessionInvariantError::WindowGeometryWhileUnmapped { surface: 1 }
        )),
    );
    // Map cleanly.
    o.send_xdg_configure(1, 43);
    o.ack_configure(1, 43).unwrap();
    o.attach(
        1,
        Some(BufferSpec {
            width: 100,
            height: 100,
        }),
        0,
        0,
        true,
    )
    .unwrap();
    o.set_window_geometry(1, 0, 0, 100, 100).unwrap();
    o.commit(1).unwrap();

    // Toplevel errors: InvalidResizeEdge, InvalidParent, InvalidSize, InvalidSurfaceState.
    assert_eq!(
        o.toplevel_resize(99),
        Err(WaylandHostError::XdgToplevel(
            xdg_toplevel::Error::InvalidResizeEdge
        )),
    );
    assert_eq!(
        o.set_toplevel_parent(1, Some(1)),
        Err(WaylandHostError::XdgToplevel(
            xdg_toplevel::Error::InvalidParent
        )),
    );
    assert_eq!(
        o.set_toplevel_min_max_size(1, (-1, 0), (0, 0)),
        Err(WaylandHostError::XdgToplevel(
            xdg_toplevel::Error::InvalidSize
        )),
    );
    o.set_toplevel_min_max_size(1, (200, 100), (100, 100))
        .unwrap();
    assert_eq!(
        o.commit(1),
        Err(WaylandHostError::XdgWmBase(
            xdg_wm_base::Error::InvalidSurfaceState
        )),
    );
    o.set_toplevel_min_max_size(1, (0, 0), (0, 0)).unwrap();

    // Popup errors: InvalidPositioner, InvalidPopupParent, InvalidGrab, NotTheTopmostPopup, DefunctRoleObject.
    o.get_xdg_surface(2).unwrap();
    assert_eq!(
        o.get_popup(
            2,
            1,
            PositionerSpec {
                width: 0,
                height: 50,
                anchor_w: 10,
                anchor_h: 10,
            }
        ),
        Err(WaylandHostError::XdgWmBase(
            xdg_wm_base::Error::InvalidPositioner
        )),
    );
    assert_eq!(
        o.get_popup(2, 99, valid_positioner()),
        Err(WaylandHostError::XdgWmBase(
            xdg_wm_base::Error::InvalidPopupParent
        )),
    );
    o.get_popup(2, 1, valid_positioner()).unwrap();
    o.popup_grab(2).unwrap();
    // Duplicate grab triggers InvalidGrab.
    assert_eq!(
        o.popup_grab(2),
        Err(WaylandHostError::XdgPopup(xdg_popup::Error::InvalidGrab)),
    );
    // Child popup 3 on popup 2; sibling popup 4 on toplevel 1 cannot grab while 2 is topmost.
    o.get_xdg_surface(4).unwrap();
    o.get_popup(4, 1, valid_positioner()).unwrap();
    assert_eq!(
        o.popup_grab(4),
        Err(WaylandHostError::XdgPopup(xdg_popup::Error::InvalidGrab)),
    );
    o.get_xdg_surface(3).unwrap();
    o.get_popup(3, 2, valid_positioner()).unwrap();
    o.popup_grab(3).unwrap();

    // Non-LIFO popup teardown triggers NotTheTopmostPopup.
    assert_eq!(
        o.destroy_popup(2),
        Err(WaylandHostError::XdgWmBase(
            xdg_wm_base::Error::NotTheTopmostPopup
        )),
    );
    assert_eq!(
        o.destroy_toplevel(1),
        Err(WaylandHostError::XdgWmBase(
            xdg_wm_base::Error::NotTheTopmostPopup
        )),
    );
    assert_eq!(
        o.destroy_xdg_surface(3),
        Err(WaylandHostError::XdgSurface(
            xdg_surface::Error::DefunctRoleObject
        )),
    );

    // LIFO teardown succeeds cleanly.
    o.destroy_popup(3).unwrap();
    o.destroy_xdg_surface(3).unwrap();
    o.destroy_surface(3).unwrap();
    o.destroy_popup(4).unwrap();
    o.destroy_xdg_surface(4).unwrap();
    o.destroy_surface(4).unwrap();
    o.destroy_popup(2).unwrap();
    o.destroy_xdg_surface(2).unwrap();
    o.destroy_surface(2).unwrap();
    o.destroy_toplevel(1).unwrap();
    o.destroy_xdg_surface(1).unwrap();
    o.destroy_surface(1).unwrap();
    o.destroy_xdg_wm_base().unwrap();
}

#[test]
fn test_viewporter_session_management_and_seat_balance_named_errors() {
    let mut o = WaylandHostOracle::new();
    o.create_surface(1);
    o.create_surface(2);

    // Viewporter errors: ViewportExists, BadValue, BadSize, OutOfBuffer, NoSurface.
    o.get_viewport(10, 1).unwrap();
    assert_eq!(
        o.get_viewport(11, 1),
        Err(WaylandHostError::WpViewporter(
            wp_viewporter::Error::ViewportExists
        )),
    );
    assert_eq!(
        o.viewport_set_destination(10, Some((0, 10))),
        Err(WaylandHostError::WpViewport(wp_viewport::Error::BadValue)),
    );
    assert_eq!(
        o.viewport_set_source(
            10,
            Some(ViewportSourceFixed {
                x256: -1,
                y256: 0,
                w256: 256,
                h256: 256,
            })
        ),
        Err(WaylandHostError::WpViewport(wp_viewport::Error::BadValue)),
    );
    o.attach(
        1,
        Some(BufferSpec {
            width: 10,
            height: 10,
        }),
        0,
        0,
        true,
    )
    .unwrap();
    o.viewport_set_source(
        10,
        Some(ViewportSourceFixed {
            x256: 0,
            y256: 0,
            w256: 128,
            h256: 256,
        }),
    )
    .unwrap();
    assert_eq!(
        o.commit(1),
        Err(WaylandHostError::WpViewport(wp_viewport::Error::BadSize)),
    );
    o.viewport_set_destination(10, Some((10, 10))).unwrap();
    o.viewport_set_source(
        10,
        Some(ViewportSourceFixed {
            x256: 0,
            y256: 0,
            w256: 11 * 256,
            h256: 10 * 256,
        }),
    )
    .unwrap();
    assert_eq!(
        o.commit(1),
        Err(WaylandHostError::WpViewport(
            wp_viewport::Error::OutOfBuffer
        )),
    );
    o.destroy_surface(1).unwrap();
    assert_eq!(o.inert_extension_object_count(), 1);
    assert_eq!(
        o.viewport_set_destination(10, Some((10, 10))),
        Err(WaylandHostError::WpViewport(wp_viewport::Error::NoSurface)),
    );

    // Session management errors: InUse, NameInUse, AlreadyAdded, AlreadyMapped, InvalidName.
    o.get_session(100).unwrap();
    assert_eq!(
        o.get_session(100),
        Err(WaylandHostError::XdgSessionManager(
            xdg_session_manager_v1::Error::InUse
        )),
    );
    o.get_xdg_surface(2).unwrap();
    o.get_toplevel(2).unwrap();
    assert_eq!(
        o.session_bind_toplevel(100, 0, 2),
        Err(WaylandHostError::XdgSession(
            xdg_session_v1::Error::InvalidName
        )),
    );
    o.session_bind_toplevel(100, 7, 2).unwrap();
    assert_eq!(
        o.session_bind_toplevel(100, 8, 2),
        Err(WaylandHostError::XdgSession(
            xdg_session_v1::Error::AlreadyAdded
        )),
    );
    o.create_surface(3);
    o.get_xdg_surface(3).unwrap();
    o.get_toplevel(3).unwrap();
    assert_eq!(
        o.session_bind_toplevel(100, 7, 3),
        Err(WaylandHostError::XdgSession(
            xdg_session_v1::Error::NameInUse
        )),
    );
    o.send_xdg_configure(3, 1);
    o.ack_configure(3, 1).unwrap();
    o.attach(
        3,
        Some(BufferSpec {
            width: 10,
            height: 10,
        }),
        0,
        0,
        true,
    )
    .unwrap();
    o.commit(3).unwrap();
    assert_eq!(
        o.session_bind_toplevel(100, 9, 3),
        Err(WaylandHostError::XdgSession(
            xdg_session_v1::Error::AlreadyMapped
        )),
    );

    // Balanced seat focus check.
    o.seat_keyboard_enter(2).unwrap();
    assert_eq!(
        o.seat_keyboard_enter(3),
        Err(WaylandHostError::SessionInvariant(
            SessionInvariantError::UnbalancedSeatFocus {
                device: SeatDevice::Keyboard,
                surface: 3,
            }
        )),
    );
    o.seat_keyboard_leave(2).unwrap();
    assert_eq!(
        o.seat_keyboard_leave(2),
        Err(WaylandHostError::SessionInvariant(
            SessionInvariantError::UnbalancedSeatFocus {
                device: SeatDevice::Keyboard,
                surface: 2,
            }
        )),
    );
}

#[test]
fn test_viewport_out_of_buffer_exact_cross_multiplication() {
    let mut o = WaylandHostOracle::new();
    o.create_surface(1);
    o.get_viewport(1, 1).unwrap();
    o.set_buffer_scale(1, 3).unwrap();
    o.viewport_set_destination(1, Some((10, 10))).unwrap();
    o.attach(
        1,
        Some(BufferSpec {
            width: 10,
            height: 10,
        }),
        0,
        0,
        true,
    )
    .unwrap();
    // 853/256 * 3 = 2559/256 <= 10 (exact boundary fits).
    o.viewport_set_source(
        1,
        Some(ViewportSourceFixed {
            x256: 0,
            y256: 0,
            w256: 853,
            h256: 853,
        }),
    )
    .unwrap();
    o.commit(1).unwrap();

    // 854/256 * 3 = 2562/256 > 10 (exceeds by 2/256; must fail OutOfBuffer).
    o.viewport_set_source(
        1,
        Some(ViewportSourceFixed {
            x256: 0,
            y256: 0,
            w256: 854,
            h256: 853,
        }),
    )
    .unwrap();
    assert_eq!(
        o.commit(1),
        Err(WaylandHostError::WpViewport(
            wp_viewport::Error::OutOfBuffer
        )),
    );
}

#[test]
fn test_syncobj_explicit_sync_named_errors_and_happy_path() {
    let mut o = WaylandHostOracle::new();
    o.create_surface(1);
    o.get_syncobj_surface(10, 1).unwrap();
    assert_eq!(o.live_syncobj_surface_count(), 1);
    assert_eq!(
        o.get_syncobj_surface(11, 1),
        Err(WaylandHostError::WpLinuxDrmSyncobjManager(
            wp_linux_drm_syncobj_manager_v1::Error::SurfaceExists
        )),
    );

    // Acquire point with no buffer attached triggers NoBuffer.
    o.syncobj_set_acquire_point(
        10,
        SyncobjPoint {
            timeline_id: 1,
            point: 1,
        },
    )
    .unwrap();
    assert_eq!(
        o.commit(1),
        Err(WaylandHostError::WpLinuxDrmSyncobjSurface(
            wp_linux_drm_syncobj_surface_v1::Error::NoBuffer
        )),
    );

    // SHM buffer triggers UnsupportedBuffer when syncobj surface is attached.
    let mut o = WaylandHostOracle::new();
    o.create_surface(1);
    o.get_syncobj_surface(10, 1).unwrap();
    o.attach_with_kind(
        1,
        Some(BufferSpec {
            width: 16,
            height: 16,
        }),
        BufferKind::Shm,
        0,
        0,
        true,
    )
    .unwrap();
    o.syncobj_set_acquire_point(
        10,
        SyncobjPoint {
            timeline_id: 1,
            point: 1,
        },
    )
    .unwrap();
    o.syncobj_set_release_point(
        10,
        SyncobjPoint {
            timeline_id: 2,
            point: 1,
        },
    )
    .unwrap();
    assert_eq!(
        o.commit(1),
        Err(WaylandHostError::WpLinuxDrmSyncobjSurface(
            wp_linux_drm_syncobj_surface_v1::Error::UnsupportedBuffer
        )),
    );

    // Missing acquire point -> NoAcquirePoint; missing release point -> NoReleasePoint.
    let mut o = WaylandHostOracle::new();
    o.create_surface(1);
    o.get_syncobj_surface(10, 1).unwrap();
    o.attach_with_kind(
        1,
        Some(BufferSpec {
            width: 16,
            height: 16,
        }),
        BufferKind::Dmabuf,
        0,
        0,
        true,
    )
    .unwrap();
    o.syncobj_set_release_point(
        10,
        SyncobjPoint {
            timeline_id: 2,
            point: 1,
        },
    )
    .unwrap();
    assert_eq!(
        o.commit(1),
        Err(WaylandHostError::WpLinuxDrmSyncobjSurface(
            wp_linux_drm_syncobj_surface_v1::Error::NoAcquirePoint
        )),
    );

    let mut o = WaylandHostOracle::new();
    o.create_surface(1);
    o.get_syncobj_surface(10, 1).unwrap();
    o.attach_with_kind(
        1,
        Some(BufferSpec {
            width: 16,
            height: 16,
        }),
        BufferKind::Dmabuf,
        0,
        0,
        true,
    )
    .unwrap();
    o.syncobj_set_acquire_point(
        10,
        SyncobjPoint {
            timeline_id: 1,
            point: 1,
        },
    )
    .unwrap();
    assert_eq!(
        o.commit(1),
        Err(WaylandHostError::WpLinuxDrmSyncobjSurface(
            wp_linux_drm_syncobj_surface_v1::Error::NoReleasePoint
        )),
    );

    // Same timeline with acquire >= release -> ConflictingPoints.
    let mut o = WaylandHostOracle::new();
    o.create_surface(1);
    o.get_syncobj_surface(10, 1).unwrap();
    o.attach_with_kind(
        1,
        Some(BufferSpec {
            width: 16,
            height: 16,
        }),
        BufferKind::Dmabuf,
        0,
        0,
        true,
    )
    .unwrap();
    o.syncobj_set_acquire_point(
        10,
        SyncobjPoint {
            timeline_id: 1,
            point: 5,
        },
    )
    .unwrap();
    o.syncobj_set_release_point(
        10,
        SyncobjPoint {
            timeline_id: 1,
            point: 5,
        },
    )
    .unwrap();
    assert_eq!(
        o.commit(1),
        Err(WaylandHostError::WpLinuxDrmSyncobjSurface(
            wp_linux_drm_syncobj_surface_v1::Error::ConflictingPoints
        )),
    );

    // Valid dmabuf commit with acquire + release points succeeds, then
    // post-surface-destroy point mutation raises NoSurface.
    let mut o = WaylandHostOracle::new();
    o.create_surface(1);
    o.get_syncobj_surface(10, 1).unwrap();
    o.attach_with_kind(
        1,
        Some(BufferSpec {
            width: 16,
            height: 16,
        }),
        BufferKind::Dmabuf,
        0,
        0,
        true,
    )
    .unwrap();
    o.syncobj_set_acquire_point(
        10,
        SyncobjPoint {
            timeline_id: 1,
            point: 2,
        },
    )
    .unwrap();
    o.syncobj_set_release_point(
        10,
        SyncobjPoint {
            timeline_id: 1,
            point: 3,
        },
    )
    .unwrap();
    o.commit(1).unwrap();
    assert_eq!(o.first_error(), None);

    // Subsequent commit with no buffer attached and no points is valid.
    o.commit(1).unwrap();
    assert_eq!(o.first_error(), None);

    // Destroying wl_surface while syncobj_surface lives leaves it inert;
    // setting a point raises NoSurface.
    o.destroy_surface(1).unwrap();
    assert_eq!(o.inert_extension_object_count(), 1);
    assert_eq!(
        o.syncobj_set_acquire_point(
            10,
            SyncobjPoint {
                timeline_id: 1,
                point: 4,
            }
        ),
        Err(WaylandHostError::WpLinuxDrmSyncobjSurface(
            wp_linux_drm_syncobj_surface_v1::Error::NoSurface
        )),
    );
}

#[test]
fn test_color_management_and_representation_named_errors() {
    let mut o = WaylandHostOracle::new();
    o.create_surface(1);
    o.get_color_management_surface(20, 1).unwrap();
    o.get_color_representation_surface(30, 1).unwrap();
    assert_eq!(o.live_color_management_surface_count(), 1);
    assert_eq!(o.live_color_representation_surface_count(), 1);
    assert_eq!(
        o.get_color_management_surface(21, 1),
        Err(WaylandHostError::WpColorManager(
            wp_color_manager_v1::Error::SurfaceExists
        )),
    );
    assert_eq!(
        o.get_color_representation_surface(31, 1),
        Err(WaylandHostError::WpColorRepresentationManager(
            wp_color_representation_manager_v1::Error::SurfaceExists
        )),
    );

    o.color_management_set_image_description(20).unwrap();
    o.color_management_unset_image_description(20).unwrap();
    o.color_representation_set_metadata(30).unwrap();

    // Destroying wl_surface before extension proxies makes them inert.
    let mut o2 = WaylandHostOracle::new();
    o2.create_surface(1);
    o2.get_color_management_surface(20, 1).unwrap();
    o2.get_color_representation_surface(30, 1).unwrap();
    o2.destroy_surface(1).unwrap();
    assert_eq!(o2.inert_extension_object_count(), 2);
    assert_eq!(
        o2.color_management_set_image_description(20),
        Err(WaylandHostError::WpColorManagementSurface(
            wp_color_management_surface_v1::Error::Inert
        )),
    );
    assert_eq!(
        o2.color_representation_set_metadata(30),
        Err(WaylandHostError::WpColorRepresentationSurface(
            wp_color_representation_surface_v1::Error::Inert
        )),
    );

    // Destroying proxies before wl_surface leaves zero inert objects.
    o.destroy_color_management_surface(20);
    o.destroy_color_representation_surface(30);
    o.destroy_surface(1).unwrap();
    assert_eq!(o.inert_extension_object_count(), 0);
}

#[test]
fn test_effective_sync_subsurface_commit_order() {
    let mut o = WaylandHostOracle::new();
    o.create_surface(1); // root
    o.create_surface(2); // child (desync)
    o.create_surface(3); // grandchild (sync)
    o.get_subsurface(2, 1).unwrap();
    o.set_subsurface_sync(2, false).unwrap();
    o.get_subsurface(3, 2).unwrap();
    // Subsurfaces default to sync=true; child 2 is desync, grandchild 3 is sync.
    assert!(!o.is_effectively_sync(1));
    assert!(!o.is_effectively_sync(2));
    assert!(o.is_effectively_sync(3));

    // Grandchild commit is cached until desync parent 2 commits.
    o.commit(3).unwrap();
    assert!(o.has_pending_sync_commit(3));
    assert_eq!(o.applied_commit_count(3), 0);

    // Committing root 1 does not flush grandchild 3 across desync child 2.
    o.commit(1).unwrap();
    assert!(o.has_pending_sync_commit(3));
    assert_eq!(o.applied_commit_count(3), 0);

    // Committing desync parent 2 flushes sync grandchild 3!
    o.commit(2).unwrap();
    assert!(!o.has_pending_sync_commit(3));
    assert_eq!(o.applied_commit_count(3), 1);

    // Setting child 2 back to sync makes even a desync grandchild effectively sync.
    o.set_subsurface_sync(2, true).unwrap();
    o.set_subsurface_sync(3, false).unwrap();
    assert!(o.is_effectively_sync(2));
    assert!(o.is_effectively_sync(3));
}

#[test]
fn test_extended_session_reposition_min_max_and_disconnect_reap() {
    let mut o = WaylandHostOracle::new();

    // Session manager validation: InvalidReason, InvalidSessionId.
    assert_eq!(
        o.get_session_checked(1, false, true),
        Err(WaylandHostError::XdgSessionManager(
            xdg_session_manager_v1::Error::InvalidReason
        )),
    );
    assert_eq!(
        o.get_session_checked(1, true, false),
        Err(WaylandHostError::XdgSessionManager(
            xdg_session_manager_v1::Error::InvalidSessionId
        )),
    );

    // Late add_toplevel on an already-mapped toplevel is legal, whereas
    // restore_toplevel after initial commit triggers AlreadyMapped.
    let mut o = WaylandHostOracle::new();
    o.get_session(10).unwrap();
    o.create_surface(1);
    o.get_xdg_surface(1).unwrap();
    o.get_toplevel(1).unwrap();
    o.send_xdg_configure(1, 1);
    o.ack_configure(1, 1).unwrap();
    o.attach(
        1,
        Some(BufferSpec {
            width: 100,
            height: 80,
        }),
        0,
        0,
        true,
    )
    .unwrap();
    o.set_toplevel_min_size(1, 50, 40).unwrap();
    o.set_toplevel_max_size(1, 200, 160).unwrap();
    o.commit(1).unwrap();
    assert_eq!(o.live_toplevel_count(), 1);

    o.session_add_toplevel(10, 1, 1).unwrap();
    o.session_rename_toplevel(10, 1, 2).unwrap();
    assert_eq!(
        o.session_rename_toplevel(10, 1, 0),
        Err(WaylandHostError::XdgSession(
            xdg_session_v1::Error::InvalidName
        )),
    );
    o.session_unbind_toplevel(1);
    // Persisted name `2` still conflicts with add_toplevel until removed.
    assert_eq!(
        o.session_add_toplevel(10, 2, 1),
        Err(WaylandHostError::XdgSession(
            xdg_session_v1::Error::NameInUse
        )),
    );
    o.session_remove_toplevel(10, 2);
    o.session_add_toplevel(10, 2, 1).unwrap();

    // Popup reposition validates positioner spec.
    o.create_surface(2);
    o.get_xdg_surface(2).unwrap();
    o.get_popup(2, 1, valid_positioner()).unwrap();
    assert_eq!(o.live_popup_count(), 1);
    o.popup_reposition(2, valid_positioner()).unwrap();
    assert_eq!(
        o.popup_reposition(
            2,
            PositionerSpec {
                width: 0,
                height: 10,
                anchor_w: 10,
                anchor_h: 10,
            }
        ),
        Err(WaylandHostError::XdgWmBase(
            xdg_wm_base::Error::InvalidPositioner
        )),
    );

    // Implicit client disconnect reap cleans surfaces/popups without error.
    let mut clean = WaylandHostOracle::new();
    clean.create_surface(1);
    clean.get_xdg_surface(1).unwrap();
    clean.get_toplevel(1).unwrap();
    clean.create_surface(2);
    clean.get_xdg_surface(2).unwrap();
    clean.get_popup(2, 1, valid_positioner()).unwrap();
    clean.popup_grab(2).unwrap();
    clean.seat_keyboard_enter(1).unwrap();
    clean.force_remove_surface(1);
    clean.force_remove_surface(2);
    assert_eq!(clean.first_error(), None);
    assert_eq!(clean.live_surface_count(), 0);
    assert_eq!(clean.live_toplevel_count(), 0);
    assert_eq!(clean.live_popup_count(), 0);
    assert_eq!(clean.popup_grab_depth(), 0);
    assert_eq!(clean.keyboard_focus(), None);
}
