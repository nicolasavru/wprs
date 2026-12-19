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

use std::ffi::OsStr;
use std::path::PathBuf;
use std::time::Duration;

use super::*;
use crate::types::BufferFormat;

fn make_metadata(width: i32, height: i32, format: BufferFormat) -> BufferMetadata {
    BufferMetadata {
        width,
        height,
        stride: width * 4,
        format,
    }
}

#[test]
fn test_retained_buffer_create_partial_damage_resize_and_clear() {
    let meta = make_metadata(4, 4, BufferFormat::Argb8888);
    let mut frame1 = vec![0u8; 64];
    for row in 0..4usize {
        for byte in 0..16usize {
            frame1[row * 16 + byte] = ((row + 1) * 10 + byte) as u8;
        }
    }

    let bp1 = BufferPointer::from_slice(&frame1);
    let mut retained = RetainedBuffer::from_buffer_pointer(meta, bp1).unwrap();
    assert_eq!(retained.metadata, meta);
    assert_eq!(retained.pixels, frame1);

    // Partial-damage update modifying only row 1 must leave rows 0, 2, 3 untouched.
    let mut frame2 = vec![0xEEu8; 64];
    for byte in 0..16usize {
        frame2[16 + byte] = 0xA0 + byte as u8;
    }
    let bp2 = BufferPointer::from_slice(&frame2);
    retained
        .update_from_buffer_pointer(meta, bp2, &[SerRectangle::new(0, 1, 4, 1)])
        .unwrap();
    assert_eq!(&retained.pixels[0..16], &frame1[0..16]);
    assert_eq!(&retained.pixels[16..32], &frame2[16..32]);
    assert_eq!(&retained.pixels[32..48], &frame1[32..48]);
    assert_eq!(&retained.pixels[48..64], &frame1[48..64]);

    // Empty damage triggers a full-frame update.
    retained.update_from_buffer_pointer(meta, bp2, &[]).unwrap();
    assert_eq!(retained.pixels, frame2);

    // Dimension/format change reallocates and copies the new frame cleanly.
    let meta_small = make_metadata(2, 3, BufferFormat::Xrgb8888);
    let frame3: Vec<u8> = (0u8..24u8).map(|v| v.wrapping_mul(3)).collect();
    let bp3 = BufferPointer::from_slice(&frame3);
    retained
        .update_from_buffer_pointer(meta_small, bp3, &[SerRectangle::new(0, 0, 1, 1)])
        .unwrap();
    assert_eq!(retained.metadata, meta_small);
    assert_eq!(retained.pixels, frame3);

    // `from_slice` trims 64-byte slot padding accurately and rejects short/invalid inputs.
    let mut padded = frame3.clone();
    padded.resize(64, 0xFF);
    let from_padded = RetainedBuffer::from_slice(meta_small, &padded).unwrap();
    assert_eq!(from_padded.pixels, frame3);
    assert!(RetainedBuffer::from_slice(meta_small, &frame3[..23]).is_none());
    assert!(RetainedBuffer::from_slice(meta_small, &[]).is_none());
    let invalid_meta = BufferMetadata {
        width: -1,
        height: 2,
        stride: 8,
        format: BufferFormat::Argb8888,
    };
    assert!(RetainedBuffer::from_slice(invalid_meta, &padded).is_none());

    // Short `BufferPointer` fails loudly.
    let short_bp = BufferPointer::from_slice(&frame3[..16]);
    assert!(RetainedBuffer::from_buffer_pointer(meta_small, short_bp).is_err());
    assert!(
        retained
            .update_from_buffer_pointer(meta_small, short_bp, &[])
            .is_err()
    );
}

#[test]
fn test_rematerialize_topological_order_and_cycle_safety() {
    let nodes = vec![
        // Explicit transient dialog on an implicit-parent popup (50).
        RematerializeNode {
            surface_id: "popup-child",
            x11_window_id: 3,
            transient_for: Some(50),
            is_popup: false,
        },
        // Transient Normal window with lower X11 ID than its parent (10).
        RematerializeNode {
            surface_id: "lower-id-transient-normal",
            x11_window_id: 4,
            transient_for: Some(10),
            is_popup: false,
        },
        // Transient Dialog with lower X11 ID than its parent (10).
        RematerializeNode {
            surface_id: "lower-id-dialog",
            x11_window_id: 5,
            transient_for: Some(10),
            is_popup: false,
        },
        // Implicit-parent override-redirect tooltip.
        RematerializeNode {
            surface_id: "or-popup",
            x11_window_id: 50,
            transient_for: None,
            is_popup: true,
        },
        // Explicit-parent popup on nested dialog.
        RematerializeNode {
            surface_id: "dialog-menu",
            x11_window_id: 40,
            transient_for: Some(30),
            is_popup: true,
        },
        // Nested dialog transient for dialog (20).
        RematerializeNode {
            surface_id: "nested-dialog",
            x11_window_id: 30,
            transient_for: Some(20),
            is_popup: false,
        },
        // Dialog transient for toplevel (10).
        RematerializeNode {
            surface_id: "dialog",
            x11_window_id: 20,
            transient_for: Some(10),
            is_popup: false,
        },
        // Orphan transient whose parent (999) no longer exists -> promoted to root Toplevel.
        RematerializeNode {
            surface_id: "orphan",
            x11_window_id: 15,
            transient_for: Some(999),
            is_popup: false,
        },
        // Self-transient window -> treated as root Toplevel.
        RematerializeNode {
            surface_id: "self-transient",
            x11_window_id: 12,
            transient_for: Some(12),
            is_popup: false,
        },
        // Root toplevels.
        RematerializeNode {
            surface_id: "root-b",
            x11_window_id: 11,
            transient_for: None,
            is_popup: false,
        },
        RematerializeNode {
            surface_id: "root-a",
            x11_window_id: 10,
            transient_for: None,
            is_popup: false,
        },
        // Mutual `WM_TRANSIENT_FOR` cycle (100 <-> 101).
        RematerializeNode {
            surface_id: "cycle-b",
            x11_window_id: 101,
            transient_for: Some(100),
            is_popup: false,
        },
        RematerializeNode {
            surface_id: "cycle-a",
            x11_window_id: 100,
            transient_for: Some(101),
            is_popup: false,
        },
    ];

    let ordered = order_surfaces_for_rematerialization(nodes);
    assert_eq!(
        ordered,
        vec![
            // Pass 1: root toplevels in ascending x11_window_id order.
            "root-a",
            "root-b",
            "self-transient",
            "orphan",
            // Pass 2: iterative explicit-parent dependents (including lower-ID
            // transient toplevels and nested chain 10 -> 20 -> 30 -> 40).
            "lower-id-transient-normal",
            "lower-id-dialog",
            "dialog",
            "nested-dialog",
            "dialog-menu",
            // Pass 3: implicit-parent popup, followed by its explicit child.
            "or-popup",
            "popup-child",
            // Pass 4: mutual cycle fallback in ascending x11_window_id order.
            "cycle-a",
            "cycle-b",
        ]
    );
}

#[test]
fn test_resolve_outer_wayland_socket_path() {
    // Explicit absolute `--outer-wayland-display` wins without needing env vars.
    assert_eq!(
        resolve_outer_wayland_socket_path(Some("/tmp/custom-wl"), None, None).unwrap(),
        PathBuf::from("/tmp/custom-wl")
    );
    // Explicit relative `--outer-wayland-display` joins with `$XDG_RUNTIME_DIR`.
    assert_eq!(
        resolve_outer_wayland_socket_path(
            Some("wprs-1"),
            Some(OsStr::new("wprs-0")),
            Some(OsStr::new("/run/user/1000")),
        )
        .unwrap(),
        PathBuf::from("/run/user/1000/wprs-1")
    );
    // Falls back to `$WAYLAND_DISPLAY` (relative or absolute).
    assert_eq!(
        resolve_outer_wayland_socket_path(
            None,
            Some(OsStr::new("wprs-0")),
            Some(OsStr::new("/run/user/1000")),
        )
        .unwrap(),
        PathBuf::from("/run/user/1000/wprs-0")
    );
    assert_eq!(
        resolve_outer_wayland_socket_path(None, Some(OsStr::new("/run/wayland-0")), None).unwrap(),
        PathBuf::from("/run/wayland-0")
    );

    // Missing display, empty display, missing or relative XDG_RUNTIME_DIR all fail.
    assert!(
        resolve_outer_wayland_socket_path(None, None, Some(OsStr::new("/run/user/1"))).is_err()
    );
    assert!(
        resolve_outer_wayland_socket_path(Some(""), Some(OsStr::new("")), Some(OsStr::new("/run")))
            .is_err()
    );
    assert!(resolve_outer_wayland_socket_path(Some("wprs-0"), None, None).is_err());
    assert!(
        resolve_outer_wayland_socket_path(Some("wprs-0"), None, Some(OsStr::new("relative/dir")))
            .is_err()
    );
}

#[test]
fn test_outer_reconnect_backoff_progression_and_stability_reset() {
    let mut backoff = ReconnectBackoff::default();
    let t0 = BootTime::from_duration(Duration::from_secs(1));

    assert_eq!(
        backoff.on_disconnect_or_failure(t0),
        Duration::from_millis(200)
    );
    assert_eq!(
        backoff.on_disconnect_or_failure(t0 + Duration::from_millis(200)),
        Duration::from_millis(400)
    );
    assert_eq!(
        backoff.on_disconnect_or_failure(t0 + Duration::from_millis(600)),
        Duration::from_millis(800)
    );
    assert_eq!(
        backoff.on_disconnect_or_failure(t0 + Duration::from_millis(1400)),
        Duration::from_millis(1600)
    );
    assert_eq!(
        backoff.on_disconnect_or_failure(t0 + Duration::from_millis(3000)),
        Duration::from_millis(3200)
    );
    assert_eq!(
        backoff.on_disconnect_or_failure(t0 + Duration::from_millis(6200)),
        Duration::from_secs(5)
    );
    assert_eq!(
        backoff.on_disconnect_or_failure(t0 + Duration::from_secs(12)),
        Duration::from_secs(5)
    );

    // Connecting without receiving server messages does NOT reset backoff.
    let t_conn = t0 + Duration::from_secs(20);
    backoff.on_connected(t_conn);
    assert!(!backoff.is_session_stable(t_conn + Duration::from_secs(10)));
    assert_eq!(
        backoff.on_disconnect_or_failure(t_conn + Duration::from_secs(10)),
        Duration::from_secs(5)
    );

    // Receiving server messages and staying connected >= 5 s resets backoff.
    let t_conn2 = t_conn + Duration::from_secs(15);
    backoff.on_connected(t_conn2);
    backoff.on_server_message(t_conn2 + Duration::from_secs(1));
    assert!(!backoff.is_session_stable(t_conn2 + Duration::from_secs(4)));
    assert!(backoff.is_session_stable(t_conn2 + Duration::from_secs(5)));
    assert_eq!(
        backoff.on_disconnect_or_failure(t_conn2 + Duration::from_secs(6)),
        Duration::from_millis(200)
    );
}

#[test]
fn test_r14_order_surfaces_for_teardown_deepest_popups_first_and_cycle_safe() {
    // 1. 2-level nested popup tree `T -> P1 -> P2` supplied in parent-first
    //    order must tear down strictly `P2`, then `P1`, then `T`.
    let nested = order_surfaces_for_teardown(vec![
        TeardownSurfaceNode {
            surface_id: "T",
            parent_id: None,
            is_popup: false,
            sort_key: 1,
        },
        TeardownSurfaceNode {
            surface_id: "P1",
            parent_id: Some("T"),
            is_popup: true,
            sort_key: 2,
        },
        TeardownSurfaceNode {
            surface_id: "P2",
            parent_id: Some("P1"),
            is_popup: true,
            sort_key: 3,
        },
    ]);
    assert_eq!(nested, vec!["P2", "P1", "T"]);

    // 2. Mixed tree: deepest popups first (including a popup parented to a
    //    transient dialog), then shallower popups, then child dialogs before
    //    root toplevels.
    let mixed = order_surfaces_for_teardown(vec![
        TeardownSurfaceNode {
            surface_id: "T1",
            parent_id: None,
            is_popup: false,
            sort_key: 10,
        },
        TeardownSurfaceNode {
            surface_id: "T2",
            parent_id: None,
            is_popup: false,
            sort_key: 20,
        },
        TeardownSurfaceNode {
            surface_id: "D1",
            parent_id: Some("T1"),
            is_popup: false,
            sort_key: 30,
        },
        TeardownSurfaceNode {
            surface_id: "P1",
            parent_id: Some("T1"),
            is_popup: true,
            sort_key: 40,
        },
        TeardownSurfaceNode {
            surface_id: "P2",
            parent_id: Some("P1"),
            is_popup: true,
            sort_key: 50,
        },
        TeardownSurfaceNode {
            surface_id: "P3",
            parent_id: Some("D1"),
            is_popup: true,
            sort_key: 60,
        },
    ]);
    assert_eq!(mixed, vec!["P2", "P3", "P1", "D1", "T1", "T2"]);

    // 3. Degenerate cycle terminates deterministically without hanging.
    let cyclic = order_surfaces_for_teardown(vec![
        TeardownSurfaceNode {
            surface_id: "A",
            parent_id: Some("B"),
            is_popup: true,
            sort_key: 1,
        },
        TeardownSurfaceNode {
            surface_id: "B",
            parent_id: Some("A"),
            is_popup: true,
            sort_key: 2,
        },
    ]);
    assert_eq!(cyclic, vec!["A", "B"]);
}

#[cfg(not(miri))]
mod wire_tests {
    use std::collections::HashMap;
    use std::ffi::OsStr;
    use std::fs;
    use std::fs::File;
    use std::io::Read;
    use std::io::Write;
    use std::os::fd::AsFd;
    use std::os::fd::OwnedFd;
    use std::os::unix::fs::FileExt;
    use std::os::unix::net::UnixListener;
    use std::os::unix::net::UnixStream;
    use std::path::Path;
    use std::path::PathBuf;
    use std::process::Stdio;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;
    use std::time::Instant;

    use calloop::EventLoop;
    use calloop::Interest;
    use calloop::Mode;
    use calloop::PostAction;
    use calloop::generic::Generic;
    use nix::sys::memfd;
    use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1 as outer_ksi_mgr;
    use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1 as OuterKsiManager;
    use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibitor_v1 as outer_ksi;
    use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1 as OuterKsi;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_manager_v1 as outer_ps_mgr;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_manager_v1::ZwpPrimarySelectionDeviceManagerV1 as OuterPsMgr;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_v1 as outer_ps_dev;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1 as OuterPsDev;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_source_v1 as outer_ps_src;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1 as OuterPsSrc;
    use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_decoration_manager_v1 as outer_decor_mgr;
    use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1 as OuterDecorMgr;
    use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1 as outer_decor;
    use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1 as OuterDecor;
    use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_dialog_v1 as outer_xdg_dialog;
    use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_dialog_v1::XdgDialogV1 as OuterXdgDialog;
    use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_wm_dialog_v1 as outer_xdg_wm_dialog;
    use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_wm_dialog_v1::XdgWmDialogV1 as OuterXdgWmDialog;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_popup as outer_xdg_popup;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_popup::XdgPopup as OuterXdgPopup;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_positioner::XdgPositioner as OuterXdgPositioner;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_surface as outer_xdg_surface;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_surface::XdgSurface as OuterXdgSurface;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel as outer_xdg_toplevel;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::XdgToplevel as OuterXdgToplevel;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base as outer_xdg_wm_base;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base::XdgWmBase as OuterXdgWmBase;
    use smithay::reexports::wayland_server::Client as ServerClient;
    use smithay::reexports::wayland_server::DataInit;
    use smithay::reexports::wayland_server::Dispatch as ServerDispatch;
    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::DisplayHandle;
    use smithay::reexports::wayland_server::GlobalDispatch;
    use smithay::reexports::wayland_server::New;
    use smithay::reexports::wayland_server::Resource;
    use smithay::reexports::wayland_server::WEnum;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId as ServerClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::protocol::wl_buffer as outer_buffer;
    use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as OuterWlBuffer;
    use smithay::reexports::wayland_server::protocol::wl_compositor as outer_compositor;
    use smithay::reexports::wayland_server::protocol::wl_compositor::WlCompositor as OuterWlCompositor;
    use smithay::reexports::wayland_server::protocol::wl_data_device as outer_dd;
    use smithay::reexports::wayland_server::protocol::wl_data_device::WlDataDevice as OuterWlDataDevice;
    use smithay::reexports::wayland_server::protocol::wl_data_device_manager as outer_ddm;
    use smithay::reexports::wayland_server::protocol::wl_data_device_manager::WlDataDeviceManager as OuterWlDataDeviceManager;
    use smithay::reexports::wayland_server::protocol::wl_data_offer::WlDataOffer as OuterWlDataOffer;
    use smithay::reexports::wayland_server::protocol::wl_data_source as outer_ds;
    use smithay::reexports::wayland_server::protocol::wl_data_source::WlDataSource as OuterWlDataSource;
    use smithay::reexports::wayland_server::protocol::wl_fixes as outer_fixes;
    use smithay::reexports::wayland_server::protocol::wl_fixes::WlFixes as OuterWlFixes;
    use smithay::reexports::wayland_server::protocol::wl_keyboard::WlKeyboard as OuterWlKeyboard;
    use smithay::reexports::wayland_server::protocol::wl_output as outer_output;
    use smithay::reexports::wayland_server::protocol::wl_output::WlOutput as OuterWlOutput;
    use smithay::reexports::wayland_server::protocol::wl_region as outer_region;
    use smithay::reexports::wayland_server::protocol::wl_region::WlRegion as OuterWlRegion;
    use smithay::reexports::wayland_server::protocol::wl_seat as outer_seat;
    use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat as OuterWlSeat;
    use smithay::reexports::wayland_server::protocol::wl_shm as outer_shm;
    use smithay::reexports::wayland_server::protocol::wl_shm::WlShm as OuterWlShm;
    use smithay::reexports::wayland_server::protocol::wl_shm_pool as outer_shm_pool;
    use smithay::reexports::wayland_server::protocol::wl_shm_pool::WlShmPool as OuterWlShmPool;
    use smithay::reexports::wayland_server::protocol::wl_subcompositor as outer_subcomp;
    use smithay::reexports::wayland_server::protocol::wl_subcompositor::WlSubcompositor as OuterWlSubcompositor;
    use smithay::reexports::wayland_server::protocol::wl_subsurface as outer_subsurface;
    use smithay::reexports::wayland_server::protocol::wl_subsurface::WlSubsurface as OuterWlSubsurface;
    use smithay::reexports::wayland_server::protocol::wl_surface as outer_surface;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as OuterWlSurface;
    use smithay::xwayland::X11Wm;
    use smithay::xwayland::XWayland;
    use smithay::xwayland::XWaylandEvent;
    use smithay_client_toolkit::compositor::Surface as ClientSurface;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::QueueHandle;
    use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer as InnerWlBuffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_callback;
    use smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback as ClientWlCallback;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor as InnerWlCompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat as InnerWlSeat;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm as inner_shm;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm::WlShm as InnerWlShm;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool::WlShmPool as InnerWlShmPool;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as InnerWlSurface;
    use smithay_client_toolkit::reexports::protocols::xwayland::keyboard_grab::zv1::client::zwp_xwayland_keyboard_grab_manager_v1::ZwpXwaylandKeyboardGrabManagerV1 as InnerGrabMgr;
    use smithay_client_toolkit::reexports::protocols::xwayland::keyboard_grab::zv1::client::zwp_xwayland_keyboard_grab_v1::ZwpXwaylandKeyboardGrabV1 as InnerGrab;
    use smithay_client_toolkit::shell::WaylandSurface;
    use smithay_client_toolkit::shell::xdg::XdgPositioner;
    use smithay_client_toolkit::shell::xdg::XdgSurface;
    use smithay_client_toolkit::shell::xdg::popup::Popup;
    use smithay_client_toolkit::shell::xdg::window::DecorationMode;
    use smithay_client_toolkit::shell::xdg::window::WindowDecorations;
    use x11rb::connection::Connection as X11Connection;
    use x11rb::protocol::shape;
    use x11rb::protocol::shape::SK;
    use x11rb::protocol::shape::SO;
    use x11rb::protocol::xproto::AtomEnum;
    use x11rb::protocol::xproto::ChangeWindowAttributesAux;
    use x11rb::protocol::xproto::ClientMessageData;
    use x11rb::protocol::xproto::ClientMessageEvent;
    use x11rb::protocol::xproto::ConnectionExt as XprotoExt;
    use x11rb::protocol::xproto::CreateGCAux;
    use x11rb::protocol::xproto::CreateWindowAux;
    use x11rb::protocol::xproto::EventMask;
    use x11rb::protocol::xproto::PropMode;
    use x11rb::protocol::xproto::Rectangle as X11Rect;
    use x11rb::protocol::xproto::WindowClass;
    use x11rb::rust_connection::RustConnection;
    use x11rb::wrapper::ConnectionExt as WrapperExt;

    use super::*;
    use crate::types::DialogHint;
    use crate::xwayland_xdg_shell::XWaylandSurface;
    use crate::xwayland_xdg_shell::client::XWaylandXdgPopup;
    use crate::xwayland_xdg_shell::client::XWaylandXdgToplevel;
    use crate::xwayland_xdg_shell::compositor::DecorationBehavior;
    use crate::xwayland_xdg_shell::compositor::TestXWaylandClientData;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

    struct TempSocketDir {
        dir: PathBuf,
    }

    impl TempSocketDir {
        fn new(tag: &str) -> Self {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "wprs-xwayland-reconnect-{tag}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            Self { dir }
        }

        fn socket_path(&self, name: &str) -> PathBuf {
            self.dir.join(name)
        }
    }

    impl Drop for TempSocketDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    struct DummyClientData;
    impl ClientData for DummyClientData {
        fn initialized(&self, _client_id: ServerClientId) {}
        fn disconnected(&self, _client_id: ServerClientId, _reason: DisconnectReason) {}
    }

    #[derive(Debug, Clone, Eq, PartialEq)]
    enum OuterEvent {
        FixesBind(u32),
        FixesDestroyRegistry(u32),
        FixesDestroy,
        InhibitCreate { surface_id: u32, seat_id: u32 },
        InhibitDestroy { surface_id: u32, seat_id: u32 },
        KsiManagerDestroy,
        SurfaceDestroy(u32),
    }

    #[derive(Debug, Clone, Eq, PartialEq)]
    enum OuterRegionOp {
        Add(i32, i32, i32, i32),
        Subtract(i32, i32, i32, i32),
    }

    #[derive(Debug, Clone)]
    struct CapturedBuffer {
        width: i32,
        height: i32,
        stride: i32,
        format: outer_shm::Format,
        pixels: Vec<u8>,
    }

    #[derive(Debug, Clone, Default)]
    struct ToplevelRecord {
        surface_id: u32,
        parent_surface_id: Option<u32>,
        dialog_hint: DialogHint,
        title: String,
        app_id: String,
        min_size: Option<(i32, i32)>,
        max_size: Option<(i32, i32)>,
        maximized: bool,
        fullscreen: bool,
        configured: bool,
    }

    #[derive(Clone)]
    struct ShmPoolData {
        file: Arc<File>,
    }

    #[derive(Clone)]
    struct ShmBufferData {
        file: Arc<File>,
        offset: u64,
        width: i32,
        height: i32,
        stride: i32,
        format: outer_shm::Format,
    }

    #[derive(Clone, Copy)]
    struct OutputConfig {
        width: i32,
        height: i32,
        make: &'static str,
    }

    #[derive(Default)]
    struct OuterSnapshot {
        events: Vec<OuterEvent>,
        toplevels: HashMap<u32, ToplevelRecord>,
        toplevel_creation_order: Vec<u32>,
        popups: HashSet<u32>,
        committed_buffers: HashMap<u32, CapturedBuffer>,
        committed_input_regions: HashMap<u32, Option<Vec<OuterRegionOp>>>,
        committed_opaque_regions: HashMap<u32, Option<Vec<OuterRegionOp>>>,
        create_region_calls: usize,
        set_input_region_calls: usize,
        set_opaque_region_calls: usize,
        active_inhibitors: Vec<(u32, u32)>,
        dialog_destroyed_after_toplevel: usize,
        dialog_destroyed_after_manager: usize,
        role_destroy_order: Vec<(u32, bool)>,
        clipboard_selections: Vec<Vec<String>>,
        primary_selections: Vec<Vec<String>>,
        frame_callback_requests: HashMap<u32, usize>,
    }

    enum MockOuterCommand {
        AddOutputs(usize),
        SendClipboardOffer(Vec<String>),
        SetHoldFrameCallbacks(bool),
    }

    struct MockOuterOptions {
        output_cfg: OutputConfig,
        pad_globals: usize,
        initial_outputs: usize,
        advertise_keyboard_and_primary: bool,
    }

    struct OuterServerState {
        next_serial: u32,
        output_cfg: OutputConfig,
        advertise_keyboard_and_primary: bool,
        snapshot: Arc<Mutex<OuterSnapshot>>,
        pending_surface_buffers: HashMap<u32, Option<ShmBufferData>>,
        regions: HashMap<u32, Vec<OuterRegionOp>>,
        pending_input_regions: HashMap<u32, Option<Vec<OuterRegionOp>>>,
        pending_opaque_regions: HashMap<u32, Option<Vec<OuterRegionOp>>>,
        xdg_surface_to_wl_surface: HashMap<u32, u32>,
        xdg_surfaces: HashMap<u32, OuterXdgSurface>,
        xdg_toplevels: HashMap<u32, (u32, OuterXdgToplevel)>,
        xdg_toplevel_to_wl_surface: HashMap<u32, u32>,
        xdg_dialogs: HashSet<u32>,
        xdg_popups: HashMap<u32, (u32, OuterXdgPopup)>,
        toplevel_decorations: HashMap<u32, OuterDecor>,
        surfaces_with_initial_configure: HashSet<u32>,
        pending_frame_callbacks:
            Vec<smithay::reexports::wayland_server::protocol::wl_callback::WlCallback>,
        hold_frame_callbacks: bool,
        data_sources: HashMap<u32, Vec<String>>,
        primary_sources: HashMap<u32, Vec<String>>,
        data_devices: Vec<(ServerClient, OuterWlDataDevice)>,
    }

    impl OuterServerState {
        fn new(
            output_cfg: OutputConfig,
            advertise_keyboard_and_primary: bool,
            snapshot: Arc<Mutex<OuterSnapshot>>,
        ) -> Self {
            Self {
                next_serial: 1,
                output_cfg,
                advertise_keyboard_and_primary,
                snapshot,
                pending_surface_buffers: HashMap::new(),
                regions: HashMap::new(),
                pending_input_regions: HashMap::new(),
                pending_opaque_regions: HashMap::new(),
                xdg_surface_to_wl_surface: HashMap::new(),
                xdg_surfaces: HashMap::new(),
                xdg_toplevels: HashMap::new(),
                xdg_toplevel_to_wl_surface: HashMap::new(),
                xdg_dialogs: HashSet::new(),
                xdg_popups: HashMap::new(),
                toplevel_decorations: HashMap::new(),
                surfaces_with_initial_configure: HashSet::new(),
                pending_frame_callbacks: Vec::new(),
                hold_frame_callbacks: false,
                data_sources: HashMap::new(),
                primary_sources: HashMap::new(),
                data_devices: Vec::new(),
            }
        }

        fn next_serial(&mut self) -> u32 {
            let s = self.next_serial;
            self.next_serial += 1;
            s
        }
    }

    impl GlobalDispatch<OuterWlShm, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlShm>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            let shm = data_init.init(resource, ());
            shm.format(outer_shm::Format::Argb8888);
            shm.format(outer_shm::Format::Xrgb8888);
        }
    }

    impl ServerDispatch<OuterWlShm, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlShm,
            request: outer_shm::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_shm::Request::CreatePool { id, fd, .. } = request {
                data_init.init(
                    id,
                    ShmPoolData {
                        file: Arc::new(File::from(fd)),
                    },
                );
            }
        }
    }

    impl ServerDispatch<OuterWlShmPool, ShmPoolData> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlShmPool,
            request: outer_shm_pool::Request,
            data: &ShmPoolData,
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_shm_pool::Request::CreateBuffer {
                id,
                offset,
                width,
                height,
                stride,
                format,
            } = request
            {
                let format = match format {
                    WEnum::Value(fmt) => fmt,
                    WEnum::Unknown(_) => outer_shm::Format::Argb8888,
                };
                data_init.init(
                    id,
                    ShmBufferData {
                        file: Arc::clone(&data.file),
                        offset: offset.max(0) as u64,
                        width,
                        height,
                        stride,
                        format,
                    },
                );
            }
        }
    }

    impl ServerDispatch<OuterWlBuffer, ShmBufferData> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlBuffer,
            _request: outer_buffer::Request,
            _data: &ShmBufferData,
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterWlCompositor, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlCompositor>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterWlCompositor, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlCompositor,
            request: outer_compositor::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_compositor::Request::CreateSurface { id } => {
                    data_init.init(id, ());
                },
                outer_compositor::Request::CreateRegion { id } => {
                    let reg = data_init.init(id, ());
                    state.regions.insert(reg.id().protocol_id(), Vec::new());
                    state.snapshot.lock().unwrap().create_region_calls += 1;
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterWlRegion, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterWlRegion,
            request: outer_region::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            let rid = resource.id().protocol_id();
            match request {
                outer_region::Request::Add {
                    x,
                    y,
                    width,
                    height,
                } => {
                    state
                        .regions
                        .entry(rid)
                        .or_default()
                        .push(OuterRegionOp::Add(x, y, width, height));
                },
                outer_region::Request::Subtract {
                    x,
                    y,
                    width,
                    height,
                } => {
                    state
                        .regions
                        .entry(rid)
                        .or_default()
                        .push(OuterRegionOp::Subtract(x, y, width, height));
                },
                outer_region::Request::Destroy => {
                    state.regions.remove(&rid);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterWlSurface, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterWlSurface,
            request: outer_surface::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            let sid = resource.id().protocol_id();
            match request {
                outer_surface::Request::Attach { buffer, .. } => {
                    let buf_data = buffer
                        .as_ref()
                        .and_then(|b| b.data::<ShmBufferData>().cloned());
                    if let Some(buf) = buffer {
                        buf.release();
                    }
                    state.pending_surface_buffers.insert(sid, buf_data);
                },
                outer_surface::Request::SetInputRegion { region } => {
                    let ops = region.map(|r| {
                        state
                            .regions
                            .get(&r.id().protocol_id())
                            .cloned()
                            .unwrap_or_default()
                    });
                    state.pending_input_regions.insert(sid, ops);
                    state.snapshot.lock().unwrap().set_input_region_calls += 1;
                },
                outer_surface::Request::SetOpaqueRegion { region } => {
                    let ops = region.map(|r| {
                        state
                            .regions
                            .get(&r.id().protocol_id())
                            .cloned()
                            .unwrap_or_default()
                    });
                    state.pending_opaque_regions.insert(sid, ops);
                    state.snapshot.lock().unwrap().set_opaque_region_calls += 1;
                },
                outer_surface::Request::Frame { callback } => {
                    let cb = data_init.init(callback, ());
                    *state
                        .snapshot
                        .lock()
                        .unwrap()
                        .frame_callback_requests
                        .entry(sid)
                        .or_insert(0) += 1;
                    // Defer `.done()` until after `dispatch_clients` finishes
                    // initializing the new `wl_callback` object.
                    state.pending_frame_callbacks.push(cb);
                },
                outer_surface::Request::Commit => {
                    // Send initial xdg configure on first commit for any toplevel/popup.
                    if let Some((xdg_sid, toplevel)) =
                        state.xdg_toplevels.iter().find_map(|(_, (xid, tl))| {
                            (state.xdg_surface_to_wl_surface.get(xid) == Some(&sid))
                                .then(|| (*xid, tl.clone()))
                        })
                        && state.surfaces_with_initial_configure.insert(sid)
                    {
                        if let Some(decor) =
                            state.toplevel_decorations.get(&toplevel.id().protocol_id())
                        {
                            decor.configure(outer_decor::Mode::ServerSide);
                        }
                        toplevel.configure(0, 0, Vec::new());
                        let serial = state.next_serial();
                        if let Some(xdg_surf) = state.xdg_surfaces.get(&xdg_sid) {
                            xdg_surf.configure(serial);
                        }
                        if let Some(rec) = state.snapshot.lock().unwrap().toplevels.get_mut(&sid) {
                            rec.configured = true;
                        }
                    }

                    if let Some((xdg_sid, popup)) =
                        state.xdg_popups.iter().find_map(|(_, (xid, pop))| {
                            (state.xdg_surface_to_wl_surface.get(xid) == Some(&sid))
                                .then(|| (*xid, pop.clone()))
                        })
                        && state.surfaces_with_initial_configure.insert(sid)
                    {
                        popup.configure(0, 0, 100, 100);
                        let serial = state.next_serial();
                        if let Some(xdg_surf) = state.xdg_surfaces.get(&xdg_sid) {
                            xdg_surf.configure(serial);
                        }
                    }

                    if let Some(input_region) = state.pending_input_regions.remove(&sid) {
                        state
                            .snapshot
                            .lock()
                            .unwrap()
                            .committed_input_regions
                            .insert(sid, input_region);
                    }
                    if let Some(opaque_region) = state.pending_opaque_regions.remove(&sid) {
                        state
                            .snapshot
                            .lock()
                            .unwrap()
                            .committed_opaque_regions
                            .insert(sid, opaque_region);
                    }

                    if let Some(Some(buf_data)) = state.pending_surface_buffers.get(&sid).cloned() {
                        let byte_len =
                            (buf_data.stride.max(0) as usize) * (buf_data.height.max(0) as usize);
                        let mut pixels = vec![0u8; byte_len];
                        if byte_len > 0
                            && buf_data
                                .file
                                .read_exact_at(&mut pixels, buf_data.offset)
                                .is_ok()
                        {
                            state.snapshot.lock().unwrap().committed_buffers.insert(
                                sid,
                                CapturedBuffer {
                                    width: buf_data.width,
                                    height: buf_data.height,
                                    stride: buf_data.stride,
                                    format: buf_data.format,
                                    pixels,
                                },
                            );
                        }
                    }
                },
                outer_surface::Request::Destroy => {
                    state
                        .snapshot
                        .lock()
                        .unwrap()
                        .events
                        .push(OuterEvent::SurfaceDestroy(sid));
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<smithay::reexports::wayland_server::protocol::wl_callback::WlCallback, ()>
        for OuterServerState
    {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &smithay::reexports::wayland_server::protocol::wl_callback::WlCallback,
            _request: <smithay::reexports::wayland_server::protocol::wl_callback::WlCallback as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterWlSubcompositor, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlSubcompositor>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterWlSubcompositor, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlSubcompositor,
            request: outer_subcomp::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_subcomp::Request::GetSubsurface { id, .. } = request {
                data_init.init(id, ());
            }
        }
    }

    impl ServerDispatch<OuterWlSubsurface, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlSubsurface,
            _request: outer_subsurface::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterXdgWmBase, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterXdgWmBase>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterXdgWmBase, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterXdgWmBase,
            request: outer_xdg_wm_base::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_xdg_wm_base::Request::CreatePositioner { id } => {
                    data_init.init(id, ());
                },
                outer_xdg_wm_base::Request::GetXdgSurface { id, surface } => {
                    let wl_sid = surface.id().protocol_id();
                    let xdg_surf = data_init.init(id, wl_sid);
                    let xid = xdg_surf.id().protocol_id();
                    state.xdg_surface_to_wl_surface.insert(xid, wl_sid);
                    state.xdg_surfaces.insert(xid, xdg_surf);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterXdgPositioner, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterXdgPositioner,
            _request: <OuterXdgPositioner as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl ServerDispatch<OuterXdgSurface, u32> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterXdgSurface,
            request: outer_xdg_surface::Request,
            &wl_sid: &u32,
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            let xid = resource.id().protocol_id();
            match request {
                outer_xdg_surface::Request::GetToplevel { id } => {
                    let tl = data_init.init(id, wl_sid);
                    let tl_id = tl.id().protocol_id();
                    state.xdg_toplevels.insert(tl_id, (xid, tl));
                    state.xdg_toplevel_to_wl_surface.insert(tl_id, wl_sid);
                    let mut snap = state.snapshot.lock().unwrap();
                    snap.toplevel_creation_order.push(wl_sid);
                    snap.toplevels.insert(
                        wl_sid,
                        ToplevelRecord {
                            surface_id: wl_sid,
                            ..ToplevelRecord::default()
                        },
                    );
                },
                outer_xdg_surface::Request::GetPopup { id, .. } => {
                    let popup = data_init.init(id, wl_sid);
                    let pop_id = popup.id().protocol_id();
                    state.xdg_popups.insert(pop_id, (xid, popup));
                    state.snapshot.lock().unwrap().popups.insert(wl_sid);
                },
                outer_xdg_surface::Request::Destroy => {
                    state.xdg_surfaces.remove(&xid);
                    state.xdg_surface_to_wl_surface.remove(&xid);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterXdgToplevel, u32> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterXdgToplevel,
            request: outer_xdg_toplevel::Request,
            &wl_sid: &u32,
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            let mut snap = state.snapshot.lock().unwrap();
            match request {
                outer_xdg_toplevel::Request::SetParent { parent } => {
                    let parent_wl_sid = parent.and_then(|parent_tl| {
                        state
                            .xdg_toplevel_to_wl_surface
                            .get(&parent_tl.id().protocol_id())
                            .copied()
                    });
                    if let Some(rec) = snap.toplevels.get_mut(&wl_sid) {
                        rec.parent_surface_id = parent_wl_sid;
                    }
                },
                outer_xdg_toplevel::Request::SetTitle { title } => {
                    if let Some(rec) = snap.toplevels.get_mut(&wl_sid) {
                        rec.title = title;
                    }
                },
                outer_xdg_toplevel::Request::SetAppId { app_id } => {
                    if let Some(rec) = snap.toplevels.get_mut(&wl_sid) {
                        rec.app_id = app_id;
                    }
                },
                outer_xdg_toplevel::Request::SetMinSize { width, height } => {
                    if let Some(rec) = snap.toplevels.get_mut(&wl_sid) {
                        rec.min_size = Some((width, height));
                    }
                },
                outer_xdg_toplevel::Request::SetMaxSize { width, height } => {
                    if let Some(rec) = snap.toplevels.get_mut(&wl_sid) {
                        rec.max_size = Some((width, height));
                    }
                },
                outer_xdg_toplevel::Request::SetMaximized => {
                    if let Some(rec) = snap.toplevels.get_mut(&wl_sid) {
                        rec.maximized = true;
                    }
                },
                outer_xdg_toplevel::Request::UnsetMaximized => {
                    if let Some(rec) = snap.toplevels.get_mut(&wl_sid) {
                        rec.maximized = false;
                    }
                },
                outer_xdg_toplevel::Request::SetFullscreen { .. } => {
                    if let Some(rec) = snap.toplevels.get_mut(&wl_sid) {
                        rec.fullscreen = true;
                    }
                },
                outer_xdg_toplevel::Request::UnsetFullscreen => {
                    if let Some(rec) = snap.toplevels.get_mut(&wl_sid) {
                        rec.fullscreen = false;
                    }
                },
                outer_xdg_toplevel::Request::Destroy => {
                    if state.xdg_dialogs.contains(&wl_sid) {
                        snap.dialog_destroyed_after_toplevel += 1;
                    }
                    snap.role_destroy_order.push((wl_sid, false));
                    drop(snap);
                    let tl_id = resource.id().protocol_id();
                    state.xdg_toplevels.remove(&tl_id);
                    state.xdg_toplevel_to_wl_surface.remove(&tl_id);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterXdgPopup, u32> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterXdgPopup,
            request: outer_xdg_popup::Request,
            wl_sid: &u32,
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_xdg_popup::Request::Destroy = request {
                state.xdg_popups.remove(&resource.id().protocol_id());
                let mut snap = state.snapshot.lock().unwrap();
                snap.popups.remove(wl_sid);
                snap.role_destroy_order.push((*wl_sid, true));
            }
        }
    }

    impl GlobalDispatch<OuterDecorMgr, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterDecorMgr>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterDecorMgr, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterDecorMgr,
            request: outer_decor_mgr::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_decor_mgr::Request::GetToplevelDecoration { id, toplevel } = request {
                let tl_id = toplevel.id().protocol_id();
                let decor = data_init.init(id, tl_id);
                state.toplevel_decorations.insert(tl_id, decor);
            }
        }
    }

    impl ServerDispatch<OuterDecor, u32> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterDecor,
            request: outer_decor::Request,
            tl_id: &u32,
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_decor::Request::Destroy = request {
                state.toplevel_decorations.remove(tl_id);
            }
        }
    }

    impl GlobalDispatch<OuterXdgWmDialog, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterXdgWmDialog>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterXdgWmDialog, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterXdgWmDialog,
            request: outer_xdg_wm_dialog::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_xdg_wm_dialog::Request::GetXdgDialog { id, toplevel } => {
                    let Some(&wl_sid) = state
                        .xdg_toplevel_to_wl_surface
                        .get(&toplevel.id().protocol_id())
                    else {
                        return;
                    };
                    if !state.xdg_dialogs.insert(wl_sid) {
                        resource.post_error(
                            outer_xdg_wm_dialog::Error::AlreadyUsed,
                            "xdg_toplevel already has an xdg_dialog_v1",
                        );
                        return;
                    }
                    data_init.init(id, wl_sid);
                    if let Some(rec) = state.snapshot.lock().unwrap().toplevels.get_mut(&wl_sid) {
                        rec.dialog_hint = DialogHint::Dialog;
                    }
                },
                outer_xdg_wm_dialog::Request::Destroy if !state.xdg_dialogs.is_empty() => {
                    state
                        .snapshot
                        .lock()
                        .unwrap()
                        .dialog_destroyed_after_manager += 1;
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterXdgDialog, u32> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterXdgDialog,
            request: outer_xdg_dialog::Request,
            &wl_sid: &u32,
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_xdg_dialog::Request::SetModal => {
                    if let Some(rec) = state.snapshot.lock().unwrap().toplevels.get_mut(&wl_sid) {
                        rec.dialog_hint = DialogHint::Modal;
                    }
                },
                outer_xdg_dialog::Request::UnsetModal => {
                    if let Some(rec) = state.snapshot.lock().unwrap().toplevels.get_mut(&wl_sid) {
                        rec.dialog_hint = DialogHint::Dialog;
                    }
                },
                outer_xdg_dialog::Request::Destroy => {
                    state.xdg_dialogs.remove(&wl_sid);
                    if let Some(rec) = state.snapshot.lock().unwrap().toplevels.get_mut(&wl_sid) {
                        rec.dialog_hint = DialogHint::None;
                    }
                },
                _ => {},
            }
        }
    }

    impl GlobalDispatch<OuterWlDataDeviceManager, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlDataDeviceManager>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterWlDataDeviceManager, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            client: &ServerClient,
            _resource: &OuterWlDataDeviceManager,
            request: outer_ddm::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_ddm::Request::CreateDataSource { id } => {
                    let src = data_init.init(id, ());
                    state
                        .data_sources
                        .insert(src.id().protocol_id(), Vec::new());
                },
                outer_ddm::Request::GetDataDevice { id, .. } => {
                    let dev = data_init.init(id, ());
                    state.data_devices.push((client.clone(), dev));
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterWlDataSource, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterWlDataSource,
            request: outer_ds::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_ds::Request::Offer { mime_type } => {
                    state
                        .data_sources
                        .entry(resource.id().protocol_id())
                        .or_default()
                        .push(mime_type);
                },
                outer_ds::Request::Destroy => {
                    state.data_sources.remove(&resource.id().protocol_id());
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterWlDataOffer, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlDataOffer,
            _request: <OuterWlDataOffer as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl ServerDispatch<OuterWlDataDevice, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlDataDevice,
            request: outer_dd::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_dd::Request::SetSelection {
                source: Some(source),
                ..
            } = request
                && let Some(mimes) = state.data_sources.get(&source.id().protocol_id())
            {
                state
                    .snapshot
                    .lock()
                    .unwrap()
                    .clipboard_selections
                    .push(mimes.clone());
            }
        }
    }

    impl GlobalDispatch<OuterPsMgr, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterPsMgr>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterPsMgr, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterPsMgr,
            request: outer_ps_mgr::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_ps_mgr::Request::CreateSource { id } => {
                    let src = data_init.init(id, ());
                    state
                        .primary_sources
                        .insert(src.id().protocol_id(), Vec::new());
                },
                outer_ps_mgr::Request::GetDevice { id, .. } => {
                    data_init.init(id, ());
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterPsSrc, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterPsSrc,
            request: outer_ps_src::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_ps_src::Request::Offer { mime_type } => {
                    state
                        .primary_sources
                        .entry(resource.id().protocol_id())
                        .or_default()
                        .push(mime_type);
                },
                outer_ps_src::Request::Destroy => {
                    state.primary_sources.remove(&resource.id().protocol_id());
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterPsDev, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterPsDev,
            request: outer_ps_dev::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_ps_dev::Request::SetSelection {
                source: Some(source),
                ..
            } = request
                && let Some(mimes) = state.primary_sources.get(&source.id().protocol_id())
            {
                state
                    .snapshot
                    .lock()
                    .unwrap()
                    .primary_selections
                    .push(mimes.clone());
            }
        }
    }

    impl GlobalDispatch<OuterWlSeat, ()> for OuterServerState {
        fn bind(
            state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlSeat>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            let seat = data_init.init(resource, ());
            seat.name("outer-seat".to_string());
            let caps = if state.advertise_keyboard_and_primary {
                outer_seat::Capability::Keyboard
            } else {
                outer_seat::Capability::empty()
            };
            seat.capabilities(caps);
        }
    }

    impl ServerDispatch<OuterWlSeat, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlSeat,
            request: outer_seat::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_seat::Request::GetKeyboard { id } = request {
                data_init.init(id, ());
            }
        }
    }

    impl ServerDispatch<OuterWlKeyboard, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlKeyboard,
            _request: <OuterWlKeyboard as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterWlOutput, ()> for OuterServerState {
        fn bind(
            state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlOutput>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            let out = data_init.init(resource, ());
            out.geometry(
                0,
                0,
                320,
                180,
                outer_output::Subpixel::Unknown,
                state.output_cfg.make.to_string(),
                "MockMonitor".to_string(),
                outer_output::Transform::Normal,
            );
            out.mode(
                outer_output::Mode::Current | outer_output::Mode::Preferred,
                state.output_cfg.width,
                state.output_cfg.height,
                60_000,
            );
            out.scale(1);
            out.done();
        }
    }

    impl ServerDispatch<OuterWlOutput, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlOutput,
            _request: outer_output::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterKsiManager, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterKsiManager>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterKsiManager, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterKsiManager,
            request: outer_ksi_mgr::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_ksi_mgr::Request::InhibitShortcuts { id, surface, seat } => {
                    let pair = (surface.id().protocol_id(), seat.id().protocol_id());
                    let inh = data_init.init(id, pair);
                    inh.active();
                    let mut snap = state.snapshot.lock().unwrap();
                    snap.active_inhibitors.push(pair);
                    snap.events.push(OuterEvent::InhibitCreate {
                        surface_id: pair.0,
                        seat_id: pair.1,
                    });
                },
                outer_ksi_mgr::Request::Destroy => {
                    state
                        .snapshot
                        .lock()
                        .unwrap()
                        .events
                        .push(OuterEvent::KsiManagerDestroy);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterKsi, (u32, u32)> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterKsi,
            request: outer_ksi::Request,
            &pair: &(u32, u32),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_ksi::Request::Destroy = request {
                let mut snap = state.snapshot.lock().unwrap();
                if let Some(pos) = snap.active_inhibitors.iter().position(|p| *p == pair) {
                    snap.active_inhibitors.remove(pos);
                }
                snap.events.push(OuterEvent::InhibitDestroy {
                    surface_id: pair.0,
                    seat_id: pair.1,
                });
            }
        }
    }

    impl GlobalDispatch<OuterWlFixes, ()> for OuterServerState {
        fn bind(
            state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlFixes>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            let fixes = data_init.init(resource, ());
            state
                .snapshot
                .lock()
                .unwrap()
                .events
                .push(OuterEvent::FixesBind(fixes.version()));
        }
    }

    impl ServerDispatch<OuterWlFixes, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlFixes,
            request: outer_fixes::Request,
            _data: &(),
            dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_fixes::Request::DestroyRegistry { registry } => {
                    state
                        .snapshot
                        .lock()
                        .unwrap()
                        .events
                        .push(OuterEvent::FixesDestroyRegistry(
                            registry.id().protocol_id(),
                        ));
                    let _ = dh.backend_handle().destroy_object::<Self>(&registry.id());
                },
                outer_fixes::Request::Destroy => {
                    state
                        .snapshot
                        .lock()
                        .unwrap()
                        .events
                        .push(OuterEvent::FixesDestroy);
                },
                _ => {},
            }
        }
    }

    struct MockOuterServer {
        socket_path: PathBuf,
        stop: Arc<AtomicBool>,
        snapshot: Arc<Mutex<OuterSnapshot>>,
        cmd_tx: mpsc::Sender<MockOuterCommand>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockOuterServer {
        fn start(socket_path: PathBuf, output_cfg: OutputConfig, pad_globals: usize) -> Self {
            Self::start_with_options(
                socket_path,
                MockOuterOptions {
                    output_cfg,
                    pad_globals,
                    initial_outputs: 1,
                    advertise_keyboard_and_primary: false,
                },
            )
        }

        fn start_with_options(socket_path: PathBuf, opts: MockOuterOptions) -> Self {
            let _ = fs::remove_file(&socket_path);
            let listener = UnixListener::bind(&socket_path).unwrap();
            listener.set_nonblocking(true).unwrap();

            let stop = Arc::new(AtomicBool::new(false));
            let snapshot = Arc::new(Mutex::new(OuterSnapshot::default()));
            let (cmd_tx, cmd_rx) = mpsc::channel::<MockOuterCommand>();
            let stop_bg = Arc::clone(&stop);
            let snap_bg = Arc::clone(&snapshot);

            let handle = thread::spawn(move || {
                let mut display: Display<OuterServerState> = Display::new().unwrap();
                let mut dh = display.handle();
                dh.create_global::<OuterServerState, OuterWlShm, _>(1, ());
                dh.create_global::<OuterServerState, OuterWlCompositor, _>(6, ());
                dh.create_global::<OuterServerState, OuterWlSubcompositor, _>(1, ());
                dh.create_global::<OuterServerState, OuterXdgWmBase, _>(5, ());
                dh.create_global::<OuterServerState, OuterXdgWmDialog, _>(1, ());
                dh.create_global::<OuterServerState, OuterDecorMgr, _>(1, ());
                dh.create_global::<OuterServerState, OuterWlDataDeviceManager, _>(3, ());
                if opts.advertise_keyboard_and_primary {
                    dh.create_global::<OuterServerState, OuterPsMgr, _>(1, ());
                }
                dh.create_global::<OuterServerState, OuterWlSeat, _>(7, ());
                dh.create_global::<OuterServerState, OuterKsiManager, _>(1, ());
                dh.create_global::<OuterServerState, OuterWlFixes, _>(1, ());
                // Optionally create + disable dummy globals before creating
                // `wl_output` so server #2 gets a distinct `wl_output` global
                // name from server #1 (exercising stale-output pruning!).
                for _ in 0..opts.pad_globals {
                    let dummy = dh.create_global::<OuterServerState, OuterWlOutput, _>(4, ());
                    dh.disable_global::<OuterServerState>(dummy);
                }
                for _ in 0..opts.initial_outputs {
                    dh.create_global::<OuterServerState, OuterWlOutput, _>(4, ());
                }

                let mut state = OuterServerState::new(
                    opts.output_cfg,
                    opts.advertise_keyboard_and_primary,
                    snap_bg,
                );
                let mut clients = Vec::new();

                while !stop_bg.load(Ordering::Acquire) {
                    while let Ok((stream, _)) = listener.accept() {
                        if let Ok(client) = dh.insert_client(stream, Arc::new(DummyClientData)) {
                            clients.push(client);
                        }
                    }
                    while let Ok(cmd) = cmd_rx.try_recv() {
                        match cmd {
                            MockOuterCommand::AddOutputs(count) => {
                                for _ in 0..count {
                                    dh.create_global::<OuterServerState, OuterWlOutput, _>(4, ());
                                }
                            },
                            MockOuterCommand::SendClipboardOffer(mimes) => {
                                for (client, dev) in &state.data_devices {
                                    if let Ok(offer) = client
                                        .create_resource::<OuterWlDataOffer, _, OuterServerState>(
                                            &dh,
                                            dev.version(),
                                            (),
                                        )
                                    {
                                        dev.data_offer(&offer);
                                        for mime in &mimes {
                                            offer.offer(mime.clone());
                                        }
                                        dev.selection(Some(&offer));
                                    }
                                }
                            },
                            MockOuterCommand::SetHoldFrameCallbacks(hold) => {
                                state.hold_frame_callbacks = hold;
                            },
                        }
                    }
                    let _ = display.dispatch_clients(&mut state);
                    if !state.hold_frame_callbacks {
                        for cb in state.pending_frame_callbacks.drain(..) {
                            cb.done(1);
                        }
                    }
                    let _ = display.flush_clients();
                    thread::sleep(Duration::from_millis(2));
                }
                // One final drain to capture any teardown requests flushed
                // right before stop.
                let _ = display.dispatch_clients(&mut state);
                let _ = display.flush_clients();
                drop(clients);
                drop(display);
                drop(listener);
            });

            Self {
                socket_path,
                stop,
                snapshot,
                cmd_tx,
                handle: Some(handle),
            }
        }

        fn send_cmd(&self, cmd: MockOuterCommand) {
            self.cmd_tx.send(cmd).unwrap();
        }

        fn shutdown(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(handle) = self.handle.take() {
                if std::thread::panicking() {
                    let _ = handle.join();
                } else {
                    handle.join().unwrap();
                }
            }
            let _ = fs::remove_file(&self.socket_path);
        }
    }

    impl Drop for MockOuterServer {
        fn drop(&mut self) {
            self.shutdown();
        }
    }

    #[derive(Default)]
    struct InnerMockClient {
        compositor: Option<InnerWlCompositor>,
        shm: Option<InnerWlShm>,
        seat: Option<InnerWlSeat>,
        grab_mgr: Option<InnerGrabMgr>,
    }

    impl ClientDispatch<wl_registry::WlRegistry, ()> for InnerMockClient {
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
                    "wl_shm" => {
                        state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "wl_seat" => {
                        state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                    },
                    "zwp_xwayland_keyboard_grab_manager_v1" => {
                        state.grab_mgr = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl ClientDispatch<InnerWlCompositor, ()> for InnerMockClient {
        fn event(
            _state: &mut Self,
            _proxy: &InnerWlCompositor,
            _event: <InnerWlCompositor as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl ClientDispatch<InnerWlShm, ()> for InnerMockClient {
        fn event(
            _state: &mut Self,
            _proxy: &InnerWlShm,
            _event: <InnerWlShm as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl ClientDispatch<InnerWlShmPool, ()> for InnerMockClient {
        fn event(
            _state: &mut Self,
            _proxy: &InnerWlShmPool,
            _event: <InnerWlShmPool as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl ClientDispatch<InnerWlBuffer, ()> for InnerMockClient {
        fn event(
            _state: &mut Self,
            _proxy: &InnerWlBuffer,
            _event: <InnerWlBuffer as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl ClientDispatch<InnerWlSurface, ()> for InnerMockClient {
        fn event(
            _state: &mut Self,
            _proxy: &InnerWlSurface,
            _event: <InnerWlSurface as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl ClientDispatch<InnerWlSeat, ()> for InnerMockClient {
        fn event(
            _state: &mut Self,
            _proxy: &InnerWlSeat,
            _event: <InnerWlSeat as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl ClientDispatch<InnerGrabMgr, ()> for InnerMockClient {
        fn event(
            _state: &mut Self,
            _proxy: &InnerGrabMgr,
            _event: <InnerGrabMgr as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl ClientDispatch<InnerGrab, ()> for InnerMockClient {
        fn event(
            _state: &mut Self,
            _proxy: &InnerGrab,
            _event: <InnerGrab as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl ClientDispatch<wl_callback::WlCallback, Arc<AtomicBool>> for InnerMockClient {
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

    fn create_shm_memfd(bytes: &[u8]) -> OwnedFd {
        let fd = memfd::memfd_create(c"wprs-test-shm", memfd::MFdFlags::MFD_CLOEXEC).unwrap();
        let mut file = File::from(fd);
        file.write_all(bytes).unwrap();
        file.into()
    }

    fn fast_reconnect_config(socket_path: &Path, auto_reconnect: bool) -> OuterReconnectConfig {
        let mut cfg =
            OuterReconnectConfig::for_socket_path(socket_path.to_path_buf(), auto_reconnect);
        cfg.initial_backoff = Duration::from_millis(20);
        cfg.max_backoff = Duration::from_millis(80);
        cfg.stability_window = Duration::from_millis(200);
        cfg
    }

    fn register_inner_display(
        event_loop: &EventLoop<'static, WprsState>,
        mut display: Display<WprsState>,
        state: &mut WprsState,
    ) {
        let token = event_loop
            .handle()
            .insert_source(
                Generic::new(
                    display.backend().poll_fd().try_clone_to_owned().unwrap(),
                    Interest::READ,
                    Mode::Level,
                ),
                move |_, _, state| {
                    display.dispatch_clients(state).unwrap();
                    Ok(PostAction::Continue)
                },
            )
            .unwrap();
        state.registration_tokens.push(token);
    }

    fn pump_until(
        event_loop: &mut EventLoop<'static, WprsState>,
        state: &mut WprsState,
        timeout: Duration,
        mut pred: impl FnMut(&WprsState) -> bool,
    ) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            event_loop
                .dispatch(Some(Duration::from_millis(10)), state)
                .unwrap();
            let _ = state.dh.flush_clients();
            if pred(state) {
                return true;
            }
        }
        pred(state)
    }

    #[test]
    fn test_outer_startup_wait_detached_commit_frame_callback_and_auto_connect_wire() {
        let tmp = TempSocketDir::new("startup-wait");
        let sock_path = tmp.socket_path("outer-wayland-0");

        let mut event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
        let inner_display: Display<WprsState> = Display::new().unwrap();
        let mut state = WprsState::new_detached_for_test(
            inner_display.handle(),
            event_loop.handle(),
            DecorationBehavior::Auto,
        )
        .unwrap();

        let (inner_srv, inner_cli) = UnixStream::pair().unwrap();
        let _inner_client_handle = inner_display
            .handle()
            .insert_client(inner_srv, Arc::new(TestXWaylandClientData::default()))
            .unwrap();
        register_inner_display(&event_loop, inner_display, &mut state);

        // Start reconnect driver BEFORE any outer server exists.
        state.start_outer_wayland_reconnect(
            fast_reconnect_config(&sock_path, true),
            Some(event_loop.get_signal()),
        );

        let inner_conn = Connection::from_socket(inner_cli).unwrap();
        let mut inner_queue: EventQueue<InnerMockClient> = inner_conn.new_event_queue();
        let inner_qh = inner_queue.handle();
        let _reg = inner_conn.display().get_registry(&inner_qh, ());
        let mut inner_data = InnerMockClient::default();
        let sync_done = Arc::new(AtomicBool::new(false));
        let _sync = inner_conn.display().sync(&inner_qh, Arc::clone(&sync_done));
        inner_conn.flush().unwrap();

        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |state| {
                if let Some(guard) = inner_conn.prepare_read() {
                    let _ = guard.read();
                }
                inner_queue.dispatch_pending(&mut inner_data).unwrap();
                sync_done.load(Ordering::Acquire) && state.outer_reconnect_attempts() >= 1
            }
        ));
        assert!(state.outer.is_none());

        // Inner client commits a 4x4 buffer with a frame callback while detached.
        let inner_surf = inner_data
            .compositor
            .as_ref()
            .unwrap()
            .create_surface(&inner_qh, ());
        let pixels: Vec<u8> = (0u8..64u8).map(|i| i.wrapping_mul(7)).collect();
        let shm_fd = create_shm_memfd(&pixels);
        let pool = inner_data
            .shm
            .as_ref()
            .unwrap()
            .create_pool(shm_fd.as_fd(), 64, &inner_qh, ());
        let buf = pool.create_buffer(0, 4, 4, 16, inner_shm::Format::Argb8888, &inner_qh, ());
        let frame_done = Arc::new(AtomicBool::new(false));
        let _frame_cb = inner_surf.frame(&inner_qh, Arc::clone(&frame_done));
        inner_surf.attach(Some(&buf), 0, 0);
        inner_surf.damage_buffer(0, 0, 4, 4);
        inner_surf.commit();
        inner_conn.flush().unwrap();

        // Frame callback MUST fire immediately while detached, and RetainedBuffer holds exact pixels.
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |state| {
                if let Some(guard) = inner_conn.prepare_read() {
                    let _ = guard.read();
                }
                inner_queue.dispatch_pending(&mut inner_data).unwrap();
                frame_done.load(Ordering::Acquire)
                    && state.surfaces.values().any(|s| {
                        s.retained_buffer
                            .as_ref()
                            .is_some_and(|r| r.pixels == pixels)
                    })
            }
        ));

        // Now start outer Wayland server on `sock_path`: WprsState connects automatically.
        let mut server = MockOuterServer::start(
            sock_path,
            OutputConfig {
                width: 1280,
                height: 720,
                make: "Server1",
            },
            0,
        );
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(5),
            |state| state.outer.is_some()
                && state.connected_outer_sessions() == 1
                && !state.compositor_state.outputs.is_empty()
        ));

        // Inner Display remained alive across startup wait + connect.
        let sync2 = Arc::new(AtomicBool::new(false));
        let _cb2 = inner_conn.display().sync(&inner_qh, Arc::clone(&sync2));
        inner_conn.flush().unwrap();
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |_| {
                if let Some(guard) = inner_conn.prepare_read() {
                    let _ = guard.read();
                }
                inner_queue.dispatch_pending(&mut inner_data).unwrap();
                sync2.load(Ordering::Acquire)
            }
        ));

        drop(state);
        drop(event_loop);
        server.shutdown();
    }

    #[test]
    fn test_outer_fail_fast_when_auto_reconnect_disabled_wire() {
        let tmp = TempSocketDir::new("fail-fast");
        let missing_sock = tmp.socket_path("never-exists");

        // Subcase A: Startup connect failure with `auto_reconnect = false` stops loop promptly.
        {
            let mut event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
            let inner_display: Display<WprsState> = Display::new().unwrap();
            let mut state = WprsState::new_detached_for_test(
                inner_display.handle(),
                event_loop.handle(),
                DecorationBehavior::Auto,
            )
            .unwrap();
            state.start_outer_wayland_reconnect(
                fast_reconnect_config(&missing_sock, false),
                Some(event_loop.get_signal()),
            );
            event_loop
                .run(Some(Duration::from_millis(20)), &mut state, |_| {})
                .unwrap();
            assert!(state.outer.is_none());
            assert!(state.is_outer_reconnect_stopped());
            assert!(state.take_outer_terminal_error().is_some());
        }

        // Subcase B: Live outer server drops while `auto_reconnect = false` -> clean loop exit with error.
        {
            let live_sock = tmp.socket_path("drop-once");
            let mut server = MockOuterServer::start(
                live_sock.clone(),
                OutputConfig {
                    width: 1024,
                    height: 768,
                    make: "Once",
                },
                0,
            );
            let mut event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
            let inner_display: Display<WprsState> = Display::new().unwrap();
            let mut state = WprsState::new_detached_for_test(
                inner_display.handle(),
                event_loop.handle(),
                DecorationBehavior::Auto,
            )
            .unwrap();
            let (conn, globals, queue) = connect_outer_wayland_path(&live_sock).unwrap();
            state
                .start_outer_wayland_connected(
                    conn,
                    globals,
                    queue,
                    fast_reconnect_config(&live_sock, false),
                    Some(event_loop.get_signal()),
                    BootTime::now(),
                )
                .unwrap();
            assert!(state.outer.is_some());

            // Shut down the server so the outer Wayland socket closes.
            server.shutdown();

            event_loop
                .run(Some(Duration::from_millis(20)), &mut state, |_| {})
                .unwrap();
            assert!(state.outer.is_none());
            assert!(state.is_outer_reconnect_stopped());
            assert!(state.take_outer_terminal_error().is_some());
        }
    }

    #[test]
    fn test_outer_disconnect_reconnect_raii_outputs_and_inhibitors_wire() {
        let tmp = TempSocketDir::new("mock-reconnect");
        let sock_path = tmp.socket_path("outer-wayland-0");
        let mut server1 = MockOuterServer::start(
            sock_path.clone(),
            OutputConfig {
                width: 1280,
                height: 720,
                make: "Server1",
            },
            0,
        );

        let mut event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
        let inner_display: Display<WprsState> = Display::new().unwrap();
        let mut state = WprsState::new_detached_for_test(
            inner_display.handle(),
            event_loop.handle(),
            DecorationBehavior::Auto,
        )
        .unwrap();

        let (inner_srv, inner_cli) = UnixStream::pair().unwrap();
        let inner_server_client = inner_display
            .handle()
            .insert_client(inner_srv, Arc::new(TestXWaylandClientData::default()))
            .unwrap();
        register_inner_display(&event_loop, inner_display, &mut state);

        state.start_outer_wayland_reconnect(
            fast_reconnect_config(&sock_path, true),
            Some(event_loop.get_signal()),
        );
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(5),
            |state| state.outer.is_some()
                && !state.compositor_state.outputs.is_empty()
                && state
                    .client_state()
                    .is_some_and(|cs| cs.seat_state.seats().next().is_some())
        ));
        let server1_output_ids: Vec<u32> = state.compositor_state.outputs.keys().copied().collect();
        assert_eq!(server1_output_ids.len(), 1);
        let output1_id = server1_output_ids[0];

        // Connect inner mock XWayland client, create surface + keyboard grab + commit buffer.
        let inner_conn = Connection::from_socket(inner_cli).unwrap();
        let mut inner_queue: EventQueue<InnerMockClient> = inner_conn.new_event_queue();
        let inner_qh = inner_queue.handle();
        let _reg = inner_conn.display().get_registry(&inner_qh, ());
        let mut inner_data = InnerMockClient::default();
        let sync1 = Arc::new(AtomicBool::new(false));
        let _cb = inner_conn.display().sync(&inner_qh, Arc::clone(&sync1));
        inner_conn.flush().unwrap();
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |_| {
                if let Some(guard) = inner_conn.prepare_read() {
                    let _ = guard.read();
                }
                inner_queue.dispatch_pending(&mut inner_data).unwrap();
                sync1.load(Ordering::Acquire)
            }
        ));

        let inner_surf = inner_data
            .compositor
            .as_ref()
            .unwrap()
            .create_surface(&inner_qh, ());
        let _grab = inner_data.grab_mgr.as_ref().unwrap().grab_keyboard(
            &inner_surf,
            inner_data.seat.as_ref().unwrap(),
            &inner_qh,
            (),
        );
        let pattern_a = vec![0x33u8; 64];
        let fd_a = create_shm_memfd(&pattern_a);
        let pool_a = inner_data
            .shm
            .as_ref()
            .unwrap()
            .create_pool(fd_a.as_fd(), 64, &inner_qh, ());
        let buf_a = pool_a.create_buffer(0, 4, 4, 16, inner_shm::Format::Argb8888, &inner_qh, ());
        inner_surf.attach(Some(&buf_a), 0, 0);
        inner_surf.damage_buffer(0, 0, 4, 4);
        inner_surf.commit();
        inner_conn.flush().unwrap();

        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |state| state.keyboard_shortcuts_inhibit_bridge.live_grab_count() == 1
                && state.surfaces.values().any(|s| s.buffer.is_some())
        ));

        // Attach an outer surface + inhibitor for the inner surface on server #1.
        let comp_wl_surface: OuterWlSurface = inner_server_client
            .object_from_protocol_id(&state.dh, inner_surf.id().protocol_id())
            .unwrap();
        let comp_id = comp_wl_surface.id();
        {
            let outer = state.outer.as_ref().unwrap();
            let xws = state.surfaces.get_mut(&comp_id).unwrap();
            xws.update_local_surface(
                &comp_wl_surface,
                &outer.client_state.compositor_state,
                &outer.client_state.qh,
                &mut state.surface_bimap,
            )
            .unwrap();
        }
        state.materialize_keyboard_shortcuts_inhibitor_for_surface(&comp_id);
        let _ = state.client_state().unwrap().conn.flush();
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |_| !server1
                .snapshot
                .lock()
                .unwrap()
                .active_inhibitors
                .is_empty()
        ));

        // Drop server #1 abruptly: event loop stays alive, RetainedBuffer snapshots
        // `pattern_a`, cached output stays alive, and live inner grab survives!
        server1.shutdown();
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(5),
            |state| state.outer.is_none()
        ));
        assert!(state.compositor_state.outputs.contains_key(&output1_id));
        assert_eq!(state.keyboard_shortcuts_inhibit_bridge.live_grab_count(), 1);
        assert_eq!(
            state
                .keyboard_shortcuts_inhibit_bridge
                .outer_inhibitor_count(),
            0
        );
        assert_eq!(
            state
                .surfaces
                .get(&comp_id)
                .and_then(|s| s.retained_buffer.as_ref())
                .map(|r| r.pixels.as_slice()),
            Some(pattern_a.as_slice())
        );

        // Commit a new buffer while detached -> RetainedBuffer updates and frame callback fires.
        let pattern_b = vec![0x99u8; 64];
        let fd_b = create_shm_memfd(&pattern_b);
        let pool_b = inner_data
            .shm
            .as_ref()
            .unwrap()
            .create_pool(fd_b.as_fd(), 64, &inner_qh, ());
        let buf_b = pool_b.create_buffer(0, 4, 4, 16, inner_shm::Format::Argb8888, &inner_qh, ());
        let detached_frame = Arc::new(AtomicBool::new(false));
        let _cb_b = inner_surf.frame(&inner_qh, Arc::clone(&detached_frame));
        inner_surf.attach(Some(&buf_b), 0, 0);
        inner_surf.damage_buffer(0, 0, 4, 4);
        inner_surf.commit();
        inner_conn.flush().unwrap();
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |state| {
                if let Some(guard) = inner_conn.prepare_read() {
                    let _ = guard.read();
                }
                inner_queue.dispatch_pending(&mut inner_data).unwrap();
                detached_frame.load(Ordering::Acquire)
                    && state
                        .surfaces
                        .get(&comp_id)
                        .and_then(|s| s.retained_buffer.as_ref())
                        .is_some_and(|r| r.pixels == pattern_b)
            }
        ));

        // Start fresh server #2 with a DIFFERENT wl_output global ID (pad_globals = 3).
        let mut server2 = MockOuterServer::start(
            sock_path,
            OutputConfig {
                width: 1920,
                height: 1080,
                make: "Server2",
            },
            3,
        );
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(5),
            |state| state.outer.is_some()
                && state.connected_outer_sessions() == 2
                && !state.compositor_state.outputs.contains_key(&output1_id)
                && state.compositor_state.outputs.len() == 1
        ));

        // Map outer surface on server #2 -> inhibitor re-materializes and drop emits strict RAII teardown.
        {
            let outer = state.outer.as_ref().unwrap();
            let xws = state.surfaces.get_mut(&comp_id).unwrap();
            xws.update_local_surface(
                &comp_wl_surface,
                &outer.client_state.compositor_state,
                &outer.client_state.qh,
                &mut state.surface_bimap,
            )
            .unwrap();
        }
        let outer_surf_pid = state
            .surfaces
            .get(&comp_id)
            .unwrap()
            .wl_surface()
            .id()
            .protocol_id();
        let outer_reg_pid = state
            .client_state()
            .unwrap()
            .registry_state
            .registry()
            .id()
            .protocol_id();
        state.materialize_keyboard_shortcuts_inhibitor_for_surface(&comp_id);
        let _ = state.client_state().unwrap().conn.flush();
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |_| !server2
                .snapshot
                .lock()
                .unwrap()
                .active_inhibitors
                .is_empty()
        ));
        let (inh_sid, inh_seat_id) = server2.snapshot.lock().unwrap().active_inhibitors[0];
        assert_eq!(inh_sid, outer_surf_pid);

        // Drop WprsState cleanly and verify strict RAII order on server #2.
        server2.snapshot.lock().unwrap().events.clear();
        drop(state);
        drop(event_loop);
        thread::sleep(Duration::from_millis(30));
        server2.shutdown();

        let snap = server2.snapshot.lock().unwrap();
        let events = snap.events.clone();
        assert_eq!(
            snap.dialog_destroyed_after_toplevel, 0,
            "xdg_dialog_v1.destroy must strictly precede xdg_toplevel.destroy on teardown."
        );
        assert_eq!(
            snap.dialog_destroyed_after_manager, 0,
            "xdg_dialog_v1.destroy must strictly precede xdg_wm_dialog_v1.destroy on teardown."
        );
        drop(snap);
        let pos = |ev: OuterEvent| {
            events
                .iter()
                .position(|e| *e == ev)
                .unwrap_or_else(|| panic!("Missing {ev:?} in {events:?}"))
        };
        let inh_d = pos(OuterEvent::InhibitDestroy {
            surface_id: inh_sid,
            seat_id: inh_seat_id,
        });
        let surf_d = pos(OuterEvent::SurfaceDestroy(outer_surf_pid));
        let ksi_mgr_d = pos(OuterEvent::KsiManagerDestroy);
        let reg_d = pos(OuterEvent::FixesDestroyRegistry(outer_reg_pid));
        let fixes_d = pos(OuterEvent::FixesDestroy);
        assert!(
            inh_d < surf_d && surf_d < ksi_mgr_d && ksi_mgr_d < reg_d && reg_d < fixes_d,
            "Unexpected outer teardown order: {events:?}"
        );
    }

    fn intern_atom(conn: &RustConnection, name: &[u8]) -> u32 {
        conn.intern_atom(false, name).unwrap().reply().unwrap().atom
    }

    fn paint_x11_window(conn: &RustConnection, win: u32, w: u16, h: u16, rgb: u32) {
        // Keep `background_pixel` aligned with the painted color because this
        // test client has no `Expose` event loop; otherwise an Xwayland RandR
        // output-resize expose would reset the window to its initial color.
        conn.change_window_attributes(win, &ChangeWindowAttributesAux::new().background_pixel(rgb))
            .unwrap();
        let gc = conn.generate_id().unwrap();
        conn.create_gc(gc, win, &CreateGCAux::new().foreground(rgb))
            .unwrap();
        conn.poly_fill_rectangle(
            win,
            gc,
            &[X11Rect {
                x: 0,
                y: 0,
                width: w,
                height: h,
            }],
        )
        .unwrap();
        conn.free_gc(gc).unwrap();
        conn.flush().unwrap();
        let _ = conn.get_input_focus().unwrap().reply();
    }

    fn buffer_pixel_at(buf: &CapturedBuffer, x: i32, y: i32) -> Option<[u8; 4]> {
        if x < 0 || y < 0 || x >= buf.width || y >= buf.height || buf.stride < buf.width * 4 {
            return None;
        }
        let off = (y as usize) * (buf.stride as usize) + (x as usize) * 4;
        let px = buf.pixels.get(off..off + 4)?;
        Some([px[0], px[1], px[2], px[3]])
    }

    fn buffer_center_rgb(buf: &CapturedBuffer) -> Option<u32> {
        if buf.width <= 0 || buf.height <= 0 || buf.stride < buf.width * 4 {
            return None;
        }
        let y = (buf.height / 2) as usize;
        let x = (buf.width / 2) as usize;
        let off = y * (buf.stride as usize) + x * 4;
        let px = buf.pixels.get(off..off + 4)?;
        // ARGB8888 / XRGB8888 little-endian: [B, G, R, A/X].
        Some((u32::from(px[2]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[0]))
    }

    #[test]
    fn test_xwayland_real_windows_survive_outer_compositor_restart_wire() {
        let tmp = TempSocketDir::new("real-xwayland");
        let sock_path = tmp.socket_path("outer-wayland-0");
        let mut server1 = MockOuterServer::start(
            sock_path.clone(),
            OutputConfig {
                width: 1280,
                height: 720,
                make: "Server1",
            },
            0,
        );

        let mut event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
        let inner_display: Display<WprsState> = Display::new().unwrap();
        let (xwayland, xw_client) = match XWayland::spawn(
            &inner_display.handle(),
            None,
            [] as [(&OsStr, &OsStr); 0],
            [] as [&OsStr; 0],
            false,
            Stdio::null(),
            Stdio::null(),
            |_| {},
        ) {
            Ok(pair) => pair,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
            Err(err) => panic!("Failed to spawn Xwayland: {err}"),
        };

        let mut state = WprsState::new_detached_for_test(
            inner_display.handle(),
            event_loop.handle(),
            DecorationBehavior::Auto,
        )
        .unwrap();

        let ready_display: Arc<Mutex<Option<u32>>> = Arc::new(Mutex::new(None));
        let ready_cb = Arc::clone(&ready_display);
        let xw_token = event_loop
            .handle()
            .insert_source(xwayland, move |event, _, data| match event {
                XWaylandEvent::Ready {
                    x11_socket,
                    display_number,
                } => {
                    let wm = X11Wm::start_wm(
                        data.event_loop_handle.clone(),
                        &data.compositor_state.dh,
                        x11_socket,
                        xw_client.clone(),
                    )
                    .expect("Failed to attach X11Wm.");
                    data.compositor_state.xwm = Some(wm);
                    data.on_xwayland_ready(display_number);
                    *ready_cb.lock().unwrap() = Some(display_number);
                },
                XWaylandEvent::Error => {
                    let _ = data.compositor_state.xwm.take();
                },
            })
            .unwrap();
        state.registration_tokens.push(xw_token);
        register_inner_display(&event_loop, inner_display, &mut state);

        state.start_outer_wayland_reconnect(
            fast_reconnect_config(&sock_path, true),
            Some(event_loop.get_signal()),
        );

        assert!(
            pump_until(
                &mut event_loop,
                &mut state,
                Duration::from_secs(8),
                |state| {
                    ready_display.lock().unwrap().is_some()
                        && state.outer.is_some()
                        && !state.compositor_state.outputs.is_empty()
                        && state
                            .client_state()
                            .is_some_and(|cs| cs.seat_state.seats().next().is_some())
                }
            ),
            "Xwayland and initial outer Wayland connection did not become ready."
        );
        let output1_id = *state.compositor_state.outputs.keys().next().unwrap();
        let display_num = ready_display.lock().unwrap().unwrap();

        let (xconn, screen_num) =
            RustConnection::connect(Some(&format!(":{display_num}"))).unwrap();
        let screen = &xconn.setup().roots[screen_num];
        let root = screen.root;
        let depth = screen.root_depth;
        let visual = screen.root_visual;

        let atom_utf8 = intern_atom(&xconn, b"UTF8_STRING");
        let atom_net_wm_name = intern_atom(&xconn, b"_NET_WM_NAME");
        let atom_net_wm_state = intern_atom(&xconn, b"_NET_WM_STATE");
        let atom_net_wm_state_fullscreen = intern_atom(&xconn, b"_NET_WM_STATE_FULLSCREEN");
        let atom_net_wm_state_modal = intern_atom(&xconn, b"_NET_WM_STATE_MODAL");

        // Window 1: Toplevel with title, WM_CLASS, WM_NORMAL_HINTS min/max, painted 0x112233.
        let win1 = xconn.generate_id().unwrap();
        xconn
            .create_window(
                depth,
                win1,
                root,
                20,
                20,
                200,
                120,
                0,
                WindowClass::INPUT_OUTPUT,
                visual,
                &CreateWindowAux::new()
                    .background_pixel(0x0011_2233)
                    .event_mask(EventMask::EXPOSURE | EventMask::STRUCTURE_NOTIFY),
            )
            .unwrap();
        xconn
            .change_property8(
                PropMode::REPLACE,
                win1,
                AtomEnum::WM_NAME,
                AtomEnum::STRING,
                b"Editor Before Restart",
            )
            .unwrap();
        xconn
            .change_property8(
                PropMode::REPLACE,
                win1,
                atom_net_wm_name,
                atom_utf8,
                b"Editor Before Restart",
            )
            .unwrap();
        xconn
            .change_property8(
                PropMode::REPLACE,
                win1,
                AtomEnum::WM_CLASS,
                AtomEnum::STRING,
                b"editor\0Editor\0",
            )
            .unwrap();
        // WM_NORMAL_HINTS: flags = PMinSize (1<<4) | PMaxSize (1<<5) = 48.
        let mut normal_hints = [0u32; 18];
        normal_hints[0] = (1 << 4) | (1 << 5);
        normal_hints[5] = 100; // min_width
        normal_hints[6] = 80; // min_height
        normal_hints[7] = 800; // max_width
        normal_hints[8] = 600; // max_height
        xconn
            .change_property32(
                PropMode::REPLACE,
                win1,
                AtomEnum::WM_NORMAL_HINTS,
                AtomEnum::WM_SIZE_HINTS,
                &normal_hints,
            )
            .unwrap();
        xconn.map_window(win1).unwrap();
        xconn.flush().unwrap();

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server1.snapshot.lock().unwrap();
                snap.toplevels
                    .values()
                    .any(|t| t.title == "Editor Before Restart" && t.configured)
            }),
            "Window 1 did not appear on server #1."
        );
        paint_x11_window(&xconn, win1, 200, 120, 0x0011_2233);
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server1.snapshot.lock().unwrap();
                snap.toplevels.values().any(|t| {
                    t.title == "Editor Before Restart"
                        && snap
                            .committed_buffers
                            .get(&t.surface_id)
                            .and_then(buffer_center_rgb)
                            == Some(0x0011_2233)
                })
            }),
            "Window 1 initial pixels did not arrive on server #1."
        );

        // Attach a live keyboard grab for Window 1 to verify inhibitor re-materialization.
        let win1_comp_id = state
            .surfaces
            .iter()
            .find_map(|(id, s)| {
                s.x11_surface
                    .as_ref()
                    .is_some_and(|x| x.window_id() == win1)
                    .then(|| id.clone())
            })
            .expect("Window 1 must exist in WprsState::surfaces.");
        let (_grab_handle, _) = state
            .keyboard_shortcuts_inhibit_bridge
            .add_grab(win1_comp_id.clone());
        state.materialize_keyboard_shortcuts_inhibitor_for_surface(&win1_comp_id);
        let _ = state.client_state().unwrap().conn.flush();
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |_| !server1
                .snapshot
                .lock()
                .unwrap()
                .active_inhibitors
                .is_empty()
        ));

        // Window 2: Modal transient dialog toplevel (WM_TRANSIENT_FOR = win1),
        // painted 0x445566. We leave Window 2 completely IDLE across
        // disconnect/reconnect to verify parent-before-child ordering,
        // `xdg_toplevel.set_parent`, `xdg_dialog_v1` modal state, and idle
        // retained pixels all restore cleanly!
        let win2 = xconn.generate_id().unwrap();
        xconn
            .create_window(
                depth,
                win2,
                root,
                40,
                40,
                120,
                80,
                0,
                WindowClass::INPUT_OUTPUT,
                visual,
                &CreateWindowAux::new()
                    .background_pixel(0x0044_5566)
                    .event_mask(EventMask::EXPOSURE | EventMask::STRUCTURE_NOTIFY),
            )
            .unwrap();
        xconn
            .change_property8(
                PropMode::REPLACE,
                win2,
                AtomEnum::WM_NAME,
                AtomEnum::STRING,
                b"Modal Dialog",
            )
            .unwrap();
        xconn
            .change_property32(
                PropMode::REPLACE,
                win2,
                AtomEnum::WM_TRANSIENT_FOR,
                AtomEnum::WINDOW,
                &[win1],
            )
            .unwrap();
        xconn
            .change_property32(
                PropMode::REPLACE,
                win2,
                atom_net_wm_state,
                AtomEnum::ATOM,
                &[atom_net_wm_state_modal],
            )
            .unwrap();
        xconn.map_window(win2).unwrap();
        xconn.flush().unwrap();

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server1.snapshot.lock().unwrap();
                let Some(win1_sid) = snap
                    .toplevels
                    .values()
                    .find(|t| t.title == "Editor Before Restart")
                    .map(|t| t.surface_id)
                else {
                    return false;
                };
                snap.toplevels.values().any(|t| {
                    t.title == "Modal Dialog"
                        && t.configured
                        && t.parent_surface_id == Some(win1_sid)
                        && t.dialog_hint == DialogHint::Modal
                })
            }),
            "Window 2 modal transient dialog toplevel did not appear on server #1."
        );
        paint_x11_window(&xconn, win2, 120, 80, 0x0044_5566);
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server1.snapshot.lock().unwrap();
                snap.toplevels.values().any(|t| {
                    t.title == "Modal Dialog"
                        && snap
                            .committed_buffers
                            .get(&t.surface_id)
                            .and_then(buffer_center_rgb)
                            == Some(0x0044_5566)
                })
            }),
            "Window 2 initial pixels did not arrive on server #1."
        );

        // Window 3: Standalone toplevel that will be closed while detached.
        let win3 = xconn.generate_id().unwrap();
        xconn
            .create_window(
                depth,
                win3,
                root,
                60,
                60,
                100,
                80,
                0,
                WindowClass::INPUT_OUTPUT,
                visual,
                &CreateWindowAux::new().background_pixel(0x0077_8899),
            )
            .unwrap();
        xconn
            .change_property8(
                PropMode::REPLACE,
                win3,
                AtomEnum::WM_NAME,
                AtomEnum::STRING,
                b"Closed While Detached",
            )
            .unwrap();
        xconn.map_window(win3).unwrap();
        xconn.flush().unwrap();
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                server1
                    .snapshot
                    .lock()
                    .unwrap()
                    .toplevels
                    .values()
                    .any(|t| t.title == "Closed While Detached")
            }),
            "Window 3 did not appear on server #1."
        );

        // Kill server #1 (simulating `wprsd` crash/restart).
        server1.shutdown();
        assert!(
            pump_until(
                &mut event_loop,
                &mut state,
                Duration::from_secs(5),
                |state| { state.outer.is_none() }
            ),
            "WprsState did not detach after server #1 closed."
        );

        // Cached output stays alive while detached; live keyboard grab survives;
        // RetainedBuffer preserved pixels for both Window 1 and Window 2.
        assert!(state.compositor_state.outputs.contains_key(&output1_id));
        assert_eq!(state.keyboard_shortcuts_inhibit_bridge.live_grab_count(), 1);
        assert!(
            state
                .surfaces
                .get(&win1_comp_id)
                .and_then(|s| s.retained_buffer.as_ref())
                .is_some()
        );
        let win2_comp_id = state
            .surfaces
            .iter()
            .find_map(|(id, s)| {
                s.x11_surface
                    .as_ref()
                    .is_some_and(|x| x.window_id() == win2)
                    .then(|| id.clone())
            })
            .expect("Window 2 must remain in WprsState::surfaces while detached.");
        assert!(
            state
                .surfaces
                .get(&win2_comp_id)
                .and_then(|s| s.retained_buffer.as_ref())
                .is_some()
        );

        // While detached:
        // 1. Unmap and destroy Window 3.
        xconn.unmap_window(win3).unwrap();
        xconn.destroy_window(win3).unwrap();
        // 2. Rename Window 1, request fullscreen, and repaint Window 1 with 0xAABBCC.
        xconn
            .change_property8(
                PropMode::REPLACE,
                win1,
                AtomEnum::WM_NAME,
                AtomEnum::STRING,
                b"Editor Detached Edit",
            )
            .unwrap();
        xconn
            .change_property8(
                PropMode::REPLACE,
                win1,
                atom_net_wm_name,
                atom_utf8,
                b"Editor Detached Edit",
            )
            .unwrap();
        let fs_msg = ClientMessageEvent {
            response_type: x11rb::protocol::xproto::CLIENT_MESSAGE_EVENT,
            format: 32,
            sequence: 0,
            window: win1,
            type_: atom_net_wm_state,
            data: ClientMessageData::from([1u32, atom_net_wm_state_fullscreen, 0, 1, 0]),
        };
        xconn
            .send_event(
                false,
                root,
                EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY,
                fs_msg,
            )
            .unwrap();
        paint_x11_window(&xconn, win1, 200, 120, 0x00AA_BBCC);

        // Wait until detached unmap + repaint + fullscreen state are reflected in WprsState.
        assert!(
            pump_until(
                &mut event_loop,
                &mut state,
                Duration::from_secs(5),
                |state| {
                    let win3_gone = !state.surfaces.values().any(|s| {
                        s.x11_surface
                            .as_ref()
                            .is_some_and(|x| x.window_id() == win3)
                    });
                    let win1_updated = state.surfaces.get(&win1_comp_id).is_some_and(|s| {
                        let x11_ok = s.x11_surface.as_ref().is_some_and(|x| {
                            x.title() == "Editor Detached Edit" && x.is_fullscreen()
                        });
                        let px_ok = s.retained_buffer.as_ref().is_some_and(|r| {
                            buffer_center_rgb(&CapturedBuffer {
                                width: r.metadata.width,
                                height: r.metadata.height,
                                stride: r.metadata.stride,
                                format: outer_shm::Format::Xrgb8888,
                                pixels: r.pixels.clone(),
                            }) == Some(0x00AA_BBCC)
                        });
                        x11_ok && px_ok
                    });
                    win3_gone && win1_updated
                }
            ),
            "Detached X11 unmap/repaint/property updates were not processed."
        );

        // Start fresh outer server #2 on the SAME socket path with a distinct output ID.
        let mut server2 = MockOuterServer::start(
            sock_path,
            OutputConfig {
                width: 1920,
                height: 1080,
                make: "Server2",
            },
            4,
        );

        let rematerialized = pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(8),
            |state| {
                if state.outer.is_none()
                    || state.connected_outer_sessions() != 2
                    || state.compositor_state.outputs.contains_key(&output1_id)
                    || state.compositor_state.outputs.len() != 1
                {
                    return false;
                }
                let snap = server2.snapshot.lock().unwrap();
                let win1_rec = snap
                    .toplevels
                    .values()
                    .find(|t| t.title == "Editor Detached Edit");
                let win2_rec = snap.toplevels.values().find(|t| t.title == "Modal Dialog");
                let tl_ok = snap.toplevels.len() == 2
                    && win1_rec.is_some_and(|t| {
                        t.app_id == "Editor"
                            && t.min_size == Some((100, 80))
                            && t.max_size == Some((800, 600))
                            && t.fullscreen
                            && t.parent_surface_id.is_none()
                            && t.dialog_hint == DialogHint::None
                            && snap
                                .committed_buffers
                                .get(&t.surface_id)
                                .and_then(buffer_center_rgb)
                                == Some(0x00AA_BBCC)
                    });
                let dialog_ok = match (win1_rec, win2_rec) {
                    (Some(parent), Some(dialog)) => {
                        dialog.parent_surface_id == Some(parent.surface_id)
                            && dialog.dialog_hint == DialogHint::Modal
                            && snap
                                .committed_buffers
                                .get(&dialog.surface_id)
                                .and_then(buffer_center_rgb)
                                == Some(0x0044_5566)
                    },
                    _ => false,
                };
                let inh_ok = !snap.active_inhibitors.is_empty();
                tl_ok
                    && dialog_ok
                    && inh_ok
                    && state.surfaces.values().all(|s| !s.pending_frame_commit)
            },
        );
        if !rematerialized {
            let snap = server2.snapshot.lock().unwrap();
            let buffers: Vec<_> = snap
                .committed_buffers
                .iter()
                .map(|(k, b)| {
                    (
                        *k,
                        b.width,
                        b.height,
                        buffer_pixel_at(b, 10, 10),
                        buffer_center_rgb(b).map(|c| format!("{c:#08x}")),
                    )
                })
                .collect();
            panic!(
                "Surviving X11 windows, idle retained pixels, metadata, outputs, or inhibitors failed to re-materialize on server #2: outer={} sessions={} outputs={:?} toplevels={:?} buffers={buffers:?} inhibitors={:?}",
                state.outer.is_some(),
                state.connected_outer_sessions(),
                state.compositor_state.outputs.keys().collect::<Vec<_>>(),
                snap.toplevels,
                snap.active_inhibitors,
            );
        }

        // Verify parent materialized before child dialog, Window 1's inhibitor
        // targets Window 1's NEW outer wl_surface on server #2, and Window 3
        // did not re-materialize.
        {
            let snap = server2.snapshot.lock().unwrap();
            let win1_new_outer_sid = snap
                .toplevels
                .values()
                .find(|t| t.title == "Editor Detached Edit")
                .unwrap()
                .surface_id;
            let win2_new_outer_sid = snap
                .toplevels
                .values()
                .find(|t| t.title == "Modal Dialog")
                .unwrap()
                .surface_id;
            let win1_pos = snap
                .toplevel_creation_order
                .iter()
                .position(|&sid| sid == win1_new_outer_sid)
                .unwrap();
            let win2_pos = snap
                .toplevel_creation_order
                .iter()
                .position(|&sid| sid == win2_new_outer_sid)
                .unwrap();
            assert!(
                win1_pos < win2_pos,
                "Parent toplevel must re-materialize strictly before transient child dialog: {:?}",
                snap.toplevel_creation_order
            );
            assert!(
                snap.active_inhibitors
                    .iter()
                    .any(|(sid, _)| *sid == win1_new_outer_sid),
                "Expected inhibitor on Window 1's new outer surface {win1_new_outer_sid}: {:?}",
                snap.active_inhibitors
            );
            assert!(
                !snap
                    .toplevels
                    .values()
                    .any(|t| t.title == "Closed While Detached"),
                "Unmapped Window 3 must not be re-materialized."
            );
        }

        // Verify zero steady-state overhead: `retained_buffer` is cleared once re-materialized.
        assert!(
            state.surfaces.values().all(|s| s.retained_buffer.is_none()),
            "Retained buffers must be freed after re-materialization."
        );

        // Clean drop verifies strict RAII teardown order on server #2.
        let outer_reg_pid = state
            .client_state()
            .unwrap()
            .registry_state
            .registry()
            .id()
            .protocol_id();
        server2.snapshot.lock().unwrap().events.clear();
        drop(xconn);
        drop(state);
        drop(event_loop);
        thread::sleep(Duration::from_millis(30));
        server2.shutdown();

        let snap = server2.snapshot.lock().unwrap();
        let events = snap.events.clone();
        assert_eq!(
            snap.dialog_destroyed_after_toplevel, 0,
            "xdg_dialog_v1.destroy must strictly precede xdg_toplevel.destroy on teardown."
        );
        assert_eq!(
            snap.dialog_destroyed_after_manager, 0,
            "xdg_dialog_v1.destroy must strictly precede xdg_wm_dialog_v1.destroy on teardown."
        );
        drop(snap);
        let ksi_d = events
            .iter()
            .position(|e| *e == OuterEvent::KsiManagerDestroy)
            .expect("KsiManagerDestroy missing on server #2 drop.");
        let reg_d = events
            .iter()
            .position(|e| *e == OuterEvent::FixesDestroyRegistry(outer_reg_pid))
            .expect("FixesDestroyRegistry missing on server #2 drop.");
        let fixes_d = events
            .iter()
            .position(|e| *e == OuterEvent::FixesDestroy)
            .expect("FixesDestroy missing on server #2 drop.");
        assert!(
            ksi_d < reg_d && reg_d < fixes_d,
            "Unexpected server #2 teardown order: {events:?}"
        );
    }

    #[test]
    fn test_outer_reconnect_replays_regions_and_shaped_window_wire() {
        let tmp = TempSocketDir::new("shape-regions");
        let sock_path = tmp.socket_path("outer-wayland-0");
        let mut server1 = MockOuterServer::start(
            sock_path.clone(),
            OutputConfig {
                width: 1280,
                height: 720,
                make: "Server1",
            },
            0,
        );

        let mut event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
        let inner_display: Display<WprsState> = Display::new().unwrap();
        let (xwayland, xw_client) = match XWayland::spawn(
            &inner_display.handle(),
            None,
            [] as [(&OsStr, &OsStr); 0],
            [] as [&OsStr; 0],
            false,
            Stdio::null(),
            Stdio::null(),
            |_| {},
        ) {
            Ok(pair) => pair,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
            Err(err) => panic!("Failed to spawn Xwayland: {err}"),
        };

        let mut state = WprsState::new_detached_for_test(
            inner_display.handle(),
            event_loop.handle(),
            DecorationBehavior::Auto,
        )
        .unwrap();

        let ready_display: Arc<Mutex<Option<u32>>> = Arc::new(Mutex::new(None));
        let ready_cb = Arc::clone(&ready_display);
        let xw_token = event_loop
            .handle()
            .insert_source(xwayland, move |event, _, data| match event {
                XWaylandEvent::Ready {
                    x11_socket,
                    display_number,
                } => {
                    let wm = X11Wm::start_wm(
                        data.event_loop_handle.clone(),
                        &data.compositor_state.dh,
                        x11_socket,
                        xw_client.clone(),
                    )
                    .expect("Failed to attach X11Wm.");
                    data.compositor_state.xwm = Some(wm);
                    data.on_xwayland_ready(display_number);
                    *ready_cb.lock().unwrap() = Some(display_number);
                },
                XWaylandEvent::Error => {
                    data.on_xwayland_error();
                },
            })
            .unwrap();
        state.registration_tokens.push(xw_token);
        register_inner_display(&event_loop, inner_display, &mut state);

        state.start_outer_wayland_reconnect(
            fast_reconnect_config(&sock_path, true),
            Some(event_loop.get_signal()),
        );

        assert!(
            pump_until(
                &mut event_loop,
                &mut state,
                Duration::from_secs(8),
                |state| {
                    ready_display.lock().unwrap().is_some()
                        && state.outer.is_some()
                        && !state.compositor_state.outputs.is_empty()
                        && state
                            .client_state()
                            .is_some_and(|cs| cs.seat_state.seats().next().is_some())
                }
            ),
            "Xwayland and initial outer Wayland connection did not become ready."
        );
        let display_num = ready_display.lock().unwrap().unwrap();
        let (xconn, screen_num) =
            RustConnection::connect(Some(&format!(":{display_num}"))).unwrap();
        let screen = &xconn.setup().roots[screen_num];
        let root = screen.root;
        let depth = screen.root_depth;
        let visual = screen.root_visual;

        let atom_opaque_region = intern_atom(&xconn, b"_NET_WM_OPAQUE_REGION");
        let atom_window_type = intern_atom(&xconn, b"_NET_WM_WINDOW_TYPE");
        let atom_window_type_dnd = intern_atom(&xconn, b"_NET_WM_WINDOW_TYPE_DND");

        // 1. 24-bit shaped toplevel (`SK::BOUNDING` = (40, 20, 100, 60)).
        let shaped_win = xconn.generate_id().unwrap();
        xconn
            .create_window(
                depth,
                shaped_win,
                root,
                20,
                20,
                200,
                120,
                0,
                WindowClass::INPUT_OUTPUT,
                visual,
                &CreateWindowAux::new()
                    .background_pixel(0x00FF_FFFF)
                    .event_mask(EventMask::EXPOSURE | EventMask::STRUCTURE_NOTIFY),
            )
            .unwrap();
        xconn
            .change_property8(
                PropMode::REPLACE,
                shaped_win,
                AtomEnum::WM_NAME,
                AtomEnum::STRING,
                b"ShapedReconnect",
            )
            .unwrap();
        shape::rectangles(
            &xconn,
            SO::SET,
            SK::BOUNDING,
            x11rb::protocol::xproto::ClipOrdering::UNSORTED,
            shaped_win,
            0,
            0,
            &[X11Rect {
                x: 40,
                y: 20,
                width: 100,
                height: 60,
            }],
        )
        .unwrap();
        xconn.map_window(shaped_win).unwrap();

        // 2. Unshaped 24-bit toplevel with `_NET_WM_OPAQUE_REGION`.
        let opaque_win = xconn.generate_id().unwrap();
        xconn
            .create_window(
                depth,
                opaque_win,
                root,
                260,
                20,
                160,
                100,
                0,
                WindowClass::INPUT_OUTPUT,
                visual,
                &CreateWindowAux::new()
                    .background_pixel(0x0022_4466)
                    .event_mask(EventMask::EXPOSURE | EventMask::STRUCTURE_NOTIFY),
            )
            .unwrap();
        xconn
            .change_property8(
                PropMode::REPLACE,
                opaque_win,
                AtomEnum::WM_NAME,
                AtomEnum::STRING,
                b"OpaqueReconnect",
            )
            .unwrap();
        xconn
            .change_property32(
                PropMode::REPLACE,
                opaque_win,
                atom_opaque_region,
                AtomEnum::CARDINAL,
                &[10, 10, 140, 80],
            )
            .unwrap();
        xconn.map_window(opaque_win).unwrap();
        xconn.flush().unwrap();

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server1.snapshot.lock().unwrap();
                let shaped_ok = snap
                    .toplevels
                    .values()
                    .any(|t| t.title == "ShapedReconnect" && t.configured);
                let opaque_ok = snap
                    .toplevels
                    .values()
                    .any(|t| t.title == "OpaqueReconnect" && t.configured);
                shaped_ok && opaque_ok
            }),
            "Shaped and opaque toplevels did not configure on server #1."
        );

        paint_x11_window(&xconn, shaped_win, 200, 120, 0x00FF_FFFF);
        paint_x11_window(&xconn, opaque_win, 160, 100, 0x0022_4466);

        // 3. Override-redirect DnD drag icon (`_NET_WM_WINDOW_TYPE_DND`) must
        //    keep an explicit empty click-through `input_region`.
        let dnd_win = xconn.generate_id().unwrap();
        xconn
            .create_window(
                depth,
                dnd_win,
                root,
                80,
                60,
                40,
                40,
                0,
                WindowClass::INPUT_OUTPUT,
                visual,
                &CreateWindowAux::new()
                    .background_pixel(0x00AA_5500)
                    .override_redirect(1),
            )
            .unwrap();
        xconn
            .change_property32(
                PropMode::REPLACE,
                dnd_win,
                atom_window_type,
                AtomEnum::ATOM,
                &[atom_window_type_dnd],
            )
            .unwrap();
        xconn.map_window(dnd_win).unwrap();
        xconn.flush().unwrap();
        paint_x11_window(&xconn, dnd_win, 40, 40, 0x00AA_5500);

        let expected_shaped_input = Some(vec![OuterRegionOp::Add(40, 20, 100, 60)]);
        let expected_opaque = Some(vec![OuterRegionOp::Add(10, 10, 140, 80)]);

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server1.snapshot.lock().unwrap();
                let shaped_ok = snap.toplevels.values().any(|t| {
                    t.title == "ShapedReconnect"
                        && snap.committed_buffers.get(&t.surface_id).is_some_and(|b| {
                            b.format == outer_shm::Format::Argb8888
                                && buffer_pixel_at(b, 5, 5) == Some([0, 0, 0, 0])
                                && buffer_pixel_at(b, 80, 50) == Some([255, 255, 255, 255])
                        })
                        && snap.committed_input_regions.get(&t.surface_id)
                            == Some(&expected_shaped_input)
                        && snap
                            .committed_opaque_regions
                            .get(&t.surface_id)
                            .and_then(|r| r.as_ref())
                            .is_none()
                });
                let opaque_ok = snap.toplevels.values().any(|t| {
                    t.title == "OpaqueReconnect"
                        && snap.committed_buffers.get(&t.surface_id).is_some_and(|b| {
                            b.format == outer_shm::Format::Xrgb8888
                                && buffer_center_rgb(b) == Some(0x0022_4466)
                        })
                        && snap.committed_opaque_regions.get(&t.surface_id)
                            == Some(&expected_opaque)
                });
                let dnd_ok = snap.popups.iter().any(|sid| {
                    snap.committed_buffers.get(sid).and_then(buffer_center_rgb) == Some(0x00AA_5500)
                        && snap.committed_input_regions.get(sid) == Some(&Some(Vec::new()))
                });
                shaped_ok && opaque_ok && dnd_ok
            }),
            "Initial shaped, opaque, or DnD-icon regions/buffers did not arrive on server #1."
        );

        // Steady-state repaint check: repainting with unchanged regions must
        // emit zero additional `wl_region` / `set_*_region` requests.
        let (create_before, set_in_before, set_op_before) = {
            let snap = server1.snapshot.lock().unwrap();
            (
                snap.create_region_calls,
                snap.set_input_region_calls,
                snap.set_opaque_region_calls,
            )
        };
        paint_x11_window(&xconn, shaped_win, 200, 120, 0x00EE_DDCC);
        paint_x11_window(&xconn, opaque_win, 160, 100, 0x0033_5577);
        paint_x11_window(&xconn, dnd_win, 40, 40, 0x00BB_6611);
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server1.snapshot.lock().unwrap();
                let shaped_ok = snap.toplevels.values().any(|t| {
                    t.title == "ShapedReconnect"
                        && snap.committed_buffers.get(&t.surface_id).is_some_and(|b| {
                            buffer_pixel_at(b, 5, 5) == Some([0, 0, 0, 0])
                                && buffer_pixel_at(b, 80, 50) == Some([0xCC, 0xDD, 0xEE, 255])
                        })
                });
                let opaque_ok = snap.toplevels.values().any(|t| {
                    t.title == "OpaqueReconnect"
                        && snap
                            .committed_buffers
                            .get(&t.surface_id)
                            .and_then(buffer_center_rgb)
                            == Some(0x0033_5577)
                });
                let dnd_ok = snap.popups.iter().any(|sid| {
                    snap.committed_buffers.get(sid).and_then(buffer_center_rgb) == Some(0x00BB_6611)
                        && snap.committed_input_regions.get(sid) == Some(&Some(Vec::new()))
                });
                shaped_ok && opaque_ok && dnd_ok
            }),
            "Steady-state repaints did not arrive on server #1."
        );
        {
            let snap = server1.snapshot.lock().unwrap();
            assert_eq!(
                (
                    snap.create_region_calls,
                    snap.set_input_region_calls,
                    snap.set_opaque_region_calls,
                ),
                (create_before, set_in_before, set_op_before),
                "Unchanged steady-state commits must not emit extra wl_region/set_*_region requests."
            );
        }

        // Disconnect server #1, leave all windows idle, and start server #2.
        server1.shutdown();
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.outer.is_none()
            }),
            "WprsState did not detach after server #1 closed."
        );

        let mut server2 = MockOuterServer::start(
            sock_path,
            OutputConfig {
                width: 1920,
                height: 1080,
                make: "Server2",
            },
            4,
        );

        assert!(
            pump_until(
                &mut event_loop,
                &mut state,
                Duration::from_secs(8),
                |state| {
                    if state.outer.is_none() || state.connected_outer_sessions() != 2 {
                        return false;
                    }
                    let snap = server2.snapshot.lock().unwrap();
                    let shaped_ok = snap.toplevels.values().any(|t| {
                        t.title == "ShapedReconnect"
                            && snap.committed_buffers.get(&t.surface_id).is_some_and(|b| {
                                b.format == outer_shm::Format::Argb8888
                                    && buffer_pixel_at(b, 5, 5) == Some([0, 0, 0, 0])
                                    && buffer_pixel_at(b, 80, 50) == Some([0xCC, 0xDD, 0xEE, 255])
                            })
                            && snap.committed_input_regions.get(&t.surface_id)
                                == Some(&expected_shaped_input)
                            && snap
                                .committed_opaque_regions
                                .get(&t.surface_id)
                                .and_then(|r| r.as_ref())
                                .is_none()
                    });
                    let opaque_ok = snap.toplevels.values().any(|t| {
                        t.title == "OpaqueReconnect"
                            && snap.committed_buffers.get(&t.surface_id).is_some_and(|b| {
                                b.format == outer_shm::Format::Xrgb8888
                                    && buffer_center_rgb(b) == Some(0x0033_5577)
                            })
                            && snap.committed_opaque_regions.get(&t.surface_id)
                                == Some(&expected_opaque)
                    });
                    let dnd_ok = snap.popups.iter().any(|sid| {
                        snap.committed_buffers.get(sid).and_then(buffer_center_rgb)
                            == Some(0x00BB_6611)
                            && snap.committed_input_regions.get(sid) == Some(&Some(Vec::new()))
                    });
                    shaped_ok
                        && opaque_ok
                        && dnd_ok
                        && state.surfaces.values().all(|s| !s.pending_frame_commit)
                }
            ),
            "Shaped pixels, input/opaque regions, or DnD click-through did not replay onto server #2."
        );

        assert!(
            state.surfaces.values().all(|s| s.retained_buffer.is_none()),
            "Retained buffers must be freed after re-materialization."
        );

        drop(xconn);
        drop(state);
        drop(event_loop);
        thread::sleep(Duration::from_millis(30));
        server2.shutdown();
    }

    #[test]
    fn test_r13_multi_monitor_outputs_after_zero_output_reconnect_never_prune_siblings() {
        let dir = TempSocketDir::new("r13-multi-output");
        let sock_path = dir.socket_path("outer-wayland-0");
        let mut server1 = MockOuterServer::start_with_options(
            sock_path.clone(),
            MockOuterOptions {
                output_cfg: OutputConfig {
                    width: 1920,
                    height: 1080,
                    make: "Multi1",
                },
                pad_globals: 0,
                initial_outputs: 3,
                advertise_keyboard_and_primary: false,
            },
        );

        let display: Display<WprsState> = Display::new().unwrap();
        let mut event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
        let mut state = WprsState::new_detached_for_test(
            display.handle(),
            event_loop.handle(),
            DecorationBehavior::Auto,
        )
        .unwrap();

        let mut cfg = OuterReconnectConfig::for_socket_path(sock_path.clone(), true);
        cfg.initial_backoff = Duration::from_millis(20);
        cfg.max_backoff = Duration::from_millis(80);
        state.start_outer_wayland_reconnect(cfg, None);

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.compositor_state.outputs.len() == 3
                    && s.outer.as_ref().is_some_and(|o| o.initial_sync_done)
            }),
            "All 3 initial outputs should be registered on server #1.",
        );

        let mut ids: Vec<u32> = state.compositor_state.outputs.keys().copied().collect();
        ids.sort_unstable();
        let (id_a, id_b, id_c) = (ids[0], ids[1], ids[2]);
        let global_a_before = state.compositor_state.outputs[&id_a].1.clone();
        let global_b_before = state.compositor_state.outputs[&id_b].1.clone();

        // Shut down server #1 -> cached outputs `{id_a, id_b, id_c}` stay alive.
        server1.shutdown();
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.outer.is_none()
            }),
            "WprsState should detach after server #1 closes.",
        );
        assert_eq!(state.compositor_state.outputs.len(), 3);
        assert_eq!(
            state.stale_cached_output_ids,
            HashSet::from([id_a, id_b, id_c]),
        );

        // Start server #2 with 0 initial outputs (like a restarted `wprsd`
        // before remote `wprsc` reconnects).
        let mut server2 = MockOuterServer::start_with_options(
            sock_path,
            MockOuterOptions {
                output_cfg: OutputConfig {
                    width: 1920,
                    height: 1080,
                    make: "Multi2",
                },
                pad_globals: 0,
                initial_outputs: 0,
                advertise_keyboard_and_primary: false,
            },
        );
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.connected_outer_sessions() == 2
                    && s.outer.as_ref().is_some_and(|o| o.initial_sync_done)
            }),
            "WprsState should complete zero-output initial sync on server #2.",
        );
        assert_eq!(
            state.compositor_state.outputs.len(),
            3,
            "Zero-output reconnect must keep all cached outputs intact.",
        );

        // Advertise outputs `id_a` and `id_b` back-to-back (dropping `id_c`).
        server2.send_cmd(MockOuterCommand::AddOutputs(2));
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.stale_cached_output_ids.is_empty() && s.compositor_state.outputs.len() == 2
            }),
            "Deferred output prune sync should prune only missing output C.",
        );

        assert!(state.compositor_state.outputs.contains_key(&id_a));
        assert!(state.compositor_state.outputs.contains_key(&id_b));
        assert!(!state.compositor_state.outputs.contains_key(&id_c));
        assert_eq!(
            state.compositor_state.outputs[&id_a].1, global_a_before,
            "Output A must be updated in place without destruction.",
        );
        assert_eq!(
            state.compositor_state.outputs[&id_b].1, global_b_before,
            "Output B must NEVER be destroyed and recreated when Output A arrives first (R13).",
        );

        drop(state);
        drop(event_loop);
        drop(display);
        server2.shutdown();
    }

    #[test]
    fn test_r14_nested_popup_teardown_order_on_detach_and_drop() {
        struct InnerSurfaceGuard {
            _surfaces: Vec<InnerWlSurface>,
            _comp: InnerWlCompositor,
            _client: InnerMockClient,
            _queue: EventQueue<InnerMockClient>,
            _conn: Connection,
        }

        fn install_nested_tree(
            display: &mut Display<WprsState>,
            state: &mut WprsState,
        ) -> (u32, u32, u32, InnerSurfaceGuard) {
            let (server_sock, client_sock) = UnixStream::pair().unwrap();
            display
                .handle()
                .insert_client(server_sock, Arc::new(TestXWaylandClientData::default()))
                .unwrap();
            let inner_conn = Connection::from_socket(client_sock).unwrap();
            let mut inner_queue: EventQueue<InnerMockClient> = inner_conn.new_event_queue();
            let inner_qh = inner_queue.handle();
            let _registry = inner_conn.display().get_registry(&inner_qh, ());
            let mut inner_client = InnerMockClient::default();
            let roundtrip = |display: &mut Display<WprsState>,
                             state: &mut WprsState,
                             conn: &Connection,
                             queue: &mut EventQueue<InnerMockClient>,
                             client: &mut InnerMockClient| {
                let done = Arc::new(AtomicBool::new(false));
                let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
                conn.flush().unwrap();
                display.dispatch_clients(state).unwrap();
                display.flush_clients().unwrap();
                while !done.load(Ordering::Acquire) {
                    queue.blocking_dispatch(client).unwrap();
                }
            };
            roundtrip(
                display,
                state,
                &inner_conn,
                &mut inner_queue,
                &mut inner_client,
            );
            let comp = inner_client.compositor.clone().unwrap();
            let s_t = comp.create_surface(&inner_qh, ());
            let s_p1 = comp.create_surface(&inner_qh, ());
            let s_p2 = comp.create_surface(&inner_qh, ());
            s_t.commit();
            s_p1.commit();
            s_p2.commit();
            roundtrip(
                display,
                state,
                &inner_conn,
                &mut inner_queue,
                &mut inner_client,
            );

            let mut inner_ids: Vec<CompositorObjectId> = state.surfaces.keys().cloned().collect();
            inner_ids.sort_by_key(CompositorObjectId::protocol_id);
            assert_eq!(inner_ids.len(), 3);
            let (id_t, id_p1, id_p2) = (
                inner_ids[0].clone(),
                inner_ids[1].clone(),
                inner_ids[2].clone(),
            );

            let (outer_t_id, outer_p1_id, outer_p2_id) = {
                let cs = state.expect_client_state();
                let t_surf = ClientSurface::new(cs.compositor_state.as_ref(), &cs.qh).unwrap();
                let window =
                    cs.xdg_shell_state
                        .create_window(t_surf, WindowDecorations::None, &cs.qh);
                let pos1 = XdgPositioner::new(&cs.xdg_shell_state).unwrap();
                pos1.set_size(40, 40);
                pos1.set_anchor_rect(0, 0, 10, 10);
                let p1_surf = ClientSurface::new(cs.compositor_state.as_ref(), &cs.qh).unwrap();
                let popup1 = Popup::from_surface(
                    Some(window.xdg_surface()),
                    &pos1,
                    &cs.qh,
                    p1_surf,
                    &cs.xdg_shell_state,
                )
                .unwrap();

                let pos2 = XdgPositioner::new(&cs.xdg_shell_state).unwrap();
                pos2.set_size(30, 30);
                pos2.set_anchor_rect(0, 0, 10, 10);
                let p2_surf = ClientSurface::new(cs.compositor_state.as_ref(), &cs.qh).unwrap();
                let popup2 = Popup::from_surface(
                    Some(popup1.xdg_surface()),
                    &pos2,
                    &cs.qh,
                    p2_surf,
                    &cs.xdg_shell_state,
                )
                .unwrap();

                let t_oid = window.wl_surface().id().protocol_id();
                let p1_oid = popup1.wl_surface().id().protocol_id();
                let p2_oid = popup2.wl_surface().id().protocol_id();

                let mut surf_t = XWaylandSurface {
                    role: Some(Role::XdgToplevel(XWaylandXdgToplevel {
                        dialog: None,
                        applied_dialog_hint: DialogHint::None,
                        icon: None,
                        local_window: window,
                        window_frame: None,
                        frame_size: None,
                        frame_wm_capabilities: None,
                        frame_margin_flat: None,
                        frame_offset: (0, 0).into(),
                        fixed_splash_size: None,
                        configured: true,
                        decoration_behavior: DecorationBehavior::Auto,
                        requested_decoration_mode: DecorationMode::Server,
                        last_configure: None,
                    })),
                    ..XWaylandSurface::default()
                };
                surf_t.children.insert(id_p1.clone());

                let mut surf_p1 = XWaylandSurface {
                    parent_id: Some(id_t.clone()),
                    role: Some(Role::XdgPopup(XWaylandXdgPopup {
                        local_popup: popup1,
                        parent: id_t.clone(),
                        configured: true,
                        last_geometry: smithay::utils::Rectangle::from_size((40, 40).into()),
                        configured_x11_loc: (0, 0).into(),
                        requested_anchor_pos: (0, 0),
                        reposition_token: 0,
                    })),
                    ..XWaylandSurface::default()
                };
                surf_p1.children.insert(id_p2.clone());

                let surf_p2 = XWaylandSurface {
                    parent_id: Some(id_p1.clone()),
                    role: Some(Role::XdgPopup(XWaylandXdgPopup {
                        local_popup: popup2,
                        parent: id_p1.clone(),
                        configured: true,
                        last_geometry: smithay::utils::Rectangle::from_size((30, 30).into()),
                        configured_x11_loc: (0, 0).into(),
                        requested_anchor_pos: (0, 0),
                        reposition_token: 0,
                    })),
                    ..XWaylandSurface::default()
                };

                cs.conn.flush().unwrap();
                state.surfaces.insert(id_t, surf_t);
                state.surfaces.insert(id_p1, surf_p1);
                state.surfaces.insert(id_p2, surf_p2);
                (t_oid, p1_oid, p2_oid)
            };

            let guard = InnerSurfaceGuard {
                _surfaces: vec![s_t, s_p1, s_p2],
                _comp: comp,
                _client: inner_client,
                _queue: inner_queue,
                _conn: inner_conn,
            };
            (outer_t_id, outer_p1_id, outer_p2_id, guard)
        }

        // Case 1: `detach_outer_session` tears down `P2 -> P1 -> T`.
        let dir = TempSocketDir::new("r14-nested-popup-teardown");
        let sock1 = dir.socket_path("outer-1");
        let mut server1 = MockOuterServer::start(
            sock1.clone(),
            OutputConfig {
                width: 1280,
                height: 720,
                make: "Teardown1",
            },
            0,
        );
        let mut display1: Display<WprsState> = Display::new().unwrap();
        let event_loop1: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
        let (conn1, globals1, queue1) = connect_outer_wayland_path(&sock1).unwrap();
        let mut state1 = WprsState::new_for_test(
            display1.handle(),
            globals1,
            queue1.handle(),
            conn1,
            event_loop1.handle(),
            DecorationBehavior::Auto,
        )
        .unwrap();
        let (t1, p1_1, p2_1, guard1) = install_nested_tree(&mut display1, &mut state1);
        state1.detach_outer_session();
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if server1.snapshot.lock().unwrap().role_destroy_order.len() >= 3 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            server1.snapshot.lock().unwrap().role_destroy_order,
            vec![(p2_1, true), (p1_1, true), (t1, false)],
            "detach_outer_session must destroy nested popups strictly P2 -> P1 -> T.",
        );
        drop(guard1);
        drop(state1);
        drop(event_loop1);
        drop(display1);
        server1.shutdown();

        // Case 2: `teardown_outer_session_for_drop` (`drop(state)`) tears down `P2 -> P1 -> T`.
        let sock2 = dir.socket_path("outer-2");
        let mut server2 = MockOuterServer::start(
            sock2.clone(),
            OutputConfig {
                width: 1280,
                height: 720,
                make: "Teardown2",
            },
            0,
        );
        let mut display2: Display<WprsState> = Display::new().unwrap();
        let event_loop2: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
        let (conn2, globals2, queue2) = connect_outer_wayland_path(&sock2).unwrap();
        let mut state2 = WprsState::new_for_test(
            display2.handle(),
            globals2,
            queue2.handle(),
            conn2,
            event_loop2.handle(),
            DecorationBehavior::Auto,
        )
        .unwrap();
        let (t2, p1_2, p2_2, guard2) = install_nested_tree(&mut display2, &mut state2);
        drop(state2);
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if server2.snapshot.lock().unwrap().role_destroy_order.len() >= 3 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            server2.snapshot.lock().unwrap().role_destroy_order,
            vec![(p2_2, true), (p1_2, true), (t2, false)],
            "teardown_outer_session_for_drop must destroy nested popups strictly P2 -> P1 -> T.",
        );
        drop(guard2);
        drop(event_loop2);
        drop(display2);
        server2.shutdown();
    }

    #[test]
    fn test_r14_x11_owned_clipboard_and_primary_republished_across_reconnect() {
        let dir = TempSocketDir::new("r14-x11-selections");
        let sock_path = dir.socket_path("outer-wayland-0");
        let opts = || MockOuterOptions {
            output_cfg: OutputConfig {
                width: 1280,
                height: 720,
                make: "SelHost",
            },
            pad_globals: 0,
            initial_outputs: 1,
            advertise_keyboard_and_primary: true,
        };
        let mut server1 = MockOuterServer::start_with_options(sock_path.clone(), opts());

        let display: Display<WprsState> = Display::new().unwrap();
        let mut event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
        let mut state = WprsState::new_detached_for_test(
            display.handle(),
            event_loop.handle(),
            DecorationBehavior::Auto,
        )
        .unwrap();
        let mut cfg = OuterReconnectConfig::for_socket_path(sock_path.clone(), true);
        cfg.initial_backoff = Duration::from_millis(20);
        cfg.max_backoff = Duration::from_millis(80);
        state.start_outer_wayland_reconnect(cfg, None);

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.client_state()
                    .is_some_and(|cs| !cs.seat_objects.is_empty())
            }),
            "Seat object with data/primary devices should bind on server #1.",
        );

        // X11 app acquires both Clipboard and Primary selections.
        state.on_x11_new_selection(
            SelectionTarget::Clipboard,
            vec!["text/plain;charset=utf-8".to_owned()],
        );
        state.on_x11_new_selection(SelectionTarget::Primary, vec!["UTF8_STRING".to_owned()]);
        let _ = state.expect_client_state().conn.flush();

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server1.snapshot.lock().unwrap();
                snap.clipboard_selections.len() == 1 && snap.primary_selections.len() == 1
            }),
            "Server #1 must receive both X11 clipboard and primary selections.",
        );

        // Restart outer compositor -> surviving X11-owned selections MUST be
        // re-offered automatically on reconnect!
        server1.shutdown();
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.outer.is_none()
            }),
            "Should detach when server #1 closes.",
        );

        let mut server2 = MockOuterServer::start_with_options(sock_path.clone(), opts());
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server2.snapshot.lock().unwrap();
                snap.clipboard_selections.len() == 1 && snap.primary_selections.len() == 1
            }),
            "Server #2 must receive re-published X11 clipboard and primary selections on reconnect.",
        );
        {
            let snap = server2.snapshot.lock().unwrap();
            assert_eq!(
                snap.clipboard_selections[0],
                vec!["text/plain;charset=utf-8".to_owned()],
            );
            assert_eq!(snap.primary_selections[0], vec!["UTF8_STRING".to_owned()],);
        }

        // An outer clipboard offer supersedes X11's clipboard ownership (while
        // leaving X11-owned Primary intact).
        server2.send_cmd(MockOuterCommand::SendClipboardOffer(vec![
            "text/html".to_owned(),
        ]));
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.x11_owned_clipboard_mimes.is_none()
            }),
            "Outer clipboard offer must supersede cached X11 clipboard ownership.",
        );
        assert!(state.x11_owned_primary_mimes.is_some());

        server2.shutdown();
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.outer.is_none()
            }),
            "Should detach when server #2 closes.",
        );

        let mut server3 = MockOuterServer::start_with_options(sock_path, opts());
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                server3.snapshot.lock().unwrap().primary_selections.len() == 1
            }),
            "Server #3 must receive surviving X11 Primary selection on reconnect.",
        );
        // Pump briefly to ensure superseded Clipboard is NOT re-offered.
        let _ = event_loop.dispatch(Some(Duration::from_millis(30)), &mut state);
        assert!(
            server3
                .snapshot
                .lock()
                .unwrap()
                .clipboard_selections
                .is_empty(),
            "Superseded X11 clipboard must NOT be re-offered after reconnect.",
        );

        drop(state);
        drop(event_loop);
        drop(display);
        server3.shutdown();
    }

    #[test]
    fn test_r14_reconnectable_wayland_source_reregister_refreshes_disconnect_token() {
        struct EmptyClient;
        impl ClientDispatch<ClientWlCallback, ()> for EmptyClient {
            fn event(
                _state: &mut Self,
                _proxy: &ClientWlCallback,
                _event: wl_callback::Event,
                _data: &(),
                _conn: &Connection,
                _qh: &QueueHandle<Self>,
            ) {
            }
        }

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        let conn = Connection::from_socket(client_sock).unwrap();
        let queue: EventQueue<EmptyClient> = conn.new_event_queue();
        let qh = queue.handle();

        let mut event_loop: EventLoop<'static, (EmptyClient, Vec<String>)> =
            EventLoop::try_new().unwrap();
        let handle = event_loop.handle();
        let source = ReconnectableWaylandSource::new(conn.clone(), queue);
        let token = handle
            .insert_source(source, |event, queue, (client, disconnects)| match event {
                OuterWaylandEvent::Dispatch => queue.dispatch_pending(client),
                OuterWaylandEvent::Disconnected(reason) => {
                    disconnects.push(reason);
                    Ok(0)
                },
            })
            .unwrap();

        let mut data = (EmptyClient, Vec::new());
        event_loop
            .dispatch(Some(Duration::from_millis(5)), &mut data)
            .unwrap();

        // Force calloop `reregister` (which invalidates prior sub-source
        // tokens) BEFORE disconnecting the peer.
        handle.update(&token).unwrap();

        // Drop peer socket and queue a request so `before_sleep` hits a broken
        // pipe and must rely on the refreshed `disconnect_token`.
        drop(server_sock);
        let _cb = conn.display().sync(&qh, ());

        let deadline = Instant::now() + Duration::from_secs(2);
        while data.1.is_empty() && Instant::now() < deadline {
            event_loop
                .dispatch(Some(Duration::from_millis(20)), &mut data)
                .unwrap();
        }
        assert_eq!(
            data.1.len(),
            1,
            "OuterWaylandEvent::Disconnected must fire after reregister refreshes disconnect_token (R14).",
        );
    }

    #[test]
    fn test_s9_reconnectable_wayland_source_toggles_write_interest_on_wouldblock() {
        struct EmptyClient;
        impl ClientDispatch<ClientWlCallback, ()> for EmptyClient {
            fn event(
                _state: &mut Self,
                _proxy: &ClientWlCallback,
                _event: wl_callback::Event,
                _data: &(),
                _conn: &Connection,
                _qh: &QueueHandle<Self>,
            ) {
            }
        }

        let (mut server_sock, client_sock) = UnixStream::pair().unwrap();
        server_sock.set_nonblocking(true).unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let queue: EventQueue<EmptyClient> = conn.new_event_queue();
        let qh = queue.handle();

        let mut event_loop: EventLoop<'static, (EmptyClient, usize, Vec<String>)> =
            EventLoop::try_new().unwrap();
        let source = ReconnectableWaylandSource::new(conn.clone(), queue);
        event_loop
            .handle()
            .insert_source(
                source,
                |event, queue, (client, dispatches, disconnects)| match event {
                    OuterWaylandEvent::Dispatch => {
                        *dispatches += 1;
                        queue.dispatch_pending(client)
                    },
                    OuterWaylandEvent::Disconnected(reason) => {
                        disconnects.push(reason);
                        Ok(0)
                    },
                },
            )
            .unwrap();

        // Fill the kernel Unix socket buffer so `queue.flush()` returns
        // `WouldBlock` while buffered requests remain in `wayland-backend`.
        let mut hit_would_block = false;
        let mut total_syncs = 0usize;
        for _ in 0..200_000 {
            let _cb = conn.display().sync(&qh, ());
            total_syncs += 1;
            if total_syncs.is_multiple_of(512) {
                match conn.flush() {
                    Ok(()) => {},
                    Err(WaylandError::Io(err)) if err.kind() == io::ErrorKind::WouldBlock => {
                        hit_would_block = true;
                        break;
                    },
                    Err(err) => panic!("Unexpected flush error while filling buffer: {err}"),
                }
            }
        }
        assert!(
            hit_would_block,
            "Failed to saturate Unix socket send buffer to trigger WouldBlock.",
        );
        // Queue another batch guaranteed to stay in userspace `out_data`.
        for _ in 0..256 {
            let _cb = conn.display().sync(&qh, ());
            total_syncs += 1;
        }
        // Each `wl_display.sync` request is 12 bytes (8-byte header + 4-byte new_id).
        let expected_total_bytes = total_syncs * 12;

        let mut data = (EmptyClient, 0usize, Vec::new());
        // First dispatch hits `WouldBlock` in `before_sleep` and arms
        // `Interest::BOTH` via `PostAction::Reregister`.
        event_loop
            .dispatch(Some(Duration::from_millis(10)), &mut data)
            .unwrap();
        // Second dispatch while the peer still has NOT read must sleep cleanly
        // (no busy-spin while socket is unwritable).
        let dispatches_before_sleep = data.1;
        let t0 = Instant::now();
        event_loop
            .dispatch(Some(Duration::from_millis(25)), &mut data)
            .unwrap();
        assert!(
            t0.elapsed() >= Duration::from_millis(15),
            "Loop must sleep while socket is full instead of busy-spinning.",
        );
        assert_eq!(data.1, dispatches_before_sleep);

        // Drain the server socket WITHOUT writing any bytes back to the client
        // (so ONLY `EPOLLOUT` fires, NEVER `EPOLLIN`!).
        let mut drained_bytes = 0usize;
        let mut scratch = [0u8; 65_536];
        let deadline = Instant::now() + Duration::from_secs(3);
        while drained_bytes < expected_total_bytes && Instant::now() < deadline {
            loop {
                match server_sock.read(&mut scratch) {
                    Ok(0) => break,
                    Ok(n) => drained_bytes += n,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) => panic!("Server read error: {err}"),
                }
            }
            if drained_bytes >= expected_total_bytes {
                break;
            }
            event_loop
                .dispatch(Some(Duration::from_millis(50)), &mut data)
                .unwrap();
        }
        assert_eq!(
            drained_bytes, expected_total_bytes,
            "Buffered Wayland requests must drain via Interest::WRITE without any incoming server events (S9).",
        );
        assert!(data.2.is_empty(), "Unexpected disconnects: {:?}", data.2);

        // One final dispatch lets `PostAction::Reregister` disarm `Interest::WRITE`
        // if it wasn't already disarmed on the draining tick; afterwards the
        // loop MUST sleep cleanly on a writable socket instead of spinning on
        // level-triggered `EPOLLOUT`!
        event_loop
            .dispatch(Some(Duration::from_millis(5)), &mut data)
            .unwrap();
        let dispatches_after_drain = data.1;
        let t_idle = Instant::now();
        event_loop
            .dispatch(Some(Duration::from_millis(30)), &mut data)
            .unwrap();
        assert!(
            t_idle.elapsed() >= Duration::from_millis(18),
            "Interest::WRITE must be disarmed after flush drains so level-triggered epoll does not busy-spin (elapsed {:?}).",
            t_idle.elapsed(),
        );
        assert_eq!(data.1, dispatches_after_drain);
    }

    #[test]
    fn test_xws14_frame_callback_cap_and_shm_pool_bound_wire() {
        use std::io::Seek;
        use std::io::Write;
        use std::os::fd::AsFd;
        use std::path::Path;

        use x11rb::connection::Connection as X11Connection;
        use x11rb::protocol::xproto::ConnectionExt as XprotoExt;
        use x11rb::protocol::xproto::CreateWindowAux;
        use x11rb::protocol::xproto::WindowClass;
        use x11rb::rust_connection::RustConnection;

        if !Path::new("/usr/bin/Xwayland").exists() {
            return;
        }
        let dir = TempSocketDir::new("xws14-shm-cap");
        let sock_path = dir.socket_path("outer-wayland-0");
        let mut server = MockOuterServer::start(
            sock_path.clone(),
            OutputConfig {
                width: 1280,
                height: 720,
                make: "XWS14",
            },
            0,
        );
        server.send_cmd(MockOuterCommand::SetHoldFrameCallbacks(true));

        let mut event_loop: EventLoop<WprsState> = EventLoop::try_new().unwrap();
        let inner_display: Display<WprsState> = Display::new().unwrap();
        let mut state = WprsState::new_detached(
            inner_display.handle(),
            event_loop.handle(),
            DecorationBehavior::AlwaysDisabled,
            crate::xwayland_xdg_shell::compositor::XwaylandOptions {
                display: None,
                env: Vec::<(&str, &str)>::new(),
                listen_fds: Vec::new(),
            },
        )
        .unwrap();
        let (inner_srv, inner_cli) = UnixStream::pair().unwrap();
        let _inner_client_handle = inner_display
            .handle()
            .insert_client(inner_srv, Arc::new(TestXWaylandClientData::default()))
            .unwrap();
        register_inner_display(&event_loop, inner_display, &mut state);
        state.start_outer_wayland_reconnect(fast_reconnect_config(&sock_path, true), None);

        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(5),
            |s| s.outer.is_some() && s.compositor_state.x11_display_number.is_some(),
        ));
        let dpy = state.compositor_state.x11_display_number.unwrap();
        let (xconn, screen_num) = RustConnection::connect(Some(&format!(":{dpy}"))).unwrap();
        let screen = &xconn.setup().roots[screen_num];
        let win = xconn.generate_id().unwrap();
        xconn
            .create_window(
                screen.root_depth,
                win,
                screen.root,
                10,
                10,
                64,
                64,
                0,
                WindowClass::INPUT_OUTPUT,
                screen.root_visual,
                &CreateWindowAux::new().background_pixel(0x0011_2233),
            )
            .unwrap();
        xconn.map_window(win).unwrap();
        xconn.flush().unwrap();

        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(5),
            |s| s.surfaces.values().any(|x| x.x11_surface.is_some()
                && x.x11_surface.as_ref().unwrap().window_id() == win
                && x.has_client_surface()),
        ));
        let x11_surface = state
            .surfaces
            .values()
            .find_map(|x| x.x11_surface.clone().filter(|s| s.window_id() == win))
            .unwrap();

        // Bind a mock inner Wayland surface (without an xdg role, so `ready()`
        // is immediately true once paired with `x11_surface` and a `Surface`)
        // to fire 500 deterministic 128x128 commits while frame callbacks are held.
        let inner_conn = Connection::from_socket(inner_cli).unwrap();
        let mut inner_queue: EventQueue<InnerMockClient> = inner_conn.new_event_queue();
        let inner_qh = inner_queue.handle();
        let _reg = inner_conn.display().get_registry(&inner_qh, ());
        let mut inner_data = InnerMockClient::default();
        let sync_done = Arc::new(AtomicBool::new(false));
        let _sync = inner_conn.display().sync(&inner_qh, Arc::clone(&sync_done));
        inner_conn.flush().unwrap();
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |_| {
                if let Some(guard) = inner_conn.prepare_read() {
                    let _ = guard.read();
                }
                inner_queue.dispatch_pending(&mut inner_data).unwrap();
                sync_done.load(Ordering::Acquire)
            }
        ));

        let inner_surf = inner_data
            .compositor
            .as_ref()
            .unwrap()
            .create_surface(&inner_qh, ());
        inner_surf.commit();
        inner_conn.flush().unwrap();
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |s| s.surfaces.values().any(|x| x.x11_surface.is_none()),
        ));
        let mock_comp_id = state
            .surfaces
            .iter()
            .find_map(|(id, x)| x.x11_surface.is_none().then(|| id.clone()))
            .unwrap();
        let mock_outer_surf = {
            let cs = state.client_state().unwrap();
            let surf = smithay_client_toolkit::compositor::Surface::new(
                cs.compositor_state.as_ref(),
                &cs.qh,
            )
            .unwrap();
            let oid = surf.wl_surface().id();
            state
                .surface_bimap
                .insert(mock_comp_id.clone(), oid.clone());
            let entry = state.surfaces.get_mut(&mock_comp_id).unwrap();
            entry.x11_surface = Some(x11_surface);
            entry.local_surface = Some(surf);
            oid.protocol_id()
        };

        let frame_bytes = 128 * 128 * 4;
        let initial_pixels = vec![0x11u8; frame_bytes];
        let mut shm_file = File::from(create_shm_memfd(&initial_pixels));
        let pool = inner_data.shm.as_ref().unwrap().create_pool(
            shm_file.as_fd(),
            frame_bytes as i32,
            &inner_qh,
            (),
        );
        let buf = pool.create_buffer(
            0,
            128,
            128,
            128 * 4,
            inner_shm::Format::Argb8888,
            &inner_qh,
            (),
        );

        let frame_count = |srv: &MockOuterServer| {
            srv.snapshot
                .lock()
                .unwrap()
                .frame_callback_requests
                .get(&mock_outer_surf)
                .copied()
                .unwrap_or(0)
        };
        inner_surf.attach(Some(&buf), 0, 0);
        inner_surf.damage_buffer(0, 0, 128, 128);
        inner_surf.commit();
        inner_conn.flush().unwrap();
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |s| {
                let _ = s.client_state().map(|cs| cs.conn.flush());
                frame_count(&server) == 1
                    && s.surfaces
                        .get(&mock_comp_id)
                        .is_some_and(|x| x.frame_callback_pending)
            }
        ));
        let pool_len_after_first = state.client_state().unwrap().pool.as_ref().unwrap().len();

        // Blast 500 consecutive commits while the host holds `wl_callback.done`
        // and never sends `wl_buffer.release`.
        for i in 1u32..=500 {
            let tag = (i & 0xFF) as u8;
            shm_file.rewind().unwrap();
            shm_file.write_all(&[tag; 16]).unwrap();
            inner_surf.attach(Some(&buf), 0, 0);
            inner_surf.damage_buffer(0, 0, 128, 128);
            inner_surf.commit();
            inner_conn.flush().unwrap();
            event_loop
                .dispatch(Some(Duration::ZERO), &mut state)
                .unwrap();
        }
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |s| {
                let _ = s.client_state().map(|cs| cs.conn.flush());
                s.surfaces.get(&mock_comp_id).is_some_and(|x| {
                    x.pending_frame_commit
                        && x.retained_buffer
                            .as_ref()
                            .is_some_and(|r| r.pixels.first() == Some(&((500u32 & 0xFF) as u8)))
                })
            }
        ));
        let pool_len_after_500 = state.client_state().unwrap().pool.as_ref().unwrap().len();
        assert_eq!(
            frame_count(&server),
            1,
            "At most one outer wl_callback may remain in flight across 500 commits."
        );
        assert_eq!(
            pool_len_after_500, pool_len_after_first,
            "SlotPool must not grow while commits coalesce into retained_buffer."
        );

        // Release held frame callbacks and verify the 500th frame (`500 & 0xFF = 0xF4`)
        // flushes to the outer host.
        server.send_cmd(MockOuterCommand::SetHoldFrameCallbacks(false));
        assert!(pump_until(
            &mut event_loop,
            &mut state,
            Duration::from_secs(3),
            |s| {
                let _ = s.client_state().map(|cs| cs.conn.flush());
                server
                    .snapshot
                    .lock()
                    .unwrap()
                    .committed_buffers
                    .get(&mock_outer_surf)
                    .is_some_and(|cap| cap.pixels.first() == Some(&((500u32 & 0xFF) as u8)))
            }
        ));

        drop(xconn);
        drop(state);
        drop(event_loop);
        server.shutdown();
    }
}
