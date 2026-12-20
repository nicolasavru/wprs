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

//! Client-side disconnect RAII teardown, host state replay on reconnect, and
//! stale decode-generation isolation wire tests.

use std::env;
use std::fs;
use std::fs::File;
use std::fs::OpenOptions;
use std::io::Seek;
use std::io::SeekFrom;
use std::io::Write;
use std::num::NonZeroU32;
use std::os::fd::AsFd;
use std::process;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::shell::WaylandSurface;
use wayland_protocols::ext::background_effect::v1::server::ext_background_effect_manager_v1 as server_be_mgr;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2 as server_tablet_tool;
use wayland_server::Resource;
use wayland_server::protocol::wl_keyboard::KeymapFormat;
use wprs_protocol::serialization::Capabilities;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::DisconnectReason;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::JpegSubsamp;
use wprs_protocol::serialization::PriorityReceiver;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::TileCacheConfig;
use wprs_protocol::serialization::TileCacheResumeToken;
use wprs_protocol::serialization::framing::CacheHitRef;
use wprs_protocol::serialization::framing::CacheHitRegion;
use wprs_protocol::serialization::framing::CachePut;
use wprs_protocol::serialization::framing::CompressedTile;
use wprs_protocol::serialization::framing::CompressedTileStream;
use wprs_protocol::serialization::framing::LeafPayload;
use wprs_protocol::serialization::framing::RawBufferHeader;
use wprs_protocol::serialization::framing::TilePayload;
use wprs_protocol::serialization::framing::TileRect;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::tablet::TabletEvent;
use wprs_protocol::serialization::wayland;
use wprs_protocol::serialization::wayland::ActivationRequest;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::CursorImage;
use wprs_protocol::serialization::wayland::CursorImageStatus;
use wprs_protocol::serialization::wayland::CursorShape;
use wprs_protocol::serialization::wayland::DataRequest;
use wprs_protocol::serialization::wayland::DataSourceRequest;
use wprs_protocol::serialization::wayland::IdleInhibitRequest;
use wprs_protocol::serialization::wayland::IdleNotifyRequest;
use wprs_protocol::serialization::wayland::KeyboardEvent;
use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitRequest;
use wprs_protocol::serialization::wayland::OutputEvent;
use wprs_protocol::serialization::wayland::PointerConstraintId;
use wprs_protocol::serialization::wayland::PointerConstraintKind;
use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
use wprs_protocol::serialization::wayland::PointerConstraintRequest;
use wprs_protocol::serialization::wayland::RectangleKind;
use wprs_protocol::serialization::wayland::Region;
use wprs_protocol::serialization::wayland::RepeatInfo;
use wprs_protocol::serialization::wayland::SelectionId;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::SelectionMessage;
use wprs_protocol::serialization::wayland::SourceMetadata;
use wprs_protocol::serialization::wayland::StartDrag;
use wprs_protocol::serialization::wayland::SubSurfaceState;
use wprs_protocol::serialization::wayland::SubsurfacePosition;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::TextInputCommitAction;
use wprs_protocol::serialization::wayland::TextInputId;
use wprs_protocol::serialization::wayland::TextInputRequest;
use wprs_protocol::serialization::wayland::TextInputStateUpdate;
use wprs_protocol::serialization::wayland::ToplevelDragAttach;
use wprs_protocol::serialization::wayland::ToplevelDragStart;
use wprs_protocol::serialization::wayland::TouchEvent;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell;
use wprs_protocol::serialization::xdg_shell::DialogHint;
use xkbcommon::xkb;

use super::ClientDndHarness;
use super::HostAlphaModifierLifecycleReq;
use super::HostBackgroundEffectLifecycleReq;
use super::HostDataControlMode;
use super::HostFixesLifecycleReq;
use super::HostIdleInhibitLifecycleReq;
use super::HostIdleNotifyLifecycleReq;
use super::HostKeyboardShortcutsInhibitLifecycleReq;
use super::HostPointerConstraintLifecycleReq;
use super::HostRecordedReq;
use super::HostTabletLifecycleReq;
use super::HostTextInputLifecycleReq;
use super::HostTextInputReq;
use super::HostXdgDialogLifecycleReq;
use super::HostXdgToplevelDragLifecycleReq;
use super::make_client_surface_state;

fn drain_receiver(rx: &PriorityReceiver<SendType<Event>>) -> Vec<Event> {
    let mut out = Vec::new();
    while let Ok(msg) = rx.try_recv() {
        if let SendType::Object(ev) = msg {
            out.push(ev);
        }
    }
    out
}

fn new_full_extensions_harness() -> ClientDndHarness {
    ClientDndHarness::new_with_options_and_seat(
        HostDataControlMode::ExtV1,
        5,
        Some(2),
        false,
        Some(vec![32, 64]),
        true,
        Some(3),
        true,
        true,
        true,
        true,
        Some(2),
        true,
        true,
        true,
        true,
        true,
        Some(server_be_mgr::Capability::Blur.bits()),
        true,
        true,
        true,
        Some(2),
        7,
        true,
    )
    .0
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_reset_for_disconnect_raii_order_and_preserves_host_globals() {
    let mut h = new_full_extensions_harness();
    h.host.hold_activation_tokens = true;

    let client_id = ClientId(1);
    let s1 = WlSurfaceId(10);
    let s2 = WlSurfaceId(11);
    let sub_id = WlSurfaceId(12);
    let p1 = WlSurfaceId(13);
    let p2 = WlSurfaceId(14);
    let s1_cs = ClientSurface {
        client: client_id,
        surface: s1,
    };

    // Set up capabilities + a cursor sequence so we verify both reset.
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: true,
            ..Capabilities::default()
        })));
    h.client.input.last_cursor_seq = 99;

    // 1. Create parent toplevel S1 with alpha modifier + background blur.
    let mut s1_state = make_client_surface_state(
        client_id,
        s1,
        Some(wayland::Role::XdgToplevel(Default::default())),
    );
    s1_state.alpha_multiplier = Some(u32::MAX / 2);
    s1_state.blur_region = Some(Region::from_rects(vec![(
        RectangleKind::Add,
        Rectangle::new(0, 0, 100, 100),
    )]));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: s1_cs,
            payload: SurfaceRequestPayload::Commit(Box::new(s1_state)),
        })));

    // 2. Create child modal dialog toplevel S2 (parent = S1).
    let s2_state = make_client_surface_state(
        client_id,
        s2,
        Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
            parent: Some(s1_cs),
            dialog_hint: DialogHint::Modal,
            ..Default::default()
        })),
    );
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: s2,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(s2_state)),
        })));

    // 3. Create child subsurface attached to S1.
    let sub_state = make_client_surface_state(
        client_id,
        sub_id,
        Some(wayland::Role::SubSurface(SubSurfaceState {
            parent: s1,
            location: (10, 10).into(),
            sync: false,
        })),
    );
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sub_id,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(sub_state)),
        })));
    let mut s1_with_sub = make_client_surface_state(
        client_id,
        s1,
        Some(wayland::Role::XdgToplevel(Default::default())),
    );
    s1_with_sub.alpha_multiplier = Some(u32::MAX / 2);
    s1_with_sub.blur_region = Some(Region::from_rects(vec![(
        RectangleKind::Add,
        Rectangle::new(0, 0, 100, 100),
    )]));
    s1_with_sub.z_ordered_children = vec![
        SubsurfacePosition {
            id: s1,
            position: (0, 0).into(),
        },
        SubsurfacePosition {
            id: sub_id,
            position: (10, 10).into(),
        },
    ];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: s1_cs,
            payload: SurfaceRequestPayload::Commit(Box::new(s1_with_sub)),
        })));

    // 4. Create nested popups: S1 -> P1 -> P2.
    let positioner = xdg_shell::XdgPositioner {
        width: 80,
        height: 40,
        anchor_rect: Rectangle::new(0, 0, 10, 10),
        anchor_edges: 5,
        gravity: 8,
        constraint_adjustment: 0,
        offset: (0, 0).into(),
        reactive: false,
        parent_size: None,
        parent_configure: None,
    };
    for (popup_id, parent_id) in [(p1, s1), (p2, p1)] {
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: popup_id,
                },
                payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                    client_id,
                    popup_id,
                    Some(wayland::Role::XdgPopup(xdg_shell::XdgPopupState {
                        parent_surface_id: parent_id,
                        positioner,
                        grab_serial: None,
                        reposition_token: None,
                    })),
                ))),
            })));
    }
    h.sync();

    let s1_proto = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&s1)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let s2_proto = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&s2)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let s1_host_surface = h
        .host
        .surfaces
        .iter()
        .find(|s| s.id().protocol_id() == s1_proto)
        .unwrap()
        .clone();

    // 5. Materialize every remaining host extension proxy on S1 / S2 / seat.
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(1),
                surface: s1_cs,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: s1_cs,
            inhibit: true,
        })));
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(IdleNotifyRequest {
            timeout_ms: 5000,
            ignore_inhibitors: false,
            active: true,
        })));
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: s1_cs,
                inhibit: true,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::CreateToken {
                request_id: 7,
                serial: None,
                surface: Some(s1_cs),
                app_id: Some("org.example.app".to_string()),
            },
        )));

    // Text input entered & enabled on S1.
    h.host.ti_proxies[0].enter(&s1_host_surface);
    h.sync();
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(1),
            surface: s1_cs,
            commit_serial: 1,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        },
    )));

    // Active DnD source with xdg_toplevel_drag attached to S2.
    h.client.input.last_mouse_down_serial = Some(55);
    h.client.input.pressed_buttons.insert(272);
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 1,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: 2, // Move
                },
                origin: s1_cs,
                icon: None,
                serial: 55,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: Some(ToplevelDragAttach {
                        toplevel: ClientSurface {
                            client: client_id,
                            surface: s2,
                        },
                        offset: (5, 6).into(),
                    }),
                }),
            }),
        ))));
    assert!(h.client.selection.has_dnd_source());

    // Peer clipboard selection via ext_data_control AND host local primary offer.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(1),
            serial: None,
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    let host_primary = h.create_host_ext_dc_offer();
    host_primary.offer("text/plain;charset=utf-8".to_string());
    h.host
        .ext_dc_device
        .as_ref()
        .unwrap()
        .primary_selection(Some(&host_primary));

    // Host tablet + tool with active proximity focus on S1.
    let host_tablet = h.create_host_tablet(0);
    host_tablet.name("Pen Display".to_string());
    host_tablet.done();
    let host_tool = h.create_host_tablet_tool(0);
    host_tool._type(server_tablet_tool::Type::Pen);
    host_tool.done();
    h.sync();
    host_tool.proximity_in(10, &host_tablet, &s1_host_surface);
    host_tool.frame(100);
    h.sync();

    assert_eq!(h.client.active_idle_inhibitor_count(), 1);
    assert_eq!(h.client.active_idle_notification_count(), 1);
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 1);

    // Clear recorded lifecycle logs before triggering disconnect reset.
    h.host.pc_lifecycle.clear();
    h.host.ii_lifecycle.clear();
    h.host.in_lifecycle.clear();
    h.host.ksi_lifecycle.clear();
    h.host.am_lifecycle.clear();
    h.host.be_lifecycle.clear();
    h.host.xdg_dialog_lifecycle.clear();
    h.host.xdg_toplevel_drag_lifecycle.clear();
    h.host.ti_lifecycle.clear();
    h.host.ti_reqs.clear();
    h.host.tablet_lifecycle.clear();
    h.host.fixes_lifecycle.clear();
    h.host.reqs.clear();
    let activation_destroyed_before = h.host.activation_tokens_destroyed;

    let reason = h.client.reset_for_disconnect(DisconnectReason::PeerClosed);
    h.sync();

    assert_eq!(reason, DisconnectReason::PeerClosed);
    assert_eq!(
        h.client.disconnect_reason(),
        Some(DisconnectReason::PeerClosed)
    );
    assert!(h.client.is_transport_closed());
    assert!(h.client.remote_display.clients.is_empty());
    assert!(h.client.object_bimap.is_empty());
    assert!(h.client.capabilities.get(Duration::ZERO).is_none());
    assert_eq!(h.client.input.last_cursor_seq, 0);
    assert_eq!(h.client.active_idle_inhibitor_count(), 0);
    assert_eq!(h.client.active_idle_notification_count(), 0);
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);

    // Assert every per-surface extension proxy destroyed strictly BEFORE its wl_surface/xdg_toplevel.
    let pc_destroy = h
        .host
        .pc_lifecycle
        .iter()
        .position(|r| *r == HostPointerConstraintLifecycleReq::LockedDestroy(s1_proto))
        .expect("locked pointer constraint must be destroyed");
    let pc_surface = h
        .host
        .pc_lifecycle
        .iter()
        .position(|r| *r == HostPointerConstraintLifecycleReq::SurfaceDestroy(s1_proto))
        .expect("surface S1 must be destroyed");
    assert!(pc_destroy < pc_surface);
    assert!(
        !h.host
            .pc_lifecycle
            .contains(&HostPointerConstraintLifecycleReq::ManagerDestroy)
    );
    assert!(
        !h.host
            .pc_lifecycle
            .contains(&HostPointerConstraintLifecycleReq::PointerRelease)
    );

    let ii_destroy = h
        .host
        .ii_lifecycle
        .iter()
        .position(|r| *r == HostIdleInhibitLifecycleReq::Destroy(s1_proto))
        .expect("idle inhibitor must be destroyed");
    let ii_surface = h
        .host
        .ii_lifecycle
        .iter()
        .position(|r| *r == HostIdleInhibitLifecycleReq::SurfaceDestroy(s1_proto))
        .expect("surface S1 must be destroyed");
    assert!(ii_destroy < ii_surface);
    assert!(
        !h.host
            .ii_lifecycle
            .contains(&HostIdleInhibitLifecycleReq::ManagerDestroy)
    );

    assert!(h.host.in_lifecycle.iter().any(|r| {
        matches!(
            r,
            HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 5000,
                ignore_inhibitors: false,
                ..
            }
        )
    }));
    assert!(
        !h.host
            .in_lifecycle
            .contains(&HostIdleNotifyLifecycleReq::ManagerDestroy)
    );

    let ksi_destroy = h
        .host
        .ksi_lifecycle
        .iter()
        .position(|r| {
            matches!(
                r,
                HostKeyboardShortcutsInhibitLifecycleReq::Destroy { surface_id, .. }
                    if *surface_id == s1_proto
            )
        })
        .expect("keyboard shortcuts inhibitor must be destroyed");
    let ksi_surface = h
        .host
        .ksi_lifecycle
        .iter()
        .position(|r| *r == HostKeyboardShortcutsInhibitLifecycleReq::SurfaceDestroy(s1_proto))
        .expect("surface S1 must be destroyed");
    assert!(ksi_destroy < ksi_surface);
    assert!(
        !h.host
            .ksi_lifecycle
            .contains(&HostKeyboardShortcutsInhibitLifecycleReq::ManagerDestroy)
    );

    let am_destroy = h
        .host
        .am_lifecycle
        .iter()
        .position(|r| *r == HostAlphaModifierLifecycleReq::SurfaceDestroy(s1_proto))
        .expect("alpha modifier surface must be destroyed");
    let am_surface = h
        .host
        .am_lifecycle
        .iter()
        .position(|r| *r == HostAlphaModifierLifecycleReq::WlSurfaceDestroy(s1_proto))
        .expect("surface S1 must be destroyed");
    assert!(am_destroy < am_surface);
    assert!(
        !h.host
            .am_lifecycle
            .contains(&HostAlphaModifierLifecycleReq::ManagerDestroy)
    );

    let be_destroy = h
        .host
        .be_lifecycle
        .iter()
        .position(|r| *r == HostBackgroundEffectLifecycleReq::SurfaceDestroy(s1_proto))
        .expect("background effect surface must be destroyed");
    let be_surface = h
        .host
        .be_lifecycle
        .iter()
        .position(|r| *r == HostBackgroundEffectLifecycleReq::WlSurfaceDestroy(s1_proto))
        .expect("surface S1 must be destroyed");
    assert!(be_destroy < be_surface);
    assert!(
        !h.host
            .be_lifecycle
            .contains(&HostBackgroundEffectLifecycleReq::ManagerDestroy)
    );

    let dlg_destroy = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|r| *r == HostXdgDialogLifecycleReq::DialogDestroy(s2_proto))
        .expect("xdg_dialog_v1 must be destroyed");
    let dlg_parent_clear = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|r| {
            *r == HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: s2_proto,
                parent_surface_id: None,
            }
        })
        .expect("child toplevel parent must be cleared");
    let s1_top_destroy = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|r| *r == HostXdgDialogLifecycleReq::ToplevelDestroy(s1_proto))
        .expect("S1 toplevel must be destroyed");
    let s2_top_destroy = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|r| *r == HostXdgDialogLifecycleReq::ToplevelDestroy(s2_proto))
        .expect("S2 toplevel must be destroyed");
    assert!(dlg_destroy < s2_top_destroy);
    assert!(dlg_parent_clear < s1_top_destroy);
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::ManagerDestroy)
    );

    let src_destroy = h
        .host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| matches!(r, HostXdgToplevelDragLifecycleReq::DataSourceDestroy { .. }))
        .expect("DnD wl_data_source must be destroyed");
    let drag_destroy = h
        .host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| matches!(r, HostXdgToplevelDragLifecycleReq::DragDestroy { .. }))
        .expect("xdg_toplevel_drag_v1 must be destroyed");
    let drag_top_destroy = h
        .host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| *r == HostXdgToplevelDragLifecycleReq::ToplevelDestroy(s2_proto))
        .expect("dragged toplevel S2 must be destroyed");
    assert!(src_destroy < drag_destroy);
    assert!(drag_destroy < drag_top_destroy);
    assert!(h.host.xdg_toplevel_drag_errors.is_empty());
    assert!(
        !h.host
            .xdg_toplevel_drag_lifecycle
            .contains(&HostXdgToplevelDragLifecycleReq::ManagerDestroy)
    );

    // Text input must disable+commit while keeping the host proxy alive.
    assert_eq!(
        h.host.ti_reqs,
        vec![HostTextInputReq::Disable, HostTextInputReq::Commit]
    );
    assert!(
        !h.host
            .ti_lifecycle
            .contains(&HostTextInputLifecycleReq::Destroy)
    );
    assert!(
        !h.host
            .ti_lifecycle
            .contains(&HostTextInputLifecycleReq::ManagerDestroy)
    );

    // Pending activation token destroyed while manager stays alive.
    assert_eq!(
        h.host.activation_tokens_destroyed,
        activation_destroyed_before + 1
    );
    assert_eq!(h.host.activation_manager_destroyed, 0);

    // Host tablet devices and wl_registry stay alive across disconnect.
    assert!(
        !h.host
            .tablet_lifecycle
            .contains(&HostTabletLifecycleReq::TabletSeatDestroy)
    );
    assert!(
        !h.host
            .tablet_lifecycle
            .contains(&HostTabletLifecycleReq::TabletDestroy)
    );
    assert!(
        !h.host
            .tablet_lifecycle
            .contains(&HostTabletLifecycleReq::ToolDestroy)
    );
    assert!(
        !h.host
            .fixes_lifecycle
            .iter()
            .any(|r| matches!(r, HostFixesLifecycleReq::DestroyRegistry(_)))
    );

    // Peer clipboard selection cleared on host, while host local primary survives.
    assert!(
        h.host
            .reqs
            .contains(&HostRecordedReq::ExtDcSetSelection { has_source: false })
    );
    assert!(h.host.reqs.contains(&HostRecordedReq::ExtDcSourceDestroy));

    // All remote surfaces/roles are gone, while host globals & seats stay live.
    assert_eq!(h.server_object_count("wl_surface"), 0);
    assert_eq!(h.server_object_count("xdg_toplevel"), 0);
    assert_eq!(h.server_object_count("xdg_popup"), 0);
    assert_eq!(h.server_object_count("wl_subsurface"), 0);
    assert_eq!(h.server_object_count("wl_seat"), 1);
    assert_eq!(h.server_object_count("wl_output"), 2);
    assert_eq!(h.server_object_count("zwp_tablet_seat_v2"), 1);
    assert_eq!(h.server_object_count("zwp_text_input_v3"), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_on_transport_reconnected_replays_host_state_and_respects_session_lock() {
    let mut h = new_full_extensions_harness();
    h.client.compression_mode = CompressionMode::Hybrid {
        quality: wprs_protocol::args::JpegQuality::new(85).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    h.client.tile_cache_l2 = TileCacheConfig::from_l2_bytes(64 * 1024 * 1024);

    // Deliver host keymap, repeat_info, and modifiers.
    let xkb_ctx = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
    let keymap = xkb::Keymap::new_from_names(
        &xkb_ctx,
        "",
        "",
        "us",
        "",
        None,
        xkb::KEYMAP_COMPILE_NO_FLAGS,
    )
    .expect("compile us keymap");
    fn create_unlinked_keymap_file(bytes: &[u8]) -> File {
        static NEXT_KEYMAP_SEQ: AtomicU64 = AtomicU64::new(1);
        let path = env::temp_dir().join(format!(
            "wprs-reconnect-keymap-{}-{}",
            process::id(),
            NEXT_KEYMAP_SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        let _ = fs::remove_file(&path);
        file.write_all(bytes).unwrap();
        file.write_all(&[0]).unwrap();
        file.seek(SeekFrom::Start(0)).unwrap();
        file
    }

    let keymap_str = keymap.get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1);
    let keymap_file = create_unlinked_keymap_file(keymap_str.as_bytes());
    let keymap_len = (keymap_str.len() + 1) as u32;
    let kb = h.host.keyboard.as_ref().expect("host keyboard bound");
    kb.keymap(KeymapFormat::XkbV1, keymap_file.as_fd(), keymap_len);
    kb.repeat_info(30, 250);
    kb.modifiers(77, 1, 0, 2, 0);

    // Announce a host tablet, tool, and pad.
    let host_tablet = h.create_host_tablet(0);
    host_tablet.name("Intuos Pro".to_string());
    host_tablet.done();
    let host_tool = h.create_host_tablet_tool(0);
    host_tool._type(server_tablet_tool::Type::Pen);
    host_tool.done();
    let (host_pad, host_group, _ring, _strip, _dial) = h.create_host_tablet_pad(0, true);
    host_pad.buttons(4);
    host_group.modes(2);
    host_group.done();
    host_pad.done();

    // Advertise a host local clipboard selection via ext_data_control.
    let host_clip = h.create_host_ext_dc_offer();
    host_clip.offer("text/plain".to_string());
    h.host
        .ext_dc_device
        .as_ref()
        .unwrap()
        .selection(Some(&host_clip));
    h.sync();
    h.drain_events();

    // Set session 1 capabilities and cursor seq so reconnect must clear both.
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: false,
            ..Capabilities::default()
        })));
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
            serial: Some(1),
            seq: 50,
            status: CursorImageStatus::Named(CursorShape::Pointer),
        })));

    // Set an explicit adaptive-hybrid override so reconnect must replay it too.
    h.client.adaptive_hybrid_override = Some(false);

    let reason = h
        .client
        .reset_for_disconnect(DisconnectReason::StallTimeout);
    assert_eq!(reason, DisconnectReason::StallTimeout);

    // Reconnect while unlocked -> every host state item must replay!
    let (new_serializer, new_rx) = Serializer::new_test_client();
    h.client.on_transport_reconnected(new_serializer);
    let replayed = drain_receiver(&new_rx);

    assert!(
        replayed.contains(&Event::SetCompressionMode(CompressionMode::Hybrid {
            quality: wprs_protocol::args::JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        }))
    );
    assert!(replayed.contains(&Event::SetAdaptiveHybrid(false)));
    assert!(
        replayed.contains(&Event::SetTileCacheConfig(TileCacheConfig::from_l2_bytes(
            64 * 1024 * 1024
        )))
    );
    let new_output_positions: Vec<usize> = replayed
        .iter()
        .enumerate()
        .filter_map(|(idx, ev)| {
            matches!(ev, Event::Output(out) if matches!(out.as_ref(), OutputEvent::New(_)))
                .then_some(idx)
        })
        .collect();
    assert_eq!(new_output_positions.len(), 2);
    let sync_complete_pos = replayed
        .iter()
        .position(|ev| {
            matches!(ev, Event::Output(out) if matches!(out.as_ref(), OutputEvent::SyncComplete))
        })
        .expect("reconnect replay must emit OutputEvent::SyncComplete");
    assert!(
        new_output_positions
            .iter()
            .all(|&pos| pos < sync_complete_pos),
        "OutputEvent::SyncComplete must arrive strictly after every OutputEvent::New"
    );
    assert!(replayed.contains(&Event::ToplevelIconSizes(vec![32, 64])));
    assert!(
        replayed.iter().any(
            |ev| matches!(ev, Event::KeyboardEvent(KeyboardEvent::Keymap(s)) if !s.is_empty())
        )
    );
    assert!(
        replayed.contains(&Event::KeyboardEvent(KeyboardEvent::RepeatInfo(
            RepeatInfo::Repeat {
                rate: NonZeroU32::new(30).unwrap(),
                delay: 250,
            },
        )))
    );
    assert!(replayed.iter().any(|ev| matches!(
        ev,
        Event::KeyboardEvent(KeyboardEvent::Modifiers {
            serial: 77,
            layout_index: 0,
            ..
        })
    )));
    assert!(replayed.contains(&Event::Touch(TouchEvent::Capability(true))));
    assert!(
        replayed
            .iter()
            .any(|ev| matches!(ev, Event::Tablet(TabletEvent::TabletAdded { .. })))
    );
    assert!(
        replayed
            .iter()
            .any(|ev| matches!(ev, Event::Tablet(TabletEvent::ToolAdded { .. })))
    );
    assert!(
        replayed
            .iter()
            .any(|ev| matches!(ev, Event::Tablet(TabletEvent::PadAdded { .. })))
    );
    assert!(replayed.iter().any(|ev| matches!(
        ev,
        Event::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            mime_types,
            ..
        }) if mime_types == &vec!["text/plain".to_string()]
    )));
    assert!(!replayed.contains(&Event::SessionLocked(true)));

    // Reconnected session accepts fresh Capabilities and low cursor seq=1.
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: true,
            ..Capabilities::default()
        })));
    assert_eq!(
        h.client.capabilities.get(Duration::ZERO),
        Some(Capabilities {
            xwayland: true,
            ..Capabilities::default()
        })
    );
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
            serial: Some(1),
            seq: 1,
            status: CursorImageStatus::Named(CursorShape::Grab),
        })));
    assert_eq!(h.client.input.last_cursor_seq, 1);

    // Reconnect while host session is locked -> sends SessionLocked(true) and
    // withholds modifiers and local clipboard offers.
    h.client.set_session_locked(true);
    let _ = h.client.reset_for_disconnect(DisconnectReason::PeerClosed);
    let (locked_serializer, locked_rx) = Serializer::new_test_client();
    h.client.on_transport_reconnected(locked_serializer);
    let locked_replayed = drain_receiver(&locked_rx);

    assert!(locked_replayed.contains(&Event::SessionLocked(true)));
    assert!(
        !locked_replayed
            .iter()
            .any(|ev| matches!(ev, Event::KeyboardEvent(KeyboardEvent::Modifiers { .. })))
    );
    assert!(
        !locked_replayed
            .iter()
            .any(|ev| matches!(ev, Event::Selection(SelectionMessage::Offer { .. })))
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_stale_decode_result_from_disconnected_session_is_discarded() {
    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let old_sid = WlSurfaceId(500);
    let new_sid = WlSurfaceId(600);
    let meta = BufferMetadata {
        width: 8,
        height: 8,
        stride: 32,
        format: BufferFormat::Xrgb8888,
    };

    let make_stream = |surface: WlSurfaceId, frame_seq: u64, px: [u8; 4]| {
        let (tx, rx) = crossbeam_channel::unbounded();
        let stream = CompressedTileStream {
            header: RawBufferHeader {
                frame_seq,
                client: client_id.0,
                surface: surface.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 8,
                    h: 8,
                }],
            },
            tiles: rx,
        };
        let tile = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid(px)),
        };
        (stream, tx, tile)
    };

    // Start an in-flight decode on session 1 and hold its tile channel open.
    let (old_stream, old_tx, old_tile) = make_stream(old_sid, 11, [10, 20, 30, 255]);
    h.client.handle_request(RecvType::RawBuffer(old_stream));
    assert!(h.client.decode_pipeline.is_in_flight());

    // Disconnect mid-decode and reconnect to session 2.
    let _ = h.client.reset_for_disconnect(DisconnectReason::PeerClosed);
    assert!(!h.client.decode_pipeline.is_in_flight());
    let (new_serializer, new_rx) = Serializer::new_test_client();
    h.client.on_transport_reconnected(new_serializer);
    let _ = drain_receiver(&new_rx);

    // Release session 1's blocked tile so the worker emits a stale DecodeResult.
    old_tx.send(Ok(old_tile)).unwrap();
    drop(old_tx);
    let stale_result = h.client.decode_pipeline.recv_result_for_test().unwrap();
    assert_eq!(stale_result.frame_seq, 11);

    h.client.handle_decode_result(stale_result);

    // Stale result must create ZERO ghost surfaces and emit ZERO FrameAcks.
    assert!(h.client.remote_display.clients.is_empty());
    assert!(h.client.object_bimap.is_empty());
    assert!(!h.client.decode_pipeline.is_in_flight());
    assert!(
        !drain_receiver(&new_rx)
            .iter()
            .any(|ev| matches!(ev, Event::FrameAck { .. }))
    );

    // Session 2 Capabilities + RawBuffer decode must succeed cleanly.
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: false,
            ..Capabilities::default()
        })));
    let (new_stream, new_tx, new_tile) = make_stream(new_sid, 1, [40, 50, 60, 255]);
    new_tx.send(Ok(new_tile)).unwrap();
    drop(new_tx);
    h.client.handle_request(RecvType::RawBuffer(new_stream));
    h.client.drain_pending_decode();

    assert!(
        h.client
            .remote_display
            .clients
            .get(&client_id)
            .is_some_and(|c| c.surfaces.contains_key(&new_sid))
    );
    assert!(
        drain_receiver(&new_rx)
            .iter()
            .any(|ev| matches!(ev, Event::FrameAck { seq: 1, .. })),
        "new session decode must emit its own FrameAck",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_tile_cache_resume_token_preservation_and_dirty_invalidation() {
    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let sid = WlSurfaceId(700);
    let meta = BufferMetadata {
        width: 8,
        height: 8,
        stride: 32,
        format: BufferFormat::Xrgb8888,
    };
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let session_id = [0x42u8; 16];

    // 1. Cold session Capabilities + frame 1 with CachePut populates cache and
    //    advances the 24-byte resume token to `(session_id, 1)`.
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: false,
            xwayland_display: None,
            server_instance_id: [0u8; 16],
            remote_host_id: [0u8; 16],
            tile_cache_session_id: session_id,
            tile_cache_resumed: false,
            local_shm: false,
            ..Capabilities::default()
        })));
    assert_eq!(
        h.client.tile_cache_resume_token(),
        TileCacheResumeToken::NONE
    );

    let (tx1, rx1) = crossbeam_channel::unbounded();
    tx1.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(1)),
        payload: TilePayload::Leaf(LeafPayload::Solid([11, 22, 33, 255])),
    }))
    .unwrap();
    drop(tx1);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: client_id.0,
                surface: sid.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: Some(TileCacheConfig::DEFAULT),
                dict_ops: Vec::new(),
                cache_seq: 1,
                tile_rects: vec![rect],
            },
            tiles: rx1,
        }));
    h.client.drain_pending_decode();
    assert_eq!(
        h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
        1
    );
    let digest_seq1 = h.client.with_tile_cache_for_test(|tc| tc.state_digest());
    assert_ne!(digest_seq1, 0);
    assert_eq!(
        h.client.tile_cache_resume_token(),
        TileCacheResumeToken {
            session_id,
            last_applied_seq: 1,
            state_digest: digest_seq1,
        },
    );

    // 2. Retryable disconnect (StallTimeout) while idle preserves BOTH
    //    ClientTileCache entries and the 32-byte resume token.
    assert_eq!(
        h.client
            .reset_for_disconnect(DisconnectReason::StallTimeout),
        DisconnectReason::StallTimeout,
    );
    assert_eq!(
        h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
        1
    );
    assert_eq!(
        h.client.tile_cache_resume_token(),
        TileCacheResumeToken {
            session_id,
            last_applied_seq: 1,
            state_digest: digest_seq1,
        },
    );

    // 3. Server confirms resume -> ClientTileCache stays warm and serves a
    //    CacheHit tile directly on cache_seq = 2.
    let (new_ser, _new_rx) = Serializer::new_test_client();
    h.client.on_transport_reconnected(new_ser);
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: false,
            xwayland_display: None,
            server_instance_id: [0u8; 16],
            remote_host_id: [0u8; 16],
            tile_cache_session_id: session_id,
            tile_cache_resumed: true,
            local_shm: false,
            ..Capabilities::default()
        })));
    assert!(h.client.last_connect_tile_cache_resumed());
    assert_eq!(
        h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
        1
    );

    let (tx2, rx2) = crossbeam_channel::unbounded();
    tx2.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 1,
            region: CacheHitRegion::Full,
        }),
    }))
    .unwrap();
    drop(tx2);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: client_id.0,
                surface: sid.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 2,
                tile_rects: vec![rect],
            },
            tiles: rx2,
        }));
    h.client.drain_pending_decode();
    let digest_seq2 = h.client.with_tile_cache_for_test(|tc| tc.state_digest());
    assert_ne!(digest_seq2, digest_seq1);
    assert_eq!(
        h.client.tile_cache_resume_token(),
        TileCacheResumeToken {
            session_id,
            last_applied_seq: 2,
            state_digest: digest_seq2,
        },
    );
    let pixels = h
        .client
        .copy_active_buffer_bytes_for_test(client_id, sid)
        .unwrap();
    assert_eq!(&pixels[0..4], &[11, 22, 33, 255]);

    // 4. Mid-frame decode error (truncated tile stream) marks the cache dirty
    //    -> resume token becomes NONE and disconnect clears ClientTileCache.
    let (tx_err, rx_err) = crossbeam_channel::unbounded();
    drop(tx_err);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 2,
                client: client_id.0,
                surface: sid.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 3,
                tile_rects: vec![rect],
            },
            tiles: rx_err,
        }));
    h.client.drain_pending_decode();
    assert_eq!(
        h.client.tile_cache_resume_token(),
        TileCacheResumeToken::NONE
    );

    let _ = h.client.reset_for_disconnect(DisconnectReason::PeerClosed);
    assert_eq!(
        h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
        0
    );
    assert_eq!(
        h.client.tile_cache_resume_token(),
        TileCacheResumeToken::NONE
    );

    // 5. Terminal disconnect (`Displaced`) clears a warm ClientTileCache immediately.
    let (ser3, _rx3) = Serializer::new_test_client();
    h.client.on_transport_reconnected(ser3);
    let sid2 = [0x99u8; 16];
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: false,
            xwayland_display: None,
            server_instance_id: [0u8; 16],
            remote_host_id: [0u8; 16],
            tile_cache_session_id: sid2,
            tile_cache_resumed: false,
            local_shm: false,
            ..Capabilities::default()
        })));
    let (tx3, rx3) = crossbeam_channel::unbounded();
    tx3.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(1)),
        payload: TilePayload::Leaf(LeafPayload::Solid([44, 55, 66, 255])),
    }))
    .unwrap();
    drop(tx3);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: client_id.0,
                surface: sid.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: Some(TileCacheConfig::DEFAULT),
                dict_ops: Vec::new(),
                cache_seq: 1,
                tile_rects: vec![rect],
            },
            tiles: rx3,
        }));
    h.client.drain_pending_decode();
    assert_eq!(
        h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
        1
    );

    assert_eq!(
        h.client.reset_for_disconnect(DisconnectReason::Displaced),
        DisconnectReason::Displaced,
    );
    assert_eq!(
        h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
        0
    );
    assert_eq!(
        h.client.tile_cache_resume_token(),
        TileCacheResumeToken::NONE
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_capabilities_resumed_with_mismatched_local_state_requests_resync() {
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;

    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let sid = WlSurfaceId(710);
    let meta = BufferMetadata {
        width: 8,
        height: 8,
        stride: 32,
        format: BufferFormat::Xrgb8888,
    };
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let session_a = [0x11u8; 16];
    let session_b = [0x22u8; 16];

    let has_resync_event = |events: &[Event]| {
        events.iter().any(|ev| {
            matches!(
                ev,
                Event::Surface(SurfaceEvent {
                    surface_id: WlSurfaceId(0),
                    payload: SurfaceEventPayload::BufferResyncRequested,
                })
            )
        })
    };

    // (a) Cold client (`last_applied_cache_seq == 0`) receives unexpected
    //     `tile_cache_resumed == true` -> stays dirty and emits BufferResyncRequested.
    let (ser_a, rx_a) = Serializer::new_test_client();
    h.client.on_transport_reconnected(ser_a);
    let _ = drain_receiver(&rx_a);
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: false,
            tile_cache_session_id: session_a,
            tile_cache_resumed: true,
            ..Capabilities::default()
        })));
    assert!(!h.client.last_connect_tile_cache_resumed());
    assert_eq!(
        h.client.tile_cache_resume_token(),
        TileCacheResumeToken::NONE
    );
    assert!(
        has_resync_event(&drain_receiver(&rx_a)),
        "cold client must request BufferResyncRequested when server claims tile_cache_resumed",
    );

    // Populate slot 1 cleanly via an in-band reset frame so client is warm on `session_a`.
    let (tx1, rx1) = crossbeam_channel::unbounded();
    tx1.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(1)),
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 255])),
    }))
    .unwrap();
    drop(tx1);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: client_id.0,
                surface: sid.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: Some(TileCacheConfig::DEFAULT),
                dict_ops: Vec::new(),
                cache_seq: 1,
                tile_rects: vec![rect],
            },
            tiles: rx1,
        }));
    h.client.drain_pending_decode();
    assert_eq!(
        h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
        1
    );
    assert_eq!(h.client.tile_cache_resume_token().session_id, session_a);
    assert_eq!(h.client.tile_cache_resume_token().last_applied_seq, 1);

    // (b) Warm client on `session_a` receives `tile_cache_resumed == true` for
    //     mismatched `session_b` -> clears cache, marks dirty, emits BufferResyncRequested.
    let _ = h
        .client
        .reset_for_disconnect(DisconnectReason::StallTimeout);
    let (ser_b, rx_b) = Serializer::new_test_client();
    h.client.on_transport_reconnected(ser_b);
    let _ = drain_receiver(&rx_b);
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: false,
            tile_cache_session_id: session_b,
            tile_cache_resumed: true,
            ..Capabilities::default()
        })));
    assert!(!h.client.last_connect_tile_cache_resumed());
    assert_eq!(
        h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
        0
    );
    assert_eq!(
        h.client.tile_cache_resume_token(),
        TileCacheResumeToken::NONE
    );
    assert!(
        has_resync_event(&drain_receiver(&rx_b)),
        "mismatched session_id with tile_cache_resumed must emit BufferResyncRequested",
    );

    // (c) Recovery: server responds to resync with an in-band reset frame ->
    //     clears `tile_cache_dirty` and restores a valid resume token for `session_b`.
    let (tx2, rx2) = crossbeam_channel::unbounded();
    tx2.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(1)),
        payload: TilePayload::Leaf(LeafPayload::Solid([4, 5, 6, 255])),
    }))
    .unwrap();
    drop(tx2);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: client_id.0,
                surface: sid.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: Some(TileCacheConfig::DEFAULT),
                dict_ops: Vec::new(),
                cache_seq: 1,
                tile_rects: vec![rect],
            },
            tiles: rx2,
        }));
    h.client.drain_pending_decode();
    let tok = h.client.tile_cache_resume_token();
    assert_eq!(tok.session_id, session_b);
    assert_eq!(tok.last_applied_seq, 1);
    assert_ne!(tok.state_digest, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_in_place_window_preservation_rebind_multiflap_restart_and_input_suppression() {
    use wprs_protocol::serialization::wayland::CursorImage;
    use wprs_protocol::serialization::wayland::CursorImageStatus;

    use crate::client::alpha_modifier::dimmed_reconnecting_alpha_multiplier;

    let mut h = new_full_extensions_harness();
    h.client.title_prefix = "[remote] ".to_string();

    let instance_a = [0x11u8; 16];
    let instance_b = [0x22u8; 16];
    let client_id = ClientId(1);
    let t1 = WlSurfaceId(10);
    let s1 = WlSurfaceId(11);
    let t2 = WlSurfaceId(12);
    let t3_unconfigured = WlSurfaceId(13);
    let p1 = WlSurfaceId(14);
    let c1 = WlSurfaceId(15);
    let t1_cs = ClientSurface {
        client: client_id,
        surface: t1,
    };

    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: true,
            server_instance_id: instance_a,
            ..Default::default()
        })));

    // 1. Create configured toplevel T1 (custom alpha 0x8000_0000) + child
    //    subsurface S1, configured child toplevel T2 (default alpha),
    //    unconfigured toplevel T3, popup P1, and cursor surface C1.
    let mut t1_state = make_client_surface_state(
        client_id,
        t1,
        Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
            title: Some("Alpha".to_string()),
            ..Default::default()
        })),
    );
    t1_state.alpha_multiplier = Some(0x8000_0000);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: t1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(t1_state.clone())),
        })));

    let s1_state = make_client_surface_state(
        client_id,
        s1,
        Some(wayland::Role::SubSurface(SubSurfaceState {
            parent: t1,
            location: (4, 8).into(),
            sync: false,
        })),
    );
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: s1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(s1_state.clone())),
        })));

    t1_state.z_ordered_children = vec![
        SubsurfacePosition {
            id: t1,
            position: (0, 0).into(),
        },
        SubsurfacePosition {
            id: s1,
            position: (4, 8).into(),
        },
    ];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: t1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(t1_state.clone())),
        })));

    let t2_state = make_client_surface_state(
        client_id,
        t2,
        Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
            title: Some("Beta".to_string()),
            parent: Some(t1_cs),
            ..Default::default()
        })),
    );
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: t2,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(t2_state)),
        })));

    let t3_state = make_client_surface_state(
        client_id,
        t3_unconfigured,
        Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
            title: Some("Ghost".to_string()),
            ..Default::default()
        })),
    );
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: t3_unconfigured,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(t3_state)),
        })));

    let positioner = xdg_shell::XdgPositioner {
        width: 80,
        height: 40,
        anchor_rect: Rectangle::new(0, 0, 10, 10),
        anchor_edges: 5,
        gravity: 8,
        constraint_adjustment: 0,
        offset: (0, 0).into(),
        reactive: false,
        parent_size: None,
        parent_configure: None,
    };
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: p1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                p1,
                Some(wayland::Role::XdgPopup(xdg_shell::XdgPopupState {
                    parent_surface_id: t1,
                    positioner,
                    grab_serial: None,
                    reposition_token: None,
                })),
            ))),
        })));

    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: c1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                c1,
                Some(wayland::Role::Cursor((0, 0).into())),
            ))),
        })));
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
            serial: None,
            seq: 1,
            status: CursorImageStatus::Surface {
                client_surface: ClientSurface {
                    client: client_id,
                    surface: c1,
                },
                hotspot: (0, 0).into(),
            },
        })));

    // Mark ONLY T1 and T2 configured; T3 stays unconfigured.
    for id in [t1, t2] {
        h.client
            .remote_display
            .client(&client_id)
            .surfaces
            .get_mut(&id)
            .unwrap()
            .role
            .as_mut()
            .unwrap()
            .as_xdg_toplevel_mut()
            .unwrap()
            .configured = true;
    }
    h.sync();

    let t1_host_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&t1)
        .unwrap()
        .wl_surface()
        .id();
    let s1_host_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&s1)
        .unwrap()
        .wl_surface()
        .id();
    let t2_host_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&t2)
        .unwrap()
        .wl_surface()
        .id();
    let t1_proto = t1_host_id.protocol_id();
    let t2_proto = t2_host_id.protocol_id();
    let host_t1_surface = h
        .host
        .surfaces
        .iter()
        .find(|s| s.id().protocol_id() == t1_proto)
        .unwrap()
        .clone();

    h.host.toplevel_titles.clear();
    h.host.am_lifecycle.clear();

    // 2. Retryable disconnect with auto_reconnect=true preserves ONLY
    //    configured T1, S1, T2 and immediately destroys T3, P1, C1.
    assert_eq!(
        h.client
            .reset_for_disconnect_with_auto_reconnect(DisconnectReason::StallTimeout, true),
        DisconnectReason::StallTimeout,
    );
    h.sync();

    assert_eq!(h.client.preserved_surface_count(), 3);
    let live_ids: Vec<WlSurfaceId> = {
        let mut ids: Vec<_> = h
            .client
            .remote_display
            .clients
            .get(&client_id)
            .unwrap()
            .surfaces
            .keys()
            .copied()
            .collect();
        ids.sort_unstable_by_key(|id| id.0);
        ids
    };
    assert_eq!(live_ids, vec![t1, s1, t2]);
    assert_eq!(
        h.client
            .remote_display
            .clients
            .get(&client_id)
            .unwrap()
            .surfaces
            .get(&t1)
            .unwrap()
            .wl_surface()
            .id(),
        t1_host_id,
    );
    assert_eq!(
        h.client
            .remote_display
            .clients
            .get(&client_id)
            .unwrap()
            .surfaces
            .get(&s1)
            .unwrap()
            .wl_surface()
            .id(),
        s1_host_id,
    );
    assert_eq!(
        h.client
            .remote_display
            .clients
            .get(&client_id)
            .unwrap()
            .surfaces
            .get(&t2)
            .unwrap()
            .wl_surface()
            .id(),
        t2_host_id,
    );
    assert!(
        h.host
            .toplevel_titles
            .contains(&(t1_proto, "[reconnecting] [remote] Alpha".to_string(),))
    );
    assert!(
        h.host
            .toplevel_titles
            .contains(&(t2_proto, "[reconnecting] [remote] Beta".to_string(),))
    );
    assert!(
        h.host
            .am_lifecycle
            .contains(&HostAlphaModifierLifecycleReq::SetMultiplier {
                surface_id: t1_proto,
                factor: dimmed_reconnecting_alpha_multiplier(Some(0x8000_0000)),
            })
    );
    assert!(
        h.host
            .am_lifecycle
            .contains(&HostAlphaModifierLifecycleReq::SetMultiplier {
                surface_id: t2_proto,
                factor: dimmed_reconnecting_alpha_multiplier(None),
            })
    );

    // 3. Reconnect with SAME server_instance_id -> preserved surfaces stay
    //    mapped; input targeted at still-unrebound T1 is suppressed until T1
    //    re-binds!
    let (ser2, rx2) = Serializer::new_test_client();
    h.client.on_transport_reconnected(ser2);
    let _ = drain_receiver(&rx2);
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: true,
            server_instance_id: instance_a,
            ..Default::default()
        })));
    assert_eq!(h.client.preserved_surface_count(), 3);
    assert!(h.client.is_surface_detached(client_id, t1));

    if let Some(kbd) = h.host.keyboard.as_ref() {
        kbd.enter(101, &host_t1_surface, Vec::new());
        kbd.key(
            102,
            10,
            30,
            wayland_server::protocol::wl_keyboard::KeyState::Pressed,
        );
        kbd.key(
            103,
            11,
            30,
            wayland_server::protocol::wl_keyboard::KeyState::Released,
        );
    }
    if let Some(ptr) = h.host.pointer.as_ref() {
        ptr.enter(104, &host_t1_surface, 10.0, 10.0);
        ptr.motion(12, 15.0, 20.0);
        ptr.frame();
    }
    if let Some(swipe) = h.host.pg_swipes.first() {
        swipe.begin(105, 13, &host_t1_surface, 3);
        swipe.update(14, 5.0, 5.0);
        swipe.end(106, 15, 0);
    }
    if let Some(touch) = h.host.touch_proxies.first() {
        touch.down(107, 16, &host_t1_surface, 0, 5.0, 5.0);
        touch.frame();
        touch.up(108, 17, 0);
        touch.frame();
    }
    h.sync();
    let leaked_events = drain_receiver(&rx2);
    assert!(
        leaked_events.is_empty(),
        "No input events may leak to an un-rebound preserved surface: {leaked_events:?}",
    );

    // 4. Rebind ONLY T1 (title unchanged!), verify title & alpha restore.
    h.host.toplevel_titles.clear();
    h.host.am_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: t1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(t1_state.clone())),
        })));
    h.sync();
    assert_eq!(h.client.preserved_surface_count(), 2);
    assert!(!h.client.is_surface_detached(client_id, t1));
    assert!(
        h.host
            .toplevel_titles
            .contains(&(t1_proto, "[remote] Alpha".to_string(),))
    );
    assert!(
        h.host
            .am_lifecycle
            .contains(&HostAlphaModifierLifecycleReq::SetMultiplier {
                surface_id: t1_proto,
                factor: 0x8000_0000,
            })
    );

    // 5. Multi-flap: second retryable disconnect BEFORE InitialSyncComplete
    //    preserves ALL 3 live surfaces again (both re-bound T1 and still-
    //    preserved S1/T2) under the same server_instance_id!
    h.host.toplevel_titles.clear();
    assert_eq!(
        h.client
            .reset_for_disconnect_with_auto_reconnect(DisconnectReason::PeerClosed, true),
        DisconnectReason::PeerClosed,
    );
    h.sync();
    assert_eq!(h.client.preserved_surface_count(), 3);
    assert!(
        h.host
            .toplevel_titles
            .contains(&(t1_proto, "[reconnecting] [remote] Alpha".to_string(),))
    );

    // 6. Reconnect #2 with SAME server_instance_id: commit T1 & S1, omit T2,
    //    then send InitialSyncComplete -> T2 is pruned, T1 & S1 stay alive!
    let (ser3, _rx3) = Serializer::new_test_client();
    h.client.on_transport_reconnected(ser3);
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: true,
            server_instance_id: instance_a,
            ..Default::default()
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: t1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(t1_state)),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: s1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(s1_state)),
        })));
    h.client
        .handle_request(RecvType::Object(Request::InitialSyncComplete));
    h.sync();
    assert_eq!(h.client.preserved_surface_count(), 0);
    assert_eq!(h.client.initial_sync_completed_sessions(), 1);
    let surviving = &h
        .client
        .remote_display
        .clients
        .get(&client_id)
        .unwrap()
        .surfaces;
    assert!(surviving.contains_key(&t1));
    assert!(surviving.contains_key(&s1));
    assert!(!surviving.contains_key(&t2));
    assert_eq!(surviving.get(&t1).unwrap().wl_surface().id(), t1_host_id);
    assert_eq!(surviving.get(&s1).unwrap().wl_surface().id(), s1_host_id);

    // 7. Server restart: preserve T1 & S1 on disconnect, then Capabilities
    //    with DIFFERENT server_instance_id tears them down immediately!
    assert_eq!(
        h.client
            .reset_for_disconnect_with_auto_reconnect(DisconnectReason::StallTimeout, true),
        DisconnectReason::StallTimeout,
    );
    assert_eq!(h.client.preserved_surface_count(), 2);
    let (ser4, _rx4) = Serializer::new_test_client();
    h.client.on_transport_reconnected(ser4);
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: true,
            server_instance_id: instance_b,
            ..Default::default()
        })));
    h.sync();
    assert_eq!(h.client.preserved_surface_count(), 0);
    assert!(h.client.remote_display.clients.is_empty());
    assert!(h.client.object_bimap.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_r1_r3_r4_poll_withheld_skips_detached_and_unlock_replays_host_focus_and_clears_held_input()
{
    use std::time::Duration;
    use std::time::Instant;

    use wprs_protocol::serialization::wayland::KeyboardEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;

    let mut h = new_full_extensions_harness();
    let instance_a = [0x33u8; 16];
    let client_id = ClientId(1);
    let t1 = WlSurfaceId(101);
    let t2 = WlSurfaceId(102);

    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: false,
            server_instance_id: instance_a,
            ..Default::default()
        })));

    let make_tl = |sid: WlSurfaceId, title: &str| {
        make_client_surface_state(
            client_id,
            sid,
            Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                title: Some(title.to_string()),
                ..Default::default()
            })),
        )
    };
    let t1_state = make_tl(t1, "Win1");
    let t2_state = make_tl(t2, "Win2");
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: t1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(t1_state.clone())),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: t2,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(t2_state)),
        })));
    // Mark both toplevels configured so they preserve cleanly on disconnect.
    for id in [t1, t2] {
        h.client
            .remote_display
            .client(&client_id)
            .surfaces
            .get_mut(&id)
            .unwrap()
            .role
            .as_mut()
            .unwrap()
            .as_xdg_toplevel_mut()
            .unwrap()
            .configured = true;
    }
    h.sync();
    let t1_proto = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&t1)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let t2_proto = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&t2)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let host_t1 = h
        .host
        .surfaces
        .iter()
        .find(|s| s.id().protocol_id() == t1_proto)
        .unwrap()
        .clone();
    let host_t2 = h
        .host
        .surfaces
        .iter()
        .find(|s| s.id().protocol_id() == t2_proto)
        .unwrap()
        .clone();
    let _ = h.drain_events();

    // Deliver a host keymap so SCTK dispatches `KeyboardHandler::enter`.
    let xkb_ctx = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
    let keymap = xkb::Keymap::new_from_names(
        &xkb_ctx,
        "",
        "",
        "us",
        "",
        None,
        xkb::KEYMAP_COMPILE_NO_FLAGS,
    )
    .expect("compile us keymap");
    let keymap_str = keymap.get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1);
    static NEXT_R3_KEYMAP_SEQ: AtomicU64 = AtomicU64::new(1);
    let keymap_path = env::temp_dir().join(format!(
        "wprs-r3-keymap-{}-{}",
        process::id(),
        NEXT_R3_KEYMAP_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    let mut keymap_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&keymap_path)
        .unwrap();
    let _ = fs::remove_file(&keymap_path);
    keymap_file.write_all(keymap_str.as_bytes()).unwrap();
    keymap_file.write_all(&[0]).unwrap();
    keymap_file.seek(SeekFrom::Start(0)).unwrap();
    let keymap_len = (keymap_str.len() + 1) as u32;
    let kbd = h.host.keyboard.clone().unwrap();
    let ptr = h.host.pointer.clone().unwrap();
    kbd.keymap(KeymapFormat::XkbV1, keymap_file.as_fd(), keymap_len);
    h.sync();
    let _ = h.drain_events();

    // R4: Locking clears sent_pressed_keys / sent_pressed_buttons / pressed_buttons.
    h.client.input.sent_pressed_keys.insert(30);
    h.client.input.sent_pressed_buttons.insert(0x110);
    h.client.input.pressed_buttons.insert(0x110);
    h.client.set_session_locked(true);
    assert!(h.client.input.sent_pressed_keys.is_empty());
    assert!(h.client.input.sent_pressed_buttons.is_empty());
    assert!(h.client.input.pressed_buttons.is_empty());
    let _ = h.drain_events();

    // R3 (Path 3A): Host delivers wl_keyboard.enter(T1) and wl_pointer.enter(T2)
    // while session_locked == true -> suppressed while locked, replayed on unlock!
    kbd.enter(50, &host_t1, Vec::new());
    ptr.enter(51, &host_t2, 12.5, 34.0);
    ptr.frame();
    h.sync();
    assert!(
        h.drain_events().is_empty(),
        "Focus enter while locked must be suppressed until unlock",
    );

    h.client.set_session_locked(false);
    let unlock_events = h.drain_events();
    assert!(
        unlock_events.iter().any(|ev| matches!(
            ev,
            Event::KeyboardEvent(KeyboardEvent::Enter {
                surface_id,
                serial: 50,
                ..
            }) if *surface_id == t1
        )),
        "Unlock must replay host keyboard focus for T1: {unlock_events:?}",
    );
    assert!(
        unlock_events.iter().any(|ev| matches!(
            ev,
            Event::PointerFrame(frame)
                if frame.iter().any(|p| p.surface_id == t2
                    && matches!(p.kind, PointerEventKind::Enter { serial: 51 }))
        )),
        "Unlock must replay host pointer focus for T2: {unlock_events:?}",
    );

    // R1 + R3 (Path 3B): Preserve windows on disconnect while locked; poll_withheld_frames
    // must skip preserved/detached surfaces, and unlocking after rebind replays focus
    // (while still-detached T2 does NOT replay on unlock).
    h.client.set_session_locked(true);
    let _ = h.drain_events();
    assert_eq!(
        h.client
            .reset_for_disconnect_with_auto_reconnect(DisconnectReason::StallTimeout, true),
        DisconnectReason::StallTimeout,
    );
    assert_eq!(h.client.preserved_surface_count(), 2);

    let (ser2, rx2) = Serializer::new_test_client();
    h.client.on_transport_reconnected(ser2);
    let replayed = drain_receiver(&rx2);
    let caps_idx = replayed
        .iter()
        .position(|ev| matches!(ev, Event::HostProtocolCaps(_)))
        .expect("Reconnect initial state must emit Event::HostProtocolCaps.");
    let sync_idx = replayed
        .iter()
        .position(|ev| matches!(ev, Event::Output(out) if matches!(out.as_ref(), OutputEvent::SyncComplete)))
        .expect("Reconnect initial state must emit OutputEvent::SyncComplete.");
    assert!(
        caps_idx < sync_idx,
        "Event::HostProtocolCaps must precede OutputEvent::SyncComplete: {replayed:?}",
    );

    // Arm a withheld frame timer on preserved T1 and advance past threshold ->
    // poll_withheld_frames must skip T1 while it is still detached!
    let now = Instant::now();
    h.client
        .remote_display
        .clients
        .get_mut(&client_id)
        .unwrap()
        .surfaces
        .get_mut(&t1)
        .unwrap()
        .pause_tracker
        .on_frame_requested(now);
    h.client.poll_withheld_frames(now + Duration::from_secs(5));
    let withheld_events = drain_receiver(&rx2);
    assert!(
        !withheld_events.iter().any(|ev| matches!(
            ev,
            Event::Surface(SurfaceEvent {
                surface_id,
                payload: SurfaceEventPayload::Paused(true),
            }) if *surface_id == t1
        )),
        "poll_withheld_frames must skip detached preserved surface T1: {withheld_events:?}",
    );

    // Rebind ONLY T1 while locked (leaving T2 still preserved/detached), then unlock.
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: false,
            server_instance_id: instance_a,
            ..Default::default()
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: t1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(t1_state)),
        })));
    let _ = drain_receiver(&rx2);
    h.client.set_session_locked(false);
    let post_rebind_unlock = drain_receiver(&rx2);
    assert!(
        post_rebind_unlock.iter().any(|ev| matches!(
            ev,
            Event::KeyboardEvent(KeyboardEvent::Enter { surface_id, .. }) if *surface_id == t1
        )),
        "Unlock after rebind must replay host keyboard focus on rebound T1: {post_rebind_unlock:?}",
    );
    assert!(
        !post_rebind_unlock.iter().any(|ev| matches!(
            ev,
            Event::PointerFrame(frame) if frame.iter().any(|p| p.surface_id == t2)
        )),
        "Unlock must NOT replay host pointer focus for still-detached T2: {post_rebind_unlock:?}",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_on_system_resumed_probes_heartbeat_and_detects_long_sleep_stall() {
    use wprs_protocol::constants;
    use wprs_protocol::serialization::ClientConnectOptions;
    use wprs_protocol::time::BootTime;

    use crate::client::ReconnectConfig;

    let mut h = ClientDndHarness::new();
    let (serializer, rx, _read_tx) = Serializer::new_test_client_with_reader();
    h.client.serializer = serializer;
    let t0 = BootTime::from_duration(Duration::from_secs(1_000));
    h.client.heartbeat.reset(t0);

    let cfg = ReconnectConfig::new(
        std::path::PathBuf::from("/nonexistent/wprs-resume-test.sock"),
        ClientConnectOptions::default(),
        true,
    );
    h.client
        .start_connected_transport(cfg, None, t0)
        .expect("start_connected_transport");
    let _ = drain_receiver(&rx);

    // Short sleep (< stall timeout): `on_system_resumed` must emit an immediate
    // heartbeat probe without disconnecting.
    h.client.on_system_resumed(t0 + Duration::from_secs(2));
    let events = drain_receiver(&rx);
    assert!(
        events
            .iter()
            .any(|ev| matches!(ev, Event::Heartbeat { .. })),
        "Short resume must immediately emit a heartbeat liveness probe: {events:?}",
    );
    assert!(!h.client.is_transport_closed());

    // Long sleep (>= stall timeout): `BootTime` jump triggers immediate
    // StallTimeout disconnect and enters `WaitingBackoff`.
    let t_wake = t0 + constants::STALL_TIMEOUT + Duration::from_secs(5);
    h.client.on_system_resumed(t_wake);
    assert!(h.client.is_transport_closed());
    assert_eq!(
        h.client.disconnect_reason(),
        Some(DisconnectReason::StallTimeout),
    );
    assert_eq!(h.client.reconnect_attempts(), 0);

    // A resume event while waiting in reconnect backoff immediately cancels the
    // backoff timer and initiates a fresh connect attempt.
    h.client.on_system_resumed(t_wake + Duration::from_secs(1));
    assert_eq!(h.client.reconnect_attempts(), 1);
    h.client.stop_for_shutdown();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wire_record_zero_surfaces_resyncs_sentinel_and_restarts_warm_dial() {
    use std::fs;
    use std::os::unix::net::UnixListener;

    use crossbeam_channel::bounded;
    use wprs_protocol::constants;
    use wprs_protocol::control_server::control_reply_channel;
    use wprs_protocol::serialization::ClientConnectOptions;
    use wprs_protocol::serialization::framing::CachePut;
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::CompressedTileStream;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TileCacheConfig;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;
    use wprs_protocol::time::BootTime;

    use crate::client::ClientControlCommand;
    use crate::client::ReconnectConfig;

    let mut h = ClientDndHarness::new();
    let (serializer, rx, _read_tx) = Serializer::new_test_client_with_reader();
    h.client.serializer = serializer;

    // Warm the decode pipeline's L2 tile cache while keeping zero open surfaces
    // in `remote_display`.
    let cache_cfg = TileCacheConfig::DEFAULT;
    let meta = BufferMetadata {
        width: 8,
        height: 8,
        stride: 32,
        format: BufferFormat::Xrgb8888,
    };
    let (tx, tile_rx) = bounded(1);
    tx.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(1)),
        payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
    }))
    .unwrap();
    drop(tx);
    h.client
        .decode_pipeline
        .decode_frame(
            ClientId(1),
            WlSurfaceId(99),
            1,
            CompressedTileStream {
                header: RawBufferHeader {
                    client: 1,
                    surface: 99,
                    frame_seq: 1,
                    metadata: meta,
                    incremental: false,
                    cache_seq: 1,
                    reset_tile_cache: Some(cache_cfg),
                    dict_ops: Vec::new(),
                    copy_rects: Vec::new(),
                    tile_rects: vec![TileRect {
                        x: 0,
                        y: 0,
                        w: 8,
                        h: 8,
                    }],
                },
                tiles: tile_rx,
            },
            None,
            None,
            false,
        )
        .unwrap();
    let decoded = h.client.decode_pipeline.recv_result_for_test().unwrap();
    assert!(
        h.client
            .decode_pipeline
            .finish_in_flight(decoded.session_gen)
    );
    let _ = decoded.outcome.unwrap();

    // Part 1: Connected with 0 open surfaces and warm tile cache -> must emit
    // sentinel `WlSurfaceId(0)` `BufferResyncRequested` (never `SetTileCacheConfig`).
    let trace_a =
        std::env::temp_dir().join(format!("wprs_r6_trace6b_a_{}.wprst", std::process::id()));
    let _ = fs::remove_file(&trace_a);
    let _ = drain_receiver(&rx);
    let (reply_tx, reply_rx) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::StartWireRecord {
            path: trace_a.to_string_lossy().into_owned(),
            reply_tx,
        });
    let status = reply_rx.try_recv().unwrap().unwrap();
    assert!(status.active);
    assert!(status.awaiting_sync);
    let events = drain_receiver(&rx);
    assert!(
        events.iter().any(|ev| matches!(
            ev,
            Event::Surface(SurfaceEvent {
                surface_id,
                payload: SurfaceEventPayload::BufferResyncRequested,
            }) if *surface_id == WlSurfaceId(0)
        )),
        "StartWireRecord with 0 surfaces + warm cache must emit WlSurfaceId(0) BufferResyncRequested: {events:?}",
    );
    assert!(
        !events
            .iter()
            .any(|ev| matches!(ev, Event::SetTileCacheConfig(_))),
        "StartWireRecord with 0 surfaces must not emit no-op SetTileCacheConfig: {events:?}",
    );
    let (stop_tx, stop_rx) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::StopWireRecord { reply_tx: stop_tx });
    let _ = stop_rx.try_recv().unwrap().unwrap();
    let _ = fs::remove_file(&trace_a);

    // Part 2: Disconnected with an in-flight warm `cache_resume` dial ->
    // `StartWireRecord` must zero resume tokens and restart the dial cold.
    let sock_path =
        std::env::temp_dir().join(format!("wprs_r6_trace6b_stall_{}.sock", std::process::id()));
    let _ = fs::remove_file(&sock_path);
    let _listener = UnixListener::bind(&sock_path).unwrap();

    let t0 = BootTime::from_duration(Duration::from_secs(2_000));
    h.client.heartbeat.reset(t0);
    h.client.tile_cache_session_id = [0x42; 16];
    h.client.last_applied_cache_seq = 7;
    h.client.last_applied_cache_digest = 0xDEAD_BEEF;
    let cfg = ReconnectConfig::new(sock_path.clone(), ClientConnectOptions::default(), true);
    h.client
        .start_connected_transport(cfg, None, t0)
        .expect("start_connected_transport");
    let t_wake = t0 + constants::STALL_TIMEOUT + Duration::from_secs(5);
    h.client.on_system_resumed(t_wake);
    assert!(h.client.is_transport_closed());
    // Kick off dial #1 while warm resume token is populated; it blocks in the
    // server handshake against `_listener`.
    h.client.on_system_resumed(t_wake + Duration::from_secs(1));
    assert_eq!(h.client.reconnect_attempts(), 1);
    assert!(!h.client.tile_cache_resume_token().is_none());

    let trace_b =
        std::env::temp_dir().join(format!("wprs_r6_trace6b_b_{}.wprst", std::process::id()));
    let _ = fs::remove_file(&trace_b);
    let (reply_tx2, reply_rx2) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::StartWireRecord {
            path: trace_b.to_string_lossy().into_owned(),
            reply_tx: reply_tx2,
        });
    let status2 = reply_rx2.try_recv().unwrap().unwrap();
    assert!(status2.active);
    assert!(status2.awaiting_sync);
    assert_eq!(h.client.last_applied_cache_seq, 0);
    assert_eq!(h.client.last_applied_cache_digest, 0);
    assert!(h.client.tile_cache_resume_token().is_none());
    assert_eq!(
        h.client.reconnect_attempts(),
        2,
        "StartWireRecord must cancel warm in-flight dial and spawn cold attempt #2",
    );

    let (stop_tx2, stop_rx2) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::StopWireRecord { reply_tx: stop_tx2 });
    let _ = stop_rx2.try_recv().unwrap().unwrap();
    h.client.stop_for_shutdown();
    let _ = fs::remove_file(&trace_b);
    let _ = fs::remove_file(&sock_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_on_system_resumed_notifies_quic_dialer_network_change() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use wprs_protocol::prelude::Result as WprsResult;
    use wprs_protocol::prelude::bail;
    use wprs_protocol::serialization::ClientConnectOptions;
    use wprs_protocol::time::BootTime;
    use wprs_protocol::transport::MultiStreamConnection;
    use wprs_protocol::transport::MultiStreamDialer;
    use wprs_protocol::transport::QuicEndpoint;
    use wprs_protocol::transport::QuicHostPort;
    use wprs_protocol::transport::TransportEndpoint;

    use crate::client::ReconnectConfig;

    #[derive(Debug, Default)]
    struct CountingDialer {
        network_changes: AtomicUsize,
    }

    impl MultiStreamDialer for CountingDialer {
        fn connect(
            &self,
            _endpoint: &QuicEndpoint,
            _initial_primary_payload: &[u8],
            _timeout: Duration,
        ) -> WprsResult<MultiStreamConnection> {
            bail!("not expected to connect in resume test")
        }

        fn network_change(&self) {
            self.network_changes.fetch_add(1, Ordering::SeqCst);
        }
    }

    let dialer = Arc::new(CountingDialer::default());
    let mut h = ClientDndHarness::new();
    let (serializer, _rx, _read_tx) = Serializer::new_test_client_with_reader();
    h.client.serializer = serializer;
    let t0 = BootTime::from_duration(Duration::from_secs(1_000));
    h.client.heartbeat.reset(t0);

    let quic_ep = TransportEndpoint::Quic(
        QuicEndpoint::connect(
            &"ab".repeat(32),
            vec![QuicHostPort {
                host: "127.0.0.1".to_string(),
                port: 4443,
            }],
        )
        .unwrap(),
    );
    let cfg = ReconnectConfig::new(quic_ep, ClientConnectOptions::default(), true)
        .with_quic_dialer(Some(Arc::clone(&dialer) as Arc<dyn MultiStreamDialer>));
    h.client
        .start_connected_transport(cfg, None, t0)
        .expect("start_connected_transport");

    h.client.on_system_resumed(t0 + Duration::from_secs(1));
    assert_eq!(dialer.network_changes.load(Ordering::SeqCst), 1);

    // Non-QUIC endpoint must NOT notify the QUIC dialer on resume (e.g. after fallback).
    let mut h_unix = ClientDndHarness::new();
    let (serializer_u, _rx_u, _read_tx_u) = Serializer::new_test_client_with_reader();
    h_unix.client.serializer = serializer_u;
    h_unix.client.heartbeat.reset(t0);
    let unix_cfg = ReconnectConfig::new(
        std::path::PathBuf::from("/nonexistent/wprs-resume-unix.sock"),
        ClientConnectOptions::default(),
        true,
    )
    .with_quic_dialer(Some(Arc::clone(&dialer) as Arc<dyn MultiStreamDialer>));
    h_unix
        .client
        .start_connected_transport(unix_cfg, None, t0)
        .expect("start_connected_transport");
    h_unix.client.on_system_resumed(t0 + Duration::from_secs(1));
    assert_eq!(dialer.network_changes.load(Ordering::SeqCst), 1);

    h.client.stop_for_shutdown();
    h_unix.client.stop_for_shutdown();
}
