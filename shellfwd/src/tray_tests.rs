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

use super::*;
use crate::protocol::validate_frame;

fn make_pixmap(width: i32, height: i32, fill: u8) -> TrayPixmap {
    TrayPixmap {
        width,
        height,
        argb32: vec![fill; (width * height * 4) as usize],
    }
}

fn make_snapshot(item_id: u32, title: &str, has_menu: bool) -> TrayItemSnapshot {
    TrayItemSnapshot {
        item_id,
        id: format!("app-{item_id}"),
        category: "ApplicationStatus".to_string(),
        title: title.to_string(),
        status: "Active".to_string(),
        icon_name: "dialog-information".to_string(),
        icon_pixmap: vec![make_pixmap(4, 4, 0xAA)],
        attention_icon_name: String::new(),
        attention_icon_pixmap: Vec::new(),
        overlay_icon_name: String::new(),
        overlay_icon_pixmap: Vec::new(),
        tool_tip: Some(TrayToolTip {
            icon_name: "dialog-information".to_string(),
            icon_pixmap: Vec::new(),
            title: title.to_string(),
            description: "Running".to_string(),
        }),
        item_is_menu: false,
        has_menu,
    }
}

fn make_menu(item_id: u32, revision: u32) -> TrayMenuSnapshot {
    TrayMenuSnapshot {
        item_id,
        revision,
        root: TrayMenuItem {
            id: 0,
            children_display: "submenu".to_string(),
            children: vec![
                TrayMenuItem {
                    id: 1,
                    label: "Open".to_string(),
                    ..TrayMenuItem::default()
                },
                TrayMenuItem {
                    id: 2,
                    label: "Submenu".to_string(),
                    children_display: "submenu".to_string(),
                    children: vec![TrayMenuItem {
                        id: 3,
                        label: "Deep".to_string(),
                        children_display: "submenu".to_string(),
                        children: vec![TrayMenuItem {
                            id: 4,
                            label: "Leaf".to_string(),
                            ..TrayMenuItem::default()
                        }],
                        ..TrayMenuItem::default()
                    }],
                    ..TrayMenuItem::default()
                },
            ],
            ..TrayMenuItem::default()
        },
    }
}

#[test]
fn parse_sni_service_arg_handles_all_three_formats_and_rejects_malformed() {
    // 1. Object path only -> (sender, service).
    assert_eq!(
        parse_sni_service_arg("/StatusNotifierItem", ":1.42").unwrap(),
        (":1.42".to_string(), "/StatusNotifierItem".to_string()),
    );
    assert_eq!(
        parse_sni_service_arg("/org/ayatana/NotificationItem/my_app", ":1.99").unwrap(),
        (
            ":1.99".to_string(),
            "/org/ayatana/NotificationItem/my_app".to_string(),
        ),
    );

    // 2. Bus name only -> (service, "/StatusNotifierItem").
    assert_eq!(
        parse_sni_service_arg("org.kde.StatusNotifierItem-1234-1", ":1.42").unwrap(),
        (
            "org.kde.StatusNotifierItem-1234-1".to_string(),
            "/StatusNotifierItem".to_string(),
        ),
    );
    assert_eq!(
        parse_sni_service_arg(":1.42", ":1.99").unwrap(),
        (":1.42".to_string(), "/StatusNotifierItem".to_string()),
    );

    // 3. Combined "<bus_name><object_path>" -> split at first '/'.
    assert_eq!(
        parse_sni_service_arg(":1.42/org/ayatana/NotificationItem/app", ":1.99").unwrap(),
        (
            ":1.42".to_string(),
            "/org/ayatana/NotificationItem/app".to_string(),
        ),
    );
    assert_eq!(
        parse_sni_service_arg("org.kde.StatusNotifierItem-7-1/CustomPath", ":1.99").unwrap(),
        (
            "org.kde.StatusNotifierItem-7-1".to_string(),
            "/CustomPath".to_string(),
        ),
    );

    // Invalid inputs rejected.
    assert!(parse_sni_service_arg("", ":1.42").is_err());
    assert!(parse_sni_service_arg("/StatusNotifierItem", "").is_err());
    assert!(parse_sni_service_arg("/StatusNotifierItem", "invalid_sender").is_err());
    assert!(parse_sni_service_arg("/bad//path", ":1.42").is_err());
    assert!(parse_sni_service_arg("/trailing/", ":1.42").is_err());
    assert!(parse_sni_service_arg("/bad path", ":1.42").is_err());
    assert!(parse_sni_service_arg("not_a_bus_name", ":1.42").is_err());
    assert!(parse_sni_service_arg("123.starts.digit", ":1.42").is_err());
    assert!(parse_sni_service_arg(":1.42/bad//path", ":1.42").is_err());
    assert!(parse_sni_service_arg("bad_name/StatusNotifierItem", ":1.42").is_err());
}

#[test]
fn proxied_paths_format_deterministically() {
    assert_eq!(proxied_item_object_path(1), "/org/wprs/shellfwd/Item/1");
    assert_eq!(proxied_menu_object_path(42), "/org/wprs/shellfwd/Menu/42");
}

#[test]
fn sanitize_tray_item_strips_remote_paths_preserves_pixmaps_and_enforces_caps() {
    let mut snap = make_snapshot(1, &"T".repeat(400), true);
    snap.id = "i".repeat(300);
    snap.category = String::new();
    snap.status = String::new();
    snap.icon_name = "/usr/share/icons/hicolor/32x32/apps/secret.png".to_string();
    snap.attention_icon_name = "file:///tmp/attn.png".to_string();
    snap.overlay_icon_name = "emblem-sync".to_string();
    snap.icon_pixmap = vec![
        TrayPixmap {
            width: 0,
            height: 16,
            argb32: Vec::new(),
        },
        make_pixmap(16, 16, 0x11),
        make_pixmap(32, 32, 0x22),
        make_pixmap(24, 24, 0x33),
        make_pixmap(48, 48, 0x44),
        make_pixmap(64, 64, 0x55),
    ];
    snap.tool_tip = Some(TrayToolTip {
        icon_name: "../evil".to_string(),
        icon_pixmap: vec![make_pixmap(8, 8, 0x99)],
        title: "A".repeat(300),
        description: "D".repeat(3000),
    });

    let clean = sanitize_tray_item_snapshot(snap);
    validate_frame(&Frame::TrayItemUpsert(clean.clone())).unwrap();
    assert_eq!(clean.id.len(), MAX_TRAY_ID_LEN);
    assert_eq!(clean.title.len(), MAX_TRAY_TITLE_LEN);
    assert_eq!(clean.category, "ApplicationStatus");
    assert_eq!(clean.status, "Active");
    assert_eq!(clean.icon_name, "");
    assert_eq!(clean.attention_icon_name, "");
    assert_eq!(clean.overlay_icon_name, "emblem-sync");
    // Invalid first pixmap dropped; remaining capped at 4 valid entries.
    assert_eq!(clean.icon_pixmap.len(), MAX_TRAY_PIXMAPS_PER_SET);
    assert_eq!(clean.icon_pixmap[0].width, 16);
    assert_eq!(clean.icon_pixmap[3].width, 48);

    let tt = clean.tool_tip.as_ref().unwrap();
    assert_eq!(tt.icon_name, "");
    assert_eq!(tt.icon_pixmap.len(), 1);
    assert_eq!(tt.title.len(), MAX_TRAY_TOOLTIP_TITLE_LEN);
    assert_eq!(tt.description.len(), MAX_TRAY_TOOLTIP_DESC_LEN);

    // Prefix application updates title and tooltip title cleanly.
    let prefixed = apply_prefix_to_tray_snapshot(Some("[dev] "), &clean);
    assert!(prefixed.title.starts_with("[dev] "));
    assert!(
        prefixed
            .tool_tip
            .as_ref()
            .unwrap()
            .title
            .starts_with("[dev] ")
    );
    assert_eq!(apply_prefix_to_tray_snapshot(None, &clean), clean);
}

#[test]
fn sanitize_tray_menu_enforces_depth_node_cap_icon_budget_and_strips_paths() {
    // Deep chain of depth 12 is pruned to MAX_MENU_DEPTH = 8.
    let mut deep = TrayMenuItem {
        id: 12,
        label: "TooDeep".to_string(),
        ..TrayMenuItem::default()
    };
    for i in (0..12).rev() {
        deep = TrayMenuItem {
            id: i,
            label: format!("N{i}"),
            icon_name: if i == 1 {
                "/remote/path/icon.png".to_string()
            } else {
                "document-open".to_string()
            },
            icon_data: if i == 1 {
                Some(vec![0x89, b'P', b'N', b'G'])
            } else if i == 2 {
                Some(vec![0u8; MAX_MENU_ICON_BYTES + 10])
            } else {
                None
            },
            toggle_state: if i == 3 { 99 } else { -1 },
            children: vec![deep],
            ..TrayMenuItem::default()
        };
    }

    let clean = sanitize_tray_menu_snapshot(TrayMenuSnapshot {
        item_id: 5,
        revision: 2,
        root: deep,
    });
    validate_frame(&Frame::TrayMenuUpdate(clean.clone())).unwrap();
    assert!(clean.root.find_node(8).is_some());
    assert!(clean.root.find_node(9).is_none());
    let n1 = clean.root.find_node(1).unwrap();
    assert_eq!(n1.icon_name, "");
    assert_eq!(n1.icon_data.as_deref(), Some(&[0x89, b'P', b'N', b'G'][..]));
    assert!(clean.root.find_node(2).unwrap().icon_data.is_none());
    assert_eq!(clean.root.find_node(3).unwrap().toggle_state, -1);

    // Wide menu with 300 children is capped at MAX_MENU_ITEMS = 256 total nodes.
    let wide = TrayMenuSnapshot {
        item_id: 6,
        revision: 1,
        root: TrayMenuItem {
            id: 0,
            children: (1..=300)
                .map(|i| TrayMenuItem {
                    id: i,
                    label: format!("Item {i}"),
                    ..TrayMenuItem::default()
                })
                .collect(),
            ..TrayMenuItem::default()
        },
    };
    let clean_wide = sanitize_tray_menu_snapshot(wide);
    validate_frame(&Frame::TrayMenuUpdate(clean_wide.clone())).unwrap();
    assert_eq!(clean_wide.root.children.len(), MAX_MENU_ITEMS - 1);
}

#[test]
fn tray_menu_find_subtree_and_collect_nodes_respect_recursion_depth() {
    let menu = make_menu(1, 7);

    // Depth 0 -> node with no children.
    let d0 = menu.root.find_subtree(0, 0).unwrap();
    assert_eq!(d0.id, 0);
    assert!(d0.children.is_empty());

    // Depth 1 -> direct children only.
    let d1 = menu.root.find_subtree(0, 1).unwrap();
    assert_eq!(d1.children.len(), 2);
    assert_eq!(d1.children[1].id, 2);
    assert!(d1.children[1].children.is_empty());

    // Depth -1 -> full subtree from parent_id = 2.
    let sub = menu.root.find_subtree(2, -1).unwrap();
    assert_eq!(sub.id, 2);
    assert_eq!(sub.children.len(), 1);
    assert_eq!(sub.children[0].id, 3);
    assert_eq!(sub.children[0].children[0].id, 4);

    // Missing parent_id -> None.
    assert!(menu.root.find_subtree(999, -1).is_none());

    // collect_nodes visits every node in pre-order.
    let mut all = Vec::new();
    menu.root.collect_nodes(&mut all);
    let ids: Vec<i32> = all.iter().map(|n| n.id).collect();
    assert_eq!(ids, vec![0, 1, 2, 3, 4]);
}

#[test]
fn remote_tray_registry_lifecycle_eviction_vanish_and_replay() {
    let mut reg = RemoteTrayRegistry::new(2);
    assert!(reg.is_empty());

    // Register item 1 (well-known bus name owned by :1.10).
    let r1 = reg.register(
        "org.kde.StatusNotifierItem-10-1".to_string(),
        ":1.10".to_string(),
        "/StatusNotifierItem".to_string(),
    );
    assert_eq!(r1.item_id, 1);
    assert!(r1.inserted);
    assert!(r1.evicted.is_none());

    // Re-registering same (bus_name, object_path) reuses item_id and updates owner.
    let r1_dup = reg.register(
        "org.kde.StatusNotifierItem-10-1".to_string(),
        ":1.11".to_string(),
        "/StatusNotifierItem".to_string(),
    );
    assert_eq!(r1_dup.item_id, 1);
    assert!(!r1_dup.inserted);
    assert_eq!(reg.get(1).unwrap().owner, ":1.11");

    // Register item 2 (unique name with Ayatana path).
    let r2 = reg.register(
        ":1.20".to_string(),
        ":1.20".to_string(),
        "/org/ayatana/NotificationItem/app".to_string(),
    );
    assert_eq!(r2.item_id, 2);
    assert!(r2.evicted.is_none());
    assert_eq!(reg.len(), 2);

    // Populate snapshots + menu and verify replay_frames order.
    let s1 = reg
        .update_snapshot(
            1,
            Some("/MenuBar".to_string()),
            make_snapshot(1, "One", true),
        )
        .unwrap();
    let m1 = reg.update_menu(1, make_menu(1, 2)).unwrap();
    let s2 = reg
        .update_snapshot(2, None, make_snapshot(2, "Two", false))
        .unwrap();
    assert_eq!(
        reg.replay_frames(),
        vec![
            Frame::TrayItemUpsert(s1),
            Frame::TrayMenuUpdate(m1),
            Frame::TrayItemUpsert(s2),
        ],
    );

    // Signal lookups match by unique owner or bus name.
    assert_eq!(
        reg.find_by_item_signal(":1.11", "/StatusNotifierItem"),
        vec![1],
    );
    assert_eq!(reg.find_by_menu_signal(":1.11", "/MenuBar"), vec![1]);
    assert_eq!(
        reg.find_by_item_signal(":1.20", "/org/ayatana/NotificationItem/app"),
        vec![2],
    );

    // Registering a 3rd item with cap=2 evicts oldest item (item 1).
    let r3 = reg.register(
        ":1.20".to_string(),
        ":1.20".to_string(),
        "/org/ayatana/NotificationItem/second".to_string(),
    );
    assert_eq!(r3.item_id, 3);
    assert_eq!(r3.evicted.as_ref().unwrap().item_id, 1);
    assert_eq!(reg.len(), 2);
    assert!(reg.get(1).is_none());
    assert_eq!(
        reg.registered_services(),
        vec![
            ":1.20/org/ayatana/NotificationItem/app".to_string(),
            ":1.20/org/ayatana/NotificationItem/second".to_string(),
        ],
    );

    // Vanishing owner :1.20 removes BOTH items owned by :1.20 in order.
    let vanished = reg.remove_by_name_vanished(":1.20");
    let vanished_ids: Vec<u32> = vanished.iter().map(|e| e.item_id).collect();
    assert_eq!(vanished_ids, vec![2, 3]);
    assert!(reg.is_empty());
    assert!(reg.replay_frames().is_empty());
}
