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

#[test]
fn parse_dbus_sni_properties_extracts_pixmaps_tooltip_menu_and_strips_paths() {
    let px: Vec<DbusIconPixmap> = vec![(2, 2, vec![0xFF; 16])];
    let tt: DbusToolTip = (
        "/remote/unsafe.png".to_string(),
        vec![(1, 1, vec![0xAA, 0xBB, 0xCC, 0xDD])],
        "App Title".to_string(),
        "Connected".to_string(),
    );

    let mut raw: HashMap<String, OwnedValue> = HashMap::new();
    raw.insert("Id".to_string(), owned_str_value("my-app"));
    raw.insert("Category".to_string(), owned_str_value("Communications"));
    raw.insert("Title".to_string(), owned_str_value("My App"));
    raw.insert("Status".to_string(), owned_str_value("NeedsAttention"));
    raw.insert(
        "IconName".to_string(),
        owned_str_value("/usr/share/icons/strip-me.png"),
    );
    raw.insert(
        "IconPixmap".to_string(),
        OwnedValue::try_from(Value::from(px)).unwrap(),
    );
    raw.insert(
        "AttentionIconName".to_string(),
        owned_str_value("mail-unread"),
    );
    raw.insert(
        "ToolTip".to_string(),
        OwnedValue::try_from(Value::Structure(Structure::from(tt))).unwrap(),
    );
    raw.insert("ItemIsMenu".to_string(), OwnedValue::from(true));
    raw.insert(
        "Menu".to_string(),
        OwnedValue::from(ObjectPath::from_static_str_unchecked("/MenuBar")),
    );

    let (snap, menu_path) = parse_dbus_sni_properties(7, &raw);
    assert_eq!(snap.item_id, 7);
    assert_eq!(snap.id, "my-app");
    assert_eq!(snap.category, "Communications");
    assert_eq!(snap.title, "My App");
    assert_eq!(snap.status, "NeedsAttention");
    assert_eq!(snap.icon_name, "");
    assert_eq!(snap.icon_pixmap.len(), 1);
    assert_eq!(snap.icon_pixmap[0].width, 2);
    assert_eq!(snap.icon_pixmap[0].argb32, vec![0xFF; 16]);
    assert_eq!(snap.attention_icon_name, "mail-unread");
    assert!(snap.item_is_menu);
    assert!(snap.has_menu);
    assert_eq!(menu_path.as_deref(), Some("/MenuBar"));

    let parsed_tt = snap.tool_tip.expect("tooltip preserved");
    assert_eq!(parsed_tt.icon_name, "");
    assert_eq!(parsed_tt.icon_pixmap.len(), 1);
    assert_eq!(parsed_tt.title, "App Title");
    assert_eq!(parsed_tt.description, "Connected");

    // `/NO_DBUSMENU` and `/` mean no menu.
    raw.insert(
        "Menu".to_string(),
        OwnedValue::from(ObjectPath::from_static_str_unchecked("/NO_DBUSMENU")),
    );
    let (no_menu_snap, no_menu_path) = parse_dbus_sni_properties(8, &raw);
    assert!(!no_menu_snap.has_menu);
    assert!(no_menu_path.is_none());
}

#[test]
fn dbus_menu_layout_roundtrip_preserves_properties_icon_data_and_nesting() {
    let png_stub = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let original = TrayMenuItem {
        id: 0,
        children_display: "submenu".to_string(),
        children: vec![
            TrayMenuItem {
                id: 10,
                label: "Show Window".to_string(),
                enabled: true,
                visible: true,
                icon_name: "window-new".to_string(),
                icon_data: Some(png_stub),
                ..TrayMenuItem::default()
            },
            TrayMenuItem {
                id: 11,
                item_type: "separator".to_string(),
                ..TrayMenuItem::default()
            },
            TrayMenuItem {
                id: 12,
                label: "Preferences".to_string(),
                children_display: "submenu".to_string(),
                children: vec![TrayMenuItem {
                    id: 13,
                    label: "Mute".to_string(),
                    enabled: false,
                    toggle_type: "checkmark".to_string(),
                    toggle_state: 1,
                    ..TrayMenuItem::default()
                }],
                ..TrayMenuItem::default()
            },
        ],
        ..TrayMenuItem::default()
    };

    let tuple = tray_menu_item_to_dbus_tuple(&original, &[]);
    let parsed = parse_dbus_menu_layout(3, 5, &tuple);
    assert_eq!(parsed.item_id, 3);
    assert_eq!(parsed.revision, 5);
    assert_eq!(parsed.root, original);

    // Property filtering returns only requested keys, with `ay` signature on icon-data.
    let filtered = tray_menu_item_properties(
        &original.children[0],
        &["label".to_string(), "icon-data".to_string()],
    );
    assert_eq!(filtered.len(), 2);
    assert_eq!(
        filtered
            .get("icon-data")
            .unwrap()
            .value_signature()
            .to_string(),
        "ay",
    );
}
