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

use std::env;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::AtomicU64;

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

#[test]
fn command_queue_bounds_and_deduplicates_priority_commands() {
    let q: CommandQueue<u32> = CommandQueue::with_priority_cap(2, 4);
    assert!(q.push(1));
    assert!(q.push(2));
    // Normal push stops at cap=2.
    assert!(!q.push(3));

    // Priority dedup allows headroom above cap while collapsing duplicates.
    assert!(q.push_priority_dedup(100, |&v| v == 100));
    assert!(q.push_priority_dedup(100, |&v| v == 100));
    assert_eq!(q.len(), 3);

    assert!(q.push_priority_dedup(200, |&v| v == 200));
    assert_eq!(q.len(), 4);
    // Priority cap=4 enforced strictly.
    assert!(!q.push_priority_dedup(300, |&v| v == 300));

    // Teardown barrier drops superseded items and still fits cleanly.
    assert!(q.retain_and_push_priority(|&v| v == 999, 999));
    assert_eq!(q.len(), 1);
    assert_eq!(q.pop(), Some(999));
}

#[cfg_attr(miri, ignore)]
#[test]
fn resolve_remote_sni_icon_reads_png_and_rejects_symlinks_fifos_and_oversized() {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let dir: PathBuf = env::temp_dir().join(format!(
        "shellfwd-sni-icon-test-{}-{}",
        process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // Write a valid 2x2 RGBA PNG into IconThemePath.
    let mut png_bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut png_bytes, 2, 2);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[0x12, 0x34, 0x56, 0xEE].repeat(4))
            .unwrap();
    }
    let icon_file = dir.join("badge.png");
    fs::write(&icon_file, &png_bytes).unwrap();

    // 1. IconThemePath + IconName resolves to ARGB32 pixmap.
    let mut raw = HashMap::new();
    raw.insert("Id".to_string(), owned_str_value("electron-app"));
    raw.insert(
        "IconThemePath".to_string(),
        owned_str_value(dir.to_str().unwrap()),
    );
    raw.insert("IconName".to_string(), owned_str_value("badge"));
    let (snap, _) = parse_and_resolve_dbus_sni_properties(1, &raw);
    assert_eq!(snap.icon_pixmap.len(), 1);
    assert_eq!(snap.icon_pixmap[0].width, 2);
    assert_eq!(snap.icon_pixmap[0].height, 2);
    assert_eq!(
        snap.icon_pixmap[0].argb32,
        [0xEE, 0x12, 0x34, 0x56].repeat(4),
    );

    // 2. Absolute-path IconName resolves to ARGB32 pixmap while stripping the
    //    filesystem path from `icon_name`.
    let mut abs_raw = HashMap::new();
    abs_raw.insert("Id".to_string(), owned_str_value("chromium-app"));
    abs_raw.insert(
        "IconName".to_string(),
        owned_str_value(icon_file.to_str().unwrap()),
    );
    let (abs_snap, _) = parse_and_resolve_dbus_sni_properties(2, &abs_raw);
    assert_eq!(abs_snap.icon_name, "");
    assert_eq!(abs_snap.icon_pixmap.len(), 1);
    assert_eq!(
        abs_snap.icon_pixmap[0].argb32,
        [0xEE, 0x12, 0x34, 0x56].repeat(4),
    );

    // 3. Symlink is rejected by O_NOFOLLOW.
    let link_file = dir.join("link.png");
    symlink(&icon_file, &link_file).unwrap();
    assert!(resolve_remote_icon_to_pixmap("", link_file.to_str().unwrap()).is_none());

    // 4. FIFO is rejected without blocking (O_NONBLOCK + S_IFREG check).
    let fifo_path = dir.join("pipe.png");
    nix::unistd::mkfifo(&fifo_path, Mode::from_bits_truncate(0o600)).unwrap();
    assert!(resolve_remote_icon_to_pixmap("", fifo_path.to_str().unwrap()).is_none());

    // 5. Oversized file (> MAX_REMOTE_ICON_FILE_BYTES) is rejected.
    let huge_path = dir.join("huge.png");
    fs::write(&huge_path, vec![0u8; MAX_REMOTE_ICON_FILE_BYTES + 1]).unwrap();
    assert!(resolve_remote_icon_to_pixmap("", huge_path.to_str().unwrap()).is_none());

    fs::remove_dir_all(&dir).unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn wait_for_menu_update_detects_content_change_no_change_close_and_timeout() {
    let base_snap = TrayItemSnapshot {
        item_id: 1,
        id: "app".to_string(),
        category: "ApplicationStatus".to_string(),
        title: "App".to_string(),
        status: "Active".to_string(),
        icon_name: String::new(),
        icon_pixmap: Vec::new(),
        attention_icon_name: String::new(),
        attention_icon_pixmap: Vec::new(),
        overlay_icon_name: String::new(),
        overlay_icon_pixmap: Vec::new(),
        tool_tip: None,
        item_is_menu: false,
        has_menu: true,
    };
    let state = Arc::new(Mutex::new(LocalProxiedItemState {
        snapshot: base_snap,
        menu: TrayMenuSnapshot {
            item_id: 1,
            revision: 1,
            root: TrayMenuItem::default(),
        },
        menu_update_seq: 0,
        menu_content_seq: 0,
        closed: false,
    }));
    let cv = Arc::new(Condvar::new());
    let stop_flag = AtomicBool::new(false);

    // 1. Timeout when no update arrives returns false.
    assert!(!wait_for_menu_update(
        &state,
        &cv,
        &stop_flag,
        0,
        0,
        1,
        Duration::from_millis(20),
    ));

    // 2. Concurrent content update wakes immediately and returns true.
    let s2 = Arc::clone(&state);
    let c2 = Arc::clone(&cv);
    let t = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        let mut g = s2.lock().unwrap();
        g.menu.revision = 2;
        g.menu_update_seq += 1;
        g.menu_content_seq += 1;
        drop(g);
        c2.notify_all();
    });
    assert!(wait_for_menu_update(
        &state,
        &cv,
        &stop_flag,
        0,
        0,
        1,
        Duration::from_millis(250),
    ));
    t.join().unwrap();

    // 3. Concurrent update with unchanged content returns false promptly.
    let s3 = Arc::clone(&state);
    let c3 = Arc::clone(&cv);
    let t = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        let mut g = s3.lock().unwrap();
        g.menu_update_seq += 1;
        drop(g);
        c3.notify_all();
    });
    assert!(!wait_for_menu_update(
        &state,
        &cv,
        &stop_flag,
        1,
        1,
        1,
        Duration::from_millis(250),
    ));
    t.join().unwrap();

    // 4. Close signal wakes waiter immediately without waiting for timeout.
    let s4 = Arc::clone(&state);
    let c4 = Arc::clone(&cv);
    let t = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        s4.lock().unwrap().closed = true;
        c4.notify_all();
    });
    let start = BootTime::now();
    assert!(!wait_for_menu_update(
        &state,
        &cv,
        &stop_flag,
        2,
        1,
        1,
        Duration::from_secs(2),
    ));
    assert!(
        BootTime::now()
            .checked_duration_since(start)
            .unwrap_or_default()
            < Duration::from_millis(500),
    );
    t.join().unwrap();
}
