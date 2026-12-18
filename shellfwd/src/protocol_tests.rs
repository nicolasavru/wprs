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

use std::io::Cursor;

use super::*;

fn sample_rgba_image(width: i32, height: i32) -> NotificationImage {
    let rowstride = width * 4;
    let data = vec![0xAA; (height * rowstride) as usize];
    NotificationImage {
        width,
        height,
        rowstride,
        has_alpha: true,
        bits_per_sample: 8,
        channels: 4,
        data,
    }
}

fn sample_notify_request() -> NotifyRequest {
    NotifyRequest {
        remote_id: 7,
        replaces_remote_id: 3,
        app_name: "Firefox".to_string(),
        app_icon: "firefox".to_string(),
        summary: "Download complete".to_string(),
        body: "report.pdf saved".to_string(),
        actions: vec![
            "default".to_string(),
            "Open".to_string(),
            "show".to_string(),
            "Show in folder".to_string(),
        ],
        hints: NotificationHints {
            urgency: Some(2),
            category: Some("transfer.complete".to_string()),
            desktop_entry: Some("firefox".to_string()),
            transient: Some(false),
            resident: Some(true),
            action_icons: Some(false),
            suppress_sound: Some(true),
            sound_name: Some("complete".to_string()),
            image_data: Some(sample_rgba_image(4, 3)),
            image_path: Some("dialog-information".to_string()),
        },
        expire_timeout: 5000,
    }
}

#[test]
fn header_roundtrip_and_invalid_magic() {
    let mut wire = Vec::new();
    write_header(&mut wire).unwrap();
    assert_eq!(wire, MAGIC_HEADER);

    read_header(&mut Cursor::new(&wire)).unwrap();

    let mut bad = wire.clone();
    bad[8] = 0x02;
    let err = read_header(&mut Cursor::new(&bad)).unwrap_err();
    assert!(matches!(err, ProtocolError::InvalidMagic(_)));
}

fn sample_tray_pixmap(width: i32, height: i32, fill: u8) -> TrayPixmap {
    TrayPixmap {
        width,
        height,
        argb32: vec![fill; (width * height * 4) as usize],
    }
}

fn sample_tray_item_snapshot(item_id: u32) -> TrayItemSnapshot {
    TrayItemSnapshot {
        item_id,
        id: "slack".to_string(),
        category: "Communications".to_string(),
        title: "Slack".to_string(),
        status: "Active".to_string(),
        icon_name: "slack".to_string(),
        icon_pixmap: vec![sample_tray_pixmap(16, 16, 0xCC)],
        attention_icon_name: "mail-unread".to_string(),
        attention_icon_pixmap: vec![sample_tray_pixmap(8, 8, 0xEE)],
        overlay_icon_name: String::new(),
        overlay_icon_pixmap: Vec::new(),
        tool_tip: Some(TrayToolTip {
            icon_name: "slack".to_string(),
            icon_pixmap: vec![sample_tray_pixmap(4, 4, 0x55)],
            title: "Slack".to_string(),
            description: "2 unread messages".to_string(),
        }),
        item_is_menu: false,
        has_menu: true,
    }
}

fn sample_tray_menu_snapshot(item_id: u32) -> TrayMenuSnapshot {
    TrayMenuSnapshot {
        item_id,
        revision: 3,
        root: TrayMenuItem {
            id: 0,
            children_display: "submenu".to_string(),
            children: vec![
                TrayMenuItem {
                    id: 1,
                    label: "Open".to_string(),
                    icon_name: "window-new".to_string(),
                    icon_data: Some(vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]),
                    ..TrayMenuItem::default()
                },
                TrayMenuItem {
                    id: 2,
                    item_type: "separator".to_string(),
                    ..TrayMenuItem::default()
                },
                TrayMenuItem {
                    id: 3,
                    label: "Notifications".to_string(),
                    toggle_type: "checkmark".to_string(),
                    toggle_state: 1,
                    ..TrayMenuItem::default()
                },
            ],
            ..TrayMenuItem::default()
        },
    }
}

#[test]
fn all_frame_variants_roundtrip() {
    let frames = [
        Frame::ClientHello {
            capabilities: CAP_NOTIFICATIONS | CAP_TRAY,
        },
        Frame::ServerHello {
            capabilities: CAP_NOTIFICATIONS | CAP_TRAY,
        },
        Frame::Notify(sample_notify_request()),
        Frame::CloseNotification { remote_id: 42 },
        Frame::NotificationActivationToken {
            remote_id: 42,
            token: "host-notif-tok-123".to_string(),
        },
        Frame::ActionInvoked {
            remote_id: 42,
            action_key: "open".to_string(),
        },
        Frame::NotificationClosed {
            remote_id: 42,
            reason: 2,
        },
        Frame::CapabilitiesUpdate {
            capabilities: vec![
                "body".to_string(),
                "actions".to_string(),
                "icon-static".to_string(),
            ],
        },
        Frame::TrayItemUpsert(sample_tray_item_snapshot(1)),
        Frame::TrayItemRemoved { item_id: 1 },
        Frame::TrayMenuUpdate(sample_tray_menu_snapshot(1)),
        Frame::TrayMenuRefreshRequest {
            item_id: 1,
            parent_id: 0,
        },
        Frame::TrayProvideActivationToken {
            item_id: 1,
            token: "host-tray-tok-99".to_string(),
        },
        Frame::TrayItemAction {
            item_id: 1,
            action: TrayActionKind::Activate { x: 120, y: 24 },
        },
        Frame::TrayItemAction {
            item_id: 1,
            action: TrayActionKind::SecondaryActivate { x: 10, y: 20 },
        },
        Frame::TrayItemAction {
            item_id: 1,
            action: TrayActionKind::ContextMenu { x: 30, y: 40 },
        },
        Frame::TrayItemAction {
            item_id: 1,
            action: TrayActionKind::Scroll {
                delta: -120,
                orientation: "vertical".to_string(),
            },
        },
        Frame::TrayMenuEvent(TrayMenuEvent {
            item_id: 1,
            menu_item_id: 3,
            event_id: "clicked".to_string(),
            timestamp: 99,
        }),
        Frame::ThemeUpdate(AppearanceSettings {
            color_scheme: 1,
            contrast: 1,
            accent_color: Some([0.2, 0.4, 0.8]),
            reduced_motion: 1,
            font_name: Some("Cantarell 11".to_string()),
            text_scaling_factor: Some(1.25),
            cursor_theme: Some("Adwaita".to_string()),
            cursor_size: Some(24),
            enable_animations: Some(false),
            overlay_scrolling: Some(true),
            font_hinting: Some(FontHinting::Slight),
            font_antialiasing: Some(FontAntialiasing::Rgba),
            font_rgba_order: Some(FontRgbaOrder::Rgb),
            lcdfilter: Some(FontLcdFilter::Default),
            button_layout: Some("appmenu:minimize,maximize,close".to_string()),
        }),
        Frame::Ping,
        Frame::Pong,
        Frame::Error("Something went wrong".to_string()),
    ];

    let mut wire = Vec::new();
    for frame in &frames {
        write_frame(&mut wire, frame).unwrap();
    }

    let mut cursor = Cursor::new(&wire);
    for expected in &frames {
        let decoded = read_frame(&mut cursor).unwrap();
        assert_eq!(&decoded, expected);
    }
    assert_eq!(cursor.position() as usize, wire.len());
}

#[test]
fn frame_decoder_handles_chunked_delivery_and_compaction() {
    let first = Frame::ClientHello {
        capabilities: CAP_NOTIFICATIONS,
    };
    let second = Frame::Notify(sample_notify_request());
    let third = Frame::Ping;

    let mut wire = Vec::new();
    encode_frame(&first, &mut wire).unwrap();
    encode_frame(&second, &mut wire).unwrap();
    encode_frame(&third, &mut wire).unwrap();

    let mut decoder = FrameDecoder::new();
    let mut decoded = Vec::new();
    for chunk in wire.chunks(3) {
        decoder.push_bytes(chunk).unwrap();
        while let Some(frame) = decoder.next_frame().unwrap() {
            decoded.push(frame);
        }
    }
    assert_eq!(decoded, vec![first, second, third]);
    assert_eq!(decoder.buffered_len(), 0);
}

#[test]
fn rejects_oversized_and_zero_length_headers_before_allocating() {
    // 2 MiB + 1 byte must be rejected immediately from the 4-byte header.
    let too_big = ((MAX_FRAME_LEN as u32) + 1).to_be_bytes();
    let err = read_frame(&mut Cursor::new(too_big)).unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::FrameTooLarge { len } if len == MAX_FRAME_LEN + 1
    ));

    let mut decoder = FrameDecoder::new();
    decoder.push_bytes(&too_big).unwrap();
    let err = decoder.next_frame().unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::FrameTooLarge { len } if len == MAX_FRAME_LEN + 1
    ));

    let zero_hdr = 0u32.to_be_bytes();
    assert!(matches!(
        read_frame(&mut Cursor::new(zero_hdr)),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    let mut decoder = FrameDecoder::new();
    decoder.push_bytes(&zero_hdr).unwrap();
    assert!(matches!(
        decoder.next_frame(),
        Err(ProtocolError::InvalidPayload { .. })
    ));
}

#[test]
fn frame_decoder_enforces_buffer_limit_and_compacts() {
    let mut decoder = FrameDecoder::with_max_buffer_bytes(64);
    let ping = encode_frame_vec(&Frame::Ping).unwrap();
    assert!(ping.len() < 32);

    // Repeated push+drain succeeds indefinitely under the small cap.
    for _ in 0..20 {
        decoder.push_bytes(&ping).unwrap();
        assert!(decoder.has_complete_frame());
        assert_eq!(decoder.next_frame().unwrap(), Some(Frame::Ping));
    }
    assert_eq!(decoder.buffered_len(), 0);

    // Pushing unconsumed bytes past the cap fails immediately without growing.
    let err = decoder.push_bytes(&[0u8; 65]).unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::BufferLimitExceeded {
            buffered: 65,
            limit: 64
        }
    ));
    assert_eq!(decoder.buffered_len(), 0);
}

#[test]
fn rejects_corrupt_cbor_and_trailing_bytes() {
    assert!(matches!(
        decode_frame_payload(&[0xFF, 0xFF]),
        Err(ProtocolError::InvalidPayload { .. })
    ));

    let mut encoded = encode_frame_vec(&Frame::Ping).unwrap();
    let mut payload = encoded[FRAME_HEADER_LEN..].to_vec();
    payload.push(0x00);
    assert!(matches!(
        decode_frame_payload(&payload),
        Err(ProtocolError::InvalidPayload { .. })
    ));

    // Re-encode with the trailing byte inside the length prefix.
    encoded.clear();
    encoded.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    encoded.extend_from_slice(&payload);
    assert!(matches!(
        read_frame(&mut Cursor::new(&encoded)),
        Err(ProtocolError::InvalidPayload { .. })
    ));
}

#[test]
fn max_size_512x512_rgba_image_fits_inside_frame_limit() {
    let img = sample_rgba_image(512, 512);
    assert_eq!(img.data.len(), MAX_IMAGE_BYTES);
    img.validate().unwrap();

    let mut req = sample_notify_request();
    req.hints.image_data = Some(img);
    let encoded = encode_frame_vec(&Frame::Notify(req.clone())).unwrap();
    let payload_len = encoded.len() - FRAME_HEADER_LEN;
    assert!(
        payload_len <= MAX_FRAME_LEN,
        "1 MiB RGBA image encoded to {payload_len} bytes (> {MAX_FRAME_LEN})",
    );
    // Native CBOR byte string keeps overhead tiny (well under 1.05 MiB).
    assert!(payload_len < MAX_IMAGE_BYTES + 4096);

    let decoded = read_frame(&mut Cursor::new(&encoded)).unwrap();
    assert_eq!(decoded, Frame::Notify(req));
}

#[test]
fn notification_image_validation_checks_bounds_stride_and_overflow() {
    // Valid RGB (3 channels, no alpha) with padded rowstride and unpadded last row.
    let rgb = NotificationImage {
        width: 3,
        height: 2,
        rowstride: 12,
        has_alpha: false,
        bits_per_sample: 8,
        channels: 3,
        data: vec![1u8; 12 + 9],
    };
    rgb.validate().unwrap();

    // Missing 1 byte from last row.
    let mut short = rgb.clone();
    short.data.pop();
    assert!(short.validate().is_err());

    // Dimension bounds.
    let mut zero_w = rgb.clone();
    zero_w.width = 0;
    assert!(zero_w.validate().is_err());

    let mut neg_h = rgb.clone();
    neg_h.height = -1;
    assert!(neg_h.validate().is_err());

    let mut huge_dim = sample_rgba_image(1, 1);
    huge_dim.width = MAX_IMAGE_DIM + 1;
    assert!(huge_dim.validate().is_err());

    // bits_per_sample != 8.
    let mut bps16 = rgb.clone();
    bps16.bits_per_sample = 16;
    assert!(bps16.validate().is_err());

    // channels mismatch with has_alpha.
    let mut bad_ch = rgb.clone();
    bad_ch.has_alpha = true;
    assert!(bad_ch.validate().is_err());

    // rowstride < width * channels.
    let mut small_stride = rgb;
    small_stride.rowstride = 8;
    assert!(small_stride.validate().is_err());

    // Huge rowstride on 1-row image rejected to protect local daemons.
    let huge_stride = NotificationImage {
        width: 1,
        height: 1,
        rowstride: i32::MAX,
        has_alpha: true,
        bits_per_sample: 8,
        channels: 4,
        data: vec![0; 4],
    };
    assert!(huge_stride.validate().is_err());

    // Data > 1 MiB.
    let mut over_cap = sample_rgba_image(512, 512);
    over_cap.data.push(0);
    assert!(over_cap.validate().is_err());
}

#[test]
fn frame_validation_rejects_invalid_fields() {
    let mut zero_id = sample_notify_request();
    zero_id.remote_id = 0;
    assert!(validate_frame(&Frame::Notify(zero_id)).is_err());

    let mut odd_actions = sample_notify_request();
    odd_actions.actions = vec!["only_key".to_string()];
    assert!(validate_frame(&Frame::Notify(odd_actions)).is_err());

    let mut too_many_actions = sample_notify_request();
    too_many_actions.actions = vec!["a".to_string(); MAX_ACTIONS_ENTRIES + 2];
    assert!(validate_frame(&Frame::Notify(too_many_actions)).is_err());

    let mut bad_urgency = sample_notify_request();
    bad_urgency.hints.urgency = Some(3);
    assert!(validate_frame(&Frame::Notify(bad_urgency)).is_err());

    let mut path_icon = sample_notify_request();
    path_icon.app_icon = "/usr/share/icons/foo.png".to_string();
    assert!(validate_frame(&Frame::Notify(path_icon)).is_err());

    let mut uri_image_path = sample_notify_request();
    uri_image_path.hints.image_path = Some("file:///tmp/secret.png".to_string());
    assert!(validate_frame(&Frame::Notify(uri_image_path)).is_err());

    for bad_ident in [
        "../evil",
        "/usr/share/applications/foo.desktop",
        "dir\\name",
        "file:foo",
        "bad name",
        "bad\nname",
        "",
    ] {
        let mut bad_de = sample_notify_request();
        bad_de.hints.desktop_entry = Some(bad_ident.to_string());
        assert!(
            validate_frame(&Frame::Notify(bad_de)).is_err(),
            "desktop_entry should reject {bad_ident:?}",
        );

        let mut bad_sound = sample_notify_request();
        bad_sound.hints.sound_name = Some(bad_ident.to_string());
        assert!(
            validate_frame(&Frame::Notify(bad_sound)).is_err(),
            "sound_name should reject {bad_ident:?}",
        );
    }

    assert!(validate_frame(&Frame::CloseNotification { remote_id: 0 }).is_err());
    assert!(
        validate_frame(&Frame::ActionInvoked {
            remote_id: 1,
            action_key: String::new(),
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::NotificationClosed {
            remote_id: 0,
            reason: 1,
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::CapabilitiesUpdate {
            capabilities: vec!["bad\ncap".to_string()],
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::NotificationActivationToken {
            remote_id: 0,
            token: "tok".to_string(),
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::NotificationActivationToken {
            remote_id: 1,
            token: String::new(),
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::NotificationActivationToken {
            remote_id: 1,
            token: "bad\0tok".to_string(),
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::NotificationActivationToken {
            remote_id: 1,
            token: "x".repeat(MAX_ACTIVATION_TOKEN_LEN + 1),
        })
        .is_err()
    );
}

#[test]
fn tray_pixmap_and_menu_icon_use_native_cbor_bytes_and_enforce_bounds() {
    // 256x256 ARGB32 pixmap is exactly 256 KiB and encodes with tiny overhead.
    let max_pm = sample_tray_pixmap(256, 256, 0xAB);
    assert_eq!(max_pm.argb32.len(), MAX_TRAY_PIXMAP_BYTES);
    max_pm.validate().unwrap();

    let mut snap = sample_tray_item_snapshot(1);
    snap.icon_pixmap = vec![max_pm];
    snap.attention_icon_pixmap.clear();
    snap.tool_tip = None;
    let encoded = encode_frame_vec(&Frame::TrayItemUpsert(snap.clone())).unwrap();
    let payload_len = encoded.len() - FRAME_HEADER_LEN;
    assert!(
        payload_len < MAX_TRAY_PIXMAP_BYTES + 2048,
        "TrayPixmap CBOR overhead too high: {payload_len} bytes",
    );
    assert_eq!(
        read_frame(&mut Cursor::new(&encoded)).unwrap(),
        Frame::TrayItemUpsert(snap),
    );

    // 64 KiB PNG icon_data encodes with tiny overhead as native CBOR byte string.
    let mut menu = sample_tray_menu_snapshot(1);
    menu.root.children[0].icon_data = Some(vec![0x42; MAX_MENU_ICON_BYTES]);
    let encoded_menu = encode_frame_vec(&Frame::TrayMenuUpdate(menu.clone())).unwrap();
    let menu_payload_len = encoded_menu.len() - FRAME_HEADER_LEN;
    assert!(
        menu_payload_len < MAX_MENU_ICON_BYTES + 2048,
        "TrayMenuItem icon_data CBOR overhead too high: {menu_payload_len} bytes",
    );
    assert_eq!(
        read_frame(&mut Cursor::new(&encoded_menu)).unwrap(),
        Frame::TrayMenuUpdate(menu),
    );

    // Pixmap validation rejects invalid dims and mismatched byte length.
    let mut zero_w = sample_tray_pixmap(1, 1, 0);
    zero_w.width = 0;
    assert!(zero_w.validate().is_err());

    let mut neg_h = sample_tray_pixmap(1, 1, 0);
    neg_h.height = -1;
    assert!(neg_h.validate().is_err());

    let mut over_dim = sample_tray_pixmap(1, 1, 0);
    over_dim.width = MAX_TRAY_PIXMAP_DIM + 1;
    assert!(over_dim.validate().is_err());

    let mut bad_len = sample_tray_pixmap(2, 2, 0);
    bad_len.argb32.pop();
    assert!(bad_len.validate().is_err());
}

#[test]
fn tray_frame_validation_rejects_oversized_depth_nodes_paths_and_zero_ids() {
    let mut zero_item = sample_tray_item_snapshot(0);
    assert!(validate_frame(&Frame::TrayItemUpsert(zero_item.clone())).is_err());
    zero_item.item_id = 1;

    // Unsafe filesystem path in icon_name / tooltip icon_name rejected.
    let mut path_icon = zero_item.clone();
    path_icon.icon_name = "/usr/share/pixmaps/app.png".to_string();
    assert!(validate_frame(&Frame::TrayItemUpsert(path_icon)).is_err());

    let mut tt_uri = zero_item.clone();
    tt_uri.tool_tip.as_mut().unwrap().icon_name = "file:///tmp/x.png".to_string();
    assert!(validate_frame(&Frame::TrayItemUpsert(tt_uri)).is_err());

    // > 4 pixmaps in one icon set rejected.
    let mut too_many_pm = zero_item;
    too_many_pm.icon_pixmap = vec![sample_tray_pixmap(2, 2, 1); MAX_TRAY_PIXMAPS_PER_SET + 1];
    assert!(validate_frame(&Frame::TrayItemUpsert(too_many_pm)).is_err());

    // Zero item_id and malformed activation token rejected across all tray frames.
    assert!(validate_frame(&Frame::TrayItemRemoved { item_id: 0 }).is_err());
    assert!(
        validate_frame(&Frame::TrayMenuRefreshRequest {
            item_id: 0,
            parent_id: 0,
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::TrayProvideActivationToken {
            item_id: 0,
            token: "tok".to_string(),
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::TrayProvideActivationToken {
            item_id: 1,
            token: "bad\ntok".to_string(),
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::TrayItemAction {
            item_id: 0,
            action: TrayActionKind::Activate { x: 0, y: 0 },
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::TrayItemAction {
            item_id: 1,
            action: TrayActionKind::Scroll {
                delta: 1,
                orientation: String::new(),
            },
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::TrayMenuEvent(TrayMenuEvent {
            item_id: 1,
            menu_item_id: 1,
            event_id: "bad\nevent".to_string(),
            timestamp: 0,
        }))
        .is_err()
    );

    // Menu depth boundary: depth == MAX_MENU_DEPTH passes, depth == MAX_MENU_DEPTH + 1 fails.
    let make_nested = |depth: usize| {
        let mut node = TrayMenuItem {
            id: depth as i32,
            label: "Leaf".to_string(),
            ..TrayMenuItem::default()
        };
        for d in (0..depth).rev() {
            node = TrayMenuItem {
                id: d as i32,
                label: format!("L{d}"),
                children_display: "submenu".to_string(),
                children: vec![node],
                ..TrayMenuItem::default()
            };
        }
        TrayMenuSnapshot {
            item_id: 1,
            revision: 1,
            root: node,
        }
    };
    validate_frame(&Frame::TrayMenuUpdate(make_nested(MAX_MENU_DEPTH))).unwrap();
    assert!(validate_frame(&Frame::TrayMenuUpdate(make_nested(MAX_MENU_DEPTH + 1))).is_err());

    // Menu node count boundary: MAX_MENU_ITEMS passes, MAX_MENU_ITEMS + 1 fails.
    let make_wide = |total_nodes: usize| {
        let children = (1..total_nodes)
            .map(|i| TrayMenuItem {
                id: i as i32,
                label: format!("Item {i}"),
                ..TrayMenuItem::default()
            })
            .collect();
        TrayMenuSnapshot {
            item_id: 1,
            revision: 1,
            root: TrayMenuItem {
                id: 0,
                children,
                ..TrayMenuItem::default()
            },
        }
    };
    validate_frame(&Frame::TrayMenuUpdate(make_wide(MAX_MENU_ITEMS))).unwrap();
    assert!(validate_frame(&Frame::TrayMenuUpdate(make_wide(MAX_MENU_ITEMS + 1))).is_err());

    // Oversized icon_data (> 64 KiB) rejected.
    let mut big_icon_menu = sample_tray_menu_snapshot(1);
    big_icon_menu.root.children[0].icon_data = Some(vec![0u8; MAX_MENU_ICON_BYTES + 1]);
    assert!(validate_frame(&Frame::TrayMenuUpdate(big_icon_menu)).is_err());

    // Invalid toggle_state rejected.
    let mut bad_toggle = sample_tray_menu_snapshot(1);
    bad_toggle.root.children[0].toggle_state = 2;
    assert!(validate_frame(&Frame::TrayMenuUpdate(bad_toggle)).is_err());
}

#[test]
fn theme_update_validation_rejects_out_of_range_and_unsafe_fields() {
    let valid = AppearanceSettings {
        color_scheme: 2,
        contrast: 1,
        accent_color: Some([0.0, 0.5, 1.0]),
        reduced_motion: 1,
        font_name: Some("Noto Sans 10".to_string()),
        text_scaling_factor: Some(1.25),
        cursor_theme: Some("Adwaita".to_string()),
        cursor_size: Some(24),
        enable_animations: Some(true),
        overlay_scrolling: Some(false),
        font_hinting: Some(FontHinting::Medium),
        font_antialiasing: Some(FontAntialiasing::Rgba),
        font_rgba_order: Some(FontRgbaOrder::Vrgb),
        lcdfilter: Some(FontLcdFilter::Light),
        button_layout: Some(":minimize,maximize,close".to_string()),
    };
    validate_frame(&Frame::ThemeUpdate(valid.clone())).unwrap();
    let encoded = encode_frame_vec(&Frame::ThemeUpdate(valid.clone())).unwrap();
    assert_eq!(
        read_frame(&mut Cursor::new(&encoded)).unwrap(),
        Frame::ThemeUpdate(valid),
    );

    // Closed font enum parsers handle portal and Fontconfig names and reject invalid inputs.
    assert_eq!(
        FontHinting::from_portal_str("slight"),
        Some(FontHinting::Slight)
    );
    assert_eq!(
        FontHinting::from_portal_str("hintfull"),
        Some(FontHinting::Full)
    );
    assert_eq!(FontHinting::from_portal_str("bogus"), None);
    assert_eq!(
        FontAntialiasing::from_portal_str("rgba"),
        Some(FontAntialiasing::Rgba)
    );
    assert_eq!(FontAntialiasing::from_portal_str("subpixel"), None);
    assert_eq!(
        FontRgbaOrder::from_portal_str("vbgr"),
        Some(FontRgbaOrder::Vbgr)
    );
    assert_eq!(FontRgbaOrder::from_portal_str("xyz"), None);
    assert_eq!(
        FontLcdFilter::from_portal_str("lcddefault"),
        Some(FontLcdFilter::Default)
    );
    assert_eq!(
        FontLcdFilter::from_portal_str("light"),
        Some(FontLcdFilter::Light)
    );
    assert_eq!(FontLcdFilter::from_portal_str("other"), None);

    // Reject out-of-range scalars, non-finite floats, and unsafe strings.
    let invalid_cases = [
        AppearanceSettings {
            color_scheme: 3,
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            contrast: 2,
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            reduced_motion: 2,
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            accent_color: Some([-0.01, 0.5, 0.5]),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            accent_color: Some([0.5, 1.01, 0.5]),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            accent_color: Some([f64::NAN, 0.5, 0.5]),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            accent_color: Some([0.5, f64::INFINITY, 0.5]),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            text_scaling_factor: Some(0.1),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            text_scaling_factor: Some(4.5),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            text_scaling_factor: Some(f64::NAN),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            font_name: Some(String::new()),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            font_name: Some("Cantarell\n11".to_string()),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            cursor_theme: Some("../escape".to_string()),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            cursor_theme: Some("/usr/share/icons/x".to_string()),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            cursor_size: Some(0),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            cursor_size: Some(257),
            ..AppearanceSettings::default()
        },
        AppearanceSettings {
            button_layout: Some("close;evil".to_string()),
            ..AppearanceSettings::default()
        },
    ];
    for bad in invalid_cases {
        assert!(
            validate_frame(&Frame::ThemeUpdate(bad.clone())).is_err(),
            "expected validation failure for {bad:?}",
        );
    }
}

#[test]
fn write_queue_enforces_cap_and_partial_flushes() {
    struct PartialWriter {
        max_per_write: usize,
        would_block_after: usize,
        writes: usize,
        out: Vec<u8>,
    }

    impl Write for PartialWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.writes >= self.would_block_after {
                return Err(io::Error::from(io::ErrorKind::WouldBlock));
            }
            self.writes += 1;
            let n = buf.len().min(self.max_per_write);
            self.out.extend_from_slice(&buf[..n]);
            Ok(n)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut q = WriteQueue::new(10);
    assert!(q.is_empty());
    assert!(q.enqueue(b"hello".to_vec()));
    assert!(q.enqueue(b"world".to_vec()));
    assert!(!q.enqueue(b"!".to_vec()));
    assert_eq!(q.queued_bytes(), 10);

    let mut writer = PartialWriter {
        max_per_write: 3,
        would_block_after: 2,
        writes: 0,
        out: Vec::new(),
    };
    q.flush_to(&mut writer).unwrap();
    assert_eq!(writer.out, b"hello");
    assert_eq!(q.queued_bytes(), 5);

    writer.would_block_after = 10;
    q.flush_to(&mut writer).unwrap();
    assert_eq!(writer.out, b"helloworld");
    assert!(q.is_empty());
}
