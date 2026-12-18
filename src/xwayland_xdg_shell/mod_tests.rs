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
fn test_classify_wayland_window_type() {
    // Override-redirect windows ALWAYS map to Popup.
    for window_type in [
        None,
        Some(WmWindowType::Normal),
        Some(WmWindowType::Dialog),
        Some(WmWindowType::Utility),
        Some(WmWindowType::PopupMenu),
        Some(WmWindowType::DropdownMenu),
        Some(WmWindowType::Tooltip),
    ] {
        assert_eq!(
            classify_wayland_window_type(window_type, true),
            WaylandWindowType::Popup,
            "override-redirect {window_type:?}"
        );
    }

    // EWMH popup types also always map to Popup even when non-OR.
    for window_type in [
        WmWindowType::Combo,
        WmWindowType::Dnd,
        WmWindowType::DropdownMenu,
        WmWindowType::Menu,
        WmWindowType::Notification,
        WmWindowType::PopupMenu,
        WmWindowType::Toolbar,
        WmWindowType::Tooltip,
    ] {
        assert_eq!(
            classify_wayland_window_type(Some(window_type), false),
            WaylandWindowType::Popup,
            "non-OR {window_type:?}"
        );
    }

    // Managed normal/dialog/utility/splash/desktop/dock and untyped windows
    // always map to Toplevel (transient relationships use `set_parent` +
    // `xdg_dialog_v1`).
    for window_type in [
        None,
        Some(WmWindowType::Desktop),
        Some(WmWindowType::Dialog),
        Some(WmWindowType::Dock),
        Some(WmWindowType::Normal),
        Some(WmWindowType::Splash),
        Some(WmWindowType::Utility),
    ] {
        assert_eq!(
            classify_wayland_window_type(window_type, false),
            WaylandWindowType::Toplevel,
            "managed non-OR {window_type:?}"
        );
    }
}

#[test]
fn test_classify_dialog_hint() {
    // Modal always wins regardless of window type or WM_TRANSIENT_FOR.
    for window_type in [
        None,
        Some(WmWindowType::Desktop),
        Some(WmWindowType::Dialog),
        Some(WmWindowType::Dock),
        Some(WmWindowType::Normal),
        Some(WmWindowType::Splash),
        Some(WmWindowType::Utility),
    ] {
        for has_transient in [false, true] {
            assert_eq!(
                classify_dialog_hint(window_type, has_transient, true),
                DialogHint::Modal,
                "modal {window_type:?} transient={has_transient}"
            );
        }
    }

    // Explicit Dialog type yields Dialog whether transient or standalone.
    assert_eq!(
        classify_dialog_hint(Some(WmWindowType::Dialog), false, false),
        DialogHint::Dialog
    );
    assert_eq!(
        classify_dialog_hint(Some(WmWindowType::Dialog), true, false),
        DialogHint::Dialog
    );

    // Untyped windows with WM_TRANSIENT_FOR are dialogs per EWMH; without it
    // they are normal toplevels.
    assert_eq!(classify_dialog_hint(None, true, false), DialogHint::Dialog);
    assert_eq!(classify_dialog_hint(None, false, false), DialogHint::None);

    // Explicit non-Dialog managed types stay non-dialog unless modal.
    for window_type in [
        WmWindowType::Desktop,
        WmWindowType::Dock,
        WmWindowType::Normal,
        WmWindowType::Splash,
        WmWindowType::Utility,
    ] {
        for has_transient in [false, true] {
            assert_eq!(
                classify_dialog_hint(Some(window_type), has_transient, false),
                DialogHint::None,
                "non-modal {window_type:?} transient={has_transient}"
            );
        }
    }
}

#[test]
fn test_sanitize_wayland_strings_mimes_and_frame_title() {
    // Interior NUL truncates; control chars are stripped.
    assert_eq!(
        sanitize_wayland_string("hello\x07world\x1b[31m\0secret", 64),
        "helloworld[31m"
    );
    assert_eq!(sanitize_wayland_string("\0only-nul", 64), "");

    // Multi-byte UTF-8 truncation never splits a scalar value.
    let accent = "é".repeat(10); // 20 bytes
    assert_eq!(sanitize_wayland_string(&accent, 5), "éé");
    assert_eq!(
        sanitize_wayland_string(&"a".repeat(5000), MAX_WAYLAND_METADATA_BYTES).len(),
        MAX_WAYLAND_METADATA_BYTES
    );

    // Frame title caps at MAX_FRAME_TITLE_CHARS scalar values with ellipsis.
    let exact = "x".repeat(MAX_FRAME_TITLE_CHARS);
    assert_eq!(truncate_frame_title(&exact), exact);
    let long = "é".repeat(MAX_FRAME_TITLE_CHARS + 50);
    let truncated = truncate_frame_title(&long);
    assert_eq!(truncated.chars().count(), MAX_FRAME_TITLE_CHARS);
    assert!(truncated.ends_with('…'));
    assert_eq!(truncate_frame_title("abc\0def"), "abc");

    // MIME sanitization rejects empty, NUL, ctrl, whitespace, oversized, and
    // X11 control atoms, while deduplicating and capping count.
    assert_eq!(sanitize_wayland_mime(""), None);
    assert_eq!(sanitize_wayland_mime("text/plain\0x"), None);
    assert_eq!(sanitize_wayland_mime("text/plain\n"), None);
    assert_eq!(sanitize_wayland_mime("text/ plain"), None);
    assert_eq!(sanitize_wayland_mime("MULTIPLE"), None);
    assert_eq!(sanitize_wayland_mime("SAVE_TARGETS"), None);
    assert_eq!(
        sanitize_wayland_mime(&"a".repeat(MAX_WAYLAND_MIME_BYTES + 1)),
        None
    );
    assert_eq!(
        sanitize_wayland_mime("text/plain;charset=utf-8").as_deref(),
        Some("text/plain;charset=utf-8")
    );

    let many: Vec<String> = (0..(MAX_WAYLAND_MIME_COUNT + 40))
        .map(|i| format!("application/x-test-{i}"))
        .collect();
    let capped = sanitize_wayland_mimes(many.iter().map(String::as_str));
    assert_eq!(capped.len(), MAX_WAYLAND_MIME_COUNT);
    assert_eq!(
        sanitize_wayland_mimes(["text/plain", "text/plain", "bad\0", "MULTIPLE"]),
        vec!["text/plain".to_string()]
    );
}

#[test]
fn test_utf8_latin1_selection_transcoding_and_logical_buffer_size() {
    assert_eq!(utf8_to_latin1("café €!".as_bytes()), b"caf\xe9 ?!");
    assert_eq!(utf8_to_latin1(&[0xFF, b'a']), b"?a");
    assert_eq!(latin1_to_utf8(b"caf\xe9!"), "café!".as_bytes());
    assert_eq!(utf8_to_latin1(b""), b"");
    assert_eq!(latin1_to_utf8(b""), b"");

    assert_eq!(
        logical_buffer_size(800, 600, 2, SctkTransform::Normal),
        (400, 300)
    );
    assert_eq!(
        logical_buffer_size(800, 600, 2, SctkTransform::_90),
        (300, 400)
    );
    assert_eq!(
        logical_buffer_size(800, 600, 0, SctkTransform::Flipped270),
        (600, 800)
    );
}
