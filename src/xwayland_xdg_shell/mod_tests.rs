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
