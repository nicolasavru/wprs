// Copyright 2024 Google LLC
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
    // Override-redirect windows ALWAYS map to Popup even when
    // WM_TRANSIENT_FOR is set (GTK/Qt/Java/Chromium context menus).
    for window_type in [
        None,
        Some(WmWindowType::Normal),
        Some(WmWindowType::Dialog),
        Some(WmWindowType::Utility),
        Some(WmWindowType::PopupMenu),
        Some(WmWindowType::DropdownMenu),
        Some(WmWindowType::Tooltip),
    ] {
        for has_transient in [false, true] {
            assert_eq!(
                classify_wayland_window_type(window_type, true, has_transient),
                WaylandWindowType::Popup,
                "override-redirect {window_type:?} transient={has_transient}"
            );
        }
    }

    // EWMH popup types also always map to Popup even when non-OR + transient.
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
        for has_transient in [false, true] {
            assert_eq!(
                classify_wayland_window_type(Some(window_type), false, has_transient),
                WaylandWindowType::Popup,
                "non-OR {window_type:?} transient={has_transient}"
            );
        }
    }

    // Non-override-redirect normal/dialog/utility/splash/desktop/dock windows
    // become SubSurface only when explicitly transient, otherwise Toplevel.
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
            classify_wayland_window_type(window_type, false, true),
            WaylandWindowType::SubSurface,
            "transient non-OR {window_type:?}"
        );
        assert_eq!(
            classify_wayland_window_type(window_type, false, false),
            WaylandWindowType::Toplevel,
            "standalone non-OR {window_type:?}"
        );
    }
}
