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

use wprs_protocol::serialization::xdg_shell::FullscreenState;

use super::GrabTitleStatus;
use super::format_toplevel_title;
use super::should_retry_post_restore_fullscreen;

#[test]
fn test_format_toplevel_title_with_reconnecting_and_grab_status() {
    assert_eq!(
        format_toplevel_title("", Some("Editor"), false, GrabTitleStatus::None),
        "Editor"
    );
    assert_eq!(
        format_toplevel_title("", Some("Editor"), true, GrabTitleStatus::None),
        "[reconnecting] Editor"
    );
    assert_eq!(
        format_toplevel_title("[remote] ", Some("Editor"), false, GrabTitleStatus::None),
        "[remote] Editor"
    );
    assert_eq!(
        format_toplevel_title("", Some("Editor"), false, GrabTitleStatus::Grabbed),
        "Editor [grabbed]"
    );
    assert_eq!(
        format_toplevel_title("", Some("Editor"), false, GrabTitleStatus::Ungrabbed),
        "Editor [ungrabbed]"
    );
    assert_eq!(
        format_toplevel_title(
            "[remote] ",
            Some("Editor"),
            false,
            GrabTitleStatus::Ungrabbed
        ),
        "[remote] Editor [ungrabbed]"
    );
    assert_eq!(
        format_toplevel_title("", None, false, GrabTitleStatus::Grabbed),
        "[grabbed]"
    );
    assert_eq!(
        format_toplevel_title("[remote] ", None, false, GrabTitleStatus::Ungrabbed),
        "[remote] [ungrabbed]"
    );
    assert_eq!(
        format_toplevel_title(
            "[remote] ",
            Some("Editor"),
            true,
            GrabTitleStatus::Ungrabbed
        ),
        "[reconnecting] [remote] Editor [ungrabbed]"
    );
}

#[test]
fn test_should_retry_post_restore_fullscreen_single_shot_guard() {
    // Restored initial configure missing fullscreen under `--fullscreen` retries once.
    assert!(should_retry_post_restore_fullscreen(
        true, true, false, false, None, false,
    ));
    // Guard prevents looping on subsequent configures or if already retried.
    assert!(!should_retry_post_restore_fullscreen(
        true, true, false, false, None, true,
    ));
    assert!(!should_retry_post_restore_fullscreen(
        true, true, true, false, None, false,
    ));
    // Already fullscreen, not restored, client_fullscreen=false, or remote Unset -> no retry.
    assert!(!should_retry_post_restore_fullscreen(
        true, true, false, true, None, false,
    ));
    assert!(!should_retry_post_restore_fullscreen(
        true, false, false, false, None, false,
    ));
    assert!(!should_retry_post_restore_fullscreen(
        false, true, false, false, None, false,
    ));
    assert!(!should_retry_post_restore_fullscreen(
        true,
        true,
        false,
        false,
        Some(FullscreenState::Unset),
        false,
    ));
    // Remote explicitly requested fullscreen and restore overrode it -> retry once.
    assert!(should_retry_post_restore_fullscreen(
        true,
        true,
        false,
        false,
        Some(FullscreenState::Set(None)),
        false,
    ));
}
