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
use crate::protocol::Frame;
use crate::protocol::MAX_ICON_NAME_LEN;
use crate::protocol::validate_frame;

fn valid_image(marker: u8) -> NotificationImage {
    NotificationImage {
        width: 2,
        height: 2,
        rowstride: 8,
        has_alpha: true,
        bits_per_sample: 8,
        channels: 4,
        data: vec![marker; 16],
    }
}

#[test]
fn allocator_wraps_skipping_zero_and_respects_replaces_id() {
    let mut alloc = RemoteNotificationAllocator::new(4);
    assert_eq!(alloc.allocate(0), 1);
    assert_eq!(alloc.allocate(0), 2);
    assert_eq!(alloc.allocate(2), 2);
    assert_eq!(alloc.len(), 2);

    // Replacing an untracked non-zero ID returns that exact ID and tracks it.
    assert_eq!(alloc.allocate(99), 99);
    assert!(alloc.contains(99));

    // Force wraparound past u32::MAX -> must skip 0 and skip live ID 1.
    alloc.next_id = u32::MAX;
    assert_eq!(alloc.allocate(0), u32::MAX);
    // Live set now has [1, 2, 99, u32::MAX] (cap 4).
    // Next allocation skips 0 and skips live 1 and 2, returning 3 and evicting oldest (1).
    let next = alloc.allocate(0);
    assert_eq!(next, 3);
    assert_eq!(alloc.len(), 4);
    assert!(!alloc.contains(1));
    assert!(alloc.contains(2));
    assert!(alloc.contains(99));
    assert!(alloc.contains(u32::MAX));
    assert!(alloc.contains(3));

    assert!(alloc.remove(99));
    assert!(!alloc.remove(99));
    assert_eq!(alloc.len(), 3);
}

#[test]
fn id_map_replace_evict_collision_and_remove() {
    let mut map = NotificationIdMap::new(3);
    assert!(map.is_empty());
    assert_eq!(map.local_id_for_replace(0), 0);
    assert_eq!(map.local_id_for_replace(10), 0);

    // Zero IDs are ignored.
    assert_eq!(map.insert(0, 100), None);
    assert_eq!(map.insert(1, 0), None);
    assert!(map.is_empty());

    assert_eq!(map.insert(1, 101), None);
    assert_eq!(map.insert(2, 102), None);
    assert_eq!(map.insert(3, 103), None);
    assert_eq!(map.len(), 3);
    assert_eq!(map.local_id_for_replace(2), 102);

    // Replacing remote_id 1 with a new local_id 201 refreshes it to MRU and
    // cleans up old local_id 101.
    assert_eq!(map.insert(1, 201), None);
    assert_eq!(map.remote_for_local(101), None);
    assert_eq!(map.remote_for_local(201), Some(1));
    assert_eq!(map.local_for_remote(1), Some(201));

    // Inserting remote_id 4 evicts oldest (remote_id 2, local_id 102).
    assert_eq!(map.insert(4, 104), Some((2, 102)));
    assert_eq!(map.local_for_remote(2), None);
    assert_eq!(map.remote_for_local(102), None);
    assert_eq!(map.len(), 3);

    // Local daemon reusing local_id 103 for remote_id 5 removes old remote_id 3
    // so bijection stays intact.
    assert_eq!(map.insert(5, 103), None);
    assert_eq!(map.local_for_remote(3), None);
    assert_eq!(map.remote_for_local(103), Some(5));
    assert_eq!(map.len(), 3);

    assert_eq!(map.remove_by_local(104), Some(4));
    assert_eq!(map.local_for_remote(4), None);
    assert_eq!(map.remove_by_remote(1), Some(201));
    assert_eq!(map.remote_for_local(201), None);
    assert_eq!(map.len(), 1);

    map.clear();
    assert!(map.is_empty());
}

#[test]
fn icon_name_sanitization_strips_paths_and_uris() {
    // Valid freedesktop icon theme names pass through untouched.
    assert_eq!(sanitize_icon_name("firefox"), "firefox");
    assert_eq!(
        sanitize_icon_name("dialog-information"),
        "dialog-information"
    );
    assert_eq!(
        sanitize_icon_name("org.gnome.Terminal"),
        "org.gnome.Terminal"
    );

    // Remote filesystem paths, traversal, URIs, and control chars are stripped.
    for unsafe_val in [
        "/usr/share/pixmaps/app.png",
        "relative/path.png",
        "..\\windows\\path.png",
        "file:///tmp/icon.png",
        "http://example.com/icon.png",
        "..",
        ".",
        "foo..bar",
        "bad\nicon",
        &"a".repeat(MAX_ICON_NAME_LEN + 1),
    ] {
        assert_eq!(
            sanitize_icon_name(unsafe_val),
            "",
            "failed for {unsafe_val:?}"
        );
        assert_eq!(sanitize_optional_icon_name(unsafe_val), None);
    }
}

#[test]
fn image_and_image_path_priority_follows_freedesktop_1_2() {
    let img_v12 = valid_image(12);
    let img_v11 = valid_image(11);
    let img_icon = valid_image(10);

    // image-data > image_data > icon_data
    assert_eq!(
        select_image_by_priority(
            Some(img_v12.clone()),
            Some(img_v11.clone()),
            Some(img_icon.clone()),
        ),
        Some(img_v12),
    );
    assert_eq!(
        select_image_by_priority(None, Some(img_v11.clone()), Some(img_icon.clone())),
        Some(img_v11),
    );
    assert_eq!(
        select_image_by_priority(None, None, Some(img_icon.clone())),
        Some(img_icon.clone()),
    );

    // Invalid higher-priority image is dropped and falls through cleanly.
    let invalid = NotificationImage {
        width: 999,
        ..valid_image(99)
    };
    assert_eq!(
        select_image_by_priority(Some(invalid), None, Some(img_icon.clone())),
        Some(img_icon),
    );

    // image-path > image_path, skipping unsafe remote paths.
    assert_eq!(
        select_image_path_by_priority(Some("mail-unread"), Some("fallback")),
        Some("mail-unread".to_string()),
    );
    assert_eq!(
        select_image_path_by_priority(Some("/tmp/remote.png"), Some("mail-unread")),
        Some("mail-unread".to_string()),
    );
    assert_eq!(
        select_image_path_by_priority(Some("file:///tmp/a.png"), Some("/etc/passwd")),
        None,
    );
}

#[test]
fn build_notify_request_sanitizes_all_bounds_and_prefix_formats() {
    let long_utf8 = "é".repeat(MAX_SUMMARY_LEN);
    let invalid_img = NotificationImage {
        width: 0,
        ..valid_image(1)
    };
    let mut actions: Vec<String> = (0..67).map(|i| format!("a{i}")).collect();
    actions[0] = "k".repeat(MAX_ACTION_STR_LEN + 20);

    let req = build_notify_request(
        1,
        0,
        &"n".repeat(MAX_APP_NAME_LEN + 10),
        "/usr/share/icons/secret.png",
        &long_utf8,
        &"b".repeat(MAX_BODY_LEN + 50),
        actions,
        NotificationHints {
            urgency: Some(9),
            category: Some("c".repeat(MAX_HINT_STR_LEN + 5)),
            desktop_entry: Some(String::new()),
            image_data: Some(invalid_img),
            image_path: Some("file:///tmp/x.png".to_string()),
            ..NotificationHints::default()
        },
        -1,
    );

    assert!(req.app_name.len() <= MAX_APP_NAME_LEN);
    assert!(req.app_icon.is_empty());
    assert!(req.summary.len() <= MAX_SUMMARY_LEN);
    assert!(req.body.len() <= MAX_BODY_LEN);
    assert_eq!(req.actions.len(), MAX_ACTIONS_ENTRIES);
    assert_eq!(req.actions[0].len(), MAX_ACTION_STR_LEN);
    assert_eq!(req.hints.urgency, Some(2));
    assert_eq!(
        req.hints.category.as_deref().map(str::len),
        Some(MAX_HINT_STR_LEN)
    );
    assert_eq!(req.hints.desktop_entry, None);
    assert_eq!(req.hints.image_data, None);
    assert_eq!(req.hints.image_path, None);
    validate_frame(&Frame::Notify(req)).unwrap();

    assert_eq!(format_summary_with_prefix(None, "Hi"), "Hi");
    assert_eq!(format_summary_with_prefix(Some(""), "Hi"), "Hi");
    assert_eq!(
        format_summary_with_prefix(Some("[host] "), "Hi"),
        "[host] Hi"
    );
    assert_eq!(format_summary_with_prefix(Some("[host] "), ""), "[host]");
}

#[test]
fn sanitize_capabilities_dedupes_and_filters() {
    let caps = sanitize_capabilities(vec![
        "body".to_string(),
        "body-markup".to_string(),
        "body-hyperlinks".to_string(),
        "body-images".to_string(),
        "".to_string(),
        "body".to_string(),
        "bad\ncap".to_string(),
        "actions".to_string(),
        "x".repeat(MAX_CAPABILITY_LEN + 1),
    ]);
    assert_eq!(caps, vec!["body", "actions"]);
}

#[test]
fn escape_notification_body_neutralizes_pango_markup_and_links() {
    assert_eq!(escape_notification_body("plain text"), "plain text");
    assert_eq!(
        escape_notification_body("<a href=\"file:///etc/passwd\">Click</a> & <img src=\"/x\"/>"),
        "&lt;a href=\"file:///etc/passwd\"&gt;Click&lt;/a&gt; &amp; &lt;img src=\"/x\"/&gt;",
    );
    assert_eq!(
        escape_notification_body("<b>bold</b>"),
        "&lt;b&gt;bold&lt;/b&gt;"
    );
}

#[test]
fn sanitize_hints_strips_unsafe_desktop_entry_and_sound_name() {
    let sanitized = sanitize_hints(NotificationHints {
        desktop_entry: Some("../../etc/evil".to_string()),
        sound_name: Some("/usr/share/sounds/a.ogg".to_string()),
        ..NotificationHints::default()
    });
    assert_eq!(sanitized.desktop_entry, None);
    assert_eq!(sanitized.sound_name, None);

    let safe = sanitize_hints(NotificationHints {
        desktop_entry: Some("org.gnome.Terminal".to_string()),
        sound_name: Some("message-new-instant".to_string()),
        ..NotificationHints::default()
    });
    assert_eq!(safe.desktop_entry.as_deref(), Some("org.gnome.Terminal"));
    assert_eq!(safe.sound_name.as_deref(), Some("message-new-instant"));
}
