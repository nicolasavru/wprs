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

fn dbus_image_value(width: i32, height: i32, marker: u8) -> Value<'static> {
    let rowstride = width * 4;
    let data = vec![marker; (height * rowstride) as usize];
    Value::Structure(Structure::from((
        width, height, rowstride, true, 8i32, 4i32, data,
    )))
}

#[test]
fn hints_roundtrip_dbus_and_image_signature() {
    let mut raw: HashMap<String, Value<'_>> = HashMap::new();
    raw.insert("urgency".to_string(), Value::U8(2));
    raw.insert("category".to_string(), Value::from("im.received"));
    raw.insert("desktop-entry".to_string(), Value::from("element"));
    raw.insert("transient".to_string(), Value::Bool(false));
    raw.insert("resident".to_string(), Value::Bool(true));
    raw.insert("action-icons".to_string(), Value::Bool(true));
    raw.insert("suppress-sound".to_string(), Value::Bool(false));
    raw.insert("sound-name".to_string(), Value::from("message-new-instant"));
    raw.insert("image-path".to_string(), Value::from("mail-unread"));
    raw.insert("image-data".to_string(), dbus_image_value(2, 2, 0x42));
    raw.insert("image_data".to_string(), dbus_image_value(2, 2, 0x11));
    raw.insert("icon_data".to_string(), dbus_image_value(2, 2, 0x05));

    let parsed = hints_from_dbus(&raw);
    assert_eq!(parsed.urgency, Some(2));
    assert_eq!(parsed.category.as_deref(), Some("im.received"));
    assert_eq!(parsed.desktop_entry.as_deref(), Some("element"));
    assert_eq!(parsed.transient, Some(false));
    assert_eq!(parsed.resident, Some(true));
    assert_eq!(parsed.action_icons, Some(true));
    assert_eq!(parsed.suppress_sound, Some(false));
    assert_eq!(parsed.sound_name.as_deref(), Some("message-new-instant"));
    assert_eq!(parsed.image_path.as_deref(), Some("mail-unread"));
    let img = parsed.image_data.as_ref().unwrap();
    assert_eq!(img.width, 2);
    assert_eq!(img.height, 2);
    assert_eq!(img.data, vec![0x42; 16]);

    let back = hints_to_dbus(&parsed);
    let image_val = back.get("image-data").unwrap();
    assert_eq!(image_val.value_signature().to_string(), "(iiibiiay)");
    let reparsed_img = parse_dbus_image(image_val).unwrap();
    assert_eq!(&reparsed_img, img);
}

#[test]
fn hints_from_dbus_drops_oversized_image_and_remote_paths() {
    let mut raw: HashMap<String, Value<'_>> = HashMap::new();
    // Oversized dimensions in `image-data` must be dropped and fall through to
    // valid `icon_data`.
    raw.insert(
        "image-data".to_string(),
        Value::Structure(Structure::from((
            600i32,
            600i32,
            2400i32,
            true,
            8i32,
            4i32,
            vec![0u8; 4],
        ))),
    );
    raw.insert("icon_data".to_string(), dbus_image_value(3, 1, 0x77));
    raw.insert(
        "image-path".to_string(),
        Value::from("file:///home/user/remote-icon.png"),
    );
    raw.insert("image_path".to_string(), Value::from("dialog-warning"));

    let parsed = hints_from_dbus(&raw);
    let img = parsed.image_data.unwrap();
    assert_eq!(img.width, 3);
    assert_eq!(img.height, 1);
    assert_eq!(img.data, vec![0x77; 12]);
    assert_eq!(parsed.image_path.as_deref(), Some("dialog-warning"));
}

#[test]
fn hints_to_dbus_strips_unsafe_identifiers_on_local_delivery() {
    let hints = NotificationHints {
        desktop_entry: Some("../evil".to_string()),
        sound_name: Some("file:///tmp/bad.wav".to_string()),
        image_path: Some("/etc/shadow".to_string()),
        ..NotificationHints::default()
    };
    let map = hints_to_dbus(&hints);
    assert!(!map.contains_key("desktop-entry"));
    assert!(!map.contains_key("sound-name"));
    assert!(!map.contains_key("image-path"));
}

#[test]
fn format_missing_session_bus_error_gives_actionable_guidance() {
    let unset_msg = format_missing_session_bus_error("shellfwdd", None, None, &"No session bus");
    assert!(unset_msg.contains("DBUS_SESSION_BUS_ADDRESS is not set"));
    assert!(unset_msg.contains("dbus-run-session"));
    assert!(unset_msg.contains("--dbus-address"));

    let set_msg = format_missing_session_bus_error(
        "shellfwd",
        Some("unix:path=/run/user/1000/bus"),
        Some("/run/user/1000"),
        &"Connection refused",
    );
    assert!(set_msg.contains("unix:path=/run/user/1000/bus"));
    assert!(set_msg.contains("--dbus-address"));
}

#[test]
fn prepare_for_sleep_resume_predicate() {
    assert!(!is_prepare_for_sleep_resume(true));
    assert!(is_prepare_for_sleep_resume(false));
}
