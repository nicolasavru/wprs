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

#[cfg(all(feature = "dbus", target_os = "linux"))]
use std::collections::HashMap;

#[cfg(all(feature = "dbus", target_os = "linux"))]
use zbus::message::Message;
#[cfg(all(feature = "dbus", target_os = "linux"))]
use zbus::zvariant::OwnedValue;

use super::*;

#[test]
fn test_session_lock_state_logind_screensaver_combined_and_dedup() {
    let mut state = SessionLockState::default();
    assert!(!state.is_locked());

    // Duplicate initial false reports emit no transitions.
    assert_eq!(state.set_logind_locked(false), None);
    assert_eq!(state.set_screensaver_locked(false), None);
    assert!(!state.is_locked());

    // 1. `logind` Lock -> Unlock with deduplication (e.g. Lock + LockedHint=true).
    assert_eq!(state.set_logind_locked(true), Some(true));
    assert!(state.is_locked());
    assert_eq!(state.set_logind_locked(true), None);
    assert_eq!(state.set_logind_locked(false), Some(false));
    assert!(!state.is_locked());
    assert_eq!(state.set_logind_locked(false), None);

    // 2. `ScreenSaver` ActiveChanged(true) -> ActiveChanged(false) with dedup.
    assert_eq!(state.set_screensaver_locked(true), Some(true));
    assert!(state.is_locked());
    assert_eq!(state.set_screensaver_locked(true), None);
    assert_eq!(state.set_screensaver_locked(false), Some(false));
    assert!(!state.is_locked());
    assert_eq!(state.set_screensaver_locked(false), None);

    // 3. Combined OR semantics: stays locked until BOTH unlock (`logind` first).
    assert_eq!(state.set_logind_locked(true), Some(true));
    assert_eq!(state.set_screensaver_locked(true), None);
    assert!(state.is_locked());
    assert_eq!(state.set_logind_locked(false), None);
    assert!(state.is_locked());
    assert_eq!(state.set_screensaver_locked(false), Some(false));
    assert!(!state.is_locked());

    // 4. Symmetric order: `screensaver` clears first while `logind` holds lock.
    assert_eq!(state.set_screensaver_locked(true), Some(true));
    assert_eq!(state.set_logind_locked(true), None);
    assert!(state.is_locked());
    assert_eq!(state.set_screensaver_locked(false), None);
    assert!(state.is_locked());
    assert_eq!(state.set_logind_locked(false), Some(false));
    assert!(!state.is_locked());
}

#[cfg(all(feature = "dbus", target_os = "linux"))]
#[test]
fn test_parse_logind_properties_changed() {
    let mut changed = HashMap::new();
    changed.insert("LockedHint".to_string(), OwnedValue::from(true));

    // Unrelated interface is ignored.
    assert_eq!(
        parse_logind_properties_changed("org.freedesktop.login1.Seat", &changed, &[]),
        None
    );

    // `LockedHint` true/false parsed cleanly.
    assert_eq!(
        parse_logind_properties_changed(LOGIND_SESSION_IFACE, &changed, &[]),
        Some(LogindSignal::Locked(true))
    );
    changed.insert("LockedHint".to_string(), OwnedValue::from(false));
    assert_eq!(
        parse_logind_properties_changed(LOGIND_SESSION_IFACE, &changed, &[]),
        Some(LogindSignal::Locked(false))
    );

    // Wrong property type is ignored cleanly without panicking.
    changed.insert("LockedHint".to_string(), OwnedValue::from(42u32));
    assert_eq!(
        parse_logind_properties_changed(LOGIND_SESSION_IFACE, &changed, &[]),
        None
    );

    // Unrelated properties produce None; invalidated `LockedHint` requests re-query.
    changed.clear();
    changed.insert("IdleHint".to_string(), OwnedValue::from(true));
    assert_eq!(
        parse_logind_properties_changed(LOGIND_SESSION_IFACE, &changed, &["IdleHint".to_string()]),
        None
    );
    assert_eq!(
        parse_logind_properties_changed(
            LOGIND_SESSION_IFACE,
            &changed,
            &["LockedHint".to_string()]
        ),
        Some(LogindSignal::LockedHintInvalidated)
    );
}

#[cfg(all(feature = "dbus", target_os = "linux"))]
#[test]
fn test_parse_logind_and_screensaver_dbus_signals() {
    let session_path = "/org/freedesktop/login1/session/_31";

    let lock_msg = Message::signal(session_path, LOGIND_SESSION_IFACE, "Lock")
        .unwrap()
        .build(&())
        .unwrap();
    assert_eq!(
        parse_logind_signal(&lock_msg, session_path),
        Some(LogindSignal::Locked(true))
    );
    assert_eq!(
        parse_logind_signal(&lock_msg, "/org/freedesktop/login1/session/_99"),
        None
    );

    let unlock_msg = Message::signal(session_path, LOGIND_SESSION_IFACE, "Unlock")
        .unwrap()
        .build(&())
        .unwrap();
    assert_eq!(
        parse_logind_signal(&unlock_msg, session_path),
        Some(LogindSignal::Locked(false))
    );

    let mut changed = HashMap::new();
    changed.insert("LockedHint", zbus::zvariant::Value::from(true));
    let props_msg = Message::signal(session_path, DBUS_PROPERTIES_IFACE, "PropertiesChanged")
        .unwrap()
        .build(&(LOGIND_SESSION_IFACE, changed, Vec::<&str>::new()))
        .unwrap();
    assert_eq!(
        parse_logind_signal(&props_msg, session_path),
        Some(LogindSignal::Locked(true))
    );

    let fdo_lock = Message::signal(
        "/org/freedesktop/ScreenSaver",
        FDO_SCREENSAVER_IFACE,
        "ActiveChanged",
    )
    .unwrap()
    .build(&(true,))
    .unwrap();
    assert_eq!(parse_screensaver_signal(&fdo_lock), Some(true));

    let gnome_unlock = Message::signal(
        "/org/gnome/ScreenSaver",
        GNOME_SCREENSAVER_IFACE,
        "ActiveChanged",
    )
    .unwrap()
    .build(&(false,))
    .unwrap();
    assert_eq!(parse_screensaver_signal(&gnome_unlock), Some(false));

    let unrelated = Message::signal("/ScreenSaver", "org.example.Other", "ActiveChanged")
        .unwrap()
        .build(&(true,))
        .unwrap();
    assert_eq!(parse_screensaver_signal(&unrelated), None);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_session_lock_monitor_start_and_drop_cleanly() {
    use std::thread;
    use std::time::Duration;
    use std::time::Instant;

    let (monitor, _rx) = SessionLockMonitor::start();
    // Allow background threads time to connect to D-Bus if available on host.
    thread::sleep(Duration::from_millis(50));
    let start = Instant::now();
    drop(monitor);
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "SessionLockMonitor::drop must wake and join D-Bus listener threads promptly.",
    );
}
