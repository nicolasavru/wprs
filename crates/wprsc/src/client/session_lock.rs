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

//! Host D-Bus session lock/unlock monitor for `wprsc`.
//!
//! Combines `systemd-logind` (`org.freedesktop.login1.Session` `Lock`/`Unlock`
//! signals and `LockedHint` property changes on the system bus) with desktop
//! `ScreenSaver` (`org.freedesktop.ScreenSaver` and `org.gnome.ScreenSaver`
//! `ActiveChanged` signals on the session bus) and forwards deduplicated
//! lock-state transitions over a `calloop` channel. Missing D-Bus buses or
//! services degrade gracefully without failing `wprsc`.

#[cfg(all(feature = "dbus", target_os = "linux"))]
use std::sync::Arc;
#[cfg(all(feature = "dbus", target_os = "linux"))]
use std::sync::Mutex;
#[cfg(all(feature = "dbus", target_os = "linux"))]
use std::thread;
#[cfg(all(feature = "dbus", target_os = "linux"))]
use std::thread::JoinHandle;

use calloop::channel;
use calloop::channel::Channel;
use wprs_proto::prelude::*;

/// Combines host lock signals from `systemd-logind` and desktop `ScreenSaver`
/// services using OR semantics and deduplicates effective transitions.
#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
#[derive(Debug, Default)]
pub(crate) struct SessionLockState {
    logind_locked: bool,
    screensaver_locked: bool,
    effective_locked: bool,
}

#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
impl SessionLockState {
    fn sync(&mut self) -> Option<bool> {
        let next = self.logind_locked || self.screensaver_locked;
        if next != self.effective_locked {
            self.effective_locked = next;
            Some(next)
        } else {
            None
        }
    }

    pub(crate) fn set_logind_locked(&mut self, locked: bool) -> Option<bool> {
        self.logind_locked = locked;
        self.sync()
    }

    pub(crate) fn set_screensaver_locked(&mut self, locked: bool) -> Option<bool> {
        self.screensaver_locked = locked;
        self.sync()
    }

    #[cfg(test)]
    pub(crate) fn is_locked(&self) -> bool {
        self.effective_locked
    }
}

#[cfg(all(feature = "dbus", target_os = "linux"))]
mod dbus_impl {
    use std::collections::HashMap;
    use std::env;
    use std::process;
    use std::sync::Mutex;

    use calloop::channel::Sender;
    use wprs_proto::prelude::*;
    use zbus::MatchRule;
    use zbus::blocking::Connection;
    use zbus::blocking::MessageIterator;
    use zbus::message::Message;
    use zbus::message::Type as MessageType;
    use zbus::zvariant::ObjectPath;
    use zbus::zvariant::OwnedObjectPath;
    use zbus::zvariant::OwnedValue;

    use crate::client::session_lock::SessionLockState;

    const DBUS_DEST: &str = "org.freedesktop.DBus";
    const DBUS_PATH: &str = "/org/freedesktop/DBus";
    const DBUS_IFACE: &str = "org.freedesktop.DBus";
    const LOGIND_DEST: &str = "org.freedesktop.login1";
    const LOGIND_PATH: &str = "/org/freedesktop/login1";
    const LOGIND_MANAGER_IFACE: &str = "org.freedesktop.login1.Manager";
    pub(super) const LOGIND_SESSION_IFACE: &str = "org.freedesktop.login1.Session";
    const LOGIND_AUTO_SESSION_PATH: &str = "/org/freedesktop/login1/session/auto";
    pub(super) const DBUS_PROPERTIES_IFACE: &str = "org.freedesktop.DBus.Properties";
    pub(super) const FDO_SCREENSAVER_IFACE: &str = "org.freedesktop.ScreenSaver";
    pub(super) const GNOME_SCREENSAVER_IFACE: &str = "org.gnome.ScreenSaver";

    #[derive(Debug, Copy, Clone, Eq, PartialEq)]
    pub(crate) enum LogindSignal {
        Locked(bool),
        LockedHintInvalidated,
    }

    pub(crate) fn parse_logind_properties_changed(
        interface_name: &str,
        changed: &HashMap<String, OwnedValue>,
        invalidated: &[String],
    ) -> Option<LogindSignal> {
        if interface_name != LOGIND_SESSION_IFACE {
            return None;
        }
        if let Some(value) = changed.get("LockedHint") {
            return bool::try_from(value).ok().map(LogindSignal::Locked);
        }
        if invalidated.iter().any(|prop| prop == "LockedHint") {
            return Some(LogindSignal::LockedHintInvalidated);
        }
        None
    }

    pub(crate) fn parse_logind_signal(msg: &Message, session_path: &str) -> Option<LogindSignal> {
        if msg.message_type() != MessageType::Signal {
            return None;
        }
        let header = msg.header();
        if header.path().map(ObjectPath::as_str) != Some(session_path) {
            return None;
        }
        let iface = header.interface()?.as_str();
        let member = header.member()?.as_str();
        match (iface, member) {
            (LOGIND_SESSION_IFACE, "Lock") => Some(LogindSignal::Locked(true)),
            (LOGIND_SESSION_IFACE, "Unlock") => Some(LogindSignal::Locked(false)),
            (DBUS_PROPERTIES_IFACE, "PropertiesChanged") => {
                let (prop_iface, changed, invalidated): (
                    String,
                    HashMap<String, OwnedValue>,
                    Vec<String>,
                ) = msg.body().deserialize().ok()?;
                parse_logind_properties_changed(&prop_iface, &changed, &invalidated)
            },
            _ => None,
        }
    }

    pub(crate) fn parse_screensaver_signal(msg: &Message) -> Option<bool> {
        if msg.message_type() != MessageType::Signal {
            return None;
        }
        let header = msg.header();
        let iface = header.interface()?.as_str();
        let member = header.member()?.as_str();
        if member != "ActiveChanged"
            || (iface != FDO_SCREENSAVER_IFACE && iface != GNOME_SCREENSAVER_IFACE)
        {
            return None;
        }
        msg.body().deserialize::<bool>().ok()
    }

    #[derive(Debug, Copy, Clone, Eq, PartialEq)]
    enum BusSlot {
        System,
        Session,
    }

    pub(super) struct SharedLockMonitor {
        state: SessionLockState,
        pub(super) stopped: bool,
        pub(super) system_conn: Option<Connection>,
        pub(super) session_conn: Option<Connection>,
    }

    impl SharedLockMonitor {
        pub(super) fn new() -> Self {
            Self {
                state: SessionLockState::default(),
                stopped: false,
                system_conn: None,
                session_conn: None,
            }
        }

        fn slot_mut(&mut self, slot: BusSlot) -> &mut Option<Connection> {
            match slot {
                BusSlot::System => &mut self.system_conn,
                BusSlot::Session => &mut self.session_conn,
            }
        }
    }

    fn register_connection(
        shared: &Mutex<SharedLockMonitor>,
        slot: BusSlot,
        conn: &Connection,
    ) -> bool {
        let mut guard = shared.lock().unwrap();
        if guard.stopped {
            drop(guard);
            // Intentional teardown discard when shutting down during startup.
            let _ = conn.clone().close();
            return false;
        }
        *guard.slot_mut(slot) = Some(conn.clone());
        true
    }

    fn clear_connection(shared: &Mutex<SharedLockMonitor>, slot: BusSlot) {
        let mut guard = shared.lock().unwrap();
        *guard.slot_mut(slot) = None;
    }

    fn publish_lock_update(
        shared: &Mutex<SharedLockMonitor>,
        tx: &Sender<bool>,
        update: impl FnOnce(&mut SessionLockState) -> Option<bool>,
    ) -> bool {
        let mut guard = shared.lock().unwrap();
        if guard.stopped {
            return false;
        }
        if let Some(locked) = update(&mut guard.state) {
            return tx.send(locked).is_ok();
        }
        true
    }

    fn dbus_name_has_owner(conn: &Connection, name: &str) -> bool {
        let Ok(reply) = conn.call_method(
            Some(DBUS_DEST),
            DBUS_PATH,
            Some(DBUS_IFACE),
            "NameHasOwner",
            &(name,),
        ) else {
            return false;
        };
        reply.body().deserialize::<bool>().unwrap_or(false)
    }

    fn dbus_add_match(conn: &Connection, rule: &MatchRule<'_>) -> zbus::Result<()> {
        let rule_str = rule.to_string();
        conn.call_method(
            Some(DBUS_DEST),
            DBUS_PATH,
            Some(DBUS_IFACE),
            "AddMatch",
            &(rule_str.as_str(),),
        )?;
        Ok(())
    }

    fn get_dbus_property<T: TryFrom<OwnedValue>>(
        conn: &Connection,
        dest: &str,
        path: &str,
        iface: &str,
        prop: &str,
    ) -> Option<T> {
        let reply = conn
            .call_method(
                Some(dest),
                path,
                Some(DBUS_PROPERTIES_IFACE),
                "Get",
                &(iface, prop),
            )
            .ok()?;
        let val: OwnedValue = reply.body().deserialize().ok()?;
        T::try_from(val).ok()
    }

    fn query_logind_locked_hint(conn: &Connection, session_path: &str) -> Option<bool> {
        get_dbus_property::<bool>(
            conn,
            LOGIND_DEST,
            session_path,
            LOGIND_SESSION_IFACE,
            "LockedHint",
        )
    }

    fn resolve_logind_session_path(conn: &Connection) -> Option<OwnedObjectPath> {
        // 1. Resolve by PID via `org.freedesktop.login1.Manager.GetSessionByPID`.
        if let Ok(reply) = conn.call_method(
            Some(LOGIND_DEST),
            LOGIND_PATH,
            Some(LOGIND_MANAGER_IFACE),
            "GetSessionByPID",
            &(process::id(),),
        ) && let Ok(path) = reply.body().deserialize::<OwnedObjectPath>()
        {
            return Some(path);
        }

        // 2. Fall back to `XDG_SESSION_ID` -> `GetSession`.
        if let Ok(session_id) = env::var("XDG_SESSION_ID")
            && !session_id.is_empty()
            && let Ok(reply) = conn.call_method(
                Some(LOGIND_DEST),
                LOGIND_PATH,
                Some(LOGIND_MANAGER_IFACE),
                "GetSession",
                &(session_id.as_str(),),
            )
            && let Ok(path) = reply.body().deserialize::<OwnedObjectPath>()
        {
            return Some(path);
        }

        // 3. Fall back to `/org/freedesktop/login1/session/auto`. Resolve its `Id`
        //    property back to the concrete session object path when possible, since
        //    `systemd-logind` emits `Lock`/`Unlock` and `PropertiesChanged` on the
        //    concrete path rather than on `/auto`.
        if let Some(session_id) = get_dbus_property::<String>(
            conn,
            LOGIND_DEST,
            LOGIND_AUTO_SESSION_PATH,
            LOGIND_SESSION_IFACE,
            "Id",
        ) && !session_id.is_empty()
            && let Ok(reply) = conn.call_method(
                Some(LOGIND_DEST),
                LOGIND_PATH,
                Some(LOGIND_MANAGER_IFACE),
                "GetSession",
                &(session_id.as_str(),),
            )
            && let Ok(path) = reply.body().deserialize::<OwnedObjectPath>()
        {
            return Some(path);
        }

        if query_logind_locked_hint(conn, LOGIND_AUTO_SESSION_PATH).is_some() {
            return OwnedObjectPath::try_from(LOGIND_AUTO_SESSION_PATH).ok();
        }

        None
    }

    fn add_logind_match_rules(conn: &Connection, session_path: &str) -> zbus::Result<()> {
        let lock_rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .sender(LOGIND_DEST)?
            .path(session_path)?
            .interface(LOGIND_SESSION_IFACE)?
            .member("Lock")?
            .build();
        dbus_add_match(conn, &lock_rule)?;

        let unlock_rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .sender(LOGIND_DEST)?
            .path(session_path)?
            .interface(LOGIND_SESSION_IFACE)?
            .member("Unlock")?
            .build();
        dbus_add_match(conn, &unlock_rule)?;

        let props_rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .sender(LOGIND_DEST)?
            .path(session_path)?
            .interface(DBUS_PROPERTIES_IFACE)?
            .member("PropertiesChanged")?
            .add_arg(LOGIND_SESSION_IFACE)?
            .build();
        dbus_add_match(conn, &props_rule)?;
        Ok(())
    }

    pub(super) fn run_logind_monitor(shared: &Mutex<SharedLockMonitor>, tx: &Sender<bool>) {
        let conn = match Connection::system() {
            Ok(conn) => conn,
            Err(err) => {
                debug!("System D-Bus unavailable; skipping logind session lock monitor: {err}");
                return;
            },
        };
        if !register_connection(shared, BusSlot::System, &conn) {
            return;
        }

        if !dbus_name_has_owner(&conn, LOGIND_DEST) {
            debug!("org.freedesktop.login1 is not running on the system bus.");
            clear_connection(shared, BusSlot::System);
            return;
        }

        let Some(session_path) = resolve_logind_session_path(&conn) else {
            debug!("Unable to resolve current logind session path; skipping logind lock monitor.");
            clear_connection(shared, BusSlot::System);
            return;
        };
        let session_path_str = session_path.as_str();

        // Create the message iterator before registering match rules and reading
        // the initial `LockedHint` so signals arriving in between are buffered.
        let iter = MessageIterator::from(&conn);
        if let Err(err) = add_logind_match_rules(&conn, session_path_str) {
            debug!("Failed to subscribe to logind session lock signals: {err}");
            clear_connection(shared, BusSlot::System);
            return;
        }

        info!(
            session_path = session_path_str,
            "Monitoring logind session lock state."
        );
        if let Some(initial_locked) = query_logind_locked_hint(&conn, session_path_str)
            && !publish_lock_update(shared, tx, |state| state.set_logind_locked(initial_locked))
        {
            clear_connection(shared, BusSlot::System);
            return;
        }

        for msg_res in iter {
            let msg = match msg_res {
                Ok(msg) => msg,
                Err(err) => {
                    debug!("System D-Bus lock monitor loop ended: {err}");
                    break;
                },
            };
            let Some(signal) = parse_logind_signal(&msg, session_path_str) else {
                continue;
            };
            let locked = match signal {
                LogindSignal::Locked(locked) => Some(locked),
                LogindSignal::LockedHintInvalidated => {
                    query_logind_locked_hint(&conn, session_path_str)
                },
            };
            if let Some(locked) = locked
                && !publish_lock_update(shared, tx, |state| state.set_logind_locked(locked))
            {
                break;
            }
        }

        clear_connection(shared, BusSlot::System);
    }

    fn add_screensaver_match_rules(conn: &Connection) -> zbus::Result<()> {
        for iface in [FDO_SCREENSAVER_IFACE, GNOME_SCREENSAVER_IFACE] {
            let rule = MatchRule::builder()
                .msg_type(MessageType::Signal)
                .interface(iface)?
                .member("ActiveChanged")?
                .build();
            dbus_add_match(conn, &rule)?;
        }
        Ok(())
    }

    fn query_screensaver_active(conn: &Connection) -> Option<bool> {
        let candidates = [
            (
                FDO_SCREENSAVER_IFACE,
                "/org/freedesktop/ScreenSaver",
                FDO_SCREENSAVER_IFACE,
            ),
            (FDO_SCREENSAVER_IFACE, "/ScreenSaver", FDO_SCREENSAVER_IFACE),
            (
                GNOME_SCREENSAVER_IFACE,
                "/org/gnome/ScreenSaver",
                GNOME_SCREENSAVER_IFACE,
            ),
        ];
        let mut found_any = false;
        for (dest, path, iface) in candidates {
            if !dbus_name_has_owner(conn, dest) {
                continue;
            }
            if let Ok(reply) = conn.call_method(Some(dest), path, Some(iface), "GetActive", &())
                && let Ok(active) = reply.body().deserialize::<bool>()
            {
                found_any = true;
                if active {
                    return Some(true);
                }
            }
        }
        found_any.then_some(false)
    }

    pub(super) fn run_screensaver_monitor(shared: &Mutex<SharedLockMonitor>, tx: &Sender<bool>) {
        let conn = match Connection::session() {
            Ok(conn) => conn,
            Err(err) => {
                debug!("Session D-Bus unavailable; skipping ScreenSaver lock monitor: {err}");
                return;
            },
        };
        if !register_connection(shared, BusSlot::Session, &conn) {
            return;
        }

        let iter = MessageIterator::from(&conn);
        if let Err(err) = add_screensaver_match_rules(&conn) {
            debug!("Failed to subscribe to ScreenSaver ActiveChanged signals: {err}");
            clear_connection(shared, BusSlot::Session);
            return;
        }

        debug!("Monitoring session D-Bus ScreenSaver lock state.");
        if let Some(initial_active) = query_screensaver_active(&conn)
            && !publish_lock_update(shared, tx, |state| {
                state.set_screensaver_locked(initial_active)
            })
        {
            clear_connection(shared, BusSlot::Session);
            return;
        }

        for msg_res in iter {
            let msg = match msg_res {
                Ok(msg) => msg,
                Err(err) => {
                    debug!("Session D-Bus lock monitor loop ended: {err}");
                    break;
                },
            };
            let Some(active) = parse_screensaver_signal(&msg) else {
                continue;
            };
            if !publish_lock_update(shared, tx, |state| state.set_screensaver_locked(active)) {
                break;
            }
        }

        clear_connection(shared, BusSlot::Session);
    }
}

#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::DBUS_PROPERTIES_IFACE;
#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::FDO_SCREENSAVER_IFACE;
#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::GNOME_SCREENSAVER_IFACE;
#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::LOGIND_SESSION_IFACE;
#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::LogindSignal;
#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::parse_logind_properties_changed;
#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::parse_logind_signal;
#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::parse_screensaver_signal;

/// Background D-Bus session lock monitor wired into `wprsc`'s `calloop` loop.
///
/// Dropping the monitor closes any active D-Bus connections and joins its
/// background listener threads cleanly without hanging. When built without the
/// `dbus` feature (or on non-Linux platforms), this monitor is a zero-overhead
/// no-op.
#[cfg(all(feature = "dbus", target_os = "linux"))]
pub struct SessionLockMonitor {
    shared: Arc<Mutex<dbus_impl::SharedLockMonitor>>,
    threads: Vec<JoinHandle<()>>,
}

#[cfg(all(feature = "dbus", target_os = "linux"))]
impl SessionLockMonitor {
    /// Starts the system-bus (`logind`) and session-bus (`ScreenSaver`) lock
    /// listeners and returns the monitor handle paired with a `calloop` channel
    /// emitting deduplicated `locked: bool` transitions.
    pub fn start() -> (Self, Channel<bool>) {
        let (tx, rx) = channel::channel();
        let shared = Arc::new(Mutex::new(dbus_impl::SharedLockMonitor::new()));
        let mut threads = Vec::with_capacity(2);

        {
            let shared = Arc::clone(&shared);
            let tx = tx.clone();
            match thread::Builder::new()
                .name("wprsc-dbus-logind".to_string())
                .spawn(move || dbus_impl::run_logind_monitor(&shared, &tx))
            {
                Ok(handle) => threads.push(handle),
                Err(err) => warn!("Failed to spawn logind session lock monitor thread: {err}"),
            }
        }

        {
            let shared = Arc::clone(&shared);
            match thread::Builder::new()
                .name("wprsc-dbus-screensaver".to_string())
                .spawn(move || dbus_impl::run_screensaver_monitor(&shared, &tx))
            {
                Ok(handle) => threads.push(handle),
                Err(err) => warn!("Failed to spawn ScreenSaver lock monitor thread: {err}"),
            }
        }

        (Self { shared, threads }, rx)
    }
}

#[cfg(all(feature = "dbus", target_os = "linux"))]
impl Drop for SessionLockMonitor {
    fn drop(&mut self) {
        let (system_conn, session_conn) = {
            let mut guard = self.shared.lock().unwrap();
            guard.stopped = true;
            (guard.system_conn.take(), guard.session_conn.take())
        };
        for conn in [system_conn, session_conn].into_iter().flatten() {
            // Best-effort teardown: closing the socket wakes any blocked
            // `MessageIterator::next()` on the worker thread.
            let _ = conn.close();
        }
        for handle in self.threads.drain(..) {
            if let Err(err) = handle.join() {
                warn!("Session lock monitor thread panicked: {err:?}");
            }
        }
    }
}

/// No-op session lock monitor used when built without the `dbus` feature or on
/// non-Linux platforms.
#[cfg(not(all(feature = "dbus", target_os = "linux")))]
pub struct SessionLockMonitor;

#[cfg(not(all(feature = "dbus", target_os = "linux")))]
impl SessionLockMonitor {
    /// Returns a no-op monitor handle and closed `calloop` channel because
    /// D-Bus monitoring is disabled on this target or build configuration.
    pub fn start() -> (Self, Channel<bool>) {
        debug!("D-Bus session lock monitor disabled on this target or build configuration.");
        let (_tx, rx) = channel::channel();
        (Self, rx)
    }
}

#[cfg(not(all(feature = "dbus", target_os = "linux")))]
impl Drop for SessionLockMonitor {
    fn drop(&mut self) {}
}

#[cfg(test)]
#[path = "session_lock_tests.rs"]
mod tests;
