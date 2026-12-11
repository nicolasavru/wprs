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

#[cfg(feature = "dbus")]
use std::sync::Arc;
#[cfg(feature = "dbus")]
use std::sync::Mutex;
#[cfg(feature = "dbus")]
use std::thread;
#[cfg(feature = "dbus")]
use std::thread::JoinHandle;

use smithay::reexports::calloop::channel;
use smithay::reexports::calloop::channel::Channel;

use crate::prelude::*;

/// Combines host lock signals from `systemd-logind` and desktop `ScreenSaver`
/// services using OR semantics and deduplicates effective transitions.
#[cfg(any(feature = "dbus", test))]
#[derive(Debug, Default)]
pub(crate) struct SessionLockState {
    logind_locked: bool,
    screensaver_locked: bool,
    effective_locked: bool,
}

#[cfg(any(feature = "dbus", test))]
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

#[cfg(feature = "dbus")]
mod dbus_impl {
    use std::collections::HashMap;
    use std::env;
    use std::future::Future;
    use std::future::poll_fn;
    use std::pin::Pin;
    use std::pin::pin;
    use std::process;
    use std::sync::Mutex;
    use std::task::Poll;
    use std::task::Waker;

    use futures_core::Stream;
    use smithay::reexports::calloop::channel::Sender;
    use zbus::Connection;
    use zbus::MatchRule;
    use zbus::MessageStream;
    use zbus::ObjectPath;
    use zbus::OwnedObjectPath;
    use zbus::OwnedVariant;
    use zbus::message::Message;
    use zbus::message::Type as MessageType;

    use crate::client::session_lock::SessionLockState;
    use crate::prelude::*;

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
        changed: &HashMap<String, OwnedVariant>,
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
                    HashMap<String, OwnedVariant>,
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
        pub(super) system_waker: Option<Waker>,
        pub(super) session_waker: Option<Waker>,
    }

    impl SharedLockMonitor {
        pub(super) fn new() -> Self {
            Self {
                state: SessionLockState::default(),
                stopped: false,
                system_waker: None,
                session_waker: None,
            }
        }

        fn waker_mut(&mut self, slot: BusSlot) -> &mut Option<Waker> {
            match slot {
                BusSlot::System => &mut self.system_waker,
                BusSlot::Session => &mut self.session_waker,
            }
        }
    }

    async fn next_message(stream: &mut MessageStream) -> Option<zbus::Result<Message>> {
        poll_fn(|cx| Pin::new(&mut *stream).poll_next(cx)).await
    }

    fn run_until_stopped<F: Future<Output = ()>>(
        shared: &Mutex<SharedLockMonitor>,
        slot: BusSlot,
        future: F,
    ) {
        zbus::block_on(async {
            {
                let mut future = pin!(future);
                poll_fn(|cx| {
                    {
                        let mut guard = shared.lock().unwrap();
                        if guard.stopped {
                            *guard.waker_mut(slot) = None;
                            return Poll::Ready(());
                        }
                        let waker_slot = guard.waker_mut(slot);
                        if !waker_slot
                            .as_ref()
                            .is_some_and(|existing| existing.will_wake(cx.waker()))
                        {
                            *waker_slot = Some(cx.waker().clone());
                        }
                    }
                    future.as_mut().poll(cx)
                })
                .await;
            }
            *shared.lock().unwrap().waker_mut(slot) = None;
        });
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

    async fn dbus_name_has_owner(conn: &Connection, name: &str) -> bool {
        let Ok(reply) = conn
            .call_method(
                Some(DBUS_DEST),
                DBUS_PATH,
                Some(DBUS_IFACE),
                "NameHasOwner",
                &(name,),
            )
            .await
        else {
            return false;
        };
        reply.body().deserialize::<bool>().unwrap_or(false)
    }

    async fn dbus_add_match(conn: &Connection, rule: &MatchRule<'_>) -> zbus::Result<()> {
        let rule_str = rule.to_string();
        conn.call_method(
            Some(DBUS_DEST),
            DBUS_PATH,
            Some(DBUS_IFACE),
            "AddMatch",
            &(rule_str.as_str(),),
        )
        .await?;
        Ok(())
    }

    async fn get_dbus_property<T: TryFrom<OwnedVariant>>(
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
            .await
            .ok()?;
        let val: OwnedVariant = reply.body().deserialize().ok()?;
        T::try_from(val).ok()
    }

    async fn query_logind_locked_hint(conn: &Connection, session_path: &str) -> Option<bool> {
        get_dbus_property::<bool>(
            conn,
            LOGIND_DEST,
            session_path,
            LOGIND_SESSION_IFACE,
            "LockedHint",
        )
        .await
    }

    async fn resolve_logind_session_path(conn: &Connection) -> Option<OwnedObjectPath> {
        // 1. Resolve by PID via `org.freedesktop.login1.Manager.GetSessionByPID`.
        if let Ok(reply) = conn
            .call_method(
                Some(LOGIND_DEST),
                LOGIND_PATH,
                Some(LOGIND_MANAGER_IFACE),
                "GetSessionByPID",
                &(process::id(),),
            )
            .await
            && let Ok(path) = reply.body().deserialize::<OwnedObjectPath>()
        {
            return Some(path);
        }

        // 2. Fall back to `XDG_SESSION_ID` -> `GetSession`.
        if let Ok(session_id) = env::var("XDG_SESSION_ID")
            && !session_id.is_empty()
            && let Ok(reply) = conn
                .call_method(
                    Some(LOGIND_DEST),
                    LOGIND_PATH,
                    Some(LOGIND_MANAGER_IFACE),
                    "GetSession",
                    &(session_id.as_str(),),
                )
                .await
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
        )
        .await
            && !session_id.is_empty()
            && let Ok(reply) = conn
                .call_method(
                    Some(LOGIND_DEST),
                    LOGIND_PATH,
                    Some(LOGIND_MANAGER_IFACE),
                    "GetSession",
                    &(session_id.as_str(),),
                )
                .await
            && let Ok(path) = reply.body().deserialize::<OwnedObjectPath>()
        {
            return Some(path);
        }

        if query_logind_locked_hint(conn, LOGIND_AUTO_SESSION_PATH)
            .await
            .is_some()
        {
            return OwnedObjectPath::try_from(LOGIND_AUTO_SESSION_PATH).ok();
        }

        None
    }

    async fn add_logind_match_rules(conn: &Connection, session_path: &str) -> zbus::Result<()> {
        let lock_rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .sender(LOGIND_DEST)
            .path(session_path)
            .interface(LOGIND_SESSION_IFACE)
            .member("Lock")
            .build()?;
        dbus_add_match(conn, &lock_rule).await?;

        let unlock_rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .sender(LOGIND_DEST)
            .path(session_path)
            .interface(LOGIND_SESSION_IFACE)
            .member("Unlock")
            .build()?;
        dbus_add_match(conn, &unlock_rule).await?;

        let props_rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .sender(LOGIND_DEST)
            .path(session_path)
            .interface(DBUS_PROPERTIES_IFACE)
            .member("PropertiesChanged")
            .add_arg(LOGIND_SESSION_IFACE)
            .build()?;
        dbus_add_match(conn, &props_rule).await?;
        Ok(())
    }

    async fn run_logind_monitor_async(shared: &Mutex<SharedLockMonitor>, tx: &Sender<bool>) {
        let conn = match Connection::system().await {
            Ok(conn) => conn,
            Err(err) => {
                debug!("System D-Bus unavailable; skipping logind session lock monitor: {err}");
                return;
            },
        };

        if !dbus_name_has_owner(&conn, LOGIND_DEST).await {
            debug!("org.freedesktop.login1 is not running on the system bus.");
            return;
        }

        let Some(session_path) = resolve_logind_session_path(&conn).await else {
            debug!("Unable to resolve current logind session path; skipping logind lock monitor.");
            return;
        };
        let session_path_str = session_path.as_str();

        // Create the message stream before registering match rules and reading
        // the initial `LockedHint` so signals arriving in between are buffered.
        let mut stream = MessageStream::from(&conn);
        if let Err(err) = add_logind_match_rules(&conn, session_path_str).await {
            debug!("Failed to subscribe to logind session lock signals: {err}");
            return;
        }

        info!(
            session_path = session_path_str,
            "Monitoring logind session lock state."
        );
        if let Some(initial_locked) = query_logind_locked_hint(&conn, session_path_str).await
            && !publish_lock_update(shared, tx, |state| state.set_logind_locked(initial_locked))
        {
            return;
        }

        while let Some(msg_res) = next_message(&mut stream).await {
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
                    query_logind_locked_hint(&conn, session_path_str).await
                },
            };
            if let Some(locked) = locked
                && !publish_lock_update(shared, tx, |state| state.set_logind_locked(locked))
            {
                break;
            }
        }
    }

    pub(super) fn run_logind_monitor(shared: &Mutex<SharedLockMonitor>, tx: &Sender<bool>) {
        run_until_stopped(
            shared,
            BusSlot::System,
            run_logind_monitor_async(shared, tx),
        );
    }

    async fn add_screensaver_match_rules(conn: &Connection) -> zbus::Result<()> {
        for iface in [FDO_SCREENSAVER_IFACE, GNOME_SCREENSAVER_IFACE] {
            let rule = MatchRule::builder()
                .msg_type(MessageType::Signal)
                .interface(iface)
                .member("ActiveChanged")
                .build()?;
            dbus_add_match(conn, &rule).await?;
        }
        Ok(())
    }

    async fn query_screensaver_active(conn: &Connection) -> Option<bool> {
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
            if !dbus_name_has_owner(conn, dest).await {
                continue;
            }
            if let Ok(reply) = conn
                .call_method(Some(dest), path, Some(iface), "GetActive", &())
                .await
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

    async fn run_screensaver_monitor_async(shared: &Mutex<SharedLockMonitor>, tx: &Sender<bool>) {
        let conn = match Connection::session().await {
            Ok(conn) => conn,
            Err(err) => {
                debug!("Session D-Bus unavailable; skipping ScreenSaver lock monitor: {err}");
                return;
            },
        };

        let mut stream = MessageStream::from(&conn);
        if let Err(err) = add_screensaver_match_rules(&conn).await {
            debug!("Failed to subscribe to ScreenSaver ActiveChanged signals: {err}");
            return;
        }

        debug!("Monitoring session D-Bus ScreenSaver lock state.");
        if let Some(initial_active) = query_screensaver_active(&conn).await
            && !publish_lock_update(shared, tx, |state| {
                state.set_screensaver_locked(initial_active)
            })
        {
            return;
        }

        while let Some(msg_res) = next_message(&mut stream).await {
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
    }

    pub(super) fn run_screensaver_monitor(shared: &Mutex<SharedLockMonitor>, tx: &Sender<bool>) {
        run_until_stopped(
            shared,
            BusSlot::Session,
            run_screensaver_monitor_async(shared, tx),
        );
    }
}

#[cfg(all(feature = "dbus", test))]
use dbus_impl::DBUS_PROPERTIES_IFACE;
#[cfg(all(feature = "dbus", test))]
use dbus_impl::FDO_SCREENSAVER_IFACE;
#[cfg(all(feature = "dbus", test))]
use dbus_impl::GNOME_SCREENSAVER_IFACE;
#[cfg(all(feature = "dbus", test))]
use dbus_impl::LOGIND_SESSION_IFACE;
#[cfg(all(feature = "dbus", test))]
use dbus_impl::LogindSignal;
#[cfg(all(feature = "dbus", test))]
use dbus_impl::parse_logind_properties_changed;
#[cfg(all(feature = "dbus", test))]
use dbus_impl::parse_logind_signal;
#[cfg(all(feature = "dbus", test))]
use dbus_impl::parse_screensaver_signal;

/// Background D-Bus session lock monitor wired into `wprsc`'s `calloop` loop.
///
/// Dropping the monitor wakes both background listener threads to cancel and
/// drop any active D-Bus connections, then joins them cleanly without hanging.
/// When built without the `dbus` feature, this monitor is a zero-overhead
/// no-op.
#[cfg(feature = "dbus")]
pub struct SessionLockMonitor {
    shared: Arc<Mutex<dbus_impl::SharedLockMonitor>>,
    threads: Vec<JoinHandle<()>>,
}

#[cfg(feature = "dbus")]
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

#[cfg(feature = "dbus")]
impl Drop for SessionLockMonitor {
    fn drop(&mut self) {
        let (system_waker, session_waker) = {
            let mut guard = self.shared.lock().unwrap();
            guard.stopped = true;
            (guard.system_waker.take(), guard.session_waker.take())
        };
        for waker in [system_waker, session_waker].into_iter().flatten() {
            waker.wake();
        }
        for handle in self.threads.drain(..) {
            if let Err(err) = handle.join() {
                warn!("Session lock monitor thread panicked: {err:?}");
            }
        }
    }
}

/// No-op session lock monitor used when built without the `dbus` feature.
#[cfg(not(feature = "dbus"))]
pub struct SessionLockMonitor;

#[cfg(not(feature = "dbus"))]
impl SessionLockMonitor {
    /// Returns a no-op monitor handle and closed `calloop` channel because
    /// D-Bus monitoring is disabled at compile time.
    pub fn start() -> (Self, Channel<bool>) {
        debug!("D-Bus session lock monitor disabled (`dbus` feature not enabled).");
        let (_tx, rx) = channel::channel();
        (Self, rx)
    }
}

#[cfg(not(feature = "dbus"))]
impl Drop for SessionLockMonitor {
    fn drop(&mut self) {}
}

#[cfg(test)]
#[path = "session_lock_tests.rs"]
mod tests;
