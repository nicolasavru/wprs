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

//! Host D-Bus session lock/unlock and sleep/resume monitor for `wprsc`.
//!
//! Combines `systemd-logind` (`org.freedesktop.login1.Session` `Lock`/`Unlock`
//! signals and `LockedHint` property changes plus `org.freedesktop.login1.Manager`
//! `PrepareForSleep` on the system bus) with desktop `ScreenSaver`
//! (`org.freedesktop.ScreenSaver` and `org.gnome.ScreenSaver` `ActiveChanged`
//! signals on the session bus) and forwards deduplicated events over a
//! `calloop` channel. Missing D-Bus buses or transient bus disconnects degrade
//! gracefully and reconnect with bounded exponential backoff without failing
//! `wprsc`.

#[cfg(all(feature = "dbus", target_os = "linux"))]
use std::sync::Arc;
#[cfg(all(feature = "dbus", target_os = "linux"))]
use std::sync::Condvar;
#[cfg(all(feature = "dbus", target_os = "linux"))]
use std::sync::Mutex;
#[cfg(all(feature = "dbus", target_os = "linux"))]
use std::thread;
#[cfg(all(feature = "dbus", target_os = "linux"))]
use std::thread::JoinHandle;
#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
use std::time::Duration;

use calloop::channel;
use calloop::channel::Channel;
use wprs_protocol::prelude::*;
#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
use wprs_protocol::time::BootTime;

/// Host session lifecycle event delivered from [`SessionLockMonitor`] to
/// `wprsc`'s `calloop` event loop.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum SessionMonitorEvent {
    /// Effective lock/sleep pause state changed (`true` = locked or preparing
    /// for sleep, `false` = unlocked and awake).
    LockChanged(bool),
    /// `systemd-logind` emitted `PrepareForSleep(false)` on resume from
    /// suspend or hibernation.
    ResumedFromSleep,
}

/// Combines host lock and suspend signals from `systemd-logind` and desktop
/// `ScreenSaver` services using OR semantics and deduplicates effective
/// transitions.
#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
#[derive(Debug, Default)]
pub(crate) struct SessionLockState {
    logind_locked: bool,
    screensaver_locked: bool,
    sleeping: bool,
    effective_locked: bool,
}

#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
impl SessionLockState {
    fn sync(&mut self) -> Option<bool> {
        let next = self.logind_locked || self.screensaver_locked || self.sleeping;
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

    pub(crate) fn set_sleeping(&mut self, sleeping: bool) -> Option<bool> {
        self.sleeping = sleeping;
        self.sync()
    }

    #[cfg(test)]
    pub(crate) fn is_locked(&self) -> bool {
        self.effective_locked
    }
}

/// Bounded exponential backoff for reconnecting D-Bus monitor threads after
/// bus disconnects or transient unavailability.
#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct DbusReconnectBackoff {
    initial: Duration,
    max: Duration,
    stability_window: Duration,
    current_delay: Duration,
}

#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
const DBUS_RECONNECT_INITIAL_BACKOFF: Duration = Duration::from_secs(1);
#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
const DBUS_RECONNECT_MAX_BACKOFF: Duration = Duration::from_secs(30);
#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
const DBUS_RECONNECT_STABILITY_WINDOW: Duration = Duration::from_secs(5);

#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
impl Default for DbusReconnectBackoff {
    fn default() -> Self {
        Self::new(
            DBUS_RECONNECT_INITIAL_BACKOFF,
            DBUS_RECONNECT_MAX_BACKOFF,
            DBUS_RECONNECT_STABILITY_WINDOW,
        )
    }
}

#[cfg(any(all(feature = "dbus", target_os = "linux"), test))]
impl DbusReconnectBackoff {
    pub(crate) fn new(initial: Duration, max: Duration, stability_window: Duration) -> Self {
        assert!(!initial.is_zero(), "D-Bus backoff initial must be non-zero");
        assert!(max >= initial, "D-Bus backoff max must be >= initial");
        Self {
            initial,
            max,
            stability_window,
            current_delay: initial,
        }
    }

    /// Returns the delay before the next reconnect attempt, resetting to
    /// `initial` when the previous connection stayed alive at least
    /// `stability_window`.
    pub(crate) fn on_disconnect(
        &mut self,
        session_started_at: BootTime,
        now: BootTime,
        was_connected: bool,
    ) -> Duration {
        if was_connected
            && now.saturating_duration_since(session_started_at) >= self.stability_window
        {
            self.current_delay = self.initial;
        }
        let delay = self.current_delay;
        self.current_delay = self.current_delay.saturating_mul(2).min(self.max);
        delay
    }
}

#[cfg(all(feature = "dbus", target_os = "linux"))]
mod dbus_impl {
    use std::collections::HashMap;
    use std::collections::VecDeque;
    use std::env;
    use std::future::Future;
    use std::future::poll_fn;
    use std::pin::Pin;
    use std::pin::pin;
    use std::process;
    use std::sync::Condvar;
    use std::sync::Mutex;
    use std::task::Poll;
    use std::task::Waker;
    use std::time::Duration;

    use calloop::channel::Sender;
    use futures_core::Stream;
    use wprs_protocol::prelude::*;
    use wprs_protocol::time::BootTime;
    use zbus::Connection;
    use zbus::MatchRule;
    use zbus::MessageStream;
    use zbus::ObjectPath;
    use zbus::OwnedObjectPath;
    use zbus::OwnedVariant;
    use zbus::connection::Builder as ConnectionBuilder;
    use zbus::message::Message;
    use zbus::message::Type as MessageType;

    use crate::client::session_lock::DbusReconnectBackoff;
    use crate::client::session_lock::SessionLockState;
    use crate::client::session_lock::SessionMonitorEvent;

    const DBUS_DEST: &str = "org.freedesktop.DBus";
    const DBUS_PATH: &str = "/org/freedesktop/DBus";
    const DBUS_IFACE: &str = "org.freedesktop.DBus";
    const LOGIND_DEST: &str = "org.freedesktop.login1";
    pub(super) const LOGIND_PATH: &str = "/org/freedesktop/login1";
    pub(super) const LOGIND_MANAGER_IFACE: &str = "org.freedesktop.login1.Manager";
    pub(super) const LOGIND_SESSION_IFACE: &str = "org.freedesktop.login1.Session";
    const LOGIND_AUTO_SESSION_PATH: &str = "/org/freedesktop/login1/session/auto";
    pub(super) const DBUS_PROPERTIES_IFACE: &str = "org.freedesktop.DBus.Properties";
    pub(super) const FDO_SCREENSAVER_IFACE: &str = "org.freedesktop.ScreenSaver";
    pub(super) const GNOME_SCREENSAVER_IFACE: &str = "org.gnome.ScreenSaver";

    /// Per-RPC timeout on `zbus` connections so a stalled bus/service cannot
    /// wedge lock or sleep monitoring indefinitely.
    pub(super) const DBUS_METHOD_TIMEOUT: Duration = Duration::from_secs(5);

    /// Maximum number of parsed D-Bus signals buffered while draining
    /// [`MessageStream`] concurrently with an in-flight RPC.
    const MAX_BUFFERED_DBUS_SIGNALS: usize = 64;

    #[derive(Debug, Copy, Clone, Eq, PartialEq)]
    pub(crate) enum LogindSignal {
        Locked(bool),
        LockedHintInvalidated,
        PrepareForSleep(bool),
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

    pub(crate) fn parse_logind_signal(
        msg: &Message,
        session_path: Option<&str>,
    ) -> Option<LogindSignal> {
        if msg.message_type() != MessageType::Signal {
            return None;
        }
        let header = msg.header();
        let path = header.path().map(ObjectPath::as_str)?;
        let iface = header.interface()?.as_str();
        let member = header.member()?.as_str();
        if path == LOGIND_PATH && iface == LOGIND_MANAGER_IFACE && member == "PrepareForSleep" {
            return msg
                .body()
                .deserialize::<bool>()
                .ok()
                .map(LogindSignal::PrepareForSleep);
        }
        if session_path != Some(path) {
            return None;
        }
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

    #[derive(Debug, Copy, Clone, Eq, PartialEq)]
    enum MonitorExit {
        Stopped,
        Unavailable,
        Disconnected,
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

    fn is_stopped(shared: &(Mutex<SharedLockMonitor>, Condvar)) -> bool {
        shared.0.lock().unwrap().stopped
    }

    fn sleep_until_stopped(shared: &(Mutex<SharedLockMonitor>, Condvar), delay: Duration) -> bool {
        let deadline = BootTime::now() + delay;
        let mut guard = shared.0.lock().unwrap();
        while !guard.stopped {
            let remaining = deadline.saturating_duration_since(BootTime::now());
            if remaining.is_zero() {
                return true;
            }
            let (next_guard, _) = shared.1.wait_timeout(guard, remaining).unwrap();
            guard = next_guard;
        }
        false
    }

    async fn next_message(stream: &mut MessageStream) -> Option<zbus::Result<Message>> {
        poll_fn(|cx| Pin::new(&mut *stream).poll_next(cx)).await
    }

    /// Awaits `rpc` while continuously draining `stream` so `zbus`'s
    /// `SocketReader` cannot stall on a full `MessageStream` broadcast channel
    /// before delivering the RPC's `MethodReturn`.
    async fn run_rpc_draining_stream<T, F, M>(
        stream: &mut MessageStream,
        rpc: F,
        buffered: &mut VecDeque<M>,
        mut parse: impl FnMut(&Message) -> Option<M>,
    ) -> (T, bool)
    where
        F: Future<Output = T>,
    {
        let mut rpc = pin!(rpc);
        let mut stream_ended = false;
        poll_fn(|cx| {
            if !stream_ended {
                loop {
                    match Pin::new(&mut *stream).poll_next(cx) {
                        Poll::Ready(Some(Ok(msg))) => {
                            if let Some(parsed) = parse(&msg)
                                && buffered.len() < MAX_BUFFERED_DBUS_SIGNALS
                            {
                                buffered.push_back(parsed);
                            }
                        },
                        Poll::Ready(Some(Err(_)) | None) => {
                            stream_ended = true;
                            break;
                        },
                        Poll::Pending => break,
                    }
                }
            }
            match rpc.as_mut().poll(cx) {
                Poll::Ready(val) => Poll::Ready((val, stream_ended)),
                Poll::Pending => Poll::Pending,
            }
        })
        .await
    }

    fn run_until_stopped<F: Future<Output = MonitorExit>>(
        shared: &(Mutex<SharedLockMonitor>, Condvar),
        slot: BusSlot,
        future: F,
    ) -> MonitorExit {
        zbus::block_on(async {
            let outcome = {
                let mut future = pin!(future);
                poll_fn(|cx| {
                    {
                        let mut guard = shared.0.lock().unwrap();
                        if guard.stopped {
                            *guard.waker_mut(slot) = None;
                            return Poll::Ready(MonitorExit::Stopped);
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
                .await
            };
            *shared.0.lock().unwrap().waker_mut(slot) = None;
            outcome
        })
    }

    fn publish_lock_update(
        shared: &(Mutex<SharedLockMonitor>, Condvar),
        tx: &Sender<SessionMonitorEvent>,
        update: impl FnOnce(&mut SessionLockState) -> Option<bool>,
    ) -> bool {
        let mut guard = shared.0.lock().unwrap();
        if guard.stopped {
            return false;
        }
        if let Some(locked) = update(&mut guard.state) {
            return tx.send(SessionMonitorEvent::LockChanged(locked)).is_ok();
        }
        true
    }

    fn publish_resume_from_sleep(
        shared: &(Mutex<SharedLockMonitor>, Condvar),
        tx: &Sender<SessionMonitorEvent>,
    ) -> bool {
        let guard = shared.0.lock().unwrap();
        if guard.stopped {
            return false;
        }
        tx.send(SessionMonitorEvent::ResumedFromSleep).is_ok()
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

    async fn add_logind_match_rules(
        conn: &Connection,
        session_path: Option<&str>,
    ) -> zbus::Result<()> {
        let sleep_rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .sender(LOGIND_DEST)
            .path(LOGIND_PATH)
            .interface(LOGIND_MANAGER_IFACE)
            .member("PrepareForSleep")
            .build()?;
        dbus_add_match(conn, &sleep_rule).await?;

        let Some(session_path) = session_path else {
            return Ok(());
        };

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

    async fn run_logind_monitor_once(
        shared: &(Mutex<SharedLockMonitor>, Condvar),
        tx: &Sender<SessionMonitorEvent>,
        address: Option<&str>,
    ) -> MonitorExit {
        let builder = match address {
            Some(addr) => ConnectionBuilder::address(addr),
            None => ConnectionBuilder::system(),
        };
        let conn = match builder.method_timeout(DBUS_METHOD_TIMEOUT).build().await {
            Ok(conn) => conn,
            Err(err) => {
                debug!("System D-Bus unavailable; skipping logind monitor pass: {err}");
                return MonitorExit::Unavailable;
            },
        };

        if !dbus_name_has_owner(&conn, LOGIND_DEST).await {
            debug!("org.freedesktop.login1 is not running on the system bus.");
            return MonitorExit::Unavailable;
        }

        let session_path = resolve_logind_session_path(&conn).await;
        let session_path_str = session_path.as_deref().map(ObjectPath::as_str);

        // Register match rules before creating `MessageStream` so startup
        // `AddMatch` RPCs never race an unpolled broadcast channel.
        if let Err(err) = add_logind_match_rules(&conn, session_path_str).await {
            debug!("Failed to subscribe to logind signals: {err}");
            return MonitorExit::Disconnected;
        }

        let mut stream = MessageStream::from(&conn);
        let mut buffered = VecDeque::new();

        // Clear any stale `sleeping` flag from a prior disconnected bus session.
        if !publish_lock_update(shared, tx, |state| state.set_sleeping(false)) {
            return MonitorExit::Stopped;
        }

        if let Some(sp) = session_path_str {
            info!(
                session_path = sp,
                "Monitoring logind session lock and sleep state."
            );
            let (initial_locked, stream_ended) = run_rpc_draining_stream(
                &mut stream,
                query_logind_locked_hint(&conn, sp),
                &mut buffered,
                |msg| parse_logind_signal(msg, session_path_str),
            )
            .await;
            if let Some(locked) = initial_locked
                && !publish_lock_update(shared, tx, |state| state.set_logind_locked(locked))
            {
                return MonitorExit::Stopped;
            }
            if stream_ended {
                return MonitorExit::Disconnected;
            }
        } else {
            debug!(
                "Unable to resolve current logind session path; monitoring PrepareForSleep only."
            );
        }

        loop {
            let signal = if let Some(sig) = buffered.pop_front() {
                sig
            } else {
                match next_message(&mut stream).await {
                    Some(Ok(msg)) => {
                        let Some(sig) = parse_logind_signal(&msg, session_path_str) else {
                            continue;
                        };
                        sig
                    },
                    Some(Err(err)) => {
                        debug!("System D-Bus lock monitor loop ended: {err}");
                        return MonitorExit::Disconnected;
                    },
                    None => {
                        debug!("System D-Bus lock monitor stream closed.");
                        return MonitorExit::Disconnected;
                    },
                }
            };

            match signal {
                LogindSignal::Locked(locked) => {
                    if !publish_lock_update(shared, tx, |state| state.set_logind_locked(locked)) {
                        return MonitorExit::Stopped;
                    }
                },
                LogindSignal::LockedHintInvalidated => {
                    if let Some(sp) = session_path_str {
                        let (locked, stream_ended) = run_rpc_draining_stream(
                            &mut stream,
                            query_logind_locked_hint(&conn, sp),
                            &mut buffered,
                            |msg| parse_logind_signal(msg, session_path_str),
                        )
                        .await;
                        if let Some(locked) = locked
                            && !publish_lock_update(shared, tx, |state| {
                                state.set_logind_locked(locked)
                            })
                        {
                            return MonitorExit::Stopped;
                        }
                        if stream_ended {
                            return MonitorExit::Disconnected;
                        }
                    }
                },
                LogindSignal::PrepareForSleep(sleeping) => {
                    if !publish_lock_update(shared, tx, |state| state.set_sleeping(sleeping)) {
                        return MonitorExit::Stopped;
                    }
                    if !sleeping && !publish_resume_from_sleep(shared, tx) {
                        return MonitorExit::Stopped;
                    }
                },
            }
        }
    }

    pub(super) fn run_logind_monitor(
        shared: &(Mutex<SharedLockMonitor>, Condvar),
        tx: &Sender<SessionMonitorEvent>,
        address: Option<&str>,
    ) {
        let mut backoff = DbusReconnectBackoff::default();
        loop {
            if is_stopped(shared) {
                break;
            }
            let started_at = BootTime::now();
            let outcome = run_until_stopped(
                shared,
                BusSlot::System,
                run_logind_monitor_once(shared, tx, address),
            );
            if outcome == MonitorExit::Stopped || is_stopped(shared) {
                break;
            }
            let was_connected = outcome == MonitorExit::Disconnected;
            let delay = backoff.on_disconnect(started_at, BootTime::now(), was_connected);
            if was_connected {
                warn!(
                    ?delay,
                    "System D-Bus logind monitor disconnected; reconnecting with backoff.",
                );
            }
            if !sleep_until_stopped(shared, delay) {
                break;
            }
        }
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

    async fn run_screensaver_monitor_once(
        shared: &(Mutex<SharedLockMonitor>, Condvar),
        tx: &Sender<SessionMonitorEvent>,
        address: Option<&str>,
    ) -> MonitorExit {
        let builder = match address {
            Some(addr) => ConnectionBuilder::address(addr),
            None => ConnectionBuilder::session(),
        };
        let conn = match builder.method_timeout(DBUS_METHOD_TIMEOUT).build().await {
            Ok(conn) => conn,
            Err(err) => {
                debug!("Session D-Bus unavailable; skipping ScreenSaver monitor pass: {err}");
                return MonitorExit::Unavailable;
            },
        };

        if let Err(err) = add_screensaver_match_rules(&conn).await {
            debug!("Failed to subscribe to ScreenSaver ActiveChanged signals: {err}");
            return MonitorExit::Disconnected;
        }

        let mut stream = MessageStream::from(&conn);
        let mut buffered = VecDeque::new();

        debug!("Monitoring session D-Bus ScreenSaver lock state.");
        let (initial_active, stream_ended) = run_rpc_draining_stream(
            &mut stream,
            query_screensaver_active(&conn),
            &mut buffered,
            parse_screensaver_signal,
        )
        .await;
        if let Some(active) = initial_active
            && !publish_lock_update(shared, tx, |state| state.set_screensaver_locked(active))
        {
            return MonitorExit::Stopped;
        }
        if stream_ended {
            return MonitorExit::Disconnected;
        }

        loop {
            let active = if let Some(active) = buffered.pop_front() {
                active
            } else {
                match next_message(&mut stream).await {
                    Some(Ok(msg)) => {
                        let Some(active) = parse_screensaver_signal(&msg) else {
                            continue;
                        };
                        active
                    },
                    Some(Err(err)) => {
                        debug!("Session D-Bus lock monitor loop ended: {err}");
                        return MonitorExit::Disconnected;
                    },
                    None => {
                        debug!("Session D-Bus lock monitor stream closed.");
                        return MonitorExit::Disconnected;
                    },
                }
            };
            if !publish_lock_update(shared, tx, |state| state.set_screensaver_locked(active)) {
                return MonitorExit::Stopped;
            }
        }
    }

    pub(super) fn run_screensaver_monitor(
        shared: &(Mutex<SharedLockMonitor>, Condvar),
        tx: &Sender<SessionMonitorEvent>,
        address: Option<&str>,
    ) {
        let mut backoff = DbusReconnectBackoff::default();
        loop {
            if is_stopped(shared) {
                break;
            }
            let started_at = BootTime::now();
            let outcome = run_until_stopped(
                shared,
                BusSlot::Session,
                run_screensaver_monitor_once(shared, tx, address),
            );
            if outcome == MonitorExit::Stopped || is_stopped(shared) {
                break;
            }
            let was_connected = outcome == MonitorExit::Disconnected;
            let delay = backoff.on_disconnect(started_at, BootTime::now(), was_connected);
            if was_connected {
                warn!(
                    ?delay,
                    "Session D-Bus ScreenSaver monitor disconnected; reconnecting with backoff.",
                );
            }
            if !sleep_until_stopped(shared, delay) {
                break;
            }
        }
    }
}

#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::DBUS_PROPERTIES_IFACE;
#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::FDO_SCREENSAVER_IFACE;
#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::GNOME_SCREENSAVER_IFACE;
#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::LOGIND_MANAGER_IFACE;
#[cfg(all(feature = "dbus", target_os = "linux", test))]
use dbus_impl::LOGIND_PATH;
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

/// Background D-Bus session lock and sleep/resume monitor wired into `wprsc`'s
/// `calloop` loop.
///
/// Dropping the monitor wakes both background listener threads to cancel and
/// drop any active D-Bus connections, then joins them cleanly without hanging.
/// When built without the `dbus` feature or on non-Linux hosts, this monitor
/// is a zero-overhead no-op.
#[cfg(all(feature = "dbus", target_os = "linux"))]
pub struct SessionLockMonitor {
    shared: Arc<(Mutex<dbus_impl::SharedLockMonitor>, Condvar)>,
    threads: Vec<JoinHandle<()>>,
}

#[cfg(all(feature = "dbus", target_os = "linux"))]
impl SessionLockMonitor {
    /// Starts the system-bus (`logind`) and session-bus (`ScreenSaver`)
    /// listeners and returns the monitor handle paired with a `calloop` channel
    /// emitting deduplicated [`SessionMonitorEvent`] transitions.
    pub fn start() -> (Self, Channel<SessionMonitorEvent>) {
        Self::start_with_addresses(None, None)
    }

    fn start_with_addresses(
        system_bus_addr: Option<String>,
        session_bus_addr: Option<String>,
    ) -> (Self, Channel<SessionMonitorEvent>) {
        let (tx, rx) = channel::channel();
        let shared = Arc::new((
            Mutex::new(dbus_impl::SharedLockMonitor::new()),
            Condvar::new(),
        ));
        let mut threads = Vec::with_capacity(2);

        {
            let shared = Arc::clone(&shared);
            let tx = tx.clone();
            match thread::Builder::new()
                .name("wprsc-dbus-logind".to_string())
                .spawn(move || {
                    dbus_impl::run_logind_monitor(&shared, &tx, system_bus_addr.as_deref())
                }) {
                Ok(handle) => threads.push(handle),
                Err(err) => warn!("Failed to spawn logind session lock monitor thread: {err}"),
            }
        }

        {
            let shared = Arc::clone(&shared);
            match thread::Builder::new()
                .name("wprsc-dbus-screensaver".to_string())
                .spawn(move || {
                    dbus_impl::run_screensaver_monitor(&shared, &tx, session_bus_addr.as_deref())
                }) {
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
        let (system_waker, session_waker) = {
            let mut guard = self.shared.0.lock().unwrap();
            guard.stopped = true;
            (guard.system_waker.take(), guard.session_waker.take())
        };
        self.shared.1.notify_all();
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

/// No-op session lock monitor used when D-Bus monitoring is unavailable.
#[cfg(not(all(feature = "dbus", target_os = "linux")))]
pub struct SessionLockMonitor;

#[cfg(not(all(feature = "dbus", target_os = "linux")))]
impl SessionLockMonitor {
    /// Returns a no-op monitor handle and closed `calloop` channel because
    /// D-Bus monitoring is disabled at compile time or unsupported on this OS.
    pub fn start() -> (Self, Channel<SessionMonitorEvent>) {
        debug!("D-Bus session lock monitor unavailable on this target or build.");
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
