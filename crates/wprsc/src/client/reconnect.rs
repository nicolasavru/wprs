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

//! Non-blocking automatic reconnection policy, exponential backoff state
//! machine, and `calloop` transport driver for `wprsc`.

use std::path::PathBuf;
use std::process::Command;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use calloop::LoopSignal;
use calloop::RegistrationToken;
use calloop::channel;
use calloop::channel::Event as ChannelEvent;
use calloop::timer::TimeoutAction;
use calloop::timer::Timer;
use wprs_protocol::constants;
use wprs_protocol::control_server::ReattachState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientConnectOptions;
use wprs_protocol::serialization::DisconnectReason;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::systemd;
use wprs_protocol::time::BootTime;
use wprs_protocol::transport::MultiStreamDialer;
use wprs_protocol::transport::TransportConnectOptions;
use wprs_protocol::transport::TransportEndpoint;

use crate::client::HeartbeatTickAction;
use crate::client::WprsClientState;

/// Default initial reconnect backoff after a retryable disconnect or startup
/// connect failure.
pub const DEFAULT_INITIAL_BACKOFF: Duration = Duration::from_millis(200);

/// Default upper bound on exponential reconnect backoff.
pub const DEFAULT_MAX_BACKOFF: Duration = Duration::from_secs(5);

/// Default minimum connected duration with server traffic received before
/// reconnect backoff resets back to [`DEFAULT_INITIAL_BACKOFF`].
pub const DEFAULT_STABILITY_WINDOW: Duration = Duration::from_secs(5);

/// Returns whether `wprsc` should attempt to reconnect after `reason` under
/// `auto_reconnect`.
///
/// Terminal disconnect reasons (displacement by another client, `--no-force`
/// rejection, serialization schema mismatch, and local shutdown) always return
/// `false` even when `auto_reconnect` is enabled so displaced or incompatible
/// clients never ping-pong.
#[inline]
pub const fn should_retry_disconnect(auto_reconnect: bool, reason: &DisconnectReason) -> bool {
    auto_reconnect && reason.should_reconnect()
}

/// Returns whether `wprsc` should stay alive in idle standby instead of exiting
/// after `reason` when `--standby-on-displace` is enabled.
///
/// Displacement by a newer client always enters standby. `--no-force` startup or
/// reattach collisions (`AlreadyConnected` with `force == false`) also enter
/// standby so supervised kiosk sessions never crash-loop while another client
/// holds `wprsd`.
#[inline]
pub const fn should_enter_standby(
    standby_on_displace: bool,
    force: bool,
    reason: &DisconnectReason,
) -> bool {
    standby_on_displace
        && (matches!(reason, DisconnectReason::Displaced)
            || (!force && matches!(reason, DisconnectReason::AlreadyConnected)))
}

/// Returns whether `wprsc` should keep configured host `xdg_toplevel` windows
/// (and their live `wl_subsurface` subtrees) mapped in place across a
/// disconnect while auto-reconnecting to the same `wprsd`.
///
/// Requires retryable disconnect + active auto-reconnect + a known non-zero
/// `server_instance_id` from the disconnected session.
#[inline]
pub const fn should_preserve_windows_on_disconnect(
    auto_reconnect: bool,
    reason: &DisconnectReason,
    server_instance_id: Option<[u8; 16]>,
) -> bool {
    should_retry_disconnect(auto_reconnect, reason) && server_instance_id.is_some()
}

/// Pure, deterministic exponential backoff state machine for `wprsc`
/// reconnection.
///
/// Backoff doubles on each failed attempt up to `max`, and resets back to
/// `initial` only after a session has stayed connected for at least
/// `stability_window` AND received at least one message from `wprsd`. This
/// prevents tight reconnect spin if `wprsd` accepts a connection and crashes
/// or stalls immediately afterwards.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ReconnectBackoff {
    initial: Duration,
    max: Duration,
    stability_window: Duration,
    current_delay: Duration,
    attempts: u32,
    connected_since: Option<BootTime>,
    received_server_message: bool,
}

impl Default for ReconnectBackoff {
    fn default() -> Self {
        Self::new(
            DEFAULT_INITIAL_BACKOFF,
            DEFAULT_MAX_BACKOFF,
            DEFAULT_STABILITY_WINDOW,
        )
    }
}

impl ReconnectBackoff {
    /// Creates a backoff state machine with explicit `initial`, `max`, and
    /// `stability_window` durations.
    ///
    /// # Panics
    ///
    /// Panics if `initial` is zero or `max < initial`.
    pub fn new(initial: Duration, max: Duration, stability_window: Duration) -> Self {
        assert!(
            !initial.is_zero(),
            "initial reconnect backoff must be non-zero"
        );
        assert!(
            max >= initial,
            "max reconnect backoff ({max:?}) must be >= initial ({initial:?})",
        );
        Self {
            initial,
            max,
            stability_window,
            current_delay: initial,
            attempts: 0,
            connected_since: None,
            received_server_message: false,
        }
    }

    /// Records that a transport connection became active at `now`.
    ///
    /// Backoff is intentionally not reset immediately so an immediate post-
    /// accept crash continues backing off instead of spinning at `initial`.
    pub fn on_connected(&mut self, now: BootTime) {
        self.connected_since = Some(now);
        self.received_server_message = false;
    }

    /// Records that at least one protocol message arrived from `wprsd` at
    /// `now`, resetting backoff once the session satisfies the stability
    /// window.
    pub fn on_server_message(&mut self, now: BootTime) {
        self.received_server_message = true;
        if self.is_session_stable(now) {
            self.current_delay = self.initial;
            self.attempts = 0;
        }
    }

    /// Returns whether the current connection has received server traffic and
    /// stayed alive for at least `stability_window`.
    pub fn is_session_stable(&self, now: BootTime) -> bool {
        self.received_server_message
            && self
                .connected_since
                .is_some_and(|since| now.saturating_duration_since(since) >= self.stability_window)
    }

    /// Records a retryable disconnect or failed connect attempt at `now` and
    /// returns the delay to wait before the next attempt.
    pub fn on_disconnect_or_failure(&mut self, now: BootTime) -> Duration {
        if self.is_session_stable(now) {
            self.current_delay = self.initial;
            self.attempts = 0;
        }
        self.connected_since = None;
        self.received_server_message = false;

        let delay = self.current_delay;
        self.attempts = self.attempts.saturating_add(1);
        self.current_delay = self.current_delay.saturating_mul(2).min(self.max);
        delay
    }

    /// Resets reconnect backoff back to the initial delay (used on host resume
    /// from suspend so reconnection begins immediately).
    pub fn reset(&mut self) {
        self.current_delay = self.initial;
        self.attempts = 0;
    }

    /// Returns the number of consecutive retry attempts since the last stable
    /// session.
    pub const fn attempts(&self) -> u32 {
        self.attempts
    }

    /// Returns the delay that will be returned by the next
    /// [`Self::on_disconnect_or_failure`] call assuming the session is not yet
    /// stable.
    pub const fn next_delay(&self) -> Duration {
        self.current_delay
    }
}

/// Connects `wprsc` to `endpoint`, automatically falling back to
/// `fallback_endpoint` on an initial QUIC transport error (for example when
/// UDP is blocked by a firewall).
///
/// Handshake rejections (`AlreadyConnected`, `VersionMismatch`, `Displaced`)
/// are never masked by fallback. Returns the connected [`Serializer`] together
/// with the active [`TransportEndpoint`] that succeeded.
pub fn connect_client_with_fallback(
    endpoint: &TransportEndpoint,
    fallback_endpoint: Option<&TransportEndpoint>,
    transport_options: TransportConnectOptions,
    quic_dialer: Option<&Arc<dyn MultiStreamDialer>>,
    connect_options: ClientConnectOptions,
) -> std::result::Result<(Serializer<Event, Request>, TransportEndpoint), DisconnectReason> {
    match Serializer::new_client_at_endpoint_with_dialer(
        endpoint,
        transport_options,
        quic_dialer,
        connect_options.clone(),
    ) {
        Ok(serializer) => Ok((serializer, endpoint.clone())),
        Err(reason @ DisconnectReason::TransportError(_)) if endpoint.is_quic() => {
            let Some(fallback) = fallback_endpoint else {
                return Err(reason);
            };
            warn!(
                quic_endpoint = %endpoint,
                fallback_endpoint = %fallback,
                %reason,
                "Initial QUIC connection failed; falling back to secondary transport.",
            );
            let serializer =
                Serializer::new_client_at_endpoint(fallback, transport_options, connect_options)?;
            Ok((serializer, fallback.clone()))
        },
        Err(reason) => Err(reason),
    }
}

/// Configuration for `wprsc`'s `calloop` transport and auto-reconnect driver.
#[derive(Debug, Clone)]
pub struct ReconnectConfig {
    pub endpoint: TransportEndpoint,
    pub fallback_endpoint: Option<TransportEndpoint>,
    pub allow_insecure_tcp: bool,
    pub tcp_bbr: bool,
    pub quic_dialer: Option<Arc<dyn MultiStreamDialer>>,
    pub connect_options: ClientConnectOptions,
    pub auto_reconnect: bool,
    pub standby_on_displace: bool,
    pub on_displace_command: Option<String>,
    pub control_socket_path: Option<PathBuf>,
    pub initial_backoff: Duration,
    pub max_backoff: Duration,
    pub stability_window: Duration,
    pub heartbeat_interval: Duration,
}

impl ReconnectConfig {
    pub fn new(
        endpoint: impl Into<TransportEndpoint>,
        connect_options: ClientConnectOptions,
        auto_reconnect: bool,
    ) -> Self {
        Self {
            endpoint: endpoint.into(),
            fallback_endpoint: None,
            allow_insecure_tcp: false,
            tcp_bbr: false,
            quic_dialer: None,
            connect_options,
            auto_reconnect,
            standby_on_displace: false,
            on_displace_command: None,
            control_socket_path: None,
            initial_backoff: DEFAULT_INITIAL_BACKOFF,
            max_backoff: DEFAULT_MAX_BACKOFF,
            stability_window: DEFAULT_STABILITY_WINDOW,
            heartbeat_interval: constants::HEARTBEAT_INTERVAL,
        }
    }

    pub const fn with_allow_insecure_tcp(mut self, allow_insecure_tcp: bool) -> Self {
        self.allow_insecure_tcp = allow_insecure_tcp;
        self
    }

    pub const fn with_tcp_bbr(mut self, tcp_bbr: bool) -> Self {
        self.tcp_bbr = tcp_bbr;
        self
    }

    pub fn with_fallback_endpoint(mut self, fallback_endpoint: Option<TransportEndpoint>) -> Self {
        self.fallback_endpoint = fallback_endpoint;
        self
    }

    pub fn with_quic_dialer(mut self, quic_dialer: Option<Arc<dyn MultiStreamDialer>>) -> Self {
        self.quic_dialer = quic_dialer;
        self
    }

    pub const fn with_standby_on_displace(mut self, standby_on_displace: bool) -> Self {
        self.standby_on_displace = standby_on_displace;
        self
    }

    pub fn with_on_displace_command(mut self, on_displace_command: Option<String>) -> Self {
        self.on_displace_command = on_displace_command;
        self
    }

    pub fn with_control_socket_path(mut self, control_socket_path: Option<PathBuf>) -> Self {
        self.control_socket_path = control_socket_path;
        self
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum DisconnectSource {
    ReaderClosed,
    HeartbeatTimer,
    External,
}

#[derive(Debug)]
enum TransportPhase {
    Connected {
        session_id: u64,
        reader_token: RegistrationToken,
        heartbeat_token: RegistrationToken,
    },
    WaitingBackoff {
        backoff_id: u64,
        timer_token: RegistrationToken,
    },
    Connecting {
        attempt_id: u64,
        result_token: RegistrationToken,
        cancelled: Arc<AtomicBool>,
        warm_cache_resume: bool,
        force_used: bool,
    },
    /// Parked after displacement (or `--no-force` collision) with `--standby-on-displace`.
    /// Host Wayland globals, control socket, and session lock monitoring remain active.
    Standby,
    Stopped,
}

#[derive(Debug)]
pub(crate) struct ClientTransportDriver {
    config: ReconnectConfig,
    backoff: ReconnectBackoff,
    phase: TransportPhase,
    next_generation: u64,
    connected_sessions: u64,
    reconnect_attempts: u64,
    stop_loop_signal: Option<LoopSignal>,
    displace_hook_running: Arc<AtomicBool>,
}

impl ClientTransportDriver {
    fn new(config: ReconnectConfig, stop_loop_signal: Option<LoopSignal>) -> Self {
        let backoff = ReconnectBackoff::new(
            config.initial_backoff,
            config.max_backoff,
            config.stability_window,
        );
        Self {
            config,
            backoff,
            phase: TransportPhase::Stopped,
            next_generation: 1,
            connected_sessions: 0,
            reconnect_attempts: 0,
            stop_loop_signal,
            displace_hook_running: Arc::new(AtomicBool::new(false)),
        }
    }

    fn next_generation(&mut self) -> u64 {
        let generation = self.next_generation;
        self.next_generation = self
            .next_generation
            .checked_add(1)
            .expect("ClientTransportDriver generation overflowed u64");
        generation
    }

    pub(crate) fn on_server_message(&mut self, now: BootTime) {
        self.backoff.on_server_message(now);
    }

    pub(crate) fn cancel_for_drop(&self) {
        if let TransportPhase::Connecting { cancelled, .. } = &self.phase {
            cancelled.store(true, Ordering::Release);
        }
    }

    pub(crate) fn auto_reconnect(&self) -> bool {
        self.config.auto_reconnect
    }

    pub(crate) fn is_stopped(&self) -> bool {
        matches!(self.phase, TransportPhase::Stopped)
    }

    pub(crate) fn is_standby(&self) -> bool {
        matches!(self.phase, TransportPhase::Standby)
    }

    pub(crate) fn connected_sessions(&self) -> u64 {
        self.connected_sessions
    }

    pub(crate) fn reconnect_attempts(&self) -> u64 {
        self.reconnect_attempts
    }
}

impl WprsClientState {
    fn is_active_transport_session(&self, expected_session_id: u64) -> bool {
        self.transport_driver.as_ref().is_some_and(|driver| {
            matches!(
                driver.phase,
                TransportPhase::Connected { session_id, .. } if session_id == expected_session_id
            )
        })
    }

    fn stop_transport_driver(&mut self) {
        let Some(driver) = self.transport_driver.as_mut() else {
            return;
        };
        let old_phase = std::mem::replace(&mut driver.phase, TransportPhase::Stopped);
        let stop_signal = driver.stop_loop_signal.clone();
        match old_phase {
            TransportPhase::Connected {
                reader_token,
                heartbeat_token,
                ..
            } => {
                self.lh.remove(reader_token);
                self.lh.remove(heartbeat_token);
            },
            TransportPhase::WaitingBackoff { timer_token, .. } => {
                self.lh.remove(timer_token);
            },
            TransportPhase::Connecting {
                result_token,
                cancelled,
                ..
            } => {
                cancelled.store(true, Ordering::Release);
                self.lh.remove(result_token);
            },
            TransportPhase::Standby | TransportPhase::Stopped => {},
        }
        if let Some(signal) = stop_signal {
            signal.stop();
        }
    }

    fn enter_standby(&mut self, reason: &DisconnectReason, invoke_hook: bool) {
        let hook_info = {
            let Some(driver) = self.transport_driver.as_mut() else {
                return;
            };
            driver.phase = TransportPhase::Standby;
            info!(
                %reason,
                endpoint = %driver.config.endpoint,
                "Entered displaced standby; staying alive until host unlock or `wprs ctl reattach`.",
            );
            if invoke_hook {
                driver.config.on_displace_command.clone().map(|cmd| {
                    (
                        cmd,
                        driver.config.control_socket_path.clone(),
                        Arc::clone(&driver.displace_hook_running),
                    )
                })
            } else {
                None
            }
        };

        if let Some((cmd_path, control_socket_path, running)) = hook_info {
            if running.swap(true, Ordering::AcqRel) {
                debug!(
                    command = %cmd_path,
                    "Displace command already running; skipping duplicate invocation.",
                );
                return;
            }
            if let Err(err) = thread::Builder::new()
                .name("wprsc-displace-hook".to_string())
                .spawn(move || {
                    struct ResetOnDrop(Arc<AtomicBool>);
                    impl Drop for ResetOnDrop {
                        fn drop(&mut self) {
                            self.0.store(false, Ordering::Release);
                        }
                    }
                    let _guard = ResetOnDrop(running);
                    let mut cmd = Command::new(&cmd_path);
                    systemd::scrub_child_command_env(&mut cmd);
                    if let Some(ctrl) = control_socket_path {
                        cmd.env("WPRS_CONTROL_SOCKET", ctrl);
                    }
                    cmd.stdin(Stdio::null());
                    match cmd.status() {
                        Ok(status) if status.success() => {
                            debug!(command = %cmd_path, "Displace command completed cleanly.");
                        },
                        Ok(status) => {
                            warn!(
                                command = %cmd_path,
                                ?status,
                                "Displace command exited with non-zero status.",
                            );
                        },
                        Err(err) => {
                            warn!(
                                command = %cmd_path,
                                %err,
                                "Failed to spawn --on-displace-command.",
                            );
                        },
                    }
                })
            {
                // Spawn failed synchronously before the worker thread could take ownership.
                if let Some(driver) = self.transport_driver.as_ref() {
                    driver.displace_hook_running.store(false, Ordering::Release);
                }
                warn!("Failed to spawn displace-hook worker thread: {err}");
            }
        }
    }

    fn attach_connected_driver_sources(&mut self, now: BootTime, is_reconnect: bool) -> Result<()> {
        let reader = self
            .serializer
            .reader()
            .context(loc!(), "client Serializer missing reader channel")?;
        let (session_id, heartbeat_interval) = {
            let driver = self
                .transport_driver
                .as_mut()
                .context(loc!(), "transport driver not initialized")?;
            let session_id = driver.next_generation();
            (session_id, driver.config.heartbeat_interval)
        };

        let reader_token = self
            .lh
            .insert_source(reader, move |event, _metadata, state: &mut Self| {
                if !state.is_active_transport_session(session_id) {
                    return;
                }
                match event {
                    ChannelEvent::Msg((_, msg)) => state.handle_request(msg),
                    ChannelEvent::Closed => {
                        state.handle_transport_lost(
                            session_id,
                            DisconnectSource::ReaderClosed,
                            DisconnectReason::PeerClosed,
                            BootTime::now(),
                        );
                    },
                }
            })
            .map_err(|err| anyhow!("Failed to register wprsc reader channel: {err}"))
            .location(loc!())?;

        let heartbeat_token = match self.lh.insert_source(
            Timer::from_duration(heartbeat_interval),
            move |_deadline, _metadata, state: &mut Self| {
                state.on_heartbeat_timer_fired(session_id, BootTime::now())
            },
        ) {
            Ok(token) => token,
            Err(err) => {
                self.lh.remove(reader_token);
                return Err(anyhow!("Failed to register wprsc heartbeat timer: {err}"))
                    .location(loc!());
            },
        };

        let driver = self
            .transport_driver
            .as_mut()
            .expect("transport driver initialized above");
        driver.backoff.on_connected(now);
        driver.connected_sessions = driver
            .connected_sessions
            .checked_add(1)
            .expect("connected_sessions counter overflowed u64");
        driver.phase = TransportPhase::Connected {
            session_id,
            reader_token,
            heartbeat_token,
        };
        if is_reconnect {
            info!(
                session = driver.connected_sessions,
                endpoint = %driver.config.endpoint,
                "Reconnected to wprsd.",
            );
        }
        Ok(())
    }

    #[instrument(skip(self, now, reason), level = "debug")]
    fn schedule_reconnect_backoff(&mut self, now: BootTime, reason: &DisconnectReason) {
        let (delay, attempt, backoff_id, endpoint) = {
            let Some(driver) = self.transport_driver.as_mut() else {
                return;
            };
            let delay = driver.backoff.on_disconnect_or_failure(now);
            let attempt = driver.backoff.attempts();
            let backoff_id = driver.next_generation();
            (delay, attempt, backoff_id, driver.config.endpoint.clone())
        };
        if attempt == 1 {
            info!(
                delay = ?delay,
                %endpoint,
                %reason,
                "Connection to wprsd unavailable; scheduling automatic reconnect.",
            );
        } else {
            debug!(
                attempt,
                delay = ?delay,
                %endpoint,
                %reason,
                "Reconnect attempt failed; scheduling retry.",
            );
        }

        match self.lh.insert_source(
            Timer::from_duration(delay),
            move |_deadline, _metadata, state: &mut Self| {
                state.on_backoff_timer_fired(backoff_id);
                TimeoutAction::Drop
            },
        ) {
            Ok(timer_token) => {
                if let Some(driver) = self.transport_driver.as_mut() {
                    driver.phase = TransportPhase::WaitingBackoff {
                        backoff_id,
                        timer_token,
                    };
                }
            },
            Err(err) => {
                error!("Failed to register reconnect backoff timer: {err}");
                self.stop_transport_driver();
            },
        }
    }

    fn spawn_reconnect_dial(
        &mut self,
        attempt_id: u64,
        endpoint: TransportEndpoint,
        fallback_endpoint: Option<TransportEndpoint>,
        transport_options: TransportConnectOptions,
        quic_dialer: Option<Arc<dyn MultiStreamDialer>>,
        mut connect_options: ClientConnectOptions,
    ) {
        let force_used = connect_options.force;
        connect_options.tile_cache_l2 = self.tile_cache_l2.clamped();
        connect_options.cache_resume = self.tile_cache_resume_token();
        let warm_cache_resume = !connect_options.cache_resume.is_none();

        let (result_tx, result_rx) = channel::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_cancelled = cancelled.clone();
        if let Err(err) = thread::Builder::new()
            .name("wprsc-reconnect".to_string())
            .spawn(move || {
                let outcome = connect_client_with_fallback(
                    &endpoint,
                    fallback_endpoint.as_ref(),
                    transport_options,
                    quic_dialer.as_ref(),
                    connect_options,
                );
                if worker_cancelled.load(Ordering::Acquire) {
                    if let Ok((serializer, _)) = outcome {
                        serializer.disconnect_active_connection();
                    }
                    return;
                }
                if let Err(send_err) = result_tx.send(outcome)
                    && let Ok((serializer, _)) = send_err.0
                {
                    serializer.disconnect_active_connection();
                }
            })
        {
            warn!("Failed to spawn wprsc reconnect worker thread: {err}");
            let reason = DisconnectReason::TransportError(format!(
                "Failed to spawn wprsc reconnect worker thread: {err}"
            ));
            self.last_disconnect_reason = Some(reason.clone());
            self.schedule_reconnect_backoff(BootTime::now(), &reason);
            return;
        }

        match self.lh.insert_source(
            result_rx,
            move |event, _metadata, state: &mut Self| match event {
                ChannelEvent::Msg(outcome) => {
                    state.on_connect_outcome(attempt_id, outcome, BootTime::now());
                },
                ChannelEvent::Closed => {
                    state.on_connect_channel_closed(attempt_id, BootTime::now());
                },
            },
        ) {
            Ok(result_token) => {
                if let Some(driver) = self.transport_driver.as_mut() {
                    driver.phase = TransportPhase::Connecting {
                        attempt_id,
                        result_token,
                        cancelled,
                        warm_cache_resume,
                        force_used,
                    };
                }
            },
            Err(err) => {
                cancelled.store(true, Ordering::Release);
                error!("Failed to register wprsc reconnect result channel: {err}");
                self.stop_transport_driver();
            },
        }
    }

    fn begin_connect_attempt(&mut self, force_override: Option<bool>) {
        let Some((
            attempt_id,
            endpoint,
            fallback_endpoint,
            transport_options,
            quic_dialer,
            connect_options,
        )) = self.transport_driver.as_mut().map(|driver| {
            driver.reconnect_attempts = driver
                .reconnect_attempts
                .checked_add(1)
                .expect("reconnect_attempts counter overflowed u64");
            let attempt_id = driver.next_generation();
            let fallback_endpoint = if driver.connected_sessions == 0 {
                driver.config.fallback_endpoint.clone()
            } else {
                None
            };
            let mut options = driver.config.connect_options.clone();
            if let Some(force) = force_override {
                options.force = force;
            }
            (
                attempt_id,
                driver.config.endpoint.clone(),
                fallback_endpoint,
                TransportConnectOptions {
                    allow_insecure_tcp: driver.config.allow_insecure_tcp,
                    tcp_bbr: driver.config.tcp_bbr,
                },
                driver.config.quic_dialer.clone(),
                options,
            )
        })
        else {
            return;
        };
        self.spawn_reconnect_dial(
            attempt_id,
            endpoint,
            fallback_endpoint,
            transport_options,
            quic_dialer,
            connect_options,
        );
    }

    #[instrument(skip(self), level = "debug")]
    fn on_backoff_timer_fired(&mut self, expected_backoff_id: u64) {
        let should_begin = self.transport_driver.as_mut().is_some_and(|driver| {
            if !matches!(
                driver.phase,
                TransportPhase::WaitingBackoff { backoff_id, .. }
                    if backoff_id == expected_backoff_id
            ) {
                return false;
            }
            // Timer callback returns `TimeoutAction::Drop`, so calloop
            // removes `timer_token` itself.
            driver.phase = TransportPhase::Stopped;
            true
        });
        if should_begin {
            self.begin_connect_attempt(None);
        }
    }

    /// Cancels and restarts any in-flight reconnect dial whose connect options
    /// carried a warm `cache_resume` token so the new session opens with a
    /// clean in-band `reset_tile_cache` instead of resuming a pre-recording
    /// tile cache.
    pub(crate) fn restart_in_flight_warm_dial(&mut self) -> bool {
        let Some((
            result_token,
            cancelled,
            attempt_id,
            endpoint,
            fallback_endpoint,
            transport_options,
            quic_dialer,
            connect_options,
        )) = self.transport_driver.as_mut().and_then(|driver| {
            if !matches!(
                driver.phase,
                TransportPhase::Connecting {
                    warm_cache_resume: true,
                    ..
                }
            ) {
                return None;
            }
            let TransportPhase::Connecting {
                result_token,
                cancelled,
                force_used,
                ..
            } = std::mem::replace(&mut driver.phase, TransportPhase::Stopped)
            else {
                unreachable!("phase matched TransportPhase::Connecting");
            };
            driver.reconnect_attempts = driver
                .reconnect_attempts
                .checked_add(1)
                .expect("reconnect_attempts counter overflowed u64");
            let attempt_id = driver.next_generation();
            let fallback_endpoint = if driver.connected_sessions == 0 {
                driver.config.fallback_endpoint.clone()
            } else {
                None
            };
            let mut connect_options = driver.config.connect_options.clone();
            connect_options.force = force_used;
            Some((
                result_token,
                cancelled,
                attempt_id,
                driver.config.endpoint.clone(),
                fallback_endpoint,
                TransportConnectOptions {
                    allow_insecure_tcp: driver.config.allow_insecure_tcp,
                    tcp_bbr: driver.config.tcp_bbr,
                },
                driver.config.quic_dialer.clone(),
                connect_options,
            ))
        })
        else {
            return false;
        };
        cancelled.store(true, Ordering::Release);
        self.lh.remove(result_token);
        info!("Canceling in-flight warm tile-cache reconnect dial and retrying cold.");
        self.spawn_reconnect_dial(
            attempt_id,
            endpoint,
            fallback_endpoint,
            transport_options,
            quic_dialer,
            connect_options,
        );
        true
    }

    #[instrument(skip(self, outcome, now), level = "debug")]
    fn on_connect_outcome(
        &mut self,
        expected_attempt_id: u64,
        outcome: std::result::Result<
            (Serializer<Event, Request>, TransportEndpoint),
            DisconnectReason,
        >,
        now: BootTime,
    ) {
        let Some((result_token, auto_reconnect, standby_on_displace, force_used)) =
            self.transport_driver.as_mut().and_then(|driver| {
                if !matches!(
                    driver.phase,
                    TransportPhase::Connecting { attempt_id, .. }
                        if attempt_id == expected_attempt_id
                ) {
                    return None;
                }
                let TransportPhase::Connecting {
                    result_token,
                    force_used,
                    ..
                } = std::mem::replace(&mut driver.phase, TransportPhase::Stopped)
                else {
                    unreachable!("phase matched TransportPhase::Connecting");
                };
                Some((
                    result_token,
                    driver.config.auto_reconnect,
                    driver.config.standby_on_displace,
                    force_used,
                ))
            })
        else {
            if let Ok((serializer, _)) = outcome {
                serializer.disconnect_active_connection();
            }
            return;
        };
        self.lh.remove(result_token);

        match outcome {
            Ok((serializer, active_endpoint)) => {
                if let Some(driver) = self.transport_driver.as_mut() {
                    driver.config.endpoint = active_endpoint;
                }
                self.on_transport_reconnected(serializer);
                if let Err(err) = self.attach_connected_driver_sources(now, true) {
                    error!("Failed to register reconnected transport sources: {err:#}");
                    self.stop_transport_driver();
                }
            },
            Err(reason) => {
                self.last_disconnect_reason = Some(reason.clone());
                if should_retry_disconnect(auto_reconnect, &reason) {
                    self.schedule_reconnect_backoff(now, &reason);
                } else if should_enter_standby(standby_on_displace, force_used, &reason) {
                    self.enter_standby(&reason, matches!(reason, DisconnectReason::Displaced));
                } else {
                    warn!(
                        %reason,
                        "Stopping automatic reconnect due to terminal handshake rejection.",
                    );
                    self.stop_transport_driver();
                }
            },
        }
    }

    fn on_connect_channel_closed(&mut self, expected_attempt_id: u64, now: BootTime) {
        let Some(auto_reconnect) = self.transport_driver.as_mut().and_then(|driver| {
            if !matches!(
                driver.phase,
                TransportPhase::Connecting { attempt_id, .. }
                    if attempt_id == expected_attempt_id
            ) {
                return None;
            }
            // Channel source removes itself on `ChannelEvent::Closed`.
            driver.phase = TransportPhase::Stopped;
            Some(driver.config.auto_reconnect)
        }) else {
            return;
        };
        let reason = DisconnectReason::TransportError(
            "Reconnect worker exited without reporting an outcome.".to_string(),
        );
        self.last_disconnect_reason = Some(reason.clone());
        if should_retry_disconnect(auto_reconnect, &reason) {
            self.schedule_reconnect_backoff(now, &reason);
        } else {
            self.stop_transport_driver();
        }
    }

    #[instrument(skip(self, now), level = "debug")]
    fn handle_transport_lost(
        &mut self,
        expected_session_id: u64,
        source: DisconnectSource,
        fallback_reason: DisconnectReason,
        now: BootTime,
    ) {
        let Some((reader_token, heartbeat_token, auto_reconnect, standby_on_displace, force)) =
            self.transport_driver.as_mut().and_then(|driver| {
                if !matches!(
                    driver.phase,
                    TransportPhase::Connected { session_id, .. }
                        if session_id == expected_session_id
                ) {
                    return None;
                }
                let TransportPhase::Connected {
                    reader_token,
                    heartbeat_token,
                    ..
                } = std::mem::replace(&mut driver.phase, TransportPhase::Stopped)
                else {
                    unreachable!("phase matched TransportPhase::Connected");
                };
                Some((
                    reader_token,
                    heartbeat_token,
                    driver.config.auto_reconnect,
                    driver.config.standby_on_displace,
                    driver.config.connect_options.force,
                ))
            })
        else {
            return;
        };

        if source != DisconnectSource::ReaderClosed {
            self.lh.remove(reader_token);
        }
        if source != DisconnectSource::HeartbeatTimer {
            self.lh.remove(heartbeat_token);
        }

        let reason = self.reset_for_disconnect(fallback_reason);
        if should_retry_disconnect(auto_reconnect, &reason) {
            self.schedule_reconnect_backoff(now, &reason);
        } else if should_enter_standby(standby_on_displace, force, &reason) {
            self.enter_standby(&reason, matches!(reason, DisconnectReason::Displaced));
        } else {
            info!(
                %reason,
                auto_reconnect,
                "Stopping wprsc transport after disconnect.",
            );
            self.stop_transport_driver();
        }
    }

    fn on_heartbeat_timer_fired(
        &mut self,
        expected_session_id: u64,
        now: BootTime,
    ) -> TimeoutAction {
        let Some(interval) = self
            .transport_driver
            .as_ref()
            .and_then(|driver| match driver.phase {
                TransportPhase::Connected { session_id, .. }
                    if session_id == expected_session_id =>
                {
                    Some(driver.config.heartbeat_interval)
                },
                _ => None,
            })
        else {
            return TimeoutAction::Drop;
        };

        match self.handle_heartbeat_tick(now) {
            HeartbeatTickAction::Continue => TimeoutAction::ToDuration(interval),
            HeartbeatTickAction::TimedOut => {
                self.handle_transport_lost(
                    expected_session_id,
                    DisconnectSource::HeartbeatTimer,
                    DisconnectReason::StallTimeout,
                    now,
                );
                TimeoutAction::Drop
            },
        }
    }

    /// Registers an already-connected `Serializer` and heartbeat timer with the
    /// shared `calloop` transport/reconnect driver.
    pub fn start_connected_transport(
        &mut self,
        config: ReconnectConfig,
        stop_loop_signal: Option<LoopSignal>,
        now: BootTime,
    ) -> Result<()> {
        assert!(
            self.transport_driver.is_none(),
            "Client transport driver was already started.",
        );
        assert!(
            self.serializer.other_end_connected(),
            "start_connected_transport requires a connected Serializer.",
        );
        self.transport_driver = Some(ClientTransportDriver::new(config, stop_loop_signal));
        self.attach_connected_driver_sources(now, false)
    }

    /// Starts the `calloop` transport driver in backoff mode after a retryable
    /// initial connect error (for example, `wprsc` started before `wprsd`
    /// created its socket).
    pub fn start_reconnecting_transport(
        &mut self,
        config: ReconnectConfig,
        stop_loop_signal: Option<LoopSignal>,
        initial_reason: DisconnectReason,
        now: BootTime,
    ) {
        assert!(
            self.transport_driver.is_none(),
            "Client transport driver was already started.",
        );
        assert!(
            !self.serializer.other_end_connected(),
            "start_reconnecting_transport requires a disconnected Serializer.",
        );
        assert!(
            should_retry_disconnect(config.auto_reconnect, &initial_reason),
            "start_reconnecting_transport called with non-retryable disconnect reason: {initial_reason}",
        );
        self.last_disconnect_reason = Some(initial_reason.clone());
        self.transport_closed = true;
        self.av_sync.reset();
        self.transport_driver = Some(ClientTransportDriver::new(config, stop_loop_signal));
        self.schedule_reconnect_backoff(now, &initial_reason);
    }

    /// Starts the `calloop` transport driver directly in idle standby (for
    /// example, `--standby-on-displace --no-force` when another client already
    /// holds `wprsd`).
    pub fn start_standby_transport(
        &mut self,
        config: ReconnectConfig,
        stop_loop_signal: Option<LoopSignal>,
        initial_reason: DisconnectReason,
    ) {
        assert!(
            self.transport_driver.is_none(),
            "Client transport driver was already started.",
        );
        assert!(
            !self.serializer.other_end_connected(),
            "start_standby_transport requires a disconnected Serializer.",
        );
        assert!(
            should_enter_standby(
                config.standby_on_displace,
                config.connect_options.force,
                &initial_reason,
            ),
            "start_standby_transport called with non-standby reason: {initial_reason}",
        );
        self.last_disconnect_reason = Some(initial_reason.clone());
        self.transport_closed = true;
        self.transport_driver = Some(ClientTransportDriver::new(config, stop_loop_signal));
        self.enter_standby(&initial_reason, false);
    }

    /// Initiates an immediate reconnect attempt from displaced standby or
    /// reconnect backoff, resetting backoff delay.
    ///
    /// Returns [`ReattachState::AlreadyConnected`] or
    /// [`ReattachState::AlreadyConnecting`] without disturbing an active or
    /// in-flight connection.
    pub fn reattach_transport(&mut self, force_override: Option<bool>) -> Result<ReattachState> {
        let timer_to_remove = {
            let Some(driver) = self.transport_driver.as_mut() else {
                bail!("wprsc transport driver is not initialized.");
            };
            match &driver.phase {
                TransportPhase::Connected { .. } => return Ok(ReattachState::AlreadyConnected),
                TransportPhase::Connecting { .. } => return Ok(ReattachState::AlreadyConnecting),
                TransportPhase::Stopped => bail!("wprsc transport driver is stopped."),
                TransportPhase::Standby => {
                    driver.phase = TransportPhase::Stopped;
                    driver.backoff = ReconnectBackoff::new(
                        driver.config.initial_backoff,
                        driver.config.max_backoff,
                        driver.config.stability_window,
                    );
                    None
                },
                TransportPhase::WaitingBackoff { timer_token, .. } => {
                    let token = *timer_token;
                    driver.phase = TransportPhase::Stopped;
                    driver.backoff = ReconnectBackoff::new(
                        driver.config.initial_backoff,
                        driver.config.max_backoff,
                        driver.config.stability_window,
                    );
                    Some(token)
                },
            }
        };
        if let Some(token) = timer_to_remove {
            self.lh.remove(token);
        }
        info!(
            force_override = ?force_override,
            "Initiating immediate transport reattach to wprsd.",
        );
        self.begin_connect_attempt(force_override);
        Ok(ReattachState::Reattaching)
    }

    /// Returns `true` when `wprsc` is parked in displaced standby waiting for
    /// host unlock or `wprs ctl reattach`.
    pub fn is_in_standby(&self) -> bool {
        self.transport_driver
            .as_ref()
            .is_some_and(ClientTransportDriver::is_standby)
    }

    /// Drives a heartbeat tick at `now`, triggering the transport driver's
    /// disconnect and reconnect/stop transition immediately on stall timeout.
    pub fn drive_heartbeat_tick(&mut self, now: BootTime) -> HeartbeatTickAction {
        let action = self.handle_heartbeat_tick(now);
        if action == HeartbeatTickAction::TimedOut
            && let Some(session_id) = self
                .transport_driver
                .as_ref()
                .and_then(|driver| match driver.phase {
                    TransportPhase::Connected { session_id, .. } => Some(session_id),
                    _ => None,
                })
        {
            self.handle_transport_lost(
                session_id,
                DisconnectSource::External,
                DisconnectReason::StallTimeout,
                now,
            );
        }
        action
    }

    /// Disconnects the active transport after a local protocol/backpressure
    /// violation (such as `DecodePipeline` ordered queue overflow), resetting
    /// client state and scheduling reconnect if enabled.
    pub(crate) fn disconnect_transport_with_error(&mut self, msg: String) {
        let reason = DisconnectReason::TransportError(msg);
        if let Some(session_id) =
            self.transport_driver
                .as_ref()
                .and_then(|driver| match driver.phase {
                    TransportPhase::Connected { session_id, .. } => Some(session_id),
                    _ => None,
                })
        {
            self.serializer.disconnect_with_reason(reason.clone());
            self.handle_transport_lost(
                session_id,
                DisconnectSource::External,
                reason,
                BootTime::now(),
            );
        } else {
            self.serializer.disconnect_with_reason(reason.clone());
            _ = self.reset_for_disconnect(reason);
        }
    }

    /// Handles host resume from suspend/hibernation (`PrepareForSleep(false)`).
    ///
    /// When connected, immediately drives a `BootTime` heartbeat/liveness probe
    /// (disconnecting immediately if sleep exceeded `STALL_TIMEOUT`, or sending
    /// a fresh heartbeat probe right away for short sleeps). When waiting in
    /// reconnect backoff, cancels the pending timer and dials immediately.
    pub fn on_system_resumed(&mut self, now: BootTime) {
        enum ResumeAction {
            ProbeConnected,
            DialNow {
                backoff_id: u64,
                timer_token: RegistrationToken,
            },
            Noop,
        }

        let (action, quic_dialer) = match self.transport_driver.as_mut() {
            Some(driver) => {
                let dialer = driver
                    .config
                    .endpoint
                    .is_quic()
                    .then(|| driver.config.quic_dialer.clone())
                    .flatten();
                let action = match driver.phase {
                    TransportPhase::Connected { .. } => ResumeAction::ProbeConnected,
                    TransportPhase::WaitingBackoff {
                        backoff_id,
                        timer_token,
                    } => {
                        driver.backoff.reset();
                        ResumeAction::DialNow {
                            backoff_id,
                            timer_token,
                        }
                    },
                    TransportPhase::Connecting { .. }
                    | TransportPhase::Standby
                    | TransportPhase::Stopped => ResumeAction::Noop,
                };
                (action, dialer)
            },
            None => (ResumeAction::Noop, None),
        };

        match action {
            ResumeAction::ProbeConnected => {
                info!("Host resumed from suspend; probing active transport liveness.");
                if let Some(dialer) = quic_dialer {
                    dialer.network_change();
                }
                _ = self.drive_heartbeat_tick(now);
            },
            ResumeAction::DialNow {
                backoff_id,
                timer_token,
            } => {
                info!("Host resumed from suspend; cancelling reconnect backoff to dial now.");
                if let Some(dialer) = quic_dialer {
                    dialer.network_change();
                }
                self.lh.remove(timer_token);
                self.on_backoff_timer_fired(backoff_id);
            },
            ResumeAction::Noop => {},
        }
    }

    /// Stops the transport driver cleanly for local shutdown (`SIGINT`/`SIGTERM`),
    /// cancelling any active backoff timer or in-flight connect attempt and
    /// closing the active socket with [`DisconnectReason::LocalClose`].
    pub fn stop_for_shutdown(&mut self) {
        self.serializer
            .disconnect_with_reason(DisconnectReason::LocalClose);
        self.loopback_forwarder.clear_all();
        self.av_sync.reset();
        self.last_disconnect_reason = Some(DisconnectReason::LocalClose);
        self.transport_closed = true;
        self.stop_transport_driver();
    }

    /// Returns `true` when the transport driver has permanently stopped (either
    /// due to a terminal disconnect reason, `--no-auto-reconnect`, or shutdown).
    pub fn is_transport_stopped(&self) -> bool {
        self.transport_driver
            .as_ref()
            .is_some_and(ClientTransportDriver::is_stopped)
    }

    /// Returns the total number of transport sessions established on this
    /// `WprsClientState` (`1` after initial connect, `2` after the first
    /// reconnect, etc.).
    pub fn connected_sessions(&self) -> u64 {
        self.transport_driver
            .as_ref()
            .map_or(0, ClientTransportDriver::connected_sessions)
    }

    /// Returns the number of background reconnect attempts initiated by the
    /// transport driver.
    pub fn reconnect_attempts(&self) -> u64 {
        self.transport_driver
            .as_ref()
            .map_or(0, ClientTransportDriver::reconnect_attempts)
    }
}

#[cfg(kani)]
#[path = "reconnect_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "reconnect_tests.rs"]
mod tests;
