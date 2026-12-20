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

//! End-to-end test harness wiring `RemoteApp <-> wprsd <-> Unix socket <-> wprsc <-> MockHost`
//! in a single process with deterministic `pump_once` / `pump_until` stepping.

use std::env;
use std::fs;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
use std::net::Shutdown;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::Instant;

use smithay::reexports::calloop::EventLoop;
use smithay::reexports::calloop::channel as calloop_channel;
use smithay::reexports::calloop::channel::Event as ChannelEvent;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Display;
use smithay_client_toolkit::reexports::calloop_wayland_source::WaylandSource;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use wprs_protocol::args::DmabufConfig;
use wprs_protocol::control_server;
#[cfg(feature = "quic")]
use wprs_protocol::quic::AuthorizedClients;
#[cfg(feature = "quic")]
use wprs_protocol::quic::QuicBootstrapHandle;
#[cfg(feature = "quic")]
use wprs_protocol::quic::QuicClientEndpoint;
#[cfg(feature = "quic")]
use wprs_protocol::quic::QuicListener;
#[cfg(feature = "quic")]
use wprs_protocol::quic::QuicServerConfig;
#[cfg(feature = "quic")]
use wprs_protocol::quic::SecretKey;
#[cfg(feature = "quic")]
use wprs_protocol::quic::format_endpoint_id;
use wprs_protocol::serialization::ClientConnectOptions;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::DisconnectReason;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::ServerOptions;
use wprs_protocol::serialization::TileCacheConfig;
use wprs_protocol::serialization::TileCacheResumeToken;
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::time::BootTime;
#[cfg(feature = "quic")]
use wprs_protocol::transport::MultiStreamDialer;
#[cfg(feature = "quic")]
use wprs_protocol::transport::QuicEndpoint;
#[cfg(feature = "quic")]
use wprs_protocol::transport::QuicHostPort;
#[cfg(feature = "quic")]
use wprs_protocol::transport::QuicRelaySetting;
#[cfg(feature = "quic")]
use wprs_protocol::transport::ServerTransportListener;
use wprs_protocol::transport::TransportBindOptions;
use wprs_protocol::transport::TransportConnectOptions;
use wprs_protocol::transport::TransportEndpoint;
use wprs_protocol::utils::OwnedSocketPath;
use wprsc::client;
use wprsc::client::ClientControlCommand;
use wprsc::client::ClientOptions;
use wprsc::client::ReconnectConfig;
use wprsc::client::WprsClientState;
use wprsc::client::connect_client_with_fallback;
use wprsc::client::should_retry_disconnect;
use wprsd::server;
use wprsd::server::ServerControlCommand;
use wprsd::server::WprsServerState;
use wprsd::server::smithay_handlers::ClientState;
use wprsd::video;

use crate::mock_host::MockHost;
use crate::pipe_io::AsyncPipeReader;
use crate::remote_app::RemoteApp;

/// Resolves the Cargo profile directory (`<target>[/<triple>]/<profile>`) for a
/// test executable across both classic (`<profile>/deps/<test>`) and nightly
/// build-dir (`<profile>/build/<pkg>/<hash>/out/<test>`) layouts.
fn resolve_profile_dir(exe: &Path) -> Option<&Path> {
    let dir = exe.parent()?;
    if dir.file_name().is_some_and(|n| n == "deps") {
        return dir.parent();
    }
    if dir.file_name().is_some_and(|n| n == "out")
        && let Some(build_dir) = dir.parent().and_then(Path::parent).and_then(Path::parent)
        && build_dir.file_name().is_some_and(|n| n == "build")
    {
        return build_dir.parent();
    }
    Some(dir)
}

/// Resolves a sibling workspace binary (e.g. `wprsd`, `wprsc`, `wprs-open`)
/// from `CARGO_BIN_EXE_<name>` or the current test executable's profile
/// directory (`<target>/<profile>/<name>`).
pub(crate) fn workspace_bin(name: &str) -> PathBuf {
    let env_key = format!("CARGO_BIN_EXE_{name}");
    if let Some(path) = env::var_os(&env_key) {
        let path = PathBuf::from(path);
        if path.is_file() {
            return path;
        }
    }
    let current = env::current_exe().expect("failed to resolve current test executable path");
    let profile_dir =
        resolve_profile_dir(&current).expect("unexpected test executable directory layout");
    let candidate = profile_dir.join(format!("{name}{}", env::consts::EXE_SUFFIX));
    assert!(
        candidate.is_file(),
        "Workspace binary `{name}` not found at {}; build workspace binaries first (e.g. `cargo build --workspace --bins`).",
        candidate.display()
    );
    candidate
}

/// Generous ceiling for deterministic `pump_until` predicates so tests never
/// flake under CPU contention while exiting immediately on predicate match.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);

struct TempSocketDir {
    path: PathBuf,
}

impl TempSocketDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);

        let base = env::temp_dir();
        let pid = process::id();
        loop {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("wprs-e2e-{pid}-{id}-{tag}"));
            match fs::create_dir(&path) {
                Ok(()) => return Self { path },
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("Failed to create temp E2E dir {}: {err}", path.display()),
            }
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempSocketDir {
    fn drop(&mut self) {
        // Best-effort cleanup of temp socket dir on teardown.
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Real `wprsd` instance running in-process over a real transport listener.
pub struct WprsdNode {
    event_loop: Option<EventLoop<'static, WprsServerState>>,
    display: Option<Display<WprsServerState>>,
    state: Option<WprsServerState>,
    socket_guard: Option<OwnedSocketPath>,
    control_tx: calloop_channel::Sender<ServerControlCommand>,
}

impl WprsdNode {
    pub fn new_with_options(socket_path: &Path, server_options: ServerOptions) -> Self {
        Self::new_with_options_and_state_dir(socket_path, server_options, None)
    }

    pub fn new_with_options_and_state_dir(
        socket_path: &Path,
        server_options: ServerOptions,
        state_dir: Option<PathBuf>,
    ) -> Self {
        Self::new_with_options_state_dir_and_dmabuf(
            socket_path,
            server_options,
            state_dir,
            DmabufConfig::off(),
        )
    }

    pub fn new_with_options_state_dir_and_dmabuf(
        socket_path: &Path,
        server_options: ServerOptions,
        state_dir: Option<PathBuf>,
        dmabuf_config: DmabufConfig,
    ) -> Self {
        let endpoint = TransportEndpoint::Unix(socket_path.to_path_buf());
        Self::new_at_endpoint_with_options_state_dir_and_dmabuf(
            &endpoint,
            false,
            server_options,
            state_dir,
            dmabuf_config,
        )
    }

    pub fn new_at_endpoint_with_options_and_state_dir(
        endpoint: &TransportEndpoint,
        allow_insecure_tcp: bool,
        server_options: ServerOptions,
        state_dir: Option<PathBuf>,
    ) -> Self {
        Self::new_at_endpoint_with_options_state_dir_and_dmabuf(
            endpoint,
            allow_insecure_tcp,
            server_options,
            state_dir,
            DmabufConfig::off(),
        )
    }

    pub fn new_at_endpoint_with_options_state_dir_and_dmabuf(
        endpoint: &TransportEndpoint,
        allow_insecure_tcp: bool,
        server_options: ServerOptions,
        state_dir: Option<PathBuf>,
        dmabuf_config: DmabufConfig,
    ) -> Self {
        let bind_options = TransportBindOptions {
            allow_insecure_tcp,
            ..TransportBindOptions::default()
        };
        let (mut serializer, socket_guard): (Serializer<Request, Event>, Option<OwnedSocketPath>) =
            Serializer::new_server_at_endpoint(endpoint, &bind_options, server_options)
                .expect("Failed to start wprsd Serializer.");
        let reader = serializer
            .reader()
            .expect("wprsd Serializer missing reader channel.");

        let event_loop: EventLoop<WprsServerState> =
            EventLoop::try_new().expect("Failed to create wprsd EventLoop.");
        let display: Display<WprsServerState> =
            Display::new().expect("Failed to create wprsd Wayland Display.");

        let state = WprsServerState::new_with_dmabuf(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            state_dir,
            dmabuf_config,
        )
        .expect("Failed to create WprsServerState.");

        event_loop
            .handle()
            .insert_source(reader, |event, _metadata, state| match event {
                ChannelEvent::Msg((conn_id, msg)) => state.handle_event(conn_id, msg),
                ChannelEvent::Closed => {
                    unreachable!("wprsd serializer reader channel closed unexpectedly.");
                },
            })
            .expect("Failed to register wprsd serializer reader on EventLoop.");

        let (control_tx, control_rx) = calloop_channel::channel::<ServerControlCommand>();
        event_loop
            .handle()
            .insert_source(control_rx, |event, _metadata, state| {
                if let ChannelEvent::Msg(cmd) = event {
                    state.handle_control_command(cmd);
                }
            })
            .expect("Failed to register wprsd control channel on EventLoop.");

        Self {
            event_loop: Some(event_loop),
            display: Some(display),
            state: Some(state),
            socket_guard,
            control_tx,
        }
    }

    #[cfg(feature = "quic")]
    pub fn new_quic(
        quic_endpoint: &QuicEndpoint,
        quic_config: QuicServerConfig,
        server_options: ServerOptions,
    ) -> (Self, QuicBootstrapHandle) {
        let listener =
            QuicListener::bind(quic_endpoint, quic_config).expect("Failed to bind QuicListener.");
        let bootstrap = listener.bootstrap_handle();
        let mut serializer: Serializer<Request, Event> =
            Serializer::new_server_from_server_listeners(
                ServerTransportListener::MultiStream(Box::new(listener)),
                Vec::new(),
                server_options,
            )
            .expect("Failed to start QUIC wprsd Serializer.");
        let reader = serializer
            .reader()
            .expect("QUIC wprsd Serializer missing reader channel.");

        let event_loop: EventLoop<WprsServerState> =
            EventLoop::try_new().expect("Failed to create wprsd EventLoop.");
        let display: Display<WprsServerState> =
            Display::new().expect("Failed to create wprsd Wayland Display.");

        let mut state = WprsServerState::new_with_dmabuf(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
            DmabufConfig::off(),
        )
        .expect("Failed to create WprsServerState.");
        state.set_quic_bootstrap(bootstrap.clone());

        event_loop
            .handle()
            .insert_source(reader, |event, _metadata, state| match event {
                ChannelEvent::Msg((conn_id, msg)) => state.handle_event(conn_id, msg),
                ChannelEvent::Closed => {
                    unreachable!("wprsd serializer reader channel closed unexpectedly.");
                },
            })
            .expect("Failed to register wprsd serializer reader on EventLoop.");

        let (control_tx, control_rx) = calloop_channel::channel::<ServerControlCommand>();
        event_loop
            .handle()
            .insert_source(control_rx, |event, _metadata, state| {
                if let ChannelEvent::Msg(cmd) = event {
                    state.handle_control_command(cmd);
                }
            })
            .expect("Failed to register wprsd control channel on EventLoop.");

        (
            Self {
                event_loop: Some(event_loop),
                display: Some(display),
                state: Some(state),
                socket_guard: None,
                control_tx,
            },
            bootstrap,
        )
    }

    pub fn local_endpoint(&self) -> TransportEndpoint {
        self.state()
            .serializer
            .local_endpoint()
            .cloned()
            .expect("WprsdNode serializer missing bound local_endpoint.")
    }

    /// Starts `wprsd`'s control socket listener wired to this node's
    /// `calloop` event loop, returning its inode-safe socket guard.
    pub fn start_control_socket(&self, sock_path: &Path) -> OwnedSocketPath {
        let control_tx = self.control_tx.clone();
        control_server::start(sock_path, move |input| {
            server::handle_wprsd_control_line(input, &control_tx, server::OPEN_URL_REQUEST_TIMEOUT)
        })
        .expect("Failed to start wprsd control socket.")
    }

    pub fn state(&self) -> &WprsServerState {
        self.state
            .as_ref()
            .expect("WprsdNode state already dropped.")
    }

    pub fn state_mut(&mut self) -> &mut WprsServerState {
        self.state
            .as_mut()
            .expect("WprsdNode state already dropped.")
    }

    pub fn insert_app_client(&self, stream: UnixStream) {
        let writer = self.state().serializer.writer();
        self.display
            .as_ref()
            .expect("WprsdNode display already dropped.")
            .handle()
            .insert_client(stream, Arc::new(ClientState::new(writer)))
            .expect("Failed to insert remote app client into wprsd Display.");
    }

    pub fn is_running(&self) -> bool {
        self.state.is_some()
    }

    pub fn stop(&mut self) {
        self.event_loop.take();
        self.state.take();
        self.display.take();
        self.socket_guard.take();
    }

    pub fn pump(&mut self) {
        let Some(display) = self.display.as_mut() else {
            return;
        };
        let event_loop = self
            .event_loop
            .as_mut()
            .expect("WprsdNode event_loop dropped.");
        let state = self.state.as_mut().expect("WprsdNode state dropped.");

        display
            .dispatch_clients(state)
            .expect("wprsd dispatch_clients failed.");
        state.reconcile_destroyed_subsurfaces();
        event_loop
            .dispatch(Some(Duration::ZERO), state)
            .expect("wprsd event_loop dispatch failed.");
        display
            .flush_clients()
            .expect("wprsd flush_clients failed.");
    }
}

impl Drop for WprsdNode {
    fn drop(&mut self) {
        // Drop the calloop `EventLoop` (which owns `reader_rx`) before
        // dropping `state` (whose `Serializer` wakes and joins the server
        // accept and coordinator threads cleanly).
        self.event_loop.take();
        self.state.take();
        self.display.take();
        self.socket_guard.take();
    }
}

/// Real `wprsc` instance connected to `wprsd` over a Unix domain socket and to
/// `MockHost` over a `UnixStream::pair`.
pub struct WprscNode {
    // Declared FIRST so `WprsClientState::drop` runs `disconnect_active_connection()`
    // before `event_loop` or `conn` drops.
    pub state: WprsClientState,
    event_loop: EventLoop<'static, WprsClientState>,
    conn: Connection,
    control_tx: calloop_channel::Sender<ClientControlCommand>,
}

impl WprscNode {
    pub fn try_connect(
        socket_path: &Path,
        host: &mut MockHost,
        options: ClientOptions,
        connect_options: ClientConnectOptions,
    ) -> std::result::Result<(Self, Client), DisconnectReason> {
        let endpoint = TransportEndpoint::Unix(socket_path.to_path_buf());
        Self::try_connect_endpoint(&endpoint, host, options, connect_options)
    }

    pub fn try_connect_endpoint(
        endpoint: &TransportEndpoint,
        host: &mut MockHost,
        options: ClientOptions,
        connect_options: ClientConnectOptions,
    ) -> std::result::Result<(Self, Client), DisconnectReason> {
        Self::try_connect_endpoint_with_tcp_policy(endpoint, false, host, options, connect_options)
    }

    pub fn try_connect_endpoint_with_tcp_policy(
        endpoint: &TransportEndpoint,
        allow_insecure_tcp: bool,
        host: &mut MockHost,
        options: ClientOptions,
        connect_options: ClientConnectOptions,
    ) -> std::result::Result<(Self, Client), DisconnectReason> {
        let mut serializer: Serializer<Event, Request> = Serializer::new_client_at_endpoint(
            endpoint,
            TransportConnectOptions {
                allow_insecure_tcp,
                tcp_bbr: false,
            },
            connect_options,
        )?;
        let reader = serializer
            .reader()
            .expect("wprsc Serializer missing reader channel.");

        let (host_sock, client_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair for wprsc <-> host.");
        let host_client = host.insert_client(host_sock);
        let conn = Connection::from_socket(client_sock)
            .expect("Failed to wrap client UnixStream in Connection.");

        // `registry_queue_init` performs a synchronous Wayland roundtrip, so
        // pump `MockHost` on this thread while the helper thread completes it.
        let (globals, event_queue) = thread::scope(|scope| {
            let init_conn = conn.clone();
            let handle = scope.spawn(move || {
                registry_queue_init::<WprsClientState>(&init_conn)
                    .expect("wprsc registry_queue_init against MockHost failed.")
            });
            while !handle.is_finished() {
                host.dispatch();
                thread::sleep(Duration::from_millis(1));
            }
            handle
                .join()
                .expect("registry_queue_init helper thread panicked.")
        });

        let event_loop: EventLoop<WprsClientState> =
            EventLoop::try_new().expect("Failed to create wprsc EventLoop.");

        let qh = event_queue.handle();
        let mut state = WprsClientState::new(
            qh,
            globals,
            conn.clone(),
            serializer,
            event_loop.handle(),
            options,
        )
        .expect("WprsClientState::new failed.");
        let decode_results = state
            .take_decode_result_channel()
            .expect("WprsClientState missing decode result channel.");
        event_loop
            .handle()
            .insert_source(
                reader,
                |event, _metadata, state: &mut WprsClientState| match event {
                    ChannelEvent::Msg((_, msg)) => state.handle_request(msg),
                    ChannelEvent::Closed => state.on_transport_closed(),
                },
            )
            .expect("Failed to register wprsc reader on EventLoop.");
        event_loop
            .handle()
            .insert_source(decode_results, |event, _metadata, state| match event {
                ChannelEvent::Msg(result) => state.handle_decode_result(result),
                ChannelEvent::Closed => {
                    unreachable!("wprsc decode result channel closed unexpectedly.");
                },
            })
            .expect("Failed to register wprsc decode_results on EventLoop.");

        WaylandSource::new(conn.clone(), event_queue)
            .insert(event_loop.handle())
            .expect("Failed to insert wprsc WaylandSource into EventLoop.");

        let (control_tx, control_rx) = calloop_channel::channel::<ClientControlCommand>();
        event_loop
            .handle()
            .insert_source(
                control_rx,
                |event, _metadata, state: &mut WprsClientState| {
                    if let ChannelEvent::Msg(cmd) = event {
                        state.handle_control_command(cmd);
                    }
                },
            )
            .expect("Failed to register wprsc control channel on EventLoop.");

        Ok((
            Self {
                state,
                event_loop,
                conn,
                control_tx,
            },
            host_client,
        ))
    }

    /// Connects `wprsc` using the shared production `calloop` transport and
    /// auto-reconnect driver (`WprsClientState::start_connected_transport` /
    /// `start_reconnecting_transport`), matching `src/bin/wprsc/main.rs`.
    pub fn connect_with_reconnect_config(
        host: &mut MockHost,
        options: ClientOptions,
        mut reconnect_config: ReconnectConfig,
    ) -> std::result::Result<(Self, Client), DisconnectReason> {
        enum InitialStart {
            Connected,
            Reconnecting(DisconnectReason),
            Standby(DisconnectReason),
        }

        let (serializer, initial_start) = match connect_client_with_fallback(
            &reconnect_config.endpoint,
            reconnect_config.fallback_endpoint.as_ref(),
            TransportConnectOptions {
                allow_insecure_tcp: reconnect_config.allow_insecure_tcp,
                tcp_bbr: reconnect_config.tcp_bbr,
            },
            reconnect_config.quic_dialer.as_ref(),
            reconnect_config.connect_options.clone(),
        ) {
            Ok((serializer, active_endpoint)) => {
                reconnect_config.endpoint = active_endpoint;
                (serializer, InitialStart::Connected)
            },
            Err(reason) if should_retry_disconnect(reconnect_config.auto_reconnect, &reason) => (
                Serializer::new_disconnected_client(),
                InitialStart::Reconnecting(reason),
            ),
            Err(reason)
                if wprsc::client::should_enter_standby(
                    reconnect_config.standby_on_displace,
                    reconnect_config.connect_options.force,
                    &reason,
                ) =>
            {
                (
                    Serializer::new_disconnected_client(),
                    InitialStart::Standby(reason),
                )
            },
            Err(reason) => return Err(reason),
        };

        let (host_sock, client_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair for wprsc <-> host.");
        let host_client = host.insert_client(host_sock);
        let conn = Connection::from_socket(client_sock)
            .expect("Failed to wrap client UnixStream in Connection.");

        let (globals, event_queue) = thread::scope(|scope| {
            let init = scope.spawn(|| {
                registry_queue_init::<WprsClientState>(&conn)
                    .expect("wprsc registry_queue_init against MockHost failed.")
            });
            while !init.is_finished() {
                host.dispatch();
                thread::yield_now();
            }
            init.join().expect("registry_queue_init thread panicked.")
        });

        let event_loop: EventLoop<WprsClientState> =
            EventLoop::try_new().expect("Failed to create wprsc EventLoop.");

        let mut state = WprsClientState::new(
            event_queue.handle(),
            globals,
            conn.clone(),
            serializer,
            event_loop.handle(),
            options,
        )
        .expect("WprsClientState::new failed.");
        let decode_results = state
            .take_decode_result_channel()
            .expect("WprsClientState missing decode result channel.");

        match initial_start {
            InitialStart::Connected => state
                .start_connected_transport(reconnect_config, None, BootTime::now())
                .expect("start_connected_transport failed."),
            InitialStart::Reconnecting(reason) => {
                state.start_reconnecting_transport(reconnect_config, None, reason, BootTime::now());
            },
            InitialStart::Standby(reason) => {
                state.start_standby_transport(reconnect_config, None, reason);
            },
        }

        event_loop
            .handle()
            .insert_source(
                decode_results,
                |event, _metadata, state: &mut WprsClientState| {
                    if let ChannelEvent::Msg(result) = event {
                        state.handle_decode_result(result);
                    }
                },
            )
            .expect("Failed to register wprsc decode_results on EventLoop.");

        WaylandSource::new(conn.clone(), event_queue)
            .insert(event_loop.handle())
            .expect("Failed to insert wprsc WaylandSource into EventLoop.");

        let (control_tx, control_rx) = calloop_channel::channel::<ClientControlCommand>();
        event_loop
            .handle()
            .insert_source(
                control_rx,
                |event, _metadata, state: &mut WprsClientState| {
                    if let ChannelEvent::Msg(cmd) = event {
                        state.handle_control_command(cmd);
                    }
                },
            )
            .expect("Failed to register wprsc control channel on EventLoop.");

        Ok((
            Self {
                state,
                event_loop,
                conn,
                control_tx,
            },
            host_client,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn connect_endpoint_with_options(
        endpoint: &TransportEndpoint,
        allow_insecure_tcp: bool,
        host: &mut MockHost,
        options: ClientOptions,
        supported_video_codecs: Vec<VideoCodec>,
        allow_local_shm: bool,
        video_only: bool,
    ) -> (Self, Client) {
        let connect_options = ClientConnectOptions {
            force: true,
            tile_cache_l2: options.tile_cache_l2.clamped(),
            cache_resume: TileCacheResumeToken::NONE,
            supported_video_codecs,
            allow_local_shm,
            video_only,
        };
        Self::try_connect_endpoint_with_tcp_policy(
            endpoint,
            allow_insecure_tcp,
            host,
            options,
            connect_options,
        )
        .expect("wprsc Serializer::new_client_at_endpoint failed.")
    }

    fn connect_endpoint_with_local_shm(
        endpoint: &TransportEndpoint,
        allow_insecure_tcp: bool,
        host: &mut MockHost,
        options: ClientOptions,
        allow_local_shm: bool,
    ) -> (Self, Client) {
        Self::connect_endpoint_with_options(
            endpoint,
            allow_insecure_tcp,
            host,
            options,
            video::supported_video_codecs(),
            allow_local_shm,
            false,
        )
    }

    fn connect_endpoint(
        endpoint: &TransportEndpoint,
        allow_insecure_tcp: bool,
        host: &mut MockHost,
        options: ClientOptions,
    ) -> (Self, Client) {
        Self::connect_endpoint_with_local_shm(endpoint, allow_insecure_tcp, host, options, false)
    }

    fn connect_with_options(
        socket_path: &Path,
        host: &mut MockHost,
        options: ClientOptions,
        supported_video_codecs: Vec<VideoCodec>,
        allow_local_shm: bool,
        video_only: bool,
    ) -> (Self, Client) {
        let endpoint = TransportEndpoint::Unix(socket_path.to_path_buf());
        Self::connect_endpoint_with_options(
            &endpoint,
            false,
            host,
            options,
            supported_video_codecs,
            allow_local_shm,
            video_only,
        )
    }
    /// Starts `wprsc`'s control socket listener wired to this node's
    /// `calloop` event loop, returning its inode-safe socket guard.
    pub fn start_control_socket(&self, sock_path: &Path) -> OwnedSocketPath {
        let capabilities = self.state.capabilities.clone();
        let control_tx = self.control_tx.clone();
        control_server::start(sock_path, move |input| {
            client::handle_wprsc_control_line(
                input,
                &capabilities,
                &control_tx,
                client::CLIENT_CONTROL_REQUEST_TIMEOUT,
            )
        })
        .expect("Failed to start wprsc control socket.")
    }
    pub fn pump(&mut self) {
        self.conn.flush().expect("wprsc Wayland flush failed.");
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.state)
            .expect("wprsc event_loop dispatch failed.");
        self.conn
            .flush()
            .expect("wprsc Wayland post-dispatch flush failed.");
    }

    pub fn close(self) {
        let Self {
            state,
            event_loop,
            conn,
            control_tx: _,
        } = self;
        drop(state);
        drop(event_loop);
        let _ = conn.flush();
        drop(conn);
    }
}

/// In-process Unix-socket proxy that rate-limits `wprsd -> wprsc` traffic so
/// `wprsc`'s socket reader thread observes realistic WAN wire serialization
/// latency before stamping `recv_done_us`.
struct WanThrottleProxy {
    s2c_bps: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
}

impl WanThrottleProxy {
    fn start(listen_path: PathBuf, upstream_path: PathBuf) -> Self {
        let listener =
            UnixListener::bind(&listen_path).expect("Failed to bind E2E WAN throttle proxy.");
        let s2c_bps = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let s2c_bps_thread = Arc::clone(&s2c_bps);
        let stop_thread = Arc::clone(&stop);
        let join = thread::Builder::new()
            .name("e2e-wan-proxy".to_owned())
            .spawn(move || {
                let Ok((client_stream, _)) = listener.accept() else {
                    return;
                };
                let Ok(upstream_stream) = UnixStream::connect(&upstream_path) else {
                    return;
                };
                let Ok(mut c_read) = client_stream.try_clone() else {
                    return;
                };
                let Ok(mut u_write) = upstream_stream.try_clone() else {
                    return;
                };
                let mut u_read = upstream_stream;
                let mut c_write = client_stream;

                let c2s = thread::Builder::new()
                    .name("e2e-wan-proxy-c2s".to_owned())
                    .spawn(move || {
                        let mut buf = [0u8; 16 * 1024];
                        loop {
                            match c_read.read(&mut buf) {
                                Ok(0) => break,
                                Ok(n) => {
                                    if u_write.write_all(&buf[..n]).is_err() {
                                        break;
                                    }
                                },
                                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                                Err(_) => break,
                            }
                        }
                        let _ = u_write.shutdown(Shutdown::Write);
                    })
                    .expect("Failed to spawn e2e-wan-proxy-c2s thread.");

                let mut buf = [0u8; 8 * 1024];
                let mut next_release = Instant::now();
                loop {
                    if stop_thread.load(Ordering::Acquire) {
                        break;
                    }
                    let n = match u_read.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => n,
                        Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    };
                    let bps = s2c_bps_thread.load(Ordering::Acquire);
                    if bps > 0 {
                        let now = Instant::now();
                        if next_release < now {
                            next_release = now;
                        }
                        let wire_us = (n as u128).saturating_mul(8_000_000) / u128::from(bps);
                        next_release += Duration::from_micros(wire_us.max(1) as u64);
                        if let Some(wait) = next_release.checked_duration_since(now) {
                            thread::sleep(wait);
                        }
                    }
                    if c_write.write_all(&buf[..n]).is_err() {
                        break;
                    }
                }
                let _ = c_write.shutdown(Shutdown::Both);
                let _ = u_read.shutdown(Shutdown::Both);
                let _ = c2s.join();
            })
            .expect("Failed to spawn e2e-wan-proxy thread.");
        Self {
            s2c_bps,
            stop,
            join: Some(join),
        }
    }

    fn set_s2c_bps(&self, bps: u64) {
        self.s2c_bps.store(bps, Ordering::Release);
    }
}

impl Drop for WanThrottleProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.s2c_bps.store(0, Ordering::Release);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

/// Harness-level configuration for [`E2eHarness::with_config`].
///
/// Defaults to `allow_local_shm: false` so existing compressed/tile-cache/video
/// E2E tests exercise the full wire codec path; local `SCM_RIGHTS` tests opt in
/// explicitly via [`E2eHarness::with_config`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct E2eConfig {
    pub supported_video_codecs: Vec<VideoCodec>,
    pub allow_local_shm: bool,
    pub video_only: bool,
    pub dmabuf_config: DmabufConfig,
}

impl Default for E2eConfig {
    fn default() -> Self {
        Self {
            supported_video_codecs: video::supported_video_codecs(),
            allow_local_shm: false,
            video_only: false,
            dmabuf_config: DmabufConfig::off(),
        }
    }
}

/// Raw byte-stream Unix socket proxy that forwards bytes only via `read`/`write`
/// (stripping all `SCM_RIGHTS` ancillary descriptors) to simulate `ssh -L`.
pub struct RawByteUnixProxy {
    proxy_path: PathBuf,
    stop: Arc<AtomicBool>,
    streams: Arc<Mutex<Vec<UnixStream>>>,
    workers: Arc<Mutex<Vec<JoinHandle<()>>>>,
    accept_thread: Option<JoinHandle<()>>,
}

impl RawByteUnixProxy {
    pub fn start(proxy_path: PathBuf, target_path: PathBuf) -> Self {
        let listener =
            UnixListener::bind(&proxy_path).expect("Failed to bind RawByteUnixProxy listener.");
        listener
            .set_nonblocking(true)
            .expect("Failed to set RawByteUnixProxy listener non-blocking.");
        let stop = Arc::new(AtomicBool::new(false));
        let streams: Arc<Mutex<Vec<UnixStream>>> = Arc::new(Mutex::new(Vec::new()));
        let workers: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

        let accept_stop = Arc::clone(&stop);
        let accept_streams = Arc::clone(&streams);
        let accept_workers = Arc::clone(&workers);
        let accept_thread = thread::spawn(move || {
            fn pump_bytes(mut src: UnixStream, mut dst: UnixStream, small_initial_chunks: bool) {
                let mut buf = [0u8; 4096];
                let mut forwarded = 0usize;
                loop {
                    let read_cap = if small_initial_chunks && forwarded < 128 {
                        3
                    } else {
                        buf.len()
                    };
                    match src.read(&mut buf[..read_cap]) {
                        Ok(0) => break,
                        Ok(n) => {
                            if dst.write_all(&buf[..n]).is_err() {
                                break;
                            }
                            let _ = dst.flush();
                            forwarded = forwarded.saturating_add(n);
                        },
                        Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
                let _ = dst.shutdown(Shutdown::Write);
            }

            while !accept_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((client_stream, _)) => {
                        if client_stream.set_nonblocking(false).is_err() {
                            continue;
                        }
                        let Ok(server_stream) = UnixStream::connect(&target_path) else {
                            let _ = client_stream.shutdown(Shutdown::Both);
                            continue;
                        };
                        let Ok(c_read) = client_stream.try_clone() else {
                            continue;
                        };
                        let Ok(c_write) = client_stream.try_clone() else {
                            continue;
                        };
                        let Ok(s_read) = server_stream.try_clone() else {
                            continue;
                        };
                        let Ok(s_write) = server_stream.try_clone() else {
                            continue;
                        };
                        {
                            let mut guard = accept_streams.lock().unwrap();
                            guard.push(client_stream);
                            guard.push(server_stream);
                        }
                        let t1 = thread::spawn(move || pump_bytes(c_read, s_write, false));
                        let t2 = thread::spawn(move || pump_bytes(s_read, c_write, true));
                        let mut guard = accept_workers.lock().unwrap();
                        guard.push(t1);
                        guard.push(t2);
                    },
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    },
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        });

        Self {
            proxy_path,
            stop,
            streams,
            workers,
            accept_thread: Some(accept_thread),
        }
    }

    pub fn socket_path(&self) -> &Path {
        &self.proxy_path
    }
}

impl Drop for RawByteUnixProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        {
            let guard = self.streams.lock().unwrap();
            for stream in guard.iter() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
        let handles: Vec<JoinHandle<()>> = {
            let mut guard = self.workers.lock().unwrap();
            std::mem::take(&mut *guard)
        };
        for handle in handles {
            let _ = handle.join();
        }
        let _ = fs::remove_file(&self.proxy_path);
    }
}

/// Complete in-process E2E stack: `RemoteApp <-> wprsd <-> Unix socket <-> wprsc <-> MockHost`.
pub struct E2eHarness {
    // Drop order matters:
    // 1. `client` drops FIRST while `server` is still alive so `wprsc`'s
    //    `Serializer::drop` shuts down its client socket cleanly.
    // 2. `wan_proxy` / `_proxy` (if any) close forwarded streams and join proxy threads.
    // 3. `app` and `extra_apps` close their Wayland sockets to `wprsd`.
    // 4. `server` tears down `wprsd` and wakes `accept_loop`.
    // 5. `host_client` and `host` tear down the mock host display.
    // 6. `temp_dir` removes the temp socket directory last.
    pub client: Option<WprscNode>,
    wan_proxy: Option<WanThrottleProxy>,
    _proxy: Option<RawByteUnixProxy>,
    pub app: RemoteApp,
    pub extra_apps: Vec<RemoteApp>,
    pub server: WprsdNode,
    pub host_client: Option<Client>,
    pub host: MockHost,
    endpoint: TransportEndpoint,
    allow_insecure_tcp: bool,
    temp_dir: TempSocketDir,
}

impl E2eHarness {
    #[allow(clippy::too_many_arguments)]
    fn with_mock_host_focus(
        tag: &str,
        options: ClientOptions,
        server_options: ServerOptions,
        server_state_dir: Option<PathBuf>,
        mut host: MockHost,
        focus_host_data_device: bool,
        supported_video_codecs: Vec<VideoCodec>,
        use_wan_proxy: bool,
        allow_local_shm: bool,
        use_raw_byte_proxy: bool,
        video_only: bool,
        dmabuf_config: DmabufConfig,
    ) -> Self {
        let temp_dir = TempSocketDir::new(tag);
        let socket_path = temp_dir.path().join("wprs.sock");
        let server = WprsdNode::new_with_options_state_dir_and_dmabuf(
            &socket_path,
            server_options,
            server_state_dir,
            dmabuf_config,
        );

        let (server_app_sock, client_app_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair for app <-> wprsd.");
        server.insert_app_client(server_app_sock);
        let app = RemoteApp::from_socket(client_app_sock, temp_dir.path().to_path_buf());

        let expected_mode = options.compression_mode;
        let expected_tile_cache_l2 = options.tile_cache_l2.clamped();
        assert!(
            !(use_wan_proxy && use_raw_byte_proxy),
            "Cannot enable both WAN throttle and raw-byte proxies."
        );
        let (connect_path, wan_proxy, proxy) = if use_wan_proxy {
            let proxy_path = temp_dir.path().join("wan-proxy.sock");
            let wan_proxy = WanThrottleProxy::start(proxy_path.clone(), socket_path.clone());
            (proxy_path, Some(wan_proxy), None)
        } else if use_raw_byte_proxy {
            let proxy =
                RawByteUnixProxy::start(temp_dir.path().join("proxy.sock"), socket_path.clone());
            (proxy.socket_path().to_path_buf(), None, Some(proxy))
        } else {
            (socket_path.clone(), None, None)
        };
        let (client, host_client) = WprscNode::connect_with_options(
            &connect_path,
            &mut host,
            options,
            supported_video_codecs,
            allow_local_shm,
            video_only,
        );

        let mut harness = Self {
            client: Some(client),
            wan_proxy,
            _proxy: proxy,
            app,
            extra_apps: Vec::new(),
            server,
            host,
            host_client: Some(host_client),
            endpoint: TransportEndpoint::Unix(socket_path),
            allow_insecure_tcp: false,
            temp_dir,
        };
        harness.wait_for_session_ready(
            expected_mode,
            expected_tile_cache_l2,
            focus_host_data_device,
        );
        harness.pump_until(DEFAULT_TIMEOUT, "remote app initial globals", |h| {
            h.app.state.is_ready()
        });
        harness.roundtrip_app();
        harness
    }

    pub fn with_config(tag: &str, options: ClientOptions, config: E2eConfig) -> Self {
        Self::with_mock_host_focus(
            tag,
            options,
            ServerOptions {
                allow_local_shm: config.allow_local_shm,
                ..ServerOptions::default()
            },
            None,
            MockHost::new(),
            true,
            config.supported_video_codecs,
            false,
            config.allow_local_shm,
            false,
            config.video_only,
            config.dmabuf_config,
        )
    }

    pub fn with_raw_byte_proxy(tag: &str, options: ClientOptions, allow_local_shm: bool) -> Self {
        Self::with_raw_byte_proxy_config(
            tag,
            options,
            E2eConfig {
                allow_local_shm,
                ..E2eConfig::default()
            },
        )
    }

    pub fn with_raw_byte_proxy_config(
        tag: &str,
        options: ClientOptions,
        config: E2eConfig,
    ) -> Self {
        Self::with_mock_host_focus(
            tag,
            options,
            ServerOptions {
                allow_local_shm: config.allow_local_shm,
                ..ServerOptions::default()
            },
            None,
            MockHost::new(),
            true,
            config.supported_video_codecs,
            false,
            config.allow_local_shm,
            true,
            config.video_only,
            config.dmabuf_config,
        )
    }

    pub fn with_mock_host(tag: &str, options: ClientOptions, host: MockHost) -> Self {
        Self::with_mock_host_focus(
            tag,
            options,
            ServerOptions::default(),
            None,
            host,
            true,
            video::supported_video_codecs(),
            false,
            false,
            false,
            false,
            DmabufConfig::off(),
        )
    }

    pub fn with_mock_host_and_server_state_dir(
        tag: &str,
        options: ClientOptions,
        host: MockHost,
        server_state_dir: Option<PathBuf>,
    ) -> Self {
        Self::with_mock_host_focus(
            tag,
            options,
            ServerOptions::default(),
            server_state_dir,
            host,
            true,
            video::supported_video_codecs(),
            false,
            false,
            false,
            false,
            DmabufConfig::off(),
        )
    }

    pub fn with_unfocused_mock_host(tag: &str, options: ClientOptions, host: MockHost) -> Self {
        Self::with_mock_host_focus(
            tag,
            options,
            ServerOptions::default(),
            None,
            host,
            false,
            video::supported_video_codecs(),
            false,
            false,
            false,
            false,
            DmabufConfig::off(),
        )
    }

    pub fn with_wan_throttle(tag: &str, options: ClientOptions) -> Self {
        Self::with_mock_host_focus(
            tag,
            options,
            ServerOptions::default(),
            None,
            MockHost::new(),
            true,
            video::supported_video_codecs(),
            true,
            false,
            false,
            false,
            DmabufConfig::off(),
        )
    }

    pub fn set_wan_s2c_bps(&self, bps: u64) {
        self.wan_proxy
            .as_ref()
            .expect("E2eHarness::with_wan_throttle() required for set_wan_s2c_bps().")
            .set_s2c_bps(bps);
    }

    pub fn with_server_options(
        tag: &str,
        options: ClientOptions,
        server_options: ServerOptions,
    ) -> Self {
        Self::with_mock_host_focus(
            tag,
            options,
            server_options,
            None,
            MockHost::new(),
            true,
            video::supported_video_codecs(),
            false,
            false,
            false,
            false,
            DmabufConfig::off(),
        )
    }

    /// Creates an E2E harness whose `wprsc` runs the shared production
    /// `calloop` auto-reconnect driver with short test backoff bounds.
    pub fn with_auto_reconnect(tag: &str, options: ClientOptions, auto_reconnect: bool) -> Self {
        Self::with_auto_reconnect_mock_host(tag, options, auto_reconnect, MockHost::new())
    }

    /// Creates an auto-reconnect E2E harness using a custom [`MockHost`].
    pub fn with_auto_reconnect_mock_host(
        tag: &str,
        options: ClientOptions,
        auto_reconnect: bool,
        host: MockHost,
    ) -> Self {
        Self::with_auto_reconnect_mock_host_and_backoff(
            tag,
            options,
            auto_reconnect,
            host,
            Duration::from_millis(20),
        )
    }

    /// Creates an auto-reconnect E2E harness using a custom [`MockHost`] and
    /// initial reconnect backoff delay.
    pub fn with_auto_reconnect_mock_host_and_backoff(
        tag: &str,
        options: ClientOptions,
        auto_reconnect: bool,
        host: MockHost,
        initial_backoff: Duration,
    ) -> Self {
        Self::with_auto_reconnect_mock_host_and_state_dir(
            tag,
            options,
            auto_reconnect,
            host,
            initial_backoff,
            None,
        )
    }

    pub fn with_auto_reconnect_config(
        tag: &str,
        options: ClientOptions,
        auto_reconnect: bool,
        config: E2eConfig,
    ) -> Self {
        Self::with_auto_reconnect_full(
            tag,
            options,
            auto_reconnect,
            MockHost::new(),
            Duration::from_millis(20),
            None,
            config.allow_local_shm,
            config.supported_video_codecs,
            config.video_only,
            config.dmabuf_config,
        )
    }

    pub fn with_auto_reconnect_mock_host_and_state_dir(
        tag: &str,
        options: ClientOptions,
        auto_reconnect: bool,
        host: MockHost,
        initial_backoff: Duration,
        server_state_dir: Option<PathBuf>,
    ) -> Self {
        Self::with_auto_reconnect_full(
            tag,
            options,
            auto_reconnect,
            host,
            initial_backoff,
            server_state_dir,
            false,
            video::supported_video_codecs(),
            false,
            DmabufConfig::off(),
        )
    }

    pub fn with_tcp_loopback_auto_reconnect(
        tag: &str,
        options: ClientOptions,
        auto_reconnect: bool,
        config: E2eConfig,
    ) -> Self {
        let bind_endpoint = TransportEndpoint::Tcp {
            host: "127.0.0.1".to_string(),
            port: 0,
        };
        Self::with_auto_reconnect_endpoint(
            tag,
            &bind_endpoint,
            true,
            options,
            auto_reconnect,
            MockHost::new(),
            Duration::from_millis(20),
            None,
            config.allow_local_shm,
            config.supported_video_codecs,
            config.video_only,
            config.dmabuf_config,
        )
    }

    #[cfg(feature = "quic")]
    pub fn with_quic_auto_reconnect(
        tag: &str,
        server_key: SecretKey,
        client_key: SecretKey,
        options: ClientOptions,
        auto_reconnect: bool,
        config: E2eConfig,
    ) -> (Self, QuicBootstrapHandle, Arc<QuicClientEndpoint>) {
        let temp_dir = TempSocketDir::new(tag);
        let expected_mode = options.compression_mode;
        let expected_tile_cache_l2 = options.tile_cache_l2.clamped();

        let authorized = AuthorizedClients::from_ids([client_key.public()]);
        let (server, bootstrap) = WprsdNode::new_quic(
            &QuicEndpoint::bind("127.0.0.1", 0),
            QuicServerConfig {
                secret_key: server_key.clone(),
                authorized_clients: authorized,
            },
            ServerOptions {
                allow_local_shm: config.allow_local_shm,
                ..ServerOptions::default()
            },
        );
        let direct_addrs: Vec<QuicHostPort> = bootstrap
            .direct_addr_strings()
            .into_iter()
            .map(|raw| {
                let sock: std::net::SocketAddr = raw.parse().expect("valid SocketAddr");
                QuicHostPort {
                    host: sock.ip().to_string(),
                    port: sock.port(),
                }
            })
            .collect();
        let connect_endpoint = TransportEndpoint::Quic(
            QuicEndpoint::connect(&format_endpoint_id(server_key.public()), direct_addrs)
                .expect("valid QUIC connect endpoint"),
        );

        let (server_app_sock, client_app_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair for app <-> wprsd.");
        server.insert_app_client(server_app_sock);
        let app = RemoteApp::from_socket(client_app_sock, temp_dir.path().to_path_buf());

        let quic_client = QuicClientEndpoint::new(client_key, QuicRelaySetting::Disabled, false)
            .expect("Failed to initialize QuicClientEndpoint.");
        let dialer: Arc<dyn MultiStreamDialer> =
            Arc::clone(&quic_client) as Arc<dyn MultiStreamDialer>;

        let mut host = MockHost::new();
        let reconnect_config = ReconnectConfig::new(
            connect_endpoint.clone(),
            ClientConnectOptions {
                force: true,
                tile_cache_l2: options.tile_cache_l2.clamped(),
                cache_resume: TileCacheResumeToken::NONE,
                allow_local_shm: config.allow_local_shm,
                supported_video_codecs: config.supported_video_codecs,
                video_only: config.video_only,
            },
            auto_reconnect,
        )
        .with_quic_dialer(Some(dialer));
        let mut reconnect_config = reconnect_config;
        reconnect_config.initial_backoff = Duration::from_millis(20);
        reconnect_config.max_backoff = Duration::from_millis(100);
        reconnect_config.heartbeat_interval = Duration::from_secs(60);

        let (client, host_client) =
            WprscNode::connect_with_reconnect_config(&mut host, options, reconnect_config)
                .expect("QUIC wprsc connect_with_reconnect_config failed.");

        let mut harness = Self {
            client: Some(client),
            wan_proxy: None,
            _proxy: None,
            app,
            extra_apps: Vec::new(),
            server,
            host,
            host_client: Some(host_client),
            endpoint: connect_endpoint,
            allow_insecure_tcp: false,
            temp_dir,
        };
        harness.wait_for_session_ready(expected_mode, expected_tile_cache_l2, true);
        harness.pump_until(DEFAULT_TIMEOUT, "remote app initial globals", |h| {
            h.app.state.is_ready()
        });
        harness.roundtrip_app();
        (harness, bootstrap, quic_client)
    }

    #[allow(clippy::too_many_arguments)]
    fn with_auto_reconnect_full(
        tag: &str,
        options: ClientOptions,
        auto_reconnect: bool,
        host: MockHost,
        initial_backoff: Duration,
        server_state_dir: Option<PathBuf>,
        allow_local_shm: bool,
        supported_video_codecs: Vec<VideoCodec>,
        video_only: bool,
        dmabuf_config: DmabufConfig,
    ) -> Self {
        let temp_dir = TempSocketDir::new(tag);
        let socket_path = temp_dir.path().join("wprs.sock");
        Self::with_auto_reconnect_endpoint_in_dir(
            temp_dir,
            &TransportEndpoint::Unix(socket_path),
            false,
            options,
            auto_reconnect,
            host,
            initial_backoff,
            server_state_dir,
            allow_local_shm,
            supported_video_codecs,
            video_only,
            dmabuf_config,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_auto_reconnect_endpoint(
        tag: &str,
        bind_endpoint: &TransportEndpoint,
        allow_insecure_tcp: bool,
        options: ClientOptions,
        auto_reconnect: bool,
        host: MockHost,
        initial_backoff: Duration,
        server_state_dir: Option<PathBuf>,
        allow_local_shm: bool,
        supported_video_codecs: Vec<VideoCodec>,
        video_only: bool,
        dmabuf_config: DmabufConfig,
    ) -> Self {
        let temp_dir = TempSocketDir::new(tag);
        Self::with_auto_reconnect_endpoint_in_dir(
            temp_dir,
            bind_endpoint,
            allow_insecure_tcp,
            options,
            auto_reconnect,
            host,
            initial_backoff,
            server_state_dir,
            allow_local_shm,
            supported_video_codecs,
            video_only,
            dmabuf_config,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_auto_reconnect_endpoint_in_dir(
        temp_dir: TempSocketDir,
        bind_endpoint: &TransportEndpoint,
        allow_insecure_tcp: bool,
        options: ClientOptions,
        auto_reconnect: bool,
        host: MockHost,
        initial_backoff: Duration,
        server_state_dir: Option<PathBuf>,
        allow_local_shm: bool,
        supported_video_codecs: Vec<VideoCodec>,
        video_only: bool,
        dmabuf_config: DmabufConfig,
    ) -> Self {
        let expected_mode = options.compression_mode;
        let expected_tile_cache_l2 = options.tile_cache_l2.clamped();

        let server = WprsdNode::new_at_endpoint_with_options_state_dir_and_dmabuf(
            bind_endpoint,
            allow_insecure_tcp,
            ServerOptions {
                allow_local_shm,
                ..ServerOptions::default()
            },
            server_state_dir,
            dmabuf_config,
        );
        let endpoint = server.local_endpoint();

        let (server_app_sock, client_app_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair for app <-> wprsd.");
        server.insert_app_client(server_app_sock);
        let app = RemoteApp::from_socket(client_app_sock, temp_dir.path().to_path_buf());

        let reconnect_config = ReconnectConfig {
            endpoint: endpoint.clone(),
            fallback_endpoint: None,
            allow_insecure_tcp,
            tcp_bbr: false,
            quic_dialer: None,
            connect_options: ClientConnectOptions {
                force: true,
                tile_cache_l2: options.tile_cache_l2.clamped(),
                cache_resume: TileCacheResumeToken::NONE,
                supported_video_codecs,
                allow_local_shm,
                video_only,
            },
            auto_reconnect,
            standby_on_displace: false,
            on_displace_command: None,
            control_socket_path: None,
            initial_backoff,
            max_backoff: initial_backoff.max(Duration::from_millis(100)),
            stability_window: Duration::from_secs(5),
            heartbeat_interval: Duration::from_secs(60),
        };
        Self::finish_auto_reconnect_harness(
            temp_dir,
            server,
            endpoint,
            app,
            host,
            options,
            reconnect_config,
            expected_mode,
            expected_tile_cache_l2,
        )
    }

    pub fn with_standby_on_displace(
        tag: &str,
        options: ClientOptions,
        on_displace_command: Option<String>,
        control_socket_path: Option<PathBuf>,
    ) -> Self {
        let temp_dir = TempSocketDir::new(tag);
        let expected_mode = options.compression_mode;
        let expected_tile_cache_l2 = options.tile_cache_l2.clamped();
        let bind_endpoint = TransportEndpoint::Unix(temp_dir.path().join("wprs.sock"));
        let server = WprsdNode::new_at_endpoint_with_options_and_state_dir(
            &bind_endpoint,
            false,
            ServerOptions::default(),
            None,
        );
        let endpoint = server.local_endpoint();
        let (server_app_sock, client_app_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair for app <-> wprsd.");
        server.insert_app_client(server_app_sock);
        let app = RemoteApp::from_socket(client_app_sock, temp_dir.path().to_path_buf());
        let reconnect_config = ReconnectConfig {
            endpoint: endpoint.clone(),
            fallback_endpoint: None,
            allow_insecure_tcp: false,
            tcp_bbr: false,
            quic_dialer: None,
            connect_options: ClientConnectOptions {
                force: true,
                tile_cache_l2: options.tile_cache_l2.clamped(),
                cache_resume: TileCacheResumeToken::NONE,
                allow_local_shm: false,
                supported_video_codecs: video::supported_video_codecs(),
                video_only: false,
            },
            auto_reconnect: true,
            standby_on_displace: true,
            on_displace_command,
            control_socket_path,
            initial_backoff: Duration::from_millis(20),
            max_backoff: Duration::from_millis(100),
            stability_window: Duration::from_secs(5),
            heartbeat_interval: Duration::from_secs(60),
        };
        Self::finish_auto_reconnect_harness(
            temp_dir,
            server,
            endpoint,
            app,
            MockHost::new(),
            options,
            reconnect_config,
            expected_mode,
            expected_tile_cache_l2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_auto_reconnect_harness(
        temp_dir: TempSocketDir,
        server: WprsdNode,
        endpoint: TransportEndpoint,
        app: RemoteApp,
        mut host: MockHost,
        options: ClientOptions,
        reconnect_config: ReconnectConfig,
        expected_mode: CompressionMode,
        expected_tile_cache_l2: TileCacheConfig,
    ) -> Self {
        let allow_insecure_tcp = reconnect_config.allow_insecure_tcp;
        let (client, host_client) =
            WprscNode::connect_with_reconnect_config(&mut host, options, reconnect_config)
                .expect("wprsc connect_with_reconnect_config failed.");

        let mut harness = Self {
            client: Some(client),
            wan_proxy: None,
            _proxy: None,
            app,
            extra_apps: Vec::new(),
            server,
            host,
            host_client: Some(host_client),
            endpoint,
            allow_insecure_tcp,
            temp_dir,
        };
        harness.wait_for_session_ready(expected_mode, expected_tile_cache_l2, true);
        harness.pump_until(DEFAULT_TIMEOUT, "remote app initial globals", |h| {
            h.app.state.is_ready()
        });
        harness.roundtrip_app();
        harness
    }

    /// Stops `wprsd` while keeping `wprsc` and `MockHost` alive so tests can
    /// verify automatic disconnect cleanup, backoff retries, and reconnection
    /// once `start_restarted_server` binds a new `wprsd` on the same socket.
    pub fn stop_server(&mut self) {
        self.extra_apps.clear();
        self.server.stop();
    }

    /// Starts a fresh `wprsd` and `RemoteApp` on the existing socket path while
    /// keeping `wprsc` and `MockHost` untouched.
    pub fn start_restarted_server(&mut self, server_options: ServerOptions) {
        self.start_restarted_server_with_state_dir(server_options, None);
    }

    pub fn start_restarted_server_with_state_dir(
        &mut self,
        server_options: ServerOptions,
        server_state_dir: Option<PathBuf>,
    ) {
        self.server = WprsdNode::new_at_endpoint_with_options_and_state_dir(
            &self.endpoint,
            self.allow_insecure_tcp,
            server_options,
            server_state_dir,
        );
        let (server_app_sock, client_app_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair for restarted app.");
        self.server.insert_app_client(server_app_sock);
        self.app = RemoteApp::from_socket(client_app_sock, self.temp_dir.path().to_path_buf());
        self.extra_apps.clear();
    }

    pub fn wait_for_reconnected_session(
        &mut self,
        expected_mode: CompressionMode,
        expected_tile_cache_l2: TileCacheConfig,
    ) {
        self.wait_for_session_ready(expected_mode, expected_tile_cache_l2, true);
        self.pump_until(DEFAULT_TIMEOUT, "restarted app initial globals", |h| {
            h.app.state.is_ready()
        });
        self.roundtrip_app();
    }

    pub fn socket_path(&self) -> PathBuf {
        self.temp_dir.path().join("wprs.sock")
    }

    pub fn endpoint(&self) -> &TransportEndpoint {
        &self.endpoint
    }

    pub fn try_connect_extra_client(
        &self,
        host: &mut MockHost,
        options: ClientOptions,
        connect_options: ClientConnectOptions,
    ) -> std::result::Result<(WprscNode, Client), DisconnectReason> {
        WprscNode::try_connect_endpoint_with_tcp_policy(
            &self.endpoint,
            self.allow_insecure_tcp,
            host,
            options,
            connect_options,
        )
    }

    /// Connects a replacement `wprsc` on a fresh `MockHost` while the existing
    /// `wprsc` is still live, displacing the old client and returning it with
    /// its `MockHost` so the caller can verify its `Displaced` shutdown.
    pub fn displace_client_on_fresh_host_with_local_shm(
        &mut self,
        options: ClientOptions,
        allow_local_shm: bool,
    ) -> (WprscNode, MockHost, Option<Client>) {
        let expected_mode = options.compression_mode;
        let expected_tile_cache_l2 = options.tile_cache_l2.clamped();
        let endpoint = self.endpoint.clone();

        let mut new_host = MockHost::new();
        let (new_client, new_host_client) = WprscNode::connect_endpoint_with_local_shm(
            &endpoint,
            self.allow_insecure_tcp,
            &mut new_host,
            options,
            allow_local_shm,
        );
        let old_client = self
            .client
            .replace(new_client)
            .expect("An active wprsc must be connected before displacement.");
        let old_host = std::mem::replace(&mut self.host, new_host);
        let old_host_client = self.host_client.replace(new_host_client);
        self.wait_for_session_ready(expected_mode, expected_tile_cache_l2, true);
        (old_client, old_host, old_host_client)
    }

    pub fn displace_client_on_fresh_host(
        &mut self,
        options: ClientOptions,
    ) -> (WprscNode, MockHost, Option<Client>) {
        self.displace_client_on_fresh_host_with_local_shm(options, false)
    }

    #[cfg(feature = "quic")]
    pub fn displace_quic_client_on_fresh_host(
        &mut self,
        dialer: Arc<dyn MultiStreamDialer>,
        options: ClientOptions,
    ) -> (WprscNode, MockHost, Option<Client>) {
        let expected_mode = options.compression_mode;
        let expected_tile_cache_l2 = options.tile_cache_l2.clamped();
        let mut reconnect_config = ReconnectConfig::new(
            self.endpoint.clone(),
            ClientConnectOptions {
                force: true,
                tile_cache_l2: options.tile_cache_l2.clamped(),
                cache_resume: TileCacheResumeToken::NONE,
                allow_local_shm: true,
                supported_video_codecs: video::supported_video_codecs(),
                video_only: false,
            },
            false,
        )
        .with_quic_dialer(Some(dialer));
        reconnect_config.heartbeat_interval = Duration::from_secs(60);

        let mut new_host = MockHost::new();
        let (new_client, new_host_client) =
            WprscNode::connect_with_reconnect_config(&mut new_host, options, reconnect_config)
                .expect("displacing QUIC wprsc connect failed.");
        let old_client = self
            .client
            .replace(new_client)
            .expect("An active wprsc must be connected before displacement.");
        let old_host = std::mem::replace(&mut self.host, new_host);
        let old_host_client = self.host_client.replace(new_host_client);
        self.wait_for_session_ready(expected_mode, expected_tile_cache_l2, true);
        (old_client, old_host, old_host_client)
    }

    pub fn temp_dir_path(&self) -> &Path {
        self.temp_dir.path()
    }

    pub fn focus_host_data_device(&mut self) {
        let host_client = self.host_client.clone();
        self.host.set_data_device_focus(host_client);
        self.pump_once();
    }

    pub fn host_touch_resource_count(&self) -> usize {
        self.host_client
            .as_ref()
            .map_or(0, |client| self.host.touch_resource_count(client))
    }

    pub fn add_extra_remote_app(&mut self) -> usize {
        let (server_app_sock, client_app_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair for extra app <-> wprsd.");
        self.server.insert_app_client(server_app_sock);
        let extra = RemoteApp::from_socket(client_app_sock, self.temp_dir.path().to_path_buf());
        let idx = self.extra_apps.len();
        self.extra_apps.push(extra);
        self.pump_until(DEFAULT_TIMEOUT, "extra remote app initial globals", |h| {
            h.extra_apps[idx].state.is_ready()
        });
        let done = self.extra_apps[idx].start_sync();
        self.pump_until(DEFAULT_TIMEOUT, "extra remote app wl_display.sync", |_| {
            done.load(Ordering::Acquire)
        });
        idx
    }

    pub fn new(tag: &str, options: ClientOptions) -> Self {
        Self::with_mock_host(tag, options, MockHost::new())
    }

    pub fn with_default_options(tag: &str) -> Self {
        Self::new(tag, ClientOptions::default())
    }

    /// Starts `wprsd` and `RemoteApp` before any `wprsc` connects so tests can
    /// inspect initial server defaults prior to receiving host state, then
    /// attach a host via [`Self::reconnect_client_on_host`].
    pub fn without_client(tag: &str) -> Self {
        let temp_dir = TempSocketDir::new(tag);
        let socket_path = temp_dir.path().join("wprs.sock");
        let server = WprsdNode::new_with_options(&socket_path, ServerOptions::default());

        let (server_app_sock, client_app_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair for app <-> wprsd.");
        server.insert_app_client(server_app_sock);
        let app = RemoteApp::from_socket(client_app_sock, temp_dir.path().to_path_buf());

        let mut harness = Self {
            client: None,
            wan_proxy: None,
            _proxy: None,
            app,
            extra_apps: Vec::new(),
            server,
            host: MockHost::new(),
            host_client: None,
            endpoint: TransportEndpoint::Unix(socket_path),
            allow_insecure_tcp: false,
            temp_dir,
        };
        harness.pump_until(DEFAULT_TIMEOUT, "remote app initial globals", |h| {
            h.app.state.is_ready()
        });
        harness.roundtrip_app();
        harness
    }

    fn wait_for_session_ready(
        &mut self,
        expected_mode: CompressionMode,
        expected_tile_cache_l2: TileCacheConfig,
        focus_host_data_device: bool,
    ) {
        self.pump_until(
            DEFAULT_TIMEOUT,
            "wprsc <-> wprsd handshake and host seat/output sync",
            |h| {
                let client = h.client.as_ref().expect("wprsc must be connected.");
                let host_client = h
                    .host_client
                    .as_ref()
                    .expect("host_client must be connected.");
                h.server.state().serializer.other_end_connected()
                    && h.server.state().compression_mode() == expected_mode
                    && h.server.state().current_tile_cache_config() == expected_tile_cache_l2
                    && !h.server.state().outputs.is_empty()
                    && h.server.state().host_protocol_caps_received()
                    && (!h.host.advertises_toplevel_icon()
                        || h.server.state().host_toplevel_icon_sizes().is_some())
                    && client.state.capabilities.get(Duration::ZERO).is_some()
                    && h.host.client_has_bound_seat_devices(host_client)
                    && (!h.host.advertises_pointer_gestures()
                        || h.host.client_has_bound_pointer_gestures(host_client))
                    && (!h.host.advertises_relative_pointer()
                        || h.host.client_has_bound_relative_pointer(host_client))
                    && (!h.host.advertises_pointer_constraints()
                        || h.host.client_has_bound_pointer_constraints(host_client))
                    && (!h.host.advertises_pointer_warp()
                        || h.host.client_has_bound_pointer_warp(host_client))
                    && (!h.host.advertises_fixes() || h.host.client_has_bound_fixes(host_client))
                    && (!h.host.advertises_text_input()
                        || h.host.client_has_bound_text_input(host_client))
                    && (!h.host.advertises_idle_inhibit()
                        || h.host.client_has_bound_idle_inhibit(host_client))
                    && (!h.host.advertises_idle_notify()
                        || h.host.client_has_bound_idle_notify(host_client))
                    && (!h.host.advertises_tablet() || h.host.client_has_bound_tablet(host_client))
                    && (!h.host.advertises_keyboard_shortcuts_inhibit()
                        || h.host
                            .client_has_bound_keyboard_shortcuts_inhibit(host_client))
                    && (!h.host.advertises_system_bell()
                        || h.host.client_has_bound_system_bell(host_client))
                    && (!h.host.advertises_toplevel_tag()
                        || h.host.client_has_bound_toplevel_tag(host_client))
                    && (!h.host.advertises_xdg_dialog()
                        || h.host.client_has_bound_xdg_dialog(host_client))
                    && (!h.host.advertises_xdg_session_manager()
                        || h.host.client_has_bound_xdg_session_manager(host_client))
                    && (!h.host.advertises_xdg_toplevel_drag()
                        || h.host.client_has_bound_xdg_toplevel_drag(host_client))
                    && (!h.host.advertises_touch()
                        || (h.host.client_has_bound_touch(host_client)
                            && h.server.state().has_touch_capability()))
            },
        );
        if focus_host_data_device {
            let host_client = self.host_client.clone();
            self.host.set_data_device_focus(host_client);
            self.pump_once();
        }
    }

    pub fn pump_once(&mut self) {
        if self.server.is_running() {
            self.app.pump();
            for extra in &mut self.extra_apps {
                extra.pump();
            }
            self.server.pump();
        }
        if let Some(client) = &mut self.client {
            client.pump();
        }
        self.host.dispatch();
        if let Some(client) = &mut self.client {
            client.pump();
        }
        // Dispatch any host-bound Wayland requests flushed by the second client
        // pump (e.g., `[reconnecting] ` title updates on EOF) before callers or
        // `pump_until` predicates inspect `self.host`.
        self.host.dispatch();
        if self.server.is_running() {
            self.server.pump();
            self.app.pump();
            for extra in &mut self.extra_apps {
                extra.pump();
            }
        }
    }

    /// Pumps ONLY `RemoteApp` and `wprsd` without pumping `wprsc`, allowing
    /// tests to pace real socket delivery / `FrameAck` latency end-to-end.
    pub fn pump_app_and_server_until(
        &mut self,
        timeout: Duration,
        description: &str,
        mut predicate: impl FnMut(&Self) -> bool,
    ) {
        let deadline = Instant::now() + timeout;
        let mut spins = 0u32;
        loop {
            self.app.pump();
            self.server.pump();
            if predicate(self) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "Timed out after {timeout:?} waiting for: {description}",
            );
            spins += 1;
            if spins < 8 {
                thread::yield_now();
            } else {
                thread::sleep(Duration::from_millis(1));
            }
        }
    }

    pub fn pump_until(
        &mut self,
        timeout: Duration,
        description: &str,
        mut predicate: impl FnMut(&Self) -> bool,
    ) {
        let deadline = Instant::now() + timeout;
        let mut spins = 0u32;
        loop {
            self.pump_once();
            if predicate(self) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "Timed out after {timeout:?} waiting for: {description}",
            );
            spins += 1;
            if spins < 8 {
                thread::yield_now();
            } else {
                // Brief yield so background socket threads make prompt progress
                // even under CPU contention.
                thread::sleep(Duration::from_millis(1));
            }
        }
    }

    pub fn roundtrip_app(&mut self) {
        let done = self.app.start_sync();
        self.pump_until(DEFAULT_TIMEOUT, "remote app wl_display.sync", |_| {
            done.load(Ordering::Acquire)
        });
    }

    pub fn read_pipe_to_end(&mut self, reader: &mut AsyncPipeReader, description: &str) -> Vec<u8> {
        self.pump_until(DEFAULT_TIMEOUT, description, |_| reader.poll());
        reader.data().to_vec()
    }

    pub fn host_client(&self) -> Option<&Client> {
        self.host_client.as_ref()
    }

    /// Drops `wprsc`'s `WprsClientState` and `EventLoop` while keeping the host
    /// Wayland `Connection` and `MockHost` `Client` open so tests can inspect
    /// post-drop teardown requests (such as `wl_fixes.destroy_registry` and
    /// `wl_fixes.destroy`) before the socket closes.
    pub fn drop_client_keep_host_conn(&mut self) -> (Connection, Client) {
        let WprscNode {
            state,
            event_loop,
            conn,
            control_tx: _,
        } = self
            .client
            .take()
            .expect("wprsc must be connected before drop_client_keep_host_conn().");
        let host_client = self
            .host_client
            .take()
            .expect("host_client must be connected before drop_client_keep_host_conn().");
        drop(state);
        drop(event_loop);
        (conn, host_client)
    }

    pub fn disconnect_client(&mut self) {
        if let Some(client) = self.client.take() {
            client.close();
        }
        self.host_client = None;
    }

    pub fn reconnect_client_on_fresh_host(&mut self, options: ClientOptions) {
        self.reconnect_client_on_host(options, MockHost::new());
    }

    pub fn reconnect_client_on_host(&mut self, options: ClientOptions, host: MockHost) {
        assert!(
            self.client.is_none(),
            "disconnect_client() must be called before reconnect_client_on_host().",
        );
        let endpoint = self.endpoint.clone();

        let expected_mode = options.compression_mode;
        let expected_tile_cache_l2 = options.tile_cache_l2.clamped();
        self.host = host;
        let (client, host_client) = WprscNode::connect_endpoint(
            &endpoint,
            self.allow_insecure_tcp,
            &mut self.host,
            options,
        );
        self.client = Some(client);
        self.host_client = Some(host_client);
        self.wait_for_session_ready(expected_mode, expected_tile_cache_l2, true);
    }
    pub fn reconnect_client_on_same_host(&mut self, options: ClientOptions) {
        assert!(
            self.client.is_none(),
            "disconnect_client() must be called before reconnect_client_on_same_host().",
        );
        let expected_mode = options.compression_mode;
        let expected_tile_cache_l2 = options.tile_cache_l2.clamped();
        let endpoint = self.endpoint.clone();

        let (client, host_client) = WprscNode::connect_endpoint(
            &endpoint,
            self.allow_insecure_tcp,
            &mut self.host,
            options,
        );
        self.client = Some(client);
        self.host_client = Some(host_client);
        self.wait_for_session_ready(expected_mode, expected_tile_cache_l2, true);
    }
}

impl Drop for E2eHarness {
    fn drop(&mut self) {
        if !thread::panicking() {
            assert_eq!(
                self.host.protocol_oracle_error(),
                None,
                "MockHost live WaylandHostOracle recorded a fatal host protocol violation",
            );
        }
    }
}
