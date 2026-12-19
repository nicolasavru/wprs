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

use std::cell::RefCell;
use std::env;
use std::io;
use std::os::fd::RawFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
#[cfg(test)]
use std::process::Command;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use bpaf::Parser;
use smithay::reexports::calloop;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::calloop::EventSource;
use smithay::reexports::calloop::Interest;
use smithay::reexports::calloop::LoopHandle;
use smithay::reexports::calloop::Mode;
use smithay::reexports::calloop::Poll;
use smithay::reexports::calloop::PostAction;
use smithay::reexports::calloop::Readiness;
use smithay::reexports::calloop::Token;
use smithay::reexports::calloop::TokenFactory;
use smithay::reexports::calloop::channel as calloop_channel;
use smithay::reexports::calloop::channel::Event;
use smithay::reexports::calloop::generic::Generic;
use smithay::reexports::calloop::ping::make_ping;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::ListeningSocket;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use wprs_protocol::args;
use wprs_protocol::args::AdaptiveHybridConfig;
use wprs_protocol::args::Config;
use wprs_protocol::args::ContentTypeRule;
use wprs_protocol::args::DmabufConfig;
use wprs_protocol::args::DmabufMode;
use wprs_protocol::args::FramerateSetting;
use wprs_protocol::args::VideoModeConfig;
use wprs_protocol::args::XwaylandBackend;
use wprs_protocol::control_server;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::ServerOptions;
use wprs_protocol::state_dir;
use wprs_protocol::systemd;
use wprs_protocol::systemd::InheritedSocketSource;
use wprs_protocol::systemd::TerminationSignalSource;
#[cfg(feature = "quic")]
use wprs_protocol::transport::MultiStreamListener;
#[cfg(not(feature = "quic"))]
use wprs_protocol::transport::QUIC_FEATURE_REQUIRED_MSG;
use wprs_protocol::transport::QuicEndpoint;
use wprs_protocol::transport::ServerTransportListener;
use wprs_protocol::transport::TransportBindOptions;
use wprs_protocol::transport::TransportEndpoint;
use wprs_protocol::transport::TransportListener;
use wprs_protocol::utils;
#[cfg(not(feature = "tracy"))]
use wprsd::compositor_utils;
use wprsd::server;
use wprsd::server::ServerControlCommand;
use wprsd::server::WprsServerState;
use wprsd::server::smithay_handlers::ClientState;
use wprsd::xwayland_listen::LazyXwaylandSupervisor;
use wprsd::xwayland_listen::PreboundX11Display;
use wprsd::xwayland_listen::WprsdXauthorityFile;
use wprsd::xwayland_listen::XwaylandLaunchSpec;
#[cfg(test)]
use wprsd::xwayland_listen::build_xwayland_command;
use wprsd::xwayland_listen::resolve_executable_path;
use wprsd::xwayland_listen::resolve_xwayland_program;

fn xwayland_display() -> impl Parser<Option<Option<u32>>> {
    bpaf::long("xwayland-display")
        .argument::<u32>("NUM")
        .help("X11 display number for the XWayland backend (defaults to automatic free display selection).")
        .optional()
        .map(|display| display.map(Some))
}

fn xwayland_path() -> impl Parser<Option<Option<String>>> {
    bpaf::long("xwayland-path")
        .argument::<String>("PATH")
        .help("Override the XWayland backend executable path.")
        .optional()
        .map(|path| path.map(Some))
}

fn xwayland_wayland_debug() -> impl Parser<Option<bool>> {
    bpaf::long("xwayland-wayland-debug")
        .argument::<bool>("BOOL")
        .optional()
}

fn xwayland_args() -> impl Parser<Option<Vec<String>>> {
    bpaf::long("xwayland-args")
        .argument::<String>("ARG1,ARG2,...,ARGN")
        .map(|s| s.split(',').map(str::to_string).collect::<Vec<_>>())
        .many()
        .map(|nested| (!nested.is_empty()).then(|| nested.into_iter().flatten().collect()))
}

fn kde_server_side_decorations() -> impl Parser<Option<bool>> {
    bpaf::long("kde-server-side-decorations")
        .argument::<bool>("BOOL")
        .help("Whether to prefer server-side decorations for legacy clients using org_kde_kwin_server_decoration_manager. Clamped to client-side when the connected host lacks zxdg_decoration_manager_v1.")
        .optional()
}

wprs_protocol::define_bin_config! {
    bin_name = "wprsd",
    config = pub struct WprsdConfig,
    optional = pub struct OptionalWprsdConfig,
    common_vis = ,
    fields = {
        wayland_display: String = "wprs-0".to_string() => args::wayland_display(),
        #[serde(skip_serializing)]
        wayland_fd: Option<RawFd> = None => args::wayland_fd(),
        socket: TransportEndpoint = args::default_socket_endpoint() => args::socket(),
        #[serde(skip_serializing)]
        print_quic_id: bool = false => args::print_quic_id(),
        quic_listen: Option<QuicEndpoint> = None => args::quic_listen(),
        quic_key: Option<PathBuf> = None => args::quic_key(),
        quic_authorized_clients: Option<PathBuf> = None => args::quic_authorized_clients(),
        allow_insecure_tcp: bool = false => args::allow_insecure_tcp(),
        tcp_bbr: bool = false => args::tcp_bbr(),
        vsock_allowed_cids: Vec<u32> = Vec::new() => args::vsock_allowed_cids(),
        control_socket: PathBuf = args::default_control_socket_path("wprsd") => args::control_socket(),
        framerate: FramerateSetting = FramerateSetting::default() => args::framerate(),
        adaptive_hybrid: AdaptiveHybridConfig = AdaptiveHybridConfig::default() => bpaf::pure(None),
        video_mode: VideoModeConfig = VideoModeConfig::default() => args::video_mode(),
        content_type_rules: Vec<ContentTypeRule> = Vec::new() => args::content_type_rules(),
        xwayland: XwaylandBackend = XwaylandBackend::default() => args::xwayland(),
        xwayland_display: Option<u32> = None => xwayland_display(),
        xwayland_path: Option<String> = None => xwayland_path(),
        xwayland_wayland_debug: bool = false => xwayland_wayland_debug(),
        xwayland_args: Vec<String> = Vec::new() => xwayland_args(),
        kde_server_side_decorations: bool = false => kde_server_side_decorations(),
        allow_force_disconnect: bool = true => args::allow_force_disconnect(),
        dmabuf: DmabufMode = DmabufMode::default() => args::dmabuf(),
        drm_render_node: Option<PathBuf> = None => args::drm_render_node(),
    }
}

/// Calloop [`EventSource`] wrapping [`ListeningSocket::bind_absolute`] so
/// `wprsd` can bind its Wayland socket inside a verified fallback runtime
/// directory even when `XDG_RUNTIME_DIR` is unset.
struct WaylandListeningSocketSource {
    socket: Generic<ListeningSocket>,
}

impl WaylandListeningSocketSource {
    fn bind(runtime_dir: &Path, wayland_display: &str) -> Result<Self> {
        let display_path = Path::new(wayland_display);
        let socket_path = if display_path.is_absolute() {
            display_path.to_path_buf()
        } else {
            runtime_dir.join(display_path)
        };
        let socket =
            ListeningSocket::bind_absolute(socket_path.clone()).with_context(loc!(), || {
                format!(
                    "Failed to bind Wayland listening socket at {}.",
                    socket_path.display(),
                )
            })?;
        info!(path = %socket_path.display(), "Created Wayland listening socket.");
        Ok(Self {
            socket: Generic::new(socket, Interest::READ, Mode::Level),
        })
    }
}

impl EventSource for WaylandListeningSocketSource {
    type Event = UnixStream;
    type Metadata = ();
    type Ret = ();
    type Error = io::Error;

    fn process_events<F>(
        &mut self,
        readiness: Readiness,
        token: Token,
        mut callback: F,
    ) -> io::Result<PostAction>
    where
        F: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        self.socket.process_events(readiness, token, |_, socket| {
            while let Some(client) = socket.accept()? {
                callback(client, &mut ());
            }
            Ok(PostAction::Continue)
        })
    }

    fn register(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.socket.register(poll, token_factory)
    }

    fn reregister(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.socket.reregister(poll, token_factory)
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        self.socket.unregister(poll)
    }
}

#[instrument(skip(inherited_listener, display, state, event_loop), level = "debug")]
fn init_wayland_listener(
    runtime_dir: &Path,
    wayland_display: &str,
    inherited_listener: Option<UnixListener>,
    mut display: Display<WprsServerState>,
    state: &mut WprsServerState,
    event_loop: &EventLoop<WprsServerState>,
) -> Result<()> {
    let writer = state.serializer.writer();
    let mut dh = display.handle();
    let poll_fd = display.backend().poll_fd().try_clone_to_owned().unwrap();
    let display = Rc::new(RefCell::new(display));
    let dead_clients: Arc<Mutex<Vec<BackendClientId>>> = Arc::new(Mutex::new(Vec::new()));
    let (dead_ping, dead_ping_source) = make_ping().location(loc!())?;
    let dead_clients_listener = dead_clients.clone();

    match inherited_listener {
        Some(listener) => {
            let listening_socket = InheritedSocketSource::new(listener).location(loc!())?;
            event_loop
                .handle()
                .insert_source(listening_socket, move |stream, _, _| {
                    let client_state = Arc::new(ClientState::new_with_dead_client_queue(
                        writer.clone(),
                        dead_clients_listener.clone(),
                        dead_ping.clone(),
                    ));
                    if let Err(err) = dh.insert_client(stream, client_state) {
                        warn!("Failed to insert Wayland client from inherited socket: {err}");
                    }
                })
                .location(loc!())?;
        },
        None => {
            let listening_socket = WaylandListeningSocketSource::bind(runtime_dir, wayland_display)
                .location(loc!())?;
            event_loop
                .handle()
                .insert_source(listening_socket, move |stream, _, _| {
                    let client_state = Arc::new(ClientState::new_with_dead_client_queue(
                        writer.clone(),
                        dead_clients_listener.clone(),
                        dead_ping.clone(),
                    ));
                    if let Err(err) = dh.insert_client(stream, client_state) {
                        warn!("Failed to insert Wayland client: {err}");
                    }
                })
                .location(loc!())?;
        },
    }

    let display_dispatch = display.clone();
    event_loop
        .handle()
        .insert_source(
            Generic::new(poll_fd, Interest::READ, Mode::Level),
            move |_, _, state| {
                if let Err(err) =
                    utils::retry_eintr(|| display_dispatch.borrow_mut().dispatch_clients(state))
                {
                    error!(?err, "Failed to dispatch Wayland clients.");
                }
                state.reconcile_destroyed_subsurfaces();
                Ok(PostAction::Continue)
            },
        )
        .location(loc!())?;

    // Run `dispatch_single_client` for clients disconnected/killed outside
    // `dispatch_clients` so `wayland-backend` executes `State::cleanup()`
    // promptly instead of waiting for another readable client event.
    event_loop
        .handle()
        .insert_source(dead_ping_source, move |_, _, state| {
            let pending: Vec<BackendClientId> = std::mem::take(&mut *dead_clients.lock().unwrap());
            let mut display = display.borrow_mut();
            let backend = display.backend();
            for client_id in pending {
                let _ =
                    utils::retry_eintr(|| backend.dispatch_single_client(state, client_id.clone()));
            }
        })
        .location(loc!())?;

    Ok(())
}

#[cfg(test)]
fn build_xwayland_command_with_exe(
    config: &WprsdConfig,
    runtime_dir: &Path,
    current_exe: Option<&Path>,
    display_number: u32,
    listen_fds: &[i32],
    xauthority: Option<&Path>,
) -> Option<Command> {
    let default_binary = config.xwayland.default_binary()?;
    let program =
        resolve_xwayland_program(config.xwayland_path.as_deref(), default_binary, current_exe);
    let spec = XwaylandLaunchSpec {
        backend: config.xwayland,
        program,
        runtime_dir: runtime_dir.to_path_buf(),
        wayland_display: config.wayland_display.clone(),
        wayland_debug: config.xwayland_wayland_debug,
        extra_args: config.xwayland_args.clone(),
    };
    Some(build_xwayland_command(
        &spec,
        display_number,
        listen_fds,
        xauthority,
    ))
}

fn should_degrade_xwayland_spawn_error(xwayland_explicit: bool, err: &io::Error) -> bool {
    !xwayland_explicit && err.kind() == io::ErrorKind::NotFound
}

fn inspect_xwayland_program(program: &Path) -> io::Result<PathBuf> {
    if let Some(resolved) = resolve_executable_path(program) {
        return Ok(resolved);
    }
    if program.components().count() > 1
        && let Ok(meta) = std::fs::metadata(program)
    {
        if meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("XWayland binary {} is not executable.", program.display()),
            ));
        }
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("XWayland path {} is not a file.", program.display()),
        ));
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("XWayland binary {} not found.", program.display()),
    ))
}

fn start_xwayland(
    config: &WprsdConfig,
    runtime_dir: &Path,
    xwayland_explicit: bool,
    state: &mut WprsServerState,
    loop_handle: &LoopHandle<'static, WprsServerState>,
) -> Result<Option<LazyXwaylandSupervisor<WprsServerState>>> {
    let Some(default_binary) = config.xwayland.default_binary() else {
        state.clear_xwayland_display();
        return Ok(None);
    };
    let backend = config.xwayland;
    let candidate_program = resolve_xwayland_program(
        config.xwayland_path.as_deref(),
        default_binary,
        env::current_exe().ok().as_deref(),
    );
    let resolved_program = match inspect_xwayland_program(&candidate_program) {
        Ok(program) => program,
        Err(err) if should_degrade_xwayland_spawn_error(xwayland_explicit, &err) => {
            warn!(
                program = %candidate_program.display(),
                "XWayland backend {backend} not found; running Wayland-only (pass --xwayland=disabled to silence).",
            );
            state.clear_xwayland_display();
            return Ok(None);
        },
        Err(err) => {
            return Err(err).with_context(loc!(), || {
                format!(
                    "Failed locating XWayland backend {backend} ({}).",
                    candidate_program.display(),
                )
            });
        },
    };

    let bound_display =
        PreboundX11Display::bind(config.xwayland_display).with_context(loc!(), || match config
            .xwayland_display
        {
            Some(dpy) => format!("Failed to pre-bind X11 display :{dpy} for {backend}."),
            None => format!("Failed to pre-bind a free dynamic X11 display for {backend}."),
        })?;
    let display_number = bound_display.display_number();
    let xauthority = match backend {
        XwaylandBackend::XwaylandXdgShell => Some(
            WprsdXauthorityFile::create_in(runtime_dir).with_context(loc!(), || {
                format!(
                    "Failed creating Xauthority file for {backend} in {}.",
                    runtime_dir.display(),
                )
            })?,
        ),
        XwaylandBackend::XwaylandSatellite | XwaylandBackend::Disabled => None,
    };
    let xauth_str = xauthority
        .as_ref()
        .map(|auth| auth.path().to_string_lossy().into_owned());

    let spec = XwaylandLaunchSpec {
        backend,
        program: resolved_program,
        runtime_dir: runtime_dir.to_path_buf(),
        wayland_display: config.wayland_display.clone(),
        wayland_debug: config.xwayland_wayland_debug,
        extra_args: config.xwayland_args.clone(),
    };
    let supervisor =
        LazyXwaylandSupervisor::start(spec, bound_display, xauthority, loop_handle.clone())
            .with_context(loc!(), || {
                format!(
                    "Failed registering lazy XWayland listener for {backend} on :{display_number}."
                )
            })?;
    state.set_xwayland_session(Some(display_number), xauth_str.clone());
    info!(
        display = %format!(":{display_number}"),
        backend = %backend,
        xauthority = ?xauth_str,
        "Pre-bound X11 display for lazy on-demand XWayland activation.",
    );
    Ok(Some(supervisor))
}

#[cfg(feature = "quic")]
fn resolve_server_quic_id(key_path: Option<&Path>) -> Result<String> {
    let resolved = match key_path {
        Some(path) => path.to_path_buf(),
        None => wprs_protocol::quic::default_server_key_path().location(loc!())?,
    };
    wprs_protocol::quic::load_or_create_endpoint_id(&resolved).location(loc!())
}

#[cfg(not(feature = "quic"))]
fn resolve_server_quic_id(_key_path: Option<&Path>) -> Result<String> {
    bail!("{QUIC_FEATURE_REQUIRED_MSG}");
}

fn validate_optional_path(name: &str, path: Option<&Path>) -> Result<()> {
    let Some(path) = path else {
        return Ok(());
    };
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.is_empty() || bytes.contains(&0) || path.to_str().is_some_and(|s| s.trim().is_empty())
    {
        bail!("Invalid {name}: expected a non-empty file path without NUL bytes.");
    }
    Ok(())
}

#[allow(clippy::missing_panics_doc)]
pub fn main() -> Result<()> {
    let (mut config, overrides) = args::init_config_with_overrides_and_build_info::<
        WprsdConfig,
        OptionalWprsdConfig,
    >(wprsd::build_info())
    .location(loc!())?;
    let xwayland_explicit = overrides.xwayland.is_some()
        || overrides.xwayland_path.is_some()
        || overrides.xwayland_display.is_some();
    if !config.content_type_rules.is_empty() {
        let mut merged = config.content_type_rules.clone();
        merged.append(&mut config.video_mode.content_type_rules);
        config.video_mode.content_type_rules = merged;
    }
    validate_optional_path("quic_key", config.quic_key.as_deref()).location(loc!())?;
    validate_optional_path(
        "quic_authorized_clients",
        config.quic_authorized_clients.as_deref(),
    )
    .location(loc!())?;
    if config.print_quic_id {
        let id = resolve_server_quic_id(config.quic_key.as_deref()).location(loc!())?;
        println!("{id}");
        return Ok(());
    }
    if config.socket.is_quic() && config.quic_listen.is_some() {
        bail!(
            "Cannot set both --socket quic://... and --quic-listen quic://...; use --socket for QUIC-only mode or --quic-listen alongside a Unix/TCP/vsock --socket."
        );
    }
    #[cfg(not(feature = "quic"))]
    if config.socket.is_quic() || config.quic_listen.is_some() {
        bail!("{QUIC_FEATURE_REQUIRED_MSG}");
    }
    config.adaptive_hybrid.validate().location(loc!())?;
    config.video_mode.validate().location(loc!())?;

    let runtime_dir = state_dir::ensure_runtime_dir().location(loc!())?;

    #[cfg(not(feature = "tracy"))]
    // SAFETY:
    // Operation: `systemd::take_systemd_env()` and
    // `compositor_utils::prepare_fallback_xkb_config_root_if_needed`.
    // Contract from both helpers: no other threads may exist or concurrently
    // access the process environment while variables are removed or set via
    // `std::env::remove_var` / `std::env::set_var`.
    // Evidence: `tracy` is disabled in this build (so no C++ constructor
    // threads exist), and `main()` has not yet spawned any threads.
    let (systemd_env, xkb_fallback_result) = unsafe {
        (
            systemd::take_systemd_env(),
            compositor_utils::prepare_fallback_xkb_config_root_if_needed(&runtime_dir),
        )
    };
    #[cfg(feature = "tracy")]
    // `tracy-client-sys` spawns C++ background threads in `init_priority`
    // constructors before `main()` starts, so calling `env::remove_var` or
    // `env::set_var` here would race with Tracy's `getenv` calls; capture
    // read-only and scrub child environments explicitly in `start_xwayland`.
    let systemd_env = systemd::capture_systemd_env();

    let _log_guard = config.init_logging().location(loc!())?;
    utils::exit_on_thread_panic();
    utils::raise_nofile_soft_limit(utils::DEFAULT_NOFILE_SOFT_LIMIT);

    #[cfg(not(feature = "tracy"))]
    match xkb_fallback_result {
        Ok(true) => warn!(
            path = %runtime_dir.join("xkb-fallback").display(),
            "System xkeyboard-config unavailable; activated built-in minimal XKB fallback until a client attaches.",
        ),
        Ok(false) => {},
        Err(err) => warn!("Failed to prepare minimal XKB fallback ruleset: {err}"),
    }

    let termination_signals = TerminationSignalSource::install().location(loc!())?;

    // SAFETY:
    // Operation: `systemd::activate_from_env(&systemd_env, config.wayland_fd)`.
    // Contract from `activate_from_env`: any inherited fds referenced by
    // `LISTEN_FDS` or `--wayland-fd` must not be owned or concurrently closed
    // by any other code in this process.
    // Evidence: `wprsd` has not adopted or exposed any inherited fds above;
    // ownership of any validated fds transfers exclusively into `activation`.
    let activation =
        unsafe { systemd::activate_from_env(&systemd_env, config.wayland_fd) }.location(loc!())?;

    let server_options = ServerOptions {
        allow_force_disconnect: config.allow_force_disconnect,
        ..ServerOptions::default()
    };
    let mut listeners: Vec<ServerTransportListener> = Vec::new();
    #[cfg(feature = "quic")]
    let mut quic_bootstrap: Option<wprs_protocol::quic::QuicBootstrapHandle> = None;
    let transport_socket_guard = match activation.transport_listener {
        Some(transport) => {
            info!(
                path = ?transport.bound_path,
                "Adopted socket-activated wprsd transport listener.",
            );
            listeners.push(ServerTransportListener::ByteStream(
                TransportListener::from_unix_listener(transport.listener),
            ));
            None
        },
        None => match &config.socket {
            TransportEndpoint::Quic(quic_ep) => {
                #[cfg(feature = "quic")]
                {
                    let quic_cfg = wprs_protocol::quic::QuicServerConfig::load(
                        config.quic_key.as_deref(),
                        config.quic_authorized_clients.as_deref(),
                    )
                    .location(loc!())?;
                    let quic_listener = wprs_protocol::quic::QuicListener::bind(quic_ep, quic_cfg)
                        .location(loc!())?;
                    let bound_endpoint = quic_listener
                        .local_endpoint()
                        .unwrap_or_else(|_| config.socket.clone());
                    info!(
                        endpoint = %bound_endpoint,
                        endpoint_id = %quic_listener.endpoint_id(),
                        "Listening for wprsc QUIC transport connections.",
                    );
                    quic_bootstrap = Some(quic_listener.bootstrap_handle());
                    listeners.push(ServerTransportListener::MultiStream(Box::new(
                        quic_listener,
                    )));
                    None
                }
                #[cfg(not(feature = "quic"))]
                {
                    let _ = quic_ep;
                    bail!("{QUIC_FEATURE_REQUIRED_MSG}");
                }
            },
            _ => {
                if let Some(unix_path) = config.socket.unix_path() {
                    state_dir::ensure_socket_parent_dir(unix_path, &runtime_dir)
                        .location(loc!())?;
                }
                let bind_options = TransportBindOptions {
                    allow_insecure_tcp: config.allow_insecure_tcp,
                    tcp_bbr: config.tcp_bbr,
                    vsock_allowed_cids: config.vsock_allowed_cids.clone(),
                };
                let (listener, socket_guard) =
                    TransportListener::bind(&config.socket, &bind_options).location(loc!())?;
                let bound_endpoint = listener
                    .local_endpoint()
                    .unwrap_or_else(|_| config.socket.clone());
                info!(
                    endpoint = %bound_endpoint,
                    "Listening for wprsc transport connections.",
                );
                listeners.push(ServerTransportListener::ByteStream(listener));
                socket_guard
            },
        },
    };
    if let Some(quic_ep) = &config.quic_listen {
        #[cfg(feature = "quic")]
        {
            let quic_cfg = wprs_protocol::quic::QuicServerConfig::load(
                config.quic_key.as_deref(),
                config.quic_authorized_clients.as_deref(),
            )
            .location(loc!())?;
            let quic_listener =
                wprs_protocol::quic::QuicListener::bind(quic_ep, quic_cfg).location(loc!())?;
            let bound_endpoint = quic_listener
                .local_endpoint()
                .unwrap_or_else(|_| TransportEndpoint::Quic(quic_ep.clone()));
            info!(
                endpoint = %bound_endpoint,
                endpoint_id = %quic_listener.endpoint_id(),
                "Listening for wprsc secondary QUIC transport connections.",
            );
            quic_bootstrap = Some(quic_listener.bootstrap_handle());
            listeners.push(ServerTransportListener::MultiStream(Box::new(
                quic_listener,
            )));
        }
        #[cfg(not(feature = "quic"))]
        {
            let _ = quic_ep;
            bail!("{QUIC_FEATURE_REQUIRED_MSG}");
        }
    }
    let mut listeners = listeners.into_iter();
    let primary_listener = listeners
        .next()
        .expect("wprsd always binds at least one transport listener");
    let extra_listeners: Vec<ServerTransportListener> = listeners.collect();
    let mut serializer = Serializer::new_server_from_server_listeners(
        primary_listener,
        extra_listeners,
        server_options,
    )
    .location(loc!())?;
    let reader = serializer.reader().location(loc!())?;

    let inherited_wayland_listener = match activation.wayland_listener {
        Some(wayland) => {
            config.wayland_display = systemd::derive_wayland_display(
                wayland.bound_path.as_deref(),
                Some(runtime_dir.as_path()),
                &config.wayland_display,
            );
            info!(
                path = ?wayland.bound_path,
                wayland_display = %config.wayland_display,
                "Adopted inherited Wayland display listener.",
            );
            Some(wayland.listener)
        },
        None => None,
    };

    let mut event_loop = EventLoop::try_new().location(loc!())?;
    let display: Display<WprsServerState> = Display::new().location(loc!())?;

    let initial_hz = config.framerate.resolve_base_hz(None);
    let frame_interval = FramerateSetting::frame_interval_for_hz(initial_hz);

    let mut state = WprsServerState::new_with_dmabuf(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        frame_interval,
        config.kde_server_side_decorations,
        state_dir::default_wprs_state_dir(),
        DmabufConfig {
            mode: config.dmabuf,
            drm_render_node: config.drm_render_node.clone(),
        },
    )
    .location(loc!())?;
    state.set_wayland_display(config.wayland_display.clone());
    state.set_xwayland_backend(config.xwayland);
    state.set_systemd_notifier(activation.notifier.clone());
    #[cfg(feature = "quic")]
    if let Some(handle) = quic_bootstrap {
        state.set_quic_bootstrap(handle);
    }
    state.set_framerate_setting(config.framerate);
    state
        .set_adaptive_hybrid_config(config.adaptive_hybrid.clone())
        .location(loc!())?;
    state
        .set_video_mode_config(config.video_mode.clone())
        .location(loc!())?;

    let stop_signal = event_loop.get_signal();
    let stop_notifier = activation.notifier.clone();
    event_loop
        .handle()
        .insert_source(termination_signals, move |signal, _metadata, _state| {
            info!(?signal, "Received termination signal; shutting down wprsd.",);
            stop_notifier.notify_stopping();
            stop_signal.stop();
        })
        .location(loc!())?;

    if let Some(interval) = activation.notifier.watchdog_interval() {
        let watchdog_notifier = activation.notifier.clone();
        event_loop
            .handle()
            .insert_source(Timer::from_duration(interval), move |_, _, _| {
                watchdog_notifier.notify_watchdog();
                TimeoutAction::ToDuration(interval)
            })
            .map_err(|err| anyhow!("{err}"))
            .location(loc!())?;
        info!(?interval, "Registered systemd watchdog keepalive timer.");
    }

    init_wayland_listener(
        &runtime_dir,
        &config.wayland_display,
        inherited_wayland_listener,
        display,
        &mut state,
        &event_loop,
    )
    .location(loc!())?;

    event_loop
        .handle()
        .insert_source(reader, |event, _metadata, state| {
            match event {
                Event::Msg((conn_id, msg)) => state.handle_event(conn_id, msg),
                Event::Closed => {
                    unreachable!("reader is an in-memory channel whose write end has the same lifetime as serializer: the lifetime of the program.")
                },
            }
        }).unwrap();

    let (control_tx, control_rx) = calloop_channel::channel::<ServerControlCommand>();
    event_loop
        .handle()
        .insert_source(control_rx, |event, _metadata, state| match event {
            Event::Msg(cmd) => state.handle_control_command(cmd),
            Event::Closed => {
                debug!("wprsd control command channel closed.");
            },
        })
        .map_err(|err| anyhow!("{err}"))
        .location(loc!())?;

    state_dir::ensure_socket_parent_dir(&config.control_socket, &runtime_dir).location(loc!())?;
    let control_socket_guard = control_server::start(&config.control_socket, move |input| {
        server::handle_wprsd_control_line(input, &control_tx, server::OPEN_URL_REQUEST_TIMEOUT)
    })
    .location(loc!())?;

    let xwayland = start_xwayland(
        &config,
        &runtime_dir,
        xwayland_explicit,
        &mut state,
        &event_loop.handle(),
    )
    .location(loc!())?;

    activation.notifier.notify_ready(systemd::STATUS_DETACHED);

    let run_result = event_loop
        .run(None, &mut state, move |state| {
            if let Err(err) = utils::retry_eintr(|| state.dh.flush_clients()) {
                error!(?err, "Failed to flush Wayland clients.");
            }
        })
        .location(loc!());

    const XWAYLAND_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(2);

    // Drop the calloop loop (owning the Wayland listener, display, pidfd
    // monitor, control channel, and reader channel) before tearing down
    // `WprsServerState`, shutting down XWayland, and unlinking our self-bound
    // control and transport sockets. `_log_guard` drops last at scope exit so
    // all shutdown logs flush.
    drop(event_loop);
    drop(state);
    if let Some(xwayland) = xwayland
        && let Err(err) = xwayland.shutdown(XWAYLAND_SHUTDOWN_TIMEOUT)
    {
        warn!("Failed shutting down XWayland backend cleanly: {err}");
    }
    drop(control_socket_guard);
    drop(transport_socket_guard);

    run_result
}

#[cfg(test)]
mod tests;
