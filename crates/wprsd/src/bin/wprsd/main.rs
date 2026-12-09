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

use std::env;
use std::os::fd::RawFd;
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use bpaf::Parser;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::calloop::Interest;
use smithay::reexports::calloop::LoopHandle;
use smithay::reexports::calloop::Mode;
use smithay::reexports::calloop::PostAction;
use smithay::reexports::calloop::channel as calloop_channel;
use smithay::reexports::calloop::channel::Event;
use smithay::reexports::calloop::generic::Generic;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
use smithay::reexports::wayland_server::Display;
use smithay::wayland::socket::ListeningSocketSource;
use wprs_proto::args;
use wprs_proto::args::AdaptiveHybridConfig;
use wprs_proto::args::Config;
use wprs_proto::args::DmabufConfig;
use wprs_proto::args::DmabufMode;
use wprs_proto::args::FramerateSetting;
use wprs_proto::args::VideoModeConfig;
use wprs_proto::args::XwaylandBackend;
use wprs_proto::child_supervisor::ChildExitMonitor;
use wprs_proto::child_supervisor::SupervisedChild;
use wprs_proto::control_server;
use wprs_proto::prelude::*;
use wprs_proto::serialization::Serializer;
use wprs_proto::serialization::ServerOptions;
use wprs_proto::state_dir;
use wprs_proto::systemd;
use wprs_proto::systemd::InheritedSocketSource;
use wprs_proto::systemd::TerminationSignalSource;
#[cfg(feature = "quic")]
use wprs_proto::transport::MultiStreamListener;
#[cfg(not(feature = "quic"))]
use wprs_proto::transport::QUIC_FEATURE_REQUIRED_MSG;
use wprs_proto::transport::QuicEndpoint;
use wprs_proto::transport::ServerTransportListener;
use wprs_proto::transport::TransportEndpoint;
use wprs_proto::transport::TransportListener;
use wprs_proto::utils;
use wprsd::server;
use wprsd::server::ServerControlCommand;
use wprsd::server::WprsServerState;
use wprsd::server::smithay_handlers::ClientState;

fn xwayland_display() -> impl Parser<Option<u32>> {
    bpaf::long("xwayland-display")
        .argument::<u32>("NUM")
        .help("X11 display number for the XWayland backend (default 100, i.e., :100).")
        .optional()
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
        .help("Whether to prefer server-side decorations for applications which still use the org_kde_kwin_server_decoration_manager protocol. GTK is the only major user of that protocol and it ignores polite suggestions from the compositor about whether server-side or client-side decorations should be used, so have to configure this preference at wprsd startup. Once GTK moves to the xdg-decoration protocol, this can be removed and we can auto-detect the preference of the client compositor.")
        .optional()
}

wprs_proto::define_bin_config! {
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
        control_socket: PathBuf = args::default_control_socket_path("wprsd") => args::control_socket(),
        framerate: FramerateSetting = FramerateSetting::default() => args::framerate(),
        adaptive_hybrid: AdaptiveHybridConfig = AdaptiveHybridConfig::default() => bpaf::pure(None),
        video_mode: VideoModeConfig = VideoModeConfig::default() => args::video_mode(),
        xwayland: XwaylandBackend = XwaylandBackend::default() => args::xwayland(),
        xwayland_display: u32 = 100 => xwayland_display(),
        xwayland_path: Option<String> = None => xwayland_path(),
        xwayland_wayland_debug: bool = false => xwayland_wayland_debug(),
        xwayland_args: Vec<String> = Vec::new() => xwayland_args(),
        kde_server_side_decorations: bool = false => kde_server_side_decorations(),
        allow_force_disconnect: bool = true => args::allow_force_disconnect(),
        dmabuf: DmabufMode = DmabufMode::default() => args::dmabuf(),
        drm_render_node: Option<PathBuf> = None => args::drm_render_node(),
    }
}

#[instrument(skip(inherited_listener, display, state, event_loop), level = "debug")]
fn init_wayland_listener(
    wayland_display: &str,
    inherited_listener: Option<UnixListener>,
    mut display: Display<WprsServerState>,
    state: &mut WprsServerState,
    event_loop: &EventLoop<WprsServerState>,
) -> Result<()> {
    let writer = state.serializer.writer();
    let mut dh = display.handle();

    match inherited_listener {
        Some(listener) => {
            let listening_socket = InheritedSocketSource::new(listener).location(loc!())?;
            event_loop
                .handle()
                .insert_source(listening_socket, move |stream, _, _| {
                    if let Err(err) =
                        dh.insert_client(stream, Arc::new(ClientState::new(writer.clone())))
                    {
                        warn!("Failed to insert Wayland client from inherited socket: {err}");
                    }
                })
                .location(loc!())?;
        },
        None => {
            let listening_socket =
                ListeningSocketSource::with_name(wayland_display).location(loc!())?;
            event_loop
                .handle()
                .insert_source(listening_socket, move |stream, _, _| {
                    if let Err(err) =
                        dh.insert_client(stream, Arc::new(ClientState::new(writer.clone())))
                    {
                        warn!("Failed to insert Wayland client: {err}");
                    }
                })
                .location(loc!())?;
        },
    }

    event_loop
        .handle()
        .insert_source(
            Generic::new(
                display.backend().poll_fd().try_clone_to_owned().unwrap(),
                Interest::READ,
                Mode::Level,
            ),
            move |_, _, state| {
                display.dispatch_clients(state).unwrap();
                Ok(PostAction::Continue)
            },
        )
        .location(loc!())?;

    Ok(())
}

fn build_xwayland_command(config: &WprsdConfig) -> Option<Command> {
    let default_binary = config.xwayland.default_binary()?;
    let program = config.xwayland_path.as_deref().unwrap_or(default_binary);
    let mut cmd = Command::new(program);
    cmd.env("WAYLAND_DISPLAY", &config.wayland_display).env(
        "WAYLAND_DEBUG",
        if config.xwayland_wayland_debug {
            "1"
        } else {
            "0"
        },
    );
    match config.xwayland {
        XwaylandBackend::Disabled => unreachable!("default_binary returned Some"),
        XwaylandBackend::XwaylandXdgShell => {
            cmd.args(["--display", &config.xwayland_display.to_string()]);
        },
        XwaylandBackend::XwaylandSatellite => {
            cmd.arg(format!(":{}", config.xwayland_display));
        },
    }
    cmd.args(&config.xwayland_args);
    Some(cmd)
}

fn start_xwayland(
    config: &WprsdConfig,
    loop_handle: &LoopHandle<'static, WprsServerState>,
) -> Result<Option<ChildExitMonitor<'static, WprsServerState>>> {
    let Some(mut cmd) = build_xwayland_command(config) else {
        return Ok(None);
    };
    systemd::scrub_child_command_env(&mut cmd);
    let backend = config.xwayland;
    let xwayland_display = config.xwayland_display;
    let child = SupervisedChild::spawn(cmd).with_context(loc!(), || {
        format!("Failed executing {backend} on :{xwayland_display}.")
    })?;
    let pid = child.id();
    let monitor = ChildExitMonitor::register(child, loop_handle, move |status, state| {
        if status.success() {
            info!(
                pid,
                "XWayland backend {backend} on :{xwayland_display} exited cleanly with status {status}.",
            );
        } else {
            error!(
                pid,
                "XWayland backend {backend} on :{xwayland_display} exited with status {status}.",
            );
        }
        state.clear_xwayland_display();
    })
    .with_context(loc!(), || {
        format!("Failed registering exit monitor for {backend} on :{xwayland_display}.")
    })?;
    Ok(Some(monitor))
}

#[cfg(feature = "quic")]
fn resolve_server_quic_id(key_path: Option<&Path>) -> Result<String> {
    let resolved = match key_path {
        Some(path) => path.to_path_buf(),
        None => wprs_proto::quic::default_server_key_path().location(loc!())?,
    };
    wprs_proto::quic::load_or_create_endpoint_id(&resolved).location(loc!())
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
    let mut config =
        args::init_config_with_build_info::<WprsdConfig, OptionalWprsdConfig>(wprsd::build_info())
            .location(loc!())?;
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

    #[cfg(not(feature = "tracy"))]
    // SAFETY:
    // Operation: `systemd::take_systemd_env()`.
    // Contract from `take_systemd_env`: no other threads may exist or
    // concurrently access the process environment while systemd variables are
    // scrubbed via `std::env::remove_var`.
    // Evidence: `tracy` is disabled in this build (so no C++ constructor
    // threads exist), and `main()` has not yet spawned any threads.
    let systemd_env = unsafe { systemd::take_systemd_env() };
    #[cfg(feature = "tracy")]
    // `tracy-client-sys` spawns C++ background threads in `init_priority`
    // constructors before `main()` starts, so calling `env::remove_var` here
    // would race with Tracy's `getenv` calls; capture read-only and scrub child
    // environments explicitly in `start_xwayland`.
    let systemd_env = systemd::capture_systemd_env();

    let _log_guard = config.init_logging().location(loc!())?;
    utils::exit_on_thread_panic();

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
    let mut quic_bootstrap: Option<wprs_proto::quic::QuicBootstrapHandle> = None;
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
                    let quic_cfg = wprs_proto::quic::QuicServerConfig::load(
                        config.quic_key.as_deref(),
                        config.quic_authorized_clients.as_deref(),
                    )
                    .location(loc!())?;
                    let quic_listener =
                        wprs_proto::quic::QuicListener::bind(quic_ep, quic_cfg).location(loc!())?;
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
                let (listener, socket_guard) =
                    TransportListener::bind(&config.socket, config.allow_insecure_tcp)
                        .location(loc!())?;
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
            let quic_cfg = wprs_proto::quic::QuicServerConfig::load(
                config.quic_key.as_deref(),
                config.quic_authorized_clients.as_deref(),
            )
            .location(loc!())?;
            let quic_listener =
                wprs_proto::quic::QuicListener::bind(quic_ep, quic_cfg).location(loc!())?;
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
            let runtime_dir = env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);
            config.wayland_display = systemd::derive_wayland_display(
                wayland.bound_path.as_deref(),
                runtime_dir.as_deref(),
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
        config
            .xwayland
            .is_enabled()
            .then_some(config.xwayland_display),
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

    let control_socket_guard = control_server::start(&config.control_socket, move |input| {
        server::handle_wprsd_control_line(input, &control_tx, server::OPEN_URL_REQUEST_TIMEOUT)
    })
    .location(loc!())?;

    let xwayland = start_xwayland(&config, &event_loop.handle()).location(loc!())?;

    activation.notifier.notify_ready(systemd::STATUS_DETACHED);

    let run_result = event_loop
        .run(None, &mut state, move |state| {
            state.dh.flush_clients().unwrap();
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
