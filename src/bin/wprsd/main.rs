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
use std::fs;
use std::os::fd::RawFd;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use bpaf::Parser;
use optional_struct::optional_struct;
use serde_derive::Deserialize;
use serde_derive::Serialize;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::calloop::Interest;
use smithay::reexports::calloop::Mode;
use smithay::reexports::calloop::PostAction;
use smithay::reexports::calloop::channel::Event;
use smithay::reexports::calloop::generic::Generic;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
use smithay::reexports::wayland_server::Display;
use smithay::wayland::socket::ListeningSocketSource;
use tracing::Level;
use wprs::args;
use wprs::args::AdaptiveHybridConfig;
use wprs::args::Config;
use wprs::args::FramerateSetting;
use wprs::args::OptionalConfig;
use wprs::args::SerializableLevel;
use wprs::args::VideoModeConfig;
use wprs::args::XwaylandBackend;
use wprs::prelude::*;
use wprs::serialization::Serializer;
use wprs::serialization::ServerOptions;
use wprs::server::WprsServerState;
use wprs::server::smithay_handlers::ClientState;
use wprs::state_dir;
use wprs::systemd;
use wprs::systemd::InheritedSocketSource;
use wprs::systemd::TerminationSignalSource;
use wprs::utils;

#[optional_struct]
#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub struct WprsdConfig {
    // Skip serializing fields which aren't ever useful to put into a config
    // file.
    #[serde(skip_serializing)]
    print_default_config_and_exit: bool,
    #[serde(skip_serializing)]
    config_file: PathBuf,
    wayland_display: String,
    #[serde(skip_serializing)]
    #[optional_wrap]
    wayland_fd: Option<RawFd>,
    socket: PathBuf,
    framerate: FramerateSetting,
    adaptive_hybrid: AdaptiveHybridConfig,
    video_mode: VideoModeConfig,
    // Optional fields don't get wrapped unless we specify it ourselves
    #[optional_wrap]
    log_file: Option<PathBuf>,
    stderr_log_level: SerializableLevel,
    file_log_level: SerializableLevel,
    log_priv_data: bool,
    xwayland: XwaylandBackend,
    xwayland_display: u32,
    #[optional_wrap]
    xwayland_path: Option<String>,
    xwayland_wayland_debug: bool,
    xwayland_args: Vec<String>,
    kde_server_side_decorations: bool,
    allow_force_disconnect: bool,
}

impl Default for WprsdConfig {
    fn default() -> Self {
        Self {
            print_default_config_and_exit: false,
            config_file: args::default_config_file("wprsd"),
            wayland_display: "wprs-0".to_string(),
            wayland_fd: None,
            socket: args::default_socket_path(),
            framerate: FramerateSetting::default(),
            adaptive_hybrid: AdaptiveHybridConfig::default(),
            video_mode: VideoModeConfig::default(),
            log_file: None,
            stderr_log_level: SerializableLevel(Level::INFO),
            file_log_level: SerializableLevel(Level::TRACE),
            log_priv_data: false,
            xwayland: XwaylandBackend::default(),
            xwayland_display: 100,
            xwayland_path: None,
            xwayland_wayland_debug: false,
            xwayland_args: Vec::new(),
            kde_server_side_decorations: false,
            allow_force_disconnect: true,
        }
    }
}

impl Config for WprsdConfig {
    fn config_file(&self) -> PathBuf {
        self.config_file.clone()
    }
}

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

impl OptionalWprsdConfig {
    fn args_parser() -> impl Parser<Self> {
        let print_default_config_and_exit = args::print_default_config_and_exit();
        let config_file = args::config_file();
        let wayland_display = args::wayland_display();
        let wayland_fd = args::wayland_fd();
        let socket = args::socket();
        let framerate = args::framerate();
        let adaptive_hybrid = bpaf::pure(None);
        let video_mode = args::video_mode();
        let log_file = args::log_file();
        let stderr_log_level = args::stderr_log_level();
        let file_log_level = args::file_log_level();
        let log_priv_data = args::log_priv_data();
        let xwayland = args::xwayland();
        let xwayland_display = xwayland_display();
        let xwayland_path = xwayland_path();
        let xwayland_wayland_debug = xwayland_wayland_debug();
        let xwayland_args = xwayland_args();
        let kde_server_side_decorations = kde_server_side_decorations();
        let allow_force_disconnect = args::allow_force_disconnect();
        bpaf::construct!(Self {
            print_default_config_and_exit,
            config_file,
            wayland_display,
            wayland_fd,
            socket,
            framerate,
            adaptive_hybrid,
            video_mode,
            log_file,
            stderr_log_level,
            file_log_level,
            log_priv_data,
            xwayland,
            xwayland_display,
            xwayland_path,
            xwayland_wayland_debug,
            xwayland_args,
            kde_server_side_decorations,
            allow_force_disconnect,
        })
    }
}

impl OptionalConfig<WprsdConfig> for OptionalWprsdConfig {
    fn parse_args() -> Self {
        Self::args_parser().to_options().run()
    }

    fn print_default_config_and_exit(&self) -> Option<bool> {
        self.print_default_config_and_exit
    }

    fn config_file(&self) -> Option<PathBuf> {
        self.config_file.clone()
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

fn start_xwayland(config: &WprsdConfig) {
    let Some(mut cmd) = build_xwayland_command(config) else {
        return;
    };
    systemd::scrub_child_command_env(&mut cmd);
    let backend = config.xwayland;
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|err| panic!("failed executing {backend}: {err}"));

    std::thread::spawn(move || {
        child
            .wait()
            .unwrap_or_else(|err| panic!("failed waiting {backend}: {err}"));
    });
}

#[allow(clippy::missing_panics_doc)]
pub fn main() -> Result<()> {
    let mut config = args::init_config::<WprsdConfig, OptionalWprsdConfig>();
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

    args::set_log_priv_data(config.log_priv_data);
    utils::configure_tracing(
        config.stderr_log_level.0,
        config.log_file.clone(),
        config.file_log_level.0,
    )
    .location(loc!())?;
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
    let mut serializer = match activation.transport_listener {
        Some(transport) => {
            info!(
                path = ?transport.bound_path,
                "Adopted socket-activated wprsd transport listener.",
            );
            Serializer::new_server_from_listener(transport.listener, server_options)
                .location(loc!())?
        },
        None => {
            fs::create_dir_all(config.socket.parent().location(loc!())?).location(loc!())?;
            Serializer::new_server_with_options(&config.socket, server_options).location(loc!())?
        },
    };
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

    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        config.xwayland.is_enabled(),
        frame_interval,
        config.kde_server_side_decorations,
        state_dir::default_wprs_state_dir(),
    );
    state.set_systemd_notifier(activation.notifier.clone());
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

    start_xwayland(&config);

    // TODO: do this in WprsServerState::new;
    let _keyboard = state
        .seat
        .add_keyboard(Default::default(), 200, 200)
        .location(loc!())?;
    let _pointer = state.seat.add_pointer();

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

    activation.notifier.notify_ready(systemd::STATUS_DETACHED);

    event_loop
        .run(None, &mut state, move |state| {
            state.dh.flush_clients().unwrap();
        })
        .location(loc!())?;

    // Drop the calloop loop (owning the Wayland listener, display, and reader
    // channel) before tearing down `WprsServerState` and its `Serializer`.
    drop(event_loop);
    drop(state);

    Ok(())
}

#[cfg(test)]
mod tests;
