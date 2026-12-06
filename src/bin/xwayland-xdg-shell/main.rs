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
use std::ffi::OsString;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;

use bpaf::Parser;
use calloop::RegistrationToken;
use optional_struct::optional_struct;
use serde_derive::Deserialize;
use serde_derive::Serialize;
use smithay::reexports::calloop;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::calloop::Interest;
use smithay::reexports::calloop::Mode;
use smithay::reexports::calloop::PostAction;
use smithay::reexports::calloop::generic::Generic;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
use smithay::reexports::wayland_server::Display;
use smithay::wayland::socket::ListeningSocketSource;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use tracing::Level;
use wprs::args;
use wprs::args::Config;
use wprs::args::OptionalConfig;
use wprs::args::SerializableLevel;
use wprs::prelude::*;
use wprs::systemd;
use wprs::systemd::SystemdNotifier;
use wprs::systemd::TerminationSignalSource;
use wprs::time::BootTime;
use wprs::utils;
use wprs::xwayland_xdg_shell::WprsState;
use wprs::xwayland_xdg_shell::compositor::DecorationBehavior;
use wprs::xwayland_xdg_shell::compositor::XwaylandOptions;
use wprs::xwayland_xdg_shell::reconnect::OuterReconnectConfig;
use wprs::xwayland_xdg_shell::reconnect::connect_outer_wayland_path;
use wprs::xwayland_xdg_shell::reconnect::resolve_outer_wayland_socket_path;

#[optional_struct]
#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub struct XwaylandXdgShellConfig {
    // Skip serializing fields which aren't ever useful to put into a config
    // file.
    #[serde(skip_serializing)]
    print_default_config_and_exit: bool,
    #[serde(skip_serializing)]
    config_file: PathBuf,
    wayland_display: String,
    #[optional_wrap]
    outer_wayland_display: Option<String>,
    display: u32,
    auto_reconnect: bool,
    // Optional fields don't get wrapped unless we specify it ourselves
    #[optional_wrap]
    log_file: Option<PathBuf>,
    stderr_log_level: SerializableLevel,
    file_log_level: SerializableLevel,
    log_priv_data: bool,
    xwayland_wayland_debug: bool,
    decoration_behavior: DecorationBehavior,
}

impl Default for XwaylandXdgShellConfig {
    fn default() -> Self {
        Self {
            print_default_config_and_exit: false,
            config_file: args::default_config_file("xwayland-xdg-shell"),
            wayland_display: "xwayland-xdg-shell-0".to_string(),
            outer_wayland_display: None,
            display: 100,
            auto_reconnect: false,
            log_file: None,
            stderr_log_level: SerializableLevel(Level::INFO),
            file_log_level: SerializableLevel(Level::TRACE),
            log_priv_data: false,
            xwayland_wayland_debug: false,
            decoration_behavior: DecorationBehavior::Auto,
        }
    }
}

impl Config for XwaylandXdgShellConfig {
    fn config_file(&self) -> PathBuf {
        self.config_file.clone()
    }
}

fn outer_wayland_display() -> impl Parser<Option<Option<String>>> {
    bpaf::long("outer-wayland-display")
        .argument::<String>("DISPLAY")
        .help("Outer Wayland display socket name or path to connect to (defaults to $WAYLAND_DISPLAY).")
        .optional()
        .map(|display| display.map(Some))
}

fn display() -> impl Parser<Option<u32>> {
    bpaf::long("display").argument::<u32>("NUM").optional()
}

fn xwayland_wayland_debug() -> impl Parser<Option<bool>> {
    bpaf::long("xwayland-wayland-debug")
        .argument::<bool>("BOOL")
        .optional()
}

fn decoration_behavior() -> impl Parser<Option<DecorationBehavior>> {
    bpaf::long("decoration-behavior")
        .argument::<String>("Auto|AlwaysEnabled|AlwaysDisabled")
        .parse(|s| ron::from_str(&s))
        .optional()
}

impl OptionalXwaylandXdgShellConfig {
    fn args_parser() -> impl Parser<Self> {
        let print_default_config_and_exit = args::print_default_config_and_exit();
        let config_file = args::config_file();
        let wayland_display = args::wayland_display();
        let outer_wayland_display = outer_wayland_display();
        let display = display();
        let auto_reconnect = args::auto_reconnect();
        let log_file = args::log_file();
        let stderr_log_level = args::stderr_log_level();
        let file_log_level = args::file_log_level();
        let log_priv_data = args::log_priv_data();
        let xwayland_wayland_debug = xwayland_wayland_debug();
        let decoration_behavior = decoration_behavior();
        bpaf::construct!(Self {
            print_default_config_and_exit,
            config_file,
            wayland_display,
            outer_wayland_display,
            display,
            auto_reconnect,
            log_file,
            stderr_log_level,
            file_log_level,
            log_priv_data,
            xwayland_wayland_debug,
            decoration_behavior,
        })
    }
}

impl OptionalConfig<XwaylandXdgShellConfig> for OptionalXwaylandXdgShellConfig {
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

fn init_wayland_listener(
    wayland_display: &str,
    mut display: Display<WprsState>,
    event_loop: &EventLoop<WprsState>,
    registration_tokens: &mut Vec<RegistrationToken>,
) -> Result<OsString> {
    let listening_socket = ListeningSocketSource::with_name(wayland_display).location(loc!())?;
    let socket_name = listening_socket.socket_name().to_os_string();

    let token = event_loop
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

    registration_tokens.push(token);

    Ok(socket_name)
}

#[allow(clippy::missing_panics_doc)]
pub fn main() -> Result<()> {
    let config = args::init_config::<XwaylandXdgShellConfig, OptionalXwaylandXdgShellConfig>();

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
    let systemd_env = systemd::capture_systemd_env();
    let notifier = SystemdNotifier::from_env(&systemd_env, process::id());

    args::set_log_priv_data(config.log_priv_data);
    utils::configure_tracing(
        config.stderr_log_level.0,
        config.log_file,
        config.file_log_level.0,
    )
    .location(loc!())?;
    utils::exit_on_thread_panic();

    let termination_signals = TerminationSignalSource::install().location(loc!())?;

    let env_wayland_display = env::var_os("WAYLAND_DISPLAY");
    let xdg_runtime_dir = env::var_os("XDG_RUNTIME_DIR");
    let use_wayland_socket_fd = !config.auto_reconnect
        && config.outer_wayland_display.is_none()
        && env::var_os("WAYLAND_SOCKET").is_some();

    let (initial_outer, reconnect_config) = if config.auto_reconnect {
        let socket_path = resolve_outer_wayland_socket_path(
            config.outer_wayland_display.as_deref(),
            env_wayland_display.as_deref(),
            xdg_runtime_dir.as_deref(),
        )
        .location(loc!())?;
        (
            None,
            OuterReconnectConfig::for_socket_path(socket_path, true),
        )
    } else if use_wayland_socket_fd {
        let conn = Connection::connect_to_env().location(loc!())?;
        let (globals, event_queue) = registry_queue_init(&conn).location(loc!())?;
        let non_reconnectable = OuterReconnectConfig::new(
            Arc::new(|| bail!("WAYLAND_SOCKET connections cannot be reconnected.")),
            "WAYLAND_SOCKET",
            false,
        );
        (Some((conn, globals, event_queue)), non_reconnectable)
    } else {
        let socket_path = resolve_outer_wayland_socket_path(
            config.outer_wayland_display.as_deref(),
            env_wayland_display.as_deref(),
            xdg_runtime_dir.as_deref(),
        )
        .location(loc!())?;
        let connected = connect_outer_wayland_path(&socket_path).location(loc!())?;
        (
            Some(connected),
            OuterReconnectConfig::for_socket_path(socket_path, false),
        )
    };

    let mut event_loop = EventLoop::try_new().location(loc!())?;
    let display: Display<WprsState> = Display::new().location(loc!())?;

    let xwayland_options = XwaylandOptions {
        env: vec![(
            "WAYLAND_DEBUG",
            if config.xwayland_wayland_debug {
                "1"
            } else {
                "0"
            },
        )],
        display: Some(config.display),
    };

    let mut state = WprsState::new_detached(
        display.handle(),
        event_loop.handle(),
        config.decoration_behavior,
        xwayland_options,
    );
    state.set_systemd_notifier(notifier.clone());

    init_wayland_listener(
        &config.wayland_display,
        display,
        &event_loop,
        state.registration_tokens.as_mut(),
    )
    .location(loc!())?;

    let seat = &mut state.compositor_state.seat;
    // TODO: do this in WprsState::new;
    let _keyboard = seat
        .add_keyboard(Default::default(), 200, 200)
        .location(loc!())?;
    let _pointer = seat.add_pointer();

    let stop_signal = event_loop.get_signal();
    let stop_notifier = notifier.clone();
    let term_token = event_loop
        .handle()
        .insert_source(
            termination_signals,
            move |signal, _metadata, state: &mut WprsState| {
                info!(
                    ?signal,
                    "Received termination signal; shutting down xwayland-xdg-shell."
                );
                stop_notifier.notify_stopping();
                state.stop_for_shutdown();
                stop_signal.stop();
            },
        )
        .location(loc!())?;
    state.registration_tokens.push(term_token);

    if let Some(interval) = notifier.watchdog_interval() {
        let watchdog_token = event_loop
            .handle()
            .insert_source(Timer::from_duration(interval), move |_, _, _| {
                notifier.notify_watchdog();
                TimeoutAction::ToDuration(interval)
            })
            .map_err(|err| anyhow!("{err}"))
            .location(loc!())?;
        state.registration_tokens.push(watchdog_token);
        info!(?interval, "Registered systemd watchdog keepalive timer.");
    }

    match initial_outer {
        Some((conn, globals, event_queue)) => {
            state
                .start_outer_wayland_connected(
                    conn,
                    globals,
                    event_queue,
                    reconnect_config,
                    Some(event_loop.get_signal()),
                    BootTime::now(),
                )
                .location(loc!())?;
        },
        None => {
            state.start_outer_wayland_reconnect(reconnect_config, Some(event_loop.get_signal()));
        },
    }

    event_loop
        .run(None, &mut state, move |state| {
            state.dh.flush_clients().unwrap();
        })
        .context(loc!(), "Error starting event loop.")?;

    let terminal_error = state.take_outer_terminal_error();
    drop(state);
    drop(event_loop);

    if let Some(err) = terminal_error {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
