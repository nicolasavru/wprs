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
use std::path::PathBuf;
use std::process;
use std::sync::Arc;

use bpaf::Parser;
use calloop::RegistrationToken;
use smithay::reexports::calloop;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::calloop::Interest;
use smithay::reexports::calloop::Mode;
use smithay::reexports::calloop::PostAction;
use smithay::reexports::calloop::generic::Generic;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
use smithay::reexports::wayland_server::Display;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use xwayland_xdg_shell::args;
use xwayland_xdg_shell::args::Config;
#[cfg(not(feature = "tracy"))]
use xwayland_xdg_shell::compositor_utils;
use xwayland_xdg_shell::prelude::*;
use xwayland_xdg_shell::systemd;
use xwayland_xdg_shell::systemd::SystemdNotifier;
use xwayland_xdg_shell::systemd::TerminationSignalSource;
use xwayland_xdg_shell::time::BootTime;
use xwayland_xdg_shell::utils;
use xwayland_xdg_shell::xwayland_xdg_shell::WprsState;
use xwayland_xdg_shell::xwayland_xdg_shell::compositor::DecorationBehavior;
use xwayland_xdg_shell::xwayland_xdg_shell::compositor::XauthorityFile;
use xwayland_xdg_shell::xwayland_xdg_shell::compositor::XwaylandOptions;
use xwayland_xdg_shell::xwayland_xdg_shell::reconnect::OuterReconnectConfig;
use xwayland_xdg_shell::xwayland_xdg_shell::reconnect::connect_outer_wayland_path;
use xwayland_xdg_shell::xwayland_xdg_shell::reconnect::resolve_outer_wayland_socket_path;

fn outer_wayland_display() -> impl Parser<Option<Option<String>>> {
    bpaf::long("outer-wayland-display")
        .argument::<String>("DISPLAY")
        .help("Outer Wayland display socket name or path to connect to (defaults to $WAYLAND_DISPLAY).")
        .optional()
        .map(|display| display.map(Some))
}

fn display() -> impl Parser<Option<Option<u32>>> {
    bpaf::long("display")
        .argument::<u32>("NUM")
        .help("X11 display number to bind (defaults to automatic free display selection).")
        .optional()
        .map(|display| display.map(Some))
}

fn xauthority() -> impl Parser<Option<Option<PathBuf>>> {
    bpaf::long("xauthority")
        .argument::<PathBuf>("PATH")
        .help("Existing MIT-MAGIC-COOKIE-1 .Xauthority file to pass to Xwayland -auth.")
        .optional()
        .map(|path| path.map(Some))
}

fn listen_fds() -> impl Parser<Option<Vec<i32>>> {
    bpaf::long("listenfd")
        .argument::<i32>("FD")
        .help(
            "Inherited pre-bound X11 listening socket descriptor (repeatable; requires --display).",
        )
        .many()
        .map(|fds| (!fds.is_empty()).then_some(fds))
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

xwayland_xdg_shell::define_bin_config! {
    bin_name = "xwayland-xdg-shell",
    config = pub struct XwaylandXdgShellConfig,
    optional = pub struct OptionalXwaylandXdgShellConfig,
    common_vis = ,
    fields = {
        wayland_display: String = "xwayland-xdg-shell-0".to_string() => args::wayland_display(),
        outer_wayland_display: Option<String> = None => outer_wayland_display(),
        display: Option<u32> = None => display(),
        xauthority: Option<PathBuf> = None => xauthority(),
        #[serde(skip_serializing)]
        listen_fds: Vec<i32> = Vec::new() => listen_fds(),
        auto_reconnect: bool = false => args::auto_reconnect(),
        xwayland_wayland_debug: bool = false => xwayland_wayland_debug(),
        decoration_behavior: DecorationBehavior = DecorationBehavior::Auto => decoration_behavior(),
    }
}

fn init_wayland_listener(
    mut display: Display<WprsState>,
    event_loop: &EventLoop<WprsState>,
    registration_tokens: &mut Vec<RegistrationToken>,
) -> Result<()> {
    let token = event_loop
        .handle()
        .insert_source(
            Generic::new(
                display.backend().poll_fd().try_clone_to_owned().unwrap(),
                Interest::READ,
                Mode::Level,
            ),
            move |_, _, state| {
                if let Err(err) = utils::retry_eintr(|| display.dispatch_clients(state)) {
                    error!(?err, "Failed to dispatch inner Wayland clients.");
                }
                Ok(PostAction::Continue)
            },
        )
        .location(loc!())?;

    registration_tokens.push(token);

    Ok(())
}

#[allow(clippy::missing_panics_doc)]
pub fn main() -> Result<()> {
    let config = args::init_config::<XwaylandXdgShellConfig, OptionalXwaylandXdgShellConfig>()
        .location(loc!())?;

    let fallback_runtime_dir = utils::ensure_runtime_dir();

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
        let env = systemd::take_systemd_env();
        let xkb_res = match &fallback_runtime_dir {
            Ok(dir) => compositor_utils::prepare_fallback_xkb_config_root_if_needed(dir),
            Err(err) => Err(std::io::Error::new(err.kind(), err.to_string())),
        };
        (env, xkb_res)
    };
    #[cfg(feature = "tracy")]
    let systemd_env = systemd::capture_systemd_env();
    let notifier = SystemdNotifier::from_env(&systemd_env, process::id());

    let _log_guard = config.init_logging().location(loc!())?;
    utils::exit_on_thread_panic();
    utils::raise_nofile_soft_limit(utils::DEFAULT_NOFILE_SOFT_LIMIT);

    #[cfg(not(feature = "tracy"))]
    match xkb_fallback_result {
        Ok(true) => warn!(
            "System xkeyboard-config unavailable; activated built-in minimal XKB fallback until a client attaches.",
        ),
        Ok(false) => {},
        Err(err) => warn!("Failed to prepare minimal XKB fallback ruleset: {err}"),
    }

    let termination_signals = TerminationSignalSource::install().location(loc!())?;

    let env_wayland_display = env::var_os("WAYLAND_DISPLAY");
    let xdg_runtime_dir = env::var_os("XDG_RUNTIME_DIR")
        .filter(|dir| !dir.is_empty())
        .or_else(|| {
            fallback_runtime_dir
                .as_ref()
                .ok()
                .map(|dir| dir.as_os_str().to_os_string())
        });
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
    // Keep per-client Wayland buffers bounded at 256 KiB (matching `wprsd`).
    const DEFAULT_CLIENT_MAX_BUFFER_SIZE: usize = 256 * 1024;
    display
        .handle()
        .set_default_max_buffer_size(DEFAULT_CLIENT_MAX_BUFFER_SIZE);

    if !config.listen_fds.is_empty() && config.display.is_none() {
        bail!("--listenfd requires --display <NUM> to identify the pre-bound X11 display.");
    }

    let xauth = match &config.xauthority {
        Some(path) => XauthorityFile::from_existing(path.clone()).with_context(loc!(), || {
            format!("Failed to load Xauthority cookie file {}.", path.display())
        })?,
        None => {
            let xauth_dir = xdg_runtime_dir
                .as_ref()
                .map(PathBuf::from)
                .unwrap_or_else(env::temp_dir);
            XauthorityFile::create_in(&xauth_dir).with_context(loc!(), || {
                format!(
                    "Failed to create Xauthority cookie file in {}.",
                    xauth_dir.display()
                )
            })?
        },
    };
    let xwayland_options = XwaylandOptions {
        env: vec![(
            "WAYLAND_DEBUG",
            if config.xwayland_wayland_debug {
                "1"
            } else {
                "0"
            },
        )],
        display: config.display,
        listen_fds: config.listen_fds.clone(),
    };

    let mut state = WprsState::new_detached_with_xauth(
        display.handle(),
        event_loop.handle(),
        config.decoration_behavior,
        xwayland_options,
        Some(xauth),
    )
    .location(loc!())?;
    if !config.listen_fds.is_empty() {
        state.set_xwayland_exit_signal(event_loop.get_signal());
    }
    state.set_systemd_notifier(notifier.clone());
    state.start_portal_settings_watcher();

    init_wayland_listener(display, &event_loop, state.registration_tokens.as_mut())
        .location(loc!())?;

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
            if let Err(err) = utils::retry_eintr(|| state.dh.flush_clients()) {
                error!(?err, "Failed to flush inner Wayland clients.");
            }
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
