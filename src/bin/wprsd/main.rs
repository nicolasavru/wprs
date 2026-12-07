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
use std::fs;
use std::os::fd::RawFd;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::Mutex;
use std::thread;

use bpaf::Parser;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::calloop::Interest;
use smithay::reexports::calloop::Mode;
use smithay::reexports::calloop::PostAction;
use smithay::reexports::calloop::channel::Event;
use smithay::reexports::calloop::generic::Generic;
use smithay::reexports::calloop::ping::make_ping;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::wayland::socket::ListeningSocketSource;
use wprs::args;
use wprs::args::AdaptiveHybridConfig;
use wprs::args::Config;
use wprs::args::ContentTypeRule;
use wprs::args::DmabufConfig;
use wprs::args::DmabufMode;
use wprs::args::FramerateSetting;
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
        .help("Whether to prefer server-side decorations for legacy clients using org_kde_kwin_server_decoration_manager. Clamped to client-side when the connected host lacks zxdg_decoration_manager_v1.")
        .optional()
}

wprs::define_bin_config! {
    bin_name = "wprsd",
    config = pub struct WprsdConfig,
    optional = pub struct OptionalWprsdConfig,
    common_vis = ,
    fields = {
        wayland_display: String = "wprs-0".to_string() => args::wayland_display(),
        #[serde(skip_serializing)]
        wayland_fd: Option<RawFd> = None => args::wayland_fd(),
        socket: PathBuf = args::default_socket_path() => args::socket(),
        framerate: FramerateSetting = FramerateSetting::default() => args::framerate(),
        adaptive_hybrid: AdaptiveHybridConfig = AdaptiveHybridConfig::default() => bpaf::pure(None),
        video_mode: VideoModeConfig = VideoModeConfig::default() => args::video_mode(),
        content_type_rules: Vec<ContentTypeRule> = Vec::new() => args::content_type_rules(),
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
            let listening_socket =
                ListeningSocketSource::with_name(wayland_display).location(loc!())?;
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
    let xwayland_display = config.xwayland_display;
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|err| panic!("Failed executing {backend} on :{xwayland_display}: {err}"));

    thread::spawn(move || {
        let status = child.wait().unwrap_or_else(|err| {
            panic!("Failed waiting for {backend} on :{xwayland_display}: {err}")
        });
        if !status.success() {
            error!(
                "XWayland backend {backend} on :{xwayland_display} exited with status {status}."
            );
        }
    });
}

#[allow(clippy::missing_panics_doc)]
pub fn main() -> Result<()> {
    let mut config = args::init_config::<WprsdConfig, OptionalWprsdConfig>().location(loc!())?;
    if !config.content_type_rules.is_empty() {
        let mut merged = config.content_type_rules.clone();
        merged.append(&mut config.video_mode.content_type_rules);
        config.video_mode.content_type_rules = merged;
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
            if let Err(err) = utils::retry_eintr(|| state.dh.flush_clients()) {
                error!(?err, "Failed to flush Wayland clients.");
            }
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
