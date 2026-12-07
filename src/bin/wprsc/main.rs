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
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

use bpaf::Parser;
use optional_struct::optional_struct;
use serde_derive::Deserialize;
use serde_derive::Serialize;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::calloop::channel::Event;
use smithay_client_toolkit::reexports::calloop_wayland_source::WaylandSource;
use smithay_client_toolkit::reexports::client::ConnectError;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use tracing::Level;
use wprs::args;
use wprs::args::CompressionKind;
use wprs::args::Config;
use wprs::args::JpegQuality;
use wprs::args::OptionalConfig;
use wprs::args::SerializableLevel;
use wprs::args::TileCacheL1MiB;
use wprs::args::TileCacheL2MiB;
use wprs::client::ClientOptions;
use wprs::client::ReconnectConfig;
use wprs::client::SessionLockMonitor;
use wprs::client::WprsClientState;
use wprs::client::should_retry_disconnect;
use wprs::control_server;
use wprs::prelude::*;
use wprs::serialization::ClientConnectOptions;
use wprs::serialization::CompressionMode;
use wprs::serialization::DisconnectReason;
use wprs::serialization::JpegSubsamp;
use wprs::serialization::Serializer;
use wprs::serialization::TileCacheConfig;
use wprs::serialization::TileCacheResumeToken;
use wprs::state_dir;
use wprs::systemd::TerminationSignalSource;
use wprs::time::BootTime;
use wprs::utils;

#[optional_struct]
#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub struct WprscConfig {
    // Skip serializing fields which aren't ever useful to put into a config
    // file.
    #[serde(skip_serializing)]
    print_default_config_and_exit: bool,
    #[serde(skip_serializing)]
    config_file: PathBuf,
    pub socket: PathBuf,
    pub control_socket: PathBuf,
    // Optional fields don't get wrapped unless we specify it ourselves
    #[optional_wrap]
    pub log_file: Option<PathBuf>,
    pub stderr_log_level: SerializableLevel,
    pub file_log_level: SerializableLevel,
    pub log_priv_data: bool,
    pub title_prefix: String,
    pub compression_mode: CompressionKind,
    pub jpeg_quality: JpegQuality,
    pub jpeg_subsamp: JpegSubsamp,
    pub tile_cache_l1_mib: TileCacheL1MiB,
    pub tile_cache_l2_mib: TileCacheL2MiB,
    pub force: bool,
    pub auto_reconnect: bool,
}

impl WprscConfig {
    pub fn resolved_compression_mode(&self) -> CompressionMode {
        match self.compression_mode {
            CompressionKind::Lossless => CompressionMode::Lossless,
            CompressionKind::Hybrid => CompressionMode::Hybrid {
                quality: self.jpeg_quality.get(),
                subsamp: self.jpeg_subsamp,
            },
        }
    }

    pub fn resolved_tile_cache_l2(&self) -> TileCacheConfig {
        TileCacheConfig::from_l2_bytes(self.tile_cache_l2_mib.bytes())
    }
}

impl Default for WprscConfig {
    fn default() -> Self {
        Self {
            print_default_config_and_exit: false,
            config_file: args::default_config_file("wprsc"),
            socket: args::default_socket_path(),
            control_socket: args::default_control_socket_path("wprsc"),
            log_file: None,
            stderr_log_level: SerializableLevel(Level::INFO),
            file_log_level: SerializableLevel(Level::TRACE),
            log_priv_data: false,
            title_prefix: String::new(),
            compression_mode: CompressionKind::default(),
            jpeg_quality: JpegQuality::default(),
            jpeg_subsamp: JpegSubsamp::default(),
            tile_cache_l1_mib: TileCacheL1MiB::default(),
            tile_cache_l2_mib: TileCacheL2MiB::default(),
            force: true,
            auto_reconnect: true,
        }
    }
}

impl Config for WprscConfig {
    fn config_file(&self) -> PathBuf {
        self.config_file.clone()
    }
}

impl OptionalWprscConfig {
    fn args_parser() -> impl Parser<Self> {
        let print_default_config_and_exit = args::print_default_config_and_exit();
        let config_file = args::config_file();
        let socket = args::socket();
        let control_socket = args::control_socket();
        let log_file = args::log_file();
        let stderr_log_level = args::stderr_log_level();
        let file_log_level = args::file_log_level();
        let log_priv_data = args::log_priv_data();
        let title_prefix = args::title_prefix();
        let compression_mode = args::compression_mode();
        let jpeg_quality = args::jpeg_quality();
        let jpeg_subsamp = args::jpeg_subsamp();
        let tile_cache_l1_mib = args::tile_cache_l1_mib();
        let tile_cache_l2_mib = args::tile_cache_l2_mib();
        let force = args::force();
        let auto_reconnect = args::auto_reconnect();
        bpaf::construct!(Self {
            print_default_config_and_exit,
            config_file,
            socket,
            control_socket,
            log_file,
            stderr_log_level,
            file_log_level,
            log_priv_data,
            title_prefix,
            compression_mode,
            jpeg_quality,
            jpeg_subsamp,
            tile_cache_l1_mib,
            tile_cache_l2_mib,
            force,
            auto_reconnect,
        })
    }
}

impl OptionalConfig<WprscConfig> for OptionalWprscConfig {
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

fn format_connect_error(socket: &Path, force: bool, reason: DisconnectReason) -> anyhow::Error {
    match reason {
        DisconnectReason::AlreadyConnected if !force => anyhow!(
            "Another wprsc client is already connected to wprsd (omit --no-force to replace it)."
        ),
        DisconnectReason::AlreadyConnected => anyhow!(
            "Another wprsc client is already connected to wprsd and wprsd disallows force-disconnect."
        ),
        DisconnectReason::VersionMismatch { .. } => anyhow!("{reason}"),
        other => anyhow!("Serializer unable to connect to socket {socket:?}: {other}"),
    }
}

fn main() -> Result<()> {
    let config = args::init_config::<WprscConfig, OptionalWprscConfig>();
    let compression_mode = config.resolved_compression_mode();
    let tile_cache_l1_bytes = config.tile_cache_l1_mib.bytes();
    let tile_cache_l2 = config.resolved_tile_cache_l2();
    args::set_log_priv_data(config.log_priv_data);
    utils::configure_tracing(
        config.stderr_log_level.0,
        config.log_file,
        config.file_log_level.0,
    )
    .location(loc!())?;
    utils::exit_on_thread_panic();

    let termination_signals = TerminationSignalSource::install().location(loc!())?;

    let conn = Connection::connect_to_env().map_err(|e| match e {
        // Give a more helpful/actionable message, since people who aren't familiar with Wayland will run into this.
        ConnectError::NoCompositor => {
            anyhow!("{e}, make sure you're running wprs from a wayland desktop environment")
        },
        _ => anyhow!(e),
    })?;

    let (globals, event_queue) = registry_queue_init(&conn)?;

    fs::create_dir_all(config.socket.parent().location(loc!())?).location(loc!())?;
    let connect_options = ClientConnectOptions {
        force: config.force,
        tile_cache_l2: tile_cache_l2.clamped(),
        cache_resume: TileCacheResumeToken::NONE,
        ..ClientConnectOptions::default()
    };
    let (serializer, initial_retry_reason) =
        match Serializer::new_client_with_options(&config.socket, connect_options) {
            Ok(serializer) => (serializer, None),
            Err(reason) if should_retry_disconnect(config.auto_reconnect, &reason) => {
                info!(
                    socket = %config.socket.display(),
                    %reason,
                    "Waiting for wprsd; will connect automatically once available.",
                );
                (Serializer::new_disconnected_client(), Some(reason))
            },
            Err(reason) => {
                return Err(format_connect_error(&config.socket, config.force, reason));
            },
        };

    let mut event_loop = EventLoop::try_new()?;

    let options = ClientOptions {
        title_prefix: config.title_prefix,
        compression_mode,
        tile_cache_l1_bytes,
        tile_cache_l2,
        state_dir: state_dir::default_wprs_state_dir(),
        desktop_env: env::var("XDG_CURRENT_DESKTOP").unwrap_or_default(),
    };
    let mut state = WprsClientState::new(
        event_queue.handle(),
        globals,
        conn.clone(),
        serializer,
        event_loop.handle(),
        options,
    )
    .location(loc!())?;
    let decode_results = state.take_decode_result_channel().location(loc!())?;

    let reconnect_config = ReconnectConfig::new(
        config.socket.clone(),
        connect_options,
        config.auto_reconnect,
    );
    match initial_retry_reason {
        None => state
            .start_connected_transport(
                reconnect_config,
                Some(event_loop.get_signal()),
                BootTime::now(),
            )
            .location(loc!())?,
        Some(reason) => state.start_reconnecting_transport(
            reconnect_config,
            Some(event_loop.get_signal()),
            reason,
            BootTime::now(),
        ),
    }

    let term_loop_signal = event_loop.get_signal();
    event_loop
        .handle()
        .insert_source(
            termination_signals,
            move |signal, _metadata, state: &mut WprsClientState| {
                info!(?signal, "Received termination signal; shutting down wprsc.");
                state.stop_for_shutdown();
                term_loop_signal.stop();
            },
        )
        .location(loc!())?;

    let decode_loop_signal = event_loop.get_signal();
    event_loop
        .handle()
        .insert_source(
            decode_results,
            move |event, _metadata, state: &mut WprsClientState| match event {
                Event::Msg(result) => state.handle_decode_result(result),
                Event::Closed => {
                    error!("Decode worker channel closed unexpectedly.");
                    state.stop_for_shutdown();
                    decode_loop_signal.stop();
                },
            },
        )
        .unwrap();

    let (session_lock_monitor, session_lock_rx) = SessionLockMonitor::start();
    event_loop
        .handle()
        .insert_source(
            session_lock_rx,
            move |event, _metadata, state: &mut WprsClientState| match event {
                Event::Msg(locked) => state.set_session_locked(locked),
                Event::Closed => {
                    debug!("Session lock monitor channel closed.");
                },
            },
        )
        .unwrap();

    {
        let capabilities = state.capabilities.clone();
        control_server::start(config.control_socket, move |input: &str| {
            Ok(match input {
                // TODO: make the input use json when we have more commands
                "caps" => serde_json::to_string(&capabilities.get(Duration::from_secs(5)))
                    .expect("a map with non-string keys was added to Capabilities"),
                _ => {
                    bail!("Unknown command: {input:?}")
                },
            })
        })
        .location(loc!())?;
    }

    WaylandSource::new(conn, event_queue)
        .insert(event_loop.handle())
        .location(loc!())?;

    event_loop.run(None, &mut state, |_| {}).location(loc!())?;
    drop(session_lock_monitor);

    match state.disconnect_reason() {
        Some(DisconnectReason::Displaced) => {
            warn!("Disconnected: displaced by a newer client connection.");
            Ok(())
        },
        Some(DisconnectReason::LocalClose) | None => Ok(()),
        Some(reason) => Err(format_connect_error(&config.socket, config.force, reason)),
    }
}

#[cfg(test)]
mod tests;
