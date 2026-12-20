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
use std::path::Path;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use bpaf::Parser;
use calloop::EventLoop;
use calloop::channel as calloop_channel;
use calloop::channel::Event;
use smithay_client_toolkit::reexports::client::ConnectError;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use wprs_protocol::args;
use wprs_protocol::args::BorderWidth;
use wprs_protocol::args::CompressionKind;
use wprs_protocol::args::Config;
use wprs_protocol::args::HostColor;
use wprs_protocol::args::JpegQuality;
use wprs_protocol::args::TileCacheL1MiB;
use wprs_protocol::args::TileCacheL2MiB;
use wprs_protocol::args::UngrabChord;
use wprs_protocol::control_server;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientConnectOptions;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::DisconnectReason;
use wprs_protocol::serialization::JpegSubsamp;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::TileCacheConfig;
use wprs_protocol::serialization::TileCacheResumeToken;
use wprs_protocol::state_dir;
use wprs_protocol::systemd::TerminationSignalSource;
use wprs_protocol::time::BootTime;
use wprs_protocol::transport::MultiStreamDialer;
#[cfg(not(feature = "quic"))]
use wprs_protocol::transport::QUIC_FEATURE_REQUIRED_MSG;
use wprs_protocol::transport::TransportConnectOptions;
use wprs_protocol::transport::TransportEndpoint;
use wprs_protocol::utils;
use wprs_protocol::wayland_source::OuterWaylandEvent;
use wprs_protocol::wayland_source::ReconnectableWaylandSource;
use wprsc::client;
use wprsc::client::ClientControlCommand;
use wprsc::client::ClientOptions;
use wprsc::client::ReconnectConfig;
use wprsc::client::SessionLockMonitor;
use wprsc::client::SessionMonitorEvent;
use wprsc::client::WprsClientState;
use wprsc::client::connect_client_with_fallback;
use wprsc::client::connect_via_security_context;
use wprsc::client::should_enter_standby;
use wprsc::client::should_retry_disconnect;
use wprsc::client::validate_app_id;

fn secctx() -> impl Parser<Option<Option<String>>> {
    bpaf::long("secctx")
        .argument::<String>("APP_ID")
        .help("Connect to the host compositor through a wp_security_context_v1 sandbox tagged with APP_ID.")
        .parse(|app_id| validate_app_id(&app_id).map(|()| app_id))
        .optional()
        .map(|app_id| app_id.map(Some))
}

wprs_protocol::define_bin_config! {
    bin_name = "wprsc",
    config = pub struct WprscConfig,
    optional = pub struct OptionalWprscConfig,
    common_vis = pub,
    fields = {
        pub socket: TransportEndpoint = args::default_socket_endpoint() => args::socket(),
        #[serde(skip_serializing)]
        pub print_quic_id: bool = false => args::print_quic_id(),
        pub fallback_socket: Option<TransportEndpoint> = None => args::fallback_socket(),
        pub quic_key: Option<PathBuf> = None => args::quic_key(),
        pub allow_insecure_tcp: bool = false => args::allow_insecure_tcp(),
        pub tcp_bbr: bool = false => args::tcp_bbr(),
        pub control_socket: PathBuf = args::default_control_socket_path("wprsc") => args::control_socket(),
        pub title_prefix: String = String::new() => args::title_prefix(),
        pub border_color: HostColor = HostColor::default() => args::border_color(),
        pub border_width: BorderWidth = BorderWidth::default() => args::border_width(),
        pub icon_badge_color: HostColor = HostColor::default() => args::icon_badge_color(),
        pub compression_mode: CompressionKind = CompressionKind::default() => args::compression_mode(),
        @serde(
            "wprs_protocol::serialization::framing::serde_jpeg_quality",
            "wprs_protocol::serialization::framing::serde_opt_jpeg_quality"
        )
        pub jpeg_quality: JpegQuality = JpegQuality::default() => args::jpeg_quality(),
        @serde(
            "wprs_protocol::serialization::framing::serde_jpeg_subsamp",
            "wprs_protocol::serialization::framing::serde_opt_jpeg_subsamp"
        )
        pub jpeg_subsamp: JpegSubsamp = JpegSubsamp::default() => args::jpeg_subsamp(),
        pub tile_cache_l1_mib: TileCacheL1MiB = TileCacheL1MiB::default() => args::tile_cache_l1_mib(),
        pub tile_cache_l2_mib: TileCacheL2MiB = TileCacheL2MiB::default() => args::tile_cache_l2_mib(),
        pub force: bool = true => args::force(),
        pub auto_reconnect: bool = true => args::auto_reconnect(),
        pub secctx: Option<String> = None => secctx(),
        pub allow_open_url: bool = false => args::allow_open_url(),
        pub allow_open_url_loopback: bool = true => args::allow_open_url_loopback(),
        pub open_url_command: Option<String> = None => args::open_url_command(),
        pub allow_file_dnd: bool = false => args::allow_file_dnd(),
        pub debug_overlay: bool = false => args::debug_overlay(),
        pub fullscreen: bool = false => args::fullscreen(),
        pub inhibit_shortcuts: bool = false => args::inhibit_shortcuts(),
        pub standby_on_displace: bool = false => args::standby_on_displace(),
        pub on_displace_command: Option<String> = None => args::on_displace_command(),
        pub ungrab_chord: UngrabChord = UngrabChord::default() => args::ungrab_chord(),
        pub record_wire: Option<PathBuf> = None => args::record_wire(),
        pub av_sync_shm: Option<PathBuf> = None => args::av_sync_shm(),
    }
}

impl WprscConfig {
    pub fn resolved_compression_mode(&self) -> CompressionMode {
        match self.compression_mode {
            CompressionKind::Lossless => CompressionMode::Lossless,
            CompressionKind::Hybrid => CompressionMode::Hybrid {
                quality: self.jpeg_quality,
                subsamp: self.jpeg_subsamp,
            },
            CompressionKind::Video => CompressionMode::Video,
        }
    }

    pub fn resolved_tile_cache_l2(&self) -> TileCacheConfig {
        TileCacheConfig::from_l2_bytes(self.tile_cache_l2_mib.bytes())
    }
}

fn format_connect_error(
    endpoint: &TransportEndpoint,
    force: bool,
    reason: DisconnectReason,
) -> anyhow::Error {
    match reason {
        DisconnectReason::AlreadyConnected if !force => anyhow!(
            "Another wprsc client is already connected to wprsd (omit --no-force to replace it)."
        ),
        DisconnectReason::AlreadyConnected => anyhow!(
            "Another wprsc client is already connected to wprsd and wprsd disallows force-disconnect."
        ),
        DisconnectReason::VersionMismatch { .. } => anyhow!("{reason}"),
        other => anyhow!("Serializer unable to connect to {endpoint}: {other}"),
    }
}

#[cfg(feature = "quic")]
fn resolve_client_quic_id(key_path: Option<&Path>) -> Result<String> {
    let resolved = match key_path {
        Some(path) => path.to_path_buf(),
        None => wprs_protocol::quic::default_client_key_path().location(loc!())?,
    };
    wprs_protocol::quic::load_or_create_endpoint_id(&resolved).location(loc!())
}

#[cfg(not(feature = "quic"))]
fn resolve_client_quic_id(_key_path: Option<&Path>) -> Result<String> {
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

fn main() -> Result<()> {
    let config =
        args::init_config_with_build_info::<WprscConfig, OptionalWprscConfig>(wprsc::build_info())
            .location(loc!())?;
    if let Some(app_id) = &config.secctx {
        validate_app_id(app_id)?;
    }
    validate_optional_path("quic_key", config.quic_key.as_deref()).location(loc!())?;
    validate_optional_path("av_sync_shm", config.av_sync_shm.as_deref()).location(loc!())?;
    if config.print_quic_id {
        let id = resolve_client_quic_id(config.quic_key.as_deref()).location(loc!())?;
        println!("{id}");
        return Ok(());
    }
    if let Some(cmd) = config.open_url_command.as_deref()
        && (cmd.is_empty() || cmd.contains('\0'))
    {
        bail!("Invalid open_url_command: expected a non-empty executable path without NUL bytes.");
    }
    if let Some(cmd) = config.on_displace_command.as_deref()
        && (cmd.is_empty() || cmd.contains('\0'))
    {
        bail!(
            "Invalid on_displace_command: expected a non-empty executable path without NUL bytes."
        );
    }
    if let Some(path) = config.record_wire.as_deref() {
        wprs_protocol::wire_trace::validate_record_wire_path(path).location(loc!())?;
    }
    config
        .socket
        .validate_for_client(config.allow_insecure_tcp)
        .location(loc!())?;
    #[cfg(not(feature = "quic"))]
    if config.socket.is_quic() {
        bail!("{QUIC_FEATURE_REQUIRED_MSG}");
    }
    if let Some(fallback) = &config.fallback_socket {
        if fallback.is_quic() {
            bail!("Invalid fallback_socket {fallback}: fallback endpoint must not be quic://.");
        }
        fallback
            .validate_for_client(config.allow_insecure_tcp)
            .location(loc!())?;
    }
    let compression_mode = config.resolved_compression_mode();
    let tile_cache_l1_bytes = config.tile_cache_l1_mib.bytes();
    let tile_cache_l2 = config.resolved_tile_cache_l2();
    let _log_guard = config.init_logging().location(loc!())?;
    utils::exit_on_thread_panic();
    utils::raise_nofile_soft_limit(utils::DEFAULT_NOFILE_SOFT_LIMIT);

    let default_runtime_dir = state_dir::default_runtime_dir();

    let termination_signals = TerminationSignalSource::install().location(loc!())?;

    let conn = Connection::connect_to_env().map_err(|e| match e {
        // Give a more helpful/actionable message, since people who aren't familiar with Wayland will run into this.
        ConnectError::NoCompositor => {
            anyhow!("{e}, make sure you're running wprs from a wayland desktop environment")
        },
        _ => anyhow!(e),
    })?;
    let (conn, secctx_guard) = match &config.secctx {
        Some(app_id) => {
            let (sandboxed, guard) = connect_via_security_context(conn, app_id).location(loc!())?;
            (sandboxed, Some(guard))
        },
        None => (conn, None),
    };

    let (globals, event_queue) = registry_queue_init(&conn)?;

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    let (hw_video_decode_ctx, supported_video_codecs) = {
        let ctx = client::probe_host_dmabuf_caps(&conn, &globals).and_then(|host_caps| {
            match wprsc::video::vulkan_decode::VulkanVideoDecodeContext::try_new(&host_caps) {
                Ok(ctx) => ctx,
                Err(err) => {
                    warn!(
                        ?err,
                        "Vulkan Video hardware decode initialization failed; falling back to software decoding."
                    );
                    None
                },
            }
        });
        let hw_codecs = ctx
            .as_ref()
            .map(wprsc::video::vulkan_decode::VulkanVideoDecodeContext::supported_codecs)
            .unwrap_or_default();
        let advertised = wprsc::video::client_video_codecs(&hw_codecs);
        (ctx, advertised)
    };
    #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
    let supported_video_codecs = wprsc::video::supported_video_codecs();

    if let Some(unix_path) = config.socket.unix_path() {
        state_dir::ensure_socket_parent_dir(unix_path, &default_runtime_dir).location(loc!())?;
    }
    if let Some(shm_path) = config.av_sync_shm.as_deref() {
        state_dir::ensure_socket_parent_dir(shm_path, &default_runtime_dir).location(loc!())?;
    }
    let connect_options = ClientConnectOptions {
        force: config.force,
        tile_cache_l2: tile_cache_l2.clamped(),
        cache_resume: TileCacheResumeToken::NONE,
        supported_video_codecs,
        ..ClientConnectOptions::default()
    };
    let quic_dialer: Option<Arc<dyn MultiStreamDialer>> = match config.socket.as_quic() {
        #[cfg(feature = "quic")]
        Some(quic_ep) => {
            let key_path = match config.quic_key.as_deref() {
                Some(path) => path.to_path_buf(),
                None => wprs_protocol::quic::default_client_key_path().location(loc!())?,
            };
            let secret_key =
                wprs_protocol::quic::load_or_create_secret_key(&key_path).location(loc!())?;
            let endpoint = wprs_protocol::quic::QuicClientEndpoint::new(
                secret_key,
                quic_ep.relay.clone(),
                quic_ep.mdns,
            )
            .location(loc!())?;
            info!(
                client_endpoint_id = %endpoint.endpoint_id(),
                "Initialized persistent QUIC client endpoint for 0-RTT reconnects.",
            );
            Some(endpoint)
        },
        #[cfg(not(feature = "quic"))]
        Some(_) => bail!("{QUIC_FEATURE_REQUIRED_MSG}"),
        None => None,
    };

    enum InitialTransportStart {
        Connected,
        Reconnecting(DisconnectReason),
        Standby(DisconnectReason),
    }

    let transport_options = TransportConnectOptions {
        allow_insecure_tcp: config.allow_insecure_tcp,
        tcp_bbr: config.tcp_bbr,
    };
    let (serializer, active_endpoint, initial_start) = match connect_client_with_fallback(
        &config.socket,
        config.fallback_socket.as_ref(),
        transport_options,
        quic_dialer.as_ref(),
        connect_options.clone(),
    ) {
        Ok((serializer, active_endpoint)) => (
            serializer,
            active_endpoint,
            InitialTransportStart::Connected,
        ),
        Err(reason) if should_retry_disconnect(config.auto_reconnect, &reason) => {
            info!(
                endpoint = %config.socket,
                %reason,
                "Waiting for wprsd; will connect automatically once available.",
            );
            (
                Serializer::new_disconnected_client(),
                config.socket.clone(),
                InitialTransportStart::Reconnecting(reason),
            )
        },
        Err(reason) if should_enter_standby(config.standby_on_displace, config.force, &reason) => {
            info!(
                endpoint = %config.socket,
                %reason,
                "Starting in displaced standby; waiting for host unlock or `wprs ctl reattach`.",
            );
            (
                Serializer::new_disconnected_client(),
                config.socket.clone(),
                InitialTransportStart::Standby(reason),
            )
        },
        Err(reason) => {
            return Err(format_connect_error(&config.socket, config.force, reason));
        },
    };

    let mut event_loop = EventLoop::try_new()?;

    let options = ClientOptions {
        title_prefix: config.title_prefix,
        border_color: config.border_color,
        border_width: config.border_width,
        icon_badge_color: config.icon_badge_color,
        compression_mode,
        tile_cache_l1_bytes,
        tile_cache_l2,
        state_dir: state_dir::default_wprs_state_dir(),
        desktop_env: env::var("XDG_CURRENT_DESKTOP").unwrap_or_default(),
        allow_open_url: config.allow_open_url,
        allow_open_url_loopback: config.allow_open_url_loopback,
        open_url_command: config.open_url_command,
        allow_file_dnd: config.allow_file_dnd,
        debug_overlay: config.debug_overlay,
        fullscreen: config.fullscreen,
        inhibit_shortcuts: config.inhibit_shortcuts,
        ungrab_chord: config.ungrab_chord,
        record_wire: config.record_wire,
        av_sync_shm: config.av_sync_shm,
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        hw_video_decode_ctx,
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

    let reconnect_config =
        ReconnectConfig::new(active_endpoint, connect_options, config.auto_reconnect)
            .with_allow_insecure_tcp(config.allow_insecure_tcp)
            .with_tcp_bbr(config.tcp_bbr)
            .with_fallback_endpoint(config.fallback_socket.clone())
            .with_quic_dialer(quic_dialer)
            .with_standby_on_displace(config.standby_on_displace)
            .with_on_displace_command(config.on_displace_command.clone())
            .with_control_socket_path(Some(config.control_socket.clone()));
    match initial_start {
        InitialTransportStart::Connected => state
            .start_connected_transport(
                reconnect_config,
                Some(event_loop.get_signal()),
                BootTime::now(),
            )
            .location(loc!())?,
        InitialTransportStart::Reconnecting(reason) => state.start_reconnecting_transport(
            reconnect_config,
            Some(event_loop.get_signal()),
            reason,
            BootTime::now(),
        ),
        InitialTransportStart::Standby(reason) => {
            state.start_standby_transport(reconnect_config, Some(event_loop.get_signal()), reason)
        },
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
                Event::Msg(SessionMonitorEvent::LockChanged(locked)) => {
                    state.set_session_locked(locked);
                },
                Event::Msg(SessionMonitorEvent::ResumedFromSleep) => {
                    state.on_system_resumed(BootTime::now());
                },
                Event::Closed => {
                    debug!("Session lock monitor channel closed.");
                },
            },
        )
        .unwrap();

    state_dir::ensure_socket_parent_dir(&config.control_socket, &default_runtime_dir)
        .location(loc!())?;
    let (control_tx, control_rx) = calloop_channel::channel::<ClientControlCommand>();
    event_loop
        .handle()
        .insert_source(
            control_rx,
            move |event, _metadata, state: &mut WprsClientState| match event {
                Event::Msg(cmd) => state.handle_control_command(cmd),
                Event::Closed => {
                    debug!("wprsc control command channel closed.");
                },
            },
        )
        .map_err(|err| anyhow!("{err}"))
        .location(loc!())?;
    let control_socket_guard = {
        let capabilities = state.capabilities.clone();
        control_server::start(config.control_socket, move |input: &str| {
            client::handle_wprsc_control_line(
                input,
                &capabilities,
                &control_tx,
                client::CLIENT_CONTROL_REQUEST_TIMEOUT,
            )
        })
        .location(loc!())?
    };

    let host_wayland_error: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    let host_wayland_error_cb = host_wayland_error.clone();
    let wayland_loop_signal = event_loop.get_signal();
    event_loop
        .handle()
        .insert_source(
            ReconnectableWaylandSource::new(conn, event_queue),
            move |event, queue, state: &mut WprsClientState| match event {
                OuterWaylandEvent::Dispatch => queue.dispatch_pending(state),
                OuterWaylandEvent::Disconnected(reason) => {
                    error!(%reason, "Host Wayland connection disconnected.");
                    *host_wayland_error_cb.borrow_mut() = Some(reason);
                    state.stop_for_shutdown();
                    wayland_loop_signal.stop();
                    Ok(0)
                },
            },
        )
        .location(loc!())?;

    let run_result = event_loop.run(None, &mut state, |_| {}).location(loc!());

    // Tear down the event loop, lock monitor, security context, and client
    // state before unlinking the control socket; `_log_guard` drops last at
    // scope exit.
    drop(event_loop);
    drop(session_lock_monitor);
    drop(secctx_guard);
    let disconnect_reason = state.disconnect_reason();
    drop(state);
    drop(control_socket_guard);

    run_result?;

    if let Some(reason) = host_wayland_error.borrow_mut().take() {
        return Err(anyhow!("Host Wayland connection disconnected: {reason}"));
    }

    match disconnect_reason {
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
