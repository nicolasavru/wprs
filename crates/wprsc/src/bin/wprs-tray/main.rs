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

//! Optional, decoupled StatusNotifierItem (`org.kde.StatusNotifierItem` +
//! `com.canonical.dbusmenu`) desktop tray binary for `wprs`.

#[cfg(not(target_os = "linux"))]
fn main() -> wprs_protocol::prelude::Result<()> {
    wprs_protocol::prelude::bail!("wprs-tray requires Linux D-Bus StatusNotifierItem support.");
}

#[cfg(target_os = "linux")]
mod linux_main {
    #[cfg(test)]
    use std::ffi::OsStr;
    use std::path::PathBuf;
    use std::thread;
    use std::time::Duration;

    use bpaf::OptionParser;
    use bpaf::Parser;
    use calloop::EventLoop;
    use calloop::channel as calloop_channel;
    use calloop::channel::Event;
    use wprs_protocol::args;
    use wprs_protocol::args::LoggingConfig;
    use wprs_protocol::args::SerializableLevel;
    use wprs_protocol::prelude::*;
    use wprs_protocol::systemd::TerminationSignal;
    use wprs_protocol::systemd::TerminationSignalSource;
    use wprs_protocol::utils;
    use wprsc::tray::dbus::TrayExitReason;
    use wprsc::tray::dbus::TrayService;
    use wprsc::tray::dbus::TrayServiceConfig;
    use wprsc::tray::sessions;

    const DEFAULT_POLL_INTERVAL_MS: u64 = 2000;
    const MIN_POLL_INTERVAL_MS: u64 = 250;

    #[derive(Debug, Clone, Eq, PartialEq)]
    pub(super) struct TrayCliArgs {
        pub(super) build_info: bool,
        pub(super) poll_interval_ms: u64,
        pub(super) sessions_dir: Option<PathBuf>,
        pub(super) wprs_bin: PathBuf,
        pub(super) bus_name: Option<String>,
        pub(super) stderr_log_level: SerializableLevel,
        pub(super) file_log_level: SerializableLevel,
        pub(super) log_file: Option<PathBuf>,
    }

    fn parse_poll_interval_ms(raw: &str) -> Result<u64> {
        let ms: u64 = raw.parse().with_context(loc!(), || {
            format!(
                "Invalid --poll-interval-ms {raw:?}: expected an integer >= {MIN_POLL_INTERVAL_MS}."
            )
        })?;
        if ms < MIN_POLL_INTERVAL_MS {
            bail!("Invalid --poll-interval-ms {ms}: expected a value >= {MIN_POLL_INTERVAL_MS}.");
        }
        Ok(ms)
    }

    fn parse_non_empty_string(flag: &'static str, raw: String) -> Result<String> {
        if raw.trim().is_empty() || raw.contains('\0') {
            bail!("Invalid {flag}: expected a non-empty string without NUL bytes.");
        }
        Ok(raw)
    }

    fn cli_parser() -> OptionParser<TrayCliArgs> {
        let build_info = args::build_info().map(|val| val.unwrap_or(false));
        let poll_interval_ms = bpaf::long("poll-interval-ms")
            .argument::<String>("MS")
            .help("Session polling interval in milliseconds (default: 2000, minimum: 250).")
            .parse(|raw| parse_poll_interval_ms(&raw))
            .fallback(DEFAULT_POLL_INTERVAL_MS);
        let sessions_dir = bpaf::long("sessions-dir")
            .argument::<PathBuf>("PATH")
            .help("Directory containing wprs session JSON files (defaults to $XDG_RUNTIME_DIR/wprs/sessions).")
            .optional();
        let wprs_bin = bpaf::long("wprs-bin")
            .argument::<PathBuf>("PATH")
            .help("Path to the wprs launcher binary used for Detach and Restart wprsd actions (default: wprs).")
            .fallback(PathBuf::from("wprs"));
        let bus_name = bpaf::long("bus-name")
            .argument::<String>("NAME")
            .help("Override the D-Bus well-known name claimed for StatusNotifierItem.")
            .parse(|raw| parse_non_empty_string("--bus-name", raw))
            .optional();
        let default_logging = LoggingConfig::default();
        let stderr_log_level = args::stderr_log_level()
            .map(move |lvl| lvl.unwrap_or_else(|| default_logging.stderr_log_level.clone()));
        let default_file_level = LoggingConfig::default().file_log_level;
        let file_log_level = args::file_log_level()
            .map(move |lvl| lvl.unwrap_or_else(|| default_file_level.clone()));
        let log_file = args::log_file().map(Option::flatten);

        bpaf::construct!(TrayCliArgs {
            build_info,
            poll_interval_ms,
            sessions_dir,
            wprs_bin,
            bus_name,
            stderr_log_level,
            file_log_level,
            log_file,
        })
        .to_options()
        .descr("Optional StatusNotifierItem desktop tray applet for wprs.")
    }

    #[cfg(test)]
    pub(super) fn parse_cli_args_from<I, S>(
        argv: I,
    ) -> std::result::Result<TrayCliArgs, bpaf::ParseFailure>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let owned: Vec<std::ffi::OsString> = argv
            .into_iter()
            .map(|s| s.as_ref().to_os_string())
            .collect();
        let refs: Vec<&OsStr> = owned.iter().map(std::ffi::OsString::as_os_str).collect();
        cli_parser().run_inner(refs.as_slice())
    }

    pub(super) fn build_service_config(cli: &TrayCliArgs) -> TrayServiceConfig {
        TrayServiceConfig {
            sessions_dir: cli
                .sessions_dir
                .clone()
                .unwrap_or_else(sessions::default_sessions_dir),
            poll_interval: Duration::from_millis(cli.poll_interval_ms),
            probe_timeout: sessions::DEFAULT_PROBE_TIMEOUT,
            wprs_bin: cli.wprs_bin.clone(),
            bus_address: None,
            bus_name: cli.bus_name.clone(),
        }
    }

    pub(super) fn run() -> Result<()> {
        let cli = cli_parser().run();
        if cli.build_info {
            let encoded = serde_json::to_string(&wprsc::build_info())
                .context(loc!(), "Failed to serialize build info as JSON.")?;
            println!("{encoded}");
            return Ok(());
        }

        let _log_guard = LoggingConfig {
            log_file: cli.log_file.clone(),
            stderr_log_level: cli.stderr_log_level.clone(),
            file_log_level: cli.file_log_level.clone(),
            log_priv_data: false,
        }
        .init()
        .location(loc!())?;
        utils::exit_on_thread_panic();

        let termination_signals = TerminationSignalSource::install().location(loc!())?;
        let service_config = build_service_config(&cli);
        let mut service = TrayService::start(service_config).location(loc!())?;
        info!(
            bus_name = service.bus_name(),
            poll_interval_ms = cli.poll_interval_ms,
            "wprs-tray started.",
        );

        let mut event_loop: EventLoop<'_, Option<TrayExitReason>> =
            EventLoop::try_new().location(loc!())?;
        let loop_signal = event_loop.get_signal();

        let sig_stop = loop_signal.clone();
        event_loop
            .handle()
            .insert_source(termination_signals, move |sig, _, _| {
                match sig {
                    TerminationSignal::SigInt => info!("Received SIGINT; shutting down wprs-tray."),
                    TerminationSignal::SigTerm => {
                        info!("Received SIGTERM; shutting down wprs-tray.")
                    },
                }
                sig_stop.stop();
            })
            .map_err(|err| anyhow!("Failed to register termination signal source: {err}"))?;

        let (exit_tx, exit_rx) = calloop_channel::channel::<TrayExitReason>();
        let service_exit_rx = service.exit_receiver().clone();
        let exit_bridge = thread::Builder::new()
            .name("wprs-tray-exit-bridge".to_string())
            .spawn(move || {
                if let Ok(reason) = service_exit_rx.recv() {
                    let _ = exit_tx.send(reason);
                }
            })
            .context(loc!(), "Failed to spawn tray exit bridge thread.")?;

        let mut exit_reason: Option<TrayExitReason> = None;
        let quit_stop = loop_signal;
        event_loop
            .handle()
            .insert_source(
                exit_rx,
                move |event, _, exit_slot: &mut Option<TrayExitReason>| match event {
                    Event::Msg(TrayExitReason::UserQuit) => {
                        info!("Quit Tray selected; shutting down wprs-tray.");
                        *exit_slot = Some(TrayExitReason::UserQuit);
                        quit_stop.stop();
                    },
                    Event::Msg(TrayExitReason::BusDisconnected(reason)) => {
                        warn!(
                            %reason,
                            "D-Bus session bus disconnected; exiting wprs-tray with failure."
                        );
                        *exit_slot = Some(TrayExitReason::BusDisconnected(reason));
                        quit_stop.stop();
                    },
                    Event::Closed => {
                        quit_stop.stop();
                    },
                },
            )
            .map_err(|err| anyhow!("Failed to register tray exit channel: {err}"))?;

        event_loop
            .run(None, &mut exit_reason, |_| {})
            .location(loc!())?;

        service.stop();
        let _ = exit_bridge.join();
        if let Some(TrayExitReason::BusDisconnected(reason)) = exit_reason {
            bail!("D-Bus session bus disconnected: {reason}");
        }
        info!("wprs-tray exited cleanly.");
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> wprs_protocol::prelude::Result<()> {
    linux_main::run()
}

#[cfg(all(test, target_os = "linux"))]
use linux_main::build_service_config;
#[cfg(all(test, target_os = "linux"))]
use linux_main::parse_cli_args_from;

#[cfg(target_os = "linux")]
#[cfg(test)]
mod tests;
