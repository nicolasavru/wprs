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
use std::fmt;
use std::fmt::Debug;
use std::fs;
use std::io;
use std::num::NonZeroU32;
use std::os::fd::RawFd;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::str::FromStr;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use bpaf::Parser;
use optional_struct::Applicable;
use ron::Options;
use ron::extensions::Extensions;
use serde::Deserialize;
use serde::Serialize;
use tracing::Level;
use tracing::metadata::ParseLevelError;

use crate::control_server::BuildInfo;
pub use crate::host_color::BorderWidth;
pub use crate::host_color::DEFAULT_BORDER_WIDTH;
pub use crate::host_color::HostColor;
pub use crate::host_color::MAX_BORDER_WIDTH;
pub use crate::host_color::MIN_BORDER_WIDTH;
pub use crate::host_color::Rgba8;
use crate::prelude::*;
use crate::serialization::framing::DEFAULT_TILE_CACHE_L1_MIB;
use crate::serialization::framing::DEFAULT_TILE_CACHE_L2_MIB;
pub use crate::serialization::framing::JpegQuality;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::MAX_TILE_CACHE_L1_MIB;
use crate::serialization::framing::MAX_TILE_CACHE_L2_MIB;
use crate::serialization::wayland::ContentType;
use crate::state_dir;
use crate::systemd::SD_LISTEN_FDS_START;
use crate::transport;
use crate::transport::QuicEndpoint;
use crate::transport::TransportEndpoint;
use crate::utils;
use crate::utils::LogFlushGuard;

pub static LOG_PRIV_DATA: AtomicBool = AtomicBool::new(false);

pub fn set_log_priv_data(val: bool) {
    LOG_PRIV_DATA.store(val, Ordering::Relaxed);
}

pub fn get_log_priv_data() -> bool {
    LOG_PRIV_DATA.load(Ordering::Relaxed)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SerializableLevel(pub Level);

impl FromStr for SerializableLevel {
    type Err = ParseLevelError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self(Level::from_str(s)?))
    }
}

impl Serialize for SerializableLevel {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.as_str())
    }
}

impl<'de> Deserialize<'de> for SerializableLevel {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Ok(Self(Level::from_str(&s).map_err(serde::de::Error::custom)?))
    }
}

/// Shared logging settings common to all `wprs` binaries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoggingConfig {
    pub log_file: Option<PathBuf>,
    pub stderr_log_level: SerializableLevel,
    pub file_log_level: SerializableLevel,
    pub log_priv_data: bool,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            log_file: None,
            stderr_log_level: SerializableLevel(Level::INFO),
            file_log_level: SerializableLevel(Level::TRACE),
            log_priv_data: false,
        }
    }
}

impl LoggingConfig {
    /// Applies `log_priv_data` and initializes `tracing` for stderr and any
    /// configured log file, returning a guard that flushes the log file on
    /// drop.
    pub fn init(self) -> Result<LogFlushGuard> {
        set_log_priv_data(self.log_priv_data);
        utils::configure_tracing(
            self.stderr_log_level.0,
            self.log_file,
            self.file_log_level.0,
        )
        .location(loc!())
    }
}

pub trait Config: Debug + Default + Serialize {
    fn config_file(&self) -> PathBuf;
    fn logging_config(&self) -> LoggingConfig;

    fn init_logging(&self) -> Result<LogFlushGuard> {
        self.logging_config().init().location(loc!())
    }

    fn print_default_and_exit() -> Result<()> {
        let pretty = ron::ser::to_string_pretty::<Self>(
            &Default::default(),
            ron::ser::PrettyConfig::default(),
        )
        .context(loc!(), "Failed to serialize default config as RON.")?;
        println!("{pretty}");
        process::exit(0);
    }
}

pub trait OptionalConfig<Conf: Config>:
    Debug + Default + Applicable<Base = Conf> + for<'a> Deserialize<'a>
{
    fn parse_args() -> Self;
    fn build_info(&self) -> Option<bool>;
    fn print_default_config_and_exit(&self) -> Option<bool>;
    fn config_file(&self) -> Option<PathBuf>;

    fn read_from_file(&self) -> Result<Option<Self>> {
        let config_file = self
            .config_file()
            .unwrap_or_else(|| Conf::default().config_file());
        let config_str = match fs::read_to_string(&config_file) {
            Ok(contents) => contents,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                eprintln!("Config file does not exist at {config_file:?}.");
                return Ok(None);
            },
            Err(err) => {
                return Err(err).with_context(loc!(), || {
                    format!("Failed to read config file at {config_file:?}.")
                });
            },
        };
        let config: Self = Options::default()
            .with_default_extension(Extensions::IMPLICIT_SOME)
            .from_str(&config_str)
            .with_context(loc!(), || {
                format!("Failed to parse RON config file at {config_file:?}.")
            })?;
        eprintln!("Config from file {config_file:?}: {config:#?}");
        Ok(Some(config))
    }
}

/// Resolves the final configuration by merging any RON file overrides on top of
/// `Conf::default()`, followed by CLI overrides in `args`, and also returns the
/// combined optional overrides so callers can distinguish explicit user
/// settings from defaults.
pub fn resolve_config_with_overrides<Conf: Config, OptConf: OptionalConfig<Conf> + Clone>(
    args: OptConf,
) -> Result<(Conf, OptConf)> {
    let mut config = Conf::default();
    let mut overrides = OptConf::default();
    if let Some(config_from_file) = args.read_from_file().location(loc!())? {
        config_from_file.apply_to_opt(&mut overrides);
    }
    args.apply_to_opt(&mut overrides);
    overrides.clone().apply_to(&mut config);
    Ok((config, overrides))
}

/// Resolves the final configuration by merging any RON file overrides on top of
/// `Conf::default()`, followed by CLI overrides in `args`.
pub fn resolve_config<Conf: Config, OptConf: OptionalConfig<Conf> + Clone>(
    args: OptConf,
) -> Result<Conf> {
    resolve_config_with_overrides(args).map(|(config, _)| config)
}

/// Like [`init_config_with_overrides`], but prints the supplied binary-specific
/// [`BuildInfo`] when `--build-info` is passed.
pub fn init_config_with_overrides_and_build_info<
    Conf: Config,
    OptConf: OptionalConfig<Conf> + Clone,
>(
    build_info: BuildInfo,
) -> Result<(Conf, OptConf)> {
    let args = OptConf::parse_args();
    // Handle `--build-info` before emitting debug stderr output or touching
    // config files, sockets, Wayland, or logging.
    if let Some(true) = args.build_info() {
        let encoded = serde_json::to_string(&build_info)
            .context(loc!(), "Failed to serialize build info as JSON.")?;
        println!("{encoded}");
        process::exit(0);
    }
    eprintln!("Config from args: {args:#?}");

    // Do this before parsing the config file so a broken config file doesn't
    // prevent printing a new one to replace it.
    if let Some(true) = args.print_default_config_and_exit() {
        Conf::print_default_and_exit().location(loc!())?;
    }

    let (config, overrides) = resolve_config_with_overrides(args).location(loc!())?;
    eprintln!("Running config: {config:#?}");
    Ok((config, overrides))
}

pub fn init_config_with_overrides<Conf: Config, OptConf: OptionalConfig<Conf> + Clone>()
-> Result<(Conf, OptConf)> {
    init_config_with_overrides_and_build_info::<Conf, OptConf>(BuildInfo::current())
}

/// Like [`init_config`], but prints the supplied binary-specific [`BuildInfo`]
/// when `--build-info` is passed.
pub fn init_config_with_build_info<Conf: Config, OptConf: OptionalConfig<Conf> + Clone>(
    build_info: BuildInfo,
) -> Result<Conf> {
    init_config_with_overrides_and_build_info::<Conf, OptConf>(build_info).map(|(config, _)| config)
}

pub fn init_config<Conf: Config, OptConf: OptionalConfig<Conf> + Clone>() -> Result<Conf> {
    init_config_with_overrides::<Conf, OptConf>().map(|(config, _)| config)
}

/// Defines a binary's concrete and optional RON/CLI configuration structs along
/// with the shared config-file, default-printing, and logging fields.
///
/// Generated structs keep all fields flat at the top level so RON struct syntax
/// (`( field: value )`) and `Extensions::IMPLICIT_SOME` remain backwards
/// compatible with existing config files.
#[macro_export]
macro_rules! define_bin_config {
    (
        bin_name = $bin_name:expr,
        config = $config_vis:vis struct $config_name:ident,
        optional = $opt_vis:vis struct $opt_name:ident,
        common_vis = $common_vis:vis,
        fields = {
            $(
                $(@serde($cfg_serde:literal, $opt_serde:literal))?
                $(#[$field_meta:meta])*
                $field_vis:vis $field_name:ident : $field_ty:ty = $field_default:expr => $field_parser:expr,
            )*
        }
    ) => {
        #[derive(Clone, Debug, Eq, PartialEq, ::serde_derive::Deserialize, ::serde_derive::Serialize)]
        $config_vis struct $config_name {
            // Skip serializing fields which aren't ever useful to put into a
            // config file.
            #[serde(skip_serializing)]
            build_info: bool,
            #[serde(skip_serializing)]
            print_default_config_and_exit: bool,
            #[serde(skip_serializing)]
            config_file: ::std::path::PathBuf,
            $common_vis log_file: ::std::option::Option<::std::path::PathBuf>,
            $common_vis stderr_log_level: $crate::args::SerializableLevel,
            $common_vis file_log_level: $crate::args::SerializableLevel,
            $common_vis log_priv_data: bool,
            $(
                $(#[serde(with = $cfg_serde)])?
                $(#[$field_meta])*
                $field_vis $field_name: $field_ty,
            )*
        }

        #[derive(Clone, Debug, Default, Eq, PartialEq, ::serde_derive::Deserialize, ::serde_derive::Serialize)]
        $opt_vis struct $opt_name {
            #[serde(skip_serializing)]
            build_info: ::std::option::Option<bool>,
            #[serde(skip_serializing)]
            print_default_config_and_exit: ::std::option::Option<bool>,
            #[serde(skip_serializing)]
            config_file: ::std::option::Option<::std::path::PathBuf>,
            $common_vis log_file: ::std::option::Option<::std::option::Option<::std::path::PathBuf>>,
            $common_vis stderr_log_level: ::std::option::Option<$crate::args::SerializableLevel>,
            $common_vis file_log_level: ::std::option::Option<$crate::args::SerializableLevel>,
            $common_vis log_priv_data: ::std::option::Option<bool>,
            $(
                $(#[serde(default, with = $opt_serde)])?
                $(#[$field_meta])*
                $field_vis $field_name: ::std::option::Option<$field_ty>,
            )*
        }

        impl ::std::default::Default for $config_name {
            fn default() -> Self {
                let logging = $crate::args::LoggingConfig::default();
                Self {
                    build_info: false,
                    print_default_config_and_exit: false,
                    config_file: $crate::args::default_config_file($bin_name),
                    log_file: logging.log_file,
                    stderr_log_level: logging.stderr_log_level,
                    file_log_level: logging.file_log_level,
                    log_priv_data: logging.log_priv_data,
                    $(
                        $field_name: $field_default,
                    )*
                }
            }
        }

        impl $crate::args::Config for $config_name {
            fn config_file(&self) -> ::std::path::PathBuf {
                self.config_file.clone()
            }

            fn logging_config(&self) -> $crate::args::LoggingConfig {
                $crate::args::LoggingConfig {
                    log_file: self.log_file.clone(),
                    stderr_log_level: self.stderr_log_level.clone(),
                    file_log_level: self.file_log_level.clone(),
                    log_priv_data: self.log_priv_data,
                }
            }
        }

        impl ::optional_struct::Applicable for $opt_name {
            type Base = $config_name;

            fn apply_to(self, base: &mut Self::Base) {
                if let ::std::option::Option::Some(val) = self.build_info {
                    base.build_info = val;
                }
                if let ::std::option::Option::Some(val) = self.print_default_config_and_exit {
                    base.print_default_config_and_exit = val;
                }
                if let ::std::option::Option::Some(val) = self.config_file {
                    base.config_file = val;
                }
                if let ::std::option::Option::Some(val) = self.log_file {
                    base.log_file = val;
                }
                if let ::std::option::Option::Some(val) = self.stderr_log_level {
                    base.stderr_log_level = val;
                }
                if let ::std::option::Option::Some(val) = self.file_log_level {
                    base.file_log_level = val;
                }
                if let ::std::option::Option::Some(val) = self.log_priv_data {
                    base.log_priv_data = val;
                }
                $(
                    if let ::std::option::Option::Some(val) = self.$field_name {
                        base.$field_name = val;
                    }
                )*
            }

            fn apply_to_opt(self, other: &mut Self) {
                if self.build_info.is_some() {
                    other.build_info = self.build_info;
                }
                if self.print_default_config_and_exit.is_some() {
                    other.print_default_config_and_exit = self.print_default_config_and_exit;
                }
                if self.config_file.is_some() {
                    other.config_file = self.config_file;
                }
                if self.log_file.is_some() {
                    other.log_file = self.log_file;
                }
                if self.stderr_log_level.is_some() {
                    other.stderr_log_level = self.stderr_log_level;
                }
                if self.file_log_level.is_some() {
                    other.file_log_level = self.file_log_level;
                }
                if self.log_priv_data.is_some() {
                    other.log_priv_data = self.log_priv_data;
                }
                $(
                    if self.$field_name.is_some() {
                        other.$field_name = self.$field_name;
                    }
                )*
            }

            fn can_convert(&self) -> bool {
                self.build_info.is_some()
                    && self.print_default_config_and_exit.is_some()
                    && self.config_file.is_some()
                    && self.log_file.is_some()
                    && self.stderr_log_level.is_some()
                    && self.file_log_level.is_some()
                    && self.log_priv_data.is_some()
                    $(&& self.$field_name.is_some())*
            }
        }

        impl $opt_name {
            pub(crate) fn args_parser() -> impl ::bpaf::Parser<Self> {
                let build_info = $crate::args::build_info();
                let print_default_config_and_exit = $crate::args::print_default_config_and_exit();
                let config_file = $crate::args::config_file();
                let log_file = $crate::args::log_file();
                let stderr_log_level = $crate::args::stderr_log_level();
                let file_log_level = $crate::args::file_log_level();
                let log_priv_data = $crate::args::log_priv_data();
                $(
                    let $field_name = $field_parser;
                )*
                ::bpaf::construct!(Self {
                    build_info,
                    print_default_config_and_exit,
                    config_file,
                    log_file,
                    stderr_log_level,
                    file_log_level,
                    log_priv_data,
                    $(
                        $field_name,
                    )*
                })
            }
        }

        impl $crate::args::OptionalConfig<$config_name> for $opt_name {
            fn parse_args() -> Self {
                ::bpaf::Parser::to_options(Self::args_parser()).run()
            }

            fn build_info(&self) -> ::std::option::Option<bool> {
                self.build_info
            }

            fn print_default_config_and_exit(&self) -> ::std::option::Option<bool> {
                self.print_default_config_and_exit
            }

            fn config_file(&self) -> ::std::option::Option<::std::path::PathBuf> {
                self.config_file.clone()
            }
        }
    };
}

pub fn build_info() -> impl Parser<Option<bool>> {
    bpaf::long("build-info")
        .help("Print build version, wire schema hash, detected SIMD tier, and compiled Cargo features as JSON to stdout and exit.")
        .switch()
        .map(|enabled| enabled.then_some(true))
}

pub fn print_default_config_and_exit() -> impl Parser<Option<bool>> {
    bpaf::long("print-default-config-and-exit")
        .argument::<bool>("BOOL")
        .help("Print a configuration file with default values to stdout. Convenient for seeing default values and for generating a new config file by redirecting stdout to the config file location.")
        .optional()
}

fn fallback_config_parent_dir() -> Result<PathBuf> {
    Ok(Path::join(
        &home::home_dir().ok_or(anyhow!("unable to determine home dir"))?,
        ".config",
    ))
}

pub fn default_config_file_dir() -> PathBuf {
    Path::join(
        &env::var("XDG_CONFIG_HOME")
            .log(loc!())
            .ok()
            .map(Into::into)
            .or_else(|| fallback_config_parent_dir().log(loc!()).ok())
            .unwrap_or_else(|| "/etc".into()),
        "wprs",
    )
}

pub fn default_config_file(name: &str) -> PathBuf {
    Path::join(&default_config_file_dir(), format!("{name}.ron"))
}

pub fn config_file() -> impl Parser<Option<PathBuf>> {
    bpaf::long("config-file")
        .argument::<PathBuf>("PATH")
        .help("The path to the config file to use. Defaults to $XDG_CONFIG_HOME/wprs/${bin}.ron if $XDG_CONFIG_HOME is set, ~/.config/wprs/${bin}.ron if it doesn't, and /etc/wprs/${bin}.ron if we can't determine the user's home directory.")
        .optional()
}

pub fn default_wayland_display() -> String {
    "wprs-0".to_string()
}

pub fn wayland_display() -> impl Parser<Option<String>> {
    bpaf::long("wayland-display")
        .argument::<String>("NAME")
        .optional()
}

pub fn parse_wayland_fd(raw: &str) -> Result<RawFd> {
    let fd: RawFd = raw.parse().with_context(loc!(), || {
        format!(
            "Invalid --wayland-fd {raw:?}: expected an inherited file descriptor >= {SD_LISTEN_FDS_START}."
        )
    })?;
    if fd < SD_LISTEN_FDS_START {
        bail!(
            "Invalid --wayland-fd {fd}: expected an inherited file descriptor >= {SD_LISTEN_FDS_START}."
        );
    }
    Ok(fd)
}

pub fn wayland_fd() -> impl Parser<Option<Option<RawFd>>> {
    bpaf::long("wayland-fd")
        .argument::<String>("FD")
        .help("Adopt a pre-bound listening AF_UNIX SOCK_STREAM file descriptor (>= 3) for the Wayland display socket instead of binding --wayland-display.")
        .parse(|s| parse_wayland_fd(&s))
        .optional()
        .map(|fd| fd.map(Some))
}

fn socket_dir() -> PathBuf {
    state_dir::default_runtime_dir()
}

pub fn default_socket_path() -> PathBuf {
    Path::join(&socket_dir(), "wprs.sock")
}

pub fn default_socket_endpoint() -> TransportEndpoint {
    TransportEndpoint::Unix(default_socket_path())
}

pub fn socket() -> impl Parser<Option<TransportEndpoint>> {
    bpaf::long("socket")
        .argument::<String>("ENDPOINT")
        .help("Transport endpoint for wprsd <-> wprsc: Unix path, unix://<path>, tcp://<host>:<port>, vsock://<cid>:<port>, or quic://<endpoint>.")
        .parse(|s| TransportEndpoint::from_str(&s))
        .optional()
}

pub fn print_quic_id() -> impl Parser<Option<bool>> {
    bpaf::long("print-quic-id")
        .help("Load or create the persistent QUIC Ed25519 identity keypair, print its 64-character hex EndpointId to stdout, and exit.")
        .switch()
        .map(|enabled| enabled.then_some(true))
}

fn validate_cli_file_path(flag: &str, path: PathBuf) -> Result<PathBuf> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.is_empty() || bytes.contains(&0) || path.to_str().is_some_and(|s| s.trim().is_empty())
    {
        bail!("Invalid {flag}: expected a non-empty file path without NUL bytes.");
    }
    Ok(path)
}

pub fn quic_listen() -> impl Parser<Option<Option<QuicEndpoint>>> {
    bpaf::long("quic-listen")
        .argument::<String>("ENDPOINT")
        .help("Secondary QUIC transport endpoint to listen on alongside --socket (for example quic://0.0.0.0:4443 or quic://[::]:4443).")
        .parse(|s| QuicEndpoint::from_str(&s))
        .optional()
        .map(|endpoint| endpoint.map(Some))
}

pub fn quic_key() -> impl Parser<Option<Option<PathBuf>>> {
    bpaf::long("quic-key")
        .argument::<PathBuf>("PATH")
        .help("Path to the persistent QUIC Ed25519 secret key file (default $XDG_STATE_HOME/wprs/quic-{server,client}.key).")
        .parse(|path| validate_cli_file_path("--quic-key", path))
        .optional()
        .map(|path| path.map(Some))
}

pub fn av_sync_shm() -> impl Parser<Option<Option<PathBuf>>> {
    bpaf::long("av-sync-shm")
        .argument::<PathBuf>("PATH")
        .help("Path to the 64-byte mode-0600 shared-memory file used to exchange A/V lip-sync timing with audiofwd.")
        .parse(|path| validate_cli_file_path("--av-sync-shm", path))
        .optional()
        .map(|path| path.map(Some))
}

pub fn quic_authorized_clients() -> impl Parser<Option<Option<PathBuf>>> {
    bpaf::long("quic-authorized-clients")
        .argument::<PathBuf>("PATH")
        .help("Path to the QUIC authorized_clients allowlist file containing one 64-character hex client EndpointId per line (default $XDG_CONFIG_HOME/wprs/authorized_clients).")
        .parse(|path| validate_cli_file_path("--quic-authorized-clients", path))
        .optional()
        .map(|path| path.map(Some))
}

pub fn fallback_socket() -> impl Parser<Option<Option<TransportEndpoint>>> {
    bpaf::long("fallback-socket")
        .argument::<String>("ENDPOINT")
        .help("Fallback transport endpoint (typically a forwarded Unix socket) to use automatically if an initial quic:// connection fails due to a UDP/QUIC transport error.")
        .parse(|s| {
            let endpoint = TransportEndpoint::from_str(&s)?;
            if endpoint.is_quic() {
                bail!("Invalid --fallback-socket {s:?}: fallback endpoint must not be quic://.");
            }
            Ok(endpoint)
        })
        .optional()
        .map(|endpoint| endpoint.map(Some))
}

pub fn allow_insecure_tcp() -> impl Parser<Option<bool>> {
    let allow = bpaf::long("allow-insecure-tcp")
        .help("Allow binding or connecting plaintext unencrypted tcp:// transport (required even on loopback, which lacks OS-level UID isolation on multi-user systems; default false).")
        .req_flag(true);
    let disallow = bpaf::long("no-allow-insecure-tcp")
        .help("Refuse all plaintext tcp:// transport addresses.")
        .req_flag(false);
    bpaf::construct!([allow, disallow]).optional()
}

pub fn tcp_bbr() -> impl Parser<Option<bool>> {
    let enable = bpaf::long("tcp-bbr")
        .help("Request TCP_CONGESTION=bbr on direct tcp:// sockets where supported (default false; ignored with a warning if unavailable).")
        .req_flag(true);
    let disable = bpaf::long("no-tcp-bbr")
        .help("Keep the system default TCP congestion control algorithm on tcp:// sockets.")
        .req_flag(false);
    bpaf::construct!([enable, disable]).optional()
}

pub fn vsock_allowed_cids() -> impl Parser<Option<Vec<u32>>> {
    bpaf::long("vsock-allowed-cid")
        .argument::<String>("CID")
        .help("Allow incoming vsock:// connections from peer CID (host, hypervisor, local, or numeric u32; repeatable; required for vsock:// listeners).")
        .parse(|raw| transport::parse_vsock_allowed_cid(&raw))
        .many()
        .map(|cids| (!cids.is_empty()).then_some(cids))
}

pub fn default_control_socket_path(prefix: &str) -> PathBuf {
    Path::join(&socket_dir(), format!("{prefix}-ctrl.sock"))
}

pub fn control_socket() -> impl Parser<Option<PathBuf>> {
    bpaf::long("control-socket")
        .argument::<PathBuf>("PATH")
        .optional()
}

pub fn stderr_log_level() -> impl Parser<Option<SerializableLevel>> {
    bpaf::long("stderr-log-level")
        .argument::<String>("LEVEL")
        .parse(|s| FromStr::from_str(&s))
        .optional()
}

pub fn file_log_level() -> impl Parser<Option<SerializableLevel>> {
    bpaf::long("file-log-level")
        .argument::<String>("LEVEL")
        .parse(|s| FromStr::from_str(&s))
        .optional()
}

pub fn log_file() -> impl Parser<Option<Option<PathBuf>>> {
    bpaf::long("log-file")
        .argument::<PathBuf>("PATH")
        .optional()
        .map(|log_file| log_file.map(Some))
}

/// Default target framerate in Hz when fixed or before any host output reports
/// a valid refresh rate under [`FramerateSetting::Auto`].
pub const DEFAULT_FRAMERATE_HZ: u32 = 60;

/// Lower bound in Hz when resolving [`FramerateSetting::Auto`] from connected
/// host output refresh rates.
pub const AUTO_FRAMERATE_MIN_HZ: u32 = 30;

/// Upper bound in Hz when resolving [`FramerateSetting::Auto`] from connected
/// host output refresh rates.
pub const AUTO_FRAMERATE_MAX_HZ: u32 = 240;

/// Target framerate setting for `wprsd`: either a fixed positive rate in Hz or
/// `Auto` (tracks the maximum connected output refresh rate, clamped to
/// `30..=240 Hz`, with `60 Hz` fallback before outputs arrive).
///
/// Serializes as a plain `u32` (for [`Self::Fixed`], preserving backwards
/// compatibility with existing `framerate: 60` RON configs) or `Auto` (for
/// [`Self::Auto`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FramerateSetting {
    Fixed(NonZeroU32),
    Auto,
}

impl FramerateSetting {
    /// Constructs a validated fixed framerate (`hz >= 1`).
    pub fn fixed(hz: u32) -> Result<Self> {
        let nz = NonZeroU32::new(hz).context(
            loc!(),
            "Invalid framerate 0: expected a positive integer or \"auto\".",
        )?;
        Ok(Self::Fixed(nz))
    }

    /// Resolves the base target framerate in Hz given the maximum connected
    /// output refresh rate in millihertz (as carried by `OutputInfo::mode.refresh_rate`).
    #[inline]
    pub const fn resolve_base_hz(self, max_output_refresh_mhz: Option<i32>) -> u32 {
        match self {
            Self::Fixed(hz) => hz.get(),
            Self::Auto => match max_output_refresh_mhz {
                Some(mhz) if mhz > 0 => {
                    let hz = (mhz as u32).saturating_add(500) / 1000;
                    if hz < AUTO_FRAMERATE_MIN_HZ {
                        AUTO_FRAMERATE_MIN_HZ
                    } else if hz > AUTO_FRAMERATE_MAX_HZ {
                        AUTO_FRAMERATE_MAX_HZ
                    } else {
                        hz
                    }
                },
                _ => DEFAULT_FRAMERATE_HZ,
            },
        }
    }

    /// Converts a positive framerate in Hz into its frame interval.
    #[inline]
    pub fn frame_interval_for_hz(hz: u32) -> Duration {
        assert!(hz > 0, "Framerate Hz must be positive.");
        Duration::from_secs_f64(1.0 / f64::from(hz))
    }
}

impl Default for FramerateSetting {
    fn default() -> Self {
        Self::Fixed(const { NonZeroU32::new(DEFAULT_FRAMERATE_HZ).unwrap() })
    }
}

impl fmt::Display for FramerateSetting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fixed(hz) => write!(f, "{hz}"),
            Self::Auto => f.write_str("auto"),
        }
    }
}

impl FromStr for FramerateSetting {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let hz = u32::from_str(s).with_context(loc!(), || {
            format!("Invalid framerate {s:?}: expected a positive integer or \"auto\".")
        })?;
        Self::fixed(hz)
    }
}

impl Serialize for FramerateSetting {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Fixed(hz) => serializer.serialize_u32(hz.get()),
            Self::Auto => serializer.serialize_unit_variant("FramerateSetting", 1, "Auto"),
        }
    }
}

#[derive(Deserialize)]
enum FramerateSettingNamed {
    Auto,
    #[serde(rename = "auto")]
    AutoLower,
    Fixed(u32),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum FramerateSettingRaw {
    Fixed(u32),
    Named(FramerateSettingNamed),
}

impl<'de> Deserialize<'de> for FramerateSetting {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = FramerateSettingRaw::deserialize(deserializer)?;
        match raw {
            FramerateSettingRaw::Fixed(hz)
            | FramerateSettingRaw::Named(FramerateSettingNamed::Fixed(hz)) => {
                Self::fixed(hz).map_err(serde::de::Error::custom)
            },
            FramerateSettingRaw::Named(
                FramerateSettingNamed::Auto | FramerateSettingNamed::AutoLower,
            ) => Ok(Self::Auto),
        }
    }
}

pub fn framerate() -> impl Parser<Option<FramerateSetting>> {
    bpaf::long("framerate")
        .argument::<String>("FPS|auto")
        .help("Target framerate in Hz (positive integer, default 60) or \"auto\" to track the highest connected output refresh rate (clamped to 30..=240 Hz).")
        .parse(|s| FramerateSetting::from_str(&s))
        .optional()
}

pub fn log_priv_data() -> impl Parser<Option<bool>> {
    bpaf::long("log-priv-data")
        .argument::<bool>("BOOL")
        .optional()
}

pub fn title_prefix() -> impl Parser<Option<String>> {
    bpaf::long("title-prefix")
        .argument::<String>("STRING")
        .help("Prefix windows titles with a string.")
        .optional()
}

pub fn border_color() -> impl Parser<Option<HostColor>> {
    bpaf::long("border-color")
        .argument::<String>("COLOR")
        .help("Colored border around remote windows: off (default), auto (deterministic per-host color), or hex #RGB/#RGBA/#RRGGBB/#RRGGBBAA.")
        .parse(|s| HostColor::from_str(&s))
        .optional()
}

pub fn border_width() -> impl Parser<Option<BorderWidth>> {
    bpaf::long("border-width")
        .argument::<String>("PX")
        .help("Remote window border width in logical pixels (1..=64, default 2).")
        .parse(|s| BorderWidth::from_str(&s))
        .optional()
}

pub fn icon_badge_color() -> impl Parser<Option<HostColor>> {
    bpaf::long("icon-badge-color")
        .argument::<String>("COLOR")
        .help("Colored badge dot on remote window icons: off (default), auto (deterministic per-host color), or hex #RGB/#RGBA/#RRGGBB/#RRGGBBAA.")
        .parse(|s| HostColor::from_str(&s))
        .optional()
}

/// CLI/config selector for the frame compression mode (`lossless`, `hybrid`, or
/// `av1`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub enum CompressionKind {
    #[default]
    Lossless,
    Hybrid,
    Video,
}

#[derive(Deserialize)]
enum CompressionKindNamed {
    #[serde(alias = "lossless")]
    Lossless,
    #[serde(alias = "hybrid")]
    Hybrid,
    #[serde(alias = "video", alias = "Av1", alias = "av1", alias = "AV1")]
    Video,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum CompressionKindRaw {
    Named(CompressionKindNamed),
    String(String),
}

impl<'de> Deserialize<'de> for CompressionKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match CompressionKindRaw::deserialize(deserializer)? {
            CompressionKindRaw::Named(CompressionKindNamed::Lossless) => Ok(Self::Lossless),
            CompressionKindRaw::Named(CompressionKindNamed::Hybrid) => Ok(Self::Hybrid),
            CompressionKindRaw::Named(CompressionKindNamed::Video) => Ok(Self::Video),
            CompressionKindRaw::String(s) => Self::from_str(&s).map_err(serde::de::Error::custom),
        }
    }
}

impl fmt::Display for CompressionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Lossless => "lossless",
            Self::Hybrid => "hybrid",
            Self::Video => "av1",
        })
    }
}

impl FromStr for CompressionKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "lossless" => Ok(Self::Lossless),
            "hybrid" => Ok(Self::Hybrid),
            "av1" | "video" => Ok(Self::Video),
            _ => {
                bail!(
                    "invalid compression mode {s:?}: expected \"lossless\", \"hybrid\", or \"av1\""
                )
            },
        }
    }
}

pub fn compression_mode() -> impl Parser<Option<CompressionKind>> {
    bpaf::long("compression-mode")
        .long("mode")
        .argument::<String>("MODE")
        .help("Frame compression mode: lossless (default), hybrid (TextSafe TurboJPEG), or av1 (full-AV1 video mode).")
        .parse(|s| CompressionKind::from_str(&s))
        .optional()
}

pub fn jpeg_quality() -> impl Parser<Option<JpegQuality>> {
    bpaf::long("jpeg-quality")
        .argument::<String>("QUALITY")
        .help("JPEG quality (1..=100, default 91) used in hybrid compression mode.")
        .parse(|s| JpegQuality::from_str(&s))
        .optional()
}

pub fn jpeg_subsamp() -> impl Parser<Option<JpegSubsamp>> {
    bpaf::long("jpeg-subsamp")
        .argument::<String>("SUBSAMP")
        .help("JPEG chroma subsampling (444, 422, or 420; default 444) used in hybrid compression mode.")
        .parse(|s| JpegSubsamp::from_str(&s))
        .optional()
}

/// Maximum number of configured step-down tiers in [`AdaptiveHybridConfig::tiers`].
pub const MAX_ADAPTIVE_HYBRID_TIERS: usize = 8;

/// Returns a monotonic quality rank for chroma subsampling (`Sub444 > Sub422 > Sub420`).
#[inline]
pub const fn jpeg_subsamp_rank(subsamp: JpegSubsamp) -> u8 {
    match subsamp {
        JpegSubsamp::Sub420 => 0,
        JpegSubsamp::Sub422 => 1,
        JpegSubsamp::Sub444 => 2,
    }
}

/// A single step-down quality tier in [`AdaptiveHybridConfig::tiers`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub struct HybridQualityTier {
    #[serde(with = "crate::serialization::framing::serde_jpeg_quality")]
    pub quality: JpegQuality,
    #[serde(with = "crate::serialization::framing::serde_jpeg_subsamp")]
    pub subsamp: JpegSubsamp,
}

impl HybridQualityTier {
    /// Constructs a validated quality tier.
    pub fn new(quality: u8, subsamp: JpegSubsamp) -> Result<Self> {
        Ok(Self {
            quality: JpegQuality::new(quality).location(loc!())?,
            subsamp,
        })
    }
}

/// Default step-down quality ladder anchored below Tier 0 (client's negotiated
/// `CompressionMode::Hybrid`, default `Q91 4:4:4`).
pub fn default_adaptive_hybrid_tiers() -> Vec<HybridQualityTier> {
    vec![
        HybridQualityTier {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        },
        HybridQualityTier {
            quality: JpegQuality::new(70).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        },
    ]
}

#[derive(Deserialize)]
#[serde(default)]
struct AdaptiveHybridConfigRaw {
    enabled: bool,
    tiers: Vec<HybridQualityTier>,
    step_down_bps: u64,
    ramp_up_bps: u64,
    step_down_queue_delay_ms: u32,
    ramp_up_queue_delay_ms: u32,
    step_down_confirm_samples: u32,
    step_down_cooldown_ms: u32,
    ramp_up_confirm_samples: u32,
    ramp_up_hold_ms: u32,
    optimize_coding_max_bps_high_workers: u64,
    optimize_coding_max_bps_low_workers: u64,
    idle_refresh_delay_ms: u32,
    min_adaptive_framerate: u32,
}

impl Default for AdaptiveHybridConfigRaw {
    fn default() -> Self {
        let cfg = AdaptiveHybridConfig::default();
        Self {
            enabled: cfg.enabled,
            tiers: cfg.tiers,
            step_down_bps: cfg.step_down_bps,
            ramp_up_bps: cfg.ramp_up_bps,
            step_down_queue_delay_ms: cfg.step_down_queue_delay_ms,
            ramp_up_queue_delay_ms: cfg.ramp_up_queue_delay_ms,
            step_down_confirm_samples: cfg.step_down_confirm_samples,
            step_down_cooldown_ms: cfg.step_down_cooldown_ms,
            ramp_up_confirm_samples: cfg.ramp_up_confirm_samples,
            ramp_up_hold_ms: cfg.ramp_up_hold_ms,
            optimize_coding_max_bps_high_workers: cfg.optimize_coding_max_bps_high_workers,
            optimize_coding_max_bps_low_workers: cfg.optimize_coding_max_bps_low_workers,
            idle_refresh_delay_ms: cfg.idle_refresh_delay_ms,
            min_adaptive_framerate: cfg.min_adaptive_framerate,
        }
    }
}

/// RON-configurable link-speed/RTT adaptive `Hybrid` quality controller config
/// for `wprsd`.
///
/// Inactive whenever `enabled` is `false` or the client negotiated
/// `CompressionMode::Lossless`. Tier 0 is always anchored to the client's
/// requested `CompressionMode::Hybrid { quality, subsamp }`; each entry in
/// `tiers` is clamped to never exceed Tier 0's quality or chroma subsampling.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "AdaptiveHybridConfigRaw")]
pub struct AdaptiveHybridConfig {
    /// Master switch for adaptive quality step-down, WAN-gated optimal JPEG
    /// Huffman coding, idle sharp refresh, and saturation framerate pacing.
    pub enabled: bool,
    /// Ordered step-down tiers below Tier 0 (strictly non-increasing quality
    /// and chroma subsampling). Default: `(Q85, Sub420) -> (Q70, Sub420)`.
    pub tiers: Vec<HybridQualityTier>,
    /// EWMA link throughput (bits/s) below which sustained traffic steps down.
    pub step_down_bps: u64,
    /// EWMA link throughput (bits/s) required to ramp back up (must exceed
    /// `step_down_bps`).
    pub ramp_up_bps: u64,
    /// Queuing delay (`ack_rtt - min_rtt`, ms) at or above which sustained
    /// traffic steps down.
    pub step_down_queue_delay_ms: u32,
    /// Maximum queuing delay (`ack_rtt - min_rtt`, ms) permitted to ramp up
    /// (must be strictly less than `step_down_queue_delay_ms`).
    pub ramp_up_queue_delay_ms: u32,
    /// Consecutive pressure samples required before stepping down a tier.
    pub step_down_confirm_samples: u32,
    /// Minimum dwell time (ms) between consecutive step-down transitions.
    pub step_down_cooldown_ms: u32,
    /// Consecutive headroom samples required before ramping up a tier.
    pub ramp_up_confirm_samples: u32,
    /// Minimum dwell time (ms) after the last pressure event or tier change
    /// before ramping up a tier.
    pub ramp_up_hold_ms: u32,
    /// Maximum estimated link throughput (bits/s) at which two-pass optimal
    /// JPEG Huffman coding (`optimize_coding = true`) engages when `wprsd` has
    /// `>= 8` worker threads (`0` disables optimal Huffman coding).
    pub optimize_coding_max_bps_high_workers: u64,
    /// Maximum estimated link throughput (bits/s) at which two-pass optimal
    /// JPEG Huffman coding engages when `wprsd` has `< 8` worker threads (`0`
    /// disables optimal Huffman coding on low-worker hosts).
    pub optimize_coding_max_bps_low_workers: u64,
    /// Surface idle delay (ms) before selectively re-encoding degraded lossy
    /// quadrants at Tier 0 (`0` disables idle sharp refresh).
    pub idle_refresh_delay_ms: u32,
    /// Minimum adaptive target framerate (Hz) under sustained WAN saturation.
    pub min_adaptive_framerate: u32,
}

impl Default for AdaptiveHybridConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            tiers: default_adaptive_hybrid_tiers(),
            step_down_bps: 40_000_000,
            ramp_up_bps: 60_000_000,
            step_down_queue_delay_ms: 40,
            ramp_up_queue_delay_ms: 15,
            step_down_confirm_samples: 2,
            step_down_cooldown_ms: 250,
            ramp_up_confirm_samples: 8,
            ramp_up_hold_ms: 3_000,
            optimize_coding_max_bps_high_workers: 150_000_000,
            optimize_coding_max_bps_low_workers: 40_000_000,
            idle_refresh_delay_ms: 350,
            min_adaptive_framerate: 20,
        }
    }
}

impl AdaptiveHybridConfig {
    /// Validates all threshold ordering and hysteresis invariants.
    pub fn validate(&self) -> Result<()> {
        if self.tiers.len() > MAX_ADAPTIVE_HYBRID_TIERS {
            bail!(
                "Invalid adaptive_hybrid.tiers length {}: expected at most {MAX_ADAPTIVE_HYBRID_TIERS}.",
                self.tiers.len()
            );
        }
        for pair in self.tiers.windows(2) {
            let prev = pair[0];
            let next = pair[1];
            let prev_q = prev.quality.get();
            let next_q = next.quality.get();
            let prev_rank = jpeg_subsamp_rank(prev.subsamp);
            let next_rank = jpeg_subsamp_rank(next.subsamp);
            if next_q > prev_q
                || next_rank > prev_rank
                || (next_q == prev_q && next_rank == prev_rank)
            {
                bail!(
                    "Invalid adaptive_hybrid.tiers ordering: tier (Q{next_q}, {}) must strictly degrade from (Q{prev_q}, {}).",
                    next.subsamp,
                    prev.subsamp
                );
            }
        }
        if self.step_down_bps == 0 {
            bail!("Invalid adaptive_hybrid.step_down_bps 0: expected > 0.");
        }
        if self.ramp_up_bps <= self.step_down_bps {
            bail!(
                "Invalid adaptive_hybrid bandwidth thresholds: ramp_up_bps ({}) must exceed step_down_bps ({}).",
                self.ramp_up_bps,
                self.step_down_bps
            );
        }
        if self.step_down_queue_delay_ms == 0 {
            bail!("Invalid adaptive_hybrid.step_down_queue_delay_ms 0: expected > 0.");
        }
        if self.ramp_up_queue_delay_ms >= self.step_down_queue_delay_ms {
            bail!(
                "Invalid adaptive_hybrid queue delay thresholds: ramp_up_queue_delay_ms ({}) must be strictly less than step_down_queue_delay_ms ({}).",
                self.ramp_up_queue_delay_ms,
                self.step_down_queue_delay_ms
            );
        }
        if self.step_down_confirm_samples == 0 {
            bail!("Invalid adaptive_hybrid.step_down_confirm_samples 0: expected >= 1.");
        }
        if self.step_down_cooldown_ms == 0 {
            bail!("Invalid adaptive_hybrid.step_down_cooldown_ms 0: expected >= 1.");
        }
        if self.ramp_up_confirm_samples == 0 {
            bail!("Invalid adaptive_hybrid.ramp_up_confirm_samples 0: expected >= 1.");
        }
        if self.ramp_up_hold_ms == 0 {
            bail!("Invalid adaptive_hybrid.ramp_up_hold_ms 0: expected >= 1.");
        }
        if self.optimize_coding_max_bps_low_workers > self.optimize_coding_max_bps_high_workers {
            bail!(
                "Invalid adaptive_hybrid optimize_coding thresholds: low_workers ({}) exceeds high_workers ({}).",
                self.optimize_coding_max_bps_low_workers,
                self.optimize_coding_max_bps_high_workers
            );
        }
        if self.min_adaptive_framerate == 0 || self.min_adaptive_framerate > AUTO_FRAMERATE_MAX_HZ {
            bail!(
                "Invalid adaptive_hybrid.min_adaptive_framerate {}: expected 1..={AUTO_FRAMERATE_MAX_HZ}.",
                self.min_adaptive_framerate
            );
        }
        Ok(())
    }

    /// Returns the idle refresh delay, or `None` when disabled (`0`).
    #[inline]
    pub const fn idle_refresh_delay(&self) -> Option<Duration> {
        if self.idle_refresh_delay_ms == 0 {
            None
        } else {
            Some(Duration::from_millis(self.idle_refresh_delay_ms as u64))
        }
    }

    /// Returns the worker-count-aware optimal Huffman coding throughput ceiling
    /// (bits/s), or `0` when disabled.
    #[inline]
    pub const fn optimize_coding_max_bps(&self, worker_count: usize) -> u64 {
        if worker_count >= 8 {
            self.optimize_coding_max_bps_high_workers
        } else {
            self.optimize_coding_max_bps_low_workers
        }
    }
}

impl TryFrom<AdaptiveHybridConfigRaw> for AdaptiveHybridConfig {
    type Error = anyhow::Error;

    fn try_from(raw: AdaptiveHybridConfigRaw) -> Result<Self> {
        let cfg = Self {
            enabled: raw.enabled,
            tiers: raw.tiers,
            step_down_bps: raw.step_down_bps,
            ramp_up_bps: raw.ramp_up_bps,
            step_down_queue_delay_ms: raw.step_down_queue_delay_ms,
            ramp_up_queue_delay_ms: raw.ramp_up_queue_delay_ms,
            step_down_confirm_samples: raw.step_down_confirm_samples,
            step_down_cooldown_ms: raw.step_down_cooldown_ms,
            ramp_up_confirm_samples: raw.ramp_up_confirm_samples,
            ramp_up_hold_ms: raw.ramp_up_hold_ms,
            optimize_coding_max_bps_high_workers: raw.optimize_coding_max_bps_high_workers,
            optimize_coding_max_bps_low_workers: raw.optimize_coding_max_bps_low_workers,
            idle_refresh_delay_ms: raw.idle_refresh_delay_ms,
            min_adaptive_framerate: raw.min_adaptive_framerate,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Minimum pixel width or height eligible for automatic hybrid AV1 video mode
/// (`128` px).
pub const MIN_VIDEO_MODE_DIM: u32 = 128;

/// Minimum pixel width or height eligible for opt-in full-AV1 mode (`64` px,
/// matching SVT-AV1's minimum frame dimension).
pub const MIN_FULL_AV1_DIM: u32 = 64;

/// Default maximum concurrent per-surface SVT-AV1 encoder instances allowed in
/// a single session (`4`, bounding RSS in multi-window rootless sessions).
pub const DEFAULT_MAX_CONCURRENT_AV1_ENCODERS: usize = 4;

/// Hard upper bound on [`VideoModeConfig::max_concurrent_encoders`].
pub const MAX_CONCURRENT_AV1_ENCODERS_LIMIT: usize = 16;

/// Default estimated RSS budget across all concurrent SVT-AV1 encoder
/// instances (`256` MiB; fits four 1080p encoders or one 4K + two 1080p).
pub const DEFAULT_MAX_AV1_ENCODER_MEMORY_MIB: u32 = 256;

/// Minimum allowed [`VideoModeConfig::max_encoder_memory_mib`] (`32` MiB).
pub const MIN_AV1_ENCODER_MEMORY_MIB: u32 = 32;

/// Maximum allowed [`VideoModeConfig::max_encoder_memory_mib`] (`4096` MiB).
pub const MAX_AV1_ENCODER_MEMORY_MIB: u32 = 4096;

/// Minimum SVT-AV1 RTC preset allowed in [`VideoModeConfig::preset`].
pub const MIN_SVT_AV1_RTC_PRESET: i8 = 7;

/// Maximum SVT-AV1 RTC preset allowed in [`VideoModeConfig::preset`].
pub const MAX_SVT_AV1_RTC_PRESET: i8 = 13;

/// Default SVT-AV1 RTC preset (`11` balances real-time speed and compression).
pub const DEFAULT_SVT_AV1_RTC_PRESET: i8 = 11;

/// Minimum AV1 ABR bitrate in kbps (`100` kbps).
pub const MIN_VIDEO_BITRATE_KBPS: u32 = 100;

/// Maximum AV1 ABR bitrate in kbps (`100_000` kbps = 100 Mbps, SVT-AV1 CBR cap).
pub const MAX_VIDEO_BITRATE_KBPS: u32 = 100_000;

/// Maximum number of user-supplied `app_id` content-type classification rules.
pub const MAX_CONTENT_TYPE_RULES: usize = 128;

mod content_type_serde {
    use serde::Deserialize;
    use serde::Deserializer;
    use serde::Serializer;
    use serde::de;

    use crate::serialization::wayland::ContentType;

    pub(super) fn serialize<S: Serializer>(ct: &ContentType, s: S) -> Result<S::Ok, S::Error> {
        let label = match ct {
            ContentType::None => "none",
            ContentType::Photo => "photo",
            ContentType::Video => "video",
            ContentType::Game => "game",
        };
        s.serialize_str(label)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<ContentType, D::Error> {
        let raw = String::deserialize(d)?;
        match raw.to_ascii_lowercase().as_str() {
            "none" => Ok(ContentType::None),
            "photo" => Ok(ContentType::Photo),
            "video" => Ok(ContentType::Video),
            "game" => Ok(ContentType::Game),
            _ => Err(de::Error::custom(format!(
                "invalid content_type {raw:?}: expected none, photo, video, or game"
            ))),
        }
    }
}

/// User-configured `xdg_toplevel` `app_id` glob rule (`*` wildcard, ASCII
/// case-insensitive) overriding built-in content-type classification defaults.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ContentTypeRule {
    pub pattern: String,
    #[serde(with = "content_type_serde")]
    pub content_type: ContentType,
}

impl ContentTypeRule {
    /// Validates that `pattern` is non-empty and free of NUL bytes.
    pub fn validate(&self) -> Result<()> {
        if self.pattern.is_empty() || self.pattern.contains('\0') {
            bail!(
                "Invalid content_type_rule pattern {:?}: must be non-empty without NUL bytes.",
                self.pattern
            );
        }
        Ok(())
    }
}

impl FromStr for ContentTypeRule {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let Some((pattern, kind)) = s.rsplit_once('=') else {
            bail!("Invalid content-type rule {s:?}: expected PATTERN=none|photo|video|game.");
        };
        let content_type = match kind.trim().to_ascii_lowercase().as_str() {
            "none" => ContentType::None,
            "photo" => ContentType::Photo,
            "video" => ContentType::Video,
            "game" => ContentType::Game,
            other => {
                bail!(
                    "Invalid content-type {other:?} in rule {s:?}: expected none, photo, video, or game."
                );
            },
        };
        let rule = Self {
            pattern: pattern.trim().to_owned(),
            content_type,
        };
        rule.validate()?;
        Ok(rule)
    }
}

#[derive(Deserialize)]
#[serde(default)]
struct VideoModeConfigRaw {
    enabled: bool,
    min_area_px: u64,
    min_dirty_pct: u8,
    min_photo_pct: u8,
    min_fps: u32,
    enter_frames: u32,
    exit_idle_ms: u32,
    max_bandwidth_bps: u64,
    min_queue_delay_ms: u32,
    max_encode_budget_ms: u32,
    downscale_threshold_px: u64,
    max_encoder_threads: u32,
    preset: i8,
    min_bitrate_kbps: u32,
    max_bitrate_kbps: u32,
    max_concurrent_encoders: usize,
    max_encoder_memory_mib: u32,
    content_type_rules: Vec<ContentTypeRule>,
}

impl Default for VideoModeConfigRaw {
    fn default() -> Self {
        let cfg = VideoModeConfig::default();
        Self {
            enabled: cfg.enabled,
            min_area_px: cfg.min_area_px,
            min_dirty_pct: cfg.min_dirty_pct,
            min_photo_pct: cfg.min_photo_pct,
            min_fps: cfg.min_fps,
            enter_frames: cfg.enter_frames,
            exit_idle_ms: cfg.exit_idle_ms,
            max_bandwidth_bps: cfg.max_bandwidth_bps,
            min_queue_delay_ms: cfg.min_queue_delay_ms,
            max_encode_budget_ms: cfg.max_encode_budget_ms,
            downscale_threshold_px: cfg.downscale_threshold_px,
            max_encoder_threads: cfg.max_encoder_threads,
            preset: cfg.preset,
            min_bitrate_kbps: cfg.min_bitrate_kbps,
            max_bitrate_kbps: cfg.max_bitrate_kbps,
            max_concurrent_encoders: cfg.max_concurrent_encoders,
            max_encoder_memory_mib: cfg.max_encoder_memory_mib,
            content_type_rules: cfg.content_type_rules,
        }
    }
}

/// RON-configurable per-surface AV1 video mode settings for `wprsd`.
///
/// Engages automatically per `wl_surface` / `wl_subsurface` when the client
/// negotiated `CompressionMode::Hybrid` and both content classification
/// (sustained high-area non-`TextSafe` motion or `wp_content_type_v1::Video`,
/// opaque, non-scrolling) and `LinkEstimator` link pressure qualify, or
/// directly for eligible opaque non-cursor surfaces under opt-in
/// `CompressionMode::Video`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "VideoModeConfigRaw")]
pub struct VideoModeConfig {
    /// Master switch for automatic per-surface AV1 video mode.
    pub enabled: bool,
    /// Minimum surface pixel area (`width * height`) eligible for video mode.
    pub min_area_px: u64,
    /// Minimum dirty pixel percentage (`1..=100`) per frame required to enter.
    pub min_dirty_pct: u8,
    /// Minimum percentage (`1..=100`) of dirty pixels classified as non-`TextSafe`
    /// photo tiles required for untagged surfaces (`wp_content_type_v1::Video`
    /// bypasses this check).
    pub min_photo_pct: u8,
    /// Minimum sustained frame rate (FPS) required to enter video mode.
    pub min_fps: u32,
    /// Consecutive qualifying frames required before switching to AV1.
    pub enter_frames: u32,
    /// Idle duration (ms) without commits before exiting AV1, tearing down the
    /// encoder, and sending a native-resolution lossless refresh.
    pub exit_idle_ms: u32,
    /// Link bandwidth ceiling (bits/s) below which AV1 may engage (`0` bypasses
    /// the link-pressure gate so video mode can engage at any link speed).
    pub max_bandwidth_bps: u64,
    /// Minimum queuing delay (`ack_rtt - min_rtt`, ms) treated as link pressure.
    pub min_queue_delay_ms: u32,
    /// Per-frame CPU encode time budget (ms) before engaging 2x auto-downscale
    /// on surfaces larger than `downscale_threshold_px`.
    pub max_encode_budget_ms: u32,
    /// Surface pixel area strictly above which 2x auto-downscale is permitted
    /// (`0` disables auto-downscale; default `1920 * 1080`).
    pub downscale_threshold_px: u64,
    /// Maximum worker threads allotted to an active per-surface SVT-AV1 encoder.
    pub max_encoder_threads: u32,
    /// SVT-AV1 low-delay RTC preset (`7..=13`, higher is faster).
    pub preset: i8,
    /// Minimum ABR target bitrate (kbps).
    pub min_bitrate_kbps: u32,
    /// Maximum ABR target bitrate (kbps).
    pub max_bitrate_kbps: u32,
    /// Maximum number of concurrent per-surface SVT-AV1 encoder instances
    /// retained across a session (`1..=16`, default `4`).
    pub max_concurrent_encoders: usize,
    /// Maximum estimated RSS budget (MiB) across all concurrent SVT-AV1 encoder
    /// instances (`32..=4096`, default `256`).
    pub max_encoder_memory_mib: u32,
    /// Ordered `app_id` glob overrides evaluated before built-in defaults
    /// (explicit `wp_content_type_v1` non-`None` always takes precedence).
    pub content_type_rules: Vec<ContentTypeRule>,
}

impl Default for VideoModeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_area_px: 256 * 256,
            min_dirty_pct: 35,
            min_photo_pct: 50,
            min_fps: 15,
            enter_frames: 8,
            exit_idle_ms: 500,
            max_bandwidth_bps: 100_000_000,
            min_queue_delay_ms: 15,
            max_encode_budget_ms: 16,
            downscale_threshold_px: 1920 * 1080,
            max_encoder_threads: 6,
            preset: DEFAULT_SVT_AV1_RTC_PRESET,
            min_bitrate_kbps: 500,
            max_bitrate_kbps: 60_000,
            max_concurrent_encoders: DEFAULT_MAX_CONCURRENT_AV1_ENCODERS,
            max_encoder_memory_mib: DEFAULT_MAX_AV1_ENCODER_MEMORY_MIB,
            content_type_rules: Vec::new(),
        }
    }
}

impl VideoModeConfig {
    /// Validates all thresholds, bounds, and hysteresis invariants.
    pub fn validate(&self) -> Result<()> {
        let min_area_floor = u64::from(MIN_VIDEO_MODE_DIM) * u64::from(MIN_VIDEO_MODE_DIM);
        if self.min_area_px < min_area_floor {
            bail!(
                "Invalid video_mode.min_area_px {}: expected >= {min_area_floor}.",
                self.min_area_px
            );
        }
        if self.min_dirty_pct == 0 || self.min_dirty_pct > 100 {
            bail!(
                "Invalid video_mode.min_dirty_pct {}: expected 1..=100.",
                self.min_dirty_pct
            );
        }
        if self.min_photo_pct == 0 || self.min_photo_pct > 100 {
            bail!(
                "Invalid video_mode.min_photo_pct {}: expected 1..=100.",
                self.min_photo_pct
            );
        }
        if self.min_fps == 0 || self.min_fps > AUTO_FRAMERATE_MAX_HZ {
            bail!(
                "Invalid video_mode.min_fps {}: expected 1..={AUTO_FRAMERATE_MAX_HZ}.",
                self.min_fps
            );
        }
        if self.enter_frames == 0 || self.enter_frames > 300 {
            bail!(
                "Invalid video_mode.enter_frames {}: expected 1..=300.",
                self.enter_frames
            );
        }
        if self.exit_idle_ms < 50 || self.exit_idle_ms > 60_000 {
            bail!(
                "Invalid video_mode.exit_idle_ms {}: expected 50..=60_000.",
                self.exit_idle_ms
            );
        }
        if self.min_queue_delay_ms == 0 || self.min_queue_delay_ms > 5_000 {
            bail!(
                "Invalid video_mode.min_queue_delay_ms {}: expected 1..=5_000.",
                self.min_queue_delay_ms
            );
        }
        if self.max_encode_budget_ms == 0 || self.max_encode_budget_ms > 500 {
            bail!(
                "Invalid video_mode.max_encode_budget_ms {}: expected 1..=500.",
                self.max_encode_budget_ms
            );
        }
        if self.max_encoder_threads == 0 || self.max_encoder_threads > 64 {
            bail!(
                "Invalid video_mode.max_encoder_threads {}: expected 1..=64.",
                self.max_encoder_threads
            );
        }
        if !(MIN_SVT_AV1_RTC_PRESET..=MAX_SVT_AV1_RTC_PRESET).contains(&self.preset) {
            bail!(
                "Invalid video_mode.preset {}: expected {MIN_SVT_AV1_RTC_PRESET}..={MAX_SVT_AV1_RTC_PRESET}.",
                self.preset
            );
        }
        if !(MIN_VIDEO_BITRATE_KBPS..=MAX_VIDEO_BITRATE_KBPS).contains(&self.min_bitrate_kbps) {
            bail!(
                "Invalid video_mode.min_bitrate_kbps {}: expected {MIN_VIDEO_BITRATE_KBPS}..={MAX_VIDEO_BITRATE_KBPS}.",
                self.min_bitrate_kbps
            );
        }
        if self.max_bitrate_kbps < self.min_bitrate_kbps
            || self.max_bitrate_kbps > MAX_VIDEO_BITRATE_KBPS
        {
            bail!(
                "Invalid video_mode.max_bitrate_kbps {}: expected {}..={MAX_VIDEO_BITRATE_KBPS}.",
                self.max_bitrate_kbps,
                self.min_bitrate_kbps
            );
        }
        if self.max_concurrent_encoders == 0
            || self.max_concurrent_encoders > MAX_CONCURRENT_AV1_ENCODERS_LIMIT
        {
            bail!(
                "Invalid video_mode.max_concurrent_encoders {}: expected 1..={MAX_CONCURRENT_AV1_ENCODERS_LIMIT}.",
                self.max_concurrent_encoders
            );
        }
        if !(MIN_AV1_ENCODER_MEMORY_MIB..=MAX_AV1_ENCODER_MEMORY_MIB)
            .contains(&self.max_encoder_memory_mib)
        {
            bail!(
                "Invalid video_mode.max_encoder_memory_mib {}: expected {MIN_AV1_ENCODER_MEMORY_MIB}..={MAX_AV1_ENCODER_MEMORY_MIB}.",
                self.max_encoder_memory_mib
            );
        }
        if self.content_type_rules.len() > MAX_CONTENT_TYPE_RULES {
            bail!(
                "Invalid video_mode.content_type_rules length {}: expected at most {MAX_CONTENT_TYPE_RULES}.",
                self.content_type_rules.len()
            );
        }
        for rule in &self.content_type_rules {
            rule.validate()?;
        }
        Ok(())
    }

    #[inline]
    pub const fn exit_idle_duration(&self) -> Duration {
        Duration::from_millis(self.exit_idle_ms as u64)
    }

    #[inline]
    pub const fn max_encoder_memory_bytes(&self) -> u64 {
        (self.max_encoder_memory_mib as u64).saturating_mul(1024 * 1024)
    }
}

impl TryFrom<VideoModeConfigRaw> for VideoModeConfig {
    type Error = anyhow::Error;

    fn try_from(raw: VideoModeConfigRaw) -> Result<Self> {
        let cfg = Self {
            enabled: raw.enabled,
            min_area_px: raw.min_area_px,
            min_dirty_pct: raw.min_dirty_pct,
            min_photo_pct: raw.min_photo_pct,
            min_fps: raw.min_fps,
            enter_frames: raw.enter_frames,
            exit_idle_ms: raw.exit_idle_ms,
            max_bandwidth_bps: raw.max_bandwidth_bps,
            min_queue_delay_ms: raw.min_queue_delay_ms,
            max_encode_budget_ms: raw.max_encode_budget_ms,
            downscale_threshold_px: raw.downscale_threshold_px,
            max_encoder_threads: raw.max_encoder_threads,
            preset: raw.preset,
            min_bitrate_kbps: raw.min_bitrate_kbps,
            max_bitrate_kbps: raw.max_bitrate_kbps,
            max_concurrent_encoders: raw.max_concurrent_encoders,
            max_encoder_memory_mib: raw.max_encoder_memory_mib,
            content_type_rules: raw.content_type_rules,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

pub fn video_mode() -> impl Parser<Option<VideoModeConfig>> {
    bpaf::long("video-mode")
        .argument::<bool>("BOOL")
        .help("Enable or disable automatic per-surface AV1 video mode (default true; tune thresholds in wprsd.ron).")
        .map(|enabled| VideoModeConfig {
            enabled,
            ..VideoModeConfig::default()
        })
        .optional()
}

pub fn content_type_rules() -> impl Parser<Option<Vec<ContentTypeRule>>> {
    bpaf::long("content-type-rule")
        .argument::<ContentTypeRule>("PATTERN=TYPE")
        .help("Override app_id content-type classification (TYPE: none|photo|video|game; supports '*' wildcard; repeatable).")
        .many()
        .map(|rules| (!rules.is_empty()).then_some(rules))
}

/// Validated tile cache size in MiB (`0..=MAX_MIB`, where `0` disables the
/// tier), serialized as a plain `u32` in RON config files.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TileCacheMiB<const DEFAULT_MIB: u32, const MAX_MIB: u32>(u32);

impl<const DEFAULT_MIB: u32, const MAX_MIB: u32> TileCacheMiB<DEFAULT_MIB, MAX_MIB> {
    pub fn new(value: u32) -> Result<Self> {
        if value > MAX_MIB {
            bail!("Invalid tile cache size {value} MiB: expected 0..={MAX_MIB}.");
        }
        Ok(Self(value))
    }

    pub const fn get(self) -> u32 {
        self.0
    }

    pub const fn bytes(self) -> usize {
        self.0 as usize * 1024 * 1024
    }
}

impl<const DEFAULT_MIB: u32, const MAX_MIB: u32> Default for TileCacheMiB<DEFAULT_MIB, MAX_MIB> {
    fn default() -> Self {
        Self(DEFAULT_MIB)
    }
}

impl<const DEFAULT_MIB: u32, const MAX_MIB: u32> fmt::Display
    for TileCacheMiB<DEFAULT_MIB, MAX_MIB>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl<const DEFAULT_MIB: u32, const MAX_MIB: u32> FromStr for TileCacheMiB<DEFAULT_MIB, MAX_MIB> {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let value = u32::from_str(s).with_context(loc!(), || {
            format!("Invalid tile cache size {s:?}: expected integer 0..={MAX_MIB} (MiB).")
        })?;
        Self::new(value)
    }
}

impl<const DEFAULT_MIB: u32, const MAX_MIB: u32> Serialize for TileCacheMiB<DEFAULT_MIB, MAX_MIB> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u32(self.0)
    }
}

impl<'de, const DEFAULT_MIB: u32, const MAX_MIB: u32> Deserialize<'de>
    for TileCacheMiB<DEFAULT_MIB, MAX_MIB>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = u32::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

/// Client-local raw decoded L1 tile cache size in MiB (`0..=4096`, default `256`).
pub type TileCacheL1MiB = TileCacheMiB<DEFAULT_TILE_CACHE_L1_MIB, MAX_TILE_CACHE_L1_MIB>;

/// Negotiated compressed S3-FIFO L2 tile cache size in MiB (`0..=1024`, default `256`).
pub type TileCacheL2MiB = TileCacheMiB<DEFAULT_TILE_CACHE_L2_MIB, MAX_TILE_CACHE_L2_MIB>;

pub fn tile_cache_l1_mib() -> impl Parser<Option<TileCacheL1MiB>> {
    bpaf::long("tile-cache-l1-mib")
        .argument::<String>("MIB")
        .help("Client-local decoded raw L1 tile cache budget in MiB (0..=4096, default 256; 0 disables L1).")
        .parse(|s| TileCacheL1MiB::from_str(&s))
        .optional()
}

pub fn tile_cache_l2_mib() -> impl Parser<Option<TileCacheL2MiB>> {
    bpaf::long("tile-cache-l2-mib")
        .argument::<String>("MIB")
        .help("Compressed S3-FIFO L2 tile cache budget in MiB (0..=1024, default 256; 0 disables the tile cache).")
        .parse(|s| TileCacheL2MiB::from_str(&s))
        .optional()
}

/// CLI/config selector for `wprsd`'s XWayland backend.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
pub enum XwaylandBackend {
    Disabled,
    #[default]
    XwaylandXdgShell,
    XwaylandSatellite,
}

impl XwaylandBackend {
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    pub const fn default_binary(self) -> Option<&'static str> {
        match self {
            Self::Disabled => None,
            Self::XwaylandXdgShell => Some("xwayland-xdg-shell"),
            Self::XwaylandSatellite => Some("xwayland-satellite"),
        }
    }
}

impl fmt::Display for XwaylandBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Disabled => "disabled",
            Self::XwaylandXdgShell => "xwayland-xdg-shell",
            Self::XwaylandSatellite => "xwayland-satellite",
        })
    }
}

impl FromStr for XwaylandBackend {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "disabled" => Ok(Self::Disabled),
            "xwayland-xdg-shell" => Ok(Self::XwaylandXdgShell),
            "xwayland-satellite" => Ok(Self::XwaylandSatellite),
            _ => bail!(
                "invalid XWayland backend {s:?}: expected \"disabled\", \"xwayland-xdg-shell\", or \"xwayland-satellite\""
            ),
        }
    }
}

pub fn xwayland() -> impl Parser<Option<XwaylandBackend>> {
    bpaf::long("xwayland")
        .argument::<String>("BACKEND")
        .help("XWayland backend: xwayland-xdg-shell (default), xwayland-satellite, or disabled.")
        .parse(|s| XwaylandBackend::from_str(&s))
        .optional()
}

/// CLI/config selector for Linux DMA-BUF (`zwp_linux_dmabuf_v1`) support and
/// GPU readback backend selection in `wprsd`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub enum DmabufMode {
    /// Probe hardware DRM render nodes automatically (preferring Vulkan 1.2+
    /// compute when compiled with `vulkan`, skipping virtualized `MESA_VENUS`,
    /// otherwise EGL/GLES) and fall back cleanly to headless `wl_shm`-only mode
    /// if no hardware GPU backend is present.
    #[default]
    Auto,
    /// Require hardware DMA-BUF readback (preferring Vulkan compute when
    /// available, skipping `MESA_VENUS`, otherwise EGL/GLES); fail startup if
    /// unavailable or compiled without the `dmabuf` feature.
    On,
    /// Require hardware DMA-BUF with EGL/GLES readback only (never load
    /// `libvulkan.so.1`); fail startup if unavailable or compiled without the
    /// `dmabuf` feature.
    Gles,
    /// Require hardware DMA-BUF with Vulkan 1.2+ compute readback (including
    /// virtualized drivers such as `MESA_VENUS`); fail startup if Vulkan
    /// compute is unavailable or compiled without the `vulkan` feature.
    Vulkan,
    /// Never touch `/dev/dri`, `libEGL.so.1`, or `libvulkan.so.1`, and never
    /// advertise `zwp_linux_dmabuf_v1` or `wp_linux_drm_syncobj_manager_v1`.
    Off,
}

#[derive(Deserialize)]
enum DmabufModeNamed {
    #[serde(alias = "auto")]
    Auto,
    #[serde(alias = "on")]
    On,
    #[serde(alias = "gles")]
    Gles,
    #[serde(alias = "vulkan")]
    Vulkan,
    #[serde(alias = "off")]
    Off,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum DmabufModeRaw {
    Named(DmabufModeNamed),
    String(String),
}

impl<'de> Deserialize<'de> for DmabufMode {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match DmabufModeRaw::deserialize(deserializer)? {
            DmabufModeRaw::Named(DmabufModeNamed::Auto) => Ok(Self::Auto),
            DmabufModeRaw::Named(DmabufModeNamed::On) => Ok(Self::On),
            DmabufModeRaw::Named(DmabufModeNamed::Gles) => Ok(Self::Gles),
            DmabufModeRaw::Named(DmabufModeNamed::Vulkan) => Ok(Self::Vulkan),
            DmabufModeRaw::Named(DmabufModeNamed::Off) => Ok(Self::Off),
            DmabufModeRaw::String(s) => Self::from_str(&s).map_err(serde::de::Error::custom),
        }
    }
}

impl fmt::Display for DmabufMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Gles => "gles",
            Self::Vulkan => "vulkan",
            Self::Off => "off",
        })
    }
}

impl FromStr for DmabufMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            "gles" => Ok(Self::Gles),
            "vulkan" => Ok(Self::Vulkan),
            "off" => Ok(Self::Off),
            _ => bail!(
                "invalid dmabuf mode {s:?}: expected \"auto\", \"on\", \"gles\", \"vulkan\", or \"off\""
            ),
        }
    }
}

/// Configuration for `wprsd`'s Linux DMA-BUF + GLES/Vulkan readback subsystem.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DmabufConfig {
    pub mode: DmabufMode,
    pub drm_render_node: Option<PathBuf>,
}

impl DmabufConfig {
    pub const fn off() -> Self {
        Self {
            mode: DmabufMode::Off,
            drm_render_node: None,
        }
    }
}

pub fn dmabuf() -> impl Parser<Option<DmabufMode>> {
    bpaf::long("dmabuf")
        .long("dmabuf-backend")
        .argument::<String>("MODE")
        .help("Linux DMA-BUF backend in wprsd: auto (default; hardware DRM render nodes with Vulkan/GLES auto-selection and headless wl_shm fallback), on (require hardware DMA-BUF), gles (require EGL/GLES only), vulkan (require Vulkan compute), or off.")
        .parse(|s| DmabufMode::from_str(&s))
        .optional()
}

pub fn drm_render_node() -> impl Parser<Option<Option<PathBuf>>> {
    bpaf::long("drm-render-node")
        .argument::<PathBuf>("PATH")
        .help("Explicit DRM render node path (for example /dev/dri/renderD128) for linux-dmabuf GLES readback.")
        .parse(|path| {
            if path.as_os_str().is_empty() {
                bail!("Invalid --drm-render-node: expected a non-empty device path.");
            }
            Ok(path)
        })
        .optional()
        .map(|path| path.map(Some))
}

pub fn force() -> impl Parser<Option<bool>> {
    let force = bpaf::long("force")
        .help("Disconnect any already-connected wprsc client on wprsd (default).")
        .req_flag(true);
    let no_force = bpaf::long("no-force")
        .help("Fail instead of disconnecting an already-connected wprsc client on wprsd.")
        .req_flag(false);
    bpaf::construct!([force, no_force]).optional()
}

pub fn auto_reconnect() -> impl Parser<Option<bool>> {
    let enable = bpaf::long("auto-reconnect")
        .help("Automatically reconnect to wprsd after transient disconnects or startup unavailability (default).")
        .req_flag(true);
    let disable = bpaf::long("no-auto-reconnect")
        .help(
            "Exit immediately instead of reconnecting when the connection to wprsd drops or fails.",
        )
        .req_flag(false);
    bpaf::construct!([enable, disable]).optional()
}

pub fn allow_force_disconnect() -> impl Parser<Option<bool>> {
    let allow = bpaf::long("force-disconnect")
        .help("Allow incoming wprsc clients to disconnect an already-connected client (default).")
        .req_flag(true);
    let disallow = bpaf::long("no-force-disconnect")
        .help("Reject incoming wprsc connections while another client is already connected.")
        .req_flag(false);
    bpaf::construct!([allow, disallow]).optional()
}

pub fn allow_open_url() -> impl Parser<Option<bool>> {
    bpaf::long("allow-open-url")
        .argument::<bool>("BOOL")
        .help("Allow remote applications (via wprs-open) to open http/https URLs in the local browser (default false).")
        .optional()
}

pub fn allow_open_url_loopback() -> impl Parser<Option<bool>> {
    bpaf::long("allow-open-url-loopback")
        .argument::<bool>("BOOL")
        .help("Allow automatic short-lived local loopback port forwarding for wprs-open URLs and OAuth redirect_uri callbacks when --allow-open-url is enabled (default true).")
        .optional()
}

pub fn open_url_command() -> impl Parser<Option<Option<String>>> {
    bpaf::long("open-url-command")
        .argument::<String>("PATH")
        .help("Override the local command used to open forwarded URLs when --allow-open-url is enabled (default xdg-open on Linux, open on macOS).")
        .parse(|s| {
            if s.is_empty() || s.contains('\0') {
                bail!("Invalid --open-url-command: expected a non-empty executable path without NUL bytes.");
            }
            Ok(s)
        })
        .optional()
        .map(|cmd| cmd.map(Some))
}

pub fn allow_file_dnd() -> impl Parser<Option<bool>> {
    bpaf::long("allow-file-dnd")
        .argument::<bool>("BOOL")
        .help("Allow opt-in bidirectional cross-machine file drag-and-drop (text/uri-list and x-special/gnome-copied-files) clamped to Copy-only (default false). Assumes all Wayland clients on wprsd share wprsd's filesystem trust level; outbound drags from clients in a different mount namespace or via symlinks are refused.")
        .optional()
}

pub fn debug_overlay() -> impl Parser<Option<bool>> {
    let enable = bpaf::long("debug-overlay")
        .help("Render a translucent per-tile codec and scroll-copy debug heatmap overlay on remote surfaces (default false).")
        .req_flag(true);
    let disable = bpaf::long("no-debug-overlay")
        .help("Disable the per-tile codec and scroll-copy debug heatmap overlay.")
        .req_flag(false);
    bpaf::construct!([enable, disable]).optional()
}

pub fn fullscreen() -> impl Parser<Option<bool>> {
    let enable = bpaf::long("fullscreen")
        .help("Request fullscreen for remote toplevel windows, pinning across host outputs in layout order (default false).")
        .req_flag(true);
    let disable = bpaf::long("no-fullscreen")
        .help("Do not request fullscreen for remote toplevel windows by default.")
        .req_flag(false);
    bpaf::construct!([enable, disable]).optional()
}

pub fn inhibit_shortcuts() -> impl Parser<Option<bool>> {
    let enable = bpaf::long("inhibit-shortcuts")
        .help("Request host zwp_keyboard_shortcuts_inhibit_v1 for remote toplevel windows by default (default false; press --ungrab-chord to escape).")
        .req_flag(true);
    let disable = bpaf::long("no-inhibit-shortcuts")
        .help("Do not request host zwp_keyboard_shortcuts_inhibit_v1 automatically for remote toplevels.")
        .req_flag(false);
    bpaf::construct!([enable, disable]).optional()
}

pub fn standby_on_displace() -> impl Parser<Option<bool>> {
    let enable = bpaf::long("standby-on-displace")
        .help("Stay alive in idle standby when displaced by another wprsc client instead of exiting, reclaiming on host unlock or `wprs ctl reattach` (default false).")
        .req_flag(true);
    let disable = bpaf::long("no-standby-on-displace")
        .help("Exit cleanly when displaced by another wprsc client (default).")
        .req_flag(false);
    bpaf::construct!([enable, disable]).optional()
}

pub fn on_displace_command() -> impl Parser<Option<Option<String>>> {
    bpaf::long("on-displace-command")
        .argument::<String>("PATH")
        .help("Optional executable invoked without a shell when --standby-on-displace enters standby (receives WPRS_CONTROL_SOCKET in env; useful for locking the host session).")
        .parse(|s| {
            if s.is_empty() || s.contains('\0') {
                bail!("Invalid --on-displace-command: expected a non-empty executable path without NUL bytes.");
            }
            Ok(s)
        })
        .optional()
        .map(|cmd| cmd.map(Some))
}

/// Modifier set required for a modifier+key [`UngrabChord`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct ChordModifiers {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub logo: bool,
}

impl ChordModifiers {
    /// Returns `true` when no modifier flags are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        !self.ctrl && !self.alt && !self.shift && !self.logo
    }
}

/// Supported double-tap modifier keys for [`UngrabChord::DoubleTap`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DoubleTapKey {
    RightCtrl,
    LeftCtrl,
    RightAlt,
    LeftAlt,
    RightSuper,
    LeftSuper,
}

impl DoubleTapKey {
    /// Returns the canonical lowercase config string (e.g. `"right-ctrl-double-tap"`).
    #[inline]
    pub const fn as_config_str(self) -> &'static str {
        match self {
            Self::RightCtrl => "right-ctrl-double-tap",
            Self::LeftCtrl => "left-ctrl-double-tap",
            Self::RightAlt => "right-alt-double-tap",
            Self::LeftAlt => "left-alt-double-tap",
            Self::RightSuper => "right-super-double-tap",
            Self::LeftSuper => "left-super-double-tap",
        }
    }

    /// Returns whether raw XKB `keysym` represents this modifier key.
    #[inline]
    pub const fn matches_xkb_keysym(self, keysym: u32) -> bool {
        match self {
            // XK_Control_R
            Self::RightCtrl => keysym == 0xffe4,
            // XK_Control_L
            Self::LeftCtrl => keysym == 0xffe3,
            // XK_Alt_R | XK_Meta_R | XK_ISO_Level3_Shift (AltGr)
            Self::RightAlt => matches!(keysym, 0xffea | 0xffe8 | 0xfe03),
            // XK_Alt_L | XK_Meta_L
            Self::LeftAlt => matches!(keysym, 0xffe9 | 0xffe7),
            // XK_Super_R
            Self::RightSuper => keysym == 0xffec,
            // XK_Super_L
            Self::LeftSuper => keysym == 0xffeb,
        }
    }

    fn parse_key_name(raw: &str) -> Option<Self> {
        let lower = raw.to_ascii_lowercase();
        match lower.as_str() {
            "right-ctrl" | "right-control" => Some(Self::RightCtrl),
            "left-ctrl" | "left-control" => Some(Self::LeftCtrl),
            "right-alt" => Some(Self::RightAlt),
            "left-alt" => Some(Self::LeftAlt),
            "right-super" | "right-logo" | "right-meta" => Some(Self::RightSuper),
            "left-super" | "left-logo" | "left-meta" => Some(Self::LeftSuper),
            _ => None,
        }
    }
}

impl fmt::Display for DoubleTapKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::RightCtrl => "Right-Ctrl double-tap",
            Self::LeftCtrl => "Left-Ctrl double-tap",
            Self::RightAlt => "Right-Alt double-tap",
            Self::LeftAlt => "Left-Alt double-tap",
            Self::RightSuper => "Right-Super double-tap",
            Self::LeftSuper => "Left-Super double-tap",
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum ChordKeyKind {
    Letter(u8),
    Digit(u8),
    Function(u8),
    Escape,
    Tab,
    Space,
    Enter,
    Backspace,
    Delete,
    Insert,
    Home,
    End,
    PageUp,
    PageDown,
    Pause,
    ScrollLock,
    Grave,
}

/// Validated primary key for a modifier+key [`UngrabChord`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ChordKey(ChordKeyKind);

impl ChordKey {
    pub const ESCAPE: Self = Self(ChordKeyKind::Escape);
    pub const TAB: Self = Self(ChordKeyKind::Tab);
    pub const SPACE: Self = Self(ChordKeyKind::Space);
    pub const ENTER: Self = Self(ChordKeyKind::Enter);
    pub const BACKSPACE: Self = Self(ChordKeyKind::Backspace);
    pub const DELETE: Self = Self(ChordKeyKind::Delete);
    pub const INSERT: Self = Self(ChordKeyKind::Insert);
    pub const HOME: Self = Self(ChordKeyKind::Home);
    pub const END: Self = Self(ChordKeyKind::End);
    pub const PAGE_UP: Self = Self(ChordKeyKind::PageUp);
    pub const PAGE_DOWN: Self = Self(ChordKeyKind::PageDown);
    pub const PAUSE: Self = Self(ChordKeyKind::Pause);
    pub const SCROLL_LOCK: Self = Self(ChordKeyKind::ScrollLock);
    pub const GRAVE: Self = Self(ChordKeyKind::Grave);

    /// Constructs a validated ASCII letter key (`a`..=`z` or `A`..=`Z`).
    #[inline]
    pub const fn letter(ch: u8) -> Option<Self> {
        let lower = ch.to_ascii_lowercase();
        if lower >= b'a' && lower <= b'z' {
            Some(Self(ChordKeyKind::Letter(lower)))
        } else {
            None
        }
    }

    /// Constructs a validated ASCII digit key (`0`..=`9`).
    #[inline]
    pub const fn digit(digit: u8) -> Option<Self> {
        if digit <= 9 {
            Some(Self(ChordKeyKind::Digit(digit)))
        } else {
            None
        }
    }

    /// Constructs a validated function key (`1`..=`12`).
    #[inline]
    pub const fn function(number: u8) -> Option<Self> {
        if number >= 1 && number <= 12 {
            Some(Self(ChordKeyKind::Function(number)))
        } else {
            None
        }
    }

    /// Returns whether raw XKB `keysym` matches this key, accounting for
    /// shifted letter case, `ISO_Left_Tab`, `Shift+Grave` (`~`), `Ctrl+Pause`
    /// (`Break`), `Ctrl+Alt+F1..F12` (`XF86_Switch_VT_*`), and standard US
    /// shifted digits when `shift_held` is `true`.
    #[inline]
    pub const fn matches_xkb_keysym(self, keysym: u32, shift_held: bool) -> bool {
        match self.0 {
            ChordKeyKind::Letter(ch) => {
                let lower = ch as u32;
                let upper = (ch - b'a' + b'A') as u32;
                keysym == lower || keysym == upper
            },
            ChordKeyKind::Digit(d) => {
                if keysym == (b'0' + d) as u32 {
                    return true;
                }
                if !shift_held {
                    return false;
                }
                let shifted = match d {
                    0 => b')',
                    1 => b'!',
                    2 => b'@',
                    3 => b'#',
                    4 => b'$',
                    5 => b'%',
                    6 => b'^',
                    7 => b'&',
                    8 => b'*',
                    9 => b'(',
                    _ => return false,
                };
                keysym == shifted as u32
            },
            ChordKeyKind::Function(n) => {
                // XK_F1..=XK_F12 (0xffbe..=0xffc9) and XF86_Switch_VT_1..=12 (0x1008fe01..=0x1008fe0c).
                keysym == 0xffbe + (n - 1) as u32 || keysym == 0x1008_fe00 + n as u32
            },
            // XK_Escape
            ChordKeyKind::Escape => keysym == 0xff1b,
            // XK_Tab | XK_ISO_Left_Tab
            ChordKeyKind::Tab => matches!(keysym, 0xff09 | 0xfe20),
            // XK_space
            ChordKeyKind::Space => keysym == 0x0020,
            // XK_Return | XK_KP_Enter
            ChordKeyKind::Enter => matches!(keysym, 0xff0d | 0xff8d),
            // XK_BackSpace
            ChordKeyKind::Backspace => keysym == 0xff08,
            // XK_Delete
            ChordKeyKind::Delete => keysym == 0xffff,
            // XK_Insert
            ChordKeyKind::Insert => keysym == 0xff63,
            // XK_Home
            ChordKeyKind::Home => keysym == 0xff50,
            // XK_End
            ChordKeyKind::End => keysym == 0xff57,
            // XK_Page_Up / XK_Prior
            ChordKeyKind::PageUp => keysym == 0xff55,
            // XK_Page_Down / XK_Next
            ChordKeyKind::PageDown => keysym == 0xff56,
            // XK_Pause | XK_Break
            ChordKeyKind::Pause => matches!(keysym, 0xff13 | 0xff6b),
            // XK_Scroll_Lock
            ChordKeyKind::ScrollLock => keysym == 0xff14,
            // XK_grave | XK_asciitilde
            ChordKeyKind::Grave => matches!(keysym, 0x0060 | 0x007e),
        }
    }

    /// Returns the Linux evdev physical keycode (`<linux/input-event-codes.h>`)
    /// corresponding to this key on a standard ANSI/ISO PC keyboard.
    #[inline]
    pub const fn evdev_raw_code(self) -> Option<u32> {
        match self.0 {
            ChordKeyKind::Letter(ch) => match ch {
                b'a' => Some(30),
                b'b' => Some(48),
                b'c' => Some(46),
                b'd' => Some(32),
                b'e' => Some(18),
                b'f' => Some(33),
                b'g' => Some(34),
                b'h' => Some(35),
                b'i' => Some(23),
                b'j' => Some(36),
                b'k' => Some(37),
                b'l' => Some(38),
                b'm' => Some(50),
                b'n' => Some(49),
                b'o' => Some(24),
                b'p' => Some(25),
                b'q' => Some(16),
                b'r' => Some(19),
                b's' => Some(31),
                b't' => Some(20),
                b'u' => Some(22),
                b'v' => Some(47),
                b'w' => Some(17),
                b'x' => Some(45),
                b'y' => Some(21),
                b'z' => Some(44),
                _ => None,
            },
            ChordKeyKind::Digit(d) => match d {
                0 => Some(11),
                1..=9 => Some(1 + d as u32),
                _ => None,
            },
            ChordKeyKind::Function(n) => match n {
                1..=10 => Some(58 + n as u32),
                11 => Some(87),
                12 => Some(88),
                _ => None,
            },
            ChordKeyKind::Escape => Some(1),
            ChordKeyKind::Tab => Some(15),
            ChordKeyKind::Space => Some(57),
            ChordKeyKind::Enter => Some(28),
            ChordKeyKind::Backspace => Some(14),
            ChordKeyKind::Delete => Some(111),
            ChordKeyKind::Insert => Some(110),
            ChordKeyKind::Home => Some(102),
            ChordKeyKind::End => Some(107),
            ChordKeyKind::PageUp => Some(104),
            ChordKeyKind::PageDown => Some(109),
            ChordKeyKind::Pause => Some(119),
            ChordKeyKind::ScrollLock => Some(70),
            ChordKeyKind::Grave => Some(41),
        }
    }

    /// Two-pass match: first tests layout-translated XKB `keysym` (preserving
    /// Latin Dvorak/AZERTY/QWERTZ letter positions), then falls back to the
    /// physical Linux evdev `raw_code` so non-Latin layouts (Cyrillic, Greek,
    /// Arabic, Hebrew) and non-US digit/grave shifted symbols (AZERTY, German,
    /// UK) never trap users inside a grabbed fullscreen session.
    #[inline]
    pub const fn matches_xkb_keysym_or_raw_code(
        self,
        keysym: u32,
        shift_held: bool,
        raw_code: u32,
    ) -> bool {
        if self.matches_xkb_keysym(keysym, shift_held) {
            return true;
        }
        let is_ascii_letter = matches!(keysym, 0x0041..=0x005a | 0x0061..=0x007a);
        let is_ascii_digit = matches!(keysym, 0x0030..=0x0039);
        let allow_raw_fallback = match self.0 {
            ChordKeyKind::Letter(_) => !is_ascii_letter,
            ChordKeyKind::Digit(_) => !is_ascii_digit,
            _ => !is_ascii_letter && !is_ascii_digit,
        };
        if !allow_raw_fallback {
            return false;
        }
        matches!(self.evdev_raw_code(), Some(expected) if expected == raw_code)
    }

    fn write_config_str(self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            ChordKeyKind::Letter(ch) => write!(f, "{}", ch as char),
            ChordKeyKind::Digit(d) => write!(f, "{d}"),
            ChordKeyKind::Function(n) => write!(f, "f{n}"),
            ChordKeyKind::Escape => f.write_str("escape"),
            ChordKeyKind::Tab => f.write_str("tab"),
            ChordKeyKind::Space => f.write_str("space"),
            ChordKeyKind::Enter => f.write_str("enter"),
            ChordKeyKind::Backspace => f.write_str("backspace"),
            ChordKeyKind::Delete => f.write_str("delete"),
            ChordKeyKind::Insert => f.write_str("insert"),
            ChordKeyKind::Home => f.write_str("home"),
            ChordKeyKind::End => f.write_str("end"),
            ChordKeyKind::PageUp => f.write_str("pageup"),
            ChordKeyKind::PageDown => f.write_str("pagedown"),
            ChordKeyKind::Pause => f.write_str("pause"),
            ChordKeyKind::ScrollLock => f.write_str("scrolllock"),
            ChordKeyKind::Grave => f.write_str("grave"),
        }
    }

    fn parse_token(token: &str) -> Option<Self> {
        let lower = token.to_ascii_lowercase();
        let bytes = lower.as_bytes();
        if bytes.len() == 1 {
            let b = bytes[0];
            if b.is_ascii_lowercase() {
                return Self::letter(b);
            }
            if b.is_ascii_digit() {
                return Self::digit(b - b'0');
            }
            return None;
        }
        match lower.as_str() {
            "f1" => Self::function(1),
            "f2" => Self::function(2),
            "f3" => Self::function(3),
            "f4" => Self::function(4),
            "f5" => Self::function(5),
            "f6" => Self::function(6),
            "f7" => Self::function(7),
            "f8" => Self::function(8),
            "f9" => Self::function(9),
            "f10" => Self::function(10),
            "f11" => Self::function(11),
            "f12" => Self::function(12),
            "escape" | "esc" => Some(Self::ESCAPE),
            "tab" => Some(Self::TAB),
            "space" => Some(Self::SPACE),
            "enter" | "return" => Some(Self::ENTER),
            "backspace" => Some(Self::BACKSPACE),
            "delete" => Some(Self::DELETE),
            "insert" => Some(Self::INSERT),
            "home" => Some(Self::HOME),
            "end" => Some(Self::END),
            "pageup" => Some(Self::PAGE_UP),
            "pagedown" => Some(Self::PAGE_DOWN),
            "pause" => Some(Self::PAUSE),
            "scrolllock" => Some(Self::SCROLL_LOCK),
            "grave" | "backquote" => Some(Self::GRAVE),
            _ => None,
        }
    }
}

impl fmt::Display for ChordKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            ChordKeyKind::Letter(ch) => write!(f, "{}", ch.to_ascii_uppercase() as char),
            ChordKeyKind::Digit(d) => write!(f, "{d}"),
            ChordKeyKind::Function(n) => write!(f, "F{n}"),
            ChordKeyKind::Escape => f.write_str("Escape"),
            ChordKeyKind::Tab => f.write_str("Tab"),
            ChordKeyKind::Space => f.write_str("Space"),
            ChordKeyKind::Enter => f.write_str("Enter"),
            ChordKeyKind::Backspace => f.write_str("Backspace"),
            ChordKeyKind::Delete => f.write_str("Delete"),
            ChordKeyKind::Insert => f.write_str("Insert"),
            ChordKeyKind::Home => f.write_str("Home"),
            ChordKeyKind::End => f.write_str("End"),
            ChordKeyKind::PageUp => f.write_str("PageUp"),
            ChordKeyKind::PageDown => f.write_str("PageDown"),
            ChordKeyKind::Pause => f.write_str("Pause"),
            ChordKeyKind::ScrollLock => f.write_str("ScrollLock"),
            ChordKeyKind::Grave => f.write_str("Grave"),
        }
    }
}

struct UngrabChordConfigFormat(UngrabChord);

impl fmt::Display for UngrabChordConfigFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            UngrabChord::None => f.write_str("none"),
            UngrabChord::DoubleTap(key) => f.write_str(key.as_config_str()),
            UngrabChord::Combo { modifiers, key } => {
                if modifiers.ctrl {
                    f.write_str("ctrl+")?;
                }
                if modifiers.alt {
                    f.write_str("alt+")?;
                }
                if modifiers.shift {
                    f.write_str("shift+")?;
                }
                if modifiers.logo {
                    f.write_str("super+")?;
                }
                key.write_config_str(f)
            },
        }
    }
}

/// Local escape / ungrab chord configuration for `wprsc`.
///
/// Pressing the configured chord toggles host keyboard-shortcuts inhibition and
/// releases active pointer constraints on the focused toplevel without
/// forwarding the triggering keystrokes to `wprsd`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum UngrabChord {
    /// Local escape chord disabled (`"none"` / `"off"`).
    None,
    /// Double-tap of a left/right modifier key within 400 ms (e.g.
    /// `"right-ctrl-double-tap"` or `"double-tap:right-ctrl"`).
    DoubleTap(DoubleTapKey),
    /// Exact modifier set + primary key combination (e.g.
    /// `"ctrl+alt+shift+g"`).
    Combo {
        modifiers: ChordModifiers,
        key: ChordKey,
    },
}

impl UngrabChord {
    /// Default escape chord (`Ctrl+Alt+Shift+G`), chosen to work across both
    /// full-size and compact laptop keyboards lacking a Right Ctrl key.
    pub const DEFAULT: Self = Self::Combo {
        modifiers: ChordModifiers {
            ctrl: true,
            alt: true,
            shift: true,
            logo: false,
        },
        key: ChordKey(ChordKeyKind::Letter(b'g')),
    };

    /// Returns `true` when an escape chord is configured (not [`Self::None`]).
    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Formats the canonical lowercase config string used when serializing to
    /// RON (e.g. `"ctrl+alt+shift+g"`, `"right-ctrl-double-tap"`, `"none"`).
    pub fn to_config_string(self) -> String {
        UngrabChordConfigFormat(self).to_string()
    }
}

impl Default for UngrabChord {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for UngrabChord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("none"),
            Self::DoubleTap(key) => fmt::Display::fmt(key, f),
            Self::Combo { modifiers, key } => {
                if modifiers.ctrl {
                    f.write_str("Ctrl+")?;
                }
                if modifiers.alt {
                    f.write_str("Alt+")?;
                }
                if modifiers.shift {
                    f.write_str("Shift+")?;
                }
                if modifiers.logo {
                    f.write_str("Super+")?;
                }
                fmt::Display::fmt(key, f)
            },
        }
    }
}

impl FromStr for UngrabChord {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            bail!(
                "Invalid ungrab chord {s:?}: expected \"none\", \"off\", a double-tap spec (for example \"right-ctrl-double-tap\"), or \"<mods>+<key>\" (for example \"ctrl+alt+shift+g\")."
            );
        }
        let lower = trimmed.to_ascii_lowercase();
        if matches!(lower.as_str(), "none" | "off") {
            return Ok(Self::None);
        }
        if let Some(rest) = lower.strip_prefix("double-tap:") {
            let key = DoubleTapKey::parse_key_name(rest).with_context(loc!(), || {
                format!(
                    "Invalid ungrab chord {s:?}: unknown double-tap key {rest:?} (expected right-ctrl, left-ctrl, right-alt, left-alt, right-super, or left-super)."
                )
            })?;
            return Ok(Self::DoubleTap(key));
        }
        if let Some(prefix) = lower
            .strip_suffix("-double-tap")
            .or_else(|| lower.strip_suffix(" double-tap"))
        {
            let key = DoubleTapKey::parse_key_name(prefix).with_context(loc!(), || {
                format!(
                    "Invalid ungrab chord {s:?}: unknown double-tap key {prefix:?} (expected right-ctrl, left-ctrl, right-alt, left-alt, right-super, or left-super)."
                )
            })?;
            return Ok(Self::DoubleTap(key));
        }

        let parts: Vec<&str> = trimmed.split('+').collect();
        if parts.len() < 2 {
            bail!(
                "Invalid ungrab chord {s:?}: modifier+key chords require at least one modifier and a primary key (for example \"ctrl+alt+shift+g\")."
            );
        }
        let (key_token, mod_tokens) = parts.split_last().expect("parts has at least 2 elements");
        let mut modifiers = ChordModifiers::default();
        for &mod_token in mod_tokens {
            if mod_token.is_empty() {
                bail!("Invalid ungrab chord {s:?}: empty modifier token.");
            }
            let flag = match mod_token.to_ascii_lowercase().as_str() {
                "ctrl" | "control" => &mut modifiers.ctrl,
                "alt" => &mut modifiers.alt,
                "shift" => &mut modifiers.shift,
                "super" | "logo" | "meta" => &mut modifiers.logo,
                _ => {
                    bail!(
                        "Invalid ungrab chord {s:?}: unknown modifier {mod_token:?} (expected ctrl, alt, shift, or super/logo/meta)."
                    );
                },
            };
            if *flag {
                bail!("Invalid ungrab chord {s:?}: duplicate modifier {mod_token:?}.");
            }
            *flag = true;
        }
        let key = ChordKey::parse_token(key_token).with_context(loc!(), || {
            format!(
                "Invalid ungrab chord {s:?}: unsupported primary key {key_token:?} (expected a-z, 0-9, f1-f12, escape/esc, tab, space, enter/return, backspace, delete, insert, home, end, pageup, pagedown, pause, scrolllock, or grave/backquote)."
            )
        })?;
        Ok(Self::Combo { modifiers, key })
    }
}

impl Serialize for UngrabChord {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_config_string())
    }
}

impl<'de> Deserialize<'de> for UngrabChord {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_str(&s).map_err(serde::de::Error::custom)
    }
}

pub fn ungrab_chord() -> impl Parser<Option<UngrabChord>> {
    bpaf::long("ungrab-chord")
        .argument::<String>("CHORD")
        .help("Local escape chord that toggles host keyboard-shortcuts inhibit and releases active pointer constraints on the focused window (default ctrl+alt+shift+g; supports <mods>+<key>, right-ctrl-double-tap, double-tap:right-ctrl, or none/off).")
        .parse(|s| UngrabChord::from_str(&s))
        .optional()
}

pub fn record_wire() -> impl Parser<Option<Option<PathBuf>>> {
    bpaf::long("record-wire")
        .argument::<PathBuf>("PATH")
        .help("Opt-in: record incoming compressed wire frames to a .wprst binary trace file for offline replay (default disabled).")
        .parse(|path| {
            let raw = path
                .to_str()
                .context(loc!(), "Invalid --record-wire: path must be valid UTF-8.")?;
            if raw.trim().is_empty() || raw.contains('\0') {
                bail!(
                    "Invalid --record-wire: expected a non-empty file path without NUL bytes."
                );
            }
            Ok(path)
        })
        .optional()
        .map(|path| path.map(Some))
}

#[cfg(test)]
#[path = "args_tests.rs"]
mod tests;
