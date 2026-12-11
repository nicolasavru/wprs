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
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::str::FromStr;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use bpaf::Parser;
use optional_struct::Applicable;
use ron::Options;
use ron::extensions::Extensions;
use serde::Deserialize;
use serde::Serialize;
use tracing::Level;
use tracing::metadata::ParseLevelError;

use crate::prelude::*;
use crate::serialization::framing::DEFAULT_JPEG_QUALITY;
use crate::serialization::framing::DEFAULT_TILE_CACHE_L1_MIB;
use crate::serialization::framing::DEFAULT_TILE_CACHE_L2_MIB;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::MAX_JPEG_QUALITY;
use crate::serialization::framing::MAX_TILE_CACHE_L1_MIB;
use crate::serialization::framing::MAX_TILE_CACHE_L2_MIB;
use crate::serialization::framing::MIN_JPEG_QUALITY;
use crate::utils;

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
    /// configured log file.
    pub fn init(self) -> Result<()> {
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

    fn init_logging(&self) -> Result<()> {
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
/// `Conf::default()`, followed by CLI overrides in `args`.
pub fn resolve_config<Conf: Config, OptConf: OptionalConfig<Conf>>(args: OptConf) -> Result<Conf> {
    let mut config = Conf::default();
    if let Some(config_from_file) = args.read_from_file().location(loc!())? {
        config_from_file.apply_to(&mut config);
    }
    args.apply_to(&mut config);
    Ok(config)
}

pub fn init_config<Conf: Config, OptConf: OptionalConfig<Conf>>() -> Result<Conf> {
    let args = OptConf::parse_args();
    eprintln!("Config from args: {args:#?}");

    // Do this before parsing the config file so a broken config file doesn't
    // prevent printing a new one to replace it.
    if let Some(true) = args.print_default_config_and_exit() {
        Conf::print_default_and_exit().location(loc!())?;
    }

    let config = resolve_config(args).location(loc!())?;
    eprintln!("Running config: {config:#?}");
    Ok(config)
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
            print_default_config_and_exit: bool,
            #[serde(skip_serializing)]
            config_file: ::std::path::PathBuf,
            $common_vis log_file: ::std::option::Option<::std::path::PathBuf>,
            $common_vis stderr_log_level: $crate::args::SerializableLevel,
            $common_vis file_log_level: $crate::args::SerializableLevel,
            $common_vis log_priv_data: bool,
            $(
                $(#[$field_meta])*
                $field_vis $field_name: $field_ty,
            )*
        }

        #[derive(Clone, Debug, Default, Eq, PartialEq, ::serde_derive::Deserialize, ::serde_derive::Serialize)]
        $opt_vis struct $opt_name {
            #[serde(skip_serializing)]
            print_default_config_and_exit: ::std::option::Option<bool>,
            #[serde(skip_serializing)]
            config_file: ::std::option::Option<::std::path::PathBuf>,
            $common_vis log_file: ::std::option::Option<::std::option::Option<::std::path::PathBuf>>,
            $common_vis stderr_log_level: ::std::option::Option<$crate::args::SerializableLevel>,
            $common_vis file_log_level: ::std::option::Option<$crate::args::SerializableLevel>,
            $common_vis log_priv_data: ::std::option::Option<bool>,
            $(
                $(#[$field_meta])*
                $field_vis $field_name: ::std::option::Option<$field_ty>,
            )*
        }

        impl ::std::default::Default for $config_name {
            fn default() -> Self {
                let logging = $crate::args::LoggingConfig::default();
                Self {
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
                self.print_default_config_and_exit.is_some()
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

            fn print_default_config_and_exit(&self) -> ::std::option::Option<bool> {
                self.print_default_config_and_exit
            }

            fn config_file(&self) -> ::std::option::Option<::std::path::PathBuf> {
                self.config_file.clone()
            }
        }
    };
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

fn socket_dir() -> PathBuf {
    env::var_os("XDG_RUNTIME_DIR")
        .map(Into::into)
        .unwrap_or_else(|| {
            // Fall back to the numeric UID when `getpwuid` has no entry so
            // `Conf::default()` never panics before CLI `--socket` overrides apply.
            let user =
                whoami::username().unwrap_or_else(|_| nix::unistd::Uid::effective().to_string());
            Path::join(&env::temp_dir(), user)
        })
}

pub fn default_socket_path() -> PathBuf {
    Path::join(&socket_dir(), "wprs.sock")
}

pub fn socket() -> impl Parser<Option<PathBuf>> {
    bpaf::long("socket").argument::<PathBuf>("PATH").optional()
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

pub fn framerate() -> impl Parser<Option<u32>> {
    bpaf::long("framerate").argument::<u32>("FPS").optional()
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

/// CLI/config selector for the frame compression mode (`lossless` vs `hybrid`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
pub enum CompressionKind {
    #[default]
    Lossless,
    Hybrid,
}

impl fmt::Display for CompressionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Lossless => "lossless",
            Self::Hybrid => "hybrid",
        })
    }
}

impl FromStr for CompressionKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "lossless" => Ok(Self::Lossless),
            "hybrid" => Ok(Self::Hybrid),
            _ => bail!("invalid compression mode {s:?}: expected \"lossless\" or \"hybrid\""),
        }
    }
}

/// Validated JPEG quality (`1..=100`, default `90`) serialized as a plain `u8`
/// in RON config files so out-of-range values fail at both CLI and config parse time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JpegQuality(u8);

impl JpegQuality {
    pub fn new(value: u8) -> Result<Self> {
        if !(MIN_JPEG_QUALITY..=MAX_JPEG_QUALITY).contains(&value) {
            bail!("invalid JPEG quality {value}: expected {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}");
        }
        Ok(Self(value))
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

impl Default for JpegQuality {
    fn default() -> Self {
        Self(DEFAULT_JPEG_QUALITY)
    }
}

impl fmt::Display for JpegQuality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for JpegQuality {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let value = u8::from_str(s).with_context(loc!(), || {
            format!(
                "invalid JPEG quality {s:?}: expected integer {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}"
            )
        })?;
        Self::new(value)
    }
}

impl Serialize for JpegQuality {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(self.0)
    }
}

impl<'de> Deserialize<'de> for JpegQuality {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = u8::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

pub fn compression_mode() -> impl Parser<Option<CompressionKind>> {
    bpaf::long("compression-mode")
        .argument::<String>("MODE")
        .help("Frame compression mode: lossless (default) or hybrid (TextSafe TurboJPEG).")
        .parse(|s| CompressionKind::from_str(&s))
        .optional()
}

pub fn jpeg_quality() -> impl Parser<Option<JpegQuality>> {
    bpaf::long("jpeg-quality")
        .argument::<String>("QUALITY")
        .help("JPEG quality (1..=100, default 90) used in hybrid compression mode.")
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

#[cfg(test)]
#[path = "args_tests.rs"]
mod tests;
