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

//! CLI and RON configuration helpers for `xwayland-xdg-shell`.

use std::env;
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
use crate::utils;
use crate::utils::LogFlushGuard;

static LOG_PRIV_DATA: AtomicBool = AtomicBool::new(false);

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

#[derive(Clone, Debug, Eq, PartialEq, serde_derive::Serialize)]
pub struct BuildInfo {
    pub version: String,
    pub features: Vec<String>,
}

impl BuildInfo {
    pub fn current() -> Self {
        let mut features = Vec::new();
        if cfg!(feature = "tracy") {
            features.push("tracy".to_string());
        }
        if cfg!(feature = "tracy-allocator") {
            features.push("tracy-allocator".to_string());
        }
        Self {
            version: env!("CARGO_PKG_VERSION").to_string(),
            features,
        }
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
    if let Some(true) = args.build_info() {
        let encoded = serde_json::to_string(&BuildInfo::current())
            .context(loc!(), "Failed to serialize build info as JSON.")?;
        println!("{encoded}");
        process::exit(0);
    }
    eprintln!("Config from args: {args:#?}");

    if let Some(true) = args.print_default_config_and_exit() {
        Conf::print_default_and_exit().location(loc!())?;
    }

    let config = resolve_config(args).location(loc!())?;
    eprintln!("Running config: {config:#?}");
    Ok(config)
}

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
        .help("Print build version and compiled Cargo features as JSON to stdout and exit.")
        .switch()
        .map(|enabled| enabled.then_some(true))
}

pub fn print_default_config_and_exit() -> impl Parser<Option<bool>> {
    bpaf::long("print-default-config-and-exit")
        .argument::<bool>("BOOL")
        .help("Print a configuration file with default values to stdout.")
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
        .help("The path to the config file to use.")
        .optional()
}

pub fn wayland_display() -> impl Parser<Option<String>> {
    bpaf::long("wayland-display")
        .argument::<String>("NAME")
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

pub fn log_priv_data() -> impl Parser<Option<bool>> {
    bpaf::long("log-priv-data")
        .argument::<bool>("BOOL")
        .optional()
}

pub fn xwayland_wayland_debug() -> impl Parser<Option<bool>> {
    bpaf::long("xwayland-wayland-debug")
        .argument::<bool>("BOOL")
        .optional()
}

pub fn auto_reconnect() -> impl Parser<Option<bool>> {
    let enable = bpaf::long("auto-reconnect")
        .help("Automatically reconnect to the outer Wayland compositor after disconnects.")
        .req_flag(true);
    let disable = bpaf::long("no-auto-reconnect")
        .help("Exit immediately instead of reconnecting when the outer Wayland connection drops.")
        .req_flag(false);
    bpaf::construct!([enable, disable]).optional()
}
