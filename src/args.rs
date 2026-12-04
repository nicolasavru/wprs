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
use std::num::NonZeroU32;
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

use crate::prelude::*;
use crate::serialization::framing::DEFAULT_JPEG_QUALITY;
use crate::serialization::framing::DEFAULT_TILE_CACHE_L1_MIB;
use crate::serialization::framing::DEFAULT_TILE_CACHE_L2_MIB;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::MAX_JPEG_QUALITY;
use crate::serialization::framing::MAX_TILE_CACHE_L1_MIB;
use crate::serialization::framing::MAX_TILE_CACHE_L2_MIB;
use crate::serialization::framing::MIN_JPEG_QUALITY;

pub trait Config: Debug + Default + Serialize {
    fn config_file(&self) -> PathBuf;

    fn print_default_and_exit() {
        println!(
            "{}",
            ron::ser::to_string_pretty::<Self>(
                &Default::default(),
                ron::ser::PrettyConfig::default()
            )
            .unwrap()
        );
        process::exit(0);
    }
}

pub trait OptionalConfig<Conf: Config>:
    Debug + Default + Applicable<Base = Conf> + for<'a> Deserialize<'a>
{
    fn parse_args() -> Self;
    fn print_default_config_and_exit(&self) -> Option<bool>;
    fn config_file(&self) -> Option<PathBuf>;

    fn read_from_file(&self) -> Option<Self> {
        let config_file = self
            .config_file()
            .unwrap_or_else(|| Conf::default().config_file());
        if !config_file.exists() {
            eprintln!("config file does not exist at {config_file:?}");
            return None;
        }

        let config_str = fs::read_to_string(&config_file).unwrap_or_else(|_| {
            panic!("config file at path {config_file:?} exists but there was an error reading it")
        });
        let config: Self = Options::default()
            .with_default_extension(Extensions::IMPLICIT_SOME)
            .from_str(&config_str)
            .expect("error parsing config file");
        eprintln!("config from file {config_file:?}: {config:#?}");
        Some(config)
    }
}

pub fn init_config<Conf: Config, OptConf: OptionalConfig<Conf>>() -> Conf {
    let mut config = Conf::default();
    let args = OptConf::parse_args();
    eprintln!("config from args: {args:#?}");

    // Do this before parsing the config file so a broken config file doesn't
    // prevent printing a new one to replace it.
    if let Some(true) = args.print_default_config_and_exit() {
        Conf::print_default_and_exit();
    }

    if let Some(config_from_file) = args.read_from_file() {
        config_from_file.apply_to(&mut config);
    }
    args.apply_to(&mut config);
    eprintln!("running config: {config:#?}");
    config
}

pub fn default_print_default_config_and_exit() -> bool {
    false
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
            .or(fallback_config_parent_dir().log(loc!()).ok())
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

pub fn stderr_log_level() -> impl Parser<Option<SerializableLevel>> {
    bpaf::long("stderr-log-level")
        .argument::<String>("LEVEL")
        .parse(|s| FromStr::from_str(&s))
        .optional()
}

pub fn file_log_level() -> impl Parser<Option<SerializableLevel>> {
    bpaf::long("stderr-log-level")
        .argument::<String>("LEVEL")
        .parse(|s| FromStr::from_str(&s))
        .optional()
}

pub fn log_file() -> impl Parser<Option<Option<PathBuf>>> {
    // let argv0 = PathBuf::from(env::args().next().unwrap());
    // let argv0_basename = Path::new(argv0.components().last().unwrap().as_os_str());
    // let tmp_dir = env::temp_dir();
    // let default_log_file_path = Path::join(&tmp_dir, argv0_basename.with_extension("log"));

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
        let value = u8::from_str(s)
            .with_context(loc!(), || format!("invalid JPEG quality {s:?}: expected integer {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}"))?;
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
    pub quality: JpegQuality,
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
/// `CompressionMode::Hybrid`, default `Q90 4:4:4`).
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

/// Validated tile cache size in MiB (`0..=MAX_MIB`, where `0` disables the tier),
/// serialized as a plain `u32` in RON config files.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TileCacheMiB<const DEFAULT_MIB: u32, const MAX_MIB: u32>(u32);

impl<const DEFAULT_MIB: u32, const MAX_MIB: u32> TileCacheMiB<DEFAULT_MIB, MAX_MIB> {
    pub fn new(value: u32) -> Result<Self> {
        if value > MAX_MIB {
            bail!("invalid tile cache size {value} MiB: expected 0..={MAX_MIB}");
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
            format!("invalid tile cache size {s:?}: expected integer 0..={MAX_MIB} (MiB)")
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

pub static LOG_PRIV_DATA: AtomicBool = AtomicBool::new(false);

pub fn set_log_priv_data(val: bool) {
    LOG_PRIV_DATA.store(val, Ordering::Relaxed);
}

pub fn get_log_priv_data() -> bool {
    LOG_PRIV_DATA.load(Ordering::Relaxed)
}

#[cfg(test)]
#[path = "args_tests.rs"]
mod tests;
