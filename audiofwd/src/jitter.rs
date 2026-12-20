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

//! Pure-Rust adaptive jitter buffer, PI-controlled 4-tap cubic Hermite
//! fractional resampler for remote-vs-local clock-drift compensation and
//! clickless playout expansion, and shared FEC/PLC/DTX playout driver.

#![forbid(unsafe_code)]

use std::cmp::Ordering;
#[cfg(not(kani))]
use std::collections::HashMap;
use std::time::Duration;

use anyhow::Result;
use anyhow::bail;
use tracing::debug;
use tracing::warn;

#[cfg(kani)]
use self::kani_proofs::KaniMap as HashMap;
use crate::codec::AudioDecoder;
use crate::codec::ChannelLayout;
use crate::codec::DEFAULT_RESUME_FADE_SAMPLES_PER_CH;
use crate::codec::MAX_PLC_FRAMES;
use crate::codec::apply_plc_fade_out;
use crate::codec::apply_resume_fade_in;
use crate::protocol::FRAME_DURATION_MS;
use crate::protocol::FrameDuration;
use crate::pulse::AudioPlayback;
use crate::time::BootTime;

#[cfg(kani)]
#[path = "jitter_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "jitter_tests.rs"]
mod tests;

/// Default minimum adaptive jitter buffer depth (`2` frames: `40 ms` at `20 ms`,
/// `20 ms` at `10 ms`).
pub const DEFAULT_MIN_JITTER_FRAMES: usize = 2;

/// Default maximum adaptive jitter buffer depth (`12` frames: `240 ms` at
/// `20 ms`, `120 ms` at `10 ms`).
pub const DEFAULT_MAX_JITTER_FRAMES: usize = 12;

/// Default initial priming depth (`3` frames: `60 ms` at `20 ms`, `30 ms` at
/// `10 ms`).
pub const DEFAULT_INITIAL_JITTER_FRAMES: usize = 3;

/// Hard upper cap on configurable maximum jitter depth (`64` frames).
pub const HARD_MAX_JITTER_FRAMES: usize = 64;

/// Default consecutive silence frames (`500 ms` at `20 ms` framing) before
/// pausing an active playback stream so audio hardware can suspend.
pub const DEFAULT_IDLE_PAUSE_FRAMES: u32 = 25;

/// Minimum fractional resampling ratio (`-0.5%`, imperceptible pitch shift).
pub const MIN_RESAMPLE_RATIO: f64 = 0.995;

/// Maximum fractional resampling ratio (`+0.5%`, imperceptible pitch shift).
pub const MAX_RESAMPLE_RATIO: f64 = 1.005;

const CATCHUP_SLACK_FRAMES: usize = 2;
const MAX_JITTER_ESTIMATE_SEQ_STEP: u32 = 64;
const MAX_TICKS_PER_WAKE: usize = 4;
const PI_KP: f64 = 0.002;
const PI_KI: f64 = 0.000_04;
const PI_INTEGRAL_CLAMP: f64 = 0.003;
const UNITY_RATIO_EPSILON: f64 = 1e-7;
const RESAMPLER_COMPACT_THRESHOLD_FRAMES: usize = 2048;

/// Configuration parameters for [`JitterBuffer`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct JitterConfig {
    /// Minimum target playout depth in frames.
    pub min_frames: usize,
    /// Maximum target playout depth in frames.
    pub max_frames: usize,
    /// Initial priming playout depth in frames.
    pub initial_frames: usize,
    /// Maximum consecutive PLC frames played at full gain before fade-out.
    pub max_plc_frames: u32,
    /// Frame duration in milliseconds (`10` or `20`, default `20`).
    pub frame_duration_ms: u32,
}

impl Default for JitterConfig {
    fn default() -> Self {
        Self {
            min_frames: DEFAULT_MIN_JITTER_FRAMES,
            max_frames: DEFAULT_MAX_JITTER_FRAMES,
            initial_frames: DEFAULT_INITIAL_JITTER_FRAMES,
            max_plc_frames: MAX_PLC_FRAMES,
            frame_duration_ms: FRAME_DURATION_MS,
        }
    }
}

impl JitterConfig {
    /// Validates and constructs a [`JitterConfig`] with default `20 ms` framing.
    pub fn try_new(
        min_frames: usize,
        max_frames: usize,
        initial_frames: usize,
        max_plc_frames: u32,
    ) -> Result<Self> {
        Self::try_new_with_duration(
            min_frames,
            max_frames,
            initial_frames,
            max_plc_frames,
            FrameDuration::Ms20,
        )
    }

    /// Validates and constructs a [`JitterConfig`] for `frame_duration`.
    pub fn try_new_with_duration(
        min_frames: usize,
        max_frames: usize,
        initial_frames: usize,
        max_plc_frames: u32,
        frame_duration: FrameDuration,
    ) -> Result<Self> {
        if min_frames == 0 {
            bail!("min_frames must be at least 1.");
        }
        if max_frames < min_frames {
            bail!("max_frames ({max_frames}) must be >= min_frames ({min_frames}).");
        }
        if max_frames > HARD_MAX_JITTER_FRAMES {
            bail!("max_frames ({max_frames}) exceeds hard limit {HARD_MAX_JITTER_FRAMES}.");
        }
        if initial_frames < min_frames || initial_frames > max_frames {
            bail!(
                "initial_frames ({initial_frames}) must lie within min_frames..=max_frames ({min_frames}..={max_frames}).",
            );
        }
        Ok(Self {
            min_frames,
            max_frames,
            initial_frames,
            max_plc_frames,
            frame_duration_ms: frame_duration.duration_ms(),
        })
    }

    /// Returns a copy of this config updated to `frame_duration`.
    pub const fn with_frame_duration(mut self, frame_duration: FrameDuration) -> Self {
        self.frame_duration_ms = frame_duration.duration_ms();
        self
    }

    /// Returns the number of frames representing ~1 second of playback.
    pub const fn frames_per_second(&self) -> u32 {
        let ms = if self.frame_duration_ms == 0 {
            FRAME_DURATION_MS
        } else {
            self.frame_duration_ms
        };
        1000 / ms
    }
}

/// Playout action returned by [`JitterBuffer::tick_playout`] on each frame tick.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum PlayoutDecision {
    /// Decode the normal Opus packet for the current playout sequence slot.
    DecodePacket(Vec<u8>),
    /// Missing current slot `seq`, but `seq + 1` is buffered: decode in-band
    /// FEC from `seq + 1` while keeping `seq + 1` buffered for the next tick.
    DecodeFec(Vec<u8>),
    /// Genuine missing frame with no FEC available; run Opus PLC and fade to
    /// silence once `consecutive_plc > max_plc_frames`.
    ConcealLoss { consecutive_plc: u32 },
    /// DTX silence, idle, or initial/post-DTX pre-buffering silence.
    Silence,
}

/// Snapshot of runtime counters and adaptation state for diagnostics and tests.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct JitterStats {
    pub packets_received: u64,
    pub packets_played: u64,
    pub packets_dropped_late: u64,
    pub packets_dropped_duplicate: u64,
    pub packets_dropped_overflow: u64,
    pub fec_recoveries: u64,
    pub plc_frames: u64,
    pub dtx_silence_frames: u64,
    pub target_frames: usize,
    pub buffered_frames: usize,
    pub jitter_ms: f64,
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum BufferedEntry {
    Audio {
        opus_data: Vec<u8>,
        timestamp_samples: u64,
    },
    Silence,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum JitterState {
    Idle,
    Priming,
    Playing,
    DtxSilence { last_silence_seq: u32 },
}

/// Signed sequence difference `a - b` modulo `2^32`, safe across `u32::MAX -> 0`
/// wraparound for distances under `2^31`.
pub const fn seq_diff(a: u32, b: u32) -> i32 {
    a.wrapping_sub(b) as i32
}

/// Wraparound-safe ordering of two `u32` sequence numbers.
pub fn seq_cmp(a: u32, b: u32) -> Ordering {
    seq_diff(a, b).cmp(&0)
}

/// Adaptive jitter buffer supporting out-of-order reassembly, RFC 3550 EWMA
/// jitter estimation, in-band FEC lookahead, PLC tracking, DTX target decay,
/// unconditional post-stall resync, and AV lip-sync target offsets.
#[derive(Debug)]
pub struct JitterBuffer {
    config: JitterConfig,
    state: JitterState,
    buffer: HashMap<u32, BufferedEntry>,
    next_seq: u32,
    priming_ticks: usize,
    target_frames: usize,
    extra_target_frames: usize,
    consecutive_plc: u32,
    steady_frames: u32,
    dtx_silence_ticks: u32,
    jitter_ms: f64,
    last_transit: Option<(u32, f64)>,
    last_played_timestamp_samples: Option<u64>,
    packets_received: u64,
    packets_played: u64,
    packets_dropped_late: u64,
    packets_dropped_duplicate: u64,
    packets_dropped_overflow: u64,
    fec_recoveries: u64,
    plc_frames: u64,
    dtx_silence_frames: u64,
}

impl JitterBuffer {
    /// Creates a new [`JitterBuffer`] from a validated [`JitterConfig`].
    pub fn new(config: JitterConfig) -> Self {
        assert!(
            config.min_frames >= 1
                && config.min_frames <= config.initial_frames
                && config.initial_frames <= config.max_frames
                && config.max_frames <= HARD_MAX_JITTER_FRAMES
                && config.frame_duration_ms > 0,
            "Invalid JitterConfig bounds: {config:?}",
        );
        Self {
            config,
            state: JitterState::Idle,
            buffer: HashMap::with_capacity(config.max_frames * 2),
            next_seq: 0,
            priming_ticks: 0,
            target_frames: config.initial_frames,
            extra_target_frames: 0,
            consecutive_plc: 0,
            steady_frames: 0,
            dtx_silence_ticks: 0,
            jitter_ms: 0.0,
            last_transit: None,
            last_played_timestamp_samples: None,
            packets_received: 0,
            packets_played: 0,
            packets_dropped_late: 0,
            packets_dropped_duplicate: 0,
            packets_dropped_overflow: 0,
            fec_recoveries: 0,
            plc_frames: 0,
            dtx_silence_frames: 0,
        }
    }

    /// Returns the active [`JitterConfig`].
    pub const fn config(&self) -> JitterConfig {
        self.config
    }

    /// Returns the base adaptive target playout depth in frames.
    pub const fn target_frames(&self) -> usize {
        self.target_frames
    }

    /// Returns the effective target playout depth including any AV lip-sync
    /// early-audio guard offset, clamped to `config.max_frames`.
    pub fn effective_target_frames(&self) -> usize {
        self.target_frames
            .saturating_add(self.extra_target_frames)
            .min(self.config.max_frames)
    }

    /// Sets an extra target depth offset (in frames) requested by AV lip-sync
    /// to smoothly absorb early audio via PI fractional resampling.
    pub fn set_extra_target_frames(&mut self, extra_frames: usize) {
        self.extra_target_frames = extra_frames;
    }

    /// Returns the current RFC 3550 EWMA arrival jitter estimate in ms.
    pub const fn jitter_ms(&self) -> f64 {
        self.jitter_ms
    }

    /// Returns `true` when in idle or DTX silence state.
    pub const fn is_in_dtx_silence(&self) -> bool {
        matches!(
            self.state,
            JitterState::Idle | JitterState::DtxSilence { .. }
        )
    }

    /// Returns `true` when actively playing decoded audio frames.
    pub const fn is_playing(&self) -> bool {
        matches!(self.state, JitterState::Playing)
    }

    /// Returns the number of audio frames currently buffered.
    pub fn buffered_audio_frames(&self) -> usize {
        self.buffered_audio_count()
    }

    /// Returns `true` if `next_seq` holds a ready audio frame.
    pub fn has_next_audio_ready(&self) -> bool {
        matches!(
            self.buffer.get(&self.next_seq),
            Some(BufferedEntry::Audio { .. })
        )
    }

    /// Returns the sample timestamp of the most recently played audio packet.
    pub const fn last_played_timestamp_samples(&self) -> Option<u64> {
        self.last_played_timestamp_samples
    }

    /// Returns a diagnostic snapshot of buffer statistics.
    pub fn stats(&self) -> JitterStats {
        JitterStats {
            packets_received: self.packets_received,
            packets_played: self.packets_played,
            packets_dropped_late: self.packets_dropped_late,
            packets_dropped_duplicate: self.packets_dropped_duplicate,
            packets_dropped_overflow: self.packets_dropped_overflow,
            fec_recoveries: self.fec_recoveries,
            plc_frames: self.plc_frames,
            dtx_silence_frames: self.dtx_silence_frames,
            target_frames: self.target_frames,
            buffered_frames: self.buffer.len(),
            jitter_ms: self.jitter_ms,
        }
    }

    fn desired_target_from_jitter(&self) -> usize {
        // Reserve 2x the EWMA jitter margin in frames (flooring so sub-half-frame
        // steady jitter cleanly decays back to `min_frames`).
        let extra =
            ((self.jitter_ms * 2.0) / f64::from(self.config.frame_duration_ms)).floor() as usize;
        self.config
            .min_frames
            .saturating_add(extra)
            .clamp(self.config.min_frames, self.config.max_frames)
    }

    fn apply_ewma_jitter_sample(&mut self, seq_delta: i32, actual_ms: f64) {
        let expected_ms = f64::from(seq_delta) * f64::from(self.config.frame_duration_ms);
        let transit_diff = (actual_ms - expected_ms).abs();
        // RFC 3550 Section 6.4.1 EWMA estimator with 1/16 smoothing factor.
        self.jitter_ms += (transit_diff - self.jitter_ms) / 16.0;
        let desired = self.desired_target_from_jitter();
        if desired > self.target_frames {
            self.target_frames = desired;
            self.steady_frames = 0;
        }
    }

    fn update_jitter_estimate(&mut self, seq: u32, arrival: Duration) {
        let now_ms = arrival.as_secs_f64() * 1000.0;
        let Some((prev_seq, prev_ms)) = self.last_transit else {
            self.last_transit = Some((seq, now_ms));
            return;
        };

        let seq_delta = seq_diff(seq, prev_seq);
        if seq_delta == 0 {
            return;
        }
        if seq_delta.unsigned_abs() <= MAX_JITTER_ESTIMATE_SEQ_STEP {
            self.apply_ewma_jitter_sample(seq_delta, now_ms - prev_ms);
        }
        if seq_delta > 0 || seq_delta.unsigned_abs() > MAX_JITTER_ESTIMATE_SEQ_STEP {
            self.last_transit = Some((seq, now_ms));
        }
    }

    fn bump_target_on_impairment(&mut self) {
        if self.target_frames < self.config.max_frames {
            self.target_frames += 1;
        }
        self.steady_frames = 0;
    }

    fn buffered_audio_count(&self) -> usize {
        self.buffer
            .values()
            .filter(|entry| matches!(entry, BufferedEntry::Audio { .. }))
            .count()
    }

    /// Returns `true` if any explicit `Frame::Silence` marker is buffered.
    pub fn has_buffered_silence(&self) -> bool {
        self.buffer
            .values()
            .any(|entry| matches!(entry, BufferedEntry::Silence))
    }

    fn enforce_hard_buffer_cap(&mut self) {
        let cap = self.config.max_frames * 2;
        while self.buffer.len() > cap {
            let Some(&oldest_seq) = self.buffer.keys().min_by(|&&a, &&b| seq_cmp(a, b)) else {
                break;
            };
            self.buffer.remove(&oldest_seq);
            self.packets_dropped_overflow += 1;
            if seq_diff(oldest_seq, self.next_seq) >= 0 {
                self.next_seq = oldest_seq.wrapping_add(1);
            }
        }
    }

    /// Drops any buffered audio packets matching `is_stale(timestamp_samples)`
    /// (for example post-hiccup audio trailing live video by `> 200 ms`),
    /// advancing `next_seq` cleanly past shed packets.
    pub fn drop_stale_audio(&mut self, mut is_stale: impl FnMut(u64) -> bool) -> usize {
        let mut stale_seqs: Vec<u32> = self
            .buffer
            .iter()
            .filter_map(|(&seq, entry)| match entry {
                BufferedEntry::Audio {
                    timestamp_samples, ..
                } if is_stale(*timestamp_samples) => Some(seq),
                _ => None,
            })
            .collect();
        if stale_seqs.is_empty() {
            return 0;
        }
        stale_seqs.sort_by(|&a, &b| seq_cmp(a, b));
        for &seq in &stale_seqs {
            self.buffer.remove(&seq);
            self.packets_dropped_overflow += 1;
            if seq_diff(seq, self.next_seq) >= 0 {
                self.next_seq = seq.wrapping_add(1);
            }
        }
        stale_seqs.len()
    }

    /// Inserts a received Opus audio packet into the jitter buffer using a
    /// synthetic sample timestamp derived from `seq`.
    pub fn push_audio(&mut self, seq: u32, opus_data: Vec<u8>, arrival: Duration) {
        let samples_per_ch = u64::from(self.config.frame_duration_ms) * 48;
        self.push_audio_ts(seq, u64::from(seq) * samples_per_ch, opus_data, arrival);
    }

    /// Inserts a received Opus audio packet with its wire `timestamp_samples`.
    pub fn push_audio_ts(
        &mut self,
        seq: u32,
        timestamp_samples: u64,
        opus_data: Vec<u8>,
        arrival: Duration,
    ) {
        self.packets_received += 1;
        let now_ms = arrival.as_secs_f64() * 1000.0;

        match self.state {
            JitterState::Idle => {
                self.buffer.clear();
                self.next_seq = seq;
                self.priming_ticks = 0;
                self.consecutive_plc = 0;
                self.dtx_silence_ticks = 0;
                self.last_transit = Some((seq, now_ms));
                self.buffer.insert(
                    seq,
                    BufferedEntry::Audio {
                        opus_data,
                        timestamp_samples,
                    },
                );
                self.state = JitterState::Priming;
            },
            JitterState::DtxSilence { last_silence_seq } => {
                if seq_diff(seq, last_silence_seq) <= 0 {
                    self.packets_dropped_late += 1;
                    return;
                }
                // Fresh talkspurt after DTX silence: reset arrival baseline so
                // idle clock drift does not look like a jitter spike.
                self.buffer.clear();
                self.next_seq = seq;
                self.priming_ticks = 0;
                self.consecutive_plc = 0;
                self.dtx_silence_ticks = 0;
                self.last_transit = Some((seq, now_ms));
                self.buffer.insert(
                    seq,
                    BufferedEntry::Audio {
                        opus_data,
                        timestamp_samples,
                    },
                );
                self.state = JitterState::Priming;
            },
            JitterState::Priming => {
                self.update_jitter_estimate(seq, arrival);
                if self.buffer.contains_key(&seq) {
                    self.packets_dropped_duplicate += 1;
                    return;
                }
                let diff = seq_diff(seq, self.next_seq);
                if diff < 0 {
                    if diff.unsigned_abs() <= self.config.max_frames as u32 {
                        self.next_seq = seq;
                    } else {
                        self.packets_dropped_late += 1;
                        return;
                    }
                } else if diff >= (self.config.max_frames * 2) as i32 {
                    self.packets_dropped_overflow += 1;
                    return;
                }
                self.buffer.insert(
                    seq,
                    BufferedEntry::Audio {
                        opus_data,
                        timestamp_samples,
                    },
                );
                self.enforce_hard_buffer_cap();
            },
            JitterState::Playing => {
                if self.consecutive_plc > self.config.max_plc_frames && self.buffer.is_empty() {
                    // Unconditionally resync after a link stall that already
                    // faded cleanly to digital silence, regardless of `diff`
                    // (sender and receiver clocks advance together during stalls).
                    self.next_seq = seq;
                    self.priming_ticks = 0;
                    self.consecutive_plc = 0;
                    self.last_transit = Some((seq, now_ms));
                    self.buffer.insert(
                        seq,
                        BufferedEntry::Audio {
                            opus_data,
                            timestamp_samples,
                        },
                    );
                    self.state = JitterState::Priming;
                    return;
                }

                let diff = seq_diff(seq, self.next_seq);
                self.update_jitter_estimate(seq, arrival);

                if diff < 0 {
                    self.packets_dropped_late += 1;
                    if diff.unsigned_abs() <= self.config.max_frames as u32 {
                        self.bump_target_on_impairment();
                    }
                    return;
                }
                if self.buffer.contains_key(&seq) {
                    self.packets_dropped_duplicate += 1;
                    return;
                }
                if diff >= (self.config.max_frames * 2) as i32 {
                    self.packets_dropped_overflow += 1;
                    return;
                }
                self.buffer.insert(
                    seq,
                    BufferedEntry::Audio {
                        opus_data,
                        timestamp_samples,
                    },
                );
                self.enforce_hard_buffer_cap();
            },
        }
    }

    /// Inserts an explicit DTX `Frame::Silence` marker at sequence `seq`.
    pub fn push_silence(&mut self, seq: u32, _arrival: Duration) {
        match self.state {
            JitterState::Idle => {
                self.dtx_silence_ticks = 0;
                self.state = JitterState::DtxSilence {
                    last_silence_seq: seq,
                };
            },
            JitterState::DtxSilence { last_silence_seq } => {
                if seq_diff(seq, last_silence_seq) > 0 {
                    self.state = JitterState::DtxSilence {
                        last_silence_seq: seq,
                    };
                }
            },
            JitterState::Priming | JitterState::Playing => {
                let diff = seq_diff(seq, self.next_seq);
                if diff < 0 {
                    return;
                }
                if diff >= (self.config.max_frames * 2) as i32 {
                    if self.buffer.is_empty() && self.consecutive_plc > self.config.max_plc_frames {
                        self.consecutive_plc = 0;
                        self.last_transit = None;
                        self.dtx_silence_ticks = 0;
                        self.state = JitterState::DtxSilence {
                            last_silence_seq: seq,
                        };
                    }
                    return;
                }
                self.buffer.entry(seq).or_insert(BufferedEntry::Silence);
                self.enforce_hard_buffer_cap();
            },
        }
    }

    fn apply_catchup_trim(&mut self) {
        let drop_limit =
            (self.effective_target_frames() + CATCHUP_SLACK_FRAMES).min(self.config.max_frames);
        if self.buffered_audio_count() > drop_limit
            && !matches!(
                self.buffer.get(&self.next_seq),
                Some(BufferedEntry::Silence)
            )
        {
            if self.buffer.remove(&self.next_seq).is_some() {
                self.packets_dropped_overflow += 1;
            }
            self.next_seq = self.next_seq.wrapping_add(1);
        }
        while self.buffered_audio_count() > self.config.max_frames
            && !matches!(
                self.buffer.get(&self.next_seq),
                Some(BufferedEntry::Silence)
            )
        {
            if self.buffer.remove(&self.next_seq).is_some() {
                self.packets_dropped_overflow += 1;
            }
            self.next_seq = self.next_seq.wrapping_add(1);
        }
    }

    fn transition_on_silence_marker(&mut self, silence_seq: u32) {
        self.next_seq = silence_seq.wrapping_add(1);
        self.consecutive_plc = 0;
        self.last_transit = None;
        self.buffer.retain(|&s, _| seq_diff(s, silence_seq) > 0);
        if let Some(earliest_audio_seq) = self
            .buffer
            .iter()
            .filter_map(|(&s, entry)| matches!(entry, BufferedEntry::Audio { .. }).then_some(s))
            .min_by(|&a, &b| seq_cmp(a, b))
        {
            // Prune any intermediate Silence keepalive markers behind
            // `earliest_audio_seq` so `has_buffered_silence()` cannot bypass
            // `Priming` on the next tick.
            self.buffer
                .retain(|&s, _| seq_diff(s, earliest_audio_seq) >= 0);
            self.next_seq = earliest_audio_seq;
            self.priming_ticks = 0;
            self.state = JitterState::Priming;
        } else {
            self.buffer.clear();
            self.dtx_silence_ticks = 0;
            self.state = JitterState::DtxSilence {
                last_silence_seq: silence_seq,
            };
        }
    }

    /// Advances the playout clock by one frame tick and returns the next
    /// [`PlayoutDecision`].
    pub fn tick_playout(&mut self) -> PlayoutDecision {
        let decay_hold = self.config.frames_per_second().max(1);
        match self.state {
            JitterState::Idle => {
                self.dtx_silence_frames += 1;
                return PlayoutDecision::Silence;
            },
            JitterState::DtxSilence { .. } => {
                self.dtx_silence_frames += 1;
                self.dtx_silence_ticks = self.dtx_silence_ticks.saturating_add(1);
                if self.dtx_silence_ticks >= decay_hold {
                    self.dtx_silence_ticks = 0;
                    self.jitter_ms *= 0.5;
                    if self.target_frames > self.config.initial_frames {
                        self.target_frames -= 1;
                    }
                }
                return PlayoutDecision::Silence;
            },
            JitterState::Priming => {
                let prime_target = self.effective_target_frames();
                let ready = self.buffer.len() >= prime_target
                    || self.has_buffered_silence()
                    || self.priming_ticks >= prime_target;
                if !ready {
                    self.priming_ticks += 1;
                    self.dtx_silence_frames += 1;
                    return PlayoutDecision::Silence;
                }
                self.state = JitterState::Playing;
            },
            JitterState::Playing => {},
        }

        self.apply_catchup_trim();

        match self.buffer.remove(&self.next_seq) {
            Some(BufferedEntry::Audio {
                opus_data,
                timestamp_samples,
            }) => {
                self.next_seq = self.next_seq.wrapping_add(1);
                self.consecutive_plc = 0;
                self.packets_played += 1;
                self.last_played_timestamp_samples = Some(timestamp_samples);

                if self.desired_target_from_jitter() < self.target_frames {
                    self.steady_frames = self.steady_frames.saturating_add(1);
                    if self.steady_frames >= decay_hold {
                        self.target_frames = (self.target_frames - 1).max(self.config.min_frames);
                        self.steady_frames = 0;
                    }
                } else {
                    self.steady_frames = 0;
                }
                PlayoutDecision::DecodePacket(opus_data)
            },
            Some(BufferedEntry::Silence) => {
                let silence_seq = self.next_seq;
                self.transition_on_silence_marker(silence_seq);
                self.dtx_silence_frames += 1;
                PlayoutDecision::Silence
            },
            None => {
                let next_plus_one = self.next_seq.wrapping_add(1);
                if let Some(BufferedEntry::Audio {
                    opus_data: next_pkt,
                    ..
                }) = self.buffer.get(&next_plus_one)
                {
                    let fec_pkt = next_pkt.clone();
                    self.next_seq = next_plus_one;
                    self.consecutive_plc = 0;
                    self.steady_frames = 0;
                    self.fec_recoveries += 1;
                    PlayoutDecision::DecodeFec(fec_pkt)
                } else {
                    self.next_seq = next_plus_one;
                    self.consecutive_plc = self.consecutive_plc.saturating_add(1);
                    self.steady_frames = 0;
                    if self.consecutive_plc == 1 {
                        self.bump_target_on_impairment();
                    }
                    self.plc_frames += 1;
                    PlayoutDecision::ConcealLoss {
                        consecutive_plc: self.consecutive_plc,
                    }
                }
            },
        }
    }
}

fn hermite4(y0: f64, y1: f64, y2: f64, y3: f64, t: f64) -> f64 {
    let a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
    let a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let a2 = -0.5 * y0 + 0.5 * y2;
    let a3 = y1;
    ((a0 * t + a1) * t + a2) * t + a3
}

/// Pure-Rust PI-controlled 4-tap cubic Hermite (Catmull-Rom) fractional
/// resampler steering playback speed within `[0.995x, 1.005x]` (`±0.5%`,
/// imperceptible pitch shift) to absorb remote-vs-local crystal drift and
/// smoothly expand or shrink jitter occupancy without whole-frame drops or PLC.
#[derive(Debug, Clone)]
pub struct FractionalResampler {
    channels: usize,
    // Interleaved PCM FIFO preceded by 1 history sample-frame so `read_frame`
    // is always `>= 1` and `input[(read_frame - 1) * channels..]` holds `y0`.
    input: Vec<i16>,
    read_frame: usize,
    phase: f64,
    ratio: f64,
    integral: f64,
}

impl FractionalResampler {
    /// Creates a new [`FractionalResampler`] for `channels` (`1` or `2`).
    pub fn new(channels: usize) -> Self {
        assert!(channels > 0, "channels must be non-zero");
        Self {
            channels,
            input: vec![0i16; channels],
            read_frame: 1,
            phase: 0.0,
            ratio: 1.0,
            integral: 0.0,
        }
    }

    /// Resets buffered samples, phase, and PI controller state cleanly.
    pub fn reset(&mut self) {
        self.input.clear();
        self.input.resize(self.channels, 0);
        self.read_frame = 1;
        self.phase = 0.0;
        self.ratio = 1.0;
        self.integral = 0.0;
    }

    /// Returns the current playback speed ratio (`0.995..=1.005`).
    pub const fn ratio(&self) -> f64 {
        self.ratio
    }

    /// Returns the number of unread input sample-frames available.
    pub fn available_frames(&self) -> usize {
        (self.input.len() / self.channels).saturating_sub(self.read_frame)
    }

    /// Appends one interleaved PCM frame to the resampler FIFO.
    pub fn push_pcm(&mut self, pcm: &[i16]) {
        assert!(
            pcm.len().is_multiple_of(self.channels),
            "PCM length {} must be a multiple of channels {}",
            pcm.len(),
            self.channels,
        );
        self.compact_if_needed();
        self.input.extend_from_slice(pcm);
    }

    /// Updates the PI playback speed ratio from `error_frames = observed - target`.
    ///
    /// Positive error (buffer fuller than target) increases ratio above `1.0`
    /// to drain smoothly; negative error decreases ratio below `1.0` to refill
    /// smoothly while `Playing`.
    pub fn update_pi(&mut self, error_frames: f64) {
        self.integral =
            (self.integral + PI_KI * error_frames).clamp(-PI_INTEGRAL_CLAMP, PI_INTEGRAL_CLAMP);
        let raw = 1.0 + PI_KP * error_frames + self.integral;
        let clamped = raw.clamp(MIN_RESAMPLE_RATIO, MAX_RESAMPLE_RATIO);
        self.ratio = if (clamped - 1.0).abs() < UNITY_RATIO_EPSILON {
            1.0
        } else {
            clamped
        };
    }

    /// Returns the input sample-frames needed to synthesize `out_frames` at the
    /// current ratio without running dry.
    pub fn required_input_frames(&self, out_frames: usize) -> usize {
        if self.is_unity() {
            out_frames
        } else {
            (self.phase + (out_frames as f64) * self.ratio).ceil() as usize + 2
        }
    }

    fn is_unity(&self) -> bool {
        (self.ratio - 1.0).abs() < UNITY_RATIO_EPSILON && self.phase == 0.0
    }

    fn compact_if_needed(&mut self) {
        if self.read_frame > RESAMPLER_COMPACT_THRESHOLD_FRAMES {
            let drop_frames = self.read_frame - 1;
            self.input.drain(..drop_frames * self.channels);
            self.read_frame = 1;
        }
    }

    /// Synthesizes `out.len() / channels` output sample-frames into `out`.
    pub fn synthesize(&mut self, out: &mut [i16]) {
        assert!(
            out.len().is_multiple_of(self.channels),
            "Output PCM length {} must be a multiple of channels {}",
            out.len(),
            self.channels,
        );
        let out_frames = out.len() / self.channels;
        let total_frames = self.input.len() / self.channels;

        if self.is_unity() && self.available_frames() >= out_frames {
            let start = self.read_frame * self.channels;
            let end = start + out.len();
            out.copy_from_slice(&self.input[start..end]);
            self.read_frame += out_frames;
            self.compact_if_needed();
            return;
        }

        let ch = self.channels;
        for out_idx in 0..out_frames {
            let i = self.read_frame;
            if i >= total_frames {
                for c in 0..ch {
                    out[out_idx * ch + c] = 0;
                }
                continue;
            }
            let t = self.phase;
            for c in 0..ch {
                let sample = if i + 2 < total_frames {
                    let y0 = f64::from(self.input[(i - 1) * ch + c]);
                    let y1 = f64::from(self.input[i * ch + c]);
                    let y2 = f64::from(self.input[(i + 1) * ch + c]);
                    let y3 = f64::from(self.input[(i + 2) * ch + c]);
                    hermite4(y0, y1, y2, y3, t)
                } else if i + 1 < total_frames {
                    let y1 = f64::from(self.input[i * ch + c]);
                    let y2 = f64::from(self.input[(i + 1) * ch + c]);
                    y1 + (y2 - y1) * t
                } else {
                    f64::from(self.input[i * ch + c])
                };
                out[out_idx * ch + c] = sample
                    .round()
                    .clamp(f64::from(i16::MIN), f64::from(i16::MAX))
                    as i16;
            }
            let next_pos = self.phase + self.ratio;
            let advance = next_pos.floor() as usize;
            self.read_frame = (self.read_frame + advance).min(total_frames);
            self.phase = next_pos - (advance as f64);
        }
        self.compact_if_needed();
    }
}

/// Shared playout driver combining [`JitterBuffer`], [`AudioDecoder`],
/// [`FractionalResampler`], clickless PLC fade-out & resume fade-in, and
/// [`AudioPlayback`] idle-pause.
pub(crate) struct PlayoutDriver<D: AudioDecoder, P: AudioPlayback> {
    pub(crate) jitter: JitterBuffer,
    pub(crate) decoder: D,
    pub(crate) playback: P,
    channels: usize,
    frame_duration: FrameDuration,
    idle_pause_frames: u32,
    consecutive_silence_frames: u32,
    needs_resume_fade_in: bool,
    resampler: FractionalResampler,
    decode_buf: Vec<i16>,
    out_buf: Vec<i16>,
    reinit_drop_until: Option<BootTime>,
    label: &'static str,
}

impl<D: AudioDecoder, P: AudioPlayback> PlayoutDriver<D, P> {
    pub(crate) fn new(
        jitter: JitterBuffer,
        decoder: D,
        playback: P,
        frame_duration: FrameDuration,
        idle_pause_frames: u32,
        label: &'static str,
    ) -> Self {
        let layout: ChannelLayout = decoder.layout();
        assert_eq!(
            layout,
            playback.layout(),
            "PlayoutDriver decoder layout ({layout:?}) must match playback layout ({:?}).",
            playback.layout(),
        );
        let channels = usize::from(layout.channels());
        let frame_samples = layout.frame_samples(frame_duration);
        Self {
            jitter,
            decoder,
            playback,
            channels,
            frame_duration,
            idle_pause_frames,
            consecutive_silence_frames: 0,
            needs_resume_fade_in: true,
            resampler: FractionalResampler::new(channels),
            decode_buf: vec![0i16; frame_samples],
            out_buf: vec![0i16; frame_samples],
            reinit_drop_until: None,
            label,
        }
    }

    pub(crate) const fn frame_interval(&self) -> Duration {
        self.frame_duration.as_duration()
    }

    pub(crate) fn is_parked_idle(&self) -> bool {
        self.jitter.is_in_dtx_silence()
            && self.resampler.available_frames() == 0
            && !self.playback.is_active()
    }

    /// Returns total audio currently queued across `JitterBuffer` and
    /// `FractionalResampler` in microseconds (for AV lip-sync telemetry).
    pub(crate) fn queued_playout_us(&self) -> u64 {
        let jitter_us = (self.jitter.buffered_audio_frames() as u64)
            * u64::from(self.frame_duration.duration_ms())
            * 1000;
        let resampler_us = (self.resampler.available_frames() as u64 * 1_000_000) / 48_000;
        jitter_us.saturating_add(resampler_us)
    }

    /// Returns `true` while dropping frames during a post-reinit latency snap
    /// window so playback returns to live after a local device stall/reinit.
    pub(crate) fn in_reinit_drop_window(&self, now: BootTime) -> bool {
        self.reinit_drop_until.is_some_and(|until| now < until)
    }

    pub(crate) fn pause_idle(&mut self) {
        self.resampler.reset();
        self.needs_resume_fade_in = true;
        if let Err(err) = self.playback.pause_idle() {
            debug!(
                stream = self.label,
                "Playback pause returned error: {err:#}"
            );
        }
    }

    fn handle_silence_tick(&mut self) {
        self.resampler.reset();
        self.needs_resume_fade_in = true;
        if !self.playback.is_active() {
            return;
        }
        self.consecutive_silence_frames = self.consecutive_silence_frames.saturating_add(1);
        if self.consecutive_silence_frames >= self.idle_pause_frames {
            if let Err(err) = self.playback.pause_idle() {
                warn!(
                    stream = self.label,
                    "Failed pausing idle playback stream: {err:#}"
                );
            }
            if let Err(err) = self.decoder.reset() {
                debug!(
                    stream = self.label,
                    "Decoder reset on extended silence returned error: {err:#}",
                );
            }
        } else {
            self.out_buf.fill(0);
            if let Err(err) = self.playback.write_frame(&self.out_buf) {
                warn!(
                    stream = self.label,
                    "Playback silence frame write failed: {err:#}"
                );
            }
        }
    }

    /// Decodes one frame from `JitterBuffer` into `resampler`, returning `true`
    /// if an audible/PLC frame was appended or `false` if silence/faded-out PLC.
    fn pull_one_decoded_frame(&mut self) -> bool {
        let max_plc = self.jitter.config().max_plc_frames;
        match self.jitter.tick_playout() {
            PlayoutDecision::DecodePacket(opus_data) => {
                self.consecutive_silence_frames = 0;
                if let Err(err) = self.decoder.decode_packet(&opus_data, &mut self.decode_buf) {
                    warn!(
                        stream = self.label,
                        "Opus packet decode failed ({err:#}); falling back to PLC.",
                    );
                    if let Err(plc_err) = self.decoder.decode_plc(&mut self.decode_buf) {
                        warn!(
                            stream = self.label,
                            "Fallback PLC decode failed: {plc_err:#}"
                        );
                        self.decode_buf.fill(0);
                    }
                }
                if self.needs_resume_fade_in {
                    apply_resume_fade_in(
                        &mut self.decode_buf,
                        self.channels,
                        DEFAULT_RESUME_FADE_SAMPLES_PER_CH,
                    );
                    self.needs_resume_fade_in = false;
                }
                self.resampler.push_pcm(&self.decode_buf);
                true
            },
            PlayoutDecision::DecodeFec(next_packet) => {
                self.consecutive_silence_frames = 0;
                if let Err(err) = self.decoder.decode_fec(&next_packet, &mut self.decode_buf) {
                    debug!(
                        stream = self.label,
                        "Opus FEC decode failed ({err:#}); falling back to PLC.",
                    );
                    if let Err(plc_err) = self.decoder.decode_plc(&mut self.decode_buf) {
                        warn!(
                            stream = self.label,
                            "Fallback PLC decode failed: {plc_err:#}"
                        );
                        self.decode_buf.fill(0);
                    }
                }
                if self.needs_resume_fade_in {
                    apply_resume_fade_in(
                        &mut self.decode_buf,
                        self.channels,
                        DEFAULT_RESUME_FADE_SAMPLES_PER_CH,
                    );
                    self.needs_resume_fade_in = false;
                }
                self.resampler.push_pcm(&self.decode_buf);
                true
            },
            PlayoutDecision::ConcealLoss { consecutive_plc } => {
                if consecutive_plc <= max_plc.saturating_add(1) {
                    self.consecutive_silence_frames = 0;
                    if let Err(err) = self.decoder.decode_plc(&mut self.decode_buf) {
                        warn!(stream = self.label, "Opus PLC decode failed: {err:#}");
                        self.decode_buf.fill(0);
                    }
                    apply_plc_fade_out(
                        &mut self.decode_buf,
                        self.channels,
                        consecutive_plc,
                        max_plc,
                    );
                    if consecutive_plc == max_plc.saturating_add(1) {
                        // Next recovered audio frame after a faded-out PLC ramp
                        // must fade back in smoothly.
                        self.needs_resume_fade_in = true;
                    }
                    self.resampler.push_pcm(&self.decode_buf);
                    true
                } else {
                    false
                }
            },
            PlayoutDecision::Silence => false,
        }
    }

    pub(crate) fn tick_once(&mut self) {
        let out_frames = self.frame_duration.samples_per_ch();

        // Ensure at least one decoded frame is queued when starting empty.
        if self.resampler.available_frames() == 0 && !self.pull_one_decoded_frame() {
            self.handle_silence_tick();
            return;
        }

        // Update PI resampling ratio only during active continuous playback
        // (not when draining into an explicit DTX Silence marker).
        if self.jitter.is_playing() && !self.jitter.has_buffered_silence() {
            let remaining_after_play = self.jitter.buffered_audio_frames() as f64
                + ((self.resampler.available_frames() as f64) - (out_frames as f64))
                    / (out_frames as f64);
            let target_remaining = self.jitter.effective_target_frames().saturating_sub(1) as f64;
            self.resampler
                .update_pi(remaining_after_play - target_remaining);
        }

        // Pull an extra decoded frame only when needed for resampling (> 1.0x
        // speed or Hermite lookahead) and audio is actually ready in `jitter`,
        // avoiding spurious PLC on talkspurt boundaries.
        let needed = self.resampler.required_input_frames(out_frames);
        if self.resampler.available_frames() < needed && self.jitter.has_next_audio_ready() {
            let _ = self.pull_one_decoded_frame();
        }

        // If resampling left only a tiny stub below half a frame with no more
        // audio available, pull once more from `jitter` (either next audio,
        // PLC, or Silence transition).
        if self.resampler.available_frames() < out_frames / 2 && !self.pull_one_decoded_frame() {
            self.handle_silence_tick();
            return;
        }

        self.resampler.synthesize(&mut self.out_buf);

        let write_start = BootTime::now();
        if let Err(err) = self.playback.write_frame(&self.out_buf) {
            warn!(stream = self.label, "Playback write failed: {err:#}");
            let blocked = write_start.elapsed();
            if !blocked.is_zero() {
                self.reinit_drop_until = Some(BootTime::now() + blocked);
            }
        } else {
            let write_elapsed = write_start.elapsed();
            if write_elapsed > self.frame_interval() * 2 {
                // Playback helper stalled/reinitialized: drop arriving frames
                // for the duration spent blocked so audio snaps back to live.
                self.reinit_drop_until = Some(BootTime::now() + write_elapsed);
            }
        }
    }

    pub(crate) fn advance_ticks(&mut self, next_tick: &mut Option<BootTime>, now: BootTime) {
        let interval = self.frame_interval();
        if let Some(tick_due) = *next_tick {
            if now >= tick_due {
                let mut due = tick_due;
                let mut ran = 0usize;
                while now >= due && ran < MAX_TICKS_PER_WAKE && !self.is_parked_idle() {
                    self.tick_once();
                    due += interval;
                    ran += 1;
                }
                if self.is_parked_idle() {
                    *next_tick = None;
                } else if now.saturating_duration_since(due) > interval * 4 {
                    // Resync after system suspend or severe host stall.
                    *next_tick = Some(BootTime::now() + interval);
                } else {
                    *next_tick = Some(due);
                }
            }
        } else if !self.is_parked_idle() {
            self.tick_once();
            if !self.is_parked_idle() {
                *next_tick = Some(now + interval);
            }
        }
    }
}
