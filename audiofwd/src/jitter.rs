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

//! Pure-Rust adaptive jitter buffer and FEC/PLC/DTX playout state machine for
//! 20 ms stereo Opus frames.

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::HashMap;
use std::time::Duration;

use anyhow::Result;
use anyhow::bail;

use crate::codec::MAX_PLC_FRAMES;
use crate::protocol::FRAME_DURATION_MS;

#[cfg(test)]
#[path = "jitter_tests.rs"]
mod tests;

/// Default minimum adaptive jitter buffer depth (`2 * 20 ms = 40 ms`).
pub const DEFAULT_MIN_JITTER_FRAMES: usize = 2;

/// Default maximum adaptive jitter buffer depth (`12 * 20 ms = 240 ms`).
pub const DEFAULT_MAX_JITTER_FRAMES: usize = 12;

/// Default initial priming depth (`3 * 20 ms = 60 ms`).
pub const DEFAULT_INITIAL_JITTER_FRAMES: usize = 3;

/// Hard upper cap on configurable maximum jitter depth (`64 * 20 ms = 1280 ms`).
pub const HARD_MAX_JITTER_FRAMES: usize = 64;

const CATCHUP_SLACK_FRAMES: usize = 2;
const DECAY_HOLD_FRAMES: u32 = 50; // 1000 ms of clean playback per 1-frame decay step
const MAX_JITTER_ESTIMATE_SEQ_STEP: i32 = 64;

/// Configuration parameters for [`JitterBuffer`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct JitterConfig {
    /// Minimum target playout depth in 20 ms frames.
    pub min_frames: usize,
    /// Maximum target playout depth in 20 ms frames.
    pub max_frames: usize,
    /// Initial priming playout depth in 20 ms frames.
    pub initial_frames: usize,
    /// Maximum consecutive PLC frames played at full gain before fade-out.
    pub max_plc_frames: u32,
}

impl Default for JitterConfig {
    fn default() -> Self {
        Self {
            min_frames: DEFAULT_MIN_JITTER_FRAMES,
            max_frames: DEFAULT_MAX_JITTER_FRAMES,
            initial_frames: DEFAULT_INITIAL_JITTER_FRAMES,
            max_plc_frames: MAX_PLC_FRAMES,
        }
    }
}

impl JitterConfig {
    /// Validates and constructs a [`JitterConfig`].
    pub fn try_new(
        min_frames: usize,
        max_frames: usize,
        initial_frames: usize,
        max_plc_frames: u32,
    ) -> Result<Self> {
        if min_frames == 0 {
            bail!("min_frames must be at least 1.");
        }
        if max_frames < min_frames {
            bail!("max_frames ({max_frames}) must be >= min_frames ({min_frames}).");
        }
        if max_frames > HARD_MAX_JITTER_FRAMES {
            bail!("max_frames ({max_frames}) exceeds hard limit {HARD_MAX_JITTER_FRAMES}.",);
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
        })
    }
}

/// Playout action returned by [`JitterBuffer::tick_playout`] on each 20 ms tick.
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
    Audio(Vec<u8>),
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
/// jitter estimation, in-band FEC lookahead, PLC tracking, and clean DTX
/// silence/resume transitions without spurious PLC.
#[derive(Debug)]
pub struct JitterBuffer {
    config: JitterConfig,
    state: JitterState,
    buffer: HashMap<u32, BufferedEntry>,
    next_seq: u32,
    priming_ticks: usize,
    target_frames: usize,
    consecutive_plc: u32,
    steady_frames: u32,
    jitter_ms: f64,
    last_transit: Option<(u32, f64)>,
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
                && config.max_frames <= HARD_MAX_JITTER_FRAMES,
            "Invalid JitterConfig bounds: {config:?}",
        );
        Self {
            config,
            state: JitterState::Idle,
            buffer: HashMap::with_capacity(config.max_frames * 2),
            next_seq: 0,
            priming_ticks: 0,
            target_frames: config.initial_frames,
            consecutive_plc: 0,
            steady_frames: 0,
            jitter_ms: 0.0,
            last_transit: None,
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

    /// Returns the current adaptive target playout depth in frames.
    pub const fn target_frames(&self) -> usize {
        self.target_frames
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
        // Reserve 2x the EWMA jitter margin in 20 ms frames (flooring so
        // sub-10 ms steady jitter cleanly decays back to `min_frames`).
        let extra = ((self.jitter_ms * 2.0) / f64::from(FRAME_DURATION_MS)).floor() as usize;
        self.config
            .min_frames
            .saturating_add(extra)
            .clamp(self.config.min_frames, self.config.max_frames)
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
        if seq_delta.abs() <= MAX_JITTER_ESTIMATE_SEQ_STEP {
            let expected_ms = f64::from(seq_delta) * f64::from(FRAME_DURATION_MS);
            let actual_ms = now_ms - prev_ms;
            let transit_diff = (actual_ms - expected_ms).abs();
            // RFC 3550 Section 6.4.1 EWMA estimator with 1/16 smoothing factor.
            self.jitter_ms += (transit_diff - self.jitter_ms) / 16.0;
            let desired = self.desired_target_from_jitter();
            if desired > self.target_frames {
                self.target_frames = desired;
                self.steady_frames = 0;
            }
        }
        if seq_delta > 0 || seq_delta.abs() > MAX_JITTER_ESTIMATE_SEQ_STEP {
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
            .filter(|entry| matches!(entry, BufferedEntry::Audio(_)))
            .count()
    }

    fn has_buffered_silence(&self) -> bool {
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

    /// Inserts a received Opus audio packet into the jitter buffer.
    pub fn push_audio(&mut self, seq: u32, opus_data: Vec<u8>, arrival: Duration) {
        self.packets_received += 1;
        let now_ms = arrival.as_secs_f64() * 1000.0;

        match self.state {
            JitterState::Idle => {
                self.buffer.clear();
                self.next_seq = seq;
                self.priming_ticks = 0;
                self.consecutive_plc = 0;
                self.last_transit = Some((seq, now_ms));
                self.buffer.insert(seq, BufferedEntry::Audio(opus_data));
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
                self.last_transit = Some((seq, now_ms));
                self.buffer.insert(seq, BufferedEntry::Audio(opus_data));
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
                    if -diff <= self.config.max_frames as i32 {
                        self.next_seq = seq;
                    } else {
                        self.packets_dropped_late += 1;
                        return;
                    }
                } else if diff >= (self.config.max_frames * 2) as i32 {
                    self.packets_dropped_overflow += 1;
                    return;
                }
                self.buffer.insert(seq, BufferedEntry::Audio(opus_data));
                self.enforce_hard_buffer_cap();
            },
            JitterState::Playing => {
                let diff = seq_diff(seq, self.next_seq);
                if self.consecutive_plc > self.config.max_plc_frames
                    && self.buffer.is_empty()
                    && diff.abs() > self.config.max_frames as i32
                {
                    // Resync cleanly after a long link stall whose playout
                    // cursor drifted past the incoming sequence window.
                    self.next_seq = seq;
                    self.priming_ticks = 0;
                    self.consecutive_plc = 0;
                    self.last_transit = Some((seq, now_ms));
                    self.buffer.insert(seq, BufferedEntry::Audio(opus_data));
                    self.state = JitterState::Priming;
                    return;
                }

                self.update_jitter_estimate(seq, arrival);

                if diff < 0 {
                    self.packets_dropped_late += 1;
                    if -diff <= self.config.max_frames as i32 {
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
                self.buffer.insert(seq, BufferedEntry::Audio(opus_data));
                self.enforce_hard_buffer_cap();
            },
        }
    }

    /// Inserts an explicit DTX `Frame::Silence` marker at sequence `seq`.
    pub fn push_silence(&mut self, seq: u32, _arrival: Duration) {
        match self.state {
            JitterState::Idle => {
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
        let drop_limit = (self.target_frames + CATCHUP_SLACK_FRAMES).min(self.config.max_frames);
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
            .filter_map(|(&s, entry)| matches!(entry, BufferedEntry::Audio(_)).then_some(s))
            .min_by(|&a, &b| seq_cmp(a, b))
        {
            self.next_seq = earliest_audio_seq;
            self.priming_ticks = 0;
            self.state = JitterState::Priming;
        } else {
            self.buffer.clear();
            self.state = JitterState::DtxSilence {
                last_silence_seq: silence_seq,
            };
        }
    }

    /// Advances the playout clock by one 20 ms frame and returns the next
    /// [`PlayoutDecision`].
    pub fn tick_playout(&mut self) -> PlayoutDecision {
        match self.state {
            JitterState::Idle | JitterState::DtxSilence { .. } => {
                self.dtx_silence_frames += 1;
                return PlayoutDecision::Silence;
            },
            JitterState::Priming => {
                let ready = self.buffer.len() >= self.target_frames
                    || self.has_buffered_silence()
                    || self.priming_ticks >= self.target_frames;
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
            Some(BufferedEntry::Audio(pkt)) => {
                self.next_seq = self.next_seq.wrapping_add(1);
                self.consecutive_plc = 0;
                self.packets_played += 1;

                if self.desired_target_from_jitter() < self.target_frames {
                    self.steady_frames = self.steady_frames.saturating_add(1);
                    if self.steady_frames >= DECAY_HOLD_FRAMES {
                        self.target_frames = (self.target_frames - 1).max(self.config.min_frames);
                        self.steady_frames = 0;
                    }
                } else {
                    self.steady_frames = 0;
                }
                PlayoutDecision::DecodePacket(pkt)
            },
            Some(BufferedEntry::Silence) => {
                let silence_seq = self.next_seq;
                self.transition_on_silence_marker(silence_seq);
                self.dtx_silence_frames += 1;
                PlayoutDecision::Silence
            },
            None => {
                let next_plus_one = self.next_seq.wrapping_add(1);
                if let Some(BufferedEntry::Audio(next_pkt)) = self.buffer.get(&next_plus_one) {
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
