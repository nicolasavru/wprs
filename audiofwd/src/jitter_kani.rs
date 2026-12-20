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

//! Kani bounded model-checking proofs for `audiofwd::JitterBuffer` sequence
//! wraparound (including the `i32::MIN` antipodal boundary), hard buffer cap,
//! post-stall resync, and `Silence` marker progress.

use std::cmp::Ordering;
use std::time::Duration;

use super::HARD_MAX_JITTER_FRAMES;
use super::JitterBuffer;
use super::JitterConfig;
use super::JitterState;
use super::PlayoutDecision;
use super::seq_cmp;
use super::seq_diff;
use crate::protocol::FrameDuration;

const KANI_MAP_CAP: usize = 3;

/// Fixed-capacity map substituting `std::collections::HashMap` exclusively
/// under `#[cfg(kani)]` so `JitterBuffer` runs without SipHash or `getrandom`.
#[derive(Debug)]
pub(super) struct KaniMap<K, V> {
    slots: [Option<(K, V)>; KANI_MAP_CAP],
    len: usize,
}

pub(super) struct KaniEntry<'a, K, V> {
    map: &'a mut KaniMap<K, V>,
    key: K,
}

impl<'a, K: Eq, V> KaniEntry<'a, K, V> {
    pub(super) fn or_insert(self, default: V) -> &'a mut V {
        let mut idx = 0;
        while idx < self.map.len {
            if let Some((k, _)) = &self.map.slots[idx]
                && *k == self.key
            {
                return &mut self.map.slots[idx].as_mut().unwrap().1;
            }
            idx += 1;
        }
        assert!(
            self.map.len < KANI_MAP_CAP,
            "KaniMap capacity exceeded ({KANI_MAP_CAP})"
        );
        let pos = self.map.len;
        self.map.slots[pos] = Some((self.key, default));
        self.map.len += 1;
        &mut self.map.slots[pos].as_mut().unwrap().1
    }
}

impl<K: Eq, V> KaniMap<K, V> {
    pub(super) fn with_capacity(_cap: usize) -> Self {
        Self {
            slots: [const { None }; KANI_MAP_CAP],
            len: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(super) fn contains_key(&self, key: &K) -> bool {
        let mut i = 0;
        while i < self.len {
            if let Some((k, _)) = &self.slots[i]
                && k == key
            {
                return true;
            }
            i += 1;
        }
        false
    }

    pub(super) fn get(&self, key: &K) -> Option<&V> {
        let mut i = 0;
        while i < self.len {
            if let Some((k, v)) = &self.slots[i]
                && k == key
            {
                return Some(v);
            }
            i += 1;
        }
        None
    }

    pub(super) fn insert(&mut self, key: K, value: V) -> Option<V> {
        let mut i = 0;
        while i < self.len {
            if let Some((k, v)) = &mut self.slots[i]
                && *k == key
            {
                return Some(std::mem::replace(v, value));
            }
            i += 1;
        }
        assert!(
            self.len < KANI_MAP_CAP,
            "KaniMap capacity exceeded ({KANI_MAP_CAP})"
        );
        let pos = self.len;
        self.slots[pos] = Some((key, value));
        self.len += 1;
        None
    }

    pub(super) fn remove(&mut self, key: &K) -> Option<V> {
        let mut i = 0;
        while i < self.len {
            if matches!(&self.slots[i], Some((k, _)) if k == key) {
                let last = self.len - 1;
                let removed = self.slots[i].take().map(|(_, v)| v);
                if i != last {
                    self.slots[i] = self.slots[last].take();
                }
                self.len = last;
                return removed;
            }
            i += 1;
        }
        None
    }

    pub(super) fn clear(&mut self) {
        let mut i = 0;
        while i < self.len {
            self.slots[i] = None;
            i += 1;
        }
        self.len = 0;
    }

    pub(super) fn retain(&mut self, mut f: impl FnMut(&K, &mut V) -> bool) {
        let mut i = 0;
        while i < self.len {
            let keep = match &mut self.slots[i] {
                Some((k, v)) => f(k, v),
                None => unreachable!("compact KaniMap prefix must be Some"),
            };
            if keep {
                i += 1;
            } else {
                let last = self.len - 1;
                self.slots[i] = None;
                if i != last {
                    self.slots[i] = self.slots[last].take();
                }
                self.len = last;
            }
        }
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &K> {
        self.slots[..self.len]
            .iter()
            .map(|slot| &slot.as_ref().unwrap().0)
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &V> {
        self.slots[..self.len]
            .iter()
            .map(|slot| &slot.as_ref().unwrap().1)
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.slots[..self.len].iter().map(|slot| {
            let (k, v) = slot.as_ref().unwrap();
            (k, v)
        })
    }

    pub(super) fn entry(&mut self, key: K) -> KaniEntry<'_, K, V> {
        KaniEntry { map: self, key }
    }
}

#[allow(dead_code)]
fn stub_backtrace_fmt(
    _: &std::backtrace::Backtrace,
    _: &mut std::fmt::Formatter<'_>,
) -> std::fmt::Result {
    Ok(())
}

#[allow(dead_code)]
fn stub_fmt_format(_: std::fmt::Arguments<'_>) -> String {
    String::new()
}

#[allow(dead_code)]
fn stub_anyhow_drop(_: &mut anyhow::Error) {}

#[allow(dead_code)]
fn stub_apply_ewma_jitter_sample(_jb: &mut JitterBuffer, _seq_delta: i32, _actual_ms: f64) {}

#[allow(dead_code)]
fn stub_desired_target_from_jitter(jb: &JitterBuffer) -> usize {
    jb.config.min_frames
}

#[allow(dead_code)]
fn stub_duration_as_secs_f64(_d: &Duration) -> f64 {
    0.0
}

#[kani::proof]
fn verify_seq_diff_and_seq_cmp_wraparound_antisymmetry() {
    let a: u32 = kani::any();
    let b: u32 = kani::any();

    assert_eq!(seq_diff(a, a), 0);
    assert_eq!(seq_cmp(a, a), Ordering::Equal);

    let d_ab = seq_diff(a, b);
    let d_ba = seq_diff(b, a);
    if a.wrapping_sub(b) == 0x8000_0000 {
        // Exact half-space boundary (`2^31`): `seq_diff == i32::MIN`, whose
        // `unsigned_abs()` is safely `0x8000_0000` without overflow.
        assert_eq!(d_ab, i32::MIN);
        assert_eq!(d_ba, i32::MIN);
        assert_eq!(d_ab.unsigned_abs(), 0x8000_0000);
    } else {
        assert_eq!(d_ab, -d_ba);
        assert_eq!(seq_cmp(a, b), seq_cmp(b, a).reverse());
    }

    // Small wraparound step across `u32::MAX -> 0` is strictly positive.
    let step: u32 = kani::any();
    kani::assume(step > 0 && step < 0x8000_0000);
    assert_eq!(seq_diff(a.wrapping_add(step), a), step as i32);
    assert_eq!(seq_cmp(a.wrapping_add(step), a), Ordering::Greater);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(JitterBuffer::apply_ewma_jitter_sample, stub_apply_ewma_jitter_sample)]
#[kani::stub(
    JitterBuffer::desired_target_from_jitter,
    stub_desired_target_from_jitter
)]
#[kani::stub(std::time::Duration::as_secs_f64, stub_duration_as_secs_f64)]
fn verify_jitter_buffer_i32_min_and_full_u32_window_bounds() {
    // Full symbolic `u32` sequence space (`base_seq` and `incoming_seq`
    // unconstrained, explicitly covering `u32::MAX -> 0` wraparound AND the
    // antipodal `incoming_seq == base_seq.wrapping_add(0x8000_0000)` case
    // where `seq_diff == i32::MIN`).
    let cfg = JitterConfig {
        min_frames: 1,
        max_frames: 2,
        initial_frames: 1,
        max_plc_frames: 1,
        frame_duration_ms: 20,
    };
    let mut jb = JitterBuffer::new(cfg);
    let base_seq: u32 = kani::any();
    let incoming_seq: u32 = kani::any();
    let start_playing: bool = kani::any();

    jb.push_audio_ts(base_seq, 0, Vec::new(), Duration::ZERO);
    if start_playing {
        jb.state = JitterState::Playing;
    }

    let prev_next = jb.next_seq;
    let prev_target = jb.target_frames();
    jb.push_audio_ts(incoming_seq, 960, Vec::new(), Duration::ZERO);

    assert!(jb.buffer.len() <= cfg.max_frames * 2);
    assert!(jb.buffer.len() <= HARD_MAX_JITTER_FRAMES * 2);
    assert!(jb.target_frames() >= cfg.min_frames && jb.target_frames() <= cfg.max_frames);

    let diff = seq_diff(incoming_seq, prev_next);
    if diff == i32::MIN {
        // Antipodal `2^31`-away packet must be dropped as late, NEVER rewind
        // `next_seq` in `Priming` or falsely bump `target_frames` in `Playing`.
        assert_eq!(jb.next_seq, prev_next);
        assert_eq!(jb.target_frames(), prev_target);
        assert_eq!(jb.buffer.len(), 1);
    } else if diff >= (cfg.max_frames * 2) as i32 {
        // Beyond upper window bound: rejected as overflow.
        assert_eq!(jb.buffer.len(), 1);
        assert_eq!(jb.packets_dropped_overflow, 1);
    }
    std::mem::forget(jb);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(JitterBuffer::apply_ewma_jitter_sample, stub_apply_ewma_jitter_sample)]
#[kani::stub(
    JitterBuffer::desired_target_from_jitter,
    stub_desired_target_from_jitter
)]
#[kani::stub(std::time::Duration::as_secs_f64, stub_duration_as_secs_f64)]
fn verify_jitter_buffer_hard_cap_and_post_stall_resync() {
    let cfg = JitterConfig {
        min_frames: 1,
        max_frames: 1,
        initial_frames: 1,
        max_plc_frames: 1,
        frame_duration_ms: 20,
    };
    let mut jb = JitterBuffer::new(cfg);
    let base: u32 = kani::any();

    // 1. Overfill past `max_frames * 2 = 2` across arbitrary `u32` wraparound
    // and prove `enforce_hard_buffer_cap` strictly bounds `buffer.len() <= 2`.
    jb.push_audio_ts(base, 0, Vec::new(), Duration::ZERO);
    jb.push_audio_ts(base.wrapping_add(1), 960, Vec::new(), Duration::ZERO);
    assert_eq!(jb.buffer.len(), 2);
    // Insert a 3rd out-of-window entry directly and invoke cap enforcement.
    jb.buffer.insert(
        base.wrapping_add(2),
        super::BufferedEntry::Audio {
            opus_data: Vec::new(),
            timestamp_samples: 1920,
        },
    );
    jb.enforce_hard_buffer_cap();
    assert!(jb.buffer.len() <= cfg.max_frames * 2);
    assert!(jb.buffer.len() <= HARD_MAX_JITTER_FRAMES * 2);
    assert_eq!(jb.next_seq, base.wrapping_add(1));

    // 2. Post-stall resync: once `consecutive_plc > max_plc_frames` and buffer
    // is empty, ANY symbolic `resync_seq: u32` (even gap `> max_frames * 2` or
    // `i32::MIN`!) unconditionally resyncs cleanly without dropping.
    jb.buffer.clear();
    jb.state = JitterState::Playing;
    jb.consecutive_plc = cfg.max_plc_frames + 1;
    let resync_seq: u32 = kani::any();
    jb.push_audio_ts(resync_seq, 0, Vec::new(), Duration::ZERO);
    assert_eq!(jb.state, JitterState::Priming);
    assert_eq!(jb.next_seq, resync_seq);
    assert_eq!(jb.consecutive_plc, 0);
    assert_eq!(jb.buffer.len(), 1);
}

#[kani::proof]
#[kani::unwind(3)]
#[kani::stub(JitterBuffer::apply_ewma_jitter_sample, stub_apply_ewma_jitter_sample)]
#[kani::stub(
    JitterBuffer::desired_target_from_jitter,
    stub_desired_target_from_jitter
)]
#[kani::stub(std::time::Duration::as_secs_f64, stub_duration_as_secs_f64)]
fn verify_jitter_buffer_silence_marker_with_queued_audio() {
    let cfg = JitterConfig {
        min_frames: 1,
        max_frames: 2,
        initial_frames: 1,
        max_plc_frames: 1,
        frame_duration_ms: 20,
    };
    let mut jb = JitterBuffer::new(cfg);
    let silence_seq: u32 = kani::any();
    let delta: u32 = kani::any();
    kani::assume((1..=3).contains(&delta));

    // Seed `Playing` right at `silence_seq`, with a follow-up audio talkspurt
    // already queued ahead at `silence_seq + delta` across `u32` wraparound.
    jb.state = JitterState::Playing;
    jb.next_seq = silence_seq;
    jb.push_silence(silence_seq, Duration::ZERO);
    let resume_seq = silence_seq.wrapping_add(delta);
    jb.push_audio_ts(resume_seq, 960, Vec::new(), Duration::ZERO);

    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence);
    assert_eq!(jb.state, JitterState::Priming);
    assert_eq!(jb.next_seq, resume_seq);
    std::mem::forget(jb);
}

#[kani::proof]
#[kani::unwind(3)]
#[kani::stub(JitterBuffer::apply_ewma_jitter_sample, stub_apply_ewma_jitter_sample)]
#[kani::stub(
    JitterBuffer::desired_target_from_jitter,
    stub_desired_target_from_jitter
)]
#[kani::stub(std::time::Duration::as_secs_f64, stub_duration_as_secs_f64)]
fn verify_jitter_buffer_silence_marker_enters_dtx_and_resumes() {
    let cfg = JitterConfig {
        min_frames: 1,
        max_frames: 2,
        initial_frames: 1,
        max_plc_frames: 1,
        frame_duration_ms: 20,
    };
    let mut jb = JitterBuffer::new(cfg);
    let silence_seq: u32 = kani::any();
    let delta: u32 = kani::any();
    kani::assume((1..=3).contains(&delta));

    jb.state = JitterState::Playing;
    jb.next_seq = silence_seq;
    jb.push_silence(silence_seq, Duration::ZERO);

    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence);
    assert_eq!(
        jb.state,
        JitterState::DtxSilence {
            last_silence_seq: silence_seq
        }
    );

    let resume_seq = silence_seq.wrapping_add(delta);
    jb.push_audio_ts(resume_seq, 960, Vec::new(), Duration::ZERO);
    assert_eq!(jb.state, JitterState::Priming);
    assert_eq!(jb.next_seq, resume_seq);
    std::mem::forget(jb);
}

#[kani::proof]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_jitter_config_try_new_bounds() {
    let min_frames: usize = kani::any();
    let max_frames: usize = kani::any();
    let initial_frames: usize = kani::any();
    let max_plc_frames: u32 = kani::any();
    let dur = if kani::any() {
        FrameDuration::Ms10
    } else {
        FrameDuration::Ms20
    };

    let expected_ok = min_frames >= 1
        && max_frames >= min_frames
        && max_frames <= HARD_MAX_JITTER_FRAMES
        && initial_frames >= min_frames
        && initial_frames <= max_frames;

    match JitterConfig::try_new_with_duration(
        min_frames,
        max_frames,
        initial_frames,
        max_plc_frames,
        dur,
    ) {
        Ok(cfg) => {
            assert!(expected_ok);
            assert!(cfg.frames_per_second() == 50 || cfg.frames_per_second() == 100);
        },
        Err(_) => {
            assert!(!expected_ok);
        },
    }
}
