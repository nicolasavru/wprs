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

//! Kani bounded model-checking proofs for `LinkEstimator`:
//! - `in_flight_wire_byte_budget` overflow safety & `[4 KiB, 40 MB]` bounds;
//! - dynamic `max_in_flight_frames` `[base, HARD_CAP]` clamping without deadlock;
//! - Lyapunov virtual queue `Z(t+1)` boundedness & finiteness;
//! - integer-divisor `target_framerate_hz` snapping in `[floor_hz, base_hz]`;
//! - app-limited guard proving `estimated_bps` NEVER decreases when app-limited
//!   and observed delivery rate is below `estimated_bps`.

use std::time::Duration;
use std::time::Instant;

use wprs_protocol::args::AdaptiveHybridConfig;
use wprs_protocol::serialization::framing::CompressionMode;

use super::BandwidthUsage;
use super::FrameDeliverySample;
use super::LinkEstimator;
use super::MAX_BDP_IN_FLIGHT_FRAMES;
use super::MAX_ESTIMATED_BPS;
use super::MIN_ESTIMATED_BPS;
use super::NETWORK_LIMITED_MIN_QUEUE_DELAY;
use super::next_higher_fps_divisor;
use super::next_lower_fps_divisor;
use super::step_virtual_queue_ms;

#[allow(dead_code)]
fn stub_instant_now() -> Instant {
    // SAFETY: On Unix, `std::time::Instant` wraps a `Timespec { tv_sec: i64,
    // tv_nsec: Nanoseconds(u32) }` where `(0, 0)` is a valid monotonic
    // timestamp.
    unsafe { std::mem::zeroed() }
}

/// Pure-integer upper/lower-bounded stub for log-space `smooth_bps` so CBMC
/// verifies the app-limited decision tree without transcendental `ln`/`exp`.
#[allow(dead_code)]
fn stub_smooth_bps(prev: u64, sample_bps: u64) -> u64 {
    let lo = prev.min(sample_bps);
    let hi = prev.max(sample_bps);
    let mid = lo + (hi - lo) / 2;
    mid.clamp(1, MAX_ESTIMATED_BPS)
}

fn minimal_estimator(base_fps: u32, base_max_in_flight: usize) -> LinkEstimator {
    let mut cfg = AdaptiveHybridConfig::default();
    cfg.tiers.clear();
    LinkEstimator::new(
        cfg,
        CompressionMode::Lossless,
        1,
        base_fps,
        base_max_in_flight,
    )
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_in_flight_wire_byte_budget_bounds_and_no_overflow() {
    const MIN_FRAME_BUDGET: u64 = 4_096;
    const MAX_FRAME_BUDGET: u64 = 40_000_000;

    let mut est = minimal_estimator(60, 2);
    // Unmeasured link has no budget yet.
    assert_eq!(est.in_flight_wire_byte_budget(), None);

    let bps: u64 = kani::any();
    est.estimated_bps = Some(bps);

    // Arbitrary `min_rtt` across the full `Duration` range (including multi-day
    // / `u64::MAX` seconds) plus optional `last_notsent_bytes`.
    let has_rtt: bool = kani::any();
    if has_rtt {
        let secs: u64 = kani::any();
        let nanos: u32 = kani::any();
        kani::assume(nanos < 1_000_000_000);
        est.min_rtt.curr_window_min = Some(Duration::new(secs, nanos));
    }
    est.last_notsent_bytes = if kani::any() { Some(kani::any()) } else { None };

    let budget = est.in_flight_wire_byte_budget().unwrap();
    assert!(budget >= MIN_FRAME_BUDGET);
    assert!(budget <= MAX_FRAME_BUDGET);
    std::mem::forget(est);
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_max_in_flight_frames_clamped_no_deadlock() {
    let base_max: usize = kani::any();
    kani::assume((2..=16).contains(&base_max));
    let fps: u32 = match kani::any::<u8>() % 6 {
        0 => 1,
        1 => 30,
        2 => 60,
        3 => 120,
        4 => 144,
        _ => 240,
    };

    let mut est = minimal_estimator(fps, base_max);
    let hard_cap = MAX_BDP_IN_FLIGHT_FRAMES.max(base_max);

    // Before RTT is measured, returns `base_max` (>= 2, never deadlocks).
    assert_eq!(est.max_in_flight_frames(), base_max);

    // With any non-zero `min_rtt` (from 1 us to 100 s), `max_in_flight_frames`
    // stays strictly in `[base_max, hard_cap]` and never overflows or deadlocks.
    let rtt_us: u64 = kani::any();
    kani::assume(rtt_us >= 1 && rtt_us <= 100_000_000);
    est.min_rtt.curr_window_min = Some(Duration::from_micros(rtt_us));

    let cap = est.max_in_flight_frames();
    assert!(cap >= base_max);
    assert!(cap >= 2);
    assert!(cap <= hard_cap);
    std::mem::forget(est);
}

#[kani::proof]
fn verify_lyapunov_virtual_queue_bounded_and_finite() {
    let prev_z_ms: u32 = kani::any();
    kani::assume(prev_z_ms <= 2_000);
    let has_gap: bool = kani::any();
    let gap_ms: u32 = kani::any();
    let q_ms: u32 = kani::any();
    let q_target_ms: u32 = kani::any();
    let step_down_q_ms: u32 = kani::any();
    let usage = match kani::any::<u8>() % 3 {
        0 => BandwidthUsage::Normal,
        1 => BandwidthUsage::Underusing,
        _ => BandwidthUsage::Overusing,
    };

    let next_z = step_virtual_queue_ms(
        f64::from(prev_z_ms),
        has_gap.then_some(f64::from(gap_ms)),
        f64::from(q_ms),
        f64::from(q_target_ms),
        f64::from(step_down_q_ms),
        usage,
    );

    assert!(next_z.is_finite());
    assert!(next_z >= 0.0);
    assert!(next_z <= 2_000.0);
    if usage == BandwidthUsage::Underusing {
        assert!(next_z <= 1_500.0);
    }
}

#[kani::proof]
#[kani::unwind(34)]
fn verify_target_framerate_hz_divisor_snapping_and_bounds() {
    // Standard composite even refresh rates with `floor_hz <= base_hz / 2`
    // always have at least one proper divisor (`base_hz / 2`) in
    // `[floor_hz, base_hz)`, so stepping down and back up ALWAYS snaps to
    // exact integer divisors of `base_hz` in `[floor_hz, base_hz]`.
    let base_hz: u32 = match kani::any::<u8>() % 3 {
        0 => 24,
        1 => 30,
        _ => 60,
    };
    let floor_hz: u32 = match kani::any::<u8>() % 4 {
        0 => 10,
        1 => 12,
        2 => 15,
        _ => 30,
    };
    let floor_hz = floor_hz.min(base_hz / 2);

    let down1 = next_lower_fps_divisor(base_hz, base_hz, floor_hz);
    assert!(down1 >= floor_hz && down1 < base_hz);
    assert_eq!(base_hz % down1, 0);

    let up1 = next_higher_fps_divisor(base_hz, down1, floor_hz);
    assert!(up1 > down1 && up1 <= base_hz);
    assert_eq!(base_hz % up1, 0);
}

#[kani::proof]
#[kani::unwind(24)]
fn verify_target_framerate_hz_prime_and_u32_max_no_overflow() {
    // 1. Prime refresh rate with NO proper divisor in `[floor_hz, base_hz)`:
    //    fallback stepping stays in `[floor_hz, base_hz]` without overflow.
    let prime_base: u32 = 29;
    let prime_floor: u32 = 10;
    let cur: u32 = kani::any();
    kani::assume(cur >= prime_floor && cur <= prime_base);
    let p_down = next_lower_fps_divisor(prime_base, cur, prime_floor);
    assert!(p_down >= prime_floor && p_down <= cur);
    let p_up = next_higher_fps_divisor(prime_base, cur, prime_floor);
    assert!(p_up >= cur && p_up <= prime_base);

    // 2. Extreme `base_hz` near `u32::MAX` (e.g. `base_hz = u32::MAX`,
    //    `floor_hz = u32::MAX - 2`) exercises the `u64` `(current_hz * 3) / 4`
    //    fallback without `u32` multiplication overflow.
    let hi_base: u32 = u32::MAX;
    let hi_floor: u32 = u32::MAX - 2;
    let hi_down = next_lower_fps_divisor(hi_base, hi_base, hi_floor);
    assert!(hi_down >= hi_floor && hi_down <= hi_base);
    let hi_up = next_higher_fps_divisor(hi_base, hi_down, hi_floor);
    assert!(hi_up >= hi_down && hi_up <= hi_base);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(std::time::Instant::now, stub_instant_now)]
#[kani::stub(LinkEstimator::smooth_bps, stub_smooth_bps)]
fn verify_app_limited_guard_never_decreases_estimated_bps() {
    let mut est = minimal_estimator(60, 2);
    let prev_bps: u64 = kani::any();
    kani::assume((MIN_ESTIMATED_BPS..=MAX_ESTIMATED_BPS).contains(&prev_bps));
    est.estimated_bps = Some(prev_bps);

    let t0 = Instant::now();
    let rtt_us: u64 = kani::any();
    kani::assume(rtt_us >= 50 && rtt_us <= 1_000_000);
    let net_rtt = Duration::from_micros(rtt_us);
    let ack_at = t0 + net_rtt;

    // App-limited conditions:
    // - `queue_delay < NETWORK_LIMITED_MIN_QUEUE_DELAY` (5 ms),
    // - `overusing == false`,
    // - no prior pipelined `last_ack_at > effective_sent_at` (so `back_to_back == false`).
    let queue_us: u64 = kani::any();
    kani::assume(queue_us < NETWORK_LIMITED_MIN_QUEUE_DELAY.as_micros() as u64);
    let queue_delay = Duration::from_micros(queue_us);
    let prev_queue_delay = Duration::from_micros(kani::any::<u16>() as u64);

    let wire_bytes: u64 = kani::any();
    let pacing_us: u64 = kani::any();
    kani::assume(pacing_us <= 1_000_000);

    let mut sample = FrameDeliverySample::new(t0, ack_at, wire_bytes, 1);
    sample.pacing_delay = Duration::from_micros(pacing_us);

    let network_limited =
        est.update_throughput_ewma(sample, t0, net_rtt, queue_delay, prev_queue_delay, false);
    assert!(!network_limited);

    // Core E1 invariant: when app-limited, `estimated_bps` NEVER decreases
    // below `prev_bps`, even if `sample_bps < prev_bps` (for arbitrary small or
    // large `wire_bytes` and `net_rtt`).
    let after_bps = est.estimated_bps.unwrap();
    assert!(after_bps >= prev_bps);
    std::mem::forget(est);
}
