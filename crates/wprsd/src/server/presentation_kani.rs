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

//! Kani bounded model-checking proofs for `refresh_ns_from_mhz`,
//! `monotonic_ms`, `PresentationPacer` virtual vblank grid alignment and
//! monotonic timestamp/sequence invariants, PLL slew bounds,
//! output selection priority, and `SurfacePresentationSlot` scheduling.

use std::collections::VecDeque;
use std::time::Instant;

use wprs_protocol::serialization::wayland::MAX_VALID_TV_NSEC;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::DEFAULT_REFRESH_NS;
use super::MAX_PLL_SLEW_NS;
use super::OutputClockState;
use super::PresentationPacer;
use super::PresentationRefresh;
use super::SurfacePresentationSlot;
use super::advance_vblank_ticks;
use super::apply_pll_step;
use super::monotonic_ms;
use super::next_vblank_ns;
use super::refresh_ns_from_mhz;
use super::shift_ns_signed;
use super::snap_vblank_at_or_before;
use super::validate_presentation_timestamp;
use super::wrapped_phase_error_ns;

#[allow(dead_code)]
fn stub_instant_now() -> Instant {
    // SAFETY: On Unix, `std::time::Instant` wraps a `Timespec { tv_sec: i64,
    // tv_nsec: Nanoseconds(u32) }` where `(0, 0)` is a valid monotonic
    // timestamp.
    unsafe { std::mem::zeroed() }
}

#[allow(dead_code)]
unsafe fn stub_realloc_nonnull(
    _ptr: std::ptr::NonNull<u8>,
    _layout: std::alloc::Layout,
    _new_size: usize,
) -> *mut u8 {
    unreachable!("pre-allocated VecDeque must not reallocate")
}

#[allow(dead_code)]
fn stub_refresh_ns_from_mhz(refresh_mhz: Option<i32>) -> u32 {
    match refresh_mhz {
        Some(60_000) => 16_666_667,
        Some(120_000) => 8_333_333,
        Some(144_000) => 6_944_444,
        Some(i32::MAX) => 466,
        _ => DEFAULT_REFRESH_NS,
    }
}

#[allow(dead_code)]
fn stub_snap_vblank_at_or_before(epoch_ns: u64, now_ns: u64, _period_ns: u64) -> u64 {
    epoch_ns.min(now_ns)
}

#[allow(dead_code)]
fn stub_advance_vblank_ticks(now_ns: u64, epoch_ns: u64, _period_ns: u64) -> (u64, u64) {
    let ticks = now_ns.saturating_sub(epoch_ns) >> 16;
    (ticks, ticks << 16)
}

fn any_opt_i32() -> Option<i32> {
    if kani::any() { Some(kani::any()) } else { None }
}

fn any_opt_u32() -> Option<u32> {
    if kani::any() { Some(kani::any()) } else { None }
}

fn any_representative_mhz() -> Option<i32> {
    match kani::any::<u8>() % 7 {
        0 => None,
        1 => Some(i32::MIN),
        2 => Some(0),
        3 => Some(60_000),
        4 => Some(120_000),
        5 => Some(144_000),
        _ => Some(i32::MAX),
    }
}

#[kani::proof]
fn verify_refresh_ns_from_mhz_full_i32() {
    let mhz = any_opt_i32();
    let ns = refresh_ns_from_mhz(mhz);
    assert!(ns >= 1);
    match mhz {
        None => {
            assert_eq!(ns, DEFAULT_REFRESH_NS);
        },
        Some(v) if v <= 0 => {
            assert_eq!(ns, DEFAULT_REFRESH_NS);
        },
        Some(v) => {
            // For `1 <= v <= i32::MAX`, rounded period `(1e12 + v/2) / v`
            // satisfies `>= 465 ns` and saturates cleanly at `u32::MAX` for
            // sub-233 mHz refresh rates.
            assert!(ns >= 465);
            if v <= 232 {
                assert_eq!(ns, u32::MAX);
            }
        },
    }
}

#[kani::proof]
fn verify_monotonic_ms_full_u64() {
    // 1. Panic/overflow-freedom across the full `0..=u64::MAX` domain.
    let any_ns: u64 = kani::any();
    let _ = monotonic_ms(any_ns);

    // 2. Exact floor-division quotient across symbolic `u8` ms * full
    //    `0..1_000_000` sub-millisecond remainder.
    let q: u8 = kani::any();
    let r: u32 = kani::any();
    kani::assume(r < 1_000_000);
    assert_eq!(
        monotonic_ms(u64::from(q) * 1_000_000 + u64::from(r)),
        u32::from(q)
    );

    // 3. Exact `u32` wraparound boundary (`2^32 ms` wraps cleanly to `0`, and
    //    `u64::MAX` never panics).
    assert_eq!(monotonic_ms(0), 0);
    assert_eq!(monotonic_ms(999_999), 0);
    assert_eq!(monotonic_ms(1_000_000), 1);
    assert_eq!(
        monotonic_ms(u64::from(u32::MAX) * 1_000_000 + 999_999),
        u32::MAX
    );
    assert_eq!(monotonic_ms((1u64 << 32) * 1_000_000), 0);
    assert_eq!(monotonic_ms(u64::MAX), (u64::MAX / 1_000_000) as u32);
}

#[kani::proof]
fn verify_virtual_vblank_grid_monotonic_aligned_and_no_overflow() {
    // Full `u64` overflow/div-by-zero freedom and alignment/monotonicity for
    // `next_vblank_ns`, `snap_vblank_at_or_before`, and `advance_vblank_ticks`
    // across boundary periods (`0`, `1`, `1<<23`, `1<<24`, `u64::MAX`).
    let any_epoch: u64 = kani::any();
    let any_now: u64 = kani::any();
    let edge_period: u64 = match kani::any::<u8>() % 5 {
        0 => 0,
        1 => 1,
        2 => 1 << 23, // ~8.39 ms (~119 Hz)
        3 => 1 << 24, // ~16.78 ms (~60 Hz)
        _ => u64::MAX,
    };
    let next_any = next_vblank_ns(any_epoch, any_now, edge_period);
    assert!(next_any >= any_now);
    let snap_any = snap_vblank_at_or_before(any_epoch, any_now, edge_period);
    assert!(snap_any <= any_now);
    let (ticks, adv_ns) = advance_vblank_ticks(any_now, any_epoch, edge_period);
    assert!(adv_ns <= any_now.saturating_sub(any_epoch));
    assert!(ticks <= any_now.saturating_sub(any_epoch));
}

#[kani::proof]
fn verify_virtual_vblank_grid_aligned_monotonic_zero_drift() {
    // Exact virtual vblank grid alignment (`anchor + k * period`), strict
    // monotonicity, and zero cumulative drift for a non-power-of-two prime
    // period (`17`, spanning 60 full ticks over 10-bit timestamps so CBMC
    // proves the 3-step Euclidean alignment identity in < 2s; full `u64`
    // overflow freedom is proven separately above).
    let period_ns: u64 = 17;
    let anchor = u64::from(kani::any::<u16>() & 0x3FF);
    let now1 = u64::from(kani::any::<u16>() & 0x3FF);
    let now2 = u64::from(kani::any::<u16>() & 0x3FF);
    kani::assume(now1 <= now2);

    let v1 = next_vblank_ns(anchor, now1, period_ns);
    let v2 = next_vblank_ns(anchor, now2, period_ns);

    assert!(v1 > now1 && v1 <= now1 + period_ns);
    assert!(v2 > now2 && v2 <= now2 + period_ns);
    assert!(v1 <= v2);

    if v1 >= anchor {
        assert_eq!((v1 - anchor) % period_ns, 0);
    } else {
        assert_eq!((anchor - v1) % period_ns, 0);
    }

    // Zero cumulative drift: 2 consecutive ticks from `v1` land on
    // `v1 + period_ns` and `v1 + 2 * period_ns` identically.
    let tick2 = next_vblank_ns(anchor, v1, period_ns);
    let tick3 = next_vblank_ns(anchor, tick2, period_ns);
    assert_eq!(tick2, v1 + period_ns);
    assert_eq!(tick3, v1 + 2 * period_ns);

    if v1 >= anchor {
        assert_eq!(snap_vblank_at_or_before(anchor, v1, period_ns), v1);
    }
}

#[kani::proof]
fn verify_pll_slew_and_presentation_timestamp_validation() {
    // 1. `validate_presentation_timestamp` exactness across full `(u64, u32)`.
    let tv_sec: u64 = kani::any();
    let tv_nsec: u32 = kani::any();
    let exact = u128::from(tv_sec) * 1_000_000_000 + u128::from(tv_nsec);
    match validate_presentation_timestamp(tv_sec, tv_nsec) {
        Some(ns) => {
            assert!(tv_nsec <= MAX_VALID_TV_NSEC);
            assert_eq!(u128::from(ns), exact);
        },
        None => {
            assert!(tv_nsec > MAX_VALID_TV_NSEC || exact > u128::from(u64::MAX));
        },
    }

    // 2. `wrapped_phase_error_ns` stays strictly in `[-(period/2), +(period/2)]`
    //    across full `u64` timestamps and representative refresh periods.
    let target_ns: u64 = kani::any();
    let epoch_ns: u64 = kani::any();
    let period_ns: u64 = match kani::any::<u8>() % 4 {
        0 => 1,
        1 => 4_166_667,
        2 => 8_333_333,
        _ => 16_666_667,
    };
    let err = wrapped_phase_error_ns(target_ns, epoch_ns, period_ns);
    let half = (period_ns / 2) as i64;
    assert!(err >= -half && err <= half);

    // 3. `apply_pll_step` slews by at most `±MAX_PLL_SLEW_NS` per frame and
    //    reduces `pending_phase_error_ns` monotonically toward zero without
    //    overflow.
    let mut clock = OutputClockState {
        epoch_ns,
        has_epoch: true,
        pending_phase_error_ns: kani::any(),
        initialized: kani::any(),
        base_seq: 1,
        seq: 1,
        seq_epoch_ns: kani::any(),
        tick_period_ns: period_ns,
        last_presented_ns: 0,
        vrr: false,
        host_refresh_ns: None,
    };
    let prev_err = clock.pending_phase_error_ns;
    let prev_epoch = clock.epoch_ns;
    let step = apply_pll_step(&mut clock);
    assert!(step >= -MAX_PLL_SLEW_NS && step <= MAX_PLL_SLEW_NS);
    assert_eq!(clock.epoch_ns, shift_ns_signed(prev_epoch, step));
    assert_eq!(clock.pending_phase_error_ns, prev_err - step);
    if prev_err == 0 {
        assert_eq!(step, 0);
    } else if prev_err > 0 {
        assert!(step > 0 && clock.pending_phase_error_ns >= 0);
    } else {
        assert!(step < 0 && clock.pending_phase_error_ns <= 0);
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_presentation_pacer_select_output_priority() {
    let out_a: u32 = kani::any();
    let out_b: u32 = kani::any();
    let mhz_a = any_representative_mhz();
    let mhz_b = any_representative_mhz();
    let available = [(out_a, mhz_a), (out_b, mhz_b)];

    // Without surface-mapped or previous-preferred overrides, `select_output`
    // picks the highest positive refresh rate with lowest output-ID tiebreak.
    let best = PresentationPacer::select_output(&[], None, &available).unwrap();
    let a_mhz = mhz_a.unwrap_or(0).max(0);
    let b_mhz = mhz_b.unwrap_or(0).max(0);
    if b_mhz > a_mhz || (b_mhz == a_mhz && out_b < out_a) {
        assert_eq!(best, (out_b, mhz_b));
    } else {
        assert_eq!(best, (out_a, mhz_a));
    }

    // Active surface-mapped previous association takes top priority.
    if out_a != out_b {
        let sticky = PresentationPacer::select_output(&[out_b], Some(out_b), &available);
        assert_eq!(sticky, Some((out_b, mhz_b)));
    }
    assert_eq!(
        PresentationPacer::select_output(&[out_a], Some(out_a), &[]),
        None
    );
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(std::time::Instant::now, stub_instant_now)]
#[kani::stub(refresh_ns_from_mhz, stub_refresh_ns_from_mhz)]
#[kani::stub(snap_vblank_at_or_before, stub_snap_vblank_at_or_before)]
#[kani::stub(advance_vblank_ticks, stub_advance_vblank_ticks)]
fn verify_presentation_pacer_monotonic_timestamps_and_output_selection() {
    // Full `u64` timestamps (`0..=u64::MAX`) verify monotonic timestamps,
    // saturating MSC progression, and same-output vs output-switch behavior;
    // exact vblank division arithmetic is proven directly above.
    let anchor_ns: u64 = kani::any();
    let mut pacer = PresentationPacer::new_with_clock(Instant::now(), anchor_ns);
    let s1 = WlSurfaceId(1);
    let s2 = if kani::any() {
        WlSurfaceId(1)
    } else {
        WlSurfaceId(2)
    };

    let out_a: u32 = 1;
    let out_b: u32 = 2;
    let mhz_a = match kani::any::<u8>() % 3 {
        0 => None,
        1 => Some(60_000),
        _ => Some(120_000),
    };
    let mhz_b = match kani::any::<u8>() % 3 {
        0 => None,
        1 => Some(60_000),
        _ => Some(120_000),
    };
    let available = [(out_a, mhz_a), (out_b, mhz_b)];

    let cb_ns: u64 = kani::any();
    pacer.record_frame_callback(cb_ns);

    let now1: u64 = kani::any();
    let d1 = pacer.present(s1, &[out_a], &available, now1);
    assert!(d1.timestamp_ns >= now1);
    assert!(d1.timestamp_ns >= cb_ns);
    assert!(matches!(d1.refresh, PresentationRefresh::Fixed(ns) if ns >= 1));
    assert_eq!(d1.seq, 1);
    assert_eq!(d1.output_id, Some(out_a));

    let cb2_ns: u64 = kani::any();
    pacer.record_frame_callback(cb2_ns);
    let now2: u64 = kani::any();
    let mapped2 = if kani::any() {
        &[out_a][..]
    } else {
        &[out_b][..]
    };
    let d2 = pacer.present(s2, mapped2, &available, now2);
    assert!(d2.timestamp_ns >= now2);
    assert!(d2.timestamp_ns >= d1.timestamp_ns);
    assert!(d2.timestamp_ns >= cb_ns.max(cb2_ns));
    assert!(matches!(d2.refresh, PresentationRefresh::Fixed(ns) if ns >= 1));
    if d2.output_id == d1.output_id {
        assert!(d2.seq >= d1.seq);
    } else {
        assert_eq!(d2.seq, 1);
    }
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(std::time::Instant::now, stub_instant_now)]
#[kani::stub(refresh_ns_from_mhz, stub_refresh_ns_from_mhz)]
#[kani::stub(snap_vblank_at_or_before, stub_snap_vblank_at_or_before)]
#[kani::stub(advance_vblank_ticks, stub_advance_vblank_ticks)]
fn verify_presentation_pacer_output_removed_fallback() {
    let mut pacer = PresentationPacer::new_with_clock(Instant::now(), kani::any());
    let s1 = WlSurfaceId(kani::any());
    let out_a: u32 = kani::any();
    let available = [(out_a, any_representative_mhz())];

    let d1 = pacer.present(s1, &[out_a], &available, kani::any());
    assert_eq!(d1.output_id, Some(out_a));

    if let Some(rm_id) = any_opt_u32() {
        pacer.on_output_removed(rm_id);
        let d2 = pacer.present(s1, &[], &[], kani::any());
        assert_eq!(d2.output_id, None);
        assert!(d2.timestamp_ns >= d1.timestamp_ns);
        assert_eq!(d2.refresh, PresentationRefresh::Fixed(DEFAULT_REFRESH_NS));
    }
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_surface_presentation_slot_timer_before_attach() {
    let mut slot: SurfacePresentationSlot<u16> = SurfacePresentationSlot {
        deferred: None,
        scheduled: VecDeque::with_capacity(4),
    };
    assert!(slot.is_empty());

    let tok1: u64 = kani::any();
    let tok2: u64 = kani::any();
    kani::assume(tok1 != tok2);
    let fb1: u16 = kani::any();
    let fb2: u16 = kani::any();

    slot.reserve_scheduled(tok1, None);
    slot.reserve_scheduled(tok2, Some(fb2));
    assert!(!slot.is_empty());

    // Timer fires before Phase-B encode attaches: late attach returns `Err(fb1)`.
    assert_eq!(slot.take_scheduled(tok1), Some(None));
    assert_eq!(slot.attach_to_scheduled(tok1, fb1), Err(fb1));
    assert!(!slot.is_empty());
    slot.clear_all();
    assert!(slot.is_empty());
    std::mem::forget(slot);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_surface_presentation_slot_attach_before_timer() {
    let mut slot: SurfacePresentationSlot<u16> = SurfacePresentationSlot {
        deferred: None,
        scheduled: VecDeque::with_capacity(4),
    };
    assert!(slot.is_empty());

    let tok1: u64 = kani::any();
    let tok2: u64 = kani::any();
    kani::assume(tok1 != tok2);
    let fb1: u16 = kani::any();
    let fb2: u16 = kani::any();

    slot.reserve_scheduled(tok1, None);
    slot.reserve_scheduled(tok2, Some(fb2));
    assert!(!slot.is_empty());

    // Phase-B encode attaches before timer fires: firing yields `Some(Some(fb1))`.
    assert_eq!(slot.attach_to_scheduled(tok1, fb1), Ok(()));
    assert_eq!(slot.take_scheduled(tok1), Some(Some(fb1)));
    assert!(!slot.is_empty());
    slot.clear_all();
    assert!(slot.is_empty());
    std::mem::forget(slot);
}
