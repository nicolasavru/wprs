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
//! `monotonic_ms`, `PresentationPacer` monotonic timestamp/sequence invariants,
//! output selection priority, and `SurfacePresentationSlot` scheduling.

use std::collections::VecDeque;

use wprs_proto::serialization::wayland::WlSurfaceId;

use super::DEFAULT_REFRESH_NS;
use super::PresentationPacer;
use super::SurfacePresentationSlot;
use super::monotonic_ms;
use super::refresh_ns_from_mhz;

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

    // 2. Exact floor-division quotient across symbolic `u8` ms × full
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
#[kani::stub(refresh_ns_from_mhz, stub_refresh_ns_from_mhz)]
fn verify_presentation_pacer_monotonic_timestamps_and_output_selection() {
    let mut pacer = PresentationPacer::default();
    let s1 = WlSurfaceId(kani::any());
    let s2 = WlSurfaceId(kani::any());

    let out_a: u32 = kani::any();
    let out_b: u32 = kani::any();
    let mhz_a = any_representative_mhz();
    let mhz_b = any_representative_mhz();
    let available = [(out_a, mhz_a), (out_b, mhz_b)];

    let cb_ns: u64 = kani::any();
    pacer.record_frame_callback(cb_ns);

    let now1: u64 = kani::any();
    let d1 = pacer.present(s1, &[out_a], &available, now1);
    assert!(d1.timestamp_ns >= now1);
    assert!(d1.timestamp_ns >= cb_ns);
    assert!(d1.refresh_ns >= 1);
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
    assert!(d2.refresh_ns >= 1);
    if d2.output_id == d1.output_id {
        assert_eq!(d2.seq, 2);
    } else {
        assert_eq!(d2.seq, 1);
    }

    if let Some(rm_id) = any_opt_u32() {
        pacer.on_output_removed(rm_id);
        let d3 = pacer.present(s1, &[], &[], kani::any());
        assert_eq!(d3.output_id, None);
        assert!(d3.timestamp_ns >= d2.timestamp_ns);
        assert_eq!(d3.refresh_ns, DEFAULT_REFRESH_NS);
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
