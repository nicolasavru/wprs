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

//! Kani bounded model-checking proofs for `FrameBackpressure` credit
//! conservation, tiered class headroom (`Cursor`/`Interactive`/`Background`),
//! wire-byte saturation, deferred queue/set invariants, and
//! starvation-prevention skip bounds.

use std::collections::VecDeque;
use std::time::Instant;

use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::AckOutcome;
use super::DeferredPriority;
use super::FrameAckTelemetry;
use super::FrameBackpressure;
use super::MAX_DEFERRED_SKIPS;
use super::PendingDamage;
use super::SurfacePriorityClass;

#[allow(dead_code)]
fn stub_instant_now() -> Instant {
    // SAFETY: On Unix, `std::time::Instant` wraps a `Timespec { tv_sec: i64,
    // tv_nsec: Nanoseconds(u32) }` where `(0, 0)` is a valid monotonic
    // timestamp (0 <= tv_nsec <= 999_999_999).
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

#[kani::proof]
#[kani::unwind(6)]
#[kani::stub(std::time::Instant::now, stub_instant_now)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_frame_backpressure_credit_conservation_and_wire_bytes() {
    let max_in_flight: usize = kani::any();
    kani::assume(max_in_flight <= 4);
    let budget: Option<u64> = if kani::any() { Some(kani::any()) } else { None };
    let multi: bool = kani::any();

    let mut bp = FrameBackpressure::new(max_in_flight);
    bp.awaiting_wire_bytes = VecDeque::with_capacity(4);
    bp.deferred_queue = VecDeque::with_capacity(4);
    let now = Instant::now();

    // Anti-deadlock invariant: when empty, credit is granted iff
    // `max_in_flight > 0` regardless of `budget` (even `Some(0)`).
    assert_eq!(bp.has_credit(budget), max_in_flight > 0);
    assert_eq!(
        bp.has_credit_for(SurfacePriorityClass::Cursor, budget, multi),
        max_in_flight > 0
    );
    assert_eq!(
        bp.has_credit_for(SurfacePriorityClass::Background, budget, multi),
        max_in_flight > 0
    );
    assert_eq!(bp.in_flight_count(), 0);
    assert_eq!(bp.in_flight_wire_bytes(), 0);

    let s1 = WlSurfaceId(kani::any());
    let s2 = WlSurfaceId(kani::any());
    let b1: u64 = kani::any();
    let b2: u64 = kani::any();

    let seq1 = bp.allocate_seq(s1, now, kani::any());
    let seq2 = if kani::any() {
        bp.allocate_seq(s2, now, kani::any())
    } else {
        bp.allocate_local_shm_seq(s2, now)
    };
    assert_eq!(seq1, 1);
    assert_eq!(seq2, 2);
    assert_eq!(bp.in_flight_count(), 2);

    assert!(bp.record_wire_bytes(seq1, b1, now).is_none());
    let _ = bp.record_wire_bytes(seq2, b2, now);
    // Saturating sum never overflows across full `u64` wire-byte reports.
    let wire_sum = bp.in_flight_wire_bytes();
    assert!(wire_sum >= b1);

    let expected_credit = if 2 >= max_in_flight {
        false
    } else {
        match budget {
            Some(limit) => wire_sum < limit,
            None => true,
        }
    };
    assert_eq!(bp.has_credit(budget), expected_credit);
    // Cursor class reserves 1 extra slot above `max_in_flight` and bypasses
    // wire-byte budget whenever `max_in_flight > 0`.
    assert_eq!(
        bp.has_credit_for(SurfacePriorityClass::Cursor, budget, multi),
        max_in_flight > 0 && 2 <= max_in_flight
    );

    // Cancelling or ACKing both frames restores exact 0 in-flight count and
    // zero wire bytes with no credit leak.
    let telemetry = FrameAckTelemetry::default();
    if kani::any() {
        bp.cancel_seq(seq1);
    } else {
        let out = bp.ack(seq1, now, telemetry);
        assert!(matches!(out, AckOutcome::Acked { surface_id, .. } if surface_id == s1));
        assert_eq!(bp.ack(seq1, now, telemetry), AckOutcome::Unknown);
    }
    assert_eq!(bp.in_flight_count(), 1);

    let out2 = bp.ack(seq2, now, telemetry);
    assert!(matches!(out2, AckOutcome::Acked { surface_id, .. } if surface_id == s2));
    assert_eq!(bp.in_flight_count(), 0);
    assert_eq!(bp.in_flight_wire_bytes(), 0);
    std::mem::forget(bp);
}

#[kani::proof]
#[kani::unwind(6)]
#[kani::stub(alloc::alloc::realloc_nonnull, stub_realloc_nonnull)]
fn verify_frame_backpressure_deferred_queue_and_starvation_bound() {
    let mut bp = FrameBackpressure::new(2);
    bp.awaiting_wire_bytes = VecDeque::with_capacity(4);
    bp.deferred_queue = VecDeque::with_capacity(4);
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);

    bp.defer(s1);
    bp.defer(s1);
    assert_eq!(bp.deferred_len(), 1);
    assert!(bp.is_deferred(s1));

    // Repeatedly prefer `s2` (fresher interactive surface with smaller Smith
    // cost) over `s1`: after `MAX_DEFERRED_SKIPS` skips, starvation prevention
    // MUST promote `s1` ahead of `s2` on the very next pop.
    for skip in 0..MAX_DEFERRED_SKIPS {
        bp.defer(s2);
        assert_eq!(bp.deferred_len(), 2);
        let popped = bp.pop_deferred_for_credit(None, false, |sid| DeferredPriority {
            class: SurfacePriorityClass::Interactive,
            input_recency_rank: if sid == s2 { 0 } else { 1 },
            estimated_wire_bytes: if sid == s2 { 100 } else { 1_000 },
        });
        assert_eq!(popped, Some(s2));
        assert!(!bp.is_deferred(s2));
        assert!(bp.is_deferred(s1));
        assert_eq!(bp.deferred_queue[0].skipped, skip + 1);
    }

    bp.defer(s2);
    let forced = bp.pop_deferred_for_credit(None, false, |sid| DeferredPriority {
        class: SurfacePriorityClass::Interactive,
        input_recency_rank: if sid == s2 { 0 } else { 1 },
        estimated_wire_bytes: if sid == s2 { 1 } else { 10_000 },
    });
    assert_eq!(forced, Some(s1));
    assert_eq!(bp.deferred_len(), 1);
    assert!(bp.remove_deferred(s2));
    assert!(!bp.remove_deferred(s2));
    assert_eq!(bp.deferred_len(), 0);
    std::mem::forget(bp);
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_pending_damage_estimated_area_no_overflow() {
    let r = Rectangle::new(kani::any(), kani::any(), kani::any(), kani::any());
    let mut dmg = PendingDamage::default();
    dmg.merge(vec![r]);
    let w: i32 = kani::any();
    let h: i32 = kani::any();
    let area = dmg.estimated_area_px(Some((w, h)));
    if w > 0 && h > 0 {
        let full = (w as u64).saturating_mul(h as u64);
        assert!(area <= full);
    }
}
