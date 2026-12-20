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

//! Kani bounded model-checking proofs for `WindowGeometryTracker`,
//! `DragResizePacer`, and `should_retry_post_restore_fullscreen` across full
//! `i32`/`u32` domains.

use std::num::NonZeroU32;
use std::time::Duration;
use std::time::Instant;

use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::SinglePixelBuffer;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::DecorationMode;
use wprs_protocol::serialization::xdg_shell::FullscreenState;
use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
use wprs_protocol::serialization::xdg_shell::WindowState;
use wprs_protocol::serialization::xdg_shell::WmCapabilities;

use super::DragResizePacer;
use super::RESIZE_IN_FLIGHT_TIMEOUT;
use super::ResizeCommitOutcome;
use super::WindowGeometryTracker;
use super::should_retry_post_restore_fullscreen;

#[allow(dead_code)]
fn stub_instant_now() -> Instant {
    // SAFETY: On Unix, `std::time::Instant` wraps a `Timespec { tv_sec: i64,
    // tv_nsec: Nanoseconds(u32) }` where `(0, 0)` is a valid timestamp.
    unsafe { std::mem::zeroed() }
}

fn any_rect() -> Rectangle<i32> {
    Rectangle::new(kani::any(), kani::any(), kani::any(), kani::any())
}

fn any_configure(tag: u32, extra_state: WindowState) -> ToplevelConfigure {
    ToplevelConfigure {
        surface_id: WlSurfaceId(1),
        new_size: Size {
            w: NonZeroU32::new(tag),
            h: NonZeroU32::new(tag),
        },
        suggested_bounds: None,
        decoration_mode: DecorationMode::Server,
        state: extra_state,
        capabilities: WmCapabilities::from_bits_truncate(0),
        session_restored: false,
        serial: 0,
    }
}

#[kani::proof]
fn verify_window_geometry_tracker_full_i32_invariants() {
    let mut tracker = WindowGeometryTracker::default();
    assert_eq!(tracker.applied, None);
    assert_eq!(tracker.pending, None);
    assert_eq!(tracker.current(), None);

    let g1 = any_rect();
    let g2 = any_rect();

    assert!(tracker.stage(g1));
    assert_eq!(tracker.pending, Some(g1));
    assert_eq!(tracker.current(), Some(g1));
    // Re-staging the same pending geometry reports no change.
    assert!(!tracker.stage(g1));

    // Simulate flushing `pending -> applied`.
    tracker.applied = tracker.pending.take();
    assert_eq!(tracker.applied, Some(g1));
    assert_eq!(tracker.pending, None);
    assert_eq!(tracker.current(), Some(g1));

    // Staging `g2`: deduplicated iff `g2 == g1`; otherwise queued as `pending`.
    let changed = tracker.stage(g2);
    assert_eq!(changed, g2 != g1);
    if g2 == g1 {
        assert_eq!(tracker.pending, None);
        assert_eq!(tracker.current(), Some(g1));
    } else {
        assert_eq!(tracker.pending, Some(g2));
        assert_eq!(tracker.current(), Some(g2));
        if kani::any() {
            // Re-staging the already-applied geometry cancels `pending`.
            assert!(tracker.stage(g1));
            assert_eq!(tracker.pending, None);
            assert_eq!(tracker.current(), Some(g1));
        } else {
            tracker.applied = tracker.pending.take();
            assert_eq!(tracker.applied, Some(g2));
            assert_eq!(tracker.pending, None);
        }
    }

    tracker.reset();
    assert_eq!(tracker.applied, None);
    assert_eq!(tracker.pending, None);
    assert_eq!(tracker.current(), None);
}

#[kani::proof]
#[kani::unwind(6)]
#[kani::stub(std::time::Instant::now, stub_instant_now)]
fn verify_drag_resize_pacer_coalescing_timeout_and_commits() {
    let mut pacer = DragResizePacer::default();
    let t0 = Instant::now();
    let c1 = any_configure(100, WindowState::from_bits_truncate(0));
    let non_size_changed: bool = kani::any();
    let c2 = any_configure(
        200,
        if non_size_changed {
            WindowState::ACTIVATED
        } else {
            WindowState::from_bits_truncate(0)
        },
    );

    // First configure always dispatches immediately.
    let is_resizing1: bool = kani::any();
    let is_initial1: bool = kani::any();
    let out1 = pacer.on_configure(c1, is_resizing1, is_initial1, t0);
    assert_eq!(out1, Some(c1));
    assert_eq!(pacer.in_flight_since.is_some(), is_resizing1);
    assert!(pacer.pending.is_none());

    // Second configure at `t0 + dt`: bypasses iff initial, non-resizing,
    // non-size state changed, not in flight, or elapsed >= timeout.
    let dt_secs: u64 = if kani::any() { 0 } else { 1 };
    let dt_nanos: u32 = kani::any();
    kani::assume(dt_nanos < 1_000_000_000);
    let dt = Duration::new(dt_secs, dt_nanos);
    let t1 = t0 + dt;
    let is_resizing2: bool = kani::any();
    let is_initial2: bool = kani::any();
    let expect_send2 = is_initial2
        || !is_resizing2
        || non_size_changed
        || !is_resizing1
        || dt >= RESIZE_IN_FLIGHT_TIMEOUT;
    let out2 = pacer.on_configure(c2, is_resizing2, is_initial2, t1);
    if expect_send2 {
        assert_eq!(out2, Some(c2));
        assert_eq!(pacer.in_flight_since.is_some(), is_resizing2);
        assert!(pacer.pending.is_none());
    } else {
        assert_eq!(out2, None);
        assert!(pacer.in_flight_since.is_some());
        assert!(pacer.pending.is_some());
        assert!(pacer.pending_deadline().is_some());
    }

    // Commit transition via `ResizeCommitOutcome::from_commit`.
    let had_pending = pacer.pending.is_some();
    let had_in_flight = pacer.in_flight_since.is_some();
    let sp = BufferAssignment::SinglePixel(SinglePixelBuffer {
        r: 0,
        g: 0,
        b: 0,
        a: u32::MAX,
    });
    let removed = BufferAssignment::Removed;
    match kani::any::<u8>() % 3 {
        0 => {
            let outcome = ResizeCommitOutcome::from_commit(Some(&sp), false);
            assert_eq!(outcome, ResizeCommitOutcome::Presented);
            let flushed = pacer.on_commit(outcome, t1);
            assert_eq!(flushed.is_some(), had_pending);
            assert_eq!(pacer.in_flight_since.is_some(), had_pending);
            assert!(pacer.pending.is_none());
        },
        1 => {
            let outcome = ResizeCommitOutcome::from_commit(Some(&removed), false);
            assert_eq!(outcome, ResizeCommitOutcome::Unmapped);
            assert_eq!(pacer.on_commit(outcome, t1), None);
            assert!(pacer.in_flight_since.is_none());
            assert!(pacer.pending.is_none());
        },
        _ => {
            let outcome = ResizeCommitOutcome::from_commit(None, false);
            assert_eq!(outcome, ResizeCommitOutcome::NoVisualChange);
            assert_eq!(pacer.on_commit(outcome, t1), None);
            assert_eq!(pacer.in_flight_since.is_some(), had_in_flight);
            assert_eq!(pacer.pending.is_some(), had_pending);
        },
    }
}

#[kani::proof]
fn verify_should_retry_post_restore_fullscreen_table() {
    let client_fullscreen: bool = kani::any();
    let pending_session_restored: bool = kani::any();
    let was_configured: bool = kani::any();
    let configure_is_fullscreen: bool = kani::any();
    let already_retried: bool = kani::any();
    let remote_fullscreen = match kani::any::<u8>() % 4 {
        0 => None,
        1 => Some(FullscreenState::Unset),
        2 => Some(FullscreenState::Set(None)),
        _ => Some(FullscreenState::Set(Some(kani::any()))),
    };

    let retry = should_retry_post_restore_fullscreen(
        client_fullscreen,
        pending_session_restored,
        was_configured,
        configure_is_fullscreen,
        remote_fullscreen,
        already_retried,
    );

    let expected = client_fullscreen
        && pending_session_restored
        && !was_configured
        && !configure_is_fullscreen
        && !matches!(remote_fullscreen, Some(FullscreenState::Unset))
        && !already_retried;
    assert_eq!(retry, expected);
}
