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

use std::sync::Barrier;
use std::thread;
use std::time::Instant;

use super::*;

#[test]
fn test_capabilities_latch_single_assignment() {
    let latch = CapabilitiesLatch::default();
    assert_eq!(latch.get(Duration::ZERO), None);

    latch.set(Capabilities { xwayland: true }).unwrap();
    assert_eq!(
        latch.get(Duration::ZERO),
        Some(Capabilities { xwayland: true })
    );

    assert!(latch.set(Capabilities { xwayland: false }).is_err());
    assert_eq!(
        latch.get(Duration::ZERO),
        Some(Capabilities { xwayland: true })
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_capabilities_latch_wait_notify_all_and_timeout() {
    let latch = Arc::new(CapabilitiesLatch::default());
    let start = Instant::now();
    assert_eq!(latch.get(Duration::from_millis(20)), None);
    assert!(start.elapsed() >= Duration::from_millis(10));

    let barrier = Arc::new(Barrier::new(3));
    let spawn_waiter = || {
        let latch = Arc::clone(&latch);
        let barrier = Arc::clone(&barrier);
        thread::spawn(move || {
            barrier.wait();
            let wait_start = Instant::now();
            let caps = latch.get(Duration::from_secs(5));
            (caps, wait_start.elapsed())
        })
    };
    let w1 = spawn_waiter();
    let w2 = spawn_waiter();

    barrier.wait();
    // Let both waiters park inside `Condvar::wait_timeout_while` before notifying.
    thread::sleep(Duration::from_millis(50));
    let expected = Capabilities { xwayland: true };
    latch.set(expected.clone()).unwrap();

    let (r1, e1) = w1.join().unwrap();
    let (r2, e2) = w2.join().unwrap();
    assert_eq!(r1, Some(expected.clone()));
    assert_eq!(r2, Some(expected));
    assert!(
        e1 < Duration::from_secs(2),
        "Waiter 1 timed out instead of waking on notify_all: {e1:?}."
    );
    assert!(
        e2 < Duration::from_secs(2),
        "Waiter 2 timed out instead of waking on notify_all: {e2:?}."
    );
}

#[test]
fn test_reorder_children_list_deduplicates_and_never_moves_self() {
    let p = WlSurfaceId(1);
    let c1 = WlSurfaceId(2);
    let c2 = WlSurfaceId(3);
    let pos = |id, x, y| SubsurfacePosition {
        id,
        position: (x, y).into(),
    };

    // Even if `p` isn't at index 0 and `new_order` contains duplicate IDs
    // or unknown IDs, `reorder_children_list` deduplicates cleanly and
    // never emits `p` itself as a `wl_subsurface` move target.
    let mut current = vec![pos(c1, 0, 0), pos(p, 0, 0), pos(c2, 0, 0)];
    let moves = reorder_children_list(
        p,
        &mut current,
        &[
            pos(c1, 10, 20),
            pos(c2, 30, 40),
            pos(c2, 99, 99),
            pos(WlSurfaceId(999), 0, 0),
            pos(p, 0, 0),
        ],
    );
    assert!(moves.iter().all(|&(moved, _)| moved != p));
    assert_eq!(
        current,
        vec![pos(p, 0, 0), pos(c2, 99, 99), pos(c1, 10, 20)]
    );
}

#[test]
fn test_drag_resize_pacer_coalesces_flushes_times_out_and_resets() {
    use std::num::NonZeroU32;

    use smithay_client_toolkit::reexports::csd_frame::WindowState as CsdWindowState;
    use smithay_client_toolkit::shell::xdg::window::DecorationMode as SctkDecorationMode;
    use smithay_client_toolkit::shell::xdg::window::WindowConfigure;

    use crate::client::proto_conv::ToplevelConfigureExt;
    use crate::client::xdg_shell::DragResizePacer;
    use crate::client::xdg_shell::RESIZE_IN_FLIGHT_TIMEOUT;
    use crate::serialization::wayland::BufferFormat;
    use crate::serialization::xdg_shell::ToplevelConfigure;

    let surface_id = WlSurfaceId(7);
    let make_cfg = |w: u32, h: u32, resizing: bool| -> ToplevelConfigure {
        let mut state = CsdWindowState::ACTIVATED;
        if resizing {
            state |= CsdWindowState::RESIZING;
        }
        let mut cfg = WindowConfigure::default();
        cfg.new_size = (NonZeroU32::new(w), NonZeroU32::new(h));
        cfg.decoration_mode = SctkDecorationMode::Server;
        cfg.state = state;
        ToplevelConfigure::from_sctk_configure(&surface_id, cfg)
    };
    let new_buf = |w: i32, h: i32| {
        BufferAssignment::New(Buffer {
            metadata: BufferMetadata {
                width: w,
                height: h,
                stride: w * 4,
                format: BufferFormat::Argb8888,
            },
            data: BufferData::External,
        })
    };

    let t0 = Instant::now();
    let mut pacer = DragResizePacer::default();

    // 1. Initial non-resizing configure dispatches immediately without starting in-flight pacing.
    let init = make_cfg(320, 240, false);
    assert_eq!(pacer.on_configure(init, false, true, t0), Some(init));

    // 2. Rapid burst of resizing configures sends only #1 and coalesces #2..#5 to #5.
    let r1 = make_cfg(360, 260, true);
    let r2 = make_cfg(400, 280, true);
    let r3 = make_cfg(440, 300, true);
    let r4 = make_cfg(480, 320, true);
    let r5 = make_cfg(520, 340, true);
    assert_eq!(pacer.on_configure(r1, true, false, t0), Some(r1));
    assert_eq!(
        pacer.on_configure(r2, true, false, t0 + Duration::from_millis(8)),
        None,
    );
    assert_eq!(
        pacer.on_configure(r3, true, false, t0 + Duration::from_millis(16)),
        None,
    );
    assert_eq!(
        pacer.on_configure(r4, true, false, t0 + Duration::from_millis(24)),
        None,
    );
    assert_eq!(
        pacer.on_configure(r5, true, false, t0 + Duration::from_millis(32)),
        None,
    );

    // 3. Bufferless commit (`None`) leaves both in-flight and queued pending state untouched.
    assert_eq!(pacer.on_commit(None, t0 + Duration::from_millis(40)), None);

    // 4. `BufferAssignment::New` flushes the coalesced latest resize (`r5`) and marks it in flight.
    let t_flush = t0 + Duration::from_millis(50);
    let buf_r1 = new_buf(360, 260);
    assert_eq!(pacer.on_commit(Some(&buf_r1), t_flush), Some(r5));

    // Bufferless commit while `r5` is in flight (with empty pending) does not clear `in_flight`.
    assert_eq!(
        pacer.on_commit(None, t_flush + Duration::from_millis(5)),
        None,
    );
    let r5_held = make_cfg(530, 345, true);
    assert_eq!(
        pacer.on_configure(r5_held, true, false, t_flush + Duration::from_millis(10)),
        None,
    );

    // Flush `r5_held` on commit, then clear `in_flight` on the following commit when no resize is pending.
    let t_flush2 = t_flush + Duration::from_millis(20);
    let buf_r5 = new_buf(520, 340);
    assert_eq!(pacer.on_commit(Some(&buf_r5), t_flush2), Some(r5_held));
    let buf_r5_held = new_buf(530, 345);
    assert_eq!(
        pacer.on_commit(Some(&buf_r5_held), t_flush2 + Duration::from_millis(15)),
        None,
    );

    // 5. After `in_flight` clears, the next resizing configure dispatches immediately.
    let t_next = t_flush2 + Duration::from_millis(20);
    let r6 = make_cfg(560, 360, true);
    let r7 = make_cfg(600, 380, true);
    assert_eq!(pacer.on_configure(r6, true, false, t_next), Some(r6));
    assert_eq!(
        pacer.on_configure(r7, true, false, t_next + Duration::from_millis(8)),
        None,
    );

    // 6. Non-resizing configure (drag release) flushes immediately and drops the older queued resize.
    let release = make_cfg(620, 400, false);
    assert_eq!(
        pacer.on_configure(release, false, false, t_next + Duration::from_millis(16)),
        Some(release),
    );
    // A subsequent buffer commit must NOT resurrect `r7`, and a new drag starts immediately.
    assert_eq!(
        pacer.on_commit(Some(&buf_r5_held), t_next + Duration::from_millis(24)),
        None,
    );

    // Isolated monotonic-timestamp checks for flush deadline refresh and direct
    // `in_flight_since` clearing on release and unmap (without intervening commits).
    {
        let mut pacer = DragResizePacer::default();

        // Commit-flushing a pending resize refreshes `in_flight_since` to `t_flush`,
        // so a resizing configure at `t0 + RESIZE_IN_FLIGHT_TIMEOUT` stays coalesced
        // until `t_flush + RESIZE_IN_FLIGHT_TIMEOUT`.
        let f1 = make_cfg(360, 260, true);
        let f2 = make_cfg(400, 280, true);
        let f3 = make_cfg(440, 300, true);
        let f4 = make_cfg(460, 310, true);
        let f5 = make_cfg(480, 320, true);
        assert_eq!(pacer.on_configure(f1, true, false, t0), Some(f1));
        assert_eq!(
            pacer.on_configure(f2, true, false, t0 + Duration::from_millis(10)),
            None,
        );
        let t_flush = t0 + Duration::from_millis(50);
        assert_eq!(pacer.on_commit(Some(&buf_r1), t_flush), Some(f2));
        assert_eq!(
            pacer.on_configure(f3, true, false, t0 + RESIZE_IN_FLIGHT_TIMEOUT),
            None,
        );
        assert_eq!(
            pacer.on_configure(
                f4,
                true,
                false,
                t_flush + RESIZE_IN_FLIGHT_TIMEOUT - Duration::from_millis(1),
            ),
            None,
        );
        let t_after_timeout = t_flush + RESIZE_IN_FLIGHT_TIMEOUT;
        assert_eq!(
            pacer.on_configure(f5, true, false, t_after_timeout),
            Some(f5),
        );

        // Non-resizing release clears `in_flight_since` immediately so a follow-up
        // non-initial resizing configure dispatches without an intervening commit.
        let f6 = make_cfg(500, 330, true);
        let f_release = make_cfg(520, 340, false);
        let f7 = make_cfg(540, 350, true);
        assert_eq!(
            pacer.on_configure(f6, true, false, t_after_timeout + Duration::from_millis(10)),
            None,
        );
        let t_release = t_after_timeout + Duration::from_millis(20);
        assert_eq!(
            pacer.on_configure(f_release, false, false, t_release),
            Some(f_release),
        );
        let t_next_drag = t_release + Duration::from_millis(10);
        assert_eq!(pacer.on_configure(f7, true, false, t_next_drag), Some(f7));

        // `BufferAssignment::Removed` with both `in_flight` and `pending` armed clears
        // `in_flight_since` so a non-initial resizing configure dispatches immediately
        // without an intervening commit.
        let f8 = make_cfg(560, 360, true);
        let f9 = make_cfg(580, 370, true);
        assert_eq!(
            pacer.on_configure(f8, true, false, t_next_drag + Duration::from_millis(10)),
            None,
        );
        let t_unmap = t_next_drag + Duration::from_millis(20);
        assert_eq!(
            pacer.on_commit(Some(&BufferAssignment::Removed), t_unmap),
            None,
        );
        let t_after_unmap = t_unmap + Duration::from_millis(10);
        assert_eq!(pacer.on_configure(f9, true, false, t_after_unmap), Some(f9));
    }

    // 7. In-flight timeout unblocks clamped/fixed-size apps without waiting for a buffer commit.
    let t_clamp = t_next + Duration::from_millis(30);
    let c1 = make_cfg(700, 420, true);
    let c2 = make_cfg(720, 430, true);
    let c3 = make_cfg(740, 440, true);
    let c4 = make_cfg(760, 450, true);
    assert_eq!(pacer.on_configure(c1, true, false, t_clamp), Some(c1));
    assert_eq!(
        pacer.on_configure(
            c2,
            true,
            false,
            t_clamp + RESIZE_IN_FLIGHT_TIMEOUT - Duration::from_millis(1),
        ),
        None,
    );
    let t_unblock = t_clamp + RESIZE_IN_FLIGHT_TIMEOUT;
    assert_eq!(pacer.on_configure(c3, true, false, t_unblock), Some(c3));
    // Timeout clock resets on dispatch, so `c4` right before the next deadline is coalesced.
    assert_eq!(
        pacer.on_configure(
            c4,
            true,
            false,
            t_unblock + RESIZE_IN_FLIGHT_TIMEOUT - Duration::from_millis(1),
        ),
        None,
    );

    // 8. Surface unmap (`BufferAssignment::Removed`) clears both in-flight and queued state.
    assert_eq!(
        pacer.on_commit(
            Some(&BufferAssignment::Removed),
            t_unblock + Duration::from_millis(10),
        ),
        None,
    );
    assert_eq!(
        pacer.on_commit(Some(&buf_r1), t_unblock + Duration::from_millis(20)),
        None,
    );

    // 9. Initial configure with `is_resizing == true` still sends immediately and arms pacing.
    let t_remap = t_unblock + Duration::from_millis(30);
    let remap_init = make_cfg(400, 300, true);
    let remap_next = make_cfg(420, 310, true);
    assert_eq!(
        pacer.on_configure(remap_init, true, true, t_remap),
        Some(remap_init),
    );
    assert_eq!(
        pacer.on_configure(remap_next, true, false, t_remap + Duration::from_millis(5)),
        None,
    );
    assert_eq!(
        pacer.on_commit(Some(&buf_r1), t_remap + Duration::from_millis(15)),
        Some(remap_next),
    );
}
