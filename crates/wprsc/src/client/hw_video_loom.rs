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

use std::sync::Arc as StdArc;
use std::sync::atomic::Ordering;

use loom::sync::Arc;
use loom::sync::atomic::AtomicBool;
use loom::sync::atomic::AtomicUsize;
use loom::thread;

use super::HwVideoBufferLifecycle;
use super::HwVideoSlotLease;
use super::select_free_output_slot;

#[test]
fn loom_hw_video_retire_while_compositor_held_never_allows_early_reuse() {
    loom::model(|| {
        let in_use = StdArc::new(AtomicBool::new(false));
        let slots = [StdArc::clone(&in_use)];

        // Decode thread claims slot 0 and mints an armed lease.
        assert_eq!(select_free_output_slot(&slots, &[], 0), Some(0));
        in_use.store(true, Ordering::Release);
        let mut lease = HwVideoSlotLease::new(StdArc::clone(&in_use));

        // Main thread imports and attaches slot 0 to the host compositor.
        let lifecycle = Arc::new(HwVideoBufferLifecycle::new(StdArc::clone(&in_use)));
        let compositor_referencing = Arc::new(AtomicBool::new(true));
        lifecycle.activate_and_disarm(&mut lease);
        drop(lease);

        let destroy_count = Arc::new(AtomicUsize::new(0));

        // Thread 1 (decode worker): probes for a free output slot concurrently
        // with main-thread retirement and host `wl_buffer.release`.
        let dec_in_use = StdArc::clone(&in_use);
        let dec_comp_ref = Arc::clone(&compositor_referencing);
        let decoder = thread::spawn(move || {
            let dec_slots = [dec_in_use];
            if select_free_output_slot(&dec_slots, &[], 0) == Some(0) {
                assert!(
                    !dec_comp_ref.load(Ordering::Acquire),
                    "decode thread claimed NV12 slot while host compositor still referenced wl_buffer"
                );
            }
        });

        // Thread 2 (host Wayland event queue): stops scanning out the DMA-BUF,
        // then emits `wl_buffer.release` and drops its `ObjectData` reference.
        let host_lc = Arc::clone(&lifecycle);
        let host_comp_ref = Arc::clone(&compositor_referencing);
        let host_destroys = Arc::clone(&destroy_count);
        let host = thread::spawn(move || {
            host_comp_ref.store(false, Ordering::Release);
            host_lc.handle_release(|| {
                host_destroys.fetch_add(1, Ordering::AcqRel);
            });
            drop(host_lc);
        });

        // Main thread retires `CachedHwVideoDmabuf` (`flush_retired_buffers`)
        // while the host compositor may still be scanning out the buffer.
        lifecycle.handle_drop(|| {
            destroy_count.fetch_add(1, Ordering::AcqRel);
        });
        drop(lifecycle);

        decoder.join().unwrap();
        host.join().unwrap();

        assert_eq!(
            destroy_count.load(Ordering::Acquire),
            1,
            "wl_buffer.destroy must fire exactly once across retire/release races"
        );
        assert_eq!(
            select_free_output_slot(&slots, &[], 0),
            Some(0),
            "slot must be reusable once both retire and release complete"
        );
    });
}

#[test]
fn loom_hw_video_unattached_lease_drop_frees_slot_without_leak() {
    loom::model(|| {
        let in_use = StdArc::new(AtomicBool::new(true));
        let slots = [StdArc::clone(&in_use)];
        let lease = HwVideoSlotLease::new(StdArc::clone(&in_use));
        let lifecycle = Arc::new(HwVideoBufferLifecycle::new(StdArc::clone(&in_use)));
        let destroy_count = Arc::new(AtomicUsize::new(0));

        // Main thread cancels/drops the frame before `present_dirty` (e.g.
        // off-screen `SubsurfaceClipped` or surface switch before commit) and
        // retires the never-attached `CachedHwVideoDmabuf`.
        let main_lc = Arc::clone(&lifecycle);
        let main_destroys = Arc::clone(&destroy_count);
        let main_thread = thread::spawn(move || {
            drop(lease);
            main_lc.handle_drop(|| {
                main_destroys.fetch_add(1, Ordering::AcqRel);
            });
            drop(main_lc);
        });

        // Decode thread polls concurrently for slot availability.
        let _ = select_free_output_slot(&slots, &[], 0);

        main_thread.join().unwrap();
        drop(lifecycle);

        assert_eq!(
            destroy_count.load(Ordering::Acquire),
            1,
            "imported but unattached buffer must destroy immediately on retire"
        );
        assert_eq!(
            select_free_output_slot(&slots, &[], 0),
            Some(0),
            "dropping an unattached HwVideoSlotLease must never leak the output slot"
        );
    });
}

#[test]
fn loom_hw_video_disconnect_without_release_clears_slot_without_sync_destroy() {
    loom::model(|| {
        let in_use = StdArc::new(AtomicBool::new(true));
        let slots = [StdArc::clone(&in_use)];
        let mut lease = HwVideoSlotLease::new(StdArc::clone(&in_use));
        let lifecycle = Arc::new(HwVideoBufferLifecycle::new(StdArc::clone(&in_use)));
        lifecycle.activate_and_disarm(&mut lease);
        drop(lease);

        let destroy_count = Arc::new(AtomicUsize::new(0));

        // Host disconnects without sending `wl_buffer.release`, dropping its
        // `ObjectData` handle concurrently with `CachedHwVideoDmabuf::drop`.
        let host_lc = Arc::clone(&lifecycle);
        let host = thread::spawn(move || {
            drop(host_lc);
        });

        lifecycle.handle_drop(|| {
            destroy_count.fetch_add(1, Ordering::AcqRel);
        });
        drop(lifecycle);

        host.join().unwrap();

        assert_eq!(
            destroy_count.load(Ordering::Acquire),
            0,
            "disconnected active NV12 buffer must not send synchronous wl_buffer.destroy"
        );
        assert_eq!(
            select_free_output_slot(&slots, &[], 0),
            Some(0),
            "disconnect ObjectData drop must release in_use to avoid permanent slot leak"
        );
    });
}

#[test]
fn loom_hw_video_reuse_races_with_duplicate_release_and_retire() {
    loom::model(|| {
        let in_use = StdArc::new(AtomicBool::new(true));
        let slots = [StdArc::clone(&in_use)];
        let mut frame1_lease = HwVideoSlotLease::new(StdArc::clone(&in_use));
        let lifecycle = Arc::new(HwVideoBufferLifecycle::new(StdArc::clone(&in_use)));
        lifecycle.activate_and_disarm(&mut frame1_lease);
        drop(frame1_lease);

        // Frame 1 completes normally on host: compositor emits `wl_buffer.release`.
        let destroy_count = Arc::new(AtomicUsize::new(0));
        lifecycle.handle_release(|| {
            destroy_count.fetch_add(1, Ordering::AcqRel);
        });
        assert_eq!(destroy_count.load(Ordering::Acquire), 0);

        // Decode thread re-claims slot 0 for Frame 2 with a fresh armed lease.
        assert_eq!(select_free_output_slot(&slots, &[], 0), Some(0));
        in_use.store(true, Ordering::Release);
        let frame2_lease = HwVideoSlotLease::new(StdArc::clone(&in_use));

        // Host emits a spurious duplicate `wl_buffer.release` and drops its
        // `ObjectData` reference concurrently with the main thread retiring
        // the cached buffer (e.g. surface switching away from video before
        // Frame 2 attaches).
        let host_lc = Arc::clone(&lifecycle);
        let host_destroys = Arc::clone(&destroy_count);
        let host = thread::spawn(move || {
            host_lc.handle_release(|| {
                host_destroys.fetch_add(1, Ordering::AcqRel);
            });
            drop(host_lc);
        });

        lifecycle.handle_drop(|| {
            destroy_count.fetch_add(1, Ordering::AcqRel);
        });
        drop(lifecycle);

        host.join().unwrap();

        // While Frame 2's lease is still live, neither duplicate release nor
        // retiring/dropping the idle cached buffer may clear Frame 2's `in_use`.
        assert_eq!(
            destroy_count.load(Ordering::Acquire),
            1,
            "retiring an idle buffer while decode holds a new lease must still destroy exactly once"
        );
        assert_eq!(
            select_free_output_slot(&slots, &[], 0),
            None,
            "duplicate release or idle retire must never clear a live Frame 2 lease"
        );

        // Once Frame 2 is cancelled/dropped unattached, the slot becomes free.
        drop(frame2_lease);
        assert_eq!(select_free_output_slot(&slots, &[], 0), Some(0));
    });
}
