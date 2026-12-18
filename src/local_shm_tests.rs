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

use std::sync::atomic::AtomicUsize;

use super::*;
use crate::serialization::Serializer;

fn drain_events(rx: &crate::serialization::PriorityReceiver<SendType<Event>>) -> Vec<Event> {
    let mut out = Vec::new();
    while let Ok(item) = rx.try_recv() {
        if let SendType::Object(ev) = item {
            out.push(ev);
        }
    }
    out
}

#[test]
fn test_fd_msg_header_roundtrip_and_validation() {
    let hdr = encode_fd_msg_header(FD_MSG_KIND_LOCAL_SHM_POOL, 7, 4 * 1024 * 1024);
    assert_eq!(
        decode_fd_msg_header(&hdr).unwrap(),
        (FD_MSG_KIND_LOCAL_SHM_POOL, 7, 4 * 1024 * 1024),
    );

    // Unknown kind, zero pool_id, zero initial_size, and > i32::MAX fail loudly.
    assert!(decode_fd_msg_header(&encode_fd_msg_header(0, 1, 4096)).is_err());
    assert!(decode_fd_msg_header(&encode_fd_msg_header(99, 1, 4096)).is_err());
    assert!(
        decode_fd_msg_header(&encode_fd_msg_header(FD_MSG_KIND_LOCAL_SHM_POOL, 0, 4096)).is_err()
    );
    assert!(decode_fd_msg_header(&encode_fd_msg_header(FD_MSG_KIND_LOCAL_SHM_POOL, 1, 0)).is_err());
    assert!(
        decode_fd_msg_header(&encode_fd_msg_header(
            FD_MSG_KIND_LOCAL_SHM_POOL,
            1,
            (i32::MAX as u32) + 1,
        ))
        .is_err()
    );
}

#[test]
fn test_dst_stride_and_slot_layout_alignment_and_bounds() {
    assert_eq!(dst_stride_for_width(0), None);
    assert_eq!(dst_stride_for_width(-4), None);
    assert_eq!(dst_stride_for_width(1), Some(64));
    assert_eq!(dst_stride_for_width(15), Some(64));
    assert_eq!(dst_stride_for_width(16), Some(64));
    assert_eq!(dst_stride_for_width(17), Some(128));
    assert_eq!(dst_stride_for_width(1920), Some(1920 * 4));
    assert_eq!(dst_stride_for_width(3840), Some(3840 * 4));

    assert_eq!(slot_layout_for_dims(17, 10), Some((128, 1280)));
    assert_eq!(slot_layout_for_dims(17, 0), None);
    assert_eq!(slot_layout_for_dims(17, -1), None);
    // Exceeds MAX_LOCAL_SHM_POOL_BYTES (512 MiB).
    assert_eq!(slot_layout_for_dims(16_384, 16_384), None);
}

#[test]
fn test_clip_damage_rects_handles_negative_oversized_and_empty() {
    let rects = [
        Rectangle::new(-10, -5, 20, 15),
        Rectangle::new(50, 40, i32::MAX, i32::MAX),
        Rectangle::new(100, 100, 10, 10),
        Rectangle::new(5, 5, 0, 10),
        Rectangle::new(5, 5, 10, -3),
        Rectangle::new(10, 20, 30, 15),
    ];
    let clipped = clip_damage_rects(&rects, 100, 80);
    assert_eq!(
        clipped,
        vec![
            Rectangle::new(0, 0, 10, 10),
            Rectangle::new(50, 40, 50, 40),
            Rectangle::new(10, 20, 30, 15),
        ]
    );
    assert!(clip_damage_rects(&rects, 0, 80).is_empty());
    assert!(clip_damage_rects(&rects, 100, -1).is_empty());
}

#[test]
fn test_buffer_pointer_full_and_partial_copy_aligned_and_padded_strides() {
    // Case A: matching stride (width = 16 -> stride = 64, fast full & band copy).
    {
        let width = 16usize;
        let height = 8usize;
        let stride = 64usize;
        let mut src_mem = vec![0u8; height * stride];
        for (i, b) in src_mem.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37).wrapping_add(11)) as u8;
        }
        let mut dst = vec![0xAAu8; height * stride];
        let src_ptr = src_mem.as_ptr();
        // SAFETY: `src_mem` is live for `height * stride` bytes for this scope.
        let bp = unsafe { BufferPointer::new(&src_ptr, src_mem.len()) };

        copy_buffer_full_to_slot(bp, stride, &mut dst, stride, width, height);
        assert_eq!(dst, src_mem);

        // Mutate a full-width band and a sub-rect, then copy only those rects.
        let mut src2 = src_mem.clone();
        for y in 2..4 {
            for x in 0..width {
                let off = y * stride + x * 4;
                src2[off..off + 4].copy_from_slice(&[0x10, 0x20, 0x30, 0xFF]);
            }
        }
        for y in 5..7 {
            for x in 4..10 {
                let off = y * stride + x * 4;
                src2[off..off + 4].copy_from_slice(&[0xFE, 0xDC, 0xBA, 0xFF]);
            }
        }
        // Also change an undamaged pixel in `src2` to prove it is NOT copied.
        src2[0..4].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);

        let src2_ptr = src2.as_ptr();
        // SAFETY: `src2` is live for `height * stride` bytes for this scope.
        let bp2 = unsafe { BufferPointer::new(&src2_ptr, src2.len()) };
        copy_buffer_rects_to_slot(
            bp2,
            stride,
            &mut dst,
            stride,
            width,
            height,
            &[Rectangle::new(0, 2, 16, 2), Rectangle::new(4, 5, 6, 2)],
        );
        // Undamaged pixel (0, 0) remains from `src_mem`.
        assert_eq!(&dst[0..4], &src_mem[0..4]);
        // Damaged band and sub-rect match `src2`.
        assert_eq!(&dst[2 * stride..4 * stride], &src2[2 * stride..4 * stride]);
        for y in 5..7 {
            assert_eq!(
                &dst[y * stride + 4 * 4..y * stride + 10 * 4],
                &src2[y * stride + 4 * 4..y * stride + 10 * 4],
            );
        }
    }

    // Case B: mismatched strides (width = 13 -> src_stride = 56, dst_stride = 64).
    {
        let width = 13usize;
        let height = 6usize;
        let src_stride = 56usize;
        let dst_stride = 64usize;
        let mut src_mem = vec![0x55u8; height * src_stride];
        for y in 0..height {
            for x in 0..width {
                let off = y * src_stride + x * 4;
                src_mem[off..off + 4].copy_from_slice(&[x as u8, y as u8, 0x99, 0xFF]);
            }
        }
        let mut dst = vec![0xEEu8; height * dst_stride];
        let src_ptr = src_mem.as_ptr();
        // SAFETY: `src_mem` is live for `height * src_stride` bytes for this scope.
        let bp = unsafe { BufferPointer::new(&src_ptr, src_mem.len()) };

        copy_buffer_full_to_slot(bp, src_stride, &mut dst, dst_stride, width, height);
        for y in 0..height {
            assert_eq!(
                &dst[y * dst_stride..y * dst_stride + width * 4],
                &src_mem[y * src_stride..y * src_stride + width * 4],
            );
        }

        // Partial update on padded stride.
        let mut src2 = src_mem.clone();
        for y in 1..4 {
            for x in 3..9 {
                let off = y * src_stride + x * 4;
                src2[off..off + 4].copy_from_slice(&[0xAB, 0xCD, y as u8, x as u8]);
            }
        }
        let src2_ptr = src2.as_ptr();
        // SAFETY: `src2` is live for `height * src_stride` bytes for this scope.
        let bp2 = unsafe { BufferPointer::new(&src2_ptr, src2.len()) };
        copy_buffer_rects_to_slot(
            bp2,
            src_stride,
            &mut dst,
            dst_stride,
            width,
            height,
            &[Rectangle::new(3, 1, 6, 3)],
        );
        for y in 0..height {
            for x in 0..width {
                let dst_px = &dst[y * dst_stride + x * 4..y * dst_stride + x * 4 + 4];
                let expected = if (1..4).contains(&y) && (3..9).contains(&x) {
                    &src2[y * src_stride + x * 4..y * src_stride + x * 4 + 4]
                } else {
                    &src_mem[y * src_stride + x * 4..y * src_stride + x * 4 + 4]
                };
                assert_eq!(dst_px, expected, "mismatch at ({x}, {y})");
            }
        }
    }
}

#[test]
fn test_slot_free_list_best_fit_coalescing_and_grow() {
    let mut fl = SlotFreeList::new(1024);
    assert_eq!(fl.capacity(), 1024);
    assert_eq!(fl.total_free_bytes(), 1024);
    assert_eq!(fl.range_count(), 1);
    assert_eq!(fl.trailing_free_bytes(), 1024);

    let a = fl.alloc_from_existing(200).unwrap(); // aligned to 256: [0..256)
    let b = fl.alloc_from_existing(128).unwrap(); // [256..384)
    let c = fl.alloc_from_existing(256).unwrap(); // [384..640)
    let d = fl.alloc_from_existing(384).unwrap(); // [640..1024)
    assert_eq!((a, b, c, d), (0, 256, 384, 640));
    assert_eq!(fl.total_free_bytes(), 0);
    assert_eq!(fl.trailing_free_bytes(), 0);
    assert_eq!(fl.alloc_from_existing(64), None);

    // Free a (256) and c (256) -> two non-adjacent ranges.
    fl.free(a, 200);
    fl.free(c, 256);
    assert_eq!(fl.range_count(), 2);

    // Free b (128) bridging a and c -> coalesces into single [0..640) range.
    fl.free(b, 128);
    assert_eq!(fl.range_count(), 1);
    assert_eq!(fl.total_free_bytes(), 640);

    // Reallocate `[0..128)`, `[128..384)`, and `[384..640)`, keeping `[384..640)`
    // busy as a barrier between hole `[128..384)` (256 B) and tail `[640..1024)` (384 B).
    let e = fl.alloc_from_existing(128).unwrap();
    let hole = fl.alloc_from_existing(256).unwrap();
    let barrier = fl.alloc_from_existing(256).unwrap();
    assert_eq!((e, hole, barrier), (0, 128, 384));
    fl.free(hole, 256);
    fl.free(d, 384);
    assert_eq!(fl.range_count(), 2);
    assert_eq!(fl.trailing_free_bytes(), 384);

    // Grow 1024 -> 2048 coalesces with trailing [640..1024) into [640..2048) (1408B).
    fl.grow(2048);
    assert_eq!(fl.capacity(), 2048);
    assert_eq!(fl.range_count(), 2);
    assert_eq!(fl.trailing_free_bytes(), 1408);

    // Best-fit prefers smaller hole [128..384) (256B) over tail [640..2048) (1408B).
    let f = fl.alloc_from_existing(200).unwrap();
    assert_eq!(f, 128);
    assert_eq!(fl.range_count(), 1);
}

#[test]
#[should_panic(expected = "Double-free or overlapping free range")]
fn test_slot_free_list_panics_on_double_free() {
    let mut fl = SlotFreeList::new(256);
    let a = fl.alloc_from_existing(128).unwrap();
    fl.free(a, 128);
    fl.free(a, 128);
}

#[test]
fn test_slot_planner_age1_age2_pingpong_and_full_fallback() {
    let mut planner = LocalShmSlotPlanner::new(1);
    let sid = WlSurfaceId(42);
    let key = LocalShmSlotKey {
        width: 100,
        height: 80,
        format: BufferFormat::Argb8888,
    };

    // Frame 1 triggers lazy init (`>= 4 MiB`, power of two).
    match planner.plan_step(sid, key, None) {
        PlanStep::NeedInit { initial_size } => {
            assert_eq!(initial_size, INITIAL_LOCAL_SHM_POOL_BYTES);
            planner.on_pool_initialized(initial_size);
        },
        other => panic!("expected NeedInit, got {other:?}"),
    }
    assert_eq!(planner.take_pending_resize(), None);

    let res1 = match planner.plan_step(sid, key, None) {
        PlanStep::Ready(res) => res,
        other => panic!("expected Ready, got {other:?}"),
    };
    assert!(!res1.reused);
    assert_eq!(res1.copy_plan, CopyPlan::Full);
    let (ref1, dmg1) = planner.commit_reservation(res1, 1);
    assert_eq!(dmg1, None);
    assert!(planner.has_synced_surface(sid));

    // Release slot 1 before frame 2 -> age == 1 copies ONLY current damage.
    planner.on_slot_released(ref1.pool_id, ref1.slot_id);
    let r2 = vec![Rectangle::new(10, 10, 20, 15)];
    let res2 = match planner.plan_step(sid, key, Some(&r2)) {
        PlanStep::Ready(res) => res,
        other => panic!("expected Ready, got {other:?}"),
    };
    assert!(res2.reused);
    assert_eq!(res2.slot_id, ref1.slot_id);
    assert_eq!(
        res2.copy_plan,
        CopyPlan::Partial {
            copy_rects: r2.clone(),
            wire_damage: r2.clone(),
        }
    );
    let (ref2, dmg2) = planner.commit_reservation(res2, 2);
    assert_eq!(dmg2, Some(r2));

    // Frame 3 while slot 1 is STILL busy -> allocates fresh slot 2 (Full copy).
    let r3 = vec![Rectangle::new(30, 20, 10, 10)];
    let res3 = match planner.plan_step(sid, key, Some(&r3)) {
        PlanStep::Ready(res) => res,
        other => panic!("expected Ready, got {other:?}"),
    };
    assert!(!res3.reused);
    assert_ne!(res3.slot_id, ref2.slot_id);
    assert_eq!(res3.copy_plan, CopyPlan::Full);
    let (ref3, dmg3) = planner.commit_reservation(res3, 3);
    assert_eq!(dmg3, None);

    // Release slot 1 (gen=2) while slot 2 (gen=3) is busy -> Frame 4 (gen=4)
    // reuses slot 1 with age == 2: copies `r3 ∪ r4`, wires ONLY `r4`!
    planner.on_slot_released(ref2.pool_id, ref2.slot_id);
    let r4 = vec![Rectangle::new(50, 40, 12, 8)];
    let res4 = match planner.plan_step(sid, key, Some(&r4)) {
        PlanStep::Ready(res) => res,
        other => panic!("expected Ready, got {other:?}"),
    };
    assert!(res4.reused);
    assert_eq!(res4.slot_id, ref2.slot_id);
    assert_eq!(
        res4.copy_plan,
        CopyPlan::Partial {
            copy_rects: vec![r3[0], r4[0]],
            wire_damage: r4.clone(),
        }
    );
    let (ref4, dmg4) = planner.commit_reservation(res4, 4);
    assert_eq!(dmg4, Some(r4.clone()));

    // Release slot 2 (gen=3), commit Frame 5 with > 64 combined rects -> Full copy!
    planner.on_slot_released(ref3.pool_id, ref3.slot_id);
    let many_rects: Vec<Rectangle<i32>> = (0..=LOCAL_SHM_MAX_PARTIAL_RECTS)
        .map(|i| Rectangle::new(i as i32, 0, 1, 1))
        .collect();
    let res5 = match planner.plan_step(sid, key, Some(&many_rects)) {
        PlanStep::Ready(res) => res,
        other => panic!("expected Ready, got {other:?}"),
    };
    assert!(res5.reused);
    assert_eq!(res5.slot_id, ref3.slot_id);
    assert_eq!(res5.copy_plan, CopyPlan::Full);
    let (ref5, dmg5) = planner.commit_reservation(res5, 5);
    assert_eq!(dmg5, None);

    // Release slot 1 (gen=4), Frame 6 (gen=6, age=2): Frame 5 was Full so must copy Full!
    planner.on_slot_released(ref4.pool_id, ref4.slot_id);
    let r6 = vec![Rectangle::new(1, 1, 4, 4)];
    let res6 = match planner.plan_step(sid, key, Some(&r6)) {
        PlanStep::Ready(res) => res,
        other => panic!("expected Ready, got {other:?}"),
    };
    assert!(res6.reused);
    assert_eq!(res6.copy_plan, CopyPlan::Full);
    let (ref6, _) = planner.commit_reservation(res6, 6);

    // Release slot 2 (gen=5), commit Frame 7 (reusing slot 2 -> gen=7) and Frame 8
    // while keeping slot 1 (gen=6) released; commit Frame 9 -> slot 1 has age == 3 -> Full!
    planner.on_slot_released(ref5.pool_id, ref5.slot_id);
    let r7 = vec![Rectangle::new(2, 2, 4, 4)];
    let res7 = match planner.plan_step(sid, key, Some(&r7)) {
        PlanStep::Ready(res) => res,
        other => panic!("expected Ready, got {other:?}"),
    };
    let (ref7, _) = planner.commit_reservation(res7, 7);
    planner.on_slot_released(ref6.pool_id, ref6.slot_id); // slot 1 is at gen=6
    let res8 = match planner.plan_step(sid, key, Some(&r7)) {
        PlanStep::Ready(res) => res,
        other => panic!("expected Ready, got {other:?}"),
    };
    // `res8` picked slot 1 (gen=6, age=2); commit it as gen=8.
    let (ref8, _) = planner.commit_reservation(res8, 8);
    // Keep slot 2 (gen=7) busy while committing gen=9 into a fresh slot, then release slot 2 (gen=7)
    // and commit gen=10 -> age = 10 - 7 = 3 -> Full!
    let res9 = match planner.plan_step(sid, key, Some(&r7)) {
        PlanStep::Ready(res) => res,
        other => panic!("expected Ready, got {other:?}"),
    };
    let (_ref9, _) = planner.commit_reservation(res9, 9);
    planner.on_slot_released(ref7.pool_id, ref7.slot_id); // slot 2 is at gen=7
    let res10 = match planner.plan_step(sid, key, Some(&r7)) {
        PlanStep::Ready(res) => res,
        other => panic!("expected Ready, got {other:?}"),
    };
    assert!(res10.reused);
    assert_eq!(res10.slot_id, ref7.slot_id);
    assert_eq!(res10.copy_plan, CopyPlan::Full);
    let _ = planner.commit_reservation(res10, 10);
    planner.on_slot_released(ref8.pool_id, ref8.slot_id);

    let stats = planner.stats(true);
    assert!(stats.active);
    assert_eq!(stats.pool_id, 1);
    assert_eq!(stats.frames_sent, 10);
    assert!(stats.partial_damage_frames >= 3);
    assert!(stats.slot_reuses >= 6);
    assert_eq!(stats.pool_resizes, 0);
}

#[test]
fn test_slot_planner_resize_eviction_grow_max_cap_and_badmap_rollback() {
    let mut planner = LocalShmSlotPlanner::new(1);
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);
    // 1024 x 512 x 4 = 2 MiB per slot -> 2 slots fit inside initial 4 MiB pool.
    let key_2m = LocalShmSlotKey {
        width: 1024,
        height: 512,
        format: BufferFormat::Xrgb8888,
    };

    let PlanStep::NeedInit { initial_size } = planner.plan_step(s1, key_2m, None) else {
        panic!("expected NeedInit");
    };
    assert_eq!(initial_size, INITIAL_LOCAL_SHM_POOL_BYTES);
    planner.on_pool_initialized(initial_size);

    let PlanStep::Ready(r1) = planner.plan_step(s1, key_2m, None) else {
        panic!("expected Ready for s1");
    };
    let (ref1, _) = planner.commit_reservation(r1, 1);

    let PlanStep::Ready(r2) = planner.plan_step(s2, key_2m, None) else {
        panic!("expected Ready for s2");
    };
    let (ref2, _) = planner.commit_reservation(r2, 2);

    // Release s1 (2 MiB FreeCached), keep s2 busy (2 MiB).
    // Now commit a 3rd surface s3 (2 MiB): MUST evict s1's LRU FreeCached slot
    // WITHOUT growing the pool!
    planner.on_slot_released(ref1.pool_id, ref1.slot_id);
    let s3 = WlSurfaceId(3);
    let PlanStep::Ready(r3) = planner.plan_step(s3, key_2m, None) else {
        panic!("expected Ready via LRU eviction without growth");
    };
    assert_eq!(planner.stats(true).pool_resizes, 0);
    let (ref3, _) = planner.commit_reservation(r3, 3);

    // Now BOTH s2 and s3 (4 MiB total) are BUSY -> committing s1 MUST grow 4 MiB -> 8 MiB.
    match planner.plan_step(s1, key_2m, None) {
        PlanStep::NeedGrow { new_size } => {
            assert_eq!(new_size, 8 * 1024 * 1024);
            planner.on_pool_grown(new_size);
        },
        other => panic!("expected NeedGrow(8 MiB), got {other:?}"),
    }
    assert_eq!(planner.take_pending_resize(), Some((1, 8 * 1024 * 1024)));
    assert_eq!(planner.take_pending_resize(), None);

    // Test BadMap rollback: reserve a slot, then roll back -> bytes return to free list
    // and frames_sent / surface_history do NOT advance.
    let frames_before = planner.stats(true).frames_sent;
    let PlanStep::Ready(bad_res) = planner.plan_step(s1, key_2m, None) else {
        panic!("expected Ready after grow");
    };
    let free_during = planner.free_list.total_free_bytes();
    planner.rollback_reservation(bad_res);
    assert_eq!(
        planner.free_list.total_free_bytes(),
        free_during + 2 * 1024 * 1024
    );
    assert_eq!(planner.stats(true).frames_sent, frames_before);

    // Resize s2 while ref2 is BUSY -> marks ref2 evict_on_release and clears history.
    let key_small = LocalShmSlotKey {
        width: 64,
        height: 64,
        format: BufferFormat::Argb8888,
    };
    let PlanStep::Ready(r2_small) = planner.plan_step(s2, key_small, None) else {
        panic!("expected Ready for resized s2");
    };
    let (ref2_small, _) = planner.commit_reservation(r2_small, 4);
    let free_before_rel = planner.free_list.total_free_bytes();
    planner.on_slot_released(ref2.pool_id, ref2.slot_id);
    assert_eq!(
        planner.free_list.total_free_bytes(),
        free_before_rel + 2 * 1024 * 1024,
        "Resized busy slot must evict straight back to free list on release"
    );

    // Invalidate s2 and s3; unknown/duplicate releases are ignored safely.
    planner.invalidate_surface(s2);
    assert!(!planner.has_synced_surface(s2));
    planner.on_slot_released(ref2_small.pool_id, ref2_small.slot_id);
    planner.on_slot_released(ref3.pool_id, ref3.slot_id);
    planner.invalidate_surface(s3);
    planner.on_slot_released(99, 1);
    planner.on_slot_released(1, 999_999);
    planner.on_slot_released(ref3.pool_id, ref3.slot_id);

    // Fill up to MAX_LOCAL_SHM_POOL_BYTES (512 MiB) with busy 256 MiB slots,
    // then verify the 3rd busy 256 MiB slot returns FallbackToSpeshka!
    let key_256m = LocalShmSlotKey {
        width: 8192,
        height: 8192,
        format: BufferFormat::Xrgb8888,
    };
    for idx in 10u64..12u64 {
        let sid = WlSurfaceId(idx);
        loop {
            match planner.plan_step(sid, key_256m, None) {
                PlanStep::NeedGrow { new_size } => planner.on_pool_grown(new_size),
                PlanStep::Ready(res) => {
                    let _ = planner.commit_reservation(res, idx);
                    break;
                },
                other => panic!("unexpected plan step {other:?} for slot {idx}"),
            }
        }
    }
    assert_eq!(planner.pool_size_bytes(), MAX_LOCAL_SHM_POOL_BYTES);
    assert!(matches!(
        planner.plan_step(WlSurfaceId(12), key_256m, None),
        PlanStep::FallbackToSpeshka
    ));
    assert_eq!(planner.stats(true).speshka_fallbacks, 1);
}

#[test]
fn test_local_shm_buffer_data_lifecycle_state_machine() {
    // 1. Dropped while PENDING: destroys immediately and sends LocalShmSlotReleased once.
    {
        let (ser, rx) = Serializer::<Event, crate::serialization::Request>::new_test_client();
        let data = LocalShmBufferData::new_for_test(1, 10, ser.writer());
        assert_eq!(data.state(), LocalShmBufferData::PENDING);
        let destroyed = AtomicUsize::new(0);
        data.handle_drop(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(data.state(), LocalShmBufferData::DEAD);
        assert_eq!(destroyed.load(Ordering::Relaxed), 1);
        assert_eq!(
            drain_events(&rx),
            vec![Event::LocalShmSlotReleased {
                pool_id: 1,
                slot_id: 10
            }]
        );
        drop(data);
        assert!(drain_events(&rx).is_empty());
    }

    // 2. Attached (PENDING -> ACTIVE), then released while still held, then dropped.
    {
        let (ser, rx) = Serializer::<Event, crate::serialization::Request>::new_test_client();
        let data = LocalShmBufferData::new_for_test(1, 11, ser.writer());
        assert!(data.activate().is_ok());
        assert_eq!(data.state(), LocalShmBufferData::ACTIVE);
        assert_eq!(data.activate(), Err(ActivateBufferError::AlreadyActive));

        let destroyed = AtomicUsize::new(0);
        data.handle_release(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(data.state(), LocalShmBufferData::DEAD);
        assert_eq!(destroyed.load(Ordering::Relaxed), 1);
        assert_eq!(
            drain_events(&rx),
            vec![Event::LocalShmSlotReleased {
                pool_id: 1,
                slot_id: 11
            }]
        );

        // Subsequent drop and duplicate release are no-ops.
        data.handle_drop(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        data.handle_release(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(destroyed.load(Ordering::Relaxed), 1);
        assert!(drain_events(&rx).is_empty());
    }

    // 3. Attached (ACTIVE), dropped while ACTIVE -> DESTROY_ON_RELEASE (no destroy/release yet!),
    //    then wl_buffer.release -> DEAD (destroys & releases exactly once).
    {
        let (ser, rx) = Serializer::<Event, crate::serialization::Request>::new_test_client();
        let data = LocalShmBufferData::new_for_test(1, 12, ser.writer());
        assert!(data.activate().is_ok());
        let destroyed = AtomicUsize::new(0);
        data.handle_drop(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(data.state(), LocalShmBufferData::DESTROY_ON_RELEASE);
        assert_eq!(destroyed.load(Ordering::Relaxed), 0);
        assert!(drain_events(&rx).is_empty());

        data.handle_release(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(data.state(), LocalShmBufferData::DEAD);
        assert_eq!(destroyed.load(Ordering::Relaxed), 1);
        assert_eq!(
            drain_events(&rx),
            vec![Event::LocalShmSlotReleased {
                pool_id: 1,
                slot_id: 12
            }]
        );
    }

    // 4. Dropped while DESTROY_ON_RELEASE (host disconnected without release) releases once,
    //    and a disconnected Serializer writer silently drops stale releases without
    //    affecting a newer connection's Serializer.
    {
        let (old_ser, old_rx) =
            Serializer::<Event, crate::serialization::Request>::new_test_client();
        let (_new_ser, new_rx) =
            Serializer::<Event, crate::serialization::Request>::new_test_client();
        let data = LocalShmBufferData::new_for_test(1, 13, old_ser.writer());
        assert!(data.activate().is_ok());
        data.handle_drop(|| {});
        assert_eq!(data.state(), LocalShmBufferData::DESTROY_ON_RELEASE);

        old_ser.disconnect_active_connection();
        drop(data);
        assert!(drain_events(&old_rx).is_empty());
        assert!(drain_events(&new_rx).is_empty());
    }
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_shared_memfd_map_seal_write_and_grow() {
    let mut map = SharedMemfdMap::try_new(4096).unwrap();
    assert_eq!(map.len(), 4096);

    let seals = SealFlag::from_bits_retain(fcntl(map.fd(), FcntlArg::F_GET_SEALS).unwrap());
    assert!(seals.contains(SealFlag::F_SEAL_SHRINK));
    assert!(!seals.contains(SealFlag::F_SEAL_GROW));
    assert!(!seals.contains(SealFlag::F_SEAL_SEAL));

    // Shrinking an F_SEAL_SHRINK memfd must be rejected with EPERM.
    assert_eq!(unistd::ftruncate(map.fd(), 1024), Err(Errno::EPERM));

    // SAFETY: No other process holds this test memfd.
    let slot0 = unsafe { map.slot_slice_mut(0, 64) };
    slot0.fill(0x5A);

    map.grow(16_384).unwrap();
    assert_eq!(map.len(), 16_384);

    // SAFETY: No other process holds this test memfd.
    let slot0_after = unsafe { map.slot_slice_mut(0, 64) };
    assert!(slot0_after.iter().all(|&b| b == 0x5A));

    // SAFETY: No other process holds this test memfd.
    let slot_tail = unsafe { map.slot_slice_mut(16_384 - 64, 64) };
    assert!(slot_tail.iter().all(|&b| b == 0));
    slot_tail.fill(0xA5);

    let mut verify = [0u8; 64];
    pread_exact_fd(map.fd(), &mut verify, 16_384 - 64).unwrap();
    assert!(verify.iter().all(|&b| b == 0xA5));
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_fd_channel_seqpacket_send_recv_and_eof() {
    let (server_chan, client_chan) = socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC,
    )
    .unwrap();
    set_fd_nonblocking(server_chan.as_fd()).unwrap();
    set_fd_nonblocking(client_chan.as_fd()).unwrap();

    // Empty channel returns Ok(None).
    assert!(try_recv_fd_msg(client_chan.as_fd()).unwrap().is_none());

    let mut map = SharedMemfdMap::try_new(8192).unwrap();
    // SAFETY: Test owns the memfd exclusively before sending.
    unsafe { map.slot_slice_mut(0, 16) }.copy_from_slice(b"wprs-local-shm!!");
    send_local_shm_pool_fd(server_chan.as_fd(), 1, 8192, map.fd()).unwrap();

    let msg = try_recv_fd_msg(client_chan.as_fd())
        .unwrap()
        .expect("expected LocalShmPool datagram");
    let FdChannelMsg::LocalShmPool {
        pool_id,
        initial_size,
        fd,
    } = msg
    else {
        panic!("expected LocalShmPool, got {msg:?}");
    };
    assert_eq!(pool_id, 1);
    assert_eq!(initial_size, 8192);
    let mut read_back = [0u8; 16];
    pread_exact_fd(fd.as_fd(), &mut read_back, 0).unwrap();
    assert_eq!(&read_back, b"wprs-local-shm!!");

    drop(server_chan);
    let eof_err = try_recv_fd_msg(client_chan.as_fd()).unwrap_err();
    assert_eq!(eof_err.kind(), io::ErrorKind::UnexpectedEof);
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_local_shm_handshake_probe_direct_stripped_and_invalid_ack() {
    use std::thread;

    // 1. Direct same-kernel AF_UNIX pair: probe succeeds and returns live SOCK_SEQPACKET pair.
    {
        let (mut srv_stream, mut cli_stream) = UnixStream::pair().unwrap();
        let probe = prepare_server_local_shm_probe().expect("Linux memfd/socketpair must succeed");
        let srv_thread = thread::spawn(move || {
            run_server_local_shm_probe(&mut srv_stream, probe, Duration::from_secs(5))
        });
        let cli_chan = run_client_local_shm_probe(&mut cli_stream)
            .unwrap()
            .expect("Direct AF_UNIX probe must establish client_chan");
        let srv_chan = srv_thread
            .join()
            .unwrap()
            .unwrap()
            .expect("Direct AF_UNIX probe must establish server_chan");

        let map = SharedMemfdMap::try_new(4096).unwrap();
        send_local_shm_pool_fd(srv_chan.as_fd(), 1, 4096, map.fd()).unwrap();
        assert!(matches!(
            try_recv_fd_msg(cli_chan.as_fd()).unwrap(),
            Some(FdChannelMsg::LocalShmPool {
                pool_id: 1,
                initial_size: 4096,
                ..
            })
        ));
    }

    // 2. Raw byte-forwarding proxy (simulating `ssh -L` stripping SCM_RIGHTS + chunked reads):
    //    both sides cleanly negotiate fallback (`Ok(None)`) with zero hang/error.
    {
        let (mut srv_stream, proxy_srv) = UnixStream::pair().unwrap();
        let (proxy_cli, mut cli_stream) = UnixStream::pair().unwrap();
        let probe = prepare_server_local_shm_probe().unwrap();
        let mut proxy_srv_r = proxy_srv.try_clone().unwrap();
        let mut proxy_srv_w = proxy_srv;
        let mut proxy_cli_r = proxy_cli.try_clone().unwrap();
        let mut proxy_cli_w = proxy_cli;

        let t_s2c = thread::spawn(move || {
            let mut buf = [0u8; 3];
            while let Ok(n) = proxy_srv_r.read(&mut buf) {
                if n == 0 || proxy_cli_w.write_all(&buf[..n]).is_err() {
                    break;
                }
                let _ = proxy_cli_w.flush();
            }
        });
        let t_c2s = thread::spawn(move || {
            let mut buf = [0u8; 16];
            while let Ok(n) = proxy_cli_r.read(&mut buf) {
                if n == 0 || proxy_srv_w.write_all(&buf[..n]).is_err() {
                    break;
                }
                let _ = proxy_srv_w.flush();
            }
        });

        let srv_thread = thread::spawn(move || {
            run_server_local_shm_probe(&mut srv_stream, probe, Duration::from_secs(5))
        });
        let cli_res = run_client_local_shm_probe(&mut cli_stream).unwrap();
        assert!(
            cli_res.is_none(),
            "Stripped SCM_RIGHTS proxy must fall back cleanly on client"
        );
        let srv_res = srv_thread.join().unwrap().unwrap();
        assert!(
            srv_res.is_none(),
            "Stripped SCM_RIGHTS proxy must fall back cleanly on server"
        );
        drop(cli_stream);
        t_s2c.join().unwrap();
        t_c2s.join().unwrap();
    }

    // 3. Invalid ack byte (neither 0 nor 1) is rejected as protocol error.
    {
        let (mut srv_stream, mut cli_stream) = UnixStream::pair().unwrap();
        let probe = prepare_server_local_shm_probe().unwrap();
        let srv_thread = thread::spawn(move || {
            run_server_local_shm_probe(&mut srv_stream, probe, Duration::from_secs(5))
        });
        let mut nonce = [0u8; LOCAL_SHM_PROBE_NONCE_LEN];
        cli_stream.read_exact(&mut nonce).unwrap();
        cli_stream.write_all(&[2u8]).unwrap();
        cli_stream.flush().unwrap();
        assert!(srv_thread.join().unwrap().is_err());
    }
}

#[test]
fn test_slot_planner_reclaim_idle_cached_slots_and_bounded_chunk_planning() {
    let mut planner = LocalShmSlotPlanner::new(1);
    let t0 = Instant::now();
    // 1024 x 512 x 4 = 2 MiB per slot; 16 MiB pool fits 8 slots.
    let key_2m = LocalShmSlotKey {
        width: 1024,
        height: 512,
        format: BufferFormat::Xrgb8888,
    };
    planner.on_pool_initialized_at(16 * 1024 * 1024, t0);

    // Allocate 6 slots (12 MiB total): keep s1 BUSY, release s2..s6 at t0.
    let mut refs = Vec::new();
    for i in 1u64..=6 {
        let PlanStep::Ready(res) = planner.plan_step(WlSurfaceId(i), key_2m, None) else {
            panic!("expected Ready for surface {i}");
        };
        assert!(!res.needs_prealloc);
        let (buf_ref, _) = planner.commit_reservation(res, i);
        refs.push(buf_ref);
    }
    for buf_ref in &refs[1..] {
        planner.on_slot_released_at(buf_ref.pool_id, buf_ref.slot_id, t0);
    }

    let page_size = 4096usize;
    let grace = Duration::from_secs(30);
    let min_hole = 1024 * 1024;
    let max_per_tick = 8 * 1024 * 1024;

    // Before grace period elapses, nothing is evicted or punched.
    let early = planner.plan_reclaim_step(
        t0 + Duration::from_secs(29),
        page_size,
        grace,
        min_hole,
        max_per_tick,
    );
    assert!(early.is_empty());

    // After grace period: 5 idle FreeCached slots (10 MiB) + 4 MiB tail = 14 MiB
    // free at [2 MiB..16 MiB); s1 at [0..2 MiB) is BUSY and MUST NOT be touched.
    // Tick 1 is bounded to 8 MiB -> [2 MiB..10 MiB).
    let t1 = t0 + grace;
    let tick1 = planner.plan_reclaim_step(t1, page_size, grace, min_hole, max_per_tick);
    assert_eq!(tick1, vec![(2 * 1024 * 1024, 8 * 1024 * 1024)]);
    for (off, len) in tick1 {
        planner.on_range_punched(off, len);
    }

    // Tick 2 finishes the remaining 6 MiB -> [10 MiB..16 MiB).
    let tick2 = planner.plan_reclaim_step(t1, page_size, grace, min_hole, max_per_tick);
    assert_eq!(tick2, vec![(10 * 1024 * 1024, 6 * 1024 * 1024)]);
    for (off, len) in tick2 {
        planner.on_range_punched(off, len);
    }

    // Tick 3 has no remaining dirty bytes -> empty.
    let tick3 = planner.plan_reclaim_step(t1, page_size, grace, min_hole, max_per_tick);
    assert!(tick3.is_empty());
    assert_eq!(planner.stats(true).reclaimed_bytes, 14 * 1024 * 1024);
    assert_eq!(planner.stats(true).slots_busy, 1);

    // Re-allocating from the punched hole marks `needs_prealloc = true`.
    let PlanStep::Ready(reused_res) = planner.plan_step(WlSurfaceId(99), key_2m, None) else {
        panic!("expected Ready from punched hole");
    };
    assert!(reused_res.needs_prealloc);
    assert!(reused_res.offset >= 2 * 1024 * 1024);
    planner.rollback_reservation(reused_res);
}

#[test]
fn test_slot_free_list_punch_excludes_unaligned_busy_boundary_pages() {
    let t0 = Instant::now();
    let mut fl = SlotFreeList::new_at(4 * 1024 * 1024, t0);
    // Allocate a 4160-byte (not 4 KiB-aligned) busy slot at [0..4160).
    let (busy_off, _) = fl.alloc_from_existing_tracked(4160).unwrap();
    assert_eq!(busy_off, 0);
    // Remaining free range is [4160..4 MiB). Interior page-aligned range MUST
    // start at 8192 (excluding page [4096..8192) shared with the busy slot!).
    let chunks = fl.plan_punch_ranges(
        t0 + Duration::from_secs(30),
        4096,
        Duration::from_secs(30),
        1024 * 1024,
        8 * 1024 * 1024,
    );
    assert_eq!(chunks, vec![(8192, 4 * 1024 * 1024 - 8192)]);
    fl.mark_punched(8192, 4 * 1024 * 1024 - 8192);
    // Subsequent tick must not re-punch.
    let next = fl.plan_punch_ranges(
        t0 + Duration::from_secs(60),
        4096,
        Duration::from_secs(30),
        1024 * 1024,
        8 * 1024 * 1024,
    );
    assert!(next.is_empty());
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_aligned_cmsg_buf_handles_more_than_four_fds_without_ctrunc_leak() {
    let (tx, rx) = socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC,
    )
    .unwrap();
    set_fd_nonblocking(rx.as_fd()).unwrap();

    // Send 8 fds (> old cmsg_space!([RawFd; 4]) limit) in one datagram; the
    // oversized AlignedCmsgBuf must receive all 8 cleanly without MSG_CTRUNC,
    // wrap each in OwnedFd, and reject the message with InvalidData (expected 1 fd)
    // without leaking any file descriptors.
    let fds_to_send: Vec<OwnedFd> = (0..8)
        .map(|_| memfd::memfd_create(c"wprs-u45-test", MFdFlags::MFD_CLOEXEC).unwrap())
        .collect();
    let raw_fds: Vec<RawFd> = fds_to_send.iter().map(AsRawFd::as_raw_fd).collect();
    let hdr = encode_fd_msg_header(FD_MSG_KIND_LOCAL_SHM_POOL, 1, 4096);
    let iov = [IoSlice::new(&hdr)];
    let cmsgs = [ControlMessage::ScmRights(&raw_fds)];
    let sent =
        socket::sendmsg::<()>(tx.as_raw_fd(), &iov, &cmsgs, MsgFlags::MSG_NOSIGNAL, None).unwrap();
    assert_eq!(sent, FD_CHANNEL_HEADER_LEN);

    let err = try_recv_fd_msg(rx.as_fd()).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(
        err.to_string().contains("received 8"),
        "expected all 8 fds received without MSG_CTRUNC, got: {err}"
    );
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_shared_memfd_map_mremap_growth_hugepage_and_punch_hole_compat() {
    // 4 MiB >= HUGE_PAGE_MIN_BYTES (2 MiB) exercises MADV_HUGEPAGE + mremap.
    let mut map = SharedMemfdMap::try_new(4 * 1024 * 1024).unwrap();
    assert_eq!(map.len(), 4 * 1024 * 1024);

    // SAFETY: Test owns this memfd exclusively.
    unsafe { map.slot_slice_mut(0, 4096) }.fill(0x3C);
    // SAFETY: Test owns this memfd exclusively.
    unsafe { map.slot_slice_mut(4 * 1024 * 1024 - 4096, 4096) }.fill(0xC3);

    // Grow 4 MiB -> 16 MiB via mremap and verify existing bytes survive intact.
    map.grow(16 * 1024 * 1024).unwrap();
    assert_eq!(map.len(), 16 * 1024 * 1024);
    // SAFETY: Test owns this memfd exclusively.
    assert!(
        unsafe { map.slot_slice_mut(0, 4096) }
            .iter()
            .all(|&b| b == 0x3C)
    );
    // SAFETY: Test owns this memfd exclusively.
    assert!(
        unsafe { map.slot_slice_mut(4 * 1024 * 1024 - 4096, 4096) }
            .iter()
            .all(|&b| b == 0xC3)
    );

    // Dirty an interior 4 MiB span and verify punch_hole reclaims blocks
    // without disturbing adjacent boundary pages.
    let hole_off = 4096usize;
    let hole_len = 4 * 1024 * 1024 - 8192;
    // SAFETY: Test owns this memfd exclusively.
    unsafe { map.slot_slice_mut(hole_off, hole_len) }.fill(0x77);
    let blocks_before = stat::fstat(map.fd()).unwrap().st_blocks;
    map.punch_hole(hole_off, hole_len).unwrap();
    let blocks_after = stat::fstat(map.fd()).unwrap().st_blocks;
    assert!(
        blocks_after + 4096 < blocks_before,
        "expected st_blocks to drop after punch_hole: before={blocks_before}, after={blocks_after}"
    );
    // SAFETY: Test owns this memfd exclusively.
    assert!(
        unsafe { map.slot_slice_mut(0, 4096) }
            .iter()
            .all(|&b| b == 0x3C)
    );
    // SAFETY: Test owns this memfd exclusively.
    assert!(
        unsafe { map.slot_slice_mut(4 * 1024 * 1024 - 4096, 4096) }
            .iter()
            .all(|&b| b == 0xC3)
    );
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_local_shm_server_pool_reclaim_punches_hole_and_reallocates() {
    let (server_chan, client_chan) = socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC,
    )
    .unwrap();
    set_fd_nonblocking(server_chan.as_fd()).unwrap();
    set_fd_nonblocking(client_chan.as_fd()).unwrap();

    let mut pool = LocalShmServerPool::new(LocalFdChannel::new(server_chan));
    let width = 1024i32;
    let height = 1024i32; // 4 MiB per slot
    let stride = width * 4;
    let meta = BufferMetadata {
        width,
        height,
        stride,
        format: BufferFormat::Xrgb8888,
    };
    let src_bytes = vec![0x42u8; (stride as usize) * (height as usize)];
    let src_ptr = src_bytes.as_ptr();

    // Allocate two 4 MiB slots -> pool grows to 8 MiB.
    let mut slot_refs = Vec::new();
    for sid in [WlSurfaceId(1), WlSurfaceId(2)] {
        // SAFETY: `src_bytes` is live for this call.
        let bp = unsafe { BufferPointer::new(&src_ptr, src_bytes.len()) };
        let PrepareLocalShmOutcome::Ready { reservation, .. } =
            pool.prepare_and_copy(sid, bp, meta, None)
        else {
            panic!("expected Ready for {sid:?}");
        };
        let (buf_ref, _) = pool.commit_reservation(reservation, sid.0);
        slot_refs.push(buf_ref);
    }
    let _ = try_recv_fd_msg(client_chan.as_fd()).unwrap();

    let fd = pool.backing_fd().expect("pool initialized");
    let allocated_before = (stat::fstat(fd).unwrap().st_blocks as u64) * 512;
    assert!(
        allocated_before >= 8 * 1024 * 1024,
        "expected >= 8 MiB allocated before reclaim, got {allocated_before}"
    );

    // Release both slots, invalidate surfaces, and run reclaim past grace.
    for buf_ref in &slot_refs {
        pool.on_slot_released(buf_ref.pool_id, buf_ref.slot_id);
    }
    pool.invalidate_surface(WlSurfaceId(1));
    pool.invalidate_surface(WlSurfaceId(2));

    let reclaimed = pool.reclaim_step_with(
        Instant::now() + LOCAL_SHM_RECLAIM_IDLE_GRACE + Duration::from_secs(1),
        LOCAL_SHM_RECLAIM_IDLE_GRACE,
        LOCAL_SHM_MIN_PUNCH_HOLE_BYTES,
        LOCAL_SHM_MAX_PUNCH_BYTES_PER_TICK,
    );
    assert_eq!(reclaimed, 8 * 1024 * 1024);

    let fd = pool.backing_fd().expect("pool still initialized");
    let allocated_after = (stat::fstat(fd).unwrap().st_blocks as u64) * 512;
    assert!(
        allocated_after < 512 * 1024,
        "expected < 512 KiB resident after punch_hole, got {allocated_after}"
    );
    // F_SEAL_SHRINK remains intact after hole-punching.
    let seals = SealFlag::from_bits_retain(fcntl(fd, FcntlArg::F_GET_SEALS).unwrap());
    assert!(seals.contains(SealFlag::F_SEAL_SHRINK));

    // Re-allocating into the punched hole re-preallocates cleanly and writes pixels.
    // SAFETY: `src_bytes` is live for this call.
    let bp = unsafe { BufferPointer::new(&src_ptr, src_bytes.len()) };
    let PrepareLocalShmOutcome::Ready { reservation, .. } =
        pool.prepare_and_copy(WlSurfaceId(3), bp, meta, None)
    else {
        panic!("expected Ready on post-reclaim reallocation");
    };
    let (buf_ref, _) = pool.commit_reservation(reservation, 3);
    let mut verify = [0u8; 64];
    pread_exact_fd(
        pool.backing_fd().unwrap(),
        &mut verify,
        libc::off_t::from(buf_ref.offset),
    )
    .unwrap();
    assert!(verify.iter().all(|&b| b == 0x42));
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_d6_memfd_fallback_on_eperm_enosys_and_fallocate_prealloc() {
    use std::fs;

    let tmp_dir = env::temp_dir().join(format!(
        "wprs-d6-shm-fallback-{}-{}",
        process::id(),
        state_dir::mint_random_id_128([0; 16])[0]
    ));
    fs::create_dir_all(&tmp_dir).unwrap();
    let dirs = vec![tmp_dir.clone()];

    for simulated_err in [Errno::EPERM, Errno::ENOSYS, Errno::EACCES] {
        let (fd, allow_sealing) =
            create_backing_shm_fd_with(|_| Err(simulated_err), &dirs).unwrap();
        assert!(!allow_sealing);
        let st = stat::fstat(&fd).unwrap();
        assert!(SFlag::from_bits_truncate(st.st_mode).contains(SFlag::S_IFREG));
        assert_eq!(st.st_nlink, 0, "fallback file must be anonymous/unlinked");

        let mut map = SharedMemfdMap::try_new_from_fd(fd, allow_sealing, 64 * 1024).unwrap();
        let st_after = stat::fstat(map.fd()).unwrap();
        assert_eq!(st_after.st_size, 64 * 1024);
        assert!(
            (st_after.st_blocks as u64) * 512 >= 64 * 1024,
            "fallocate must pre-allocate backing blocks (st_blocks={})",
            st_after.st_blocks
        );

        // SAFETY: Test owns fallback file exclusively.
        unsafe { map.slot_slice_mut(0, 32) }.fill(0x5E);
        map.grow(128 * 1024).unwrap();
        // SAFETY: Test owns fallback file exclusively.
        assert!(
            unsafe { map.slot_slice_mut(0, 32) }
                .iter()
                .all(|&b| b == 0x5E)
        );
    }

    // No stray named files left behind in fallback directory.
    assert_eq!(fs::read_dir(&tmp_dir).unwrap().count(), 0);
    fs::remove_dir_all(&tmp_dir).unwrap();

    // Verify `preallocate_fd_range` surfaces kernel errors cleanly instead of
    // swallowing them (pipe fd -> ESPIPE, F_SEAL_GROW memfd -> EPERM, and
    // off_t overflow -> InvalidInput), and that `SharedMemfdMap::grow` leaves
    // `(ptr, len)` intact when `fallocate` fails.
    let (r_fd, _w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    assert!(preallocate_fd_range(r_fd.as_fd(), 0, 4096).is_err());
    assert_eq!(
        preallocate_fd_range(r_fd.as_fd(), usize::MAX - 1024, 4096)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidInput,
    );

    let mut sealed_map = SharedMemfdMap::try_new(8192).unwrap();
    // SAFETY: Test owns this memfd exclusively.
    unsafe { sealed_map.slot_slice_mut(0, 16) }.fill(0x99);
    fcntl(
        sealed_map.fd(),
        FcntlArg::F_ADD_SEALS(SealFlag::F_SEAL_GROW),
    )
    .unwrap();
    let grow_err = sealed_map.grow(16_384).unwrap_err();
    assert_eq!(grow_err.raw_os_error(), Some(libc::EPERM));
    assert_eq!(sealed_map.len(), 8192);
    // SAFETY: Test owns this memfd exclusively and failed grow left mapping intact.
    assert!(
        unsafe { sealed_map.slot_slice_mut(0, 16) }
            .iter()
            .all(|&b| b == 0x99)
    );
}
