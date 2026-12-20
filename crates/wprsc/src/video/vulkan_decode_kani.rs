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

//! Kani bounded model-checking proofs for Vulkan Video DPB slot tracking
//! (`Av1DpbSlotTracker`, `H26xDpbSlotTracker`, `populate_h265_ref_pic_sets`),
//! output slot selection (`select_free_output_slot`), and coded-extent /
//! bitstream alignment bounds (`align_decode_coded_extent`,
//! `checked_round_up_u64`).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use ash::vk;
use ash::vk::native;
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_HEIGHT;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_PIXELS;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_WIDTH;

use super::Av1DpbSlotTracker;
use super::Av1PhysicalSlotInfo;
use super::H26xDpbSlotTracker;
use super::H26xPhysicalSlotInfo;
use super::VideoDecodeCodecCaps;
use super::align_decode_coded_extent;
use super::checked_round_up_u64;
use super::populate_h265_ref_pic_sets;
use super::select_free_output_slot;
use crate::video::bitstream::ZeroBitfieldFlags;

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

fn dummy_av1_info(order_hint: u8) -> Av1PhysicalSlotInfo {
    Av1PhysicalSlotInfo {
        frame_type: 1,
        ref_frame_sign_bias: 0,
        order_hint,
        saved_order_hints: [0; 8],
        disable_frame_end_update_cdf: false,
        segmentation_enabled: false,
    }
}

fn check_av1_dpb_inductive<const N: usize>() {
    // Construct an arbitrary reachable `Av1DpbSlotTracker` state: every virtual
    // slot maps to `None` or a valid physical slot `< N`, and `next_alloc_cursor < N`.
    let mut av1 = Av1DpbSlotTracker::new(N);
    for dst in &mut av1.virtual_to_physical {
        if kani::any() {
            let phys: usize = kani::any();
            kani::assume(phys < N);
            *dst = Some(phys);
        }
    }
    let cursor: usize = kani::any();
    kani::assume(cursor < N);
    av1.next_alloc_cursor = cursor;
    av1.needs_session_reset = false;

    let is_keyframe: bool = kani::any();
    let refresh_flags: u8 = if is_keyframe { 0xFF } else { kani::any() };

    // Use a fixed-length slice padded with `usize::MAX` (ignored by
    // `pick_setup_slot`'s `phys < self.num_dpb_slots` guard) so CBMC analyzes
    // `pick_setup_slot` once rather than once per dynamic slice length.
    let mut used_mask = [false; 4];
    let mut used_ref_slots = [usize::MAX; 4];
    if !is_keyframe {
        for slot_out in &mut used_ref_slots[..N] {
            if kani::any() {
                let s: usize = kani::any();
                kani::assume(s < N);
                used_mask[s] = true;
                *slot_out = s;
            }
        }
    }
    let picked = av1.pick_setup_slot(refresh_flags, is_keyframe, &used_ref_slots[..N]);
    if is_keyframe {
        assert_eq!(picked, Some(0));
    }

    // Count distinct pinned physical slots (unrefreshed virtual slots + current
    // frame's referenced slots). Whenever `< N` slots are pinned (in particular,
    // single-reference IPPP or `coincide_only` with `max_dpb_slots >= 2`),
    // `pick_setup_slot` MUST return `Some(slot)` (never `-1` / `None`).
    let mut pinned = [false; 4];
    if !is_keyframe {
        for (vidx, phys_opt) in av1.virtual_to_physical.iter().enumerate() {
            if (refresh_flags & (1u8 << vidx)) == 0
                && let Some(phys) = *phys_opt
            {
                pinned[phys] = true;
            }
        }
        for s in 0..N {
            if used_mask[s] {
                pinned[s] = true;
            }
        }
    }
    let mut pinned_count = 0usize;
    for &p in &pinned[..N] {
        if p {
            pinned_count += 1;
        }
    }
    assert_eq!(picked.is_some(), is_keyframe || pinned_count < N);

    if let Some(setup_slot) = picked {
        assert!(setup_slot < N);
        // Core VK3 invariant (`VUID-vkCmdDecodeVideoKHR-referenceNameSlotIndices-09262`):
        // `setup_slot` NEVER aliases any active reference slot of the current frame,
        // nor any surviving unrefreshed virtual slot.
        if !is_keyframe {
            assert!(!used_mask[setup_slot]);
            assert!(!pinned[setup_slot]);
        }
        av1.commit(setup_slot, refresh_flags, dummy_av1_info(42));
        assert!(!av1.needs_session_reset());
        assert!(av1.next_alloc_cursor < N);
        if refresh_flags != 0 {
            assert_eq!(av1.physical_meta(setup_slot), Some(dummy_av1_info(42)));
        }
        // Inductive postcondition: all virtual slots remain valid `< N`.
        for phys in av1.virtual_to_physical.into_iter().flatten() {
            assert!(phys < N);
        }
    }
}

#[kani::proof]
#[kani::unwind(10)]
fn verify_av1_dpb_reference_name_slot_indices_bounds() {
    let mut av1 = Av1DpbSlotTracker::new(4);
    for dst in &mut av1.virtual_to_physical {
        if kani::any() {
            let phys: usize = kani::any();
            kani::assume(phys < 4);
            *dst = Some(phys);
        }
    }
    let is_intra: bool = kani::any();
    let ref_frame_idx: [u8; 7] = kani::any();
    let slots = av1.reference_name_slot_indices(is_intra, &ref_frame_idx);
    for i in 0..7 {
        if is_intra {
            assert_eq!(slots[i], -1);
        } else {
            let expected =
                av1.virtual_to_physical[usize::from(ref_frame_idx[i] & 7)].map_or(-1, |s| s as i32);
            assert_eq!(slots[i], expected);
            assert!(slots[i] == -1 || (0..4).contains(&slots[i]));
        }
    }
}

#[kani::proof]
#[kani::unwind(10)]
fn verify_av1_dpb_pick_setup_slot_never_clobbers_refs_2_slots() {
    check_av1_dpb_inductive::<2>();
}

#[kani::proof]
#[kani::unwind(10)]
fn verify_av1_dpb_pick_setup_slot_never_clobbers_refs_4_slots() {
    check_av1_dpb_inductive::<4>();
}

fn check_h26x_dpb_inductive<const N: usize>() {
    let max_refs: usize = kani::any();
    kani::assume(max_refs >= 1 && max_refs < N);

    // Construct an arbitrary reachable `H26xDpbSlotTracker` state satisfying
    // the inductive invariant: at most `max_refs` slots occupied, `cursor < N`.
    let mut dpb = H26xDpbSlotTracker::new(N);
    let mut occupied_before = 0usize;
    let mut protected_mask = [false; 4];
    let mut protected = [usize::MAX; 4];
    for i in 0..N {
        if kani::any() && occupied_before < max_refs {
            let age: u64 = kani::any();
            kani::assume(age >= 1 && age < 100);
            dpb.slots[i] = Some((
                H26xPhysicalSlotInfo {
                    frame_num: 0,
                    poc: kani::any(),
                },
                age,
            ));
            protected_mask[i] = true;
            protected[i] = i;
            occupied_before += 1;
        }
    }
    let cursor: usize = kani::any();
    kani::assume(cursor < N);
    dpb.cursor = cursor;
    dpb.next_age = 100;
    dpb.needs_session_reset = false;

    let is_idr: bool = kani::any();
    let is_reference: bool = is_idr || kani::any();

    let setup_slot = dpb.pick_setup_slot(is_idr, &protected[..N]);
    assert!(setup_slot < N);
    if is_idr {
        assert_eq!(setup_slot, 0);
    } else {
        // Because `occupied_before <= max_refs < N`, a free or evictable
        // non-protected slot always exists, so `setup_slot` NEVER clobbers an
        // active reference.
        assert!(!protected_mask[setup_slot]);
    }

    let new_poc: i32 = kani::any();
    dpb.commit(
        setup_slot,
        is_idr,
        is_reference,
        H26xPhysicalSlotInfo {
            frame_num: 0,
            poc: new_poc,
        },
    );
    dpb.evict_to_max_refs(max_refs, setup_slot);

    let mut occupied_after = 0usize;
    for i in 0..N {
        if dpb.slots[i].is_some() {
            occupied_after += 1;
        }
    }
    assert!(occupied_after <= max_refs);
    assert!(dpb.cursor < N);
    if !is_reference {
        assert!(dpb.slots[setup_slot].is_none());
    } else {
        assert!(dpb.slots[setup_slot].is_some());
    }

    // Verify `retain_only_pocs` evicts every slot whose POC is absent.
    let keep_poc: i32 = kani::any();
    dpb.retain_only_pocs(&[keep_poc]);
    for i in 0..N {
        if let Some((info, _)) = dpb.slots[i] {
            assert_eq!(info.poc, keep_poc);
        }
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_h26x_dpb_eviction_and_active_ref_bounds_2_slots() {
    check_h26x_dpb_inductive::<2>();
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_h26x_dpb_eviction_and_active_ref_bounds_4_slots() {
    check_h26x_dpb_inductive::<4>();
}

fn check_rps_common(
    setup_slot: usize,
    std_pic: &native::StdVideoDecodeH265PictureInfo,
) -> (usize, usize) {
    let mut seen = [false; 4];
    let mut before_end = false;
    let mut before_count = 0usize;
    for &entry in &std_pic.RefPicSetStCurrBefore[..4] {
        if entry == 0xFF {
            before_end = true;
        } else {
            assert!(!before_end);
            let slot = usize::from(entry);
            assert!(slot < 4 && slot != setup_slot);
            assert!(!seen[slot]);
            seen[slot] = true;
            before_count += 1;
        }
    }
    assert!(
        std_pic.RefPicSetStCurrBefore[4] == 0xFF
            && std_pic.RefPicSetStCurrBefore[5] == 0xFF
            && std_pic.RefPicSetStCurrBefore[6] == 0xFF
            && std_pic.RefPicSetStCurrBefore[7] == 0xFF
    );
    let mut after_end = false;
    let mut after_count = 0usize;
    for &entry in &std_pic.RefPicSetStCurrAfter[..4] {
        if entry == 0xFF {
            after_end = true;
        } else {
            assert!(!after_end);
            let slot = usize::from(entry);
            assert!(slot < 4 && slot != setup_slot);
            assert!(!seen[slot]);
            seen[slot] = true;
            after_count += 1;
        }
    }
    assert!(
        std_pic.RefPicSetStCurrAfter[4] == 0xFF
            && std_pic.RefPicSetStCurrAfter[5] == 0xFF
            && std_pic.RefPicSetStCurrAfter[6] == 0xFF
            && std_pic.RefPicSetStCurrAfter[7] == 0xFF
    );
    (before_count, after_count)
}

fn empty_h265_pic(current_poc: i32) -> native::StdVideoDecodeH265PictureInfo {
    native::StdVideoDecodeH265PictureInfo {
        flags: native::StdVideoDecodeH265PictureInfoFlags::zero(),
        sps_video_parameter_set_id: 0,
        pps_seq_parameter_set_id: 0,
        pps_pic_parameter_set_id: 0,
        NumDeltaPocsOfRefRpsIdx: 0,
        PicOrderCntVal: current_poc,
        NumBitsForSTRefPicSetInSlice: 0,
        reserved: 0,
        RefPicSetStCurrBefore: [0xFF; 8],
        RefPicSetStCurrAfter: [0xFF; 8],
        RefPicSetLtCurr: [0xFF; 8],
    }
}

fn symbolic_h265_active_refs() -> (
    usize,
    [usize; 3],
    [i32; 3],
    [(usize, H26xPhysicalSlotInfo); 3],
) {
    let setup_slot: usize = kani::any();
    kani::assume(setup_slot < 4);
    let ref_slots = [
        (setup_slot + 1) & 3,
        (setup_slot + 2) & 3,
        (setup_slot + 3) & 3,
    ];
    let p0: i32 = kani::any();
    let p1: i32 = kani::any();
    let p2: i32 = kani::any();
    kani::assume(p0 != p1 && p0 != p2 && p1 != p2);
    let active_refs = [
        (
            ref_slots[0],
            H26xPhysicalSlotInfo {
                frame_num: 0,
                poc: p0,
            },
        ),
        (
            ref_slots[1],
            H26xPhysicalSlotInfo {
                frame_num: 0,
                poc: p1,
            },
        ),
        (
            ref_slots[2],
            H26xPhysicalSlotInfo {
                frame_num: 0,
                poc: p2,
            },
        ),
    ];
    (setup_slot, ref_slots, [p0, p1, p2], active_refs)
}

#[kani::proof]
#[kani::unwind(5)]
fn verify_populate_h265_ref_pic_sets_explicit_order_and_dedup() {
    let (setup_slot, ref_slots, [p0, p1, _], active_refs) = symbolic_h265_active_refs();
    let current_poc: i32 = kani::any();
    let eb0: i32 = kani::any();
    let eb1: i32 = kani::any();
    let ea0: i32 = kani::any();
    let ea1: i32 = kani::any();
    let mut std_pic = empty_h265_pic(current_poc);
    populate_h265_ref_pic_sets(
        current_poc,
        &active_refs,
        Some(&[eb0, eb1]),
        Some(&[ea0, ea1]),
        &mut std_pic,
    );
    let _ = check_rps_common(setup_slot, &std_pic);
    // Preserves exact slice RPS order for distinct matching POCs.
    if eb0 == p1 && eb1 == p0 {
        assert_eq!(std_pic.RefPicSetStCurrBefore[0], ref_slots[1] as u8);
        assert_eq!(std_pic.RefPicSetStCurrBefore[1], ref_slots[0] as u8);
    }
}

#[kani::proof]
#[kani::unwind(5)]
fn verify_populate_h265_ref_pic_sets_fallback_order_and_dedup() {
    let (setup_slot, ref_slots, [p0, p1, p2], active_refs) = symbolic_h265_active_refs();
    let current_poc: i32 = kani::any();
    let mut std_pic = empty_h265_pic(current_poc);
    populate_h265_ref_pic_sets(current_poc, &active_refs, None, None, &mut std_pic);
    let (before_count, after_count) = check_rps_common(setup_slot, &std_pic);
    let poc_of = |slot_u8: u8| -> i32 {
        let s = usize::from(slot_u8);
        if s == ref_slots[0] {
            p0
        } else if s == ref_slots[1] {
            p1
        } else {
            p2
        }
    };
    for i in 0..before_count {
        let p_i = poc_of(std_pic.RefPicSetStCurrBefore[i]);
        assert!(p_i < current_poc);
        if i + 1 < before_count {
            assert!(p_i > poc_of(std_pic.RefPicSetStCurrBefore[i + 1]));
        }
    }
    for i in 0..after_count {
        let p_i = poc_of(std_pic.RefPicSetStCurrAfter[i]);
        assert!(p_i > current_poc);
        if i + 1 < after_count {
            assert!(p_i < poc_of(std_pic.RefPicSetStCurrAfter[i + 1]));
        }
    }
}

#[kani::proof]
#[kani::unwind(5)]
fn verify_select_free_output_slot_wrap_free_and_respects_pinned() {
    // `select_free_output_slot` over full `usize` cursor (including
    // `usize::MAX`), symbolic busy flags, and symbolic pinned DPB slots.
    let f0: bool = kani::any();
    let f1: bool = kani::any();
    let f2: bool = kani::any();
    let flags = [
        Arc::new(AtomicBool::new(f0)),
        Arc::new(AtomicBool::new(f1)),
        Arc::new(AtomicBool::new(f2)),
    ];
    let n: usize = kani::any();
    kani::assume(n <= 3);
    let pin0: usize = kani::any();
    let pin1: usize = kani::any();
    let pinned_len: usize = kani::any();
    kani::assume(pinned_len <= 2);
    let pinned_arr = [pin0, pin1];
    let pinned = &pinned_arr[..pinned_len];
    let cursor: usize = kani::any();

    let res = select_free_output_slot(&flags[..n], pinned, cursor);
    let any_free = (0..n).any(|i| {
        let busy = [f0, f1, f2][i];
        !busy && !pinned.contains(&i)
    });
    match res {
        Some(idx) => {
            assert!(any_free);
            assert!(idx < n);
            assert!(![f0, f1, f2][idx]);
            assert!(!pinned.contains(&idx));
        },
        None => {
            assert!(!any_free);
        },
    }
    std::mem::forget(flags);
}

#[kani::proof]
fn verify_checked_round_up_u64_align_and_isize_max() {
    // `checked_round_up_u64` over full `u64` `val` and representative
    // alignments (zero, 1, odd, powers of two, `isize::MAX`, `u64::MAX`)
    // against `isize::MAX`.
    let val: u64 = kani::any();
    let align: u64 = match kani::any::<u8>() % 9 {
        0 => 0,
        1 => 1,
        2 => 3,
        3 => 16,
        4 => 256,
        5 => 4096,
        6 => 65536,
        7 => isize::MAX as u64,
        _ => u64::MAX,
    };
    let eff_align = align.max(1);
    match checked_round_up_u64(val, align) {
        Some(rounded) => {
            assert!(rounded >= val);
            assert_eq!(rounded % eff_align, 0);
            assert!(rounded - val < eff_align);
            assert!(rounded <= isize::MAX as u64);
        },
        None => {
            let max_ok = isize::MAX as u64;
            let rem = val % eff_align;
            let delta = if rem == 0 { 0 } else { eff_align - rem };
            assert!(val > max_ok || delta > max_ok - val);
        },
    }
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
fn verify_align_decode_coded_extent_bounds_and_even_nv12() {
    let encoded_w: u32 = kani::any();
    let encoded_h: u32 = kani::any();
    let gran_w: u32 = match kani::any::<u8>() % 5 {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 16,
        _ => 64,
    };
    let gran_h: u32 = match kani::any::<u8>() % 5 {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 16,
        _ => 64,
    };
    let min_w: u32 = if kani::any() { 0 } else { 64 };
    let min_h: u32 = if kani::any() { 0 } else { 64 };
    let max_w: u32 = if kani::any() { 4096 } else { 8192 };
    let max_h: u32 = if kani::any() { 2160 } else { 4320 };

    let caps = VideoDecodeCodecCaps {
        codec: VideoCodec::H264,
        h264_profile_idc: native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH,
        min_coded_extent: vk::Extent2D {
            width: min_w,
            height: min_h,
        },
        max_coded_extent: vk::Extent2D {
            width: max_w,
            height: max_h,
        },
        picture_access_granularity: vk::Extent2D {
            width: gran_w,
            height: gran_h,
        },
        min_bitstream_buffer_offset_alignment: 256,
        min_bitstream_buffer_size_alignment: 256,
        max_dpb_slots: 4,
        max_active_reference_pictures: 3,
        coincide_only: false,
        std_header_version: vk::ExtensionProperties::default(),
        nv12_modifiers: Vec::new(),
    };

    match align_decode_coded_extent(encoded_w, encoded_h, &caps) {
        Ok((cw, ch)) => {
            assert!(encoded_w > 0 && encoded_h > 0);
            assert!(cw >= encoded_w && cw >= min_w);
            assert!(ch >= encoded_h && ch >= min_h);
            assert_eq!(cw & 1, 0);
            assert_eq!(ch & 1, 0);
            assert!(cw <= max_w && ch <= max_h);
            assert!(cw <= MAX_VIDEO_ENCODED_WIDTH && ch <= MAX_VIDEO_ENCODED_HEIGHT);
            assert!(u64::from(cw) * u64::from(ch) <= MAX_VIDEO_ENCODED_PIXELS);
            assert_eq!(cw % gran_w.max(2), 0);
            assert_eq!(ch % gran_h.max(2), 0);
        },
        Err(_) => {
            if encoded_w == 0 || encoded_h == 0 {
                return;
            }
            let aw = u64::from(gran_w.max(2));
            let ah = u64::from(gran_h.max(2));
            let rw = u64::from(encoded_w.max(min_w)).div_ceil(aw) * aw;
            let rh = u64::from(encoded_h.max(min_h)).div_ceil(ah) * ah;
            let rw = rw + (rw & 1);
            let rh = rh + (rh & 1);
            assert!(
                rw > u64::from(max_w)
                    || rh > u64::from(max_h)
                    || rw > u64::from(MAX_VIDEO_ENCODED_WIDTH)
                    || rh > u64::from(MAX_VIDEO_ENCODED_HEIGHT)
                    || rw.saturating_mul(rh) > MAX_VIDEO_ENCODED_PIXELS
            );
        },
    }
}
