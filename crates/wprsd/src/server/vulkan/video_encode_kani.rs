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

//! Kani bounded model-checking proofs for server-side Vulkan Video encode
//! (`DpbRingState`, `RateControlPlan`, `align_coded_extent`,
//! `round_up_u64_checked`) and GPU dirty-quad patch validation
//! (`plan_dirty_quad_patches`, `validate_dirty_quad_meta`).

use ash::vk;
use ash::vk::native;
use wprs_protocol::args::MAX_VIDEO_BITRATE_KBPS;
use wprs_protocol::args::MIN_VIDEO_BITRATE_KBPS;
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_HEIGHT;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_PIXELS;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_WIDTH;

use super::DpbRingState;
use super::H264_MAX_FRAME_NUM;
use super::INTRA_REFRESH_PERIOD_FRAMES;
use super::MAX_MONOTONIC_POC;
use super::RATE_CONTROL_CBR_VBV_MS;
use super::RATE_CONTROL_MAX_VBV_MS;
use super::RATE_CONTROL_MIN_VBV_MS;
use super::RateControlPlan;
use super::align_coded_extent;
use super::build_av1_ref_arrays;
use super::build_h265_short_term_ref_pic_set;
use super::round_up_u64_checked;
use crate::server::vulkan::abi::DirtyQuadMeta;
use crate::server::vulkan::abi::META_FLAG_CACHE_HIT;
use crate::server::vulkan::abi::META_FLAG_HASH_VALID;
use crate::server::vulkan::abi::META_FLAG_IS_SOLID;
use crate::server::vulkan::abi::QUAD_H;
use crate::server::vulkan::abi::QUAD_W;
use crate::server::vulkan::abi::plan_dirty_quad_patches;
use crate::server::vulkan::abi::validate_dirty_quad_meta;
use crate::server::vulkan::context::VideoEncodeCodecCaps;
use crate::server::vulkan::gpu_hash::GPU_HASH_DOMAIN_BIT;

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

#[kani::proof]
#[kani::unwind(8)]
fn verify_dpb_ring_state_slots_wraparound_and_rollover() {
    // 1. Fresh state starts with IDR at slot 0, then alternates 2-slot ping-pong
    //    across symbolic forced keyframes and P-frames without ever aliasing
    //    `setup_slot` with `ref_slot`.
    let ir_cycle: Option<u32> = if kani::any() { Some(2) } else { None };
    let mut ring = DpbRingState::new(ir_cycle);
    let p0 = ring.plan_frame(false);
    assert!(p0.is_idr);
    assert_eq!(p0.setup_slot, 0);
    assert_eq!(p0.ref_slot, None);
    assert_eq!(p0.frame_num, 0);
    assert_eq!(p0.poc, 0);
    assert!(p0.needs_session_reset);
    ring.commit_frame(p0);

    let mut last_poc = p0.poc;
    for _ in 0..3 {
        let force_kf: bool = kani::any();
        let plan = ring.plan_frame(force_kf);
        assert!(plan.setup_slot <= 1);
        assert!(plan.frame_num < H264_MAX_FRAME_NUM);
        assert!(plan.idr_pic_id <= 0x7FFF);
        if plan.is_idr {
            assert_eq!(plan.setup_slot, 0);
            assert_eq!(plan.ref_slot, None);
            assert_eq!(plan.frame_num, 0);
            assert_eq!(plan.poc, 0);
        } else {
            assert!(!force_kf);
            let ref_slot = plan.ref_slot.unwrap();
            assert!(ref_slot <= 1);
            assert_ne!(plan.setup_slot, ref_slot);
            assert_eq!(plan.poc, last_poc + 2);
            let (_, ref_frame_idx) = build_av1_ref_arrays(plan);
            for &idx in &ref_frame_idx {
                assert_eq!(idx, ref_slot as i8);
            }
            let rps = build_h265_short_term_ref_pic_set(plan);
            assert_eq!(rps.num_negative_pics, 1);
            assert_eq!(rps.delta_poc_s0_minus1[0], 1);
        }
        ring.commit_frame(plan);
        last_poc = plan.poc;
    }

    // 2. Explicit `frame_num` wraparound (`255 -> 0`), `order_hint` wraparound
    //    (`255 -> 0`), `idr_pic_id` 15-bit wrap (`0x7FFF -> 0`), POC rollover
    //    IDR guard at `MAX_MONOTONIC_POC`, and intra-refresh cycle bounds.
    let mut boundary_ring = DpbRingState::new(Some(2));
    boundary_ring.needs_reset = false;
    boundary_ring.needs_idr = false;
    boundary_ring.active_slot = 1;
    boundary_ring.ref_slot = Some(0);
    boundary_ring.frame_num = H264_MAX_FRAME_NUM - 1;
    boundary_ring.order_hint = u8::MAX;
    boundary_ring.poc = MAX_MONOTONIC_POC - 2;
    boundary_ring.prev_poc = MAX_MONOTONIC_POC - 4;
    boundary_ring.next_idr_pic_id = 0x7FFF;
    boundary_ring.frames_since_refresh = INTRA_REFRESH_PERIOD_FRAMES;

    let wrap_p = boundary_ring.plan_frame(false);
    assert!(!wrap_p.is_idr);
    assert_eq!(wrap_p.frame_num, H264_MAX_FRAME_NUM - 1);
    assert_eq!(wrap_p.order_hint, u8::MAX);
    assert_eq!(wrap_p.setup_slot, 1);
    assert_eq!(wrap_p.ref_slot, Some(0));
    let ir = wrap_p.intra_refresh.unwrap();
    assert_eq!(ir.cycle_duration, 2);
    assert_eq!(ir.index, 0);
    assert_eq!(ir.dirty_reference_regions, 2);
    boundary_ring.commit_frame(wrap_p);

    // After committing `frame_num == 255` and `poc == MAX_MONOTONIC_POC - 2`,
    // `frame_num` wrapped to `0`, `order_hint` wrapped to `0`, and `poc` hit
    // `MAX_MONOTONIC_POC`, forcing an automatic rollover IDR cleanly without
    // signed `i32` overflow.
    assert_eq!(boundary_ring.frame_num, 0);
    assert_eq!(boundary_ring.order_hint, 0);
    let rollover = boundary_ring.plan_frame(false);
    assert!(rollover.is_idr);
    assert_eq!(rollover.poc, 0);
    assert_eq!(rollover.idr_pic_id, 0x7FFF);
    boundary_ring.commit_frame(rollover);
    assert_eq!(boundary_ring.next_idr_pic_id, 0);
}

#[kani::proof]
fn verify_rate_control_plan_bounds_and_reconfigure() {
    let has_vbr: bool = kani::any();
    let has_cbr: bool = kani::any();
    let mut supported = vk::VideoEncodeRateControlModeFlagsKHR::empty();
    if has_vbr {
        supported |= vk::VideoEncodeRateControlModeFlagsKHR::VBR;
    }
    if has_cbr {
        supported |= vk::VideoEncodeRateControlModeFlagsKHR::CBR;
    }

    let target_kbps: u32 = kani::any();
    let fps: u32 = kani::any();
    let plan = RateControlPlan::compute(supported, target_kbps, fps);

    assert!(plan.average_bitrate_bps >= u64::from(MIN_VIDEO_BITRATE_KBPS) * 1_000);
    assert!(plan.average_bitrate_bps <= u64::from(MAX_VIDEO_BITRATE_KBPS) * 1_000);
    assert!(plan.frame_rate_numerator >= 1 && plan.frame_rate_numerator <= 240);
    assert_eq!(plan.frame_rate_denominator, 1);

    if has_vbr {
        assert_eq!(plan.mode, vk::VideoEncodeRateControlModeFlagsKHR::VBR);
        assert!(plan.max_bitrate_bps >= plan.average_bitrate_bps);
        assert!(plan.max_bitrate_bps <= u64::from(MAX_VIDEO_BITRATE_KBPS) * 1_000);
        assert!(plan.virtual_buffer_size_ms >= RATE_CONTROL_MIN_VBV_MS);
        assert!(plan.virtual_buffer_size_ms <= RATE_CONTROL_MAX_VBV_MS);
        assert!(plan.initial_virtual_buffer_size_ms >= 16);
        assert!(plan.initial_virtual_buffer_size_ms <= plan.virtual_buffer_size_ms);
    } else if has_cbr {
        assert_eq!(plan.mode, vk::VideoEncodeRateControlModeFlagsKHR::CBR);
        assert_eq!(plan.max_bitrate_bps, plan.average_bitrate_bps);
        assert_eq!(plan.virtual_buffer_size_ms, RATE_CONTROL_CBR_VBV_MS);
        assert_eq!(
            plan.initial_virtual_buffer_size_ms,
            RATE_CONTROL_CBR_VBV_MS / 2
        );
    } else {
        assert_eq!(plan.mode, vk::VideoEncodeRateControlModeFlagsKHR::DISABLED);
        assert_eq!(plan.max_bitrate_bps, 0);
        assert_eq!(plan.virtual_buffer_size_ms, 0);
        assert_eq!(plan.initial_virtual_buffer_size_ms, 0);
    }

    // Reconfigure decision: `None` always reconfigures; identical plan never
    // reconfigures.
    assert!(plan.should_reconfigure(None));
    assert!(!plan.should_reconfigure(Some(&plan)));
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
fn verify_round_up_u64_checked_and_align_coded_extent() {
    // 1. `round_up_u64_checked` over full `u64` `val` and representative
    //    alignments (zero, 1, odd, powers of two, `isize::MAX`, `u64::MAX`)
    //    plus host `isize::MAX` filter used at bitstream allocation.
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
    match round_up_u64_checked(val, align) {
        Some(rounded) => {
            assert!(rounded >= val);
            assert_eq!(rounded % eff_align, 0);
            assert!(rounded - val < eff_align);
            let host_checked = usize::try_from(rounded)
                .ok()
                .filter(|&sz| sz <= isize::MAX as usize);
            assert_eq!(host_checked.is_some(), rounded <= isize::MAX as u64);
        },
        None => {
            let rem = val % eff_align;
            assert!(rem != 0 && eff_align - rem > u64::MAX - val);
        },
    }

    // 2. `align_coded_extent` bounds & even NV12 dimensions across full `u32`.
    let w: u32 = kani::any();
    let h: u32 = kani::any();
    let gran_w: u32 = if kani::any() { 1 } else { 16 };
    let gran_h: u32 = if kani::any() { 1 } else { 16 };
    let caps = VideoEncodeCodecCaps {
        codec: VideoCodec::H264,
        tuning_mode: vk::VideoEncodeTuningModeKHR::LOW_LATENCY,
        min_coded_extent: vk::Extent2D {
            width: 64,
            height: 64,
        },
        max_coded_extent: vk::Extent2D {
            width: 4096,
            height: 2160,
        },
        picture_access_granularity: vk::Extent2D {
            width: gran_w,
            height: gran_h,
        },
        min_bitstream_buffer_offset_alignment: 256,
        min_bitstream_buffer_size_alignment: 256,
        max_dpb_slots: 2,
        max_active_reference_pictures: 1,
        rate_control_modes: vk::VideoEncodeRateControlModeFlagsKHR::VBR,
        max_quality_levels: 1,
        selected_quality_level: 0,
        preferred_constant_qp: None,
        preferred_constant_qindex: None,
        nv12_supports_storage: true,
        std_header_version: vk::ExtensionProperties::default(),
        av1_max_level: native::StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_1,
        av1_max_tiles: vk::Extent2D {
            width: 4,
            height: 1,
        },
        av1_min_tile_size: vk::Extent2D {
            width: 256,
            height: 256,
        },
        av1_max_tile_size: vk::Extent2D {
            width: 4096,
            height: 4096,
        },
        av1_min_qindex: 1,
        av1_max_qindex: 255,
        av1_requires_gop_remaining_frames: false,
        h264_profile_idc: native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH,
        h264_max_level: native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_1,
        h264_min_qp: 0,
        h264_max_qp: 51,
        h264_requires_gop_remaining_frames: false,
        h264_std_syntax_flags: vk::VideoEncodeH264StdFlagsKHR::empty(),
        h265_max_level: native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1,
        h265_min_qp: 0,
        h265_max_qp: 51,
        h265_max_tiles: vk::Extent2D {
            width: 4,
            height: 1,
        },
        h265_requires_gop_remaining_frames: false,
        h265_std_syntax_flags: vk::VideoEncodeH265StdFlagsKHR::empty(),
        intra_refresh: None,
        quantization_delta_map: None,
    };

    if let Ok((cw, ch)) = align_coded_extent(w, h, &caps) {
        assert!(w > 0 && h > 0);
        assert!(cw >= w && cw >= 64);
        assert!(ch >= h && ch >= 64);
        assert_eq!(cw & 1, 0);
        assert_eq!(ch & 1, 0);
        assert!(cw <= 4096 && ch <= 2160);
        assert!(cw <= MAX_VIDEO_ENCODED_WIDTH && ch <= MAX_VIDEO_ENCODED_HEIGHT);
        assert!(u64::from(cw) * u64::from(ch) <= MAX_VIDEO_ENCODED_PIXELS);
    }
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_plan_dirty_quad_patches_rejects_inverted_bbox_and_overflow() {
    // Symbolic `DirtyQuadMeta` against a representative non-multiple frame
    // (`200 x 150` -> 2x2 quad grid with edge quadrants `72` and `22` px).
    let width: u32 = 200;
    let height: u32 = 150;
    let staging_len: usize = kani::any();
    let meta = DirtyQuadMeta {
        quad_x: kani::any(),
        quad_y: kani::any(),
        min_x: kani::any(),
        min_y: kani::any(),
        max_x: kani::any(),
        max_y: kani::any(),
        staging_byte_offset: kani::any(),
        staging_byte_len: kani::any(),
        solid_px: kani::any(),
        flags: kani::any(),
        quad_w: kani::any(),
        quad_h: kani::any(),
        hash0: kani::any(),
        hash1: kani::any(),
        hash2: kani::any(),
        hash3: kani::any(),
    };

    let res = validate_dirty_quad_meta(&meta, width, height, staging_len);
    // Inverted bounding boxes (`min_x > max_x` or `min_y > max_y`) MUST ALWAYS
    // be rejected.
    if meta.min_x > meta.max_x || meta.min_y > meta.max_y {
        assert!(res.is_err());
    }

    if let Ok(patch) = res {
        assert!(meta.min_x <= meta.max_x && meta.min_y <= meta.max_y);
        assert!(meta.max_x < meta.quad_w && meta.max_y < meta.quad_h);
        assert!(meta.quad_w <= QUAD_W && meta.quad_h <= QUAD_H);
        assert!(patch.rect.x >= 0 && patch.rect.y >= 0);
        assert!(patch.rect.w > 0 && patch.rect.h > 0);
        assert!(u32::try_from(patch.rect.x + patch.rect.w).unwrap() <= width);
        assert!(u32::try_from(patch.rect.y + patch.rect.h).unwrap() <= height);
        assert_eq!(patch.staging_offset % 4, 0);
        assert!(patch.staging_offset.checked_add(patch.staging_len).unwrap() <= staging_len);
        // Solid and cache-hit flags are mutually exclusive.
        assert!(!(patch.solid_px.is_some() && patch.cache_hit));
        if (meta.flags & META_FLAG_CACHE_HIT) != 0 {
            assert!((meta.flags & META_FLAG_IS_SOLID) == 0);
            assert!((meta.flags & META_FLAG_HASH_VALID) != 0);
            assert!((meta.hash3 & GPU_HASH_DOMAIN_BIT) != 0);
            assert_eq!(patch.staging_len, 0);
            assert_eq!(patch.staging_offset, 0);
        }
    }

    // `plan_dirty_quad_patches` rejects any slice containing an inverted bbox.
    let bad_meta = DirtyQuadMeta {
        quad_x: 0,
        quad_y: 0,
        min_x: 10,
        min_y: 0,
        max_x: 5,
        max_y: 10,
        staging_byte_offset: 0,
        staging_byte_len: 0,
        solid_px: 0,
        flags: META_FLAG_IS_SOLID,
        quad_w: QUAD_W,
        quad_h: QUAD_H,
        hash0: 0,
        hash1: 0,
        hash2: 0,
        hash3: 0,
    };
    assert!(plan_dirty_quad_patches(&[bad_meta], width, height, 65_536).is_err());
}
