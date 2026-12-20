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

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use ash::vk::Handle;
#[cfg(not(miri))]
use wprs_protocol::serialization::wayland::LocalDmabufFormat;
#[cfg(not(miri))]
use wprs_protocol::serialization::wayland::LocalDmabufHostCaps;

use super::*;

fn sample_codec_caps(codec: VideoCodec) -> VideoDecodeCodecCaps {
    VideoDecodeCodecCaps {
        codec,
        h264_profile_idc: native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH,
        min_coded_extent: vk::Extent2D {
            width: 64,
            height: 64,
        },
        max_coded_extent: vk::Extent2D {
            width: 4096,
            height: 2160,
        },
        picture_access_granularity: vk::Extent2D {
            width: 16,
            height: 16,
        },
        min_bitstream_buffer_offset_alignment: 256,
        min_bitstream_buffer_size_alignment: 256,
        max_dpb_slots: 9,
        max_active_reference_pictures: 8,
        coincide_only: false,
        std_header_version: vk_extension_properties(c"test", 1),
        nv12_modifiers: vec![ExportableNv12Modifier {
            modifier: 0,
            plane_count: 2,
            max_width: 4096,
            max_height: 4096,
        }],
    }
}

#[test]
fn test_decode_linux_dev_t_and_matches_drm_device() {
    // Standard DRM render node 226:128 (`makedev(226, 128)`).
    let dev = ((226u64 & 0x0FFF) << 8) | (128u64 & 0x00FF);
    assert_eq!(decode_linux_dev_t(dev), (226, 128));
    assert!(matches_drm_device(226, 128, true, 226, 0, true, 226, 128));
    assert!(matches_drm_device(226, 0, true, 226, 0, true, 226, 128));
    assert!(!matches_drm_device(226, 129, true, 226, 0, true, 226, 128));
    assert!(!matches_drm_device(
        226, 128, false, 226, 0, false, 226, 128
    ));

    // Extended minor >= 256 (`makedev(226, 300)`).
    let ext = ((226u64 & 0x0FFF) << 8) | (300u64 & 0xFF) | ((300u64 & !0xFF) << 12);
    assert_eq!(decode_linux_dev_t(ext), (226, 300));
}

#[test]
fn test_checked_round_up_u64_and_supports_high_global_priority() {
    assert_eq!(checked_round_up_u64(0, 256), Some(0));
    assert_eq!(checked_round_up_u64(1, 256), Some(256));
    assert_eq!(checked_round_up_u64(256, 256), Some(256));
    assert_eq!(checked_round_up_u64(257, 256), Some(512));
    assert_eq!(checked_round_up_u64(u64::MAX, 256), None);
    assert_eq!(checked_round_up_u64((isize::MAX as u64) + 1, 1), None);

    let mut without_high = vk::QueueFamilyGlobalPriorityPropertiesKHR {
        priority_count: 2,
        ..Default::default()
    };
    without_high.priorities[0] = vk::QueueGlobalPriorityKHR::LOW;
    without_high.priorities[1] = vk::QueueGlobalPriorityKHR::MEDIUM;
    assert!(!supports_high_global_priority(&without_high));

    let mut with_high = vk::QueueFamilyGlobalPriorityPropertiesKHR {
        priority_count: 3,
        ..Default::default()
    };
    with_high.priorities[0] = vk::QueueGlobalPriorityKHR::LOW;
    with_high.priorities[1] = vk::QueueGlobalPriorityKHR::MEDIUM;
    with_high.priorities[2] = vk::QueueGlobalPriorityKHR::HIGH;
    assert!(supports_high_global_priority(&with_high));

    // Clamps out-of-range `priority_count` cleanly without panicking.
    let mut huge_count = with_high;
    huge_count.priority_count = u32::MAX;
    assert!(supports_high_global_priority(&huge_count));
}

#[test]
fn test_align_decode_coded_extent_granularity_even_and_bounds() {
    let caps = sample_codec_caps(VideoCodec::H264);
    assert_eq!(
        align_decode_coded_extent(1920, 1080, &caps).unwrap(),
        (1920, 1088)
    );
    // Smaller than min_coded_extent clamps up to min_coded_extent.
    assert_eq!(align_decode_coded_extent(32, 32, &caps).unwrap(), (64, 64));
    // Odd granularity still enforces even NV12 dimensions.
    let mut odd_caps = sample_codec_caps(VideoCodec::Av1);
    odd_caps.picture_access_granularity = vk::Extent2D {
        width: 1,
        height: 1,
    };
    odd_caps.min_coded_extent = vk::Extent2D {
        width: 16,
        height: 16,
    };
    assert_eq!(
        align_decode_coded_extent(65, 67, &odd_caps).unwrap(),
        (66, 68)
    );
    // Zero and out-of-bounds reject cleanly.
    assert!(align_decode_coded_extent(0, 64, &caps).is_err());
    assert!(align_decode_coded_extent(64, 0, &caps).is_err());
    assert!(align_decode_coded_extent(8192, 1080, &caps).is_err());
}

#[test]
fn test_select_free_output_slot_and_slot_lease_drop_semantics() {
    let flags = [
        Arc::new(AtomicBool::new(true)),
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    ];
    // Skips busy slot 0 and pinned DPB slot 1, selects slot 2.
    assert_eq!(select_free_output_slot(&flags, &[1], 0), Some(2));
    // Wraps cleanly around `usize::MAX` cursor without overflow.
    assert_eq!(select_free_output_slot(&flags, &[1], usize::MAX), Some(2));
    // All busy or pinned -> None.
    assert_eq!(select_free_output_slot(&flags, &[1, 2], 0), None);
    assert_eq!(select_free_output_slot(&[], &[], 0), None);

    // Dropping an armed HwVideoSlotLease clears `in_use`; disarming leaves it true.
    let flag_a = Arc::new(AtomicBool::new(true));
    let lease_a = HwVideoSlotLease::new(Arc::clone(&flag_a));
    drop(lease_a);
    assert!(!flag_a.load(Ordering::Acquire));

    let flag_b = Arc::new(AtomicBool::new(true));
    let mut lease_b = HwVideoSlotLease::new(Arc::clone(&flag_b));
    lease_b.disarm();
    drop(lease_b);
    assert!(flag_b.load(Ordering::Acquire));
}

#[test]
fn test_av1_dpb_slot_tracker_protects_used_refs_and_returns_none_when_full() {
    let mut av1 = Av1DpbSlotTracker::new(4);
    assert!(av1.needs_session_reset());
    let kf_slot = av1.pick_setup_slot(0xFF, true, &[]).unwrap();
    assert_eq!(kf_slot, 0);
    av1.commit(
        kf_slot,
        0xFF,
        Av1PhysicalSlotInfo {
            frame_type: 0,
            ref_frame_sign_bias: 0,
            order_hint: 0,
            saved_order_hints: [0; 8],
            disable_frame_end_update_cdf: false,
            segmentation_enabled: false,
        },
    );
    assert!(!av1.needs_session_reset());
    assert_eq!(
        av1.reference_name_slot_indices(false, &[0, 1, 2, 3, 4, 5, 6]),
        [0; 7]
    );

    // Even when `refresh_frame_flags == 0xFF`, a physical slot in `used_ref_slots`
    // MUST NOT be picked for `setup_slot` (`VK3`).
    let p_slot = av1.pick_setup_slot(0xFF, false, &[0]).unwrap();
    assert_ne!(p_slot, 0);
    av1.commit(
        p_slot,
        0b0000_0001,
        Av1PhysicalSlotInfo {
            frame_type: 1,
            ref_frame_sign_bias: 0b0000_0010,
            order_hint: 1,
            saved_order_hints: [0; 8],
            disable_frame_end_update_cdf: false,
            segmentation_enabled: false,
        },
    );
    assert_eq!(
        av1.physical_meta(p_slot).unwrap().ref_frame_sign_bias,
        0b0000_0010
    );

    // When all 4 physical slots are pinned by `used_ref_slots`, return `None`
    // rather than clobbering an active reference.
    assert_eq!(av1.pick_setup_slot(0xFF, false, &[0, 1, 2, 3]), None);
}

#[test]
fn test_h26x_dpb_eviction_explicit_rps_and_long_stream_cycling() {
    // H.264 sliding-window eviction over 100 P-frames with `max_refs = 2` (`V3`).
    let mut h264 = H26xDpbSlotTracker::new(4);
    let s0 = h264.pick_setup_slot(true, &[]);
    assert_eq!(s0, 0);
    h264.commit(
        s0,
        true,
        true,
        H26xPhysicalSlotInfo {
            frame_num: 0,
            poc: 0,
        },
    );
    for frame in 1u32..=100 {
        let active: Vec<usize> = h264.active_slots().iter().map(|&(i, _)| i).collect();
        let setup = h264.pick_setup_slot(false, &active);
        assert!(!active.contains(&setup));
        h264.commit(
            setup,
            false,
            true,
            H26xPhysicalSlotInfo {
                frame_num: (frame % 16) as u16,
                poc: (frame * 2) as i32,
            },
        );
        h264.evict_to_max_refs(2, setup);
        assert!(h264.active_slots().len() <= 2);
    }

    // Non-reference frame clears its overwritten physical DPB slot (`VK3`).
    let non_ref_slot = h264.pick_setup_slot(false, &[]);
    h264.commit(
        non_ref_slot,
        false,
        false,
        H26xPhysicalSlotInfo {
            frame_num: 5,
            poc: 202,
        },
    );
    assert!(
        h264.active_slots()
            .iter()
            .all(|&(idx, _)| idx != non_ref_slot)
    );

    // H.265 active-RPS eviction & explicit `RefPicSetStCurrBefore`/`After` (`V3`).
    let mut h265 = H26xDpbSlotTracker::new(5);
    for (slot, poc) in [(0, 2), (1, 4), (2, 7), (3, 6)] {
        h265.commit(
            slot,
            slot == 0,
            true,
            H26xPhysicalSlotInfo { frame_num: 0, poc },
        );
    }
    let active_refs = h265.active_slots();

    // Explicit slice RPS selects `[4]` before and `[6]` after (omitting POC 2 and 7).
    let mut explicit_pic = native::StdVideoDecodeH265PictureInfo {
        flags: native::StdVideoDecodeH265PictureInfoFlags::zero(),
        sps_video_parameter_set_id: 0,
        pps_seq_parameter_set_id: 0,
        pps_pic_parameter_set_id: 0,
        NumDeltaPocsOfRefRpsIdx: 0,
        PicOrderCntVal: 5,
        NumBitsForSTRefPicSetInSlice: 0,
        reserved: 0,
        RefPicSetStCurrBefore: [0xFF; 8],
        RefPicSetStCurrAfter: [0xFF; 8],
        RefPicSetLtCurr: [0xFF; 8],
    };
    populate_h265_ref_pic_sets(5, &active_refs, Some(&[4]), Some(&[6]), &mut explicit_pic);
    assert_eq!(&explicit_pic.RefPicSetStCurrBefore[..2], &[1, 0xFF]);
    assert_eq!(&explicit_pic.RefPicSetStCurrAfter[..2], &[3, 0xFF]);

    // Duplicate and cross-set overlapping explicit POCs are deduplicated cleanly.
    populate_h265_ref_pic_sets(
        5,
        &active_refs,
        Some(&[4, 4]),
        Some(&[4, 6, 6]),
        &mut explicit_pic,
    );
    assert_eq!(&explicit_pic.RefPicSetStCurrBefore[..2], &[1, 0xFF]);
    assert_eq!(&explicit_pic.RefPicSetStCurrAfter[..2], &[3, 0xFF]);

    // Fallback sorting when explicit RPS is absent.
    let mut fallback_pic = explicit_pic;
    fallback_pic.RefPicSetStCurrBefore = [0xFF; 8];
    fallback_pic.RefPicSetStCurrAfter = [0xFF; 8];
    populate_h265_ref_pic_sets(5, &active_refs, None, None, &mut fallback_pic);
    assert_eq!(&fallback_pic.RefPicSetStCurrBefore[..3], &[1, 0, 0xFF]);
    assert_eq!(&fallback_pic.RefPicSetStCurrAfter[..3], &[3, 2, 0xFF]);

    // `retain_only_pocs` evicts POCs outside the slice's RPS.
    h265.retain_only_pocs(&[4, 6]);
    let remaining_pocs: Vec<i32> = h265.active_slots().iter().map(|&(_, i)| i.poc).collect();
    assert_eq!(remaining_pocs.len(), 2);
    assert!(remaining_pocs.contains(&4));
    assert!(remaining_pocs.contains(&6));
}

// ===========================================================================
// Pure-Rust Miri-Runnable Stub-`fp` Tests (`19.3`, `SB4`, `W3`)
// ===========================================================================

#[derive(Default)]
struct StubSessionParamsState {
    next_handle: u64,
    fail_next_create: bool,
    created_events: Vec<&'static str>,
    destroyed_handles: Vec<u64>,
}

thread_local! {
    static STUB_PARAMS_STATE: RefCell<StubSessionParamsState> =
        RefCell::new(StubSessionParamsState::default());
}

/// # Safety
/// Caller must pass a valid, non-null `p_create_info` whose `p_next` chains a
/// matching AV1/H.264/H.265 `VideoDecode*SessionParametersCreateInfoKHR` with
/// valid nested `StdVideo*` pointers, and a writable `p_video_session_parameters`
/// out-pointer.
unsafe extern "system" fn stub_create_video_session_parameters_khr(
    _device: vk::Device,
    p_create_info: *const vk::VideoSessionParametersCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_video_session_parameters: *mut vk::VideoSessionParametersKHR,
) -> vk::Result {
    // SAFETY: `p_create_info` and its `pNext` chain are live stack structs
    // constructed by `rebuild_*_session_parameters_with_fns`. Reading every
    // chained `StdVideo*` pointer verifies `SB4` under Miri Stacked & Tree Borrows.
    unsafe {
        let ci = &*p_create_info;
        assert!(!ci.p_next.is_null());
        let header = &*ci.p_next.cast::<vk::BaseInStructure<'_>>();
        let tag = match header.s_type {
            vk::StructureType::VIDEO_DECODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR => {
                let av1 = &*ci
                    .p_next
                    .cast::<vk::VideoDecodeAV1SessionParametersCreateInfoKHR<'_>>();
                let seq = &*av1.p_std_sequence_header;
                assert_eq!(seq.max_frame_width_minus_1, 127);
                assert_eq!(seq.max_frame_height_minus_1, 127);
                assert!(!seq.pColorConfig.is_null());
                let cc = &*seq.pColorConfig;
                assert_eq!(cc.BitDepth, 8);
                "av1"
            },
            vk::StructureType::VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR => {
                let h264 = &*ci
                    .p_next
                    .cast::<vk::VideoDecodeH264SessionParametersCreateInfoKHR<'_>>();
                let add = &*h264.p_parameters_add_info;
                assert_eq!(add.std_sps_count, 1);
                assert_eq!(add.std_pps_count, 1);
                let sps = &*add.p_std_sp_ss;
                let pps = &*add.p_std_pp_ss;
                assert_eq!((sps.pic_width_in_mbs_minus1 + 1) * 16, 128);
                assert_eq!(pps.seq_parameter_set_id, sps.seq_parameter_set_id);
                "h264"
            },
            vk::StructureType::VIDEO_DECODE_H265_SESSION_PARAMETERS_CREATE_INFO_KHR => {
                let h265 = &*ci
                    .p_next
                    .cast::<vk::VideoDecodeH265SessionParametersCreateInfoKHR<'_>>();
                let add = &*h265.p_parameters_add_info;
                assert_eq!(add.std_vps_count, 1);
                assert_eq!(add.std_sps_count, 1);
                assert_eq!(add.std_pps_count, 1);
                let vps = &*add.p_std_vp_ss;
                assert!(!vps.pProfileTierLevel.is_null());
                let _ = (*vps.pProfileTierLevel).general_level_idc;
                assert!(!vps.pDecPicBufMgr.is_null());
                let _ = (*vps.pDecPicBufMgr).max_dec_pic_buffering_minus1[0];
                let sps = &*add.p_std_sp_ss;
                assert_eq!(sps.pic_width_in_luma_samples, 128);
                assert!(!sps.pProfileTierLevel.is_null());
                let _ = (*sps.pProfileTierLevel).general_profile_idc;
                let _pps = &*add.p_std_pp_ss;
                "h265"
            },
            other => panic!("Unexpected session parameters sType: {}", other.as_raw()),
        };

        STUB_PARAMS_STATE.with(|cell| {
            let mut st = cell.borrow_mut();
            if st.fail_next_create {
                st.fail_next_create = false;
                return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
            }
            st.next_handle += 1;
            let raw = st.next_handle;
            st.created_events.push(tag);
            *p_video_session_parameters = vk::VideoSessionParametersKHR::from_raw(raw);
            vk::Result::SUCCESS
        })
    }
}

/// # Safety
/// No pointer preconditions; ignores `_p_allocator` and records the raw handle.
unsafe extern "system" fn stub_destroy_video_session_parameters_khr(
    _device: vk::Device,
    video_session_parameters: vk::VideoSessionParametersKHR,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    STUB_PARAMS_STATE.with(|cell| {
        cell.borrow_mut()
            .destroyed_handles
            .push(video_session_parameters.as_raw());
    });
}

#[test]
fn test_rebuild_session_parameters_stub_fp_pnext_chains_and_error_preserves_old_handle() {
    STUB_PARAMS_STATE.with(|cell| *cell.borrow_mut() = StubSessionParamsState::default());

    let dev = vk::Device::from_raw(1);
    let sess = vk::VideoSessionKHR::from_raw(10);

    // 1. AV1: first create, then failing rebuild (must keep old handle alive),
    // then succeeding rebuild (must destroy old handle strictly AFTER create).
    let mut av1_ctx = Av1ParseContext::default();
    let av1_f = parse_av1_access_unit(PROBE_IDR_128X128_AV1, &av1_ctx).unwrap();
    av1_ctx.seq_header = av1_f.new_seq_header;
    let mut av1_handle = vk::VideoSessionParametersKHR::null();
    // SAFETY: pure-Rust test stubs.
    unsafe {
        rebuild_av1_session_parameters_with_fns(
            dev,
            sess,
            &av1_ctx,
            &mut av1_handle,
            stub_create_video_session_parameters_khr,
            stub_destroy_video_session_parameters_khr,
        )
        .unwrap();
    }
    assert_eq!(av1_handle.as_raw(), 1);

    STUB_PARAMS_STATE.with(|cell| cell.borrow_mut().fail_next_create = true);
    // SAFETY: pure-Rust test stubs.
    let err = unsafe {
        rebuild_av1_session_parameters_with_fns(
            dev,
            sess,
            &av1_ctx,
            &mut av1_handle,
            stub_create_video_session_parameters_khr,
            stub_destroy_video_session_parameters_khr,
        )
    };
    assert!(err.is_err());
    assert_eq!(av1_handle.as_raw(), 1);
    STUB_PARAMS_STATE.with(|cell| assert!(cell.borrow().destroyed_handles.is_empty()));

    // SAFETY: pure-Rust test stubs.
    unsafe {
        rebuild_av1_session_parameters_with_fns(
            dev,
            sess,
            &av1_ctx,
            &mut av1_handle,
            stub_create_video_session_parameters_khr,
            stub_destroy_video_session_parameters_khr,
        )
        .unwrap();
    }
    assert_eq!(av1_handle.as_raw(), 2);
    STUB_PARAMS_STATE.with(|cell| assert_eq!(cell.borrow().destroyed_handles, vec![1]));

    // 2. H.264 rebuild exercises SPS/PPS `pNext` chain.
    let mut h264_ctx = H264ParseContext::default();
    let h264_f = parse_h264_access_unit(PROBE_IDR_128X128_H264, &h264_ctx).unwrap();
    h264_ctx.commit_frame(&h264_f);
    let mut h264_handle = vk::VideoSessionParametersKHR::null();
    // SAFETY: pure-Rust test stubs.
    unsafe {
        rebuild_h264_session_parameters_with_fns(
            dev,
            sess,
            &h264_ctx,
            &mut h264_handle,
            stub_create_video_session_parameters_khr,
            stub_destroy_video_session_parameters_khr,
        )
        .unwrap();
    }
    assert_eq!(h264_handle.as_raw(), 3);

    // 3. H.265 rebuild exercises VPS/SPS/PPS + nested PTL/DecPicBufMgr `pNext` chain (`SB4`).
    let mut h265_ctx = H265ParseContext::default();
    let h265_f = parse_h265_access_unit(PROBE_IDR_128X128_H265, &h265_ctx).unwrap();
    h265_ctx.commit_frame(&h265_f);
    let mut h265_handle = vk::VideoSessionParametersKHR::null();
    // SAFETY: pure-Rust test stubs.
    unsafe {
        rebuild_h265_session_parameters_with_fns(
            dev,
            sess,
            &h265_ctx,
            &mut h265_handle,
            stub_create_video_session_parameters_khr,
            stub_destroy_video_session_parameters_khr,
        )
        .unwrap();
    }
    assert_eq!(h265_handle.as_raw(), 4);
    STUB_PARAMS_STATE.with(|cell| {
        assert_eq!(
            cell.borrow().created_events,
            vec!["av1", "av1", "h264", "h265"]
        );
    });
}

thread_local! {
    static STUB_SAW_PROFILE_LIST: RefCell<usize> = const { RefCell::new(0) };
}

/// # Safety
/// Caller must pass a valid, writable `p_format_properties` whose `p_next`
/// points to a valid `DrmFormatModifierPropertiesListEXT`; if
/// `p_drm_format_modifier_properties` is non-null, it must be writable for
/// `drm_format_modifier_count` elements.
unsafe extern "system" fn stub_get_format_props2(
    _physical_device: vk::PhysicalDevice,
    format: vk::Format,
    p_format_properties: *mut vk::FormatProperties2<'_>,
) {
    assert_eq!(
        format.as_raw(),
        vk::Format::G8_B8R8_2PLANE_420_UNORM.as_raw()
    );
    // SAFETY: caller provides valid `FormatProperties2` chaining `DrmFormatModifierPropertiesListEXT`.
    unsafe {
        let p_next = (*p_format_properties).p_next;
        assert!(!p_next.is_null());
        let list = &mut *p_next.cast::<vk::DrmFormatModifierPropertiesListEXT<'_>>();
        let entries = [
            // Exportable modifier with 2 planes, 4096x2160 max extent.
            vk::DrmFormatModifierPropertiesEXT {
                drm_format_modifier: 0x0,
                drm_format_modifier_plane_count: 2,
                drm_format_modifier_tiling_features: vk::FormatFeatureFlags::empty(),
            },
            // Non-exportable modifier (must be filtered out).
            vk::DrmFormatModifierPropertiesEXT {
                drm_format_modifier: 0x1111,
                drm_format_modifier_plane_count: 2,
                drm_format_modifier_tiling_features: vk::FormatFeatureFlags::empty(),
            },
            // Exportable compressed modifier with 3 planes, 1920x1088 max extent.
            vk::DrmFormatModifierPropertiesEXT {
                drm_format_modifier: 0x2222,
                drm_format_modifier_plane_count: 3,
                drm_format_modifier_tiling_features: vk::FormatFeatureFlags::empty(),
            },
            // Invalid 0-plane entry (must be skipped).
            vk::DrmFormatModifierPropertiesEXT {
                drm_format_modifier: 0x3333,
                drm_format_modifier_plane_count: 0,
                drm_format_modifier_tiling_features: vk::FormatFeatureFlags::empty(),
            },
        ];
        if list.p_drm_format_modifier_properties.is_null() {
            list.drm_format_modifier_count = entries.len() as u32;
        } else {
            let n = (list.drm_format_modifier_count as usize).min(entries.len());
            ptr::copy_nonoverlapping(entries.as_ptr(), list.p_drm_format_modifier_properties, n);
            list.drm_format_modifier_count = n as u32;
        }
    }
}

/// # Safety
/// Caller must pass a valid `p_image_format_info` chaining
/// `PhysicalDeviceExternalImageFormatInfo`, `PhysicalDeviceImageDrmFormatModifierInfoEXT`,
/// and `VideoProfileListInfoKHR`, plus a writable `p_image_format_properties`
/// chaining `ExternalImageFormatProperties`.
unsafe extern "system" fn stub_get_image_format_props2(
    _physical_device: vk::PhysicalDevice,
    p_image_format_info: *const vk::PhysicalDeviceImageFormatInfo2<'_>,
    p_image_format_properties: *mut vk::ImageFormatProperties2<'_>,
) -> vk::Result {
    // SAFETY: caller chains `ExternalImageFormatInfo`, `ImageDrmFormatModifierInfoEXT`,
    // and `VideoProfileListInfoKHR` on `p_image_format_info`, and
    // `ExternalImageFormatProperties` on `p_image_format_properties`.
    unsafe {
        let info = &*p_image_format_info;
        assert_eq!(
            info.format.as_raw(),
            vk::Format::G8_B8R8_2PLANE_420_UNORM.as_raw()
        );
        assert_eq!(
            info.tiling.as_raw(),
            vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT.as_raw()
        );

        let mut saw_ext = false;
        let mut saw_mod = None;
        let mut saw_profile = false;
        let mut cur = info.p_next;
        while !cur.is_null() {
            let base = &*cur.cast::<vk::BaseInStructure<'_>>();
            match base.s_type {
                vk::StructureType::PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO => {
                    let ext = &*cur.cast::<vk::PhysicalDeviceExternalImageFormatInfo<'_>>();
                    assert_eq!(
                        ext.handle_type.as_raw(),
                        vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT.as_raw()
                    );
                    saw_ext = true;
                },
                vk::StructureType::PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT => {
                    let m = &*cur.cast::<vk::PhysicalDeviceImageDrmFormatModifierInfoEXT<'_>>();
                    saw_mod = Some(m.drm_format_modifier);
                },
                vk::StructureType::VIDEO_PROFILE_LIST_INFO_KHR => {
                    let pl = &*cur.cast::<vk::VideoProfileListInfoKHR<'_>>();
                    assert_eq!(pl.profile_count, 1);
                    let prof = &*pl.p_profiles;
                    assert_eq!(
                        prof.video_codec_operation.as_raw(),
                        vk::VideoCodecOperationFlagsKHR::DECODE_H264.as_raw()
                    );
                    saw_profile = true;
                },
                _ => {},
            }
            cur = base.p_next.cast::<c_void>();
        }
        assert!(saw_ext);
        assert!(saw_profile);
        STUB_SAW_PROFILE_LIST.with(|c| *c.borrow_mut() += 1);

        let props = &mut *p_image_format_properties;
        let ext_props = &mut *props.p_next.cast::<vk::ExternalImageFormatProperties<'_>>();
        match saw_mod.unwrap() {
            0x0 => {
                props.image_format_properties.max_extent = vk::Extent3D {
                    width: 4096,
                    height: 2160,
                    depth: 1,
                };
                ext_props
                    .external_memory_properties
                    .external_memory_features = vk::ExternalMemoryFeatureFlags::EXPORTABLE;
                vk::Result::SUCCESS
            },
            0x1111 => {
                ext_props
                    .external_memory_properties
                    .external_memory_features = vk::ExternalMemoryFeatureFlags::empty();
                vk::Result::SUCCESS
            },
            0x2222 => {
                props.image_format_properties.max_extent = vk::Extent3D {
                    width: 1920,
                    height: 1088,
                    depth: 1,
                };
                ext_props
                    .external_memory_properties
                    .external_memory_features = vk::ExternalMemoryFeatureFlags::EXPORTABLE;
                vk::Result::SUCCESS
            },
            _ => vk::Result::ERROR_FORMAT_NOT_SUPPORTED,
        }
    }
}

#[test]
fn test_query_exportable_nv12_modifiers_with_fp_chains_profile_list_and_captures_max_extent() {
    STUB_SAW_PROFILE_LIST.with(|c| *c.borrow_mut() = 0);
    let profile = vk::VideoProfileInfoKHR::default()
        .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_H264)
        .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
        .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
        .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8);

    // SAFETY: pure-Rust test stubs verifying `VUID-04815` `pNext` chaining and `max_extent`.
    let mods = unsafe {
        query_exportable_nv12_modifiers_with_fp(
            vk::PhysicalDevice::from_raw(1),
            vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR,
            Some(&profile),
            stub_get_format_props2,
            stub_get_image_format_props2,
        )
    };
    assert_eq!(mods.len(), 2);
    assert_eq!(
        mods[0],
        ExportableNv12Modifier {
            modifier: 0x0,
            plane_count: 2,
            max_width: 4096,
            max_height: 2160,
        }
    );
    assert_eq!(
        mods[1],
        ExportableNv12Modifier {
            modifier: 0x2222,
            plane_count: 3,
            max_width: 1920,
            max_height: 1088,
        }
    );
    assert!(mods[0].supports_extent(3840, 2160));
    assert!(!mods[1].supports_extent(3840, 2160));
    assert!(mods[1].supports_extent(1920, 1088));
    STUB_SAW_PROFILE_LIST.with(|c| assert_eq!(*c.borrow(), 3));
}

#[cfg(not(miri))]
#[test]
fn test_export_dmabuf_write_sync_file_rejects_non_dmabuf_fd() {
    let dev_null = std::fs::File::open("/dev/null").unwrap();
    let err = export_dmabuf_write_sync_file(dev_null.as_fd()).unwrap_err();
    assert!(matches!(
        err.raw_os_error(),
        Some(nix::libc::ENOTTY | nix::libc::EINVAL | nix::libc::ENOSYS)
    ));
}

#[cfg(not(miri))]
#[test]
fn test_vulkan_video_decode_runtime_probe_and_graceful_fallback() {
    // Host caps without NV12 short-circuit cleanly without failing.
    let no_nv12 = LocalDmabufHostCaps {
        main_device: None,
        formats: vec![LocalDmabufFormat {
            fourcc: 0x3432_5241,
            modifier: 0,
        }],
        tranches: Vec::new(),
        supports_explicit_sync: false,
    };
    assert!(
        VulkanVideoDecodeContext::try_new(&no_nv12)
            .unwrap()
            .is_none()
    );

    // Live Vulkan runtime probe (exercises `libvulkan.so.1` dlopen and DRM
    // modifier query on Mesa Lavapipe or real GPU when installed).
    if let Some((name, is_cpu, _mod_count)) = VulkanVideoDecodeContext::probe_runtime_for_test() {
        assert!(!name.is_empty());
        let with_nv12 = LocalDmabufHostCaps {
            main_device: None,
            formats: vec![LocalDmabufFormat {
                fourcc: DRM_FORMAT_NV12,
                modifier: 0,
            }],
            tranches: Vec::new(),
            supports_explicit_sync: false,
        };
        let ctx = VulkanVideoDecodeContext::try_new(&with_nv12).unwrap();
        if is_cpu {
            // Production path must reject CPU-only Vulkan implementations (Lavapipe).
            assert!(ctx.is_none());
        }
    }
}
