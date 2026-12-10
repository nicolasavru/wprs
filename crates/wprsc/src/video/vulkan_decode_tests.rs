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

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use wprs_proto::serialization::wayland::LocalDmabufFormat;
use wprs_proto::serialization::wayland::LocalDmabufHostCaps;

use super::*;

fn sample_codec_caps(codec: VideoCodec) -> VideoDecodeCodecCaps {
    VideoDecodeCodecCaps {
        codec,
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
        nv12_modifiers: vec![(0, 2)],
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
fn test_av1_and_h26x_dpb_slot_trackers_cycling_and_resets() {
    let mut av1 = Av1DpbSlotTracker::new(4);
    assert!(av1.needs_session_reset());
    let kf_slot = av1.pick_setup_slot(0xFF, true);
    assert_eq!(kf_slot, 0);
    av1.commit(
        kf_slot,
        0xFF,
        Av1PhysicalSlotInfo {
            frame_type: 0,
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

    // Inter frame refreshing slot 0 (leaving slots 1..7 on physical slot 0) must
    // pick a different physical DPB slot so physical slot 0 is not overwritten.
    let p_slot = av1.pick_setup_slot(0b0000_0001, false);
    assert_ne!(p_slot, 0);
    av1.commit(
        p_slot,
        0b0000_0001,
        Av1PhysicalSlotInfo {
            frame_type: 1,
            order_hint: 1,
            saved_order_hints: [0; 8],
            disable_frame_end_update_cdf: false,
            segmentation_enabled: false,
        },
    );
    let mapped = av1.reference_name_slot_indices(false, &[0, 1, 0, 1, 0, 1, 0]);
    assert_eq!(mapped[0], p_slot as i32);
    assert_eq!(mapped[1], 0);
    assert!(av1.physical_meta(p_slot).is_some());

    let mut h26x = H26xDpbSlotTracker::new(3);
    assert!(h26x.needs_session_reset());
    let s0 = h26x.pick_setup_slot(true);
    assert_eq!(s0, 0);
    h26x.commit(
        s0,
        true,
        true,
        H26xPhysicalSlotInfo {
            frame_num: 0,
            poc: 0,
        },
    );
    assert!(!h26x.needs_session_reset());
    assert_eq!(h26x.active_slots().len(), 1);
    let s1 = h26x.pick_setup_slot(false);
    assert_ne!(s1, s0);
    h26x.commit(
        s1,
        false,
        true,
        H26xPhysicalSlotInfo {
            frame_num: 1,
            poc: 2,
        },
    );
    assert_eq!(h26x.active_slots().len(), 2);
    // Subsequent IDR clears prior references.
    let s2 = h26x.pick_setup_slot(true);
    assert_eq!(s2, 0);
    h26x.commit(
        s2,
        true,
        true,
        H26xPhysicalSlotInfo {
            frame_num: 0,
            poc: 0,
        },
    );
    assert_eq!(h26x.active_slots().len(), 1);

    // H.265 RefPicSetStCurrBefore must sort past POCs descending (most recent
    // first) regardless of physical DPB slot index order, and StCurrAfter ascending.
    let mut std_pic = native::StdVideoDecodeH265PictureInfo {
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
    let active_refs = [
        (
            0,
            H26xPhysicalSlotInfo {
                frame_num: 0,
                poc: 2,
            },
        ),
        (
            1,
            H26xPhysicalSlotInfo {
                frame_num: 0,
                poc: 4,
            },
        ),
        (
            2,
            H26xPhysicalSlotInfo {
                frame_num: 0,
                poc: 7,
            },
        ),
        (
            3,
            H26xPhysicalSlotInfo {
                frame_num: 0,
                poc: 6,
            },
        ),
    ];
    populate_h265_ref_pic_sets(5, &active_refs, &mut std_pic);
    assert_eq!(&std_pic.RefPicSetStCurrBefore[..3], &[1, 0, 0xFF]);
    assert_eq!(&std_pic.RefPicSetStCurrAfter[..3], &[3, 2, 0xFF]);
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
            supports_explicit_sync: false,
        };
        let ctx = VulkanVideoDecodeContext::try_new(&with_nv12).unwrap();
        if is_cpu {
            // Production path must reject CPU-only Vulkan implementations (Lavapipe).
            assert!(ctx.is_none());
        }
    }
}
