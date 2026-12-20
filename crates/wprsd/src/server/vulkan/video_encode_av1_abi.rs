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

//! Exact C-ABI bindings for `VK_KHR_video_encode_av1`,
//! `VK_KHR_video_encode_intra_refresh`, `VK_KHR_video_encode_quantization_map`,
//! and `vk_video/vulkan_video_codec_av1std_encode.h`.
//!
//! `ash 0.38.0+1.3.281` ships core `VK_KHR_video_queue`,
//! `VK_KHR_video_encode_queue`, H.264/H.265 encode, and common
//! `StdVideoAV1*` types, but predates these newer Vulkan Video encode
//! extensions.
// TODO(wprsd): Switch to ash's generated bindings once ash upgrades past
// Vulkan 1.4 video extensions.

#![allow(non_snake_case)]

#[cfg(not(target_endian = "little"))]
compile_error!(
    "Packed C bitfield structs in video_encode_av1_abi assume little-endian target layout."
);

use std::ffi::CStr;
use std::ffi::c_void;
use std::mem;
use std::ptr;

use ash::vk;
use ash::vk::native::StdVideoAV1CDEF;
use ash::vk::native::StdVideoAV1FrameType;
use ash::vk::native::StdVideoAV1GlobalMotion;
use ash::vk::native::StdVideoAV1InterpolationFilter;
use ash::vk::native::StdVideoAV1Level;
use ash::vk::native::StdVideoAV1LoopFilter;
use ash::vk::native::StdVideoAV1LoopRestoration;
use ash::vk::native::StdVideoAV1Profile;
use ash::vk::native::StdVideoAV1Quantization;
use ash::vk::native::StdVideoAV1Segmentation;
use ash::vk::native::StdVideoAV1SequenceHeader;
use ash::vk::native::StdVideoAV1TileInfo;
use ash::vk::native::StdVideoAV1TxMode;
use static_assertions::const_assert_eq;

/// `VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME`.
pub(crate) const VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME: &CStr = c"VK_KHR_video_encode_av1";

/// `VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_EXTENSION_NAME`.
pub(crate) const VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_EXTENSION_NAME: &CStr =
    c"VK_STD_vulkan_video_codec_av1_encode";

/// `VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_API_VERSION_1_0_0`
/// (`VK_MAKE_VIDEO_STD_VERSION(1, 0, 0)`).
pub(crate) const VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_API_VERSION_1_0_0: u32 = 1u32 << 22;

/// `VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR`.
pub(crate) const VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR: vk::VideoCodecOperationFlagsKHR =
    vk::VideoCodecOperationFlagsKHR::from_raw(0x0004_0000);

/// `VK_KHR_VIDEO_ENCODE_INTRA_REFRESH_EXTENSION_NAME`.
pub(crate) const VK_KHR_VIDEO_ENCODE_INTRA_REFRESH_EXTENSION_NAME: &CStr =
    c"VK_KHR_video_encode_intra_refresh";

/// `VK_KHR_VIDEO_ENCODE_QUANTIZATION_MAP_EXTENSION_NAME`.
pub(crate) const VK_KHR_VIDEO_ENCODE_QUANTIZATION_MAP_EXTENSION_NAME: &CStr =
    c"VK_KHR_video_encode_quantization_map";

pub(crate) const STD_VIDEO_AV1_NUM_REF_FRAMES: usize = 8;
pub(crate) const STD_VIDEO_AV1_REFS_PER_FRAME: usize = 7;
pub(crate) const STD_VIDEO_AV1_PRIMARY_REF_NONE: u8 = 7;
pub(crate) const VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME_KHR: usize = 7;

pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_513_000);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR:
    vk::StructureType = vk::StructureType::from_raw(1_000_513_001);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PICTURE_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_513_002);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_513_003);
pub(crate) const STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_513_004);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_513_005);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_513_006);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_LAYER_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_513_007);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_AV1_QUALITY_LEVEL_PROPERTIES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_513_008);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_CREATE_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_513_009);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_AV1_GOP_REMAINING_FRAME_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_513_010);

pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_INTRA_REFRESH_CAPABILITIES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_552_000);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_INTRA_REFRESH_CREATE_INFO_KHR:
    vk::StructureType = vk::StructureType::from_raw(1_000_552_001);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_INTRA_REFRESH_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_552_002);
pub(crate) const STRUCTURE_TYPE_VIDEO_REFERENCE_INTRA_REFRESH_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_552_003);
pub(crate) const STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_INTRA_REFRESH_FEATURES_KHR:
    vk::StructureType = vk::StructureType::from_raw(1_000_552_004);

pub(crate) const VIDEO_ENCODE_INTRA_REFRESH_BIT_KHR: vk::VideoEncodeFlagsKHR =
    vk::VideoEncodeFlagsKHR::from_raw(0x0000_0004);
pub(crate) const VIDEO_ENCODE_INTRA_REFRESH_MODE_NONE_KHR: vk::Flags = 0;
pub(crate) const VIDEO_ENCODE_INTRA_REFRESH_MODE_PER_PICTURE_PARTITION_BIT_KHR: vk::Flags = 0x1;
pub(crate) const VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_BASED_BIT_KHR: vk::Flags = 0x2;
pub(crate) const VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_ROW_BASED_BIT_KHR: vk::Flags = 0x4;
pub(crate) const VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_COLUMN_BASED_BIT_KHR: vk::Flags = 0x8;

pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_CAPABILITIES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_553_000);
pub(crate) const STRUCTURE_TYPE_VIDEO_FORMAT_QUANTIZATION_MAP_PROPERTIES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_553_001);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_553_002);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_H264_QUANTIZATION_MAP_CAPABILITIES_KHR:
    vk::StructureType = vk::StructureType::from_raw(1_000_553_003);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_H265_QUANTIZATION_MAP_CAPABILITIES_KHR:
    vk::StructureType = vk::StructureType::from_raw(1_000_553_004);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_SESSION_PARAMETERS_CREATE_INFO_KHR:
    vk::StructureType = vk::StructureType::from_raw(1_000_553_005);
pub(crate) const STRUCTURE_TYPE_VIDEO_ENCODE_AV1_QUANTIZATION_MAP_CAPABILITIES_KHR:
    vk::StructureType = vk::StructureType::from_raw(1_000_553_007);
pub(crate) const STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_QUANTIZATION_MAP_FEATURES_KHR:
    vk::StructureType = vk::StructureType::from_raw(1_000_553_009);

pub(crate) const IMAGE_LAYOUT_VIDEO_ENCODE_QUANTIZATION_MAP_KHR: vk::ImageLayout =
    vk::ImageLayout::from_raw(1_000_553_000);
pub(crate) const IMAGE_USAGE_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR: vk::ImageUsageFlags =
    vk::ImageUsageFlags::from_raw(0x0200_0000);
pub(crate) const VIDEO_SESSION_CREATE_ALLOW_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR:
    vk::VideoSessionCreateFlagsKHR = vk::VideoSessionCreateFlagsKHR::from_raw(0x0000_0008);
pub(crate) const VIDEO_SESSION_PARAMETERS_CREATE_QUANTIZATION_MAP_COMPATIBLE_BIT_KHR:
    vk::VideoSessionParametersCreateFlagsKHR =
    vk::VideoSessionParametersCreateFlagsKHR::from_raw(0x0000_0001);
pub(crate) const VIDEO_ENCODE_WITH_QUANTIZATION_DELTA_MAP_BIT_KHR: vk::VideoEncodeFlagsKHR =
    vk::VideoEncodeFlagsKHR::from_raw(0x0000_0001);
pub(crate) const VIDEO_ENCODE_CAPABILITY_QUANTIZATION_DELTA_MAP_BIT_KHR:
    vk::VideoEncodeCapabilityFlagsKHR = vk::VideoEncodeCapabilityFlagsKHR::from_raw(0x0000_0004);
pub(crate) const FORMAT_FEATURE_2_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR:
    vk::FormatFeatureFlags2 = vk::FormatFeatureFlags2::from_raw(0x0002_0000_0000_0000);

/// `VkVideoEncodeAV1PredictionModeKHR`.
#[repr(transparent)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct VideoEncodeAv1PredictionModeKhr(pub i32);

impl VideoEncodeAv1PredictionModeKhr {
    pub(crate) const INTRA_ONLY: Self = Self(0);
    pub(crate) const SINGLE_REFERENCE: Self = Self(1);
}

/// `VkVideoEncodeAV1RateControlGroupKHR`.
#[repr(transparent)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct VideoEncodeAv1RateControlGroupKhr(pub i32);

impl VideoEncodeAv1RateControlGroupKhr {
    pub(crate) const INTRA: Self = Self(0);
    pub(crate) const PREDICTIVE: Self = Self(1);
}

#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct StdVideoEncodeAV1DecoderModelInfo {
    pub buffer_delay_length_minus_1: u8,
    pub buffer_removal_time_length_minus_1: u8,
    pub frame_presentation_time_length_minus_1: u8,
    pub reserved1: u8,
    pub num_units_in_decoding_tick: u32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct StdVideoEncodeAV1ExtensionHeader {
    pub temporal_id: u8,
    pub spatial_id: u8,
}

/// Packed little-endian `uint32_t` bitfield for
/// `StdVideoEncodeAV1OperatingPointInfoFlags`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct StdVideoEncodeAV1OperatingPointInfoFlags(pub u32);

impl StdVideoEncodeAV1OperatingPointInfoFlags {
    pub(crate) const LOW_DELAY_MODE_FLAG: u32 = 1 << 1;
}

#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct StdVideoEncodeAV1OperatingPointInfo {
    pub flags: StdVideoEncodeAV1OperatingPointInfoFlags,
    pub operating_point_idc: u16,
    pub seq_level_idx: u8,
    pub seq_tier: u8,
    pub decoder_buffer_delay: u32,
    pub encoder_buffer_delay: u32,
    pub initial_display_delay_minus_1: u8,
}

/// Packed little-endian `uint32_t` bitfield for
/// `StdVideoEncodeAV1PictureInfoFlags`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct StdVideoEncodeAV1PictureInfoFlags(pub u32);

impl StdVideoEncodeAV1PictureInfoFlags {
    pub(crate) const ERROR_RESILIENT_MODE: u32 = 1 << 0;
    pub(crate) const ALLOW_SCREEN_CONTENT_TOOLS: u32 = 1 << 4;
    pub(crate) const FORCE_INTEGER_MV: u32 = 1 << 6;
    pub(crate) const ALLOW_INTRABC: u32 = 1 << 9;
    pub(crate) const DELTA_Q_PRESENT: u32 = 1 << 18;
    pub(crate) const SHOW_FRAME: u32 = 1 << 27;
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub(crate) struct StdVideoEncodeAV1PictureInfo {
    pub flags: StdVideoEncodeAV1PictureInfoFlags,
    pub frame_type: StdVideoAV1FrameType,
    pub frame_presentation_time: u32,
    pub current_frame_id: u32,
    pub order_hint: u8,
    pub primary_ref_frame: u8,
    pub refresh_frame_flags: u8,
    pub coded_denom: u8,
    pub render_width_minus_1: u16,
    pub render_height_minus_1: u16,
    pub interpolation_filter: StdVideoAV1InterpolationFilter,
    pub TxMode: StdVideoAV1TxMode,
    pub delta_q_res: u8,
    pub delta_lf_res: u8,
    pub ref_order_hint: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    pub ref_frame_idx: [i8; STD_VIDEO_AV1_REFS_PER_FRAME],
    pub reserved1: [u8; 3],
    pub delta_frame_id_minus_1: [u32; STD_VIDEO_AV1_REFS_PER_FRAME],
    pub pTileInfo: *const StdVideoAV1TileInfo,
    pub pQuantization: *const StdVideoAV1Quantization,
    pub pSegmentation: *const StdVideoAV1Segmentation,
    pub pLoopFilter: *const StdVideoAV1LoopFilter,
    pub pCDEF: *const StdVideoAV1CDEF,
    pub pLoopRestoration: *const StdVideoAV1LoopRestoration,
    pub pGlobalMotion: *const StdVideoAV1GlobalMotion,
    pub pExtensionHeader: *const StdVideoEncodeAV1ExtensionHeader,
    pub pBufferRemovalTimes: *const u32,
}

impl Default for StdVideoEncodeAV1PictureInfo {
    fn default() -> Self {
        Self {
            flags: StdVideoEncodeAV1PictureInfoFlags::default(),
            frame_type: 0,
            frame_presentation_time: 0,
            current_frame_id: 0,
            order_hint: 0,
            primary_ref_frame: STD_VIDEO_AV1_PRIMARY_REF_NONE,
            refresh_frame_flags: 0,
            coded_denom: 0,
            render_width_minus_1: 0,
            render_height_minus_1: 0,
            interpolation_filter: 0,
            TxMode: 0,
            delta_q_res: 0,
            delta_lf_res: 0,
            ref_order_hint: [0; STD_VIDEO_AV1_NUM_REF_FRAMES],
            ref_frame_idx: [0; STD_VIDEO_AV1_REFS_PER_FRAME],
            reserved1: [0; 3],
            delta_frame_id_minus_1: [0; STD_VIDEO_AV1_REFS_PER_FRAME],
            pTileInfo: ptr::null(),
            pQuantization: ptr::null(),
            pSegmentation: ptr::null(),
            pLoopFilter: ptr::null(),
            pCDEF: ptr::null(),
            pLoopRestoration: ptr::null(),
            pGlobalMotion: ptr::null(),
            pExtensionHeader: ptr::null(),
            pBufferRemovalTimes: ptr::null(),
        }
    }
}

/// Packed little-endian `uint32_t` bitfield for
/// `StdVideoEncodeAV1ReferenceInfoFlags`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct StdVideoEncodeAV1ReferenceInfoFlags(pub u32);

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub(crate) struct StdVideoEncodeAV1ReferenceInfo {
    pub flags: StdVideoEncodeAV1ReferenceInfoFlags,
    pub RefFrameId: u32,
    pub frame_type: StdVideoAV1FrameType,
    pub OrderHint: u8,
    pub reserved1: [u8; 3],
    pub pExtensionHeader: *const StdVideoEncodeAV1ExtensionHeader,
}

impl Default for StdVideoEncodeAV1ReferenceInfo {
    fn default() -> Self {
        Self {
            flags: StdVideoEncodeAV1ReferenceInfoFlags::default(),
            RefFrameId: 0,
            frame_type: 0,
            OrderHint: 0,
            reserved1: [0; 3],
            pExtensionHeader: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkPhysicalDeviceVideoEncodeAV1FeaturesKHR {
    pub sType: vk::StructureType,
    pub pNext: *mut c_void,
    pub videoEncodeAV1: vk::Bool32,
}

impl Default for VkPhysicalDeviceVideoEncodeAV1FeaturesKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR,
            pNext: ptr::null_mut(),
            videoEncodeAV1: vk::FALSE,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeAV1CapabilitiesKHR {
    pub sType: vk::StructureType,
    pub pNext: *mut c_void,
    pub flags: vk::Flags,
    pub maxLevel: StdVideoAV1Level,
    pub codedPictureAlignment: vk::Extent2D,
    pub maxTiles: vk::Extent2D,
    pub minTileSize: vk::Extent2D,
    pub maxTileSize: vk::Extent2D,
    pub superblockSizes: vk::Flags,
    pub maxSingleReferenceCount: u32,
    pub singleReferenceNameMask: u32,
    pub maxUnidirectionalCompoundReferenceCount: u32,
    pub maxUnidirectionalCompoundGroup1ReferenceCount: u32,
    pub unidirectionalCompoundReferenceNameMask: u32,
    pub maxBidirectionalCompoundReferenceCount: u32,
    pub maxBidirectionalCompoundGroup1ReferenceCount: u32,
    pub maxBidirectionalCompoundGroup2ReferenceCount: u32,
    pub bidirectionalCompoundReferenceNameMask: u32,
    pub maxTemporalLayerCount: u32,
    pub maxSpatialLayerCount: u32,
    pub maxOperatingPoints: u32,
    pub minQIndex: u32,
    pub maxQIndex: u32,
    pub prefersGopRemainingFrames: vk::Bool32,
    pub requiresGopRemainingFrames: vk::Bool32,
    pub stdSyntaxFlags: vk::Flags,
}

impl Default for VkVideoEncodeAV1CapabilitiesKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR,
            pNext: ptr::null_mut(),
            flags: 0,
            maxLevel: 0,
            codedPictureAlignment: vk::Extent2D::default(),
            maxTiles: vk::Extent2D::default(),
            minTileSize: vk::Extent2D::default(),
            maxTileSize: vk::Extent2D::default(),
            superblockSizes: 0,
            maxSingleReferenceCount: 0,
            singleReferenceNameMask: 0,
            maxUnidirectionalCompoundReferenceCount: 0,
            maxUnidirectionalCompoundGroup1ReferenceCount: 0,
            unidirectionalCompoundReferenceNameMask: 0,
            maxBidirectionalCompoundReferenceCount: 0,
            maxBidirectionalCompoundGroup1ReferenceCount: 0,
            maxBidirectionalCompoundGroup2ReferenceCount: 0,
            bidirectionalCompoundReferenceNameMask: 0,
            maxTemporalLayerCount: 0,
            maxSpatialLayerCount: 0,
            maxOperatingPoints: 0,
            minQIndex: 0,
            maxQIndex: 0,
            prefersGopRemainingFrames: vk::FALSE,
            requiresGopRemainingFrames: vk::FALSE,
            stdSyntaxFlags: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct VkVideoEncodeAV1QIndexKHR {
    pub intraQIndex: u32,
    pub predictiveQIndex: u32,
    pub bipredictiveQIndex: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeAV1QualityLevelPropertiesKHR {
    pub sType: vk::StructureType,
    pub pNext: *mut c_void,
    pub preferredRateControlFlags: vk::Flags,
    pub preferredGopFrameCount: u32,
    pub preferredKeyFramePeriod: u32,
    pub preferredConsecutiveBipredictiveFrameCount: u32,
    pub preferredTemporalLayerCount: u32,
    pub preferredConstantQIndex: VkVideoEncodeAV1QIndexKHR,
    pub preferredMaxSingleReferenceCount: u32,
    pub preferredSingleReferenceNameMask: u32,
    pub preferredMaxUnidirectionalCompoundReferenceCount: u32,
    pub preferredMaxUnidirectionalCompoundGroup1ReferenceCount: u32,
    pub preferredUnidirectionalCompoundReferenceNameMask: u32,
    pub preferredMaxBidirectionalCompoundReferenceCount: u32,
    pub preferredMaxBidirectionalCompoundGroup1ReferenceCount: u32,
    pub preferredMaxBidirectionalCompoundGroup2ReferenceCount: u32,
    pub preferredBidirectionalCompoundReferenceNameMask: u32,
}

impl Default for VkVideoEncodeAV1QualityLevelPropertiesKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_AV1_QUALITY_LEVEL_PROPERTIES_KHR,
            pNext: ptr::null_mut(),
            preferredRateControlFlags: 0,
            preferredGopFrameCount: 0,
            preferredKeyFramePeriod: 0,
            preferredConsecutiveBipredictiveFrameCount: 0,
            preferredTemporalLayerCount: 0,
            preferredConstantQIndex: VkVideoEncodeAV1QIndexKHR::default(),
            preferredMaxSingleReferenceCount: 0,
            preferredSingleReferenceNameMask: 0,
            preferredMaxUnidirectionalCompoundReferenceCount: 0,
            preferredMaxUnidirectionalCompoundGroup1ReferenceCount: 0,
            preferredUnidirectionalCompoundReferenceNameMask: 0,
            preferredMaxBidirectionalCompoundReferenceCount: 0,
            preferredMaxBidirectionalCompoundGroup1ReferenceCount: 0,
            preferredMaxBidirectionalCompoundGroup2ReferenceCount: 0,
            preferredBidirectionalCompoundReferenceNameMask: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeAV1GopRemainingFrameInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub useGopRemainingFrames: vk::Bool32,
    pub gopRemainingIntra: u32,
    pub gopRemainingPredictive: u32,
    pub gopRemainingBipredictive: u32,
}

impl Default for VkVideoEncodeAV1GopRemainingFrameInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_AV1_GOP_REMAINING_FRAME_INFO_KHR,
            pNext: ptr::null(),
            useGopRemainingFrames: vk::FALSE,
            gopRemainingIntra: 0,
            gopRemainingPredictive: 0,
            gopRemainingBipredictive: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeAV1SessionCreateInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub useMaxLevel: vk::Bool32,
    pub maxLevel: StdVideoAV1Level,
}

impl Default for VkVideoEncodeAV1SessionCreateInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_CREATE_INFO_KHR,
            pNext: ptr::null(),
            useMaxLevel: vk::FALSE,
            maxLevel: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeAV1SessionParametersCreateInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub pStdSequenceHeader: *const StdVideoAV1SequenceHeader,
    pub pStdDecoderModelInfo: *const StdVideoEncodeAV1DecoderModelInfo,
    pub stdOperatingPointCount: u32,
    pub pStdOperatingPoints: *const StdVideoEncodeAV1OperatingPointInfo,
}

impl Default for VkVideoEncodeAV1SessionParametersCreateInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR,
            pNext: ptr::null(),
            pStdSequenceHeader: ptr::null(),
            pStdDecoderModelInfo: ptr::null(),
            stdOperatingPointCount: 0,
            pStdOperatingPoints: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeAV1PictureInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub predictionMode: VideoEncodeAv1PredictionModeKhr,
    pub rateControlGroup: VideoEncodeAv1RateControlGroupKhr,
    pub constantQIndex: u32,
    pub pStdPictureInfo: *const StdVideoEncodeAV1PictureInfo,
    pub referenceNameSlotIndices: [i32; VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME_KHR],
    pub primaryReferenceCdfOnly: vk::Bool32,
    pub generateObuExtensionHeader: vk::Bool32,
}

impl Default for VkVideoEncodeAV1PictureInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PICTURE_INFO_KHR,
            pNext: ptr::null(),
            predictionMode: VideoEncodeAv1PredictionModeKhr::INTRA_ONLY,
            rateControlGroup: VideoEncodeAv1RateControlGroupKhr::INTRA,
            constantQIndex: 0,
            pStdPictureInfo: ptr::null(),
            referenceNameSlotIndices: [-1; VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME_KHR],
            primaryReferenceCdfOnly: vk::FALSE,
            generateObuExtensionHeader: vk::FALSE,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeAV1DpbSlotInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub pStdReferenceInfo: *const StdVideoEncodeAV1ReferenceInfo,
}

impl Default for VkVideoEncodeAV1DpbSlotInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR,
            pNext: ptr::null(),
            pStdReferenceInfo: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeAV1ProfileInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub stdProfile: StdVideoAV1Profile,
}

impl Default for VkVideoEncodeAV1ProfileInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR,
            pNext: ptr::null(),
            stdProfile: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub(crate) struct VkVideoEncodeAV1FrameSizeKHR {
    pub intraFrameSize: u32,
    pub predictiveFrameSize: u32,
    pub bipredictiveFrameSize: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeAV1RateControlInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub flags: vk::Flags,
    pub gopFrameCount: u32,
    pub keyFramePeriod: u32,
    pub consecutiveBipredictiveFrameCount: u32,
    pub temporalLayerCount: u32,
}

impl Default for VkVideoEncodeAV1RateControlInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_INFO_KHR,
            pNext: ptr::null(),
            flags: 0,
            gopFrameCount: 0,
            keyFramePeriod: 0,
            consecutiveBipredictiveFrameCount: 0,
            temporalLayerCount: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeAV1RateControlLayerInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub useMinQIndex: vk::Bool32,
    pub minQIndex: VkVideoEncodeAV1QIndexKHR,
    pub useMaxQIndex: vk::Bool32,
    pub maxQIndex: VkVideoEncodeAV1QIndexKHR,
    pub useMaxFrameSize: vk::Bool32,
    pub maxFrameSize: VkVideoEncodeAV1FrameSizeKHR,
}

impl Default for VkVideoEncodeAV1RateControlLayerInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_LAYER_INFO_KHR,
            pNext: ptr::null(),
            useMinQIndex: vk::FALSE,
            minQIndex: VkVideoEncodeAV1QIndexKHR::default(),
            useMaxQIndex: vk::FALSE,
            maxQIndex: VkVideoEncodeAV1QIndexKHR::default(),
            useMaxFrameSize: vk::FALSE,
            maxFrameSize: VkVideoEncodeAV1FrameSizeKHR::default(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkPhysicalDeviceVideoEncodeIntraRefreshFeaturesKHR {
    pub sType: vk::StructureType,
    pub pNext: *mut c_void,
    pub videoEncodeIntraRefresh: vk::Bool32,
}

impl Default for VkPhysicalDeviceVideoEncodeIntraRefreshFeaturesKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_INTRA_REFRESH_FEATURES_KHR,
            pNext: ptr::null_mut(),
            videoEncodeIntraRefresh: vk::FALSE,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeIntraRefreshCapabilitiesKHR {
    pub sType: vk::StructureType,
    pub pNext: *mut c_void,
    pub intraRefreshModes: vk::Flags,
    pub maxIntraRefreshCycleDuration: u32,
    pub maxIntraRefreshActiveReferencePictures: u32,
    pub partitionIndependentIntraRefreshRegions: vk::Bool32,
    pub nonRectangularIntraRefreshRegions: vk::Bool32,
}

impl Default for VkVideoEncodeIntraRefreshCapabilitiesKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_INTRA_REFRESH_CAPABILITIES_KHR,
            pNext: ptr::null_mut(),
            intraRefreshModes: VIDEO_ENCODE_INTRA_REFRESH_MODE_NONE_KHR,
            maxIntraRefreshCycleDuration: 0,
            maxIntraRefreshActiveReferencePictures: 0,
            partitionIndependentIntraRefreshRegions: vk::FALSE,
            nonRectangularIntraRefreshRegions: vk::FALSE,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeSessionIntraRefreshCreateInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub intraRefreshMode: vk::Flags,
}

impl Default for VkVideoEncodeSessionIntraRefreshCreateInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_INTRA_REFRESH_CREATE_INFO_KHR,
            pNext: ptr::null(),
            intraRefreshMode: VIDEO_ENCODE_INTRA_REFRESH_MODE_NONE_KHR,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeIntraRefreshInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub intraRefreshCycleDuration: u32,
    pub intraRefreshIndex: u32,
}

impl Default for VkVideoEncodeIntraRefreshInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_INTRA_REFRESH_INFO_KHR,
            pNext: ptr::null(),
            intraRefreshCycleDuration: 0,
            intraRefreshIndex: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoReferenceIntraRefreshInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub dirtyIntraRefreshRegions: u32,
}

impl Default for VkVideoReferenceIntraRefreshInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_REFERENCE_INTRA_REFRESH_INFO_KHR,
            pNext: ptr::null(),
            dirtyIntraRefreshRegions: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkPhysicalDeviceVideoEncodeQuantizationMapFeaturesKHR {
    pub sType: vk::StructureType,
    pub pNext: *mut c_void,
    pub videoEncodeQuantizationMap: vk::Bool32,
}

impl Default for VkPhysicalDeviceVideoEncodeQuantizationMapFeaturesKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_QUANTIZATION_MAP_FEATURES_KHR,
            pNext: ptr::null_mut(),
            videoEncodeQuantizationMap: vk::FALSE,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeQuantizationMapCapabilitiesKHR {
    pub sType: vk::StructureType,
    pub pNext: *mut c_void,
    pub maxQuantizationMapExtent: vk::Extent2D,
}

impl Default for VkVideoEncodeQuantizationMapCapabilitiesKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_CAPABILITIES_KHR,
            pNext: ptr::null_mut(),
            maxQuantizationMapExtent: vk::Extent2D::default(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoFormatQuantizationMapPropertiesKHR {
    pub sType: vk::StructureType,
    pub pNext: *mut c_void,
    pub quantizationMapTexelSize: vk::Extent2D,
}

impl Default for VkVideoFormatQuantizationMapPropertiesKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_FORMAT_QUANTIZATION_MAP_PROPERTIES_KHR,
            pNext: ptr::null_mut(),
            quantizationMapTexelSize: vk::Extent2D::default(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeQuantizationMapInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub quantizationMap: vk::ImageView,
    pub quantizationMapExtent: vk::Extent2D,
}

impl Default for VkVideoEncodeQuantizationMapInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_INFO_KHR,
            pNext: ptr::null(),
            quantizationMap: vk::ImageView::null(),
            quantizationMapExtent: vk::Extent2D::default(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeQuantizationMapSessionParametersCreateInfoKHR {
    pub sType: vk::StructureType,
    pub pNext: *const c_void,
    pub quantizationMapTexelSize: vk::Extent2D,
}

impl Default for VkVideoEncodeQuantizationMapSessionParametersCreateInfoKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_SESSION_PARAMETERS_CREATE_INFO_KHR,
            pNext: ptr::null(),
            quantizationMapTexelSize: vk::Extent2D::default(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeH264QuantizationMapCapabilitiesKHR {
    pub sType: vk::StructureType,
    pub pNext: *mut c_void,
    pub minQpDelta: i32,
    pub maxQpDelta: i32,
}

impl Default for VkVideoEncodeH264QuantizationMapCapabilitiesKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_H264_QUANTIZATION_MAP_CAPABILITIES_KHR,
            pNext: ptr::null_mut(),
            minQpDelta: 0,
            maxQpDelta: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeH265QuantizationMapCapabilitiesKHR {
    pub sType: vk::StructureType,
    pub pNext: *mut c_void,
    pub minQpDelta: i32,
    pub maxQpDelta: i32,
}

impl Default for VkVideoEncodeH265QuantizationMapCapabilitiesKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_H265_QUANTIZATION_MAP_CAPABILITIES_KHR,
            pNext: ptr::null_mut(),
            minQpDelta: 0,
            maxQpDelta: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkVideoEncodeAV1QuantizationMapCapabilitiesKHR {
    pub sType: vk::StructureType,
    pub pNext: *mut c_void,
    pub minQIndexDelta: i32,
    pub maxQIndexDelta: i32,
}

impl Default for VkVideoEncodeAV1QuantizationMapCapabilitiesKHR {
    fn default() -> Self {
        Self {
            sType: STRUCTURE_TYPE_VIDEO_ENCODE_AV1_QUANTIZATION_MAP_CAPABILITIES_KHR,
            pNext: ptr::null_mut(),
            minQIndexDelta: 0,
            maxQIndexDelta: 0,
        }
    }
}

// Compile-time ABI size/alignment/offset checks for 64-bit targets.
#[cfg(target_pointer_width = "64")]
const _: () = {
    const_assert_eq!(
        mem::size_of::<VkVideoEncodeAV1QualityLevelPropertiesKHR>(),
        88
    );
    const_assert_eq!(
        mem::align_of::<VkVideoEncodeAV1QualityLevelPropertiesKHR>(),
        8
    );
    const_assert_eq!(
        mem::offset_of!(
            VkVideoEncodeAV1QualityLevelPropertiesKHR,
            preferredConstantQIndex
        ),
        36
    );
    const_assert_eq!(
        mem::size_of::<VkVideoEncodeAV1GopRemainingFrameInfoKHR>(),
        32
    );
    const_assert_eq!(
        mem::align_of::<VkVideoEncodeAV1GopRemainingFrameInfoKHR>(),
        8
    );
    const_assert_eq!(
        mem::offset_of!(VkVideoEncodeAV1GopRemainingFrameInfoKHR, gopRemainingIntra),
        20
    );

    const_assert_eq!(
        mem::size_of::<VkPhysicalDeviceVideoEncodeIntraRefreshFeaturesKHR>(),
        24
    );
    const_assert_eq!(
        mem::size_of::<VkVideoEncodeIntraRefreshCapabilitiesKHR>(),
        40
    );
    const_assert_eq!(
        mem::offset_of!(
            VkVideoEncodeIntraRefreshCapabilitiesKHR,
            nonRectangularIntraRefreshRegions
        ),
        32
    );
    const_assert_eq!(
        mem::size_of::<VkVideoEncodeSessionIntraRefreshCreateInfoKHR>(),
        24
    );
    const_assert_eq!(mem::size_of::<VkVideoEncodeIntraRefreshInfoKHR>(), 24);
    const_assert_eq!(mem::size_of::<VkVideoReferenceIntraRefreshInfoKHR>(), 24);

    const_assert_eq!(
        mem::size_of::<VkPhysicalDeviceVideoEncodeQuantizationMapFeaturesKHR>(),
        24
    );
    const_assert_eq!(
        mem::size_of::<VkVideoEncodeQuantizationMapCapabilitiesKHR>(),
        24
    );
    const_assert_eq!(
        mem::size_of::<VkVideoFormatQuantizationMapPropertiesKHR>(),
        24
    );
    const_assert_eq!(mem::size_of::<VkVideoEncodeQuantizationMapInfoKHR>(), 32);
    const_assert_eq!(
        mem::offset_of!(VkVideoEncodeQuantizationMapInfoKHR, quantizationMapExtent),
        24
    );
    const_assert_eq!(
        mem::size_of::<VkVideoEncodeQuantizationMapSessionParametersCreateInfoKHR>(),
        24
    );
    const_assert_eq!(
        mem::size_of::<VkVideoEncodeH264QuantizationMapCapabilitiesKHR>(),
        24
    );
    const_assert_eq!(
        mem::size_of::<VkVideoEncodeH265QuantizationMapCapabilitiesKHR>(),
        24
    );
    const_assert_eq!(
        mem::size_of::<VkVideoEncodeAV1QuantizationMapCapabilitiesKHR>(),
        24
    );
};
