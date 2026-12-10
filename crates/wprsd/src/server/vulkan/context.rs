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

//! Headless `ash` Vulkan 1.2+ compute & optional Vulkan Video hardware encode
//! instance/device initialization for hardware DRM render nodes (and Mesa
//! Lavapipe in tests).

use std::collections::HashSet;
use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_void;
use std::ptr;

use ash::vk;
use nix::libc;
use nix::sys::stat;
use wprs_proto::prelude::*;
use wprs_proto::serialization::VideoCodec;

use crate::server::vulkan::abi::matches_drm_device;
use crate::server::vulkan::video_encode_av1_abi::VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME;
use crate::server::vulkan::video_encode_av1_abi::VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_API_VERSION_1_0_0;
use crate::server::vulkan::video_encode_av1_abi::VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_EXTENSION_NAME;
use crate::server::vulkan::video_encode_av1_abi::VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VkPhysicalDeviceVideoEncodeAV1FeaturesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1CapabilitiesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1ProfileInfoKHR;
use crate::video::tracker::HwVideoEncodeLimits;

const REQUIRED_HARDWARE_EXTENSIONS: &[&CStr] = &[
    ash::khr::external_memory_fd::NAME,
    ash::ext::external_memory_dma_buf::NAME,
    ash::ext::image_drm_format_modifier::NAME,
    ash::khr::external_semaphore_fd::NAME,
    ash::ext::physical_device_drm::NAME,
];

/// Probed hardware Vulkan Video encode capabilities for a single codec.
#[derive(Clone)]
pub(crate) struct VideoEncodeCodecCaps {
    pub(crate) codec: VideoCodec,
    pub(crate) min_coded_extent: vk::Extent2D,
    pub(crate) max_coded_extent: vk::Extent2D,
    pub(crate) picture_access_granularity: vk::Extent2D,
    pub(crate) min_bitstream_buffer_offset_alignment: vk::DeviceSize,
    pub(crate) min_bitstream_buffer_size_alignment: vk::DeviceSize,
    pub(crate) max_dpb_slots: u32,
    pub(crate) max_active_reference_pictures: u32,
    pub(crate) rate_control_modes: vk::VideoEncodeRateControlModeFlagsKHR,
    pub(crate) nv12_supports_storage: bool,
    pub(crate) std_header_version: vk::ExtensionProperties,
    pub(crate) av1_max_level: vk::native::StdVideoAV1Level,
    pub(crate) h264_max_level: vk::native::StdVideoH264LevelIdc,
    pub(crate) h265_max_level: vk::native::StdVideoH265LevelIdc,
}

impl std::fmt::Debug for VideoEncodeCodecCaps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoEncodeCodecCaps")
            .field("codec", &self.codec)
            .field(
                "min_coded_extent",
                &(self.min_coded_extent.width, self.min_coded_extent.height),
            )
            .field(
                "max_coded_extent",
                &(self.max_coded_extent.width, self.max_coded_extent.height),
            )
            .field(
                "picture_access_granularity",
                &(
                    self.picture_access_granularity.width,
                    self.picture_access_granularity.height,
                ),
            )
            .field("max_dpb_slots", &self.max_dpb_slots)
            .field(
                "max_active_reference_pictures",
                &self.max_active_reference_pictures,
            )
            .field("rate_control_modes", &self.rate_control_modes.as_raw())
            .field("nv12_supports_storage", &self.nv12_supports_storage)
            .finish()
    }
}

impl VideoEncodeCodecCaps {
    /// Converts these GPU codec capabilities into [`HwVideoEncodeLimits`] for
    /// [`crate::video::tracker::VideoModeTracker`].
    #[inline]
    pub(crate) fn tracker_limits(&self) -> HwVideoEncodeLimits {
        HwVideoEncodeLimits {
            min_coded_width: self.min_coded_extent.width,
            min_coded_height: self.min_coded_extent.height,
            max_coded_width: self.max_coded_extent.width,
            max_coded_height: self.max_coded_extent.height,
        }
    }
}

/// Optional Vulkan Video hardware encode state attached to the shared
/// [`VulkanComputeContext`] `VkDevice`.
pub(crate) struct VideoEncodeContext {
    pub(crate) video_queue_family: u32,
    pub(crate) video_queue: vk::Queue,
    pub(crate) video_queue_ext: ash::khr::video_queue::Device,
    pub(crate) video_encode_ext: ash::khr::video_encode_queue::Device,
    pub(crate) codecs: Vec<VideoEncodeCodecCaps>,
    pub(crate) advertised_codecs: Vec<VideoCodec>,
}

impl VideoEncodeContext {
    #[inline]
    pub(crate) fn caps_for(&self, codec: VideoCodec) -> Option<&VideoEncodeCodecCaps> {
        self.codecs.iter().find(|caps| caps.codec == codec)
    }
}

struct ProbedVideoEncode {
    video_queue_family: u32,
    enable_sync2: bool,
    enable_av1_feature: bool,
    extra_extensions: Vec<&'static CStr>,
    codecs: Vec<VideoEncodeCodecCaps>,
}

fn cstr_from_vk_name(raw: &[libc::c_char]) -> String {
    let nul_pos = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
    let bytes: Vec<u8> = raw[..nul_pos].iter().map(|&c| c.to_ne_bytes()[0]).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn find_compute_queue_family(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Option<u32> {
    // SAFETY:
    // Operation: `instance.get_physical_device_queue_family_properties(physical_device)`.
    // Contract from Vulkan `vkGetPhysicalDeviceQueueFamilyProperties`:
    // `physical_device` must be a valid handle enumerated from `instance`.
    // Evidence: `physical_device` was enumerated from this live `instance`.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    let mut fallback = None;
    for (idx, family) in families.iter().enumerate() {
        if family.queue_count == 0 {
            continue;
        }
        if family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
            if !family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                return Some(idx as u32);
            }
            if fallback.is_none() {
                fallback = Some(idx as u32);
            }
        }
    }
    fallback
}

fn find_video_encode_queue_family(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Option<u32> {
    // SAFETY: `physical_device` was enumerated from `instance`.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    for (idx, family) in families.iter().enumerate() {
        if family.queue_count > 0
            && family
                .queue_flags
                .contains(vk::QueueFlags::VIDEO_ENCODE_KHR)
        {
            return Some(idx as u32);
        }
    }
    None
}

fn enumerate_device_extensions(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Result<HashSet<CString>> {
    // SAFETY:
    // Operation: `instance.enumerate_device_extension_properties(physical_device)`.
    // Contract: `physical_device` must be a valid handle from `instance`.
    // Evidence: `physical_device` was enumerated from this live `instance`.
    let exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }
        .context(loc!(), "Failed to enumerate Vulkan device extensions.")?;
    let mut set = HashSet::with_capacity(exts.len());
    for ext in exts {
        // SAFETY:
        // Operation: `CStr::from_ptr(ext.extension_name.as_ptr())`.
        // Contract: pointer must be non-null and NUL-terminated within a single
        // live allocation.
        // Evidence: Vulkan guarantees `VkExtensionProperties::extensionName` is
        // a NUL-terminated UTF-8 string inside the fixed 256-byte struct array.
        let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
        set.insert(name.to_owned());
    }
    Ok(set)
}

fn query_nv12_format_support(
    video_queue_inst: &ash::khr::video_queue::Instance,
    physical_device: vk::PhysicalDevice,
    profile_info: &vk::VideoProfileInfoKHR<'_>,
) -> Option<bool> {
    let query_usage =
        |usage: vk::ImageUsageFlags| -> Option<Vec<vk::VideoFormatPropertiesKHR<'static>>> {
            let profiles = [*profile_info];
            let mut profile_list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
            let format_info = vk::PhysicalDeviceVideoFormatInfoKHR::default()
                .image_usage(usage)
                .push_next(&mut profile_list);

            let mut count = 0u32;
            // SAFETY:
            // Operation: `vkGetPhysicalDeviceVideoFormatPropertiesKHR` count query.
            // Contract: `physical_device` belongs to the instance used to load
            // `video_queue_inst`, `format_info` and its `pNext` `profile_list` stay
            // live for the call, and `p_format_properties` is NULL for count query.
            // Evidence: all stack structs remain live across this synchronous call.
            let res = unsafe {
                (video_queue_inst
                    .fp()
                    .get_physical_device_video_format_properties_khr)(
                    physical_device,
                    &format_info,
                    &mut count,
                    ptr::null_mut(),
                )
            };
            if res != vk::Result::SUCCESS || count == 0 {
                return None;
            }
            let mut props = vec![vk::VideoFormatPropertiesKHR::default(); count as usize];
            // SAFETY: `props` has `count` initialized `VkVideoFormatPropertiesKHR`
            // elements (`sType` set by `Default`, `pNext = NULL`).
            let res = unsafe {
                (video_queue_inst
                    .fp()
                    .get_physical_device_video_format_properties_khr)(
                    physical_device,
                    &format_info,
                    &mut count,
                    props.as_mut_ptr(),
                )
            };
            if res != vk::Result::SUCCESS {
                return None;
            }
            props.truncate(count as usize);
            Some(props)
        };

    let src_formats = query_usage(vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR)?;
    let dpb_formats = query_usage(vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR)?;

    let src_nv12 = src_formats
        .iter()
        .find(|fmt| fmt.format == vk::Format::G8_B8R8_2PLANE_420_UNORM)?;
    dpb_formats
        .iter()
        .find(|fmt| fmt.format == vk::Format::G8_B8R8_2PLANE_420_UNORM)?;

    let direct_storage = src_nv12
        .image_usage_flags
        .contains(vk::ImageUsageFlags::STORAGE)
        && src_nv12
            .image_create_flags
            .contains(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE);
    let can_transfer_dst = src_nv12
        .image_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_DST);
    if !direct_storage && !can_transfer_dst {
        return None;
    }
    Some(direct_storage)
}

fn probe_single_codec_caps(
    video_queue_inst: &ash::khr::video_queue::Instance,
    physical_device: vk::PhysicalDevice,
    codec: VideoCodec,
) -> Option<VideoEncodeCodecCaps> {
    let usage_info = vk::VideoEncodeUsageInfoKHR::default()
        .video_usage_hints(
            vk::VideoEncodeUsageFlagsKHR::STREAMING | vk::VideoEncodeUsageFlagsKHR::CONFERENCING,
        )
        .video_content_hints(vk::VideoEncodeContentFlagsKHR::RENDERED)
        .tuning_mode(vk::VideoEncodeTuningModeKHR::LOW_LATENCY);

    let mut av1_profile = VkVideoEncodeAV1ProfileInfoKHR {
        stdProfile: vk::native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN,
        pNext: (&raw const usage_info).cast::<c_void>(),
        ..VkVideoEncodeAV1ProfileInfoKHR::default()
    };
    let mut h264_profile = vk::VideoEncodeH264ProfileInfoKHR::default()
        .std_profile_idc(vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN);
    h264_profile.p_next = (&raw const usage_info).cast::<c_void>();
    let mut h265_profile = vk::VideoEncodeH265ProfileInfoKHR::default()
        .std_profile_idc(vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN);
    h265_profile.p_next = (&raw const usage_info).cast::<c_void>();

    let mut profile_info = vk::VideoProfileInfoKHR::default()
        .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
        .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
        .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8);

    match codec {
        VideoCodec::Av1 => {
            profile_info.video_codec_operation = VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
            profile_info.p_next = (&raw mut av1_profile).cast::<c_void>();
        },
        VideoCodec::H264 => {
            profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::ENCODE_H264;
            profile_info.p_next = (&raw mut h264_profile).cast::<c_void>();
        },
        VideoCodec::H265 => {
            profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::ENCODE_H265;
            profile_info.p_next = (&raw mut h265_profile).cast::<c_void>();
        },
    }

    let mut av1_caps = VkVideoEncodeAV1CapabilitiesKHR::default();
    let mut h264_caps = vk::VideoEncodeH264CapabilitiesKHR::default();
    let mut h265_caps = vk::VideoEncodeH265CapabilitiesKHR::default();
    let mut encode_caps = vk::VideoEncodeCapabilitiesKHR::default();
    match codec {
        VideoCodec::Av1 => {
            encode_caps.p_next = (&raw mut av1_caps).cast::<c_void>();
        },
        VideoCodec::H264 => {
            encode_caps.p_next = (&raw mut h264_caps).cast::<c_void>();
        },
        VideoCodec::H265 => {
            encode_caps.p_next = (&raw mut h265_caps).cast::<c_void>();
        },
    }
    let mut base_caps = vk::VideoCapabilitiesKHR {
        p_next: (&raw mut encode_caps).cast::<c_void>(),
        ..vk::VideoCapabilitiesKHR::default()
    };

    // SAFETY:
    // Operation: `vkGetPhysicalDeviceVideoCapabilitiesKHR`.
    // Contract: `physical_device` belongs to `video_queue_inst`'s live instance,
    // and every struct in the `profile_info` and `base_caps` `pNext` chains is
    // properly initialized with matching `sType` and remains live for the call.
    // Evidence: `profile_info`, `usage_info`, codec profile, `base_caps`,
    // `encode_caps`, and codec caps all live on this stack frame.
    let res = unsafe {
        (video_queue_inst
            .fp()
            .get_physical_device_video_capabilities_khr)(
            physical_device,
            &profile_info,
            &mut base_caps,
        )
    };
    if res != vk::Result::SUCCESS {
        debug!(
            ?codec,
            ?res,
            "Vulkan Video codec capabilities probe failed."
        );
        return None;
    }

    // Require at least 2 DPB slots and 1 active reference for IPPP ring encoding,
    // plus valid non-empty coded extent limits.
    if base_caps.max_dpb_slots < 2
        || base_caps.max_active_reference_pictures < 1
        || base_caps.max_coded_extent.width == 0
        || base_caps.max_coded_extent.height == 0
        || base_caps.min_coded_extent.width > base_caps.max_coded_extent.width
        || base_caps.min_coded_extent.height > base_caps.max_coded_extent.height
    {
        return None;
    }

    let nv12_supports_storage =
        query_nv12_format_support(video_queue_inst, physical_device, &profile_info)?;

    let mut gran_w = base_caps.picture_access_granularity.width.max(2);
    let mut gran_h = base_caps.picture_access_granularity.height.max(2);
    if codec == VideoCodec::Av1 {
        let std_name_ok = base_caps
            .std_header_version
            .extension_name_as_c_str()
            .is_ok_and(|name| name == VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_EXTENSION_NAME);
        if !std_name_ok
            || base_caps.std_header_version.spec_version
                < VK_STD_VULKAN_VIDEO_CODEC_AV1_ENCODE_API_VERSION_1_0_0
        {
            debug!(
                spec_version = base_caps.std_header_version.spec_version,
                "Skipping Vulkan Video AV1 encode due to incompatible std header version."
            );
            return None;
        }
        gran_w = gran_w.max(av1_caps.codedPictureAlignment.width.max(2));
        gran_h = gran_h.max(av1_caps.codedPictureAlignment.height.max(2));
    }

    Some(VideoEncodeCodecCaps {
        codec,
        min_coded_extent: base_caps.min_coded_extent,
        max_coded_extent: base_caps.max_coded_extent,
        picture_access_granularity: vk::Extent2D {
            width: gran_w,
            height: gran_h,
        },
        min_bitstream_buffer_offset_alignment: base_caps
            .min_bitstream_buffer_offset_alignment
            .max(1),
        min_bitstream_buffer_size_alignment: base_caps.min_bitstream_buffer_size_alignment.max(1),
        max_dpb_slots: base_caps.max_dpb_slots,
        max_active_reference_pictures: base_caps.max_active_reference_pictures,
        rate_control_modes: encode_caps.rate_control_modes,
        nv12_supports_storage,
        std_header_version: base_caps.std_header_version,
        av1_max_level: av1_caps.maxLevel,
        h264_max_level: h264_caps.max_level_idc,
        h265_max_level: h265_caps.max_level_idc,
    })
}

fn probe_video_encode_support(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    avail_exts: &HashSet<CString>,
) -> Option<ProbedVideoEncode> {
    let video_queue_family = find_video_encode_queue_family(instance, physical_device)?;
    if !avail_exts.contains(ash::khr::video_queue::NAME)
        || !avail_exts.contains(ash::khr::video_encode_queue::NAME)
    {
        return None;
    }

    let video_queue_inst = ash::khr::video_queue::Instance::new(entry, instance);
    let mut extra_extensions: Vec<&'static CStr> = vec![
        ash::khr::video_queue::NAME,
        ash::khr::video_encode_queue::NAME,
    ];
    let enable_sync2 = avail_exts.contains(ash::khr::synchronization2::NAME);
    if enable_sync2 {
        extra_extensions.push(ash::khr::synchronization2::NAME);
    }

    let mut codecs = Vec::new();
    let mut enable_av1_feature = false;

    // Probe codecs in priority order: AV1 > H.265 > H.264.
    if avail_exts.contains(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME) {
        let mut av1_feats = VkPhysicalDeviceVideoEncodeAV1FeaturesKHR::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2 {
            p_next: (&raw mut av1_feats).cast::<c_void>(),
            ..vk::PhysicalDeviceFeatures2::default()
        };
        // SAFETY: `physical_device` advertises `VK_KHR_video_encode_av1` and
        // `av1_feats` has valid `sType` and stays live across the query.
        unsafe { instance.get_physical_device_features2(physical_device, &mut feats2) };
        if av1_feats.videoEncodeAV1 == vk::TRUE
            && let Some(caps) =
                probe_single_codec_caps(&video_queue_inst, physical_device, VideoCodec::Av1)
        {
            enable_av1_feature = true;
            extra_extensions.push(VK_KHR_VIDEO_ENCODE_AV1_EXTENSION_NAME);
            codecs.push(caps);
        }
    }
    if avail_exts.contains(ash::khr::video_encode_h265::NAME)
        && let Some(caps) =
            probe_single_codec_caps(&video_queue_inst, physical_device, VideoCodec::H265)
    {
        extra_extensions.push(ash::khr::video_encode_h265::NAME);
        codecs.push(caps);
    }
    if avail_exts.contains(ash::khr::video_encode_h264::NAME)
        && let Some(caps) =
            probe_single_codec_caps(&video_queue_inst, physical_device, VideoCodec::H264)
    {
        extra_extensions.push(ash::khr::video_encode_h264::NAME);
        codecs.push(caps);
    }

    if codecs.is_empty() {
        return None;
    }

    Some(ProbedVideoEncode {
        video_queue_family,
        enable_sync2,
        enable_av1_feature,
        extra_extensions,
        codecs,
    })
}

fn create_headless_instance(entry: &ash::Entry) -> Result<ash::Instance> {
    // SAFETY:
    // Operation: `entry.try_enumerate_instance_version()`.
    // Contract: `entry` must hold a valid loaded Vulkan loader.
    // Evidence: `entry` was just loaded via `ash::Entry::load()`.
    let loader_version = unsafe { entry.try_enumerate_instance_version() }
        .context(loc!(), "Failed to query Vulkan instance version.")?
        .unwrap_or(vk::API_VERSION_1_0);
    if loader_version < vk::API_VERSION_1_2 {
        bail!(
            "Vulkan loader API version {}.{}.{} is below required 1.2.0.",
            vk::api_version_major(loader_version),
            vk::api_version_minor(loader_version),
            vk::api_version_patch(loader_version)
        );
    }

    let app_info = vk::ApplicationInfo::default()
        .application_name(c"wprsd")
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(c"wprsd-vulkan")
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_2);
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);

    // SAFETY:
    // Operation: `entry.create_instance(&create_info, None)`.
    // Contract: `create_info` and its chained `app_info` must remain valid and
    // properly formatted for the duration of the call.
    // Evidence: `app_info` uses static `'static` C-string literals and borrows
    // remain valid across the synchronous `create_instance` call.
    // Postcondition: returns an owned `ash::Instance` handle destroyed in `Drop`.
    unsafe { entry.create_instance(&create_info, None) }
        .context(loc!(), "Failed to create headless Vulkan 1.2 instance.")
}

/// Headless Vulkan 1.2+ compute (and optional Vulkan Video hardware encode)
/// context owning loader, instance, logical device, compute/video queues,
/// reusable command buffer, fence, sampler, and external-memory/semaphore
/// function tables.
///
/// Drop-order invariant: all child pipelines, video sessions, images, buffers,
/// and descriptor pools MUST be destroyed before this context is dropped.
pub(crate) struct VulkanComputeContext {
    // Safety invariant: `entry` must outlive `instance`, which must outlive
    // `device` and all device-owned handles (`command_pool`, `fence`,
    // `src_sampler`, `acquire_wait_semaphore`). All handles are explicitly
    // destroyed in reverse creation order inside `Drop`.
    _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) device: ash::Device,
    pub(crate) compute_queue: vk::Queue,
    pub(crate) compute_queue_family: u32,
    pub(crate) command_pool: vk::CommandPool,
    pub(crate) command_buffer: vk::CommandBuffer,
    pub(crate) fence: vk::Fence,
    pub(crate) src_sampler: vk::Sampler,
    pub(crate) acquire_wait_semaphore: vk::Semaphore,
    pub(crate) memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(crate) external_memory_fd: Option<ash::khr::external_memory_fd::Device>,
    pub(crate) external_semaphore_fd: Option<ash::khr::external_semaphore_fd::Device>,
    pub(crate) video_encode: Option<VideoEncodeContext>,
    pub(crate) external_queue_family: u32,
    pub(crate) device_name: String,
    pub(crate) supports_dmabuf_import: bool,
}

impl VulkanComputeContext {
    #[allow(clippy::too_many_arguments)]
    fn from_selected_device(
        entry: ash::Entry,
        instance: ash::Instance,
        physical_device: vk::PhysicalDevice,
        compute_queue_family: u32,
        enabled_extensions: &[&CStr],
        probed_video: Option<ProbedVideoEncode>,
        external_queue_family: u32,
        device_name: String,
        supports_dmabuf_import: bool,
    ) -> Result<Self> {
        let queue_priorities = [1.0f32];
        let mut queue_infos = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(compute_queue_family)
                .queue_priorities(&queue_priorities),
        ];
        if let Some(video) = &probed_video
            && video.video_queue_family != compute_queue_family
        {
            queue_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(video.video_queue_family)
                    .queue_priorities(&queue_priorities),
            );
        }

        let mut ext_ptrs: Vec<*const libc::c_char> =
            enabled_extensions.iter().map(|c| c.as_ptr()).collect();
        if let Some(video) = &probed_video {
            for ext in &video.extra_extensions {
                ext_ptrs.push(ext.as_ptr());
            }
        }

        let mut av1_features = VkPhysicalDeviceVideoEncodeAV1FeaturesKHR {
            videoEncodeAV1: vk::TRUE,
            ..VkPhysicalDeviceVideoEncodeAV1FeaturesKHR::default()
        };
        let mut sync2_features =
            vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
        let mut vulkan12_features =
            vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);

        if let Some(video) = &probed_video {
            let mut next_ptr: *mut c_void = ptr::null_mut();
            if video.enable_av1_feature {
                av1_features.pNext = next_ptr;
                next_ptr = (&raw mut av1_features).cast::<c_void>();
            }
            if video.enable_sync2 {
                sync2_features.p_next = next_ptr;
                next_ptr = (&raw mut sync2_features).cast::<c_void>();
            }
            vulkan12_features.p_next = next_ptr;
        }

        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut vulkan12_features);

        // SAFETY:
        // Operation: `instance.create_device(physical_device, &device_info, None)`.
        // Contract: `physical_device` must belong to `instance`, every enabled
        // extension and chained feature struct must be supported by
        // `physical_device`, and all borrowed descriptors/pNext structs must
        // stay live across the call.
        // Evidence: caller verified Vulkan 1.2, `timeline_semaphore`,
        // `compute_queue_family`, every extension in `ext_ptrs`, and optional
        // video queue/features before invoking `create_device`.
        let device = match unsafe { instance.create_device(physical_device, &device_info, None) } {
            Ok(dev) => dev,
            Err(err) => {
                // SAFETY: `instance` has no live child `VkDevice`s yet.
                unsafe { instance.destroy_instance(None) };
                return Err(anyhow!(
                    "Failed to create Vulkan compute logical device on {device_name}: {err}"
                ));
            },
        };

        // SAFETY:
        // Operation: `device.get_device_queue(compute_queue_family, 0)`.
        // Contract: `compute_queue_family` must have been requested with count >= 1.
        // Evidence: `queue_infos` created 1 queue in `compute_queue_family`.
        let compute_queue = unsafe { device.get_device_queue(compute_queue_family, 0) };

        let video_encode = probed_video.map(|video| {
            // SAFETY: `video.video_queue_family` was requested in `queue_infos`
            // (either distinct or shared with `compute_queue_family`) with count >= 1.
            let video_queue = unsafe { device.get_device_queue(video.video_queue_family, 0) };
            let video_queue_ext = ash::khr::video_queue::Device::new(&instance, &device);
            let video_encode_ext = ash::khr::video_encode_queue::Device::new(&instance, &device);
            let advertised_codecs = video.codecs.iter().map(|c| c.codec).collect();
            VideoEncodeContext {
                video_queue_family: video.video_queue_family,
                video_queue,
                video_queue_ext,
                video_encode_ext,
                codecs: video.codecs,
                advertised_codecs,
            }
        });

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(compute_queue_family);
        // SAFETY: `device` is live and `compute_queue_family` is a valid queue family.
        let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(err) => {
                // SAFETY: no child handles exist on `device`.
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(anyhow!("Failed to create Vulkan command pool: {err}"));
            },
        };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `command_pool` was created from `device` and is externally synchronized.
        let command_buffer = match unsafe { device.allocate_command_buffers(&alloc_info) } {
            Ok(bufs) => bufs[0],
            Err(err) => {
                // SAFETY: destroys only initialized handles in reverse creation order.
                unsafe {
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(anyhow!("Failed to allocate Vulkan command buffer: {err}"));
            },
        };

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `device` is live and `fence_info` is a valid default create info.
        let fence = match unsafe { device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(err) => {
                // SAFETY: destroys only initialized handles in reverse creation order.
                unsafe {
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(anyhow!("Failed to create Vulkan fence: {err}"));
            },
        };

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .unnormalized_coordinates(false);
        // SAFETY: `device` is live and `sampler_info` is valid.
        let src_sampler = match unsafe { device.create_sampler(&sampler_info, None) } {
            Ok(s) => s,
            Err(err) => {
                // SAFETY: destroys only initialized handles in reverse creation order.
                unsafe {
                    device.destroy_fence(fence, None);
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(anyhow!("Failed to create Vulkan sampler: {err}"));
            },
        };

        let sem_info = vk::SemaphoreCreateInfo::default();
        // SAFETY: `device` is live and `sem_info` creates a binary semaphore.
        let acquire_wait_semaphore = match unsafe { device.create_semaphore(&sem_info, None) } {
            Ok(s) => s,
            Err(err) => {
                // SAFETY: destroys only initialized handles in reverse creation order.
                unsafe {
                    device.destroy_sampler(src_sampler, None);
                    device.destroy_fence(fence, None);
                    device.destroy_command_pool(command_pool, None);
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(anyhow!("Failed to create Vulkan wait semaphore: {err}"));
            },
        };

        // SAFETY: `physical_device` belongs to `instance`.
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let external_memory_fd = supports_dmabuf_import
            .then(|| ash::khr::external_memory_fd::Device::new(&instance, &device));
        let external_semaphore_fd = supports_dmabuf_import
            .then(|| ash::khr::external_semaphore_fd::Device::new(&instance, &device));

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            compute_queue,
            compute_queue_family,
            command_pool,
            command_buffer,
            fence,
            src_sampler,
            acquire_wait_semaphore,
            memory_properties,
            external_memory_fd,
            external_semaphore_fd,
            video_encode,
            external_queue_family,
            device_name,
            supports_dmabuf_import,
        })
    }

    /// Initializes a hardware Vulkan 1.2+ compute context matched to the Linux
    /// DRM render node `drm_dev_id` via `VK_EXT_physical_device_drm`, probing
    /// and enabling Vulkan Video hardware encode queues/codecs on the same
    /// `VkDevice` whenever supported by the GPU driver.
    ///
    /// Rejects software/CPU devices and requires external DMA-BUF memory,
    /// DRM format modifier, external semaphore fd, and Vulkan 1.2 timeline
    /// semaphore support.
    pub(crate) fn new_hardware(drm_dev_id: libc::dev_t) -> Result<Self> {
        let target_major = stat::major(drm_dev_id) as i64;
        let target_minor = stat::minor(drm_dev_id) as i64;

        // SAFETY:
        // Operation: `ash::Entry::load()`.
        // Contract from `ash::Entry::load`: dynamically opens the system
        // Vulkan loader (`libvulkan.so.1`) via `libloading`; the host loader's
        // ELF init/fini routines must preserve Rust soundness.
        // Evidence: loads only the standard system Vulkan loader library and
        // returns an error cleanly if absent.
        let entry = unsafe { ash::Entry::load() }.context(
            loc!(),
            "Failed to load libvulkan.so.1 via ash::Entry::load.",
        )?;
        let instance = create_headless_instance(&entry)?;

        // SAFETY: `instance` is a valid live `VkInstance`.
        let physical_devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devs) => devs,
            Err(err) => {
                // SAFETY: no devices exist on `instance`.
                unsafe { instance.destroy_instance(None) };
                return Err(anyhow!(
                    "Failed to enumerate Vulkan physical devices: {err}"
                ));
            },
        };

        let mut selected = None;
        for phys in physical_devices {
            // SAFETY: `phys` was enumerated from `instance`.
            let base_props = unsafe { instance.get_physical_device_properties(phys) };
            if base_props.api_version < vk::API_VERSION_1_2 {
                continue;
            }
            if base_props.device_type == vk::PhysicalDeviceType::CPU {
                continue;
            }
            let Ok(avail_exts) = enumerate_device_extensions(&instance, phys) else {
                continue;
            };
            if !REQUIRED_HARDWARE_EXTENSIONS
                .iter()
                .all(|req| avail_exts.contains(*req))
            {
                continue;
            }

            let mut drm_props = vk::PhysicalDeviceDrmPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drm_props);
            // SAFETY: `phys` is Vulkan 1.2+ and advertises `VK_EXT_physical_device_drm`.
            unsafe { instance.get_physical_device_properties2(phys, &mut props2) };
            if !matches_drm_device(
                drm_props.has_render == vk::TRUE,
                drm_props.render_major,
                drm_props.render_minor,
                drm_props.has_primary == vk::TRUE,
                drm_props.primary_major,
                drm_props.primary_minor,
                target_major,
                target_minor,
            ) {
                continue;
            }

            let mut vk12_feats = vk::PhysicalDeviceVulkan12Features::default();
            let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk12_feats);
            // SAFETY: `phys` is Vulkan 1.2+.
            unsafe { instance.get_physical_device_features2(phys, &mut feats2) };
            if vk12_feats.timeline_semaphore != vk::TRUE {
                continue;
            }

            let Some(queue_family) = find_compute_queue_family(&instance, phys) else {
                continue;
            };

            let has_queue_family_foreign = avail_exts.contains(vk::EXT_QUEUE_FAMILY_FOREIGN_NAME);
            let probed_video = probe_video_encode_support(&entry, &instance, phys, &avail_exts);
            let name = cstr_from_vk_name(&base_props.device_name);
            selected = Some((
                phys,
                queue_family,
                has_queue_family_foreign,
                probed_video,
                name,
            ));
            break;
        }

        let Some((phys, queue_family, has_queue_family_foreign, probed_video, device_name)) =
            selected
        else {
            // SAFETY: no logical device was created on `instance`.
            unsafe { instance.destroy_instance(None) };
            bail!(
                "No hardware Vulkan 1.2+ compute device with DMA-BUF/syncobj extensions matches DRM node {target_major}:{target_minor}."
            );
        };

        let mut enabled_exts = REQUIRED_HARDWARE_EXTENSIONS.to_vec();
        let external_queue_family = if has_queue_family_foreign {
            enabled_exts.push(vk::EXT_QUEUE_FAMILY_FOREIGN_NAME);
            vk::QUEUE_FAMILY_FOREIGN_EXT
        } else {
            vk::QUEUE_FAMILY_EXTERNAL
        };

        Self::from_selected_device(
            entry,
            instance,
            phys,
            queue_family,
            &enabled_exts,
            probed_video,
            external_queue_family,
            device_name,
            true,
        )
    }

    /// Initializes a Vulkan 1.2+ compute context explicitly selecting a CPU /
    /// software Vulkan implementation (Mesa Lavapipe) for unit tests.
    #[cfg(all(test, not(miri)))]
    pub(crate) fn new_software_lavapipe() -> Result<Self> {
        // SAFETY:
        // Operation: `ash::Entry::load()`.
        // Contract: dynamically opens the standard system Vulkan loader
        // (`libvulkan.so.1`); init/fini routines preserve Rust soundness.
        let entry = unsafe { ash::Entry::load() }
            .context(loc!(), "Failed to load libvulkan.so.1 for Lavapipe test.")?;
        let instance = create_headless_instance(&entry)?;

        // SAFETY: `instance` is a valid live `VkInstance`.
        let physical_devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devs) => devs,
            Err(err) => {
                // SAFETY: no devices exist on `instance`.
                unsafe { instance.destroy_instance(None) };
                return Err(anyhow!(
                    "Failed to enumerate Vulkan physical devices: {err}"
                ));
            },
        };

        let mut selected = None;
        for phys in physical_devices {
            // SAFETY: `phys` was enumerated from `instance`.
            let base_props = unsafe { instance.get_physical_device_properties(phys) };
            if base_props.api_version < vk::API_VERSION_1_2 {
                continue;
            }
            if base_props.device_type != vk::PhysicalDeviceType::CPU {
                continue;
            }
            let mut vk12_feats = vk::PhysicalDeviceVulkan12Features::default();
            let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk12_feats);
            // SAFETY: `phys` is Vulkan 1.2+.
            unsafe { instance.get_physical_device_features2(phys, &mut feats2) };
            if vk12_feats.timeline_semaphore != vk::TRUE {
                continue;
            }
            let Some(queue_family) = find_compute_queue_family(&instance, phys) else {
                continue;
            };
            let name = cstr_from_vk_name(&base_props.device_name);
            selected = Some((phys, queue_family, name));
            break;
        }

        let Some((phys, queue_family, device_name)) = selected else {
            // SAFETY: no logical device was created on `instance`.
            unsafe { instance.destroy_instance(None) };
            bail!("No Vulkan 1.2+ CPU/software device (e.g., Mesa Lavapipe) available.");
        };

        Self::from_selected_device(
            entry,
            instance,
            phys,
            queue_family,
            &[],
            None,
            vk::QUEUE_FAMILY_IGNORED,
            device_name,
            false,
        )
    }

    /// Returns the slice of valid memory types advertised by the selected
    /// physical device.
    #[inline]
    pub(crate) fn memory_types(&self) -> &[vk::MemoryType] {
        let count = (self.memory_properties.memory_type_count as usize)
            .min(self.memory_properties.memory_types.len());
        &self.memory_properties.memory_types[..count]
    }

    /// Returns the list of Vulkan Video hardware encode codecs enabled on this
    /// logical device (empty on compute-only GPUs or Lavapipe).
    #[inline]
    pub(crate) fn hw_video_encode_codecs(&self) -> &[VideoCodec] {
        self.video_encode
            .as_ref()
            .map_or(&[], |v| v.advertised_codecs.as_slice())
    }
}

impl Drop for VulkanComputeContext {
    fn drop(&mut self) {
        // SAFETY:
        // Operation: `device_wait_idle`, handle destruction, `destroy_device`,
        // `destroy_instance`.
        // Contract: all child resources created externally by `VulkanComputeEngine`
        // (including any per-surface `VulkanVideoEncoderSession`s) have already
        // been destroyed before `VulkanComputeContext::drop` runs (enforced by
        // struct field order and `VulkanComputeEngine::drop`), and
        // `device_wait_idle` ensures no GPU work still references these handles.
        // Postcondition: every Vulkan handle owned by `self` is destroyed once
        // in strict reverse creation order before `self._entry` unloads.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device
                .destroy_semaphore(self.acquire_wait_semaphore, None);
            self.device.destroy_sampler(self.src_sampler, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
