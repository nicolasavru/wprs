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

use std::borrow::Cow;
use std::ffi::c_void;
use std::mem;
use std::mem::offset_of;

use ash::vk;
use smithay::backend::allocator::Format;
use smithay::backend::allocator::Fourcc;
use smithay::backend::allocator::Modifier;
use smithay::backend::allocator::format::FormatSet;
use speshka::format::CopyRect;
use speshka::format::TileRect;
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::VideoColorSpace;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
#[cfg(not(miri))]
use wprs_protocol::serialization::wayland::HdrToneMapMode;
#[cfg(not(miri))]
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::server::dmabuf::DmabufCpuBacking;
use crate::server::dmabuf::DmabufReadRect;
use crate::server::dmabuf::filter_vulkan_dmabuf_formats;
#[cfg(not(miri))]
use crate::server::smithay_handlers::color_representation::Nv12ColorRepresentation;
#[cfg(not(miri))]
use crate::server::smithay_handlers::color_representation::SurfaceChromaLocation;
#[cfg(not(miri))]
use crate::server::smithay_handlers::color_representation::SurfaceColorCoefficients;
#[cfg(not(miri))]
use crate::server::smithay_handlers::color_representation::SurfaceColorRange;
use crate::server::vulkan::HostQuadMirror;
use crate::server::vulkan::MirrorQuadKey;
use crate::server::vulkan::VramCacheSlot;
use crate::server::vulkan::VramTileCacheMirror;
#[cfg(not(miri))]
use crate::server::vulkan::VulkanComputeContext;
#[cfg(not(miri))]
use crate::server::vulkan::VulkanComputeEngine;
use crate::server::vulkan::VulkanDirtyFrame;
use crate::server::vulkan::VulkanDirtyPatch;
#[cfg(not(miri))]
use crate::server::vulkan::VulkanFrameOutcome;
use crate::server::vulkan::VulkanMotionSummary;
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_DIRECT_SAMPLED;
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_DITHER_10BIT;
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_DOWNSCALE_2X;
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_FULL_RANGE;
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_SHARP_YUV;
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_WRITE_DELTA_QP;
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_Y_INVERT;
use crate::server::vulkan::abi::BgraToNv12PushConstants;
use crate::server::vulkan::abi::CoarseMePushConstants;
use crate::server::vulkan::abi::CopyRectShiftPushConstants;
use crate::server::vulkan::abi::DIFF_FLAG_CACHE_MIRROR_ENABLED;
use crate::server::vulkan::abi::DIFF_FLAG_CACHE_REQUIRE_LOSSLESS;
use crate::server::vulkan::abi::DIFF_FLAG_DITHER_10BIT;
use crate::server::vulkan::abi::DamageRectGpu;
use crate::server::vulkan::abi::DiffScanPushConstants;
use crate::server::vulkan::abi::DirtyQuadMeta;
use crate::server::vulkan::abi::DownsampleLumaPushConstants;
use crate::server::vulkan::abi::ImageImportCache;
use crate::server::vulkan::abi::IndirectDispatchHeader;
use crate::server::vulkan::abi::MAX_DAMAGE_RECTS;
use crate::server::vulkan::abi::MAX_ME_PROBES;
use crate::server::vulkan::abi::ME_MIN_DIM;
use crate::server::vulkan::abi::META_FLAG_ALL_OPAQUE;
use crate::server::vulkan::abi::META_FLAG_CACHE_HIT;
use crate::server::vulkan::abi::META_FLAG_HASH_VALID;
use crate::server::vulkan::abi::META_FLAG_IS_SOLID;
use crate::server::vulkan::abi::MeControlBuffer;
use crate::server::vulkan::abi::MeRefinePushConstants;
use crate::server::vulkan::abi::MotionResultGpu;
use crate::server::vulkan::abi::NV12_TO_BGRA_FLAG_BT601;
use crate::server::vulkan::abi::NV12_TO_BGRA_FLAG_FULL_RANGE;
use crate::server::vulkan::abi::NV12_TO_BGRA_FLAG_Y_INVERT;
use crate::server::vulkan::abi::Nv12ToBgraPushConstants;
use crate::server::vulkan::abi::PackPushConstants;
use crate::server::vulkan::abi::ProbeVoteGpu;
use crate::server::vulkan::abi::QUAD_H;
use crate::server::vulkan::abi::QUAD_W;
use crate::server::vulkan::abi::STAGING_ENTRY_ALIGN;
use crate::server::vulkan::abi::align_staging_bytes;
#[cfg(not(miri))]
use crate::server::vulkan::abi::apply_vulkan_frame_in_place;
#[cfg(not(miri))]
use crate::server::vulkan::abi::apply_vulkan_frame_with_cache_in_place;
#[cfg(not(miri))]
use crate::server::vulkan::abi::build_pixels_from_vulkan_patches;
use crate::server::vulkan::abi::clamp_damage_rects_for_gpu;
#[cfg(not(miri))]
use crate::server::vulkan::abi::extract_quad_pixels_from_buffer;
use crate::server::vulkan::abi::luma_grid_dims;
use crate::server::vulkan::abi::matches_drm_device;
use crate::server::vulkan::abi::max_staging_bytes_for_frame;
use crate::server::vulkan::abi::plan_coarse_me_grid;
use crate::server::vulkan::abi::plan_dirty_quad_patches;
use crate::server::vulkan::abi::plan_speshka_tile_rects_from_vulkan_patches;
use crate::server::vulkan::abi::quad_grid_dims;
use crate::server::vulkan::abi::scan_quad_cpu_reference;
#[cfg(not(miri))]
use crate::server::vulkan::abi::splice_rect_pixels_into_buffer;
use crate::server::vulkan::abi::validate_dirty_quad_meta;
use crate::server::vulkan::abi::validate_motion_result;
use crate::server::vulkan::context::H264_HW_MIN_CODED_DIM;
use crate::server::vulkan::context::INTEL_VENDOR_ID;
use crate::server::vulkan::context::QuantizationDeltaMapCaps;
use crate::server::vulkan::context::VideoEncodeCodecCaps;
use crate::server::vulkan::context::is_supported_qp_texel_size;
use crate::server::vulkan::context::select_compute_queue_family;
use crate::server::vulkan::context::select_intra_refresh_mode;
use crate::server::vulkan::context::select_quality_level;
use crate::server::vulkan::context::should_skip_driver;
use crate::server::vulkan::context::supports_high_global_priority;
use crate::server::vulkan::gpu_hash::GPU_HASH_DOMAIN_BIT;
use crate::server::vulkan::gpu_hash::GpuTileHash;
use crate::server::vulkan::gpu_hash::GpuTileHashKey;
use crate::server::vulkan::gpu_hash::hash_quad_chaskey12_cpu;
use crate::server::vulkan::gpu_hash::hash_quad_slice_chaskey12_cpu;
use crate::server::vulkan::pipeline::VkFourccInfo;
use crate::server::vulkan::pipeline::build_shadow_readback_metas;
use crate::server::vulkan::pipeline::partition_video_dirty_quads;
use crate::server::vulkan::pipeline::validate_dmabuf_extent;
use crate::server::vulkan::pipeline::validate_dmabuf_plane_count;
use crate::server::vulkan::pipeline::vk_format_for_fourcc;
use crate::server::vulkan::tile_cache_mirror::CACHE_QUALITY_LOSSLESS;
use crate::server::vulkan::tile_cache_mirror::CACHE_QUALITY_LOSSY;
use crate::server::vulkan::tile_cache_mirror::MAX_VRAM_CACHE_DELTAS_PER_FRAME;
use crate::server::vulkan::tile_cache_mirror::VRAM_CACHE_BUFFER_BYTES;
use crate::server::vulkan::tile_cache_mirror::VRAM_CACHE_SLOT_BYTES;
use crate::server::vulkan::tile_cache_mirror::VRAM_CACHE_SLOTS;
use crate::server::vulkan::video_encode::Av1SequenceHeaderBundle;
use crate::server::vulkan::video_encode::DpbRingState;
use crate::server::vulkan::video_encode::H264_MAX_FRAME_NUM;
use crate::server::vulkan::video_encode::H264ParamsBundle;
use crate::server::vulkan::video_encode::H265ParamsBundle;
use crate::server::vulkan::video_encode::RateControlPlan;
use crate::server::vulkan::video_encode::VideoEncoderSessionKey;
use crate::server::vulkan::video_encode::VideoProfileChain;
use crate::server::vulkan::video_encode::align_coded_extent;
use crate::server::vulkan::video_encode::assemble_encoded_frame;
use crate::server::vulkan::video_encode::build_av1_ref_arrays;
use crate::server::vulkan::video_encode::build_h265_short_term_ref_pic_set;
use crate::server::vulkan::video_encode::choose_av1_tile_cols;
use crate::server::vulkan::video_encode::choose_h265_tile_cols;
use crate::server::vulkan::video_encode::choose_text_delta_qp;
use crate::server::vulkan::video_encode::clamp_av1_constant_qindex;
use crate::server::vulkan::video_encode::clamp_constant_qp;
use crate::server::vulkan::video_encode::create_encode_feedback_query_pool_with_fp;
use crate::server::vulkan::video_encode::create_video_session_parameters_with_fp;
use crate::server::vulkan::video_encode::has_leading_sequence_header;
use crate::server::vulkan::video_encode::read_encode_feedback_query_with_fp;
use crate::server::vulkan::video_encode::strip_filler_units;
use crate::server::vulkan::video_encode_av1_abi::STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR;
use crate::server::vulkan::video_encode_av1_abi::STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR;
use crate::server::vulkan::video_encode_av1_abi::STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_SESSION_PARAMETERS_CREATE_INFO_KHR;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1DecoderModelInfo;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1ExtensionHeader;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1OperatingPointInfo;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1OperatingPointInfoFlags;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1PictureInfo;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1PictureInfoFlags;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1ReferenceInfo;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1ReferenceInfoFlags;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_BASED_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_COLUMN_BASED_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_ROW_BASED_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_ENCODE_INTRA_REFRESH_MODE_NONE_KHR;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_SESSION_PARAMETERS_CREATE_QUANTIZATION_MAP_COMPATIBLE_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VkPhysicalDeviceVideoEncodeAV1FeaturesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1CapabilitiesKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1DpbSlotInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1FrameSizeKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1PictureInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1ProfileInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1QIndexKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1RateControlInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1RateControlLayerInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1SessionCreateInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1SessionParametersCreateInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeQuantizationMapSessionParametersCreateInfoKHR;
use crate::server::vulkan::wc_read::StagingMemoryChoice;
use crate::server::vulkan::wc_read::copy_from_wc_staging;
use crate::server::vulkan::wc_read::copy_from_wc_staging_scalar;
use crate::server::vulkan::wc_read::read_staging_bytes;
use crate::server::vulkan::wc_read::select_staging_memory_type;
use crate::video::tracker::PendingVideoRefresh;
use crate::video::tracker::VideoRect;

fn make_metadata(width: u32, height: u32, format: BufferFormat) -> BufferMetadata {
    BufferMetadata {
        width: width as i32,
        height: height as i32,
        stride: (width * 4) as i32,
        format,
    }
}

fn make_gradient_bgra(width: u32, height: u32, seed: u8, alpha: u8) -> Vec<u8> {
    let mut buf = vec![0u8; (width as usize) * (height as usize) * 4];
    for y in 0..height {
        for x in 0..width {
            let off = ((y as usize) * (width as usize) + (x as usize)) * 4;
            buf[off] = (x.wrapping_mul(3) ^ y.wrapping_mul(5)).wrapping_add(u32::from(seed)) as u8;
            buf[off + 1] = (x.wrapping_mul(7).wrapping_add(y.wrapping_mul(11)))
                .wrapping_add(u32::from(seed)) as u8;
            buf[off + 2] =
                (x.wrapping_mul(13) ^ y.wrapping_mul(17)).wrapping_add(u32::from(seed)) as u8;
            buf[off + 3] = alpha;
        }
    }
    buf
}

fn set_pixel(buf: &mut [u8], width: u32, x: u32, y: u32, bgra: [u8; 4]) {
    let off = ((y as usize) * (width as usize) + (x as usize)) * 4;
    buf[off..off + 4].copy_from_slice(&bgra);
}

#[cfg(not(miri))]
fn force_opaque_bgra_copy(pixels: &[u8]) -> Vec<u8> {
    let mut out = pixels.to_vec();
    for px in out.as_chunks_mut::<4>().0 {
        px[3] = 0xFF;
    }
    out
}

#[cfg(not(miri))]
fn pack_a2r10g10b10_le(r10: u32, g10: u32, b10: u32, a2: u32) -> [u8; 4] {
    let word = ((a2 & 0x3) << 30) | ((r10 & 0x3FF) << 20) | ((g10 & 0x3FF) << 10) | (b10 & 0x3FF);
    word.to_le_bytes()
}

#[cfg(not(miri))]
fn pack_a2b10g10r10_le(r10: u32, g10: u32, b10: u32, a2: u32) -> [u8; 4] {
    let word = ((a2 & 0x3) << 30) | ((b10 & 0x3FF) << 20) | ((g10 & 0x3FF) << 10) | (r10 & 0x3FF);
    word.to_le_bytes()
}

#[cfg(not(miri))]
fn try_lavapipe_engine() -> Option<VulkanComputeEngine> {
    match VulkanComputeContext::new_software_lavapipe().and_then(VulkanComputeEngine::new) {
        Ok(engine) => {
            if std::env::var_os("CI").is_some() {
                assert!(
                    engine.context().validation_enabled(),
                    "CI requires VK_LAYER_KHRONOS_validation to be active"
                );
                assert!(
                    engine.context().sync_validation_enabled(),
                    "CI requires VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT to be active"
                );
            }
            eprintln!(
                "Lavapipe Vulkan compute engine initialized: {} (staging_cached={}, validation={}, syncval={})",
                engine.device_name(),
                engine.staging_is_cached(),
                engine.context().validation_enabled(),
                engine.context().sync_validation_enabled(),
            );
            Some(engine)
        },
        Err(err) => {
            if std::env::var_os("CI").is_some() {
                panic!(
                    "Lavapipe + validation layers are required when CI is set (install libvulkan1 mesa-vulkan-drivers vulkan-validationlayers): {err:#}"
                );
            }
            eprintln!("Skipping Lavapipe GPU test (no Vulkan CPU ICD available): {err:#}");
            None
        },
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Miri-safe unit tests
// ---------------------------------------------------------------------------

#[test]
fn test_shader_abi_layouts_and_bytemuck_roundtrip() {
    assert_eq!(mem::size_of::<DiffScanPushConstants>(), 64);
    assert_eq!(mem::size_of::<PackPushConstants>(), 16);
    assert_eq!(mem::size_of::<IndirectDispatchHeader>(), 16);
    assert_eq!(mem::size_of::<DamageRectGpu>(), 16);
    assert_eq!(mem::size_of::<DirtyQuadMeta>(), 64);
    assert_eq!(mem::size_of::<VramCacheSlot>(), 20);
    assert_eq!(DIFF_FLAG_DITHER_10BIT, 1 << 3);
    assert_eq!(DIFF_FLAG_CACHE_MIRROR_ENABLED, 1 << 4);
    assert_eq!(DIFF_FLAG_CACHE_REQUIRE_LOSSLESS, 1 << 5);
    assert_eq!(META_FLAG_CACHE_HIT, 1 << 2);
    assert_eq!(META_FLAG_HASH_VALID, 1 << 3);

    let init = IndirectDispatchHeader::INITIAL;
    assert_eq!(init.group_count_x, 0);
    assert_eq!(init.group_count_y, 1);
    assert_eq!(init.group_count_z, 1);
    assert_eq!(init.total_staging_bytes, 0);
    let bytes = bytemuck::bytes_of(&init);
    assert_eq!(bytes.len(), 16);
    let roundtrip: &IndirectDispatchHeader = bytemuck::from_bytes(bytes);
    assert_eq!(*roundtrip, init);

    let meta = DirtyQuadMeta {
        quad_x: 1,
        quad_y: 2,
        min_x: 3,
        min_y: 4,
        max_x: 10,
        max_y: 20,
        staging_byte_offset: 0,
        staging_byte_len: 0,
        solid_px: u32::from_le_bytes([0x11, 0x22, 0x33, 0xFF]),
        flags: META_FLAG_IS_SOLID | META_FLAG_ALL_OPAQUE,
        quad_w: 128,
        quad_h: 128,
        hash0: 0,
        hash1: 0,
        hash2: 0,
        hash3: 0,
    };
    assert_eq!(meta.solid_pixel(), Some([0x11, 0x22, 0x33, 0xFF]));
    assert!(meta.all_opaque());
}

#[test]
fn test_image_import_cache_lru_and_eviction() {
    let mut cache = ImageImportCache::new(3);
    assert!(cache.is_empty());
    assert_eq!(cache.capacity(), 3);

    assert_eq!(cache.insert(1u32, "a"), None);
    assert_eq!(cache.insert(2u32, "b"), None);
    assert_eq!(cache.insert(3u32, "c"), None);
    assert_eq!(cache.len(), 3);

    // Touch key 1 so key 2 becomes LRU.
    assert_eq!(cache.get_mut(&1), Some(&mut "a"));

    // Inserting key 4 must evict key 2 ("b").
    assert_eq!(cache.insert(4u32, "d"), Some("b"));
    assert_eq!(cache.len(), 3);
    assert_eq!(cache.get_mut(&2), None);

    // Replacing an existing key returns its previous value without evicting others.
    assert_eq!(cache.insert(3u32, "c2"), Some("c"));
    assert_eq!(cache.len(), 3);

    // Explicit remove returns the removed entry.
    assert_eq!(cache.remove(&1), Some("a"));
    assert_eq!(cache.len(), 2);

    // `retain_and_collect_evicted` collects dropped entries cleanly.
    let evicted = cache.retain_and_collect_evicted(|&k| k == 4);
    assert_eq!(evicted, vec!["c2"]);
    assert_eq!(cache.len(), 1);

    // `drain_all` empties the cache.
    let drained = cache.drain_all();
    assert_eq!(drained, vec!["d"]);
    assert!(cache.is_empty());
}

#[test]
fn test_staging_planning_damage_clamping_and_validation() {
    assert_eq!(quad_grid_dims(1, 1), (1, 1));
    assert_eq!(quad_grid_dims(128, 128), (1, 1));
    assert_eq!(quad_grid_dims(129, 129), (2, 2));
    assert_eq!(quad_grid_dims(3840, 2160), (30, 17));

    assert_eq!(align_staging_bytes(0), Some(0));
    assert_eq!(align_staging_bytes(4), Some(STAGING_ENTRY_ALIGN));
    assert_eq!(align_staging_bytes(32), Some(32));
    assert_eq!(align_staging_bytes(33), Some(64));
    assert_eq!(align_staging_bytes(u32::MAX), None);

    // 1x1 frame: 1 quad of 4 bytes -> aligned up to 32.
    assert_eq!(max_staging_bytes_for_frame(1, 1), Some(32));
    // 128x128 frame: 65536 bytes (already 32-byte aligned).
    assert_eq!(max_staging_bytes_for_frame(128, 128), Some(65_536));
    // 129x129 frame: 4 quads: 128*128*4 (65536), 1*128*4 (512), 128*1*4 (512), 1*1*4 (4->32).
    assert_eq!(
        max_staging_bytes_for_frame(129, 129),
        Some(65_536 + 512 + 512 + 32)
    );
    assert_eq!(max_staging_bytes_for_frame(0, 10), None);

    // Damage clamping.
    assert_eq!(clamp_damage_rects_for_gpu(&[], 300, 200), None);
    assert_eq!(
        clamp_damage_rects_for_gpu(&[Rectangle::new(-50, -50, 40, 40)], 300, 200),
        None
    );
    let clamped = clamp_damage_rects_for_gpu(
        &[
            Rectangle::new(-10, 5, 30, 20),
            Rectangle::new(290, 190, 50, 50),
            Rectangle::new(10, 10, 0, 5),
        ],
        300,
        200,
    )
    .unwrap();
    assert_eq!(
        clamped,
        vec![
            DamageRectGpu {
                x0: 0,
                y0: 5,
                x1: 20,
                y1: 25,
            },
            DamageRectGpu {
                x0: 290,
                y0: 190,
                x1: 300,
                y1: 200,
            },
        ]
    );
    let too_many = vec![Rectangle::new(0, 0, 1, 1); MAX_DAMAGE_RECTS + 1];
    assert_eq!(clamp_damage_rects_for_gpu(&too_many, 300, 200), None);

    // DirtyQuadMeta validation & deterministic ordering (including 0-byte solid tiles).
    let m_solid = DirtyQuadMeta {
        quad_x: 1,
        quad_y: 0,
        min_x: 0,
        min_y: 0,
        max_x: 1,
        max_y: 1,
        staging_byte_offset: 0,
        staging_byte_len: 0,
        solid_px: u32::from_le_bytes([0x10, 0x20, 0x30, 0xFF]),
        flags: META_FLAG_IS_SOLID | META_FLAG_ALL_OPAQUE,
        quad_w: 2,
        quad_h: 128,
        hash0: 0,
        hash1: 0,
        hash2: 0,
        hash3: 0,
    };
    let m_first = DirtyQuadMeta {
        quad_x: 0,
        quad_y: 0,
        min_x: 5,
        min_y: 6,
        max_x: 5,
        max_y: 6,
        staging_byte_offset: 0,
        staging_byte_len: 4,
        solid_px: 0,
        flags: 0,
        quad_w: 128,
        quad_h: 128,
        hash0: 0,
        hash1: 0,
        hash2: 0,
        hash3: 0,
    };
    let patches = plan_dirty_quad_patches(&[m_solid, m_first], 130, 128, 32).unwrap();
    assert_eq!(patches.len(), 2);
    assert_eq!((patches[0].quad_x, patches[0].quad_y), (0, 0));
    assert_eq!(
        patches[0].rect,
        DmabufReadRect {
            x: 5,
            y: 6,
            w: 1,
            h: 1,
        }
    );
    assert_eq!(patches[0].solid_px, None);
    assert_eq!((patches[1].quad_x, patches[1].quad_y), (1, 0));
    assert_eq!(patches[1].staging_len, 0);
    assert_eq!(patches[1].solid_px, Some([0x10, 0x20, 0x30, 0xFF]));

    // Invalid metas are rejected cleanly.
    let mut bad = m_first;
    bad.quad_x = 99;
    assert!(validate_dirty_quad_meta(&bad, 130, 128, 64).is_err());

    let mut bad_size = m_first;
    bad_size.quad_w = 64;
    assert!(validate_dirty_quad_meta(&bad_size, 130, 128, 64).is_err());

    let mut bad_bbox = m_first;
    bad_bbox.min_x = 10;
    bad_bbox.max_x = 5;
    assert!(validate_dirty_quad_meta(&bad_bbox, 130, 128, 64).is_err());

    let mut bad_len = m_first;
    bad_len.staging_byte_len = 8;
    assert!(validate_dirty_quad_meta(&bad_len, 130, 128, 64).is_err());

    let mut bad_align = m_first;
    bad_align.staging_byte_offset = 2;
    assert!(validate_dirty_quad_meta(&bad_align, 130, 128, 64).is_err());

    let mut bad_oob = m_first;
    bad_oob.staging_byte_offset = 64;
    assert!(validate_dirty_quad_meta(&bad_oob, 130, 128, 64).is_err());

    // Solid metas must have staging_byte_len == 0 and staging_byte_offset == 0 (`20.6.A`).
    let mut bad_solid_len = m_solid;
    bad_solid_len.staging_byte_len = 16;
    assert!(validate_dirty_quad_meta(&bad_solid_len, 130, 128, 64).is_err());

    let mut bad_solid_off = m_solid;
    bad_solid_off.staging_byte_offset = 32;
    assert!(validate_dirty_quad_meta(&bad_solid_off, 130, 128, 64).is_err());
}

#[test]
fn test_matches_drm_device() {
    assert!(matches_drm_device(true, 226, 128, true, 226, 0, 226, 128));
    assert!(matches_drm_device(true, 226, 128, true, 226, 0, 226, 0));
    assert!(!matches_drm_device(true, 226, 129, true, 226, 1, 226, 128));
    assert!(!matches_drm_device(
        false, 226, 128, false, 226, 0, 226, 128
    ));
    assert!(matches_drm_device(false, 0, 0, true, 226, 0, 226, 0));
}

#[test]
fn test_select_compute_queue_family_intel_vs_non_intel() {
    let q = |flags: vk::QueueFlags, count: u32| vk::QueueFamilyProperties {
        queue_flags: flags,
        queue_count: count,
        timestamp_valid_bits: 0,
        min_image_transfer_granularity: vk::Extent3D::default(),
    };
    let families = [
        q(vk::QueueFlags::TRANSFER, 1),
        q(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE, 1),
        q(vk::QueueFlags::COMPUTE, 1),
    ];

    // Non-Intel (AMD 0x1002, NVIDIA 0x10de) prefers dedicated compute-only (index 2).
    assert_eq!(select_compute_queue_family(&families, 0x1002), Some(2));
    assert_eq!(select_compute_queue_family(&families, 0x10DE), Some(2));

    // Intel (0x8086) prefers universal GRAPHICS | COMPUTE (index 1, `G10`).
    assert_eq!(
        select_compute_queue_family(&families, INTEL_VENDOR_ID),
        Some(1)
    );

    // Intel still falls back to compute-only if no graphics+compute queue exists.
    let compute_only = [q(vk::QueueFlags::COMPUTE, 1)];
    assert_eq!(
        select_compute_queue_family(&compute_only, INTEL_VENDOR_ID),
        Some(0)
    );

    // Zero-count queues are skipped.
    let empty_queues = [q(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE, 0)];
    assert_eq!(select_compute_queue_family(&empty_queues, 0x1002), None);
}

#[test]
fn test_should_skip_mesa_venus_driver_policy() {
    // Auto/On mode skips virtualized `MESA_VENUS`; `--dmabuf=vulkan` allows it (`W6`).
    assert!(should_skip_driver(vk::DriverId::MESA_VENUS, false));
    assert!(!should_skip_driver(vk::DriverId::MESA_VENUS, true));
    assert!(!should_skip_driver(vk::DriverId::MESA_RADV, false));
    assert!(!should_skip_driver(
        vk::DriverId::INTEL_OPEN_SOURCE_MESA,
        false
    ));
    assert!(!should_skip_driver(vk::DriverId::NVIDIA_PROPRIETARY, false));
}

#[test]
fn test_supports_high_global_priority_query() {
    let mut with_high = vk::QueueFamilyGlobalPriorityPropertiesKHR {
        priority_count: 3,
        ..Default::default()
    };
    with_high.priorities[0] = vk::QueueGlobalPriorityKHR::LOW;
    with_high.priorities[1] = vk::QueueGlobalPriorityKHR::MEDIUM;
    with_high.priorities[2] = vk::QueueGlobalPriorityKHR::HIGH;
    assert!(supports_high_global_priority(&with_high));

    let mut medium_only = vk::QueueFamilyGlobalPriorityPropertiesKHR {
        priority_count: 1,
        ..Default::default()
    };
    medium_only.priorities[0] = vk::QueueGlobalPriorityKHR::MEDIUM;
    // Trailing entry beyond `priority_count` must be ignored.
    medium_only.priorities[1] = vk::QueueGlobalPriorityKHR::HIGH;
    assert!(!supports_high_global_priority(&medium_only));
}

#[test]
fn test_vk_format_for_fourcc_8bit_and_10bit_allowlist() {
    assert_eq!(
        vk_format_for_fourcc(Fourcc::Argb8888),
        Some(VkFourccInfo {
            vk_format: vk::Format::B8G8R8A8_UNORM,
            has_alpha: true,
            is_10bit: false,
            is_fp16: false,
            is_nv12: false,
        })
    );
    assert_eq!(
        vk_format_for_fourcc(Fourcc::Xrgb8888),
        Some(VkFourccInfo {
            vk_format: vk::Format::B8G8R8A8_UNORM,
            has_alpha: false,
            is_10bit: false,
            is_fp16: false,
            is_nv12: false,
        })
    );
    assert_eq!(
        vk_format_for_fourcc(Fourcc::Abgr8888),
        Some(VkFourccInfo {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            has_alpha: true,
            is_10bit: false,
            is_fp16: false,
            is_nv12: false,
        })
    );
    assert_eq!(
        vk_format_for_fourcc(Fourcc::Xbgr8888),
        Some(VkFourccInfo {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            has_alpha: false,
            is_10bit: false,
            is_fp16: false,
            is_nv12: false,
        })
    );
    assert_eq!(
        vk_format_for_fourcc(Fourcc::Argb2101010),
        Some(VkFourccInfo {
            vk_format: vk::Format::A2R10G10B10_UNORM_PACK32,
            has_alpha: true,
            is_10bit: true,
            is_fp16: false,
            is_nv12: false,
        })
    );
    assert_eq!(
        vk_format_for_fourcc(Fourcc::Xrgb2101010),
        Some(VkFourccInfo {
            vk_format: vk::Format::A2R10G10B10_UNORM_PACK32,
            has_alpha: false,
            is_10bit: true,
            is_fp16: false,
            is_nv12: false,
        })
    );
    assert_eq!(
        vk_format_for_fourcc(Fourcc::Abgr2101010),
        Some(VkFourccInfo {
            vk_format: vk::Format::A2B10G10R10_UNORM_PACK32,
            has_alpha: true,
            is_10bit: true,
            is_fp16: false,
            is_nv12: false,
        })
    );
    assert_eq!(
        vk_format_for_fourcc(Fourcc::Xbgr2101010),
        Some(VkFourccInfo {
            vk_format: vk::Format::A2B10G10R10_UNORM_PACK32,
            has_alpha: false,
            is_10bit: true,
            is_fp16: false,
            is_nv12: false,
        })
    );
    assert_eq!(
        vk_format_for_fourcc(Fourcc::Abgr16161616f),
        Some(VkFourccInfo {
            vk_format: vk::Format::R16G16B16A16_SFLOAT,
            has_alpha: true,
            is_10bit: false,
            is_fp16: true,
            is_nv12: false,
        })
    );
    assert_eq!(
        vk_format_for_fourcc(Fourcc::Xbgr16161616f),
        Some(VkFourccInfo {
            vk_format: vk::Format::R16G16B16A16_SFLOAT,
            has_alpha: false,
            is_10bit: false,
            is_fp16: true,
            is_nv12: false,
        })
    );
    assert_eq!(
        vk_format_for_fourcc(Fourcc::Nv12),
        Some(VkFourccInfo {
            vk_format: vk::Format::G8_B8R8_2PLANE_420_UNORM,
            has_alpha: false,
            is_10bit: false,
            is_fp16: false,
            is_nv12: true,
        })
    );

    // P010, R8, RG88 remain explicitly excluded.
    for excluded in [Fourcc::P010, Fourcc::R8, Fourcc::Rg88] {
        assert_eq!(vk_format_for_fourcc(excluded), None);
    }
}

#[test]
fn test_filter_vulkan_dmabuf_formats_allowlist() {
    let raw: FormatSet = [
        Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::Linear,
        },
        Format {
            code: Fourcc::Xrgb2101010,
            modifier: Modifier::Linear,
        },
        Format {
            code: Fourcc::Xrgb2101010,
            modifier: Modifier::Invalid,
        },
        Format {
            code: Fourcc::Abgr16161616f,
            modifier: Modifier::Linear,
        },
        Format {
            code: Fourcc::Xbgr16161616f,
            modifier: Modifier::Invalid,
        },
        Format {
            code: Fourcc::P010,
            modifier: Modifier::Linear,
        },
        Format {
            code: Fourcc::R8,
            modifier: Modifier::Linear,
        },
        Format {
            code: Fourcc::Rg88,
            modifier: Modifier::Linear,
        },
    ]
    .into_iter()
    .collect();

    // Only allow `Linear` modifier for 10-bit and FP16 on Vulkan (`CM5`).
    let filtered =
        filter_vulkan_dmabuf_formats(&raw, |_fourcc, modifier| modifier == Modifier::Linear);
    assert!(filtered.contains(&Format {
        code: Fourcc::Argb8888,
        modifier: Modifier::Linear,
    }));
    assert!(filtered.contains(&Format {
        code: Fourcc::Xrgb2101010,
        modifier: Modifier::Linear,
    }));
    assert!(!filtered.contains(&Format {
        code: Fourcc::Xrgb2101010,
        modifier: Modifier::Invalid,
    }));
    assert!(filtered.contains(&Format {
        code: Fourcc::Abgr16161616f,
        modifier: Modifier::Linear,
    }));
    assert!(!filtered.contains(&Format {
        code: Fourcc::Xbgr16161616f,
        modifier: Modifier::Invalid,
    }));
    assert!(!filtered.contains(&Format {
        code: Fourcc::P010,
        modifier: Modifier::Linear,
    }));
    assert!(!filtered.contains(&Format {
        code: Fourcc::R8,
        modifier: Modifier::Linear,
    }));
    assert!(!filtered.contains(&Format {
        code: Fourcc::Rg88,
        modifier: Modifier::Linear,
    }));
}

#[test]
fn test_validate_dmabuf_plane_count_and_extent_guards() {
    // `W1`: num_planes == 0 and num_planes > 4 must fail cleanly before indexing.
    assert!(validate_dmabuf_plane_count(0, 0).is_err());
    assert!(validate_dmabuf_plane_count(5, 5).is_err());
    assert!(validate_dmabuf_plane_count(2, 1).is_err());
    assert!(validate_dmabuf_plane_count(1, 1).is_ok());
    assert!(validate_dmabuf_plane_count(4, 4).is_ok());

    // `W3`: extent exceeding queried `maxExtent` must fail cleanly.
    let max_ext = vk::Extent3D {
        width: 4096,
        height: 4096,
        depth: 1,
    };
    assert!(validate_dmabuf_extent(0, 100, max_ext).is_err());
    assert!(validate_dmabuf_extent(100, 0, max_ext).is_err());
    assert!(validate_dmabuf_extent(4097, 100, max_ext).is_err());
    assert!(validate_dmabuf_extent(100, 4097, max_ext).is_err());
    assert!(validate_dmabuf_extent(3840, 2160, max_ext).is_ok());
    assert!(validate_dmabuf_extent(4096, 4096, max_ext).is_ok());
}

#[test]
fn test_select_staging_memory_type_preference_order() {
    let mt = |flags: vk::MemoryPropertyFlags| vk::MemoryType {
        property_flags: flags,
        heap_index: 0,
    };

    let all_types = [
        mt(vk::MemoryPropertyFlags::DEVICE_LOCAL),
        mt(vk::MemoryPropertyFlags::HOST_VISIBLE),
        mt(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT),
        mt(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED),
        mt(vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED),
    ];

    assert_eq!(
        select_staging_memory_type(0b11111, &all_types),
        Some(StagingMemoryChoice {
            type_index: 4,
            is_cached: true,
            is_coherent: true,
        })
    );
    assert_eq!(
        select_staging_memory_type(0b01111, &all_types),
        Some(StagingMemoryChoice {
            type_index: 3,
            is_cached: true,
            is_coherent: false,
        })
    );
    assert_eq!(
        select_staging_memory_type(0b00111, &all_types),
        Some(StagingMemoryChoice {
            type_index: 2,
            is_cached: false,
            is_coherent: true,
        })
    );
    assert_eq!(
        select_staging_memory_type(0b00011, &all_types),
        Some(StagingMemoryChoice {
            type_index: 1,
            is_cached: false,
            is_coherent: false,
        })
    );
    assert_eq!(select_staging_memory_type(0b00001, &all_types), None);
    assert_eq!(select_staging_memory_type(0, &all_types), None);
}

#[test]
fn test_wc_streaming_reader_parity_and_alignment() {
    let lengths = [
        0usize, 1, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255, 513, 4097,
    ];
    let max_len = *lengths.last().unwrap() + 64;
    let src_backing: Vec<u8> = (0..max_len)
        .map(|i| (i.wrapping_mul(37) ^ (i >> 3)).wrapping_add(0x5A) as u8)
        .collect();

    for &len in &lengths {
        let offsets: &[usize] = if len <= 129 {
            &[0, 1, 3, 7, 15, 16, 17, 23, 31, 32]
        } else {
            &[0, 1, 15, 16, 31, 32]
        };
        for &src_off in offsets {
            let src = &src_backing[src_off..src_off + len];
            let mut dst_scalar = vec![0xAAu8; len];
            let mut dst_auto = vec![0xBBu8; len];
            let mut dst_wb = vec![0xCCu8; len];
            let mut dst_wc = vec![0xDDu8; len];

            copy_from_wc_staging_scalar(src, &mut dst_scalar);
            copy_from_wc_staging(src, &mut dst_auto);
            read_staging_bytes(src, &mut dst_wb, true);
            read_staging_bytes(src, &mut dst_wc, false);

            assert_eq!(dst_scalar, src);
            assert_eq!(dst_auto, src);
            assert_eq!(dst_wb, src);
            assert_eq!(dst_wc, src);

            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("sse4.1") {
                    let mut dst_sse = vec![0xEEu8; len];
                    // SAFETY: `std::is_x86_feature_detected!("sse4.1")` just returned true.
                    unsafe {
                        crate::server::vulkan::wc_read::copy_from_wc_staging_sse41(
                            src,
                            &mut dst_sse,
                        );
                    }
                    assert_eq!(dst_sse, src);
                }
                if std::is_x86_feature_detected!("avx2") {
                    let mut dst_avx = vec![0xFFu8; len];
                    // SAFETY: `std::is_x86_feature_detected!("avx2")` just returned true.
                    unsafe {
                        crate::server::vulkan::wc_read::copy_from_wc_staging_avx2(
                            src,
                            &mut dst_avx,
                        );
                    }
                    assert_eq!(dst_avx, src);
                }
            }
        }
    }
}

#[test]
fn test_dmabuf_cpu_backing_apply_vulkan_patches_and_solid_zero_staging() {
    let meta = make_metadata(8, 6, BufferFormat::Argb8888);
    let full_pixels = make_gradient_bgra(8, 6, 1, 0xFF);
    let full_frame = VulkanDirtyFrame {
        copy_rect: None,
        motion: VulkanMotionSummary::default(),
        patches: vec![VulkanDirtyPatch {
            quad_x: 0,
            quad_y: 0,
            quad_w: 8,
            quad_h: 6,
            rect: DmabufReadRect::full(8, 6),
            staging_offset: 0,
            staging_len: full_pixels.len(),
            solid_px: None,
            all_opaque: true,
            gpu_hash: None,
            cache_hit: false,
        }],
        packed_pixels: full_pixels.clone(),
    };
    let mut backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &full_frame).unwrap();
    assert_eq!(backing.pixels(), full_pixels.as_slice());

    // Partial coverage on fresh full-frame construction must fail loudly.
    let partial_frame = VulkanDirtyFrame {
        copy_rect: None,
        motion: VulkanMotionSummary::default(),
        patches: vec![VulkanDirtyPatch {
            quad_x: 0,
            quad_y: 0,
            quad_w: 8,
            quad_h: 6,
            rect: DmabufReadRect {
                x: 2,
                y: 1,
                w: 3,
                h: 2,
            },
            staging_offset: 0,
            staging_len: 3 * 2 * 4,
            solid_px: None,
            all_opaque: true,
            gpu_hash: None,
            cache_hit: false,
        }],
        packed_pixels: vec![0x77u8; 3 * 2 * 4],
    };
    assert!(DmabufCpuBacking::new_from_vulkan_patches(meta, &partial_frame).is_err());

    // Applying a partial patch into an existing matching backing splices only
    // those pixels and returns the exact tight rectangle.
    let rects = backing
        .apply_vulkan_patches(meta, &partial_frame, None)
        .unwrap()
        .expect("matching metadata must return tight rects");
    assert_eq!(rects, vec![Rectangle::new(2, 1, 3, 2)]);
    let mut expected = full_pixels;
    for y in 1..3 {
        for x in 2..5 {
            set_pixel(&mut expected, 8, x, y, [0x77, 0x77, 0x77, 0x77]);
        }
    }
    assert_eq!(backing.pixels(), expected.as_slice());

    // Solid full-frame patch with 0 staging bytes (`20.6.A`) + Xrgb8888 alpha normalization.
    let resized_meta = make_metadata(4, 4, BufferFormat::Xrgb8888);
    let solid_frame = VulkanDirtyFrame {
        copy_rect: None,
        motion: VulkanMotionSummary::default(),
        patches: vec![VulkanDirtyPatch {
            quad_x: 0,
            quad_y: 0,
            quad_w: 4,
            quad_h: 4,
            rect: DmabufReadRect::full(4, 4),
            staging_offset: 0,
            staging_len: 0,
            solid_px: Some([0x12, 0x34, 0x56, 0x00]),
            all_opaque: true,
            gpu_hash: None,
            cache_hit: false,
        }],
        packed_pixels: Vec::new(),
    };
    assert_eq!(
        backing
            .apply_vulkan_patches(resized_meta, &solid_frame, None)
            .unwrap(),
        None
    );
    assert_eq!(backing.metadata(), resized_meta);
    let expected_solid: Vec<u8> = [0x12u8, 0x34, 0x56, 0xFF].repeat(16);
    assert_eq!(backing.pixels(), expected_solid.as_slice());
}

#[test]
fn test_cpu_scan_reference_branchless_solid_and_alpha() {
    let solid_a = [0x11u8, 0x22, 0x33, 0x10].repeat(16 * 16);
    let solid_b = [0x11u8, 0x22, 0x33, 0x99].repeat(16 * 16);
    // Under Xrgb8888 (has_alpha = false), byte 3 is canonicalized to 0xFF.
    let ra_xrgb = scan_quad_cpu_reference(&solid_a, 16, 16, 0, 0, false);
    let rb_xrgb = scan_quad_cpu_reference(&solid_b, 16, 16, 0, 0, false);
    assert_eq!(ra_xrgb, rb_xrgb);
    assert_eq!(ra_xrgb.solid_px, Some([0x11, 0x22, 0x33, 0xFF]));
    assert!(ra_xrgb.all_opaque);

    // Under Argb8888 (has_alpha = true), alpha is preserved.
    let ra_argb = scan_quad_cpu_reference(&solid_a, 16, 16, 0, 0, true);
    assert_eq!(ra_argb.solid_px, Some([0x11, 0x22, 0x33, 0x10]));
    assert!(!ra_argb.all_opaque);

    // Perturbing one pixel breaks solidity.
    let mut mixed = solid_a;
    mixed[0] ^= 1;
    let r_mixed = scan_quad_cpu_reference(&mixed, 16, 16, 0, 0, false);
    assert_eq!(r_mixed.solid_px, None);
    assert!(r_mixed.all_opaque);
}

// ---------------------------------------------------------------------------
// Live Mesa Lavapipe Vulkan 1.2 compute end-to-end tests (with Khronos
// validation + Synchronization Validation)
// ---------------------------------------------------------------------------

#[cfg(not(miri))]
#[test]
fn test_lavapipe_validation_and_syncval_active() {
    let Some(engine) = try_lavapipe_engine() else {
        return;
    };
    assert!(
        engine.context().validation_enabled(),
        "VK_LAYER_KHRONOS_validation must be active on Lavapipe test runs"
    );
    assert!(
        engine.context().sync_validation_enabled(),
        "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT must be active"
    );
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_clean_frame_zero_dirty_and_zero_staging_bytes() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(100);
    let (w, h) = (256u32, 256u32);
    let meta = make_metadata(w, h, BufferFormat::Argb8888);
    let frame1 = make_gradient_bgra(w, h, 7, 0xFF);

    let out1 = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap();
    let VulkanFrameOutcome::Dirty(dirty1) = out1 else {
        panic!("first frame must be Dirty");
    };
    assert_eq!(dirty1.patches.len(), 4);
    let backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &dirty1).unwrap();
    assert_eq!(backing.pixels(), frame1.as_slice());

    // Second identical frame: `diff_and_scan.comp` writes `group_count_x = 0`,
    // `vkCmdDispatchIndirect` dispatches 0 workgroups, 0 pixel bytes copied.
    let out2 = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap();
    assert_eq!(out2, VulkanFrameOutcome::Unchanged);
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_single_pixel_edit_and_tight_bbox() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(101);
    let (w, h) = (300u32, 200u32);
    let meta = make_metadata(w, h, BufferFormat::Argb8888);
    let frame1 = make_gradient_bgra(w, h, 11, 0xFF);

    let VulkanFrameOutcome::Dirty(dirty1) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("first frame must be Dirty");
    };
    let mut backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &dirty1).unwrap();
    assert_eq!(backing.pixels(), frame1.as_slice());

    let mut frame2 = frame1;
    let edited_px = [0xDE, 0xAD, 0xBE, 0x7F];
    set_pixel(&mut frame2, w, 145, 130, edited_px);

    let VulkanFrameOutcome::Dirty(dirty2) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame2,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("single-pixel edit must be Dirty");
    };
    assert_eq!(dirty2.patches.len(), 1);
    let p = dirty2.patches[0];
    assert_eq!((p.quad_x, p.quad_y), (1, 1));
    assert_eq!((p.quad_w, p.quad_h), (128, 72));
    assert_eq!(
        p.rect,
        DmabufReadRect {
            x: 145,
            y: 130,
            w: 1,
            h: 1,
        }
    );
    assert_eq!(p.staging_len, 4);
    assert_eq!(
        &dirty2.packed_pixels[p.staging_offset..p.staging_offset + 4],
        &edited_px
    );
    assert_eq!(p.solid_px, None);
    assert!(!p.all_opaque);
    let expected_ref = scan_quad_cpu_reference(&frame2, w, h, 1, 1, true);
    assert_eq!(p.solid_px, expected_ref.solid_px);
    assert_eq!(p.all_opaque, expected_ref.all_opaque);

    let tight_rects = backing
        .apply_vulkan_patches(meta, &dirty2, None)
        .unwrap()
        .unwrap();
    assert_eq!(tight_rects, vec![Rectangle::new(145, 130, 1, 1)]);
    assert_eq!(backing.pixels(), frame2.as_slice());
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_alpha_edit_xrgb_ignored_vs_argb_dirty() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let (w, h) = (128u32, 128u32);

    // 1. `Xrgb8888`: alpha-only edit MUST be ignored (0 dirty quads), and
    //    packed pixels force byte 3 = 0xFF.
    let sid_xrgb = WlSurfaceId(102);
    let frame1_xrgb = make_gradient_bgra(w, h, 21, 0x11);
    let frame2_xrgb = make_gradient_bgra(w, h, 21, 0x77);
    let VulkanFrameOutcome::Dirty(d1) = engine
        .process_cpu_pixels_for_test(
            sid_xrgb,
            1,
            w,
            h,
            &frame1_xrgb,
            false,
            BufferFormat::Xrgb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("first Xrgb8888 frame must be Dirty");
    };
    assert_eq!(d1.patches.len(), 1);
    assert!(d1.patches[0].all_opaque);
    let expected_opaque = force_opaque_bgra_copy(&frame1_xrgb);
    let backing_xrgb =
        DmabufCpuBacking::new_from_vulkan_patches(make_metadata(w, h, BufferFormat::Xrgb8888), &d1)
            .unwrap();
    assert_eq!(backing_xrgb.pixels(), expected_opaque.as_slice());

    let out2_xrgb = engine
        .process_cpu_pixels_for_test(
            sid_xrgb,
            1,
            w,
            h,
            &frame2_xrgb,
            false,
            BufferFormat::Xrgb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap();
    assert_eq!(
        out2_xrgb,
        VulkanFrameOutcome::Unchanged,
        "alpha-only change under Xrgb8888 must produce 0 dirty quadrants"
    );

    // 2. `Argb8888`: single-pixel alpha-only edit MUST be dirty with exact 1x1 bbox.
    let sid_argb = WlSurfaceId(103);
    let frame1_argb = make_gradient_bgra(w, h, 21, 0x11);
    let mut frame2_argb = frame1_argb.clone();
    let off = ((60 * w + 50) * 4) as usize;
    frame2_argb[off + 3] = 0x77;

    let _ = engine
        .process_cpu_pixels_for_test(
            sid_argb,
            1,
            w,
            h,
            &frame1_argb,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap();
    let VulkanFrameOutcome::Dirty(d2) = engine
        .process_cpu_pixels_for_test(
            sid_argb,
            1,
            w,
            h,
            &frame2_argb,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("alpha-only edit under Argb8888 must be Dirty");
    };
    assert_eq!(d2.patches.len(), 1);
    assert_eq!(
        d2.patches[0].rect,
        DmabufReadRect {
            x: 50,
            y: 60,
            w: 1,
            h: 1,
        }
    );
    assert_eq!(
        &d2.packed_pixels[d2.patches[0].staging_offset..d2.patches[0].staging_offset + 4],
        &frame2_argb[off..off + 4]
    );
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_multi_quad_partial_edits_and_damage_rects() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(104);
    let (w, h) = (640u32, 360u32);
    let meta = make_metadata(w, h, BufferFormat::Argb8888);
    let frame1 = make_gradient_bgra(w, h, 31, 0xFF);

    let VulkanFrameOutcome::Dirty(d1) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("frame1 must be Dirty");
    };
    assert_eq!(d1.patches.len(), 15);
    let mut backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &d1).unwrap();
    assert_eq!(backing.pixels(), frame1.as_slice());

    // Edit small boxes in quad (0, 0) and clipped bottom-right quad (4, 2).
    let mut frame2 = frame1;
    for y in 10..15 {
        for x in 20..28 {
            set_pixel(&mut frame2, w, x, y, [1, 2, 3, 0xFF]);
        }
    }
    for y in 350..360 {
        for x in 630..640 {
            set_pixel(&mut frame2, w, x, y, [4, 5, 6, 0xE0]);
        }
    }

    let VulkanFrameOutcome::Dirty(d2) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame2,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("frame2 must be Dirty");
    };
    assert_eq!(d2.patches.len(), 2);
    assert_eq!(
        d2.patches[0].rect,
        DmabufReadRect {
            x: 20,
            y: 10,
            w: 8,
            h: 5,
        }
    );
    assert_eq!(
        d2.patches[1].rect,
        DmabufReadRect {
            x: 630,
            y: 350,
            w: 10,
            h: 10,
        }
    );
    backing.apply_vulkan_patches(meta, &d2, None).unwrap();
    assert_eq!(backing.pixels(), frame2.as_slice());

    // Edit quads (1, 0) and (3, 1), but pass a damage rect covering ONLY quad (1, 0).
    let mut frame3 = frame2;
    set_pixel(&mut frame3, w, 140, 12, [0xAA, 0xBB, 0xCC, 0xFF]);
    set_pixel(&mut frame3, w, 400, 150, [0x11, 0x22, 0x33, 0xFF]);
    let dmg_only_q10 = [Rectangle::new(128, 0, 128, 128)];

    let VulkanFrameOutcome::Dirty(d3a) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame3,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            Some(&dmg_only_q10),
            None,
        )
        .unwrap()
    else {
        panic!("frame3a must be Dirty");
    };
    assert_eq!(d3a.patches.len(), 1);
    assert_eq!((d3a.patches[0].quad_x, d3a.patches[0].quad_y), (1, 0));
    backing.apply_vulkan_patches(meta, &d3a, None).unwrap();

    // Resubmitting frame3 with full scan (`damage_rects = None`) detects quad
    // (3, 1) because its VRAM shadow was untouched while undamaged.
    let VulkanFrameOutcome::Dirty(d3b) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame3,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("frame3b must detect previously-undamaged quad (3, 1)");
    };
    assert_eq!(d3b.patches.len(), 1);
    assert_eq!((d3b.patches[0].quad_x, d3b.patches[0].quad_y), (3, 1));
    backing.apply_vulkan_patches(meta, &d3b, None).unwrap();
    assert_eq!(backing.pixels(), frame3.as_slice());
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_clipped_non_128_multiple_dimensions() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let dims = [(1u32, 1u32), (17, 19), (129, 129), (300, 200), (640, 360)];

    for (idx, &(w, h)) in dims.iter().enumerate() {
        let sid = WlSurfaceId(200 + idx as u64);
        let meta = make_metadata(w, h, BufferFormat::Argb8888);
        let frame1 = make_gradient_bgra(w, h, 40 + idx as u8, 0xFF);

        let VulkanFrameOutcome::Dirty(d1) = engine
            .process_cpu_pixels_for_test(
                sid,
                1,
                w,
                h,
                &frame1,
                false,
                BufferFormat::Argb8888,
                false,
                true,
                None,
                None,
            )
            .unwrap()
        else {
            panic!("frame1 ({w}x{h}) must be Dirty");
        };
        let (cols, rows) = quad_grid_dims(w, h);
        assert_eq!(d1.patches.len(), (cols * rows) as usize);
        for patch in &d1.patches {
            let expected = scan_quad_cpu_reference(&frame1, w, h, patch.quad_x, patch.quad_y, true);
            assert_eq!(patch.solid_px, expected.solid_px);
            assert_eq!(patch.all_opaque, expected.all_opaque);
        }
        let mut backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &d1).unwrap();
        assert_eq!(backing.pixels(), frame1.as_slice());

        // Identical frame -> Unchanged.
        let out2 = engine
            .process_cpu_pixels_for_test(
                sid,
                1,
                w,
                h,
                &frame1,
                false,
                BufferFormat::Argb8888,
                false,
                false,
                None,
                None,
            )
            .unwrap();
        assert_eq!(out2, VulkanFrameOutcome::Unchanged);

        // Edit bottom-right corner pixel `(w - 1, h - 1)`.
        let mut frame3 = frame1;
        let corner = [0x99, 0x88, 0x77, 0x66];
        set_pixel(&mut frame3, w, w - 1, h - 1, corner);
        let VulkanFrameOutcome::Dirty(d3) = engine
            .process_cpu_pixels_for_test(
                sid,
                1,
                w,
                h,
                &frame3,
                false,
                BufferFormat::Argb8888,
                false,
                false,
                None,
                None,
            )
            .unwrap()
        else {
            panic!("corner edit ({w}x{h}) must be Dirty");
        };
        assert_eq!(d3.patches.len(), 1);
        assert_eq!(
            d3.patches[0].rect,
            DmabufReadRect {
                x: (w - 1) as i32,
                y: (h - 1) as i32,
                w: 1,
                h: 1,
            }
        );
        backing.apply_vulkan_patches(meta, &d3, None).unwrap();
        assert_eq!(backing.pixels(), frame3.as_slice());
    }
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_solid_opaque_and_translucent_tiles_zero_staging_bytes() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(300);
    let (w, h) = (QUAD_W * 2, QUAD_H);
    let meta = make_metadata(w, h, BufferFormat::Argb8888);
    let opaque_color = [0x10, 0x20, 0x30, 0xFF];
    let translucent_color = [0x40, 0x50, 0x60, 0x80];
    let mut frame1 = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let color = if x < QUAD_W {
                opaque_color
            } else {
                translucent_color
            };
            set_pixel(&mut frame1, w, x, y, color);
        }
    }

    let VulkanFrameOutcome::Dirty(d1) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("solid frame1 must be Dirty");
    };
    assert_eq!(d1.patches.len(), 2);
    // `20.6.A`: solid quadrants emit 0 staging bytes!
    assert!(
        d1.packed_pixels.is_empty(),
        "all-solid frame must transfer 0 staging pixel bytes (got {})",
        d1.packed_pixels.len()
    );
    assert_eq!(d1.patches[0].staging_len, 0);
    assert_eq!(d1.patches[0].solid_px, Some(opaque_color));
    assert!(d1.patches[0].all_opaque);
    assert_eq!(d1.patches[1].staging_len, 0);
    assert_eq!(d1.patches[1].solid_px, Some(translucent_color));
    assert!(!d1.patches[1].all_opaque);

    let mut backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &d1).unwrap();
    assert_eq!(backing.pixels(), frame1.as_slice());

    // Perturb 1 pixel in quad (0, 0) -> no longer solid, emits 4 staging bytes.
    let mut frame2 = frame1;
    set_pixel(&mut frame2, w, 64, 64, [0x11, 0x20, 0x30, 0xFF]);
    let VulkanFrameOutcome::Dirty(d2) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame2,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("perturbed solid frame2 must be Dirty");
    };
    assert_eq!(d2.patches.len(), 1);
    assert_eq!(d2.patches[0].solid_px, None);
    assert_eq!(d2.patches[0].staging_len, 4);
    assert!(d2.patches[0].all_opaque);
    backing.apply_vulkan_patches(meta, &d2, None).unwrap();
    assert_eq!(backing.pixels(), frame2.as_slice());

    // Restore that pixel back to `opaque_color` -> quad becomes solid again with 0 staging bytes!
    let mut frame3 = frame2;
    set_pixel(&mut frame3, w, 64, 64, opaque_color);
    let VulkanFrameOutcome::Dirty(d3) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame3,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("restored solid frame3 must be Dirty");
    };
    assert_eq!(d3.patches.len(), 1);
    assert_eq!(d3.patches[0].solid_px, Some(opaque_color));
    assert_eq!(d3.patches[0].staging_len, 0);
    assert!(d3.packed_pixels.is_empty());
    backing.apply_vulkan_patches(meta, &d3, None).unwrap();
    assert_eq!(backing.pixels(), frame3.as_slice());
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_shadow_persistence_resize_destroy_y_invert_and_rgba() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(400);

    // 1. Multi-frame persistence + resize shadow recreation.
    let f1 = make_gradient_bgra(200, 150, 1, 0xFF);
    let _ = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            200,
            150,
            &f1,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap();
    assert_eq!(engine.shadow_count(), 1);

    let mut f2 = f1;
    set_pixel(&mut f2, 200, 5, 5, [1, 2, 3, 0xFF]);
    let VulkanFrameOutcome::Dirty(d2) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            200,
            150,
            &f2,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("f2 must be Dirty");
    };
    assert_eq!(d2.patches.len(), 1);

    // Resize from 200x150 -> 300x220: even with `force_full = false`, shadow
    // recreation forces a full scan covering all pixels.
    let f3 = make_gradient_bgra(300, 220, 5, 0xFF);
    let meta3 = make_metadata(300, 220, BufferFormat::Argb8888);
    let VulkanFrameOutcome::Dirty(d3) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            300,
            220,
            &f3,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("resized f3 must be Dirty");
    };
    let backing3 = DmabufCpuBacking::new_from_vulkan_patches(meta3, &d3).unwrap();
    assert_eq!(backing3.pixels(), f3.as_slice());

    // Destroy surface frees its VRAM shadow; repeated destroy is a no-op (`W6`).
    engine.destroy_surface(sid);
    assert_eq!(engine.shadow_count(), 0);
    assert_eq!(engine.destroy_surface_count(), 1);
    engine.destroy_surface(sid);
    assert_eq!(engine.destroy_surface_count(), 1);

    // 2. Y-inverted + RGBA source (`R8G8B8A8_UNORM`) swizzle parity.
    let sid2 = WlSurfaceId(401);
    let (w, h) = (130u32, 70u32);
    let expected_bgra = make_gradient_bgra(w, h, 9, 0xCC);
    let mut rgba_y_flipped = vec![0u8; expected_bgra.len()];
    for y in 0..h {
        let src_y = h - 1 - y;
        for x in 0..w {
            let dst_off = ((y * w + x) * 4) as usize;
            let src_off = ((src_y * w + x) * 4) as usize;
            // Source is RGBA (`[R, G, B, A]`) while `expected_bgra` is `[B, G, R, A]`.
            rgba_y_flipped[dst_off] = expected_bgra[src_off + 2];
            rgba_y_flipped[dst_off + 1] = expected_bgra[src_off + 1];
            rgba_y_flipped[dst_off + 2] = expected_bgra[src_off];
            rgba_y_flipped[dst_off + 3] = expected_bgra[src_off + 3];
        }
    }
    let VulkanFrameOutcome::Dirty(d_rgba) = engine
        .process_cpu_pixels_for_test(
            sid2,
            1,
            w,
            h,
            &rgba_y_flipped,
            true,
            BufferFormat::Argb8888,
            true,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("RGBA Y-inverted frame must be Dirty");
    };
    let backing_rgba = DmabufCpuBacking::new_from_vulkan_patches(
        make_metadata(w, h, BufferFormat::Argb8888),
        &d_rgba,
    )
    .unwrap();
    assert_eq!(backing_rgba.pixels(), expected_bgra.as_slice());
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_compacted_readback_cached_and_wc_reader_parity() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let (w, h) = (270u32, 150u32);
    let meta = make_metadata(w, h, BufferFormat::Argb8888);
    let frame1 = make_gradient_bgra(w, h, 55, 0xFF);
    let mut frame2 = frame1.clone();
    for y in 2..19 {
        for x in 3..24 {
            set_pixel(&mut frame2, w, x, y, [0x12, 0x34, 0x56, 0xFE]);
        }
    }
    for y in 130..149 {
        for x in 256..270 {
            set_pixel(&mut frame2, w, x, y, [0x9A, 0xBC, 0xDE, 0x80]);
        }
    }

    let sid_wb = WlSurfaceId(500);
    let sid_wc = WlSurfaceId(501);

    let VulkanFrameOutcome::Dirty(wb1) = engine
        .process_cpu_pixels_for_test(
            sid_wb,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            Some(true),
        )
        .unwrap()
    else {
        panic!("wb1 must be Dirty");
    };
    let VulkanFrameOutcome::Dirty(wc1) = engine
        .process_cpu_pixels_for_test(
            sid_wc,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            Some(false),
        )
        .unwrap()
    else {
        panic!("wc1 must be Dirty");
    };
    assert_eq!(wb1.patches.len(), wc1.patches.len());
    for (a, b) in wb1.patches.iter().zip(wc1.patches.iter()) {
        assert_eq!(
            (a.quad_x, a.quad_y, a.quad_w, a.quad_h),
            (b.quad_x, b.quad_y, b.quad_w, b.quad_h)
        );
        assert_eq!(a.rect, b.rect);
        assert_eq!(a.staging_len, b.staging_len);
        assert_eq!(a.solid_px, b.solid_px);
        assert_eq!(a.all_opaque, b.all_opaque);
        assert_eq!(
            &wb1.packed_pixels[a.staging_offset..a.staging_offset + a.staging_len],
            &wc1.packed_pixels[b.staging_offset..b.staging_offset + b.staging_len],
        );
    }

    let mut backing_wb = DmabufCpuBacking::new_from_vulkan_patches(meta, &wb1).unwrap();
    let mut backing_wc = DmabufCpuBacking::new_from_vulkan_patches(meta, &wc1).unwrap();

    let VulkanFrameOutcome::Dirty(wb2) = engine
        .process_cpu_pixels_for_test(
            sid_wb,
            1,
            w,
            h,
            &frame2,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            Some(true),
        )
        .unwrap()
    else {
        panic!("wb2 must be Dirty");
    };
    let VulkanFrameOutcome::Dirty(wc2) = engine
        .process_cpu_pixels_for_test(
            sid_wc,
            1,
            w,
            h,
            &frame2,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            Some(false),
        )
        .unwrap()
    else {
        panic!("wc2 must be Dirty");
    };
    assert_eq!(wb2.patches.len(), wc2.patches.len());
    for (a, b) in wb2.patches.iter().zip(wc2.patches.iter()) {
        assert_eq!(
            (a.quad_x, a.quad_y, a.quad_w, a.quad_h),
            (b.quad_x, b.quad_y, b.quad_w, b.quad_h)
        );
        assert_eq!(a.rect, b.rect);
        assert_eq!(a.staging_len, b.staging_len);
        assert_eq!(a.solid_px, b.solid_px);
        assert_eq!(a.all_opaque, b.all_opaque);
        assert_eq!(
            &wb2.packed_pixels[a.staging_offset..a.staging_offset + a.staging_len],
            &wc2.packed_pixels[b.staging_offset..b.staging_offset + b.staging_len],
        );
    }

    backing_wb.apply_vulkan_patches(meta, &wb2, None).unwrap();
    backing_wc.apply_vulkan_patches(meta, &wc2, None).unwrap();
    assert_eq!(backing_wb.pixels(), frame2.as_slice());
    assert_eq!(backing_wc.pixels(), frame2.as_slice());
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_10bit_a2r10g10b10_and_a2b10g10r10_ign_dither_no_rb_swap() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let (w, h) = (64u32, 32u32);

    // Test both `A2R10G10B10_UNORM_PACK32` and `A2B10G10R10_UNORM_PACK32`
    // (`G11` + `CM1`): verify pure red/green/blue stay unswapped, 2-bit alpha
    // maps cleanly (`Argb` preserves `1/3 -> 85`, `Xrgb` forces `0xFF`),
    // midtone 10-bit code `512/1023` dithers deterministically between 127 and
    // 128 across pixels, and repeat frames return `Unchanged`.
    for (idx, (vk_fmt, is_abgr, out_fmt)) in [
        (
            vk::Format::A2R10G10B10_UNORM_PACK32,
            false,
            BufferFormat::Argb8888,
        ),
        (
            vk::Format::A2R10G10B10_UNORM_PACK32,
            false,
            BufferFormat::Xrgb8888,
        ),
        (
            vk::Format::A2B10G10R10_UNORM_PACK32,
            true,
            BufferFormat::Argb8888,
        ),
        (
            vk::Format::A2B10G10R10_UNORM_PACK32,
            true,
            BufferFormat::Xrgb8888,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let pack = |r: u32, g: u32, b: u32, a: u32| -> [u8; 4] {
            if is_abgr {
                pack_a2b10g10r10_le(r, g, b, a)
            } else {
                pack_a2r10g10b10_le(r, g, b, a)
            }
        };

        let mut raw = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let px = match (x, y) {
                    (0, 0) => pack(1023, 0, 0, 3),       // pure red, alpha 1.0
                    (1, 0) => pack(0, 1023, 0, 2),       // pure green, alpha 2/3 -> 170
                    (2, 0) => pack(0, 0, 1023, 1),       // pure blue, alpha 1/3 -> 85
                    (3, 0) => pack(0, 0, 0, 0),          // pure black, alpha 0
                    (4, 0) => pack(1023, 1023, 1023, 3), // pure white
                    _ => pack(512, 512, 512, 3),         // mid-gray 512/1023 -> IGN dithers 127/128
                };
                set_pixel(&mut raw, w, x, y, px);
            }
        }

        let sid = WlSurfaceId(600 + idx as u64);
        let VulkanFrameOutcome::Dirty(d1) = engine
            .process_cpu_pixels_with_vk_format_for_test(
                sid, 1, w, h, &raw, vk_fmt, true, out_fmt, false, true, None, None, false,
            )
            .unwrap()
        else {
            panic!("first 10-bit frame must be Dirty");
        };
        let backing =
            DmabufCpuBacking::new_from_vulkan_patches(make_metadata(w, h, out_fmt), &d1).unwrap();
        let px_at = |x: u32, y: u32| -> [u8; 4] {
            let off = ((y * w + x) * 4) as usize;
            backing.pixels()[off..off + 4].try_into().unwrap()
        };

        let expected_a = |a: u8| if out_fmt.has_alpha() { a } else { 0xFF };
        // BGRA byte layout: [B, G, R, A].
        assert_eq!(px_at(0, 0), [0, 0, 255, expected_a(255)]);
        assert_eq!(px_at(1, 0), [0, 255, 0, expected_a(170)]);
        assert_eq!(px_at(2, 0), [255, 0, 0, expected_a(85)]);
        assert_eq!(px_at(3, 0), [0, 0, 0, expected_a(0)]);
        assert_eq!(px_at(4, 0), [255, 255, 255, expected_a(255)]);

        let mut count_127 = 0usize;
        let mut count_128 = 0usize;
        for y in 1..h {
            for x in 0..w {
                let p = px_at(x, y);
                assert_eq!(p[0], p[1]);
                assert_eq!(p[1], p[2]);
                match p[0] {
                    127 => count_127 += 1,
                    128 => count_128 += 1,
                    other => panic!("unexpected dithered 512/1023 value {other} at ({x},{y})"),
                }
            }
        }
        assert!(
            count_127 > 0 && count_128 > 0,
            "IGN dithering must distribute 512/1023 across both 127 ({count_127}) and 128 ({count_128})"
        );

        // Second identical 10-bit frame MUST be bit-exact Unchanged!
        let out2 = engine
            .process_cpu_pixels_with_vk_format_for_test(
                sid, 1, w, h, &raw, vk_fmt, true, out_fmt, false, false, None, None, false,
            )
            .unwrap();
        assert_eq!(
            out2,
            VulkanFrameOutcome::Unchanged,
            "deterministic spatial IGN dither must keep static 10-bit frames Unchanged"
        );
    }
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_external_acquire_semaphore_top_of_pipe_syncval() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(700);
    let (w, h) = (128u32, 128u32);
    let meta = make_metadata(w, h, BufferFormat::Argb8888);
    let frame1 = make_gradient_bgra(w, h, 77, 0xFF);

    // Exercises `wait_stages = [TOP_OF_PIPE]` with a signaled binary semaphore
    // under `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` (`G12` / `VK5`).
    let VulkanFrameOutcome::Dirty(d1) = engine
        .process_cpu_pixels_with_vk_format_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            vk::Format::B8G8R8A8_UNORM,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
            true,
        )
        .unwrap()
    else {
        panic!("semaphore-synchronized frame1 must be Dirty");
    };
    let backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &d1).unwrap();
    assert_eq!(backing.pixels(), frame1.as_slice());

    let out2 = engine
        .process_cpu_pixels_with_vk_format_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            vk::Format::B8G8R8A8_UNORM,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
            true,
        )
        .unwrap();
    assert_eq!(out2, VulkanFrameOutcome::Unchanged);
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_disjoint_multiplane_without_dedicated_alloc_no_vuid_01797() {
    let Some(engine) = try_lavapipe_engine() else {
        return;
    };
    let ctx = engine.context();
    let format = vk::Format::G8_B8R8_2PLANE_420_UNORM;
    // SAFETY: `ctx.physical_device` belongs to `ctx.instance`.
    let fmt_props = unsafe {
        ctx.instance
            .get_physical_device_format_properties(ctx.physical_device, format)
    };
    if !fmt_props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::DISJOINT | vk::FormatFeatureFlags::SAMPLED_IMAGE)
    {
        return;
    }

    let img_info = vk::ImageCreateInfo::default()
        .flags(vk::ImageCreateFlags::DISJOINT)
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: 64,
            height: 64,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: `ctx.device` is live and `format` supports `DISJOINT | SAMPLED_IMAGE`.
    let image = unsafe { ctx.device.create_image(&img_info, None) }.unwrap();

    let aspects = [vk::ImageAspectFlags::PLANE_0, vk::ImageAspectFlags::PLANE_1];
    let mut mems = Vec::with_capacity(2);
    for aspect in aspects {
        let mut plane_req = vk::ImagePlaneMemoryRequirementsInfo::default().plane_aspect(aspect);
        let req_info = vk::ImageMemoryRequirementsInfo2::default()
            .image(image)
            .push_next(&mut plane_req);
        let mut reqs2 = vk::MemoryRequirements2::default();
        // SAFETY: `image` is a live `DISJOINT` 2-plane image on `ctx.device`.
        unsafe {
            ctx.device
                .get_image_memory_requirements2(&req_info, &mut reqs2);
        }
        let mem_idx = reqs2.memory_requirements.memory_type_bits.trailing_zeros();
        // Intentionally omit `VkMemoryDedicatedAllocateInfo` per `W1` / `VK4` (`VUID-01797`).
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs2.memory_requirements.size)
            .memory_type_index(mem_idx);
        // SAFETY: `mem_idx` satisfies `reqs2`.
        let mem = unsafe { ctx.device.allocate_memory(&alloc_info, None) }.unwrap();
        mems.push(mem);
    }

    let mut bind_planes: Vec<vk::BindImagePlaneMemoryInfo<'_>> = aspects
        .iter()
        .map(|&a| vk::BindImagePlaneMemoryInfo::default().plane_aspect(a))
        .collect();
    let bind_infos: Vec<vk::BindImageMemoryInfo<'_>> = mems
        .iter()
        .zip(bind_planes.iter_mut())
        .map(|(&mem, plane_info)| {
            vk::BindImageMemoryInfo::default()
                .image(image)
                .memory(mem)
                .memory_offset(0)
                .push_next(plane_info)
        })
        .collect();
    // SAFETY: both planes have matching allocated memory and plane infos.
    unsafe { ctx.device.bind_image_memory2(&bind_infos) }.unwrap();

    // SAFETY: destroys temporary test handles cleanly before checking validation errors.
    unsafe {
        ctx.device.destroy_image(image, None);
        for mem in mems {
            ctx.device.free_memory(mem, None);
        }
    }
    ctx.assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_failed_import_format_cache_and_no_destroy_thrash() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    assert!(!engine.is_failed_import_format(Fourcc::Xrgb2101010, Modifier::Linear));
    engine.record_failed_import_format_for_test(Fourcc::Xrgb2101010, Modifier::Linear);
    assert!(engine.is_failed_import_format(Fourcc::Xrgb2101010, Modifier::Linear));
    assert!(!engine.supports_dmabuf_format_modifier(Fourcc::Xrgb2101010, Modifier::Linear));

    // Repeated `destroy_surface` on a surface with no shadow must be a no-op (`W6`).
    let sid = WlSurfaceId(800);
    engine.destroy_surface(sid);
    engine.destroy_surface(sid);
    assert_eq!(engine.destroy_surface_count(), 0);
    engine.context().assert_no_validation_errors();
}

// ---------------------------------------------------------------------------
// Commit 2 (`68.1.A`): Coarse Motion Estimation + Indirect VRAM CopyRect Shift
// ---------------------------------------------------------------------------

#[test]
fn test_me_abi_layout_grid_plan_and_motion_validation() {
    assert_eq!(mem::size_of::<DownsampleLumaPushConstants>(), 32);
    assert_eq!(mem::size_of::<CoarseMePushConstants>(), 48);
    assert_eq!(mem::size_of::<MeRefinePushConstants>(), 32);
    assert_eq!(mem::size_of::<CopyRectShiftPushConstants>(), 16);
    assert_eq!(mem::size_of::<ProbeVoteGpu>(), 16);
    assert_eq!(mem::size_of::<MotionResultGpu>(), 48);
    assert_eq!(mem::size_of::<MeControlBuffer>(), 64);

    // Below ME_MIN_DIM -> disabled cleanly.
    assert!(luma_grid_dims(ME_MIN_DIM - 1, ME_MIN_DIM).is_none());
    assert!(plan_coarse_me_grid(200, 300).is_none());

    // 4K luma pyramid: 480x270 = 129,600 B (~126.6 KiB).
    let plan_4k = plan_coarse_me_grid(3840, 2160).unwrap();
    assert_eq!((plan_4k.luma_w, plan_4k.luma_h), (480, 270));
    assert_eq!(plan_4k.luma_bytes, 480 * 270);
    assert_eq!((plan_4k.probe_w, plan_4k.probe_h), (16, 16));
    assert_eq!(plan_4k.search_r, 16);
    assert_eq!(plan_4k.probe_count, MAX_ME_PROBES);

    // Minimum ME size (256x256): switches to 8x8 probes with safe halo bounds.
    let plan_min = plan_coarse_me_grid(256, 256).unwrap();
    assert_eq!((plan_min.probe_w, plan_min.probe_h), (8, 8));
    assert!(plan_min.probe_w + 2 * plan_min.search_r <= plan_min.luma_w);
    assert!(plan_min.probe_h + 2 * plan_min.search_r <= plan_min.luma_h);
    assert_eq!(plan_min.probe_count, 16);

    // Valid CopyRect validation.
    let mut ctrl = MeControlBuffer::INITIAL;
    ctrl.motion = MotionResultGpu {
        valid: 1,
        dx: 24,
        dy: -36,
        src_x: 0,
        src_y: 36,
        dst_x: 24,
        dst_y: 0,
        w: 1000,
        h: 732,
        match_ratio_x1000: 992,
        near_match_x1000: 1000,
        coherent_motion: 1,
    };
    let (cr, summary) = validate_motion_result(&ctrl, 1024, 768).unwrap();
    assert_eq!(
        cr,
        Some(CopyRect {
            src_x: 0,
            src_y: 36,
            dst_x: 24,
            dst_y: 0,
            w: 1000,
            h: 732,
        })
    );
    assert!(summary.coherent_motion);
    assert_eq!((summary.dx, summary.dy), (24, -36));

    // Mismatched displacement must fail loudly.
    ctrl.motion.dx = 12;
    assert!(validate_motion_result(&ctrl, 1024, 768).is_err());

    // Out-of-bounds CopyRect must fail loudly.
    ctrl.motion.dx = 24;
    ctrl.motion.w = 1024;
    assert!(validate_motion_result(&ctrl, 1024, 768).is_err());
}

/// Generates a non-periodic desktop/text-like RGBA/BGRA procedural document
/// canvas sampled at arbitrary world coordinate `(wx, wy)` so scrolling or
/// 2D panning by `(dx, dy)` shifts real non-repeating visual features cleanly.
#[cfg(not(miri))]
fn sample_procedural_document_pixel(wx: i32, wy: i32) -> [u8; 4] {
    // Mix coordinates with a deterministic avalanche hash on 16x16 blocks +
    // fine local glyph strokes so neither 8x8 luma nor 1x pixels alias periodically.
    let bx = wx.div_euclid(16) as u32;
    let by = wy.div_euclid(16) as u32;
    let lx = wx.rem_euclid(16) as u32;
    let ly = wy.rem_euclid(16) as u32;

    let mut h = bx.wrapping_mul(0x9E37_79B1) ^ by.wrapping_mul(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;

    let is_stroke = ((lx == 2 || lx == 7 || ly == 3 || ly == 11) && ((h & 3) != 0))
        || ((lx + ly + (h & 7)).is_multiple_of(5) && ((h & 4) != 0));
    if is_stroke {
        let b = (30 + (h & 0x7F)) as u8;
        let g = (40 + ((h >> 8) & 0x7F)) as u8;
        let r = (50 + ((h >> 16) & 0x7F)) as u8;
        [b, g, r, 0xFF]
    } else {
        let base = (200 + ((h >> 24) & 0x2F)) as u8;
        [
            base,
            base.wrapping_sub(((h >> 4) & 0x1F) as u8),
            base.wrapping_sub(((h >> 12) & 0x1F) as u8),
            0xFF,
        ]
    }
}

#[cfg(not(miri))]
fn render_document_view(width: u32, height: u32, origin_x: i32, origin_y: i32) -> Vec<u8> {
    let mut buf = vec![0u8; (width as usize) * (height as usize) * 4];
    for y in 0..height {
        for x in 0..width {
            let px = sample_procedural_document_pixel(origin_x + x as i32, origin_y + y as i32);
            set_pixel(&mut buf, width, x, y, px);
        }
    }
    buf
}

#[cfg(not(miri))]
fn draw_static_hud_region(buf: &mut [u8], width: u32, x0: u32, y0: u32, w: u32, h: u32, seed: u32) {
    for y in y0..(y0 + h) {
        for x in x0..(x0 + w) {
            let v = (x.wrapping_mul(19) ^ y.wrapping_mul(37) ^ seed) & 0xFF;
            let px = [
                (20 + (v & 0x3F)) as u8,
                (35 + ((v >> 1) & 0x3F)) as u8,
                (60 + ((v >> 2) & 0x3F)) as u8,
                0xFF,
            ];
            set_pixel(buf, width, x, y, px);
        }
    }
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_coarse_me_vertical_scroll_dy128_and_dy12() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(900);
    let (w, h) = (1920u32, 1080u32);
    let meta = make_metadata(w, h, BufferFormat::Xrgb8888);
    let full_frame_bytes = (w as usize) * (h as usize) * 4;

    // Frame 1: initial viewport at world (0, 0).
    let frame1 = render_document_view(w, h, 0, 0);
    let VulkanFrameOutcome::Dirty(d1) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Xrgb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("frame1 must be Dirty");
    };
    assert_eq!(d1.copy_rect, None);
    let mut backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &d1).unwrap();
    assert_eq!(backing.pixels(), frame1.as_slice());

    // Frame 2: scroll down by 128 px (content moves UP -> dy = -128).
    let frame2 = render_document_view(w, h, 0, 128);
    let VulkanFrameOutcome::Dirty(d2) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame2,
            false,
            BufferFormat::Xrgb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("frame2 scroll must be Dirty");
    };
    let cr2 = d2
        .copy_rect
        .expect("dy=-128 vertical scroll must emit VRAM CopyRect");
    assert_eq!((cr2.dx(), cr2.dy()), (0, -128));
    assert_eq!(
        cr2,
        CopyRect {
            src_x: 0,
            src_y: 128,
            dst_x: 0,
            dst_y: 0,
            w,
            h: h - 128,
        }
    );
    // At 1080p, dy=128 exposes only 128/1080 = 11.85% of pixels (~8.4x cut).
    assert!(
        d2.packed_pixels.len() * 8 <= full_frame_bytes,
        "dy=-128 staging bytes {} should be <= 1/8 of full frame {}",
        d2.packed_pixels.len(),
        full_frame_bytes
    );
    backing.apply_vulkan_patches(meta, &d2, None).unwrap();
    assert_eq!(backing.pixels(), frame2.as_slice());

    // Frame 3: smooth 120 Hz scroll down by 12 px (dy = -12).
    let frame3 = render_document_view(w, h, 0, 140);
    let VulkanFrameOutcome::Dirty(d3) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame3,
            false,
            BufferFormat::Xrgb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("frame3 smooth scroll must be Dirty");
    };
    let cr3 = d3
        .copy_rect
        .expect("dy=-12 smooth scroll must emit VRAM CopyRect");
    assert_eq!((cr3.dx(), cr3.dy()), (0, -12));
    // At 1080p, dy=-12 exposes only 12/1080 = 1.11% of pixels (~90x cut!).
    assert!(
        d3.packed_pixels.len() * 50 <= full_frame_bytes,
        "dy=-12 staging bytes {} should be <= 1/50 of full frame {}",
        d3.packed_pixels.len(),
        full_frame_bytes
    );
    backing.apply_vulkan_patches(meta, &d3, None).unwrap();
    assert_eq!(backing.pixels(), frame3.as_slice());

    // Frame 4: reverse scroll UP by 96 px (content moves DOWN -> dy = +96).
    let frame4 = render_document_view(w, h, 0, 44);
    let VulkanFrameOutcome::Dirty(d4) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame4,
            false,
            BufferFormat::Xrgb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("frame4 reverse scroll must be Dirty");
    };
    let cr4 = d4
        .copy_rect
        .expect("dy=+96 reverse scroll must emit VRAM CopyRect");
    assert_eq!((cr4.dx(), cr4.dy()), (0, 96));
    assert!(d4.packed_pixels.len() * 10 <= full_frame_bytes);
    backing.apply_vulkan_patches(meta, &d4, None).unwrap();
    assert_eq!(backing.pixels(), frame4.as_slice());

    eprintln!(
        "ME 1080p scroll staging bytes: full={full_frame_bytes}, dy=-128 -> {} ({:.1}x cut), dy=-12 -> {} ({:.1}x cut), dy=+96 -> {} ({:.1}x cut)",
        d2.packed_pixels.len(),
        full_frame_bytes as f64 / d2.packed_pixels.len().max(1) as f64,
        d3.packed_pixels.len(),
        full_frame_bytes as f64 / d3.packed_pixels.len().max(1) as f64,
        d4.packed_pixels.len(),
        full_frame_bytes as f64 / d4.packed_pixels.len().max(1) as f64,
    );
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_coarse_me_horizontal_pan_and_2d_diagonal_pan() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(901);
    let (w, h) = (1024u32, 768u32);
    let meta = make_metadata(w, h, BufferFormat::Argb8888);
    let full_frame_bytes = (w as usize) * (h as usize) * 4;

    let frame1 = render_document_view(w, h, 200, 200);
    let VulkanFrameOutcome::Dirty(d1) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("frame1 must be Dirty");
    };
    let mut backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &d1).unwrap();

    // Horizontal pan: content moves RIGHT by +48 px (origin_x decreases by 48).
    let frame2 = render_document_view(w, h, 152, 200);
    let VulkanFrameOutcome::Dirty(d2) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame2,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("horizontal pan must be Dirty");
    };
    let cr2 = d2.copy_rect.unwrap_or_else(|| {
        panic!(
            "dx=+48 horizontal pan must emit VRAM CopyRect (motion={:?}, patches={})",
            d2.motion,
            d2.patches.len()
        )
    });
    assert_eq!((cr2.dx(), cr2.dy()), (48, 0));
    assert!(
        d2.packed_pixels.len() * 15 <= full_frame_bytes,
        "dx=+48 staging {} should be <= 1/15 of full frame {full_frame_bytes}",
        d2.packed_pixels.len()
    );
    backing.apply_vulkan_patches(meta, &d2, None).unwrap();
    assert_eq!(backing.pixels(), frame2.as_slice());

    // 2D diagonal pan: content moves (dx = +24, dy = -36) (origin moves (-24, +36)).
    let frame3 = render_document_view(w, h, 128, 236);
    let VulkanFrameOutcome::Dirty(d3) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame3,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("2D diagonal pan must be Dirty");
    };
    let cr3 = d3.copy_rect.unwrap_or_else(|| {
        panic!(
            "(dx=+24, dy=-36) diagonal pan must emit VRAM CopyRect (motion={:?}, patches={})",
            d3.motion,
            d3.patches.len()
        )
    });
    assert_eq!((cr3.dx(), cr3.dy()), (24, -36));
    assert!(
        d3.packed_pixels.len() * 10 <= full_frame_bytes,
        "2D pan staging {} should be <= 1/10 of full frame {full_frame_bytes}",
        d3.packed_pixels.len()
    );
    backing.apply_vulkan_patches(meta, &d3, None).unwrap();
    assert_eq!(backing.pixels(), frame3.as_slice());
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_coarse_me_hud_overlay_scroll_and_exact_pixels() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(902);
    let (w, h) = (1024u32, 768u32);
    let meta = make_metadata(w, h, BufferFormat::Xrgb8888);
    let full_frame_bytes = (w as usize) * (h as usize) * 4;

    let build_hud_frame = |scroll_y: i32| {
        let mut img = render_document_view(w, h, 0, scroll_y);
        // Static top header [0, 96)
        draw_static_hud_region(&mut img, w, 0, 0, w, 96, 0x1111);
        // Static left sidebar [0, 160)
        draw_static_hud_region(&mut img, w, 0, 96, 160, h - 96, 0x2222);
        // Static floating HUD badge inside the scrolling viewport
        draw_static_hud_region(&mut img, w, 520, 320, 96, 48, 0x3333);
        img
    };

    let frame1 = build_hud_frame(0);
    let VulkanFrameOutcome::Dirty(d1) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Xrgb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("HUD frame1 must be Dirty");
    };
    let mut backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &d1).unwrap();

    // Scroll viewport down by 64 px (dy = -64) while header, sidebar, and
    // floating badge stay fixed.
    let frame2 = build_hud_frame(64);
    let VulkanFrameOutcome::Dirty(d2) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame2,
            false,
            BufferFormat::Xrgb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("HUD scroll frame2 must be Dirty");
    };
    let cr = d2
        .copy_rect
        .expect("HUD-overlay scroll must emit VRAM CopyRect");
    assert_eq!((cr.dx(), cr.dy()), (0, -64));
    // Static header (y < 96) and static sidebar (x < 160) must be excluded.
    assert!(
        cr.dst_y >= 96,
        "CopyRect must exclude static top header: {cr:?}"
    );
    assert!(
        cr.dst_x >= 160,
        "CopyRect must exclude static left sidebar: {cr:?}"
    );
    // Dramatic staging reduction vs full viewport readback.
    assert!(
        d2.packed_pixels.len() * 6 <= full_frame_bytes,
        "HUD scroll staging {} should be <= 1/6 of full frame {full_frame_bytes}",
        d2.packed_pixels.len()
    );
    backing.apply_vulkan_patches(meta, &d2, None).unwrap();
    // Reconstructed pixels (including the floating badge!) MUST be 100% bit-exact.
    assert_eq!(backing.pixels(), frame2.as_slice());
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
fn flip_rows_bgra(src: &[u8], width: u32, height: u32) -> Vec<u8> {
    let row_bytes = (width as usize) * 4;
    let mut out = vec![0u8; src.len()];
    for y in 0..(height as usize) {
        let src_start = (height as usize - 1 - y) * row_bytes;
        let dst_start = y * row_bytes;
        out[dst_start..dst_start + row_bytes]
            .copy_from_slice(&src[src_start..src_start + row_bytes]);
    }
    out
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_coarse_me_non_scroll_rejection_and_velocity_hint_y_invert() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(903);
    let (w, h) = (640u32, 512u32);
    let meta = make_metadata(w, h, BufferFormat::Argb8888);

    // 1. Random uncorrelated frame change -> MUST reject CopyRect (None).
    let frame1 = render_document_view(w, h, 0, 0);
    let VulkanFrameOutcome::Dirty(d1) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("frame1 must be Dirty");
    };
    let mut backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &d1).unwrap();

    // Unrelated pseudo-random frame.
    let mut noise = vec![0u8; (w as usize) * (h as usize) * 4];
    let mut state = 0x1234_5678u32;
    for px in noise.as_chunks_mut::<4>().0 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *px = [
            (state & 0xFF) as u8,
            ((state >> 8) & 0xFF) as u8,
            ((state >> 16) & 0xFF) as u8,
            0xFF,
        ];
    }
    let VulkanFrameOutcome::Dirty(d_noise) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &noise,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("noise frame must be Dirty");
    };
    assert_eq!(
        d_noise.copy_rect, None,
        "random noise must not emit CopyRect"
    );
    assert!(!d_noise.motion.coherent_motion);
    backing.apply_vulkan_patches(meta, &d_noise, None).unwrap();
    assert_eq!(backing.pixels(), noise.as_slice());

    // 2. Small local edit (typing / cursor blink) -> early-out, no CopyRect.
    let mut small_edit = noise;
    for y in 100..112 {
        for x in 100..112 {
            set_pixel(&mut small_edit, w, x, y, [0xFA, 0xCE, 0xB0, 0xFF]);
        }
    }
    let VulkanFrameOutcome::Dirty(d_edit) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &small_edit,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("small edit must be Dirty");
    };
    assert_eq!(d_edit.copy_rect, None);
    backing.apply_vulkan_patches(meta, &d_edit, None).unwrap();
    assert_eq!(backing.pixels(), small_edit.as_slice());

    // 3. Y-inverted scroll + partial damage rect override (verifying bit-exactness
    //    when GPU CopyRect ignores stale partial damage rects).
    let sid_y = WlSurfaceId(904);
    let top_down_1 = render_document_view(w, h, 0, 0);
    let y_inv_1 = flip_rows_bgra(&top_down_1, w, h);
    let VulkanFrameOutcome::Dirty(dy1) = engine
        .process_cpu_pixels_for_test(
            sid_y,
            1,
            w,
            h,
            &y_inv_1,
            false,
            BufferFormat::Argb8888,
            true,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("y-inv frame1 must be Dirty");
    };
    let mut backing_y = DmabufCpuBacking::new_from_vulkan_patches(meta, &dy1).unwrap();
    assert_eq!(backing_y.pixels(), top_down_1.as_slice());

    let top_down_2 = render_document_view(w, h, 0, 64);
    let y_inv_2 = flip_rows_bgra(&top_down_2, w, h);
    let tiny_stale_damage = [Rectangle::new(0, 0, 32, 32)];
    let VulkanFrameOutcome::Dirty(dy2) = engine
        .process_cpu_pixels_for_test(
            sid_y,
            1,
            w,
            h,
            &y_inv_2,
            false,
            BufferFormat::Argb8888,
            true,
            false,
            Some(&tiny_stale_damage),
            None,
        )
        .unwrap()
    else {
        panic!("y-inv scroll must be Dirty");
    };
    let cr_y = dy2
        .copy_rect
        .expect("Y-inverted vertical scroll must emit CopyRect");
    assert_eq!((cr_y.dx(), cr_y.dy()), (0, -64));
    backing_y.apply_vulkan_patches(meta, &dy2, None).unwrap();
    assert_eq!(backing_y.pixels(), top_down_2.as_slice());
    engine.context().assert_no_validation_errors();
}

#[test]
fn test_plan_speshka_tile_rects_coalescing_45pct_and_tight_crop() {
    let make_patch =
        |qx: u32, qy: u32, qw: u32, qh: u32, rx: i32, ry: i32, rw: i32, rh: i32| VulkanDirtyPatch {
            quad_x: qx,
            quad_y: qy,
            quad_w: qw,
            quad_h: qh,
            rect: DmabufReadRect {
                x: rx,
                y: ry,
                w: rw,
                h: rh,
            },
            staging_offset: 0,
            staging_len: (rw as usize) * (rh as usize) * 4,
            solid_px: None,
            all_opaque: true,
            gpu_hash: None,
            cache_hit: false,
        };

    // 1. Four sibling quads in tile (0, 0) where 3 are full and 1 has 50% (>45%)
    //    crop all promote and coalesce into a single 256x256 TileRect.
    let four_heavy = vec![
        make_patch(0, 0, 128, 128, 0, 0, 128, 128),
        make_patch(1, 0, 128, 128, 128, 0, 128, 128),
        make_patch(0, 1, 128, 128, 0, 128, 128, 128),
        make_patch(1, 1, 128, 128, 128, 192, 128, 64),
    ];
    assert_eq!(
        plan_speshka_tile_rects_from_vulkan_patches(&four_heavy, 3840, 2160),
        vec![TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 256,
        }]
    );

    // 2. A narrow 10x20 edit at x=3000 on 4K preserves exact X/Y bounds instead
    //    of widening to a full-width 3840-px RowBand stripe.
    let narrow = vec![make_patch(23, 0, 128, 128, 3000, 50, 10, 20)];
    assert_eq!(
        plan_speshka_tile_rects_from_vulkan_patches(&narrow, 3840, 2160),
        vec![TileRect {
            x: 3000,
            y: 50,
            w: 10,
            h: 20,
        }]
    );

    // 3. Mixed tile: 3 full siblings + 1 tight <=45% crop (40%) do NOT coalesce
    //    into 256x256; the 3 full quads stay full 128x128 and the 4th stays tight.
    let mixed = vec![
        make_patch(0, 0, 128, 128, 0, 0, 128, 128),
        make_patch(1, 0, 128, 128, 128, 0, 128, 128),
        make_patch(0, 1, 128, 128, 0, 128, 128, 128),
        make_patch(1, 1, 128, 128, 140, 140, 64, 100), // 6400 / 16384 = 39.1% <= 45%
    ];
    assert_eq!(
        plan_speshka_tile_rects_from_vulkan_patches(&mixed, 512, 512),
        vec![
            TileRect {
                x: 0,
                y: 0,
                w: 128,
                h: 128,
            },
            TileRect {
                x: 128,
                y: 0,
                w: 128,
                h: 128,
            },
            TileRect {
                x: 0,
                y: 128,
                w: 128,
                h: 128,
            },
            TileRect {
                x: 140,
                y: 140,
                w: 64,
                h: 100,
            },
        ]
    );

    // 4. Right/bottom edge-clipped tile (300x200 => right edge 44x200 has 2 quads)
    //    coalesces cleanly into TileRect(256, 0, 44, 200).
    let edge = vec![
        make_patch(2, 0, 44, 128, 256, 0, 44, 128),
        make_patch(2, 1, 44, 72, 256, 128, 44, 72),
    ];
    assert_eq!(
        plan_speshka_tile_rects_from_vulkan_patches(&edge, 300, 200),
        vec![TileRect {
            x: 256,
            y: 0,
            w: 44,
            h: 200,
        }]
    );
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_direct_quad_tight_pcie_45pct_cpu_promotion_and_coalescing() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(950);
    let (w, h) = (512u32, 256u32);
    let mut frame1 = make_gradient_bgra(w, h, 17, 0xFF);

    let VulkanFrameOutcome::Dirty(_) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame1,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("frame1 must be Dirty");
    };

    // Frame 2:
    // - Tile (0, 0) [0..256, 0..256]: mutate 60% of each of its 4 quads (>45%)
    //   so GPU staging readback stays tight while `plan_speshka_tile_rects`
    //   promotes and coalesces all 4 into one 256x256 TileRect.
    // - Tile (1, 0) [256..512, 0..256]: mutate a narrow 10x16 box at (400, 30)
    //   (<=45%), preserving exact X/Y bounds.
    let mut frame2 = frame1.clone();
    for (qx, qy) in [(0u32, 0u32), (1, 0), (0, 1), (1, 1)] {
        for dy in 0..78u32 {
            for dx in 0..128u32 {
                set_pixel(
                    &mut frame2,
                    w,
                    qx * 128 + dx,
                    qy * 128 + dy,
                    [
                        ((qx * 40 + dx) & 0xFF) as u8,
                        ((qy * 60 + dy) & 0xFF) as u8,
                        0xCC,
                        0xFF,
                    ],
                );
            }
        }
    }
    for dy in 0..16u32 {
        for dx in 0..10u32 {
            set_pixel(&mut frame2, w, 400 + dx, 30 + dy, [0x11, 0xEE, 0x22, 0xFF]);
        }
    }

    let VulkanFrameOutcome::Dirty(d2) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame2,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("frame2 must be Dirty");
    };
    assert_eq!(d2.patches.len(), 5);
    // GPU staging stays tight (4 * 128 * 78 * 4 + 10 * 16 * 4 = 160,384 B,
    // strictly smaller than widening tile (0,0) to 256*256*4 = 262,144 B).
    assert!(
        d2.packed_pixels.len() < 200_000,
        "GPU staging {} should stay tight without widening unchanged rows",
        d2.packed_pixels.len()
    );

    let planned = plan_speshka_tile_rects_from_vulkan_patches(&d2.patches, w, h);
    assert_eq!(
        planned,
        vec![
            TileRect {
                x: 0,
                y: 0,
                w: 256,
                h: 256,
            },
            TileRect {
                x: 400,
                y: 30,
                w: 10,
                h: 16,
            },
        ]
    );
    crate::server::vulkan::abi::apply_vulkan_frame_in_place(
        &mut frame1,
        make_metadata(w, h, BufferFormat::Argb8888),
        &d2,
    )
    .unwrap();
    assert_eq!(frame1, frame2);
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_readback_shadow_exact_and_xrgb_alpha_post_copyrect() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let (w, h) = (640u32, 384u32);

    // 1. Argb8888 surface: full -> partial edit -> VRAM CopyRect scroll ->
    //    `readback_shadow_for_test` returns exact post-scroll pixels.
    let sid_argb = WlSurfaceId(951);
    let mut doc1 = render_document_view(w, h, 0, 0);
    set_pixel(&mut doc1, w, 12, 14, [0x22, 0x33, 0x44, 0x7F]);
    let VulkanFrameOutcome::Dirty(_) = engine
        .process_cpu_pixels_for_test(
            sid_argb,
            1,
            w,
            h,
            &doc1,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("argb frame1 must be Dirty");
    };

    let doc2 = render_document_view(w, h, 0, 64);
    let VulkanFrameOutcome::Dirty(d2) = engine
        .process_cpu_pixels_for_test(
            sid_argb,
            1,
            w,
            h,
            &doc2,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("argb scroll frame2 must be Dirty");
    };
    assert!(d2.copy_rect.is_some(), "expected VRAM CopyRect on scroll");

    let (meta_argb, readback) = engine.readback_shadow_for_test(sid_argb).unwrap();
    assert_eq!(meta_argb, make_metadata(w, h, BufferFormat::Argb8888));
    assert_eq!(readback, doc2);

    // 2. Xrgb8888 surface: garbage alpha bytes in source must normalize to 0xFF
    //    in `readback_shadow_for_test`.
    let sid_xrgb = WlSurfaceId(952);
    let xrgb_src = make_gradient_bgra(256, 128, 91, 0x13);
    let VulkanFrameOutcome::Dirty(_) = engine
        .process_cpu_pixels_for_test(
            sid_xrgb,
            1,
            256,
            128,
            &xrgb_src,
            false,
            BufferFormat::Xrgb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("xrgb frame1 must be Dirty");
    };
    let (meta_xrgb, readback_xrgb) = engine.readback_shadow_for_test(sid_xrgb).unwrap();
    assert_eq!(meta_xrgb, make_metadata(256, 128, BufferFormat::Xrgb8888));
    let mut expected_xrgb = xrgb_src;
    for px in expected_xrgb.as_chunks_mut::<4>().0 {
        px[3] = 0xFF;
    }
    assert_eq!(readback_xrgb, expected_xrgb);

    // Unknown surface fails loudly.
    assert!(
        engine
            .readback_shadow_for_test(WlSurfaceId(999_999))
            .is_err()
    );
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_recycled_packed_buffer_reuse_no_realloc() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(953);
    let (w, h) = (256u32, 256u32);
    let mut frame = make_gradient_bgra(w, h, 5, 0xFF);
    let mut recycled = Vec::with_capacity(512 * 1024);
    let initial_ptr = recycled.as_ptr();
    let initial_cap = recycled.capacity();

    let VulkanFrameOutcome::Dirty(d1) = engine
        .process_cpu_pixels_into_buf_for_test(
            sid,
            1,
            w,
            h,
            &frame,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
            &mut recycled,
        )
        .unwrap()
    else {
        panic!("frame1 must be Dirty");
    };
    assert_eq!(
        d1.packed_pixels.as_ptr(),
        initial_ptr,
        "recycled Vec<u8> backing allocation must be reused without reallocating"
    );
    assert_eq!(d1.packed_pixels.capacity(), initial_cap);
    assert_eq!(recycled.capacity(), 0);

    // Recycle back to the worker slot and run frame 2.
    recycled = d1.packed_pixels;
    set_pixel(&mut frame, w, 10, 10, [0xAA, 0xBB, 0xCC, 0xFF]);
    let VulkanFrameOutcome::Dirty(d2) = engine
        .process_cpu_pixels_into_buf_for_test(
            sid,
            1,
            w,
            h,
            &frame,
            false,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
            &mut recycled,
        )
        .unwrap()
    else {
        panic!("frame2 must be Dirty");
    };
    assert_eq!(d2.packed_pixels.as_ptr(), initial_ptr);
    assert_eq!(d2.packed_pixels.capacity(), initial_cap);
    engine.context().assert_no_validation_errors();
}

#[test]
fn test_gpu_chaskey12_hash_key_separation_avalanche_and_domain_bit() {
    let key1 = GpuTileHashKey::from_words([0x1234_5678, 0x9ABC_DEF0, 0x0F1E_2D3C, 0x4B5A_6978]);
    let key2 = GpuTileHashKey::from_words([0x1234_5679, 0x9ABC_DEF0, 0x0F1E_2D3C, 0x4B5A_6978]);

    // `17x19` exercises both multi-pixel threads (`x in {0,16}, y in {0,16}`)
    // and partial trailing block padding; outside Miri also check `(13, 7)` and `(32, 32)`.
    let dims: &[(u32, u32)] = if cfg!(miri) {
        &[(17, 19)]
    } else {
        &[(13, 7), (17, 19), (32, 32)]
    };
    for &(w, h) in dims {
        let pixels = make_gradient_bgra(w, h, 3, 0x80);
        let h_frame = hash_quad_chaskey12_cpu(key1, &pixels, w, h, 0, 0, true);
        let h_slice = hash_quad_slice_chaskey12_cpu(key1, &pixels, w, h, true);
        assert_eq!(h_frame, h_slice);
        assert!(h_frame.has_gpu_domain_bit());
        assert_ne!(h_frame.words()[3] & GPU_HASH_DOMAIN_BIT, 0);

        // Key separation: 1-bit key change produces a completely different hash.
        let h_key2 = hash_quad_slice_chaskey12_cpu(key2, &pixels, w, h, true);
        assert_ne!(h_frame, h_key2);
        assert!(h_key2.has_gpu_domain_bit());

        // Single-bit pixel flip avalanche.
        let mut flipped = pixels;
        flipped[0] ^= 0x01;
        let h_flip = hash_quad_slice_chaskey12_cpu(key1, &flipped, w, h, true);
        assert_ne!(h_frame, h_flip);
    }

    // Xrgb8888 ignores garbage alpha bytes; Argb8888 distinguishes alpha.
    let xrgb_dim = if cfg!(miri) { 9 } else { 17 };
    let mut xrgb_a = make_gradient_bgra(xrgb_dim, xrgb_dim, 9, 0x11);
    let mut xrgb_b = xrgb_a.clone();
    for px in xrgb_b.as_chunks_mut::<4>().0 {
        px[3] = 0xEE;
    }
    let hx_a = hash_quad_slice_chaskey12_cpu(key1, &xrgb_a, xrgb_dim, xrgb_dim, false);
    let hx_b = hash_quad_slice_chaskey12_cpu(key1, &xrgb_b, xrgb_dim, xrgb_dim, false);
    assert_eq!(hx_a, hx_b);
    assert_ne!(
        hash_quad_slice_chaskey12_cpu(key1, &xrgb_a, xrgb_dim, xrgb_dim, true),
        hash_quad_slice_chaskey12_cpu(key1, &xrgb_b, xrgb_dim, xrgb_dim, true),
    );
    // Changing a non-alpha byte changes Xrgb8888 too.
    xrgb_a[2] ^= 1;
    assert_ne!(
        hash_quad_slice_chaskey12_cpu(key1, &xrgb_a, xrgb_dim, xrgb_dim, false),
        hx_b,
    );
}

#[test]
fn test_vram_tile_cache_mirror_probe_backward_shift_eviction_and_delta_cap() {
    assert_eq!(VRAM_CACHE_SLOTS, 16_384);
    assert_eq!(VRAM_CACHE_SLOT_BYTES, 20);
    assert_eq!(VRAM_CACHE_BUFFER_BYTES, 320 * 1024);
    const { assert!(MAX_VRAM_CACHE_DELTAS_PER_FRAME * VRAM_CACHE_SLOT_BYTES <= 1024) };

    let key = GpuTileHashKey::from_words([0xDEAD_BEEF, 0xCAFE_BABE, 0x0123_4567, 0x89AB_CDEF]);
    let mut mirror = VramTileCacheMirror::with_key_and_capacity(key, true, 64);

    // Force wraparound collision chain at slots 16382, 16383, 0, 1.
    let mk_hash = |bucket: u32, salt: u32| {
        GpuTileHash::from_words([bucket, salt, salt ^ 0x5555, 0x1234 | GPU_HASH_DOMAIN_BIT])
    };
    let k0 = MirrorQuadKey::new(mk_hash(16_382, 1), true, 128, 128);
    let k1 = MirrorQuadKey::new(mk_hash(16_382, 2), true, 128, 128);
    let k2 = MirrorQuadKey::new(mk_hash(16_383, 3), true, 128, 128);
    let k3 = MirrorQuadKey::new(mk_hash(16_382, 4), true, 128, 128);

    assert_eq!(mirror.insert(k0, CACHE_QUALITY_LOSSY), None);
    assert_eq!(mirror.insert(k1, CACHE_QUALITY_LOSSLESS), None);
    assert_eq!(mirror.insert(k2, CACHE_QUALITY_LOSSLESS), None);
    assert_eq!(mirror.insert(k3, CACHE_QUALITY_LOSSLESS), None);
    assert_eq!(mirror.occupied(), 4);

    // Quality-rank gating: k0 (Lossy) satisfies Lossy but NOT Lossless until upgraded.
    assert!(mirror.probe(k0.hash, true, CACHE_QUALITY_LOSSY, 128, 128));
    assert!(!mirror.probe(k0.hash, true, CACHE_QUALITY_LOSSLESS, 128, 128));
    assert_eq!(mirror.insert(k0, CACHE_QUALITY_LOSSLESS), None);
    assert!(mirror.probe(k0.hash, true, CACHE_QUALITY_LOSSLESS, 128, 128));
    // Alpha/dimension mismatch never hits.
    assert!(!mirror.probe(k0.hash, false, CACHE_QUALITY_LOSSY, 128, 128));
    assert!(!mirror.probe(k0.hash, true, CACHE_QUALITY_LOSSY, 64, 128));

    // Backward-shift deletion of k0 (head of wraparound chain) must keep k1, k2, k3 reachable.
    assert!(mirror.remove(k0));
    assert!(!mirror.probe(k0.hash, true, CACHE_QUALITY_LOSSY, 128, 128));
    assert!(mirror.probe(k1.hash, true, CACHE_QUALITY_LOSSLESS, 128, 128));
    assert!(mirror.probe(k2.hash, true, CACHE_QUALITY_LOSSLESS, 128, 128));
    assert!(mirror.probe(k3.hash, true, CACHE_QUALITY_LOSSLESS, 128, 128));
    assert_eq!(mirror.occupied(), 3);

    // Saturating a single 8-slot probe window evicts the LRU slot cleanly.
    for i in 0..10u32 {
        let ki = MirrorQuadKey::new(mk_hash(100, i + 10), false, 128, 128);
        let _ = mirror.insert(ki, CACHE_QUALITY_LOSSLESS);
    }
    // Delta batching stays strictly <= 1 KiB with unique slot indices.
    let batch = mirror.drain_pending_deltas(MAX_VRAM_CACHE_DELTAS_PER_FRAME);
    assert!(batch.len() * VRAM_CACHE_SLOT_BYTES <= 1024);
    let mut seen_slots = std::collections::HashSet::new();
    for d in &batch {
        assert!(seen_slots.insert(d.slot_idx), "deltas must be deduplicated");
    }

    // Reset + key rotation clears table and guarantees a distinct key.
    let rotated = mirror.reset_and_rotate_key(true);
    assert_ne!(rotated, key);
    assert_eq!(mirror.occupied(), 0);
    assert!(!mirror.probe(k1.hash, true, CACHE_QUALITY_LOSSY, 128, 128));

    // HostQuadMirror enforces byte budget and reports evicted keys.
    let mut host_cache = HostQuadMirror::new(2 * 16 * 16 * 4);
    let hk1 = MirrorQuadKey::new(mk_hash(1, 1), true, 16, 16);
    let hk2 = MirrorQuadKey::new(mk_hash(2, 2), true, 16, 16);
    let hk3 = MirrorQuadKey::new(mk_hash(3, 3), true, 16, 16);
    assert!(host_cache.insert(hk1, vec![1u8; 1024]).is_empty());
    assert!(host_cache.insert(hk2, vec![2u8; 1024]).is_empty());
    // Touch hk1 so hk2 is LRU.
    assert!(host_cache.get(&hk1).is_some());
    let evicted = host_cache.insert(hk3, vec![3u8; 1024]);
    assert_eq!(evicted, vec![hk2]);
    assert_eq!(host_cache.used_bytes(), 2048);
    assert!(host_cache.contains(&hk1));
    assert!(!host_cache.contains(&hk2));
    assert!(host_cache.contains(&hk3));
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_gpu_chaskey12_cpu_parity_across_formats_and_edges() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let key = GpuTileHashKey::from_words([0xA1B2_C3D4, 0xE5F6_0718, 0x293A_4B5C, 0x6D7E_8F90]);
    engine.configure_tile_cache_mirror_for_test(key, true);

    // 1. Edge-clipped 300x190 Argb8888 (quads: 128x128, 128x128, 44x128, 128x62, 128x62, 44x62).
    let (w, h) = (300u32, 190u32);
    let argb_frame = make_gradient_bgra(w, h, 23, 0x9A);
    let VulkanFrameOutcome::Dirty(d_argb) = engine
        .process_cpu_pixels_with_cache_for_test(
            WlSurfaceId(960),
            1,
            w,
            h,
            &argb_frame,
            BufferFormat::Argb8888,
            true,
            true,
        )
        .unwrap()
    else {
        panic!("argb frame must be Dirty");
    };
    assert_eq!(d_argb.patches.len(), 6);
    for patch in &d_argb.patches {
        assert!(!patch.cache_hit);
        let gpu_hash = patch.gpu_hash.expect("full non-solid quad must be hashed");
        let cpu_hash =
            hash_quad_chaskey12_cpu(key, &argb_frame, w, h, patch.quad_x, patch.quad_y, true);
        assert_eq!(
            gpu_hash, cpu_hash,
            "GPU Chaskey-12 hash must match CPU reference bit-for-bit on Argb8888 quad ({},{}) {}x{}",
            patch.quad_x, patch.quad_y, patch.quad_w, patch.quad_h
        );
    }

    // 2. Xrgb8888 with non-0xFF garbage alpha in input + Y-invert: GPU hash must
    //    match CPU hash on canonicalized top-down shadow pixels bit-for-bit.
    let (xw, yh) = (270u32, 140u32);
    let xrgb_top_down = make_gradient_bgra(xw, yh, 41, 0x37);
    let xrgb_y_inv = flip_rows_bgra(&xrgb_top_down, xw, yh);
    let VulkanFrameOutcome::Dirty(d_xrgb) = engine
        .process_cpu_pixels_for_test(
            WlSurfaceId(961),
            1,
            xw,
            yh,
            &xrgb_y_inv,
            false,
            BufferFormat::Xrgb8888,
            true,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("xrgb y-inv frame must be Dirty");
    };
    for patch in &d_xrgb.patches {
        let gpu_hash = patch.gpu_hash.expect("xrgb quad must be hashed");
        let cpu_hash = hash_quad_chaskey12_cpu(
            key,
            &xrgb_top_down,
            xw,
            yh,
            patch.quad_x,
            patch.quad_y,
            false,
        );
        assert_eq!(
            gpu_hash, cpu_hash,
            "GPU Chaskey-12 hash must match CPU reference on Y-inverted Xrgb8888 quad ({},{})",
            patch.quad_x, patch.quad_y
        );
    }

    // 3. 10-bit A2R10G10B10 IGN-dithered frame: GPU hash matches CPU hash of
    //    the exact dithered shadow pixels read back from VRAM.
    let (w10, h10) = (160u32, 140u32);
    let mut raw10 = Vec::with_capacity((w10 * h10 * 4) as usize);
    for y in 0..h10 {
        for x in 0..w10 {
            let r10 = (x * 6) & 0x3FF;
            let g10 = (y * 7) & 0x3FF;
            let b10 = ((x + y) * 3) & 0x3FF;
            let word = (3u32 << 30) | (r10 << 20) | (g10 << 10) | b10;
            raw10.extend_from_slice(&word.to_le_bytes());
        }
    }
    let sid10 = WlSurfaceId(962);
    let VulkanFrameOutcome::Dirty(d10) = engine
        .process_cpu_pixels_with_vk_format_for_test(
            sid10,
            1,
            w10,
            h10,
            &raw10,
            vk::Format::A2R10G10B10_UNORM_PACK32,
            true,
            BufferFormat::Xrgb8888,
            false,
            true,
            None,
            None,
            false,
        )
        .unwrap()
    else {
        panic!("10-bit frame must be Dirty");
    };
    let (_, shadow10) = engine.readback_shadow_for_test(sid10).unwrap();
    for patch in &d10.patches {
        let gpu_hash = patch.gpu_hash.expect("10-bit quad must be hashed");
        let cpu_hash =
            hash_quad_chaskey12_cpu(key, &shadow10, w10, h10, patch.quad_x, patch.quad_y, false);
        assert_eq!(
            gpu_hash, cpu_hash,
            "GPU Chaskey-12 hash must match dithered shadow CPU reference on 10-bit quad ({},{})",
            patch.quad_x, patch.quad_y
        );
    }
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_vram_tile_cache_tab_switch_90pct_readback_cut_and_eviction_recovery() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(970);
    let (w, h) = (1920u32, 1080u32);
    let meta = make_metadata(w, h, BufferFormat::Argb8888);
    let full_frame_bytes = (w as usize) * (h as usize) * 4;

    let key = GpuTileHashKey::random();
    let mut mirror = VramTileCacheMirror::with_key_and_capacity(key, true, 4096);
    let mut host_cache = HostQuadMirror::new(64 * 1024 * 1024);
    engine.configure_tile_cache_mirror_for_test(key, true);

    let tab_a = render_document_view(w, h, 0, 0);
    // Construct Tab B with unique content per 128x128 quad (unlike periodic 256-px gradients).
    let mut tab_b = render_document_view(w, h, 517, 943);
    for qy in 0..h.div_ceil(128) {
        for qx in 0..w.div_ceil(128) {
            let tag = [
                ((qx * 17 + 11) & 0xFF) as u8,
                ((qy * 29 + 37) & 0xFF) as u8,
                (((qx * 7) ^ (qy * 13)) & 0xFF) as u8,
                0xFF,
            ];
            set_pixel(&mut tab_b, w, qx * 128 + 3, qy * 128 + 5, tag);
        }
    }
    let mut shadow_cpu = vec![0u8; full_frame_bytes];

    let sync_mirror_from_frame = |engine: &mut VulkanComputeEngine,
                                  mirror: &mut VramTileCacheMirror,
                                  host_cache: &mut HostQuadMirror,
                                  shadow: &[u8],
                                  frame: &VulkanDirtyFrame,
                                  quality: u8| {
        for patch in &frame.patches {
            if !patch.cache_hit
                && patch.solid_px.is_none()
                && let Some(hash) = patch.gpu_hash
            {
                let quad_px = extract_quad_pixels_from_buffer(
                    shadow,
                    meta,
                    patch.quad_x,
                    patch.quad_y,
                    patch.quad_w,
                    patch.quad_h,
                )
                .unwrap();
                let mk = MirrorQuadKey::new(hash, true, patch.quad_w, patch.quad_h);
                for ev in host_cache.insert(mk, quad_px) {
                    mirror.remove(ev);
                }
                if let Some(ev) = mirror.insert(mk, quality) {
                    host_cache.remove(&ev);
                }
            }
        }
        while mirror.pending_delta_count() > 0 {
            let deltas = mirror.drain_pending_deltas(MAX_VRAM_CACHE_DELTAS_PER_FRAME);
            assert!(deltas.len() * VRAM_CACHE_SLOT_BYTES <= 1024);
            engine.queue_tile_cache_deltas_for_test(deltas);
        }
    };

    // 1. Frame 1: Cold Tab A (all 135 quads miss and populate the mirror).
    let VulkanFrameOutcome::Dirty(d_a1) = engine
        .process_cpu_pixels_with_cache_for_test(
            sid,
            1,
            w,
            h,
            &tab_a,
            BufferFormat::Argb8888,
            true,
            true,
        )
        .unwrap()
    else {
        panic!("Tab A cold frame must be Dirty");
    };
    let missing_a1 =
        apply_vulkan_frame_with_cache_in_place(&mut shadow_cpu, meta, &d_a1, &mut host_cache)
            .unwrap();
    assert!(missing_a1.is_empty());
    assert_eq!(shadow_cpu, tab_a);
    sync_mirror_from_frame(
        &mut engine,
        &mut mirror,
        &mut host_cache,
        &shadow_cpu,
        &d_a1,
        CACHE_QUALITY_LOSSLESS,
    );

    // 2. Frame 2: Switch to Tab B (uploads <= 1 KiB batches to the 320 KiB VRAM table).
    let VulkanFrameOutcome::Dirty(d_b) = engine
        .process_cpu_pixels_with_cache_for_test(
            sid,
            1,
            w,
            h,
            &tab_b,
            BufferFormat::Argb8888,
            false,
            true,
        )
        .unwrap()
    else {
        panic!("Tab B frame must be Dirty");
    };
    let missing_b =
        apply_vulkan_frame_with_cache_in_place(&mut shadow_cpu, meta, &d_b, &mut host_cache)
            .unwrap();
    assert!(missing_b.is_empty());
    assert_eq!(shadow_cpu, tab_b);
    sync_mirror_from_frame(
        &mut engine,
        &mut mirror,
        &mut host_cache,
        &shadow_cpu,
        &d_b,
        CACHE_QUALITY_LOSSLESS,
    );
    // Drain the queued <= 1 KiB batches across idle frames (0 B pixel transfer each).
    for _ in 0..8 {
        let out = engine
            .process_cpu_pixels_with_cache_for_test(
                sid,
                1,
                w,
                h,
                &tab_b,
                BufferFormat::Argb8888,
                false,
                true,
            )
            .unwrap();
        assert_eq!(out, VulkanFrameOutcome::Unchanged);
    }

    // 3. Frame 3: Switch back to Tab A with one mutated status-bar quad (0, 0).
    let mut tab_a_mut = tab_a.clone();
    for dy in 0..128u32 {
        for dx in 0..128u32 {
            set_pixel(
                &mut tab_a_mut,
                w,
                dx,
                dy,
                [((dx * 3) & 0xFF) as u8, ((dy * 5) & 0xFF) as u8, 0xEE, 0xFF],
            );
        }
    }
    let VulkanFrameOutcome::Dirty(d_a2) = engine
        .process_cpu_pixels_with_cache_for_test(
            sid,
            1,
            w,
            h,
            &tab_a_mut,
            BufferFormat::Argb8888,
            false,
            true,
        )
        .unwrap()
    else {
        panic!("Tab A switch-back must be Dirty");
    };
    let cache_hits = d_a2.patches.iter().filter(|p| p.cache_hit).count();
    let staging_bytes = d_a2.packed_pixels.len();
    let reduction_pct = (1.0 - (staging_bytes as f64 / full_frame_bytes as f64)) * 100.0;
    println!(
        "68.6.A 1080p tab-switch: {cache_hits}/{} cache hits, staging={staging_bytes} B vs full={full_frame_bytes} B ({reduction_pct:.2}% reduction)",
        d_a2.patches.len()
    );
    assert!(
        cache_hits >= 130,
        "expected >= 130/135 VRAM cache hits on Tab A switch-back, got {cache_hits}"
    );
    assert!(
        staging_bytes * 10 <= full_frame_bytes,
        "Tab A switch-back staging {staging_bytes} B must achieve >= 90% reduction vs {full_frame_bytes} B"
    );
    let missing_a2 =
        apply_vulkan_frame_with_cache_in_place(&mut shadow_cpu, meta, &d_a2, &mut host_cache)
            .unwrap();
    assert!(missing_a2.is_empty());
    assert_eq!(shadow_cpu, tab_a_mut);

    // 4. Eviction-race recovery: drop 2 Tab B quads from `host_cache` only
    //    (leaving VRAM mirror warm) and switch back to Tab B; recover ONLY those
    //    2 rects via `readback_shadow_rects_for_test` and verify bit-exact pixels.
    let evict_q0 = MirrorQuadKey::new(
        hash_quad_chaskey12_cpu(key, &tab_b, w, h, 2, 3, true),
        true,
        128,
        128,
    );
    let evict_q1 = MirrorQuadKey::new(
        hash_quad_chaskey12_cpu(key, &tab_b, w, h, 5, 4, true),
        true,
        128,
        128,
    );
    host_cache.remove(&evict_q0);
    host_cache.remove(&evict_q1);

    let VulkanFrameOutcome::Dirty(d_b2) = engine
        .process_cpu_pixels_with_cache_for_test(
            sid,
            1,
            w,
            h,
            &tab_b,
            BufferFormat::Argb8888,
            false,
            true,
        )
        .unwrap()
    else {
        panic!("Tab B switch-back must be Dirty");
    };
    assert_eq!(
        d_b2.packed_pixels.len(),
        0,
        "100% VRAM cache hit on Tab B must transfer 0 staging bytes"
    );
    let missing_rects =
        apply_vulkan_frame_with_cache_in_place(&mut shadow_cpu, meta, &d_b2, &mut host_cache)
            .unwrap();
    assert_eq!(missing_rects.len(), 2);
    let (rb_meta, recovered_bufs) = engine
        .readback_shadow_rects_for_test(sid, &missing_rects)
        .unwrap();
    assert_eq!(rb_meta, meta);
    for (rect, buf) in missing_rects.iter().zip(recovered_bufs.iter()) {
        splice_rect_pixels_into_buffer(&mut shadow_cpu, meta, *rect, buf).unwrap();
    }
    assert_eq!(shadow_cpu, tab_b);

    // 5. Quality-rank gating: insert a 256x128 surface at CACHE_QUALITY_LOSSY.
    //    `require_lossless = true` must miss (0 hits); `require_lossless = false` must hit!
    let sid_q = WlSurfaceId(971);
    let q_frame1 = make_gradient_bgra(256, 128, 12, 0xFF);
    let q_frame2 = make_gradient_bgra(256, 128, 99, 0xFF);
    let VulkanFrameOutcome::Dirty(dq1) = engine
        .process_cpu_pixels_with_cache_for_test(
            sid_q,
            1,
            256,
            128,
            &q_frame1,
            BufferFormat::Argb8888,
            true,
            false,
        )
        .unwrap()
    else {
        panic!("dq1 must be Dirty");
    };
    for p in &dq1.patches {
        let mk = MirrorQuadKey::new(p.gpu_hash.unwrap(), true, p.quad_w, p.quad_h);
        mirror.insert(mk, CACHE_QUALITY_LOSSY);
    }
    let deltas = mirror.drain_pending_deltas(MAX_VRAM_CACHE_DELTAS_PER_FRAME);
    engine.queue_tile_cache_deltas_for_test(deltas);
    let _ = engine
        .process_cpu_pixels_with_cache_for_test(
            sid_q,
            1,
            256,
            128,
            &q_frame2,
            BufferFormat::Argb8888,
            false,
            false,
        )
        .unwrap();
    let VulkanFrameOutcome::Dirty(dq_lossless) = engine
        .process_cpu_pixels_with_cache_for_test(
            sid_q,
            1,
            256,
            128,
            &q_frame1,
            BufferFormat::Argb8888,
            false,
            true,
        )
        .unwrap()
    else {
        panic!("dq_lossless must be Dirty");
    };
    assert_eq!(
        dq_lossless.patches.iter().filter(|p| p.cache_hit).count(),
        0,
        "Lossy-only VRAM mirror entry must not satisfy a require_lossless frame"
    );
    let _ = engine
        .process_cpu_pixels_with_cache_for_test(
            sid_q,
            1,
            256,
            128,
            &q_frame2,
            BufferFormat::Argb8888,
            false,
            false,
        )
        .unwrap();
    let VulkanFrameOutcome::Dirty(dq_lossy) = engine
        .process_cpu_pixels_with_cache_for_test(
            sid_q,
            1,
            256,
            128,
            &q_frame1,
            BufferFormat::Argb8888,
            false,
            false,
        )
        .unwrap()
    else {
        panic!("dq_lossy must be Dirty");
    };
    assert_eq!(
        dq_lossy.patches.iter().filter(|p| p.cache_hit).count(),
        2,
        "Lossy VRAM mirror entries must hit when require_lossless = false"
    );
    assert_eq!(dq_lossy.packed_pixels.len(), 0);

    // 6. Reset + CSPRNG key rotation clears VRAM table -> 0 hits on previously cached frame.
    let new_key = mirror.reset_and_rotate_key(true);
    assert_ne!(new_key, key);
    engine.configure_tile_cache_mirror_for_test(new_key, true);
    let VulkanFrameOutcome::Dirty(d_after_reset) = engine
        .process_cpu_pixels_with_cache_for_test(
            sid,
            1,
            w,
            h,
            &tab_a,
            BufferFormat::Argb8888,
            false,
            true,
        )
        .unwrap()
    else {
        panic!("post-reset frame must be Dirty");
    };
    assert_eq!(
        d_after_reset.patches.iter().filter(|p| p.cache_hit).count(),
        0,
        "VRAM cache reset + key rotation must yield 0 stale cache hits"
    );
    engine.context().assert_no_validation_errors();
}

// ---------------------------------------------------------------------------
// Vulkan Video hardware encode: Miri-safe ABI, state-machine, and stub-fp tests
// ---------------------------------------------------------------------------

#[test]
fn test_vk_khr_video_encode_av1_abi_sizes_and_offsets() {
    assert_eq!(mem::size_of::<BgraToNv12PushConstants>(), 60);
    assert_eq!(BGRA_TO_NV12_FLAG_FULL_RANGE, 1 << 0);
    assert_eq!(BGRA_TO_NV12_FLAG_DOWNSCALE_2X, 1 << 1);
    assert_eq!(BGRA_TO_NV12_FLAG_DIRECT_SAMPLED, 1 << 2);
    assert_eq!(BGRA_TO_NV12_FLAG_Y_INVERT, 1 << 3);
    assert_eq!(BGRA_TO_NV12_FLAG_DITHER_10BIT, 1 << 4);
    assert_eq!(BGRA_TO_NV12_FLAG_WRITE_DELTA_QP, 1 << 5);
    assert_eq!(BGRA_TO_NV12_FLAG_SHARP_YUV, 1 << 6);

    assert_eq!(mem::size_of::<Nv12ToBgraPushConstants>(), 16);
    assert_eq!(NV12_TO_BGRA_FLAG_FULL_RANGE, 1 << 0);
    assert_eq!(NV12_TO_BGRA_FLAG_BT601, 1 << 1);
    assert_eq!(NV12_TO_BGRA_FLAG_Y_INVERT, 1 << 2);

    assert_eq!(mem::size_of::<StdVideoEncodeAV1DecoderModelInfo>(), 8);
    assert_eq!(mem::align_of::<StdVideoEncodeAV1DecoderModelInfo>(), 4);
    assert_eq!(mem::size_of::<StdVideoEncodeAV1ExtensionHeader>(), 2);
    assert_eq!(mem::align_of::<StdVideoEncodeAV1ExtensionHeader>(), 1);
    assert_eq!(
        mem::size_of::<StdVideoEncodeAV1OperatingPointInfoFlags>(),
        4
    );
    assert_eq!(
        StdVideoEncodeAV1OperatingPointInfoFlags::LOW_DELAY_MODE_FLAG,
        0x2
    );
    assert_eq!(mem::size_of::<StdVideoEncodeAV1OperatingPointInfo>(), 20);
    assert_eq!(mem::align_of::<StdVideoEncodeAV1OperatingPointInfo>(), 4);
    assert_eq!(offset_of!(StdVideoEncodeAV1OperatingPointInfo, flags), 0);
    assert_eq!(
        offset_of!(StdVideoEncodeAV1OperatingPointInfo, operating_point_idc),
        4
    );
    assert_eq!(
        offset_of!(StdVideoEncodeAV1OperatingPointInfo, seq_level_idx),
        6
    );
    assert_eq!(offset_of!(StdVideoEncodeAV1OperatingPointInfo, seq_tier), 7);
    assert_eq!(
        offset_of!(StdVideoEncodeAV1OperatingPointInfo, decoder_buffer_delay),
        8
    );
    assert_eq!(
        offset_of!(StdVideoEncodeAV1OperatingPointInfo, encoder_buffer_delay),
        12
    );
    assert_eq!(
        offset_of!(
            StdVideoEncodeAV1OperatingPointInfo,
            initial_display_delay_minus_1
        ),
        16
    );

    assert_eq!(mem::size_of::<StdVideoEncodeAV1PictureInfoFlags>(), 4);
    assert_eq!(StdVideoEncodeAV1PictureInfoFlags::ERROR_RESILIENT_MODE, 0x1);
    assert_eq!(
        StdVideoEncodeAV1PictureInfoFlags::ALLOW_SCREEN_CONTENT_TOOLS,
        1 << 4
    );
    assert_eq!(StdVideoEncodeAV1PictureInfoFlags::FORCE_INTEGER_MV, 1 << 6);
    assert_eq!(StdVideoEncodeAV1PictureInfoFlags::ALLOW_INTRABC, 1 << 9);
    assert_eq!(StdVideoEncodeAV1PictureInfoFlags::DELTA_Q_PRESENT, 1 << 18);
    assert_eq!(StdVideoEncodeAV1PictureInfoFlags::SHOW_FRAME, 0x0800_0000);
    assert_eq!(mem::size_of::<StdVideoEncodeAV1ReferenceInfoFlags>(), 4);
    assert_eq!(mem::size_of::<VkVideoEncodeAV1QIndexKHR>(), 12);
    assert_eq!(mem::align_of::<VkVideoEncodeAV1QIndexKHR>(), 4);
    assert_eq!(mem::size_of::<VkVideoEncodeAV1FrameSizeKHR>(), 12);
    assert_eq!(mem::align_of::<VkVideoEncodeAV1FrameSizeKHR>(), 4);

    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(mem::size_of::<StdVideoEncodeAV1PictureInfo>(), 152);
        assert_eq!(mem::align_of::<StdVideoEncodeAV1PictureInfo>(), 8);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, pTileInfo), 80);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, pLoopFilter), 104);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, pGlobalMotion), 128);
        assert_eq!(mem::size_of::<StdVideoEncodeAV1ReferenceInfo>(), 24);
        assert_eq!(
            mem::size_of::<VkPhysicalDeviceVideoEncodeAV1FeaturesKHR>(),
            24
        );
        assert_eq!(mem::size_of::<VkVideoEncodeAV1CapabilitiesKHR>(), 128);
        assert_eq!(mem::size_of::<VkVideoEncodeAV1SessionCreateInfoKHR>(), 24);
        assert_eq!(
            mem::size_of::<VkVideoEncodeAV1SessionParametersCreateInfoKHR>(),
            48
        );
        assert_eq!(mem::size_of::<VkVideoEncodeAV1PictureInfoKHR>(), 80);
        assert_eq!(mem::size_of::<VkVideoEncodeAV1DpbSlotInfoKHR>(), 24);
        assert_eq!(mem::size_of::<VkVideoEncodeAV1ProfileInfoKHR>(), 24);
        assert_eq!(mem::size_of::<VkVideoEncodeAV1RateControlInfoKHR>(), 40);
        assert_eq!(
            mem::size_of::<VkVideoEncodeAV1RateControlLayerInfoKHR>(),
            64
        );
    }
}

fn make_test_codec_caps(
    codec: VideoCodec,
    min_w: u32,
    min_h: u32,
    max_w: u32,
    max_h: u32,
    gran_w: u32,
    gran_h: u32,
) -> VideoEncodeCodecCaps {
    VideoEncodeCodecCaps {
        codec,
        tuning_mode: vk::VideoEncodeTuningModeKHR::ULTRA_LOW_LATENCY,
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
        min_bitstream_buffer_size_alignment: 4096,
        max_dpb_slots: 8,
        max_active_reference_pictures: 4,
        rate_control_modes: vk::VideoEncodeRateControlModeFlagsKHR::CBR
            | vk::VideoEncodeRateControlModeFlagsKHR::VBR,
        max_quality_levels: 5,
        selected_quality_level: 0,
        preferred_constant_qp: Some(24),
        preferred_constant_qindex: Some(112),
        nv12_supports_storage: true,
        std_header_version: vk::ExtensionProperties::default(),
        av1_max_level: vk::native::StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_1,
        av1_max_tiles: vk::Extent2D {
            width: 8,
            height: 8,
        },
        av1_min_tile_size: vk::Extent2D {
            width: 256,
            height: 256,
        },
        av1_max_tile_size: vk::Extent2D {
            width: 4096,
            height: 2304,
        },
        av1_min_qindex: 20,
        av1_max_qindex: 235,
        av1_requires_gop_remaining_frames: false,
        h264_profile_idc: vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH,
        h264_max_level: vk::native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_1,
        h264_min_qp: 10,
        h264_max_qp: 48,
        h264_requires_gop_remaining_frames: false,
        h264_std_syntax_flags: vk::VideoEncodeH264StdFlagsKHR::TRANSFORM_8X8_MODE_FLAG_SET,
        h265_max_level: vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1,
        h265_min_qp: 10,
        h265_max_qp: 48,
        h265_max_tiles: vk::Extent2D {
            width: 4,
            height: 4,
        },
        h265_requires_gop_remaining_frames: false,
        h265_std_syntax_flags: vk::VideoEncodeH265StdFlagsKHR::TRANSFORM_SKIP_ENABLED_FLAG_SET,
        intra_refresh: None,
        quantization_delta_map: None,
    }
}

#[test]
fn test_video_encode_align_coded_extent_granularity_and_w7_h264_floor() {
    let caps_64 = make_test_codec_caps(VideoCodec::Av1, 64, 64, 4096, 4096, 64, 64);
    assert_eq!(align_coded_extent(130, 70, &caps_64).unwrap(), (192, 128));
    assert_eq!(
        align_coded_extent(1920, 1080, &caps_64).unwrap(),
        (1920, 1088)
    );
    assert_eq!(
        align_coded_extent(3840, 2160, &caps_64).unwrap(),
        (3840, 2176)
    );
    assert!(align_coded_extent(0, 128, &caps_64).is_err());
    assert!(align_coded_extent(4097, 128, &caps_64).is_err());

    // `W7`: H.264 hardware tracker limits clamp `min_coded_{width,height}` to
    // `>= 128` even when a driver advertises `16x16` or `64x64`, while AV1 and
    // H.265 preserve their driver-reported minimum coded dimensions.
    let caps_h264 = make_test_codec_caps(VideoCodec::H264, 64, 64, 3840, 2160, 16, 16);
    let h264_limits = caps_h264.tracker_limits();
    assert_eq!(h264_limits.min_coded_width, H264_HW_MIN_CODED_DIM);
    assert_eq!(h264_limits.min_coded_height, H264_HW_MIN_CODED_DIM);
    assert_eq!(caps_64.tracker_limits().min_coded_width, 64);
    assert_eq!(caps_64.tracker_limits().min_coded_height, 64);

    assert_eq!(
        align_coded_extent(1920, 1080, &caps_h264).unwrap(),
        (1920, 1088)
    );
    assert_eq!(
        align_coded_extent(3840, 2160, &caps_h264).unwrap(),
        (3840, 2160)
    );
    assert!(align_coded_extent(3840, 2162, &caps_h264).is_err());
}

#[test]
fn test_dpb_ring_state_infinite_gop_counter_wrap_intra_refresh_and_reset() {
    // Infinite GOP (`Item 4` + `V2`): no forced 240-frame IDR, clean H.264
    // `frame_num` wrap (`255 -> 0`) with monotonic `poc` (`510 -> 512`), AV1
    // `order_hint` wrap (`255 -> 0`), and periodic cyclic intra-refresh waves.
    let mut dpb = DpbRingState::new(Some(4));

    let f0 = dpb.plan_frame(false);
    assert!(f0.is_idr);
    assert!(f0.needs_session_reset);
    assert_eq!(f0.setup_slot, 0);
    assert_eq!(f0.ref_slot, None);
    assert_eq!(f0.intra_refresh, None);
    dpb.commit_frame(f0);

    // Advance 305 inter frames (crossing both old 240-frame cliff AND 256 wrap
    // AND triggering the 300-frame cyclic intra-refresh wave).
    let mut saw_frame_240 = false;
    let mut saw_wrap_256 = false;
    let mut ir_indices = Vec::new();
    for step in 1..=305u32 {
        let p = dpb.plan_frame(false);
        assert!(
            !p.is_idr,
            "infinite GOP must not inject forced IDR at frame {step}"
        );
        assert_eq!(p.frame_num, step % H264_MAX_FRAME_NUM);
        assert_eq!(p.poc, (step as i32) * 2);
        assert_eq!(p.order_hint, (step & 0xFF) as u8);
        let rps = build_h265_short_term_ref_pic_set(p);
        assert_eq!(rps.num_negative_pics, 1);
        assert_eq!(rps.delta_poc_s0_minus1[0], 1);
        if step == 240 {
            saw_frame_240 = true;
        }
        if step == 256 {
            saw_wrap_256 = true;
            assert_eq!(p.frame_num, 0);
            assert_eq!(p.prev_frame_num, 255);
            assert_eq!(p.poc, 512);
            assert_eq!(p.prev_poc, 510);
            assert_eq!(p.order_hint, 0);
            assert_eq!(p.prev_order_hint, 255);
        }
        if let Some(ir) = p.intra_refresh {
            assert_eq!(ir.cycle_duration, 4);
            assert_eq!(ir.dirty_reference_regions, 4 - ir.index);
            ir_indices.push(ir.index);
        }
        dpb.commit_frame(p);
    }
    assert!(saw_frame_240);
    assert!(saw_wrap_256);
    assert_eq!(ir_indices, vec![0, 1, 2, 3]);

    // Check AV1 reference arrays track per-slot order hints cleanly.
    let f_next = dpb.plan_frame(false);
    let (ref_oh, ref_idx) = build_av1_ref_arrays(f_next);
    assert_eq!(ref_idx, [f_next.ref_slot.unwrap() as i8; 7]);
    assert_eq!(ref_oh[f_next.ref_slot.unwrap()], f_next.prev_order_hint);

    // Explicit `force_keyframe` emits IDR with incremented `idr_pic_id` and no reset.
    let f_pli = dpb.plan_frame(true);
    assert!(f_pli.is_idr);
    assert!(!f_pli.needs_session_reset);
    assert_eq!(f_pli.idr_pic_id, 1);
    dpb.commit_frame(f_pli);

    // Explicit `reset()` forces both IDR and `needs_session_reset`.
    dpb.reset();
    let f_reset = dpb.plan_frame(false);
    assert!(f_reset.is_idr);
    assert!(f_reset.needs_session_reset);
    assert_eq!(f_reset.idr_pic_id, 2);
}

#[test]
fn test_rate_control_quality_tiles_qmap_and_intra_refresh_helpers() {
    // `SM4`: prefers VBR with tight 2-frame VBV (`33..=120 ms`) over CBR (`100 ms`)
    // over DISABLED (`0 ms` VBV per `V6`).
    let vbr = RateControlPlan::compute(
        vk::VideoEncodeRateControlModeFlagsKHR::CBR | vk::VideoEncodeRateControlModeFlagsKHR::VBR,
        8_000,
        60,
    );
    assert_eq!(
        vbr.mode.as_raw(),
        vk::VideoEncodeRateControlModeFlagsKHR::VBR.as_raw()
    );
    assert_eq!(vbr.average_bitrate_bps, 8_000_000);
    assert_eq!(vbr.max_bitrate_bps, 10_000_000);
    assert_eq!(vbr.virtual_buffer_size_ms, 33);
    assert_eq!(vbr.initial_virtual_buffer_size_ms, 16);

    let cbr = RateControlPlan::compute(vk::VideoEncodeRateControlModeFlagsKHR::CBR, 8_000, 60);
    assert_eq!(
        cbr.mode.as_raw(),
        vk::VideoEncodeRateControlModeFlagsKHR::CBR.as_raw()
    );
    assert_eq!(cbr.average_bitrate_bps, 8_000_000);
    assert_eq!(cbr.max_bitrate_bps, 8_000_000);
    assert_eq!(cbr.virtual_buffer_size_ms, 100);

    let dis = RateControlPlan::compute(vk::VideoEncodeRateControlModeFlagsKHR::empty(), 0, 0);
    assert_eq!(
        dis.mode.as_raw(),
        vk::VideoEncodeRateControlModeFlagsKHR::DISABLED.as_raw()
    );
    assert_eq!(dis.virtual_buffer_size_ms, 0);
    assert_eq!(dis.initial_virtual_buffer_size_ms, 0);
    assert_eq!(dis.frame_rate_numerator, 1);

    let slight = RateControlPlan::compute(vk::VideoEncodeRateControlModeFlagsKHR::VBR, 8_200, 60);
    assert!(!slight.should_reconfigure(Some(&vbr)));
    let larger = RateControlPlan::compute(vk::VideoEncodeRateControlModeFlagsKHR::VBR, 8_500, 60);
    assert!(larger.should_reconfigure(Some(&vbr)));

    // Quality level, QP clamp, tile columns, intra-refresh, and delta-QP helpers.
    assert_eq!(select_quality_level(1, false), 0);
    assert_eq!(select_quality_level(5, false), 0);
    assert_eq!(select_quality_level(5, true), 2);

    let caps_av1 = make_test_codec_caps(VideoCodec::Av1, 64, 64, 4096, 4096, 64, 64);
    assert_eq!(clamp_av1_constant_qindex(&caps_av1), 112);
    assert_eq!(clamp_constant_qp(Some(60), 10, 48), 48);
    assert_eq!(clamp_constant_qp(Some(2), 10, 48), 10);
    assert_eq!(choose_av1_tile_cols(640, 480, &caps_av1), 1);
    assert_eq!(choose_av1_tile_cols(1920, 1088, &caps_av1), 2);
    assert_eq!(choose_av1_tile_cols(3840, 2176, &caps_av1), 4);
    assert_eq!(choose_h265_tile_cols(640, 4), 1);
    assert_eq!(choose_h265_tile_cols(1920, 4), 2);
    assert_eq!(choose_h265_tile_cols(3840, 4), 4);
    assert_eq!(choose_h265_tile_cols(3840, 2), 2);

    assert_eq!(
        select_intra_refresh_mode(
            VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_BASED_BIT_KHR
                | VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_ROW_BASED_BIT_KHR
        ),
        VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_ROW_BASED_BIT_KHR
    );
    assert_eq!(
        select_intra_refresh_mode(VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_COLUMN_BASED_BIT_KHR),
        VIDEO_ENCODE_INTRA_REFRESH_MODE_BLOCK_COLUMN_BASED_BIT_KHR
    );
    assert_eq!(
        select_intra_refresh_mode(VIDEO_ENCODE_INTRA_REFRESH_MODE_NONE_KHR),
        VIDEO_ENCODE_INTRA_REFRESH_MODE_NONE_KHR
    );

    assert!(is_supported_qp_texel_size(vk::Extent2D {
        width: 16,
        height: 16
    }));
    assert!(is_supported_qp_texel_size(vk::Extent2D {
        width: 8,
        height: 32
    }));
    assert!(!is_supported_qp_texel_size(vk::Extent2D {
        width: 64,
        height: 64
    }));
    assert!(!is_supported_qp_texel_size(vk::Extent2D {
        width: 12,
        height: 12
    }));
    let qmap = QuantizationDeltaMapCaps {
        texel_size: vk::Extent2D {
            width: 16,
            height: 16,
        },
        max_extent: vk::Extent2D {
            width: 512,
            height: 512,
        },
        min_delta: -12,
        max_delta: 12,
    };
    assert_eq!(choose_text_delta_qp(VideoCodec::Av1, qmap), -12);
    assert_eq!(choose_text_delta_qp(VideoCodec::H264, qmap), -6);
}

#[test]
fn test_bitstream_sequence_header_filler_stripping_and_idr_assembly() {
    // AV1: OBU_SEQUENCE_HEADER (type 1 = 0x0A), OBU_TD (0x12 0x00), OBU_PADDING (type 15 = 0x7A).
    let av1_seq_hdr = [0x0Au8, 0x02, 0xAA, 0xBB];
    let av1_td_seq = [0x12u8, 0x00, 0x0A, 0x01, 0xCC, 0x32, 0x01, 0xDD];
    let av1_frame_only = [0x32u8, 0x02, 0x11, 0x22];
    let av1_with_padding = [0x32u8, 0x02, 0x11, 0x22, 0x7A, 0x03, 0x00, 0x00, 0x00];
    assert!(has_leading_sequence_header(VideoCodec::Av1, &av1_seq_hdr));
    assert!(has_leading_sequence_header(VideoCodec::Av1, &av1_td_seq));
    assert!(!has_leading_sequence_header(
        VideoCodec::Av1,
        &av1_frame_only
    ));
    assert!(matches!(
        strip_filler_units(VideoCodec::Av1, &av1_frame_only),
        Cow::Borrowed(_)
    ));
    assert_eq!(
        strip_filler_units(VideoCodec::Av1, &av1_with_padding).as_ref(),
        &av1_frame_only
    );

    let mut expected_av1 = av1_seq_hdr.to_vec();
    expected_av1.extend_from_slice(&av1_frame_only);
    assert_eq!(
        assemble_encoded_frame(VideoCodec::Av1, true, &av1_seq_hdr, &av1_with_padding).unwrap(),
        expected_av1
    );
    assert_eq!(
        assemble_encoded_frame(VideoCodec::Av1, true, &av1_seq_hdr, &av1_td_seq).unwrap(),
        av1_td_seq.to_vec()
    );
    assert_eq!(
        assemble_encoded_frame(VideoCodec::Av1, false, &av1_seq_hdr, &av1_frame_only).unwrap(),
        av1_frame_only.to_vec()
    );

    // H.264: Annex-B SPS (NAL 7 = 0x67), IDR (NAL 5 = 0x65), Filler (NAL 12 = 0x0C).
    let h264_sps_pps = [
        0x00u8, 0x00, 0x00, 0x01, 0x67, 0x4D, 0x00, 0x00, 0x01, 0x68, 0xEE,
    ];
    let h264_idr = [0x00u8, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84];
    let h264_idr_with_filler = [
        0x00u8, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00, 0x00, 0x00, 0x01, 0x0C, 0xFF, 0xFF, 0x80,
    ];
    assert!(has_leading_sequence_header(VideoCodec::H264, &h264_sps_pps));
    assert!(!has_leading_sequence_header(VideoCodec::H264, &h264_idr));
    assert!(matches!(
        strip_filler_units(VideoCodec::H264, &h264_idr),
        Cow::Borrowed(_)
    ));
    assert_eq!(
        strip_filler_units(VideoCodec::H264, &h264_idr_with_filler).as_ref(),
        &h264_idr
    );
    let assembled_264 =
        assemble_encoded_frame(VideoCodec::H264, true, &h264_sps_pps, &h264_idr_with_filler)
            .unwrap();
    assert!(assembled_264.starts_with(&h264_sps_pps));
    assert!(assembled_264.ends_with(&h264_idr));

    // H.265: Annex-B VPS (NUT 32 -> 0x40), IDR (NUT 19 -> 0x26), FD_NUT (NUT 38 -> 0x4C).
    let h265_vps = [0x00u8, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C];
    let h265_idr = [0x00u8, 0x00, 0x00, 0x01, 0x26, 0x01, 0xAF];
    let h265_idr_with_filler = [
        0x00u8, 0x00, 0x00, 0x01, 0x26, 0x01, 0xAF, 0x00, 0x00, 0x01, 0x4C, 0x01, 0xFF, 0x80,
    ];
    assert!(has_leading_sequence_header(VideoCodec::H265, &h265_vps));
    assert!(!has_leading_sequence_header(VideoCodec::H265, &h265_idr));
    assert_eq!(
        strip_filler_units(VideoCodec::H265, &h265_idr_with_filler).as_ref(),
        &h265_idr
    );
    let assembled_265 =
        assemble_encoded_frame(VideoCodec::H265, true, &h265_vps, &h265_idr_with_filler).unwrap();
    assert!(assembled_265.starts_with(&h265_vps));
    assert!(assembled_265.ends_with(&h265_idr));

    assert!(assemble_encoded_frame(VideoCodec::Av1, true, &av1_seq_hdr, &[]).is_err());
}

#[test]
fn test_codec_parameter_bundles_cm3_sm1_sm4_h264_high_h265_tiles() {
    // `SM1` + `CM3`: AV1 sequence header uses coded dimensions `(1920, 1088)`
    // and `TC_SRGB (13)` transfer characteristics.
    let av1_full = Av1SequenceHeaderBundle::build(
        1920,
        1088,
        VideoColorSpace::Bt709Full,
        60,
        vk::native::StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_1,
    );
    assert_eq!(av1_full.color_config.flags.color_range(), 1);
    assert_eq!(
        av1_full.color_config.transfer_characteristics,
        vk::native::StdVideoAV1TransferCharacteristics_STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_SRGB
    );
    assert_eq!(av1_full.max_frame_width_minus_1, 1919);
    assert_eq!(av1_full.max_frame_height_minus_1, 1087);
    let av1_seq = av1_full.sequence_header();
    assert_eq!(av1_seq.max_frame_height_minus_1, 1087);

    // `CM3` + `SM4` + `V4`: H.264 HIGH + `transform_8x8_mode_flag`, `TC_SRGB (13)`,
    // `chroma_loc_info_present_flag = 1` (`Type1` center), `max_dec_frame_buffering = 1`.
    let h264_lim = H264ParamsBundle::build(
        1920,
        1080,
        1920,
        1088,
        VideoColorSpace::Bt709Limited,
        60,
        vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH,
        vk::native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_1,
        true,
    );
    assert_eq!(h264_lim.vui.flags.video_full_range_flag(), 0);
    assert_eq!(h264_lim.vui.transfer_characteristics, 13);
    assert_eq!(h264_lim.vui.flags.chroma_loc_info_present_flag(), 1);
    assert_eq!(h264_lim.vui.chroma_sample_loc_type_top_field, 1);
    assert_eq!(h264_lim.vui.chroma_sample_loc_type_bottom_field, 1);
    assert_eq!(h264_lim.vui.max_dec_frame_buffering, 1);
    assert_eq!(h264_lim.vui.max_num_reorder_frames, 0);
    assert_eq!(h264_lim.pps.flags.transform_8x8_mode_flag(), 1);
    assert_eq!(h264_lim.crop_right, 0);
    assert_eq!(h264_lim.crop_bottom, 4);
    assert_eq!(h264_lim.sps().flags.frame_cropping_flag(), 1);

    // `CM3` + `Item 4`: H.265 `TC_SRGB (13)`, `chroma_loc = Type1`, uniform
    // multi-column tiles, `transform_skip_enabled_flag`, and HEVC-correct
    // `max_dec_pic_buffering_minus1[0] = 1`.
    let h265_full = H265ParamsBundle::build(
        1920,
        1080,
        1920,
        1088,
        VideoColorSpace::Bt709Full,
        60,
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1,
        4,
        true,
    );
    assert_eq!(h265_full.vui.flags.video_full_range_flag(), 1);
    assert_eq!(h265_full.vui.transfer_characteristics, 13);
    assert_eq!(h265_full.vui.flags.chroma_loc_info_present_flag(), 1);
    assert_eq!(h265_full.vui.chroma_sample_loc_type_top_field, 1);
    assert_eq!(h265_full.vui.chroma_sample_loc_type_bottom_field, 1);
    assert_eq!(h265_full.dpb_mgr.max_dec_pic_buffering_minus1[0], 1);
    assert_eq!(h265_full.pps.flags.tiles_enabled_flag(), 1);
    assert_eq!(h265_full.pps.flags.uniform_spacing_flag(), 1);
    assert_eq!(h265_full.pps.num_tile_columns_minus1, 1);
    assert_eq!(h265_full.pps.flags.transform_skip_enabled_flag(), 1);
    assert_eq!(h265_full.conf_bottom, 4);
    assert_eq!(h265_full.sps().flags.conformance_window_flag(), 1);
}

#[test]
fn test_partition_video_dirty_quads_and_shadow_readback_metas() {
    let make_meta =
        |qx: u32, qy: u32, min_x: u32, min_y: u32, max_x: u32, max_y: u32, flags: u32| {
            DirtyQuadMeta {
                quad_x: qx,
                quad_y: qy,
                min_x,
                min_y,
                max_x,
                max_y,
                staging_byte_offset: 0,
                staging_byte_len: 0,
                solid_px: 0xFF11_2233,
                flags,
                quad_w: QUAD_W,
                quad_h: QUAD_H,
                hash0: 0,
                hash1: 0,
                hash2: 0,
                hash3: 0,
            }
        };

    let dst_rect = VideoRect {
        x: 128,
        y: 128,
        width: 256,
        height: 128,
    };
    let inside_opaque = make_meta(1, 1, 0, 0, 15, 9, META_FLAG_ALL_OPAQUE);
    let outside_solid = make_meta(0, 0, 0, 0, 3, 3, META_FLAG_ALL_OPAQUE | META_FLAG_IS_SOLID);
    let outside_text = make_meta(3, 1, 4, 2, 13, 6, META_FLAG_ALL_OPAQUE);

    let part = partition_video_dirty_quads(
        &[inside_opaque, outside_solid, outside_text],
        dst_rect,
        false,
        true,
    )
    .unwrap();
    assert_eq!(part.inside_dirty_pixels, 160);
    assert!(!part.translucent_inside);
    assert!(!part.straddles_boundary);
    assert_eq!(part.outside_metas.len(), 2);
    assert_eq!(part.outside_metas[0].staging_byte_offset, 0);
    assert_eq!(part.outside_metas[0].staging_byte_len, 64);
    assert_eq!(part.outside_metas[1].staging_byte_offset, 64);
    assert_eq!(part.outside_metas[1].staging_byte_len, 200);
    assert_eq!(part.outside_staging_bytes, 264);
    assert!(
        plan_dirty_quad_patches(&part.outside_metas, 512, 256, part.outside_staging_bytes).is_ok()
    );

    let inside_trans = make_meta(2, 1, 0, 0, 7, 7, 0);
    let part_trans = partition_video_dirty_quads(&[inside_trans], dst_rect, false, true).unwrap();
    assert!(part_trans.translucent_inside);

    let unaligned_rect = VideoRect {
        x: 64,
        y: 64,
        width: 256,
        height: 128,
    };
    let part_straddle =
        partition_video_dirty_quads(&[outside_solid], unaligned_rect, false, true).unwrap();
    assert!(part_straddle.straddles_boundary);

    let (metas, total_bytes) = build_shadow_readback_metas(
        300,
        200,
        Some(PendingVideoRefresh::SubRect(VideoRect {
            x: 128,
            y: 128,
            width: 172,
            height: 72,
        })),
        &[outside_solid, inside_opaque],
    )
    .unwrap();
    let coords: Vec<(u32, u32)> = metas.iter().map(|m| (m.quad_x, m.quad_y)).collect();
    assert_eq!(coords, vec![(0, 0), (1, 1), (2, 1)]);
    assert_eq!((metas[2].quad_w, metas[2].quad_h), (44, 72));
    assert!(plan_dirty_quad_patches(&metas, 300, 200, total_bytes).is_ok());
}

/// Pure-Rust `19.3` stub-`fp` Miri tests exercising Vulkan encode `p_next`-chain
/// provenance (`SB2`), feedback query buffer sizing (`SB1`), and AV1/H.264/H.265
/// session parameter builders under Stacked Borrows + Tree Borrows.
#[test]
fn test_miri_vulkan_encode_pnext_chains_and_session_params_stub_fp() {
    use ash::vk::Handle as _;

    /// # Safety
    /// Follows `vkCreateQueryPool` C ABI; reads `p_create_info` and walks its
    /// `p_next` chain solely for the duration of the call, then writes a
    /// synthetic non-null handle to `p_query_pool`.
    unsafe extern "system" fn stub_create_query_pool(
        _device: vk::Device,
        p_create_info: *const vk::QueryPoolCreateInfo<'_>,
        _p_allocator: *const vk::AllocationCallbacks<'_>,
        p_query_pool: *mut vk::QueryPool,
    ) -> vk::Result {
        // SAFETY: caller (`create_encode_feedback_query_pool_with_fp`) passes
        // live stack-allocated `QueryPoolCreateInfo` and writable `p_query_pool`.
        unsafe {
            let ci = &*p_create_info;
            assert_eq!(
                ci.s_type.as_raw(),
                vk::StructureType::QUERY_POOL_CREATE_INFO.as_raw()
            );
            assert_eq!(
                ci.query_type.as_raw(),
                vk::QueryType::VIDEO_ENCODE_FEEDBACK_KHR.as_raw()
            );
            assert_eq!(ci.query_count, 1);

            let mut cur = ci.p_next;
            let mut saw_feedback = false;
            let mut saw_profile = false;
            let mut saw_codec_profile = false;
            let mut saw_usage = false;
            while !cur.is_null() {
                let hdr = &*cur.cast::<vk::BaseInStructure<'_>>();
                match hdr.s_type {
                    vk::StructureType::QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR => {
                        let fb = &*cur.cast::<vk::QueryPoolVideoEncodeFeedbackCreateInfoKHR<'_>>();
                        assert!(fb.encode_feedback_flags.contains(
                            vk::VideoEncodeFeedbackFlagsKHR::BITSTREAM_BUFFER_OFFSET
                                | vk::VideoEncodeFeedbackFlagsKHR::BITSTREAM_BYTES_WRITTEN
                        ));
                        saw_feedback = true;
                    },
                    vk::StructureType::VIDEO_PROFILE_INFO_KHR => {
                        let vp = &*cur.cast::<vk::VideoProfileInfoKHR<'_>>();
                        assert_eq!(
                            vp.chroma_subsampling.as_raw(),
                            vk::VideoChromaSubsamplingFlagsKHR::TYPE_420.as_raw()
                        );
                        saw_profile = true;
                    },
                    st if st == STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR => {
                        let av1p = &*cur.cast::<VkVideoEncodeAV1ProfileInfoKHR>();
                        assert_eq!(
                            av1p.stdProfile,
                            vk::native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN
                        );
                        saw_codec_profile = true;
                    },
                    vk::StructureType::VIDEO_ENCODE_H264_PROFILE_INFO_KHR => {
                        let h264p = &*cur.cast::<vk::VideoEncodeH264ProfileInfoKHR<'_>>();
                        assert_eq!(
                            h264p.std_profile_idc,
                            vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH
                        );
                        saw_codec_profile = true;
                    },
                    vk::StructureType::VIDEO_ENCODE_H265_PROFILE_INFO_KHR => {
                        let h265p = &*cur.cast::<vk::VideoEncodeH265ProfileInfoKHR<'_>>();
                        assert_eq!(
                            h265p.std_profile_idc,
                            vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN
                        );
                        saw_codec_profile = true;
                    },
                    vk::StructureType::VIDEO_ENCODE_USAGE_INFO_KHR => {
                        let u = &*cur.cast::<vk::VideoEncodeUsageInfoKHR<'_>>();
                        assert_eq!(
                            u.tuning_mode.as_raw(),
                            vk::VideoEncodeTuningModeKHR::ULTRA_LOW_LATENCY.as_raw()
                        );
                        saw_usage = true;
                    },
                    other => panic!(
                        "unexpected sType in query pool pNext chain: {}",
                        other.as_raw()
                    ),
                }
                cur = hdr.p_next.cast::<c_void>();
            }
            assert!(saw_feedback && saw_profile && saw_codec_profile && saw_usage);
            *p_query_pool = vk::QueryPool::from_raw(0xBEEF);
        }
        vk::Result::SUCCESS
    }

    /// # Safety
    /// Follows `vkGetQueryPoolResults` C ABI; verifies `SB1` 12-byte bounds
    /// (`query_count == 1`, `data_size == 12`, `stride == 12`) and writes 3 `u32`s.
    unsafe extern "system" fn stub_get_query_pool_results(
        _device: vk::Device,
        query_pool: vk::QueryPool,
        first_query: u32,
        query_count: u32,
        data_size: usize,
        p_data: *mut c_void,
        stride: vk::DeviceSize,
        flags: vk::QueryResultFlags,
    ) -> vk::Result {
        assert_eq!(query_pool.as_raw(), 0xBEEF);
        assert_eq!(first_query, 0);
        assert_eq!(query_count, 1);
        assert_eq!(data_size, 12);
        assert_eq!(stride, 12);
        assert!(flags.contains(vk::QueryResultFlags::WAIT | vk::QueryResultFlags::WITH_STATUS_KHR));
        // SAFETY: `p_data` points to `[[u32; 3]; 1]` (12 writable bytes aligned to 4).
        unsafe {
            let out = p_data.cast::<[u32; 3]>();
            out.write([
                64,
                12_345,
                vk::QueryResultStatusKHR::COMPLETE.as_raw() as u32,
            ]);
        }
        vk::Result::SUCCESS
    }

    /// # Safety
    /// Follows `vkCreateVideoSessionParametersKHR` C ABI; walks the full
    /// `pNext` chain and dereferences all codec std headers under Miri.
    unsafe extern "system" fn stub_create_session_params(
        _device: vk::Device,
        p_create_info: *const vk::VideoSessionParametersCreateInfoKHR<'_>,
        _p_allocator: *const vk::AllocationCallbacks<'_>,
        p_params: *mut vk::VideoSessionParametersKHR,
    ) -> vk::Result {
        // SAFETY: caller (`create_video_session_parameters_with_fp`) keeps all
        // chained structs and std parameter bundles live across this call.
        unsafe {
            let ci = &*p_create_info;
            assert_eq!(
                ci.s_type.as_raw(),
                vk::StructureType::VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR.as_raw()
            );
            let expect_qmap = ci
                .flags
                .contains(VIDEO_SESSION_PARAMETERS_CREATE_QUANTIZATION_MAP_COMPATIBLE_BIT_KHR);
            let mut cur = ci.p_next;
            let mut saw_codec = false;
            let mut saw_qmap = false;
            while !cur.is_null() {
                let hdr = &*cur.cast::<vk::BaseInStructure<'_>>();
                match hdr.s_type {
                    st if st
                        == STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR =>
                    {
                        let p = &*cur.cast::<VkVideoEncodeAV1SessionParametersCreateInfoKHR>();
                        let seq = &*p.pStdSequenceHeader;
                        assert_eq!(seq.max_frame_width_minus_1, 1919);
                        assert_eq!(seq.max_frame_height_minus_1, 1087);
                        let cc = &*seq.pColorConfig;
                        assert_eq!(
                            cc.transfer_characteristics,
                            vk::native::StdVideoAV1TransferCharacteristics_STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_SRGB
                        );
                        let ti = &*seq.pTimingInfo;
                        assert_eq!(ti.time_scale, 60);
                        assert_eq!(p.stdOperatingPointCount, 1);
                        let op = &*p.pStdOperatingPoints;
                        assert_eq!(
                            op.flags.0,
                            StdVideoEncodeAV1OperatingPointInfoFlags::LOW_DELAY_MODE_FLAG
                        );
                        saw_codec = true;
                    },
                    vk::StructureType::VIDEO_ENCODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR => {
                        let p = &*cur.cast::<vk::VideoEncodeH264SessionParametersCreateInfoKHR<'_>>();
                        let add = &*p.p_parameters_add_info;
                        assert_eq!(add.std_sps_count, 1);
                        assert_eq!(add.std_pps_count, 1);
                        let sps = &*add.p_std_sp_ss;
                        assert_eq!(
                            sps.profile_idc,
                            vk::native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH
                        );
                        let vui = &*sps.pSequenceParameterSetVui;
                        assert_eq!(vui.transfer_characteristics, 13);
                        assert_eq!(vui.max_dec_frame_buffering, 1);
                        let pps = &*add.p_std_pp_ss;
                        assert_eq!(pps.flags.transform_8x8_mode_flag(), 1);
                        saw_codec = true;
                    },
                    vk::StructureType::VIDEO_ENCODE_H265_SESSION_PARAMETERS_CREATE_INFO_KHR => {
                        let p = &*cur.cast::<vk::VideoEncodeH265SessionParametersCreateInfoKHR<'_>>();
                        let add = &*p.p_parameters_add_info;
                        assert_eq!(add.std_vps_count, 1);
                        assert_eq!(add.std_sps_count, 1);
                        assert_eq!(add.std_pps_count, 1);
                        let vps = &*add.p_std_vp_ss;
                        let ptl = &*vps.pProfileTierLevel;
                        assert_eq!(
                            ptl.general_profile_idc,
                            vk::native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN
                        );
                        let sps = &*add.p_std_sp_ss;
                        let vui = &*sps.pSequenceParameterSetVui;
                        assert_eq!(vui.transfer_characteristics, 13);
                        let pps = &*add.p_std_pp_ss;
                        assert_eq!(pps.flags.tiles_enabled_flag(), 1);
                        assert_eq!(pps.flags.transform_skip_enabled_flag(), 1);
                        saw_codec = true;
                    },
                    st if st
                        == STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_SESSION_PARAMETERS_CREATE_INFO_KHR =>
                    {
                        let qm = &*cur
                            .cast::<VkVideoEncodeQuantizationMapSessionParametersCreateInfoKHR>();
                        assert_eq!(qm.quantizationMapTexelSize.width, 16);
                        assert_eq!(qm.quantizationMapTexelSize.height, 16);
                        saw_qmap = true;
                    },
                    other => panic!(
                        "unexpected sType in session params pNext chain: {}",
                        other.as_raw()
                    ),
                }
                cur = hdr.p_next.cast::<c_void>();
            }
            assert!(saw_codec);
            assert_eq!(saw_qmap, expect_qmap);
            *p_params = vk::VideoSessionParametersKHR::from_raw(0xCAFE);
        }
        vk::Result::SUCCESS
    }

    for codec in [VideoCodec::Av1, VideoCodec::H264, VideoCodec::H265] {
        let caps = make_test_codec_caps(codec, 64, 64, 4096, 4096, 64, 64);
        let mut chain = VideoProfileChain::new(codec, &caps);
        let profile_info = chain.link();

        // SAFETY: `stub_create_query_pool` and `stub_get_query_pool_results`
        // strictly obey Vulkan C ABI without retaining any pointers.
        let qp = unsafe {
            create_encode_feedback_query_pool_with_fp(
                stub_create_query_pool,
                vk::Device::null(),
                profile_info,
            )
        }
        .unwrap();
        assert_eq!(qp.as_raw(), 0xBEEF);

        // SAFETY: `stub_get_query_pool_results` writes exactly 12 bytes.
        let res = unsafe {
            read_encode_feedback_query_with_fp(stub_get_query_pool_results, vk::Device::null(), qp)
        }
        .unwrap();
        assert_eq!(res[0], 64);
        assert_eq!(res[1], 12_345);
        assert_eq!(res[2], vk::QueryResultStatusKHR::COMPLETE.as_raw() as u32);

        let key = VideoEncoderSessionKey {
            codec,
            encoded_width: 1920,
            encoded_height: 1080,
            color_space: VideoColorSpace::Bt709Full,
        };
        for qmap in [
            None,
            Some(vk::Extent2D {
                width: 16,
                height: 16,
            }),
        ] {
            // SAFETY: `stub_create_session_params` validates and never retains pointers.
            let params = unsafe {
                create_video_session_parameters_with_fp(
                    stub_create_session_params,
                    vk::Device::null(),
                    vk::VideoSessionKHR::from_raw(0x1234),
                    key,
                    1920,
                    1088,
                    60,
                    &caps,
                    qmap,
                )
            }
            .unwrap();
            assert_eq!(params.as_raw(), 0xCAFE);
        }
    }
}

// ---------------------------------------------------------------------------
// Live Mesa Lavapipe + Khronos Validation + SyncVal tests for bgra_to_nv12,
// F11 direct-sampled, 68.7.A delta-QP map, 20.7.A nv12_to_bgra, ReadbackShadow,
// and Item 12 GPU SharpYUV evaluation.
// ---------------------------------------------------------------------------

#[cfg(all(feature = "av1", not(miri)))]
fn cpu_bgra_to_i420_bt709(
    bgra: &[u8],
    width: u32,
    height: u32,
    color_space: VideoColorSpace,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let cw = width / 2;
    let ch = height / 2;
    let mut y = vec![0u8; (width as usize) * (height as usize)];
    let mut u = vec![0u8; (cw as usize) * (ch as usize)];
    let mut v = vec![0u8; (cw as usize) * (ch as usize)];
    let range = match color_space {
        VideoColorSpace::Bt709Full => yuv::YuvRange::Full,
        VideoColorSpace::Bt709Limited => yuv::YuvRange::Limited,
    };
    let mut planar = yuv::YuvPlanarImageMut {
        y_plane: yuv::BufferStoreMut::Borrowed(&mut y),
        y_stride: width,
        u_plane: yuv::BufferStoreMut::Borrowed(&mut u),
        u_stride: cw,
        v_plane: yuv::BufferStoreMut::Borrowed(&mut v),
        v_stride: cw,
        width,
        height,
    };
    yuv::bgra_to_yuv420(
        &mut planar,
        bgra,
        width * 4,
        range,
        yuv::YuvStandardMatrix::Bt709,
        yuv::YuvConversionMode::Balanced,
    )
    .unwrap();
    (y, u, v)
}

#[cfg(all(feature = "av1", not(miri)))]
fn crop_bgra_rect(src: &[u8], src_w: u32, rect: VideoRect) -> Vec<u8> {
    let mut out = vec![0u8; (rect.width as usize) * (rect.height as usize) * 4];
    for y in 0..rect.height as usize {
        let s_off = ((rect.y as usize + y) * (src_w as usize) + rect.x as usize) * 4;
        let d_off = y * (rect.width as usize) * 4;
        out[d_off..d_off + (rect.width as usize) * 4]
            .copy_from_slice(&src[s_off..s_off + (rect.width as usize) * 4]);
    }
    out
}

#[cfg(all(feature = "av1", not(miri)))]
#[allow(clippy::too_many_arguments)]
fn assert_nv12_matches_cpu_i420(
    label: &str,
    gpu_y: &[u8],
    gpu_uv: &[u8],
    coded_w: u32,
    coded_h: u32,
    dst_w: u32,
    dst_h: u32,
    cpu_y: &[u8],
    cpu_u: &[u8],
    cpu_v: &[u8],
) {
    assert_eq!(gpu_y.len(), (coded_w as usize) * (coded_h as usize));
    assert_eq!(gpu_uv.len(), (coded_w as usize) * ((coded_h / 2) as usize));

    let mut max_y_diff = 0u8;
    for y in 0..dst_h as usize {
        for x in 0..dst_w as usize {
            let g = gpu_y[y * (coded_w as usize) + x];
            let c = cpu_y[y * (dst_w as usize) + x];
            max_y_diff = max_y_diff.max(g.abs_diff(c));
        }
        let edge = gpu_y[y * (coded_w as usize) + (dst_w as usize - 1)];
        for x in dst_w as usize..coded_w as usize {
            assert_eq!(
                gpu_y[y * (coded_w as usize) + x],
                edge,
                "{label}: Y horizontal edge padding mismatch at ({x}, {y})"
            );
        }
    }
    for y in dst_h as usize..coded_h as usize {
        for x in 0..coded_w as usize {
            assert_eq!(
                gpu_y[y * (coded_w as usize) + x],
                gpu_y[(dst_h as usize - 1) * (coded_w as usize) + x],
                "{label}: Y vertical edge padding mismatch at ({x}, {y})"
            );
        }
    }

    let cw_dst = (dst_w / 2) as usize;
    let ch_dst = (dst_h / 2) as usize;
    let cw_coded = (coded_w / 2) as usize;
    let ch_coded = (coded_h / 2) as usize;
    let mut max_u_diff = 0u8;
    let mut max_v_diff = 0u8;
    for cy in 0..ch_dst {
        for cx in 0..cw_dst {
            let off = (cy * cw_coded + cx) * 2;
            let gu = gpu_uv[off];
            let gv = gpu_uv[off + 1];
            let cu = cpu_u[cy * cw_dst + cx];
            let cv = cpu_v[cy * cw_dst + cx];
            max_u_diff = max_u_diff.max(gu.abs_diff(cu));
            max_v_diff = max_v_diff.max(gv.abs_diff(cv));
        }
        if cw_dst < cw_coded {
            let pad_off = (cy * cw_coded + cw_dst) * 2;
            let pad_uv = [gpu_uv[pad_off], gpu_uv[pad_off + 1]];
            for cx in cw_dst..cw_coded {
                let off = (cy * cw_coded + cx) * 2;
                assert_eq!(
                    [gpu_uv[off], gpu_uv[off + 1]],
                    pad_uv,
                    "{label}: UV horizontal edge padding mismatch at ({cx}, {cy})"
                );
            }
        }
    }
    if ch_dst < ch_coded {
        for cy in ch_dst..ch_coded {
            for cx in 0..cw_coded {
                let off = (cy * cw_coded + cx) * 2;
                let ref_off = (ch_dst * cw_coded + cx) * 2;
                assert_eq!(
                    [gpu_uv[off], gpu_uv[off + 1]],
                    [gpu_uv[ref_off], gpu_uv[ref_off + 1]],
                    "{label}: UV vertical edge padding mismatch at ({cx}, {cy})"
                );
            }
        }
    }

    assert!(
        max_y_diff <= 1 && max_u_diff <= 1 && max_v_diff <= 1,
        "{label}: GPU bgra_to_nv12 diverged from CPU yuv::bgra_to_yuv420 (max_diff Y={max_y_diff}, U={max_u_diff}, V={max_v_diff})"
    );
}

#[cfg(all(feature = "av1", not(miri)))]
#[test]
fn test_lavapipe_bgra_to_nv12_bt709_shadow_and_f11_direct_matches_cpu_yuv() {
    use crate::video::box_downscale_2x_bgra;

    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };

    let sid = WlSurfaceId(600);
    let (surf_w, surf_h) = (400u32, 260u32);
    let pixels = make_gradient_bgra(surf_w, surf_h, 29, 0xFF);
    let VulkanFrameOutcome::Dirty(_) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            surf_w,
            surf_h,
            &pixels,
            false,
            BufferFormat::Xrgb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("initial shadow seed must be Dirty");
    };

    for color_space in [VideoColorSpace::Bt709Full, VideoColorSpace::Bt709Limited] {
        let (cpu_y_full, cpu_u_full, cpu_v_full) =
            cpu_bgra_to_i420_bt709(&pixels, surf_w, surf_h, color_space);
        // 1. Shadow path (direct storage + copy fallback).
        for force_copy in [false, true] {
            let res = engine
                .run_bgra_to_nv12_for_test(
                    sid,
                    VideoRect {
                        x: 0,
                        y: 0,
                        width: surf_w,
                        height: surf_h,
                    },
                    surf_w,
                    surf_h,
                    surf_w,
                    surf_h,
                    color_space,
                    false,
                    false,
                    None,
                    None,
                    force_copy,
                )
                .unwrap();
            if force_copy {
                assert!(!res.used_direct_storage);
            }
            assert_nv12_matches_cpu_i420(
                &format!(
                    "full_{color_space:?}_copy={force_copy}_direct={}",
                    res.used_direct_storage
                ),
                &res.y_plane,
                &res.uv_plane,
                surf_w,
                surf_h,
                surf_w,
                surf_h,
                &cpu_y_full,
                &cpu_u_full,
                &cpu_v_full,
            );
        }

        // 2. `F11` direct-sampled texture path (skipping VRAM shadow), both upright & Y-inverted.
        let mut flipped = vec![0u8; pixels.len()];
        let row_bytes = (surf_w as usize) * 4;
        for y in 0..surf_h as usize {
            let src_off = (surf_h as usize - 1 - y) * row_bytes;
            let dst_off = y * row_bytes;
            flipped[dst_off..dst_off + row_bytes]
                .copy_from_slice(&pixels[src_off..src_off + row_bytes]);
        }
        for (src_buf, y_inv) in [(&pixels[..], false), (&flipped[..], true)] {
            let res = engine
                .run_bgra_to_nv12_for_test(
                    sid,
                    VideoRect {
                        x: 0,
                        y: 0,
                        width: surf_w,
                        height: surf_h,
                    },
                    surf_w,
                    surf_h,
                    surf_w,
                    surf_h,
                    color_space,
                    false,
                    false,
                    None,
                    Some((
                        src_buf,
                        surf_w,
                        surf_h,
                        vk::Format::B8G8R8A8_UNORM,
                        y_inv,
                        false,
                    )),
                    false,
                )
                .unwrap();
            assert_nv12_matches_cpu_i420(
                &format!("f11_direct_{color_space:?}_yinv={y_inv}"),
                &res.y_plane,
                &res.uv_plane,
                surf_w,
                surf_h,
                surf_w,
                surf_h,
                &cpu_y_full,
                &cpu_u_full,
                &cpu_v_full,
            );
        }

        // 3. Sub-rect + coded alignment padding.
        let sub_rect = VideoRect {
            x: 128,
            y: 64,
            width: 192,
            height: 128,
        };
        let sub_bgra = crop_bgra_rect(&pixels, surf_w, sub_rect);
        let (cpu_y_sub, cpu_u_sub, cpu_v_sub) =
            cpu_bgra_to_i420_bt709(&sub_bgra, sub_rect.width, sub_rect.height, color_space);
        let res_sub = engine
            .run_bgra_to_nv12_for_test(
                sid,
                sub_rect,
                sub_rect.width,
                sub_rect.height,
                256,
                192,
                color_space,
                false,
                false,
                None,
                None,
                false,
            )
            .unwrap();
        assert_nv12_matches_cpu_i420(
            &format!("subrect_padded_{color_space:?}"),
            &res_sub.y_plane,
            &res_sub.uv_plane,
            256,
            192,
            sub_rect.width,
            sub_rect.height,
            &cpu_y_sub,
            &cpu_u_sub,
            &cpu_v_sub,
        );

        // 4. 2x box downscale in VRAM + coded padding.
        let ds_rect = VideoRect {
            x: 8,
            y: 4,
            width: 384,
            height: 256,
        };
        let ds_src = crop_bgra_rect(&pixels, surf_w, ds_rect);
        let mut cpu_down = Vec::new();
        let (dw, dh) = box_downscale_2x_bgra(
            &ds_src,
            (ds_rect.width * 4) as usize,
            ds_rect.width,
            ds_rect.height,
            &mut cpu_down,
        );
        assert_eq!((dw, dh), (192, 128));
        let (cpu_y_ds, cpu_u_ds, cpu_v_ds) = cpu_bgra_to_i420_bt709(&cpu_down, dw, dh, color_space);
        let res_ds = engine
            .run_bgra_to_nv12_for_test(
                sid,
                ds_rect,
                dw,
                dh,
                256,
                192,
                color_space,
                true,
                false,
                None,
                None,
                true,
            )
            .unwrap();
        assert_nv12_matches_cpu_i420(
            &format!("downscale2x_padded_{color_space:?}"),
            &res_ds.y_plane,
            &res_ds.uv_plane,
            256,
            192,
            dw,
            dh,
            &cpu_y_ds,
            &cpu_u_ds,
            &cpu_v_ds,
        );
    }

    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_bgra_to_nv12_delta_qp_map_shadow_and_f11_direct() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };

    // Frame: 256x128 visible (padded to 320x192 coded).
    // Left half (`x < 128`): smooth dark gradient -> MUST stay delta_qp = 0.
    // Right half (`160..224, 32..96`): crisp high-contrast 1px/2px colored text
    // strokes -> MUST receive negative text_delta_qp (`-16`).
    // Coded padding (`x >= 256` or `y >= 128`): MUST stay delta_qp = 0.
    let (vis_w, vis_h) = (256u32, 128u32);
    let (coded_w, coded_h) = (320u32, 192u32);
    let mut bgra = vec![0u8; (vis_w as usize) * (vis_h as usize) * 4];
    for y in 0..vis_h as usize {
        for x in 0..vis_w as usize {
            let off = (y * (vis_w as usize) + x) * 4;
            let base_r = 24 + (x / 8) as u8;
            let base_g = 28 + (y / 8) as u8;
            let base_b = 34u8;
            bgra[off] = base_b;
            bgra[off + 1] = base_g;
            bgra[off + 2] = base_r;
            bgra[off + 3] = 0xFF;
            if (160..224).contains(&x) && (32..96).contains(&y) {
                let glyph_stroke = ((x % 4) == 1 && (y % 8) < 6) || ((y % 8) == 1 && (x % 4) < 3);
                if glyph_stroke {
                    // Crisp orange/white syntax-highlighted text strokes.
                    bgra[off] = 60;
                    bgra[off + 1] = 210;
                    bgra[off + 2] = 250;
                }
            }
        }
    }

    let sid = WlSurfaceId(602);
    let VulkanFrameOutcome::Dirty(_) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            vis_w,
            vis_h,
            &bgra,
            false,
            BufferFormat::Xrgb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("shadow seed must be Dirty");
    };

    for (texel_w, texel_h, delta) in [
        (16u32, 16u32, -16i32),
        (8u32, 8u32, -6i32),
        (32u32, 32u32, -10i32),
    ] {
        let shadow_res = engine
            .run_bgra_to_nv12_for_test(
                sid,
                VideoRect::full(vis_w, vis_h),
                vis_w,
                vis_h,
                coded_w,
                coded_h,
                VideoColorSpace::Bt709Full,
                false,
                false,
                Some((texel_w, texel_h, delta)),
                None,
                false,
            )
            .unwrap();
        let f11_res = engine
            .run_bgra_to_nv12_for_test(
                sid,
                VideoRect::full(vis_w, vis_h),
                vis_w,
                vis_h,
                coded_w,
                coded_h,
                VideoColorSpace::Bt709Full,
                false,
                false,
                Some((texel_w, texel_h, delta)),
                Some((
                    &bgra,
                    vis_w,
                    vis_h,
                    vk::Format::B8G8R8A8_UNORM,
                    false,
                    false,
                )),
                false,
            )
            .unwrap();

        // Shadow and `F11` direct-sampled paths must emit bit-identical delta-QP maps!
        assert_eq!(shadow_res.used_direct_storage, f11_res.used_direct_storage);
        assert_eq!(shadow_res.delta_qp_map, f11_res.delta_qp_map);
        let qmap = shadow_res
            .delta_qp_map
            .expect("delta_qp_map must be present");
        let qmap_w = coded_w.div_ceil(texel_w) as usize;
        let qmap_h = coded_h.div_ceil(texel_h) as usize;
        assert_eq!(qmap.len(), qmap_w * qmap_h);

        let mut text_hits = 0usize;
        for qy in 0..qmap_h {
            for qx in 0..qmap_w {
                let px0 = qx * (texel_w as usize);
                let py0 = qy * (texel_h as usize);
                let val = qmap[qy * qmap_w + qx];
                if px0 + (texel_w as usize) <= 128 {
                    assert_eq!(
                        val, 0,
                        "smooth gradient block ({qx},{qy}) at texel {texel_w}x{texel_h} must stay 0"
                    );
                } else if px0 >= vis_w as usize || py0 >= vis_h as usize {
                    assert_eq!(
                        val, 0,
                        "coded padding block ({qx},{qy}) at texel {texel_w}x{texel_h} must stay 0"
                    );
                } else if (160..224).contains(&px0) && (32..96).contains(&py0) {
                    assert_eq!(
                        val, delta as i8,
                        "text block ({qx},{qy}) at texel {texel_w}x{texel_h} must get delta {delta}"
                    );
                    text_hits += 1;
                }
            }
        }
        assert!(text_hits > 0, "expected >=1 text-edge delta-QP blocks");
    }

    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_nv12_to_bgra_bt709_and_bt601_and_y_invert() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };

    let (w, h) = (128u32, 96u32);
    let mut y_plane = vec![0u8; (w as usize) * (h as usize)];
    let mut uv_plane = vec![0u8; (w as usize) * ((h / 2) as usize)];
    for y in 0..h as usize {
        for x in 0..w as usize {
            y_plane[y * (w as usize) + x] = (32 + ((x * 3 + y * 2) % 180)) as u8;
        }
    }
    for cy in 0..(h / 2) as usize {
        for cx in 0..(w / 2) as usize {
            let off = (cy * ((w / 2) as usize) + cx) * 2;
            uv_plane[off] = (64 + ((cx * 5 + cy * 3) % 128)) as u8;
            uv_plane[off + 1] = (64 + ((cx * 3 + cy * 7) % 128)) as u8;
        }
    }

    let cases = [
        (
            SurfaceColorCoefficients::Bt709,
            SurfaceColorRange::Full,
            false,
        ),
        (
            SurfaceColorCoefficients::Bt709,
            SurfaceColorRange::Limited,
            false,
        ),
        (
            SurfaceColorCoefficients::Bt601,
            SurfaceColorRange::Limited,
            false,
        ),
        (
            SurfaceColorCoefficients::Bt601,
            SurfaceColorRange::Full,
            true,
        ),
    ];

    for (coefficients, range, y_invert) in cases {
        let color = Nv12ColorRepresentation {
            coefficients,
            range,
            chroma_location: SurfaceChromaLocation::Type0,
        };
        let rgba = engine
            .run_nv12_to_bgra_for_test(w, h, &y_plane, &uv_plane, color, y_invert)
            .unwrap();
        assert_eq!(rgba.len(), (w as usize) * (h as usize) * 4);

        let full_range = range == SurfaceColorRange::Full;
        let bt601 = coefficients == SurfaceColorCoefficients::Bt601;
        let mut max_err = 0u8;
        for gy in 0..h as usize {
            let sy = if y_invert { h as usize - 1 - gy } else { gy };
            for gx in 0..w as usize {
                let y_raw = f32::from(y_plane[sy * (w as usize) + gx]) / 255.0;
                let uv_off = ((sy / 2) * ((w / 2) as usize) + (gx / 2)) * 2;
                let u_raw = f32::from(uv_plane[uv_off]) / 255.0;
                let v_raw = f32::from(uv_plane[uv_off + 1]) / 255.0;
                let (yf, uf, vf) = if full_range {
                    (y_raw, u_raw - 128.0 / 255.0, v_raw - 128.0 / 255.0)
                } else {
                    (
                        (y_raw - 16.0 / 255.0) * (255.0 / 219.0),
                        (u_raw - 128.0 / 255.0) * (255.0 / 224.0),
                        (v_raw - 128.0 / 255.0) * (255.0 / 224.0),
                    )
                };
                let (r, g, b) = if bt601 {
                    (
                        yf + 1.40200 * vf,
                        yf - 0.344136 * uf - 0.714136 * vf,
                        yf + 1.77200 * uf,
                    )
                } else {
                    (
                        yf + 1.57480 * vf,
                        yf - 0.187324 * uf - 0.468124 * vf,
                        yf + 1.85560 * uf,
                    )
                };
                let exp = [
                    (r.clamp(0.0, 1.0) * 255.0).round() as u8,
                    (g.clamp(0.0, 1.0) * 255.0).round() as u8,
                    (b.clamp(0.0, 1.0) * 255.0).round() as u8,
                    255u8,
                ];
                let off = (gy * (w as usize) + gx) * 4;
                for c in 0..4 {
                    max_err = max_err.max(rgba[off + c].abs_diff(exp[c]));
                }
            }
        }
        assert!(
            max_err <= 2,
            "nv12_to_bgra ({coefficients:?}, {range:?}, y_invert={y_invert}) max_err={max_err} > 2"
        );
    }

    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_readback_shadow_region_lossless() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(601);
    let (w, h) = (320u32, 220u32);
    let meta = make_metadata(w, h, BufferFormat::Argb8888);
    let frame = make_gradient_bgra(w, h, 77, 0xFF);

    let VulkanFrameOutcome::Dirty(_) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &frame,
            false,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("shadow seed must be Dirty");
    };

    // 1. Full-surface shadow readback reconstructs bit-exact lossless pixels.
    let full_dirty = engine
        .readback_shadow_region_for_test(
            sid,
            w,
            h,
            BufferFormat::Argb8888,
            PendingVideoRefresh::FullSurface,
        )
        .unwrap();
    let full_pixels = build_pixels_from_vulkan_patches(meta, &full_dirty).unwrap();
    assert_eq!(full_pixels, frame);

    // 2. Sub-rect shadow readback reads ONLY overlapping quadrants and splices
    //    exact pixels into an existing buffer without touching outside pixels.
    let sub = VideoRect {
        x: 128,
        y: 128,
        width: 192,
        height: 92,
    };
    let sub_dirty = engine
        .readback_shadow_region_for_test(
            sid,
            w,
            h,
            BufferFormat::Argb8888,
            PendingVideoRefresh::SubRect(sub),
        )
        .unwrap();
    let coords: Vec<(u32, u32)> = sub_dirty
        .patches
        .iter()
        .map(|p| (p.quad_x, p.quad_y))
        .collect();
    assert_eq!(coords, vec![(1, 1), (2, 1)]);

    let mut dst_pixels = vec![0x33u8; frame.len()];
    let mut expected_pixels = dst_pixels.clone();
    apply_vulkan_frame_in_place(&mut dst_pixels, meta, &sub_dirty).unwrap();
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = (y * (w as usize) + x) * 4;
            if x >= 128 && y >= 128 {
                expected_pixels[off..off + 4].copy_from_slice(&frame[off..off + 4]);
            }
        }
    }
    assert_eq!(dst_pixels, expected_pixels);
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_bgra_to_nv12_sharp_yuv_colored_text_evaluation() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };

    // Synthetic 512x256 desktop UI benchmark split into 4 quadrants:
    // - y in [0, 96):   Dark-IDE colored 1px/2px syntax text (#181A20 bg)
    // - y in [96, 192): Light-IDE colored 1px/2px syntax text (#FAFAFA bg)
    // - y in [192, 224): Anti-aliased monochrome B&W text
    // - y in [224, 256): Smooth RGB gradient
    let (w, h) = (512u32, 256u32);
    let mut bgra = vec![0u8; (w as usize) * (h as usize) * 4];
    let dark_palette: [(u8, u8, u8); 5] = [
        (255, 40, 40),  // red
        (40, 240, 80),  // green
        (40, 220, 255), // cyan
        (255, 220, 40), // yellow
        (250, 60, 230), // magenta
    ];
    let light_palette: [(u8, u8, u8); 5] = [
        (200, 20, 20),  // crimson
        (10, 140, 30),  // forest
        (15, 70, 220),  // royal blue
        (165, 30, 180), // purple
        (185, 95, 0),   // burnt orange
    ];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = (y * (w as usize) + x) * 4;
            let gx = x % 8;
            let gy = y % 12;
            let stroke = (gx == 1 && (1..=9).contains(&gy))
                || (gy == 1 && (1..=5).contains(&gx))
                || (gy == 5 && (1..=4).contains(&gx))
                || (gx == 5 && (2..=4).contains(&gy))
                || (gx == 3 && (gy == 7 || gy == 8));
            let col_band = (x / 100).min(4);
            let in_text = x % 100 >= 8 && x % 100 < 92;
            let (r, g, b) = if y < 96 {
                if stroke && in_text && y >= 4 {
                    dark_palette[col_band]
                } else {
                    (24, 26, 32)
                }
            } else if y < 192 {
                if stroke && in_text && y >= 100 {
                    light_palette[col_band]
                } else {
                    (250, 250, 250)
                }
            } else if y < 224 {
                let aa = (gx == 2 && (1..=9).contains(&gy)) || (gy == 2 && (1..=5).contains(&gx));
                if stroke && in_text {
                    (235, 235, 235)
                } else if aa && in_text {
                    (128, 128, 128)
                } else {
                    (20, 20, 20)
                }
            } else {
                (
                    (((w as usize - 1 - x) * 255) / (w as usize)) as u8,
                    (((y - 224) * 255) / 32) as u8,
                    ((x * 255) / (w as usize)) as u8,
                )
            };
            bgra[off] = b;
            bgra[off + 1] = g;
            bgra[off + 2] = r;
            bgra[off + 3] = 0xFF;
        }
    }

    let sid = WlSurfaceId(603);
    let VulkanFrameOutcome::Dirty(_) = engine
        .process_cpu_pixels_for_test(
            sid,
            1,
            w,
            h,
            &bgra,
            false,
            BufferFormat::Xrgb8888,
            false,
            true,
            None,
            None,
        )
        .unwrap()
    else {
        panic!("shadow seed must be Dirty");
    };

    // Warm up pipeline once, then average compute dispatch_elapsed over 5 runs.
    let _ = engine
        .run_bgra_to_nv12_for_test(
            sid,
            VideoRect::full(w, h),
            w,
            h,
            w,
            h,
            VideoColorSpace::Bt709Full,
            false,
            false,
            None,
            None,
            false,
        )
        .unwrap();

    let mut box_us_sum = 0u128;
    let mut sharp_us_sum = 0u128;
    let mut res_box = None;
    let mut res_sharp = None;
    for _ in 0..5 {
        let rb = engine
            .run_bgra_to_nv12_for_test(
                sid,
                VideoRect::full(w, h),
                w,
                h,
                w,
                h,
                VideoColorSpace::Bt709Full,
                false,
                false,
                None,
                None,
                false,
            )
            .unwrap();
        box_us_sum += rb.dispatch_elapsed.as_micros();
        res_box = Some(rb);

        let rs = engine
            .run_bgra_to_nv12_for_test(
                sid,
                VideoRect::full(w, h),
                w,
                h,
                w,
                h,
                VideoColorSpace::Bt709Full,
                false,
                true,
                None,
                None,
                false,
            )
            .unwrap();
        sharp_us_sum += rs.dispatch_elapsed.as_micros();
        res_sharp = Some(rs);
    }
    let res_box = res_box.unwrap();
    let res_sharp = res_sharp.unwrap();

    let srgb_to_lin = |v: f64| -> f64 {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let sample_uv_bilinear = |uv_plane: &[u8], x: usize, y: usize| -> (f64, f64) {
        // Center-sited (`Type1` / `CHROMA_SAMPLE_POSITION_UNKNOWN` center) bilinear upsample.
        let cw = (w / 2) as usize;
        let ch = (h / 2) as usize;
        let fx = (x as f64 + 0.5) * 0.5 - 0.5;
        let fy = (y as f64 + 0.5) * 0.5 - 0.5;
        let x0 = fx.floor().clamp(0.0, (cw - 1) as f64) as usize;
        let y0 = fy.floor().clamp(0.0, (ch - 1) as f64) as usize;
        let x1 = (x0 + 1).min(cw - 1);
        let y1 = (y0 + 1).min(ch - 1);
        let tx = (fx - x0 as f64).clamp(0.0, 1.0);
        let ty = (fy - y0 as f64).clamp(0.0, 1.0);
        let read = |cx: usize, cy: usize| -> (f64, f64) {
            let off = (cy * cw + cx) * 2;
            (
                (f64::from(uv_plane[off]) - 128.0) / 255.0,
                (f64::from(uv_plane[off + 1]) - 128.0) / 255.0,
            )
        };
        let (u00, v00) = read(x0, y0);
        let (u10, v10) = read(x1, y0);
        let (u01, v01) = read(x0, y1);
        let (u11, v11) = read(x1, y1);
        let u = (u00 * (1.0 - tx) + u10 * tx) * (1.0 - ty) + (u01 * (1.0 - tx) + u11 * tx) * ty;
        let v = (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty;
        (u, v)
    };
    let eval_region = |y_plane: &[u8],
                       uv_plane: &[u8],
                       y_start: usize,
                       y_end: usize,
                       bilinear: bool|
     -> (f64, f64, f64) {
        let mut sse_rgb = 0.0f64;
        let mut sse_lin_rgb = 0.0f64;
        let mut sse_lin_y = 0.0f64;
        let mut n = 0.0f64;
        for y in y_start..y_end {
            for x in 0..w as usize {
                let off = (y * (w as usize) + x) * 4;
                let sr = f64::from(bgra[off + 2]) / 255.0;
                let sg = f64::from(bgra[off + 1]) / 255.0;
                let sb = f64::from(bgra[off]) / 255.0;

                let yf = f64::from(y_plane[y * (w as usize) + x]) / 255.0;
                let (uf, vf) = if bilinear {
                    sample_uv_bilinear(uv_plane, x, y)
                } else {
                    let uv_off = ((y / 2) * ((w / 2) as usize) + (x / 2)) * 2;
                    (
                        (f64::from(uv_plane[uv_off]) - 128.0) / 255.0,
                        (f64::from(uv_plane[uv_off + 1]) - 128.0) / 255.0,
                    )
                };
                let rr = (yf + 1.5748 * vf).clamp(0.0, 1.0);
                let rg = (yf - 0.187324 * uf - 0.468124 * vf).clamp(0.0, 1.0);
                let rb = (yf + 1.8556 * uf).clamp(0.0, 1.0);

                let dr = (rr - sr) * 255.0;
                let dg = (rg - sg) * 255.0;
                let db = (rb - sb) * 255.0;
                sse_rgb += (dr * dr + dg * dg + db * db) / 3.0;
                let (lsr, lsg, lsb) = (srgb_to_lin(sr), srgb_to_lin(sg), srgb_to_lin(sb));
                let (lrr, lrg, lrb) = (srgb_to_lin(rr), srgb_to_lin(rg), srgb_to_lin(rb));
                sse_lin_rgb +=
                    ((lrr - lsr).powi(2) + (lrg - lsg).powi(2) + (lrb - lsb).powi(2)) / 3.0;
                let orig_ly = 0.2126 * lsr + 0.7152 * lsg + 0.0722 * lsb;
                let rec_ly = 0.2126 * lrr + 0.7152 * lrg + 0.0722 * lrb;
                let dly = rec_ly - orig_ly;
                sse_lin_y += dly * dly;
                n += 1.0;
            }
        }
        let psnr = 10.0 * (255.0f64 * 255.0 / (sse_rgb / n).max(1e-9)).log10();
        let lin_psnr = -10.0 * (sse_lin_rgb / n).max(1e-12).log10();
        let lin_y_rmse = (sse_lin_y / n).sqrt();
        (psnr, lin_psnr, lin_y_rmse)
    };

    for (name, ys, ye) in [
        ("dark_text", 0, 96),
        ("light_text", 96, 192),
        ("bw_text", 192, 224),
        ("grad", 224, 256),
    ] {
        let (bn_psnr, bn_lin, bn_ly) =
            eval_region(&res_box.y_plane, &res_box.uv_plane, ys, ye, false);
        let (sn_psnr, sn_lin, sn_ly) =
            eval_region(&res_sharp.y_plane, &res_sharp.uv_plane, ys, ye, false);
        let (bb_psnr, bb_lin, bb_ly) =
            eval_region(&res_box.y_plane, &res_box.uv_plane, ys, ye, true);
        let (sb_psnr, sb_lin, sb_ly) =
            eval_region(&res_sharp.y_plane, &res_sharp.uv_plane, ys, ye, true);
        eprintln!(
            "ITEM12_EVAL[{name}] nn_srgb={bn_psnr:.3}->{sn_psnr:.3}dB nn_linRGB={bn_lin:.3}->{sn_lin:.3}dB nn_linY={bn_ly:.5}->{sn_ly:.5} | \
             bilin_srgb={bb_psnr:.3}->{sb_psnr:.3}dB bilin_linRGB={bb_lin:.3}->{sb_lin:.3}dB bilin_linY={bb_ly:.5}->{sb_ly:.5}"
        );
    }
    eprintln!(
        "ITEM12_EVAL[timing_5run_avg] box_us={} sharp_us={}",
        box_us_sum / 5,
        sharp_us_sum / 5
    );

    let (box_psnr_grad, _, _) = eval_region(&res_box.y_plane, &res_box.uv_plane, 224, 256, false);
    let (sharp_psnr_grad, _, _) =
        eval_region(&res_sharp.y_plane, &res_sharp.uv_plane, 224, 256, false);
    let (_, box_lin_dark, box_ly_dark) =
        eval_region(&res_box.y_plane, &res_box.uv_plane, 0, 96, false);
    let (_, sharp_lin_dark, sharp_ly_dark) =
        eval_region(&res_sharp.y_plane, &res_sharp.uv_plane, 0, 96, false);
    let (_, box_lin_light, box_ly_light) =
        eval_region(&res_box.y_plane, &res_box.uv_plane, 96, 192, false);
    let (_, sharp_lin_light, sharp_ly_light) =
        eval_region(&res_sharp.y_plane, &res_sharp.uv_plane, 96, 192, false);

    // Smooth gradients (below local_max_diff >= 12 threshold) must stay bit-exact
    // with standard 2x2 box averaging.
    assert!((sharp_psnr_grad - box_psnr_grad).abs() < 0.05);
    // Linear-light RGB PSNR and luminance RMSE must improve cleanly on BOTH dark
    // and light colored text.
    assert!(sharp_lin_dark > box_lin_dark + 3.0);
    assert!(sharp_lin_light > box_lin_light + 0.5);
    assert!(sharp_ly_dark < box_ly_dark * 0.4);
    assert!(sharp_ly_light < box_ly_light * 0.5);
    engine.context().assert_no_validation_errors();
}

#[cfg(not(miri))]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00; // +-Inf
        }
        return sign | 0x7E00 | ((frac >> 13) as u16).max(1); // NaN
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1F {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let shifted = (frac | 0x0080_0000) >> (14 - half_exp);
        return sign | (shifted as u16);
    }
    let rounded = (frac + 0x0000_1000) >> 13;
    if rounded >= 0x0400 {
        return sign | (((half_exp + 1) as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded as u16)
}

#[cfg(not(miri))]
fn encode_fp16_rgba_pixel(r: f32, g: f32, b: f32, a: f32) -> [u8; 8] {
    let mut out = [0u8; 8];
    for (i, ch) in [r, g, b, a].into_iter().enumerate() {
        out[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16_bits(ch).to_le_bytes());
    }
    out
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_hdr_fp16_scrgb_and_pq_bt2020_tone_mapping_bounds_monotonicity_and_nan_safety() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };

    // 128x128 FP16 `R16G16B16A16_SFLOAT` surface split into 16 vertical bands
    // (8px wide each) so we can verify exact monotonic tone-mapping output and
    // NaN/Inf/negative sanitization under live Mesa Lavapipe + Validation + SyncVal.
    let (w, h) = (128u32, 128u32);
    let meta_argb = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: (w * 4) as i32,
        format: BufferFormat::Argb8888,
    };

    // --- 1. Linear scRGB FP16 (`sdr_white_nits = 80.0`) ---
    let scrgb_bands: [(&str, [f32; 4]); 12] = [
        ("neg", [-0.1, -0.1, -0.1, 1.0]),
        ("nan", [f32::NAN, f32::NAN, f32::NAN, f32::NAN]),
        (
            "neg_inf",
            [
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                -1.0,
            ],
        ),
        ("zero", [0.0, 0.0, 0.0, 1.0]),
        ("mid_gray_0214", [0.214, 0.214, 0.214, 1.0]),
        ("knee_065", [0.65, 0.65, 0.65, 1.0]),
        ("sdr_100", [1.0, 1.0, 1.0, 1.0]),
        ("hdr_203nits", [2.5375, 2.5375, 2.5375, 1.0]),
        ("hdr_1000nits", [12.5, 12.5, 12.5, 1.0]),
        ("hdr_10000nits", [125.0, 125.0, 125.0, 1.0]),
        (
            "pos_inf",
            [f32::INFINITY, f32::INFINITY, f32::INFINITY, 2.0],
        ),
        ("half_alpha", [0.214, 0.214, 0.214, 0.5]),
    ];

    let mut fp16_scrgb = vec![0u8; (w as usize) * (h as usize) * 8];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let band = (x / 8).min(scrgb_bands.len() - 1);
            let px = scrgb_bands[band].1;
            let off = (y * (w as usize) + x) * 8;
            fp16_scrgb[off..off + 8]
                .copy_from_slice(&encode_fp16_rgba_pixel(px[0], px[1], px[2], px[3]));
        }
    }

    let sid = WlSurfaceId(711);
    let mut scratch_buf = Vec::new();
    let mode_scrgb = HdrToneMapMode::LinearScRgb { sdr_white_nits: 80 };
    let VulkanFrameOutcome::Dirty(dirty_scrgb) = engine
        .process_cpu_pixels_with_vk_format_and_hdr_for_test(
            sid,
            1,
            w,
            h,
            &fp16_scrgb,
            vk::Format::R16G16B16A16_SFLOAT,
            false,
            mode_scrgb,
            BufferFormat::Argb8888,
            false,
            true,
            None,
            None,
            false,
            false,
            &mut scratch_buf,
        )
        .unwrap()
    else {
        panic!("first FP16 scRGB frame must be Dirty");
    };
    let scrgb_bgra = build_pixels_from_vulkan_patches(meta_argb, &dirty_scrgb).unwrap();

    let band_avg_bgra = |buf: &[u8], band_idx: usize| -> [f64; 4] {
        let mut sums = [0.0f64; 4];
        let mut count = 0.0f64;
        for y in 8..120 {
            for x in (band_idx * 8 + 1)..(band_idx * 8 + 7) {
                let off = (y * (w as usize) + x) * 4;
                for c in 0..4 {
                    sums[c] += f64::from(buf[off + c]);
                }
                count += 1.0;
            }
        }
        [
            sums[0] / count,
            sums[1] / count,
            sums[2] / count,
            sums[3] / count,
        ]
    };

    let mut scrgb_avgs = Vec::new();
    for (idx, (label, _)) in scrgb_bands.iter().enumerate() {
        let avg = band_avg_bgra(&scrgb_bgra, idx);
        eprintln!(
            "CM5_LAVAPIPE[scrgb:{label}] B={:.2} G={:.2} R={:.2} A={:.2}",
            avg[0], avg[1], avg[2], avg[3]
        );
        scrgb_avgs.push((label, avg));
    }

    // Negative / NaN / -Inf sanitize cleanly to 0; NaN/-Inf alpha clamps to 0.
    assert_eq!(scrgb_avgs[0].1[2], 0.0);
    assert_eq!(scrgb_avgs[1].1[2], 0.0);
    assert_eq!(scrgb_avgs[1].1[3], 0.0);
    assert_eq!(scrgb_avgs[2].1[2], 0.0);
    assert_eq!(scrgb_avgs[2].1[3], 0.0);
    assert_eq!(scrgb_avgs[3].1[2], 0.0);
    // Linear 0.214 is below the 0.65 knee -> exact sRGB ~128/255.
    assert!(
        (scrgb_avgs[4].1[2] - 128.0).abs() <= 2.0,
        "expected scRGB 0.214 -> ~128/255, got {}",
        scrgb_avgs[4].1[2]
    );
    // Strict monotonicity across [zero, 0.214, 0.65, 1.0, 203nits, 1000nits, 10000nits, +Inf].
    let mono_indices = [3, 4, 5, 6, 7, 8, 9, 10];
    for pair in mono_indices.windows(2) {
        let lo = scrgb_avgs[pair[0]].1[2];
        let hi = scrgb_avgs[pair[1]].1[2];
        assert!(
            hi > lo || (hi >= 254.0 && lo >= 254.0),
            "scRGB tone-map must be strictly monotonic: {} ({lo:.2}) vs {} ({hi:.2})",
            scrgb_avgs[pair[0]].0,
            scrgb_avgs[pair[1]].0
        );
    }
    // 1000 nits must remain distinguishable from 100 nits without flat-clipping.
    assert!(scrgb_avgs[8].1[2] > scrgb_avgs[6].1[2] + 10.0);
    // +Inf saturates cleanly at 255 with alpha clamped to 255.
    assert!(scrgb_avgs[10].1[2] >= 254.0);
    assert_eq!(scrgb_avgs[10].1[3], 255.0);
    // Half alpha preserves straight/linear alpha channel ~127.5.
    assert!((scrgb_avgs[11].1[3] - 127.5).abs() <= 1.5);

    // Repeat identical FP16 frame + identical HdrToneMapMode -> Unchanged.
    let unchanged = engine
        .process_cpu_pixels_with_vk_format_and_hdr_for_test(
            sid,
            1,
            w,
            h,
            &fp16_scrgb,
            vk::Format::R16G16B16A16_SFLOAT,
            false,
            mode_scrgb,
            BufferFormat::Argb8888,
            false,
            false,
            None,
            None,
            false,
            false,
            &mut scratch_buf,
        )
        .unwrap();
    assert!(
        matches!(unchanged, VulkanFrameOutcome::Unchanged),
        "identical FP16 HDR frame must hash Unchanged"
    );

    // --- 2. PQ ST.2084 BT.2020 (`sdr_white_nits = 203.0`) on same surface ---
    // Changing `HdrToneMapMode` MUST force re-scan (`Dirty`) even on same surface.
    let pq_bands: [(&str, [f32; 4]); 8] = [
        ("pq_0", [0.0, 0.0, 0.0, 1.0]),
        ("pq_10nits", [0.300, 0.300, 0.300, 1.0]),
        ("pq_100nits", [0.5081, 0.5081, 0.5081, 1.0]),
        ("pq_203nits", [0.5807, 0.5807, 0.5807, 1.0]),
        ("pq_1000nits", [0.7518, 0.7518, 0.7518, 1.0]),
        ("pq_4000nits", [0.9026, 0.9026, 0.9026, 1.0]),
        ("pq_10000nits", [1.0, 1.0, 1.0, 1.0]),
        ("pq_bt2020_red", [0.5807, 0.0, 0.0, 1.0]),
    ];
    let mut fp16_pq = vec![0u8; (w as usize) * (h as usize) * 8];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let band = (x / 16).min(pq_bands.len() - 1);
            let px = pq_bands[band].1;
            let off = (y * (w as usize) + x) * 8;
            fp16_pq[off..off + 8]
                .copy_from_slice(&encode_fp16_rgba_pixel(px[0], px[1], px[2], px[3]));
        }
    }

    let mode_pq = HdrToneMapMode::PqBt2020 {
        sdr_white_nits: 203,
    };
    let VulkanFrameOutcome::Dirty(dirty_pq) = engine
        .process_cpu_pixels_with_vk_format_and_hdr_for_test(
            sid,
            1,
            w,
            h,
            &fp16_pq,
            vk::Format::R16G16B16A16_SFLOAT,
            false,
            mode_pq,
            BufferFormat::Xrgb8888,
            false,
            false,
            None,
            None,
            false,
            false,
            &mut scratch_buf,
        )
        .unwrap()
    else {
        panic!("PQ BT.2020 frame must be Dirty");
    };
    let meta_xrgb = BufferMetadata {
        format: BufferFormat::Xrgb8888,
        ..meta_argb
    };
    let pq_bgra = build_pixels_from_vulkan_patches(meta_xrgb, &dirty_pq).unwrap();

    let pq_band_avg = |band_idx: usize| -> [f64; 4] {
        let mut sums = [0.0f64; 4];
        let mut count = 0.0f64;
        for y in 8..120 {
            for x in (band_idx * 16 + 2)..(band_idx * 16 + 14) {
                let off = (y * (w as usize) + x) * 4;
                for c in 0..4 {
                    sums[c] += f64::from(pq_bgra[off + c]);
                }
                count += 1.0;
            }
        }
        [
            sums[0] / count,
            sums[1] / count,
            sums[2] / count,
            sums[3] / count,
        ]
    };

    let mut pq_avgs = Vec::new();
    for (idx, (label, _)) in pq_bands.iter().enumerate() {
        let avg = pq_band_avg(idx);
        eprintln!(
            "CM5_LAVAPIPE[pq:{label}] B={:.2} G={:.2} R={:.2} A={:.2}",
            avg[0], avg[1], avg[2], avg[3]
        );
        pq_avgs.push((label, avg));
    }

    assert_eq!(pq_avgs[0].1[2], 0.0);
    // Strict monotonicity from 0 to 10000 nits.
    for i in 0..6 {
        let lo = pq_avgs[i].1[2];
        let hi = pq_avgs[i + 1].1[2];
        assert!(
            hi > lo,
            "PQ tone-map must be strictly monotonic: {} ({lo:.2}) vs {} ({hi:.2})",
            pq_avgs[i].0,
            pq_avgs[i + 1].0
        );
    }
    // 203 nits (SDR reference white) should land near ~234/255 (shoulder compression).
    assert!(
        (225.0..=245.0).contains(&pq_avgs[3].1[2]),
        "expected PQ 203 nits in [225, 245], got {}",
        pq_avgs[3].1[2]
    );
    // 1000 nits clearly brighter than 203 nits.
    assert!(pq_avgs[4].1[2] > pq_avgs[3].1[2] + 10.0);
    // Saturated BT.2020 red maps to bright sRGB red with clamped non-negative G/B.
    assert!(pq_avgs[7].1[2] > 230.0);
    assert!(pq_avgs[7].1[1] <= 1.0);
    assert!(pq_avgs[7].1[0] <= 1.0);
    // Xrgb8888 forces opaque alpha = 255 on every pixel.
    assert_eq!(pq_avgs[7].1[3], 255.0);

    engine.context().assert_no_validation_errors();
}
