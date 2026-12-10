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

use std::mem;
use std::mem::offset_of;

use ash::vk;
use wprs_proto::serialization::VideoCodec;
use wprs_proto::serialization::VideoColorSpace;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland::BufferFormat;
use wprs_proto::serialization::wayland::BufferMetadata;
#[cfg(not(miri))]
use wprs_proto::serialization::wayland::WlSurfaceId;

use crate::server::dmabuf::DmabufCpuBacking;
use crate::server::dmabuf::DmabufReadRect;
#[cfg(not(miri))]
use crate::server::vulkan::VulkanComputeContext;
#[cfg(not(miri))]
use crate::server::vulkan::VulkanComputeEngine;
use crate::server::vulkan::VulkanDirtyFrame;
use crate::server::vulkan::VulkanDirtyPatch;
#[cfg(not(miri))]
use crate::server::vulkan::VulkanFrameOutcome;
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_DOWNSCALE_2X;
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_FULL_RANGE;
use crate::server::vulkan::abi::BgraToNv12PushConstants;
use crate::server::vulkan::abi::DamageRectGpu;
use crate::server::vulkan::abi::DiffScanPushConstants;
use crate::server::vulkan::abi::DirtyQuadMeta;
use crate::server::vulkan::abi::ImageImportCache;
use crate::server::vulkan::abi::IndirectDispatchHeader;
use crate::server::vulkan::abi::MAX_DAMAGE_RECTS;
use crate::server::vulkan::abi::META_FLAG_ALL_OPAQUE;
use crate::server::vulkan::abi::META_FLAG_IS_SOLID;
use crate::server::vulkan::abi::PackPushConstants;
use crate::server::vulkan::abi::QUAD_H;
use crate::server::vulkan::abi::QUAD_W;
use crate::server::vulkan::abi::STAGING_ENTRY_ALIGN;
use crate::server::vulkan::abi::align_staging_bytes;
use crate::server::vulkan::abi::clamp_damage_rects_for_gpu;
use crate::server::vulkan::abi::matches_drm_device;
use crate::server::vulkan::abi::max_staging_bytes_for_frame;
use crate::server::vulkan::abi::plan_dirty_quad_patches;
use crate::server::vulkan::abi::quad_grid_dims;
use crate::server::vulkan::abi::scan_quad_cpu_reference;
use crate::server::vulkan::abi::validate_dirty_quad_meta;
use crate::server::vulkan::context::VideoEncodeCodecCaps;
use crate::server::vulkan::pipeline::build_shadow_readback_metas;
use crate::server::vulkan::pipeline::partition_video_dirty_quads;
use crate::server::vulkan::video_encode::Av1SequenceHeaderBundle;
use crate::server::vulkan::video_encode::DpbRingState;
use crate::server::vulkan::video_encode::H264ParamsBundle;
use crate::server::vulkan::video_encode::H265ParamsBundle;
use crate::server::vulkan::video_encode::LOW_DELAY_GOP_FRAME_COUNT;
use crate::server::vulkan::video_encode::RateControlPlan;
use crate::server::vulkan::video_encode::align_coded_extent;
use crate::server::vulkan::video_encode::assemble_encoded_frame;
use crate::server::vulkan::video_encode::build_av1_ref_arrays;
use crate::server::vulkan::video_encode::build_h265_short_term_ref_pic_set;
use crate::server::vulkan::video_encode::has_leading_sequence_header;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1DecoderModelInfo;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1ExtensionHeader;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1OperatingPointInfo;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1OperatingPointInfoFlags;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1PictureInfo;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1PictureInfoFlags;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1ReferenceInfo;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1ReferenceInfoFlags;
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
fn try_lavapipe_engine() -> Option<VulkanComputeEngine> {
    match VulkanComputeContext::new_software_lavapipe().and_then(VulkanComputeEngine::new) {
        Ok(engine) => {
            eprintln!(
                "Lavapipe Vulkan compute engine initialized: {} (staging_cached={})",
                engine.device_name(),
                engine.staging_is_cached()
            );
            Some(engine)
        },
        Err(err) => {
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
    assert_eq!(mem::size_of::<DiffScanPushConstants>(), 32);
    assert_eq!(mem::size_of::<PackPushConstants>(), 16);
    assert_eq!(mem::size_of::<IndirectDispatchHeader>(), 16);
    assert_eq!(mem::size_of::<DamageRectGpu>(), 16);
    assert_eq!(mem::size_of::<DirtyQuadMeta>(), 64);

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
        staging_byte_offset: 64,
        staging_byte_len: 8 * 17 * 4,
        solid_px: u32::from_le_bytes([0x11, 0x22, 0x33, 0xFF]),
        flags: META_FLAG_IS_SOLID | META_FLAG_ALL_OPAQUE,
        quad_w: 128,
        quad_h: 128,
        hash0: 0x0102_0304,
        hash1: 0x0506_0708,
        hash2: 0x090A_0B0C,
        hash3: 0x0D0E_0F10,
    };
    assert_eq!(meta.solid_pixel(), Some([0x11, 0x22, 0x33, 0xFF]));
    assert!(meta.all_opaque());
    assert_eq!(
        meta.hash_bytes(),
        [
            0x04, 0x03, 0x02, 0x01, 0x08, 0x07, 0x06, 0x05, 0x0C, 0x0B, 0x0A, 0x09, 0x10, 0x0F,
            0x0E, 0x0D,
        ]
    );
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

    // DirtyQuadMeta validation & deterministic ordering.
    let m_second = DirtyQuadMeta {
        quad_x: 1,
        quad_y: 0,
        min_x: 0,
        min_y: 0,
        max_x: 1,
        max_y: 1,
        staging_byte_offset: 32,
        staging_byte_len: 16,
        solid_px: 0,
        flags: META_FLAG_ALL_OPAQUE,
        quad_w: 2,
        quad_h: 128,
        hash0: 1,
        hash1: 2,
        hash2: 3,
        hash3: 4,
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
        hash0: 5,
        hash1: 6,
        hash2: 7,
        hash3: 8,
    };
    let patches = plan_dirty_quad_patches(&[m_second, m_first], 130, 128, 64).unwrap();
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
    assert_eq!((patches[1].quad_x, patches[1].quad_y), (1, 0));
    assert_eq!(
        patches[1].rect,
        DmabufReadRect {
            x: 128,
            y: 0,
            w: 2,
            h: 2,
        }
    );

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

    // Tier 1: HOST_VISIBLE | HOST_COHERENT | HOST_CACHED.
    assert_eq!(
        select_staging_memory_type(0b11111, &all_types),
        Some(StagingMemoryChoice {
            type_index: 4,
            is_cached: true,
            is_coherent: true,
        })
    );
    // Tier 2: HOST_VISIBLE | HOST_CACHED (mask out index 4).
    assert_eq!(
        select_staging_memory_type(0b01111, &all_types),
        Some(StagingMemoryChoice {
            type_index: 3,
            is_cached: true,
            is_coherent: false,
        })
    );
    // Tier 3: HOST_VISIBLE | HOST_COHERENT (WC coherent, mask out 3 & 4).
    assert_eq!(
        select_staging_memory_type(0b00111, &all_types),
        Some(StagingMemoryChoice {
            type_index: 2,
            is_cached: false,
            is_coherent: true,
        })
    );
    // Tier 4: HOST_VISIBLE only (WC non-coherent, mask out 2, 3, 4).
    assert_eq!(
        select_staging_memory_type(0b00011, &all_types),
        Some(StagingMemoryChoice {
            type_index: 1,
            is_cached: false,
            is_coherent: false,
        })
    );
    // DEVICE_LOCAL only -> None.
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
        // Test every source/destination misalignment offset `0..=32` on shorter
        // slices and representative offsets on larger slices so Miri completes
        // quickly while exercising every prefix/body/suffix edge case.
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
fn test_dmabuf_cpu_backing_apply_vulkan_patches() {
    let meta = make_metadata(8, 6, BufferFormat::Argb8888);
    let full_pixels = make_gradient_bgra(8, 6, 1, 0xFF);
    let full_frame = VulkanDirtyFrame {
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
            hash: [0; 16],
        }],
        packed_pixels: full_pixels.clone(),
    };
    let mut backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &full_frame).unwrap();
    assert_eq!(backing.pixels(), full_pixels.as_slice());

    // Partial coverage on fresh full-frame construction must fail loudly.
    let partial_frame = VulkanDirtyFrame {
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
            hash: [0; 16],
        }],
        packed_pixels: vec![0x77u8; 3 * 2 * 4],
    };
    assert!(DmabufCpuBacking::new_from_vulkan_patches(meta, &partial_frame).is_err());

    // Applying a partial patch into an existing matching backing splices only
    // those pixels and returns the exact tight rectangle.
    let rects = backing
        .apply_vulkan_patches(meta, &partial_frame)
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

    // Resize replaces backing and returns `Ok(None)` (full scan damage).
    let resized_meta = make_metadata(4, 4, BufferFormat::Xrgb8888);
    let resized_pixels = make_gradient_bgra(4, 4, 9, 0xFF);
    let resized_frame = VulkanDirtyFrame {
        patches: vec![VulkanDirtyPatch {
            quad_x: 0,
            quad_y: 0,
            quad_w: 4,
            quad_h: 4,
            rect: DmabufReadRect::full(4, 4),
            staging_offset: 0,
            staging_len: resized_pixels.len(),
            solid_px: None,
            all_opaque: true,
            hash: [0; 16],
        }],
        packed_pixels: resized_pixels.clone(),
    };
    assert_eq!(
        backing
            .apply_vulkan_patches(resized_meta, &resized_frame)
            .unwrap(),
        None
    );
    assert_eq!(backing.metadata(), resized_meta);
    assert_eq!(backing.pixels(), resized_pixels.as_slice());
}

#[test]
fn test_cpu_hash_reference_determinism_and_alpha_semantics() {
    let a = make_gradient_bgra(16, 16, 3, 0x10);
    let b = make_gradient_bgra(16, 16, 3, 0x99);
    // Under Xrgb8888 (has_alpha = false), byte 3 is ignored and canonicalized to 0xFF.
    let ra_xrgb = scan_quad_cpu_reference(&a, 16, 16, 0, 0, false);
    let rb_xrgb = scan_quad_cpu_reference(&b, 16, 16, 0, 0, false);
    assert_eq!(ra_xrgb, rb_xrgb);
    assert!(ra_xrgb.all_opaque);

    // Under Argb8888 (has_alpha = true), alpha difference changes the 128-bit hash.
    let ra_argb = scan_quad_cpu_reference(&a, 16, 16, 0, 0, true);
    let rb_argb = scan_quad_cpu_reference(&b, 16, 16, 0, 0, true);
    assert_ne!(ra_argb.hash, rb_argb.hash);
    assert!(!ra_argb.all_opaque);

    // Single-bit RGB change changes hash.
    let mut c = a;
    c[0] ^= 1;
    let rc_xrgb = scan_quad_cpu_reference(&c, 16, 16, 0, 0, false);
    assert_ne!(ra_xrgb.hash, rc_xrgb.hash);
}

// ---------------------------------------------------------------------------
// Live Mesa Lavapipe Vulkan 1.2 compute end-to-end tests
// ---------------------------------------------------------------------------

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
    assert_eq!(p.hash, expected_ref.hash);
    assert_eq!(p.solid_px, expected_ref.solid_px);
    assert_eq!(p.all_opaque, expected_ref.all_opaque);

    let tight_rects = backing
        .apply_vulkan_patches(meta, &dirty2)
        .unwrap()
        .unwrap();
    assert_eq!(tight_rects, vec![Rectangle::new(145, 130, 1, 1)]);
    assert_eq!(backing.pixels(), frame2.as_slice());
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
    backing.apply_vulkan_patches(meta, &d2).unwrap();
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
    backing.apply_vulkan_patches(meta, &d3a).unwrap();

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
    backing.apply_vulkan_patches(meta, &d3b).unwrap();
    assert_eq!(backing.pixels(), frame3.as_slice());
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
            assert_eq!(patch.hash, expected.hash, "hash mismatch at {w}x{h}");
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
        backing.apply_vulkan_patches(meta, &d3).unwrap();
        assert_eq!(backing.pixels(), frame3.as_slice());
    }
}

#[cfg(not(miri))]
#[test]
fn test_lavapipe_solid_opaque_and_translucent_tiles() {
    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };
    let sid = WlSurfaceId(300);
    let (w, h) = (QUAD_W * 2, QUAD_H);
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
    assert_eq!(d1.patches[0].solid_px, Some(opaque_color));
    assert!(d1.patches[0].all_opaque);
    assert_eq!(d1.patches[1].solid_px, Some(translucent_color));
    assert!(!d1.patches[1].all_opaque);
    assert_eq!(
        d1.patches[0].hash,
        scan_quad_cpu_reference(&frame1, w, h, 0, 0, true).hash
    );
    assert_eq!(
        d1.patches[1].hash,
        scan_quad_cpu_reference(&frame1, w, h, 1, 0, true).hash
    );

    // Perturb 1 pixel in quad (0, 0) -> no longer solid, hash changes.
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
    assert!(d2.patches[0].all_opaque);
    assert_ne!(d2.patches[0].hash, d1.patches[0].hash);
    assert_eq!(
        d2.patches[0].hash,
        scan_quad_cpu_reference(&frame2, w, h, 0, 0, true).hash
    );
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

    // Destroy surface frees its VRAM shadow.
    engine.destroy_surface(sid);
    assert_eq!(engine.shadow_count(), 0);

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
        assert_eq!(a.hash, b.hash);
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
        assert_eq!(a.hash, b.hash);
        assert_eq!(
            &wb2.packed_pixels[a.staging_offset..a.staging_offset + a.staging_len],
            &wc2.packed_pixels[b.staging_offset..b.staging_offset + b.staging_len],
        );
    }

    backing_wb.apply_vulkan_patches(meta, &wb2).unwrap();
    backing_wc.apply_vulkan_patches(meta, &wc2).unwrap();
    assert_eq!(backing_wb.pixels(), frame2.as_slice());
    assert_eq!(backing_wc.pixels(), frame2.as_slice());
}

// ---------------------------------------------------------------------------
// Phase 2a: Pure-Rust Miri-safe Vulkan Video ABI & state machine tests
// ---------------------------------------------------------------------------

#[test]
fn test_vk_khr_video_encode_av1_abi_sizes_and_offsets() {
    assert_eq!(mem::size_of::<BgraToNv12PushConstants>(), 36);
    assert_eq!(BGRA_TO_NV12_FLAG_FULL_RANGE, 1 << 0);
    assert_eq!(BGRA_TO_NV12_FLAG_DOWNSCALE_2X, 1 << 1);

    // Fixed-width C ABI structs (pointer-size independent).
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
    assert_eq!(StdVideoEncodeAV1PictureInfoFlags::SHOW_FRAME, 0x0800_0000);
    assert_eq!(mem::size_of::<StdVideoEncodeAV1ReferenceInfoFlags>(), 4);
    assert_eq!(mem::size_of::<VkVideoEncodeAV1QIndexKHR>(), 12);
    assert_eq!(mem::align_of::<VkVideoEncodeAV1QIndexKHR>(), 4);
    assert_eq!(mem::size_of::<VkVideoEncodeAV1FrameSizeKHR>(), 12);
    assert_eq!(mem::align_of::<VkVideoEncodeAV1FrameSizeKHR>(), 4);

    // 64-bit LP64 Khronos Vulkan C ABI sizes and field offsets.
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(mem::size_of::<StdVideoEncodeAV1PictureInfo>(), 152);
        assert_eq!(mem::align_of::<StdVideoEncodeAV1PictureInfo>(), 8);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, flags), 0);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, frame_type), 4);
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, frame_presentation_time),
            8
        );
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, current_frame_id),
            12
        );
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, order_hint), 16);
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, primary_ref_frame),
            17
        );
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, refresh_frame_flags),
            18
        );
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, coded_denom), 19);
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, render_width_minus_1),
            20
        );
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, render_height_minus_1),
            22
        );
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, interpolation_filter),
            24
        );
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, TxMode), 28);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, delta_q_res), 32);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, delta_lf_res), 33);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, ref_order_hint), 34);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, ref_frame_idx), 42);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, reserved1), 49);
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, delta_frame_id_minus_1),
            52
        );
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, pTileInfo), 80);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, pQuantization), 88);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, pSegmentation), 96);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, pLoopFilter), 104);
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, pCDEF), 112);
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, pLoopRestoration),
            120
        );
        assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, pGlobalMotion), 128);
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, pExtensionHeader),
            136
        );
        assert_eq!(
            offset_of!(StdVideoEncodeAV1PictureInfo, pBufferRemovalTimes),
            144
        );

        assert_eq!(mem::size_of::<StdVideoEncodeAV1ReferenceInfo>(), 24);
        assert_eq!(mem::align_of::<StdVideoEncodeAV1ReferenceInfo>(), 8);
        assert_eq!(offset_of!(StdVideoEncodeAV1ReferenceInfo, flags), 0);
        assert_eq!(offset_of!(StdVideoEncodeAV1ReferenceInfo, RefFrameId), 4);
        assert_eq!(offset_of!(StdVideoEncodeAV1ReferenceInfo, frame_type), 8);
        assert_eq!(offset_of!(StdVideoEncodeAV1ReferenceInfo, OrderHint), 12);
        assert_eq!(offset_of!(StdVideoEncodeAV1ReferenceInfo, reserved1), 13);
        assert_eq!(
            offset_of!(StdVideoEncodeAV1ReferenceInfo, pExtensionHeader),
            16
        );

        assert_eq!(
            mem::size_of::<VkPhysicalDeviceVideoEncodeAV1FeaturesKHR>(),
            24
        );
        assert_eq!(
            mem::align_of::<VkPhysicalDeviceVideoEncodeAV1FeaturesKHR>(),
            8
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVideoEncodeAV1FeaturesKHR, sType),
            0
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVideoEncodeAV1FeaturesKHR, pNext),
            8
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVideoEncodeAV1FeaturesKHR, videoEncodeAV1),
            16
        );

        assert_eq!(mem::size_of::<VkVideoEncodeAV1CapabilitiesKHR>(), 128);
        assert_eq!(mem::align_of::<VkVideoEncodeAV1CapabilitiesKHR>(), 8);
        assert_eq!(offset_of!(VkVideoEncodeAV1CapabilitiesKHR, flags), 16);
        assert_eq!(offset_of!(VkVideoEncodeAV1CapabilitiesKHR, maxLevel), 20);
        assert_eq!(
            offset_of!(VkVideoEncodeAV1CapabilitiesKHR, codedPictureAlignment),
            24
        );
        assert_eq!(offset_of!(VkVideoEncodeAV1CapabilitiesKHR, maxTiles), 32);
        assert_eq!(offset_of!(VkVideoEncodeAV1CapabilitiesKHR, minTileSize), 40);
        assert_eq!(offset_of!(VkVideoEncodeAV1CapabilitiesKHR, maxTileSize), 48);
        assert_eq!(
            offset_of!(VkVideoEncodeAV1CapabilitiesKHR, superblockSizes),
            56
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1CapabilitiesKHR, maxSingleReferenceCount),
            60
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1CapabilitiesKHR, stdSyntaxFlags),
            124
        );

        assert_eq!(mem::size_of::<VkVideoEncodeAV1SessionCreateInfoKHR>(), 24);
        assert_eq!(mem::align_of::<VkVideoEncodeAV1SessionCreateInfoKHR>(), 8);
        assert_eq!(
            offset_of!(VkVideoEncodeAV1SessionCreateInfoKHR, useMaxLevel),
            16
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1SessionCreateInfoKHR, maxLevel),
            20
        );

        assert_eq!(
            mem::size_of::<VkVideoEncodeAV1SessionParametersCreateInfoKHR>(),
            48
        );
        assert_eq!(
            mem::align_of::<VkVideoEncodeAV1SessionParametersCreateInfoKHR>(),
            8
        );
        assert_eq!(
            offset_of!(
                VkVideoEncodeAV1SessionParametersCreateInfoKHR,
                pStdSequenceHeader
            ),
            16
        );
        assert_eq!(
            offset_of!(
                VkVideoEncodeAV1SessionParametersCreateInfoKHR,
                pStdDecoderModelInfo
            ),
            24
        );
        assert_eq!(
            offset_of!(
                VkVideoEncodeAV1SessionParametersCreateInfoKHR,
                stdOperatingPointCount
            ),
            32
        );
        assert_eq!(
            offset_of!(
                VkVideoEncodeAV1SessionParametersCreateInfoKHR,
                pStdOperatingPoints
            ),
            40
        );

        assert_eq!(mem::size_of::<VkVideoEncodeAV1PictureInfoKHR>(), 80);
        assert_eq!(mem::align_of::<VkVideoEncodeAV1PictureInfoKHR>(), 8);
        assert_eq!(
            offset_of!(VkVideoEncodeAV1PictureInfoKHR, predictionMode),
            16
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1PictureInfoKHR, rateControlGroup),
            20
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1PictureInfoKHR, constantQIndex),
            24
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1PictureInfoKHR, pStdPictureInfo),
            32
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1PictureInfoKHR, referenceNameSlotIndices),
            40
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1PictureInfoKHR, primaryReferenceCdfOnly),
            68
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1PictureInfoKHR, generateObuExtensionHeader),
            72
        );

        assert_eq!(mem::size_of::<VkVideoEncodeAV1DpbSlotInfoKHR>(), 24);
        assert_eq!(mem::align_of::<VkVideoEncodeAV1DpbSlotInfoKHR>(), 8);
        assert_eq!(
            offset_of!(VkVideoEncodeAV1DpbSlotInfoKHR, pStdReferenceInfo),
            16
        );

        assert_eq!(mem::size_of::<VkVideoEncodeAV1ProfileInfoKHR>(), 24);
        assert_eq!(mem::align_of::<VkVideoEncodeAV1ProfileInfoKHR>(), 8);
        assert_eq!(offset_of!(VkVideoEncodeAV1ProfileInfoKHR, stdProfile), 16);

        assert_eq!(mem::size_of::<VkVideoEncodeAV1RateControlInfoKHR>(), 40);
        assert_eq!(mem::align_of::<VkVideoEncodeAV1RateControlInfoKHR>(), 8);
        assert_eq!(offset_of!(VkVideoEncodeAV1RateControlInfoKHR, flags), 16);
        assert_eq!(
            offset_of!(VkVideoEncodeAV1RateControlInfoKHR, gopFrameCount),
            20
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1RateControlInfoKHR, keyFramePeriod),
            24
        );
        assert_eq!(
            offset_of!(
                VkVideoEncodeAV1RateControlInfoKHR,
                consecutiveBipredictiveFrameCount
            ),
            28
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1RateControlInfoKHR, temporalLayerCount),
            32
        );

        assert_eq!(
            mem::size_of::<VkVideoEncodeAV1RateControlLayerInfoKHR>(),
            64
        );
        assert_eq!(
            mem::align_of::<VkVideoEncodeAV1RateControlLayerInfoKHR>(),
            8
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1RateControlLayerInfoKHR, useMinQIndex),
            16
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1RateControlLayerInfoKHR, minQIndex),
            20
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1RateControlLayerInfoKHR, useMaxQIndex),
            32
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1RateControlLayerInfoKHR, maxQIndex),
            36
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1RateControlLayerInfoKHR, useMaxFrameSize),
            48
        );
        assert_eq!(
            offset_of!(VkVideoEncodeAV1RateControlLayerInfoKHR, maxFrameSize),
            52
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
        nv12_supports_storage: true,
        std_header_version: vk::ExtensionProperties::default(),
        av1_max_level: vk::native::StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_1,
        h264_max_level: vk::native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_1,
        h265_max_level: vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1,
    }
}

#[test]
fn test_video_encode_align_coded_extent_granularity_and_bounds() {
    let caps_64 = make_test_codec_caps(VideoCodec::Av1, 128, 128, 4096, 4096, 64, 64);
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

    let caps_16 = make_test_codec_caps(VideoCodec::H264, 64, 64, 3840, 2160, 16, 16);
    assert_eq!(
        align_coded_extent(1920, 1080, &caps_16).unwrap(),
        (1920, 1088)
    );
    // 3840x2160 aligns to 3840x2160 (2160 % 16 == 0).
    assert_eq!(
        align_coded_extent(3840, 2160, &caps_16).unwrap(),
        (3840, 2160)
    );
    // 3840x2162 aligns to 3840x2176 which exceeds max 2160 -> rejected loudly.
    assert!(align_coded_extent(3840, 2162, &caps_16).is_err());
}

#[test]
fn test_dpb_ring_state_idr_pframe_cycling_and_reset() {
    let mut dpb = DpbRingState::default();

    // Frame 0: initial IDR resets session, targets slot 0, zero references.
    let f0 = dpb.plan_frame(false);
    assert!(f0.is_idr);
    assert!(f0.needs_session_reset);
    assert_eq!(f0.setup_slot, 0);
    assert_eq!(f0.ref_slot, None);
    assert_eq!(
        (f0.frame_num, f0.poc, f0.order_hint, f0.idr_pic_id),
        (0, 0, 0, 0)
    );
    dpb.commit_frame(f0);

    // Frame 1: P-frame references slot 0 (IDR), writes slot 1.
    let f1 = dpb.plan_frame(false);
    assert!(!f1.is_idr);
    assert!(!f1.needs_session_reset);
    assert_eq!(f1.setup_slot, 1);
    assert_eq!(f1.ref_slot, Some(0));
    assert_eq!((f1.frame_num, f1.poc, f1.order_hint), (1, 2, 1));
    assert!(f1.prev_is_idr);
    assert_eq!(
        (f1.prev_frame_num, f1.prev_poc, f1.prev_order_hint),
        (0, 0, 0)
    );
    assert_eq!(build_av1_ref_arrays(f1), ([0; 8], [0; 7]));
    let rps1 = build_h265_short_term_ref_pic_set(f1);
    assert_eq!(rps1.num_negative_pics, 1);
    assert_eq!(rps1.num_positive_pics, 0);
    assert_eq!(rps1.used_by_curr_pic_s0_flag, 1);
    assert_eq!(rps1.delta_poc_s0_minus1[0], 1);
    dpb.commit_frame(f1);

    // Frame 2: P-frame references slot 1 (non-IDR), cycles back to slot 0.
    let f2 = dpb.plan_frame(false);
    assert!(!f2.is_idr);
    assert_eq!(f2.setup_slot, 0);
    assert_eq!(f2.ref_slot, Some(1));
    assert_eq!((f2.frame_num, f2.poc, f2.order_hint), (2, 4, 2));
    assert!(!f2.prev_is_idr);
    assert_eq!(
        (f2.prev_frame_num, f2.prev_poc, f2.prev_order_hint),
        (1, 2, 1)
    );
    assert_eq!(build_av1_ref_arrays(f2), ([0, 1, 0, 0, 0, 0, 0, 0], [1; 7]));
    let rps2 = build_h265_short_term_ref_pic_set(f2);
    assert_eq!(rps2.delta_poc_s0_minus1[0], 1);
    dpb.commit_frame(f2);

    // Frame 3: P-frame references slot 0 (order_hint 2), writes slot 1.
    let f3_inter = dpb.plan_frame(false);
    assert_eq!(f3_inter.setup_slot, 1);
    assert_eq!(f3_inter.ref_slot, Some(0));
    assert_eq!(
        build_av1_ref_arrays(f3_inter),
        ([2, 1, 0, 0, 0, 0, 0, 0], [0; 7])
    );
    dpb.commit_frame(f3_inter);

    // Explicit `force_keyframe` emits IDR with incremented `idr_pic_id` and no
    // session reset (since DPB is already initialized).
    let f3 = dpb.plan_frame(true);
    assert!(f3.is_idr);
    assert!(!f3.needs_session_reset);
    assert_eq!(f3.setup_slot, 0);
    assert_eq!(f3.ref_slot, None);
    assert_eq!(
        (f3.frame_num, f3.poc, f3.order_hint, f3.idr_pic_id),
        (0, 0, 0, 1)
    );
    dpb.commit_frame(f3);

    // Periodic GOP keyframe triggers automatically at `LOW_DELAY_GOP_FRAME_COUNT`
    // so `frame_num` stays below 256 and `poc == 2 * frame_num` never wraps.
    for expected_fn in 1..LOW_DELAY_GOP_FRAME_COUNT {
        let p = dpb.plan_frame(false);
        assert!(!p.is_idr);
        assert_eq!(p.frame_num, expected_fn);
        assert_eq!(p.poc, (expected_fn as i32) * 2);
        dpb.commit_frame(p);
    }
    let periodic_idr = dpb.plan_frame(false);
    assert!(periodic_idr.is_idr);
    assert!(!periodic_idr.needs_session_reset);
    assert_eq!(periodic_idr.setup_slot, 0);
    assert_eq!(periodic_idr.ref_slot, None);
    assert_eq!(periodic_idr.frame_num, 0);
    assert_eq!(periodic_idr.poc, 0);
    assert_eq!(periodic_idr.idr_pic_id, 2);
    dpb.commit_frame(periodic_idr);

    // Reset (e.g. error recovery / resize) requires a fresh session reset + IDR.
    dpb.reset();
    let f4 = dpb.plan_frame(false);
    assert!(f4.is_idr);
    assert!(f4.needs_session_reset);
    assert_eq!(f4.setup_slot, 0);
    assert_eq!(f4.ref_slot, None);
    assert_eq!(f4.idr_pic_id, 3);
}

#[test]
fn test_rate_control_plan_priority_clamping_and_reconfigure_threshold() {
    // Prefers CBR over VBR when both are advertised.
    let cbr = RateControlPlan::compute(
        vk::VideoEncodeRateControlModeFlagsKHR::CBR | vk::VideoEncodeRateControlModeFlagsKHR::VBR,
        8_000,
        60,
    );
    assert_eq!(
        cbr.mode.as_raw(),
        vk::VideoEncodeRateControlModeFlagsKHR::CBR.as_raw()
    );
    assert_eq!(cbr.average_bitrate_bps, 8_000_000);
    assert_eq!(cbr.max_bitrate_bps, 8_000_000);
    assert_eq!(
        (cbr.frame_rate_numerator, cbr.frame_rate_denominator),
        (60, 1)
    );

    // Falls back to VBR (1.5x peak) when only VBR is supported.
    let vbr = RateControlPlan::compute(vk::VideoEncodeRateControlModeFlagsKHR::VBR, 8_000, 120);
    assert_eq!(
        vbr.mode.as_raw(),
        vk::VideoEncodeRateControlModeFlagsKHR::VBR.as_raw()
    );
    assert_eq!(vbr.average_bitrate_bps, 8_000_000);
    assert_eq!(vbr.max_bitrate_bps, 12_000_000);

    // Falls back to DISABLED when neither CBR nor VBR is advertised, clamping FPS & bitrate.
    let dis = RateControlPlan::compute(vk::VideoEncodeRateControlModeFlagsKHR::empty(), 0, 0);
    assert_eq!(
        dis.mode.as_raw(),
        vk::VideoEncodeRateControlModeFlagsKHR::DISABLED.as_raw()
    );
    assert_eq!(dis.frame_rate_numerator, 1);
    assert_eq!(
        dis.average_bitrate_bps,
        u64::from(wprs_proto::args::MIN_VIDEO_BITRATE_KBPS) * 1_000
    );

    // Reconfigure threshold: <5% bitrate drift does not trigger reconfiguration,
    // >=5% drift or FPS change does.
    let slight = RateControlPlan::compute(vk::VideoEncodeRateControlModeFlagsKHR::CBR, 8_200, 60);
    assert!(!slight.should_reconfigure(Some(&cbr)));
    let larger = RateControlPlan::compute(vk::VideoEncodeRateControlModeFlagsKHR::CBR, 8_500, 60);
    assert!(larger.should_reconfigure(Some(&cbr)));
    let fps_change =
        RateControlPlan::compute(vk::VideoEncodeRateControlModeFlagsKHR::CBR, 8_000, 30);
    assert!(fps_change.should_reconfigure(Some(&cbr)));
    assert!(cbr.should_reconfigure(None));
}

#[test]
fn test_bitstream_sequence_header_detection_and_idr_assembly() {
    // AV1: OBU_SEQUENCE_HEADER (type 1 = 0x0A with size bit) or OBU_TD (0x12 0x00) + OBU_SEQ (0x0A).
    let av1_seq_hdr = [0x0Au8, 0x02, 0xAA, 0xBB];
    let av1_td_seq = [0x12u8, 0x00, 0x0A, 0x01, 0xCC, 0x32, 0x01, 0xDD];
    let av1_frame_only = [0x32u8, 0x02, 0x11, 0x22];
    assert!(has_leading_sequence_header(VideoCodec::Av1, &av1_seq_hdr));
    assert!(has_leading_sequence_header(VideoCodec::Av1, &av1_td_seq));
    assert!(!has_leading_sequence_header(
        VideoCodec::Av1,
        &av1_frame_only
    ));

    // Keyframe without driver-embedded sequence header gets `session_headers` prepended.
    let mut expected_av1 = av1_seq_hdr.to_vec();
    expected_av1.extend_from_slice(&av1_frame_only);
    assert_eq!(
        assemble_encoded_frame(VideoCodec::Av1, true, &av1_seq_hdr, &av1_frame_only).unwrap(),
        expected_av1
    );
    // Keyframe already carrying sequence header is NOT double-prefixed.
    assert_eq!(
        assemble_encoded_frame(VideoCodec::Av1, true, &av1_seq_hdr, &av1_td_seq).unwrap(),
        av1_td_seq.to_vec()
    );
    // P-frame never gets headers prepended.
    assert_eq!(
        assemble_encoded_frame(VideoCodec::Av1, false, &av1_seq_hdr, &av1_frame_only).unwrap(),
        av1_frame_only.to_vec()
    );

    // H.264: Annex-B 3-byte or 4-byte SPS (NAL type 7 = 0x67) vs IDR slice (NAL type 5 = 0x65).
    let h264_sps_pps = [
        0x00u8, 0x00, 0x00, 0x01, 0x67, 0x4D, 0x00, 0x00, 0x01, 0x68, 0xEE,
    ];
    let h264_idr = [0x00u8, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84];
    assert!(has_leading_sequence_header(VideoCodec::H264, &h264_sps_pps));
    assert!(has_leading_sequence_header(
        VideoCodec::H264,
        &[0x00, 0x00, 0x01, 0x67, 0x4D]
    ));
    assert!(!has_leading_sequence_header(VideoCodec::H264, &h264_idr));
    let assembled_264 =
        assemble_encoded_frame(VideoCodec::H264, true, &h264_sps_pps, &h264_idr).unwrap();
    assert!(assembled_264.starts_with(&h264_sps_pps));
    assert!(assembled_264.ends_with(&h264_idr));

    // H.265: Annex-B VPS (NAL 32 -> 0x40) / SPS (NAL 33 -> 0x42) vs IDR (NAL 19 -> 0x26).
    let h265_vps = [0x00u8, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C];
    let h265_idr = [0x00u8, 0x00, 0x00, 0x01, 0x26, 0x01, 0xAF];
    assert!(has_leading_sequence_header(VideoCodec::H265, &h265_vps));
    assert!(!has_leading_sequence_header(VideoCodec::H265, &h265_idr));
    let assembled_265 =
        assemble_encoded_frame(VideoCodec::H265, true, &h265_vps, &h265_idr).unwrap();
    assert!(assembled_265.starts_with(&h265_vps));
    assert!(assembled_265.ends_with(&h265_idr));

    // Empty bitstream fails loudly.
    assert!(assemble_encoded_frame(VideoCodec::Av1, true, &av1_seq_hdr, &[]).is_err());
}

#[test]
fn test_codec_parameter_bundles_bt709_crop_and_color_range() {
    let av1_full = Av1SequenceHeaderBundle::build(
        1920,
        1080,
        VideoColorSpace::Bt709Full,
        60,
        vk::native::StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_1,
    );
    assert_eq!(av1_full.color_config.flags.color_range(), 1);
    assert_eq!(av1_full.max_frame_width_minus_1, 1919);
    assert_eq!(av1_full.max_frame_height_minus_1, 1079);
    let av1_seq = av1_full.sequence_header();
    assert_eq!(av1_seq.max_frame_width_minus_1, 1919);

    let h264_lim = H264ParamsBundle::build(
        1920,
        1080,
        1920,
        1088,
        VideoColorSpace::Bt709Limited,
        60,
        vk::native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_1,
    );
    assert_eq!(h264_lim.vui.flags.video_full_range_flag(), 0);
    assert_eq!(h264_lim.crop_right, 0);
    assert_eq!(h264_lim.crop_bottom, 4); // (1088 - 1080) / 2 = 4 crop units
    assert_eq!(h264_lim.sps().flags.frame_cropping_flag(), 1);

    let h265_full = H265ParamsBundle::build(
        1920,
        1080,
        1920,
        1088,
        VideoColorSpace::Bt709Full,
        60,
        vk::native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1,
    );
    assert_eq!(h265_full.vui.flags.video_full_range_flag(), 1);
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

    // Active video sub-rect: quads (1..3, 1..2) = (128, 128, 256, 128).
    let dst_rect = VideoRect {
        x: 128,
        y: 128,
        width: 256,
        height: 128,
    };
    let inside_opaque = make_meta(1, 1, 0, 0, 15, 9, META_FLAG_ALL_OPAQUE); // 16x10 = 160 px
    let outside_solid = make_meta(0, 0, 0, 0, 3, 3, META_FLAG_ALL_OPAQUE | META_FLAG_IS_SOLID); // 4x4*4 = 64 B
    let outside_text = make_meta(3, 1, 4, 2, 13, 6, META_FLAG_ALL_OPAQUE); // 10x5*4 = 200 B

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
    // Even solid outside quads MUST allocate valid `crop_w * crop_h * 4` staging ranges
    // so `validate_dirty_quad_meta` and `pack_dirty_tiles.spv` work uniformly.
    assert_eq!(part.outside_metas[0].staging_byte_offset, 0);
    assert_eq!(part.outside_metas[0].staging_byte_len, 64);
    assert_eq!(part.outside_metas[1].staging_byte_offset, 64);
    assert_eq!(part.outside_metas[1].staging_byte_len, 200);
    assert_eq!(part.outside_staging_bytes, 264);
    assert!(
        plan_dirty_quad_patches(&part.outside_metas, 512, 256, part.outside_staging_bytes).is_ok()
    );

    // Translucent quadrant inside `dst_rect` triggers translucent fallback.
    let inside_trans = make_meta(2, 1, 0, 0, 7, 7, 0);
    let part_trans = partition_video_dirty_quads(&[inside_trans], dst_rect, false, true).unwrap();
    assert!(part_trans.translucent_inside);

    // Quadrant straddling unaligned sub-rect edge sets `straddles_boundary = true`.
    let unaligned_rect = VideoRect {
        x: 64,
        y: 64,
        width: 256,
        height: 128,
    };
    let part_straddle =
        partition_video_dirty_quads(&[outside_solid], unaligned_rect, false, true).unwrap();
    assert!(part_straddle.straddles_boundary);

    // `build_shadow_readback_metas` covers `SubRect` + deduplicates `extra_metas`
    // and clips edge quadrants cleanly.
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
    // SubRect covers quads (1, 1) [128x72] and (2, 1) [44x72]; extra adds (0, 0) [128x128];
    // duplicate (1, 1) is deduplicated.
    let coords: Vec<(u32, u32)> = metas.iter().map(|m| (m.quad_x, m.quad_y)).collect();
    assert_eq!(coords, vec![(0, 0), (1, 1), (2, 1)]);
    assert_eq!((metas[2].quad_w, metas[2].quad_h), (44, 72));
    assert!(plan_dirty_quad_patches(&metas, 300, 200, total_bytes).is_ok());
}

// ---------------------------------------------------------------------------
// Phase 2a: Live Mesa Lavapipe `bgra_to_nv12.spv` BT.709 & shadow readback tests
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
        // Coded horizontal padding must replicate the rightmost active pixel.
        let edge = gpu_y[y * (coded_w as usize) + (dst_w as usize - 1)];
        for x in dst_w as usize..coded_w as usize {
            assert_eq!(
                gpu_y[y * (coded_w as usize) + x],
                edge,
                "{label}: Y horizontal edge padding mismatch at ({x}, {y})"
            );
        }
    }
    // Coded vertical padding must replicate the bottom active row.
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
        // Horizontal padding replicates the rightmost active pixel column `x = dst_w - 1`
        // (constant across all padded chroma blocks `cw_dst..cw_coded`, never black).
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
fn test_lavapipe_bgra_to_nv12_bt709_matches_cpu_yuv() {
    use crate::video::box_downscale_2x_bgra;

    let Some(mut engine) = try_lavapipe_engine() else {
        return;
    };

    // Seed a 400x260 VRAM shadow image via Phase 1's compute pipeline.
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
        // 1. Full frame (400x260), exercising BOTH direct NV12 storage (when supported)
        //    AND explicit R8/RG8 -> vkCmdCopyImage NV12 fallback.
        let (cpu_y_full, cpu_u_full, cpu_v_full) =
            cpu_bgra_to_i420_bt709(&pixels, surf_w, surf_h, color_space);
        for force_copy in [false, true] {
            let (gpu_y, gpu_uv, used_direct) = engine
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
                    force_copy,
                )
                .unwrap();
            if force_copy {
                assert!(!used_direct);
            }
            assert_nv12_matches_cpu_i420(
                &format!("full_{color_space:?}_copy={force_copy}_direct={used_direct}"),
                &gpu_y,
                &gpu_uv,
                surf_w,
                surf_h,
                surf_w,
                surf_h,
                &cpu_y_full,
                &cpu_u_full,
                &cpu_v_full,
            );
        }

        // 2. Non-origin sub-rect (128, 64, 192, 128) with coded-extent edge padding (256x192).
        let sub_rect = VideoRect {
            x: 128,
            y: 64,
            width: 192,
            height: 128,
        };
        let sub_bgra = crop_bgra_rect(&pixels, surf_w, sub_rect);
        let (cpu_y_sub, cpu_u_sub, cpu_v_sub) =
            cpu_bgra_to_i420_bt709(&sub_bgra, sub_rect.width, sub_rect.height, color_space);
        let (gpu_y_sub, gpu_uv_sub, _) = engine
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
            )
            .unwrap();
        assert_nv12_matches_cpu_i420(
            &format!("subrect_padded_{color_space:?}"),
            &gpu_y_sub,
            &gpu_uv_sub,
            256,
            192,
            sub_rect.width,
            sub_rect.height,
            &cpu_y_sub,
            &cpu_u_sub,
            &cpu_v_sub,
        );

        // 3. 2x box downscale straight in VRAM (384x256 -> 192x128, padded to 256x192)
        //    compared against CPU `box_downscale_2x_bgra` + `yuv::bgra_to_yuv420`.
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
        let (gpu_y_ds, gpu_uv_ds, _) = engine
            .run_bgra_to_nv12_for_test(sid, ds_rect, dw, dh, 256, 192, color_space, true, true)
            .unwrap();
        assert_nv12_matches_cpu_i420(
            &format!("downscale2x_padded_{color_space:?}"),
            &gpu_y_ds,
            &gpu_uv_ds,
            256,
            192,
            dw,
            dh,
            &cpu_y_ds,
            &cpu_u_ds,
            &cpu_v_ds,
        );
    }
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

    // Seed VRAM shadow.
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
        .readback_shadow_region(
            sid,
            w,
            h,
            BufferFormat::Argb8888,
            PendingVideoRefresh::FullSurface,
        )
        .unwrap();
    let full_backing = DmabufCpuBacking::new_from_vulkan_patches(meta, &full_dirty).unwrap();
    assert_eq!(full_backing.pixels(), frame.as_slice());

    // 2. Sub-rect shadow readback reads ONLY overlapping quadrants and splices
    //    exact pixels into an existing backing without touching outside pixels.
    let sub = VideoRect {
        x: 128,
        y: 128,
        width: 192,
        height: 92,
    };
    let sub_dirty = engine
        .readback_shadow_region(
            sid,
            w,
            h,
            BufferFormat::Argb8888,
            PendingVideoRefresh::SubRect(sub),
        )
        .unwrap();
    // 320x220 has 3x2 quadrants; sub-rect overlaps only (1, 1) and (2, 1).
    let coords: Vec<(u32, u32)> = sub_dirty
        .patches
        .iter()
        .map(|p| (p.quad_x, p.quad_y))
        .collect();
    assert_eq!(coords, vec![(1, 1), (2, 1)]);

    let mut dst_pixels = vec![0x33u8; frame.len()];
    let mut dummy_backing = DmabufCpuBacking::new_from_vulkan_patches(
        meta,
        &VulkanDirtyFrame {
            patches: vec![VulkanDirtyPatch {
                quad_x: 0,
                quad_y: 0,
                quad_w: w,
                quad_h: h,
                rect: DmabufReadRect::full(w as i32, h as i32),
                staging_offset: 0,
                staging_len: dst_pixels.len(),
                solid_px: None,
                all_opaque: true,
                hash: [0; 16],
            }],
            packed_pixels: dst_pixels.clone(),
        },
    )
    .unwrap();
    let rects = dummy_backing
        .apply_vulkan_patches(meta, &sub_dirty)
        .unwrap()
        .unwrap();
    assert_eq!(rects.len(), 2);
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = (y * (w as usize) + x) * 4;
            if x >= 128 && y >= 128 {
                dst_pixels[off..off + 4].copy_from_slice(&frame[off..off + 4]);
            }
        }
    }
    assert_eq!(dummy_backing.pixels(), dst_pixels.as_slice());
}
