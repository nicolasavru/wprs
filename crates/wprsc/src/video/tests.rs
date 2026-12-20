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

use wprs_protocol::serialization::VideoCodec;
#[cfg(feature = "av1")]
use wprs_protocol::serialization::VideoColorSpace;
use wprs_protocol::serialization::wayland::LocalDmabufFormat;
use wprs_protocol::serialization::wayland::LocalDmabufHostCaps;

use crate::video::DRM_FORMAT_NV12;
use crate::video::ExportableNv12Modifier;
use crate::video::bilinear_upscale_bgra;
use crate::video::blend_3_1_u32;
use crate::video::client_video_codecs;
use crate::video::intersect_nv12_modifiers;
#[cfg(feature = "av1")]
use crate::video::rav1d_dec::Av1Decoder;
#[cfg(feature = "av1")]
use crate::video::rav1d_dec::choose_rav1d_threads;
#[cfg(feature = "av1")]
use crate::video::rav1d_dec::validate_av1_coded_dimensions;
use crate::video::supported_video_codecs;

/// Expected decoded BGRA pixel for [`TEST_AV1_64X64_SOLID_GREEN_OBU`].
#[cfg(feature = "av1")]
pub(crate) const TEST_AV1_64X64_SOLID_GREEN_BGRA: [u8; 4] = [46, 188, 91, 0xFF];

/// Valid 64x64 Bt709Full AV1 keyframe OBU encoding solid green BGRA
/// (`TEST_AV1_64X64_SOLID_GREEN_BGRA`).
#[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
pub(crate) const TEST_AV1_64X64_SOLID_GREEN_OBU: &[u8] = &[
    0x12, 0x00, 0x0A, 0x0D, 0x00, 0x00, 0x00, 0x02, 0xAF, 0xFF, 0x89, 0x5F, 0x22, 0x04, 0x04, 0x03,
    0x08, 0x32, 0x16, 0x10, 0x00, 0x90, 0x82, 0x01, 0x04, 0x00, 0x00, 0x00, 0x02, 0x00, 0x21, 0x18,
    0x03, 0x8B, 0x61, 0x94, 0xF0, 0x87, 0x9D, 0x9B, 0x30,
];

#[test]
fn test_supported_video_codecs_matches_av1_feature() {
    let expected = if cfg!(feature = "av1") {
        vec![VideoCodec::Av1]
    } else {
        Vec::new()
    };
    assert_eq!(supported_video_codecs(), expected);
}

#[test]
fn test_client_video_codecs_priority_and_dedup() {
    let all = client_video_codecs(&[
        VideoCodec::H264,
        VideoCodec::H265,
        VideoCodec::Av1,
        VideoCodec::H264,
    ]);
    assert_eq!(
        all,
        vec![VideoCodec::Av1, VideoCodec::H265, VideoCodec::H264]
    );

    let h26x_only = client_video_codecs(&[VideoCodec::H264, VideoCodec::H265]);
    if cfg!(feature = "av1") {
        assert_eq!(
            h26x_only,
            vec![VideoCodec::Av1, VideoCodec::H265, VideoCodec::H264]
        );
    } else {
        assert_eq!(h26x_only, vec![VideoCodec::H265, VideoCodec::H264]);
    }

    assert_eq!(client_video_codecs(&[]), supported_video_codecs());
}

#[test]
fn test_intersect_nv12_modifiers_preserves_host_order_and_max_extent() {
    let host_caps = LocalDmabufHostCaps {
        main_device: None,
        formats: vec![
            LocalDmabufFormat {
                fourcc: 0x3432_5241, // AR24 (ignored)
                modifier: 0,
            },
            LocalDmabufFormat {
                fourcc: DRM_FORMAT_NV12,
                modifier: 0x0100_0000_0000_0001, // tiled (preferred by host)
            },
            LocalDmabufFormat {
                fourcc: DRM_FORMAT_NV12,
                modifier: 0x0100_0000_0000_0001, // duplicate
            },
            LocalDmabufFormat {
                fourcc: DRM_FORMAT_NV12,
                modifier: 0, // linear
            },
            LocalDmabufFormat {
                fourcc: DRM_FORMAT_NV12,
                modifier: 0xDEAD, // zero planes on GPU
            },
        ],
        tranches: Vec::new(),
        supports_explicit_sync: false,
    };
    let tiled = ExportableNv12Modifier {
        modifier: 0x0100_0000_0000_0001,
        plane_count: 2,
        max_width: 4096,
        max_height: 2160,
    };
    let linear = ExportableNv12Modifier {
        modifier: 0,
        plane_count: 2,
        max_width: 2048,
        max_height: 2048,
    };
    let zero_planes = ExportableNv12Modifier {
        modifier: 0xDEAD,
        plane_count: 0,
        max_width: 4096,
        max_height: 4096,
    };
    let five_planes = ExportableNv12Modifier {
        modifier: 0xBEEF,
        plane_count: 5,
        max_width: 4096,
        max_height: 4096,
    };
    let gpu_mods = [linear, tiled, zero_planes, five_planes];
    let intersected = intersect_nv12_modifiers(&host_caps, &gpu_mods);
    assert_eq!(intersected, vec![tiled, linear]);
    assert!(tiled.supports_extent(3840, 2160));
    assert!(!linear.supports_extent(3840, 2160));
    assert!(linear.supports_extent(1920, 1088));
}

#[test]
fn test_bilinear_upscale_2x_and_general_and_swar_blend() {
    // Exact 2x upscale of a solid image preserves exact RGB and forces 0xFF alpha.
    let src_w = 8u32;
    let src_h = 6u32;
    let src_stride = (src_w as usize) * 4 + 8;
    let mut src = vec![0u8; (src_h as usize) * src_stride];
    for y in 0..src_h as usize {
        for x in 0..src_w as usize {
            let off = y * src_stride + x * 4;
            src[off..off + 4].copy_from_slice(&[30, 120, 210, 0x40]);
        }
    }
    let dst_w = 16u32;
    let dst_h = 12u32;
    let dst_stride = (dst_w as usize) * 4 + 16;
    let mut dst = vec![0u8; (dst_h as usize) * dst_stride];
    bilinear_upscale_bgra(
        &src, src_stride, src_w, src_h, &mut dst, dst_stride, dst_w, dst_h,
    );
    for y in 0..dst_h as usize {
        for x in 0..dst_w as usize {
            let off = y * dst_stride + x * 4;
            assert_eq!(&dst[off..off + 4], &[30, 120, 210, 0xFF]);
        }
    }

    // General non-2x odd target dimension also preserves solid RGB and 0xFF alpha.
    let ow = 17u32;
    let oh = 13u32;
    let ostride = (ow as usize) * 4;
    let mut odst = vec![0u8; (oh as usize) * ostride];
    bilinear_upscale_bgra(&src, src_stride, src_w, src_h, &mut odst, ostride, ow, oh);
    for px in odst.as_chunks::<4>().0 {
        assert_eq!(px, &[30, 120, 210, 0xFF]);
    }

    // Exhaustive (or sampled under Miri) bit-exactness check for SWAR blend_3_1_u32.
    let step = if cfg!(miri) { 17usize } else { 1usize };
    for a in (0..=255usize).step_by(step) {
        for b in (0..=255usize).step_by(step) {
            let av = a as u8;
            let bv = b as u8;
            let got = blend_3_1_u32(
                u32::from_le_bytes([av, bv, av, 0xFF]),
                u32::from_le_bytes([bv, av, av, 0xFF]),
            )
            .to_le_bytes();
            assert_eq!(got[0], ((u16::from(av) * 3 + u16::from(bv) + 2) >> 2) as u8);
            assert_eq!(got[1], ((u16::from(bv) * 3 + u16::from(av) + 2) >> 2) as u8);
            assert_eq!(got[2], av);
            assert_eq!(got[3], 0xFF);
        }
    }
}

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_rav1d_decode_subrect_top_left_interior_and_bottom_right_native_and_upscaled() {
    let canvas_w = 256usize;
    let canvas_h = 192usize;
    let stride = canvas_w * 4;
    let mut background = vec![0u8; canvas_h * stride];
    for y in 0..canvas_h {
        for x in 0..canvas_w {
            let off = y * stride + x * 4;
            background[off] = ((x * 3 + 17) & 0xFF) as u8;
            background[off + 1] = ((y * 5 + 29) & 0xFF) as u8;
            background[off + 2] = (((x ^ y) * 7 + 41) & 0xFF) as u8;
            background[off + 3] = 0xFF;
        }
    }

    // Cover top-left, interior, and bottom-right (tight trailing slice) at both
    // 1:1 native (`64x64`) and 2x bilinear upscale (`128x128`).
    let cases = [
        (0usize, 0usize, 64usize, 64usize),
        (64, 48, 64, 64),
        (canvas_w - 64, canvas_h - 64, 64, 64),
        (0, 0, 128, 128),
        (canvas_w - 128, canvas_h - 128, 128, 128),
    ];

    let mut dec = Av1Decoder::new(1).unwrap();
    for (dst_x, dst_y, dst_w, dst_h) in cases {
        let mut canvas = background.clone();
        let offset = dst_y * stride + dst_x * 4;
        dec.decode_to_bgra(
            TEST_AV1_64X64_SOLID_GREEN_OBU.to_vec(),
            64,
            64,
            VideoColorSpace::Bt709Full,
            &mut canvas[offset..],
            stride,
            dst_w as u32,
            dst_h as u32,
        )
        .unwrap();

        for y in 0..canvas_h {
            for x in 0..canvas_w {
                let off = y * stride + x * 4;
                let inside = x >= dst_x && x < dst_x + dst_w && y >= dst_y && y < dst_y + dst_h;
                if !inside {
                    assert_eq!(
                        &canvas[off..off + 4],
                        &background[off..off + 4],
                        "pixel ({x},{y}) outside ({dst_x},{dst_y},{dst_w}x{dst_h}) was modified"
                    );
                } else {
                    assert!(
                        canvas[off].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[0]) <= 2
                            && canvas[off + 1].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[1]) <= 2
                            && canvas[off + 2].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[2]) <= 2
                            && canvas[off + 3] == 0xFF,
                        "unexpected decoded pixel at ({x},{y}) in ({dst_x},{dst_y},{dst_w}x{dst_h}): {:?}",
                        &canvas[off..off + 4]
                    );
                }
            }
        }
    }
}

#[cfg(feature = "av1")]
#[test]
fn test_rav1d_thread_selection() {
    assert_eq!(choose_rav1d_threads(640, 360, 16), 1);
    assert_eq!(choose_rav1d_threads(1280, 720, 16), 4);
    assert_eq!(choose_rav1d_threads(1920, 1080, 16), 4);
    assert_eq!(choose_rav1d_threads(1920, 1080, 2), 2);
    assert_eq!(choose_rav1d_threads(2560, 1440, 16), 8);
    assert_eq!(choose_rav1d_threads(3840, 2160, 6), 6);
    assert_eq!(choose_rav1d_threads(3840, 2160, 0), 1);
}

#[cfg(feature = "av1")]
#[test]
fn test_rav1d_accepts_coded_alignment_padding_within_64px() {
    validate_av1_coded_dimensions(1920, 1088, 1920, 1080).unwrap();
    validate_av1_coded_dimensions(1984, 1144, 1920, 1080).unwrap();
    assert!(validate_av1_coded_dimensions(1918, 1080, 1920, 1080).is_err());
    assert!(validate_av1_coded_dimensions(1920, 1078, 1920, 1080).is_err());
    assert!(validate_av1_coded_dimensions(1985, 1080, 1920, 1080).is_err());
    assert!(validate_av1_coded_dimensions(1920, 1145, 1920, 1080).is_err());
    assert!(validate_av1_coded_dimensions(64, 64, 0, 64).is_err());

    if cfg!(miri) {
        return;
    }
    // Live zero-copy decode of a 64x64 coded AV1 frame into a 50x54 visible
    // destination (14x10 padding <= 64px) without copying or cropping buffers.
    let vis_w = 50u32;
    let vis_h = 54u32;
    let stride = (vis_w as usize) * 4;
    let mut dst = vec![0u8; (vis_h as usize) * stride];
    let mut dec = Av1Decoder::new(1).unwrap();
    dec.decode_to_bgra(
        TEST_AV1_64X64_SOLID_GREEN_OBU.to_vec(),
        vis_w,
        vis_h,
        VideoColorSpace::Bt709Full,
        &mut dst,
        stride,
        vis_w,
        vis_h,
    )
    .unwrap();
    for px in dst.as_chunks::<4>().0 {
        assert!(
            px[0].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[0]) <= 2
                && px[1].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[1]) <= 2
                && px[2].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[2]) <= 2
                && px[3] == 0xFF,
            "unexpected padded decoded pixel: {px:?}"
        );
    }
}
