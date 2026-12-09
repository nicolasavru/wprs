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

use wprs_proto::serialization::VideoCodec;

use crate::video::bilinear_upscale_bgra;
use crate::video::blend_3_1_u32;
use crate::video::supported_video_codecs;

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
