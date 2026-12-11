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
use std::num::NonZeroUsize;

use super::*;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingDecompressor;

mod decode;
mod encode;
mod phase_a;

thread_local! {
    static TEST_CODEC: RefCell<Option<(ShardingCompressor, ShardingDecompressor)>> =
        const { RefCell::new(None) };
}

pub(super) fn with_test_codec(f: impl FnOnce(&mut ShardingCompressor, &mut ShardingDecompressor)) {
    TEST_CODEC.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let (compressor, decompressor) = borrow.get_or_insert_with(|| {
            (
                ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap(),
                ShardingDecompressor::new(NonZeroUsize::new(4).unwrap()).unwrap(),
            )
        });
        f(compressor, decompressor);
    });
}

pub(super) fn test_vec(n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| (i.wrapping_mul(37).wrapping_add(i / 17) & 0xFF) as u8)
        .collect()
}

pub(super) fn assert_decodes_at_both_alignments(
    tiles: &CompressedTiles,
    expected: &[u8],
    decompressor: &mut ShardingDecompressor,
) {
    let mut buf = vec![0xAAu8; expected.len() + 36];
    let aligned_off = (32 - (buf.as_ptr() as usize & 31)) & 31;
    decompress_and_unfilter(
        tiles,
        decompressor,
        &mut buf[aligned_off..aligned_off + expected.len()],
    )
    .unwrap();
    assert_eq!(expected, &buf[aligned_off..aligned_off + expected.len()]);

    // Poison before unaligned decode (`STREAM = false` on x86) so solid
    // tiles cannot pass on stale bytes left behind by the aligned decode.
    buf.fill(0xAA);
    decompress_and_unfilter(
        tiles,
        decompressor,
        &mut buf[aligned_off + 4..aligned_off + 4 + expected.len()],
    )
    .unwrap();
    assert_eq!(
        expected,
        &buf[aligned_off + 4..aligned_off + 4 + expected.len()]
    );
}

pub(super) fn test_roundtrip_2d(
    data: &[u8],
    width: i32,
    height: i32,
    format: BufferFormat,
    compressor: &mut ShardingCompressor,
    decompressor: &mut ShardingDecompressor,
) -> CompressedTiles {
    let metadata = BufferMetadata {
        width,
        height,
        stride: width * 4,
        format,
    };
    assert_eq!(data.len(), (width * height * 4) as usize);
    let data_ptr = data.as_ptr();
    // SAFETY: `data` outlives `buf_ptr` for the duration of this test helper.
    let buf_ptr = unsafe { BufferPointer::new(&data_ptr, data.len()) };

    let tiles = filter_and_compress(buf_ptr, metadata, CompressionMode::Lossless, compressor);
    let mut expected = data.to_vec();
    if format == BufferFormat::Xrgb8888 {
        for px in expected.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
    }
    assert_decodes_at_both_alignments(&tiles, &expected, decompressor);
    tiles
}

pub(super) fn fill_smooth_photo(buf: &mut [u8], stride_px: usize, rect: TileRect, alpha: u8) {
    for ry in 0..rect.h as usize {
        for rx in 0..rect.w as usize {
            let x = rect.x as usize + rx;
            let y = rect.y as usize + ry;
            let off = (y * stride_px + x) * 4;
            // Smooth low-frequency RGB surface (> 10k unique colors, no 35% dominant color).
            let fx = rx as f64 / rect.w as f64;
            let fy = ry as f64 / rect.h as f64;
            let b = (30.0 + 180.0 * fx + 25.0 * (fy * std::f64::consts::TAU).sin())
                .clamp(0.0, 255.0) as u8;
            let g = (40.0 + 160.0 * fy + 30.0 * (fx * std::f64::consts::TAU).cos())
                .clamp(0.0, 255.0) as u8;
            let r =
                (120.0 + 110.0 * ((fx + fy) * std::f64::consts::PI).sin()).clamp(0.0, 255.0) as u8;
            buf[off] = b;
            buf[off + 1] = g;
            buf[off + 2] = r;
            buf[off + 3] = alpha;
        }
    }
}

pub(super) fn fill_ui_text(buf: &mut [u8], stride_px: usize, rect: TileRect, cleartype: bool) {
    for ry in 0..rect.h as usize {
        for rx in 0..rect.w as usize {
            let x = rect.x as usize + rx;
            let y = rect.y as usize + ry;
            let off = (y * stride_px + x) * 4;
            // Solid white background on >= 60% of pixels + crisp dark glyph strokes.
            if ry % 8 < 5 || rx % 6 < 3 {
                buf[off..off + 4].copy_from_slice(&[250, 250, 250, 0xFF]);
            } else if cleartype {
                // > 256 unique subpixel-antialiased fringe RGB colors on solid background.
                buf[off] = ((rx * 5 + ry * 3) & 0x7F) as u8;
                buf[off + 1] = ((rx * 7 + ry * 11) & 0x7F) as u8;
                buf[off + 2] = ((rx * 13 + ry * 17) & 0x7F) as u8;
                buf[off + 3] = 0xFF;
            } else {
                buf[off..off + 4].copy_from_slice(&[20, 24, 30, 0xFF]);
            }
        }
    }
}

pub(super) fn rect_psnr_rgb(orig: &[u8], dec: &[u8], stride_px: usize, rect: TileRect) -> f64 {
    let mut sse = 0u64;
    for ry in 0..rect.h as usize {
        for rx in 0..rect.w as usize {
            let off = ((rect.y as usize + ry) * stride_px + rect.x as usize + rx) * 4;
            for c in 0..3 {
                let d = i32::from(orig[off + c]) - i32::from(dec[off + c]);
                sse += (d * d) as u64;
            }
        }
    }
    if sse == 0 {
        return f64::INFINITY;
    }
    let n_ch = (rect.w as u64) * (rect.h as u64) * 3;
    10.0 * (255.0 * 255.0 / (sse as f64 / n_ch as f64)).log10()
}

/// Compares `arch::Kernel` bit-for-bit against [`ScalarKernel`] across all
/// edge widths (`1..=65`, `255`, `256`, `300`) for every row primitive.
#[test]
fn test_arch_kernel_matches_scalar_reference() {
    let widths: Vec<usize> = if cfg!(miri) {
        vec![1, 7, 16, 17, 33]
    } else {
        (1..=65).chain([127, 128, 129, 255, 256, 300]).collect()
    };
    for tw in widths {
        let row_b = tw * 3;
        let raw0: Vec<Vec4u8> = (0..tw)
            .map(|i| {
                let k = (i * 19 + tw * 7) as u32;
                Vec4u8(
                    ((k * k + 13) & 0xFF) as u8,
                    ((k * 31 + 5) & 0xFF) as u8,
                    ((k * 17 + 201) & 0xFF) as u8,
                    ((k * 23 + 3) & 0xFF) as u8,
                )
            })
            .collect();
        let raw1: Vec<Vec4u8> = (0..tw)
            .map(|i| {
                let k = (i * 29 + tw * 11 + 3) as u32;
                Vec4u8(
                    ((k * 13 + 7) & 0xFF) as u8,
                    ((k * k * 3 + 128) & 0xFF) as u8,
                    ((k * 41 + 99) & 0xFF) as u8,
                    ((k * 7 + 128) & 0xFF) as u8,
                )
            })
            .collect();

        let p0 = raw0.as_ptr();
        let p1 = raw1.as_ptr();
        // SAFETY: `raw0` and `raw1` outlive `bp0` and `bp1`.
        let bp0 = unsafe { BufferPointer::new(&p0, tw) };
        // SAFETY: `raw1` outlives `bp1`.
        let bp1 = unsafe { BufferPointer::new(&p1, tw) };

        let (mut bgr0_s, mut bgr0_a) = (vec![0u8; row_b], vec![0u8; row_b]);
        let (mut bgr1_s, mut bgr1_a) = (vec![0u8; row_b], vec![0u8; row_b]);
        let (mut alp0_s, mut alp0_a) = (vec![0u8; tw], vec![0u8; tw]);
        let (mut alp1_s, mut alp1_a) = (vec![0u8; tw], vec![0u8; tw]);

        ScalarKernel::bgra_to_subgreen_bgr3::<true>(bp0, &mut bgr0_s, &mut alp0_s);
        arch::Kernel::bgra_to_subgreen_bgr3::<true>(bp0, &mut bgr0_a, &mut alp0_a);
        assert_eq!(bgr0_a, bgr0_s, "bgra_to_subgreen_bgr3<true> tw={tw}");
        assert_eq!(alp0_a, alp0_s, "alpha extract tw={tw}");

        let mut bgr0_noalpha = vec![0u8; row_b];
        arch::Kernel::bgra_to_subgreen_bgr3::<false>(bp0, &mut bgr0_noalpha, &mut []);
        assert_eq!(bgr0_noalpha, bgr0_s, "bgra_to_subgreen_bgr3<false> tw={tw}");

        ScalarKernel::bgra_to_subgreen_bgr3::<true>(bp1, &mut bgr1_s, &mut alp1_s);
        arch::Kernel::bgra_to_subgreen_bgr3::<true>(bp1, &mut bgr1_a, &mut alp1_a);
        assert_eq!(bgr1_a, bgr1_s);

        assert_eq!(
            arch::Kernel::sad_signed_bytes(&bgr0_a),
            ScalarKernel::sad_signed_bytes(&bgr0_s),
            "sad_signed_bytes tw={tw}"
        );

        // Sub3 forward + inverse
        let (mut f_s, mut f_a) = (vec![0u8; row_b], vec![0u8; row_b]);
        assert_eq!(
            arch::Kernel::row_sub3_forward_sad(&bgr0_a, &mut f_a),
            ScalarKernel::row_sub3_forward_sad(&bgr0_s, &mut f_s),
            "sub3 sad tw={tw}"
        );
        assert_eq!(f_a, f_s, "sub3 fwd tw={tw}");
        let mut inv = vec![0xAAu8; row_b];
        arch::Kernel::row_sub3_inverse(&f_a, &mut inv);
        assert_eq!(inv, bgr0_s, "sub3 inv tw={tw}");

        // Up forward + inverse
        assert_eq!(
            arch::Kernel::row_up_forward_sad(&bgr1_a, &bgr0_a, &mut f_a),
            ScalarKernel::row_up_forward_sad(&bgr1_s, &bgr0_s, &mut f_s),
            "up sad tw={tw}"
        );
        assert_eq!(f_a, f_s, "up fwd tw={tw}");
        inv.fill(0xAA);
        arch::Kernel::row_up_inverse(&f_a, &bgr0_a, &mut inv);
        assert_eq!(inv, bgr1_s, "up inv tw={tw}");

        // SubUp3 forward + inverse
        assert_eq!(
            arch::Kernel::row_subup3_forward_sad(&bgr1_a, &bgr0_a, &mut f_a),
            ScalarKernel::row_subup3_forward_sad(&bgr1_s, &bgr0_s, &mut f_s),
            "subup3 sad tw={tw}"
        );
        assert_eq!(f_a, f_s, "subup3 fwd tw={tw}");
        inv.fill(0xAA);
        arch::Kernel::row_subup3_inverse(&f_a, &bgr0_a, &mut inv);
        assert_eq!(inv, bgr1_s, "subup3 inv tw={tw}");

        // Sub1 & Up on alpha plane
        let (mut af_s, mut af_a) = (vec![0u8; tw], vec![0u8; tw]);
        ScalarKernel::row_sub1_forward(&alp0_s, &mut af_s);
        arch::Kernel::row_sub1_forward(&alp0_a, &mut af_a);
        assert_eq!(af_a, af_s, "sub1 fwd tw={tw}");
        let mut a_inv = vec![0xAAu8; tw];
        arch::Kernel::row_sub1_inverse(&af_a, &mut a_inv);
        assert_eq!(a_inv, alp0_s, "sub1 inv tw={tw}");

        ScalarKernel::row_up_forward(&alp1_s, &alp0_s, &mut af_s);
        arch::Kernel::row_up_forward(&alp1_a, &alp0_a, &mut af_a);
        assert_eq!(af_a, af_s, "alpha up fwd tw={tw}");
        arch::Kernel::row_up_inverse(&af_a, &alp0_a, &mut a_inv);
        assert_eq!(a_inv, alp1_s, "alpha up inv tw={tw}");

        // Unpack BGR3 -> BGRA (constant alpha and varying alpha, both alignments)
        let mut dst_bytes = vec![0xAAu8; (tw + 9) * 4];
        let aligned_off = (32 - (dst_bytes.as_ptr().addr() & 31)) & 31;
        for (stream, byte_off) in [(true, aligned_off), (false, aligned_off + 4)] {
            let dst: &mut [Vec4u8] =
                bytemuck::cast_slice_mut(&mut dst_bytes[byte_off..byte_off + tw * 4]);
            dst.fill(Vec4u8(0, 0, 0, 0));
            // SAFETY: `aligned_off` aligns `dst` to 32 bytes >= `STREAM_ALIGN`.
            unsafe {
                if stream && arch::Kernel::STREAM_ALIGN > 1 {
                    arch::Kernel::subgreen_bgr3_to_bgra::<true, false>(&bgr0_a, &alp0_a, 0, dst);
                } else {
                    arch::Kernel::subgreen_bgr3_to_bgra::<false, false>(&bgr0_a, &alp0_a, 0, dst);
                }
            }
            assert_eq!(
                dst,
                &raw0[..],
                "unpack varying alpha tw={tw} stream={stream}"
            );

            dst.fill(Vec4u8(0, 0, 0, 0));
            // SAFETY: `aligned_off` aligns `dst` to 32 bytes >= `STREAM_ALIGN`.
            unsafe {
                if stream && arch::Kernel::STREAM_ALIGN > 1 {
                    arch::Kernel::subgreen_bgr3_to_bgra::<true, true>(&bgr0_a, &[], 0x7E, dst);
                } else {
                    arch::Kernel::subgreen_bgr3_to_bgra::<false, true>(&bgr0_a, &[], 0x7E, dst);
                }
            }
            for (got, exp) in dst.iter().zip(&raw0) {
                assert_eq!(*got, Vec4u8(exp.0, exp.1, exp.2, 0x7E));
            }

            // Splat row
            let px = Vec4u8(0x11, 0x22, 0x33, 0x44);
            // SAFETY: `aligned_off` aligns `dst` to 32 bytes >= `STREAM_ALIGN`.
            unsafe {
                if stream && arch::Kernel::STREAM_ALIGN > 1 {
                    arch::Kernel::splat_row::<true>(dst, px);
                } else {
                    arch::Kernel::splat_row::<false>(dst, px);
                }
            }
            assert!(dst.iter().all(|&p| p == px));
        }
        arch::Kernel::fence_stream();

        // `is_constant_plane` on constant + single perturbed byte at start/mid/end.
        let mut plane = vec![0x5Au8; tw];
        assert_eq!(arch::Kernel::is_constant_plane(&plane), Some(0x5A));
        plane[tw - 1] ^= 1;
        assert_eq!(
            arch::Kernel::is_constant_plane(&plane),
            if tw == 1 { Some(0x5B) } else { None }
        );
        if tw > 1 {
            plane[tw - 1] = 0x5A;
            plane[tw / 2] ^= 1;
            assert_eq!(arch::Kernel::is_constant_plane(&plane), None);
        }
    }
    // `i8::MIN` (`0x80` = `-128`) unsigned abs must equal `128` across all backends.
    let min_bytes = [0x80u8; 41];
    assert_eq!(arch::Kernel::sad_signed_bytes(&min_bytes), 41 * 128);
    assert_eq!(arch::Kernel::is_constant_plane(&[]), None);

    // `diff_and_update_row` parity across edge widths (including alpha-only and
    // per-position RGB perturbations across SIMD vector boundaries).
    for tw in [1usize, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 128] {
        let base: Vec<Vec4u8> = (0..tw)
            .map(|i| Vec4u8(i as u8, (i * 3) as u8, (i * 7) as u8, (i * 11) as u8))
            .collect();
        for pos in [0, tw / 2, tw - 1] {
            for alpha_only in [false, true] {
                let mut mutated = base.clone();
                if alpha_only {
                    mutated[pos].3 ^= 0x80;
                } else {
                    mutated[pos].1 ^= 0x55;
                }
                let p = mutated.as_ptr();
                // SAFETY: `mutated` outlives `bp`.
                let bp = unsafe { BufferPointer::new(&p, tw) };

                let mut s_xrgb = base.clone();
                let mut a_xrgb = base.clone();
                assert_eq!(
                    arch::Kernel::diff_and_update_row::<false>(bp, &mut a_xrgb),
                    ScalarKernel::diff_and_update_row::<false>(bp, &mut s_xrgb),
                    "diff_and_update_row<false> tw={tw} pos={pos} alpha_only={alpha_only}"
                );
                assert_eq!(a_xrgb, s_xrgb);

                let mut s_argb = base.clone();
                let mut a_argb = base.clone();
                assert_eq!(
                    arch::Kernel::diff_and_update_row::<true>(bp, &mut a_argb),
                    ScalarKernel::diff_and_update_row::<true>(bp, &mut s_argb),
                    "diff_and_update_row<true> tw={tw} pos={pos} alpha_only={alpha_only}"
                );
                assert_eq!(a_argb, s_argb);
            }
        }
    }
}
