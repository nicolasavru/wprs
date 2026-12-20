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

//! Client-side video decode (CPU `rav1d` AV1 and optional Linux Vulkan Video
//! hardware decode) and BGRA bilinear upscaling.

#[cfg(all(target_os = "linux", feature = "vulkan"))]
pub mod bitstream;
#[cfg(feature = "av1")]
pub mod rav1d_dec;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
pub mod vulkan_decode;

use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::wayland::LocalDmabufHostCaps;

/// FourCC for two-plane 4:2:0 semi-planar YUV (`NV12`, little-endian `'N','V','1','2'`).
pub const DRM_FORMAT_NV12: u32 = 0x3231_564E;

/// Client video codec preference order (highest preference first).
pub const VIDEO_CODEC_PRIORITY: [VideoCodec; 3] =
    [VideoCodec::Av1, VideoCodec::H265, VideoCodec::H264];

/// Exportable GPU `NV12` DRM format modifier paired with its plane count and
/// maximum supported `VkImage` extent (`W3`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct ExportableNv12Modifier {
    pub modifier: u64,
    pub plane_count: u32,
    pub max_width: u32,
    pub max_height: u32,
}

impl ExportableNv12Modifier {
    /// Returns `true` when this modifier can back an image of size
    /// `(coded_w, coded_h)`.
    #[inline]
    pub const fn supports_extent(self, coded_w: u32, coded_h: u32) -> bool {
        coded_w > 0 && coded_h > 0 && coded_w <= self.max_width && coded_h <= self.max_height
    }
}

/// Returns the list of CPU-compiled video codecs supported by this build.
pub fn supported_video_codecs() -> Vec<VideoCodec> {
    #[cfg(feature = "av1")]
    {
        vec![VideoCodec::Av1]
    }
    #[cfg(not(feature = "av1"))]
    {
        Vec::new()
    }
}

/// Returns the deduplicated client-advertised video codecs in priority order
/// (`Av1` > `H265` > `H264`), combining CPU `rav1d` (`av1` feature) with
/// verified Vulkan Video hardware decode codecs exportable to host `NV12`
/// `dmabuf`.
pub fn client_video_codecs(hw_codecs: &[VideoCodec]) -> Vec<VideoCodec> {
    let mut out = Vec::with_capacity(VIDEO_CODEC_PRIORITY.len());
    for codec in VIDEO_CODEC_PRIORITY {
        let supported = match codec {
            VideoCodec::Av1 => cfg!(feature = "av1") || hw_codecs.contains(&VideoCodec::Av1),
            VideoCodec::H265 | VideoCodec::H264 => hw_codecs.contains(&codec),
        };
        if supported {
            out.push(codec);
        }
    }
    out
}

/// Intersects the host compositor's advertised `DRM_FORMAT_NV12` modifiers
/// (preserving host tranche preference order) with the GPU's exportable
/// `NV12` modifiers for `VK_FORMAT_G8_B8R8_2PLANE_420_UNORM`.
pub fn intersect_nv12_modifiers(
    host_caps: &LocalDmabufHostCaps,
    gpu_modifiers: &[ExportableNv12Modifier],
) -> Vec<ExportableNv12Modifier> {
    let mut out = Vec::new();
    for entry in &host_caps.formats {
        if entry.fourcc != DRM_FORMAT_NV12 {
            continue;
        }
        if let Some(&gpu_mod) = gpu_modifiers.iter().find(|gm| {
            gm.modifier == entry.modifier
                && gm.plane_count > 0
                && gm.plane_count <= 4
                && gm.max_width > 0
                && gm.max_height > 0
        }) && !out
            .iter()
            .any(|existing: &ExportableNv12Modifier| existing.modifier == entry.modifier)
        {
            out.push(gpu_mod);
        }
    }
    out
}

/// Bit-exact 4-lane `u8` weighted blend `(3 * a + b + 2) >> 2` with alpha
/// forced to `0xFF` (`BGRA` little-endian layout).
#[inline(always)]
pub(crate) fn blend_3_1_u32(a: u32, b: u32) -> u32 {
    let a_lo = a & 0x0303_0303;
    let b_lo = b & 0x0303_0303;
    let a_hi = (a >> 2) & 0x3F3F_3F3F;
    let b_hi = (b >> 2) & 0x3F3F_3F3F;
    let lo = a_lo * 3 + b_lo + 0x0202_0202;
    let hi = a_hi * 3 + b_hi + ((lo >> 2) & 0x0303_0303);
    hi | 0xFF00_0000
}

#[inline]
fn expand_horiz_2x_row(src_row: &[u8], dst_row: &mut [u8], src_w: usize) {
    assert_eq!(src_row.len(), src_w * 4);
    assert_eq!(dst_row.len(), src_w * 8);

    let load_opaque = |slice: &[u8], px_idx: usize| -> u32 {
        let o = px_idx * 4;
        u32::from_le_bytes([slice[o], slice[o + 1], slice[o + 2], 0xFF])
    };

    if src_w == 1 {
        let p = load_opaque(src_row, 0).to_le_bytes();
        dst_row[0..4].copy_from_slice(&p);
        dst_row[4..8].copy_from_slice(&p);
        return;
    }

    // Left boundary pixel (`sx = 0`).
    let p0 = load_opaque(src_row, 0);
    let p1 = load_opaque(src_row, 1);
    dst_row[0..4].copy_from_slice(&p0.to_le_bytes());
    dst_row[4..8].copy_from_slice(&blend_3_1_u32(p0, p1).to_le_bytes());

    // Interior pixels (`sx = 1..src_w - 1`): branchless, bounds-check-free SWAR.
    let inner_bytes = (src_w - 2) * 4;
    if inner_bytes > 0 {
        let prev = &src_row[..inner_bytes];
        let cur = &src_row[4..4 + inner_bytes];
        let next = &src_row[8..8 + inner_bytes];
        let out = &mut dst_row[8..8 + inner_bytes * 2];
        for (((p, c), n), o) in prev
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cur.as_chunks::<4>().0)
            .zip(next.as_chunks::<4>().0)
            .zip(out.as_chunks_mut::<8>().0)
        {
            let pv = u32::from_le_bytes([p[0], p[1], p[2], 0xFF]);
            let cv = u32::from_le_bytes([c[0], c[1], c[2], 0xFF]);
            let nv = u32::from_le_bytes([n[0], n[1], n[2], 0xFF]);
            o[0..4].copy_from_slice(&blend_3_1_u32(cv, pv).to_le_bytes());
            o[4..8].copy_from_slice(&blend_3_1_u32(cv, nv).to_le_bytes());
        }
    }

    // Right boundary pixel (`sx = src_w - 1`).
    let pl = load_opaque(src_row, src_w - 2);
    let pr = load_opaque(src_row, src_w - 1);
    let tail = (src_w - 1) * 8;
    dst_row[tail..tail + 4].copy_from_slice(&blend_3_1_u32(pr, pl).to_le_bytes());
    dst_row[tail + 4..tail + 8].copy_from_slice(&pr.to_le_bytes());
}

#[inline]
fn blend_vert_3_1_row(primary: &[u8], neighbor: &[u8], out_row: &mut [u8]) {
    for ((&p, &n), o) in primary.iter().zip(neighbor.iter()).zip(out_row.iter_mut()) {
        *o = ((u16::from(p) * 3 + u16::from(n) + 2) >> 2) as u8;
    }
}

/// Bilinearly upscales an opaque BGRA image `(src_w, src_h)` into a strided
/// BGRA destination `(dst_w, dst_h)` (alpha forced `0xFF`), using pixel-center
/// alignment and a fast separable integer path for exact 2x scaling.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_upscale_bgra(
    src: &[u8],
    src_stride: usize,
    src_w: u32,
    src_h: u32,
    dst: &mut [u8],
    dst_stride: usize,
    dst_w: u32,
    dst_h: u32,
) {
    assert!(src_w > 0 && src_h > 0 && dst_w > 0 && dst_h > 0);
    let src_w_us = src_w as usize;
    let src_h_us = src_h as usize;
    let dst_w_us = dst_w as usize;
    let dst_h_us = dst_h as usize;
    assert!(src_stride >= src_w_us * 4);
    assert!(dst_stride >= dst_w_us * 4);
    assert!(src.len() >= (src_h_us - 1) * src_stride + src_w_us * 4);
    assert!(dst.len() >= (dst_h_us - 1) * dst_stride + dst_w_us * 4);

    if dst_w == src_w * 2 && dst_h == src_h * 2 {
        let src_row_bytes = src_w_us * 4;
        let dst_row_bytes = dst_w_us * 4;
        let mut h_prev = vec![0u8; dst_row_bytes];
        let mut h_cur = vec![0u8; dst_row_bytes];
        let mut h_next = vec![0u8; dst_row_bytes];

        expand_horiz_2x_row(&src[..src_row_bytes], &mut h_cur, src_w_us);
        h_prev.copy_from_slice(&h_cur);

        for sy in 0..src_h_us {
            if sy + 1 < src_h_us {
                let off = (sy + 1) * src_stride;
                expand_horiz_2x_row(&src[off..off + src_row_bytes], &mut h_next, src_w_us);
            } else {
                h_next.copy_from_slice(&h_cur);
            }

            let dy0 = sy * 2;
            let dy1 = dy0 + 1;
            blend_vert_3_1_row(
                &h_cur,
                &h_prev,
                &mut dst[dy0 * dst_stride..dy0 * dst_stride + dst_row_bytes],
            );
            blend_vert_3_1_row(
                &h_cur,
                &h_next,
                &mut dst[dy1 * dst_stride..dy1 * dst_stride + dst_row_bytes],
            );

            std::mem::swap(&mut h_prev, &mut h_cur);
            std::mem::swap(&mut h_cur, &mut h_next);
        }
        return;
    }

    // General center-aligned bilinear with 8-bit fractional weights (`0..=256`).
    let mut x_taps = Vec::with_capacity(dst_w_us);
    let max_x = (src_w_us - 1) as f64;
    let scale_x = (src_w_us as f64) / (dst_w_us as f64);
    for dx in 0..dst_w_us {
        let fx = (((dx as f64) + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
        let x0 = fx.floor() as usize;
        let x1 = (x0 + 1).min(src_w_us - 1);
        let wx = ((fx - x0 as f64) * 256.0).round() as u32;
        x_taps.push((x0 * 4, x1 * 4, wx));
    }

    let max_y = (src_h_us - 1) as f64;
    let scale_y = (src_h_us as f64) / (dst_h_us as f64);
    for dy in 0..dst_h_us {
        let fy = (((dy as f64) + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h_us - 1);
        let wy = ((fy - y0 as f64) * 256.0).round() as u32;
        let inv_wy = 256 - wy;

        let row0 = &src[y0 * src_stride..y0 * src_stride + src_w_us * 4];
        let row1 = &src[y1 * src_stride..y1 * src_stride + src_w_us * 4];
        let out_row = &mut dst[dy * dst_stride..dy * dst_stride + dst_w_us * 4];

        for (&(x0, x1, wx), out) in x_taps.iter().zip(out_row.as_chunks_mut::<4>().0) {
            let inv_wx = 256 - wx;
            for c in 0..3 {
                let top = u32::from(row0[x0 + c]) * inv_wx + u32::from(row0[x1 + c]) * wx;
                let bot = u32::from(row1[x0 + c]) * inv_wx + u32::from(row1[x1 + c]) * wx;
                let val = (top * inv_wy + bot * wy + 32_768) >> 16;
                out[c] = val as u8;
            }
            out[3] = 0xFF;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
