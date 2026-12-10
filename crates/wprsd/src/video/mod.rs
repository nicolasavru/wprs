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

//! Server-side AV1 video encoding (`SVT-AV1` low-delay RTC CBR), BT.709 color
//! conversion (`yuv`), 2x box downscaling, and subsurface-scoped video-mode
//! classification / ABR control.

pub mod pool;
#[cfg(feature = "av1")]
pub mod svt_av1;
pub mod tracker;

#[cfg(test)]
mod tests;

use speshka::buffer_pointer::BufferPointer;
use wprs_proto::serialization::VideoCodec;

use crate::video::tracker::VideoRect;

/// Video codec selection priority order (highest preference first).
pub const VIDEO_CODEC_PRIORITY: [VideoCodec; 3] =
    [VideoCodec::Av1, VideoCodec::H265, VideoCodec::H264];

/// Returns the CPU-compiled video codecs supported by this build.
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

/// Returns the deduplicated server-advertised video codecs in priority order
/// (`Av1` > `H265` > `H264`), combining CPU `SVT-AV1` (`av1` feature) with
/// hardware Vulkan Video encode codecs available on the active GPU.
///
/// `VideoCodec::H264` and `VideoCodec::H265` are advertised only when present
/// in `hw_codecs` (they have no CPU encoder fallback in `wprsd`).
pub fn server_video_codecs(hw_codecs: &[VideoCodec]) -> Vec<VideoCodec> {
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

/// Intersects `client_codecs` with `server_codecs`, returning mutually
/// supported codecs ordered by [`VIDEO_CODEC_PRIORITY`] (`Av1` > `H265` >
/// `H264`).
pub fn negotiate_video_codecs(
    client_codecs: &[VideoCodec],
    server_codecs: &[VideoCodec],
) -> Vec<VideoCodec> {
    let mut out = Vec::with_capacity(VIDEO_CODEC_PRIORITY.len());
    for codec in VIDEO_CODEC_PRIORITY {
        if client_codecs.contains(&codec) && server_codecs.contains(&codec) {
            out.push(codec);
        }
    }
    out
}

/// Selects the highest-priority video codec (`Av1` > `H265` > `H264`) from a
/// mutually negotiated codec list.
#[inline]
pub fn select_preferred_video_codec(negotiated: &[VideoCodec]) -> Option<VideoCodec> {
    VIDEO_CODEC_PRIORITY
        .into_iter()
        .find(|codec| negotiated.contains(codec))
}

/// Selects the highest-priority hardware-accelerated video codec (`Av1` >
/// `H265` > `H264`) present in both `negotiated` and `hw_codecs`.
#[inline]
pub fn select_hw_video_codec(
    negotiated: &[VideoCodec],
    hw_codecs: &[VideoCodec],
) -> Option<VideoCodec> {
    VIDEO_CODEC_PRIORITY
        .into_iter()
        .find(|codec| negotiated.contains(codec) && hw_codecs.contains(codec))
}

/// Statistics collected while snapshotting a `wl_shm` BGRA frame into a
/// surface's native-resolution shadow buffer for active video encoding.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub struct VideoSnapshotStats {
    pub dirty_pixels: u64,
    pub has_translucent_alpha: bool,
}

/// Outcome of snapshotting a bounded video sub-rectangle against an existing
/// native-resolution shadow buffer.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum SubrectSnapshotOutcome {
    /// At least one pixel outside the sub-rectangle differed from `shadow`;
    /// `shadow` was left unmodified so the caller can fall back cleanly to
    /// incremental `speshka`.
    OutsideChanged,
    /// Zero pixels outside the sub-rectangle changed; `shadow` was updated in
    /// place strictly inside the sub-rectangle.
    InsideOnly(VideoSnapshotStats),
}

#[inline]
fn slices_equal_pixels(a: &[u8], b: &[u8], check_alpha: bool) -> bool {
    assert_eq!(a.len(), b.len());
    if check_alpha {
        return a == b;
    }
    const RGB_MASK_2PX: u64 = 0x00FF_FFFF_00FF_FFFF;
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (&ac, &bc) in a_chunks.iter().zip(b_chunks) {
        let av = u64::from_le_bytes(ac);
        let bv = u64::from_le_bytes(bc);
        if ((av ^ bv) & RGB_MASK_2PX) != 0 {
            return false;
        }
    }
    for (ap, bp) in a_rem
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b_rem.as_chunks::<4>().0)
    {
        if ap[..3] != bp[..3] {
            return false;
        }
    }
    true
}

#[inline]
fn copy_subrect_row_diff(src: &[u8], dst: &mut [u8], check_alpha: bool) -> u64 {
    if slices_equal_pixels(src, dst, check_alpha) {
        return 0;
    }
    let mut row_dirty = 0u64;
    if check_alpha {
        for (sp, dp) in src.as_chunks::<4>().0.iter().zip(dst.as_chunks::<4>().0) {
            row_dirty += u64::from(sp != dp);
        }
    } else {
        for (sp, dp) in src.as_chunks::<4>().0.iter().zip(dst.as_chunks::<4>().0) {
            row_dirty += u64::from(sp[..3] != dp[..3]);
        }
    }
    dst.copy_from_slice(src);
    row_dirty
}

#[inline]
fn row_has_translucent_alpha(row: &[u8]) -> bool {
    const ALPHA_MASK_2PX: u64 = 0xFF00_0000_FF00_0000;
    let (chunks, rem) = row.as_chunks::<8>();
    for &chunk in chunks {
        let pair = u64::from_le_bytes(chunk);
        if (pair & ALPHA_MASK_2PX) != ALPHA_MASK_2PX {
            return true;
        }
    }
    for px in rem.as_chunks::<4>().0 {
        if px[3] != 0xFF {
            return true;
        }
    }
    false
}

/// Copies a full `wl_shm` BGRA frame into `shadow` (preserving `shadow`'s
/// zeroed trailing stride padding invariant) and optionally checks whether any
/// pixel carries non-opaque alpha (`alpha != 0xFF`).
pub fn copy_full_and_check_opaque_bgra(
    src: &[u8],
    stride: usize,
    shadow: &mut [u8],
    width: usize,
    height: usize,
    check_alpha: bool,
) -> VideoSnapshotStats {
    let row_bytes = width * 4;
    assert!(
        stride >= row_bytes,
        "stride {stride} < row_bytes {row_bytes}"
    );
    assert!(src.len() >= height * stride, "src slice too short");
    assert!(shadow.len() >= height * stride, "shadow slice too short");

    let mut has_translucent_alpha = false;
    for y in 0..height {
        let off = y * stride;
        let src_row = &src[off..off + row_bytes];
        let dst_row = &mut shadow[off..off + stride];
        dst_row[..row_bytes].copy_from_slice(src_row);
        if stride > row_bytes {
            dst_row[row_bytes..].fill(0);
        }
        if check_alpha && !has_translucent_alpha && row_has_translucent_alpha(src_row) {
            has_translucent_alpha = true;
        }
    }
    VideoSnapshotStats {
        dirty_pixels: (width as u64).saturating_mul(height as u64),
        has_translucent_alpha,
    }
}

/// Diffs a `wl_shm` BGRA frame against `shadow`, updates `shadow` in place so
/// it remains bit-exact at native resolution, counts changed pixels, and
/// optionally checks whether any pixel in the frame is translucent.
pub fn copy_diff_and_check_opaque_bgra(
    src: &[u8],
    stride: usize,
    shadow: &mut [u8],
    width: usize,
    height: usize,
    check_alpha: bool,
) -> VideoSnapshotStats {
    let row_bytes = width * 4;
    assert!(
        stride >= row_bytes,
        "stride {stride} < row_bytes {row_bytes}"
    );
    assert!(src.len() >= height * stride, "src slice too short");
    assert!(shadow.len() >= height * stride, "shadow slice too short");

    let mut dirty_pixels = 0u64;
    let mut has_translucent_alpha = false;
    for y in 0..height {
        let off = y * stride;
        let src_row = &src[off..off + row_bytes];
        let dst_row = &mut shadow[off..off + row_bytes];
        if check_alpha && !has_translucent_alpha && row_has_translucent_alpha(src_row) {
            has_translucent_alpha = true;
        }
        if src_row == dst_row {
            continue;
        }
        let mut row_dirty = 0u64;
        for (sp, dp) in src_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst_row.as_chunks::<4>().0)
        {
            row_dirty += u64::from(sp != dp);
        }
        dst_row.copy_from_slice(src_row);
        dirty_pixels += row_dirty;
    }
    VideoSnapshotStats {
        dirty_pixels,
        has_translucent_alpha,
    }
}

/// Safely snapshots a shared-memory [`BufferPointer`] (`wl_shm`) into an owned
/// `shadow` buffer without forming a Rust `&[u8]` reference into shared memory,
/// preserving zeroed trailing row padding, counting changed pixels when
/// `same_metadata` is `true`, and checking alpha opacity when `check_alpha` is
/// `true`.
pub fn snapshot_video_buffer(
    data: BufferPointer<u8>,
    stride: usize,
    shadow: &mut [u8],
    width: usize,
    height: usize,
    same_metadata: bool,
    check_alpha: bool,
) -> VideoSnapshotStats {
    let row_bytes = width * 4;
    let total_bytes = height * stride;
    assert!(
        stride >= row_bytes,
        "stride {stride} < row_bytes {row_bytes}"
    );
    assert!(data.len() >= total_bytes, "BufferPointer too short");
    assert!(shadow.len() >= total_bytes, "shadow slice too short");

    if !same_metadata {
        let mut has_translucent_alpha = false;
        let mut remaining = data;
        for y in 0..height {
            let (row_stride_bp, next) = remaining.split_at(stride);
            remaining = next;
            let (row_bp, _) = row_stride_bp.split_at(row_bytes);
            let off = y * stride;
            let dst_row = &mut shadow[off..off + stride];
            row_bp.copy_to_nonoverlapping(&mut dst_row[..row_bytes]);
            if stride > row_bytes {
                dst_row[row_bytes..].fill(0);
            }
            if check_alpha
                && !has_translucent_alpha
                && row_has_translucent_alpha(&dst_row[..row_bytes])
            {
                has_translucent_alpha = true;
            }
        }
        return VideoSnapshotStats {
            dirty_pixels: (width as u64).saturating_mul(height as u64),
            has_translucent_alpha,
        };
    }

    let mut row_tmp = vec![0u8; row_bytes];
    let mut dirty_pixels = 0u64;
    let mut has_translucent_alpha = false;
    let mut remaining = data;
    for y in 0..height {
        let (row_stride_bp, next) = remaining.split_at(stride);
        remaining = next;
        let (row_bp, _) = row_stride_bp.split_at(row_bytes);
        row_bp.copy_to_nonoverlapping(&mut row_tmp);

        if check_alpha && !has_translucent_alpha && row_has_translucent_alpha(&row_tmp) {
            has_translucent_alpha = true;
        }
        let off = y * stride;
        let dst_row = &mut shadow[off..off + row_bytes];
        if row_tmp.as_slice() == dst_row {
            continue;
        }
        let mut row_dirty = 0u64;
        for (sp, dp) in row_tmp
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst_row.as_chunks::<4>().0)
        {
            row_dirty += u64::from(sp != dp);
        }
        dst_row.copy_from_slice(&row_tmp);
        dirty_pixels += row_dirty;
    }

    VideoSnapshotStats {
        dirty_pixels,
        has_translucent_alpha,
    }
}

#[inline]
fn span_differs_from_shadow(
    data: BufferPointer<u8>,
    stride: usize,
    shadow: &[u8],
    row_tmp: &mut [u8],
    y: usize,
    x0_px: usize,
    span_px: usize,
    check_alpha: bool,
) -> bool {
    let len_bytes = span_px * 4;
    let off = y * stride + x0_px * 4;
    let (_, after) = data.split_at(off);
    let (span_bp, _) = after.split_at(len_bytes);
    span_bp.copy_to_nonoverlapping(&mut row_tmp[..len_bytes]);
    !slices_equal_pixels(
        &row_tmp[..len_bytes],
        &shadow[off..off + len_bytes],
        check_alpha,
    )
}

/// Checks without mutating `shadow` whether any pixel strictly outside `rect`
/// in `data` (`wl_shm` via [`BufferPointer`]) differs from `shadow`.
pub fn outside_subrect_changed(
    data: BufferPointer<u8>,
    stride: usize,
    shadow: &[u8],
    width: usize,
    height: usize,
    rect: VideoRect,
    check_alpha: bool,
) -> bool {
    let row_bytes = width * 4;
    let total_bytes = height * stride;
    assert!(
        stride >= row_bytes,
        "stride {stride} < row_bytes {row_bytes}"
    );
    assert!(data.len() >= total_bytes, "BufferPointer too short");
    assert!(shadow.len() >= total_bytes, "shadow slice too short");
    assert!(
        rect.fits_within(width as u32, height as u32),
        "subrect {rect:?} out of bounds for {width}x{height}"
    );

    let rx0 = rect.x as usize;
    let ry0 = rect.y as usize;
    let rx1 = rx0 + rect.width as usize;
    let ry1 = ry0 + rect.height as usize;

    let mut row_tmp = vec![0u8; row_bytes];
    for y in 0..ry0 {
        if span_differs_from_shadow(data, stride, shadow, &mut row_tmp, y, 0, width, check_alpha) {
            return true;
        }
    }
    for y in ry0..ry1 {
        if rx0 > 0
            && span_differs_from_shadow(data, stride, shadow, &mut row_tmp, y, 0, rx0, check_alpha)
        {
            return true;
        }
        if rx1 < width
            && span_differs_from_shadow(
                data,
                stride,
                shadow,
                &mut row_tmp,
                y,
                rx1,
                width - rx1,
                check_alpha,
            )
        {
            return true;
        }
    }
    for y in ry1..height {
        if span_differs_from_shadow(data, stride, shadow, &mut row_tmp, y, 0, width, check_alpha) {
            return true;
        }
    }
    false
}

/// Copies and diffs strictly the pixels inside `rect` from `data` (`wl_shm`)
/// into `shadow`, checking alpha opacity only within `rect`.
pub fn copy_diff_video_subrect(
    data: BufferPointer<u8>,
    stride: usize,
    shadow: &mut [u8],
    width: usize,
    height: usize,
    rect: VideoRect,
    check_alpha: bool,
) -> VideoSnapshotStats {
    let total_bytes = height * stride;
    assert!(
        stride >= width * 4,
        "stride {stride} < row_bytes {}",
        width * 4
    );
    assert!(data.len() >= total_bytes, "BufferPointer too short");
    assert!(shadow.len() >= total_bytes, "shadow slice too short");
    assert!(
        rect.fits_within(width as u32, height as u32),
        "subrect {rect:?} out of bounds for {width}x{height}"
    );

    let rx0 = rect.x as usize;
    let ry0 = rect.y as usize;
    let rw = rect.width as usize;
    let rh = rect.height as usize;
    let row_bytes = rw * 4;
    let mut row_tmp = vec![0u8; row_bytes];
    let mut dirty_pixels = 0u64;
    let mut has_translucent_alpha = false;

    for dy in 0..rh {
        let y = ry0 + dy;
        let off = y * stride + rx0 * 4;
        let (_, after) = data.split_at(off);
        let (span_bp, _) = after.split_at(row_bytes);
        span_bp.copy_to_nonoverlapping(&mut row_tmp);
        if check_alpha && !has_translucent_alpha && row_has_translucent_alpha(&row_tmp) {
            has_translucent_alpha = true;
        }
        dirty_pixels +=
            copy_subrect_row_diff(&row_tmp, &mut shadow[off..off + row_bytes], check_alpha);
    }

    VideoSnapshotStats {
        dirty_pixels,
        has_translucent_alpha,
    }
}

/// Snapshots a bounded video sub-rectangle `rect` from `data` (`wl_shm`) into
/// `shadow` when no pixels outside `rect` changed.
///
/// When `damage_contained_in_rect` is `true` (all buffer damage rects lie
/// strictly inside `rect`), skips scanning pixels outside `rect`. Otherwise
/// compares strips outside `rect` first and returns
/// [`SubrectSnapshotOutcome::OutsideChanged`] without mutating `shadow` on the
/// first outside pixel difference.
pub fn snapshot_video_subrect(
    data: BufferPointer<u8>,
    stride: usize,
    shadow: &mut [u8],
    width: usize,
    height: usize,
    rect: VideoRect,
    damage_contained_in_rect: bool,
    check_alpha: bool,
) -> SubrectSnapshotOutcome {
    if !damage_contained_in_rect
        && outside_subrect_changed(data, stride, shadow, width, height, rect, check_alpha)
    {
        return SubrectSnapshotOutcome::OutsideChanged;
    }
    SubrectSnapshotOutcome::InsideOnly(copy_diff_video_subrect(
        data,
        stride,
        shadow,
        width,
        height,
        rect,
        check_alpha,
    ))
}

/// Bit-exact 4-lane `u8` average `(p00 + p01 + p10 + p11 + 2) >> 2` with
/// alpha forced to `0xFF` (`BGRA` little-endian layout).
#[inline(always)]
fn box_avg4_bgra_u32(p00: u32, p01: u32, p10: u32, p11: u32) -> u32 {
    let hi = ((p00 >> 2) & 0x3F3F_3F3F)
        + ((p01 >> 2) & 0x3F3F_3F3F)
        + ((p10 >> 2) & 0x3F3F_3F3F)
        + ((p11 >> 2) & 0x3F3F_3F3F);
    let lo = (p00 & 0x0303_0303)
        + (p01 & 0x0303_0303)
        + (p10 & 0x0303_0303)
        + (p11 & 0x0303_0303)
        + 0x0202_0202;
    (hi + ((lo >> 2) & 0x0303_0303)) | 0xFF00_0000
}

/// 2x box-filter downscales an opaque BGRA image (`src_w >= 2, src_h >= 2`)
/// into tightly packed BGRA (`dst_stride = dst_w * 4`, alpha forced `0xFF`),
/// returning `(dst_w, dst_h) = (src_w / 2, src_h / 2)`.
pub fn box_downscale_2x_bgra(
    src: &[u8],
    src_stride: usize,
    src_w: u32,
    src_h: u32,
    dst: &mut Vec<u8>,
) -> (u32, u32) {
    assert!(
        src_w >= 2 && src_h >= 2,
        "source too small for 2x downscale"
    );
    let dst_w = src_w / 2;
    let dst_h = src_h / 2;
    let src_row_bytes = (src_w as usize) * 4;
    assert!(
        src_stride >= src_row_bytes,
        "src_stride {src_stride} < src_row_bytes {src_row_bytes}"
    );
    assert!(
        src.len() >= (src_h as usize - 1) * src_stride + src_row_bytes,
        "src slice too short"
    );

    let dst_w_us = dst_w as usize;
    let dst_h_us = dst_h as usize;
    let dst_row_bytes = dst_w_us * 4;
    dst.resize(dst_h_us * dst_row_bytes, 0);

    for dy in 0..dst_h_us {
        let sy = dy * 2;
        let row0 = &src[sy * src_stride..sy * src_stride + dst_w_us * 8];
        let row1 = &src[(sy + 1) * src_stride..(sy + 1) * src_stride + dst_w_us * 8];
        let out_row = &mut dst[dy * dst_row_bytes..(dy + 1) * dst_row_bytes];

        for ((p0, p1), out) in row0
            .as_chunks::<8>()
            .0
            .iter()
            .zip(row1.as_chunks::<8>().0)
            .zip(out_row.as_chunks_mut::<4>().0)
        {
            let p00 = u32::from_le_bytes([p0[0], p0[1], p0[2], p0[3]]);
            let p01 = u32::from_le_bytes([p0[4], p0[5], p0[6], p0[7]]);
            let p10 = u32::from_le_bytes([p1[0], p1[1], p1[2], p1[3]]);
            let p11 = u32::from_le_bytes([p1[4], p1[5], p1[6], p1[7]]);
            *out = box_avg4_bgra_u32(p00, p01, p10, p11).to_le_bytes();
        }
    }

    (dst_w, dst_h)
}
