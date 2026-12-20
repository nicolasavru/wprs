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

//! Kani bounded model-checking proofs for DMA-BUF import parameter validation,
//! linear plane/FD backing-size bounds, damage-cropped GLES readback
//! planning, and CPU backing splice bounds.

use std::time::Instant;

use speshka::sharding_compression::ShardingCompressor;
use wprs_protocol::local_fd::ALLOWED_LOCAL_DMABUF_FLAGS;
use wprs_protocol::local_fd::DRM_FORMAT_MOD_LINEAR;
use wprs_protocol::local_fd::MAX_LOCAL_DMABUF_PLANES;
use wprs_protocol::local_fd::validate_dmabuf_flags;
use wprs_protocol::local_fd::validate_dmabuf_linear_plane_layout;
use wprs_protocol::local_fd::validate_dmabuf_plane_backing_bounds;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;

use super::DmabufCpuBacking;
use super::DmabufReadRect;
use super::plan_dmabuf_read_rect;
use super::validate_dmabuf_import_params;

#[allow(dead_code)]
fn stub_backtrace_fmt(
    _: &std::backtrace::Backtrace,
    _: &mut std::fmt::Formatter<'_>,
) -> std::fmt::Result {
    Ok(())
}

#[allow(dead_code)]
fn stub_fmt_format(_: std::fmt::Arguments<'_>) -> String {
    String::new()
}

#[allow(dead_code)]
fn stub_instant_now() -> Instant {
    // SAFETY: On Unix, `std::time::Instant` wraps a `Timespec { tv_sec: i64,
    // tv_nsec: Nanoseconds(u32) }` where `(0, 0)` is a valid monotonic
    // timestamp.
    unsafe { std::mem::zeroed() }
}

#[allow(dead_code)]
fn stub_anyhow_drop(_: &mut anyhow::Error) {}

#[allow(dead_code)]
fn stub_ensure_raw_mut<'a>(
    backing: &'a mut DmabufCpuBacking,
    _compressor: Option<&mut ShardingCompressor>,
    byte_len: usize,
) -> &'a mut [u8] {
    assert!(!backing.pixels.is_compressed());
    let raw = backing.pixels.pixels_mut();
    assert_eq!(raw.len(), byte_len);
    raw
}

fn any_buffer_format() -> BufferFormat {
    if kani::any() {
        BufferFormat::Argb8888
    } else {
        BufferFormat::Xrgb8888
    }
}

#[kani::proof]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_validate_dmabuf_import_params_full_domain() {
    let width: i32 = kani::any();
    let height: i32 = kani::any();
    let num_planes: usize = kani::any();
    let format_supported: bool = kani::any();
    let target_format = any_buffer_format();

    let stride_i128 = i128::from(width) * 4;
    let total_bytes_i128 = i128::from(height) * stride_i128;
    let expected_ok = (1..=MAX_LOCAL_DMABUF_PLANES).contains(&num_planes)
        && format_supported
        && width > 0
        && height > 0
        && stride_i128 <= i128::from(i32::MAX)
        && total_bytes_i128 <= i128::from(i32::MAX - 63);

    match validate_dmabuf_import_params(width, height, num_planes, format_supported, target_format)
    {
        Ok(meta) => {
            assert!(expected_ok);
            assert_eq!(meta.width, width);
            assert_eq!(meta.height, height);
            assert_eq!(meta.stride, width * 4);
            assert!(i64::from(meta.height) * i64::from(meta.stride) <= i64::from(i32::MAX - 63));
        },
        Err(_) => {
            assert!(!expected_ok);
        },
    }
}

#[kani::proof]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_dmabuf_plane_backing_bounds_full_u32_no_overflow() {
    // Full `(usize, u32, u32, u32, bool, u64)` overflow/panic freedom and
    // base offset/stride invariants of `validate_dmabuf_plane_backing_bounds`,
    // plus the `u32::MAX` overflow rejection boundary.
    let plane_idx: usize = kani::any();
    let offset: u32 = kani::any();
    let stride: u32 = kani::any();
    let height: u32 = kani::any();
    let is_linear: bool = kani::any();
    let fstat_size: u64 = kani::any();
    if validate_dmabuf_plane_backing_bounds(
        plane_idx, offset, stride, height, is_linear, fstat_size,
    )
    .is_ok()
    {
        assert!(fstat_size > 0);
        assert!(u64::from(offset) < fstat_size);
        assert!(u64::from(offset) + u64::from(stride) <= fstat_size);
    }

    // Explicit `u32::MAX` boundary: `(2^32 - 1)^2 + (2^32 - 1) = 2^64 - 2^32`
    // fits in `u64::MAX`, while `size = u64::MAX - u64::from(u32::MAX) - 1`
    // MUST be rejected cleanly without overflow or panic.
    assert!(
        validate_dmabuf_plane_backing_bounds(0, u32::MAX, u32::MAX, u32::MAX, true, u64::MAX)
            .is_ok()
    );
    assert!(
        validate_dmabuf_plane_backing_bounds(
            0,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            true,
            u64::MAX - u64::from(u32::MAX) - 1,
        )
        .is_err()
    );
}

#[kani::proof]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_dmabuf_plane_backing_bounds_exact_last_row() {
    // Exact bidirectional equivalence and last-row safety
    // (`offset + (height - 1) * stride + row_bytes <= fstat_size`).
    let plane_idx: usize = kani::any();
    let is_linear: bool = kani::any();
    let s8: u8 = match kani::any::<u8>() % 5 {
        0 => 0,
        1 => 1,
        2 => 3,
        3 => 16,
        _ => 255,
    };
    let h8: u8 = kani::any();
    let off: u32 = kani::any();
    let sz: u64 = kani::any();
    let span = u64::from(s8) * u64::from(h8);
    let expected_ok = sz > 0
        && u64::from(off) < sz
        && u64::from(off) + u64::from(s8) <= sz
        && (!(plane_idx == 0 && is_linear)
            || u64::from(off).checked_add(span).is_some_and(|e| e <= sz));
    match validate_dmabuf_plane_backing_bounds(
        plane_idx,
        off,
        u32::from(s8),
        u32::from(h8),
        is_linear,
        sz,
    ) {
        Ok(()) => {
            assert!(expected_ok);
            if plane_idx == 0 && is_linear && h8 >= 1 {
                let row_bytes: u8 = kani::any();
                kani::assume(row_bytes <= s8);
                let last_row_end =
                    u64::from(off) + u64::from(h8 - 1) * u64::from(s8) + u64::from(row_bytes);
                assert!(last_row_end <= sz);
            }
        },
        Err(_) => {
            assert!(!expected_ok);
        },
    }
}

#[kani::proof]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_dmabuf_flags_and_linear_plane_layout() {
    // 1. `validate_dmabuf_flags` accepts only `ALLOWED_LOCAL_DMABUF_FLAGS`.
    let raw_flags: u32 = kani::any();
    assert_eq!(
        validate_dmabuf_flags(raw_flags).is_ok(),
        (raw_flags & !ALLOWED_LOCAL_DMABUF_FLAGS) == 0
    );

    // 2. `validate_dmabuf_linear_plane_layout` enforces plane count and
    //    non-overflowing minimum byte stride for linear 32-bit, 64-bit, NV12,
    //    and P010 formats.
    let fourcc: u32 = match kani::any::<u8>() % 5 {
        0 => u32::from_le_bytes(*b"AR24"),
        1 => u32::from_le_bytes(*b"AB4H"),
        2 => u32::from_le_bytes(*b"NV12"),
        3 => u32::from_le_bytes(*b"P010"),
        _ => kani::any(),
    };
    let width: i32 = kani::any();
    let num_planes: usize = kani::any();
    let plane0_stride: u32 = kani::any();
    if validate_dmabuf_linear_plane_layout(
        fourcc,
        DRM_FORMAT_MOD_LINEAR,
        width,
        num_planes,
        plane0_stride,
    )
    .is_ok()
    {
        assert!(width >= 0);
        let w = width as u64;
        if fourcc == u32::from_le_bytes(*b"AR24") {
            assert_eq!(num_planes, 1);
            assert!(u64::from(plane0_stride) >= w * 4);
        } else if fourcc == u32::from_le_bytes(*b"AB4H") {
            assert_eq!(num_planes, 1);
            assert!(u64::from(plane0_stride) >= w * 8);
        } else if fourcc == u32::from_le_bytes(*b"NV12") {
            assert_eq!(num_planes, 2);
            assert!(u64::from(plane0_stride) >= w);
        } else if fourcc == u32::from_le_bytes(*b"P010") {
            assert_eq!(num_planes, 2);
            assert!(u64::from(plane0_stride) >= w * 2);
        }
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_plan_dmabuf_read_rect_in_bounds_and_full_coverage() {
    let buf_w: i32 = kani::any();
    let buf_h: i32 = kani::any();
    kani::assume(buf_w > 0 && buf_h > 0);
    let has_backing: bool = kani::any();

    let r0 = Rectangle::new(kani::any(), kani::any(), kani::any(), kani::any());
    let r1 = Rectangle::new(kani::any(), kani::any(), kani::any(), kani::any());
    let pair = [r0, r1];
    let damage: Option<&[Rectangle<i32>]> = match kani::any::<u8>() % 4 {
        0 => None,
        1 => Some(&pair[..0]),
        2 => Some(&pair[..1]),
        _ => Some(&pair[..2]),
    };

    let planned = plan_dmabuf_read_rect(buf_w, buf_h, damage, has_backing);

    assert!(planned.x >= 0);
    assert!(planned.y >= 0);
    assert!(planned.w > 0);
    assert!(planned.h > 0);
    assert!(i64::from(planned.x) + i64::from(planned.w) <= i64::from(buf_w));
    assert!(i64::from(planned.y) + i64::from(planned.h) <= i64::from(buf_h));

    if !has_backing || damage.is_none_or(<[Rectangle<i32>]>::is_empty) {
        assert!(planned.is_full(buf_w, buf_h));
    }

    if let Some(rects) = damage {
        for rect in rects {
            if rect.size.w <= 0 || rect.size.h <= 0 {
                continue;
            }
            let x0 = rect.loc.x.clamp(0, buf_w);
            let y0 = rect.loc.y.clamp(0, buf_h);
            let x1 = rect.loc.x.saturating_add(rect.size.w).clamp(0, buf_w);
            let y1 = rect.loc.y.saturating_add(rect.size.h).clamp(0, buf_h);
            if x1 > x0 && y1 > y0 {
                assert!(planned.x <= x0);
                assert!(planned.y <= y0);
                assert!(i64::from(planned.x) + i64::from(planned.w) >= i64::from(x1));
                assert!(i64::from(planned.y) + i64::from(planned.h) >= i64::from(y1));
            }
        }
    }
}

#[kani::proof]
fn verify_dmabuf_read_rect_byte_len_full_i32() {
    let any_rect = DmabufReadRect {
        x: kani::any(),
        y: kani::any(),
        w: kani::any(),
        h: kani::any(),
    };
    let byte_len = any_rect.byte_len();
    if any_rect.w < 0 || any_rect.h < 0 {
        assert!(byte_len.is_none());
    } else {
        // `w, h <= i32::MAX` implies `w * h * 4 < 2^64`, so `u64` is exact
        // without 128-bit multiplication.
        let exact = u64::from(any_rect.w as u32) * u64::from(any_rect.h as u32) * 4;
        assert_eq!(byte_len, usize::try_from(exact).ok());
    }
}

#[kani::proof]
#[kani::unwind(6)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
#[kani::stub(std::time::Instant::now, stub_instant_now)]
#[kani::stub(DmabufCpuBacking::ensure_raw_mut_with_opt, stub_ensure_raw_mut)]
fn verify_dmabuf_apply_readback_splice_bounds() {
    // Splice bounds proof on a 2x2 tightly packed backing buffer across full
    // `i32` coordinates (verifying both in-bounds pixel updates and rejection
    // of every out-of-bounds, negative, zero-area, or wrong-length readback).
    let meta = BufferMetadata {
        width: 2,
        height: 2,
        stride: 8,
        format: BufferFormat::Argb8888,
    };
    let mut backing = DmabufCpuBacking::new_full(meta, vec![0x11u8; 16]).unwrap();

    let rx: i32 = kani::any();
    let ry: i32 = kani::any();
    let rw: i32 = kani::any();
    let rh: i32 = kani::any();
    let splice_rect = DmabufReadRect {
        x: rx,
        y: ry,
        w: rw,
        h: rh,
    };
    let in_bounds = rx >= 0
        && ry >= 0
        && rw > 0
        && rh > 0
        && i64::from(rx) + i64::from(rw) <= 2
        && i64::from(ry) + i64::from(rh) <= 2;

    // Use concrete patch sizes (`4`, `8`, `16`, or wrong length `0`/`12`) so
    // `copy_from_slice` uses concrete byte counts in CBMC.
    let patch = if in_bounds {
        match (rw, rh) {
            (1, 1) => vec![0xAAu8; 4],
            (1, 2) | (2, 1) => vec![0xAAu8; 8],
            _ => vec![0xAAu8; 16],
        }
    } else if kani::any() {
        vec![0xAAu8; 4]
    } else {
        Vec::new()
    };

    match backing.apply_readback(meta, splice_rect, &patch, None) {
        Ok(()) => {
            assert!(in_bounds);
            for y in 0..2i32 {
                for x in 0..2i32 {
                    let off = (y as usize) * 8 + (x as usize) * 4;
                    let inside = x >= rx && x < rx + rw && y >= ry && y < ry + rh;
                    let expected = if inside { 0xAAu8 } else { 0x11u8 };
                    assert_eq!(backing.pixels()[off], expected);
                }
            }
        },
        Err(_) => {
            assert!(!in_bounds);
        },
    }
}
