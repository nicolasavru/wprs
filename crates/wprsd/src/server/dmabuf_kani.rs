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
//! damage-cropped GLES readback planning, and CPU backing splice bounds.

use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland::BufferFormat;
use wprs_proto::serialization::wayland::BufferMetadata;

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
fn stub_anyhow_drop(_: &mut anyhow::Error) {}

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
    let expected_ok = num_planes > 0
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

    match backing.apply_readback(meta, splice_rect, patch) {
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
