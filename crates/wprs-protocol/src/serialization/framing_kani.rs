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

//! Kani bounded model-checking proofs for untrusted wire framing validators.

use speshka::format::MAX_WIRE_TILE_CACHE_SLOTS;
use speshka::format::SUBTILE_H;
use speshka::format::SUBTILE_W;
use speshka::format::TILE_PIXELS;

use super::BufferFormat;
use super::BufferMetadata;
use super::CacheHitRef;
use super::CacheHitRegion;
use super::CopyRect;
use super::JpegQuality;
use super::MAX_COPY_RECTS;
use super::MAX_JPEG_QUALITY;
use super::MAX_TILE_CACHE_L2_BYTES;
use super::MAX_TILE_CACHE_SLOTS;
use super::MAX_VIDEO_ENCODED_HEIGHT;
use super::MAX_VIDEO_ENCODED_PIXELS;
use super::MAX_VIDEO_ENCODED_WIDTH;
use super::MAX_VIDEO_FRAME_PAYLOAD_BYTES;
use super::MIN_JPEG_QUALITY;
use super::RawBufferHeader;
use super::TileCacheConfig;
use super::TileRect;
use super::VideoFrame;
use super::packed_palette_indices_len;
use super::validate_copy_rects;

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

fn any_cache_hit_region() -> CacheHitRegion {
    match kani::any::<u8>() % 5 {
        0 => CacheHitRegion::Full,
        1 => CacheHitRegion::TopLeft,
        2 => CacheHitRegion::TopRight,
        3 => CacheHitRegion::BottomLeft,
        _ => CacheHitRegion::BottomRight,
    }
}

fn any_tile_rect() -> TileRect {
    TileRect {
        x: kani::any(),
        y: kani::any(),
        w: kani::any(),
        h: kani::any(),
    }
}

fn any_copy_rect() -> CopyRect {
    CopyRect {
        src_x: kani::any(),
        src_y: kani::any(),
        dst_x: kani::any(),
        dst_y: kani::any(),
        w: kani::any(),
        h: kani::any(),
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
fn verify_tile_rect_checked_pixels_and_bounds() {
    let rect = any_tile_rect();
    let width: u32 = kani::any();
    let height: u32 = kani::any();

    let prod = u64::from(rect.w) * u64::from(rect.h);
    let expected_px_ok = rect.w > 0 && rect.h > 0 && prod <= TILE_PIXELS as u64;
    match rect.checked_pixels() {
        Ok(px) => {
            assert!(expected_px_ok);
            assert_eq!(px as u64, prod);
        },
        Err(_) => {
            assert!(!expected_px_ok);
        },
    }

    let x_end = u64::from(rect.x) + u64::from(rect.w);
    let y_end = u64::from(rect.y) + u64::from(rect.h);
    let expected_in_bounds =
        expected_px_ok && x_end <= u64::from(width) && y_end <= u64::from(height);
    match rect.validate_in_bounds(width, height) {
        Ok(px) => {
            assert!(expected_in_bounds);
            assert_eq!(px as u64, prod);
        },
        Err(_) => {
            assert!(!expected_in_bounds);
        },
    }
}

#[kani::proof]
fn verify_tile_rect_overlaps_exact() {
    let a = any_tile_rect();
    let b = any_tile_rect();
    let ab = a.overlaps(b);
    let ba = b.overlaps(a);
    assert_eq!(ab, ba);

    if a.w == 0 || a.h == 0 || b.w == 0 || b.h == 0 {
        assert!(!ab);
        return;
    }

    let ax0 = u64::from(a.x);
    let ax1 = ax0 + u64::from(a.w);
    let ay0 = u64::from(a.y);
    let ay1 = ay0 + u64::from(a.h);
    let bx0 = u64::from(b.x);
    let bx1 = bx0 + u64::from(b.w);
    let by0 = u64::from(b.y);
    let by1 = by0 + u64::from(b.h);

    let ix0 = ax0.max(bx0);
    let ix1 = ax1.min(bx1);
    let iy0 = ay0.max(by0);
    let iy1 = ay1.min(by1);
    assert_eq!(ab, ix0 < ix1 && iy0 < iy1);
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
fn verify_copy_rect_validate_in_bounds_and_footprint() {
    let cr = any_copy_rect();
    let buf_w: u32 = kani::any();
    let buf_h: u32 = kani::any();

    let src_x1 = u64::from(cr.src_x) + u64::from(cr.w);
    let src_y1 = u64::from(cr.src_y) + u64::from(cr.h);
    let dst_x1 = u64::from(cr.dst_x) + u64::from(cr.w);
    let dst_y1 = u64::from(cr.dst_y) + u64::from(cr.h);
    let expected_ok = cr.w > 0
        && cr.h > 0
        && (cr.src_x != cr.dst_x || cr.src_y != cr.dst_y)
        && src_x1 <= u64::from(buf_w)
        && src_y1 <= u64::from(buf_h)
        && dst_x1 <= u64::from(buf_w)
        && dst_y1 <= u64::from(buf_h);

    match cr.validate_in_bounds(buf_w, buf_h) {
        Ok(()) => {
            assert!(expected_ok);
            let fp = cr.footprint();
            assert!(fp.w > 0 && fp.h > 0);
            assert!(u64::from(fp.x) + u64::from(fp.w) <= u64::from(buf_w));
            assert!(u64::from(fp.y) + u64::from(fp.h) <= u64::from(buf_h));
            assert!(fp.x <= cr.src_x && fp.x <= cr.dst_x);
            assert!(fp.y <= cr.src_y && fp.y <= cr.dst_y);
            assert!(u64::from(fp.x) + u64::from(fp.w) >= src_x1);
            assert!(u64::from(fp.x) + u64::from(fp.w) >= dst_x1);
            assert!(u64::from(fp.y) + u64::from(fp.h) >= src_y1);
            assert!(u64::from(fp.y) + u64::from(fp.h) >= dst_y1);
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
fn verify_validate_copy_rects_rejects_excess_len() {
    let overflow_slice = [CopyRect {
        src_x: 0,
        src_y: 0,
        dst_x: 1,
        dst_y: 0,
        w: 1,
        h: 1,
    }; MAX_COPY_RECTS + 1];
    let buf_w: u32 = kani::any();
    let buf_h: u32 = kani::any();
    assert!(validate_copy_rects(&overflow_slice, buf_w, buf_h).is_err());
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
fn verify_validate_copy_rects_pairwise_disjoint() {
    // Pairwise disjointness is a binary relation checked over every `(i, j)`
    // pair; proving it for arbitrary two-element slices over full `u32` bounds
    // proves all accepted pairs have strictly disjoint footprints and endpoints.
    let cr0 = any_copy_rect();
    let cr1 = any_copy_rect();
    let buf_w: u32 = kani::any();
    let buf_h: u32 = kani::any();
    let pair = [cr0, cr1];

    if validate_copy_rects(&pair, buf_w, buf_h).is_ok() {
        for cr in pair {
            assert!(cr.w > 0 && cr.h > 0);
            assert!(cr.src_x != cr.dst_x || cr.src_y != cr.dst_y);
            assert!(u64::from(cr.src_x) + u64::from(cr.w) <= u64::from(buf_w));
            assert!(u64::from(cr.src_y) + u64::from(cr.h) <= u64::from(buf_h));
            assert!(u64::from(cr.dst_x) + u64::from(cr.w) <= u64::from(buf_w));
            assert!(u64::from(cr.dst_y) + u64::from(cr.h) <= u64::from(buf_h));
        }
        assert!(!cr0.footprint().overlaps(cr1.footprint()));
        assert!(!cr0.src_rect().overlaps(cr1.src_rect()));
        assert!(!cr0.src_rect().overlaps(cr1.dst_rect()));
        assert!(!cr0.dst_rect().overlaps(cr1.src_rect()));
        assert!(!cr0.dst_rect().overlaps(cr1.dst_rect()));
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
fn verify_buffer_metadata_validate_bounds() {
    let meta = BufferMetadata {
        width: kani::any(),
        height: kani::any(),
        stride: kani::any(),
        format: any_buffer_format(),
    };

    let expected_ok = meta.width > 0
        && meta.height > 0
        && meta.stride > 0
        && meta.stride % 4 == 0
        && i64::from(meta.stride) >= i64::from(meta.width) * 4
        && i64::from(meta.height) * i64::from(meta.stride) <= i64::from(i32::MAX - 63);

    match meta.validate() {
        Ok(pixels) => {
            assert!(expected_ok);
            let bytes = i64::from(meta.height) * i64::from(meta.stride);
            assert_eq!(pixels as i64 * 4, bytes);
            let aligned = ((bytes + 63) / 64) * 64;
            assert!(aligned <= i64::from(i32::MAX));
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
fn verify_raw_buffer_header_validate_bounds() {
    let meta = BufferMetadata {
        width: kani::any(),
        height: kani::any(),
        stride: kani::any(),
        format: any_buffer_format(),
    };
    let incremental: bool = kani::any();
    let cr = any_copy_rect();
    let header = RawBufferHeader {
        frame_seq: kani::any(),
        client: kani::any(),
        surface: kani::any(),
        metadata: meta,
        incremental,
        copy_rects: vec![cr],
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: kani::any(),
        tile_rects: Vec::new(),
    };

    if header.validate().is_ok() {
        assert!(header.incremental);
        assert!(header.metadata.width > 0 && header.metadata.height > 0);
        let w = header.metadata.width as u32;
        let h = header.metadata.height as u32;
        assert!(header.metadata.stride % 4 == 0);
        assert!(i64::from(header.metadata.stride) >= i64::from(header.metadata.width) * 4);
        assert!(
            i64::from(header.metadata.height) * i64::from(header.metadata.stride)
                <= i64::from(i32::MAX - 63)
        );
        assert!(cr.w > 0 && cr.h > 0);
        assert!(u64::from(cr.src_x) + u64::from(cr.w) <= u64::from(w));
        assert!(u64::from(cr.src_y) + u64::from(cr.h) <= u64::from(h));
        assert!(u64::from(cr.dst_x) + u64::from(cr.w) <= u64::from(w));
        assert!(u64::from(cr.dst_y) + u64::from(cr.h) <= u64::from(h));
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
fn verify_raw_buffer_header_tile_and_reset_validation() {
    let w: i32 = kani::any();
    let h: i32 = kani::any();
    kani::assume(w > 0 && w <= 4096);
    kani::assume(h > 0 && h <= 4096);
    let rect = any_tile_rect();
    let cfg = TileCacheConfig {
        l2_budget_bytes: kani::any(),
        max_slots: kani::any(),
    };
    let header = RawBufferHeader {
        frame_seq: kani::any(),
        client: kani::any(),
        surface: kani::any(),
        metadata: BufferMetadata {
            width: w,
            height: h,
            stride: w * 4,
            format: BufferFormat::Argb8888,
        },
        incremental: kani::any(),
        copy_rects: Vec::new(),
        reset_tile_cache: Some(cfg),
        dict_ops: Vec::new(),
        cache_seq: kani::any(),
        tile_rects: vec![rect],
    };

    if header.validate().is_ok() {
        let clamped = cfg.clamped();
        assert_eq!(clamped.l2_budget_bytes, cfg.l2_budget_bytes);
        assert_eq!(clamped.max_slots, cfg.max_slots);
        assert!(rect.w > 0 && rect.h > 0);
        assert!(u64::from(rect.w) * u64::from(rect.h) <= TILE_PIXELS as u64);
        assert!(u64::from(rect.x) + u64::from(rect.w) <= w as u64);
        assert!(u64::from(rect.y) + u64::from(rect.h) <= h as u64);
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
fn verify_cache_hit_ref_pack_unpack_and_rect() {
    let slot_id: u32 = kani::any();
    let region = any_cache_hit_region();
    let hit = CacheHitRef { slot_id, region };
    let valid_slot = (slot_id as usize) < MAX_WIRE_TILE_CACHE_SLOTS;

    match hit.to_u24() {
        Ok(raw) => {
            assert!(valid_slot);
            assert!(raw <= 0x00FF_FFFF);
            assert_eq!(CacheHitRef::from_u24(raw).unwrap(), hit);
        },
        Err(_) => {
            assert!(!valid_slot);
        },
    }

    let raw: u32 = kani::any();
    let region_bits = raw >> 21;
    let raw_slot = raw & ((1u32 << 21) - 1);
    let raw_valid =
        raw <= 0x00FF_FFFF && region_bits <= 4 && (raw_slot as usize) < MAX_WIRE_TILE_CACHE_SLOTS;
    match CacheHitRef::from_u24(raw) {
        Ok(decoded) => {
            assert!(raw_valid);
            assert_eq!(decoded.slot_id, raw_slot);
            assert_eq!(decoded.to_u24().unwrap(), raw);
        },
        Err(_) => {
            assert!(!raw_valid);
        },
    }

    let rect = any_tile_rect();
    let rect_ok = valid_slot
        && (region == CacheHitRegion::Full
            || (rect.w <= SUBTILE_W as u32 && rect.h <= SUBTILE_H as u32));
    assert_eq!(hit.validate_for_rect(rect).is_ok(), rect_ok);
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
fn verify_tile_cache_config_clamping_and_budgets() {
    let raw = TileCacheConfig {
        l2_budget_bytes: kani::any(),
        max_slots: kani::any(),
    };
    let clamped = raw.clamped();
    assert!(clamped.validate().is_ok());
    assert_eq!(clamped.clamped(), clamped);

    if raw.l2_budget_bytes == 0 || raw.max_slots == 0 {
        assert_eq!(clamped, TileCacheConfig::DISABLED);
        assert!(!clamped.is_enabled());
        assert_eq!(clamped.max_frame_puts(), 0);
        assert_eq!(clamped.slot_id_limit(), 0);
        assert_eq!(clamped.small_budget_bytes(), 0);
    } else {
        assert!(clamped.is_enabled());
        assert!((clamped.l2_budget_bytes as usize) <= MAX_TILE_CACHE_L2_BYTES);
        assert!((clamped.max_slots as usize) <= MAX_TILE_CACHE_SLOTS);
        assert!(clamped.slot_id_limit() <= MAX_WIRE_TILE_CACHE_SLOTS);
        assert!(clamped.slot_id_limit() <= (1usize << 21));
        assert!(clamped.small_budget_bytes() >= 1);
        assert!(clamped.small_budget_bytes() <= clamped.l2_budget_bytes as usize);
    }

    let bytes: usize = kani::any();
    let from_bytes = TileCacheConfig::from_l2_bytes(bytes);
    assert!(from_bytes.validate().is_ok());
    assert_eq!(from_bytes.clamped(), from_bytes);
    if bytes == 0 {
        assert_eq!(from_bytes, TileCacheConfig::DISABLED);
    } else {
        assert!(from_bytes.is_enabled());
        assert!((from_bytes.l2_budget_bytes as usize) <= MAX_TILE_CACHE_L2_BYTES);
        assert!(from_bytes.max_slots >= 64);
        assert!((from_bytes.max_slots as usize) <= MAX_TILE_CACHE_SLOTS);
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
fn verify_video_frame_validate_dst_encoded_and_payload() {
    let display_w: u32 = kani::any();
    let display_h: u32 = kani::any();
    let dst_x: u32 = kani::any();
    let dst_y: u32 = kani::any();
    let dst_width: u32 = kani::any();
    let dst_height: u32 = kani::any();
    let encoded_width: u32 = kani::any();
    let encoded_height: u32 = kani::any();
    let payload_len: usize = kani::any();

    let expected_ok = dst_width > 0
        && dst_height > 0
        && u64::from(dst_x) + u64::from(dst_width) <= u64::from(display_w)
        && u64::from(dst_y) + u64::from(dst_height) <= u64::from(display_h)
        && encoded_width > 0
        && encoded_height > 0
        && encoded_width <= MAX_VIDEO_ENCODED_WIDTH
        && encoded_height <= MAX_VIDEO_ENCODED_HEIGHT
        && u64::from(encoded_width) * u64::from(encoded_height) <= MAX_VIDEO_ENCODED_PIXELS
        && encoded_width <= dst_width
        && encoded_height <= dst_height
        && payload_len > 0
        && payload_len <= MAX_VIDEO_FRAME_PAYLOAD_BYTES;

    let res = VideoFrame::validate_dst_encoded_and_payload(
        display_w,
        display_h,
        dst_x,
        dst_y,
        dst_width,
        dst_height,
        encoded_width,
        encoded_height,
        payload_len,
    );
    assert_eq!(res.is_ok(), expected_ok);
}

#[kani::proof]
fn verify_jpeg_quality_and_palette_indices_len() {
    let q: u8 = kani::any();
    let valid_q = (MIN_JPEG_QUALITY..=MAX_JPEG_QUALITY).contains(&q);
    match JpegQuality::new_checked(q) {
        Some(jq) => {
            assert!(valid_q);
            assert_eq!(jq.get(), q);
        },
        None => {
            assert!(!valid_q);
        },
    }

    let n_pixels: usize = kani::any();
    kani::assume(n_pixels <= TILE_PIXELS);
    let n_colors: usize = kani::any();
    kani::assume(n_colors <= 512);

    let len = packed_palette_indices_len(n_pixels, n_colors);
    let bpp = if n_colors <= 1 {
        0
    } else if n_colors <= 2 {
        1
    } else if n_colors <= 4 {
        2
    } else if n_colors <= 16 {
        4
    } else {
        8
    };
    assert!(len * 8 >= n_pixels * bpp);
    if bpp > 0 {
        assert!(len <= n_pixels);
        if n_pixels > 0 {
            assert!((len - 1) * 8 < n_pixels * bpp);
        }
    } else {
        assert_eq!(len, 0);
    }
}
