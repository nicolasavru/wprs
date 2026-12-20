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

//! Kani bounded model-checking proofs for `speshka::format` bounds, split
//! tile partition validation, compact/relative `TileRect` wire framing, and
//! `BandRepRowPlan` / `BandDictOp` invariants.

use super::BAND_REPROW_PAD_MIN_H;
use super::BandDictKind;
use super::BandDictMeta;
use super::BandDictOp;
use super::BandRepRowPlan;
use super::COMPACT_TILE_RECT_MAX_DIM;
use super::EncodedBytes;
use super::LeafPayload;
use super::MAX_BAND_DICT_PAD_H;
use super::MAX_BAND_DICT_RAW_BYTES;
use super::MAX_BAND_REPROW_BANDS;
use super::MIN_SPLIT_DIM;
use super::SUBTILE_H;
use super::SUBTILE_RECT_WIRE_LEN;
use super::SUBTILE_W;
use super::SubTile;
use super::TILE_H;
use super::TILE_PIXELS;
use super::TILE_RECT_COMPACT_LEN;
use super::TILE_RECT_WIDE_LEN;
use super::TILE_W;
use super::TileRect;
use super::max_jpeg_bytes;
use super::validate_split_rects;
use super::zstd_compress_bound;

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

fn any_tile_rect() -> TileRect {
    TileRect {
        x: kani::any(),
        y: kani::any(),
        w: kani::any(),
        h: kani::any(),
    }
}

#[kani::proof]
fn verify_zstd_compress_bound_and_max_jpeg_bytes() {
    let n: usize = kani::any();
    let bound = zstd_compress_bound(n);
    #[cfg(target_pointer_width = "64")]
    let max_input: usize = 0xFF00_FF00_FF00_FF00;
    #[cfg(not(target_pointer_width = "64"))]
    let max_input: usize = 0xFF00_FF00;

    if n >= max_input {
        assert_eq!(bound, 0);
    } else {
        assert!(bound >= n);
    }

    let pixels: usize = kani::any();
    kani::assume(pixels <= TILE_PIXELS);
    let jpeg_cap = max_jpeg_bytes(pixels);
    assert!(jpeg_cap >= 65_536);
    assert!(jpeg_cap <= TILE_PIXELS * 6 + 65_536);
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
fn verify_validate_split_rects_strict_partition() {
    let parent = TileRect {
        x: kani::any(),
        y: kani::any(),
        w: kani::any(),
        h: kani::any(),
    };
    kani::assume(parent.x <= 512 && parent.y <= 512 && parent.w <= 300 && parent.h <= 300);

    let dummy = SubTile {
        rect: TileRect {
            x: 0,
            y: 0,
            w: 128,
            h: 128,
        },
        payload: LeafPayload::Solid([0, 0, 0, 0xFF]),
    };
    assert!(validate_split_rects(parent, &[]).is_err());
    assert!(validate_split_rects(parent, &[dummy.clone()]).is_err());
    assert!(
        validate_split_rects(
            parent,
            &[
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy.clone(),
                dummy,
            ],
        )
        .is_err()
    );

    let s0 = any_tile_rect();
    let s1 = any_tile_rect();
    kani::assume(s0.x <= 1024 && s0.y <= 1024 && s0.w <= 300 && s0.h <= 300);
    kani::assume(s1.x <= 1024 && s1.y <= 1024 && s1.w <= 300 && s1.h <= 300);
    let subs = [
        SubTile {
            rect: s0,
            payload: LeafPayload::Solid([0, 0, 0, 0xFF]),
        },
        SubTile {
            rect: s1,
            payload: LeafPayload::Solid([0, 0, 0, 0xFF]),
        },
    ];

    if validate_split_rects(parent, &subs).is_ok() {
        assert!(
            parent.w > SUBTILE_W as u32
                || parent.h > SUBTILE_H as u32
                || (parent.w >= MIN_SPLIT_DIM && parent.h >= MIN_SPLIT_DIM)
        );
        let parent_px = u64::from(parent.w) * u64::from(parent.h);
        assert!(parent_px <= TILE_PIXELS as u64);
        let px1 = u64::from(parent.x) + u64::from(parent.w);
        let py1 = u64::from(parent.y) + u64::from(parent.h);
        for r in [s0, s1] {
            assert!(r.w > 0 && r.h > 0);
            assert!(r.x >= parent.x && r.y >= parent.y);
            assert!(u64::from(r.x) + u64::from(r.w) <= px1);
            assert!(u64::from(r.y) + u64::from(r.h) <= py1);
        }
        assert!(!s0.overlaps(s1));
        assert_eq!(
            u64::from(s0.w) * u64::from(s0.h) + u64::from(s1.w) * u64::from(s1.h),
            parent_px
        );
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
fn verify_tile_rect_compact_wide_and_relative_framing() {
    // 1. Frame wire-width selector over full `u32` dimensions.
    let frame_w: u32 = kani::any();
    let frame_h: u32 = kani::any();
    let compact = TileRect::uses_compact_wire(frame_w, frame_h);
    assert_eq!(
        compact,
        frame_w <= COMPACT_TILE_RECT_MAX_DIM && frame_h <= COMPACT_TILE_RECT_MAX_DIM
    );
    assert_eq!(
        TileRect::wire_len_for_frame(frame_w, frame_h),
        if compact {
            TILE_RECT_COMPACT_LEN
        } else {
            TILE_RECT_WIDE_LEN
        }
    );

    // 2. Compact 8-byte `TileRect` framing roundtrips every valid in-range rect
    // and rejects empty or > u16-range rects without overflow.
    let rect = any_tile_rect();
    let mut wire = [0u8; TILE_RECT_COMPACT_LEN];
    let mut cur = wire.as_mut_slice();
    let write_res = rect.write_framed_compact(&mut cur);
    let can_encode_compact = rect.w > 0
        && rect.h > 0
        && rect.x <= u32::from(u16::MAX)
        && rect.y <= u32::from(u16::MAX)
        && rect.w <= COMPACT_TILE_RECT_MAX_DIM
        && rect.h <= COMPACT_TILE_RECT_MAX_DIM;
    assert_eq!(write_res.is_ok(), can_encode_compact);
    if write_res.is_ok() {
        let mut rcur = wire.as_slice();
        let read_res = TileRect::read_framed_compact(&mut rcur);
        let valid_pixels = u64::from(rect.w) * u64::from(rect.h) <= TILE_PIXELS as u64;
        assert_eq!(read_res.is_ok(), valid_pixels);
        if let Ok((decoded, px)) = read_res {
            assert_eq!(decoded, rect);
            assert_eq!(px, (rect.w as usize) * (rect.h as usize));
        }
    }

    // 3. Wide 16-byte `TileRect` roundtrips every valid tile rect.
    let mut wide = [0u8; TILE_RECT_WIDE_LEN];
    let mut wcur = wide.as_mut_slice();
    rect.write_framed_wide(&mut wcur).unwrap();
    let mut rwide = wide.as_slice();
    let wide_res = TileRect::read_framed_wide(&mut rwide);
    let valid_wide =
        rect.w > 0 && rect.h > 0 && u64::from(rect.w) * u64::from(rect.h) <= TILE_PIXELS as u64;
    assert_eq!(wide_res.is_ok(), valid_wide);
    if let Ok((decoded, px)) = wide_res {
        assert_eq!(decoded, rect);
        assert_eq!(px, (rect.w as usize) * (rect.h as usize));
    }

    // 4. Relative 4-byte `SubTile` framing roundtrips every valid sub-tile and
    // rejects out-of-range offsets/sizes or `parent.{x,y} + delta` overflow.
    let parent = TileRect {
        x: kani::any(),
        y: kani::any(),
        w: kani::any(),
        h: kani::any(),
    };
    let child = any_tile_rect();
    let mut rel = [0u8; SUBTILE_RECT_WIRE_LEN];
    let mut rel_w = rel.as_mut_slice();
    let rel_write = child.write_relative_framed(parent, &mut rel_w);
    let can_encode_rel = child.w > 0
        && child.h > 0
        && child.x >= parent.x
        && child.y >= parent.y
        && (child.x - parent.x) <= u32::from(u8::MAX)
        && (child.y - parent.y) <= u32::from(u8::MAX)
        && child.w <= TILE_W as u32
        && child.h <= TILE_H as u32;
    assert_eq!(rel_write.is_ok(), can_encode_rel);
    if rel_write.is_ok() {
        let mut rel_r = rel.as_slice();
        let (decoded, px) = TileRect::read_relative_framed(parent, &mut rel_r).unwrap();
        assert_eq!(decoded, child);
        assert_eq!(px, (child.w as usize) * (child.h as usize));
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
fn verify_band_dict_meta_and_op_validation() {
    let pad_h: u8 = kani::any();
    let meta = BandDictMeta {
        dict_bg: [kani::any(), kani::any(), kani::any()],
        dict_pad_h: pad_h,
    };
    let meta_ok =
        pad_h == 0 || (BAND_REPROW_PAD_MIN_H as u8..=MAX_BAND_DICT_PAD_H).contains(&pad_h);
    assert_eq!(meta.validate().is_ok(), meta_ok);

    let dict_id: u32 = kani::any();
    let retire = BandDictOp::Retire { dict_id };
    assert_eq!(retire.validate().is_ok(), dict_id != 0);
    assert_eq!(retire.wire_len(), 5);

    let define_empty = BandDictOp::Define {
        dict_id,
        kind: BandDictKind::RawContent,
        meta,
        data: EncodedBytes::Uncompressed(Vec::new()),
    };
    assert!(define_empty.validate().is_err());

    let define_one = BandDictOp::Define {
        dict_id,
        kind: BandDictKind::FullDict,
        meta,
        data: EncodedBytes::Uncompressed(vec![0u8]),
    };
    assert_eq!(define_one.validate().is_ok(), dict_id != 0 && meta_ok);
    assert_eq!(define_one.wire_len(), 15);
    assert!(MAX_BAND_DICT_RAW_BYTES >= 256 * 1024);
    std::mem::forget(define_one);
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
fn verify_band_reprow_plan_bounds_and_roundtrip() {
    // Verifies `BandRepRowPlan` over arbitrary 1..=4 row tiles (`is_rep` byte
    // with bit 0 == 0 and padding bits >= th == 0) in both stateless and dict
    // modes without heap allocation.
    let tw: usize = match kani::any::<u8>() & 3 {
        0 => 1,
        1 => 17,
        2 => 128,
        _ => TILE_W,
    };
    let th: usize = kani::any();
    kani::assume((1..=4).contains(&th));
    let raw_rep: u8 = kani::any();
    let valid_mask = (1u8 << th) - 1;
    let clean_rep = raw_rep & valid_mask & !1u8;

    // Invalid wire `is_rep` (bit 0 set or padding bits set) must be rejected.
    if (raw_rep & 1) != 0 || (raw_rep & !valid_mask) != 0 {
        assert!(BandRepRowPlan::from_wire_bytes(tw, th, &[raw_rep]).is_err());
    }

    let use_dict: bool = kani::any();
    let plan = if use_dict {
        let dict_pad: u8 = match kani::any::<u8>() & 3 {
            0 => 0,
            1 => BAND_REPROW_PAD_MIN_H as u8,
            2 => 16,
            _ => MAX_BAND_DICT_PAD_H,
        };
        BandRepRowPlan::from_wire_bytes_dict(tw, th, &[clean_rep], dict_pad, kani::any()).unwrap()
    } else {
        BandRepRowPlan::from_wire_bytes(tw, th, &[clean_rep]).unwrap()
    };

    assert!(plan.bands().len() <= MAX_BAND_REPROW_BANDS);
    assert!(plan.min_stream_len <= plan.max_stream_len);
    let mut prev_end = 0u16;
    let mut active_rows = 0usize;
    for b in plan.bands() {
        assert!(b.h >= 1);
        assert!(b.pad_h >= b.h);
        assert!(usize::from(b.y0) + usize::from(b.h) <= th);
        assert!(b.y0 >= prev_end);
        prev_end = b.y0 + b.h;
        active_rows += usize::from(b.h);
    }
    let rep_rows = plan.rep_words[0].count_ones() as usize;
    assert_eq!(plan.n_tmpl + rep_rows + active_rows, th);
    assert_eq!(plan.rep_words[0] as u8, clean_rep);
}
