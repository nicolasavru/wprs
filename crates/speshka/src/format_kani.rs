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

//! Kani bounded model-checking proofs for `speshka::format` bounds and split
//! tile partition validation.

use super::LeafPayload;
use super::SUBTILE_H;
use super::SUBTILE_W;
use super::SubTile;
use super::TILE_PIXELS;
use super::TileRect;
use super::max_jpeg_bytes;
use super::validate_split_rects;
use super::zstd_compress_bound;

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
    // Bound dimensions to 10-bit integers covering empty, sub-tile (`<= 128`),
    // splittable (`129..=256`), and oversized (`> 256`) rectangles cleanly.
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
    // Count < 2 or > 4 is always rejected.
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

    // Exhaustive 2-subtile partition check over symbolic child rects.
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
        assert!(parent.w > SUBTILE_W as u32 || parent.h > SUBTILE_H as u32);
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
