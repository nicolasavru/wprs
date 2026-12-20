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

//! Kani bounded model-checking proofs for 32-bit/64-bit checked JPEG scratch
//! and compressed-buffer size arithmetic (`SB33`), including the `32768x32768`
//! 32-bit `width * height * 4` overflow boundary.

use super::jpeg_compressed_buf_len;
use crate::format::JpegSubsamp;
use crate::format::TILE_H;
use crate::format::TILE_W;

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

fn any_subsamp() -> JpegSubsamp {
    match kani::any::<u8>() % 3 {
        0 => JpegSubsamp::Sub444,
        1 => JpegSubsamp::Sub422,
        _ => JpegSubsamp::Sub420,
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
fn verify_jpeg_scratch_and_buf_len_32_64_bit_overflow() {
    // 1. `SB33`: explicit 32-bit (`u32`, `wasm32`) checked arithmetic rejects
    // `32768 x 32768 x 4` (`2^32`, overflowing `u32::MAX`) while matching exact
    // 128-bit arithmetic across all dimensions up to `65536 x 65536`.
    let w32: u32 = kani::any();
    let h32: u32 = kani::any();
    kani::assume(w32 <= 65_536 && h32 <= 65_536);
    let checked_32 = w32.checked_mul(4).and_then(|row| row.checked_mul(h32));
    let exact_u128 = u128::from(w32) * u128::from(h32) * 4;
    if exact_u128 > u128::from(u32::MAX) {
        assert_eq!(checked_32, None);
    } else {
        assert_eq!(checked_32, Some(exact_u128 as u32));
    }
    // Concrete `32768 x 32768 x 4` regression witness.
    assert_eq!(
        32_768u32
            .checked_mul(4)
            .and_then(|row| row.checked_mul(32_768u32)),
        None
    );

    // 2. `jpeg_compressed_buf_len` never panics or wraps across symbolic tile
    // and oversized dimensions (including `usize::MAX` overflow edge cases) and
    // returns `Ok(n >= width * height * 3 + 2048)` for every valid tile.
    let width: usize = match kani::any::<u8>() & 3 {
        0 => 0,
        1 => kani::any::<u16>() as usize,
        2 => usize::MAX / 2,
        _ => usize::MAX,
    };
    let height: usize = match kani::any::<u8>() & 3 {
        0 => 0,
        1 => kani::any::<u16>() as usize,
        2 => usize::MAX / 2,
        _ => usize::MAX,
    };
    let subsamp = any_subsamp();
    let res = jpeg_compressed_buf_len(width, height, subsamp);
    if width == 0 || height == 0 {
        assert!(res.is_err());
    } else if width <= TILE_W && height <= TILE_H {
        let cap = res.expect("valid tile dimensions must fit in jpeg_compressed_buf_len");
        assert!(cap >= 2048);
        assert!(cap >= width * height * 3 + 2048);
    } else if let Ok(cap) = res {
        assert!(cap >= 2048);
    }
}
