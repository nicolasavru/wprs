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

//! Kani bounded model-checking proofs for `StripRans` wire rect/size bounds,
//! canonical frequency varint roundtrip, MED/context bounds, and escape/EOS
//! validation.

use super::BANDS;
use super::ESC_SYM;
use super::MAX_BH;
use super::MAX_PW;
use super::N_CTX;
use super::N_LANES;
use super::PROB_SCALE;
use super::RANS_L;
use super::ctx8_from_score;
use super::med_pred;
use super::push_freq_varint;
use super::push_u24_le;
use super::read_freq_varint;
use super::read_u24_le;
use super::unpack_escapes32_checked;
use super::validate_row_ctx_active;
use super::verify_decode_eos;
use crate::format::TILE_H;
use crate::format::TILE_W;
use crate::format::TileRect;
use crate::format::is_valid_strip_rans_rect;
use crate::format::max_strip_rans_bytes;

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

#[kani::proof]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_strip_rans_varint_med_ctx_and_rect_bounds() {
    // 1. Canonical frequency varint roundtrip across `1..=PROB_SCALE` (`512`)
    // and strict rejection of non-canonical (`b1 == 0`) or > 512 encodings.
    let freq: u16 = kani::any();
    kani::assume((1..=PROB_SCALE as u16).contains(&freq));
    let mut enc = Vec::with_capacity(2);
    push_freq_varint(&mut enc, freq);
    assert!((1..=2).contains(&enc.len()));
    let mut pos = 0usize;
    let dec = read_freq_varint(&enc, &mut pos).unwrap();
    assert_eq!(dec, usize::from(freq));
    assert_eq!(pos, enc.len());

    let raw = [kani::any::<u8>(), kani::any::<u8>()];
    let mut rpos = 0usize;
    if let Ok(v) = read_freq_varint(&raw, &mut rpos) {
        assert!((1..=PROB_SCALE).contains(&v));
        assert!(rpos == 1 || rpos == 2);
    }

    // 2. `u24` LE header roundtrip over full 24-bit domain.
    let val24: usize = kani::any();
    kani::assume(val24 <= 0x00FF_FFFF);
    let mut u24_buf = Vec::with_capacity(3);
    push_u24_le(&mut u24_buf, val24);
    let mut u24_pos = 0usize;
    assert_eq!(read_u24_le(&u24_buf, &mut u24_pos).unwrap(), val24);
    assert_eq!(u24_pos, 3);

    // 3. `ctx8_from_score` stays in `0..N_CTX` and `med_pred` stays bounded in
    // `[min(w, n), max(w, n)]` without overflow over full 9-bit pixel deltas.
    let score: i32 = kani::any();
    assert!(usize::from(ctx8_from_score(score)) < N_CTX);

    let w: i32 = kani::any();
    let n: i32 = kani::any();
    let nw: i32 = kani::any();
    kani::assume(
        (-256..=256).contains(&w) && (-256..=256).contains(&n) && (-256..=256).contains(&nw),
    );
    let pred = med_pred(w, n, nw);
    assert!(pred >= w.min(n) && pred <= w.max(n));

    // 4. Valid `StripRans` wire rects fit inside static scratch bounds.
    let rect = TileRect {
        x: 0,
        y: 0,
        w: kani::any(),
        h: kani::any(),
    };
    if is_valid_strip_rans_rect(rect) {
        let tw = rect.w as usize;
        let th = rect.h as usize;
        assert!(tw <= TILE_W && th <= TILE_H);
        let bh = th.div_ceil(BANDS);
        let pw = tw.next_multiple_of(4);
        assert!(bh >= 1 && bh <= MAX_BH);
        assert!(pw >= 32 && pw <= MAX_PW);
        assert!(max_strip_rans_bytes(rect) > 0);
    }
}

#[kani::proof]
#[kani::unwind(34)]
#[kani::stub(
    std::backtrace::Backtrace::capture,
    std::backtrace::Backtrace::disabled
)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Display>::fmt, stub_backtrace_fmt)]
#[kani::stub(<std::backtrace::Backtrace as std::fmt::Debug>::fmt, stub_backtrace_fmt)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(<anyhow::Error as std::ops::Drop>::drop, stub_anyhow_drop)]
fn verify_strip_rans_ctx_active_escape_and_eos_checks() {
    // 1. `validate_row_ctx_active` accepts iff every context bit is in `active_mask`.
    let active_mask: u8 = kani::any();
    let c0: u8 = kani::any::<u8>() & 7;
    let c1: u8 = kani::any::<u8>() & 7;
    let row_ctx = [c0, c1];
    let expected_ctx_ok = active_mask == 0xFF || (((1u8 << c0) | (1u8 << c1)) & !active_mask) == 0;
    assert_eq!(
        validate_row_ctx_active(&row_ctx, active_mask).is_ok(),
        expected_ctx_ok
    );

    // 2. `unpack_escapes32_checked` rejects truncated escape streams and consumes
    // exactly one escape byte per `ESC_SYM` lane.
    let mut syms = [0u8; N_LANES];
    let esc_lane: usize = kani::any();
    kani::assume(esc_lane < N_LANES);
    syms[esc_lane] = ESC_SYM;
    let esc_len: usize = kani::any();
    kani::assume(esc_len <= 2);
    let esc_bytes = [0xAAu8, 0xBBu8];
    let mut esc_pos = 0usize;
    let esc_res = unpack_escapes32_checked(&mut syms, &esc_bytes[..esc_len], &mut esc_pos);
    assert_eq!(esc_res.is_ok(), esc_len >= 1);
    if esc_res.is_ok() {
        assert_eq!(esc_pos, 1);
        assert_eq!(syms[esc_lane], 0xAA);
    }

    // 3. `verify_decode_eos` accepts iff all 4 group cursors, escape cursor,
    // and all 32 lane states reach exact `RANS_L`.
    let g0_rem: usize = if kani::any() { 0 } else { 1 };
    let esc_rem: usize = if kani::any() { 0 } else { 1 };
    let bad_lane: bool = kani::any();
    let mut states = [RANS_L; N_LANES];
    if bad_lane {
        let lane: usize = kani::any();
        kani::assume(lane < N_LANES);
        states[lane] = RANS_L + 1;
    }
    let eos = verify_decode_eos(
        [0, 0, 0, 0],
        [&esc_bytes[..g0_rem], &[], &[], &[]],
        0,
        &esc_bytes[..esc_rem],
        states,
    );
    assert_eq!(eos.is_ok(), g0_rem == 0 && esc_rem == 0 && !bad_lane);
}
