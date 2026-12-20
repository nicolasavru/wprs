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

//! Kani bounded model-checking proofs for H.264 `frame_num` wraparound and
//! H.264/H.265 `PicOrderCnt` MSB/LSB unwrapping across `2^k` (`k in 4..=16`)
//! wraparound boundaries (`V2`).

use super::unwrap_h264_poc_type2;
use super::unwrap_poc_lsb_msb;

#[kani::proof]
fn verify_unwrap_poc_lsb_msb_wraparound_and_monotonicity() {
    // 1. Out-of-range `log2_max_poc_lsb_minus4 > 12` always returns `None`,
    //    and full `i32`/`u32` inputs never panic or overflow.
    let log2_minus4: u8 = kani::any();
    let prev_msb: i32 = kani::any();
    let prev_lsb: u32 = kani::any();
    let cur_lsb: u32 = kani::any();
    let is_idr: bool = kani::any();

    let res = unwrap_poc_lsb_msb(log2_minus4, prev_msb, prev_lsb, cur_lsb, is_idr);
    if log2_minus4 > 12 {
        assert_eq!(res, None);
        return;
    }

    let (msb, poc) = res.unwrap();
    let max_poc_lsb: u32 = 1u32 << (log2_minus4 + 4);
    let half: u32 = max_poc_lsb / 2;
    if is_idr {
        assert_eq!(msb, 0);
        assert_eq!(poc, cur_lsb as i32);
        return;
    }

    // 2. Exact ITU-T H.264 §8.2.1.1 / H.265 §8.3.1 wraparound & strict forward
    //    monotonicity for valid bitstream LSBs (`< max_poc_lsb`) across `2^k`.
    kani::assume(prev_lsb < max_poc_lsb);
    let step: u32 = kani::any();
    kani::assume(step >= 1 && step < half);

    // Forward step across or within the `2^k` wraparound boundary.
    let wrapped_fwd_lsb = (prev_lsb + step) % max_poc_lsb;
    let prev_poc = prev_msb.wrapping_add(prev_lsb as i32);
    let (fwd_msb, fwd_poc) =
        unwrap_poc_lsb_msb(log2_minus4, prev_msb, prev_lsb, wrapped_fwd_lsb, false).unwrap();
    assert_eq!(fwd_poc, prev_poc.wrapping_add(step as i32));
    if prev_lsb + step >= max_poc_lsb {
        assert_eq!(fwd_msb, prev_msb.wrapping_add(max_poc_lsb as i32));
    } else {
        assert_eq!(fwd_msb, prev_msb);
    }
    if i64::from(prev_poc) + i64::from(step) <= i64::from(i32::MAX) {
        assert!(fwd_poc > prev_poc);
    }

    // Backward B-frame reordering step across or within the `2^k` boundary
    // (`cur_lsb - prev_lsb > max_poc_lsb / 2`).
    let wrapped_back_lsb = (prev_lsb + max_poc_lsb - step) % max_poc_lsb;
    let (back_msb, back_poc) =
        unwrap_poc_lsb_msb(log2_minus4, prev_msb, prev_lsb, wrapped_back_lsb, false).unwrap();
    assert_eq!(back_poc, prev_poc.wrapping_sub(step as i32));
    if step > prev_lsb {
        assert_eq!(back_msb, prev_msb.wrapping_sub(max_poc_lsb as i32));
    } else {
        assert_eq!(back_msb, prev_msb);
    }
    if i64::from(prev_poc) - i64::from(step) >= i64::from(i32::MIN) {
        assert!(back_poc < prev_poc);
    }
}

#[kani::proof]
fn verify_unwrap_h264_poc_type2_frame_num_wrap_and_monotonicity() {
    // 1. Full domain panic/overflow-freedom across `u8`/`u16`/`i32`.
    let log2_minus4: u8 = kani::any();
    let has_prev: bool = kani::any();
    let prev_fn: u16 = kani::any();
    let prev_off: i32 = kani::any();
    let cur_fn: u16 = kani::any();
    let is_idr: bool = kani::any();
    let is_ref: bool = kani::any();

    let res = unwrap_h264_poc_type2(
        log2_minus4,
        has_prev,
        prev_fn,
        prev_off,
        cur_fn,
        is_idr,
        is_ref,
    );
    if log2_minus4 > 12 {
        assert_eq!(res, None);
        return;
    }

    let (off, poc) = res.unwrap();
    let max_fn_i32: i32 = 1i32 << (log2_minus4 + 4);
    if is_idr {
        assert_eq!(off, 0);
        assert_eq!(poc, 0);
        return;
    }

    if has_prev && cur_fn < prev_fn {
        assert_eq!(off, prev_off.wrapping_add(max_fn_i32));
    } else {
        assert_eq!(off, prev_off);
    }

    // 2. Reference vs non-reference POC relationship (`non-ref == ref - 1`).
    let (_, ref_poc) = unwrap_h264_poc_type2(
        log2_minus4,
        has_prev,
        prev_fn,
        prev_off,
        cur_fn,
        false,
        true,
    )
    .unwrap();
    let (_, nonref_poc) = unwrap_h264_poc_type2(
        log2_minus4,
        has_prev,
        prev_fn,
        prev_off,
        cur_fn,
        false,
        false,
    )
    .unwrap();
    assert_eq!(nonref_poc, ref_poc.wrapping_sub(1));

    // 3. Exact `frame_num` wraparound (`max_fn - 1 -> 0`) advances
    //    `FrameNumOffset` by `max_fn` and strictly increases reference POC by +2.
    let max_fn_u32: u32 = 1u32 << (log2_minus4 + 4);
    let last_fn: u16 = (max_fn_u32 - 1) as u16;
    kani::assume(prev_off >= 0 && prev_off <= (i32::MAX / 2) - max_fn_i32 - 2);
    let (off1, poc1) =
        unwrap_h264_poc_type2(log2_minus4, true, last_fn, prev_off, last_fn, false, true).unwrap();
    let (off2, poc2) =
        unwrap_h264_poc_type2(log2_minus4, true, last_fn, off1, 0, false, true).unwrap();
    assert_eq!(off2, off1 + max_fn_i32);
    assert_eq!(poc2, poc1 + 2);
    assert!(poc2 > poc1);
}
