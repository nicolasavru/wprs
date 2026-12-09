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

use super::*;

/// Helper: extract 16 bytes from a NEON register.
fn to_array(v: uint8x16_t) -> [u8; 16] {
    let mut out = [0u8; 16];
    // SAFETY: vst1q_u8 writes 16 bytes to a 16-byte array.
    unsafe { vst1q_u8(out.as_mut_ptr(), v) };
    out
}

/// Helper: load 16 bytes into a NEON register.
fn from_array(a: &[u8; 16]) -> uint8x16_t {
    // SAFETY: vld1q_u8 reads 16 bytes from a 16-byte array.
    unsafe { vld1q_u8(a.as_ptr()) }
}

#[test]
fn test_running_difference_16() {
    let input: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    // SAFETY: register broadcast; see module doc on #[target_feature].
    let zero = unsafe { vdupq_n_u8(0) };
    let (result, carry) = running_difference_16(from_array(&input), zero);
    assert_eq!(
        to_array(result),
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    );
    assert_eq!(to_array(carry), [15; 16]);
}

#[test]
fn test_running_difference_16_with_carry() {
    let input: [u8; 16] = [
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    ];
    // SAFETY: register broadcast; see module doc on #[target_feature].
    let carry_in = unsafe { vdupq_n_u8(9) };
    let (result, carry) = running_difference_16(from_array(&input), carry_in);
    assert_eq!(
        to_array(result),
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    );
    assert_eq!(to_array(carry), [25; 16]);
}

#[test]
fn test_prefix_sum_16() {
    let input: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let result = prefix_sum_16(from_array(&input));
    // Inclusive prefix sum: [0, 0+1, 0+1+2, ...] = [0, 1, 3, 6, 10, 15, 21, 28, ...]
    assert_eq!(
        to_array(result),
        [0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120]
    );
}

#[test]
fn test_prefix_sum_roundtrip() {
    // prefix_sum is left inverse of running_difference.
    let input: [u8; 16] = [
        42, 17, 255, 0, 1, 128, 99, 200, 3, 7, 11, 13, 50, 60, 70, 80,
    ];
    // SAFETY: register broadcast; see module doc on #[target_feature].
    let zero = unsafe { vdupq_n_u8(0) };
    let (diff, carry) = running_difference_16(from_array(&input), zero);
    let recovered = prefix_sum_16(diff);
    assert_eq!(to_array(recovered), input);
    assert_eq!(to_array(carry), [80; 16]);
}

#[test]
fn test_accumulate_16() {
    let block: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    // SAFETY: register broadcast; see module doc on #[target_feature].
    let carry = unsafe { vdupq_n_u8(100) };
    let (result, new_carry) = accumulate_16(from_array(&block), carry);
    // Each element += 100.
    assert_eq!(
        to_array(result),
        [
            101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116
        ]
    );
    // New carry = old carry + last element of block = 100 + 16 = 116.
    assert_eq!(to_array(new_carry), [116; 16]);
}
