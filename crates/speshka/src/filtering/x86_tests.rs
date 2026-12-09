// Copyright 2024 Google LLC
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

#[test]
#[cfg_attr(miri, ignore)]
fn test_prefix_sum() {
    let input = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31,
    ];
    let mut output = [0; 32];
    unsafe {
        store_m256i(
            (&mut output[..]).try_into().unwrap(),
            prefix_sum(
                load_m256i((&input[..]).try_into().unwrap()),
                _mm_setzero_si128(),
            )
            .0,
        );
    }
    let expected = [
        0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 136, 153, 171, 190, 210, 231,
        253, 20, 44, 69, 95, 122, 150, 179, 209, 240,
    ];
    assert_eq!(output, expected);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_running_difference() {
    let input = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31,
    ];
    let mut output = [0; 32];
    store_m256i(
        (&mut output[..]).try_into().unwrap(),
        running_difference_32(load_m256i((&input[..]).try_into().unwrap()), 0).0,
    );
    let expected = [
        0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1,
    ];
    assert_eq!(output, expected);
}
