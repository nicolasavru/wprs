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

//! Kani bounded model-checking proofs for `SerialMap` `u32::MAX -> 0`
//! wraparound pruning arithmetic.

use super::SerialMap;

#[kani::proof]
fn verify_serial_map_wraparound_pruning_arithmetic() {
    let last_serial: u32 = kani::any();
    let age: u32 = kani::any();
    let key = last_serial.wrapping_sub(age);

    // Exact pruning predicate from `SerialMap::prune`:
    // `self.last_serial.wrapping_sub(k) < Self::PRUNE_AGE`.
    let retained = last_serial.wrapping_sub(key) < SerialMap::PRUNE_AGE;

    if age < SerialMap::PRUNE_AGE {
        assert!(retained);
    } else {
        assert!(!retained);
    }

    // Explicitly verify wraparound across `u32::MAX -> 0`: advancing by
    // `delta <= PRUNE_AGE - 1` from any `start` retains `start`, while
    // advancing by `PRUNE_AGE..=PRUNE_THRESHOLD` evicts `start`.
    let start: u32 = kani::any();
    let delta: u32 = kani::any();
    kani::assume(delta <= SerialMap::PRUNE_THRESHOLD as u32);
    let after = start.wrapping_add(delta);
    assert_eq!(
        after.wrapping_sub(start) < SerialMap::PRUNE_AGE,
        delta < SerialMap::PRUNE_AGE
    );
}
