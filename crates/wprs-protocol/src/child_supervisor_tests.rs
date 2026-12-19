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

#[test]
fn poll_timeout_from_remaining_rounds_sub_ms_up_and_clamps_max() {
    assert_eq!(
        poll_timeout_from_remaining(Duration::ZERO),
        PollTimeout::ZERO
    );
    assert_eq!(
        poll_timeout_from_remaining(Duration::from_nanos(1)),
        PollTimeout::from(1u16),
    );
    assert_eq!(
        poll_timeout_from_remaining(Duration::from_micros(999)),
        PollTimeout::from(1u16),
    );
    assert_eq!(
        poll_timeout_from_remaining(Duration::from_millis(1)),
        PollTimeout::from(1u16),
    );
    assert_eq!(
        poll_timeout_from_remaining(Duration::from_nanos(1_000_001)),
        PollTimeout::from(2u16),
    );
    assert_eq!(
        poll_timeout_from_remaining(Duration::from_secs(2)),
        PollTimeout::from(2_000u16),
    );
    assert_eq!(poll_timeout_from_remaining(Duration::MAX), PollTimeout::MAX);
}
