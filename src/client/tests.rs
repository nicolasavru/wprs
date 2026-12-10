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
fn test_capabilities_latch_single_assignment() {
    let latch = CapabilitiesLatch::default();
    assert_eq!(latch.get(Duration::ZERO), None);

    latch.set(Capabilities { xwayland: true }).unwrap();
    assert_eq!(
        latch.get(Duration::ZERO),
        Some(Capabilities { xwayland: true })
    );

    assert!(latch.set(Capabilities { xwayland: false }).is_err());
    assert_eq!(
        latch.get(Duration::ZERO),
        Some(Capabilities { xwayland: true })
    );
}
