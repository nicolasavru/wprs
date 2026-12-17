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
fn test_map_protocol_hint_and_default_cached_state() {
    assert_eq!(
        TearingControlSurfaceCachedState::default().hint,
        PresentationHint::Vsync
    );
    assert_eq!(
        map_protocol_hint(WEnum::Value(wp_tearing_control_v1::PresentationHint::Vsync)),
        Some(PresentationHint::Vsync)
    );
    assert_eq!(
        map_protocol_hint(WEnum::Value(wp_tearing_control_v1::PresentationHint::Async)),
        Some(PresentationHint::Async)
    );
    assert_eq!(map_protocol_hint(WEnum::Unknown(99)), None);
}
