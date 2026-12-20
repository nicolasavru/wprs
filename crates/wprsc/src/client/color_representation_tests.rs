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

use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_surface_v1::Coefficients;
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_surface_v1::Range;
use wprs_protocol::serialization::VideoColorSpace;

use super::choose_host_nv12_color_representation;

#[test]
fn test_choose_host_nv12_color_representation_respects_host_capabilities() {
    // Host advertises both full and limited BT.709.
    assert_eq!(
        choose_host_nv12_color_representation(VideoColorSpace::Bt709Full, true, true),
        Some((Coefficients::Bt709, Range::Full))
    );
    assert_eq!(
        choose_host_nv12_color_representation(VideoColorSpace::Bt709Limited, true, true),
        Some((Coefficients::Bt709, Range::Limited))
    );

    // Host advertises ONLY limited BT.709: never emit unadvertised Full
    // (which would trigger fatal `Error::Coefficients`), fall back to Limited.
    assert_eq!(
        choose_host_nv12_color_representation(VideoColorSpace::Bt709Full, false, true),
        Some((Coefficients::Bt709, Range::Limited))
    );
    assert_eq!(
        choose_host_nv12_color_representation(VideoColorSpace::Bt709Limited, false, true),
        Some((Coefficients::Bt709, Range::Limited))
    );

    // Host advertises ONLY full BT.709: never emit unadvertised Limited.
    assert_eq!(
        choose_host_nv12_color_representation(VideoColorSpace::Bt709Full, true, false),
        Some((Coefficients::Bt709, Range::Full))
    );
    assert_eq!(
        choose_host_nv12_color_representation(VideoColorSpace::Bt709Limited, true, false),
        None
    );

    // Host advertises neither: skip setting color representation.
    assert_eq!(
        choose_host_nv12_color_representation(VideoColorSpace::Bt709Full, false, false),
        None
    );
    assert_eq!(
        choose_host_nv12_color_representation(VideoColorSpace::Bt709Limited, false, false),
        None
    );
}
