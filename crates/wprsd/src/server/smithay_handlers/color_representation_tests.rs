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

use smithay::reexports::wayland_protocols::wp::color_representation::v1::server::wp_color_representation_surface_v1::AlphaMode;
use smithay::reexports::wayland_protocols::wp::color_representation::v1::server::wp_color_representation_surface_v1::ChromaLocation;
use smithay::reexports::wayland_protocols::wp::color_representation::v1::server::wp_color_representation_surface_v1::Coefficients;
use smithay::reexports::wayland_protocols::wp::color_representation::v1::server::wp_color_representation_surface_v1::Range;
use smithay::reexports::wayland_server::WEnum;
use wprs_protocol::serialization::VideoColorSpace;

use crate::server::smithay_handlers::color_representation::ColorRepresentationSurfaceCachedState;
use crate::server::smithay_handlers::color_representation::Nv12ColorRepresentation;
use crate::server::smithay_handlers::color_representation::SurfaceAlphaMode;
use crate::server::smithay_handlers::color_representation::SurfaceChromaLocation;
use crate::server::smithay_handlers::color_representation::SurfaceColorCoefficients;
use crate::server::smithay_handlers::color_representation::SurfaceColorRange;
use crate::server::smithay_handlers::color_representation::map_alpha_mode;
use crate::server::smithay_handlers::color_representation::map_chroma_location;
use crate::server::smithay_handlers::color_representation::map_coefficients_and_range;

#[test]
fn test_color_representation_mapping_and_format_compatibility() {
    assert_eq!(
        map_alpha_mode(WEnum::Value(AlphaMode::PremultipliedElectrical)),
        Some(SurfaceAlphaMode::PremultipliedElectrical)
    );
    assert_eq!(
        map_alpha_mode(WEnum::Value(AlphaMode::PremultipliedOptical)),
        Some(SurfaceAlphaMode::PremultipliedOptical)
    );
    assert_eq!(
        map_alpha_mode(WEnum::Value(AlphaMode::Straight)),
        Some(SurfaceAlphaMode::Straight)
    );
    assert_eq!(map_alpha_mode(WEnum::Unknown(99)), None);

    assert_eq!(
        map_coefficients_and_range(
            WEnum::Value(Coefficients::Identity),
            WEnum::Value(Range::Full)
        ),
        Some((SurfaceColorCoefficients::Identity, SurfaceColorRange::Full))
    );
    assert_eq!(
        map_coefficients_and_range(
            WEnum::Value(Coefficients::Identity),
            WEnum::Value(Range::Limited)
        ),
        None
    );
    assert_eq!(
        map_coefficients_and_range(
            WEnum::Value(Coefficients::Bt709),
            WEnum::Value(Range::Limited)
        ),
        Some((SurfaceColorCoefficients::Bt709, SurfaceColorRange::Limited))
    );
    assert_eq!(
        map_coefficients_and_range(WEnum::Value(Coefficients::Bt709), WEnum::Value(Range::Full)),
        Some((SurfaceColorCoefficients::Bt709, SurfaceColorRange::Full))
    );
    assert_eq!(
        map_coefficients_and_range(
            WEnum::Value(Coefficients::Bt601),
            WEnum::Value(Range::Limited)
        ),
        Some((SurfaceColorCoefficients::Bt601, SurfaceColorRange::Limited))
    );
    assert_eq!(
        map_coefficients_and_range(WEnum::Value(Coefficients::Bt601), WEnum::Value(Range::Full)),
        Some((SurfaceColorCoefficients::Bt601, SurfaceColorRange::Full))
    );
    assert_eq!(
        map_coefficients_and_range(
            WEnum::Value(Coefficients::Bt2020),
            WEnum::Value(Range::Limited)
        ),
        None
    );

    assert_eq!(
        map_chroma_location(WEnum::Value(ChromaLocation::Type0)),
        Some(SurfaceChromaLocation::Type0)
    );
    assert_eq!(
        map_chroma_location(WEnum::Value(ChromaLocation::Type1)),
        Some(SurfaceChromaLocation::Type1)
    );
    assert_eq!(map_chroma_location(WEnum::Unknown(77)), None);

    // Format compatibility & NV12 default/explicit resolution.
    let unset = ColorRepresentationSurfaceCachedState::default();
    assert!(unset.is_compatible_with_format(false));
    assert!(unset.is_compatible_with_format(true));
    assert_eq!(
        unset.resolve_nv12(),
        Nv12ColorRepresentation {
            coefficients: SurfaceColorCoefficients::Bt709,
            range: SurfaceColorRange::Limited,
            chroma_location: SurfaceChromaLocation::Type0,
        }
    );
    assert_eq!(
        unset.resolve_nv12().direct_wire_color_space(),
        Some(VideoColorSpace::Bt709Limited)
    );

    let rgb_only = ColorRepresentationSurfaceCachedState {
        coefficients_and_range: Some((SurfaceColorCoefficients::Identity, SurfaceColorRange::Full)),
        ..Default::default()
    };
    assert!(rgb_only.is_compatible_with_format(false));
    assert!(!rgb_only.is_compatible_with_format(true));

    let nv12_full = ColorRepresentationSurfaceCachedState {
        coefficients_and_range: Some((SurfaceColorCoefficients::Bt709, SurfaceColorRange::Full)),
        chroma_location: Some(SurfaceChromaLocation::Type1),
        ..Default::default()
    };
    assert!(!nv12_full.is_compatible_with_format(false));
    assert!(nv12_full.is_compatible_with_format(true));
    assert_eq!(
        nv12_full.resolve_nv12().direct_wire_color_space(),
        Some(VideoColorSpace::Bt709Full)
    );

    let nv12_bt601 = ColorRepresentationSurfaceCachedState {
        coefficients_and_range: Some((SurfaceColorCoefficients::Bt601, SurfaceColorRange::Limited)),
        ..Default::default()
    };
    assert!(nv12_bt601.is_compatible_with_format(true));
    assert_eq!(nv12_bt601.resolve_nv12().direct_wire_color_space(), None);
}
