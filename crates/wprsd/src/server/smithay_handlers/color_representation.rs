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

//! Server-side `wp_color_representation_v1` global and double-buffered
//! per-surface alpha mode, YCbCr matrix/range, and chroma location state for
//! `wprsd`.

use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use smithay::reexports::wayland_protocols::wp::color_representation::v1::server::wp_color_representation_manager_v1;
use smithay::reexports::wayland_protocols::wp::color_representation::v1::server::wp_color_representation_manager_v1::WpColorRepresentationManagerV1;
use smithay::reexports::wayland_protocols::wp::color_representation::v1::server::wp_color_representation_surface_v1;
use smithay::reexports::wayland_protocols::wp::color_representation::v1::server::wp_color_representation_surface_v1::WpColorRepresentationSurfaceV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum;
use smithay::reexports::wayland_server::Weak;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::compositor;
use smithay::wayland::compositor::Cacheable;
use smithay::wayland::compositor::SurfaceData;
use wprs_protocol::prelude::*;
#[cfg(any(feature = "vulkan", test))]
use wprs_protocol::serialization::VideoColorSpace;

use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

#[cfg(test)]
#[path = "color_representation_tests.rs"]
mod tests;

/// Supported `wp_color_representation_surface_v1::alpha_mode` values.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum SurfaceAlphaMode {
    PremultipliedElectrical,
    PremultipliedOptical,
    Straight,
}

/// Supported `wp_color_representation_surface_v1::coefficients` values.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum SurfaceColorCoefficients {
    Identity,
    Bt709,
    Bt601,
}

/// Supported `wp_color_representation_surface_v1::range` values.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum SurfaceColorRange {
    Full,
    Limited,
}

/// Supported `wp_color_representation_surface_v1::chroma_location` values.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum SurfaceChromaLocation {
    Type0,
    Type1,
    Type2,
    Type3,
    Type4,
    Type5,
}

/// Resolved color-representation parameters for a committed `NV12` DMA-BUF
/// surface.
#[cfg(any(feature = "vulkan", test))]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct Nv12ColorRepresentation {
    pub(crate) coefficients: SurfaceColorCoefficients,
    pub(crate) range: SurfaceColorRange,
    pub(crate) chroma_location: SurfaceChromaLocation,
}

#[cfg(any(feature = "vulkan", test))]
impl Default for Nv12ColorRepresentation {
    fn default() -> Self {
        ColorRepresentationSurfaceCachedState::default().resolve_nv12()
    }
}

#[cfg(any(feature = "vulkan", test))]
impl Nv12ColorRepresentation {
    /// Returns the matching wire [`VideoColorSpace`] when the `NV12` surface is
    /// already BT.709 and can be handed directly to Vulkan Video hardware
    /// encode without color-matrix conversion, or `None` when BT.601 conversion
    /// through the compute pipeline is required.
    #[inline]
    pub(crate) const fn direct_wire_color_space(self) -> Option<VideoColorSpace> {
        match (self.coefficients, self.range) {
            (SurfaceColorCoefficients::Bt709, SurfaceColorRange::Full) => {
                Some(VideoColorSpace::Bt709Full)
            },
            (SurfaceColorCoefficients::Bt709, SurfaceColorRange::Limited) => {
                Some(VideoColorSpace::Bt709Limited)
            },
            _ => None,
        }
    }
}

/// Double-buffered `wp_color_representation_v1` state stored on a `wl_surface`.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub(crate) struct ColorRepresentationSurfaceCachedState {
    pub(crate) alpha_mode: Option<SurfaceAlphaMode>,
    pub(crate) coefficients_and_range: Option<(SurfaceColorCoefficients, SurfaceColorRange)>,
    pub(crate) chroma_location: Option<SurfaceChromaLocation>,
}

impl ColorRepresentationSurfaceCachedState {
    /// Resolves effective `NV12` coefficients, range, and chroma location using
    /// Wayland/MPEG-2 defaults (`BT.709`, `Limited`, `Type0`) when unset.
    #[cfg(any(feature = "vulkan", test))]
    #[inline]
    pub(crate) const fn resolve_nv12(self) -> Nv12ColorRepresentation {
        let (coefficients, range) = match self.coefficients_and_range {
            Some((SurfaceColorCoefficients::Bt601, range)) => {
                (SurfaceColorCoefficients::Bt601, range)
            },
            Some((SurfaceColorCoefficients::Bt709, range)) => {
                (SurfaceColorCoefficients::Bt709, range)
            },
            _ => (SurfaceColorCoefficients::Bt709, SurfaceColorRange::Limited),
        };
        let chroma_location = match self.chroma_location {
            Some(loc) => loc,
            None => SurfaceChromaLocation::Type0,
        };
        Nv12ColorRepresentation {
            coefficients,
            range,
            chroma_location,
        }
    }

    /// Returns whether committed `coefficients_and_range` is compatible with a
    /// buffer whose pixel format is YCbCr (`is_ycbcr == true`) or RGB
    /// (`is_ycbcr == false`) per `wp_color_representation_v1` `pixel_format`.
    #[inline]
    pub(crate) const fn is_compatible_with_format(self, is_ycbcr: bool) -> bool {
        match self.coefficients_and_range {
            None => true,
            Some((SurfaceColorCoefficients::Identity, _)) => !is_ycbcr,
            Some((SurfaceColorCoefficients::Bt709 | SurfaceColorCoefficients::Bt601, _)) => {
                is_ycbcr
            },
        }
    }
}

impl Cacheable for ColorRepresentationSurfaceCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        *self
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        *into = self;
    }
}

#[derive(Debug, Default)]
struct ColorRepresentationSurfaceData {
    resource: Mutex<Option<Weak<WpColorRepresentationSurfaceV1>>>,
}

/// User data stored on each live `wp_color_representation_surface_v1` resource.
#[derive(Debug)]
pub(crate) struct ColorRepresentationSurfaceUserData {
    surface: Weak<WlSurface>,
    detached: AtomicBool,
}

impl ColorRepresentationSurfaceUserData {
    fn new(surface: &WlSurface) -> Self {
        Self {
            surface: surface.downgrade(),
            detached: AtomicBool::new(false),
        }
    }

    fn detach_and_reset(&self) {
        if self.detached.swap(true, Ordering::AcqRel) {
            return;
        }
        let Ok(surface) = self.surface.upgrade() else {
            return;
        };
        compositor::with_states(&surface, |states| {
            if let Some(data) = states.data_map.get::<ColorRepresentationSurfaceData>() {
                *data.resource.lock().unwrap() = None;
            }
            *states
                .cached_state
                .get::<ColorRepresentationSurfaceCachedState>()
                .pending() = ColorRepresentationSurfaceCachedState::default();
        });
    }
}

/// Advertises `wp_color_representation_manager_v1` (v1) to remote Wayland
/// clients.
#[derive(Debug)]
pub struct ColorRepresentationManagerState {
    _global: GlobalId,
}

impl ColorRepresentationManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, WpColorRepresentationManagerV1, _>(1, ());
        Self { _global: global }
    }
}

fn map_alpha_mode(
    mode: WEnum<wp_color_representation_surface_v1::AlphaMode>,
) -> Option<SurfaceAlphaMode> {
    match mode {
        WEnum::Value(wp_color_representation_surface_v1::AlphaMode::PremultipliedElectrical) => {
            Some(SurfaceAlphaMode::PremultipliedElectrical)
        },
        WEnum::Value(wp_color_representation_surface_v1::AlphaMode::PremultipliedOptical) => {
            Some(SurfaceAlphaMode::PremultipliedOptical)
        },
        WEnum::Value(wp_color_representation_surface_v1::AlphaMode::Straight) => {
            Some(SurfaceAlphaMode::Straight)
        },
        _ => None,
    }
}

fn map_coefficients_and_range(
    coefficients: WEnum<wp_color_representation_surface_v1::Coefficients>,
    range: WEnum<wp_color_representation_surface_v1::Range>,
) -> Option<(SurfaceColorCoefficients, SurfaceColorRange)> {
    use wp_color_representation_surface_v1::Coefficients;
    use wp_color_representation_surface_v1::Range;
    match (coefficients, range) {
        (WEnum::Value(Coefficients::Identity), WEnum::Value(Range::Full)) => {
            Some((SurfaceColorCoefficients::Identity, SurfaceColorRange::Full))
        },
        (WEnum::Value(Coefficients::Bt709), WEnum::Value(Range::Limited)) => {
            Some((SurfaceColorCoefficients::Bt709, SurfaceColorRange::Limited))
        },
        (WEnum::Value(Coefficients::Bt709), WEnum::Value(Range::Full)) => {
            Some((SurfaceColorCoefficients::Bt709, SurfaceColorRange::Full))
        },
        (WEnum::Value(Coefficients::Bt601), WEnum::Value(Range::Limited)) => {
            Some((SurfaceColorCoefficients::Bt601, SurfaceColorRange::Limited))
        },
        (WEnum::Value(Coefficients::Bt601), WEnum::Value(Range::Full)) => {
            Some((SurfaceColorCoefficients::Bt601, SurfaceColorRange::Full))
        },
        _ => None,
    }
}

fn map_chroma_location(
    loc: WEnum<wp_color_representation_surface_v1::ChromaLocation>,
) -> Option<SurfaceChromaLocation> {
    use wp_color_representation_surface_v1::ChromaLocation;
    match loc {
        WEnum::Value(ChromaLocation::Type0) => Some(SurfaceChromaLocation::Type0),
        WEnum::Value(ChromaLocation::Type1) => Some(SurfaceChromaLocation::Type1),
        WEnum::Value(ChromaLocation::Type2) => Some(SurfaceChromaLocation::Type2),
        WEnum::Value(ChromaLocation::Type3) => Some(SurfaceChromaLocation::Type3),
        WEnum::Value(ChromaLocation::Type4) => Some(SurfaceChromaLocation::Type4),
        WEnum::Value(ChromaLocation::Type5) => Some(SurfaceChromaLocation::Type5),
        _ => None,
    }
}

/// Validates the committed `wp_color_representation_v1` matrix/range metadata
/// against the attached buffer's pixel-format family (`is_ycbcr`), posting
/// `wp_color_representation_surface_v1::Error::PixelFormat` and returning
/// `None` on mismatch.
pub(crate) fn validate_and_read_color_representation(
    surface_data: &SurfaceData,
    is_ycbcr: bool,
) -> Option<ColorRepresentationSurfaceCachedState> {
    let committed = *surface_data
        .cached_state
        .get::<ColorRepresentationSurfaceCachedState>()
        .current();
    if !committed.is_compatible_with_format(is_ycbcr) {
        if let Some(data) = surface_data
            .data_map
            .get::<ColorRepresentationSurfaceData>()
            && let Some(weak) = data.resource.lock().unwrap().as_ref()
            && let Ok(res) = weak.upgrade()
        {
            res.post_error(
                wp_color_representation_surface_v1::Error::PixelFormat,
                "wp_color_representation_v1 coefficients are incompatible with the attached buffer pixel format",
            );
        }
        return None;
    }
    Some(committed)
}

impl GlobalDispatch<WpColorRepresentationManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpColorRepresentationManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        use wp_color_representation_surface_v1::AlphaMode;
        use wp_color_representation_surface_v1::Coefficients;
        use wp_color_representation_surface_v1::Range;

        let manager = data_init.init(resource, ());
        for mode in [
            AlphaMode::PremultipliedElectrical,
            AlphaMode::PremultipliedOptical,
            AlphaMode::Straight,
        ] {
            manager.supported_alpha_mode(mode);
        }
        for (coeff, range) in [
            (Coefficients::Identity, Range::Full),
            (Coefficients::Bt709, Range::Limited),
            (Coefficients::Bt709, Range::Full),
            (Coefficients::Bt601, Range::Limited),
            (Coefficients::Bt601, Range::Full),
        ] {
            manager.supported_coefficients_and_ranges(coeff, range);
        }
        manager.done();
    }

    fn can_view(client: Client, _global_data: &()) -> bool {
        client.get_data::<ClientState>().is_some()
    }
}

impl Dispatch<WpColorRepresentationManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        _state: &mut Self,
        _client: &Client,
        manager: &WpColorRepresentationManagerV1,
        request: wp_color_representation_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_color_representation_manager_v1::Request::GetSurface { id, surface } => {
                let already_taken = compositor::with_states(&surface, |states| {
                    states
                        .data_map
                        .insert_if_missing_threadsafe(ColorRepresentationSurfaceData::default);
                    let data = states
                        .data_map
                        .get::<ColorRepresentationSurfaceData>()
                        .expect("inserted above");
                    data.resource
                        .lock()
                        .unwrap()
                        .as_ref()
                        .is_some_and(|weak| weak.upgrade().is_ok())
                });
                if already_taken {
                    manager.post_error(
                        wp_color_representation_manager_v1::Error::SurfaceExists,
                        "wl_surface already has a wp_color_representation_surface_v1 object attached",
                    );
                } else {
                    let res = data_init.init(id, ColorRepresentationSurfaceUserData::new(&surface));
                    compositor::with_states(&surface, |states| {
                        let data = states
                            .data_map
                            .get::<ColorRepresentationSurfaceData>()
                            .expect("inserted above");
                        *data.resource.lock().unwrap() = Some(res.downgrade());
                    });
                }
            },
            wp_color_representation_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<WpColorRepresentationSurfaceV1, ColorRepresentationSurfaceUserData>
    for WprsServerState
{
    #[instrument(skip_all, level = "debug")]
    fn request(
        _state: &mut Self,
        _client: &Client,
        obj: &WpColorRepresentationSurfaceV1,
        request: wp_color_representation_surface_v1::Request,
        data: &ColorRepresentationSurfaceUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_color_representation_surface_v1::Request::Destroy => {
                data.detach_and_reset();
            },
            wp_color_representation_surface_v1::Request::SetAlphaMode { alpha_mode } => {
                let Ok(surface) = data.surface.upgrade() else {
                    obj.post_error(
                        wp_color_representation_surface_v1::Error::Inert,
                        "wl_surface was destroyed before set_alpha_mode",
                    );
                    return;
                };
                let Some(mapped) = map_alpha_mode(alpha_mode) else {
                    obj.post_error(
                        wp_color_representation_surface_v1::Error::AlphaMode,
                        "unsupported wp_color_representation_v1 alpha_mode",
                    );
                    return;
                };
                compositor::with_states(&surface, |states| {
                    states
                        .cached_state
                        .get::<ColorRepresentationSurfaceCachedState>()
                        .pending()
                        .alpha_mode = Some(mapped);
                });
            },
            wp_color_representation_surface_v1::Request::SetCoefficientsAndRange {
                coefficients,
                range,
            } => {
                let Ok(surface) = data.surface.upgrade() else {
                    obj.post_error(
                        wp_color_representation_surface_v1::Error::Inert,
                        "wl_surface was destroyed before set_coefficients_and_range",
                    );
                    return;
                };
                let Some(mapped) = map_coefficients_and_range(coefficients, range) else {
                    obj.post_error(
                        wp_color_representation_surface_v1::Error::Coefficients,
                        "unsupported wp_color_representation_v1 coefficients/range combination",
                    );
                    return;
                };
                compositor::with_states(&surface, |states| {
                    states
                        .cached_state
                        .get::<ColorRepresentationSurfaceCachedState>()
                        .pending()
                        .coefficients_and_range = Some(mapped);
                });
            },
            wp_color_representation_surface_v1::Request::SetChromaLocation { chroma_location } => {
                let Ok(surface) = data.surface.upgrade() else {
                    obj.post_error(
                        wp_color_representation_surface_v1::Error::Inert,
                        "wl_surface was destroyed before set_chroma_location",
                    );
                    return;
                };
                let Some(mapped) = map_chroma_location(chroma_location) else {
                    obj.post_error(
                        wp_color_representation_surface_v1::Error::ChromaLocation,
                        "unsupported wp_color_representation_v1 chroma_location",
                    );
                    return;
                };
                compositor::with_states(&surface, |states| {
                    states
                        .cached_state
                        .get::<ColorRepresentationSurfaceCachedState>()
                        .pending()
                        .chroma_location = Some(mapped);
                });
            },
            _ => {},
        }
    }

    fn destroyed(
        _state: &mut Self,
        _client: BackendClientId,
        _resource: &WpColorRepresentationSurfaceV1,
        data: &ColorRepresentationSurfaceUserData,
    ) {
        data.detach_and_reset();
    }
}
