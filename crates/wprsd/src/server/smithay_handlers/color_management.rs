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

//! Server-side `wp_color_management_v1` (v1..=v3) parametric and Windows HDR
//! (`windows_scrgb`, `windows_bt2100`) passthrough for `wprsd` (`CM4`).
//!
//! Intentionally omits raw ICC v2/v4 profile FDs and 3D LUT baking; clients
//! receive the intersection of `wprsd`'s supported parametric/Windows features
//! and the connected host compositor's advertised `ColorManagerHostCaps`.

use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use smithay::reexports::calloop::LoopHandle;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_management_output_v1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_management_output_v1::WpColorManagementOutputV1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_management_surface_feedback_v1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_management_surface_feedback_v1::WpColorManagementSurfaceFeedbackV1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_management_surface_v1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_management_surface_v1::WpColorManagementSurfaceV1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_manager_v1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_color_manager_v1::WpColorManagerV1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_creator_icc_v1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_creator_icc_v1::WpImageDescriptionCreatorIccV1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_creator_params_v1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_creator_params_v1::WpImageDescriptionCreatorParamsV1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_info_v1::WpImageDescriptionInfoV1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_reference_v1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_reference_v1::WpImageDescriptionReferenceV1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_v1;
use smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_v1::WpImageDescriptionV1;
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
use wprs_protocol::serialization::wayland::COLOR_FEATURE_EXTENDED_TARGET_VOLUME;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_PARAMETRIC;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_SET_LUMINANCES;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_SET_MASTERING_DISPLAY_PRIMARIES;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_SET_PRIMARIES;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_SET_TF_POWER;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_WINDOWS_BT2100;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_WINDOWS_SCRGB;
use wprs_protocol::serialization::wayland::ColorLuminances;
use wprs_protocol::serialization::wayland::ColorManagerHostCaps;
use wprs_protocol::serialization::wayland::ColorMasteringLuminance;
use wprs_protocol::serialization::wayland::ColorPrimariesNamed;
use wprs_protocol::serialization::wayland::ColorPrimariesSpec;
use wprs_protocol::serialization::wayland::ColorRenderIntent;
use wprs_protocol::serialization::wayland::ColorTransferFunctionNamed;
use wprs_protocol::serialization::wayland::ColorTransferFunctionSpec;
use wprs_protocol::serialization::wayland::ParametricImageDescription;
use wprs_protocol::serialization::wayland::SurfaceColorDescription;
use wprs_protocol::serialization::wayland::validate_color_luminances;
use wprs_protocol::serialization::wayland::validate_mastering_luminance;
use wprs_protocol::serialization::wayland::validate_tf_power;

use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

#[cfg(test)]
#[path = "color_management_tests.rs"]
mod tests;

const MAX_COLOR_MANAGER_VERSION: u32 = 3;

fn to_wl_render_intent(intent: ColorRenderIntent) -> wp_color_manager_v1::RenderIntent {
    match intent {
        ColorRenderIntent::Perceptual => wp_color_manager_v1::RenderIntent::Perceptual,
        ColorRenderIntent::Relative => wp_color_manager_v1::RenderIntent::Relative,
        ColorRenderIntent::Saturation => wp_color_manager_v1::RenderIntent::Saturation,
        ColorRenderIntent::Absolute => wp_color_manager_v1::RenderIntent::Absolute,
        ColorRenderIntent::RelativeBpc => wp_color_manager_v1::RenderIntent::RelativeBpc,
        ColorRenderIntent::AbsoluteNoAdaptation => {
            wp_color_manager_v1::RenderIntent::AbsoluteNoAdaptation
        },
    }
}

fn from_wl_render_intent(
    intent: WEnum<wp_color_manager_v1::RenderIntent>,
) -> Option<ColorRenderIntent> {
    match intent {
        WEnum::Value(v) => ColorRenderIntent::from_protocol_u32(v as u32),
        WEnum::Unknown(_) => None,
    }
}

fn to_wl_primaries(p: ColorPrimariesNamed) -> wp_color_manager_v1::Primaries {
    match p {
        ColorPrimariesNamed::Srgb => wp_color_manager_v1::Primaries::Srgb,
        ColorPrimariesNamed::PalM => wp_color_manager_v1::Primaries::PalM,
        ColorPrimariesNamed::Pal => wp_color_manager_v1::Primaries::Pal,
        ColorPrimariesNamed::Ntsc => wp_color_manager_v1::Primaries::Ntsc,
        ColorPrimariesNamed::GenericFilm => wp_color_manager_v1::Primaries::GenericFilm,
        ColorPrimariesNamed::Bt2020 => wp_color_manager_v1::Primaries::Bt2020,
        ColorPrimariesNamed::Cie1931Xyz => wp_color_manager_v1::Primaries::Cie1931Xyz,
        ColorPrimariesNamed::DciP3 => wp_color_manager_v1::Primaries::DciP3,
        ColorPrimariesNamed::DisplayP3 => wp_color_manager_v1::Primaries::DisplayP3,
        ColorPrimariesNamed::AdobeRgb => wp_color_manager_v1::Primaries::AdobeRgb,
    }
}

fn from_wl_primaries(p: WEnum<wp_color_manager_v1::Primaries>) -> Option<ColorPrimariesNamed> {
    match p {
        WEnum::Value(v) => ColorPrimariesNamed::from_protocol_u32(v as u32),
        WEnum::Unknown(_) => None,
    }
}

fn to_wl_tf(tf: ColorTransferFunctionNamed) -> wp_color_manager_v1::TransferFunction {
    match tf {
        ColorTransferFunctionNamed::Bt1886 => wp_color_manager_v1::TransferFunction::Bt1886,
        ColorTransferFunctionNamed::Gamma22 => wp_color_manager_v1::TransferFunction::Gamma22,
        ColorTransferFunctionNamed::Gamma28 => wp_color_manager_v1::TransferFunction::Gamma28,
        ColorTransferFunctionNamed::St240 => wp_color_manager_v1::TransferFunction::St240,
        ColorTransferFunctionNamed::ExtLinear => wp_color_manager_v1::TransferFunction::ExtLinear,
        ColorTransferFunctionNamed::Log100 => wp_color_manager_v1::TransferFunction::Log100,
        ColorTransferFunctionNamed::Log316 => wp_color_manager_v1::TransferFunction::Log316,
        ColorTransferFunctionNamed::XvYcc => wp_color_manager_v1::TransferFunction::Xvycc,
        ColorTransferFunctionNamed::Srgb => wp_color_manager_v1::TransferFunction::Srgb,
        ColorTransferFunctionNamed::ExtSrgb => wp_color_manager_v1::TransferFunction::ExtSrgb,
        ColorTransferFunctionNamed::St2084Pq => wp_color_manager_v1::TransferFunction::St2084Pq,
        ColorTransferFunctionNamed::St428 => wp_color_manager_v1::TransferFunction::St428,
        ColorTransferFunctionNamed::Hlg => wp_color_manager_v1::TransferFunction::Hlg,
        ColorTransferFunctionNamed::CompoundPower24 => {
            wp_color_manager_v1::TransferFunction::CompoundPower24
        },
    }
}

fn from_wl_tf(
    tf: WEnum<wp_color_manager_v1::TransferFunction>,
) -> Option<ColorTransferFunctionNamed> {
    match tf {
        WEnum::Value(v) => ColorTransferFunctionNamed::from_protocol_u32(v as u32),
        WEnum::Unknown(_) => None,
    }
}

fn emit_ready(desc: &WpImageDescriptionV1, identity: u64) {
    if desc.version() >= 2 {
        desc.ready2((identity >> 32) as u32, identity as u32);
    } else {
        desc.ready((identity as u32).max(1));
    }
}

fn emit_preferred_changed(fb: &WpColorManagementSurfaceFeedbackV1, identity: u64) {
    if fb.version() >= 2 {
        fb.preferred_changed2((identity >> 32) as u32, identity as u32);
    } else {
        fb.preferred_changed((identity as u32).max(1));
    }
}

fn emit_image_description_info(info: &WpImageDescriptionInfoV1, desc: &ParametricImageDescription) {
    match *desc {
        ParametricImageDescription::WindowsScRgb => {
            info.primaries_named(wp_color_manager_v1::Primaries::Srgb);
            info.tf_named(wp_color_manager_v1::TransferFunction::ExtLinear);
            info.luminances(0, 10_000, 80);
        },
        ParametricImageDescription::WindowsBt2100 => {
            info.primaries_named(wp_color_manager_v1::Primaries::Bt2020);
            info.tf_named(wp_color_manager_v1::TransferFunction::St2084Pq);
            info.luminances(0, 10_000, 203);
        },
        ParametricImageDescription::Parametric {
            primaries,
            transfer_function,
            luminances,
            mastering_primaries,
            mastering_luminance,
            max_cll,
            max_fall,
        } => {
            match primaries {
                ColorPrimariesSpec::Named(p) => info.primaries_named(to_wl_primaries(p)),
                ColorPrimariesSpec::Custom([rx, ry, gx, gy, bx, by, wx, wy]) => {
                    info.primaries(rx, ry, gx, gy, bx, by, wx, wy);
                },
            }
            match transfer_function {
                ColorTransferFunctionSpec::Named(tf) => {
                    let wire_tf = if tf == ColorTransferFunctionNamed::CompoundPower24
                        && info.version() < 2
                    {
                        wp_color_manager_v1::TransferFunction::Srgb
                    } else {
                        to_wl_tf(tf)
                    };
                    info.tf_named(wire_tf);
                },
                ColorTransferFunctionSpec::Power(eexp) => info.tf_power(eexp),
            }
            if let Some(lum) = luminances {
                info.luminances(lum.min_lum, lum.max_lum, lum.reference_lum);
            }
            if let Some([rx, ry, gx, gy, bx, by, wx, wy]) = mastering_primaries {
                info.target_primaries(rx, ry, gx, gy, bx, by, wx, wy);
            }
            if let Some(ml) = mastering_luminance {
                info.target_luminance(ml.min_lum, ml.max_lum);
            }
            if let Some(cll) = max_cll {
                info.target_max_cll(cll);
            }
            if let Some(fall) = max_fall {
                info.target_max_fall(fall);
            }
        },
    }
    info.done();
}

/// Double-buffered `wp_color_management_v1` state stored on each `wl_surface`.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub(crate) struct ColorManagementSurfaceCachedState {
    pub(crate) color_description: Option<SurfaceColorDescription>,
}

impl Cacheable for ColorManagementSurfaceCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        *self
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        *into = self;
    }
}

#[derive(Debug, Default)]
struct ColorManagementSurfaceSlot {
    resource: Mutex<Option<Weak<WpColorManagementSurfaceV1>>>,
}

/// User data stored on each bound `wp_color_manager_v1` resource, pinning the
/// exact capability snapshot advertised to that client at bind time.
#[derive(Debug, Copy, Clone)]
pub(crate) struct ColorManagerBindData {
    caps: ColorManagerHostCaps,
}

/// User data stored on each live `wp_color_management_surface_v1` resource.
#[derive(Debug)]
pub(crate) struct ColorManagementSurfaceUserData {
    surface: Weak<WlSurface>,
    advertised_intents: u32,
    detached: AtomicBool,
}

impl ColorManagementSurfaceUserData {
    fn new(surface: &WlSurface, advertised_intents: u32) -> Self {
        Self {
            surface: surface.downgrade(),
            advertised_intents,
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
            if let Some(slot) = states.data_map.get::<ColorManagementSurfaceSlot>() {
                *slot.resource.lock().unwrap() = None;
            }
            *states
                .cached_state
                .get::<ColorManagementSurfaceCachedState>()
                .pending() = ColorManagementSurfaceCachedState::default();
        });
    }
}

/// User data stored on each live `wp_color_management_surface_feedback_v1`.
#[derive(Debug)]
pub(crate) struct ColorManagementFeedbackUserData {
    surface: Weak<WlSurface>,
}

#[derive(Debug, Default)]
struct ParametricCreatorBuilder {
    primaries: Option<ColorPrimariesSpec>,
    transfer_function: Option<ColorTransferFunctionSpec>,
    luminances: Option<ColorLuminances>,
    mastering_primaries: Option<[i32; 8]>,
    mastering_luminance: Option<ColorMasteringLuminance>,
    max_cll: Option<u32>,
    max_fall: Option<u32>,
}

/// User data stored on each live `wp_image_description_creator_params_v1`.
#[derive(Debug)]
pub(crate) struct ParametricCreatorUserData {
    caps: ColorManagerHostCaps,
    builder: Mutex<ParametricCreatorBuilder>,
}

/// User data stored on each live `wp_image_description_v1`.
#[derive(Debug, Copy, Clone)]
pub(crate) struct ImageDescriptionUserData {
    /// `Some(desc)` when `ready`/`ready2` was sent; `None` when `failed` was sent.
    ready_description: Option<ParametricImageDescription>,
}

/// User data stored on each `wp_image_description_reference_v1` (v2+).
#[derive(Debug, Copy, Clone)]
pub(crate) struct ImageDescriptionReferenceUserData {
    description: Option<ParametricImageDescription>,
}

/// Reads the committed `SurfaceColorDescription` from `surface_data`.
pub(crate) fn read_committed_color_description(
    surface_data: &SurfaceData,
) -> Option<SurfaceColorDescription> {
    surface_data
        .cached_state
        .get::<ColorManagementSurfaceCachedState>()
        .current()
        .color_description
}

/// Manages `wprsd`'s capability-gated `wp_color_manager_v1` (v1..=v3) global,
/// host capability intersection, and live output/feedback listeners.
#[derive(Debug)]
pub struct ColorManagementState {
    global: Option<GlobalId>,
    effective_caps: ColorManagerHostCaps,
    preferred_identity: u64,
    next_identity: u64,
    outputs: Vec<Weak<WpColorManagementOutputV1>>,
    feedbacks: Vec<Weak<WpColorManagementSurfaceFeedbackV1>>,
    pending_infos: Vec<(WpImageDescriptionInfoV1, ParametricImageDescription)>,
}

impl Default for ColorManagementState {
    fn default() -> Self {
        Self {
            global: None,
            effective_caps: ColorManagerHostCaps::server_supported(),
            preferred_identity: 1,
            next_identity: 2,
            outputs: Vec::new(),
            feedbacks: Vec::new(),
            pending_infos: Vec::new(),
        }
    }
}

impl ColorManagementState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn ensure_global(&mut self, dh: &DisplayHandle) -> bool {
        if self.global.is_some() {
            return false;
        }
        let id =
            dh.create_global::<WprsServerState, WpColorManagerV1, _>(MAX_COLOR_MANAGER_VERSION, ());
        self.global = Some(id);
        true
    }

    pub fn take_global(&mut self) -> Option<GlobalId> {
        self.global.take()
    }

    pub fn effective_caps(&self) -> ColorManagerHostCaps {
        self.effective_caps
    }

    fn alloc_identity(&mut self) -> u64 {
        let id = self.next_identity;
        self.next_identity = self.next_identity.wrapping_add(1).max(1);
        id
    }

    /// Updates intersected host color-management capabilities and notifies
    /// bound output and surface-feedback objects when the preferred description
    /// changes.
    pub fn update_host_caps(&mut self, dh: &mut DisplayHandle, raw_caps: ColorManagerHostCaps) {
        let intersected = raw_caps.intersect(ColorManagerHostCaps::server_supported());
        let next_caps = if intersected.is_usable() {
            intersected
        } else {
            ColorManagerHostCaps::server_supported()
        };
        let pref_changed =
            self.effective_caps.preferred_description != next_caps.preferred_description;
        self.effective_caps = next_caps;
        if pref_changed {
            self.preferred_identity = self.alloc_identity();
            let pref_id = self.preferred_identity;
            self.outputs.retain(|weak| {
                if let Ok(out) = weak.upgrade() {
                    out.image_description_changed();
                    true
                } else {
                    false
                }
            });
            self.feedbacks.retain(|weak| {
                if let Ok(fb) = weak.upgrade() {
                    emit_preferred_changed(&fb, pref_id);
                    true
                } else {
                    false
                }
            });
            dh.flush_clients().log_and_ignore(loc!());
        }
    }

    fn preferred_description(&self) -> ParametricImageDescription {
        self.effective_caps
            .preferred_description
            .unwrap_or_else(ParametricImageDescription::srgb_default)
    }

    /// Defers emitting `wp_image_description_info_v1` events (which end with
    /// destructor event `done`) to the next calloop idle pass. Emitting a
    /// destructor event synchronously inside `GetInformation` removes the
    /// newly created object from `wayland-backend`'s object map before
    /// `common_poll` finishes attaching its `child_data`.
    pub(crate) fn queue_info_emission(
        &mut self,
        lh: &LoopHandle<'static, WprsServerState>,
        info: WpImageDescriptionInfoV1,
        desc: ParametricImageDescription,
    ) {
        let needs_idle = self.pending_infos.is_empty();
        self.pending_infos.push((info, desc));
        if needs_idle {
            lh.insert_idle(|state| {
                state
                    .color_management_state
                    .flush_pending_infos(&mut state.dh);
            });
        }
    }

    pub(crate) fn flush_pending_infos(&mut self, dh: &mut DisplayHandle) {
        if self.pending_infos.is_empty() {
            return;
        }
        for (info, desc) in self.pending_infos.drain(..) {
            if info.is_alive() {
                emit_image_description_info(&info, &desc);
            }
        }
        dh.flush_clients().log_and_ignore(loc!());
    }
}

fn filter_caps_for_version(caps: ColorManagerHostCaps, version: u32) -> ColorManagerHostCaps {
    let mut out = caps.sanitize();
    if version < 3 {
        out.supported_features &= !COLOR_FEATURE_WINDOWS_BT2100;
    }
    if version < 2 {
        out.supported_intents &= !ColorRenderIntent::AbsoluteNoAdaptation.bit();
        out.supported_tfs &= !ColorTransferFunctionNamed::CompoundPower24.bit();
    }
    out
}

impl GlobalDispatch<WpColorManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpColorManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let base_caps = state.color_management_state.effective_caps();
        let manager = data_init.init(resource, ColorManagerBindData { caps: base_caps });
        let caps = filter_caps_for_version(base_caps, manager.version());

        for intent in [
            ColorRenderIntent::Perceptual,
            ColorRenderIntent::Relative,
            ColorRenderIntent::Saturation,
            ColorRenderIntent::Absolute,
            ColorRenderIntent::RelativeBpc,
            ColorRenderIntent::AbsoluteNoAdaptation,
        ] {
            if (caps.supported_intents & intent.bit()) != 0 {
                manager.supported_intent(to_wl_render_intent(intent));
            }
        }

        for (bit, feature) in [
            (
                COLOR_FEATURE_PARAMETRIC,
                wp_color_manager_v1::Feature::Parametric,
            ),
            (
                COLOR_FEATURE_SET_PRIMARIES,
                wp_color_manager_v1::Feature::SetPrimaries,
            ),
            (
                COLOR_FEATURE_SET_TF_POWER,
                wp_color_manager_v1::Feature::SetTfPower,
            ),
            (
                COLOR_FEATURE_SET_LUMINANCES,
                wp_color_manager_v1::Feature::SetLuminances,
            ),
            (
                COLOR_FEATURE_SET_MASTERING_DISPLAY_PRIMARIES,
                wp_color_manager_v1::Feature::SetMasteringDisplayPrimaries,
            ),
            (
                COLOR_FEATURE_EXTENDED_TARGET_VOLUME,
                wp_color_manager_v1::Feature::ExtendedTargetVolume,
            ),
            (
                COLOR_FEATURE_WINDOWS_SCRGB,
                wp_color_manager_v1::Feature::WindowsScrgb,
            ),
            (
                COLOR_FEATURE_WINDOWS_BT2100,
                wp_color_manager_v1::Feature::WindowsBt2100,
            ),
        ] {
            if (caps.supported_features & bit) != 0 {
                manager.supported_feature(feature);
            }
        }

        for tf in [
            ColorTransferFunctionNamed::Bt1886,
            ColorTransferFunctionNamed::Gamma22,
            ColorTransferFunctionNamed::Gamma28,
            ColorTransferFunctionNamed::St240,
            ColorTransferFunctionNamed::ExtLinear,
            ColorTransferFunctionNamed::Log100,
            ColorTransferFunctionNamed::Log316,
            ColorTransferFunctionNamed::XvYcc,
            ColorTransferFunctionNamed::Srgb,
            ColorTransferFunctionNamed::ExtSrgb,
            ColorTransferFunctionNamed::St2084Pq,
            ColorTransferFunctionNamed::St428,
            ColorTransferFunctionNamed::Hlg,
            ColorTransferFunctionNamed::CompoundPower24,
        ] {
            if (caps.supported_tfs & tf.bit()) != 0 {
                manager.supported_tf_named(to_wl_tf(tf));
            }
        }

        for p in [
            ColorPrimariesNamed::Srgb,
            ColorPrimariesNamed::PalM,
            ColorPrimariesNamed::Pal,
            ColorPrimariesNamed::Ntsc,
            ColorPrimariesNamed::GenericFilm,
            ColorPrimariesNamed::Bt2020,
            ColorPrimariesNamed::Cie1931Xyz,
            ColorPrimariesNamed::DciP3,
            ColorPrimariesNamed::DisplayP3,
            ColorPrimariesNamed::AdobeRgb,
        ] {
            if (caps.supported_primaries & p.bit()) != 0 {
                manager.supported_primaries_named(to_wl_primaries(p));
            }
        }

        manager.done();
    }

    fn can_view(client: Client, _global_data: &()) -> bool {
        client.get_data::<ClientState>().is_some()
    }
}

impl Dispatch<WpColorManagerV1, ColorManagerBindData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        manager: &WpColorManagerV1,
        request: wp_color_manager_v1::Request,
        data: &ColorManagerBindData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let bind_caps = filter_caps_for_version(data.caps, manager.version());
        match request {
            wp_color_manager_v1::Request::Destroy => {},
            wp_color_manager_v1::Request::GetOutput { id, .. } => {
                let out = data_init.init(id, ());
                state.color_management_state.outputs.push(out.downgrade());
            },
            wp_color_manager_v1::Request::GetSurface { id, surface } => {
                let already_exists = compositor::with_states(&surface, |states| {
                    states
                        .data_map
                        .insert_if_missing_threadsafe(ColorManagementSurfaceSlot::default);
                    let slot = states
                        .data_map
                        .get::<ColorManagementSurfaceSlot>()
                        .expect("inserted above");
                    slot.resource
                        .lock()
                        .unwrap()
                        .as_ref()
                        .is_some_and(|weak| weak.upgrade().is_ok())
                });
                if already_exists {
                    manager.post_error(
                        wp_color_manager_v1::Error::SurfaceExists,
                        "wl_surface already has a wp_color_management_surface_v1 object attached",
                    );
                } else {
                    let res = data_init.init(
                        id,
                        ColorManagementSurfaceUserData::new(&surface, bind_caps.supported_intents),
                    );
                    compositor::with_states(&surface, |states| {
                        let slot = states
                            .data_map
                            .get::<ColorManagementSurfaceSlot>()
                            .expect("inserted above");
                        *slot.resource.lock().unwrap() = Some(res.downgrade());
                    });
                }
            },
            wp_color_manager_v1::Request::GetSurfaceFeedback { id, surface } => {
                let fb = data_init.init(
                    id,
                    ColorManagementFeedbackUserData {
                        surface: surface.downgrade(),
                    },
                );
                state.color_management_state.feedbacks.push(fb.downgrade());
            },
            wp_color_manager_v1::Request::CreateIccCreator { .. } => {
                manager.post_error(
                    wp_color_manager_v1::Error::UnsupportedFeature,
                    "ICC v2/v4 image descriptions are not supported",
                );
            },
            wp_color_manager_v1::Request::CreateParametricCreator { obj } => {
                if (bind_caps.supported_features & COLOR_FEATURE_PARAMETRIC) == 0 {
                    manager.post_error(
                        wp_color_manager_v1::Error::UnsupportedFeature,
                        "Parametric image descriptions are not supported",
                    );
                    return;
                }
                data_init.init(
                    obj,
                    ParametricCreatorUserData {
                        caps: bind_caps,
                        builder: Mutex::new(ParametricCreatorBuilder::default()),
                    },
                );
            },
            wp_color_manager_v1::Request::CreateWindowsScrgb { image_description } => {
                if (bind_caps.supported_features & COLOR_FEATURE_WINDOWS_SCRGB) == 0 {
                    manager.post_error(
                        wp_color_manager_v1::Error::UnsupportedFeature,
                        "windows_scrgb image descriptions are not supported",
                    );
                    return;
                }
                let id = state.color_management_state.alloc_identity();
                let desc = data_init.init(
                    image_description,
                    ImageDescriptionUserData {
                        ready_description: Some(ParametricImageDescription::WindowsScRgb),
                    },
                );
                emit_ready(&desc, id);
            },
            wp_color_manager_v1::Request::CreateWindowsBt2100 { image_description } => {
                if (bind_caps.supported_features & COLOR_FEATURE_WINDOWS_BT2100) == 0 {
                    manager.post_error(
                        wp_color_manager_v1::Error::UnsupportedFeature,
                        "windows_bt2100 image descriptions are not supported",
                    );
                    return;
                }
                let id = state.color_management_state.alloc_identity();
                let desc = data_init.init(
                    image_description,
                    ImageDescriptionUserData {
                        ready_description: Some(ParametricImageDescription::WindowsBt2100),
                    },
                );
                emit_ready(&desc, id);
            },
            wp_color_manager_v1::Request::GetImageDescription {
                image_description,
                reference,
            } => {
                let ref_desc = reference
                    .data::<ImageDescriptionReferenceUserData>()
                    .and_then(|d| d.description);
                let desc = data_init.init(
                    image_description,
                    ImageDescriptionUserData {
                        ready_description: ref_desc,
                    },
                );
                if ref_desc.is_some() {
                    let id = state.color_management_state.alloc_identity();
                    emit_ready(&desc, id);
                } else {
                    desc.failed(
                        wp_image_description_v1::Cause::Unsupported,
                        "Referenced image description is unavailable".to_string(),
                    );
                }
            },
            _ => {},
        }
    }
}

impl Dispatch<WpColorManagementOutputV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _output: &WpColorManagementOutputV1,
        request: wp_color_management_output_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wp_color_management_output_v1::Request::GetImageDescription { image_description } =
            request
        {
            let pref = state.color_management_state.preferred_description();
            let id = state.color_management_state.preferred_identity;
            let desc = data_init.init(
                image_description,
                ImageDescriptionUserData {
                    ready_description: Some(pref),
                },
            );
            emit_ready(&desc, id);
        }
    }
}

impl Dispatch<WpColorManagementSurfaceV1, ColorManagementSurfaceUserData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        _state: &mut Self,
        _client: &Client,
        resource: &WpColorManagementSurfaceV1,
        request: wp_color_management_surface_v1::Request,
        data: &ColorManagementSurfaceUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_color_management_surface_v1::Request::Destroy => {
                data.detach_and_reset();
            },
            wp_color_management_surface_v1::Request::SetImageDescription {
                image_description,
                render_intent,
            } => {
                let Ok(surface) = data.surface.upgrade() else {
                    resource.post_error(
                        wp_color_management_surface_v1::Error::Inert,
                        "Underlying wl_surface has already been destroyed",
                    );
                    return;
                };
                let Some(intent) = from_wl_render_intent(render_intent) else {
                    resource.post_error(
                        wp_color_management_surface_v1::Error::RenderIntent,
                        "Unknown wp_color_manager_v1 render_intent",
                    );
                    return;
                };
                if (data.advertised_intents & intent.bit()) == 0 {
                    resource.post_error(
                        wp_color_management_surface_v1::Error::RenderIntent,
                        "Requested render_intent was not advertised by wp_color_manager_v1",
                    );
                    return;
                }
                let Some(ready_desc) = image_description
                    .data::<ImageDescriptionUserData>()
                    .and_then(|d| d.ready_description)
                else {
                    resource.post_error(
                        wp_color_management_surface_v1::Error::ImageDescription,
                        "Image description is not ready or failed creation",
                    );
                    return;
                };
                compositor::with_states(&surface, |states| {
                    states
                        .cached_state
                        .get::<ColorManagementSurfaceCachedState>()
                        .pending()
                        .color_description = Some(SurfaceColorDescription {
                        image_description: ready_desc,
                        render_intent: intent,
                    });
                });
            },
            wp_color_management_surface_v1::Request::UnsetImageDescription => {
                let Ok(surface) = data.surface.upgrade() else {
                    resource.post_error(
                        wp_color_management_surface_v1::Error::Inert,
                        "Underlying wl_surface has already been destroyed",
                    );
                    return;
                };
                compositor::with_states(&surface, |states| {
                    states
                        .cached_state
                        .get::<ColorManagementSurfaceCachedState>()
                        .pending()
                        .color_description = None;
                });
            },
            _ => {},
        }
    }

    fn destroyed(
        _state: &mut Self,
        _client: BackendClientId,
        _resource: &WpColorManagementSurfaceV1,
        data: &ColorManagementSurfaceUserData,
    ) {
        data.detach_and_reset();
    }
}

impl Dispatch<WpColorManagementSurfaceFeedbackV1, ColorManagementFeedbackUserData>
    for WprsServerState
{
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &WpColorManagementSurfaceFeedbackV1,
        request: wp_color_management_surface_feedback_v1::Request,
        data: &ColorManagementFeedbackUserData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_color_management_surface_feedback_v1::Request::Destroy => {},
            wp_color_management_surface_feedback_v1::Request::GetPreferred {
                image_description,
            }
            | wp_color_management_surface_feedback_v1::Request::GetPreferredParametric {
                image_description,
            } => {
                if data.surface.upgrade().is_err() {
                    resource.post_error(
                        wp_color_management_surface_feedback_v1::Error::Inert,
                        "Underlying wl_surface has already been destroyed",
                    );
                    return;
                }
                let pref = state.color_management_state.preferred_description();
                let id = state.color_management_state.preferred_identity;
                let desc = data_init.init(
                    image_description,
                    ImageDescriptionUserData {
                        ready_description: Some(pref),
                    },
                );
                emit_ready(&desc, id);
            },
            _ => {},
        }
    }
}

impl Dispatch<WpImageDescriptionCreatorIccV1, ()> for WprsServerState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WpImageDescriptionCreatorIccV1,
        _request: wp_image_description_creator_icc_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl Dispatch<WpImageDescriptionCreatorParamsV1, ParametricCreatorUserData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        creator: &WpImageDescriptionCreatorParamsV1,
        request: wp_image_description_creator_params_v1::Request,
        data: &ParametricCreatorUserData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        use wp_image_description_creator_params_v1::Error as CreatorError;
        use wp_image_description_creator_params_v1::Request as CreatorReq;

        let mut builder = data.builder.lock().unwrap();
        match request {
            CreatorReq::SetTfNamed { tf } => {
                if builder.transfer_function.is_some() {
                    creator.post_error(
                        CreatorError::AlreadySet,
                        "Transfer function was already set on this creator",
                    );
                    return;
                }
                let Some(mapped) = from_wl_tf(tf) else {
                    creator.post_error(CreatorError::InvalidTf, "Unknown named transfer function");
                    return;
                };
                if (data.caps.supported_tfs & mapped.bit()) == 0 {
                    creator.post_error(
                        CreatorError::InvalidTf,
                        "Named transfer function was not advertised by wp_color_manager_v1",
                    );
                    return;
                }
                builder.transfer_function = Some(ColorTransferFunctionSpec::Named(mapped));
            },
            CreatorReq::SetTfPower { eexp } => {
                if (data.caps.supported_features & COLOR_FEATURE_SET_TF_POWER) == 0 {
                    creator.post_error(
                        CreatorError::UnsupportedFeature,
                        "set_tf_power was not advertised by wp_color_manager_v1",
                    );
                    return;
                }
                if builder.transfer_function.is_some() {
                    creator.post_error(
                        CreatorError::AlreadySet,
                        "Transfer function was already set on this creator",
                    );
                    return;
                }
                if validate_tf_power(eexp).is_err() {
                    creator.post_error(
                        CreatorError::InvalidTf,
                        "Transfer function power exponent is outside [1.0, 10.0]",
                    );
                    return;
                }
                builder.transfer_function = Some(ColorTransferFunctionSpec::Power(eexp));
            },
            CreatorReq::SetPrimariesNamed { primaries } => {
                if builder.primaries.is_some() {
                    creator.post_error(
                        CreatorError::AlreadySet,
                        "Primaries were already set on this creator",
                    );
                    return;
                }
                let Some(mapped) = from_wl_primaries(primaries) else {
                    creator.post_error(
                        CreatorError::InvalidPrimariesNamed,
                        "Unknown named primaries",
                    );
                    return;
                };
                if (data.caps.supported_primaries & mapped.bit()) == 0 {
                    creator.post_error(
                        CreatorError::InvalidPrimariesNamed,
                        "Named primaries were not advertised by wp_color_manager_v1",
                    );
                    return;
                }
                builder.primaries = Some(ColorPrimariesSpec::Named(mapped));
            },
            CreatorReq::SetPrimaries {
                r_x,
                r_y,
                g_x,
                g_y,
                b_x,
                b_y,
                w_x,
                w_y,
            } => {
                if (data.caps.supported_features & COLOR_FEATURE_SET_PRIMARIES) == 0 {
                    creator.post_error(
                        CreatorError::UnsupportedFeature,
                        "set_primaries was not advertised by wp_color_manager_v1",
                    );
                    return;
                }
                if builder.primaries.is_some() {
                    creator.post_error(
                        CreatorError::AlreadySet,
                        "Primaries were already set on this creator",
                    );
                    return;
                }
                builder.primaries = Some(ColorPrimariesSpec::Custom([
                    r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y,
                ]));
            },
            CreatorReq::SetLuminances {
                min_lum,
                max_lum,
                reference_lum,
            } => {
                if (data.caps.supported_features & COLOR_FEATURE_SET_LUMINANCES) == 0 {
                    creator.post_error(
                        CreatorError::UnsupportedFeature,
                        "set_luminances was not advertised by wp_color_manager_v1",
                    );
                    return;
                }
                if builder.luminances.is_some() {
                    creator.post_error(
                        CreatorError::AlreadySet,
                        "Luminances were already set on this creator",
                    );
                    return;
                }
                // `reference_lum` must always exceed `min_lum / 10_000` regardless
                // of transfer function; `max_lum` is checked both here (when TF is
                // already known non-PQ) and again on `create`.
                let is_pq = matches!(
                    builder.transfer_function,
                    Some(ColorTransferFunctionSpec::Named(
                        ColorTransferFunctionNamed::St2084Pq
                    ))
                );
                let check_max_now = builder.transfer_function.is_some() && !is_pq;
                if validate_color_luminances(min_lum, max_lum, reference_lum, !check_max_now)
                    .is_err()
                {
                    creator.post_error(
                        CreatorError::InvalidLuminance,
                        "Invalid set_luminances ordering (min_lum * 1e-4 must be < max_lum and reference_lum)",
                    );
                    return;
                }
                builder.luminances = Some(ColorLuminances {
                    min_lum,
                    max_lum,
                    reference_lum,
                });
            },
            CreatorReq::SetMasteringDisplayPrimaries {
                r_x,
                r_y,
                g_x,
                g_y,
                b_x,
                b_y,
                w_x,
                w_y,
            } => {
                if (data.caps.supported_features & COLOR_FEATURE_SET_MASTERING_DISPLAY_PRIMARIES)
                    == 0
                {
                    creator.post_error(
                        CreatorError::UnsupportedFeature,
                        "set_mastering_display_primaries was not advertised by wp_color_manager_v1",
                    );
                    return;
                }
                if builder.mastering_primaries.is_some() {
                    creator.post_error(
                        CreatorError::AlreadySet,
                        "Mastering display primaries were already set on this creator",
                    );
                    return;
                }
                builder.mastering_primaries = Some([r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y]);
            },
            CreatorReq::SetMasteringLuminance { min_lum, max_lum } => {
                if (data.caps.supported_features & COLOR_FEATURE_SET_MASTERING_DISPLAY_PRIMARIES)
                    == 0
                {
                    creator.post_error(
                        CreatorError::UnsupportedFeature,
                        "set_mastering_luminance was not advertised by wp_color_manager_v1",
                    );
                    return;
                }
                if builder.mastering_luminance.is_some() {
                    creator.post_error(
                        CreatorError::AlreadySet,
                        "Mastering luminance was already set on this creator",
                    );
                    return;
                }
                if validate_mastering_luminance(min_lum, max_lum).is_err() {
                    creator.post_error(
                        CreatorError::InvalidLuminance,
                        "Invalid set_mastering_luminance ordering",
                    );
                    return;
                }
                builder.mastering_luminance = if min_lum == 0 && max_lum == 0 {
                    None
                } else {
                    Some(ColorMasteringLuminance { min_lum, max_lum })
                };
            },
            CreatorReq::SetMaxCll { max_cll } => {
                if (data.caps.supported_features & COLOR_FEATURE_SET_MASTERING_DISPLAY_PRIMARIES)
                    == 0
                {
                    creator.post_error(
                        CreatorError::UnsupportedFeature,
                        "set_max_cll was not advertised by wp_color_manager_v1",
                    );
                    return;
                }
                if builder.max_cll.is_some() {
                    creator.post_error(
                        CreatorError::AlreadySet,
                        "max_cll was already set on this creator",
                    );
                    return;
                }
                builder.max_cll = (max_cll != 0).then_some(max_cll);
            },
            CreatorReq::SetMaxFall { max_fall } => {
                if (data.caps.supported_features & COLOR_FEATURE_SET_MASTERING_DISPLAY_PRIMARIES)
                    == 0
                {
                    creator.post_error(
                        CreatorError::UnsupportedFeature,
                        "set_max_fall was not advertised by wp_color_manager_v1",
                    );
                    return;
                }
                if builder.max_fall.is_some() {
                    creator.post_error(
                        CreatorError::AlreadySet,
                        "max_fall was already set on this creator",
                    );
                    return;
                }
                builder.max_fall = (max_fall != 0).then_some(max_fall);
            },
            CreatorReq::Create { image_description } => {
                let (Some(primaries), Some(transfer_function)) =
                    (builder.primaries, builder.transfer_function)
                else {
                    creator.post_error(
                        CreatorError::IncompleteSet,
                        "Both primaries and transfer function must be set before create",
                    );
                    return;
                };
                let is_pq = matches!(
                    transfer_function,
                    ColorTransferFunctionSpec::Named(ColorTransferFunctionNamed::St2084Pq)
                );
                if let Some(lum) = builder.luminances {
                    if validate_color_luminances(lum.min_lum, lum.max_lum, lum.reference_lum, is_pq)
                        .is_err()
                    {
                        creator.post_error(
                            CreatorError::InvalidLuminance,
                            "Invalid set_luminances ordering for selected transfer function",
                        );
                        return;
                    }
                    if !is_pq
                        && lum.reference_lum > lum.max_lum
                        && (data.caps.supported_features & COLOR_FEATURE_EXTENDED_TARGET_VOLUME)
                            == 0
                    {
                        let desc = data_init.init(
                            image_description,
                            ImageDescriptionUserData {
                                ready_description: None,
                            },
                        );
                        desc.failed(
                            wp_image_description_v1::Cause::Unsupported,
                            "reference_lum > max_lum requires extended_target_volume".to_string(),
                        );
                        return;
                    }
                }
                let built = ParametricImageDescription::Parametric {
                    primaries,
                    transfer_function,
                    luminances: builder.luminances,
                    mastering_primaries: builder.mastering_primaries,
                    mastering_luminance: builder.mastering_luminance,
                    max_cll: builder.max_cll,
                    max_fall: builder.max_fall,
                };
                drop(builder);
                match built.validate() {
                    Ok(()) => {
                        let id = state.color_management_state.alloc_identity();
                        let desc = data_init.init(
                            image_description,
                            ImageDescriptionUserData {
                                ready_description: Some(built),
                            },
                        );
                        emit_ready(&desc, id);
                    },
                    Err(err) => {
                        let desc = data_init.init(
                            image_description,
                            ImageDescriptionUserData {
                                ready_description: None,
                            },
                        );
                        desc.failed(
                            wp_image_description_v1::Cause::Unsupported,
                            format!("{err:#}"),
                        );
                    },
                }
            },
            _ => {},
        }
    }
}

impl Dispatch<WpImageDescriptionV1, ImageDescriptionUserData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &WpImageDescriptionV1,
        request: wp_image_description_v1::Request,
        data: &ImageDescriptionUserData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_image_description_v1::Request::Destroy => {},
            wp_image_description_v1::Request::GetInformation { information } => {
                let Some(desc) = data.ready_description else {
                    resource.post_error(
                        wp_image_description_v1::Error::NotReady,
                        "Cannot request information on a failed/not-ready image description",
                    );
                    return;
                };
                let info = data_init.init(information, ());
                state
                    .color_management_state
                    .queue_info_emission(&state.lh, info, desc);
            },
            _ => {},
        }
    }
}

impl Dispatch<WpImageDescriptionInfoV1, ()> for WprsServerState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WpImageDescriptionInfoV1,
        _request: smithay::reexports::wayland_protocols::wp::color_management::v1::server::wp_image_description_info_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl Dispatch<WpImageDescriptionReferenceV1, ImageDescriptionReferenceUserData>
    for WprsServerState
{
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WpImageDescriptionReferenceV1,
        request: wp_image_description_reference_v1::Request,
        _data: &ImageDescriptionReferenceUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let _ = request;
    }
}
