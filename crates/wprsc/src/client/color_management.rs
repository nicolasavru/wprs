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

//! Host `wp_color_management_v1` (v1..=v3) client wrappers, capability
//! tracking, async `wp_image_description_v1` staging, and dynamic registry
//! handler for `wprsc` (`CM4`).

use std::collections::HashMap;
use std::sync::Mutex;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_color_management_output_v1::WpColorManagementOutputV1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_color_management_surface_v1::WpColorManagementSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_color_manager_v1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_color_manager_v1::WpColorManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_image_description_info_v1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_image_description_v1::WpImageDescriptionV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_EXTENDED_TARGET_VOLUME;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_PARAMETRIC;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_SET_LUMINANCES;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_SET_MASTERING_DISPLAY_PRIMARIES;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_SET_PRIMARIES;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_SET_TF_POWER;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_WINDOWS_BT2100;
use wprs_protocol::serialization::wayland::COLOR_FEATURE_WINDOWS_SCRGB;
use wprs_protocol::serialization::wayland::ClientSurface;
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

use crate::client::WprsClientState;

#[cfg(test)]
#[path = "color_management_tests.rs"]
mod tests;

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

/// Action returned by [`plan_host_color_management_update`] for a host surface.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum HostColorManagementAction {
    Noop,
    Unset,
    CreateAndStage(SurfaceColorDescription),
}

/// Pure planner deciding whether a surface needs an async host
/// `wp_image_description_v1` creation, an `unset_image_description`, or no-op
/// given host capabilities, currently applied description, and desired
/// description.
pub(crate) fn plan_host_color_management_update(
    caps: &ColorManagerHostCaps,
    applied: Option<SurfaceColorDescription>,
    pending_target: Option<SurfaceColorDescription>,
    desired: Option<SurfaceColorDescription>,
) -> HostColorManagementAction {
    let effective =
        desired.filter(|d| caps.supports_description(&d.image_description, d.render_intent));
    match effective {
        None => {
            if applied.is_some() || pending_target.is_some() {
                HostColorManagementAction::Unset
            } else {
                HostColorManagementAction::Noop
            }
        },
        Some(target) => {
            if (applied == Some(target) && pending_target.is_none())
                || pending_target == Some(target)
            {
                HostColorManagementAction::Noop
            } else {
                HostColorManagementAction::CreateAndStage(target)
            }
        },
    }
}

/// Dispatch target stored on an in-flight host `wp_image_description_v1`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum HostImageDescriptionTarget {
    Surface {
        surface: ClientSurface,
        generation: u64,
        desc: SurfaceColorDescription,
    },
    OutputPreferred {
        output_id: u32,
        generation: u64,
    },
}

/// Accumulator attached to a host `wp_image_description_info_v1` query used to
/// extract an output's preferred parametric description.
#[derive(Debug)]
pub(crate) struct HostImageDescriptionInfoData {
    pub(crate) output_id: u32,
    pub(crate) generation: u64,
    inner: Mutex<ImageDescriptionInfoAccum>,
}

#[derive(Debug, Default)]
struct ImageDescriptionInfoAccum {
    primaries_named: Option<ColorPrimariesNamed>,
    primaries_custom: Option<[i32; 8]>,
    tf_named: Option<ColorTransferFunctionNamed>,
    tf_power: Option<u32>,
    luminances: Option<ColorLuminances>,
    mastering_primaries: Option<[i32; 8]>,
    mastering_luminance: Option<ColorMasteringLuminance>,
    max_cll: Option<u32>,
    max_fall: Option<u32>,
}

impl HostImageDescriptionInfoData {
    pub(crate) fn new(output_id: u32, generation: u64) -> Self {
        Self {
            output_id,
            generation,
            inner: Mutex::new(ImageDescriptionInfoAccum::default()),
        }
    }

    pub(crate) fn record_event(
        &self,
        event: wp_image_description_info_v1::Event,
    ) -> Option<Option<ParametricImageDescription>> {
        let mut acc = self.inner.lock().unwrap();
        match event {
            wp_image_description_info_v1::Event::PrimariesNamed { primaries } => {
                if let WEnum::Value(v) = primaries {
                    acc.primaries_named = ColorPrimariesNamed::from_protocol_u32(v as u32);
                }
                None
            },
            wp_image_description_info_v1::Event::Primaries {
                r_x,
                r_y,
                g_x,
                g_y,
                b_x,
                b_y,
                w_x,
                w_y,
            } => {
                acc.primaries_custom = Some([r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y]);
                None
            },
            wp_image_description_info_v1::Event::TfNamed { tf } => {
                if let WEnum::Value(v) = tf {
                    acc.tf_named = ColorTransferFunctionNamed::from_protocol_u32(v as u32);
                }
                None
            },
            wp_image_description_info_v1::Event::TfPower { eexp } => {
                acc.tf_power = Some(eexp);
                None
            },
            wp_image_description_info_v1::Event::Luminances {
                min_lum,
                max_lum,
                reference_lum,
            } => {
                acc.luminances = Some(ColorLuminances {
                    min_lum,
                    max_lum,
                    reference_lum,
                });
                None
            },
            wp_image_description_info_v1::Event::TargetPrimaries {
                r_x,
                r_y,
                g_x,
                g_y,
                b_x,
                b_y,
                w_x,
                w_y,
            } => {
                acc.mastering_primaries = Some([r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y]);
                None
            },
            wp_image_description_info_v1::Event::TargetLuminance { min_lum, max_lum } => {
                acc.mastering_luminance = if min_lum == 0 && max_lum == 0 {
                    None
                } else {
                    Some(ColorMasteringLuminance { min_lum, max_lum })
                };
                None
            },
            wp_image_description_info_v1::Event::TargetMaxCll { max_cll } => {
                acc.max_cll = (max_cll != 0).then_some(max_cll);
                None
            },
            wp_image_description_info_v1::Event::TargetMaxFall { max_fall } => {
                acc.max_fall = (max_fall != 0).then_some(max_fall);
                None
            },
            wp_image_description_info_v1::Event::Done => {
                let primaries = acc
                    .primaries_named
                    .map(ColorPrimariesSpec::Named)
                    .or_else(|| acc.primaries_custom.map(ColorPrimariesSpec::Custom));
                let transfer_function = acc
                    .tf_named
                    .map(ColorTransferFunctionSpec::Named)
                    .or_else(|| acc.tf_power.map(ColorTransferFunctionSpec::Power));
                let built = match (primaries, transfer_function) {
                    (Some(p), Some(tf)) => {
                        let desc = ParametricImageDescription::Parametric {
                            primaries: p,
                            transfer_function: tf,
                            luminances: acc.luminances,
                            mastering_primaries: acc.mastering_primaries,
                            mastering_luminance: acc.mastering_luminance,
                            max_cll: acc.max_cll,
                            max_fall: acc.max_fall,
                        };
                        desc.validate().ok().map(|()| desc)
                    },
                    _ => None,
                };
                Some(built)
            },
            _ => None,
        }
    }
}

/// RAII wrapper around a host `wp_color_management_surface_v1` proxy (at most
/// one per `RemoteSurface`, reused across updates to prevent `Error::SurfaceExists`,
/// destroyed strictly before `wl_surface.destroy`).
#[derive(Debug)]
pub(crate) struct HostColorManagementSurface {
    proxy: WpColorManagementSurfaceV1,
}

impl HostColorManagementSurface {
    fn new(proxy: WpColorManagementSurfaceV1) -> Self {
        Self { proxy }
    }

    pub(crate) fn set_image_description(
        &self,
        image_description: &WpImageDescriptionV1,
        intent: ColorRenderIntent,
    ) {
        self.proxy
            .set_image_description(image_description, to_wl_render_intent(intent));
    }

    pub(crate) fn unset_image_description(&self) {
        self.proxy.unset_image_description();
    }
}

impl Drop for HostColorManagementSurface {
    fn drop(&mut self) {
        self.proxy.destroy();
    }
}

#[derive(Debug)]
struct OwnedHostColorOutput {
    proxy: WpColorManagementOutputV1,
    query_gen: u64,
    preferred: Option<ParametricImageDescription>,
}

impl Drop for OwnedHostColorOutput {
    fn drop(&mut self) {
        self.proxy.destroy();
    }
}

/// Bound host `wp_color_manager_v1` (v1..=v3) global tracking advertised
/// capabilities, per-output preferred descriptions, and RAII cleanup.
#[derive(Debug)]
pub(crate) struct HostColorManagementManager {
    global_name: u32,
    manager: WpColorManagerV1,
    pending_caps: ColorManagerHostCaps,
    caps: ColorManagerHostCaps,
    done: bool,
    outputs: HashMap<u32, OwnedHostColorOutput>,
}

impl HostColorManagementManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == WpColorManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            debug!("wp_color_manager_v1 is not available on host compositor.");
            return None;
        };
        match globals.bind::<WpColorManagerV1, _, _>(qh, 1..=3, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
                pending_caps: ColorManagerHostCaps::default(),
                caps: ColorManagerHostCaps::default(),
                done: false,
                outputs: HashMap::new(),
            }),
            Err(err) => {
                debug!("wp_color_manager_v1 bind failed: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        version: u32,
    ) -> Option<Self> {
        let bind_ver = version.clamp(1, 3);
        match registry.bind_specific::<WpColorManagerV1, _, _>(qh, name, 1..=bind_ver, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
                pending_caps: ColorManagerHostCaps::default(),
                caps: ColorManagerHostCaps::default(),
                done: false,
                outputs: HashMap::new(),
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime wp_color_manager_v1: {err}");
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn manager(&self) -> &WpColorManagerV1 {
        &self.manager
    }

    pub(crate) fn is_ready(&self) -> bool {
        self.done && self.caps.is_usable()
    }

    pub(crate) fn caps(&self) -> ColorManagerHostCaps {
        self.caps
    }

    pub(crate) fn record_supported_intent(
        &mut self,
        intent: WEnum<wp_color_manager_v1::RenderIntent>,
    ) {
        if let WEnum::Value(v) = intent
            && let Some(mapped) = ColorRenderIntent::from_protocol_u32(v as u32)
        {
            self.pending_caps.supported_intents |= mapped.bit();
        }
    }

    pub(crate) fn record_supported_feature(
        &mut self,
        feature: WEnum<wp_color_manager_v1::Feature>,
    ) {
        if let WEnum::Value(f) = feature {
            let bit = match f {
                wp_color_manager_v1::Feature::Parametric => COLOR_FEATURE_PARAMETRIC,
                wp_color_manager_v1::Feature::SetPrimaries => COLOR_FEATURE_SET_PRIMARIES,
                wp_color_manager_v1::Feature::SetTfPower => COLOR_FEATURE_SET_TF_POWER,
                wp_color_manager_v1::Feature::SetLuminances => COLOR_FEATURE_SET_LUMINANCES,
                wp_color_manager_v1::Feature::SetMasteringDisplayPrimaries => {
                    COLOR_FEATURE_SET_MASTERING_DISPLAY_PRIMARIES
                },
                wp_color_manager_v1::Feature::ExtendedTargetVolume => {
                    COLOR_FEATURE_EXTENDED_TARGET_VOLUME
                },
                wp_color_manager_v1::Feature::WindowsScrgb => COLOR_FEATURE_WINDOWS_SCRGB,
                wp_color_manager_v1::Feature::WindowsBt2100 => COLOR_FEATURE_WINDOWS_BT2100,
                // Intentionally ignore `IccV2V4` and any unknown future features.
                _ => 0,
            };
            self.pending_caps.supported_features |= bit;
        }
    }

    pub(crate) fn record_supported_tf(&mut self, tf: WEnum<wp_color_manager_v1::TransferFunction>) {
        if let WEnum::Value(v) = tf
            && let Some(mapped) = ColorTransferFunctionNamed::from_protocol_u32(v as u32)
        {
            self.pending_caps.supported_tfs |= mapped.bit();
        }
    }

    pub(crate) fn record_supported_primaries(
        &mut self,
        primaries: WEnum<wp_color_manager_v1::Primaries>,
    ) {
        if let WEnum::Value(v) = primaries
            && let Some(mapped) = ColorPrimariesNamed::from_protocol_u32(v as u32)
        {
            self.pending_caps.supported_primaries |= mapped.bit();
        }
    }

    /// Latches accumulated capabilities on `wp_color_manager_v1::done`.
    /// Returns `true` if effective capabilities changed.
    pub(crate) fn on_done(&mut self) -> bool {
        let mut next = self.pending_caps.sanitize();
        if self.manager.version() < 3 {
            next.supported_features &= !COLOR_FEATURE_WINDOWS_BT2100;
        }
        next.preferred_description = self.choose_preferred_output_description();
        let prev = (self.done, self.caps);
        self.caps = next;
        self.done = true;
        prev != (self.done, self.caps)
    }

    pub(crate) fn ensure_output(
        &mut self,
        output_id: u32,
        output: &WlOutput,
        qh: &QueueHandle<WprsClientState>,
    ) {
        if self.outputs.contains_key(&output_id) {
            return;
        }
        let proxy = self.manager.get_output(output, qh, output_id);
        let entry = OwnedHostColorOutput {
            proxy,
            query_gen: 1,
            preferred: None,
        };
        let _ = entry.proxy.get_image_description(
            qh,
            HostImageDescriptionTarget::OutputPreferred {
                output_id,
                generation: entry.query_gen,
            },
        );
        self.outputs.insert(output_id, entry);
    }

    pub(crate) fn on_output_changed(&mut self, output_id: u32, qh: &QueueHandle<WprsClientState>) {
        let Some(entry) = self.outputs.get_mut(&output_id) else {
            return;
        };
        entry.query_gen = entry.query_gen.wrapping_add(1).max(1);
        let _ = entry.proxy.get_image_description(
            qh,
            HostImageDescriptionTarget::OutputPreferred {
                output_id,
                generation: entry.query_gen,
            },
        );
    }

    pub(crate) fn remove_output(&mut self, output_id: u32) -> bool {
        if self.outputs.remove(&output_id).is_none() {
            return false;
        }
        let next_pref = self.choose_preferred_output_description();
        if self.caps.preferred_description != next_pref {
            self.caps.preferred_description = next_pref;
            true
        } else {
            false
        }
    }

    pub(crate) fn on_output_preferred_resolved(
        &mut self,
        output_id: u32,
        generation: u64,
        desc: Option<ParametricImageDescription>,
    ) -> bool {
        let Some(entry) = self.outputs.get_mut(&output_id) else {
            return false;
        };
        if entry.query_gen != generation {
            return false;
        }
        entry.preferred = desc;
        let next_pref = self.choose_preferred_output_description();
        if self.caps.preferred_description != next_pref {
            self.caps.preferred_description = next_pref;
            true
        } else {
            false
        }
    }

    fn choose_preferred_output_description(&self) -> Option<ParametricImageDescription> {
        let mut ids: Vec<u32> = self.outputs.keys().copied().collect();
        ids.sort_unstable();
        ids.into_iter()
            .find_map(|id| self.outputs.get(&id).and_then(|o| o.preferred))
    }

    pub(crate) fn get_surface(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostColorManagementSurface {
        HostColorManagementSurface::new(self.manager.get_surface(surface, qh, ()))
    }

    /// Issues an async host `wp_image_description_v1` creation for `desc`.
    /// Caller must have verified `self.caps.supports_description(...)` first.
    pub(crate) fn create_image_description(
        &self,
        desc: &ParametricImageDescription,
        target: HostImageDescriptionTarget,
        qh: &QueueHandle<WprsClientState>,
    ) -> Option<WpImageDescriptionV1> {
        match *desc {
            ParametricImageDescription::WindowsScRgb => {
                if (self.caps.supported_features & COLOR_FEATURE_WINDOWS_SCRGB) == 0 {
                    return None;
                }
                Some(self.manager.create_windows_scrgb(qh, target))
            },
            ParametricImageDescription::WindowsBt2100 => {
                if self.manager.version() < 3
                    || (self.caps.supported_features & COLOR_FEATURE_WINDOWS_BT2100) == 0
                {
                    return None;
                }
                Some(self.manager.create_windows_bt2100(qh, target))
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
                if (self.caps.supported_features & COLOR_FEATURE_PARAMETRIC) == 0 {
                    return None;
                }
                let creator = self.manager.create_parametric_creator(qh, ());
                match primaries {
                    ColorPrimariesSpec::Named(p) => creator.set_primaries_named(to_wl_primaries(p)),
                    ColorPrimariesSpec::Custom([rx, ry, gx, gy, bx, by, wx, wy]) => {
                        creator.set_primaries(rx, ry, gx, gy, bx, by, wx, wy);
                    },
                }
                match transfer_function {
                    ColorTransferFunctionSpec::Named(tf) => creator.set_tf_named(to_wl_tf(tf)),
                    ColorTransferFunctionSpec::Power(eexp) => creator.set_tf_power(eexp),
                }
                if let Some(lum) = luminances {
                    creator.set_luminances(lum.min_lum, lum.max_lum, lum.reference_lum);
                }
                if let Some([rx, ry, gx, gy, bx, by, wx, wy]) = mastering_primaries {
                    creator.set_mastering_display_primaries(rx, ry, gx, gy, bx, by, wx, wy);
                }
                if let Some(ml) = mastering_luminance {
                    creator.set_mastering_luminance(ml.min_lum, ml.max_lum);
                }
                if let Some(cll) = max_cll {
                    creator.set_max_cll(cll);
                }
                if let Some(fall) = max_fall {
                    creator.set_max_fall(fall);
                }
                Some(creator.create(qh, target))
            },
        }
    }
}

impl Drop for HostColorManagementManager {
    fn drop(&mut self) {
        self.outputs.clear();
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostColorManagementManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        version: u32,
    ) {
        if interface == WpColorManagerV1::interface().name {
            data.on_color_management_global_added(qh, name, version);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == WpColorManagerV1::interface().name {
            data.on_color_management_global_removed(name);
        }
    }
}
