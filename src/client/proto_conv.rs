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

//! Conversions between wire protocol types in [`crate::serialization`] and
//! `smithay-client-toolkit` / `wayland-client` types.

use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::Region as SctkRegion;
use smithay_client_toolkit::output::Mode as SctkMode;
use smithay_client_toolkit::output::OutputInfo as SctkOutputInfo;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Subpixel as SctkSubpixel;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as SctkTransform;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::AxisRelativeDirection as SctkAxisRelativeDirection;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::AxisSource as SctkAxisSource;
use smithay_client_toolkit::reexports::client::protocol::wl_shm::Format as SctkBufferFormat;
use smithay_client_toolkit::reexports::csd_frame::WindowState as CsdWindowState;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_v1::Type as SctkContentType;
use smithay_client_toolkit::seat::keyboard::RawModifiers as SctkRawModifiers;
use smithay_client_toolkit::seat::keyboard::RepeatInfo as SctkRepeatInfo;
use smithay_client_toolkit::seat::pointer::AxisScroll as SctkAxisScroll;
use smithay_client_toolkit::seat::pointer::PointerEvent as SctkPointerEvent;
use smithay_client_toolkit::seat::pointer::PointerEventKind as SctkPointerEventKind;
use smithay_client_toolkit::shell::xdg::popup::ConfigureKind;
use smithay_client_toolkit::shell::xdg::popup::PopupConfigure as SctkPopupConfigure;
use smithay_client_toolkit::shell::xdg::window::DecorationMode as SctkDecorationMode;
use smithay_client_toolkit::shell::xdg::window::WindowConfigure;

use crate::prelude::*;
use crate::serialization::wayland::AxisRelativeDirection;
use crate::serialization::wayland::AxisScroll;
use crate::serialization::wayland::AxisSource;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::ContentType;
use crate::serialization::wayland::Mode;
use crate::serialization::wayland::OutputInfo;
use crate::serialization::wayland::PointerEvent;
use crate::serialization::wayland::PointerEventKind;
use crate::serialization::wayland::RawModifiers;
use crate::serialization::wayland::RectangleKind;
use crate::serialization::wayland::Region;
use crate::serialization::wayland::RepeatInfo;
use crate::serialization::wayland::Subpixel;
use crate::serialization::wayland::Transform;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::DecorationMode;
use crate::serialization::xdg_shell::PopupConfigure;
use crate::serialization::xdg_shell::PopupConfigureKind;
use crate::serialization::xdg_shell::ToplevelConfigure;
use crate::serialization::xdg_shell::WindowState;

/// Infallible conversion from a `smithay-client-toolkit` / `wayland-client`
/// value into a wire protocol value.
pub trait FromSctk<T>: Sized {
    fn from_sctk(value: T) -> Self;
}

/// Fallible conversion from a `smithay-client-toolkit` / `wayland-client`
/// value into a wire protocol value.
pub trait TryFromSctk<T>: Sized {
    fn try_from_sctk(value: T) -> Result<Self>;
}

/// Infallible conversion from a wire protocol value into a
/// `smithay-client-toolkit` / `wayland-client` value.
pub trait IntoSctk<T>: Sized {
    fn into_sctk(self) -> T;
}

impl TryFromSctk<SctkBufferFormat> for BufferFormat {
    fn try_from_sctk(format: SctkBufferFormat) -> Result<Self> {
        match format {
            SctkBufferFormat::Argb8888 => Ok(Self::Argb8888),
            SctkBufferFormat::Xrgb8888 => Ok(Self::Xrgb8888),
            _ => bail!("invalid buffer format {format:?}"),
        }
    }
}

impl IntoSctk<SctkBufferFormat> for BufferFormat {
    fn into_sctk(self) -> SctkBufferFormat {
        match self {
            Self::Argb8888 => SctkBufferFormat::Argb8888,
            Self::Xrgb8888 => SctkBufferFormat::Xrgb8888,
        }
    }
}

impl FromSctk<SctkRepeatInfo> for RepeatInfo {
    fn from_sctk(info: SctkRepeatInfo) -> Self {
        match info {
            SctkRepeatInfo::Repeat { rate, delay } => Self::Repeat { rate, delay },
            SctkRepeatInfo::Disable => Self::Disable,
        }
    }
}

impl FromSctk<SctkRawModifiers> for RawModifiers {
    fn from_sctk(modifiers: SctkRawModifiers) -> Self {
        Self {
            depressed: modifiers.depressed,
            latched: modifiers.latched,
            locked: modifiers.locked,
        }
    }
}

impl FromSctk<SctkAxisRelativeDirection> for AxisRelativeDirection {
    fn from_sctk(direction: SctkAxisRelativeDirection) -> Self {
        match direction {
            SctkAxisRelativeDirection::Identical => Self::Identical,
            SctkAxisRelativeDirection::Inverted => Self::Inverted,
            _ => {
                warn!("Unknown axis relative direction {direction:?}, using Identical instead.");
                Self::Identical
            },
        }
    }
}

impl FromSctk<SctkAxisScroll> for AxisScroll {
    fn from_sctk(axis_scroll: SctkAxisScroll) -> Self {
        let v120 = if axis_scroll.value120 != 0 {
            axis_scroll.value120
        } else {
            axis_scroll.discrete.saturating_mul(120)
        };
        Self {
            absolute: axis_scroll.absolute,
            v120,
            relative_direction: axis_scroll
                .relative_direction
                .map(AxisRelativeDirection::from_sctk)
                .unwrap_or_default(),
            stop: axis_scroll.stop,
        }
    }
}

impl FromSctk<SctkAxisSource> for AxisSource {
    fn from_sctk(axis_source: SctkAxisSource) -> Self {
        match axis_source {
            SctkAxisSource::Wheel => Self::Wheel,
            SctkAxisSource::Finger => Self::Finger,
            SctkAxisSource::Continuous => Self::Continuous,
            SctkAxisSource::WheelTilt => Self::WheelTilt,
            _ => unreachable!("got unknown AxisSource {axis_source:?}"),
        }
    }
}

impl FromSctk<SctkPointerEventKind> for PointerEventKind {
    fn from_sctk(event: SctkPointerEventKind) -> Self {
        match event {
            SctkPointerEventKind::Enter { serial } => Self::Enter { serial },
            SctkPointerEventKind::Leave { serial } => Self::Leave { serial },
            SctkPointerEventKind::Motion { time: _ } => Self::Motion,
            SctkPointerEventKind::Press {
                time: _,
                button,
                serial,
            } => Self::Press { button, serial },
            SctkPointerEventKind::Release {
                time: _,
                button,
                serial,
            } => Self::Release { button, serial },
            SctkPointerEventKind::Axis {
                time: _,
                horizontal,
                vertical,
                source,
            } => Self::Axis {
                horizontal: AxisScroll::from_sctk(horizontal),
                vertical: AxisScroll::from_sctk(vertical),
                source: source.map(AxisSource::from_sctk),
            },
        }
    }
}

/// Client-side [`PointerEvent`] construction from an SCTK `PointerEvent`.
pub trait PointerEventExt {
    fn from_sctk_event(surface_id: &WlSurfaceId, event: &SctkPointerEvent) -> PointerEvent;
}

impl PointerEventExt for PointerEvent {
    fn from_sctk_event(surface_id: &WlSurfaceId, event: &SctkPointerEvent) -> Self {
        Self {
            surface_id: *surface_id,
            position: event.position.into(),
            kind: PointerEventKind::from_sctk(event.kind.clone()),
        }
    }
}

impl FromSctk<SctkTransform> for Transform {
    fn from_sctk(transform: SctkTransform) -> Self {
        match transform {
            SctkTransform::Normal => Self::Normal,
            SctkTransform::_90 => Self::_90,
            SctkTransform::_180 => Self::_180,
            SctkTransform::_270 => Self::_270,
            SctkTransform::Flipped => Self::Flipped,
            SctkTransform::Flipped90 => Self::Flipped90,
            SctkTransform::Flipped180 => Self::Flipped180,
            SctkTransform::Flipped270 => Self::Flipped270,
            _ => {
                warn!("Unknown transformation {transform:?}, using Normal instead.");
                Self::Normal
            },
        }
    }
}

impl IntoSctk<SctkTransform> for Transform {
    fn into_sctk(self) -> SctkTransform {
        match self {
            Self::Normal => SctkTransform::Normal,
            Self::_90 => SctkTransform::_90,
            Self::_180 => SctkTransform::_180,
            Self::_270 => SctkTransform::_270,
            Self::Flipped => SctkTransform::Flipped,
            Self::Flipped90 => SctkTransform::Flipped90,
            Self::Flipped180 => SctkTransform::Flipped180,
            Self::Flipped270 => SctkTransform::Flipped270,
        }
    }
}

impl FromSctk<SctkContentType> for ContentType {
    fn from_sctk(content_type: SctkContentType) -> Self {
        match content_type {
            SctkContentType::None => Self::None,
            SctkContentType::Photo => Self::Photo,
            SctkContentType::Video => Self::Video,
            SctkContentType::Game => Self::Game,
            _ => {
                warn!("Unknown content type {content_type:?}, using None instead.");
                Self::None
            },
        }
    }
}

impl IntoSctk<SctkContentType> for ContentType {
    fn into_sctk(self) -> SctkContentType {
        match self {
            Self::None => SctkContentType::None,
            Self::Photo => SctkContentType::Photo,
            Self::Video => SctkContentType::Video,
            Self::Game => SctkContentType::Game,
        }
    }
}

impl FromSctk<SctkSubpixel> for Subpixel {
    fn from_sctk(subpixel: SctkSubpixel) -> Self {
        match subpixel {
            SctkSubpixel::Unknown => Self::Unknown,
            SctkSubpixel::None => Self::None,
            SctkSubpixel::HorizontalRgb => Self::HorizontalRgb,
            SctkSubpixel::HorizontalBgr => Self::HorizontalBgr,
            SctkSubpixel::VerticalRgb => Self::VerticalRgb,
            SctkSubpixel::VerticalBgr => Self::VerticalBgr,
            _ => Self::Unknown,
        }
    }
}

impl FromSctk<&SctkMode> for Mode {
    fn from_sctk(mode: &SctkMode) -> Self {
        Self {
            dimensions: mode.dimensions.into(),
            refresh_rate: mode.refresh_rate,
            current: mode.current,
            preferred: mode.preferred,
        }
    }
}

impl FromSctk<SctkOutputInfo> for OutputInfo {
    fn from_sctk(output: SctkOutputInfo) -> Self {
        Self {
            id: output.id,
            model: output.model.clone(),
            make: output.make.clone(),
            location: output.location.into(),
            physical_size: output.physical_size.into(),
            subpixel: Subpixel::from_sctk(output.subpixel),
            transform: Transform::from_sctk(output.transform),
            scale_factor: output.scale_factor,
            mode: Mode::from_sctk(
                output
                    .modes
                    .iter()
                    .rfind(|mode| mode.current)
                    .expect("SCTK OutputInfo missing current mode"),
            ),
            logical_position: output.logical_position.map(Into::into),
            logical_size: output.logical_size.map(Into::into),
            name: output.name.clone(),
            description: output.description.clone(),
        }
    }
}

impl IntoSctk<SctkDecorationMode> for DecorationMode {
    fn into_sctk(self) -> SctkDecorationMode {
        match self {
            Self::Client => SctkDecorationMode::Client,
            Self::Server => SctkDecorationMode::Server,
        }
    }
}

impl FromSctk<SctkDecorationMode> for DecorationMode {
    fn from_sctk(decoration_mode: SctkDecorationMode) -> Self {
        match decoration_mode {
            SctkDecorationMode::Client => Self::Client,
            SctkDecorationMode::Server => Self::Server,
        }
    }
}

/// Client-side [`Region`] helper creating a compositor `wl_region`.
pub trait RegionExt {
    fn create_compositor_region(&self, compositor_state: &CompositorState) -> Result<SctkRegion>;
}

impl RegionExt for Region {
    fn create_compositor_region(&self, compositor_state: &CompositorState) -> Result<SctkRegion> {
        let region = SctkRegion::new(compositor_state).location(loc!())?;
        for r in self.rects() {
            match r.kind {
                RectangleKind::Add => {
                    region.add(r.rect.loc.x, r.rect.loc.y, r.rect.size.w, r.rect.size.h);
                },
                RectangleKind::Subtract => {
                    region.subtract(r.rect.loc.x, r.rect.loc.y, r.rect.size.w, r.rect.size.h);
                },
            }
        }
        Ok(region)
    }
}

impl FromSctk<CsdWindowState> for WindowState {
    fn from_sctk(state: CsdWindowState) -> Self {
        Self::from_bits(state.bits()).expect("CsdWindowState contains unknown window-state bits")
    }
}

/// Client-side [`ToplevelConfigure`] construction from an SCTK `WindowConfigure`.
pub trait ToplevelConfigureExt {
    fn from_sctk_configure(
        surface_id: &WlSurfaceId,
        configure: WindowConfigure,
    ) -> ToplevelConfigure;
}

impl ToplevelConfigureExt for ToplevelConfigure {
    fn from_sctk_configure(surface_id: &WlSurfaceId, configure: WindowConfigure) -> Self {
        Self {
            surface_id: *surface_id,
            new_size: configure.new_size.into(),
            suggested_bounds: configure.suggested_bounds.map(Into::into),
            decoration_mode: DecorationMode::from_sctk(configure.decoration_mode),
            state: WindowState::from_sctk(configure.state),
        }
    }
}

impl FromSctk<ConfigureKind> for PopupConfigureKind {
    fn from_sctk(kind: ConfigureKind) -> Self {
        match kind {
            ConfigureKind::Initial => Self::Initial,
            ConfigureKind::Reactive => Self::Reactive,
            ConfigureKind::Reposition { token } => Self::Reposition { token },
            other => unreachable!("unexpected smithay-client-toolkit ConfigureKind: {other:?}"),
        }
    }
}

/// Client-side [`PopupConfigure`] construction from an SCTK `PopupConfigure`.
pub trait PopupConfigureExt {
    fn from_sctk_configure(
        surface_id: &WlSurfaceId,
        configure: SctkPopupConfigure,
    ) -> PopupConfigure;
}

impl PopupConfigureExt for PopupConfigure {
    fn from_sctk_configure(surface_id: &WlSurfaceId, configure: SctkPopupConfigure) -> Self {
        Self {
            surface_id: *surface_id,
            position: configure.position.into(),
            width: configure.width,
            height: configure.height,
            kind: PopupConfigureKind::from_sctk(configure.kind),
        }
    }
}

#[cfg(test)]
#[path = "proto_conv_tests.rs"]
mod tests;
