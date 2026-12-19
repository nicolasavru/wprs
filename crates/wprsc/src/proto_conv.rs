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

//! Conversions between wire protocol types in [`wprs_protocol::serialization`] and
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
use smithay_client_toolkit::reexports::csd_frame::WindowManagerCapabilities;
use smithay_client_toolkit::reexports::csd_frame::WindowState as CsdWindowState;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_v1::Type as SctkContentType;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as SctkCursorShape;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::Lifetime as SctkPointerConstraintLifetime;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2 as client_pad_ring;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2 as client_pad_strip;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2 as client_pad;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2 as client_tool;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2 as client_tablet;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3::ChangeCause as SctkTextInputChangeCause;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3::ContentHint as SctkTextInputContentHint;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3::ContentPurpose as SctkTextInputContentPurpose;
use smithay_client_toolkit::seat::keyboard::RawModifiers as SctkRawModifiers;
use smithay_client_toolkit::seat::keyboard::RepeatInfo as SctkRepeatInfo;
use smithay_client_toolkit::seat::pointer::AxisScroll as SctkAxisScroll;
use smithay_client_toolkit::seat::pointer::CursorIcon as SctkCursorIcon;
use smithay_client_toolkit::seat::pointer::PointerEvent as SctkPointerEvent;
use smithay_client_toolkit::seat::pointer::PointerEventKind as SctkPointerEventKind;
use smithay_client_toolkit::shell::xdg::popup::ConfigureKind;
use smithay_client_toolkit::shell::xdg::popup::PopupConfigure as SctkPopupConfigure;
use smithay_client_toolkit::shell::xdg::window::DecorationMode as SctkDecorationMode;
use smithay_client_toolkit::shell::xdg::window::WindowConfigure;

use wprs_protocol::prelude::*;
use wprs_protocol::serialization::tablet::TabletBusType;
use wprs_protocol::serialization::tablet::TabletButtonState;
use wprs_protocol::serialization::tablet::TabletPadSource;
use wprs_protocol::serialization::tablet::TabletToolCapability;
use wprs_protocol::serialization::tablet::TabletToolType;
use wprs_protocol::serialization::wayland::AxisRelativeDirection;
use wprs_protocol::serialization::wayland::AxisScroll;
use wprs_protocol::serialization::wayland::AxisSource;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::ContentType;
use wprs_protocol::serialization::wayland::CursorShape;
use wprs_protocol::serialization::wayland::Mode;
use wprs_protocol::serialization::wayland::OutputInfo;
use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
use wprs_protocol::serialization::wayland::PointerEvent;
use wprs_protocol::serialization::wayland::PointerEventKind;
use wprs_protocol::serialization::wayland::RawModifiers;
use wprs_protocol::serialization::wayland::RectangleKind;
use wprs_protocol::serialization::wayland::Region;
use wprs_protocol::serialization::wayland::RepeatInfo;
use wprs_protocol::serialization::wayland::Subpixel;
use wprs_protocol::serialization::wayland::TEXT_INPUT_CONTENT_HINT_V1_MASK;
use wprs_protocol::serialization::wayland::TextInputChangeCause;
use wprs_protocol::serialization::wayland::TextInputContentPurpose;
use wprs_protocol::serialization::wayland::TextInputContentType;
use wprs_protocol::serialization::wayland::Transform;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::DecorationMode;
use wprs_protocol::serialization::xdg_shell::PopupConfigure;
use wprs_protocol::serialization::xdg_shell::PopupConfigureKind;
use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
use wprs_protocol::serialization::xdg_shell::WindowState;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::xdg_shell::WmCapabilities;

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
            SctkPointerEventKind::Motion { time } => Self::Motion { time },
            SctkPointerEventKind::Press {
                time,
                button,
                serial,
            } => Self::Press {
                time,
                button,
                serial,
            },
            SctkPointerEventKind::Release {
                time,
                button,
                serial,
            } => Self::Release {
                time,
                button,
                serial,
            },
            SctkPointerEventKind::Axis {
                time,
                horizontal,
                vertical,
                source,
            } => Self::Axis {
                time,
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

/// Client-side [`CursorShape`] version-aware protocol conversion helper.
pub trait CursorShapeExt {
    fn to_wp_shape(self, version: u32) -> SctkCursorShape;
}

impl CursorShapeExt for CursorShape {
    #[inline]
    fn to_wp_shape(self, version: u32) -> SctkCursorShape {
        self.for_protocol_version(version).into_sctk()
    }
}

impl FromSctk<SctkCursorShape> for CursorShape {
    fn from_sctk(shape: SctkCursorShape) -> Self {
        match shape {
            SctkCursorShape::Default => Self::Default,
            SctkCursorShape::ContextMenu => Self::ContextMenu,
            SctkCursorShape::Help => Self::Help,
            SctkCursorShape::Pointer => Self::Pointer,
            SctkCursorShape::Progress => Self::Progress,
            SctkCursorShape::Wait => Self::Wait,
            SctkCursorShape::Cell => Self::Cell,
            SctkCursorShape::Crosshair => Self::Crosshair,
            SctkCursorShape::Text => Self::Text,
            SctkCursorShape::VerticalText => Self::VerticalText,
            SctkCursorShape::Alias => Self::Alias,
            SctkCursorShape::Copy => Self::Copy,
            SctkCursorShape::Move => Self::Move,
            SctkCursorShape::NoDrop => Self::NoDrop,
            SctkCursorShape::NotAllowed => Self::NotAllowed,
            SctkCursorShape::Grab => Self::Grab,
            SctkCursorShape::Grabbing => Self::Grabbing,
            SctkCursorShape::EResize => Self::EResize,
            SctkCursorShape::NResize => Self::NResize,
            SctkCursorShape::NeResize => Self::NeResize,
            SctkCursorShape::NwResize => Self::NwResize,
            SctkCursorShape::SResize => Self::SResize,
            SctkCursorShape::SeResize => Self::SeResize,
            SctkCursorShape::SwResize => Self::SwResize,
            SctkCursorShape::WResize => Self::WResize,
            SctkCursorShape::EwResize => Self::EwResize,
            SctkCursorShape::NsResize => Self::NsResize,
            SctkCursorShape::NeswResize => Self::NeswResize,
            SctkCursorShape::NwseResize => Self::NwseResize,
            SctkCursorShape::ColResize => Self::ColResize,
            SctkCursorShape::RowResize => Self::RowResize,
            SctkCursorShape::AllScroll => Self::AllScroll,
            SctkCursorShape::ZoomIn => Self::ZoomIn,
            SctkCursorShape::ZoomOut => Self::ZoomOut,
            SctkCursorShape::DndAsk => Self::DndAsk,
            SctkCursorShape::AllResize => Self::AllResize,
            _ => {
                warn!("Unknown client cursor shape {shape:?}, using Default instead.");
                Self::Default
            },
        }
    }
}

impl IntoSctk<SctkCursorShape> for CursorShape {
    fn into_sctk(self) -> SctkCursorShape {
        match self {
            Self::Default => SctkCursorShape::Default,
            Self::ContextMenu => SctkCursorShape::ContextMenu,
            Self::Help => SctkCursorShape::Help,
            Self::Pointer => SctkCursorShape::Pointer,
            Self::Progress => SctkCursorShape::Progress,
            Self::Wait => SctkCursorShape::Wait,
            Self::Cell => SctkCursorShape::Cell,
            Self::Crosshair => SctkCursorShape::Crosshair,
            Self::Text => SctkCursorShape::Text,
            Self::VerticalText => SctkCursorShape::VerticalText,
            Self::Alias => SctkCursorShape::Alias,
            Self::Copy => SctkCursorShape::Copy,
            Self::Move => SctkCursorShape::Move,
            Self::NoDrop => SctkCursorShape::NoDrop,
            Self::NotAllowed => SctkCursorShape::NotAllowed,
            Self::Grab => SctkCursorShape::Grab,
            Self::Grabbing => SctkCursorShape::Grabbing,
            Self::EResize => SctkCursorShape::EResize,
            Self::NResize => SctkCursorShape::NResize,
            Self::NeResize => SctkCursorShape::NeResize,
            Self::NwResize => SctkCursorShape::NwResize,
            Self::SResize => SctkCursorShape::SResize,
            Self::SeResize => SctkCursorShape::SeResize,
            Self::SwResize => SctkCursorShape::SwResize,
            Self::WResize => SctkCursorShape::WResize,
            Self::EwResize => SctkCursorShape::EwResize,
            Self::NsResize => SctkCursorShape::NsResize,
            Self::NeswResize => SctkCursorShape::NeswResize,
            Self::NwseResize => SctkCursorShape::NwseResize,
            Self::ColResize => SctkCursorShape::ColResize,
            Self::RowResize => SctkCursorShape::RowResize,
            Self::AllScroll => SctkCursorShape::AllScroll,
            Self::ZoomIn => SctkCursorShape::ZoomIn,
            Self::ZoomOut => SctkCursorShape::ZoomOut,
            Self::DndAsk => SctkCursorShape::DndAsk,
            Self::AllResize => SctkCursorShape::AllResize,
        }
    }
}

impl IntoSctk<SctkCursorIcon> for CursorShape {
    fn into_sctk(self) -> SctkCursorIcon {
        match self {
            Self::Default => SctkCursorIcon::Default,
            Self::ContextMenu => SctkCursorIcon::ContextMenu,
            Self::Help => SctkCursorIcon::Help,
            Self::Pointer => SctkCursorIcon::Pointer,
            Self::Progress => SctkCursorIcon::Progress,
            Self::Wait => SctkCursorIcon::Wait,
            Self::Cell => SctkCursorIcon::Cell,
            Self::Crosshair => SctkCursorIcon::Crosshair,
            Self::Text => SctkCursorIcon::Text,
            Self::VerticalText => SctkCursorIcon::VerticalText,
            Self::Alias => SctkCursorIcon::Alias,
            Self::Copy => SctkCursorIcon::Copy,
            Self::Move => SctkCursorIcon::Move,
            Self::NoDrop => SctkCursorIcon::NoDrop,
            Self::NotAllowed => SctkCursorIcon::NotAllowed,
            Self::Grab => SctkCursorIcon::Grab,
            Self::Grabbing => SctkCursorIcon::Grabbing,
            Self::EResize => SctkCursorIcon::EResize,
            Self::NResize => SctkCursorIcon::NResize,
            Self::NeResize => SctkCursorIcon::NeResize,
            Self::NwResize => SctkCursorIcon::NwResize,
            Self::SResize => SctkCursorIcon::SResize,
            Self::SeResize => SctkCursorIcon::SeResize,
            Self::SwResize => SctkCursorIcon::SwResize,
            Self::WResize => SctkCursorIcon::WResize,
            Self::EwResize => SctkCursorIcon::EwResize,
            Self::NsResize => SctkCursorIcon::NsResize,
            Self::NeswResize => SctkCursorIcon::NeswResize,
            Self::NwseResize => SctkCursorIcon::NwseResize,
            Self::ColResize => SctkCursorIcon::ColResize,
            Self::RowResize => SctkCursorIcon::RowResize,
            Self::AllScroll => SctkCursorIcon::AllScroll,
            Self::ZoomIn => SctkCursorIcon::ZoomIn,
            Self::ZoomOut => SctkCursorIcon::ZoomOut,
            Self::DndAsk => SctkCursorIcon::DndAsk,
            Self::AllResize => SctkCursorIcon::AllResize,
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

impl IntoSctk<SctkPointerConstraintLifetime> for PointerConstraintLifetime {
    fn into_sctk(self) -> SctkPointerConstraintLifetime {
        match self {
            Self::Oneshot => SctkPointerConstraintLifetime::Oneshot,
            Self::Persistent => SctkPointerConstraintLifetime::Persistent,
        }
    }
}

impl IntoSctk<SctkTextInputChangeCause> for TextInputChangeCause {
    fn into_sctk(self) -> SctkTextInputChangeCause {
        match self {
            Self::InputMethod => SctkTextInputChangeCause::InputMethod,
            Self::Other => SctkTextInputChangeCause::Other,
        }
    }
}

impl IntoSctk<SctkTextInputContentPurpose> for TextInputContentPurpose {
    fn into_sctk(self) -> SctkTextInputContentPurpose {
        match self {
            Self::Normal => SctkTextInputContentPurpose::Normal,
            Self::Alpha => SctkTextInputContentPurpose::Alpha,
            Self::Digits => SctkTextInputContentPurpose::Digits,
            Self::Number => SctkTextInputContentPurpose::Number,
            Self::Phone => SctkTextInputContentPurpose::Phone,
            Self::Url => SctkTextInputContentPurpose::Url,
            Self::Email => SctkTextInputContentPurpose::Email,
            Self::Name => SctkTextInputContentPurpose::Name,
            Self::Password => SctkTextInputContentPurpose::Password,
            Self::Pin => SctkTextInputContentPurpose::Pin,
            Self::Date => SctkTextInputContentPurpose::Date,
            Self::Time => SctkTextInputContentPurpose::Time,
            Self::Datetime => SctkTextInputContentPurpose::Datetime,
            Self::Terminal => SctkTextInputContentPurpose::Terminal,
        }
    }
}

/// Client-side [`TextInputContentType`] helper decoding v1 `ContentHint` bits.
pub trait TextInputContentTypeExt {
    fn sctk_hint(self) -> SctkTextInputContentHint;
}

impl TextInputContentTypeExt for TextInputContentType {
    fn sctk_hint(self) -> SctkTextInputContentHint {
        SctkTextInputContentHint::from_bits_truncate(self.hint & TEXT_INPUT_CONTENT_HINT_V1_MASK)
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

pub(super) fn select_output_mode(modes: &[SctkMode]) -> Option<&SctkMode> {
    modes
        .iter()
        .rfind(|mode| mode.current)
        .or_else(|| modes.iter().find(|mode| mode.preferred))
        .or_else(|| modes.first())
}

fn output_info_from_sctk_with_mode(output: SctkOutputInfo, mode: Mode) -> OutputInfo {
    OutputInfo {
        id: output.id,
        model: output.model,
        make: output.make,
        location: output.location.into(),
        physical_size: output.physical_size.into(),
        subpixel: Subpixel::from_sctk(output.subpixel),
        transform: Transform::from_sctk(output.transform),
        scale_factor: output.scale_factor,
        mode,
        logical_position: output.logical_position.map(Into::into),
        logical_size: output.logical_size.map(Into::into),
        name: output.name,
        description: output.description,
    }
}

/// Fallible client-side [`OutputInfo`] construction that returns `None` when
/// an SCTK `OutputInfo` advertises no modes yet.
pub trait OutputInfoExt {
    fn try_from_sctk(output: SctkOutputInfo) -> Option<OutputInfo>;
}

impl OutputInfoExt for OutputInfo {
    fn try_from_sctk(output: SctkOutputInfo) -> Option<Self> {
        let mode = Mode::from_sctk(select_output_mode(&output.modes)?);
        Some(output_info_from_sctk_with_mode(output, mode))
    }
}

impl FromSctk<SctkOutputInfo> for OutputInfo {
    fn from_sctk(output: SctkOutputInfo) -> Self {
        let mode = match select_output_mode(&output.modes) {
            Some(mode) => Mode::from_sctk(mode),
            None => {
                warn!(
                    output_id = output.id,
                    "SCTK OutputInfo has no modes; falling back to zero mode."
                );
                Mode {
                    dimensions: Size { w: 0, h: 0 },
                    refresh_rate: 0,
                    current: false,
                    preferred: false,
                }
            },
        };
        output_info_from_sctk_with_mode(output, mode)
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

// TODO(smithay-client-toolkit): Forward xdg-shell v6 `ConstrainedLeft`/
// `ConstrainedRight`/`ConstrainedTop`/`ConstrainedBottom` once `sctk` and
// `wayland-csd-frame` expose them in `WindowState`.
impl FromSctk<CsdWindowState> for WindowState {
    fn from_sctk(state: CsdWindowState) -> Self {
        let bits = state.bits();
        let truncated = Self::from_bits_truncate(bits);
        if bits != truncated.bits() {
            warn!(
                unknown_bits = bits & !truncated.bits(),
                "Dropping unknown CsdWindowState bits from host configure."
            );
        }
        truncated
    }
}

impl FromSctk<WindowManagerCapabilities> for WmCapabilities {
    fn from_sctk(capabilities: WindowManagerCapabilities) -> Self {
        let mut out = Self::EMPTY;
        if capabilities.contains(WindowManagerCapabilities::WINDOW_MENU) {
            out = out.union(Self::WINDOW_MENU);
        }
        if capabilities.contains(WindowManagerCapabilities::MAXIMIZE) {
            out = out.union(Self::MAXIMIZE);
        }
        if capabilities.contains(WindowManagerCapabilities::FULLSCREEN) {
            out = out.union(Self::FULLSCREEN);
        }
        if capabilities.contains(WindowManagerCapabilities::MINIMIZE) {
            out = out.union(Self::MINIMIZE);
        }
        out
    }
}

/// Client-side [`ToplevelConfigure`] construction from an SCTK `WindowConfigure`.
pub trait ToplevelConfigureExt {
    fn from_sctk_configure(
        surface_id: &WlSurfaceId,
        configure: WindowConfigure,
        serial: u32,
    ) -> ToplevelConfigure;
}

impl ToplevelConfigureExt for ToplevelConfigure {
    fn from_sctk_configure(
        surface_id: &WlSurfaceId,
        configure: WindowConfigure,
        serial: u32,
    ) -> Self {
        Self {
            surface_id: *surface_id,
            serial,
            new_size: configure.new_size.into(),
            suggested_bounds: configure.suggested_bounds.map(Into::into),
            decoration_mode: DecorationMode::from_sctk(configure.decoration_mode),
            state: WindowState::from_sctk(configure.state),
            capabilities: WmCapabilities::from_sctk(configure.capabilities),
            session_restored: false,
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
            serial: configure.serial,
            position: configure.position.into(),
            width: configure.width,
            height: configure.height,
            kind: PopupConfigureKind::from_sctk(configure.kind),
        }
    }
}

/// Client-side conversion from `zwp_tablet_v2::Bustype` to [`TabletBusType`].
pub fn tablet_bus_type_from_client(bt: client_tablet::Bustype) -> Option<TabletBusType> {
    match bt {
        client_tablet::Bustype::Usb => Some(TabletBusType::Usb),
        client_tablet::Bustype::Bluetooth => Some(TabletBusType::Bluetooth),
        client_tablet::Bustype::Virtual => Some(TabletBusType::Virtual),
        client_tablet::Bustype::Serial => Some(TabletBusType::Serial),
        client_tablet::Bustype::I2c => Some(TabletBusType::I2c),
        _ => None,
    }
}

/// Client-side conversion from `zwp_tablet_tool_v2::Type` to [`TabletToolType`].
pub fn tablet_tool_type_from_client(tt: client_tool::Type) -> Option<TabletToolType> {
    match tt {
        client_tool::Type::Pen => Some(TabletToolType::Pen),
        client_tool::Type::Eraser => Some(TabletToolType::Eraser),
        client_tool::Type::Brush => Some(TabletToolType::Brush),
        client_tool::Type::Pencil => Some(TabletToolType::Pencil),
        client_tool::Type::Airbrush => Some(TabletToolType::Airbrush),
        client_tool::Type::Finger => Some(TabletToolType::Finger),
        client_tool::Type::Mouse => Some(TabletToolType::Mouse),
        client_tool::Type::Lens => Some(TabletToolType::Lens),
        _ => None,
    }
}

/// Client-side conversion from `zwp_tablet_tool_v2::Capability` to
/// [`TabletToolCapability`].
pub fn tablet_tool_capability_from_client(
    cap: client_tool::Capability,
) -> Option<TabletToolCapability> {
    match cap {
        client_tool::Capability::Tilt => Some(TabletToolCapability::Tilt),
        client_tool::Capability::Pressure => Some(TabletToolCapability::Pressure),
        client_tool::Capability::Distance => Some(TabletToolCapability::Distance),
        client_tool::Capability::Rotation => Some(TabletToolCapability::Rotation),
        client_tool::Capability::Slider => Some(TabletToolCapability::Slider),
        client_tool::Capability::Wheel => Some(TabletToolCapability::Wheel),
        _ => None,
    }
}

/// Client-side conversion from `zwp_tablet_tool_v2::ButtonState` to
/// [`TabletButtonState`].
pub fn tablet_button_state_from_client_tool(
    state: client_tool::ButtonState,
) -> Option<TabletButtonState> {
    match state {
        client_tool::ButtonState::Released => Some(TabletButtonState::Released),
        client_tool::ButtonState::Pressed => Some(TabletButtonState::Pressed),
        _ => None,
    }
}

/// Client-side conversion from `zwp_tablet_pad_v2::ButtonState` to
/// [`TabletButtonState`].
pub fn tablet_button_state_from_client_pad(
    state: client_pad::ButtonState,
) -> Option<TabletButtonState> {
    match state {
        client_pad::ButtonState::Released => Some(TabletButtonState::Released),
        client_pad::ButtonState::Pressed => Some(TabletButtonState::Pressed),
        _ => None,
    }
}

/// Client-side conversion from `zwp_tablet_pad_ring_v2::Source` to
/// [`TabletPadSource`].
pub fn tablet_pad_source_from_client_ring(
    source: client_pad_ring::Source,
) -> Option<TabletPadSource> {
    match source {
        client_pad_ring::Source::Finger => Some(TabletPadSource::Finger),
        _ => None,
    }
}

/// Client-side conversion from `zwp_tablet_pad_strip_v2::Source` to
/// [`TabletPadSource`].
pub fn tablet_pad_source_from_client_strip(
    source: client_pad_strip::Source,
) -> Option<TabletPadSource> {
    match source {
        client_pad_strip::Source::Finger => Some(TabletPadSource::Finger),
        _ => None,
    }
}

#[cfg(test)]
#[path = "proto_conv_tests.rs"]
mod tests;
