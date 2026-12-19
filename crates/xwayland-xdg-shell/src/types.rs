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

//! Lightweight standalone Wayland & geometry bridge types for
//! `xwayland-xdg-shell` (zero wire-protocol or codec dependencies).

use smithay::backend::input::AxisRelativeDirection as SmithayAxisRelativeDirection;
use smithay::backend::input::AxisSource as SmithayAxisSource;
use smithay::output::Subpixel as SmithaySubpixel;
use smithay::reexports::wayland_server::protocol::wl_output::Transform as SmithayWlTransform;
use smithay::reexports::wayland_server::protocol::wl_shm::Format as SmithayBufferFormat;
use smithay::utils::Coordinate;
use smithay::utils::Point as SmithayPoint;
use smithay::utils::Rectangle as SmithayRectangle;
use smithay::utils::Size as SmithaySize;
use smithay::utils::Transform as SmithayTransform;
use smithay::wayland::compositor::RectangleKind as SmithayRectangleKind;
use smithay::wayland::compositor::RegionAttributes;
use smithay::wayland::shm::BufferData as SmithayBufferData;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::Region as SctkRegion;
use smithay_client_toolkit::output::Mode as SctkMode;
use smithay_client_toolkit::output::OutputInfo as SctkOutputInfo;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Subpixel as SctkSubpixel;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as SctkTransform;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::AxisRelativeDirection as SctkAxisRelativeDirection;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::AxisSource as SctkAxisSource;
use smithay_client_toolkit::reexports::client::protocol::wl_shm::Format as SctkBufferFormat;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as SctkCursorShape;
use smithay_client_toolkit::seat::keyboard::RawModifiers as SctkRawModifiers;
use smithay_client_toolkit::seat::pointer::AxisScroll as SctkAxisScroll;
use smithay_client_toolkit::seat::pointer::CursorIcon as SctkCursorIcon;

use crate::prelude::*;

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub struct Point<N> {
    pub x: N,
    pub y: N,
}

impl<N> From<(N, N)> for Point<N> {
    fn from((x, y): (N, N)) -> Self {
        Self { x, y }
    }
}

impl<N> From<Point<N>> for (N, N) {
    fn from(point: Point<N>) -> Self {
        (point.x, point.y)
    }
}

impl<N, Kind> From<SmithayPoint<N, Kind>> for Point<N> {
    fn from(point: SmithayPoint<N, Kind>) -> Self {
        Self {
            x: point.x,
            y: point.y,
        }
    }
}

impl<N, Kind> From<Point<N>> for SmithayPoint<N, Kind> {
    fn from(point: Point<N>) -> Self {
        Self::from((point.x, point.y))
    }
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub struct Size<N> {
    pub w: N,
    pub h: N,
}

impl<N> From<(N, N)> for Size<N> {
    fn from((w, h): (N, N)) -> Self {
        Self { w, h }
    }
}

impl<N> From<Size<N>> for (N, N) {
    fn from(size: Size<N>) -> Self {
        (size.w, size.h)
    }
}

impl<N, Kind> From<SmithaySize<N, Kind>> for Size<N> {
    fn from(size: SmithaySize<N, Kind>) -> Self {
        Self {
            w: size.w,
            h: size.h,
        }
    }
}

impl<N: Coordinate, Kind> From<Size<N>> for SmithaySize<N, Kind> {
    fn from(size: Size<N>) -> Self {
        Self::from((size.w, size.h))
    }
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub struct Rectangle<N> {
    pub loc: Point<N>,
    pub size: Size<N>,
}

impl<N> Rectangle<N> {
    pub const fn new(x: N, y: N, w: N, h: N) -> Self {
        Self {
            loc: Point { x, y },
            size: Size { w, h },
        }
    }
}

impl<N, Kind> From<SmithayRectangle<N, Kind>> for Rectangle<N> {
    fn from(rect: SmithayRectangle<N, Kind>) -> Self {
        Self {
            loc: rect.loc.into(),
            size: rect.size.into(),
        }
    }
}

impl<N: Coordinate, Kind> From<Rectangle<N>> for SmithayRectangle<N, Kind> {
    fn from(rect: Rectangle<N>) -> Self {
        Self::new(rect.loc.into(), rect.size.into())
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum BufferFormat {
    Argb8888,
    Xrgb8888,
}

impl TryFrom<SmithayBufferFormat> for BufferFormat {
    type Error = anyhow::Error;

    fn try_from(format: SmithayBufferFormat) -> Result<Self> {
        match format {
            SmithayBufferFormat::Argb8888 => Ok(Self::Argb8888),
            SmithayBufferFormat::Xrgb8888 => Ok(Self::Xrgb8888),
            _ => bail!("invalid buffer format {format:?}"),
        }
    }
}

impl From<BufferFormat> for SctkBufferFormat {
    fn from(format: BufferFormat) -> Self {
        match format {
            BufferFormat::Argb8888 => Self::Argb8888,
            BufferFormat::Xrgb8888 => Self::Xrgb8888,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct BufferMetadata {
    pub width: i32,
    pub height: i32,
    pub stride: i32,
    pub format: BufferFormat,
}

impl BufferMetadata {
    pub fn len(&self) -> usize {
        (self.height as usize) * (self.stride as usize)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn validate(&self) -> Result<usize> {
        const MAX_SHM_BUFFER_BYTES: i32 = i32::MAX - 63;

        if self.width <= 0 || self.height <= 0 {
            bail!("invalid buffer dimensions: {}x{}", self.width, self.height);
        }
        if self.stride % 4 != 0 {
            bail!("buffer stride {} is not a multiple of 4", self.stride);
        }
        let min_stride = self
            .width
            .checked_mul(4)
            .context(loc!(), "buffer width * 4 overflow")?;
        if self.stride < min_stride {
            bail!("buffer stride {} < width * 4 ({min_stride})", self.stride);
        }
        let byte_len = self
            .height
            .checked_mul(self.stride)
            .filter(|&len| len <= MAX_SHM_BUFFER_BYTES)
            .with_context(loc!(), || {
                format!(
                    "buffer byte size ({} * {}) exceeds wl_shm limit ({MAX_SHM_BUFFER_BYTES})",
                    self.height, self.stride
                )
            })? as usize;
        Ok(byte_len / 4)
    }
}

impl TryFrom<&SmithayBufferData> for BufferMetadata {
    type Error = anyhow::Error;

    fn try_from(data: &SmithayBufferData) -> Result<Self> {
        Ok(Self {
            width: data.width,
            height: data.height,
            stride: data.stride,
            format: data.format.try_into().location(loc!())?,
        })
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum KeyState {
    Released,
    Pressed,
    Repeated,
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub enum DialogHint {
    #[default]
    None,
    Dialog,
    Modal,
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub enum Transform {
    #[default]
    Normal,
    _90,
    _180,
    _270,
    Flipped,
    Flipped90,
    Flipped180,
    Flipped270,
}

impl From<SmithayWlTransform> for Transform {
    fn from(transform: SmithayWlTransform) -> Self {
        match transform {
            SmithayWlTransform::Normal => Self::Normal,
            SmithayWlTransform::_90 => Self::_90,
            SmithayWlTransform::_180 => Self::_180,
            SmithayWlTransform::_270 => Self::_270,
            SmithayWlTransform::Flipped => Self::Flipped,
            SmithayWlTransform::Flipped90 => Self::Flipped90,
            SmithayWlTransform::Flipped180 => Self::Flipped180,
            SmithayWlTransform::Flipped270 => Self::Flipped270,
            _ => unreachable!("unknown wl_output::Transform: {transform:?}"),
        }
    }
}

impl From<Transform> for SctkTransform {
    fn from(transform: Transform) -> Self {
        match transform {
            Transform::Normal => Self::Normal,
            Transform::_90 => Self::_90,
            Transform::_180 => Self::_180,
            Transform::_270 => Self::_270,
            Transform::Flipped => Self::Flipped,
            Transform::Flipped90 => Self::Flipped90,
            Transform::Flipped180 => Self::Flipped180,
            Transform::Flipped270 => Self::Flipped270,
        }
    }
}

impl From<SctkTransform> for Transform {
    fn from(transform: SctkTransform) -> Self {
        match transform {
            SctkTransform::Normal => Self::Normal,
            SctkTransform::_90 => Self::_90,
            SctkTransform::_180 => Self::_180,
            SctkTransform::_270 => Self::_270,
            SctkTransform::Flipped => Self::Flipped,
            SctkTransform::Flipped90 => Self::Flipped90,
            SctkTransform::Flipped180 => Self::Flipped180,
            SctkTransform::Flipped270 => Self::Flipped270,
            _ => unreachable!("unknown wl_output::Transform: {transform:?}"),
        }
    }
}

impl From<Transform> for SmithayTransform {
    fn from(transform: Transform) -> Self {
        match transform {
            Transform::Normal => Self::Normal,
            Transform::_90 => Self::_90,
            Transform::_180 => Self::_180,
            Transform::_270 => Self::_270,
            Transform::Flipped => Self::Flipped,
            Transform::Flipped90 => Self::Flipped90,
            Transform::Flipped180 => Self::Flipped180,
            Transform::Flipped270 => Self::Flipped270,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Subpixel {
    Unknown,
    None,
    HorizontalRgb,
    HorizontalBgr,
    VerticalRgb,
    VerticalBgr,
}

impl From<SctkSubpixel> for Subpixel {
    fn from(subpixel: SctkSubpixel) -> Self {
        match subpixel {
            SctkSubpixel::Unknown => Self::Unknown,
            SctkSubpixel::None => Self::None,
            SctkSubpixel::HorizontalRgb => Self::HorizontalRgb,
            SctkSubpixel::HorizontalBgr => Self::HorizontalBgr,
            SctkSubpixel::VerticalRgb => Self::VerticalRgb,
            SctkSubpixel::VerticalBgr => Self::VerticalBgr,
            _ => unreachable!("unknown wl_output::Subpixel: {subpixel:?}"),
        }
    }
}

impl From<Subpixel> for SmithaySubpixel {
    fn from(subpixel: Subpixel) -> Self {
        match subpixel {
            Subpixel::Unknown => Self::Unknown,
            Subpixel::None => Self::None,
            Subpixel::HorizontalRgb => Self::HorizontalRgb,
            Subpixel::HorizontalBgr => Self::HorizontalBgr,
            Subpixel::VerticalRgb => Self::VerticalRgb,
            Subpixel::VerticalBgr => Self::VerticalBgr,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct Mode {
    pub dimensions: Size<i32>,
    pub refresh_rate: i32,
    pub current: bool,
    pub preferred: bool,
}

impl From<SctkMode> for Mode {
    fn from(mode: SctkMode) -> Self {
        Self {
            dimensions: mode.dimensions.into(),
            refresh_rate: mode.refresh_rate,
            current: mode.current,
            preferred: mode.preferred,
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct OutputInfo {
    pub id: u32,
    pub model: String,
    pub make: String,
    pub location: Point<i32>,
    pub physical_size: Size<i32>,
    pub subpixel: Subpixel,
    pub transform: Transform,
    pub scale_factor: i32,
    pub mode: Mode,
    pub logical_position: Option<Point<i32>>,
    pub logical_size: Option<Size<i32>>,
    pub name: Option<String>,
    pub description: Option<String>,
}

impl From<SctkOutputInfo> for OutputInfo {
    fn from(info: SctkOutputInfo) -> Self {
        let mode = info
            .modes
            .iter()
            .find(|mode| mode.current)
            .cloned()
            .or_else(|| info.modes.first().cloned())
            .map(Mode::from)
            .unwrap_or(Mode {
                dimensions: Size { w: 1920, h: 1080 },
                refresh_rate: 60_000,
                current: true,
                preferred: true,
            });
        Self {
            id: info.id,
            model: info.model,
            make: info.make,
            location: info.location.into(),
            physical_size: info.physical_size.into(),
            subpixel: info.subpixel.into(),
            transform: info.transform.into(),
            scale_factor: info.scale_factor,
            mode,
            logical_position: info.logical_position.map(Into::into),
            logical_size: info.logical_size.map(Into::into),
            name: info.name,
            description: info.description,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum RectangleKind {
    Add,
    Subtract,
}

impl From<SmithayRectangleKind> for RectangleKind {
    fn from(kind: SmithayRectangleKind) -> Self {
        match kind {
            SmithayRectangleKind::Add => Self::Add,
            SmithayRectangleKind::Subtract => Self::Subtract,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct RegionRect {
    pub kind: RectangleKind,
    pub rect: Rectangle<i32>,
}

impl From<(RectangleKind, Rectangle<i32>)> for RegionRect {
    fn from((kind, rect): (RectangleKind, Rectangle<i32>)) -> Self {
        Self { kind, rect }
    }
}

#[derive(Debug, Default, Clone, Eq, PartialEq)]
pub struct Region {
    rects: Vec<RegionRect>,
}

impl Region {
    pub fn new() -> Self {
        Self { rects: Vec::new() }
    }

    pub fn from_rects(rects: impl IntoIterator<Item = impl Into<RegionRect>>) -> Self {
        Self {
            rects: rects.into_iter().map(Into::into).collect(),
        }
    }

    pub fn rects(&self) -> &[RegionRect] {
        &self.rects
    }

    #[inline]
    pub fn has_positive_add_rect(&self) -> bool {
        self.rects
            .iter()
            .any(|r| r.kind == RectangleKind::Add && r.rect.size.w > 0 && r.rect.size.h > 0)
    }

    pub fn create_compositor_region(
        &self,
        compositor_state: &CompositorState,
    ) -> Result<SctkRegion> {
        let region = SctkRegion::new(compositor_state).location(loc!())?;
        for r in &self.rects {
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

impl From<&RegionAttributes> for Region {
    fn from(region: &RegionAttributes) -> Self {
        Self {
            rects: region
                .rects
                .iter()
                .map(|&(kind, rect)| RegionRect {
                    kind: kind.into(),
                    rect: rect.into(),
                })
                .collect(),
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct RawModifiers {
    pub depressed: u32,
    pub latched: u32,
    pub locked: u32,
}

impl From<SctkRawModifiers> for RawModifiers {
    fn from(mods: SctkRawModifiers) -> Self {
        Self {
            depressed: mods.depressed,
            latched: mods.latched,
            locked: mods.locked,
        }
    }
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub enum AxisRelativeDirection {
    #[default]
    Identical,
    Inverted,
}

impl From<Option<SctkAxisRelativeDirection>> for AxisRelativeDirection {
    fn from(direction: Option<SctkAxisRelativeDirection>) -> Self {
        match direction {
            Some(SctkAxisRelativeDirection::Inverted) => Self::Inverted,
            _ => Self::Identical,
        }
    }
}

impl From<AxisRelativeDirection> for SmithayAxisRelativeDirection {
    fn from(direction: AxisRelativeDirection) -> Self {
        match direction {
            AxisRelativeDirection::Identical => Self::Identical,
            AxisRelativeDirection::Inverted => Self::Inverted,
        }
    }
}

#[derive(Debug, Default, Copy, Clone, PartialEq)]
pub struct AxisScroll {
    pub absolute: f64,
    pub v120: i32,
    pub relative_direction: AxisRelativeDirection,
    pub stop: bool,
}

impl From<SctkAxisScroll> for AxisScroll {
    fn from(scroll: SctkAxisScroll) -> Self {
        let v120 = if scroll.value120 != 0 {
            scroll.value120
        } else {
            scroll.discrete.saturating_mul(120)
        };
        Self {
            absolute: scroll.absolute,
            v120,
            relative_direction: scroll.relative_direction.into(),
            stop: scroll.stop,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum AxisSource {
    Wheel,
    Finger,
    Continuous,
    WheelTilt,
}

impl From<SctkAxisSource> for AxisSource {
    fn from(source: SctkAxisSource) -> Self {
        match source {
            SctkAxisSource::Wheel => Self::Wheel,
            SctkAxisSource::Finger => Self::Finger,
            SctkAxisSource::Continuous => Self::Continuous,
            SctkAxisSource::WheelTilt => Self::WheelTilt,
            _ => unreachable!("unknown wl_pointer::AxisSource: {source:?}"),
        }
    }
}

impl From<AxisSource> for SmithayAxisSource {
    fn from(source: AxisSource) -> Self {
        match source {
            AxisSource::Wheel => Self::Wheel,
            AxisSource::Finger => Self::Finger,
            AxisSource::Continuous => Self::Continuous,
            AxisSource::WheelTilt => Self::WheelTilt,
        }
    }
}

pub(crate) trait FromSmithay<T>: Sized {
    fn from_smithay(value: T) -> Self;
}

impl<T, U: From<T>> FromSmithay<T> for U {
    #[inline]
    fn from_smithay(value: T) -> Self {
        Self::from(value)
    }
}

pub(crate) trait TryFromSmithay<T>: Sized {
    fn try_from_smithay(value: T) -> Result<Self>;
}

impl<T, U: TryFrom<T, Error = anyhow::Error>> TryFromSmithay<T> for U {
    #[inline]
    fn try_from_smithay(value: T) -> Result<Self> {
        Self::try_from(value)
    }
}

pub(crate) trait IntoSmithay<T>: Sized {
    fn into_smithay(self) -> T;
}

impl<T, U: From<T>> IntoSmithay<U> for T {
    #[inline]
    fn into_smithay(self) -> U {
        U::from(self)
    }
}

pub(crate) trait FromSctk<T>: Sized {
    fn from_sctk(value: T) -> Self;
}

impl<T, U: From<T>> FromSctk<T> for U {
    #[inline]
    fn from_sctk(value: T) -> Self {
        Self::from(value)
    }
}

pub(crate) trait IntoSctk<T>: Sized {
    fn into_sctk(self) -> T;
}

impl<T, U: From<T>> IntoSctk<U> for T {
    #[inline]
    fn into_sctk(self) -> U {
        U::from(self)
    }
}

/// Denominator defined by `wp_fractional_scale_v1` (scale = `scale120 / 120`).
pub(crate) const FRACTIONAL_SCALE_DENOMINATOR: u32 = 120;

#[inline]
pub(crate) fn fractional_scale_to_f64(scale120: u32) -> Option<f64> {
    (scale120 > 0).then(|| f64::from(scale120) / f64::from(FRACTIONAL_SCALE_DENOMINATOR))
}

#[derive(Debug, Default, Copy, Clone, PartialEq)]
pub struct ViewportState {
    pub src: Option<Rectangle<f64>>,
    pub dst: Option<Size<i32>>,
}

/// Maximum dimension (width/height in pixels) for an `xdg_toplevel_icon_v1`
/// icon buffer.
pub(crate) const MAX_TOPLEVEL_ICON_DIM: u32 = 512;

/// Maximum number of preferred icon sizes advertised by a host
/// `xdg_toplevel_icon_manager_v1`.
const MAX_TOPLEVEL_ICON_SIZES: usize = 32;

/// Normalizes a `wp_alpha_modifier_v1` multiplier (`u32::MAX` means opaque /
/// identity, so it collapses to `None`).
#[inline]
pub(crate) fn normalize_alpha_multiplier(multiplier: Option<u32>) -> Option<u32> {
    multiplier.filter(|&factor| factor != u32::MAX)
}

#[derive(Debug, Default)]
pub(crate) struct ToplevelIconSizeCollector {
    pending: Vec<u32>,
    last_done: Option<Vec<u32>>,
}

impl ToplevelIconSizeCollector {
    pub(crate) fn on_icon_size(&mut self, size: i32) {
        let Some(size) = u32::try_from(size).ok().filter(|&s| s > 0) else {
            warn!(size, "Ignoring non-positive host toplevel icon size.");
            return;
        };
        if self.pending.len() >= MAX_TOPLEVEL_ICON_SIZES {
            warn!(
                size,
                limit = MAX_TOPLEVEL_ICON_SIZES,
                "Host toplevel icon size list exceeded limit; ignoring extra size.",
            );
            return;
        }
        if !self.pending.contains(&size) {
            self.pending.push(size);
        }
    }

    pub(crate) fn on_done(&mut self) -> Vec<u32> {
        let sizes = std::mem::take(&mut self.pending);
        self.last_done = Some(sizes.clone());
        sizes
    }

    pub(crate) fn last_done(&self) -> Option<&[u32]> {
        self.last_done.as_deref()
    }
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub(crate) enum CursorShape {
    #[default]
    Default,
    ContextMenu,
    Help,
    Pointer,
    Progress,
    Wait,
    Cell,
    Crosshair,
    Text,
    VerticalText,
    Alias,
    Copy,
    Move,
    NoDrop,
    NotAllowed,
    Grab,
    Grabbing,
    EResize,
    NResize,
    NeResize,
    NwResize,
    SResize,
    SeResize,
    SwResize,
    WResize,
    EwResize,
    NsResize,
    NeswResize,
    NwseResize,
    ColResize,
    RowResize,
    AllScroll,
    ZoomIn,
    ZoomOut,
    DndAsk,
    AllResize,
}

impl CursorShape {
    #[inline]
    pub(crate) const fn for_protocol_version(self, version: u32) -> Self {
        if version >= 2 {
            return self;
        }
        match self {
            Self::DndAsk => Self::Copy,
            Self::AllResize => Self::Move,
            shape => shape,
        }
    }

    #[inline]
    pub(crate) fn to_wp_shape(self, version: u32) -> SctkCursorShape {
        self.for_protocol_version(version).into_sctk()
    }
}

impl From<CursorShape> for SctkCursorShape {
    fn from(shape: CursorShape) -> Self {
        match shape {
            CursorShape::Default => Self::Default,
            CursorShape::ContextMenu => Self::ContextMenu,
            CursorShape::Help => Self::Help,
            CursorShape::Pointer => Self::Pointer,
            CursorShape::Progress => Self::Progress,
            CursorShape::Wait => Self::Wait,
            CursorShape::Cell => Self::Cell,
            CursorShape::Crosshair => Self::Crosshair,
            CursorShape::Text => Self::Text,
            CursorShape::VerticalText => Self::VerticalText,
            CursorShape::Alias => Self::Alias,
            CursorShape::Copy => Self::Copy,
            CursorShape::Move => Self::Move,
            CursorShape::NoDrop => Self::NoDrop,
            CursorShape::NotAllowed => Self::NotAllowed,
            CursorShape::Grab => Self::Grab,
            CursorShape::Grabbing => Self::Grabbing,
            CursorShape::EResize => Self::EResize,
            CursorShape::NResize => Self::NResize,
            CursorShape::NeResize => Self::NeResize,
            CursorShape::NwResize => Self::NwResize,
            CursorShape::SResize => Self::SResize,
            CursorShape::SeResize => Self::SeResize,
            CursorShape::SwResize => Self::SwResize,
            CursorShape::WResize => Self::WResize,
            CursorShape::EwResize => Self::EwResize,
            CursorShape::NsResize => Self::NsResize,
            CursorShape::NeswResize => Self::NeswResize,
            CursorShape::NwseResize => Self::NwseResize,
            CursorShape::ColResize => Self::ColResize,
            CursorShape::RowResize => Self::RowResize,
            CursorShape::AllScroll => Self::AllScroll,
            CursorShape::ZoomIn => Self::ZoomIn,
            CursorShape::ZoomOut => Self::ZoomOut,
            CursorShape::DndAsk => Self::DndAsk,
            CursorShape::AllResize => Self::AllResize,
        }
    }
}

impl From<CursorShape> for SctkCursorIcon {
    fn from(shape: CursorShape) -> Self {
        match shape {
            CursorShape::Default => Self::Default,
            CursorShape::ContextMenu => Self::ContextMenu,
            CursorShape::Help => Self::Help,
            CursorShape::Pointer => Self::Pointer,
            CursorShape::Progress => Self::Progress,
            CursorShape::Wait => Self::Wait,
            CursorShape::Cell => Self::Cell,
            CursorShape::Crosshair => Self::Crosshair,
            CursorShape::Text => Self::Text,
            CursorShape::VerticalText => Self::VerticalText,
            CursorShape::Alias => Self::Alias,
            CursorShape::Copy => Self::Copy,
            CursorShape::Move => Self::Move,
            CursorShape::NoDrop => Self::NoDrop,
            CursorShape::NotAllowed => Self::NotAllowed,
            CursorShape::Grab => Self::Grab,
            CursorShape::Grabbing => Self::Grabbing,
            CursorShape::EResize => Self::EResize,
            CursorShape::NResize => Self::NResize,
            CursorShape::NeResize => Self::NeResize,
            CursorShape::NwResize => Self::NwResize,
            CursorShape::SResize => Self::SResize,
            CursorShape::SeResize => Self::SeResize,
            CursorShape::SwResize => Self::SwResize,
            CursorShape::WResize => Self::WResize,
            CursorShape::EwResize => Self::EwResize,
            CursorShape::NsResize => Self::NsResize,
            CursorShape::NeswResize => Self::NeswResize,
            CursorShape::NwseResize => Self::NwseResize,
            CursorShape::ColResize => Self::ColResize,
            CursorShape::RowResize => Self::RowResize,
            CursorShape::AllScroll => Self::AllScroll,
            CursorShape::ZoomIn => Self::ZoomIn,
            CursorShape::ZoomOut => Self::ZoomOut,
            CursorShape::DndAsk => Self::DndAsk,
            CursorShape::AllResize => Self::AllResize,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct TransferId(pub u64);
