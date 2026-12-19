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
//! `smithay` / `wayland-server` types.

use smithay::backend::input::AxisRelativeDirection as SmithayAxisRelativeDirection;
use smithay::backend::input::AxisSource as SmithayAxisSource;
use smithay::input::pointer::CursorIcon as SmithayCursorIcon;
use smithay::output::Subpixel as SmithaySubpixel;
use smithay::reexports::wayland_protocols::wp::content_type::v1::server::wp_content_type_v1::Type as SmithayContentType;
use smithay::reexports::wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_device_v1::Shape as SmithayCursorShape;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1::Lifetime as SmithayPointerConstraintLifetime;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2 as server_pad_ring;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2 as server_pad_strip;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2 as server_pad;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2 as server_tool;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2 as server_tablet;
use smithay::reexports::wayland_protocols::wp::text_input::zv1::server::zwp_text_input_v1::ContentPurpose as SmithayTextInputV1ContentPurpose;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_v3::ChangeCause as SmithayTextInputChangeCause;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_v3::ContentPurpose as SmithayTextInputContentPurpose;
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as XdgDecorationMode;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::State as XdgToplevelState;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::WmCapabilities as XdgWmCapabilities;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration::Mode as KdeDecorationMode;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_output::Transform as SmithayWlTransform;
use smithay::reexports::wayland_server::protocol::wl_shm::Format as SmithayBufferFormat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils;
use smithay::utils::Coordinate;
use smithay::utils::Transform as SmithayTransform;
use smithay::wayland::compositor;
use smithay::wayland::compositor::RectangleKind as SmithayRectangleKind;
use smithay::wayland::compositor::RegionAttributes;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::PositionerState;
use smithay::wayland::shell::xdg::ToplevelStateSet;
use smithay::wayland::shell::xdg::WmCapabilitySet;
use smithay::wayland::shm::BufferData as SmithayBufferData;
use smithay::wayland::single_pixel_buffer::SinglePixelBufferUserData as SmithaySinglePixelBuffer;
use smithay::wayland::viewporter::ViewportCachedState;

use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::tablet::TabletBusType;
use wprs_protocol::serialization::tablet::TabletButtonState;
use wprs_protocol::serialization::tablet::TabletPadSource;
use wprs_protocol::serialization::tablet::TabletToolCapability;
use wprs_protocol::serialization::tablet::TabletToolType;
use wprs_protocol::serialization::wayland::AxisRelativeDirection;
use wprs_protocol::serialization::wayland::AxisSource;
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::ContentType;
use wprs_protocol::serialization::wayland::CursorShape;
use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
use wprs_protocol::serialization::wayland::RectangleKind;
use wprs_protocol::serialization::wayland::Region;
use wprs_protocol::serialization::wayland::RegionRect;
use wprs_protocol::serialization::wayland::SinglePixelBuffer;
use wprs_protocol::serialization::wayland::Subpixel;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::TextInputChangeCause;
use wprs_protocol::serialization::wayland::TextInputContentPurpose;
use wprs_protocol::serialization::wayland::Transform;
use wprs_protocol::serialization::wayland::ViewportState;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::DecorationMode;
use wprs_protocol::serialization::xdg_shell::WindowState;
use wprs_protocol::serialization::xdg_shell::XdgPopupState;
use wprs_protocol::serialization::xdg_shell::XdgPositioner;
use wprs_protocol::serialization::xdg_shell::WmCapabilities;
use crate::server::smithay_handlers::ClientState;

/// Infallible conversion from a `smithay` / `wayland-server` value into a
/// wire protocol value.
pub trait FromSmithay<T>: Sized {
    fn from_smithay(value: T) -> Self;
}

/// Fallible conversion from a `smithay` / `wayland-server` value into a
/// wire protocol value.
pub trait TryFromSmithay<T>: Sized {
    fn try_from_smithay(value: T) -> Result<Self>;
}

/// Infallible conversion from a wire protocol value into a `smithay` /
/// `wayland-server` value.
pub trait IntoSmithay<T>: Sized {
    fn into_smithay(self) -> T;
}

impl<N, T> IntoSmithay<utils::Point<N, T>> for Point<N> {
    #[inline]
    fn into_smithay(self) -> utils::Point<N, T> {
        <(N, N)>::from(self).into()
    }
}

impl<N, T> FromSmithay<utils::Point<N, T>> for Point<N> {
    #[inline]
    fn from_smithay(point: utils::Point<N, T>) -> Self {
        <(N, N)>::from(point).into()
    }
}

impl<N: Coordinate, T> IntoSmithay<utils::Size<N, T>> for Size<N> {
    #[inline]
    fn into_smithay(self) -> utils::Size<N, T> {
        <(N, N)>::from(self).into()
    }
}

impl<N, T> FromSmithay<utils::Size<N, T>> for Size<N> {
    #[inline]
    fn from_smithay(size: utils::Size<N, T>) -> Self {
        <(N, N)>::from(size).into()
    }
}

impl<N: Coordinate, T> IntoSmithay<utils::Rectangle<N, T>> for Rectangle<N> {
    #[inline]
    fn into_smithay(self) -> utils::Rectangle<N, T> {
        utils::Rectangle::new(self.loc.into_smithay(), self.size.into_smithay())
    }
}

impl<N, T> FromSmithay<utils::Rectangle<N, T>> for Rectangle<N> {
    #[inline]
    fn from_smithay(rect: utils::Rectangle<N, T>) -> Self {
        Self {
            loc: Point::from_smithay(rect.loc),
            size: Size::from_smithay(rect.size),
        }
    }
}

/// Server-side [`ClientId`] extraction from a Smithay `Client`.
pub trait ClientIdExt {
    fn from_client(client: &Client) -> ClientId;
}

impl ClientIdExt for ClientId {
    fn from_client(client: &Client) -> Self {
        client
            .get_data::<ClientState>()
            .expect("Wayland client missing ClientState")
            .id()
    }
}

/// Server-side [`WlSurfaceId`] extraction from Smithay surface objects.
pub trait WlSurfaceIdExt {
    /// Returns the collision-free monotonic ID stored in `surface_data`,
    /// assigning one on first access.
    ///
    /// Call this instead of [`Self::from_surface`] when already inside a
    /// `compositor::with_states` or `compositor::with_surface_tree_*`
    /// callback for the same surface, because `compositor::with_states`
    /// locks a non-reentrant per-surface mutex.
    fn from_surface_data(surface_data: &SurfaceData) -> WlSurfaceId;
    fn from_surface(wl_surface: &WlSurface) -> WlSurfaceId;
}

impl WlSurfaceIdExt for WlSurfaceId {
    fn from_surface_data(surface_data: &SurfaceData) -> Self {
        *surface_data.data_map.get_or_insert_threadsafe(Self::next)
    }

    fn from_surface(wl_surface: &WlSurface) -> Self {
        compositor::with_states(wl_surface, Self::from_surface_data)
    }
}

/// Server-side [`ClientSurface`] extraction from a Smithay `WlSurface`.
pub trait ClientSurfaceExt {
    fn from_surface(wl_surface: &WlSurface) -> Result<ClientSurface>;
}

impl ClientSurfaceExt for ClientSurface {
    fn from_surface(wl_surface: &WlSurface) -> Result<Self> {
        Ok(Self {
            client: ClientId::from_client(&wl_surface.client().location(loc!())?),
            surface: WlSurfaceId::from_surface(wl_surface),
        })
    }
}

/// Server-side [`SurfaceState`] helpers bridging Smithay surfaces and buffers.
pub trait SurfaceStateExt {
    fn from_surface(surface: &WlSurface, buffer: Option<BufferAssignment>) -> Result<SurfaceState>;
    fn set_smithay_external_buffer(
        &mut self,
        metadata: &SmithayBufferData,
    ) -> Result<BufferMetadata>;
}

impl SurfaceStateExt for SurfaceState {
    fn from_surface(surface: &WlSurface, buffer: Option<BufferAssignment>) -> Result<Self> {
        Ok(Self::new(
            ClientId::from_client(&surface.client().location(loc!())?),
            WlSurfaceId::from_surface(surface),
            buffer,
        ))
    }

    fn set_smithay_external_buffer(
        &mut self,
        metadata: &SmithayBufferData,
    ) -> Result<BufferMetadata> {
        let metadata = BufferMetadata::try_from_smithay(metadata).location(loc!())?;
        self.set_external_buffer(metadata)
    }
}

/// Server-side [`XdgPopupState`] construction from a Smithay `PopupSurface`.
pub trait XdgPopupStateExt {
    fn from_popup(popup: &PopupSurface, positioner: &PositionerState) -> Result<XdgPopupState>;
}

impl XdgPopupStateExt for XdgPopupState {
    fn from_popup(popup: &PopupSurface, positioner: &PositionerState) -> Result<Self> {
        Ok(Self {
            parent_surface_id: WlSurfaceId::from_surface(
                &popup.get_parent_surface().location(loc!())?,
            ),
            positioner: XdgPositioner::from_smithay(positioner),
            grab_serial: None,
            reposition_token: None,
        })
    }
}

impl FromSmithay<&PositionerState> for XdgPositioner {
    fn from_smithay(positioner: &PositionerState) -> Self {
        Self {
            width: positioner.rect_size.w,
            height: positioner.rect_size.h,
            anchor_rect: Rectangle::from_smithay(positioner.anchor_rect),
            anchor_edges: positioner.anchor_edges.into(),
            gravity: positioner.gravity.into(),
            constraint_adjustment: positioner.constraint_adjustment.into(),
            offset: Point::from_smithay(positioner.offset),
            reactive: positioner.reactive,
            parent_size: positioner.parent_size.map(Size::from_smithay),
            parent_configure: positioner.parent_configure.map(Into::into),
        }
    }
}

impl IntoSmithay<XdgDecorationMode> for DecorationMode {
    fn into_smithay(self) -> XdgDecorationMode {
        match self {
            Self::Client => XdgDecorationMode::ClientSide,
            Self::Server => XdgDecorationMode::ServerSide,
        }
    }
}

impl TryFromSmithay<XdgDecorationMode> for DecorationMode {
    fn try_from_smithay(decoration_mode: XdgDecorationMode) -> Result<Self> {
        match decoration_mode {
            XdgDecorationMode::ClientSide => Ok(Self::Client),
            XdgDecorationMode::ServerSide => Ok(Self::Server),
            _ => Err(anyhow!("unknown decoration mode {decoration_mode:?}")),
        }
    }
}

impl TryFromSmithay<KdeDecorationMode> for DecorationMode {
    fn try_from_smithay(decoration_mode: KdeDecorationMode) -> Result<Self> {
        match decoration_mode {
            KdeDecorationMode::Client => Ok(Self::Client),
            KdeDecorationMode::Server => Ok(Self::Server),
            _ => Err(anyhow!("unknown decoration mode {decoration_mode:?}")),
        }
    }
}

impl IntoSmithay<ToplevelStateSet> for WindowState {
    fn into_smithay(self) -> ToplevelStateSet {
        let mut states = ToplevelStateSet::default();
        let bits = self.bits();
        let window_states = Self::from_bits_truncate(bits);
        if bits != window_states.bits() {
            warn!(
                unknown_bits = bits & !window_states.bits(),
                "Dropping unknown wire WindowState bits in toplevel configure."
            );
        }
        if window_states.contains(Self::MAXIMIZED) {
            states.set(XdgToplevelState::Maximized);
        }
        if window_states.contains(Self::FULLSCREEN) {
            states.set(XdgToplevelState::Fullscreen);
        }
        if window_states.contains(Self::RESIZING) {
            states.set(XdgToplevelState::Resizing);
        }
        if window_states.contains(Self::ACTIVATED) {
            states.set(XdgToplevelState::Activated);
        }
        if window_states.contains(Self::TILED_LEFT) {
            states.set(XdgToplevelState::TiledLeft);
        }
        if window_states.contains(Self::TILED_RIGHT) {
            states.set(XdgToplevelState::TiledRight);
        }
        if window_states.contains(Self::TILED_TOP) {
            states.set(XdgToplevelState::TiledTop);
        }
        if window_states.contains(Self::TILED_BOTTOM) {
            states.set(XdgToplevelState::TiledBottom);
        }
        if window_states.contains(Self::SUSPENDED) {
            states.set(XdgToplevelState::Suspended);
        }
        states
    }
}

impl IntoSmithay<WmCapabilitySet> for WmCapabilities {
    fn into_smithay(self) -> WmCapabilitySet {
        let mut capabilities = WmCapabilitySet::default();
        let bits = self.bits();
        let known = Self::from_bits_truncate(bits);
        if bits != known.bits() {
            warn!(
                unknown_bits = bits & !known.bits(),
                "Dropping unknown wire WmCapabilities bits in toplevel configure."
            );
        }
        if known.contains(Self::WINDOW_MENU) {
            capabilities.set(XdgWmCapabilities::WindowMenu);
        }
        if known.contains(Self::MAXIMIZE) {
            capabilities.set(XdgWmCapabilities::Maximize);
        }
        if known.contains(Self::FULLSCREEN) {
            capabilities.set(XdgWmCapabilities::Fullscreen);
        }
        if known.contains(Self::MINIMIZE) {
            capabilities.set(XdgWmCapabilities::Minimize);
        }
        capabilities
    }
}

impl TryFromSmithay<SmithayBufferFormat> for BufferFormat {
    fn try_from_smithay(format: SmithayBufferFormat) -> Result<Self> {
        match format {
            SmithayBufferFormat::Argb8888 => Ok(Self::Argb8888),
            SmithayBufferFormat::Xrgb8888 => Ok(Self::Xrgb8888),
            _ => bail!("invalid buffer format {format:?}"),
        }
    }
}

impl TryFromSmithay<&SmithayBufferData> for BufferMetadata {
    fn try_from_smithay(spec: &SmithayBufferData) -> Result<Self> {
        let metadata = Self {
            width: spec.width,
            height: spec.height,
            stride: spec.stride,
            format: BufferFormat::try_from_smithay(spec.format).location(loc!())?,
        };
        metadata.validate().location(loc!())?;
        Ok(metadata)
    }
}

impl FromSmithay<&SmithaySinglePixelBuffer> for SinglePixelBuffer {
    fn from_smithay(spb: &SmithaySinglePixelBuffer) -> Self {
        Self {
            r: spb.r,
            g: spb.g,
            b: spb.b,
            a: spb.a,
        }
    }
}

impl IntoSmithay<SmithayAxisRelativeDirection> for AxisRelativeDirection {
    fn into_smithay(self) -> SmithayAxisRelativeDirection {
        match self {
            Self::Identical => SmithayAxisRelativeDirection::Identical,
            Self::Inverted => SmithayAxisRelativeDirection::Inverted,
        }
    }
}

impl IntoSmithay<SmithayAxisSource> for AxisSource {
    fn into_smithay(self) -> SmithayAxisSource {
        match self {
            Self::Wheel => SmithayAxisSource::Wheel,
            Self::Finger => SmithayAxisSource::Finger,
            Self::Continuous => SmithayAxisSource::Continuous,
            Self::WheelTilt => SmithayAxisSource::WheelTilt,
        }
    }
}

impl FromSmithay<&SmithayRectangleKind> for RectangleKind {
    fn from_smithay(kind: &SmithayRectangleKind) -> Self {
        match kind {
            SmithayRectangleKind::Add => Self::Add,
            SmithayRectangleKind::Subtract => Self::Subtract,
        }
    }
}

impl FromSmithay<&RegionAttributes> for Region {
    fn from_smithay(region: &RegionAttributes) -> Self {
        Self::from_rects(region.rects.iter().map(|(kind, rect)| RegionRect {
            kind: RectangleKind::from_smithay(kind),
            rect: Rectangle::from_smithay(*rect),
        }))
    }
}

impl FromSmithay<SmithayTransform> for Transform {
    fn from_smithay(transform: SmithayTransform) -> Self {
        match transform {
            SmithayTransform::Normal => Self::Normal,
            SmithayTransform::_90 => Self::_90,
            SmithayTransform::_180 => Self::_180,
            SmithayTransform::_270 => Self::_270,
            SmithayTransform::Flipped => Self::Flipped,
            SmithayTransform::Flipped90 => Self::Flipped90,
            SmithayTransform::Flipped180 => Self::Flipped180,
            SmithayTransform::Flipped270 => Self::Flipped270,
        }
    }
}

impl FromSmithay<SmithayWlTransform> for Transform {
    fn from_smithay(transform: SmithayWlTransform) -> Self {
        match transform {
            SmithayWlTransform::Normal => Self::Normal,
            SmithayWlTransform::_90 => Self::_90,
            SmithayWlTransform::_180 => Self::_180,
            SmithayWlTransform::_270 => Self::_270,
            SmithayWlTransform::Flipped => Self::Flipped,
            SmithayWlTransform::Flipped90 => Self::Flipped90,
            SmithayWlTransform::Flipped180 => Self::Flipped180,
            SmithayWlTransform::Flipped270 => Self::Flipped270,
            _ => {
                warn!("Unknown transformation {transform:?}, using Normal instead.");
                Self::Normal
            },
        }
    }
}

impl IntoSmithay<SmithayTransform> for Transform {
    fn into_smithay(self) -> SmithayTransform {
        match self {
            Self::Normal => SmithayTransform::Normal,
            Self::_90 => SmithayTransform::_90,
            Self::_180 => SmithayTransform::_180,
            Self::_270 => SmithayTransform::_270,
            Self::Flipped => SmithayTransform::Flipped,
            Self::Flipped90 => SmithayTransform::Flipped90,
            Self::Flipped180 => SmithayTransform::Flipped180,
            Self::Flipped270 => SmithayTransform::Flipped270,
        }
    }
}

impl FromSmithay<SmithayCursorIcon> for CursorShape {
    fn from_smithay(icon: SmithayCursorIcon) -> Self {
        match icon {
            SmithayCursorIcon::Default => Self::Default,
            SmithayCursorIcon::ContextMenu => Self::ContextMenu,
            SmithayCursorIcon::Help => Self::Help,
            SmithayCursorIcon::Pointer => Self::Pointer,
            SmithayCursorIcon::Progress => Self::Progress,
            SmithayCursorIcon::Wait => Self::Wait,
            SmithayCursorIcon::Cell => Self::Cell,
            SmithayCursorIcon::Crosshair => Self::Crosshair,
            SmithayCursorIcon::Text => Self::Text,
            SmithayCursorIcon::VerticalText => Self::VerticalText,
            SmithayCursorIcon::Alias => Self::Alias,
            SmithayCursorIcon::Copy => Self::Copy,
            SmithayCursorIcon::Move => Self::Move,
            SmithayCursorIcon::NoDrop => Self::NoDrop,
            SmithayCursorIcon::NotAllowed => Self::NotAllowed,
            SmithayCursorIcon::Grab => Self::Grab,
            SmithayCursorIcon::Grabbing => Self::Grabbing,
            SmithayCursorIcon::EResize => Self::EResize,
            SmithayCursorIcon::NResize => Self::NResize,
            SmithayCursorIcon::NeResize => Self::NeResize,
            SmithayCursorIcon::NwResize => Self::NwResize,
            SmithayCursorIcon::SResize => Self::SResize,
            SmithayCursorIcon::SeResize => Self::SeResize,
            SmithayCursorIcon::SwResize => Self::SwResize,
            SmithayCursorIcon::WResize => Self::WResize,
            SmithayCursorIcon::EwResize => Self::EwResize,
            SmithayCursorIcon::NsResize => Self::NsResize,
            SmithayCursorIcon::NeswResize => Self::NeswResize,
            SmithayCursorIcon::NwseResize => Self::NwseResize,
            SmithayCursorIcon::ColResize => Self::ColResize,
            SmithayCursorIcon::RowResize => Self::RowResize,
            SmithayCursorIcon::AllScroll => Self::AllScroll,
            SmithayCursorIcon::ZoomIn => Self::ZoomIn,
            SmithayCursorIcon::ZoomOut => Self::ZoomOut,
            SmithayCursorIcon::DndAsk => Self::DndAsk,
            SmithayCursorIcon::AllResize => Self::AllResize,
            _ => {
                warn!("Unknown cursor icon {icon:?}, using Default instead.");
                Self::Default
            },
        }
    }
}

impl IntoSmithay<SmithayCursorIcon> for CursorShape {
    fn into_smithay(self) -> SmithayCursorIcon {
        match self {
            Self::Default => SmithayCursorIcon::Default,
            Self::ContextMenu => SmithayCursorIcon::ContextMenu,
            Self::Help => SmithayCursorIcon::Help,
            Self::Pointer => SmithayCursorIcon::Pointer,
            Self::Progress => SmithayCursorIcon::Progress,
            Self::Wait => SmithayCursorIcon::Wait,
            Self::Cell => SmithayCursorIcon::Cell,
            Self::Crosshair => SmithayCursorIcon::Crosshair,
            Self::Text => SmithayCursorIcon::Text,
            Self::VerticalText => SmithayCursorIcon::VerticalText,
            Self::Alias => SmithayCursorIcon::Alias,
            Self::Copy => SmithayCursorIcon::Copy,
            Self::Move => SmithayCursorIcon::Move,
            Self::NoDrop => SmithayCursorIcon::NoDrop,
            Self::NotAllowed => SmithayCursorIcon::NotAllowed,
            Self::Grab => SmithayCursorIcon::Grab,
            Self::Grabbing => SmithayCursorIcon::Grabbing,
            Self::EResize => SmithayCursorIcon::EResize,
            Self::NResize => SmithayCursorIcon::NResize,
            Self::NeResize => SmithayCursorIcon::NeResize,
            Self::NwResize => SmithayCursorIcon::NwResize,
            Self::SResize => SmithayCursorIcon::SResize,
            Self::SeResize => SmithayCursorIcon::SeResize,
            Self::SwResize => SmithayCursorIcon::SwResize,
            Self::WResize => SmithayCursorIcon::WResize,
            Self::EwResize => SmithayCursorIcon::EwResize,
            Self::NsResize => SmithayCursorIcon::NsResize,
            Self::NeswResize => SmithayCursorIcon::NeswResize,
            Self::NwseResize => SmithayCursorIcon::NwseResize,
            Self::ColResize => SmithayCursorIcon::ColResize,
            Self::RowResize => SmithayCursorIcon::RowResize,
            Self::AllScroll => SmithayCursorIcon::AllScroll,
            Self::ZoomIn => SmithayCursorIcon::ZoomIn,
            Self::ZoomOut => SmithayCursorIcon::ZoomOut,
            Self::DndAsk => SmithayCursorIcon::DndAsk,
            Self::AllResize => SmithayCursorIcon::AllResize,
        }
    }
}

impl FromSmithay<SmithayCursorShape> for CursorShape {
    fn from_smithay(shape: SmithayCursorShape) -> Self {
        match shape {
            SmithayCursorShape::Default => Self::Default,
            SmithayCursorShape::ContextMenu => Self::ContextMenu,
            SmithayCursorShape::Help => Self::Help,
            SmithayCursorShape::Pointer => Self::Pointer,
            SmithayCursorShape::Progress => Self::Progress,
            SmithayCursorShape::Wait => Self::Wait,
            SmithayCursorShape::Cell => Self::Cell,
            SmithayCursorShape::Crosshair => Self::Crosshair,
            SmithayCursorShape::Text => Self::Text,
            SmithayCursorShape::VerticalText => Self::VerticalText,
            SmithayCursorShape::Alias => Self::Alias,
            SmithayCursorShape::Copy => Self::Copy,
            SmithayCursorShape::Move => Self::Move,
            SmithayCursorShape::NoDrop => Self::NoDrop,
            SmithayCursorShape::NotAllowed => Self::NotAllowed,
            SmithayCursorShape::Grab => Self::Grab,
            SmithayCursorShape::Grabbing => Self::Grabbing,
            SmithayCursorShape::EResize => Self::EResize,
            SmithayCursorShape::NResize => Self::NResize,
            SmithayCursorShape::NeResize => Self::NeResize,
            SmithayCursorShape::NwResize => Self::NwResize,
            SmithayCursorShape::SResize => Self::SResize,
            SmithayCursorShape::SeResize => Self::SeResize,
            SmithayCursorShape::SwResize => Self::SwResize,
            SmithayCursorShape::WResize => Self::WResize,
            SmithayCursorShape::EwResize => Self::EwResize,
            SmithayCursorShape::NsResize => Self::NsResize,
            SmithayCursorShape::NeswResize => Self::NeswResize,
            SmithayCursorShape::NwseResize => Self::NwseResize,
            SmithayCursorShape::ColResize => Self::ColResize,
            SmithayCursorShape::RowResize => Self::RowResize,
            SmithayCursorShape::AllScroll => Self::AllScroll,
            SmithayCursorShape::ZoomIn => Self::ZoomIn,
            SmithayCursorShape::ZoomOut => Self::ZoomOut,
            SmithayCursorShape::DndAsk => Self::DndAsk,
            SmithayCursorShape::AllResize => Self::AllResize,
            _ => {
                warn!("Unknown server cursor shape {shape:?}, using Default instead.");
                Self::Default
            },
        }
    }
}

impl IntoSmithay<SmithayCursorShape> for CursorShape {
    fn into_smithay(self) -> SmithayCursorShape {
        match self {
            Self::Default => SmithayCursorShape::Default,
            Self::ContextMenu => SmithayCursorShape::ContextMenu,
            Self::Help => SmithayCursorShape::Help,
            Self::Pointer => SmithayCursorShape::Pointer,
            Self::Progress => SmithayCursorShape::Progress,
            Self::Wait => SmithayCursorShape::Wait,
            Self::Cell => SmithayCursorShape::Cell,
            Self::Crosshair => SmithayCursorShape::Crosshair,
            Self::Text => SmithayCursorShape::Text,
            Self::VerticalText => SmithayCursorShape::VerticalText,
            Self::Alias => SmithayCursorShape::Alias,
            Self::Copy => SmithayCursorShape::Copy,
            Self::Move => SmithayCursorShape::Move,
            Self::NoDrop => SmithayCursorShape::NoDrop,
            Self::NotAllowed => SmithayCursorShape::NotAllowed,
            Self::Grab => SmithayCursorShape::Grab,
            Self::Grabbing => SmithayCursorShape::Grabbing,
            Self::EResize => SmithayCursorShape::EResize,
            Self::NResize => SmithayCursorShape::NResize,
            Self::NeResize => SmithayCursorShape::NeResize,
            Self::NwResize => SmithayCursorShape::NwResize,
            Self::SResize => SmithayCursorShape::SResize,
            Self::SeResize => SmithayCursorShape::SeResize,
            Self::SwResize => SmithayCursorShape::SwResize,
            Self::WResize => SmithayCursorShape::WResize,
            Self::EwResize => SmithayCursorShape::EwResize,
            Self::NsResize => SmithayCursorShape::NsResize,
            Self::NeswResize => SmithayCursorShape::NeswResize,
            Self::NwseResize => SmithayCursorShape::NwseResize,
            Self::ColResize => SmithayCursorShape::ColResize,
            Self::RowResize => SmithayCursorShape::RowResize,
            Self::AllScroll => SmithayCursorShape::AllScroll,
            Self::ZoomIn => SmithayCursorShape::ZoomIn,
            Self::ZoomOut => SmithayCursorShape::ZoomOut,
            Self::DndAsk => SmithayCursorShape::DndAsk,
            Self::AllResize => SmithayCursorShape::AllResize,
        }
    }
}

impl FromSmithay<SmithayContentType> for ContentType {
    fn from_smithay(content_type: SmithayContentType) -> Self {
        match content_type {
            SmithayContentType::None => Self::None,
            SmithayContentType::Photo => Self::Photo,
            SmithayContentType::Video => Self::Video,
            SmithayContentType::Game => Self::Game,
            _ => {
                warn!("Unknown content type {content_type:?}, using None instead.");
                Self::None
            },
        }
    }
}

impl IntoSmithay<SmithayContentType> for ContentType {
    fn into_smithay(self) -> SmithayContentType {
        match self {
            Self::None => SmithayContentType::None,
            Self::Photo => SmithayContentType::Photo,
            Self::Video => SmithayContentType::Video,
            Self::Game => SmithayContentType::Game,
        }
    }
}

impl TryFromSmithay<SmithayPointerConstraintLifetime> for PointerConstraintLifetime {
    fn try_from_smithay(lifetime: SmithayPointerConstraintLifetime) -> Result<Self> {
        match lifetime {
            SmithayPointerConstraintLifetime::Oneshot => Ok(Self::Oneshot),
            SmithayPointerConstraintLifetime::Persistent => Ok(Self::Persistent),
            _ => bail!("Unknown pointer constraint lifetime {lifetime:?}."),
        }
    }
}

impl FromSmithay<SmithayTextInputChangeCause> for TextInputChangeCause {
    fn from_smithay(cause: SmithayTextInputChangeCause) -> Self {
        match cause {
            SmithayTextInputChangeCause::InputMethod => Self::InputMethod,
            SmithayTextInputChangeCause::Other => Self::Other,
            _ => Self::Other,
        }
    }
}

impl FromSmithay<SmithayTextInputV1ContentPurpose> for TextInputContentPurpose {
    fn from_smithay(purpose: SmithayTextInputV1ContentPurpose) -> Self {
        match purpose {
            SmithayTextInputV1ContentPurpose::Normal => Self::Normal,
            SmithayTextInputV1ContentPurpose::Alpha => Self::Alpha,
            SmithayTextInputV1ContentPurpose::Digits => Self::Digits,
            SmithayTextInputV1ContentPurpose::Number => Self::Number,
            SmithayTextInputV1ContentPurpose::Phone => Self::Phone,
            SmithayTextInputV1ContentPurpose::Url => Self::Url,
            SmithayTextInputV1ContentPurpose::Email => Self::Email,
            SmithayTextInputV1ContentPurpose::Name => Self::Name,
            SmithayTextInputV1ContentPurpose::Password => Self::Password,
            SmithayTextInputV1ContentPurpose::Date => Self::Date,
            SmithayTextInputV1ContentPurpose::Time => Self::Time,
            SmithayTextInputV1ContentPurpose::Datetime => Self::Datetime,
            SmithayTextInputV1ContentPurpose::Terminal => Self::Terminal,
            _ => Self::Normal,
        }
    }
}

impl FromSmithay<SmithayTextInputContentPurpose> for TextInputContentPurpose {
    fn from_smithay(purpose: SmithayTextInputContentPurpose) -> Self {
        match purpose {
            SmithayTextInputContentPurpose::Normal => Self::Normal,
            SmithayTextInputContentPurpose::Alpha => Self::Alpha,
            SmithayTextInputContentPurpose::Digits => Self::Digits,
            SmithayTextInputContentPurpose::Number => Self::Number,
            SmithayTextInputContentPurpose::Phone => Self::Phone,
            SmithayTextInputContentPurpose::Url => Self::Url,
            SmithayTextInputContentPurpose::Email => Self::Email,
            SmithayTextInputContentPurpose::Name => Self::Name,
            SmithayTextInputContentPurpose::Password => Self::Password,
            SmithayTextInputContentPurpose::Pin => Self::Pin,
            SmithayTextInputContentPurpose::Date => Self::Date,
            SmithayTextInputContentPurpose::Time => Self::Time,
            SmithayTextInputContentPurpose::Datetime => Self::Datetime,
            SmithayTextInputContentPurpose::Terminal => Self::Terminal,
            _ => Self::Normal,
        }
    }
}

impl IntoSmithay<SmithaySubpixel> for Subpixel {
    fn into_smithay(self) -> SmithaySubpixel {
        match self {
            Self::Unknown => SmithaySubpixel::Unknown,
            Self::None => SmithaySubpixel::None,
            Self::HorizontalRgb => SmithaySubpixel::HorizontalRgb,
            Self::HorizontalBgr => SmithaySubpixel::HorizontalBgr,
            Self::VerticalRgb => SmithaySubpixel::VerticalRgb,
            Self::VerticalBgr => SmithaySubpixel::VerticalBgr,
        }
    }
}

impl FromSmithay<&ViewportCachedState> for ViewportState {
    fn from_smithay(viewport_state: &ViewportCachedState) -> Self {
        Self {
            src: viewport_state.src.map(Rectangle::from_smithay),
            dst: viewport_state.dst.map(Size::from_smithay),
        }
    }
}

impl IntoSmithay<server_tablet::Bustype> for TabletBusType {
    fn into_smithay(self) -> server_tablet::Bustype {
        match self {
            Self::Usb => server_tablet::Bustype::Usb,
            Self::Bluetooth => server_tablet::Bustype::Bluetooth,
            Self::Virtual => server_tablet::Bustype::Virtual,
            Self::Serial => server_tablet::Bustype::Serial,
            Self::I2c => server_tablet::Bustype::I2c,
        }
    }
}

impl IntoSmithay<server_tool::Type> for TabletToolType {
    fn into_smithay(self) -> server_tool::Type {
        match self {
            Self::Pen => server_tool::Type::Pen,
            Self::Eraser => server_tool::Type::Eraser,
            Self::Brush => server_tool::Type::Brush,
            Self::Pencil => server_tool::Type::Pencil,
            Self::Airbrush => server_tool::Type::Airbrush,
            Self::Finger => server_tool::Type::Finger,
            Self::Mouse => server_tool::Type::Mouse,
            Self::Lens => server_tool::Type::Lens,
        }
    }
}

impl IntoSmithay<server_tool::Capability> for TabletToolCapability {
    fn into_smithay(self) -> server_tool::Capability {
        match self {
            Self::Tilt => server_tool::Capability::Tilt,
            Self::Pressure => server_tool::Capability::Pressure,
            Self::Distance => server_tool::Capability::Distance,
            Self::Rotation => server_tool::Capability::Rotation,
            Self::Slider => server_tool::Capability::Slider,
            Self::Wheel => server_tool::Capability::Wheel,
        }
    }
}

impl IntoSmithay<server_tool::ButtonState> for TabletButtonState {
    fn into_smithay(self) -> server_tool::ButtonState {
        match self {
            Self::Released => server_tool::ButtonState::Released,
            Self::Pressed => server_tool::ButtonState::Pressed,
        }
    }
}

impl IntoSmithay<server_pad::ButtonState> for TabletButtonState {
    fn into_smithay(self) -> server_pad::ButtonState {
        match self {
            Self::Released => server_pad::ButtonState::Released,
            Self::Pressed => server_pad::ButtonState::Pressed,
        }
    }
}

impl IntoSmithay<server_pad_ring::Source> for TabletPadSource {
    fn into_smithay(self) -> server_pad_ring::Source {
        match self {
            Self::Finger => server_pad_ring::Source::Finger,
        }
    }
}

impl IntoSmithay<server_pad_strip::Source> for TabletPadSource {
    fn into_smithay(self) -> server_pad_strip::Source {
        match self {
            Self::Finger => server_pad_strip::Source::Finger,
        }
    }
}

#[cfg(test)]
#[path = "proto_conv_tests.rs"]
mod tests;
