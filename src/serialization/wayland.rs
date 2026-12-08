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

use std::fmt;
use std::fmt::Debug;
use std::num::NonZeroU32;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use anyhow::Error;
use enum_as_inner::EnumAsInner;
use num_enum::IntoPrimitive;
use num_enum::TryFromPrimitive;
use rkyv::Archive;
use rkyv::Deserialize;
use rkyv::Serialize;
use smithay::backend::input::AxisRelativeDirection as SmithayAxisRelativeDirection;
use smithay::backend::input::AxisSource as SmithayAxisSource;
use smithay::input::pointer::CursorIcon as SmithayCursorIcon;
use smithay::output::Subpixel as SmithaySubpixel;
use smithay::reexports::wayland_protocols::wp::content_type::v1::server::wp_content_type_v1::Type as SmithayContentType;
use smithay::reexports::wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_device_v1::Shape as SmithayCursorShape;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1::Lifetime as SmithayPointerConstraintLifetime;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_v3::ChangeCause as SmithayTextInputChangeCause;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_v3::ContentPurpose as SmithayTextInputContentPurpose;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_output::Transform as SmithayWlTransform;
use smithay::reexports::wayland_server::protocol::wl_shm::Format as SmithayBufferFormat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::Transform as SmithayTransform;
use smithay::wayland::compositor;
use smithay::wayland::compositor::RectangleKind as SmithayRectangleKind;
use smithay::wayland::compositor::RegionAttributes;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::shm::BufferData as SmithayBufferData;
use smithay::wayland::single_pixel_buffer::SinglePixelBufferUserData as SmithaySinglePixelBuffer;
use smithay::wayland::viewporter::ViewportCachedState;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::Region as SctkRegion;
use smithay_client_toolkit::output::Mode as SctkMode;
use smithay_client_toolkit::output::OutputInfo as SctkOutputInfo;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Subpixel as SctkSubpixel;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as SctkTransform;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::AxisRelativeDirection as SctkAxisRelativeDirection;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::AxisSource as SctkAxisSource;
use smithay_client_toolkit::reexports::client::protocol::wl_shm::Format as SctkBufferFormat;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_v1::Type as SctkContentType;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as SctkCursorShape;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::Lifetime as SctkPointerConstraintLifetime;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3::ChangeCause as SctkTextInputChangeCause;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3::ContentHint as SctkTextInputContentHint;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3::ContentPurpose as SctkTextInputContentPurpose;
use smithay_client_toolkit::seat::keyboard::RawModifiers as SctkRawModifiers;
use smithay_client_toolkit::seat::keyboard::RepeatInfo as SctkRepeatInfo;
use smithay_client_toolkit::seat::pointer::AxisScroll as SctkAxisScroll;
use smithay_client_toolkit::seat::pointer::PointerEvent as SctkPointerEvent;
use smithay_client_toolkit::seat::pointer::PointerEventKind as SctkPointerEventKind;

use crate::args;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::geometry::Point;
use crate::serialization::geometry::Rectangle;
use crate::serialization::geometry::Size;
use crate::serialization::xdg_shell;

#[derive(
    Archive, Deserialize, Serialize, Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd,
)]
pub struct WlSurfaceId(pub u64);

impl WlSurfaceId {
    fn next() -> Self {
        static NEXT_SURFACE_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_SURFACE_ID.fetch_add(1, Ordering::Relaxed);
        assert!(id != 0, "WlSurfaceId counter overflowed u64");
        Self(id)
    }

    /// Returns the collision-free monotonic ID stored in `surface_data`,
    /// assigning one on first access.
    ///
    /// Call this instead of [`Self::new`] when already inside a
    /// `compositor::with_states` or `compositor::with_surface_tree_*`
    /// callback for the same surface, because `compositor::with_states`
    /// locks a non-reentrant per-surface mutex.
    pub fn from_surface_data(surface_data: &SurfaceData) -> Self {
        *surface_data.data_map.get_or_insert_threadsafe(Self::next)
    }

    pub fn new(wl_surface: &WlSurface) -> Self {
        compositor::with_states(wl_surface, Self::from_surface_data)
    }
}

#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ClientSurface {
    pub client: ClientId,
    pub surface: WlSurfaceId,
}

impl ClientSurface {
    pub fn new(wl_surface: &WlSurface) -> Result<Self> {
        Ok(Self {
            client: ClientId::new(&wl_surface.client().location(loc!())?),
            surface: WlSurfaceId::new(wl_surface),
        })
    }
}

#[derive(Archive, Deserialize, Serialize, Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub struct SubSurfaceId(pub u64);

impl SubSurfaceId {
    pub fn new(subsurface_id: &WlSurfaceId) -> Self {
        Self(subsurface_id.0)
    }
}

#[derive(
    Debug,
    Copy,
    Clone,
    Eq,
    PartialEq,
    EnumAsInner,
    Archive,
    Deserialize,
    Serialize,
    IntoPrimitive,
    TryFromPrimitive,
)]
#[repr(u8)]
pub enum BufferFormat {
    Argb8888 = 0,
    Xrgb8888 = 1,
}

/// Wire video codec identifier for [`crate::serialization::framing::VideoFrame`].
///
/// Explicit numeric discriminants allow adding hardware-accelerated codecs
/// (such as H.264/H.265) without altering the surrounding framing layout.
#[derive(
    Archive,
    Deserialize,
    Serialize,
    serde_derive::Deserialize,
    serde_derive::Serialize,
    Debug,
    Copy,
    Clone,
    Eq,
    PartialEq,
    Hash,
    IntoPrimitive,
    TryFromPrimitive,
)]
#[repr(u8)]
pub enum VideoCodec {
    Av1 = 1,
}

/// Color matrix and quantization range carried by [`crate::serialization::framing::VideoFrame`].
#[derive(
    Archive,
    Deserialize,
    Serialize,
    Debug,
    Copy,
    Clone,
    Eq,
    PartialEq,
    Hash,
    Default,
    IntoPrimitive,
    TryFromPrimitive,
)]
#[repr(u8)]
pub enum VideoColorSpace {
    Bt709Limited = 0,
    #[default]
    Bt709Full = 1,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct BufferMetadata {
    pub width: i32,
    pub height: i32,
    pub stride: i32,
    pub format: BufferFormat,
}

impl TryFrom<SmithayBufferFormat> for BufferFormat {
    type Error = Error;
    fn try_from(format: SmithayBufferFormat) -> Result<Self> {
        match format {
            SmithayBufferFormat::Argb8888 => Ok(Self::Argb8888),
            SmithayBufferFormat::Xrgb8888 => Ok(Self::Xrgb8888),
            _ => bail!("invalid buffer format {format:?}"),
        }
    }
}

impl TryFrom<SctkBufferFormat> for BufferFormat {
    type Error = Error;
    fn try_from(format: SctkBufferFormat) -> Result<Self> {
        match format {
            SctkBufferFormat::Argb8888 => Ok(Self::Argb8888),
            SctkBufferFormat::Xrgb8888 => Ok(Self::Xrgb8888),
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

impl TryFrom<&SmithayBufferData> for BufferMetadata {
    type Error = Error;

    fn try_from(spec: &SmithayBufferData) -> Result<Self> {
        let metadata = Self {
            width: spec.width,
            height: spec.height,
            stride: spec.stride,
            format: spec.format.try_into().location(loc!())?,
        };
        metadata.validate().location(loc!())?;
        Ok(metadata)
    }
}

impl BufferMetadata {
    /// Validates positive dimensions, 4-byte-aligned stride `>= width * 4`, and
    /// a single buffer's signed 32-bit `wl_shm` byte size (leaving 63 bytes of
    /// headroom so rounding that single buffer up to 64-byte slot alignment fits
    /// in `i32`; does not bound the shared `SlotPool` across multiple buffers),
    /// returning total buffer pixels (`height * stride / 4`).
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

/// Premultiplied 32-bit unsigned normalized RGBA color for
/// `wp_single_pixel_buffer_v1` (`0` = 0%, `u32::MAX` = 100%).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Archive, Deserialize, Serialize)]
pub struct SinglePixelBuffer {
    pub r: u32,
    pub g: u32,
    pub b: u32,
    pub a: u32,
}

impl SinglePixelBuffer {
    /// Converts this premultiplied 32-bit RGBA color into a 1x1 `wl_shm` BGRA8
    /// pixel and format (`Argb8888` when `a < u32::MAX`, otherwise `Xrgb8888`)
    /// using exact rounded scaling.
    #[inline]
    pub const fn to_bgra8(&self) -> ([u8; 4], BufferFormat) {
        const fn scale(v: u32) -> u8 {
            ((v as u64 * 255 + (u32::MAX as u64 / 2)) / u32::MAX as u64) as u8
        }

        let format = if self.a < u32::MAX {
            BufferFormat::Argb8888
        } else {
            BufferFormat::Xrgb8888
        };
        (
            [scale(self.b), scale(self.g), scale(self.r), scale(self.a)],
            format,
        )
    }
}

impl From<&SmithaySinglePixelBuffer> for SinglePixelBuffer {
    fn from(spb: &SmithaySinglePixelBuffer) -> Self {
        Self {
            r: spb.r,
            g: spb.g,
            b: spb.b,
            a: spb.a,
        }
    }
}

/// Maximum pixel edge length accepted for a square `xdg_toplevel_icon_v1` buffer.
pub const MAX_TOPLEVEL_ICON_DIM: u32 = 512;

/// Maximum number of pixel buffers carried by a single [`ToplevelIcon`].
pub const MAX_TOPLEVEL_ICON_BUFFERS: usize = 8;

/// Maximum number of preferred icon sizes forwarded via
/// [`crate::serialization::Event::ToplevelIconSizes`].
pub const MAX_TOPLEVEL_ICON_SIZES: usize = 32;

/// Default preferred logical icon sizes advertised by `wprsd` before a
/// connected `wprsc` reports the host compositor's `xdg_toplevel_icon_manager_v1`
/// sizes.
pub const DEFAULT_TOPLEVEL_ICON_SIZES: [u32; 6] = [16, 24, 32, 48, 64, 128];

/// Filters out zero entries, deduplicates while preserving order, and caps
/// preferred `xdg_toplevel_icon_manager_v1` icon sizes at
/// [`MAX_TOPLEVEL_ICON_SIZES`].
pub fn sanitize_toplevel_icon_sizes(sizes: impl IntoIterator<Item = u32>) -> Vec<u32> {
    let mut out = Vec::new();
    for size in sizes {
        if size == 0 || size > i32::MAX as u32 {
            continue;
        }
        if out.len() >= MAX_TOPLEVEL_ICON_SIZES {
            break;
        }
        if !out.contains(&size) {
            out.push(size);
        }
    }
    out
}

/// Tightly packed square pixel buffer for an `xdg_toplevel_icon_v1` icon.
#[derive(Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ToplevelIconBuffer {
    pub size: u32,
    pub scale: u32,
    pub format: BufferFormat,
    pub data: Vec<u8>,
}

impl ToplevelIconBuffer {
    /// Validates `1 <= size <= MAX_TOPLEVEL_ICON_DIM`, `scale >= 1`,
    /// `size % scale == 0`, and packed byte length `size * size * 4`.
    pub fn validate(&self) -> Result<()> {
        if self.size == 0 || self.size > MAX_TOPLEVEL_ICON_DIM {
            bail!(
                "Invalid toplevel icon dimension {}: expected 1..={MAX_TOPLEVEL_ICON_DIM}.",
                self.size
            );
        }
        if self.scale == 0 {
            bail!("Invalid toplevel icon scale 0: expected >= 1.");
        }
        if !self.size.is_multiple_of(self.scale) {
            bail!(
                "Invalid toplevel icon dimension {} not divisible by scale {}.",
                self.size,
                self.scale
            );
        }
        let expected_len = (self.size as usize) * (self.size as usize) * 4;
        if self.data.len() != expected_len {
            bail!(
                "Invalid toplevel icon byte length {}: expected {expected_len} for {}x{}.",
                self.data.len(),
                self.size,
                self.size
            );
        }
        Ok(())
    }
}

impl fmt::Debug for ToplevelIconBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToplevelIconBuffer")
            .field("size", &self.size)
            .field("scale", &self.scale)
            .field("format", &self.format)
            .field("data_len", &self.data.len())
            .finish()
    }
}

/// Window icon name and packed pixel buffers for `xdg_toplevel_icon_v1`.
#[derive(Debug, Default, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ToplevelIcon {
    pub name: Option<String>,
    pub buffers: Vec<ToplevelIconBuffer>,
}

impl ToplevelIcon {
    /// Returns `true` when neither an icon name nor any pixel buffer is set.
    pub fn is_empty(&self) -> bool {
        self.name.is_none() && self.buffers.is_empty()
    }

    /// Validates the buffer count cap and every contained [`ToplevelIconBuffer`].
    pub fn validate(&self) -> Result<()> {
        if self.buffers.len() > MAX_TOPLEVEL_ICON_BUFFERS {
            bail!(
                "Toplevel icon buffer count {} exceeds limit {MAX_TOPLEVEL_ICON_BUFFERS}.",
                self.buffers.len()
            );
        }
        for buffer in &self.buffers {
            buffer.validate().location(loc!())?;
        }
        Ok(())
    }
}

/// Incremental update for an `xdg_toplevel`'s `xdg_toplevel_icon_v1` state.
///
/// Kept as [`Self::Unchanged`] on ordinary per-frame commits so icon pixel
/// buffers are neither cloned nor resent when unchanged, and populated only
/// when the icon changes or on initial/reconnect toplevel sync.
#[derive(Debug, Default, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum ToplevelIconUpdate {
    #[default]
    Unchanged,
    Clear,
    Set(ToplevelIcon),
}

/// Maximum UTF-8 byte length accepted for an `xdg_activation_v1` token.
///
/// Kept well below Wayland's 4096-byte single-message wire limit so
/// `xdg_activation_token_v1.done` and `xdg_activation_v1.activate` messages
/// always fit in a single Wayland socket frame.
pub const MAX_ACTIVATION_TOKEN_LEN: usize = 2048;

/// Maximum UTF-8 byte length accepted for an `xdg_activation_token_v1` `app_id`.
pub const MAX_ACTIVATION_APP_ID_LEN: usize = 512;

/// Maximum number of in-flight `xdg_activation_token_v1` requests awaiting a
/// host compositor `done` event before `wprsd` completes additional requests
/// locally with a fallback token.
pub const MAX_PENDING_ACTIVATION_TOKENS: usize = 64;

/// Returns `Some(token)` when `token` is non-empty, within
/// [`MAX_ACTIVATION_TOKEN_LEN`], and free of interior NUL bytes.
pub fn sanitize_activation_token(token: String) -> Option<String> {
    (!token.is_empty() && token.len() <= MAX_ACTIVATION_TOKEN_LEN && !token.contains('\0'))
        .then_some(token)
}

/// Returns `Some(app_id)` when `app_id` is non-empty, within
/// [`MAX_ACTIVATION_APP_ID_LEN`], and free of interior NUL bytes.
pub fn sanitize_activation_app_id(app_id: String) -> Option<String> {
    (!app_id.is_empty() && app_id.len() <= MAX_ACTIVATION_APP_ID_LEN && !app_id.contains('\0'))
        .then_some(app_id)
}

/// `xdg_activation_v1` requests forwarded from `wprsd` to `wprsc`.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum ActivationRequest {
    CreateToken {
        request_id: u64,
        serial: Option<u32>,
        surface: Option<ClientSurface>,
        app_id: Option<String>,
    },
    Activate {
        token: String,
        surface: ClientSurface,
    },
}

/// Maximum number of `(fourcc, modifier)` pairs accepted in a single
/// [`LocalDmabufHostCaps`] message.
pub const MAX_LOCAL_DMABUF_FORMATS: usize = 4096;

/// Reference to a pixel buffer slot inside a same-kernel shared `memfd` pool
/// transferred out-of-band over the local `SCM_RIGHTS` descriptor side-channel.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct LocalShmBufferRef {
    pub pool_id: u32,
    pub slot_id: u32,
    pub offset: u32,
    pub metadata: BufferMetadata,
    pub frame_seq: u64,
}

/// DRM `(fourcc, modifier)` pair advertised by the host compositor for
/// same-kernel zero-copy `dmabuf` passthrough.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub struct LocalDmabufFormat {
    pub fourcc: u32,
    pub modifier: u64,
}

/// Host compositor `zwp_linux_dmabuf_v1` and `wp_linux_drm_syncobj_manager_v1`
/// capabilities reported by `wprsc` over a local same-kernel connection.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct LocalDmabufHostCaps {
    pub main_device: Option<u64>,
    pub formats: Vec<LocalDmabufFormat>,
    pub supports_explicit_sync: bool,
}

/// Explicit DRM syncobj timeline point forwarded alongside a
/// [`LocalDmabufCommit`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub struct LocalDmabufSyncPoint {
    pub timeline_id: u64,
    pub point: u64,
}

/// Steady-state commit referencing a cached same-kernel `dmabuf` imported once
/// over the `SOCK_SEQPACKET` `SCM_RIGHTS` descriptor side-channel.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct LocalDmabufCommit {
    pub local_buf_id: u64,
    pub width: i32,
    pub height: i32,
    pub frame_seq: u64,
    pub commit_seq: u64,
    pub acquire_sync: Option<LocalDmabufSyncPoint>,
    pub release_sync: Option<LocalDmabufSyncPoint>,
}

// TODO: consider splitting SurfaceState, this only really makes sense for the
// surface state we're sending, not the one we're storing.
#[derive(Debug, Copy, Clone, Eq, PartialEq, EnumAsInner, Archive, Deserialize, Serialize)]
pub enum BufferAssignment {
    New(BufferMetadata),
    LocalShm(LocalShmBufferRef),
    LocalDmabuf(LocalDmabufCommit),
    SinglePixel(SinglePixelBuffer),
    Removed,
}

impl BufferAssignment {
    /// Returns `true` for pixel buffer assignments (`New`, `LocalShm`, or
    /// `LocalDmabuf`) that carry surface-buffer damage semantics.
    #[inline]
    pub const fn is_pixel_buffer(&self) -> bool {
        matches!(
            self,
            Self::New(_) | Self::LocalShm(_) | Self::LocalDmabuf(_)
        )
    }
}

/// Named cursor shape matching `wp_cursor_shape_device_v1::Shape` (v1 & v2)
/// and `cursor_icon::CursorIcon`.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum CursorShape {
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
    /// Introduced in `wp_cursor_shape_v1` version 2.
    DndAsk,
    /// Introduced in `wp_cursor_shape_v1` version 2.
    AllResize,
}

impl CursorShape {
    /// Maps shapes introduced in `wp_cursor_shape_v1` version 2 to their
    /// version 1 fallback when speaking to a version 1 host compositor.
    #[inline]
    pub const fn for_protocol_version(self, version: u32) -> Self {
        if version >= 2 {
            return self;
        }
        match self {
            Self::DndAsk => Self::Copy,
            Self::AllResize => Self::Move,
            shape => shape,
        }
    }

    /// Converts this shape to the client-side `wp_cursor_shape_device_v1::Shape`
    /// supported by a bound `wp_cursor_shape_device_v1` at `version`.
    #[inline]
    pub fn to_wp_shape(self, version: u32) -> SctkCursorShape {
        self.for_protocol_version(version).into()
    }
}

impl From<SmithayCursorIcon> for CursorShape {
    fn from(icon: SmithayCursorIcon) -> Self {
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

impl From<CursorShape> for SmithayCursorIcon {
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

impl From<SmithayCursorShape> for CursorShape {
    fn from(shape: SmithayCursorShape) -> Self {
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

impl From<CursorShape> for SmithayCursorShape {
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

impl From<SctkCursorShape> for CursorShape {
    fn from(shape: SctkCursorShape) -> Self {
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

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum CursorImageStatus {
    Hidden,
    Named(CursorShape),
    Surface {
        client_surface: ClientSurface,
        hotspot: Point<i32>,
    },
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct CursorImage {
    pub serial: Option<u32>,
    pub seq: u64,
    pub status: CursorImageStatus,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum KeyState {
    Released,
    Pressed,
    Repeated,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum RepeatInfo {
    Repeat { rate: NonZeroU32, delay: u32 },
    Disable,
}

impl From<SctkRepeatInfo> for RepeatInfo {
    fn from(info: SctkRepeatInfo) -> Self {
        match info {
            SctkRepeatInfo::Repeat { rate, delay } => Self::Repeat { rate, delay },
            SctkRepeatInfo::Disable => Self::Disable,
        }
    }
}

// Make this a separate struct so we can override debug just for this variant instead of the entire enum.
#[derive(Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct KeyInner {
    pub serial: u32,
    pub raw_code: u32,
    pub state: KeyState,
}

impl fmt::Debug for KeyInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Key")
            .field("serial", &self.serial)
            .field(
                "raw_code",
                if args::get_log_priv_data() {
                    &self.raw_code
                } else {
                    &"<redacted>"
                },
            )
            .field("state", &self.state)
            .finish()
    }
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct RawModifiers {
    pub depressed: u32,
    pub latched: u32,
    pub locked: u32,
}

impl From<SctkRawModifiers> for RawModifiers {
    fn from(modifiers: SctkRawModifiers) -> Self {
        Self {
            depressed: modifiers.depressed,
            latched: modifiers.latched,
            locked: modifiers.locked,
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum KeyboardEvent {
    Enter {
        serial: u32,
        surface_id: WlSurfaceId,
        keycodes: Vec<u32>,
        keysyms: Vec<u32>,
    },
    Leave {
        serial: u32,
    },
    Key(KeyInner),
    RepeatInfo(RepeatInfo),
    Keymap(String),
    Modifiers {
        serial: u32,
        raw_modifiers: RawModifiers,
        layout_index: u32,
    },
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum AxisRelativeDirection {
    #[default]
    Identical,
    Inverted,
}

impl From<SctkAxisRelativeDirection> for AxisRelativeDirection {
    fn from(direction: SctkAxisRelativeDirection) -> Self {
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

impl From<AxisRelativeDirection> for SmithayAxisRelativeDirection {
    fn from(direction: AxisRelativeDirection) -> Self {
        match direction {
            AxisRelativeDirection::Identical => Self::Identical,
            AxisRelativeDirection::Inverted => Self::Inverted,
        }
    }
}

#[derive(Debug, Default, Copy, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub struct AxisScroll {
    pub absolute: f64,
    /// High-resolution wheel scroll steps in units of 1/120th of a detent
    /// (from `wl_pointer::axis_value120` on v8+ or `axis_discrete * 120` on
    /// v5-v7; zero for continuous scrolling).
    pub v120: i32,
    pub relative_direction: AxisRelativeDirection,
    pub stop: bool,
}

impl From<SctkAxisScroll> for AxisScroll {
    fn from(axis_scroll: SctkAxisScroll) -> Self {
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
                .map(Into::into)
                .unwrap_or_default(),
            stop: axis_scroll.stop,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum AxisSource {
    Finger,
    Continuous,
    Wheel,
    WheelTilt,
}

impl From<SctkAxisSource> for AxisSource {
    fn from(axis_source: SctkAxisSource) -> Self {
        match axis_source {
            SctkAxisSource::Wheel => Self::Wheel,
            SctkAxisSource::Finger => Self::Finger,
            SctkAxisSource::Continuous => Self::Continuous,
            SctkAxisSource::WheelTilt => Self::WheelTilt,
            _ => unreachable!("got unknown AxisSource {axis_source:?}"),
        }
    }
}

impl From<AxisSource> for SmithayAxisSource {
    fn from(axis_source: AxisSource) -> Self {
        match axis_source {
            AxisSource::Wheel => Self::Wheel,
            AxisSource::Finger => Self::Finger,
            AxisSource::Continuous => Self::Continuous,
            AxisSource::WheelTilt => Self::WheelTilt,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum PointerEventKind {
    Enter {
        serial: u32,
    },
    Leave {
        serial: u32,
    },
    Motion,
    Press {
        button: u32,
        serial: u32,
    },
    Release {
        button: u32,
        serial: u32,
    },
    Axis {
        horizontal: AxisScroll,
        vertical: AxisScroll,
        source: Option<AxisSource>,
    },
}

impl From<SctkPointerEventKind> for PointerEventKind {
    fn from(event: SctkPointerEventKind) -> Self {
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
                horizontal: horizontal.into(),
                vertical: vertical.into(),
                source: source.map(Into::into),
            },
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub struct PointerEvent {
    pub surface_id: WlSurfaceId,
    pub position: Point<f64>,
    pub kind: PointerEventKind,
}

impl PointerEvent {
    pub fn from_smithay(surface_id: &WlSurfaceId, event: &SctkPointerEvent) -> Self {
        Self {
            surface_id: *surface_id,
            position: event.position.into(),
            kind: event.kind.clone().into(),
        }
    }
}

/// Host `wl_touch` capability and multi-touch input events forwarded from
/// `wprsc` to `wprsd`.
#[derive(Debug, Copy, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum TouchEvent {
    /// Advertises whether at least one host `wl_seat` currently exposes
    /// `wl_seat::Capability::Touch`.
    Capability(bool),
    Down {
        serial: u32,
        time: u32,
        surface_id: WlSurfaceId,
        id: i32,
        position: Point<f64>,
    },
    Up {
        serial: u32,
        time: u32,
        id: i32,
    },
    Motion {
        time: u32,
        id: i32,
        position: Point<f64>,
    },
    Frame,
    Cancel,
    Shape {
        id: i32,
        major: f64,
        minor: f64,
    },
    Orientation {
        id: i32,
        orientation: f64,
    },
}

impl TouchEvent {
    #[inline]
    pub const fn has_finite_floats(&self) -> bool {
        match *self {
            Self::Down { position, .. } | Self::Motion { position, .. } => {
                position.x.is_finite() && position.y.is_finite()
            },
            Self::Shape { major, minor, .. } => major.is_finite() && minor.is_finite(),
            Self::Orientation { orientation, .. } => orientation.is_finite(),
            Self::Capability(_) | Self::Up { .. } | Self::Frame | Self::Cancel => true,
        }
    }
}

/// Identifies which `zwp_pointer_gestures_v1` gesture family an event belongs to.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum PointerGestureKind {
    Swipe,
    Pinch,
    Hold,
}

impl PointerGestureKind {
    pub const ALL: [Self; 3] = [Self::Swipe, Self::Pinch, Self::Hold];
}

#[derive(Debug, Copy, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum PointerGestureEventKind {
    SwipeBegin {
        serial: u32,
        fingers: u32,
    },
    SwipeUpdate {
        dx: f64,
        dy: f64,
    },
    SwipeEnd {
        /// Host `zwp_pointer_gesture_swipe_v1.end` serial, or `None` when
        /// synthesized locally on cancellation (lock, stall, or teardown).
        serial: Option<u32>,
        cancelled: bool,
    },
    PinchBegin {
        serial: u32,
        fingers: u32,
    },
    PinchUpdate {
        dx: f64,
        dy: f64,
        scale: f64,
        rotation: f64,
    },
    PinchEnd {
        /// Host `zwp_pointer_gesture_pinch_v1.end` serial, or `None` when
        /// synthesized locally on cancellation (lock, stall, or teardown).
        serial: Option<u32>,
        cancelled: bool,
    },
    HoldBegin {
        serial: u32,
        fingers: u32,
    },
    HoldEnd {
        /// Host `zwp_pointer_gesture_hold_v1.end` serial, or `None` when
        /// synthesized locally on cancellation (lock, stall, or teardown).
        serial: Option<u32>,
        cancelled: bool,
    },
}

impl PointerGestureEventKind {
    #[inline]
    pub const fn gesture_kind(&self) -> PointerGestureKind {
        match self {
            Self::SwipeBegin { .. } | Self::SwipeUpdate { .. } | Self::SwipeEnd { .. } => {
                PointerGestureKind::Swipe
            },
            Self::PinchBegin { .. } | Self::PinchUpdate { .. } | Self::PinchEnd { .. } => {
                PointerGestureKind::Pinch
            },
            Self::HoldBegin { .. } | Self::HoldEnd { .. } => PointerGestureKind::Hold,
        }
    }

    #[inline]
    pub const fn has_finite_floats(&self) -> bool {
        match *self {
            Self::SwipeUpdate { dx, dy } => dx.is_finite() && dy.is_finite(),
            Self::PinchUpdate {
                dx,
                dy,
                scale,
                rotation,
            } => dx.is_finite() && dy.is_finite() && scale.is_finite() && rotation.is_finite(),
            Self::SwipeBegin { .. }
            | Self::SwipeEnd { .. }
            | Self::PinchBegin { .. }
            | Self::PinchEnd { .. }
            | Self::HoldBegin { .. }
            | Self::HoldEnd { .. } => true,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub struct PointerGestureEvent {
    pub surface_id: WlSurfaceId,
    pub time: u32,
    pub kind: PointerGestureEventKind,
}

impl PointerGestureEvent {
    #[inline]
    pub const fn begin(
        kind: PointerGestureKind,
        surface_id: WlSurfaceId,
        serial: u32,
        time: u32,
        fingers: u32,
    ) -> Self {
        let kind = match kind {
            PointerGestureKind::Swipe => PointerGestureEventKind::SwipeBegin { serial, fingers },
            PointerGestureKind::Pinch => PointerGestureEventKind::PinchBegin { serial, fingers },
            PointerGestureKind::Hold => PointerGestureEventKind::HoldBegin { serial, fingers },
        };
        Self {
            surface_id,
            time,
            kind,
        }
    }

    #[inline]
    pub const fn end(
        kind: PointerGestureKind,
        surface_id: WlSurfaceId,
        serial: Option<u32>,
        time: u32,
        cancelled: bool,
    ) -> Self {
        let kind = match kind {
            PointerGestureKind::Swipe => PointerGestureEventKind::SwipeEnd { serial, cancelled },
            PointerGestureKind::Pinch => PointerGestureEventKind::PinchEnd { serial, cancelled },
            PointerGestureKind::Hold => PointerGestureEventKind::HoldEnd { serial, cancelled },
        };
        Self {
            surface_id,
            time,
            kind,
        }
    }

    #[inline]
    pub const fn has_finite_floats(&self) -> bool {
        self.kind.has_finite_floats()
    }
}

/// Minimum exact `wl_fixed` 24.8 value (`i32::MIN / 256`).
const WL_FIXED_MIN: f64 = -8_388_608.0;
/// Maximum exact `wl_fixed` 24.8 value (`i32::MAX / 256`).
const WL_FIXED_MAX: f64 = 8_388_607.996_093_75;

#[inline]
const fn is_wl_fixed_representable(v: f64) -> bool {
    v.is_finite() && v >= WL_FIXED_MIN && v <= WL_FIXED_MAX
}

/// Host `zwp_relative_pointer_v1.relative_motion` event forwarded from `wprsc`
/// to `wprsd`.
#[derive(Debug, Copy, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub struct PointerRelativeMotionEvent {
    /// 64-bit timestamp in microseconds (`(utime_hi << 32) | utime_lo`).
    pub utime: u64,
    pub dx: f64,
    pub dy: f64,
    pub dx_unaccel: f64,
    pub dy_unaccel: f64,
}

impl PointerRelativeMotionEvent {
    #[inline]
    pub const fn from_parts(
        utime_hi: u32,
        utime_lo: u32,
        dx: f64,
        dy: f64,
        dx_unaccel: f64,
        dy_unaccel: f64,
    ) -> Self {
        Self {
            utime: ((utime_hi as u64) << 32) | (utime_lo as u64),
            dx,
            dy,
            dx_unaccel,
            dy_unaccel,
        }
    }

    #[inline]
    pub const fn utime_hi(&self) -> u32 {
        (self.utime >> 32) as u32
    }

    #[inline]
    pub const fn utime_lo(&self) -> u32 {
        self.utime as u32
    }

    #[inline]
    pub const fn has_finite_floats(&self) -> bool {
        self.dx.is_finite()
            && self.dy.is_finite()
            && self.dx_unaccel.is_finite()
            && self.dy_unaccel.is_finite()
    }

    /// Merges `newer` into `self` by summing motion deltas and adopting
    /// `newer.utime`, returning `None` if either event contains non-finite
    /// floats or any summed delta would exceed the `wl_fixed` 24.8 range.
    #[inline]
    pub const fn try_merge(self, newer: Self) -> Option<Self> {
        if !self.has_finite_floats() || !newer.has_finite_floats() {
            return None;
        }
        let merged = Self {
            utime: newer.utime,
            dx: self.dx + newer.dx,
            dy: self.dy + newer.dy,
            dx_unaccel: self.dx_unaccel + newer.dx_unaccel,
            dy_unaccel: self.dy_unaccel + newer.dy_unaccel,
        };
        if is_wl_fixed_representable(merged.dx)
            && is_wl_fixed_representable(merged.dy)
            && is_wl_fixed_representable(merged.dx_unaccel)
            && is_wl_fixed_representable(merged.dy_unaccel)
        {
            Some(merged)
        } else {
            None
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct SubSurfaceState {
    pub parent: WlSurfaceId,
    pub location: Point<i32>,
    pub sync: bool,
}

impl SubSurfaceState {
    pub fn new(parent: &WlSurface) -> Self {
        Self {
            parent: WlSurfaceId::new(parent),
            location: (0, 0).into(),
            sync: true,
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq, EnumAsInner, Archive, Deserialize, Serialize)]
pub enum Role {
    Cursor(Point<i32>),
    SubSurface(SubSurfaceState),
    XdgToplevel(xdg_shell::XdgToplevelState),
    XdgPopup(xdg_shell::XdgPopupState),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum RectangleKind {
    Add,
    Subtract,
}

impl From<&SmithayRectangleKind> for RectangleKind {
    fn from(kind: &SmithayRectangleKind) -> Self {
        match kind {
            SmithayRectangleKind::Add => Self::Add,
            SmithayRectangleKind::Subtract => Self::Subtract,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct RegionRect {
    pub kind: RectangleKind,
    pub rect: Rectangle<i32>,
}

impl From<(RectangleKind, Rectangle<i32>)> for RegionRect {
    fn from((kind, rect): (RectangleKind, Rectangle<i32>)) -> Self {
        Self { kind, rect }
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct Region {
    rects: Vec<RegionRect>,
}

impl From<&RegionAttributes> for Region {
    fn from(region: &RegionAttributes) -> Self {
        Self {
            rects: region
                .rects
                .iter()
                .map(|(kind, rect)| RegionRect {
                    kind: kind.into(),
                    rect: (*rect).into(),
                })
                .collect(),
        }
    }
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

    /// Returns `true` when this region contains at least one positive-area
    /// `Add` rectangle.
    #[inline]
    pub(crate) fn has_positive_add_rect(&self) -> bool {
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

impl Default for Region {
    fn default() -> Self {
        Self::new()
    }
}

/// Monotonic identifier for a `zwp_pointer_constraints_v1` lock or confinement
/// object, preventing stale host activation/deactivation events from affecting
/// a destroyed or replaced constraint on the same surface.
#[derive(
    Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd, Archive, Deserialize, Serialize,
)]
pub struct PointerConstraintId(pub u64);

/// Whether a `zwp_pointer_constraints_v1` constraint locks the pointer in place
/// or confines it to a region.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum PointerConstraintKind {
    Locked,
    Confined,
}

/// Lifetime policy for a `zwp_pointer_constraints_v1` constraint.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum PointerConstraintLifetime {
    Oneshot,
    Persistent,
}

impl TryFrom<SmithayPointerConstraintLifetime> for PointerConstraintLifetime {
    type Error = Error;

    fn try_from(lifetime: SmithayPointerConstraintLifetime) -> Result<Self> {
        match lifetime {
            SmithayPointerConstraintLifetime::Oneshot => Ok(Self::Oneshot),
            SmithayPointerConstraintLifetime::Persistent => Ok(Self::Persistent),
            _ => bail!("Unknown pointer constraint lifetime {lifetime:?}."),
        }
    }
}

impl From<PointerConstraintLifetime> for SctkPointerConstraintLifetime {
    fn from(lifetime: PointerConstraintLifetime) -> Self {
        match lifetime {
            PointerConstraintLifetime::Oneshot => Self::Oneshot,
            PointerConstraintLifetime::Persistent => Self::Persistent,
        }
    }
}

/// `zwp_pointer_constraints_v1` requests forwarded from `wprsd` to `wprsc`.
#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum PointerConstraintRequest {
    Create {
        id: PointerConstraintId,
        surface: ClientSurface,
        kind: PointerConstraintKind,
        lifetime: PointerConstraintLifetime,
        region: Option<Region>,
    },
    SetRegion {
        id: PointerConstraintId,
        region: Option<Region>,
    },
    SetCursorPositionHint {
        id: PointerConstraintId,
        x: f64,
        y: f64,
    },
    Destroy {
        id: PointerConstraintId,
    },
}

impl PointerConstraintRequest {
    #[inline]
    pub const fn has_finite_floats(&self) -> bool {
        match *self {
            Self::SetCursorPositionHint { x, y, .. } => x.is_finite() && y.is_finite(),
            Self::Create { .. } | Self::SetRegion { .. } | Self::Destroy { .. } => true,
        }
    }
}

/// `zwp_pointer_constraints_v1` activation and deactivation events forwarded
/// from `wprsc` to `wprsd`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum PointerConstraintEvent {
    Active { id: PointerConstraintId },
    Inactive { id: PointerConstraintId },
}

impl PointerConstraintEvent {
    #[inline]
    pub const fn id(&self) -> PointerConstraintId {
        match *self {
            Self::Active { id } | Self::Inactive { id } => id,
        }
    }
}

/// `wp_pointer_warp_v1.warp_pointer` request forwarded from `wprsd` to `wprsc`.
#[derive(Debug, Copy, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub struct PointerWarpRequest {
    pub surface: ClientSurface,
    pub position: Point<f64>,
    pub serial: u32,
}

impl PointerWarpRequest {
    #[inline]
    pub const fn has_finite_floats(&self) -> bool {
        self.position.x.is_finite() && self.position.y.is_finite()
    }
}

/// Maximum UTF-8 byte length accepted for `zwp_text_input_v3` strings
/// (`surrounding_text`, `preedit_string`, and `commit_string`) per protocol
/// specification to stay safely inside Wayland's 4096-byte wire message limit.
pub const MAX_TEXT_INPUT_STRING_LEN: usize = 4000;

/// Valid `zwp_text_input_v3::content_hint` bitmask in protocol version 1
/// (`completion` `0x001` through `multiline` `0x200`).
pub const TEXT_INPUT_CONTENT_HINT_V1_MASK: u32 = 0x3ff;

/// Monotonic identifier for a remote `zwp_text_input_v3` resource on `wprsd`.
#[derive(
    Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd, Archive, Deserialize, Serialize,
)]
pub struct TextInputId(pub u64);

/// Returns `Some(text)` when `text` is within [`MAX_TEXT_INPUT_STRING_LEN`]
/// bytes and contains no interior NUL bytes (empty strings are valid).
pub fn sanitize_text_input_string(text: String) -> Option<String> {
    (text.len() <= MAX_TEXT_INPUT_STRING_LEN && !text.contains('\0')).then_some(text)
}

#[derive(Debug, Default, Copy, Clone, Hash, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum TextInputChangeCause {
    #[default]
    InputMethod,
    Other,
}

impl From<SmithayTextInputChangeCause> for TextInputChangeCause {
    fn from(cause: SmithayTextInputChangeCause) -> Self {
        match cause {
            SmithayTextInputChangeCause::InputMethod => Self::InputMethod,
            SmithayTextInputChangeCause::Other => Self::Other,
            _ => Self::Other,
        }
    }
}

impl From<TextInputChangeCause> for SctkTextInputChangeCause {
    fn from(cause: TextInputChangeCause) -> Self {
        match cause {
            TextInputChangeCause::InputMethod => Self::InputMethod,
            TextInputChangeCause::Other => Self::Other,
        }
    }
}

#[derive(Debug, Default, Copy, Clone, Hash, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum TextInputContentPurpose {
    #[default]
    Normal,
    Alpha,
    Digits,
    Number,
    Phone,
    Url,
    Email,
    Name,
    Password,
    Pin,
    Date,
    Time,
    Datetime,
    Terminal,
}

impl From<SmithayTextInputContentPurpose> for TextInputContentPurpose {
    fn from(purpose: SmithayTextInputContentPurpose) -> Self {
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

impl From<TextInputContentPurpose> for SctkTextInputContentPurpose {
    fn from(purpose: TextInputContentPurpose) -> Self {
        match purpose {
            TextInputContentPurpose::Normal => Self::Normal,
            TextInputContentPurpose::Alpha => Self::Alpha,
            TextInputContentPurpose::Digits => Self::Digits,
            TextInputContentPurpose::Number => Self::Number,
            TextInputContentPurpose::Phone => Self::Phone,
            TextInputContentPurpose::Url => Self::Url,
            TextInputContentPurpose::Email => Self::Email,
            TextInputContentPurpose::Name => Self::Name,
            TextInputContentPurpose::Password => Self::Password,
            TextInputContentPurpose::Pin => Self::Pin,
            TextInputContentPurpose::Date => Self::Date,
            TextInputContentPurpose::Time => Self::Time,
            TextInputContentPurpose::Datetime => Self::Datetime,
            TextInputContentPurpose::Terminal => Self::Terminal,
        }
    }
}

#[derive(Debug, Default, Copy, Clone, Hash, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TextInputContentType {
    pub hint: u32,
    pub purpose: TextInputContentPurpose,
}

impl TextInputContentType {
    #[inline]
    pub const fn sanitized(self) -> Self {
        Self {
            hint: self.hint & TEXT_INPUT_CONTENT_HINT_V1_MASK,
            purpose: self.purpose,
        }
    }

    #[inline]
    pub fn sctk_hint(self) -> SctkTextInputContentHint {
        SctkTextInputContentHint::from_bits_truncate(self.hint & TEXT_INPUT_CONTENT_HINT_V1_MASK)
    }
}

/// Validated `zwp_text_input_v3.set_surrounding_text` payload.
#[derive(Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TextInputSurroundingText {
    pub text: String,
    pub cursor: u32,
    pub anchor: u32,
}

impl TextInputSurroundingText {
    /// Validates `text` (`<= MAX_TEXT_INPUT_STRING_LEN`, no NUL) and UTF-8
    /// char-boundary byte offsets `0 <= cursor, anchor <= text.len()`.
    pub fn sanitize(text: String, cursor: i32, anchor: i32) -> Option<Self> {
        let text = sanitize_text_input_string(text)?;
        let cursor = usize::try_from(cursor).ok()?;
        let anchor = usize::try_from(anchor).ok()?;
        if cursor > text.len()
            || anchor > text.len()
            || !text.is_char_boundary(cursor)
            || !text.is_char_boundary(anchor)
        {
            return None;
        }
        Some(Self {
            text,
            cursor: cursor as u32,
            anchor: anchor as u32,
        })
    }

    pub fn is_valid(&self) -> bool {
        let cursor = self.cursor as usize;
        let anchor = self.anchor as usize;
        self.text.len() <= MAX_TEXT_INPUT_STRING_LEN
            && !self.text.contains('\0')
            && cursor <= self.text.len()
            && anchor <= self.text.len()
            && self.text.is_char_boundary(cursor)
            && self.text.is_char_boundary(anchor)
    }
}

impl fmt::Debug for TextInputSurroundingText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextInputSurroundingText")
            .field(
                "text",
                if args::get_log_priv_data() {
                    &self.text as &dyn fmt::Debug
                } else {
                    &"<redacted>"
                },
            )
            .field("len", &self.text.len())
            .field("cursor", &self.cursor)
            .field("anchor", &self.anchor)
            .finish()
    }
}

/// Double-buffered `zwp_text_input_v3` client state fields committed on
/// `zwp_text_input_v3.commit`.
#[derive(Debug, Default, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TextInputStateUpdate {
    pub surrounding_text: Option<TextInputSurroundingText>,
    pub text_change_cause: Option<TextInputChangeCause>,
    pub content_type: Option<TextInputContentType>,
    pub cursor_rectangle: Option<Rectangle<i32>>,
}

impl TextInputStateUpdate {
    pub fn is_valid(&self) -> bool {
        self.surrounding_text
            .as_ref()
            .is_none_or(TextInputSurroundingText::is_valid)
            && self
                .cursor_rectangle
                .is_none_or(|r| r.size.w >= 0 && r.size.h >= 0)
    }
}

/// Committed transition for a remote `zwp_text_input_v3`.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum TextInputCommitAction {
    /// Remote client called `enable` (resetting prior IME state), optional
    /// field setters, and `commit`.
    Enable(TextInputStateUpdate),
    /// Remote client updated state while already enabled and called `commit`
    /// without `enable` (preserving active IME composition).
    Update(TextInputStateUpdate),
    /// Remote client called `disable` and `commit`.
    Disable,
}

/// `zwp_text_input_v3` requests forwarded from `wprsd` to `wprsc`.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum TextInputRequest {
    Commit {
        id: TextInputId,
        surface: ClientSurface,
        commit_serial: u32,
        action: TextInputCommitAction,
    },
    /// Sent when an enabled remote `zwp_text_input_v3` or its focused surface
    /// is destroyed so `wprsc` disables the host IME immediately.
    Deactivate { id: TextInputId },
}

/// Validated `zwp_text_input_v3.preedit_string` payload.
#[derive(Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TextInputPreedit {
    pub text: Option<String>,
    pub cursor_begin: i32,
    pub cursor_end: i32,
}

impl TextInputPreedit {
    /// Validates optional `text` (`<= MAX_TEXT_INPUT_STRING_LEN`, no NUL) and
    /// cursor offsets (either both `-1` to hide the cursor, or valid UTF-8
    /// char-boundary byte offsets in `0..=text.len()`).
    pub fn sanitize(text: Option<String>, cursor_begin: i32, cursor_end: i32) -> Option<Self> {
        let text = match text {
            Some(s) => Some(sanitize_text_input_string(s)?),
            None => None,
        };
        let preedit = Self {
            text,
            cursor_begin,
            cursor_end,
        };
        preedit.is_valid().then_some(preedit)
    }

    pub fn is_valid(&self) -> bool {
        if let Some(text) = &self.text
            && (text.len() > MAX_TEXT_INPUT_STRING_LEN || text.contains('\0'))
        {
            return false;
        }
        if self.cursor_begin == -1 && self.cursor_end == -1 {
            return true;
        }
        let s = self.text.as_deref().unwrap_or("");
        let (Ok(begin), Ok(end)) = (
            usize::try_from(self.cursor_begin),
            usize::try_from(self.cursor_end),
        ) else {
            return false;
        };
        begin <= s.len() && end <= s.len() && s.is_char_boundary(begin) && s.is_char_boundary(end)
    }
}

impl fmt::Debug for TextInputPreedit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextInputPreedit")
            .field(
                "text",
                if args::get_log_priv_data() {
                    &self.text as &dyn fmt::Debug
                } else if self.text.is_some() {
                    &"Some(<redacted>)"
                } else {
                    &"None"
                },
            )
            .field("len", &self.text.as_ref().map(String::len))
            .field("cursor_begin", &self.cursor_begin)
            .field("cursor_end", &self.cursor_end)
            .finish()
    }
}

/// Validated `zwp_text_input_v3.commit_string` payload.
#[derive(Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TextInputCommitString(pub Option<String>);

impl TextInputCommitString {
    pub fn sanitize(text: Option<String>) -> Option<Self> {
        match text {
            Some(s) => sanitize_text_input_string(s).map(|s| Self(Some(s))),
            None => Some(Self(None)),
        }
    }

    pub fn is_valid(&self) -> bool {
        self.0
            .as_ref()
            .is_none_or(|s| s.len() <= MAX_TEXT_INPUT_STRING_LEN && !s.contains('\0'))
    }
}

impl fmt::Debug for TextInputCommitString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextInputCommitString")
            .field(
                "text",
                if args::get_log_priv_data() {
                    &self.0 as &dyn fmt::Debug
                } else if self.0.is_some() {
                    &"Some(<redacted>)"
                } else {
                    &"None"
                },
            )
            .field("len", &self.0.as_ref().map(String::len))
            .finish()
    }
}

/// Validated `zwp_text_input_v3.delete_surrounding_text` payload.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TextInputDeleteSurrounding {
    pub before_length: u32,
    pub after_length: u32,
}

/// Atomic double-buffered `zwp_text_input_v3` batch flushed by `done(serial)`.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TextInputDone {
    pub target_id: TextInputId,
    pub serial: u32,
    pub preedit: Option<TextInputPreedit>,
    pub commit_string: Option<TextInputCommitString>,
    pub delete_surrounding: Option<TextInputDeleteSurrounding>,
}

impl TextInputDone {
    pub fn is_valid(&self) -> bool {
        self.preedit.as_ref().is_none_or(TextInputPreedit::is_valid)
            && self
                .commit_string
                .as_ref()
                .is_none_or(TextInputCommitString::is_valid)
    }
}

/// `zwp_text_input_v3` events forwarded from `wprsc` to `wprsd`.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum TextInputEvent {
    Enter { surface: ClientSurface },
    Leave { surface: ClientSurface },
    Done(TextInputDone),
}

/// `zwp_idle_inhibit_v1` surface inhibition toggle forwarded from `wprsd` to
/// `wprsc` on `0 -> 1` (`inhibit = true`) and `1 -> 0` (`inhibit = false`)
/// inhibitor transitions (and reconnect resync).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct IdleInhibitRequest {
    pub surface: ClientSurface,
    pub inhibit: bool,
}

/// Deduplication key for `ext_idle_notify_v1` subscriptions across remote
/// Wayland clients on `wprsd` and host seats on `wprsc`.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub struct IdleNotifyKey {
    pub timeout_ms: u32,
    pub ignore_inhibitors: bool,
}

impl IdleNotifyKey {
    pub const fn request(self, active: bool) -> IdleNotifyRequest {
        IdleNotifyRequest {
            timeout_ms: self.timeout_ms,
            ignore_inhibitors: self.ignore_inhibitors,
            active,
        }
    }

    pub const fn event(self, idled: bool) -> IdleNotifyEvent {
        IdleNotifyEvent {
            timeout_ms: self.timeout_ms,
            ignore_inhibitors: self.ignore_inhibitors,
            idled,
        }
    }
}

/// `ext_idle_notify_v1` subscription toggle forwarded from `wprsd` to `wprsc`
/// on `0 -> 1` (`active = true`) and `1 -> 0` (`active = false`) refcount
/// transitions (and reconnect resync).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct IdleNotifyRequest {
    pub timeout_ms: u32,
    pub ignore_inhibitors: bool,
    pub active: bool,
}

impl IdleNotifyRequest {
    pub const fn key(self) -> IdleNotifyKey {
        IdleNotifyKey {
            timeout_ms: self.timeout_ms,
            ignore_inhibitors: self.ignore_inhibitors,
        }
    }
}

/// Host `ext_idle_notification_v1` `idled` (`idled = true`) / `resumed`
/// (`idled = false`) transition forwarded from `wprsc` to `wprsd`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct IdleNotifyEvent {
    pub timeout_ms: u32,
    pub ignore_inhibitors: bool,
    pub idled: bool,
}

impl IdleNotifyEvent {
    pub const fn key(self) -> IdleNotifyKey {
        IdleNotifyKey {
            timeout_ms: self.timeout_ms,
            ignore_inhibitors: self.ignore_inhibitors,
        }
    }
}

/// `zwp_keyboard_shortcuts_inhibit_v1` (and bridged
/// `zwp_xwayland_keyboard_grab_v1`) surface inhibition toggle forwarded from
/// `wprsd` to `wprsc` on `0 -> 1` (`inhibit = true`) and `1 -> 0`
/// (`inhibit = false`) transitions (and reconnect resync).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct KeyboardShortcutsInhibitRequest {
    pub surface: ClientSurface,
    pub inhibit: bool,
}

/// Host `zwp_keyboard_shortcuts_inhibitor_v1` `active` / `inactive` state
/// transition forwarded from `wprsc` to `wprsd`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct KeyboardShortcutsInhibitEvent {
    pub surface: ClientSurface,
    pub active: bool,
}

/// `xdg_system_bell_v1.ring` notification forwarded from `wprsd` to `wprsc`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct SystemBellRequest {
    pub surface: Option<ClientSurface>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum Transform {
    Normal,
    _90,
    _180,
    _270,
    Flipped,
    Flipped90,
    Flipped180,
    Flipped270,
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
            _ => {
                warn!("Unknown transformation {transform:?}, using Normal instead.");
                Self::Normal
            },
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

impl From<SmithayTransform> for Transform {
    fn from(transform: SmithayTransform) -> Self {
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
            _ => {
                warn!("Unknown transformation {transform:?}, using Normal instead.");
                Self::Normal
            },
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

/// An entry for a vector of child surfaces. The (x, y) position is stored
/// explicitly; the z position (stacking order) is stored implicitly from
/// bottom-most (index 0) to top-most (last index).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct SubsurfacePosition {
    pub id: WlSurfaceId,
    pub position: Point<i32>,
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum ContentType {
    #[default]
    None,
    Photo,
    Video,
    Game,
}

impl From<SmithayContentType> for ContentType {
    fn from(content_type: SmithayContentType) -> Self {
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

impl From<ContentType> for SmithayContentType {
    fn from(content_type: ContentType) -> Self {
        match content_type {
            ContentType::None => Self::None,
            ContentType::Photo => Self::Photo,
            ContentType::Video => Self::Video,
            ContentType::Game => Self::Game,
        }
    }
}

impl From<SctkContentType> for ContentType {
    fn from(content_type: SctkContentType) -> Self {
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

impl From<ContentType> for SctkContentType {
    fn from(content_type: ContentType) -> Self {
        match content_type {
            ContentType::None => Self::None,
            ContentType::Photo => Self::Photo,
            ContentType::Video => Self::Video,
            ContentType::Game => Self::Game,
        }
    }
}

/// Normalizes a `wp_alpha_modifier_v1` multiplier to canonical wire form.
///
/// Per `alpha-modifier-v1.xml`, `u32::MAX` is the default (`1.0`, opaque) and
/// destroying `wp_alpha_modifier_surface_v1` is equivalent to
/// `set_multiplier(u32::MAX)`, so `Some(u32::MAX)` collapses to `None`.
#[inline]
pub fn normalize_alpha_multiplier(multiplier: Option<u32>) -> Option<u32> {
    multiplier.filter(|&factor| factor != u32::MAX)
}

/// Normalizes an `ext_background_effect_v1` blur region to canonical wire form.
///
/// Per `ext-background-effect-v1.xml`, the initial blur region is empty and a
/// `NULL` `wl_region` removes the effect, so `None` and any `Region` without a
/// positive-area `Add` rectangle collapse to `None`.
#[inline]
pub fn normalize_blur_region(region: Option<Region>) -> Option<Region> {
    region.filter(Region::has_positive_add_rect)
}

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub struct SurfaceState {
    pub client: ClientId,
    pub id: WlSurfaceId,
    pub buffer: Option<BufferAssignment>,
    pub role: Option<Role>,
    /// Per-commit surface-local buffer offset (`wl_surface.offset` on v5+ or
    /// `wl_surface.attach(x, y)` on v<5); never persisted across commits.
    pub buffer_delta: Option<Point<i32>>,
    pub buffer_scale: i32,
    pub buffer_transform: Option<Transform>,
    pub opaque_region: Option<Region>,
    pub input_region: Option<Region>,
    pub z_ordered_children: Vec<SubsurfacePosition>,
    /// Buffer-space damage rects; `None` or empty damage with
    /// `BufferAssignment::New` denotes full-buffer damage.
    pub damage: Option<Vec<Rectangle<i32>>>,
    // server-side only
    pub output_ids: Vec<u32>,
    pub viewport_state: Option<ViewportState>,
    pub content_type: ContentType,
    /// Double-buffered `wp_alpha_modifier_v1` surface alpha factor (`factor /
    /// u32::MAX`), or `None` for the protocol default (`u32::MAX` / `1.0`).
    pub alpha_multiplier: Option<u32>,
    /// Double-buffered `ext_background_effect_v1` surface-local blur region, or
    /// `None` when no blur is applied.
    pub blur_region: Option<Region>,

    // Interfaces
    pub xdg_surface_state: Option<xdg_shell::XdgSurfaceState>,
}

impl SurfaceState {
    pub fn new(surface: &WlSurface, buffer: Option<BufferAssignment>) -> Result<Self> {
        Ok(Self {
            client: ClientId::new(&surface.client().location(loc!())?),
            id: WlSurfaceId::new(surface),
            buffer,
            role: None,
            buffer_delta: None,
            buffer_scale: 1,
            buffer_transform: None,
            opaque_region: None,
            input_region: None,
            z_ordered_children: Vec::new(),
            damage: None,
            output_ids: Vec::new(),
            viewport_state: None,
            content_type: ContentType::None,
            alpha_multiplier: None,
            blur_region: None,
            xdg_surface_state: None,
        })
    }

    pub const fn client_surface(&self) -> ClientSurface {
        ClientSurface {
            client: self.client,
            surface: self.id,
        }
    }

    pub fn set_buffer(&mut self, metadata: &SmithayBufferData) -> Result<BufferMetadata> {
        let metadata = BufferMetadata::try_from(metadata).location(loc!())?;
        self.buffer = Some(BufferAssignment::New(metadata));
        Ok(metadata)
    }

    #[instrument(skip_all, level = "debug")]
    pub fn clone_without_buffer(&self) -> Self {
        let mut clone = self.clone();
        clone.buffer = None;
        clone
    }

    pub fn get_role(&self) -> Result<&Role> {
        self.role.as_ref().ok_or(anyhow!("Role was None."))
    }

    pub fn get_role_mut(&mut self) -> Result<&mut Role> {
        self.role.as_mut().ok_or(anyhow!("Role was None."))
    }

    pub fn xdg_toplevel(&self) -> Result<&xdg_shell::XdgToplevelState> {
        self.get_role()
            .location(loc!())?
            .as_xdg_toplevel()
            .ok_or(anyhow!("Role was not XdgToplevel."))
    }

    pub fn xdg_popup(&self) -> Result<&xdg_shell::XdgPopupState> {
        self.get_role()
            .location(loc!())?
            .as_xdg_popup()
            .ok_or(anyhow!("Role was not XdgPopup."))
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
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
            _ => Self::Unknown,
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

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct Mode {
    pub dimensions: Size<i32>,
    pub refresh_rate: i32,
    pub current: bool,
    pub preferred: bool,
}

impl From<&SctkMode> for Mode {
    fn from(mode: &SctkMode) -> Self {
        Self {
            dimensions: mode.dimensions.into(),
            refresh_rate: mode.refresh_rate,
            current: mode.current,
            preferred: mode.preferred,
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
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
    fn from(output: SctkOutputInfo) -> Self {
        Self {
            id: output.id,
            model: output.model.clone(),
            make: output.make.clone(),
            location: output.location.into(),
            physical_size: output.physical_size.into(),
            subpixel: output.subpixel.into(),
            transform: output.transform.into(),
            scale_factor: output.scale_factor,
            mode: output
                .modes
                .iter()
                .rfind(|mode| mode.current)
                .unwrap()
                .into(),
            logical_position: output.logical_position.map(Into::into),
            logical_size: output.logical_size.map(Into::into),
            name: output.name.clone(),
            description: output.description.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum SurfaceRequestPayload {
    Commit(SurfaceState),
    Destroyed,
}

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub struct SurfaceRequest {
    pub surface: ClientSurface,
    pub payload: SurfaceRequestPayload,
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct SourceMetadata {
    pub mime_types: Vec<String>,
    pub dnd_actions: u32,
}

impl SourceMetadata {
    pub fn from_mime_types(mime_types: Vec<String>) -> Self {
        Self {
            mime_types,
            dnd_actions: 0,
        }
    }
}

/// Identifies which Wayland selection slot a [`SelectionMessage`] targets.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum SelectionKind {
    Clipboard,
    Primary,
}

impl SelectionKind {
    pub const ALL: [Self; 2] = [Self::Clipboard, Self::Primary];

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Clipboard => 0,
            Self::Primary => 1,
        }
    }
}

/// Monotonic per-direction identifier for a published clipboard or primary
/// selection offer.
#[derive(
    Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd, Archive, Deserialize, Serialize,
)]
pub struct SelectionId(pub u64);

/// Monotonic per-requester identifier for an in-flight chunked selection or
/// drag-and-drop data transfer.
#[derive(
    Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd, Archive, Deserialize, Serialize,
)]
pub struct TransferId(pub u64);

/// Symmetric 3-message protocol for clipboard and primary selection used in
/// both directions (`wprsd -> wprsc` and `wprsc -> wprsd`).
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum SelectionMessage {
    /// Advertises a new local selection (`mime_types` non-empty) or clears the
    /// peer's proxied selection (`mime_types` empty). `serial` carries the
    /// mapped host input serial when known so the peer can satisfy compositor
    /// focus/grab checks.
    Offer {
        kind: SelectionKind,
        selection_id: SelectionId,
        serial: Option<u32>,
        mime_types: Vec<String>,
    },
    /// Requests reading `mime_type` from the peer's active `selection_id`.
    /// Stale `selection_id`, unavailable MIME type, or locked session must
    /// immediately reply with `Data { transfer_id, chunk: DataToTransfer::empty_eof() }`.
    Read {
        kind: SelectionKind,
        selection_id: SelectionId,
        transfer_id: TransferId,
        mime_type: String,
    },
    /// Streams `<= DATA_TRANSFER_CHUNK_BYTES` payload chunks for `transfer_id`
    /// up to `chunk.eof == true`.
    Data {
        transfer_id: TransferId,
        chunk: DataToTransfer,
    },
}

/// `xdg_toplevel_drag_v1.attach` payload tying a remote toplevel surface to an
/// `xdg_toplevel_drag_v1` with a surface-local cursor offset hint.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ToplevelDragAttach {
    pub toplevel: ClientSurface,
    pub offset: Point<i32>,
}

/// Optional `xdg_toplevel_drag_v1` configuration created on a drag source
/// strictly before `wl_data_device.start_drag`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ToplevelDragStart {
    pub initial_attach: Option<ToplevelDragAttach>,
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct StartDrag {
    pub source_id: u64,
    pub source: SourceMetadata,
    pub origin: ClientSurface,
    pub icon: Option<ClientSurface>,
    pub serial: u32,
    pub toplevel_drag: Option<ToplevelDragStart>,
}

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub struct DragEnter {
    pub offer_id: u64,
    pub serial: u32,
    pub surface: WlSurfaceId,
    pub loc: Point<f64>,
    pub source_actions: u32,
    pub selected_action: u32,
    pub mime_types: Vec<String>,
}

/// Maximum payload bytes per `DataToTransfer` chunk so large clipboard and DnD
/// transfers yield to higher-priority input, control, and frame traffic at
/// `<= 64 KiB` boundaries.
pub const DATA_TRANSFER_CHUNK_BYTES: usize = 64 * 1024;

#[derive(Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct DataToTransfer {
    pub data: Vec<u8>,
    pub eof: bool,
}

impl DataToTransfer {
    pub fn chunk(data: Vec<u8>, eof: bool) -> Self {
        Self { data, eof }
    }

    pub fn final_chunk(data: Vec<u8>) -> Self {
        Self { data, eof: true }
    }

    pub fn empty_eof() -> Self {
        Self {
            data: Vec::new(),
            eof: true,
        }
    }
}

impl fmt::Debug for DataToTransfer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DataToTransfer")
            .field(
                "data",
                if args::get_log_priv_data() {
                    &self.data
                } else {
                    &"<redacted>"
                },
            )
            .field("len", &self.data.len())
            .field("eof", &self.eof)
            .finish()
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum DataSourceRequest {
    // wl_data_device drag-and-drop requests
    StartDrag(StartDrag),
    CancelDrag(u64),
    // xdg_toplevel_drag_v1 requests
    ToplevelDragAttach {
        source_id: u64,
        attach: ToplevelDragAttach,
    },
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum DataSourceEvent {
    // wl_data_source drag-and-drop events
    DnDMimeTypeAcceptedByDestination {
        source_id: u64,
        mime_type: Option<String>,
    },
    DnDSendRequested {
        source_id: u64,
        mime_type: String,
        transfer_id: TransferId,
    },
    DnDActionSelected {
        source_id: u64,
        action: u32,
    },
    DnDDropPerformed {
        source_id: u64,
    },
    DnDCancelled {
        source_id: u64,
    },
    DnDFinished {
        source_id: u64,
    },
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum DataDestinationRequest {
    // wl_data_offer drag-and-drop requests
    DnDAcceptMimeType {
        offer_id: u64,
        mime_type: Option<String>,
    },
    DnDRequestDataTransfer {
        offer_id: u64,
        mime_type: String,
        transfer_id: TransferId,
    },
    DnDFinish {
        offer_id: u64,
    },
    DnDCancel {
        offer_id: u64,
    },
    DnDSetDestinationActions {
        offer_id: u64,
        dnd_actions: u32,
        preferred_action: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum DataDestinationEvent {
    // wl_data_offer drag-and-drop events
    DnDSourceActions { offer_id: u64, actions: u32 },
    DnDActionSelected { offer_id: u64, action: u32 },

    // wl_data_device drag-and-drop events
    DnDEnter(DragEnter),
    DnDLeave { offer_id: u64 },
    DnDMotion { offer_id: u64, loc: Point<f64> },
    DnDDrop { offer_id: u64 },
}

/// File-URI MIME format intercepted for cross-machine drag-and-drop.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum FileDropMimeKind {
    /// RFC 2483 `text/uri-list` (`\r\n`-separated `file://` URIs).
    UriList,
    /// `x-special/gnome-copied-files` (`copy\n` followed by `\n`-separated `file://` URIs).
    GnomeCopiedFiles,
}

/// Chunked cross-machine file drag-and-drop transfer protocol carried at
/// `OutboundPriority::Bulk` for a specific Wayland DnD `transfer_id`.
#[derive(Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum FileDropMessage {
    /// Starts a new file-drop staging transfer for `transfer_id`.
    Begin {
        transfer_id: TransferId,
        mime_kind: FileDropMimeKind,
        file_count: u32,
        total_bytes: u64,
    },
    /// Opens the next regular file (`file_index` in `0..file_count`) in the
    /// staging directory with a sanitized filename and declared byte length.
    FileStart {
        transfer_id: TransferId,
        file_index: u32,
        filename: String,
        size: u64,
    },
    /// Appends a `<= 64 KiB` payload chunk to `file_index`.
    FileChunk {
        transfer_id: TransferId,
        file_index: u32,
        data: Vec<u8>,
    },
    /// Finalizes the drop once all `file_count` files and `total_bytes` have
    /// been written; receiver rewrites the URI list and feeds `transfer_id`'s
    /// destination pipe.
    Complete { transfer_id: TransferId },
    /// Aborts an in-progress transfer, deletes any partially staged files, and
    /// closes `transfer_id`'s destination pipe with empty EOF.
    Abort { transfer_id: TransferId },
}

impl FileDropMessage {
    #[inline]
    pub const fn transfer_id(&self) -> TransferId {
        match *self {
            Self::Begin { transfer_id, .. }
            | Self::FileStart { transfer_id, .. }
            | Self::FileChunk { transfer_id, .. }
            | Self::Complete { transfer_id }
            | Self::Abort { transfer_id } => transfer_id,
        }
    }
}

impl fmt::Debug for FileDropMessage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Begin {
                transfer_id,
                mime_kind,
                file_count,
                total_bytes,
            } => f
                .debug_struct("Begin")
                .field("transfer_id", transfer_id)
                .field("mime_kind", mime_kind)
                .field("file_count", file_count)
                .field("total_bytes", total_bytes)
                .finish(),
            Self::FileStart {
                transfer_id,
                file_index,
                filename,
                size,
            } => f
                .debug_struct("FileStart")
                .field("transfer_id", transfer_id)
                .field("file_index", file_index)
                .field(
                    "filename",
                    if args::get_log_priv_data() {
                        filename as &dyn fmt::Debug
                    } else {
                        &"<redacted>"
                    },
                )
                .field("size", size)
                .finish(),
            Self::FileChunk {
                transfer_id,
                file_index,
                data,
            } => f
                .debug_struct("FileChunk")
                .field("transfer_id", transfer_id)
                .field("file_index", file_index)
                .field(
                    "data",
                    if args::get_log_priv_data() {
                        data as &dyn fmt::Debug
                    } else {
                        &"<redacted>"
                    },
                )
                .field("len", &data.len())
                .finish(),
            Self::Complete { transfer_id } => f
                .debug_struct("Complete")
                .field("transfer_id", transfer_id)
                .finish(),
            Self::Abort { transfer_id } => f
                .debug_struct("Abort")
                .field("transfer_id", transfer_id)
                .finish(),
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum DataRequest {
    // Drag-and-drop requests from remote source application to host compositor.
    SourceRequest(DataSourceRequest),
    // Drag-and-drop requests from remote destination application to host compositor.
    DestinationRequest(DataDestinationRequest),
    TransferData(TransferId, DataToTransfer),
    FileDrop(FileDropMessage),
}

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum DataEvent {
    // Drag-and-drop feedback from host compositor to remote source application.
    SourceEvent(DataSourceEvent),
    // Drag-and-drop events from host compositor for remote data destination.
    DestinationEvent(DataDestinationEvent),
    TransferData(TransferId, DataToTransfer),
    FileDrop(FileDropMessage),
}

#[derive(Debug, Clone, PartialEq, Eq, Archive, Deserialize, Serialize)]
pub enum OutputEvent {
    New(OutputInfo),
    Update(OutputInfo),
    Destroy(OutputInfo),
}

#[derive(Debug, Clone, PartialEq, Eq, Archive, Deserialize, Serialize)]
pub struct Output {
    pub id: u32,
}

/// Denominator used by `wp_fractional_scale_v1` (`scale = scale120 / 120`).
pub const FRACTIONAL_SCALE_DENOMINATOR: u32 = 120;

/// Converts a `wp_fractional_scale_v1` numerator (`scale120 / 120`) into a
/// positive `f64` scale factor, returning `None` for invalid `scale120 == 0`.
#[inline]
pub fn fractional_scale_to_f64(scale120: u32) -> Option<f64> {
    (scale120 > 0).then(|| f64::from(scale120) / f64::from(FRACTIONAL_SCALE_DENOMINATOR))
}

#[derive(Debug, Clone, PartialEq, Eq, Archive, Deserialize, Serialize)]
pub enum SurfaceEventPayload {
    OutputsChanged(Vec<Output>),
    BufferResyncRequested,
    Paused(bool),
    PreferredFractionalScale(u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Archive, Deserialize, Serialize)]
pub struct SurfaceEvent {
    pub surface_id: WlSurfaceId,
    pub payload: SurfaceEventPayload,
}

#[derive(Debug, Default, Copy, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub struct ViewportState {
    pub src: Option<Rectangle<f64>>,
    pub dst: Option<Size<i32>>,
}

impl From<&ViewportCachedState> for ViewportState {
    fn from(viewport_state: &ViewportCachedState) -> Self {
        Self {
            src: viewport_state.src.map(Into::into),
            dst: viewport_state.dst.map(Into::into),
        }
    }
}

#[cfg(test)]
#[path = "wayland_tests.rs"]
mod tests;
