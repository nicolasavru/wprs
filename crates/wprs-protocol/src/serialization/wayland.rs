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

use enum_as_inner::EnumAsInner;
use num_enum::IntoPrimitive;
use num_enum::TryFromPrimitive;
use rkyv::Archive;
use rkyv::Deserialize;
use rkyv::Serialize;
pub use speshka::format::BufferFormat;
pub use speshka::format::BufferMetadata;

use crate::args;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::framing::BufferFormatRemote;
use crate::serialization::framing::BufferMetadataRemote;
use crate::serialization::geometry::Point;
use crate::serialization::geometry::Rectangle;
use crate::serialization::geometry::Size;
use crate::serialization::xdg_shell;

#[derive(
    Archive, Deserialize, Serialize, Debug, Copy, Clone, Hash, Eq, PartialEq, Ord, PartialOrd,
)]
pub struct WlSurfaceId(pub u64);

impl WlSurfaceId {
    /// Allocates the next collision-free monotonic [`WlSurfaceId`].
    pub fn next() -> Self {
        static NEXT_SURFACE_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_SURFACE_ID.fetch_add(1, Ordering::Relaxed);
        assert!(id != 0, "WlSurfaceId counter overflowed u64");
        Self(id)
    }
}

impl From<WlSurfaceId> for u64 {
    #[inline]
    fn from(id: WlSurfaceId) -> Self {
        id.0
    }
}

impl From<u64> for WlSurfaceId {
    #[inline]
    fn from(id: u64) -> Self {
        Self(id)
    }
}

#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ClientSurface {
    pub client: ClientId,
    pub surface: WlSurfaceId,
}

#[derive(Archive, Deserialize, Serialize, Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub struct SubSurfaceId(pub u64);

impl SubSurfaceId {
    pub fn new(subsurface_id: &WlSurfaceId) -> Self {
        Self(subsurface_id.0)
    }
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
    H264 = 2,
    H265 = 3,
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
    #[rkyv(with = BufferFormatRemote)]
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

/// Maximum number of `(fourcc, modifier)` pairs accepted in a single
/// [`LocalDmabufHostCaps`] or [`LocalDmabufSurfaceFeedback`] message.
pub const MAX_LOCAL_DMABUF_FORMATS: usize = 4096;

/// Maximum number of preference tranches accepted in a single
/// [`LocalDmabufHostCaps`] or [`LocalDmabufSurfaceFeedback`] message.
pub const MAX_LOCAL_DMABUF_TRANCHES: usize = 64;

/// Reference to a pixel buffer slot inside a same-kernel shared `memfd` pool
/// transferred out-of-band over the local `SCM_RIGHTS` descriptor side-channel.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct LocalShmBufferRef {
    pub pool_id: u32,
    pub slot_id: u32,
    pub offset: u32,
    #[rkyv(with = BufferMetadataRemote)]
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

/// Single host `zwp_linux_dmabuf_feedback_v1` preference tranche preserving
/// target DRM device (`dev_t`) and `TrancheFlags::Scanout` vs sampling.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct LocalDmabufTranche {
    pub target_device: u64,
    pub scanout: bool,
    pub formats: Vec<LocalDmabufFormat>,
}

/// Host compositor `zwp_linux_dmabuf_v1` and `wp_linux_drm_syncobj_manager_v1`
/// capabilities reported by `wprsc` over a local same-kernel connection.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct LocalDmabufHostCaps {
    pub main_device: Option<u64>,
    pub formats: Vec<LocalDmabufFormat>,
    pub tranches: Vec<LocalDmabufTranche>,
    pub supports_explicit_sync: bool,
}

/// Per-surface host `zwp_linux_dmabuf_feedback_v1` update forwarded by `wprsc`
/// for mapped toplevels so remote apps receive `SCANOUT` and multi-GPU
/// `target_device` tranches without mutating sibling surfaces.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct LocalDmabufSurfaceFeedback {
    pub surface_id: WlSurfaceId,
    pub main_device: Option<u64>,
    pub tranches: Vec<LocalDmabufTranche>,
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
#[derive(Debug, Clone, Eq, PartialEq, EnumAsInner, Archive, Deserialize, Serialize)]
pub enum BufferAssignment {
    New(#[rkyv(with = BufferMetadataRemote)] BufferMetadata),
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
    Repeat {
        rate: NonZeroU32,
        delay: u32,
    },
    Disable,
    /// Host advertised `wl_keyboard` v10+ with `rate == 0`, meaning the outer
    /// compositor emits `wl_keyboard::KeyState::Repeated` directly.
    CompositorSide,
}

// Make this a separate struct so we can override debug just for this variant instead of the entire enum.
#[derive(Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct KeyInner {
    pub serial: u32,
    pub time: u32,
    pub raw_code: u32,
    pub state: KeyState,
}

impl fmt::Debug for KeyInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Key")
            .field("serial", &self.serial)
            .field("time", &self.time)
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

/// Minimum exact `wl_fixed` 24.8 value (`i32::MIN / 256`).
const WL_FIXED_MIN: f64 = -8_388_608.0;
/// Maximum exact `wl_fixed` 24.8 value (`i32::MAX / 256`).
const WL_FIXED_MAX: f64 = 8_388_607.996_093_75;

#[inline]
const fn is_wl_fixed_representable(v: f64) -> bool {
    v.is_finite() && v >= WL_FIXED_MIN && v <= WL_FIXED_MAX
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum AxisRelativeDirection {
    #[default]
    Identical,
    Inverted,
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

impl AxisScroll {
    /// Merges `newer` into `self` by summing continuous (`absolute`) and
    /// discrete (`v120`) scroll deltas when neither event stops the axis,
    /// both share `relative_direction`, and neither sum overflows.
    #[inline]
    pub fn try_merge(self, newer: Self) -> Option<Self> {
        if self.stop
            || newer.stop
            || self.relative_direction != newer.relative_direction
            || !self.absolute.is_finite()
            || !newer.absolute.is_finite()
        {
            return None;
        }
        let absolute = self.absolute + newer.absolute;
        let v120 = self.v120.checked_add(newer.v120)?;
        if !is_wl_fixed_representable(absolute) {
            return None;
        }
        Some(Self {
            absolute,
            v120,
            relative_direction: self.relative_direction,
            stop: false,
        })
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum AxisSource {
    Finger,
    Continuous,
    Wheel,
    WheelTilt,
}

#[derive(Debug, Copy, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum PointerEventKind {
    Enter {
        serial: u32,
    },
    Leave {
        serial: u32,
    },
    Motion {
        time: u32,
    },
    Press {
        time: u32,
        button: u32,
        serial: u32,
    },
    Release {
        time: u32,
        button: u32,
        serial: u32,
    },
    Axis {
        time: u32,
        horizontal: AxisScroll,
        vertical: AxisScroll,
        source: Option<AxisSource>,
    },
}

#[derive(Debug, Copy, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub struct PointerEvent {
    pub surface_id: WlSurfaceId,
    pub position: Point<f64>,
    pub kind: PointerEventKind,
}

impl PointerEvent {
    #[inline]
    pub const fn has_finite_floats(&self) -> bool {
        if !self.position.x.is_finite() || !self.position.y.is_finite() {
            return false;
        }
        match self.kind {
            PointerEventKind::Axis {
                horizontal,
                vertical,
                ..
            } => horizontal.absolute.is_finite() && vertical.absolute.is_finite(),
            PointerEventKind::Enter { .. }
            | PointerEventKind::Leave { .. }
            | PointerEventKind::Motion { .. }
            | PointerEventKind::Press { .. }
            | PointerEventKind::Release { .. } => true,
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
        /// synthesized locally on cancellation (teardown or disconnect).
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
        /// synthesized locally on cancellation (teardown or disconnect).
        serial: Option<u32>,
        cancelled: bool,
    },
    HoldBegin {
        serial: u32,
        fingers: u32,
    },
    HoldEnd {
        /// Host `zwp_pointer_gesture_hold_v1.end` serial, or `None` when
        /// synthesized locally on cancellation (teardown or disconnect).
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

    /// Merges consecutive same-surface `SwipeUpdate` or `PinchUpdate` events by
    /// summing per-event deltas (`dx`, `dy`, and `rotation` for pinch) and
    /// adopting `newer`'s timestamp (and absolute `scale` for pinch). Returns
    /// `None` for non-update or cross-surface gestures, non-finite floats, or
    /// sums that exceed the `wl_fixed` 24.8 range.
    #[inline]
    pub fn try_merge(self, newer: Self) -> Option<Self> {
        if self.surface_id != newer.surface_id
            || !self.has_finite_floats()
            || !newer.has_finite_floats()
        {
            return None;
        }
        let kind = match (self.kind, newer.kind) {
            (
                PointerGestureEventKind::SwipeUpdate { dx, dy },
                PointerGestureEventKind::SwipeUpdate { dx: n_dx, dy: n_dy },
            ) => {
                let dx = dx + n_dx;
                let dy = dy + n_dy;
                if !is_wl_fixed_representable(dx) || !is_wl_fixed_representable(dy) {
                    return None;
                }
                PointerGestureEventKind::SwipeUpdate { dx, dy }
            },
            (
                PointerGestureEventKind::PinchUpdate {
                    dx, dy, rotation, ..
                },
                PointerGestureEventKind::PinchUpdate {
                    dx: n_dx,
                    dy: n_dy,
                    scale,
                    rotation: n_rot,
                },
            ) => {
                let dx = dx + n_dx;
                let dy = dy + n_dy;
                let rotation = rotation + n_rot;
                if !is_wl_fixed_representable(dx)
                    || !is_wl_fixed_representable(dy)
                    || !is_wl_fixed_representable(rotation)
                {
                    return None;
                }
                PointerGestureEventKind::PinchUpdate {
                    dx,
                    dy,
                    scale,
                    rotation,
                }
            },
            _ => return None,
        };
        Some(Self {
            surface_id: self.surface_id,
            time: newer.time,
            kind,
        })
    }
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
    pub fn new(parent: WlSurfaceId) -> Self {
        Self {
            parent,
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

/// Maximum number of rectangles retained in a single [`Region`].
///
/// Regions exceeding this bound are collapsed to the single bounding box of
/// their positive-area [`RectangleKind::Add`] rectangles (or an empty region
/// when none exist) so a Wayland client cannot exhaust memory or overflow wire
/// object limits.
pub const MAX_REGION_RECTS: usize = 256;

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct Region {
    rects: Vec<RegionRect>,
}

impl ArchivedRegion {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.rects.len()
    }
}

fn collapse_region_bounding_box(rects: impl IntoIterator<Item = RegionRect>) -> Option<RegionRect> {
    let mut bounds: Option<(i64, i64, i64, i64)> = None;
    for entry in rects {
        if entry.kind != RectangleKind::Add || entry.rect.size.w <= 0 || entry.rect.size.h <= 0 {
            continue;
        }
        let x0 = i64::from(entry.rect.loc.x);
        let y0 = i64::from(entry.rect.loc.y);
        let x1 = x0 + i64::from(entry.rect.size.w);
        let y1 = y0 + i64::from(entry.rect.size.h);
        bounds = Some(match bounds {
            Some((min_x, min_y, max_x, max_y)) => {
                (min_x.min(x0), min_y.min(y0), max_x.max(x1), max_y.max(y1))
            },
            None => (x0, y0, x1, y1),
        });
    }
    bounds.map(|(min_x, min_y, max_x, max_y)| RegionRect {
        kind: RectangleKind::Add,
        rect: Rectangle::new(
            min_x as i32,
            min_y as i32,
            (max_x - min_x).min(i64::from(i32::MAX)) as i32,
            (max_y - min_y).min(i64::from(i32::MAX)) as i32,
        ),
    })
}

impl Region {
    pub fn new() -> Self {
        Self { rects: Vec::new() }
    }

    /// Constructs a [`Region`] capped at [`MAX_REGION_RECTS`] rectangles,
    /// collapsing larger inputs to the bounding box of their positive-area
    /// [`RectangleKind::Add`] rectangles without allocating beyond the cap.
    pub fn from_rects(rects: impl IntoIterator<Item = impl Into<RegionRect>>) -> Self {
        let mut iter = rects.into_iter().map(Into::into);
        let mut collected = Vec::with_capacity(iter.size_hint().0.min(MAX_REGION_RECTS));
        for entry in iter.by_ref().take(MAX_REGION_RECTS) {
            collected.push(entry);
        }
        if let Some(overflow) = iter.next() {
            let rects = collapse_region_bounding_box(
                collected.into_iter().chain(Some(overflow)).chain(iter),
            )
            .into_iter()
            .collect();
            return Self { rects };
        }
        Self { rects: collected }
    }

    pub fn rects(&self) -> &[RegionRect] {
        &self.rects
    }

    /// Returns `true` when this region contains at least one positive-area
    /// `Add` rectangle.
    #[inline]
    pub fn has_positive_add_rect(&self) -> bool {
        self.rects.iter().any(|rect| {
            rect.kind == RectangleKind::Add && rect.rect.size.w > 0 && rect.rect.size.h > 0
        })
    }

    /// Returns `true` when this region covers every point in `target`
    /// (`[x, x + w) x [y, y + h)`), accurately applying `Add` and `Subtract`
    /// operations in order using overflow-safe `i64` coordinates.
    pub fn covers_rect(&self, target: Rectangle<i32>) -> bool {
        if target.size.w <= 0 || target.size.h <= 0 || self.rects.is_empty() {
            return false;
        }
        let tx0 = i64::from(target.loc.x);
        let ty0 = i64::from(target.loc.y);
        let tx1 = tx0 + i64::from(target.size.w);
        let ty1 = ty0 + i64::from(target.size.h);

        // O(1) fast path for the common case where the final overlapping op
        // covers the entire target (single `Add` or full-cover `Subtract`).
        let mut saw_overlap = false;
        for entry in self.rects.iter().rev() {
            if entry.rect.size.w <= 0 || entry.rect.size.h <= 0 {
                continue;
            }
            let rx0 = i64::from(entry.rect.loc.x);
            let ry0 = i64::from(entry.rect.loc.y);
            let rx1 = rx0 + i64::from(entry.rect.size.w);
            let ry1 = ry0 + i64::from(entry.rect.size.h);
            if rx1 <= tx0 || rx0 >= tx1 || ry1 <= ty0 || ry0 >= ty1 {
                continue;
            }
            saw_overlap = true;
            if rx0 <= tx0 && ry0 <= ty0 && rx1 >= tx1 && ry1 >= ty1 {
                return entry.kind == RectangleKind::Add;
            }
            break;
        }
        if !saw_overlap {
            return false;
        }

        // Exact compressed-coordinate row-bitset sweep over rects clipped to `target`.
        let mut clipped = Vec::with_capacity(self.rects.len());
        let mut xs = Vec::with_capacity(2 + self.rects.len() * 2);
        let mut ys = Vec::with_capacity(2 + self.rects.len() * 2);
        xs.push(tx0);
        xs.push(tx1);
        ys.push(ty0);
        ys.push(ty1);

        let mut any_add = false;
        for entry in &self.rects {
            if entry.rect.size.w <= 0 || entry.rect.size.h <= 0 {
                continue;
            }
            let cx0 = i64::from(entry.rect.loc.x).max(tx0);
            let cy0 = i64::from(entry.rect.loc.y).max(ty0);
            let cx1 = (i64::from(entry.rect.loc.x) + i64::from(entry.rect.size.w)).min(tx1);
            let cy1 = (i64::from(entry.rect.loc.y) + i64::from(entry.rect.size.h)).min(ty1);
            if cx1 <= cx0 || cy1 <= cy0 {
                continue;
            }
            if entry.kind == RectangleKind::Add {
                any_add = true;
            }
            clipped.push((entry.kind, cx0, cy0, cx1, cy1));
            xs.push(cx0);
            xs.push(cx1);
            ys.push(cy0);
            ys.push(cy1);
        }
        if !any_add {
            return false;
        }

        xs.sort_unstable();
        xs.dedup();
        ys.sort_unstable();
        ys.dedup();
        let nx = xs.len() - 1;
        let ny = ys.len() - 1;
        let words_per_row = nx.div_ceil(64);
        let mut grid = vec![0u64; ny * words_per_row];

        for (kind, cx0, cy0, cx1, cy1) in clipped {
            let ix0 = xs.binary_search(&cx0).expect("clipped x0 present in xs");
            let ix1 = xs.binary_search(&cx1).expect("clipped x1 present in xs");
            let iy0 = ys.binary_search(&cy0).expect("clipped y0 present in ys");
            let iy1 = ys.binary_search(&cy1).expect("clipped y1 present in ys");
            let w0 = ix0 / 64;
            let w1 = (ix1 - 1) / 64;
            let start_mask = !0u64 << (ix0 % 64);
            let end_rem = ix1 % 64;
            let end_mask = if end_rem == 0 {
                !0u64
            } else {
                (1u64 << end_rem) - 1
            };
            let is_add = kind == RectangleKind::Add;
            for iy in iy0..iy1 {
                let row = &mut grid[iy * words_per_row..(iy + 1) * words_per_row];
                if w0 == w1 {
                    let mask = start_mask & end_mask;
                    if is_add {
                        row[w0] |= mask;
                    } else {
                        row[w0] &= !mask;
                    }
                } else if is_add {
                    row[w0] |= start_mask;
                    row[w0 + 1..w1].fill(!0u64);
                    row[w1] |= end_mask;
                } else {
                    row[w0] &= !start_mask;
                    row[w0 + 1..w1].fill(0);
                    row[w1] &= !end_mask;
                }
            }
        }

        let last_rem = nx % 64;
        let last_mask = if last_rem == 0 {
            !0u64
        } else {
            (1u64 << last_rem) - 1
        };
        for iy in 0..ny {
            let row = &grid[iy * words_per_row..(iy + 1) * words_per_row];
            if row[..words_per_row - 1].iter().any(|&w| w != !0u64)
                || row[words_per_row - 1] != last_mask
            {
                return false;
            }
        }
        true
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
}

/// Validated `zwp_text_input_v3.set_surrounding_text` payload.
#[derive(Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TextInputSurroundingText {
    pub text: String,
    pub cursor: u32,
    pub anchor: u32,
}

/// Validates `text` (no NUL) and UTF-8 char-boundary byte offsets
/// `0 <= cursor, anchor <= text.len()`. When `text.len() > MAX_TEXT_INPUT_STRING_LEN`,
/// window-truncates `text` on valid UTF-8 char boundaries around
/// `[min(cursor, anchor), max(cursor, anchor)]` (or anchored at `cursor` when
/// the selection itself exceeds `MAX_TEXT_INPUT_STRING_LEN`) and rebases both
/// offsets relative to the window start.
impl TextInputSurroundingText {
    pub fn sanitize(text: String, cursor: i32, anchor: i32) -> Option<Self> {
        if text.contains('\0') {
            return None;
        }
        let cursor = usize::try_from(cursor).ok()?;
        let anchor = usize::try_from(anchor).ok()?;
        if cursor > text.len()
            || anchor > text.len()
            || !text.is_char_boundary(cursor)
            || !text.is_char_boundary(anchor)
        {
            return None;
        }
        if text.len() <= MAX_TEXT_INPUT_STRING_LEN {
            return Some(Self {
                text,
                cursor: cursor as u32,
                anchor: anchor as u32,
            });
        }
        let sel_start = cursor.min(anchor);
        let sel_end = cursor.max(anchor);
        let sel_len = sel_end - sel_start;
        let (win_start, win_end, new_cursor, new_anchor) = if sel_len <= MAX_TEXT_INPUT_STRING_LEN {
            let slack = MAX_TEXT_INPUT_STRING_LEN - sel_len;
            let half = slack / 2;
            let mut raw_start = sel_start.saturating_sub(half);
            let before_used = sel_start - raw_start;
            let raw_end = (sel_end + (slack - before_used)).min(text.len());
            if raw_end == text.len() {
                raw_start = raw_end.saturating_sub(MAX_TEXT_INPUT_STRING_LEN);
            }
            let start = text.ceil_char_boundary(raw_start);
            let end = text.floor_char_boundary((start + MAX_TEXT_INPUT_STRING_LEN).min(text.len()));
            (start, end, cursor - start, anchor - start)
        } else if cursor <= anchor {
            let start = cursor;
            let end = text.floor_char_boundary((start + MAX_TEXT_INPUT_STRING_LEN).min(text.len()));
            (start, end, 0, end - start)
        } else {
            let end = cursor;
            let start = text.ceil_char_boundary(end.saturating_sub(MAX_TEXT_INPUT_STRING_LEN));
            (start, end, end - start, 0)
        };
        let window = text[win_start..win_end].to_string();
        Some(Self {
            text: window,
            cursor: new_cursor as u32,
            anchor: new_anchor as u32,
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
    /// cursor offsets. If `(cursor_begin, cursor_end)` is neither `(-1, -1)`
    /// nor a pair of valid UTF-8 char-boundary byte offsets within `text`,
    /// normalizes both to `(-1, -1)` (hidden cursor) so composing text is
    /// preserved instead of erased.
    pub fn sanitize(text: Option<String>, cursor_begin: i32, cursor_end: i32) -> Option<Self> {
        let text = match text {
            Some(s) => Some(sanitize_text_input_string(s)?),
            None => None,
        };
        let candidate = Self {
            text,
            cursor_begin,
            cursor_end,
        };
        if candidate.is_valid() {
            Some(candidate)
        } else {
            Some(Self {
                text: candidate.text,
                cursor_begin: -1,
                cursor_end: -1,
            })
        }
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

/// Double-buffered `wp_tearing_control_v1` presentation hint.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum PresentationHint {
    #[default]
    Vsync,
    Async,
}

/// One-shot per-commit `wp_fifo_v1` barrier flags forwarded from `wprsd` to
/// `wprsc` for video and Vulkan FIFO pacing.
///
/// Interactive desktop surfaces that do not bind `wp_fifo_v1` leave both flags
/// `false`, keeping immediate mailbox presentation on `wprsc`.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct FifoCommitState {
    pub set_barrier: bool,
    pub wait_barrier: bool,
}

impl FifoCommitState {
    #[inline]
    pub const fn is_empty(self) -> bool {
        !self.set_barrier && !self.wait_barrier
    }
}

/// Maximum relative presentation delay (`10 s`) accepted on the wire for a
/// single `wp_commit_timing_v1` commit constraint.
pub const MAX_COMMIT_TIMING_DELAY_NS: u64 = 10_000_000_000;

/// Strict upper bound (`1_000_000_000`) for Wayland `tv_nsec` presentation
/// and commit-timing nanosecond fields.
pub const MAX_VALID_TV_NSEC: u32 = 999_999_999;

/// Host `wp_presentation_feedback.presented` scanout phase and refresh-rate
/// sample forwarded from `wprsc` to `wprsd`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct OutputPresentationFeedback {
    /// Host `wl_output` ID from `wp_presentation_feedback.sync_output`.
    pub output_id: u32,
    /// Host scanout seconds (`(tv_sec_hi << 32) | tv_sec_lo`).
    pub tv_sec: u64,
    /// Host scanout nanoseconds (strictly `< 1_000_000_000`).
    pub tv_nsec: u32,
    /// Host refresh period in nanoseconds (`0` signals VRR / unknown refresh).
    pub refresh_ns: u32,
    /// Elapsed nanoseconds on `wprsc` between host scanout and event dispatch
    /// (`0` when unavailable or when host clock differs from `CLOCK_MONOTONIC`).
    pub age_ns: u32,
    /// Host `wp_presentation_feedback.kind` bitmask.
    pub flags: u32,
}

impl OutputPresentationFeedback {
    #[inline]
    pub const fn has_valid_timestamp(&self) -> bool {
        self.tv_nsec <= MAX_VALID_TV_NSEC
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
    pub presentation_hint: PresentationHint,
    /// One-shot per-commit `wp_fifo_v1` barrier flags; never persisted across
    /// commits.
    pub fifo: FifoCommitState,
    /// One-shot per-commit `wp_commit_timing_v1` relative presentation delay
    /// (`<= MAX_COMMIT_TIMING_DELAY_NS`); never persisted across commits.
    pub commit_timing_delay_ns: Option<u64>,
    /// Double-buffered `wp_alpha_modifier_v1` surface alpha factor (`factor /
    /// u32::MAX`), or `None` for the protocol default (`u32::MAX` / `1.0`).
    pub alpha_multiplier: Option<u32>,
    /// Double-buffered `ext_background_effect_v1` surface-local blur region, or
    /// `None` when no blur is applied.
    pub blur_region: Option<Region>,
    /// Double-buffered `wp_color_management_v1` parametric / Windows HDR image
    /// description and render intent, or `None` for the protocol default sRGB.
    pub color_description: Option<SurfaceColorDescription>,

    // Interfaces
    pub xdg_surface_state: Option<xdg_shell::XdgSurfaceState>,
}

impl SurfaceState {
    pub fn new(client: ClientId, id: WlSurfaceId, buffer: Option<BufferAssignment>) -> Self {
        Self {
            client,
            id,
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
            presentation_hint: PresentationHint::Vsync,
            fifo: FifoCommitState::default(),
            commit_timing_delay_ns: None,
            alpha_multiplier: None,
            blur_region: None,
            color_description: None,
            xdg_surface_state: None,
        }
    }

    pub const fn client_surface(&self) -> ClientSurface {
        ClientSurface {
            client: self.client,
            surface: self.id,
        }
    }

    pub fn set_external_buffer(&mut self, metadata: BufferMetadata) -> Result<BufferMetadata> {
        metadata.validate().location(loc!())?;
        self.buffer = Some(BufferAssignment::New(metadata));
        Ok(metadata)
    }

    #[instrument(skip_all, level = "debug")]
    pub fn clone_without_buffer(&self) -> Self {
        let mut clone = self.clone();
        clone.buffer = None;
        clone.fifo = FifoCommitState::default();
        clone.commit_timing_delay_ns = None;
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

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct Mode {
    pub dimensions: Size<i32>,
    pub refresh_rate: i32,
    pub current: bool,
    pub preferred: bool,
}

/// Maximum byte length of each wire string field on [`OutputInfo`] (`name`,
/// `make`, `model`, `description`).
pub const MAX_OUTPUT_STRING_LEN: usize = 1024;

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

impl OutputInfo {
    pub fn has_valid_wire_strings(&self) -> bool {
        let valid = |s: &str| s.len() <= MAX_OUTPUT_STRING_LEN && !s.contains('\0');
        valid(&self.model)
            && valid(&self.make)
            && self.name.as_deref().is_none_or(valid)
            && self.description.as_deref().is_none_or(valid)
    }
}

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum SurfaceRequestPayload {
    Commit(Box<SurfaceState>),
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
    /// Set by `wprsc` when the host DnD offer carries the echo marker matching
    /// `wprsc`'s currently active remote `StartDrag.source_id`, allowing
    /// `wprsd` to short-circuit `wl_data_offer.receive` directly to the local
    /// `WlDataSource` without crossing the network.
    pub local_source_id: Option<u64>,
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
    /// Same-client internal drag (`wl_data_device.start_drag(NULL, ...)`).
    StartInternalDrag {
        origin: ClientSurface,
        icon: Option<ClientSurface>,
        serial: u32,
    },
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
    DnDSourceActions {
        offer_id: u64,
        actions: u32,
    },
    DnDActionSelected {
        offer_id: u64,
        action: u32,
    },

    // wl_data_device drag-and-drop events
    DnDEnter(DragEnter),
    DnDLeave {
        offer_id: u64,
    },
    DnDMotion {
        offer_id: u64,
        loc: Point<f64>,
    },
    DnDDrop {
        offer_id: u64,
    },
    // Same-client internal drag-and-drop events (offer-less `wl_data_device.enter`)
    InternalDnDEnter {
        surface: WlSurfaceId,
        loc: Point<f64>,
    },
    InternalDnDMotion {
        loc: Point<f64>,
    },
    InternalDnDDrop,
    InternalDnDLeave,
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
    // Requests from remote source application to host compositor.
    SourceRequest(DataSourceRequest),
    // Requests from remote destination application to host compositor.
    DestinationRequest(DataDestinationRequest),
    TransferData(TransferId, DataToTransfer),
    FileDrop(FileDropMessage),
}

#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum DataEvent {
    // Feedback from host compositor to remote source application.
    SourceEvent(DataSourceEvent),
    // Events from host compositor for remote data destination.
    DestinationEvent(DataDestinationEvent),
    TransferData(TransferId, DataToTransfer),
    FileDrop(FileDropMessage),
}

#[derive(Debug, Clone, PartialEq, Eq, Archive, Deserialize, Serialize)]
pub enum OutputEvent {
    New(OutputInfo),
    Update(OutputInfo),
    Destroy(OutputInfo),
    /// Sent by a client once its initial batch of [`OutputEvent::New`] events
    /// (plus initial session configuration such as compression mode and lock
    /// state) has been emitted for the current connection, allowing `wprsd` to
    /// prune any stale outputs carried over from a previous session atomically
    /// and dispatch initial surface sync.
    SyncComplete,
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
    /// Picture Loss Indication (PLI): requests the next AV1 frame for this
    /// surface be encoded as a keyframe without resetting `ClientTileCache` or
    /// dropping the surface's shadow buffer.
    VideoKeyframeRequested,
    PreferredFractionalScale(u32),
    PreferredBufferScale(i32),
    PreferredBufferTransform(Transform),
    Paused(bool),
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

impl ViewportState {
    /// Returns `true` when `src` and `dst` satisfy `wp_viewport` protocol
    /// preconditions (finite non-negative source origin, positive source
    /// dimensions, and positive destination dimensions).
    #[inline]
    pub const fn has_valid_bounds(&self) -> bool {
        let src_ok = match self.src {
            None => true,
            Some(r) => {
                r.loc.x.is_finite()
                    && r.loc.y.is_finite()
                    && r.size.w.is_finite()
                    && r.size.h.is_finite()
                    && r.loc.x >= 0.0
                    && r.loc.y >= 0.0
                    && r.size.w > 0.0
                    && r.size.h > 0.0
            },
        };
        let dst_ok = match self.dst {
            None => true,
            Some(d) => d.w > 0 && d.h > 0,
        };
        src_ok && dst_ok
    }
}

/// Maximum byte length of an `xdg_activation_v1` token forwarded over the wire.
///
/// Wayland's single-message wire buffer is 4096 bytes; capping tokens at 2048
/// bytes keeps both `xdg_activation_token_v1.done` and
/// `xdg_activation_v1.activate` well within protocol limits.
pub const MAX_ACTIVATION_TOKEN_LEN: usize = 2048;

/// Maximum byte length of an `xdg_activation_token_v1.set_app_id` string
/// forwarded over the wire.
pub const MAX_ACTIVATION_APP_ID_LEN: usize = 512;

/// Maximum number of concurrent pending `xdg_activation_token_v1` requests
/// tracked in flight across `wprsd` and `wprsc`.
pub const MAX_PENDING_ACTIVATION_TOKENS: usize = 64;

/// Validates an `xdg_activation_v1` token string, rejecting empty, oversized,
/// or interior-NUL strings (Wayland strings are NUL-terminated on the wire).
pub fn sanitize_activation_token(token: String) -> Option<String> {
    if token.is_empty() || token.len() > MAX_ACTIVATION_TOKEN_LEN || token.contains('\0') {
        return None;
    }
    Some(token)
}

/// Validates an `xdg_activation_token_v1` `app_id` string, rejecting empty,
/// oversized, or interior-NUL strings.
pub fn sanitize_activation_app_id(app_id: String) -> Option<String> {
    if app_id.is_empty() || app_id.len() > MAX_ACTIVATION_APP_ID_LEN || app_id.contains('\0') {
        return None;
    }
    Some(app_id)
}

/// Requests forwarded from `wprsd` to `wprsc` for `xdg_activation_v1`.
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

// ===========================================================================
// `wp_color_management_v1` (v1..=v3) parametric + Windows HDR wire types (`CM4`)
// ===========================================================================

/// Supported `wp_color_manager_v1::feature` bit positions (`1 << feature`).
///
/// Bit 0 (`icc_v2_v4`) is intentionally excluded: `wprs` never forwards raw
/// ICC profile file descriptors or bakes 3D LUTs.
pub const COLOR_FEATURE_PARAMETRIC: u32 = 1 << 1;
pub const COLOR_FEATURE_SET_PRIMARIES: u32 = 1 << 2;
pub const COLOR_FEATURE_SET_TF_POWER: u32 = 1 << 3;
pub const COLOR_FEATURE_SET_LUMINANCES: u32 = 1 << 4;
pub const COLOR_FEATURE_SET_MASTERING_DISPLAY_PRIMARIES: u32 = 1 << 5;
pub const COLOR_FEATURE_EXTENDED_TARGET_VOLUME: u32 = 1 << 6;
pub const COLOR_FEATURE_WINDOWS_SCRGB: u32 = 1 << 7;
pub const COLOR_FEATURE_WINDOWS_BT2100: u32 = 1 << 8;

/// Mask of all `wp_color_manager_v1::feature` bits supported by `wprs` (v1..=v3).
pub const COLOR_FEATURES_SUPPORTED_MASK: u32 = COLOR_FEATURE_PARAMETRIC
    | COLOR_FEATURE_SET_PRIMARIES
    | COLOR_FEATURE_SET_TF_POWER
    | COLOR_FEATURE_SET_LUMINANCES
    | COLOR_FEATURE_SET_MASTERING_DISPLAY_PRIMARIES
    | COLOR_FEATURE_EXTENDED_TARGET_VOLUME
    | COLOR_FEATURE_WINDOWS_SCRGB
    | COLOR_FEATURE_WINDOWS_BT2100;

/// Mask of all `wp_color_manager_v1::render_intent` bits (`0..=5`).
pub const COLOR_INTENTS_SUPPORTED_MASK: u32 =
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5);

/// Mask of all `wp_color_manager_v1::primaries` bits (`1..=10`).
pub const COLOR_PRIMARIES_SUPPORTED_MASK: u32 = (1 << 1)
    | (1 << 2)
    | (1 << 3)
    | (1 << 4)
    | (1 << 5)
    | (1 << 6)
    | (1 << 7)
    | (1 << 8)
    | (1 << 9)
    | (1 << 10);

/// Mask of all `wp_color_manager_v1::transfer_function` bits (`1..=14`).
pub const COLOR_TFS_SUPPORTED_MASK: u32 = (1 << 1)
    | (1 << 2)
    | (1 << 3)
    | (1 << 4)
    | (1 << 5)
    | (1 << 6)
    | (1 << 7)
    | (1 << 8)
    | (1 << 9)
    | (1 << 10)
    | (1 << 11)
    | (1 << 12)
    | (1 << 13)
    | (1 << 14);

/// Minimum and maximum valid `set_tf_power` exponent (`1.0..=10.0` scaled by
/// `10_000`) per `color-management-v1.xml`.
pub const COLOR_TF_POWER_MIN: u32 = 10_000;
pub const COLOR_TF_POWER_MAX: u32 = 100_000;

/// Inclusive bounds on `set_primaries` / `set_mastering_display_primaries`
/// coordinates in `1 / 1_000_000` CIE 1931 xy units (`[-1.0, 10.0]`).
pub const COLOR_PRIMARIES_COORD_MIN: i32 = -1_000_000;
pub const COLOR_PRIMARIES_COORD_MAX: i32 = 10_000_000;

/// `wp_color_manager_v1::render_intent` values (v1..=v3).
#[repr(u8)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum ColorRenderIntent {
    Perceptual = 0,
    Relative = 1,
    Saturation = 2,
    Absolute = 3,
    RelativeBpc = 4,
    AbsoluteNoAdaptation = 5,
}

impl ColorRenderIntent {
    #[inline]
    pub const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }

    #[inline]
    pub const fn from_protocol_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Perceptual),
            1 => Some(Self::Relative),
            2 => Some(Self::Saturation),
            3 => Some(Self::Absolute),
            4 => Some(Self::RelativeBpc),
            5 => Some(Self::AbsoluteNoAdaptation),
            _ => None,
        }
    }
}

/// `wp_color_manager_v1::primaries` named primaries (v1..=v3).
#[repr(u8)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum ColorPrimariesNamed {
    Srgb = 1,
    PalM = 2,
    Pal = 3,
    Ntsc = 4,
    GenericFilm = 5,
    Bt2020 = 6,
    Cie1931Xyz = 7,
    DciP3 = 8,
    DisplayP3 = 9,
    AdobeRgb = 10,
}

impl ColorPrimariesNamed {
    #[inline]
    pub const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }

    #[inline]
    pub const fn from_protocol_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Srgb),
            2 => Some(Self::PalM),
            3 => Some(Self::Pal),
            4 => Some(Self::Ntsc),
            5 => Some(Self::GenericFilm),
            6 => Some(Self::Bt2020),
            7 => Some(Self::Cie1931Xyz),
            8 => Some(Self::DciP3),
            9 => Some(Self::DisplayP3),
            10 => Some(Self::AdobeRgb),
            _ => None,
        }
    }
}

/// `wp_color_manager_v1::transfer_function` named transfer functions (v1..=v3).
#[repr(u8)]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum ColorTransferFunctionNamed {
    Bt1886 = 1,
    Gamma22 = 2,
    Gamma28 = 3,
    St240 = 4,
    ExtLinear = 5,
    Log100 = 6,
    Log316 = 7,
    XvYcc = 8,
    Srgb = 9,
    ExtSrgb = 10,
    St2084Pq = 11,
    St428 = 12,
    Hlg = 13,
    CompoundPower24 = 14,
}

impl ColorTransferFunctionNamed {
    #[inline]
    pub const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }

    #[inline]
    pub const fn from_protocol_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Bt1886),
            2 => Some(Self::Gamma22),
            3 => Some(Self::Gamma28),
            4 => Some(Self::St240),
            5 => Some(Self::ExtLinear),
            6 => Some(Self::Log100),
            7 => Some(Self::Log316),
            8 => Some(Self::XvYcc),
            9 => Some(Self::Srgb),
            10 => Some(Self::ExtSrgb),
            11 => Some(Self::St2084Pq),
            12 => Some(Self::St428),
            13 => Some(Self::Hlg),
            14 => Some(Self::CompoundPower24),
            _ => None,
        }
    }
}

/// Primaries specification for a parametric `wp_image_description_v1`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum ColorPrimariesSpec {
    Named(ColorPrimariesNamed),
    /// `[r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y]` in `1 / 1_000_000` units.
    Custom([i32; 8]),
}

/// Transfer function specification for a parametric `wp_image_description_v1`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum ColorTransferFunctionSpec {
    Named(ColorTransferFunctionNamed),
    /// Pure power-law exponent scaled by `10_000` (`10_000..=100_000`).
    Power(u32),
}

/// Primary color volume luminance metadata (`set_luminances`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub struct ColorLuminances {
    /// Minimum luminance in `0.0001 cd/m²` units.
    pub min_lum: u32,
    /// Maximum luminance in integer `cd/m²`.
    pub max_lum: u32,
    /// Reference white luminance in integer `cd/m²`.
    pub reference_lum: u32,
}

/// Mastering display luminance metadata (`set_mastering_luminance`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub struct ColorMasteringLuminance {
    /// Minimum mastering luminance in `0.0001 cd/m²` units.
    pub min_lum: u32,
    /// Maximum mastering luminance in integer `cd/m²`.
    pub max_lum: u32,
}

/// Compact wire representation of a parametric or Windows HDR
/// `wp_image_description_v1` (zero ICC blobs).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum ParametricImageDescription {
    WindowsScRgb,
    WindowsBt2100,
    Parametric {
        primaries: ColorPrimariesSpec,
        transfer_function: ColorTransferFunctionSpec,
        luminances: Option<ColorLuminances>,
        mastering_primaries: Option<[i32; 8]>,
        mastering_luminance: Option<ColorMasteringLuminance>,
        max_cll: Option<u32>,
        max_fall: Option<u32>,
    },
}

/// Double-buffered surface color description attached via
/// `wp_color_management_surface_v1::set_image_description`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub struct SurfaceColorDescription {
    pub image_description: ParametricImageDescription,
    pub render_intent: ColorRenderIntent,
}

/// Host compositor `wp_color_management_v1` parametric/Windows capabilities and
/// preferred output image description advertised from `wprsc`/`wprsc-web` to
/// `wprsd`.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub struct ColorManagerHostCaps {
    /// Bitmask of advertised `wp_color_manager_v1::feature` bits (`1 << f`),
    /// always excluding bit 0 (`icc_v2_v4`).
    pub supported_features: u32,
    /// Bitmask of advertised `wp_color_manager_v1::transfer_function` bits.
    pub supported_tfs: u32,
    /// Bitmask of advertised `wp_color_manager_v1::primaries` bits.
    pub supported_primaries: u32,
    /// Bitmask of advertised `wp_color_manager_v1::render_intent` bits.
    pub supported_intents: u32,
    /// Preferred parametric image description reported by the host output, if
    /// available (for example, Display-P3 SDR or BT.2020 PQ HDR).
    pub preferred_description: Option<ParametricImageDescription>,
}

/// GPU compute `diff_and_scan.comp` HDR-to-SDR tone-mapping mode derived from a
/// surface's committed color description and pixel format (`CM5`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum HdrToneMapMode {
    /// Standard 8-bit/10-bit SDR sRGB or Display-P3 passthrough (`src_color_mode = 0`).
    Sdr,
    /// SMPTE ST 2084 PQ BT.2020 -> 8-bit sRGB tone-mapping (`src_color_mode = 1`).
    PqBt2020 { sdr_white_nits: u32 },
    /// Linear scRGB (`1.0 = 80 cd/m²` or `ext_linear`) -> 8-bit sRGB tone-mapping
    /// (`src_color_mode = 2`).
    LinearScRgb { sdr_white_nits: u32 },
}

/// Converts a CTA-861.3 / ST.2086 chromaticity value in `1 / 50_000` units
/// (`0..=50_000`) into `wp_color_management_v1` `1 / 1_000_000` units using
/// exact 64-bit arithmetic so values `>= 2148` never overflow `i32`.
#[inline]
pub fn scale_st2086_chromaticity_to_wayland(val_50k: u16) -> i32 {
    let scaled = i64::from(val_50k) * 20;
    i32::try_from(scaled).expect("u16 * 20 always fits in i32")
}

/// Validates `[r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y]` CIE 1931 chromaticity
/// coordinates (`1 / 1_000_000` units) for finite range, positive white point,
/// and non-degenerate (invertible) primary triangle area.
pub fn validate_color_primaries_coords(coords: [i32; 8]) -> Result<()> {
    for c in coords {
        if !(COLOR_PRIMARIES_COORD_MIN..=COLOR_PRIMARIES_COORD_MAX).contains(&c) {
            bail!(
                "Color primaries coordinate {c} outside valid range {COLOR_PRIMARIES_COORD_MIN}..={COLOR_PRIMARIES_COORD_MAX}."
            );
        }
    }
    let [rx, ry, gx, gy, bx, by, wx, wy] = coords;
    if wx <= 0 || wy <= 0 {
        bail!("Color primaries white point ({wx}, {wy}) must be strictly positive.");
    }
    let cross = (i128::from(gx) - i128::from(rx)) * (i128::from(by) - i128::from(ry))
        - (i128::from(gy) - i128::from(ry)) * (i128::from(bx) - i128::from(rx));
    if cross == 0 {
        bail!("Color primaries triangle is degenerate (collinear primaries).");
    }
    Ok(())
}

/// Validates `set_tf_power` exponent bounds (`10_000..=100_000`).
pub fn validate_tf_power(eexp: u32) -> Result<()> {
    if !(COLOR_TF_POWER_MIN..=COLOR_TF_POWER_MAX).contains(&eexp) {
        bail!(
            "Color transfer function power exponent {eexp} outside valid range {COLOR_TF_POWER_MIN}..={COLOR_TF_POWER_MAX}."
        );
    }
    Ok(())
}

/// Validates `set_luminances(min_lum, max_lum, reference_lum)` ordering using
/// exact `u64` scaling (`min_lum` is in `0.0001 cd/m²`, `max_lum` and
/// `reference_lum` are in `cd/m²`).
///
/// Per `color-management-v1.xml`, `max_lum` is ignored when the transfer
/// function is `st2084_pq` (treated as `min_lum + 10_000 cd/m²`), whereas
/// `reference_lum` must always strictly exceed `min_lum / 10_000`.
pub fn validate_color_luminances(
    min_lum: u32,
    max_lum: u32,
    reference_lum: u32,
    is_pq: bool,
) -> Result<()> {
    let min_scaled = u64::from(min_lum);
    if !is_pq && u64::from(max_lum) * 10_000 <= min_scaled {
        bail!(
            "Invalid color luminances: max_lum ({max_lum} cd/m²) must exceed min_lum ({min_lum} * 1e-4 cd/m²)."
        );
    }
    if u64::from(reference_lum) * 10_000 <= min_scaled {
        bail!(
            "Invalid color luminances: reference_lum ({reference_lum} cd/m²) must exceed min_lum ({min_lum} * 1e-4 cd/m²)."
        );
    }
    Ok(())
}

/// Validates `set_mastering_luminance(min_lum, max_lum)` ordering (`(0, 0)`
/// unsets the mastering luminance; otherwise `max_lum > min_lum / 10_000`).
pub fn validate_mastering_luminance(min_lum: u32, max_lum: u32) -> Result<()> {
    if min_lum == 0 && max_lum == 0 {
        return Ok(());
    }
    if u64::from(max_lum) * 10_000 <= u64::from(min_lum) {
        bail!(
            "Invalid mastering luminance: max_lum ({max_lum} cd/m²) must exceed min_lum ({min_lum} * 1e-4 cd/m²)."
        );
    }
    Ok(())
}

impl ParametricImageDescription {
    /// Returns the default parametric sRGB description (`Srgb` primaries,
    /// `Gamma22` transfer function).
    pub const fn srgb_default() -> Self {
        Self::Parametric {
            primaries: ColorPrimariesSpec::Named(ColorPrimariesNamed::Srgb),
            transfer_function: ColorTransferFunctionSpec::Named(
                ColorTransferFunctionNamed::Gamma22,
            ),
            luminances: None,
            mastering_primaries: None,
            mastering_luminance: None,
            max_cll: None,
            max_fall: None,
        }
    }

    /// Returns a Display-P3 SDR parametric image description (used by
    /// Display-P3 browser canvases and remote P3 outputs).
    pub const fn display_p3_sdr() -> Self {
        Self::Parametric {
            primaries: ColorPrimariesSpec::Named(ColorPrimariesNamed::DisplayP3),
            transfer_function: ColorTransferFunctionSpec::Named(
                ColorTransferFunctionNamed::Gamma22,
            ),
            luminances: None,
            mastering_primaries: None,
            mastering_luminance: None,
            max_cll: None,
            max_fall: None,
        }
    }

    /// Validates all internal parametric invariants (primaries invertibility,
    /// power exponent range, and `u64` luminance ordering).
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::WindowsScRgb | Self::WindowsBt2100 => Ok(()),
            Self::Parametric {
                primaries,
                transfer_function,
                luminances,
                mastering_primaries,
                mastering_luminance,
                ..
            } => {
                if let ColorPrimariesSpec::Custom(coords) = primaries {
                    validate_color_primaries_coords(coords)?;
                }
                let is_pq = matches!(
                    transfer_function,
                    ColorTransferFunctionSpec::Named(ColorTransferFunctionNamed::St2084Pq)
                );
                if let ColorTransferFunctionSpec::Power(eexp) = transfer_function {
                    validate_tf_power(eexp)?;
                }
                if let Some(lum) = luminances {
                    validate_color_luminances(lum.min_lum, lum.max_lum, lum.reference_lum, is_pq)?;
                }
                if let Some(mp) = mastering_primaries {
                    validate_color_primaries_coords(mp)?;
                }
                if let Some(ml) = mastering_luminance {
                    validate_mastering_luminance(ml.min_lum, ml.max_lum)?;
                }
                Ok(())
            },
        }
    }

    /// Returns `true` when this description tags an SDR Display-P3 surface
    /// suitable for 8-bit Display-P3 passthrough on `speshka` and `wprsc-web`.
    pub const fn is_display_p3_sdr(&self) -> bool {
        matches!(
            self,
            Self::Parametric {
                primaries: ColorPrimariesSpec::Named(ColorPrimariesNamed::DisplayP3),
                transfer_function: ColorTransferFunctionSpec::Named(
                    ColorTransferFunctionNamed::Srgb
                        | ColorTransferFunctionNamed::Gamma22
                        | ColorTransferFunctionNamed::CompoundPower24
                ),
                ..
            }
        )
    }

    /// Classifies the GPU compute tone-mapping mode needed when converting
    /// this surface to 8-bit SDR sRGB (`CM5`).
    pub const fn hdr_tone_map_mode(&self) -> HdrToneMapMode {
        match *self {
            Self::WindowsScRgb => HdrToneMapMode::LinearScRgb { sdr_white_nits: 80 },
            Self::WindowsBt2100 => HdrToneMapMode::PqBt2020 {
                sdr_white_nits: 203,
            },
            Self::Parametric {
                transfer_function:
                    ColorTransferFunctionSpec::Named(ColorTransferFunctionNamed::St2084Pq),
                luminances,
                ..
            } => {
                let nits = match luminances {
                    Some(l) if l.reference_lum >= 80 && l.reference_lum <= 1000 => l.reference_lum,
                    _ => 203,
                };
                HdrToneMapMode::PqBt2020 {
                    sdr_white_nits: nits,
                }
            },
            Self::Parametric {
                transfer_function:
                    ColorTransferFunctionSpec::Named(ColorTransferFunctionNamed::ExtLinear),
                ..
            } => HdrToneMapMode::LinearScRgb { sdr_white_nits: 80 },
            Self::Parametric { .. } => HdrToneMapMode::Sdr,
        }
    }
}

impl ColorManagerHostCaps {
    /// Returns the baseline capability set supported by `wprsd` itself (never
    /// includes `icc_v2_v4`).
    pub const fn server_supported() -> Self {
        Self {
            supported_features: COLOR_FEATURES_SUPPORTED_MASK,
            supported_tfs: COLOR_TFS_SUPPORTED_MASK,
            supported_primaries: COLOR_PRIMARIES_SUPPORTED_MASK,
            supported_intents: COLOR_INTENTS_SUPPORTED_MASK,
            preferred_description: None,
        }
    }

    /// Returns a Display-P3 SDR capability set advertised by `wprsc-web` when
    /// the browser reports `matchMedia("(color-gamut: p3)").matches`.
    pub const fn web_display_p3_sdr() -> Self {
        Self {
            supported_features: COLOR_FEATURE_PARAMETRIC,
            supported_tfs: ColorTransferFunctionNamed::Gamma22.bit()
                | ColorTransferFunctionNamed::Srgb.bit()
                | ColorTransferFunctionNamed::CompoundPower24.bit(),
            supported_primaries: ColorPrimariesNamed::Srgb.bit()
                | ColorPrimariesNamed::DisplayP3.bit(),
            supported_intents: ColorRenderIntent::Perceptual.bit()
                | ColorRenderIntent::Relative.bit(),
            preferred_description: Some(ParametricImageDescription::display_p3_sdr()),
        }
    }

    /// Masks out unsupported/unknown bits (including `icc_v2_v4` bit 0) and
    /// drops any invalid `preferred_description`.
    pub fn sanitize(self) -> Self {
        let preferred_description = self
            .preferred_description
            .filter(|desc| desc.validate().is_ok());
        Self {
            supported_features: self.supported_features & COLOR_FEATURES_SUPPORTED_MASK,
            supported_tfs: self.supported_tfs & COLOR_TFS_SUPPORTED_MASK,
            supported_primaries: self.supported_primaries & COLOR_PRIMARIES_SUPPORTED_MASK,
            supported_intents: self.supported_intents & COLOR_INTENTS_SUPPORTED_MASK,
            preferred_description,
        }
    }

    /// Intersects `self` (host capabilities) with `other` (`wprsd` capabilities)
    /// while preserving `self.preferred_description` if valid.
    pub fn intersect(self, other: Self) -> Self {
        let a = self.sanitize();
        let b = other.sanitize();
        Self {
            supported_features: a.supported_features & b.supported_features,
            supported_tfs: a.supported_tfs & b.supported_tfs,
            supported_primaries: a.supported_primaries & b.supported_primaries,
            supported_intents: a.supported_intents & b.supported_intents,
            preferred_description: a.preferred_description,
        }
    }

    /// Returns `true` when at least one usable image-description creation
    /// feature and at least one render intent are available.
    pub const fn is_usable(&self) -> bool {
        let has_creator = (self.supported_features
            & (COLOR_FEATURE_PARAMETRIC
                | COLOR_FEATURE_WINDOWS_SCRGB
                | COLOR_FEATURE_WINDOWS_BT2100))
            != 0;
        has_creator && self.supported_intents != 0
    }

    /// Returns `true` iff every feature, transfer function, primaries value,
    /// and render intent required to construct `desc` and apply `intent` is
    /// advertised in `self`.
    pub fn supports_description(
        &self,
        desc: &ParametricImageDescription,
        intent: ColorRenderIntent,
    ) -> bool {
        if (self.supported_intents & intent.bit()) == 0 {
            return false;
        }
        if desc.validate().is_err() {
            return false;
        }
        match *desc {
            ParametricImageDescription::WindowsScRgb => {
                (self.supported_features & COLOR_FEATURE_WINDOWS_SCRGB) != 0
            },
            ParametricImageDescription::WindowsBt2100 => {
                (self.supported_features & COLOR_FEATURE_WINDOWS_BT2100) != 0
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
                if (self.supported_features & COLOR_FEATURE_PARAMETRIC) == 0 {
                    return false;
                }
                match primaries {
                    ColorPrimariesSpec::Named(p) => {
                        if (self.supported_primaries & p.bit()) == 0 {
                            return false;
                        }
                    },
                    ColorPrimariesSpec::Custom(_) => {
                        if (self.supported_features & COLOR_FEATURE_SET_PRIMARIES) == 0 {
                            return false;
                        }
                    },
                }
                match transfer_function {
                    ColorTransferFunctionSpec::Named(tf) => {
                        if (self.supported_tfs & tf.bit()) == 0 {
                            return false;
                        }
                    },
                    ColorTransferFunctionSpec::Power(_) => {
                        if (self.supported_features & COLOR_FEATURE_SET_TF_POWER) == 0 {
                            return false;
                        }
                    },
                }
                if let Some(lum) = luminances {
                    if (self.supported_features & COLOR_FEATURE_SET_LUMINANCES) == 0 {
                        return false;
                    }
                    let is_pq = matches!(
                        transfer_function,
                        ColorTransferFunctionSpec::Named(ColorTransferFunctionNamed::St2084Pq)
                    );
                    if !is_pq
                        && lum.reference_lum > lum.max_lum
                        && (self.supported_features & COLOR_FEATURE_EXTENDED_TARGET_VOLUME) == 0
                    {
                        return false;
                    }
                }
                let has_mastering = mastering_primaries.is_some()
                    || mastering_luminance.is_some()
                    || max_cll.is_some()
                    || max_fall.is_some();
                !(has_mastering
                    && (self.supported_features & COLOR_FEATURE_SET_MASTERING_DISPLAY_PRIMARIES)
                        == 0)
            },
        }
    }
}

#[cfg(test)]
#[path = "wayland_tests.rs"]
mod tests;
