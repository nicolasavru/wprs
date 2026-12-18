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

//! Wire protocol types for `zwp_tablet_v2` (v1 & v2) graphics tablets,
//! stylus tools, and pad groups/rings/strips/dials.

use rkyv::Archive;
use rkyv::Deserialize;
use rkyv::Serialize;

use crate::serialization::geometry::Point;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::CursorShape;
use crate::serialization::wayland::WlSurfaceId;

/// Maximum number of pad groups accepted in a single [`TabletPadDescriptor`].
pub const MAX_TABLET_PAD_GROUPS: usize = 64;

/// Maximum number of rings, strips, or dials accepted per pad group.
pub const MAX_TABLET_PAD_CONTROLS_PER_GROUP: u32 = 64;

/// Maximum number of device paths accepted in a single tablet or pad descriptor.
pub const MAX_TABLET_DEVICE_PATHS: usize = 64;

/// Returns `true` iff `s` contains no interior NUL byte (preventing
/// `wayland-client`/`wayland-server` `CString` panics).
#[inline]
pub fn is_valid_wayland_string(s: &str) -> bool {
    !s.contains('\0')
}

/// Monotonic identifier for a host `zwp_tablet_v2` device within a `wprsc`
/// connection.
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Archive, Deserialize, Serialize,
)]
pub struct TabletId(pub u64);

/// Monotonic identifier for a host `zwp_tablet_tool_v2` tool within a `wprsc`
/// connection.
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Archive, Deserialize, Serialize,
)]
pub struct TabletToolId(pub u64);

/// Monotonic identifier for a host `zwp_tablet_pad_v2` pad within a `wprsc`
/// connection.
#[derive(
    Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Archive, Deserialize, Serialize,
)]
pub struct TabletPadId(pub u64);

/// Bus type advertised by `zwp_tablet_v2.bustype` (`since="2"`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum TabletBusType {
    Usb,
    Bluetooth,
    Virtual,
    Serial,
    I2c,
}

/// Physical tool type advertised by `zwp_tablet_tool_v2.type`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum TabletToolType {
    Pen,
    Eraser,
    Brush,
    Pencil,
    Airbrush,
    Finger,
    Mouse,
    Lens,
}

/// Extra axis capability advertised by `zwp_tablet_tool_v2.capability`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum TabletToolCapability {
    Tilt,
    Pressure,
    Distance,
    Rotation,
    Slider,
    Wheel,
}

/// Physical button state shared by `zwp_tablet_tool_v2.button` and
/// `zwp_tablet_pad_v2.button`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum TabletButtonState {
    Released,
    Pressed,
}

/// Interaction source shared by `zwp_tablet_pad_ring_v2.source` and
/// `zwp_tablet_pad_strip_v2.source`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum TabletPadSource {
    Finger,
}

/// Static characteristics of a `zwp_tablet_v2` device, buffered until `done`.
#[derive(Debug, Default, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TabletDescriptor {
    pub name: Option<String>,
    pub vid_pid: Option<(u32, u32)>,
    pub paths: Vec<String>,
    pub bustype: Option<TabletBusType>,
}

impl TabletDescriptor {
    pub fn is_valid(&self) -> bool {
        self.name.as_deref().is_none_or(is_valid_wayland_string)
            && self.paths.len() <= MAX_TABLET_DEVICE_PATHS
            && self.paths.iter().all(|p| is_valid_wayland_string(p))
    }
}

/// Static characteristics of a `zwp_tablet_tool_v2` tool, buffered until `done`.
#[derive(Debug, Default, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TabletToolDescriptor {
    pub tool_type: Option<TabletToolType>,
    pub hardware_serial: Option<u64>,
    pub hardware_id_wacom: Option<u64>,
    pub capabilities: Vec<TabletToolCapability>,
}

/// Static characteristics of a `zwp_tablet_pad_group_v2` group, buffered until
/// `done`.
#[derive(Debug, Default, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TabletPadGroupDescriptor {
    pub buttons: Vec<u32>,
    pub rings: u32,
    pub strips: u32,
    pub dials: u32,
    pub modes: Option<u32>,
}

impl TabletPadGroupDescriptor {
    pub const fn is_valid(&self) -> bool {
        self.rings <= MAX_TABLET_PAD_CONTROLS_PER_GROUP
            && self.strips <= MAX_TABLET_PAD_CONTROLS_PER_GROUP
            && self.dials <= MAX_TABLET_PAD_CONTROLS_PER_GROUP
    }
}

/// Static characteristics of a `zwp_tablet_pad_v2` pad, buffered until all
/// groups and the pad itself emit `done`.
#[derive(Debug, Default, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TabletPadDescriptor {
    pub paths: Vec<String>,
    pub buttons: Option<u32>,
    pub groups: Vec<TabletPadGroupDescriptor>,
}

impl TabletPadDescriptor {
    pub fn is_valid(&self) -> bool {
        self.paths.len() <= MAX_TABLET_DEVICE_PATHS
            && self.paths.iter().all(|p| is_valid_wayland_string(p))
            && self.groups.len() <= MAX_TABLET_PAD_GROUPS
            && self.groups.iter().all(TabletPadGroupDescriptor::is_valid)
    }
}

/// Host `zwp_tablet_v2` device lifecycle, stylus tool, and pad/group/ring/strip/dial
/// events forwarded from `wprsc` to `wprsd`.
#[derive(Debug, Clone, PartialEq, Archive, Deserialize, Serialize)]
pub enum TabletEvent {
    TabletAdded {
        id: TabletId,
        descriptor: TabletDescriptor,
    },
    TabletRemoved(TabletId),
    ToolAdded {
        id: TabletToolId,
        descriptor: TabletToolDescriptor,
    },
    ToolRemoved(TabletToolId),
    PadAdded {
        id: TabletPadId,
        descriptor: TabletPadDescriptor,
    },
    PadRemoved(TabletPadId),

    ToolProximityIn {
        tool: TabletToolId,
        tablet: TabletId,
        surface_id: WlSurfaceId,
        serial: u32,
    },
    ToolProximityOut {
        tool: TabletToolId,
    },
    ToolDown {
        tool: TabletToolId,
        serial: u32,
    },
    ToolUp {
        tool: TabletToolId,
    },
    ToolMotion {
        tool: TabletToolId,
        position: Point<f64>,
    },
    ToolPressure {
        tool: TabletToolId,
        pressure: u32,
    },
    ToolDistance {
        tool: TabletToolId,
        distance: u32,
    },
    ToolTilt {
        tool: TabletToolId,
        tilt_x: f64,
        tilt_y: f64,
    },
    ToolRotation {
        tool: TabletToolId,
        degrees: f64,
    },
    ToolSlider {
        tool: TabletToolId,
        position: i32,
    },
    ToolWheel {
        tool: TabletToolId,
        degrees: f64,
        clicks: i32,
    },
    ToolButton {
        tool: TabletToolId,
        /// Host serial, or `None` when synthesized during local teardown
        /// (lock, input stall, or device/seat removal).
        serial: Option<u32>,
        button: u32,
        state: TabletButtonState,
    },
    ToolFrame {
        tool: TabletToolId,
        time: u32,
    },

    PadEnter {
        pad: TabletPadId,
        tablet: TabletId,
        surface_id: WlSurfaceId,
        serial: u32,
    },
    PadLeave {
        pad: TabletPadId,
        /// Host serial, or `None` when synthesized during local teardown.
        serial: Option<u32>,
    },
    PadButton {
        pad: TabletPadId,
        time: u32,
        button: u32,
        state: TabletButtonState,
    },
    PadGroupButtons {
        pad: TabletPadId,
        group: u32,
        buttons: Vec<u32>,
    },
    PadGroupModeSwitch {
        pad: TabletPadId,
        group: u32,
        time: u32,
        serial: u32,
        mode: u32,
    },
    PadRingSource {
        pad: TabletPadId,
        group: u32,
        ring: u32,
        source: TabletPadSource,
    },
    PadRingAngle {
        pad: TabletPadId,
        group: u32,
        ring: u32,
        degrees: f64,
    },
    PadRingStop {
        pad: TabletPadId,
        group: u32,
        ring: u32,
    },
    PadRingFrame {
        pad: TabletPadId,
        group: u32,
        ring: u32,
        time: u32,
    },
    PadStripSource {
        pad: TabletPadId,
        group: u32,
        strip: u32,
        source: TabletPadSource,
    },
    PadStripPosition {
        pad: TabletPadId,
        group: u32,
        strip: u32,
        position: u32,
    },
    PadStripStop {
        pad: TabletPadId,
        group: u32,
        strip: u32,
    },
    PadStripFrame {
        pad: TabletPadId,
        group: u32,
        strip: u32,
        time: u32,
    },
    PadDialDelta {
        pad: TabletPadId,
        group: u32,
        dial: u32,
        value120: i32,
    },
    PadDialFrame {
        pad: TabletPadId,
        group: u32,
        dial: u32,
        time: u32,
    },
}

impl TabletEvent {
    /// Validates finite floats, non-NUL strings, bounded pad descriptor sizes,
    /// and non-zero dial deltas.
    pub fn is_valid(&self) -> bool {
        match self {
            Self::TabletAdded { descriptor, .. } => descriptor.is_valid(),
            Self::PadAdded { descriptor, .. } => descriptor.is_valid(),
            Self::ToolMotion { position, .. } => position.x.is_finite() && position.y.is_finite(),
            Self::ToolTilt { tilt_x, tilt_y, .. } => tilt_x.is_finite() && tilt_y.is_finite(),
            Self::ToolRotation { degrees, .. }
            | Self::ToolWheel { degrees, .. }
            | Self::PadRingAngle { degrees, .. } => degrees.is_finite(),
            Self::PadDialDelta { value120, .. } => *value120 != 0,
            Self::TabletRemoved(_)
            | Self::ToolAdded { .. }
            | Self::ToolRemoved(_)
            | Self::PadRemoved(_)
            | Self::ToolProximityIn { .. }
            | Self::ToolProximityOut { .. }
            | Self::ToolDown { .. }
            | Self::ToolUp { .. }
            | Self::ToolPressure { .. }
            | Self::ToolDistance { .. }
            | Self::ToolSlider { .. }
            | Self::ToolButton { .. }
            | Self::ToolFrame { .. }
            | Self::PadEnter { .. }
            | Self::PadLeave { .. }
            | Self::PadButton { .. }
            | Self::PadGroupButtons { .. }
            | Self::PadGroupModeSwitch { .. }
            | Self::PadRingSource { .. }
            | Self::PadRingStop { .. }
            | Self::PadRingFrame { .. }
            | Self::PadStripSource { .. }
            | Self::PadStripPosition { .. }
            | Self::PadStripStop { .. }
            | Self::PadStripFrame { .. }
            | Self::PadDialFrame { .. } => true,
        }
    }
}

/// Custom cursor surface and hotspot for `zwp_tablet_tool_v2.set_cursor`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct TabletCursorSurface {
    pub surface: ClientSurface,
    pub hotspot: Point<i32>,
}

/// Target element on a `zwp_tablet_pad_v2` for `set_feedback`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Archive, Deserialize, Serialize)]
pub enum TabletFeedbackTarget {
    Button { button: u32 },
    Ring { group: u32, ring: u32 },
    Strip { group: u32, strip: u32 },
    Dial { group: u32, dial: u32 },
}

/// Remote-app `zwp_tablet_v2` requests forwarded from `wprsd` to `wprsc`.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum TabletRequest {
    SetCursor {
        tool: TabletToolId,
        serial: u32,
        cursor: Option<TabletCursorSurface>,
    },
    SetCursorShape {
        tool: TabletToolId,
        serial: u32,
        shape: CursorShape,
    },
    SetFeedback {
        pad: TabletPadId,
        target: TabletFeedbackTarget,
        description: String,
        serial: u32,
    },
}

impl TabletRequest {
    pub fn is_valid(&self) -> bool {
        match self {
            Self::SetCursor { .. } | Self::SetCursorShape { .. } => true,
            Self::SetFeedback { description, .. } => is_valid_wayland_string(description),
        }
    }
}

#[cfg(test)]
#[path = "tablet_tests.rs"]
mod tests;
