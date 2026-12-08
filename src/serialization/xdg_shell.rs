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

use std::fmt::Debug;
use std::num::NonZeroU32;
use std::ops::BitOr;

use rkyv::Archive;
use rkyv::Deserialize;
use rkyv::Serialize;

use crate::serialization::geometry::Point;
use crate::serialization::geometry::Rectangle;
use crate::serialization::geometry::Size;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::ToplevelIconUpdate;
use crate::serialization::wayland::WlSurfaceId;

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct XdgPositioner {
    pub width: i32,
    pub height: i32,
    pub anchor_rect: Rectangle<i32>,
    pub anchor_edges: u32,
    pub gravity: u32,
    pub constraint_adjustment: u32,
    pub offset: Point<i32>,
    pub reactive: bool,
    pub parent_size: Option<Size<i32>>,
    pub parent_configure: Option<u32>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct XdgSurfaceState {
    pub window_geometry: Option<Rectangle<i32>>,
    pub max_size: Size<i32>,
    pub min_size: Size<i32>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum DecorationMode {
    Client,
    Server,
}

/// Client's requested `xdg_toplevel` decoration state.
///
/// Distinguishes a client that never created a `zxdg_toplevel_decoration_v1`
/// object (and therefore draws its own CSD or is frameless) from a client that
/// created one and left the mode unset (`unset_mode` / initial state).
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum DecorationIntent {
    /// No decoration object exists on the remote toplevel.
    #[default]
    NoDecorationObject,
    /// A decoration object exists with no explicit client preference.
    ServerDefault,
    /// Explicit client-side decoration request.
    Client,
    /// Explicit server-side decoration request.
    Server,
}

impl From<DecorationMode> for DecorationIntent {
    #[inline]
    fn from(mode: DecorationMode) -> Self {
        match mode {
            DecorationMode::Client => Self::Client,
            DecorationMode::Server => Self::Server,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum FullscreenState {
    Unset,
    Set(Option<u32>),
}

/// `xdg_dialog_v1` dialog hint attached to an `xdg_toplevel`.
///
/// `None` means no `xdg_dialog_v1` object is attached; `Dialog` means an
/// `xdg_dialog_v1` object exists without the modal hint; `Modal` means
/// `xdg_dialog_v1.set_modal` is active.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum DialogHint {
    #[default]
    None,
    Dialog,
    Modal,
}

/// Normalizes an `xdg_toplevel_tag_v1` tag or description string to canonical
/// wire form.
///
/// `xdg-toplevel-tag-v1` uses non-nullable Wayland strings, so passing `""`
/// clears a previously set value; collapsing `""` (and any string containing an
/// interior NUL byte, which Wayland C-strings cannot represent) to `None` keeps
/// unset and cleared states identical across initial commits, live updates,
/// deduplication, and reconnect sync.
#[inline]
pub fn normalize_toplevel_tag_string(value: String) -> Option<String> {
    (!value.is_empty() && !value.contains('\0')).then_some(value)
}

/// How `wprsc` should register an app-managed toplevel inside its host
/// `xdg_session_v1`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum ToplevelSessionMode {
    /// Freshly add the toplevel (`add_toplevel`), clearing any stale host
    /// placement for `key` and never emitting `restored`.
    Add,
    /// Restore previously saved placement (`restore_toplevel`) prior to initial
    /// commit.
    Restore,
}

/// App-session binding mapped onto an `"app:<session_id>:<name>"` key in
/// `wprsc`'s host `xdg_session_v1`.
#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ToplevelSessionBinding {
    pub key: String,
    pub mode: ToplevelSessionMode,
}

#[derive(Debug, Default, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct XdgToplevelState {
    pub parent: Option<ClientSurface>,
    pub title: Option<String>,
    pub app_id: Option<String>,
    pub tag: Option<String>,
    pub description: Option<String>,
    pub dialog_hint: DialogHint,
    pub decoration_intent: DecorationIntent,
    pub maximized: Option<bool>,
    pub fullscreen: Option<FullscreenState>,
    pub icon: ToplevelIconUpdate,
    pub session_binding: Option<ToplevelSessionBinding>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct XdgPopupState {
    pub parent_surface_id: WlSurfaceId,
    pub positioner: XdgPositioner,
    pub grab_serial: Option<u32>,
    pub reposition_token: Option<u32>,
}

/// Wire bitmask matching `wayland_csd_frame::WindowState` bits.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct WindowState(u16);

impl WindowState {
    pub const EMPTY: Self = Self(0);
    pub const MAXIMIZED: Self = Self(1 << 0);
    pub const FULLSCREEN: Self = Self(1 << 1);
    pub const RESIZING: Self = Self(1 << 2);
    pub const ACTIVATED: Self = Self(1 << 3);
    pub const TILED_LEFT: Self = Self(1 << 4);
    pub const TILED_RIGHT: Self = Self(1 << 5);
    pub const TILED_TOP: Self = Self(1 << 6);
    pub const TILED_BOTTOM: Self = Self(1 << 7);
    pub const SUSPENDED: Self = Self(1 << 8);

    const ALL_KNOWN_BITS: u16 = Self::MAXIMIZED.0
        | Self::FULLSCREEN.0
        | Self::RESIZING.0
        | Self::ACTIVATED.0
        | Self::TILED_LEFT.0
        | Self::TILED_RIGHT.0
        | Self::TILED_TOP.0
        | Self::TILED_BOTTOM.0
        | Self::SUSPENDED.0;

    #[inline]
    pub const fn from_bits(bits: u16) -> Option<Self> {
        if (bits & !Self::ALL_KNOWN_BITS) == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    #[inline]
    pub const fn from_bits_truncate(bits: u16) -> Self {
        Self(bits & Self::ALL_KNOWN_BITS)
    }

    #[inline]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn is_suspended(self) -> bool {
        self.contains(Self::SUSPENDED)
    }

    #[inline]
    pub const fn is_fullscreen(self) -> bool {
        self.contains(Self::FULLSCREEN)
    }
}

impl BitOr for WindowState {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

/// Wire bitmask matching `xdg_toplevel.wm_capabilities` (v5+).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct WmCapabilities(u8);

impl WmCapabilities {
    pub const EMPTY: Self = Self(0);
    pub const WINDOW_MENU: Self = Self(1 << 0);
    pub const MAXIMIZE: Self = Self(1 << 1);
    pub const FULLSCREEN: Self = Self(1 << 2);
    pub const MINIMIZE: Self = Self(1 << 3);
    pub const ALL: Self =
        Self(Self::WINDOW_MENU.0 | Self::MAXIMIZE.0 | Self::FULLSCREEN.0 | Self::MINIMIZE.0);

    #[inline]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & Self::ALL.0)
    }

    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl Default for WmCapabilities {
    #[inline]
    fn default() -> Self {
        Self::ALL
    }
}

impl BitOr for WmCapabilities {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ToplevelConfigure {
    pub surface_id: WlSurfaceId,
    pub serial: u32,
    pub new_size: Size<Option<NonZeroU32>>,
    pub suggested_bounds: Option<Size<u32>>,
    pub decoration_mode: DecorationMode,
    pub state: WindowState,
    pub capabilities: WmCapabilities,
    /// Whether the host compositor emitted `xdg_toplevel_session_v1.restored`
    /// immediately ahead of this initial configure.
    pub session_restored: bool,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ToplevelClose {
    pub surface_id: WlSurfaceId,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum PopupConfigureKind {
    Initial,
    Reactive,
    Reposition { token: u32 },
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct PopupConfigure {
    pub surface_id: WlSurfaceId,
    pub serial: u32,
    pub position: Point<i32>,
    pub width: i32,
    pub height: i32,
    pub kind: PopupConfigureKind,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct Move {
    pub serial: u32,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct Resize {
    pub serial: u32,
    pub edge: u32,
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum ToplevelRequestPayload {
    Destroyed,

    // After these requests, "the compositor will respond by emitting a
    // configure event", even if the state is already set, so these needs to be
    // one-requests and can't be sent as part of the XdgToplevelState. I.e.,
    // these are not idempotent. Even if we checked if they changed and only
    // applied the change if necessary, the compositor is still free to ignore
    // the request, so they state could get out of sync.
    SetMaximized,
    UnsetMaximized,
    SetFullscreen(Option<u32>),
    UnsetFullscreen,
    // "There is no way to know if the surface is currently minimized, nor is
    // there any way to unset minimization on this surface."
    SetMinimized,

    Move(Move),
    Resize(Resize),
    ShowWindowMenu {
        serial: u32,
        location: Point<i32>,
    },
    /// Immediate `xdg_toplevel_tag_manager_v1.set_toplevel_tag` update
    /// (`None` clears a previously set tag by sending `""` on the host).
    SetTag(Option<String>),
    /// Immediate `xdg_toplevel_tag_manager_v1.set_toplevel_description` update
    /// (`None` clears a previously set description by sending `""` on the host).
    SetDescription(Option<String>),
    /// Immediate `xdg_dialog_v1` dialog/modal hint update (`None` destroys the
    /// host `xdg_dialog_v1`; `Dialog` keeps a modeless dialog; `Modal` marks it
    /// modal).
    SetDialogHint(DialogHint),
    /// Immediate `xdg_toplevel.set_parent` or `zxdg_imported_v2.set_parent_of`
    /// parent update (may reference a toplevel owned by another remote client;
    /// `None` clears the parent).
    SetParent(Option<ClientSurface>),
    /// Immediate app-session binding update on an already-committed toplevel
    /// (late `add_toplevel`, `xdg_toplevel_session_v1.rename`, or explicit
    /// removal returning the live window to `wprsc`'s `"surf:..."` namespace).
    SetSessionBinding(Option<ToplevelSessionBinding>),
    /// Immediate `zxdg_toplevel_decoration_v1` (or legacy KDE decoration)
    /// intent update without issuing a synthetic `wl_surface.commit()`.
    SetDecorationIntent(DecorationIntent),
}

#[derive(Debug, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ToplevelRequest {
    pub surface: ClientSurface,
    pub payload: ToplevelRequestPayload,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum ToplevelEvent {
    Configure(ToplevelConfigure),
    Close(ToplevelClose),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum PopupRequestPayload {
    Destroyed,
    /// Immediate `xdg_popup.grab` for an already-committed, currently unmapped
    /// popup (e.g. after the initial bufferless commit or after unmap).
    Grab {
        serial: u32,
    },
    /// Immediate `xdg_popup.reposition` (not double-buffered on
    /// `wl_surface.commit()`), preserving reused tokens and identical
    /// positioners.
    Reposition {
        positioner: XdgPositioner,
        token: u32,
    },
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct PopupRequest {
    pub surface: ClientSurface,
    pub payload: PopupRequestPayload,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub enum PopupEvent {
    Configure(PopupConfigure),
    Done(WlSurfaceId),
}

#[cfg(test)]
#[path = "xdg_shell_tests.rs"]
mod tests;
