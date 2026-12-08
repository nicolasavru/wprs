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

use rkyv::Archive;
use rkyv::Deserialize;
use rkyv::Serialize;
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as XdgDecorationMode;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::State;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration::Mode as KdeDecorationMode;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::PositionerState;
use smithay::wayland::shell::xdg::ToplevelStateSet;
use smithay_client_toolkit::reexports::csd_frame::WindowState as CsdWindowState;
use smithay_client_toolkit::shell::xdg::popup::ConfigureKind;
use smithay_client_toolkit::shell::xdg::popup::PopupConfigure as SctkPopupConfigure;
use smithay_client_toolkit::shell::xdg::window::DecorationMode as SctkDecorationMode;
use smithay_client_toolkit::shell::xdg::window::WindowConfigure;

use crate::prelude::*;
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

impl XdgPositioner {
    pub fn new(positioner: &PositionerState) -> Self {
        Self {
            width: positioner.rect_size.w,
            height: positioner.rect_size.h,
            anchor_rect: positioner.anchor_rect.into(),
            anchor_edges: positioner.anchor_edges.into(),
            gravity: positioner.gravity.into(),
            constraint_adjustment: positioner.constraint_adjustment.into(),
            offset: positioner.offset.into(),
            reactive: positioner.reactive,
            parent_size: positioner.parent_size.map(Into::into),
            parent_configure: positioner.parent_configure.map(Into::into),
        }
    }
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

impl From<DecorationMode> for XdgDecorationMode {
    fn from(decoration_mode: DecorationMode) -> Self {
        match decoration_mode {
            DecorationMode::Client => Self::ClientSide,
            DecorationMode::Server => Self::ServerSide,
        }
    }
}

impl From<DecorationMode> for SctkDecorationMode {
    fn from(decoration_mode: DecorationMode) -> Self {
        match decoration_mode {
            DecorationMode::Client => Self::Client,
            DecorationMode::Server => Self::Server,
        }
    }
}

impl From<SctkDecorationMode> for DecorationMode {
    fn from(decoration_mode: SctkDecorationMode) -> Self {
        match decoration_mode {
            SctkDecorationMode::Client => Self::Client,
            SctkDecorationMode::Server => Self::Server,
        }
    }
}

impl TryFrom<XdgDecorationMode> for DecorationMode {
    type Error = anyhow::Error;
    fn try_from(decoration_mode: XdgDecorationMode) -> Result<Self> {
        match decoration_mode {
            XdgDecorationMode::ClientSide => Ok(Self::Client),
            XdgDecorationMode::ServerSide => Ok(Self::Server),
            _ => Err(anyhow!("unknown decoration mode {decoration_mode:?}")),
        }
    }
}

impl TryFrom<KdeDecorationMode> for DecorationMode {
    type Error = anyhow::Error;
    fn try_from(decoration_mode: KdeDecorationMode) -> Result<Self> {
        match decoration_mode {
            KdeDecorationMode::Client => Ok(Self::Client),
            KdeDecorationMode::Server => Ok(Self::Server),
            _ => Err(anyhow!("unknown decoration mode {decoration_mode:?}")),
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
    pub decoration_mode: Option<DecorationMode>,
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

impl XdgPopupState {
    pub fn new(popup: &PopupSurface, positioner: &PositionerState) -> Result<Self> {
        Ok(Self {
            parent_surface_id: WlSurfaceId::new(&popup.get_parent_surface().location(loc!())?),
            positioner: XdgPositioner::new(positioner),
            grab_serial: None,
            reposition_token: None,
        })
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct WindowState(u16);

impl From<CsdWindowState> for WindowState {
    fn from(state: CsdWindowState) -> Self {
        Self(state.bits())
    }
}

impl WindowState {
    pub fn is_suspended(self) -> bool {
        CsdWindowState::from_bits(self.0)
            .expect("WindowState contains unknown CsdWindowState bits")
            .contains(CsdWindowState::SUSPENDED)
    }

    pub fn is_fullscreen(self) -> bool {
        CsdWindowState::from_bits(self.0)
            .expect("WindowState contains unknown CsdWindowState bits")
            .contains(CsdWindowState::FULLSCREEN)
    }
}

impl From<WindowState> for ToplevelStateSet {
    fn from(window_state: WindowState) -> Self {
        let mut states = Self::default();
        let window_states = CsdWindowState::from_bits(window_state.0)
            .expect("WindowState contains unknown CsdWindowState bits");
        if window_states.contains(CsdWindowState::MAXIMIZED) {
            states.set(State::Maximized);
        }
        if window_states.contains(CsdWindowState::FULLSCREEN) {
            states.set(State::Fullscreen);
        }
        if window_states.contains(CsdWindowState::RESIZING) {
            states.set(State::Resizing);
        }
        if window_states.contains(CsdWindowState::ACTIVATED) {
            states.set(State::Activated);
        }
        if window_states.contains(CsdWindowState::TILED_LEFT) {
            states.set(State::TiledLeft);
        }
        if window_states.contains(CsdWindowState::TILED_RIGHT) {
            states.set(State::TiledRight);
        }
        if window_states.contains(CsdWindowState::TILED_TOP) {
            states.set(State::TiledTop);
        }
        if window_states.contains(CsdWindowState::TILED_BOTTOM) {
            states.set(State::TiledBottom);
        }
        if window_states.contains(CsdWindowState::SUSPENDED) {
            states.set(State::Suspended);
        }
        states
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct ToplevelConfigure {
    pub surface_id: WlSurfaceId,
    pub new_size: Size<Option<NonZeroU32>>,
    pub suggested_bounds: Option<Size<u32>>,
    pub decoration_mode: DecorationMode,
    pub state: WindowState,
    /// Whether the host compositor emitted `xdg_toplevel_session_v1.restored`
    /// immediately ahead of this initial configure.
    pub session_restored: bool,
}

impl ToplevelConfigure {
    pub fn from_smithay(surface_id: &WlSurfaceId, configure: WindowConfigure) -> Self {
        Self {
            surface_id: *surface_id,
            new_size: configure.new_size.into(),
            suggested_bounds: configure.suggested_bounds.map(Into::into),
            decoration_mode: configure.decoration_mode.into(),
            state: WindowState(configure.state.bits()),
            session_restored: false,
        }
    }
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

impl From<ConfigureKind> for PopupConfigureKind {
    fn from(kind: ConfigureKind) -> Self {
        match kind {
            ConfigureKind::Initial => Self::Initial,
            ConfigureKind::Reactive => Self::Reactive,
            ConfigureKind::Reposition { token } => Self::Reposition { token },
            other => unreachable!("unexpected smithay-client-toolkit ConfigureKind: {other:?}"),
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct PopupConfigure {
    pub surface_id: WlSurfaceId,
    pub position: Point<i32>,
    pub width: i32,
    pub height: i32,
    pub kind: PopupConfigureKind,
}

impl PopupConfigure {
    pub fn from_smithay(surface_id: &WlSurfaceId, configure: SctkPopupConfigure) -> Self {
        Self {
            surface_id: *surface_id,
            position: configure.position.into(),
            width: configure.width,
            height: configure.height,
            kind: configure.kind.into(),
        }
    }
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
