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

//! Sets `_NET_WM_NAME` on the window manager's `_NET_SUPPORTING_WM_CHECK` child
//! window (for example, `"LG3D"` for legacy Java AWT/Swing compatibility).

use std::fmt;

use x11rb::connection::Connection;
use x11rb::protocol::xfixes;
use x11rb::protocol::xproto::AtomEnum;
use x11rb::protocol::xproto::ConnectionExt as XprotoConnectionExt;
use x11rb::protocol::xproto::PropMode;
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt;

use crate::prelude::*;
use crate::xwayland_xdg_shell::compositor::connect_x11_display;

x11rb::atom_manager! {
    pub Atoms: AtomsCookie {
        _NET_SUPPORTING_WM_CHECK,
        _NET_WM_NAME,
        UTF8_STRING,
    }
}

x11rb::atom_manager! {
    pub(crate) AuxAtoms: AuxAtomsCookie {
        WM_CLIENT_LEADER,
        _NET_DESKTOP_GEOMETRY,
        _NET_WORKAREA,
        _NET_WM_FULLSCREEN_MONITORS,
        _NET_WM_ICON,
    }
}

/// Updates `_NET_WM_NAME` on the existing EWMH `_NET_SUPPORTING_WM_CHECK` child
/// window without overwriting `root._NET_SUPPORTING_WM_CHECK` (EWMH section
/// 3.11 requires the check window to be a WM-created child window, never root).
pub(crate) fn set_wmname_on_conn(
    conn: &impl XprotoConnectionExt,
    root: u32,
    name: &str,
) -> Result<()> {
    let atoms = Atoms::new(conn)
        .location(loc!())?
        .reply()
        .location(loc!())?;
    let reply = conn
        .get_property(
            false,
            root,
            atoms._NET_SUPPORTING_WM_CHECK,
            AtomEnum::WINDOW,
            0,
            1,
        )
        .location(loc!())?
        .reply()
        .location(loc!())?;
    let Some(wm_window) = reply
        .value32()
        .and_then(|mut values| values.next())
        .filter(|&win| win != x11rb::NONE && win != root)
    else {
        warn!(
            "Skipping _NET_WM_NAME update because root _NET_SUPPORTING_WM_CHECK is missing or points to root."
        );
        return Ok(());
    };

    conn.change_property8(
        PropMode::REPLACE,
        wm_window,
        atoms._NET_WM_NAME,
        atoms.UTF8_STRING,
        name.as_bytes(),
    )
    .location(loc!())?
    // Round-trip via `check()` before returning because callers drop this
    // temporary X11 connection immediately; `flush()` alone lets a subsequent
    // client connection observe "Smithay X WM" before Xwayland executes the
    // queued `ChangeProperty`.
    .check()
    .location(loc!())?;
    Ok(())
}

pub fn set_wmname(dpy_name: Option<&str>, name: &str) -> Result<()> {
    let (conn, screen_num) = x11rb::connect(dpy_name).location(loc!())?;
    let root = conn.setup().roots[screen_num].root;
    set_wmname_on_conn(&conn, root, name).location(loc!())?;
    Ok(())
}

pub(crate) fn set_wmname_with_auth(
    display_number: u32,
    auth_cookie: Option<[u8; 16]>,
    name: &str,
) -> Result<()> {
    let (conn, screen_num) = connect_x11_display(display_number, auth_cookie).location(loc!())?;
    let root = conn.setup().roots[screen_num].root;
    set_wmname_on_conn(&conn, root, name).location(loc!())?;
    Ok(())
}

/// Lightweight auxiliary X11 connection used by `xwayland-xdg-shell` to query
/// client-window properties (`WM_CLIENT_LEADER`, `_NET_WM_FULLSCREEN_MONITORS`)
/// and publish root desktop/workarea properties without blocking `X11Wm`.
pub(crate) struct X11AuxConnection {
    conn: RustConnection,
    root: u32,
    atoms: AuxAtoms,
    has_xfixes_cursor_name: bool,
}

impl fmt::Debug for X11AuxConnection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("X11AuxConnection")
            .field("root", &self.root)
            .finish_non_exhaustive()
    }
}

impl X11AuxConnection {
    pub(crate) fn connect(display_number: u32, auth_cookie: Option<[u8; 16]>) -> Result<Self> {
        let (conn, screen_num) =
            connect_x11_display(display_number, auth_cookie).location(loc!())?;
        let root = conn.setup().roots[screen_num].root;
        let atoms = AuxAtoms::new(&conn)
            .location(loc!())?
            .reply()
            .location(loc!())?;
        let has_xfixes_cursor_name = xfixes::query_version(&conn, 2, 0)
            .ok()
            .and_then(|cookie| cookie.reply().ok())
            .is_some_and(|reply| reply.major_version >= 2);
        Ok(Self {
            conn,
            root,
            atoms,
            has_xfixes_cursor_name,
        })
    }

    pub(crate) fn atom_fullscreen_monitors(&self) -> u32 {
        self.atoms._NET_WM_FULLSCREEN_MONITORS
    }

    pub(crate) fn atom_wm_icon(&self) -> u32 {
        self.atoms._NET_WM_ICON
    }

    pub(crate) fn read_wm_icon(&self, window: u32) -> Option<Vec<u32>> {
        // Cap `_NET_WM_ICON` reads to 4 MiB (1M 32-bit words) so a hostile X11
        // client cannot force an unbounded property fetch.
        const MAX_WM_ICON_WORDS: u32 = 1_048_576;
        let reply = self
            .conn
            .get_property(
                false,
                window,
                self.atoms._NET_WM_ICON,
                AtomEnum::CARDINAL,
                0,
                MAX_WM_ICON_WORDS,
            )
            .ok()?
            .reply()
            .ok()?;
        let words: Vec<u32> = reply.value32()?.collect();
        (!words.is_empty()).then_some(words)
    }

    pub(crate) fn query_cursor_name(&self) -> Option<String> {
        if !self.has_xfixes_cursor_name {
            return None;
        }
        let reply = xfixes::get_cursor_image_and_name(&self.conn)
            .ok()?
            .reply()
            .ok()?;
        let name = String::from_utf8(reply.name).ok()?;
        (!name.is_empty()).then_some(name)
    }

    pub(crate) fn read_wm_client_leader(&self, window: u32) -> Option<u32> {
        let reply = self
            .conn
            .get_property(
                false,
                window,
                self.atoms.WM_CLIENT_LEADER,
                AtomEnum::WINDOW,
                0,
                1,
            )
            .ok()?
            .reply()
            .ok()?;
        reply
            .value32()
            .and_then(|mut it| it.next())
            .filter(|&leader| leader != x11rb::NONE)
    }

    pub(crate) fn read_fullscreen_monitors(&self, window: u32) -> Option<[u32; 4]> {
        let reply = self
            .conn
            .get_property(
                false,
                window,
                self.atoms._NET_WM_FULLSCREEN_MONITORS,
                AtomEnum::CARDINAL,
                0,
                4,
            )
            .ok()?
            .reply()
            .ok()?;
        let values: Vec<u32> = reply.value32()?.take(4).collect();
        values.try_into().ok()
    }

    pub(crate) fn set_desktop_geometry_and_workarea(&self, width: u32, height: u32) -> Result<()> {
        let width = width.max(1);
        let height = height.max(1);
        self.conn
            .change_property32(
                PropMode::REPLACE,
                self.root,
                self.atoms._NET_DESKTOP_GEOMETRY,
                AtomEnum::CARDINAL,
                &[width, height],
            )
            .location(loc!())?;
        self.conn
            .change_property32(
                PropMode::REPLACE,
                self.root,
                self.atoms._NET_WORKAREA,
                AtomEnum::CARDINAL,
                &[0, 0, width, height],
            )
            .location(loc!())?
            .check()
            .location(loc!())?;
        Ok(())
    }
}
