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

use x11rb::connection::Connection;
use x11rb::protocol::xproto::AtomEnum;
use x11rb::protocol::xproto::ConnectionExt as XprotoConnectionExt;
use x11rb::protocol::xproto::PropMode;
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
