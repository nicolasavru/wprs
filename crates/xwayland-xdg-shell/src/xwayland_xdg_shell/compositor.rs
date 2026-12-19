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

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::hash_map::Entry;
use std::ffi::OsStr;
use std::ffi::OsString;
use std::fs;
use std::fs::File;
use std::fs::OpenOptions;
use std::fs::Permissions;
use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::fs::MetadataExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::process::Command;
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::Duration;
use std::time::Instant;

use calloop::Interest;
use calloop::Mode;
use calloop::PostAction;
use calloop::RegistrationToken;
use calloop::generic::Generic;
use nix::unistd;
use serde_derive::Deserialize;
use serde_derive::Serialize;
use smithay::backend::renderer::utils::on_commit_buffer_handler;
use smithay::input::Seat;
use smithay::input::SeatHandler;
use smithay::input::SeatState;
use smithay::input::dnd::DndGrabHandler;
use smithay::input::dnd::DndTarget;
use smithay::input::keyboard::KeyboardHandle;
use smithay::input::pointer::CursorImageStatus;
use smithay::input::pointer::CursorImageSurfaceData;
use smithay::output::Output;
use smithay::output::PhysicalProperties;
use smithay::reexports::calloop::LoopHandle;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::IsAlive;
use smithay::utils::Logical;
use smithay::utils::Point as SmithayPoint;
use smithay::utils::Rectangle;
use smithay::utils::SERIAL_COUNTER;
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor;
use smithay::wayland::compositor::BufferAssignment;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::fixes::FixesState;
use smithay::wayland::output::OutputHandler;
use smithay::wayland::output::OutputManagerState;
use smithay::wayland::output::WlOutputData;
use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
use smithay::wayland::selection::SelectionHandler;
use smithay::wayland::selection::SelectionSource;
use smithay::wayland::selection::SelectionTarget;
use smithay::wayland::selection::data_device;
use smithay::wayland::selection::data_device::DataDeviceHandler;
use smithay::wayland::selection::data_device::DataDeviceState;
use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
use smithay::wayland::selection::primary_selection;
use smithay::wayland::selection::primary_selection::PrimarySelectionHandler;
use smithay::wayland::selection::primary_selection::PrimarySelectionState;
use smithay::wayland::shm::ShmHandler;
use smithay::wayland::shm::ShmState;
use smithay::wayland::xwayland_shell::XWaylandShellHandler;
use smithay::wayland::xwayland_shell::XWaylandShellState;
use smithay::xwayland::X11Surface;
use smithay::xwayland::X11Wm;
use smithay::xwayland::XWayland;
use smithay::xwayland::XWaylandClientData;
use smithay::xwayland::XWaylandEvent;
use smithay::xwayland::xwm::XwmId;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as SctkTransform;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput as ClientWlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
use smithay_client_toolkit::reexports::csd_frame::DecorationsFrame;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::xdg::XdgSurface;
use x11rb::errors::ConnectError;
use x11rb::rust_connection::DefaultStream;
use x11rb::rust_connection::RustConnection;

use crate::client_utils::FrameDamage;
use crate::compositor_utils;
use crate::prelude::*;
use crate::types::FromSmithay;
use crate::types::IntoSctk;
use crate::types::IntoSmithay;
use crate::types::OutputInfo;
use crate::types::Point;
use crate::types::Region as SerRegion;
use crate::types::Transform as SerTransform;
use crate::xwayland_xdg_shell::WaylandWindowRole;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::XWaylandSurface;
use crate::xwayland_xdg_shell::classify_x11_surface_role;
use crate::xwayland_xdg_shell::client::Role;
use crate::xwayland_xdg_shell::client::XWaylandBuffer;
use crate::xwayland_xdg_shell::dmabuf::ProxiedDmabufBufferData;
use crate::xwayland_xdg_shell::dmabuf::StagedDmabuf;
use crate::xwayland_xdg_shell::dmabuf::SyncobjCommitLatch;
use crate::xwayland_xdg_shell::dnd::XWaylandPointerFocus;
use crate::xwayland_xdg_shell::input_proxies::DynamicInnerGlobal;
use crate::xwayland_xdg_shell::is_hidden_dummy_x11_window;
use crate::xwayland_xdg_shell::keyboard_grab::XWaylandKeyboardGrabServerState;
use crate::xwayland_xdg_shell::reconnect::RetainedBuffer;
use crate::xwayland_xdg_shell::scaling::compute_effective_outer_viewport;
use crate::xwayland_xdg_shell::scaling::effective_viewport_for_damage;
use crate::xwayland_xdg_shell::shape::X11ShapeMirror;
use crate::xwayland_xdg_shell::shape::masked_retained_buffer;
use crate::xwayland_xdg_shell::shape::x11_shape_input_region;
use crate::xwayland_xdg_shell::window_extras::cursor_icon_to_wp_shape;
use crate::xwayland_xdg_shell::window_extras::xcursor_name_to_wp_shape;
use crate::xwayland_xdg_shell::wmname;
use crate::xwayland_xdg_shell::wmname::X11AuxConnection;
use crate::xwayland_xdg_shell::x11_root_geometry;
use crate::xwayland_xdg_shell::xsettings::XSettingsPublisher;

#[derive(Debug, Default, Clone, Copy, Eq, PartialEq, Deserialize, Serialize)]
pub enum DecorationBehavior {
    #[default]
    Auto,
    AlwaysEnabled,
    AlwaysDisabled,
}

pub struct XwaylandOptions<K, V, I>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<OsStr>,
    V: AsRef<OsStr>,
{
    pub display: Option<u32>,
    pub env: I,
    /// Inherited pre-bound X11 listening socket descriptors passed to
    /// `Xwayland -listenfd <fd>` when a parent supervisor (such as `wprsd`)
    /// owns `/tmp/.X<N>-lock` and `/tmp/.X11-unix/X<N>`.
    pub listen_fds: Vec<i32>,
}

const MIT_MAGIC_COOKIE_1: &[u8] = b"MIT-MAGIC-COOKIE-1";
const XAUTH_FAMILY_WILD: u16 = 0xFFFF;
const MAX_XAUTH_FILE_BYTES: u64 = 64 * 1024;
const X11_DYNAMIC_DISPLAY_FALLBACK_START: u32 = 33;
const X11_DYNAMIC_DISPLAY_FALLBACK_END: u32 = 1024;
const X11_PREBOUND_INTERNAL_DISPLAY_START: u32 = 512;

/// Encodes a single `FamilyWild` `MIT-MAGIC-COOKIE-1` `.Xauthority` entry in
/// big-endian `libXau` binary format (matching any local hostname and display
/// number so the file can be passed to `Xwayland -auth` before dynamic display
/// allocation finishes).
pub(crate) fn encode_xauth_cookie_entry(cookie: [u8; 16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + 2 + 2 + 2 + MIT_MAGIC_COOKIE_1.len() + 2 + cookie.len());
    out.extend_from_slice(&XAUTH_FAMILY_WILD.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes()); // empty address
    out.extend_from_slice(&0u16.to_be_bytes()); // empty display number
    out.extend_from_slice(&(MIT_MAGIC_COOKIE_1.len() as u16).to_be_bytes());
    out.extend_from_slice(MIT_MAGIC_COOKIE_1);
    out.extend_from_slice(&(cookie.len() as u16).to_be_bytes());
    out.extend_from_slice(&cookie);
    out
}

fn read_xauth_u16(data: &[u8], cursor: &mut usize) -> io::Result<u16> {
    let end = cursor
        .checked_add(2)
        .filter(|&end| end <= data.len())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Truncated Xauthority header field.",
            )
        })?;
    let bytes = [data[*cursor], data[*cursor + 1]];
    *cursor = end;
    Ok(u16::from_be_bytes(bytes))
}

fn read_xauth_slice<'a>(data: &'a [u8], cursor: &mut usize) -> io::Result<&'a [u8]> {
    let len = usize::from(read_xauth_u16(data, cursor)?);
    let end = cursor
        .checked_add(len)
        .filter(|&end| end <= data.len())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Truncated Xauthority payload field.",
            )
        })?;
    let slice = &data[*cursor..end];
    *cursor = end;
    Ok(slice)
}

/// Decodes the first 16-byte `MIT-MAGIC-COOKIE-1` entry from `libXau` binary
/// `.Xauthority` bytes.
pub(crate) fn decode_xauth_cookie_entry(data: &[u8]) -> io::Result<[u8; 16]> {
    let mut cursor = 0usize;
    while cursor < data.len() {
        let _family = read_xauth_u16(data, &mut cursor)?;
        let _address = read_xauth_slice(data, &mut cursor)?;
        let _display = read_xauth_slice(data, &mut cursor)?;
        let name = read_xauth_slice(data, &mut cursor)?;
        let cookie_bytes = read_xauth_slice(data, &mut cursor)?;
        if name == MIT_MAGIC_COOKIE_1
            && let Ok(cookie) = <[u8; 16]>::try_from(cookie_bytes)
        {
            return Ok(cookie);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "No 16-byte MIT-MAGIC-COOKIE-1 entry found in Xauthority file.",
    ))
}

/// Private `0o600` `.Xauthority` file holding a 128-bit `MIT-MAGIC-COOKIE-1`
/// for a single `Xwayland` instance. Self-created files are removed on
/// [`Drop`]; externally managed files loaded via [`Self::from_existing`] are
/// left intact.
#[derive(Debug)]
pub struct XauthorityFile {
    path: PathBuf,
    cookie: [u8; 16],
    owned_file: bool,
}

impl XauthorityFile {
    /// Creates a uniquely named `0o600` `.Xauthority` file inside `dir` seeded
    /// with 16 random bytes read from `/dev/urandom`.
    pub fn create_in(dir: &Path) -> io::Result<Self> {
        let mut urandom = File::open("/dev/urandom")?;
        let mut cookie = [0u8; 16];
        urandom.read_exact(&mut cookie)?;
        let entry = encode_xauth_cookie_entry(cookie);
        let pid = process::id();
        for _ in 0..32 {
            let mut suffix = [0u8; 8];
            urandom.read_exact(&mut suffix)?;
            let suffix_u64 = u64::from_ne_bytes(suffix);
            let path = dir.join(format!("xwayland-xdg-shell-{pid}-{suffix_u64:016x}.xauth"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(mut file) => {
                    if let Err(err) = file
                        .write_all(&entry)
                        .and_then(|()| file.set_permissions(Permissions::from_mode(0o600)))
                    {
                        drop(file);
                        let _ = fs::remove_file(&path);
                        return Err(err);
                    }
                    return Ok(Self {
                        path,
                        cookie,
                        owned_file: true,
                    });
                },
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "Failed to allocate a unique Xauthority filename.",
        ))
    }

    /// Loads an existing `.Xauthority` file managed by an external supervisor
    /// (such as `wprsd`) without taking deletion ownership of the file.
    pub fn from_existing(path: PathBuf) -> io::Result<Self> {
        let file = File::open(&path)?;
        let mut bytes = Vec::new();
        file.take(MAX_XAUTH_FILE_BYTES + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_XAUTH_FILE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Xauthority file {} exceeds {MAX_XAUTH_FILE_BYTES} bytes.",
                    path.display(),
                ),
            ));
        }
        let cookie = decode_xauth_cookie_entry(&bytes)?;
        Ok(Self {
            path,
            cookie,
            owned_file: false,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn cookie(&self) -> [u8; 16] {
        self.cookie
    }
}

impl Drop for XauthorityFile {
    fn drop(&mut self) {
        if !self.owned_file {
            return;
        }
        if let Err(err) = fs::remove_file(&self.path)
            && err.kind() != io::ErrorKind::NotFound
        {
            warn!(path = %self.path.display(), "Failed to remove Xauthority file: {err}");
        }
    }
}

/// Connects an `x11rb` [`RustConnection`] to `display_number`, passing
/// `MIT-MAGIC-COOKIE-1` directly when `auth_cookie` is `Some` (without mutating
/// process-global `XAUTHORITY`).
pub(crate) fn connect_x11_display(
    display_number: u32,
    auth_cookie: Option<[u8; 16]>,
) -> std::result::Result<(RustConnection, usize), ConnectError> {
    if let Some(cookie) = auth_cookie {
        let sock_path = format!("/tmp/.X11-unix/X{display_number}");
        let unix_stream = UnixStream::connect(&sock_path)?;
        let (stream, _peer_addr) = DefaultStream::from_unix_stream(unix_stream)?;
        let conn = RustConnection::connect_to_stream_with_auth_info(
            stream,
            0,
            MIT_MAGIC_COOKIE_1.to_vec(),
            cookie.to_vec(),
        )?;
        Ok((conn, 0))
    } else {
        RustConnection::connect(Some(&format!(":{display_number}")))
    }
}

/// Restricts `/tmp/.X11-unix/X<display_number>` to owner-only (`0o600`) after
/// confirming via `lstat` that the entry is a Unix socket owned by the current
/// effective UID (avoiding symlink following).
pub(crate) fn tighten_x11_socket_permissions(display_number: u32) {
    let path = format!("/tmp/.X11-unix/X{display_number}");
    let meta = match fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(err) => {
            warn!(%path, "Failed to inspect X11 socket permissions: {err}");
            return;
        },
    };
    let euid = unistd::geteuid().as_raw();
    if !meta.file_type().is_socket() || meta.uid() != euid {
        warn!(%path, "Refusing to chmod X11 socket that is not a socket owned by current UID.");
        return;
    }
    if let Err(err) = fs::set_permissions(&path, Permissions::from_mode(0o600)) {
        warn!(%path, "Failed to restrict X11 socket permissions to 0600: {err}");
    }
}

/// Clears keyboard, clipboard, and primary selection focus on `seat`.
pub(crate) fn clear_seat_focus_and_selection<D>(dh: &DisplayHandle, seat: &Seat<D>, state: &mut D)
where
    D: SeatHandler + DataDeviceHandler + PrimarySelectionHandler + 'static,
{
    if let Some(keyboard) = seat.get_keyboard()
        && keyboard.is_focused()
    {
        keyboard.set_focus(state, None, SERIAL_COUNTER.next_serial());
    }
    data_device::set_data_device_focus(dh, seat, None);
    primary_selection::set_primary_focus(dh, seat, None);
}

/// Applies a keyboard focus enter with `wayland.xml` selection ordering:
/// clears stale keyboard/selection focus, runs `prepare_unfocused` while
/// unfocused, and sends clipboard and primary selection offers immediately
/// before `wl_keyboard.enter`.
pub(crate) fn focus_seat_with_selection<D, F>(
    dh: &DisplayHandle,
    seat: &Seat<D>,
    state: &mut D,
    keyboard: &KeyboardHandle<D>,
    target: F,
    client: Client,
    prepare_unfocused: impl FnOnce(&mut D) -> Result<()>,
) -> Result<()>
where
    D: SeatHandler<KeyboardFocus = F> + DataDeviceHandler + PrimarySelectionHandler + 'static,
    F: Clone,
{
    clear_seat_focus_and_selection(dh, seat, state);
    prepare_unfocused(state)?;
    data_device::set_data_device_focus(dh, seat, Some(client.clone()));
    primary_selection::set_primary_focus(dh, seat, Some(client));
    keyboard.set_focus(state, Some(target), SERIAL_COUNTER.next_serial());
    Ok(())
}

pub(crate) fn format_xwayland_spawn_error(display: Option<u32>, err: &io::Error) -> String {
    if err.kind() == io::ErrorKind::AddrInUse {
        match display {
            Some(display) => format!(
                "Failed to start Xwayland on display :{display}: /tmp/.X11-unix/X{display} or \
                 /tmp/.X{display}-lock is already in use or stale. Remove any stale socket or \
                 lockfile, or select another display via --display or --xwayland-display."
            ),
            None => "Failed to start Xwayland: no free X11 display socket was available. Remove \
                     any stale X11 sockets or select a display via --display or \
                     --xwayland-display."
                .to_string(),
        }
    } else {
        match display {
            Some(display) => format!("Failed to start Xwayland on display :{display}: {err}."),
            None => format!("Failed to start Xwayland: {err}."),
        }
    }
}

/// Returns an output's logical bounding rectangle matching what Smithay
/// advertises over `zxdg_output_v1` (position plus oriented scaled size).
pub(crate) fn output_logical_rect(output: &Output) -> Option<Rectangle<i32, Logical>> {
    let mode = output.current_mode()?;
    let logical_size = output.current_transform().transform_size(
        mode.size
            .to_f64()
            .to_logical(output.current_scale().fractional_scale())
            .to_i32_round(),
    );
    Some(Rectangle::new(output.current_location(), logical_size))
}

/// Probes `Xwayland -help` once to check whether `-force-xrandr-emulation` is
/// accepted before passing it on spawn.
fn xwayland_supports_force_xrandr_emulation() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        const FLAG: &[u8] = b"-force-xrandr-emulation";
        Command::new("Xwayland")
            .arg("-help")
            .output()
            .is_ok_and(|out| {
                out.stdout.windows(FLAG.len()).any(|w| w == FLAG)
                    || out.stderr.windows(FLAG.len()).any(|w| w == FLAG)
            })
    })
}

/// Computes the `(min_x, min_y)` bounding origin of all connected outputs so
/// inner `wl_output` positions sent to `Xwayland` always start at `(0, 0)`
/// (shifting both negative-left layouts and positive-only layouts after a left
/// monitor disconnects).
pub(crate) fn normalize_output_origin(
    positions: impl IntoIterator<Item = (i32, i32)>,
) -> (i32, i32) {
    let mut iter = positions.into_iter();
    let Some((mut min_x, mut min_y)) = iter.next() else {
        return (0, 0);
    };
    for (x, y) in iter {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
    }
    (min_x, min_y)
}

fn normalized_output_info(mut info: OutputInfo, origin: (i32, i32)) -> OutputInfo {
    info.location = (info.location.x - origin.0, info.location.y - origin.1).into();
    if let Some(pos) = info.logical_position {
        info.logical_position = Some((pos.x - origin.0, pos.y - origin.1).into());
    }
    info
}

/// Returns the `(width, height)` bounding box across `outputs` for EWMH
/// `_NET_DESKTOP_GEOMETRY` and `_NET_WORKAREA`, or `None` when empty.
pub(crate) fn desktop_bounding_size(
    outputs: &[(u32, Rectangle<i32, Logical>)],
) -> Option<(u32, u32)> {
    if outputs.is_empty() {
        return None;
    }
    let (min_x, min_y) = x11_screen_origin(outputs);
    let mut max_x = 0i32;
    let mut max_y = 0i32;
    for (_, rect) in outputs {
        max_x = max_x.max((rect.loc.x - min_x).saturating_add(rect.size.w.max(0)));
        max_y = max_y.max((rect.loc.y - min_y).saturating_add(rect.size.h.max(0)));
    }
    Some((max_x.max(1) as u32, max_y.max(1) as u32))
}

/// Computes the X11 virtual screen origin shift needed to keep all outputs at
/// non-negative X11 root coordinates.
fn x11_screen_origin(outputs: &[(u32, Rectangle<i32, Logical>)]) -> (i32, i32) {
    let min_x = outputs
        .iter()
        .map(|(_, r)| r.loc.x)
        .min()
        .unwrap_or(0)
        .min(0);
    let min_y = outputs
        .iter()
        .map(|(_, r)| r.loc.y)
        .min()
        .unwrap_or(0)
        .min(0);
    (min_x, min_y)
}

/// Computes an X11 root-coordinate top-left placement for a toplevel window of
/// `window_size` on the real output layout without inflating screen dimensions.
///
/// Maximized/fullscreen or screen-sized windows land at the target output's
/// origin; smaller windows are centered inside the target output so popups and
/// pointer drags have real positive screen margin on every side.
pub(crate) fn compute_toplevel_x11_location(
    outputs: &[(u32, Rectangle<i32, Logical>)],
    surface_output_ids: &HashSet<u32>,
    window_size: (i32, i32),
    maximized_or_fullscreen: bool,
) -> Point<i32> {
    if outputs.is_empty() {
        return (0, 0).into();
    }
    let (min_x, min_y) = x11_screen_origin(outputs);
    let target = outputs
        .iter()
        .filter(|(id, _)| surface_output_ids.contains(id))
        .min_by_key(|(id, r)| (r.loc.x, r.loc.y, *id))
        .or_else(|| outputs.iter().min_by_key(|(id, r)| (r.loc.x, r.loc.y, *id)))
        .unwrap()
        .1;

    let origin_x = target.loc.x - min_x;
    let origin_y = target.loc.y - min_y;
    if maximized_or_fullscreen {
        return (origin_x, origin_y).into();
    }

    let x = origin_x + (target.size.w - window_size.0).max(0) / 2;
    let y = origin_y + (target.size.h - window_size.1).max(0) / 2;
    (x, y).into()
}

/// Returns true when a configured toplevel's X11 geometry center no longer
/// lies inside any of the outputs its Wayland surface currently occupies.
pub(crate) fn toplevel_needs_output_reposition(
    outputs: &[(u32, Rectangle<i32, Logical>)],
    surface_output_ids: &HashSet<u32>,
    current_geometry: Rectangle<i32, Logical>,
) -> bool {
    if outputs.is_empty() || surface_output_ids.is_empty() {
        return false;
    }
    let (min_x, min_y) = x11_screen_origin(outputs);
    let center_x = current_geometry.loc.x + current_geometry.size.w / 2;
    let center_y = current_geometry.loc.y + current_geometry.size.h / 2;
    let mut matched_any = false;
    for (id, rect) in outputs {
        if !surface_output_ids.contains(id) {
            continue;
        }
        matched_any = true;
        let x0 = rect.loc.x - min_x;
        let y0 = rect.loc.y - min_y;
        if center_x >= x0
            && center_x < x0 + rect.size.w
            && center_y >= y0
            && center_y < y0 + rect.size.h
        {
            return false;
        }
    }
    matched_any
}

fn create_or_update_output<D>(
    outputs: &mut HashMap<u32, (Output, GlobalId)>,
    dh: &DisplayHandle,
    output: OutputInfo,
) -> Output
where
    D: smithay::reexports::wayland_server::GlobalDispatch<
            smithay::reexports::wayland_server::protocol::wl_output::WlOutput,
            WlOutputData,
        > + 'static,
{
    match outputs.entry(output.id) {
        Entry::Occupied(mut entry) => {
            let local_output = &mut entry.get_mut().0;
            compositor_utils::update_output(local_output, output);
            local_output.clone()
        },
        Entry::Vacant(entry) => {
            let mut new_output = Output::new(
                format!("{}_{}", output.id, output.name.as_deref().unwrap_or("None")),
                PhysicalProperties {
                    size: output.physical_size.into_smithay(),
                    subpixel: output.subpixel.into_smithay(),
                    make: output.make.clone(),
                    model: output.model.clone(),
                    serial_number: String::new(),
                },
            );
            compositor_utils::update_output(&mut new_output, output);
            let global_id = new_output.create_global::<D>(dh);
            entry.insert((new_output.clone(), global_id));
            new_output
        },
    }
}

#[derive(Debug)]
pub struct WprsCompositorState {
    pub dh: DisplayHandle,
    pub compositor_state: CompositorState,
    pub start_time: Instant,
    pub shm_state: ShmState,
    pub seat_state: SeatState<WprsState>,
    pub output_manager_state: OutputManagerState,
    pub data_device_state: DataDeviceState,
    pub xwayland_shell_state: XWaylandShellState,
    pub xwayland_keyboard_grab_state: XWaylandKeyboardGrabServerState,
    pub(crate) pointer_constraints_global: DynamicInnerGlobal,
    pub(crate) relative_pointer_global: DynamicInnerGlobal,
    pub(crate) pointer_warp_global: DynamicInnerGlobal,
    pub(crate) tablet_global: DynamicInnerGlobal,
    pub(crate) viewporter_global: DynamicInnerGlobal,
    pub(crate) dmabuf_global: DynamicInnerGlobal,
    pub(crate) syncobj_global: DynamicInnerGlobal,
    pub(crate) xwayland_client: Option<Client>,
    pub(crate) xwayland_client_scale: f64,
    pub(crate) output_fractional_scales: HashMap<u32, f64>,
    pub primary_selection_state: PrimarySelectionState,
    pub fixes_state: FixesState,
    pub decoration_behavior: DecorationBehavior,

    pub seat: Seat<WprsState>,

    pub outputs: HashMap<u32, (Output, GlobalId)>,
    pub(crate) raw_outputs: HashMap<u32, OutputInfo>,
    pub(crate) randr_primary_output_id: Option<u32>,
    pub(crate) known_x11_windows: HashMap<u32, X11Surface>,
    pub(crate) pressed_keys: HashSet<u32>,
    pub(crate) pressed_buttons: HashSet<u32>,

    pub xwm: Option<X11Wm>,
    pub x11_display_number: Option<u32>,
    pub(crate) xauthority_file: Option<XauthorityFile>,
    pub(crate) x11_shape_mirror: Option<X11ShapeMirror>,
    pub(crate) x11_aux: Option<X11AuxConnection>,
    pub(crate) xsettings_publisher: Option<XSettingsPublisher>,
    #[cfg(test)]
    pub(crate) test_cursor_name_override: Option<String>,
}

/// Validates that an inherited `--listenfd` number refers to an open socket
/// descriptor above stdio without using unsafe raw-fd adoption.
pub(crate) fn validate_inherited_listen_fd(fd: i32) -> io::Result<()> {
    if fd < 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid --listenfd {fd}: descriptor must be >= 3."),
        ));
    }
    let link_target = fs::read_link(format!("/proc/self/fd/{fd}")).map_err(|err| {
        io::Error::new(
            err.kind(),
            format!("Inherited --listenfd {fd} is not an open descriptor: {err}."),
        )
    })?;
    let is_socket = link_target
        .to_str()
        .is_some_and(|target| target.starts_with("socket:["));
    if !is_socket {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Inherited --listenfd {fd} must be a listening socket, got {}.",
                link_target.display(),
            ),
        ));
    }
    Ok(())
}

fn validate_inherited_listen_fds(listen_fds: &[i32]) -> io::Result<()> {
    let mut seen = HashSet::with_capacity(listen_fds.len());
    for &fd in listen_fds {
        if !seen.insert(fd) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Duplicate --listenfd {fd}."),
            ));
        }
        validate_inherited_listen_fd(fd)?;
    }
    Ok(())
}

#[cfg(all(test, not(miri)))]
#[derive(Default)]
pub(crate) struct TestXWaylandClientData {
    pub(crate) compositor_state: CompositorClientState,
}

#[cfg(all(test, not(miri)))]
impl smithay::reexports::wayland_server::backend::ClientData for TestXWaylandClientData {
    fn initialized(&self, _client_id: smithay::reexports::wayland_server::backend::ClientId) {}
    fn disconnected(
        &self,
        _client_id: smithay::reexports::wayland_server::backend::ClientId,
        _reason: smithay::reexports::wayland_server::backend::DisconnectReason,
    ) {
    }
}

fn handle_xwayland_source_event(
    event: XWaylandEvent,
    data: &mut WprsState,
    client: &Client,
    auth_cookie: Option<[u8; 16]>,
    public_display_override: Option<u32>,
) {
    match event {
        XWaylandEvent::Ready {
            x11_socket,
            display_number: internal_display,
        } => {
            tighten_x11_socket_permissions(internal_display);
            let effective_display = public_display_override.unwrap_or(internal_display);
            let wm = X11Wm::start_wm(
                data.event_loop_handle.clone(),
                &data.compositor_state.dh,
                x11_socket,
                client.clone(),
            )
            .expect("Failed to attach X11 Window Manager.");

            // Oh Java...
            if let Err(err) = wmname::set_wmname_with_auth(effective_display, auth_cookie, "LG3D") {
                warn!(
                    display_number = effective_display,
                    "Failed to update WM name: {err:#}"
                );
            }

            data.client_compositor_state(client)
                .set_client_scale(data.compositor_state.xwayland_client_scale);
            data.compositor_state.xwm = Some(wm);
            data.on_xwayland_ready(effective_display);
        },
        XWaylandEvent::Error => {
            data.on_xwayland_error();
        },
    }
}

impl WprsCompositorState {
    fn new_without_xwayland(
        dh: DisplayHandle,
        decoration_behavior: DecorationBehavior,
    ) -> Result<Self> {
        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_wl_seat(&dh, "wprs");
        let _keyboard = compositor_utils::add_default_seat_keyboard(
            &mut seat,
            compositor_utils::DEFAULT_KEYBOARD_REPEAT_DELAY_MS,
            compositor_utils::DEFAULT_KEYBOARD_REPEAT_RATE_HZ,
        )
        .location(loc!())?;
        let _pointer = seat.add_pointer();
        Ok(Self {
            dh: dh.clone(),
            compositor_state: CompositorState::new::<WprsState>(&dh),
            start_time: Instant::now(),
            shm_state: ShmState::new::<WprsState>(&dh, Vec::new()),
            seat_state,
            output_manager_state: OutputManagerState::new_with_xdg_output::<WprsState>(&dh),
            xwayland_shell_state: XWaylandShellState::new::<WprsState>(&dh),
            xwayland_keyboard_grab_state: XWaylandKeyboardGrabServerState::new(&dh),
            pointer_constraints_global: DynamicInnerGlobal::default(),
            relative_pointer_global: DynamicInnerGlobal::default(),
            pointer_warp_global: DynamicInnerGlobal::default(),
            tablet_global: DynamicInnerGlobal::default(),
            viewporter_global: DynamicInnerGlobal::default(),
            dmabuf_global: DynamicInnerGlobal::default(),
            syncobj_global: DynamicInnerGlobal::default(),
            xwayland_client: None,
            xwayland_client_scale: 1.0,
            output_fractional_scales: HashMap::new(),
            data_device_state: DataDeviceState::new::<WprsState>(&dh),
            primary_selection_state: PrimarySelectionState::new::<WprsState>(&dh),
            fixes_state: FixesState::new::<WprsState>(&dh),
            decoration_behavior,
            seat,
            outputs: HashMap::new(),
            raw_outputs: HashMap::new(),
            randr_primary_output_id: None,
            known_x11_windows: HashMap::new(),
            pressed_keys: HashSet::new(),
            pressed_buttons: HashSet::new(),
            xwm: None,
            x11_display_number: None,
            xauthority_file: None,
            x11_shape_mirror: None,
            x11_aux: None,
            xsettings_publisher: None,
            #[cfg(test)]
            test_cursor_name_override: None,
        })
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) fn new_for_test(
        dh: DisplayHandle,
        decoration_behavior: DecorationBehavior,
    ) -> Result<Self> {
        Self::new_without_xwayland(dh, decoration_behavior)
    }

    pub(crate) fn xauthority_path(&self) -> Option<&Path> {
        self.xauthority_file.as_ref().map(XauthorityFile::path)
    }

    pub(crate) fn x11_auth_cookie(&self) -> Option<[u8; 16]> {
        self.xauthority_file.as_ref().map(XauthorityFile::cookie)
    }

    pub(crate) fn cleanup_outputs(&self) {
        for (output, _) in self.outputs.values() {
            output.cleanup();
        }
    }

    pub fn new<K, V, I>(
        dh: DisplayHandle,
        event_loop_handle: &LoopHandle<'static, WprsState>,
        decoration_behavior: DecorationBehavior,
        xwayland_options: XwaylandOptions<K, V, I>,
        registration_tokens: &mut Vec<RegistrationToken>,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        Self::new_with_xauth(
            dh,
            event_loop_handle,
            decoration_behavior,
            xwayland_options,
            None,
            registration_tokens,
        )
    }

    pub fn new_with_xauth<K, V, I>(
        dh: DisplayHandle,
        event_loop_handle: &LoopHandle<'static, WprsState>,
        decoration_behavior: DecorationBehavior,
        xwayland_options: XwaylandOptions<K, V, I>,
        xauth: Option<XauthorityFile>,
        registration_tokens: &mut Vec<RegistrationToken>,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        let mut state =
            Self::new_without_xwayland(dh.clone(), decoration_behavior).location(loc!())?;
        let auth_cookie = xauth.as_ref().map(XauthorityFile::cookie);
        let mut extra_args: Vec<OsString> = Vec::new();
        if xwayland_supports_force_xrandr_emulation() {
            extra_args.push(OsString::from("-force-xrandr-emulation"));
        }
        if let Some(auth) = &xauth {
            extra_args.push(OsString::from("-auth"));
            extra_args.push(auth.path().as_os_str().to_os_string());
        }
        state.xauthority_file = xauth;

        let requested_display = xwayland_options.display;
        let listen_fds = xwayland_options.listen_fds;
        let env_pairs: Vec<(OsString, OsString)> = xwayland_options
            .env
            .into_iter()
            .map(|(k, v)| (k.as_ref().to_os_string(), v.as_ref().to_os_string()))
            .collect();

        let public_display_override = if !listen_fds.is_empty() {
            let Some(public_display) = requested_display else {
                bail!("--listenfd requires --display <NUM> to identify the pre-bound X11 display.");
            };
            validate_inherited_listen_fds(&listen_fds).location(loc!())?;
            for &fd in &listen_fds {
                extra_args.push(OsString::from("-listenfd"));
                extra_args.push(OsString::from(fd.to_string()));
            }
            Some(public_display)
        } else {
            None
        };

        let spawn_once = |display: Option<u32>| {
            XWayland::spawn(
                &dh,
                display,
                env_pairs
                    .iter()
                    .map(|(k, v)| (k.as_os_str(), v.as_os_str())),
                extra_args.iter().map(OsString::as_os_str),
                false,
                Stdio::inherit(),
                Stdio::inherit(),
                |_| {},
            )
        };
        let spawned = if let Some(public_display) = public_display_override {
            // Smithay's `XWayland::spawn` requires acquiring an X11 lock to
            // produce `XWaylandClientData` (required by `X11Wm`,
            // `XWaylandShellState`, and `XWaylandKeyboardGrab`). Probe a high
            // internal display slot while forwarding the parent's pre-bound
            // `-listenfd` descriptor(s) to the same `Xwayland` instance.
            let mut result = Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                "No free internal X11 display slot was available for prebound Xwayland.",
            ));
            for candidate in (X11_PREBOUND_INTERNAL_DISPLAY_START
                ..=X11_DYNAMIC_DISPLAY_FALLBACK_END)
                .chain(X11_DYNAMIC_DISPLAY_FALLBACK_START..X11_PREBOUND_INTERNAL_DISPLAY_START)
            {
                if candidate == public_display {
                    continue;
                }
                match spawn_once(Some(candidate)) {
                    Ok(pair) => {
                        result = Ok(pair);
                        break;
                    },
                    Err(next_err) if next_err.kind() == io::ErrorKind::AddrInUse => {
                        result = Err(next_err);
                    },
                    Err(next_err) => {
                        result = Err(next_err);
                        break;
                    },
                }
            }
            result
        } else {
            match spawn_once(requested_display) {
                Ok(pair) => Ok(pair),
                Err(err)
                    if requested_display.is_none() && err.kind() == io::ErrorKind::AddrInUse =>
                {
                    // Smithay's `display = None` probes only `0..=32`; continue
                    // probing higher display numbers before giving up on busy hosts.
                    let mut result = Err(err);
                    for candidate in
                        X11_DYNAMIC_DISPLAY_FALLBACK_START..=X11_DYNAMIC_DISPLAY_FALLBACK_END
                    {
                        match spawn_once(Some(candidate)) {
                            Ok(pair) => {
                                result = Ok(pair);
                                break;
                            },
                            Err(next_err) if next_err.kind() == io::ErrorKind::AddrInUse => {
                                result = Err(next_err);
                            },
                            Err(next_err) => {
                                result = Err(next_err);
                                break;
                            },
                        }
                    }
                    result
                },
                Err(err) => Err(err),
            }
        };
        let (xwayland, client) = match spawned {
            Ok(pair) => pair,
            Err(err) => {
                let message = format_xwayland_spawn_error(requested_display, &err);
                return Err(err).with_context(loc!(), || message);
            },
        };
        if let Some(xw_data) = client.get_data::<XWaylandClientData>() {
            xw_data
                .compositor_state
                .set_client_scale(state.xwayland_client_scale);
            if public_display_override.is_some()
                && let Some(pidfd) = xw_data.pidfd()
                && let Ok(pidfd_owned) = pidfd.try_clone_to_owned()
            {
                match event_loop_handle.insert_source(
                    Generic::new(pidfd_owned, Interest::READ, Mode::Level),
                    |_, _, data| {
                        warn!("Prebound Xwayland process exited; signaling xwayland-xdg-shell teardown.");
                        data.on_xwayland_error();
                        Ok(PostAction::Remove)
                    },
                ) {
                    Ok(token) => registration_tokens.push(token),
                    Err(err) => warn!("Failed to register Xwayland pidfd exit watcher: {err}"),
                }
            }
        }
        state.xwayland_client = Some(client.clone());

        let ret = event_loop_handle.insert_source(xwayland, move |event, _, data| {
            handle_xwayland_source_event(
                event,
                data,
                &client,
                auth_cookie,
                public_display_override,
            );
        });

        match ret {
            Ok(token) => {
                registration_tokens.push(token);
            },
            Err(e) => {
                error!(
                    "Failed to insert the XWaylandSource into the event loop: {}",
                    e
                );
            },
        }

        Ok(state)
    }

    pub(crate) fn output_logical_rects(&self) -> Vec<(u32, Rectangle<i32, Logical>)> {
        self.outputs
            .iter()
            .filter_map(|(&id, (output, _))| Some((id, output_logical_rect(output)?)))
            .collect()
    }

    pub(crate) fn xwayland_client_scale(&self) -> f64 {
        self.xwayland_client_scale
    }

    #[cfg(test)]
    pub(crate) fn set_xwayland_client_for_test(&mut self, client: Client) {
        self.xwayland_client = Some(client);
    }

    fn current_output_origin(&self) -> (i32, i32) {
        normalize_output_origin(self.raw_outputs.values().map(|info| {
            let pos = info.logical_position.unwrap_or(info.location);
            (pos.x, pos.y)
        }))
    }

    fn rebalance_normalized_outputs(&mut self, origin: (i32, i32)) {
        for (&id, raw) in &self.raw_outputs {
            if let Some((local_output, _)) = self.outputs.get_mut(&id) {
                let raw_pos = raw.logical_position.unwrap_or(raw.location);
                let expected: SmithayPoint<i32, Logical> =
                    (raw_pos.x - origin.0, raw_pos.y - origin.1).into();
                if local_output.current_location() != expected {
                    compositor_utils::update_output(
                        local_output,
                        normalized_output_info(raw.clone(), origin),
                    );
                }
            }
        }
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn new_output(&mut self, output: OutputInfo) -> Output {
        self.raw_outputs.insert(output.id, output.clone());
        let origin = self.current_output_origin();
        let local_output = create_or_update_output::<WprsState>(
            &mut self.outputs,
            &self.dh,
            normalized_output_info(output, origin),
        );
        self.rebalance_normalized_outputs(origin);
        local_output
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn update_output(&mut self, output: OutputInfo) {
        if !self.outputs.contains_key(&output.id) {
            warn!("update to unknown display {:?}", output.id);
            return;
        }
        let output_id = output.id;
        self.raw_outputs.insert(output_id, output.clone());
        let origin = self.current_output_origin();
        if let Some((local_output, _)) = self.outputs.get_mut(&output_id) {
            compositor_utils::update_output(local_output, normalized_output_info(output, origin));
        }
        self.rebalance_normalized_outputs(origin);
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn destroy_output_by_id(&mut self, output_id: u32) -> Option<Output> {
        self.raw_outputs.remove(&output_id);
        self.output_fractional_scales.remove(&output_id);
        if self.randr_primary_output_id == Some(output_id) {
            self.randr_primary_output_id = None;
        }
        if let Some((_, (local_output, global_id))) = self.outputs.remove_entry(&output_id) {
            local_output.cleanup();
            self.dh.remove_global::<WprsState>(global_id);
            let origin = self.current_output_origin();
            self.rebalance_normalized_outputs(origin);
            Some(local_output)
        } else {
            None
        }
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn destroy_output(&mut self, output: OutputInfo) -> Option<Output> {
        self.destroy_output_by_id(output.id)
    }
}

impl BufferHandler for WprsState {
    #[instrument(skip(self), level = "debug")]
    fn buffer_destroyed(&mut self, buffer: &WlBuffer) {}
}

impl SelectionHandler for WprsState {
    type SelectionUserData = ();

    // We need to implement this trait for copying to clients, but all our
    // clients are xwayland clients and so the methods below should never be
    // called.

    #[instrument(skip(self, _seat), level = "debug")]
    fn new_selection(
        &mut self,
        ty: SelectionTarget,
        source: Option<SelectionSource>,
        _seat: Seat<Self>,
    ) {
        error!("new_selection called");
    }

    #[instrument(skip(self, _fd, _seat, _user_data), level = "debug")]
    fn send_selection(
        &mut self,
        ty: SelectionTarget,
        mime_type: String,
        _fd: OwnedFd,
        _seat: Seat<Self>,
        _user_data: &Self::SelectionUserData,
    ) {
        error!("send_selection called");
    }
}

impl DataDeviceHandler for WprsState {
    fn data_device_state(&mut self) -> &mut DataDeviceState {
        &mut self.compositor_state.data_device_state
    }
}

impl PrimarySelectionHandler for WprsState {
    fn primary_selection_state(&mut self) -> &mut PrimarySelectionState {
        &mut self.compositor_state.primary_selection_state
    }
}

impl DndGrabHandler for WprsState {
    fn dropped(
        &mut self,
        _target: Option<DndTarget<'_, Self>>,
        _validated: bool,
        _seat: Seat<Self>,
        _location: SmithayPoint<f64, Logical>,
    ) {
        self.on_inner_dnd_grab_dropped();
    }

    fn cancelled(&mut self, _seat: Seat<Self>, _location: SmithayPoint<f64, Logical>) {
        self.on_inner_dnd_grab_cancelled();
    }
}
impl WaylandDndGrabHandler for WprsState {}

impl XWaylandShellHandler for WprsState {
    fn xwayland_shell_state(&mut self) -> &mut XWaylandShellState {
        &mut self.compositor_state.xwayland_shell_state
    }

    #[instrument(skip(self, _xwm), level = "debug")]
    fn surface_associated(&mut self, _xwm: XwmId, wl_surface: WlSurface, surface: X11Surface) {
        debug!(
            "X11 window {:?} associated with surface {:?}",
            surface, wl_surface
        );
        associate_x11_surface(self, &wl_surface, surface).log_and_ignore(loc!());
    }
}

impl CompositorHandler for WprsState {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        #[cfg(all(test, not(miri)))]
        if let Some(data) = client.get_data::<TestXWaylandClientData>() {
            return &data.compositor_state;
        }
        &client
            .get_data::<XWaylandClientData>()
            .unwrap()
            .compositor_state
    }

    fn new_surface(&mut self, surface: &WlSurface) {
        compositor::add_destruction_hook(surface, |state: &mut Self, surface| {
            state.on_compositor_surface_destroyed_keyboard_grabs(&surface.id());
            state.on_compositor_surface_destroyed_pointer_constraints(&surface.id());
            state.on_compositor_surface_destroyed_viewport(&surface.id());
            state.on_compositor_surface_destroyed_dmabuf(&surface.id());
            state.on_surface_removed_tablet(&surface.id());
            state.remove_surface(&surface.id());
        });
    }

    #[instrument(skip(self), level = "debug")]
    fn commit(&mut self, surface: &WlSurface) {
        if surface.alive() {
            commit(surface, self).log_and_ignore(loc!());
        }
    }
}

#[instrument(skip(state), level = "debug")]
pub fn commit(surface: &WlSurface, state: &mut WprsState) -> Result<()> {
    let is_dmabuf = compositor::with_states(surface, |surface_data| -> Result<bool> {
        commit_inner_impl(surface, surface_data, state).location(loc!())
    })
    .location(loc!())?;
    if !is_dmabuf {
        on_commit_buffer_handler::<WprsState>(surface);
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct X11ParentForToplevel {
    pub(crate) surface_id: ObjectId,
    pub(crate) xdg_toplevel: XdgToplevel,
}

#[derive(Debug, Clone)]
pub(crate) struct X11ParentForPopup {
    pub(crate) surface_id: ObjectId,
    pub(crate) xdg_surface: xdg_surface::XdgSurface,
    pub(crate) x11_loc: Point<i32>,
    pub(crate) frame_offset: Point<i32>,
}

#[derive(Debug, Clone)]
pub(crate) enum X11RoleTarget {
    Toplevel {
        parent: Option<X11ParentForToplevel>,
        fullscreen: bool,
        splash: bool,
        inherited_title: Option<String>,
        inherited_class: Option<String>,
        fullscreen_output: Option<ClientWlOutput>,
    },
    Popup(X11ParentForPopup),
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum CandidateRole {
    Toplevel,
    Popup,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ParentCandidate<Id> {
    pub(crate) id: Id,
    pub(crate) x11_window_id: u32,
    pub(crate) pid: Option<u32>,
    pub(crate) geometry: Rectangle<i32, Logical>,
    pub(crate) role: CandidateRole,
}

fn role_priority(role: CandidateRole) -> u8 {
    match role {
        CandidateRole::Popup => 0,
        CandidateRole::Toplevel => 1,
    }
}

/// Returns `true` if setting `child_id`'s parent to `candidate_parent_id` would
/// create an ancestor cycle (including self-parenting), walking `parent_of` up
/// to a bounded depth.
pub(crate) fn would_create_parent_cycle<'a, Id: Eq + 'a>(
    child_id: &Id,
    candidate_parent_id: &'a Id,
    mut parent_of: impl FnMut(&'a Id) -> Option<&'a Id>,
) -> bool {
    let mut cur = Some(candidate_parent_id);
    for _ in 0..64 {
        let Some(id) = cur else {
            return false;
        };
        if id == child_id {
            return true;
        }
        cur = parent_of(id);
    }
    true
}

fn point_distance_sq_to_rect(p: Point<i32>, rect: Rectangle<i32, Logical>) -> i64 {
    let min_x = i64::from(rect.loc.x);
    let max_x = i64::from(rect.loc.x) + i64::from(rect.size.w.max(0));
    let min_y = i64::from(rect.loc.y);
    let max_y = i64::from(rect.loc.y) + i64::from(rect.size.h.max(0));
    let px = i64::from(p.x);
    let py = i64::from(p.y);
    let dx = if px < min_x {
        min_x - px
    } else if px > max_x {
        px - max_x
    } else {
        0
    };
    let dy = if py < min_y {
        min_y - py
    } else if py > max_y {
        py - max_y
    } else {
        0
    };
    dx * dx + dy * dy
}

fn rect_contains_point(rect: Rectangle<i32, Logical>, p: Point<i32>) -> bool {
    p.x >= rect.loc.x
        && p.x < rect.loc.x + rect.size.w
        && p.y >= rect.loc.y
        && p.y < rect.loc.y + rect.size.h
}

fn rects_intersect(a: Rectangle<i32, Logical>, b: Rectangle<i32, Logical>) -> bool {
    let aw = a.size.w.max(1);
    let ah = a.size.h.max(1);
    let bw = b.size.w.max(1);
    let bh = b.size.h.max(1);
    a.loc.x < b.loc.x + bw
        && a.loc.x + aw > b.loc.x
        && a.loc.y < b.loc.y + bh
        && a.loc.y + ah > b.loc.y
}

fn candidate_near_child(
    candidate: Rectangle<i32, Logical>,
    child: Rectangle<i32, Logical>,
) -> bool {
    // Allow a small margin so popups flipped or offset slightly past a parent's
    // border still match the parent that spawned them.
    const PROXIMITY_MARGIN_PX: i64 = 64;
    rect_contains_point(candidate, Point::from_smithay(child.loc))
        || rects_intersect(candidate, child)
        || point_distance_sq_to_rect(Point::from_smithay(child.loc), candidate)
            <= PROXIMITY_MARGIN_PX * PROXIMITY_MARGIN_PX
}

fn best_candidate_by_geometry<'a, Id: Copy + 'a>(
    child_geometry: Rectangle<i32, Logical>,
    pool: impl Iterator<Item = &'a ParentCandidate<Id>>,
) -> Option<Id> {
    let child_loc = Point::from_smithay(child_geometry.loc);
    pool.min_by_key(|c| {
        let overlap_rank = if rect_contains_point(c.geometry, child_loc) {
            0u8
        } else if rects_intersect(c.geometry, child_geometry) {
            1u8
        } else {
            2u8
        };
        (
            overlap_rank,
            point_distance_sq_to_rect(child_loc, c.geometry),
            role_priority(c.role),
        )
    })
    .map(|c| c.id)
}

/// Selects the best mapped parent surface for an X11 popup or transient window.
///
/// Priority order:
/// 1. Explicit `WM_TRANSIENT_FOR` (never self).
/// 2. Focused surface (`last_pointer`, then `last_keyboard`) matching `child_pid`
///    whose geometry is near `child_geometry`.
/// 3. Focused surface (`last_pointer`, then `last_keyboard`) matching `child_pid`
///    (handles popups mapped at `(0, 0)` before their initial `ConfigureNotify`).
/// 4. Closest/containing mapped surface matching `child_pid`.
/// 5. Focused surface (`last_pointer`, then `last_keyboard`) regardless of PID
///    (for clients without `_NET_WM_PID`), preferring one near `child_geometry`.
/// 6. Closest/containing mapped surface regardless of PID.
pub(crate) fn select_x11_parent_id<Id: Eq + Copy>(
    child_id: Id,
    child_transient_for: Option<u32>,
    child_pid: Option<u32>,
    child_geometry: Rectangle<i32, Logical>,
    last_pointer: Option<Id>,
    last_keyboard: Option<Id>,
    candidates: &[ParentCandidate<Id>],
) -> Option<Id> {
    let valid = |c: &&ParentCandidate<Id>| c.id != child_id;

    if let Some(transient_window_id) = child_transient_for
        && let Some(parent) = candidates
            .iter()
            .filter(valid)
            .find(|c| c.x11_window_id == transient_window_id)
    {
        return Some(parent.id);
    }

    let focused_candidates = |pid_filter: Option<u32>| -> Vec<&ParentCandidate<Id>> {
        [last_pointer, last_keyboard]
            .into_iter()
            .flatten()
            .filter(|&id| id != child_id)
            .filter_map(|id| {
                candidates
                    .iter()
                    .find(|c| c.id == id && pid_filter.is_none_or(|pid| c.pid == Some(pid)))
            })
            .collect()
    };

    if let Some(pid) = child_pid {
        let focused_same_pid = focused_candidates(Some(pid));
        if let Some(near) = focused_same_pid
            .iter()
            .find(|c| candidate_near_child(c.geometry, child_geometry))
        {
            return Some(near.id);
        }
        if let Some(first) = focused_same_pid.first() {
            return Some(first.id);
        }
        return best_candidate_by_geometry(
            child_geometry,
            candidates
                .iter()
                .filter(valid)
                .filter(|c| c.pid == Some(pid)),
        );
    }

    let focused_any = focused_candidates(None);
    if let Some(near) = focused_any
        .iter()
        .find(|c| candidate_near_child(c.geometry, child_geometry))
    {
        return Some(near.id);
    }
    if let Some(first) = focused_any.first() {
        return Some(first.id);
    }

    best_candidate_by_geometry(child_geometry, candidates.iter().filter(valid))
}

fn find_toplevel_ancestor(
    state: &WprsState,
    child_id: &ObjectId,
    start_id: &ObjectId,
) -> Option<X11ParentForToplevel> {
    let mut cur_id = Some(start_id);
    for _ in 0..64 {
        let id = cur_id?;
        if id == child_id {
            return None;
        }
        let surface = state.surfaces.get(id)?;
        match &surface.role {
            Some(Role::XdgToplevel(toplevel)) => {
                if would_create_parent_cycle(child_id, id, |sid| {
                    state.surfaces.get(sid).and_then(|s| s.parent_id.as_ref())
                }) {
                    return None;
                }
                return Some(X11ParentForToplevel {
                    surface_id: id.clone(),
                    xdg_toplevel: toplevel.local_window.xdg_toplevel().clone(),
                });
            },
            Some(Role::XdgPopup(_)) => {
                cur_id = surface.parent_id.as_ref();
            },
            Some(Role::Cursor) | None => return None,
        }
    }
    None
}

fn build_popup_parent(state: &WprsState, parent_id: &ObjectId) -> Option<X11ParentForPopup> {
    let parent = state.surfaces.get(parent_id)?;
    let parent_geo = x11_root_geometry(parent.get_x11_surface().ok()?);
    let parent_loc = Point::from_smithay(parent_geo.loc);

    match &parent.role {
        Some(Role::XdgToplevel(toplevel)) => Some(X11ParentForPopup {
            surface_id: parent_id.clone(),
            xdg_surface: toplevel.xdg_surface().clone(),
            x11_loc: parent_loc,
            frame_offset: toplevel.frame_offset,
        }),
        Some(Role::XdgPopup(popup)) => Some(X11ParentForPopup {
            surface_id: parent_id.clone(),
            xdg_surface: popup.xdg_surface().clone(),
            x11_loc: popup.configured_x11_loc,
            frame_offset: (0, 0).into(),
        }),
        Some(Role::Cursor) | None => None,
    }
}

pub(crate) fn popup_parent_origin(
    surfaces: &HashMap<ObjectId, XWaylandSurface>,
    parent_id: &ObjectId,
) -> Option<(Point<i32>, Point<i32>)> {
    let parent = surfaces.get(parent_id)?;
    let parent_loc = Point::from_smithay(x11_root_geometry(parent.get_x11_surface().ok()?).loc);
    match &parent.role {
        Some(Role::XdgToplevel(toplevel)) => Some((parent_loc, toplevel.frame_offset)),
        Some(Role::XdgPopup(popup)) => Some((popup.configured_x11_loc, (0, 0).into())),
        _ => None,
    }
}

fn parent_candidates(state: &WprsState) -> Vec<ParentCandidate<&ObjectId>> {
    state
        .surfaces
        .iter()
        .filter_map(|(id, xwls)| {
            let role = match &xwls.role {
                Some(Role::XdgToplevel(_)) => CandidateRole::Toplevel,
                Some(Role::XdgPopup(_)) => CandidateRole::Popup,
                Some(Role::Cursor) | None => return None,
            };
            let x11_surface = xwls.x11_surface.as_ref()?;
            Some(ParentCandidate {
                id,
                x11_window_id: x11_surface.window_id(),
                pid: x11_surface.pid(),
                geometry: x11_root_geometry(x11_surface),
                role,
            })
        })
        .collect()
}

fn resolve_x11_group_leader(state: &WprsState, x11_surface: &X11Surface) -> Option<u32> {
    if let Some(group) = x11_surface
        .hints()
        .and_then(|h| h.window_group)
        .filter(|&id| id != x11rb::NONE)
    {
        return Some(group);
    }
    state
        .compositor_state
        .x11_aux
        .as_ref()?
        .read_wm_client_leader(x11_surface.window_id())
}

fn find_best_mapped_toplevel_for_group(
    state: &WprsState,
    child_id: &ObjectId,
    leader_id: u32,
) -> Option<ObjectId> {
    state
        .surfaces
        .iter()
        .filter(|(id, xws)| *id != child_id && matches!(xws.role, Some(Role::XdgToplevel(_))))
        .filter_map(|(id, xws)| {
            let x11 = xws.x11_surface.as_ref()?;
            let matches = x11.window_id() == leader_id
                || resolve_x11_group_leader(state, x11) == Some(leader_id);
            matches.then_some((xws.last_focused_seq, id))
        })
        .max_by_key(|(seq, _)| *seq)
        .map(|(_, id)| id.clone())
}

fn inherit_title_and_class_from_group(
    state: &WprsState,
    x11_surface: &X11Surface,
) -> (Option<String>, Option<String>) {
    let need_title = x11_surface.title().is_empty();
    let need_class = x11_surface.class().is_empty();
    if !need_title && !need_class {
        return (None, None);
    }
    let Some(leader_id) = resolve_x11_group_leader(state, x11_surface) else {
        return (None, None);
    };
    if leader_id == x11_surface.window_id() {
        return (None, None);
    }
    let Some(leader) = state.compositor_state.known_x11_windows.get(&leader_id) else {
        return (None, None);
    };
    let inherited_title = need_title.then(|| leader.title()).filter(|t| !t.is_empty());
    let inherited_class = need_class.then(|| leader.class()).filter(|c| !c.is_empty());
    (inherited_title, inherited_class)
}

fn find_explicit_transient_parent_id(
    state: &WprsState,
    child_id: &ObjectId,
    x11_surface: &X11Surface,
) -> Option<ObjectId> {
    let transient_window_id = x11_surface.is_transient_for()?;
    if let Some(direct) = parent_candidates(state)
        .into_iter()
        .find(|c| c.id != child_id && c.x11_window_id == transient_window_id)
        .map(|c| c.id.clone())
    {
        return Some(direct);
    }
    // `WM_TRANSIENT_FOR` targets an unmapped leader window (common in GTK/Qt/
    // Java/Wine); resolve it to the most recently focused mapped toplevel in
    // the same `window_group` / `WM_CLIENT_LEADER`.
    let leader_id = state
        .compositor_state
        .known_x11_windows
        .get(&transient_window_id)
        .and_then(|leader| resolve_x11_group_leader(state, leader))
        .unwrap_or(transient_window_id);
    find_best_mapped_toplevel_for_group(state, child_id, leader_id)
}

pub(crate) fn resolve_toplevel_parent(
    state: &WprsState,
    child_id: &ObjectId,
    x11_surface: &X11Surface,
) -> Option<X11ParentForToplevel> {
    let explicit_parent_id = find_explicit_transient_parent_id(state, child_id, x11_surface)?;
    find_toplevel_ancestor(state, child_id, &explicit_parent_id)
}

fn resolve_popup_parent(
    state: &WprsState,
    child_id: &ObjectId,
    x11_surface: &X11Surface,
) -> Option<X11ParentForPopup> {
    let candidates = parent_candidates(state);
    let last_pointer = state
        .client_state()
        .and_then(|cs| cs.last_pointer_surface.as_ref());
    let last_keyboard = state
        .client_state()
        .and_then(|cs| cs.last_keyboard_surface.as_ref());
    let parent_id = select_x11_parent_id(
        child_id,
        x11_surface.is_transient_for(),
        x11_surface.pid(),
        x11_root_geometry(x11_surface),
        last_pointer,
        last_keyboard,
        &candidates,
    )
    .cloned()
    .or_else(|| find_explicit_transient_parent_id(state, child_id, x11_surface))?;
    build_popup_parent(state, &parent_id)
}

#[instrument(skip(state), level = "debug")]
pub fn associate_x11_surface(
    state: &mut WprsState,
    surface: &WlSurface,
    x11_surface: X11Surface,
) -> Result<()> {
    associate_x11_surface_inner(state, surface, x11_surface, false)
}

pub(crate) fn promote_x11_surface_to_toplevel(
    state: &mut WprsState,
    surface: &WlSurface,
    x11_surface: X11Surface,
) -> Result<()> {
    associate_x11_surface_inner(state, surface, x11_surface, true)
}

fn associate_x11_surface_inner(
    state: &mut WprsState,
    surface: &WlSurface,
    x11_surface: X11Surface,
    force_toplevel: bool,
) -> Result<()> {
    if !surface.alive() {
        return Ok(());
    }

    state.ensure_x11_window_shape_tracked(&x11_surface);

    let initial_bounding_empty = state
        .compositor_state
        .x11_shape_mirror
        .as_ref()
        .and_then(|mirror| mirror.window_shape(x11_surface.window_id()))
        .is_some_and(|(bounding, _)| bounding.is_some_and(<[_]>::is_empty));
    let root_size = x11_root_geometry(&x11_surface).size;
    let already_has_role = state
        .surfaces
        .get(&surface.id())
        .is_some_and(|s| s.role.is_some());
    if !already_has_role
        && is_hidden_dummy_x11_window(
            (root_size.w, root_size.h),
            x11_surface.opacity(),
            initial_bounding_empty,
        )
    {
        let xwayland_surface = state.surfaces.entry(surface.id()).or_default();
        xwayland_surface.x11_surface = Some(x11_surface.clone());
        xwayland_surface.hidden_dummy = true;
        x11_surface.configure(None).log_and_ignore(loc!());
        return Ok(());
    }
    if let Some(xwayland_surface) = state.surfaces.get_mut(&surface.id()) {
        xwayland_surface.hidden_dummy = false;
    }

    if state.outer.is_none() {
        let client_win = x11_surface.window_id();
        let xwayland_surface = state.surfaces.entry(surface.id()).or_default();
        xwayland_surface.x11_surface = Some(x11_surface.clone());
        state.apply_x11_shape_to_surface(client_win);
        // Send a synthetic configure so newly-mapped X11 windows do not block
        // waiting for initial ConfigureNotify while detached.
        x11_surface.configure(None).log_and_ignore(loc!());
        return Ok(());
    }

    let output_sizes: Vec<(i32, i32)> = state
        .compositor_state
        .output_logical_rects()
        .into_iter()
        .map(|(_, r)| (r.size.w, r.size.h))
        .collect();
    let classified = classify_x11_surface_role(&x11_surface, &output_sizes);
    let make_toplevel = |state: &WprsState,
                         parent: Option<X11ParentForToplevel>,
                         fullscreen: bool,
                         splash: bool| {
        let (inherited_title, inherited_class) =
            inherit_title_and_class_from_group(state, &x11_surface);
        let fullscreen_output = if fullscreen || x11_surface.is_fullscreen() {
            state.resolve_fullscreen_monitor_output(&x11_surface)
        } else {
            None
        };
        X11RoleTarget::Toplevel {
            parent,
            fullscreen,
            splash,
            inherited_title,
            inherited_class,
            fullscreen_output,
        }
    };
    let role_target = if force_toplevel {
        let (fullscreen, splash) = match classified {
            WaylandWindowRole::Toplevel { fullscreen, splash } => (fullscreen, splash),
            WaylandWindowRole::Popup => (false, false),
        };
        make_toplevel(state, None, fullscreen, splash)
    } else {
        match classified {
            WaylandWindowRole::Toplevel { fullscreen, splash } => {
                let parent = resolve_toplevel_parent(state, &surface.id(), &x11_surface);
                make_toplevel(state, parent, fullscreen, splash)
            },
            WaylandWindowRole::Popup => {
                match resolve_popup_parent(state, &surface.id(), &x11_surface) {
                    Some(popup_parent) => X11RoleTarget::Popup(popup_parent),
                    None => {
                        debug!(
                            "creating xdg_toplevel for {x11_surface:?} instead of popup because parent was None"
                        );
                        make_toplevel(state, None, false, false)
                    },
                }
            },
        }
    };

    let assigned_parent_id = {
        let client_win = x11_surface.window_id();
        let (bounding_rects, input_rects) = state
            .compositor_state
            .x11_shape_mirror
            .as_ref()
            .and_then(|mirror| mirror.window_shape(client_win))
            .unwrap_or((None, None));
        let outer = state
            .outer
            .as_mut()
            .expect("Outer session verified present above.");
        let client_state = &mut outer.client_state;
        let xwayland_surface = state.surfaces.entry(surface.id()).or_default();
        if !xwayland_surface.has_client_surface() {
            xwayland_surface
                .update_local_surface(
                    surface,
                    &client_state.compositor_state,
                    &client_state.qh,
                    &mut state.surface_bimap,
                )
                .location(loc!())?;
        }

        let client_scale = state.compositor_state.xwayland_client_scale();
        let shape_input_region = x11_shape_input_region(
            bounding_rects,
            input_rects,
            f64::from(xwayland_surface.buffer_scale.max(1)) * client_scale,
        );
        let _ = xwayland_surface.sync_outer_viewport(
            client_scale,
            client_state.viewporter.as_ref(),
            &client_state.qh,
        );
        xwayland_surface
            .update_x11_surface(
                x11_surface,
                role_target,
                shape_input_region,
                bounding_rects.is_some(),
                client_state,
                state.compositor_state.decoration_behavior,
            )
            .location(loc!())?;

        if let Some(pool) = client_state.pool.as_mut() {
            if let Some(bounding_rects) = bounding_rects {
                if xwayland_surface.unmasked_buffer.is_none() {
                    if let Some(buffer) = &xwayland_surface.buffer {
                        let slot = buffer.active_buffer.slot();
                        let raw = pool.raw_data_mut(&slot);
                        xwayland_surface.unmasked_buffer =
                            RetainedBuffer::from_slice(buffer.metadata, raw);
                    } else if let Some(retained) = xwayland_surface.retained_buffer.take() {
                        xwayland_surface.unmasked_buffer = Some(retained);
                    }
                }
                if let Some(unmasked) = xwayland_surface.unmasked_buffer.take() {
                    let res =
                        xwayland_surface.update_shaped_buffer(&unmasked, bounding_rects, pool);
                    xwayland_surface.unmasked_buffer = Some(unmasked);
                    res.location(loc!())?;
                    xwayland_surface.retained_buffer = None;
                    xwayland_surface.damage = FrameDamage::Full;
                    xwayland_surface.buffer_attached = false;
                }
            } else if xwayland_surface.buffer.is_none()
                && let Some(retained) = xwayland_surface.retained_buffer.as_ref()
            {
                let buffer = XWaylandBuffer::from_slice(retained.metadata, &retained.pixels, pool)
                    .location(loc!())?;
                xwayland_surface.buffer = Some(buffer);
                xwayland_surface.retained_buffer = None;
                xwayland_surface.damage = FrameDamage::Full;
                xwayland_surface.buffer_attached = false;
            }
        }

        if xwayland_surface.has_dmabuf() {
            let _ = xwayland_surface.sync_dmabuf_shape_alpha(
                bounding_rects,
                client_state.alpha_modifier_manager.as_ref(),
                &client_state.qh,
            );
        }
        let _ = xwayland_surface.sync_outer_viewport(
            client_scale,
            client_state.viewporter.as_ref(),
            &client_state.qh,
        );
        xwayland_surface.parent_id.clone()
    };

    state.attach_outer_fractional_scale_for_surface(&surface.id());
    state.materialize_dmabuf_feedback_for_surface(&surface.id());
    state.materialize_keyboard_shortcuts_inhibitor_for_surface(&surface.id());
    state.materialize_pointer_constraint_for_surface(&surface.id());
    state.sync_toplevel_icon(&surface.id());
    state.activate_startup_id_if_present(&surface.id());
    let urgent_transition = state.surfaces.get_mut(&surface.id()).and_then(|xws| {
        let x11 = xws.x11_surface.as_ref()?;
        let is_urgent = x11.hints().is_some_and(|h| h.urgent);
        if is_urgent && !xws.was_urgent {
            xws.was_urgent = true;
            Some((x11.pid(), Some(x11.class())))
        } else {
            None
        }
    });
    if let Some((pid, app_id)) = urgent_transition {
        state.request_surface_activation(&surface.id(), pid, app_id, false);
    }

    if let Some(parent_id) = assigned_parent_id
        && parent_id != surface.id()
        && let Some(parent_xwayland_surface) = state.surfaces.get_mut(&parent_id)
    {
        debug!(
            "registering child {:?} with parent {:?}",
            surface.id(),
            &parent_id
        );
        parent_xwayland_surface.children.insert(surface.id());
    }

    // Flush any queued buffer if this surface is already configured and ready;
    // newly created toplevels and popups flush their queued buffer once the
    // host sends their initial configure in response to `set_role`'s commit.
    let (committed_initial, initial_dmabuf_id) =
        state
            .surfaces
            .get_mut(&surface.id())
            .map_or((false, None), |xwayland_surface| {
                if xwayland_surface.ready()
                    && xwayland_surface.has_pending_buffer()
                    && let Some(outer) = state.outer.as_ref()
                {
                    xwayland_surface.commit_buffer(
                        outer.client_state.syncobj_manager.as_ref(),
                        &outer.client_state.qh,
                    )
                } else {
                    (false, None)
                }
            });
    if let Some(id) = initial_dmabuf_id {
        state.dmabuf_bridge.mark_in_use(id);
    }
    if committed_initial {
        state.on_compositor_surface_committed_pointer_constraints(&surface.id());
    }

    Ok(())
}

#[instrument(skip(state), level = "debug")]
pub fn commit_inner(
    surface: &WlSurface,
    surface_data: &SurfaceData,
    state: &mut WprsState,
) -> Result<()> {
    commit_inner_impl(surface, surface_data, state).map(|_| ())
}

fn commit_inner_impl(
    surface: &WlSurface,
    surface_data: &SurfaceData,
    state: &mut WprsState,
) -> Result<bool> {
    let mut guard = surface_data.cached_state.get::<SurfaceAttributes>();
    let surface_attributes = guard.current();
    compositor_utils::cap_surface_damage(&mut surface_attributes.damage);

    let dmabuf_info = match &surface_attributes.buffer {
        Some(BufferAssignment::NewBuffer(buffer)) => {
            buffer.data::<ProxiedDmabufBufferData>().copied()
        },
        _ => None,
    };
    let has_new_buffer = matches!(
        surface_attributes.buffer,
        Some(BufferAssignment::NewBuffer(_))
    );
    let is_dmabuf = dmabuf_info.is_some();

    let xwayland_surface = state.surfaces.entry(surface.id()).or_default();
    if xwayland_surface.hidden_dummy {
        if is_dmabuf
            && let Some(BufferAssignment::NewBuffer(buf)) = surface_attributes.buffer.take()
            && buf.is_alive()
        {
            buf.release();
        }
        surface_attributes.damage.clear();
        compositor_utils::send_frames(
            surface,
            &surface_data.data_map,
            surface_attributes,
            state.compositor_state.start_time.elapsed(),
            Duration::ZERO,
        )
        .location(loc!())?;
        return Ok(is_dmabuf);
    }
    let sync_latch = state
        .syncobj_bridge
        .latch_commit(&surface.id(), has_new_buffer, is_dmabuf);
    if matches!(sync_latch, SyncobjCommitLatch::ProtocolError) {
        if is_dmabuf {
            let _ = surface_attributes.buffer.take();
        }
        return Ok(is_dmabuf);
    }
    let xwayland_surface = state.surfaces.entry(surface.id()).or_default();
    let (bounding_rects, input_rects) = xwayland_surface
        .x11_surface
        .as_ref()
        .and_then(|x11| {
            state
                .compositor_state
                .x11_shape_mirror
                .as_ref()?
                .window_shape(x11.window_id())
        })
        .unwrap_or((None, None));

    let client_transform: SctkTransform =
        SerTransform::from_smithay(surface_attributes.buffer_transform).into_sctk();
    let client_scale = state.compositor_state.xwayland_client_scale();
    let committed_vp = xwayland_surface.pending_viewport;
    xwayland_surface.committed_viewport = committed_vp;
    let buffer_scale = surface_attributes.buffer_scale.max(1);
    xwayland_surface.sync_buffer_scale_and_transform(buffer_scale, client_transform);

    xwayland_surface.inner_input_region = surface_attributes
        .input_region
        .as_ref()
        .map(SerRegion::from_smithay);
    xwayland_surface.inner_opaque_region = surface_attributes
        .opaque_region
        .as_ref()
        .map(SerRegion::from_smithay);
    let shape_input_region = x11_shape_input_region(
        bounding_rects,
        input_rects,
        f64::from(xwayland_surface.buffer_scale.max(1)) * client_scale,
    );
    let outer_compositor_state = state
        .outer
        .as_ref()
        .map(|outer| outer.client_state.compositor_state.as_ref());
    xwayland_surface
        .sync_effective_regions(
            shape_input_region,
            bounding_rects.is_some(),
            outer_compositor_state,
        )
        .location(loc!())?;

    if !committed_vp.is_empty() {
        let dims_to_check = match &surface_attributes.buffer {
            Some(BufferAssignment::NewBuffer(buffer)) => dmabuf_info
                .filter(|d| d.id != 0)
                .map(|d| (d.width, d.height))
                .or_else(|| {
                    (!is_dmabuf)
                        .then(|| {
                            compositor_utils::with_buffer_contents(buffer, |_, spec| {
                                (spec.width, spec.height)
                            })
                            .ok()
                        })
                        .flatten()
                }),
            Some(BufferAssignment::Removed) => None,
            None => xwayland_surface.active_buffer_dims().or_else(|| {
                xwayland_surface
                    .retained_buffer
                    .as_ref()
                    .map(|b| (b.metadata.width, b.metadata.height))
            }),
        };
        if let Some((bw, bh)) = dims_to_check
            && !state.validate_inner_viewport_commit(
                &surface.id(),
                &committed_vp,
                bw,
                bh,
                buffer_scale,
                client_transform,
            )
        {
            if is_dmabuf {
                let _ = surface_attributes.buffer.take();
            }
            return Ok(is_dmabuf);
        }
    }
    let has_outer_viewporter = state
        .outer
        .as_ref()
        .is_some_and(|o| o.client_state.viewporter.is_some());
    let looked_up_outer_dmabuf =
        dmabuf_info.and_then(|info| state.dmabuf_bridge.lookup_outer_buffer(info.id));
    let xwayland_surface = state.surfaces.entry(surface.id()).or_default();

    debug!("buffer assignment: {:?}", &surface_attributes.buffer);

    let Some(outer) = state.outer.as_mut() else {
        if is_dmabuf {
            surface_attributes.damage.clear();
            xwayland_surface.retained_buffer = None;
            xwayland_surface.unmasked_buffer = None;
            xwayland_surface.discard_pending_dmabuf();
            xwayland_surface.current_dmabuf = None;
            if let Some(BufferAssignment::NewBuffer(buf)) = surface_attributes.buffer.take()
                && buf.is_alive()
            {
                buf.release();
            }
        } else {
            match &surface_attributes.buffer {
                Some(BufferAssignment::NewBuffer(buffer)) => {
                    compositor_utils::with_buffer_contents(buffer, |data, spec| -> Result<()> {
                        let damage = compositor_utils::damage_to_buffer_rects(
                            &surface_attributes.damage,
                            surface_attributes.buffer_scale,
                            surface_attributes.buffer_transform.into(),
                            None,
                            Some((spec.width, spec.height)),
                        );
                        if let Some(bounding_rects) = bounding_rects {
                            xwayland_surface
                                .update_unmasked_buffer(&spec, data, &damage)
                                .location(loc!())?;
                            if let Some(unmasked) = &xwayland_surface.unmasked_buffer {
                                xwayland_surface.retained_buffer =
                                    masked_retained_buffer(unmasked, bounding_rects);
                            }
                        } else {
                            xwayland_surface.unmasked_buffer = None;
                            xwayland_surface
                                .update_retained_buffer(&spec, data, &damage)
                                .location(loc!())?;
                        }
                        Ok(())
                    })
                    .location(loc!())?
                    .location(loc!())?;
                    surface_attributes.damage.clear();
                },
                Some(BufferAssignment::Removed) => {
                    surface_attributes.damage.clear();
                    xwayland_surface.retained_buffer = None;
                    xwayland_surface.unmasked_buffer = None;
                },
                None => {},
            }
        }

        // Fire frame callbacks immediately while detached so X11 applications
        // do not stall waiting on an absent outer compositor.
        compositor_utils::send_frames(
            surface,
            &surface_data.data_map,
            surface_attributes,
            state.compositor_state.start_time.elapsed(),
            Duration::ZERO,
        )
        .location(loc!())?;
        return Ok(is_dmabuf);
    };

    if let Some(info) = dmabuf_info {
        let Some(BufferAssignment::NewBuffer(inner_buf)) = surface_attributes.buffer.take() else {
            unreachable!("Verified NewBuffer above.");
        };
        xwayland_surface.buffer = None;
        xwayland_surface.retained_buffer = None;
        xwayland_surface.unmasked_buffer = None;
        xwayland_surface.pending_frame_commit = false;
        let sync_points = match sync_latch {
            SyncobjCommitLatch::None => Some(None),
            SyncobjCommitLatch::Ready(points) if outer.client_state.syncobj_manager.is_some() => {
                Some(Some(points))
            },
            SyncobjCommitLatch::Ready(_)
            | SyncobjCommitLatch::StaleOuter
            | SyncobjCommitLatch::ProtocolError => None,
        };
        if let (Some(outer_buf), Some(sync)) = (looked_up_outer_dmabuf, sync_points) {
            let (eff_vp, _) = compute_effective_outer_viewport(
                &committed_vp,
                Some((info.width, info.height)),
                buffer_scale,
                client_transform,
                client_scale,
                has_outer_viewporter,
            );
            let dmg_vp = effective_viewport_for_damage(eff_vp.as_ref());
            let dmg_scale = if dmg_vp.is_some() { 1 } else { buffer_scale };
            let damage = compositor_utils::damage_to_buffer_rects(
                &surface_attributes.damage,
                dmg_scale,
                surface_attributes.buffer_transform.into(),
                dmg_vp.as_ref(),
                Some((info.width, info.height)),
            );
            surface_attributes.damage.clear();
            xwayland_surface.damage.merge_commit(Some(damage), true);
            xwayland_surface.discard_pending_dmabuf();
            xwayland_surface.pending_dmabuf = Some(StagedDmabuf {
                id: info.id,
                width: info.width,
                height: info.height,
                outer: outer_buf,
                inner: inner_buf,
                sync,
            });
            xwayland_surface.buffer_attached = false;
            let _ = xwayland_surface.sync_dmabuf_shape_alpha(
                bounding_rects,
                outer.client_state.alpha_modifier_manager.as_ref(),
                &outer.client_state.qh,
            );
        } else {
            surface_attributes.damage.clear();
            xwayland_surface.discard_pending_dmabuf();
            if inner_buf.is_alive() {
                inner_buf.release();
            }
        }
    } else {
        match &surface_attributes.buffer {
            Some(BufferAssignment::NewBuffer(buffer)) => {
                xwayland_surface.discard_pending_dmabuf();
                xwayland_surface.current_dmabuf = None;
                xwayland_surface.outer_syncobj_surface = None;
                let _ = xwayland_surface.sync_dmabuf_shape_alpha(
                    None,
                    outer.client_state.alpha_modifier_manager.as_ref(),
                    &outer.client_state.qh,
                );
                let is_cursor = matches!(xwayland_surface.role, Some(Role::Cursor));
                let is_ready = xwayland_surface.ready();
                let damage =
                    compositor_utils::with_buffer_contents(buffer, |data, spec| -> Result<_> {
                        let (eff_vp, _) = compute_effective_outer_viewport(
                            &committed_vp,
                            Some((spec.width, spec.height)),
                            buffer_scale,
                            client_transform,
                            client_scale,
                            has_outer_viewporter,
                        );
                        let dmg_vp = effective_viewport_for_damage(eff_vp.as_ref());
                        let dmg_scale = if dmg_vp.is_some() { 1 } else { buffer_scale };
                        let damage = compositor_utils::damage_to_buffer_rects(
                            &surface_attributes.damage,
                            dmg_scale,
                            surface_attributes.buffer_transform.into(),
                            dmg_vp.as_ref(),
                            Some((spec.width, spec.height)),
                        );
                        let pool = outer.client_state.pool.as_mut().location(loc!())?;
                        let defer_to_retained = is_ready
                            && !is_cursor
                            && (xwayland_surface.frame_callback_pending
                                || xwayland_surface
                                    .buffer
                                    .as_ref()
                                    .is_some_and(|b| !b.has_free_slot(pool)));
                        if defer_to_retained {
                            if bounding_rects.is_some() {
                                xwayland_surface
                                    .update_unmasked_buffer(&spec, data, &damage)
                                    .location(loc!())?;
                                xwayland_surface.retained_buffer = None;
                            } else {
                                xwayland_surface.unmasked_buffer = None;
                                xwayland_surface
                                    .update_retained_buffer(&spec, data, &damage)
                                    .location(loc!())?;
                            }
                            xwayland_surface.pending_frame_commit = true;
                        } else if let Some(bounding_rects) = bounding_rects {
                            xwayland_surface
                                .update_unmasked_buffer(&spec, data, &damage)
                                .location(loc!())?;
                            if let Some(unmasked) = xwayland_surface.unmasked_buffer.take() {
                                let res = xwayland_surface.update_shaped_buffer(
                                    &unmasked,
                                    bounding_rects,
                                    pool,
                                );
                                xwayland_surface.unmasked_buffer = Some(unmasked);
                                res?;
                            }
                            xwayland_surface.pending_frame_commit = false;
                        } else {
                            xwayland_surface.unmasked_buffer = None;
                            xwayland_surface.update_buffer(&spec, data, &damage, pool)?;
                            xwayland_surface.pending_frame_commit = false;
                        }
                        Ok(damage)
                    })
                    .location(loc!())?
                    .location(loc!())?;

                // Clear `surface_attributes.damage` only after the fallible buffer
                // update succeeds so a failed commit leaves its damage queued.
                surface_attributes.damage.clear();
                xwayland_surface.damage.merge_commit(Some(damage), true);
                xwayland_surface.buffer_attached = false;
            },
            Some(BufferAssignment::Removed) => {
                surface_attributes.damage.clear();
                xwayland_surface.buffer = None;
                xwayland_surface.retained_buffer = None;
                xwayland_surface.unmasked_buffer = None;
                xwayland_surface.discard_pending_dmabuf();
                xwayland_surface.current_dmabuf = None;
                let _ = xwayland_surface.sync_dmabuf_shape_alpha(
                    None,
                    outer.client_state.alpha_modifier_manager.as_ref(),
                    &outer.client_state.qh,
                );
                xwayland_surface.buffer_attached = false;
                xwayland_surface.frame_callback_pending = false;
                xwayland_surface.pending_frame_commit = false;
                xwayland_surface.damage = FrameDamage::Empty;
                if xwayland_surface.has_client_surface() {
                    xwayland_surface.wl_surface().attach(None, 0, 0);
                }
            },
            // Retain `surface_attributes.damage` across bufferless commits (bounded
            // by `cap_surface_damage`) until the next `NewBuffer` or `Removed` commit.
            None => {},
        }
    }

    if let Some(Role::XdgToplevel(toplevel)) = &mut xwayland_surface.role
        && toplevel.configured
        && !xwayland_surface.pending_frame_commit
        && let Some(frame) = toplevel.window_frame.as_mut()
        && !frame.is_hidden()
        && frame.is_dirty()
    {
        frame.draw();
    }

    let mut outer_committed = false;
    let mut attached_dmabuf_id = None;
    if xwayland_surface.ready() {
        if xwayland_surface.pending_frame_commit {
            if !xwayland_surface.frame_callback_pending {
                xwayland_surface.request_frame(&outer.client_state.qh);
                xwayland_surface.commit();
                outer_committed = true;
            }
        } else {
            let _ = xwayland_surface.sync_outer_viewport(
                client_scale,
                outer.client_state.viewporter.as_ref(),
                &outer.client_state.qh,
            );
            if !matches!(xwayland_surface.role, Some(Role::Cursor)) {
                xwayland_surface.request_frame(&outer.client_state.qh);
            }
            attached_dmabuf_id = xwayland_surface.try_draw_buffer(
                outer.client_state.syncobj_manager.as_ref(),
                &outer.client_state.qh,
            );
            xwayland_surface.commit();
            outer_committed = true;
        }
    }

    let send_immediate_frames = xwayland_surface.x11_surface.is_none()
        || matches!(xwayland_surface.role, Some(Role::Cursor));
    if let Some(id) = attached_dmabuf_id {
        state.dmabuf_bridge.mark_in_use(id);
    }
    if send_immediate_frames {
        compositor_utils::send_frames(
            surface,
            &surface_data.data_map,
            surface_attributes,
            state.compositor_state.start_time.elapsed(),
            Duration::ZERO,
        )
        .location(loc!())?;
    }
    if outer_committed {
        state.on_compositor_surface_committed_pointer_constraints(&surface.id());
    }
    Ok(is_dmabuf)
}

impl ShmHandler for WprsState {
    fn shm_state(&self) -> &ShmState {
        &self.compositor_state.shm_state
    }
}

impl WprsState {
    fn resolve_xfixes_cursor_name(&self) -> Option<String> {
        #[cfg(test)]
        if let Some(name) = &self.compositor_state.test_cursor_name_override {
            return Some(name.clone());
        }
        self.compositor_state
            .x11_aux
            .as_ref()
            .and_then(X11AuxConnection::query_cursor_name)
    }

    /// Materializes or updates the outer `wl_surface` backing an inner cursor
    /// `wl_surface` (shared by `wl_pointer.set_cursor` and tablet tool
    /// `set_cursor`), returning the outer `wl_surface` when connected.
    pub(crate) fn ensure_outer_cursor_surface(
        &mut self,
        surface: &WlSurface,
    ) -> Option<ClientWlSurface> {
        let (buffer_scale, buffer_transform) = compositor::with_states(surface, |surface_data| {
            let mut guard = surface_data.cached_state.get::<SurfaceAttributes>();
            let attrs = guard.current();
            (
                attrs.buffer_scale,
                SerTransform::from_smithay(attrs.buffer_transform).into_sctk(),
            )
        });
        let client_state = &mut self.outer.as_mut()?.client_state;
        let xwayland_surface = self.surfaces.entry(surface.id()).or_default();
        if !xwayland_surface.has_client_surface()
            && let Err(err) = xwayland_surface.update_local_surface(
                surface,
                &client_state.compositor_state,
                &client_state.qh,
                &mut self.surface_bimap,
            )
        {
            warn!("Failed to create outer cursor surface: {err:#}");
            return None;
        }
        xwayland_surface.role = Some(Role::Cursor);
        xwayland_surface.sync_buffer_scale_and_transform(buffer_scale, buffer_transform);
        if xwayland_surface.buffer.is_none()
            && let Some(retained) = xwayland_surface.retained_buffer.as_ref()
            && let Some(pool) = client_state.pool.as_mut()
            && let Ok(buffer) =
                XWaylandBuffer::from_slice(retained.metadata, &retained.pixels, pool)
        {
            xwayland_surface.buffer = Some(buffer);
            xwayland_surface.retained_buffer = None;
            xwayland_surface.damage = FrameDamage::Full;
            xwayland_surface.buffer_attached = false;
        }
        let client_scale = self.compositor_state.xwayland_client_scale();
        let _ = xwayland_surface.sync_outer_viewport(
            client_scale,
            client_state.viewporter.as_ref(),
            &client_state.qh,
        );
        let mut attached_dmabuf_id = None;
        if xwayland_surface.has_pending_buffer() {
            attached_dmabuf_id = xwayland_surface
                .try_draw_buffer(client_state.syncobj_manager.as_ref(), &client_state.qh);
            xwayland_surface.commit();
        }
        let outer_wl_surface = xwayland_surface.wl_surface().clone();
        if let Some(id) = attached_dmabuf_id {
            self.dmabuf_bridge.mark_in_use(id);
        }
        self.materialize_dmabuf_feedback_for_surface(&surface.id());
        Some(outer_wl_surface)
    }
}

impl SeatHandler for WprsState {
    type KeyboardFocus = X11Surface;
    type PointerFocus = XWaylandPointerFocus;
    type TouchFocus = XWaylandPointerFocus;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.compositor_state.seat_state
    }

    #[instrument(skip(self, _seat), level = "debug")]
    fn cursor_image(&mut self, _seat: &Seat<Self>, image: CursorImageStatus) {
        let Some(selected_pointer_id) = self.client_state().and_then(|cs| {
            cs.entered_outer_pointer
                .as_ref()
                .map(|(id, _)| id.clone())
                .filter(|id| {
                    cs.seat_objects
                        .iter()
                        .filter_map(|s| s.pointer.as_ref())
                        .any(|p| &p.pointer().id() == id && p.pointer().is_alive())
                })
                .or_else(|| {
                    cs.seat_objects
                        .last()
                        .and_then(|seat| seat.pointer.as_ref())
                        .map(|p| p.pointer().id())
                })
        }) else {
            return;
        };

        match image {
            CursorImageStatus::Hidden => {
                if let Some(cs) = self.client_state()
                    && let Some(themed_pointer) = cs
                        .seat_objects
                        .iter()
                        .filter_map(|s| s.pointer.as_ref())
                        .find(|p| p.pointer().id() == selected_pointer_id)
                {
                    themed_pointer.hide_cursor().log_and_ignore(loc!());
                }
            },
            CursorImageStatus::Surface(surface) => {
                let shape_request = self.client_state().and_then(|cs| {
                    let serial = cs.last_enter_serial;
                    if serial == 0 {
                        return None;
                    }
                    let version = cs.cursor_shape_devices.get(&selected_pointer_id)?.version();
                    let name = self.resolve_xfixes_cursor_name()?;
                    let shape = xcursor_name_to_wp_shape(&name, version)?;
                    Some((serial, shape))
                });
                if let Some((serial, shape)) = shape_request
                    && let Some(cs) = self.client_state()
                    && let Some(device) = cs.cursor_shape_devices.get(&selected_pointer_id)
                {
                    device.set_shape(serial, shape);
                    let _ = cs.conn.flush();
                    return;
                }
                let hotspot = compositor::with_states(&surface, |surface_data| {
                    surface_data
                        .data_map
                        .get::<CursorImageSurfaceData>()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .hotspot
                });
                let Some(outer_surface) = self.ensure_outer_cursor_surface(&surface) else {
                    return;
                };
                if let Some(cs) = self.client_state()
                    && let Some(themed_pointer) = cs
                        .seat_objects
                        .iter()
                        .filter_map(|s| s.pointer.as_ref())
                        .find(|p| p.pointer().id() == selected_pointer_id)
                {
                    themed_pointer.pointer().set_cursor(
                        cs.last_enter_serial,
                        Some(&outer_surface),
                        hotspot.x,
                        hotspot.y,
                    );
                }
            },
            CursorImageStatus::Named(name) => {
                if let Some(cs) = self.client_state() {
                    if cs.last_enter_serial != 0
                        && let Some(device) = cs.cursor_shape_devices.get(&selected_pointer_id)
                    {
                        device.set_shape(
                            cs.last_enter_serial,
                            cursor_icon_to_wp_shape(name, device.version()),
                        );
                        let _ = cs.conn.flush();
                        return;
                    }
                    if let Some(themed_pointer) = cs
                        .seat_objects
                        .iter()
                        .filter_map(|s| s.pointer.as_ref())
                        .find(|p| p.pointer().id() == selected_pointer_id)
                    {
                        themed_pointer
                            .set_cursor(&cs.conn, name)
                            .log_and_ignore(loc!());
                    }
                }
            },
        }
    }
}

impl PointerConstraintsHandler for WprsState {}

impl OutputHandler for WprsState {}

smithay::delegate_dispatch2!(WprsState);

#[cfg(test)]
#[path = "compositor_tests.rs"]
mod tests;
