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
use std::collections::VecDeque;
use std::ffi::OsStr;
use std::os::fd::OwnedFd;
use std::path::Path;
use std::time::Duration;
use std::time::Instant;

use bimap::BiMap;
use calloop::LoopSignal;
use calloop::PostAction;
use calloop::RegistrationToken;
#[cfg(feature = "dbus")]
use calloop::channel::Event as ChannelEvent;
use calloop::timer::TimeoutAction;
use calloop::timer::Timer;
use smithay::backend::input::InputTime;
use smithay::backend::input::KeyState as SmithayKeyState;
use smithay::input::keyboard::FilterResult;
use smithay::input::keyboard::KeysymHandle;
use smithay::input::keyboard::ModifiersState;
use smithay::output::Output;
use smithay::reexports::calloop::LoopHandle;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId as CompositorObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as CompositorWlSurface;
use smithay::utils::IsAlive;
use smithay::utils::Logical;
use smithay::utils::Rectangle;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::xwayland::X11Surface;
use smithay::xwayland::xwm::MwmHints;
use smithay::xwayland::xwm::PrimaryOutputError;
use smithay::xwayland::xwm::WmInputModel;
use smithay::xwayland::xwm::WmWindowType;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::Surface;
use smithay_client_toolkit::compositor::SurfaceData;
use smithay_client_toolkit::output::OutputData;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as ClientObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as SctkTransform;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput as ClientWlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
use smithay_client_toolkit::shell::WaylandSurface;
use tracing::Span;
use x11rb::protocol::xproto::Rectangle as X11Rectangle;

use crate::args;
use crate::client_utils::FrameDamage;
use crate::client_utils::HostRegistryTeardown;
use crate::compositor_utils;
use crate::pipe_pump::BoundedReadOutcome;
use crate::pipe_pump::PipePump;
use crate::pipe_pump::PipePumpHost;
use crate::prelude::*;
use crate::systemd::SystemdNotifier;
use crate::types::DialogHint;
use crate::types::IntoSmithay;
use crate::types::KeyState;
use crate::types::RawModifiers as SerRawModifiers;
use crate::types::Region;
use crate::types::TransferId;

pub mod client;
pub mod compositor;
pub mod decoration;
pub(crate) mod dmabuf;
pub mod dnd;
#[cfg(test)]
#[path = "fixes_tests.rs"]
mod fixes_tests;
pub(crate) mod input_proxies;
pub(crate) mod keyboard_grab;
#[cfg(all(test, not(miri)))]
pub(crate) mod proxy_test_harness;
pub mod reconnect;
pub(crate) mod scaling;
pub(crate) mod shape;
pub(crate) mod tablet;
#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
pub(crate) mod window_extras;
pub mod wmname;
pub(crate) mod xsettings;
pub mod xwayland;

use client::Role;
use client::XWaylandBuffer;
use client::XWaylandXdgPopup;
use client::XWaylandXdgToplevel;
use client::XwaylandClientState;
use compositor::DecorationBehavior;
use compositor::WprsCompositorState;
use compositor::X11RoleTarget;
use compositor::XauthorityFile;
use compositor::XwaylandOptions;
use decoration::effective_mwm_decorations;
use decoration::effective_mwm_functions;
use dmabuf::CurrentDmabuf;
use dmabuf::DmabufBridge;
use dmabuf::DmabufShapeAction;
use dmabuf::OuterSyncobjManager;
use dmabuf::OuterSyncobjSurface;
use dmabuf::StagedDmabuf;
use dmabuf::SyncobjBridge;
use dmabuf::classify_dmabuf_shape;
use input_proxies::PointerConstraintsBridge;
use input_proxies::RelativePointerBridge;
use keyboard_grab::OuterKeyboardShortcutsInhibitor;
use keyboard_grab::XWaylandKeyboardGrabBridge;
use reconnect::OuterReconnectDriver;
use reconnect::RetainedBuffer;
use scaling::InnerViewportState;
use scaling::OuterFractionalScale;
use scaling::OuterViewport;
use scaling::OuterViewporter;
use scaling::ViewportBridge;
use scaling::compute_effective_outer_viewport;
use scaling::is_identity_scale;
use scaling::normalize_client_scale;
use shape::X11ShapeMirror;
use shape::masked_retained_buffer;
use shape::x11_shape_input_region;
use tablet::TabletBridge;
use window_extras::OuterAlphaModifierSurface;
use window_extras::sync_surface_alpha_modifier;
use wmname::X11AuxConnection;
#[cfg(any(feature = "dbus", test))]
use xsettings::PortalFontSettings;
#[cfg(feature = "dbus")]
use xsettings::PortalSettingsWatcher;
use xsettings::XSettingsPublisher;
use xsettings::XftSettings;

/// Maximum UTF-8 byte length forwarded for X11 window titles and `WM_CLASS`
/// `app_id` strings over the outer Wayland socket (well under `wayland-backend`'s
/// 4096-byte message buffer limit).
pub(crate) const MAX_WAYLAND_METADATA_BYTES: usize = 2048;

/// Maximum Unicode scalar value count rendered in an `AdwaitaFrame` titlebar
/// (including the trailing ellipsis when truncated).
pub(crate) const MAX_FRAME_TITLE_CHARS: usize = 256;

/// Maximum UTF-8 byte length of a single forwarded MIME type (per RFC 6838).
pub(crate) const MAX_WAYLAND_MIME_BYTES: usize = 256;

/// Maximum number of MIME types forwarded in a single selection or DnD offer.
pub(crate) const MAX_WAYLAND_MIME_COUNT: usize = 256;

/// Maximum payload size (16 MiB) transcoded between X11 `STRING` (ISO-8859-1)
/// and Wayland `text/plain;charset=utf-8`.
const MAX_TRANSCODED_SELECTION_BYTES: usize = 16 * 1024 * 1024;

/// Sanitizes an untrusted X11 string (`_NET_WM_NAME`, `WM_NAME`, `WM_CLASS`)
/// before sending it over Wayland: truncates at the first interior NUL byte,
/// strips control characters, and caps UTF-8 byte length at `max_bytes` on a
/// valid char boundary.
pub(crate) fn sanitize_wayland_string(raw: &str, max_bytes: usize) -> String {
    let before_nul = raw.split('\0').next().unwrap_or("");
    let mut out = String::new();
    for ch in before_nul.chars() {
        if ch.is_control() {
            continue;
        }
        let ch_len = ch.len_utf8();
        if out.len().saturating_add(ch_len) > max_bytes {
            break;
        }
        out.push(ch);
    }
    out
}

/// Sanitizes and truncates an X11 window title for `AdwaitaFrame::set_title`
/// to at most [`MAX_FRAME_TITLE_CHARS`] Unicode scalar values (appending `'…'`
/// when truncated) so huge titles cannot allocate unbounded title pixmaps.
pub(crate) fn truncate_frame_title(raw: &str) -> String {
    let sanitized = sanitize_wayland_string(raw, MAX_WAYLAND_METADATA_BYTES);
    let mut chars = sanitized.chars();
    let mut out = String::new();
    for _ in 0..MAX_FRAME_TITLE_CHARS {
        let Some(ch) = chars.next() else {
            return sanitized;
        };
        out.push(ch);
    }
    if chars.next().is_none() {
        return out;
    }
    out.pop();
    out.push('…');
    out
}

/// Validates a single MIME type or X11 selection target before sending it over
/// Wayland, rejecting empty strings, NUL bytes, control characters, whitespace,
/// entries longer than [`MAX_WAYLAND_MIME_BYTES`], and internal X11 control
/// atoms (`MULTIPLE`, `SAVE_TARGETS`).
pub(crate) fn sanitize_wayland_mime(raw: &str) -> Option<String> {
    if raw.is_empty()
        || raw.len() > MAX_WAYLAND_MIME_BYTES
        || matches!(raw, "MULTIPLE" | "SAVE_TARGETS")
        || raw
            .chars()
            .any(|c| c == '\0' || c.is_control() || c.is_whitespace())
    {
        return None;
    }
    Some(raw.to_string())
}

/// Sanitizes, deduplicates, and caps a list of MIME types to
/// [`MAX_WAYLAND_MIME_COUNT`].
pub(crate) fn sanitize_wayland_mimes<'a>(mimes: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for mime in mimes {
        if out.len() >= MAX_WAYLAND_MIME_COUNT {
            break;
        }
        if let Some(clean) = sanitize_wayland_mime(mime)
            && seen.insert(clean.clone())
        {
            out.push(clean);
        }
    }
    out
}

/// Transcodes UTF-8 bytes to ISO-8859-1 (X11 `STRING`), mapping invalid UTF-8
/// sequences and code points outside `U+0000..=U+00FF` to `'?'`.
pub(crate) fn utf8_to_latin1(bytes: &[u8]) -> Vec<u8> {
    let text = String::from_utf8_lossy(bytes);
    text.chars()
        .map(|ch| {
            if ch == '\u{FFFD}' {
                b'?'
            } else {
                u8::try_from(ch as u32).unwrap_or(b'?')
            }
        })
        .collect()
}

/// Transcodes ISO-8859-1 bytes (X11 `STRING`) to UTF-8.
pub(crate) fn latin1_to_utf8(bytes: &[u8]) -> Vec<u8> {
    let mut out = String::with_capacity(bytes.len());
    for &byte in bytes {
        out.push(char::from(byte));
    }
    out.into_bytes()
}

/// Computes the surface-local logical dimensions of a buffer of `(width, height)`
/// pixels under `buffer_scale` and `buffer_transform`.
pub(crate) fn logical_buffer_size(
    width: i32,
    height: i32,
    buffer_scale: i32,
    buffer_transform: SctkTransform,
) -> (i32, i32) {
    let scale = buffer_scale.max(1);
    let (tw, th) = match buffer_transform {
        SctkTransform::_90
        | SctkTransform::_270
        | SctkTransform::Flipped90
        | SctkTransform::Flipped270 => (height, width),
        _ => (width, height),
    };
    (tw / scale, th / scale)
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum WaylandWindowRole {
    Toplevel { fullscreen: bool, splash: bool },
    Popup,
}

#[derive(Debug, Clone)]
pub(crate) struct X11RoleHints<'a> {
    pub(crate) window_type: Option<WmWindowType>,
    pub(crate) is_override_redirect: bool,
    pub(crate) has_transient_for: bool,
    pub(crate) motif_hints: &'a MwmHints,
    pub(crate) forced_size: bool,
    pub(crate) accepts_input: bool,
    pub(crate) wm_class: &'a str,
    pub(crate) dims: (i32, i32),
    pub(crate) output_sizes: &'a [(i32, i32)],
}

/// Returns the X11 root-coordinate geometry of `surface`.
///
/// Smithay's `X11Surface::geometry()` returns surface-local `(0, 0)` minus
/// `_GTK_FRAME_EXTENTS`, so every root-coordinate lookup must read
/// `last_configure()` instead.
pub(crate) fn x11_root_geometry(surface: &X11Surface) -> Rectangle<i32, Logical> {
    surface.last_configure()
}

/// Computes the global X11 output scale from connected `wl_output` scales
/// (maximum valid scale, defaulting to `1.0`) rather than transient per-surface
/// output entry so dragging a window across mixed-DPI outputs does not flap DPI.
pub(crate) fn global_output_scale(scales: impl IntoIterator<Item = f64>) -> f64 {
    scales
        .into_iter()
        .filter(|s| s.is_finite() && *s >= 0.25)
        .map(|s| s.min(8.0))
        .fold(None, |acc: Option<f64>, s| {
            Some(acc.map_or(s, |cur| cur.max(s)))
        })
        .unwrap_or(1.0)
}

/// Rounds a floating-point coordinate half-away-from-zero into `i32` (avoiding
/// truncating off-by-one coordinates on fractional scales such as 1.25x).
pub(crate) fn round_to_i32_half_up(value: f64) -> i32 {
    if !value.is_finite() {
        return 0;
    }
    value
        .round()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
}

/// Computes the effective Xft DPI for `output_scale` and `text_scaling_factor`.
pub(crate) fn xft_dpi_for_scale(output_scale: f64, text_scaling_factor: f64) -> f64 {
    let scale = if output_scale.is_finite() {
        output_scale.clamp(0.25, 8.0)
    } else {
        1.0
    };
    let text_scale = if text_scaling_factor.is_finite() {
        text_scaling_factor.clamp(0.25, 4.0)
    } else {
        1.0
    };
    96.0 * scale * text_scale
}

/// Formats `dpi` for `RESOURCE_MANAGER` (`Xft.dpi`), emitting an integer when
/// within `1e-3` of a whole number (for example `96`, `120`, `144`, `192`).
pub(crate) fn format_xft_dpi(dpi: f64) -> String {
    let rounded = round_to_i32_half_up(dpi);
    if dpi.is_finite() && rounded > 0 && (dpi - f64::from(rounded)).abs() < 1e-3 {
        format!("{rounded}")
    } else if dpi.is_finite() && dpi > 0.0 {
        format!("{dpi:.2}")
    } else {
        "96".to_string()
    }
}

/// Returns `true` for 1x1 invisible dummy X11 windows (such as Wine's hidden
/// opacity-0 or empty-shaped helper windows) that should stay tracked in X11
/// without materializing an outer Wayland surface or role.
pub(crate) fn is_hidden_dummy_x11_window(
    dims: (i32, i32),
    opacity: Option<u32>,
    has_empty_bounding_shape: bool,
) -> bool {
    dims == (1, 1) && (opacity == Some(0) || has_empty_bounding_shape)
}

/// Selects the target inner output ID for an EWMH `_NET_WM_FULLSCREEN_MONITORS`
/// `[top, bottom, left, right]` quadruple given deterministically sorted output
/// IDs.
pub(crate) fn select_fullscreen_monitor_output_id(
    monitors: [u32; 4],
    sorted_output_ids: &[u32],
) -> Option<u32> {
    sorted_output_ids.get(monitors[0] as usize).copied()
}

/// Classifies an X11 window into its target Wayland shell role.
pub(crate) fn classify_wayland_window_type(hints: &X11RoleHints<'_>) -> WaylandWindowRole {
    if hints.window_type == Some(WmWindowType::Splash) && !hints.is_override_redirect {
        return WaylandWindowRole::Toplevel {
            fullscreen: false,
            splash: true,
        };
    }

    let motif_functions_empty = hints.motif_hints.functions.is_some()
        && effective_mwm_functions(hints.motif_hints.functions).is_empty();
    let motif_no_decor = hints.motif_hints.decorations.is_some()
        && effective_mwm_decorations(hints.motif_hints.decorations).is_empty();
    let is_yabridge = matches!(hints.wm_class, "yabridge-host.exe" | "yabridge-host.exe.so");
    let is_explicit_popup = matches!(
        hints.window_type,
        Some(
            WmWindowType::Combo
                | WmWindowType::Dnd
                | WmWindowType::DropdownMenu
                | WmWindowType::Menu
                | WmWindowType::Notification
                | WmWindowType::PopupMenu
                | WmWindowType::Toolbar
                | WmWindowType::Tooltip,
        )
    );
    let is_transient_tool_popup = matches!(
        hints.window_type,
        Some(WmWindowType::Dialog | WmWindowType::Utility)
    ) && hints.has_transient_for
        && motif_no_decor
        && (hints.forced_size || !hints.accepts_input);

    if hints.is_override_redirect
        || is_explicit_popup
        || motif_functions_empty
        || is_yabridge
        || is_transient_tool_popup
    {
        let is_passive_popup = matches!(
            hints.window_type,
            Some(WmWindowType::Dnd | WmWindowType::Tooltip | WmWindowType::Notification)
        );
        let matches_output_size = hints.dims.0 > 0
            && hints.dims.1 > 0
            && hints
                .output_sizes
                .iter()
                .any(|&(w, h)| w > 0 && h > 0 && (w, h) == hints.dims);
        if !is_passive_popup && matches_output_size {
            return WaylandWindowRole::Toplevel {
                fullscreen: true,
                splash: false,
            };
        }
        return WaylandWindowRole::Popup;
    }

    WaylandWindowRole::Toplevel {
        fullscreen: false,
        splash: false,
    }
}

pub(crate) fn classify_x11_surface_role(
    x11_surface: &X11Surface,
    output_sizes: &[(i32, i32)],
) -> WaylandWindowRole {
    let motif_hints = x11_surface.motif_hints();
    let wm_class = x11_surface.class();
    let size = x11_root_geometry(x11_surface).size;
    let forced_size = x11_surface
        .min_size()
        .zip(x11_surface.max_size())
        .is_some_and(|(min, max)| min.w > 0 && min.h > 0 && min == max);
    let has_transient_for = x11_surface
        .is_transient_for()
        .is_some_and(|parent| parent != x11_surface.window_id());
    classify_wayland_window_type(&X11RoleHints {
        window_type: x11_surface.window_type(),
        is_override_redirect: x11_surface.is_override_redirect(),
        has_transient_for,
        motif_hints: &motif_hints,
        forced_size,
        accepts_input: x11_surface.input_model() != WmInputModel::None,
        wm_class: &wm_class,
        dims: (size.w, size.h),
        output_sizes,
    })
}

/// Classifies the `xdg_dialog_v1` hint for a managed X11 toplevel window.
///
/// `_NET_WM_STATE_MODAL` maps to [`DialogHint::Modal`]. `_NET_WM_WINDOW_TYPE_DIALOG`
/// and untyped windows with `WM_TRANSIENT_FOR` (treated as dialogs per EWMH)
/// map to [`DialogHint::Dialog`]. All other toplevels map to
/// [`DialogHint::None`].
pub(crate) fn classify_dialog_hint(
    window_type: Option<WmWindowType>,
    has_transient_for: bool,
    is_modal: bool,
) -> DialogHint {
    if is_modal {
        DialogHint::Modal
    } else if window_type == Some(WmWindowType::Dialog)
        || (window_type.is_none() && has_transient_for)
    {
        DialogHint::Dialog
    } else {
        DialogHint::None
    }
}

pub(crate) fn x11_surface_dialog_hint(x11_surface: &X11Surface) -> DialogHint {
    let has_transient_for = x11_surface
        .is_transient_for()
        .is_some_and(|parent| parent != x11_surface.window_id());
    classify_dialog_hint(
        x11_surface.window_type(),
        has_transient_for,
        x11_surface.is_modal(),
    )
}

/// Resolves the outer `wl_surface` input region for an XWayland surface.
///
/// Priority order:
/// 1. X11 drag-icon windows (`_NET_WM_WINDOW_TYPE_DND`) always use an empty
///    click-through region so pointer and DnD hit-testing pass through to the
///    target window underneath.
/// 2. Active X11 `SHAPE` (`SK::BOUNDING` / custom `SK::INPUT`) rectangles when
///    present.
/// 3. `Xwayland`'s inner `wl_surface` input region, keeping `None` (infinite)
///    and `Some(empty)` (click-through) distinct per `wayland.xml`.
pub(crate) fn resolve_surface_input_region(
    inner_input_region: Option<Region>,
    shape_input_region: Option<Region>,
    is_dnd_icon: bool,
) -> Option<Region> {
    if is_dnd_icon {
        Some(Region::new())
    } else if shape_input_region.is_some() {
        shape_input_region
    } else {
        inner_input_region
    }
}

/// Normalizes an outer `wl_surface` opaque region.
///
/// Per `wayland.xml`, a surface's initial opaque region is empty and a NULL
/// `wl_region` resets it to empty, so regions without a positive-area `Add`
/// rectangle collapse to `None`. When an X11 bounding shape masks outer pixels
/// to `alpha = 0`, the opaque region is cleared to `None` so the host
/// compositor blends the masked `ARGB8888` alpha channel accurately.
pub(crate) fn normalize_surface_opaque_region(
    inner_opaque_region: Option<Region>,
    has_bounding_shape: bool,
) -> Option<Region> {
    if has_bounding_shape {
        None
    } else {
        inner_opaque_region.filter(Region::has_positive_add_rect)
    }
}

#[derive(Debug)]
pub struct XWaylandSurface {
    pub(crate) x11_surface: Option<X11Surface>,
    pub(crate) buffer: Option<XWaylandBuffer>,
    pub(crate) retained_buffer: Option<RetainedBuffer>,
    /// Latest unmasked inner pixels retained ONLY while an X11 `SK::BOUNDING`
    /// shape is active so dynamic reshapes or unshapes update outer pixels even
    /// if the X11 client does not repaint.
    pub(crate) unmasked_buffer: Option<RetainedBuffer>,
    pub(crate) buffer_attached: bool,
    pub(crate) frame_callback_pending: bool,
    pub(crate) pending_frame_commit: bool,
    pub(crate) hidden_dummy: bool,
    pub(crate) last_focused_seq: u64,
    pub(crate) buffer_scale: i32,
    pub(crate) buffer_transform: SctkTransform,
    pub(crate) inner_input_region: Option<Region>,
    pub(crate) inner_opaque_region: Option<Region>,
    pub(crate) input_region: Option<Region>,
    pub(crate) opaque_region: Option<Region>,
    // Declared ahead of `local_surface` and `role` so per-surface outer
    // protocol extensions destroy strictly before the outer `wl_surface`.
    pub(crate) alpha_modifier: Option<OuterAlphaModifierSurface>,
    pub(crate) applied_alpha_multiplier: Option<u32>,
    pub(crate) outer_viewport: Option<OuterViewport>,
    pub(crate) outer_fractional_scale: Option<OuterFractionalScale>,
    pub(crate) outer_syncobj_surface: Option<OuterSyncobjSurface>,
    pub(crate) pending_dmabuf: Option<StagedDmabuf>,
    pub(crate) current_dmabuf: Option<CurrentDmabuf>,
    pub(crate) dmabuf_force_zero_alpha: bool,
    pub(crate) logged_nontrivial_dmabuf_shape: bool,
    pub(crate) pending_viewport: InnerViewportState,
    pub(crate) committed_viewport: InnerViewportState,
    pub(crate) preferred_fractional_scale: Option<f64>,
    pub(crate) applied_outer_buffer_scale: i32,
    pub(crate) client_scale: f64,
    pub(crate) startup_id_activated: bool,
    pub(crate) was_urgent: bool,
    // None when the surface is owned by a role object (e.g., a Window).
    pub(crate) local_surface: Option<Surface>,
    pub(crate) role: Option<Role>,
    pub(crate) parent_id: Option<CompositorObjectId>,
    pub(crate) children: HashSet<CompositorObjectId>,
    pub(crate) output_ids: HashSet<u32>,
    pub(crate) damage: FrameDamage,
}

impl Default for XWaylandSurface {
    fn default() -> Self {
        Self {
            x11_surface: None,
            buffer: None,
            retained_buffer: None,
            unmasked_buffer: None,
            buffer_attached: false,
            frame_callback_pending: false,
            pending_frame_commit: false,
            hidden_dummy: false,
            last_focused_seq: 0,
            buffer_scale: 1,
            buffer_transform: SctkTransform::Normal,
            inner_input_region: None,
            inner_opaque_region: None,
            input_region: None,
            opaque_region: None,
            alpha_modifier: None,
            applied_alpha_multiplier: None,
            outer_viewport: None,
            outer_fractional_scale: None,
            outer_syncobj_surface: None,
            pending_dmabuf: None,
            current_dmabuf: None,
            dmabuf_force_zero_alpha: false,
            logged_nontrivial_dmabuf_shape: false,
            pending_viewport: InnerViewportState::default(),
            committed_viewport: InnerViewportState::default(),
            preferred_fractional_scale: None,
            applied_outer_buffer_scale: 1,
            client_scale: 1.0,
            startup_id_activated: false,
            was_urgent: false,
            local_surface: None,
            role: None,
            parent_id: None,
            children: HashSet::new(),
            output_ids: HashSet::new(),
            damage: FrameDamage::Empty,
        }
    }
}

impl XWaylandSurface {
    pub fn get_x11_surface(&self) -> Result<&X11Surface> {
        self.x11_surface
            .as_ref()
            .ok_or(anyhow!("x11_surface was None"))
    }

    pub fn new(
        compositor_wl_surface: &CompositorWlSurface,
        compositor_state: &CompositorState,
        qh: &QueueHandle<WprsState>,
        surface_bimap: &mut BiMap<CompositorObjectId, ClientObjectId>,
    ) -> Result<Self> {
        let local_surface = Surface::new(compositor_state, qh).location(loc!())?;
        surface_bimap.insert(compositor_wl_surface.id(), local_surface.wl_surface().id());

        Ok(Self {
            local_surface: Some(local_surface),
            ..Self::default()
        })
    }

    pub(crate) fn has_client_surface(&self) -> bool {
        self.local_surface.is_some()
            || matches!(self.role, Some(Role::XdgToplevel(_) | Role::XdgPopup(_)))
    }

    pub(crate) fn has_dmabuf(&self) -> bool {
        self.pending_dmabuf.is_some() || self.current_dmabuf.is_some()
    }

    pub(crate) fn has_pending_buffer(&self) -> bool {
        !self.buffer_attached && (self.pending_dmabuf.is_some() || self.buffer.is_some())
    }

    pub(crate) fn discard_pending_dmabuf(&mut self) {
        if let Some(pending) = self.pending_dmabuf.take()
            && pending.inner.is_alive()
        {
            pending.inner.release();
        }
    }

    pub(crate) fn active_buffer_dims(&self) -> Option<(i32, i32)> {
        self.pending_dmabuf
            .as_ref()
            .map(|b| (b.width, b.height))
            .or_else(|| self.current_dmabuf.map(|b| (b.width, b.height)))
            .or_else(|| {
                self.buffer
                    .as_ref()
                    .map(|b| (b.metadata.width, b.metadata.height))
            })
    }

    pub(crate) fn desired_alpha_multiplier(&self) -> Option<u32> {
        if self.dmabuf_force_zero_alpha {
            Some(0)
        } else {
            self.x11_surface.as_ref().and_then(X11Surface::opacity)
        }
    }

    pub(crate) fn sync_dmabuf_shape_alpha(
        &mut self,
        bounding_rects: Option<&[X11Rectangle]>,
        alpha_manager: Option<&window_extras::OuterAlphaModifierManager>,
        qh: &QueueHandle<WprsState>,
    ) -> bool {
        let dmabuf_dims = self
            .pending_dmabuf
            .as_ref()
            .map(|b| (b.width, b.height))
            .or_else(|| self.current_dmabuf.map(|b| (b.width, b.height)));
        let force_zero = if let Some((w, h)) = dmabuf_dims {
            match classify_dmabuf_shape(bounding_rects, w, h) {
                DmabufShapeAction::Direct => false,
                DmabufShapeAction::ZeroAlpha => true,
                DmabufShapeAction::DirectLogOnce => {
                    if !self.logged_nontrivial_dmabuf_shape {
                        self.logged_nontrivial_dmabuf_shape = true;
                        debug!(
                            width = w,
                            height = h,
                            "Presenting DMA-BUF directly under non-trivial X11 SHAPE bounding mask without CPU mmap."
                        );
                    }
                    false
                },
            }
        } else {
            false
        };
        let flag_changed = self.dmabuf_force_zero_alpha != force_zero;
        self.dmabuf_force_zero_alpha = force_zero;
        if !self.has_client_surface() {
            return flag_changed;
        }
        let desired = self.desired_alpha_multiplier();
        let wl_surface = self.wl_surface().clone();
        sync_surface_alpha_modifier(
            &mut self.alpha_modifier,
            &mut self.applied_alpha_multiplier,
            desired,
            &wl_surface,
            alpha_manager,
            qh,
        )
    }

    pub(crate) fn logical_buffer_dims(&self) -> Option<(i32, i32)> {
        let buf_dims = self.active_buffer_dims();
        let has_vp = self.outer_viewport.is_some()
            || !is_identity_scale(self.client_scale)
            || !self.committed_viewport.is_empty();
        compute_effective_outer_viewport(
            &self.committed_viewport,
            buf_dims,
            self.buffer_scale,
            self.buffer_transform,
            self.client_scale,
            has_vp,
        )
        .1
    }

    pub(crate) fn committed_logical_size(&self) -> Option<(i32, i32)> {
        self.buffer_attached.then_some(())?;
        self.logical_buffer_dims()
    }

    pub(crate) fn sync_buffer_scale_and_transform(
        &mut self,
        buffer_scale: i32,
        buffer_transform: SctkTransform,
    ) {
        let buffer_scale = buffer_scale.max(1);
        let transform_changed = self.buffer_transform != buffer_transform;
        self.buffer_scale = buffer_scale;
        self.buffer_transform = buffer_transform;

        if !self.has_client_surface() {
            return;
        }
        let wl_surface = self.wl_surface().clone();
        if self.outer_viewport.is_none()
            && self.applied_outer_buffer_scale != buffer_scale
            && wl_surface.version() >= wl_surface::REQ_SET_BUFFER_SCALE_SINCE
        {
            wl_surface.set_buffer_scale(buffer_scale);
            self.applied_outer_buffer_scale = buffer_scale;
        }
        if transform_changed && wl_surface.version() >= wl_surface::REQ_SET_BUFFER_TRANSFORM_SINCE {
            wl_surface.set_buffer_transform(buffer_transform);
        }
    }

    pub(crate) fn clear_outer_viewport_and_restore_scale(&mut self) -> bool {
        let mut changed = self.outer_viewport.take().is_some();
        if self.has_client_surface() {
            let wl_surface = self.wl_surface().clone();
            if self.applied_outer_buffer_scale != self.buffer_scale
                && wl_surface.version() >= wl_surface::REQ_SET_BUFFER_SCALE_SINCE
            {
                wl_surface.set_buffer_scale(self.buffer_scale);
                self.applied_outer_buffer_scale = self.buffer_scale;
                changed = true;
            }
        }
        changed
    }

    pub(crate) fn sync_outer_viewport(
        &mut self,
        client_scale: f64,
        viewporter: Option<&OuterViewporter>,
        qh: &QueueHandle<WprsState>,
    ) -> bool {
        self.client_scale = normalize_client_scale(if viewporter.is_some() {
            client_scale
        } else {
            1.0
        });
        let buf_dims = self.active_buffer_dims();
        let (effective, _) = compute_effective_outer_viewport(
            &self.committed_viewport,
            buf_dims,
            self.buffer_scale,
            self.buffer_transform,
            self.client_scale,
            viewporter.is_some(),
        );
        if !self.has_client_surface() {
            return false;
        }
        match (effective, viewporter) {
            (Some(desired), Some(vp_mgr)) => {
                let wl_surface = self.wl_surface().clone();
                let mut changed = false;
                if self.applied_outer_buffer_scale != 1
                    && wl_surface.version() >= wl_surface::REQ_SET_BUFFER_SCALE_SINCE
                {
                    wl_surface.set_buffer_scale(1);
                    self.applied_outer_buffer_scale = 1;
                    changed = true;
                }
                let vp = self
                    .outer_viewport
                    .get_or_insert_with(|| vp_mgr.get_viewport(&wl_surface, qh));
                if vp.apply(desired) {
                    changed = true;
                }
                changed
            },
            _ => self.clear_outer_viewport_and_restore_scale(),
        }
    }

    pub(crate) fn is_dnd_icon(&self) -> bool {
        self.x11_surface
            .as_ref()
            .is_some_and(|surface| surface.window_type() == Some(WmWindowType::Dnd))
    }

    pub(crate) fn sync_input_region(
        &mut self,
        shape_input_region: Option<Region>,
        compositor_state: Option<&CompositorState>,
    ) -> Result<bool> {
        let region = resolve_surface_input_region(
            self.inner_input_region.clone(),
            shape_input_region,
            self.is_dnd_icon(),
        );
        if self.input_region == region {
            return Ok(false);
        }

        if self.has_client_surface()
            && let Some(compositor_state) = compositor_state
        {
            if let Some(region) = &region {
                let compositor_region = region
                    .create_compositor_region(compositor_state)
                    .location(loc!())?;
                self.wl_surface()
                    .set_input_region(Some(compositor_region.wl_region()));
            } else {
                self.wl_surface().set_input_region(None);
            }
        }
        self.input_region = region;
        Ok(true)
    }

    pub(crate) fn sync_opaque_region(
        &mut self,
        has_bounding_shape: bool,
        compositor_state: Option<&CompositorState>,
    ) -> Result<bool> {
        let region =
            normalize_surface_opaque_region(self.inner_opaque_region.clone(), has_bounding_shape);
        if self.opaque_region == region {
            return Ok(false);
        }

        if self.has_client_surface()
            && let Some(compositor_state) = compositor_state
        {
            if let Some(region) = &region {
                let compositor_region = region
                    .create_compositor_region(compositor_state)
                    .location(loc!())?;
                self.wl_surface()
                    .set_opaque_region(Some(compositor_region.wl_region()));
            } else {
                self.wl_surface().set_opaque_region(None);
            }
        }
        self.opaque_region = region;
        Ok(true)
    }

    pub(crate) fn sync_effective_regions(
        &mut self,
        shape_input_region: Option<Region>,
        has_bounding_shape: bool,
        compositor_state: Option<&CompositorState>,
    ) -> Result<bool> {
        let input_changed = self
            .sync_input_region(shape_input_region, compositor_state)
            .location(loc!())?;
        let opaque_changed = self
            .sync_opaque_region(has_bounding_shape, compositor_state)
            .location(loc!())?;
        Ok(input_changed || opaque_changed)
    }

    fn update_local_surface(
        &mut self,
        compositor_wl_surface: &CompositorWlSurface,
        compositor_state: &CompositorState,
        qh: &QueueHandle<WprsState>,
        surface_bimap: &mut BiMap<CompositorObjectId, ClientObjectId>,
    ) -> Result<()> {
        let local_surface = Surface::new(compositor_state, qh).location(loc!())?;
        if self.buffer_scale != 1
            && local_surface.wl_surface().version() >= wl_surface::REQ_SET_BUFFER_SCALE_SINCE
        {
            local_surface
                .wl_surface()
                .set_buffer_scale(self.buffer_scale);
            self.applied_outer_buffer_scale = self.buffer_scale;
        } else {
            self.applied_outer_buffer_scale = 1;
        }
        if self.buffer_transform != SctkTransform::Normal
            && local_surface.wl_surface().version() >= wl_surface::REQ_SET_BUFFER_TRANSFORM_SINCE
        {
            local_surface
                .wl_surface()
                .set_buffer_transform(self.buffer_transform);
        }
        if let Some(input_region) = &self.input_region {
            let compositor_region = input_region
                .create_compositor_region(compositor_state)
                .location(loc!())?;
            local_surface
                .wl_surface()
                .set_input_region(Some(compositor_region.wl_region()));
        }
        if let Some(opaque_region) = &self.opaque_region {
            let compositor_region = opaque_region
                .create_compositor_region(compositor_state)
                .location(loc!())?;
            local_surface
                .wl_surface()
                .set_opaque_region(Some(compositor_region.wl_region()));
        }

        surface_bimap.insert(compositor_wl_surface.id(), local_surface.wl_surface().id());
        self.local_surface = Some(local_surface);

        Ok(())
    }

    fn ready(&self) -> bool {
        if !self.has_client_surface() {
            return false;
        }
        match &self.role {
            Some(Role::XdgToplevel(toplevel)) if !toplevel.configured => false,
            Some(Role::XdgPopup(popup)) if !popup.configured => false,
            _ => self.x11_surface.is_some() || matches!(self.role, Some(Role::Cursor)),
        }
    }

    fn try_draw_buffer(
        &mut self,
        syncobj_manager: Option<&OuterSyncobjManager>,
        qh: &QueueHandle<WprsState>,
    ) -> Option<u64> {
        if self.buffer_attached {
            return None;
        }
        if let Some(staged) = self.pending_dmabuf.take() {
            let surface = self.wl_surface().clone();
            if let Some(sync) = staged.sync {
                if self.outer_syncobj_surface.is_none()
                    && let Some(manager) = syncobj_manager
                {
                    self.outer_syncobj_surface = Some(manager.get_surface(&surface, qh));
                }
                if let Some(sync_surface) = self.outer_syncobj_surface.as_ref() {
                    sync_surface.set_points(&sync);
                }
            } else {
                // Drop any lingering outer syncobj surface before an
                // implicit-sync attach so the host does not raise NoAcquirePoint.
                self.outer_syncobj_surface = None;
            }
            surface.attach(Some(staged.outer.wl_buffer()), 0, 0);
            self.damage.apply_and_clear(&surface);
            self.current_dmabuf = Some(CurrentDmabuf {
                id: staged.id,
                width: staged.width,
                height: staged.height,
            });
            self.buffer_attached = true;
            return Some(staged.id);
        }
        if let Some(buffer) = &self.buffer {
            let surface = self.wl_surface().clone();
            // The only possible error here is AlreadyActive, which we can
            // ignore.
            _ = buffer.active_buffer.attach_to(&surface);
            self.damage.apply_and_clear(&surface);

            self.buffer_attached = true;
        }
        None
    }

    fn commit_buffer(
        &mut self,
        syncobj_manager: Option<&OuterSyncobjManager>,
        qh: &QueueHandle<WprsState>,
    ) -> (bool, Option<u64>) {
        if self.has_pending_buffer() {
            let dmabuf_id = self.try_draw_buffer(syncobj_manager, qh);
            self.request_frame(qh);
            self.commit();
            (true, dmabuf_id)
        } else {
            (false, None)
        }
    }

    #[instrument(skip(client_state), level = "debug")]
    fn update_x11_surface(
        &mut self,
        x11_surface: X11Surface,
        role_target: X11RoleTarget,
        shape_input_region: Option<Region>,
        has_bounding_shape: bool,
        client_state: &XwaylandClientState,
        decoration_behavior: DecorationBehavior,
    ) -> Result<()> {
        self.x11_surface = Some(x11_surface);
        if self.role.is_some() {
            return Ok(());
        }

        // Apply X11 drag-icon click-through (`_NET_WM_WINDOW_TYPE_DND`) and
        // any active X11 SHAPE input/opaque regions before `set_role` issues
        // the initial `wl_surface.commit`.
        self.sync_effective_regions(
            shape_input_region,
            has_bounding_shape,
            Some(client_state.compositor_state.as_ref()),
        )
        .log_and_ignore(loc!());
        if self.has_client_surface() {
            let desired_opacity = self.desired_alpha_multiplier();
            let wl_surface = self.wl_surface().clone();
            let _ = sync_surface_alpha_modifier(
                &mut self.alpha_modifier,
                &mut self.applied_alpha_multiplier,
                desired_opacity,
                &wl_surface,
                client_state.alpha_modifier_manager.as_ref(),
                &client_state.qh,
            );
        }

        match role_target {
            X11RoleTarget::Toplevel {
                parent,
                fullscreen,
                splash,
                inherited_title,
                inherited_class,
                fullscreen_output,
            } => {
                debug!("creating xdg_toplevel for {self:?}");
                XWaylandXdgToplevel::set_role(
                    self,
                    parent.as_ref().map(|p| &p.xdg_toplevel),
                    client_state,
                    decoration_behavior,
                    fullscreen,
                    splash,
                    inherited_title.as_deref(),
                    inherited_class.as_deref(),
                    fullscreen_output.as_ref(),
                )
                .location(loc!())?;
                self.parent_id = parent.map(|p| p.surface_id);
            },
            X11RoleTarget::Popup(popup_parent) => {
                debug!("creating xdg_popup for {self:?}");
                XWaylandXdgPopup::set_role(self, &popup_parent, client_state).location(loc!())?;
                self.parent_id = Some(popup_parent.surface_id);
            },
        }

        Ok(())
    }
}

impl WaylandSurface for XWaylandSurface {
    fn wl_surface(&self) -> &ClientWlSurface {
        match &self.role {
            None | Some(Role::Cursor) => self.local_surface.as_ref().unwrap().wl_surface(),
            Some(Role::XdgToplevel(remote_xdg_toplevel)) => {
                remote_xdg_toplevel.local_window.wl_surface()
            },
            Some(Role::XdgPopup(remote_xdg_popup)) => remote_xdg_popup.local_popup.wl_surface(),
        }
    }
}

/// Ephemeral outer Wayland connection state torn down on outer compositor
/// disconnect and recreated on reconnect while inner `Xwayland` state persists.
#[derive(Debug)]
pub struct OuterWaylandSession {
    pub client_state: XwaylandClientState,
    pub(crate) session_id: u64,
    pub(crate) initial_sync_done: bool,
    pub(crate) pending_output_prune_sync: bool,
    pub(crate) session_tokens: Vec<RegistrationToken>,
    // Declared LAST so outer `wl_fixes.destroy_registry`, `wl_fixes.destroy`,
    // and the final `Connection::flush` run strictly after every outer proxy,
    // manager global, seat, buffer, and surface in `client_state` has dropped.
    _outer_registry_teardown: HostRegistryTeardown,
}

#[derive(Debug)]
pub struct WprsState {
    pub dh: DisplayHandle,
    pub event_loop_handle: LoopHandle<'static, Self>,
    pub registration_tokens: Vec<RegistrationToken>,
    pub compositor_state: WprsCompositorState,
    pub pipe_pump: PipePump<Self>,
    pub surface_bimap: BiMap<CompositorObjectId, ClientObjectId>,
    // Declared ahead of `surfaces` and `outer` so outer
    // `zwp_keyboard_shortcuts_inhibitor_v1` proxies drop strictly before outer
    // `wl_surface`s, `XwaylandClientState`, and `HostRegistryTeardown`.
    pub(crate) keyboard_shortcuts_inhibit_bridge: XWaylandKeyboardGrabBridge<
        CompositorObjectId,
        ClientObjectId,
        OuterKeyboardShortcutsInhibitor,
    >,
    // Declared ahead of `surfaces` and `outer` so outer pointer-constraint and
    // tablet proxies drop strictly before outer `wl_surface`s, seats, managers,
    // and `HostRegistryTeardown`.
    pub(crate) pointer_constraints_bridge: PointerConstraintsBridge,
    pub(crate) relative_pointer_bridge: RelativePointerBridge,
    pub(crate) tablet_bridge: TabletBridge,
    pub(crate) viewport_bridge: ViewportBridge,
    pub(crate) dmabuf_bridge: DmabufBridge,
    pub(crate) syncobj_bridge: SyncobjBridge,
    retired_inner_globals: VecDeque<(GlobalId, Instant)>,
    retired_globals_timer_armed: bool,
    // Declared ahead of `outer` so outer roles, `wl_surface`s, and `wl_buffer`s
    // drop strictly before `XwaylandClientState` (`SlotPool`, seats, managers) and
    // `HostRegistryTeardown`.
    pub surfaces: HashMap<CompositorObjectId, XWaylandSurface>,
    pub outer: Option<OuterWaylandSession>,
    pub(crate) outer_reconnect_driver: Option<OuterReconnectDriver>,
    pub(crate) stale_cached_output_ids: HashSet<u32>,
    pub(crate) x11_owned_clipboard_mimes: Option<Vec<String>>,
    pub(crate) x11_owned_primary_mimes: Option<Vec<String>>,
    pub(crate) x11_clipboard_synthesized_utf8: bool,
    pub(crate) x11_primary_synthesized_utf8: bool,
    pub(crate) x11_clipboard_pending_republish: bool,
    pub(crate) x11_primary_pending_republish: bool,
    next_transfer_id: u64,
    focus_seq_counter: u64,
    randr_primary_retry_count: u8,
    randr_primary_retry_scheduled: bool,
    shape_drain_rescheduled: bool,
    #[cfg(any(feature = "dbus", test))]
    pub(crate) portal_font_settings: PortalFontSettings,
    #[cfg(feature = "dbus")]
    portal_settings_watcher: Option<PortalSettingsWatcher>,
    systemd_notifier: SystemdNotifier,
    notified_ready: bool,
    xwayland_exit_signal: Option<LoopSignal>,
}

impl PipePumpHost for WprsState {
    fn pipe_pump_mut(&mut self) -> &mut PipePump<Self> {
        &mut self.pipe_pump
    }
}

impl WprsState {
    #[cfg(all(test, not(miri)))]
    pub(crate) fn new_detached_for_test(
        dh: DisplayHandle,
        event_loop_handle: LoopHandle<'static, Self>,
        decoration_behavior: DecorationBehavior,
    ) -> Result<Self> {
        Ok(Self {
            dh: dh.clone(),
            event_loop_handle: event_loop_handle.clone(),
            registration_tokens: Vec::new(),
            compositor_state: WprsCompositorState::new_for_test(dh, decoration_behavior)
                .location(loc!())?,
            pipe_pump: PipePump::new(event_loop_handle),
            surface_bimap: BiMap::new(),
            keyboard_shortcuts_inhibit_bridge: XWaylandKeyboardGrabBridge::new(),
            pointer_constraints_bridge: PointerConstraintsBridge::new(),
            relative_pointer_bridge: RelativePointerBridge::new(),
            tablet_bridge: TabletBridge::new(),
            viewport_bridge: ViewportBridge::new(),
            dmabuf_bridge: DmabufBridge::new(),
            syncobj_bridge: SyncobjBridge::new(),
            retired_inner_globals: VecDeque::new(),
            retired_globals_timer_armed: false,
            surfaces: HashMap::new(),
            outer: None,
            outer_reconnect_driver: None,
            stale_cached_output_ids: HashSet::new(),
            x11_owned_clipboard_mimes: None,
            x11_owned_primary_mimes: None,
            x11_clipboard_synthesized_utf8: false,
            x11_primary_synthesized_utf8: false,
            x11_clipboard_pending_republish: false,
            x11_primary_pending_republish: false,
            next_transfer_id: 1,
            focus_seq_counter: 0,
            randr_primary_retry_count: 0,
            randr_primary_retry_scheduled: false,
            shape_drain_rescheduled: false,
            #[cfg(any(feature = "dbus", test))]
            portal_font_settings: PortalFontSettings::default(),
            #[cfg(feature = "dbus")]
            portal_settings_watcher: None,
            systemd_notifier: SystemdNotifier::default(),
            notified_ready: false,
            xwayland_exit_signal: None,
        })
    }

    #[cfg(all(test, not(miri)))]
    pub(crate) fn new_for_test(
        dh: DisplayHandle,
        globals: GlobalList,
        qh: QueueHandle<Self>,
        conn: Connection,
        event_loop_handle: LoopHandle<'static, Self>,
        decoration_behavior: DecorationBehavior,
    ) -> Result<Self> {
        let mut state = Self::new_detached_for_test(dh, event_loop_handle, decoration_behavior)
            .location(loc!())?;
        state
            .attach_outer_session_without_source(globals, qh, conn, 1)
            .location(loc!())?;
        Ok(state)
    }

    /// Creates a `WprsState` with persistent inner `Xwayland` state and no
    /// outer Wayland connection yet, optionally enforcing a per-instance
    /// `MIT-MAGIC-COOKIE-1` authorization file passed via `Xwayland -auth`.
    pub fn new_detached_with_xauth<K, V, I>(
        dh: DisplayHandle,
        event_loop_handle: LoopHandle<'static, Self>,
        decoration_behavior: DecorationBehavior,
        xwayland_options: XwaylandOptions<K, V, I>,
        xauth: Option<XauthorityFile>,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        let mut registration_tokens = Vec::new();
        let compositor_state = WprsCompositorState::new_with_xauth(
            dh.clone(),
            &event_loop_handle,
            decoration_behavior,
            xwayland_options,
            xauth,
            &mut registration_tokens,
        )
        .location(loc!())?;
        Ok(Self {
            dh,
            event_loop_handle: event_loop_handle.clone(),
            registration_tokens,
            compositor_state,
            pipe_pump: PipePump::new(event_loop_handle),
            surface_bimap: BiMap::new(),
            keyboard_shortcuts_inhibit_bridge: XWaylandKeyboardGrabBridge::new(),
            pointer_constraints_bridge: PointerConstraintsBridge::new(),
            relative_pointer_bridge: RelativePointerBridge::new(),
            tablet_bridge: TabletBridge::new(),
            viewport_bridge: ViewportBridge::new(),
            dmabuf_bridge: DmabufBridge::new(),
            syncobj_bridge: SyncobjBridge::new(),
            retired_inner_globals: VecDeque::new(),
            retired_globals_timer_armed: false,
            surfaces: HashMap::new(),
            outer: None,
            outer_reconnect_driver: None,
            stale_cached_output_ids: HashSet::new(),
            x11_owned_clipboard_mimes: None,
            x11_owned_primary_mimes: None,
            x11_clipboard_synthesized_utf8: false,
            x11_primary_synthesized_utf8: false,
            x11_clipboard_pending_republish: false,
            x11_primary_pending_republish: false,
            next_transfer_id: 1,
            focus_seq_counter: 0,
            randr_primary_retry_count: 0,
            randr_primary_retry_scheduled: false,
            shape_drain_rescheduled: false,
            #[cfg(any(feature = "dbus", test))]
            portal_font_settings: PortalFontSettings::default(),
            #[cfg(feature = "dbus")]
            portal_settings_watcher: None,
            systemd_notifier: SystemdNotifier::default(),
            notified_ready: false,
            xwayland_exit_signal: None,
        })
    }

    /// Creates a `WprsState` with persistent inner `Xwayland` state and no
    /// outer Wayland connection yet (for standalone reconnectable startup).
    pub fn new_detached<K, V, I>(
        dh: DisplayHandle,
        event_loop_handle: LoopHandle<'static, Self>,
        decoration_behavior: DecorationBehavior,
        xwayland_options: XwaylandOptions<K, V, I>,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        Self::new_detached_with_xauth(
            dh,
            event_loop_handle,
            decoration_behavior,
            xwayland_options,
            None,
        )
    }

    /// Returns the per-instance `XAUTHORITY` file path when `Xwayland` was
    /// started with `MIT-MAGIC-COOKIE-1` authentication.
    pub fn xauthority_path(&self) -> Option<&Path> {
        self.compositor_state.xauthority_path()
    }

    /// Stops `signal` if the prebound `Xwayland` child fails or exits so a
    /// parent lazy-activation supervisor can re-arm its listening socket.
    pub fn set_xwayland_exit_signal(&mut self, signal: LoopSignal) {
        self.xwayland_exit_signal = Some(signal);
    }

    pub fn new<K, V, I>(
        dh: DisplayHandle,
        globals: GlobalList,
        qh: QueueHandle<Self>,
        conn: Connection,
        event_loop_handle: LoopHandle<'static, Self>,
        decoration_behavior: DecorationBehavior,
        xwayland_options: XwaylandOptions<K, V, I>,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        let mut state =
            Self::new_detached(dh, event_loop_handle, decoration_behavior, xwayland_options)
                .location(loc!())?;
        state
            .attach_outer_session_without_source(globals, qh, conn, 1)
            .location(loc!())?;
        Ok(state)
    }

    pub fn client_state(&self) -> Option<&XwaylandClientState> {
        self.outer.as_ref().map(|outer| &outer.client_state)
    }

    pub fn client_state_mut(&mut self) -> Option<&mut XwaylandClientState> {
        self.outer.as_mut().map(|outer| &mut outer.client_state)
    }

    pub(crate) fn expect_client_state(&self) -> &XwaylandClientState {
        &self
            .outer
            .as_ref()
            .expect("Outer Wayland callback invoked while detached.")
            .client_state
    }

    pub(crate) fn expect_client_state_mut(&mut self) -> &mut XwaylandClientState {
        &mut self
            .outer
            .as_mut()
            .expect("Outer Wayland callback invoked while detached.")
            .client_state
    }

    pub fn set_systemd_notifier(&mut self, notifier: SystemdNotifier) {
        self.systemd_notifier = notifier;
    }

    pub(crate) fn format_systemd_status(&self) -> String {
        let display_suffix = self
            .compositor_state
            .x11_display_number
            .map(|num| format!(" (X11 :{num})"))
            .unwrap_or_default();
        if self.outer.is_some() {
            format!("Connected{display_suffix}")
        } else if self.connected_outer_sessions() > 0 {
            format!("Reconnecting to Wayland compositor{display_suffix}...")
        } else {
            format!("Waiting for Wayland compositor{display_suffix}...")
        }
    }

    pub(crate) fn update_systemd_status(&self) {
        if self.notified_ready {
            self.systemd_notifier
                .notify_status(&self.format_systemd_status());
        }
    }

    pub(crate) fn stop_x11_shape_mirror(&mut self) {
        if let Some(mut mirror) = self.compositor_state.x11_shape_mirror.take()
            && let Some(token) = mirror.take_source_token()
        {
            self.event_loop_handle.remove(token);
        }
    }

    fn allocate_transfer_id(&mut self) -> TransferId {
        let id = self.next_transfer_id;
        self.next_transfer_id = self.next_transfer_id.wrapping_add(1).max(1);
        TransferId(id)
    }

    pub(crate) fn start_transcoded_selection_relay(
        &mut self,
        read_fd: OwnedFd,
        write_fd: OwnedFd,
        transform: fn(&[u8]) -> Vec<u8>,
    ) {
        let read_id = self.allocate_transfer_id();
        let lh = self.event_loop_handle.clone();
        self.pipe_pump.start_read_bounded(
            read_id,
            read_fd,
            MAX_TRANSCODED_SELECTION_BYTES,
            move |outcome| {
                let BoundedReadOutcome::Complete(bytes) = outcome else {
                    return;
                };
                let converted = transform(&bytes);
                lh.insert_idle(move |state| {
                    let write_id = state.allocate_transfer_id();
                    if state.pipe_pump.start_write(write_id, write_fd) {
                        state.pipe_pump.push_payload_eof(write_id, converted);
                    }
                });
            },
        );
    }

    pub(crate) fn next_focus_seq(&mut self) -> u64 {
        self.focus_seq_counter = self.focus_seq_counter.wrapping_add(1).max(1);
        self.focus_seq_counter
    }

    pub(crate) fn find_non_or_ancestor_surface_id(
        &self,
        surface_id: &CompositorObjectId,
    ) -> Option<CompositorObjectId> {
        let mut cur = self.surfaces.get(surface_id)?.parent_id.as_ref();
        for _ in 0..64 {
            let id = cur?;
            if id == surface_id {
                return None;
            }
            let surface = self.surfaces.get(id)?;
            if let Some(x11) = &surface.x11_surface
                && !x11.is_override_redirect()
                && x11.alive()
            {
                return Some(id.clone());
            }
            cur = surface.parent_id.as_ref();
        }
        None
    }

    pub(crate) fn clear_depressed_and_latched_modifiers(&mut self) {
        let seat = self.compositor_state.seat.clone();
        let Some(keyboard) = seat.get_keyboard() else {
            return;
        };
        let serialized = keyboard.modifier_state().serialized;
        if serialized.depressed == 0 && serialized.latched == 0 {
            return;
        }
        compositor_utils::sync_keyboard_modifiers(
            &seat,
            self,
            SerRawModifiers {
                depressed: 0,
                latched: 0,
                locked: serialized.locked,
            },
            serialized.layout_effective,
        );
    }

    pub(crate) fn resolve_fullscreen_monitor_output(
        &self,
        window: &X11Surface,
    ) -> Option<ClientWlOutput> {
        let monitors = self
            .compositor_state
            .x11_aux
            .as_ref()?
            .read_fullscreen_monitors(window.window_id())?;
        let mut rects = self.compositor_state.output_logical_rects();
        rects.sort_by_key(|(id, r)| (r.loc.x, r.loc.y, *id));
        let sorted_ids: Vec<u32> = rects.into_iter().map(|(id, _)| id).collect();
        let target_inner_id = select_fullscreen_monitor_output_id(monitors, &sorted_ids)?;
        let client_state = self.client_state()?;
        client_state.output_state.outputs().find(|output| {
            client_state
                .output_state
                .info(output)
                .is_some_and(|info| info.id == target_inner_id)
        })
    }

    fn schedule_randr_primary_retry(&mut self) {
        const MAX_RANDR_PRIMARY_RETRIES: u8 = 10;
        if self.randr_primary_retry_scheduled
            || self.randr_primary_retry_count >= MAX_RANDR_PRIMARY_RETRIES
        {
            return;
        }
        self.randr_primary_retry_scheduled = true;
        self.randr_primary_retry_count += 1;
        if let Err(err) = self.event_loop_handle.insert_source(
            Timer::from_duration(Duration::from_millis(50)),
            |_, _, state: &mut Self| {
                state.randr_primary_retry_scheduled = false;
                state.sync_randr_primary_output();
                TimeoutAction::Drop
            },
        ) {
            self.randr_primary_retry_scheduled = false;
            warn!("Failed to schedule RandR primary output retry: {err}");
        }
    }

    pub(crate) fn sync_randr_primary_output(&mut self) {
        if let Some(current_id) = self.compositor_state.randr_primary_output_id
            && self.compositor_state.outputs.contains_key(&current_id)
        {
            self.randr_primary_retry_count = 0;
            return;
        }
        let chosen_id = self
            .compositor_state
            .output_logical_rects()
            .into_iter()
            .min_by_key(|(id, r)| (r.loc.x, r.loc.y, *id))
            .map(|(id, _)| id)
            .or_else(|| self.compositor_state.outputs.keys().copied().min());
        let Some(chosen_id) = chosen_id else {
            self.compositor_state.randr_primary_output_id = None;
            self.randr_primary_retry_count = 0;
            return;
        };
        let Some(output) = self
            .compositor_state
            .outputs
            .get(&chosen_id)
            .map(|(output, _)| output.clone())
        else {
            return;
        };
        let Some(xwm) = self.compositor_state.xwm.as_mut() else {
            return;
        };
        match xwm.set_randr_primary_output(Some(&output)) {
            Ok(()) => {
                self.compositor_state.randr_primary_output_id = Some(chosen_id);
                self.randr_primary_retry_count = 0;
            },
            Err(PrimaryOutputError::OutputUnknown) => {
                self.schedule_randr_primary_retry();
            },
            Err(err) => {
                warn!("Failed to set RandR primary output: {err}");
            },
        }
    }

    pub(crate) fn sync_xsettings(&mut self) {
        let scale = self.compositor_state.xwayland_client_scale();
        #[cfg(any(feature = "dbus", test))]
        let settings = XftSettings::resolve(&self.portal_font_settings, scale);
        #[cfg(not(any(feature = "dbus", test)))]
        let settings = XftSettings::for_output_scale(scale);
        if let Some(publisher) = self.compositor_state.xsettings_publisher.as_mut()
            && let Err(err) = publisher.publish(&settings)
        {
            warn!("Failed to publish XSETTINGS / RESOURCE_MANAGER Xft settings: {err:#}");
        }
    }

    /// Starts the non-blocking `org.freedesktop.portal.Settings` watcher on the
    /// session D-Bus (when built with the `dbus` feature) so live Xft font
    /// preference changes republish `_XSETTINGS_S0` and `RESOURCE_MANAGER`.
    ///
    /// No-op when built without `dbus` or when already started. Called only from
    /// the standalone binary so tests stay hermetic from any host session bus.
    pub fn start_portal_settings_watcher(&mut self) {
        #[cfg(feature = "dbus")]
        {
            if self.portal_settings_watcher.is_some() {
                return;
            }
            let (watcher, rx) = PortalSettingsWatcher::start();
            match self
                .event_loop_handle
                .insert_source(rx, |event, _, state: &mut Self| {
                    if let ChannelEvent::Msg(settings) = event
                        && state.portal_font_settings != settings
                    {
                        state.portal_font_settings = settings;
                        state.sync_xsettings();
                    }
                }) {
                Ok(token) => {
                    self.registration_tokens.push(token);
                    self.portal_settings_watcher = Some(watcher);
                },
                Err(err) => {
                    warn!("Failed to register portal Xft settings channel: {err}");
                    drop(watcher);
                },
            }
        }
    }

    pub(crate) fn stop_portal_settings_watcher(&mut self) {
        #[cfg(feature = "dbus")]
        {
            let _ = self.portal_settings_watcher.take();
        }
    }

    pub(crate) fn sync_x11_outputs_metadata(&mut self) {
        let rects = self.compositor_state.output_logical_rects();
        let client_scale = self.compositor_state.xwayland_client_scale();
        if let Some(aux) = self.compositor_state.x11_aux.as_ref()
            && let Some((w, h)) = compositor::desktop_bounding_size(&rects)
            && let Err(err) = aux.set_desktop_geometry_and_workarea(
                round_to_i32_half_up(f64::from(w) * client_scale).max(1) as u32,
                round_to_i32_half_up(f64::from(h) * client_scale).max(1) as u32,
            )
        {
            warn!("Failed to update _NET_DESKTOP_GEOMETRY/_NET_WORKAREA: {err:#}");
        }
        self.sync_xsettings();
        self.randr_primary_retry_count = 0;
        self.sync_randr_primary_output();
    }

    pub(crate) fn has_active_x11_keyboard_focus(&self) -> bool {
        self.compositor_state
            .seat
            .get_keyboard()
            .is_some_and(|kbd| kbd.current_focus().is_some())
    }

    pub(crate) fn on_xwayland_ready(&mut self, display_number: u32) {
        self.compositor_state.x11_display_number = Some(display_number);
        let auth_cookie = self.compositor_state.x11_auth_cookie();
        if let Some(auth_path) = self.compositor_state.xauthority_path() {
            info!(
                display = %format!(":{display_number}"),
                xauthority = %auth_path.display(),
                "Xwayland ready with MIT-MAGIC-COOKIE-1 authentication."
            );
        } else {
            info!(
                display = %format!(":{display_number}"),
                "Xwayland ready."
            );
        }
        self.stop_x11_shape_mirror();
        self.compositor_state.x11_shape_mirror = X11ShapeMirror::connect_and_register(
            display_number,
            auth_cookie,
            &self.event_loop_handle,
        );
        self.compositor_state.x11_aux = match X11AuxConnection::connect(display_number, auth_cookie)
        {
            Ok(aux) => Some(aux),
            Err(err) => {
                warn!(
                    display_number,
                    "Failed to open auxiliary X11 connection: {err:#}"
                );
                None
            },
        };
        self.compositor_state.xsettings_publisher =
            match XSettingsPublisher::connect(display_number, auth_cookie) {
                Ok(publisher) => Some(publisher),
                Err(err) => {
                    warn!(
                        display_number,
                        "Failed to initialize XSETTINGS publisher: {err:#}"
                    );
                    None
                },
            };
        self.compositor_state.randr_primary_output_id = None;
        self.sync_x11_outputs_metadata();
        let status = self.format_systemd_status();
        if !self.notified_ready {
            self.notified_ready = true;
            self.systemd_notifier.notify_ready(&status);
        } else {
            self.systemd_notifier.notify_status(&status);
        }
    }

    pub(crate) fn on_xwayland_error(&mut self) {
        let _ = self.compositor_state.xwm.take();
        self.compositor_state.x11_aux = None;
        self.compositor_state.xsettings_publisher = None;
        self.compositor_state.randr_primary_output_id = None;
        self.compositor_state.known_x11_windows.clear();
        self.stop_x11_shape_mirror();
        if let Some(signal) = &self.xwayland_exit_signal {
            signal.stop();
        }
    }

    fn apply_x11_shape_to_surface(&mut self, client_win: u32) {
        let Some(surface_id) = self.surfaces.iter().find_map(|(id, xws)| {
            xws.x11_surface
                .as_ref()
                .is_some_and(|s| s.window_id() == client_win)
                .then(|| id.clone())
        }) else {
            return;
        };

        let (bounding_rects, input_rects) = self
            .compositor_state
            .x11_shape_mirror
            .as_ref()
            .and_then(|mirror| mirror.window_shape(client_win))
            .unwrap_or((None, None));
        let Some(xwayland_surface) = self.surfaces.get_mut(&surface_id) else {
            return;
        };

        let client_scale = self.compositor_state.xwayland_client_scale();
        let shape_input_region = x11_shape_input_region(
            bounding_rects,
            input_rects,
            f64::from(xwayland_surface.buffer_scale.max(1)) * client_scale,
        );
        let regions_changed = xwayland_surface
            .sync_effective_regions(
                shape_input_region,
                bounding_rects.is_some(),
                self.outer
                    .as_ref()
                    .map(|outer| outer.client_state.compositor_state.as_ref()),
            )
            .unwrap_or_else(|err| {
                warn!("Failed to sync outer regions after X11 SHAPE update: {err:#}");
                false
            });

        let mut buffer_changed = false;
        let mut alpha_changed = false;
        if xwayland_surface.has_dmabuf() {
            alpha_changed = self.outer.as_ref().is_some_and(|outer| {
                xwayland_surface.sync_dmabuf_shape_alpha(
                    bounding_rects,
                    outer.client_state.alpha_modifier_manager.as_ref(),
                    &outer.client_state.qh,
                )
            });
        } else if let Some(bounding_rects) = bounding_rects {
            if let Some(outer) = self.outer.as_mut()
                && let Some(pool) = outer.client_state.pool.as_mut()
            {
                if xwayland_surface.unmasked_buffer.is_none()
                    && let Some(buffer) = &xwayland_surface.buffer
                {
                    let slot = buffer.active_buffer.slot();
                    let raw = pool.raw_data_mut(&slot);
                    xwayland_surface.unmasked_buffer =
                        RetainedBuffer::from_slice(buffer.metadata, raw);
                }
                if let Some(unmasked) = xwayland_surface.unmasked_buffer.take() {
                    if let Err(err) =
                        xwayland_surface.update_shaped_buffer(&unmasked, bounding_rects, pool)
                    {
                        warn!("Failed to update shaped buffer on X11 SHAPE change: {err:#}");
                    } else {
                        xwayland_surface.damage = FrameDamage::Full;
                        xwayland_surface.buffer_attached = false;
                        buffer_changed = true;
                    }
                    xwayland_surface.unmasked_buffer = Some(unmasked);
                }
            } else {
                if xwayland_surface.unmasked_buffer.is_none()
                    && let Some(retained) = xwayland_surface.retained_buffer.clone()
                {
                    xwayland_surface.unmasked_buffer = Some(retained);
                }
                if let Some(unmasked) = &xwayland_surface.unmasked_buffer {
                    xwayland_surface.retained_buffer =
                        masked_retained_buffer(unmasked, bounding_rects);
                }
            }
        } else if let Some(unmasked) = xwayland_surface.unmasked_buffer.take() {
            if let Some(outer) = self.outer.as_mut()
                && let Some(pool) = outer.client_state.pool.as_mut()
            {
                match XWaylandBuffer::from_slice(unmasked.metadata, &unmasked.pixels, pool) {
                    Ok(buffer) => {
                        xwayland_surface.buffer = Some(buffer);
                        xwayland_surface.damage = FrameDamage::Full;
                        xwayland_surface.buffer_attached = false;
                        buffer_changed = true;
                    },
                    Err(err) => {
                        warn!("Failed to restore unmasked buffer on X11 SHAPE clear: {err:#}");
                    },
                }
            } else {
                xwayland_surface.retained_buffer = Some(unmasked);
            }
        }

        let mut attached_dmabuf_id = None;
        if (regions_changed || buffer_changed || alpha_changed)
            && xwayland_surface.ready()
            && let Some(outer) = self.outer.as_ref()
        {
            if buffer_changed {
                attached_dmabuf_id = xwayland_surface.try_draw_buffer(
                    outer.client_state.syncobj_manager.as_ref(),
                    &outer.client_state.qh,
                );
            }
            xwayland_surface.commit();
            let _ = outer.client_state.conn.flush();
        }
        if let Some(id) = attached_dmabuf_id {
            self.dmabuf_bridge.mark_in_use(id);
        }
    }

    fn schedule_shape_drain_continuation(&mut self) {
        if self.shape_drain_rescheduled || self.compositor_state.x11_shape_mirror.is_none() {
            return;
        }
        self.shape_drain_rescheduled = true;
        if let Err(err) =
            self.event_loop_handle
                .insert_source(Timer::immediate(), |_, _, state: &mut Self| {
                    state.shape_drain_rescheduled = false;
                    if matches!(state.dispatch_x11_shape_events(), PostAction::Remove) {
                        state.stop_x11_shape_mirror();
                    }
                    TimeoutAction::Drop
                })
        {
            self.shape_drain_rescheduled = false;
            warn!("Failed to schedule deferred X11 SHAPE drain: {err}");
        }
    }

    pub(crate) fn dispatch_x11_shape_events(&mut self) -> PostAction {
        let outcome = if let Some(mirror) = self.compositor_state.x11_shape_mirror.as_mut() {
            match mirror.drain_events() {
                Ok(changed) => Some(changed),
                Err(err) => {
                    debug!("X11 SHAPE mirror connection closed: {err}");
                    None
                },
            }
        } else {
            None
        };

        let Some((changed_windows, budget_exhausted)) = outcome else {
            if let Some(mut mirror) = self.compositor_state.x11_shape_mirror.take() {
                // Returning `PostAction::Remove` removes the source from calloop.
                let _ = mirror.take_source_token();
            }
            return PostAction::Remove;
        };

        for client_win in changed_windows {
            self.apply_x11_shape_to_surface(client_win);
        }

        if budget_exhausted {
            self.schedule_shape_drain_continuation();
        }
        PostAction::Continue
    }

    pub(crate) fn track_x11_window_shape(&mut self, window: &X11Surface) {
        let client_win = window.window_id();
        let frame_win = window
            .mapped_window_id()
            .filter(|&frame| frame != client_win);
        let (changed, budget_exhausted) = match self.compositor_state.x11_shape_mirror.as_mut() {
            Some(mirror) => match mirror.track_window(client_win, frame_win) {
                Some(res) => res,
                None => {
                    self.stop_x11_shape_mirror();
                    return;
                },
            },
            None => return,
        };
        for win_id in changed {
            self.apply_x11_shape_to_surface(win_id);
        }
        if budget_exhausted {
            self.schedule_shape_drain_continuation();
        }
    }

    pub(crate) fn ensure_x11_window_shape_tracked(&mut self, window: &X11Surface) {
        let already_tracked = self
            .compositor_state
            .x11_shape_mirror
            .as_ref()
            .is_some_and(|mirror| mirror.is_tracking(window.window_id()));
        if !already_tracked {
            self.track_x11_window_shape(window);
        }
    }

    pub(crate) fn untrack_x11_window_shape(&mut self, client_win: u32) {
        let (changed, budget_exhausted) = match self.compositor_state.x11_shape_mirror.as_mut() {
            Some(mirror) => match mirror.untrack_window(client_win) {
                Some(res) => res,
                None => {
                    self.stop_x11_shape_mirror();
                    return;
                },
            },
            None => return,
        };
        for win_id in changed {
            self.apply_x11_shape_to_surface(win_id);
        }
        if budget_exhausted {
            self.schedule_shape_drain_continuation();
        }
    }

    fn schedule_retired_globals_cleanup(&mut self) {
        if self.retired_globals_timer_armed {
            return;
        }
        let Some(&(_, deadline)) = self.retired_inner_globals.front() else {
            return;
        };
        let delay = deadline.saturating_duration_since(Instant::now());
        self.retired_globals_timer_armed = true;
        if let Err(err) = self.event_loop_handle.insert_source(
            Timer::from_duration(delay),
            |_, _, state: &mut Self| {
                state.retired_globals_timer_armed = false;
                state.drain_expired_retired_inner_globals();
                TimeoutAction::Drop
            },
        ) {
            self.retired_globals_timer_armed = false;
            warn!("Failed to schedule retired inner global removal: {err}");
        }
    }

    fn drain_expired_retired_inner_globals(&mut self) {
        let now = Instant::now();
        while let Some(&(_, deadline)) = self.retired_inner_globals.front() {
            if deadline > now {
                break;
            }
            if let Some((id, _)) = self.retired_inner_globals.pop_front() {
                self.compositor_state.dh.remove_global::<Self>(id);
            }
        }
        if !self.retired_inner_globals.is_empty() {
            self.schedule_retired_globals_cleanup();
        }
    }

    fn drain_all_retired_inner_globals(&mut self) {
        while let Some((id, _)) = self.retired_inner_globals.pop_front() {
            self.compositor_state.dh.remove_global::<Self>(id);
        }
    }

    /// Disables an inner Wayland global immediately and defers `remove_global`
    /// by 5 seconds so in-flight `wl_registry.bind` requests from `Xwayland` do
    /// not trigger a fatal invalid-global error.
    pub(crate) fn retire_inner_global(&mut self, id: GlobalId) {
        const RETIRE_DELAY: Duration = Duration::from_secs(5);
        self.compositor_state.dh.disable_global::<Self>(id.clone());
        self.retired_inner_globals
            .push_back((id, Instant::now() + RETIRE_DELAY));
        self.schedule_retired_globals_cleanup();
    }

    pub(crate) fn clear_outer_client_proxy_caches(&mut self) {
        if let Some(cs) = self.client_state_mut() {
            cs.relative_pointer_proxies.clear();
            cs.cursor_shape_devices.clear();
            if let Some(act) = cs.xdg_activation.as_mut() {
                act.clear_pending();
            }
            cs.pointer_enter_serials.clear();
            cs.entered_outer_pointer = None;
        }
    }

    fn teardown_outer_session_for_drop(&mut self) {
        // Destroy all outer DnD (`wl_data_source` / `wl_data_offer`),
        // `zwp_keyboard_shortcuts_inhibitor_v1`, pointer-constraint, tablet,
        // and per-pointer/activation proxies strictly BEFORE outer surfaces,
        // manager `destroy()`, outer `wl_data_device.release()`, outer
        // `wl_seat.release()`, and `HostRegistryTeardown`.
        self.teardown_dnd();
        self.clear_all_outer_keyboard_shortcuts_inhibitors();
        self.clear_all_outer_pointer_constraints();
        self.clear_all_outer_tablet_proxies();
        self.clear_all_outer_dmabuf_and_syncobj();
        self.cancel_all_outer_touches();
        self.clear_outer_client_proxy_caches();
        // Destroy outer surfaces strictly deepest-children-first (nested
        // `xdg_popup`s deepest-first before parent popups and toplevels, and
        // every toplevel's `HostXdgDialog` drops strictly before its
        // `local_window` and `HostXdgWmDialog`).
        for surface_id in self.ordered_surface_ids_for_teardown() {
            let _ = self.surfaces.remove(&surface_id);
        }
        self.surfaces.clear();
        self.surface_bimap.clear();
        if let Some(mut outer) = self.outer.take() {
            for token in outer.session_tokens.drain(..) {
                self.event_loop_handle.remove(token);
            }
            drop(outer);
        }
    }

    /// Detaches only the outer `xdg_popup` role for a still-alive override-redirect
    /// X11 window when the host compositor dismisses it via `xdg_popup.done`,
    /// preserving the `XWaylandSurface` entry so toolkits that reuse persistent OR
    /// windows (GTK, Qt, Java, Tk) remain recoverable on subsequent remaps.
    pub(crate) fn detach_outer_popup_role(&mut self, surface_id: &CompositorObjectId) {
        let children: Vec<CompositorObjectId> = self
            .surfaces
            .get(surface_id)
            .map(|surface| surface.children.iter().cloned().collect())
            .unwrap_or_default();
        for child_id in children {
            let is_or_popup = self.surfaces.get(&child_id).is_some_and(|child| {
                matches!(child.role, Some(Role::XdgPopup(_)))
                    && child
                        .x11_surface
                        .as_ref()
                        .is_some_and(|x11| x11.is_override_redirect() && x11.alive())
            });
            if is_or_popup {
                self.detach_outer_popup_role(&child_id);
            } else if self
                .surfaces
                .get(&child_id)
                .is_some_and(|child| matches!(child.role, Some(Role::XdgPopup(_))))
            {
                self.remove_surface(&child_id);
            }
        }

        self.on_dnd_surface_removed(surface_id);
        self.drop_outer_keyboard_shortcuts_inhibitors_for_surface(surface_id);
        self.drop_outer_pointer_constraints_for_surface(surface_id);
        self.drop_outer_dmabuf_feedback_for_surface(surface_id);
        self.on_surface_removed_tablet(surface_id);

        let retained_snapshot = self.surfaces.get(surface_id).and_then(|xws| {
            let buffer = xws.buffer.as_ref()?;
            let pool = self.outer.as_mut()?.client_state.pool.as_mut()?;
            let slot = buffer.active_buffer.slot();
            RetainedBuffer::from_slice(buffer.metadata, pool.raw_data_mut(&slot))
        });

        let parent_id = self.surfaces.get_mut(surface_id).and_then(|xws| {
            if xws.retained_buffer.is_none() {
                xws.retained_buffer = retained_snapshot;
            }
            xws.alpha_modifier = None;
            xws.applied_alpha_multiplier = None;
            xws.outer_viewport = None;
            xws.outer_fractional_scale = None;
            xws.outer_syncobj_surface = None;
            xws.discard_pending_dmabuf();
            xws.current_dmabuf = None;
            xws.dmabuf_force_zero_alpha = false;
            xws.preferred_fractional_scale = None;
            xws.applied_outer_buffer_scale = 1;
            xws.role = None;
            xws.local_surface = None;
            xws.buffer = None;
            xws.buffer_attached = false;
            xws.frame_callback_pending = false;
            xws.pending_frame_commit = false;
            xws.damage = FrameDamage::Empty;
            xws.children.clear();
            xws.parent_id.take()
        });

        if let Some(parent_id) = &parent_id
            && let Some(parent) = self.surfaces.get_mut(parent_id)
        {
            parent.children.remove(surface_id);
        }

        let fallback_focus = parent_id.filter(|id| self.surfaces.contains_key(id));
        if let Some(client_state) = self.client_state_mut() {
            if client_state.last_pointer_surface.as_ref() == Some(surface_id) {
                client_state.last_pointer_surface = fallback_focus.clone();
            }
            if client_state.last_pointer_press_surface.as_ref() == Some(surface_id) {
                client_state.last_pointer_press_surface = None;
            }
            if client_state.last_keyboard_surface.as_ref() == Some(surface_id) {
                client_state.last_keyboard_surface = fallback_focus;
            }
            if client_state
                .pending_popup_enter
                .as_ref()
                .is_some_and(|pending| &pending.surface_id == surface_id)
            {
                client_state.pending_popup_enter = None;
            }
        }
        self.surface_bimap.remove_by_left(surface_id);
    }

    pub(crate) fn has_mapped_popup_children(&self, surface_id: &CompositorObjectId) -> bool {
        self.surfaces.get(surface_id).is_some_and(|xws| {
            xws.children.iter().any(|child_id| {
                self.surfaces
                    .get(child_id)
                    .is_some_and(|child| matches!(child.role, Some(Role::XdgPopup(_))))
            })
        })
    }

    #[instrument(skip(self), level = "debug")]
    pub fn remove_surface(&mut self, surface_id: &CompositorObjectId) {
        let children: Vec<CompositorObjectId> = self
            .surfaces
            .get(surface_id)
            .map(|surface| surface.children.iter().cloned().collect())
            .unwrap_or_default();

        // Destroy child `xdg_popup`s strictly before this surface drops,
        // promoting still-mapped managed children to `xdg_toplevel` after parent
        // teardown, and detach surviving transient `xdg_toplevel` children so
        // closing a parent window never closes its open dialogs.
        let mut promote_children = Vec::new();
        for child_id in children {
            let is_popup = self
                .surfaces
                .get(&child_id)
                .is_some_and(|child| matches!(child.role, Some(Role::XdgPopup(_))));
            if is_popup {
                let surviving_managed = self
                    .surfaces
                    .get(&child_id)
                    .and_then(|child| child.x11_surface.clone())
                    .filter(|x11| !x11.is_override_redirect() && x11.alive() && x11.is_mapped())
                    .and_then(|x11| {
                        let inner = self
                            .compositor_surface_from_id(&child_id)
                            .filter(IsAlive::alive)?;
                        Some((child_id.clone(), inner, x11))
                    });
                if let Some(entry) = surviving_managed {
                    self.detach_outer_popup_role(&child_id);
                    promote_children.push(entry);
                } else {
                    self.remove_surface(&child_id);
                }
            } else if let Some(child) = self.surfaces.get_mut(&child_id) {
                child.parent_id = None;
                if let Some(Role::XdgToplevel(toplevel)) = &child.role {
                    toplevel.local_window.set_parent(None);
                }
            }
        }

        // Tear down any active outer DnD state and `zwp_keyboard_shortcuts_inhibitor_v1`
        // proxies strictly BEFORE dropping `XWaylandSurface` (which destroys the
        // outer `wl_surface`).
        self.on_dnd_surface_removed(surface_id);
        self.drop_outer_keyboard_shortcuts_inhibitors_for_surface(surface_id);
        self.drop_outer_pointer_constraints_for_surface(surface_id);
        self.drop_outer_dmabuf_feedback_for_surface(surface_id);
        self.on_surface_removed_tablet(surface_id);

        let inner_surface = self.compositor_surface_from_id(surface_id);
        if let Some(xws) = self.surfaces.get_mut(surface_id) {
            xws.discard_pending_dmabuf();
        }
        let removed = self.surfaces.remove(surface_id);
        if let Some(removed_surface) = &removed {
            for output_id in &removed_surface.output_ids {
                if let Some((output, _)) = self.compositor_state.outputs.get(output_id) {
                    if let Some(inner_surface) = &inner_surface {
                        output.leave(inner_surface);
                    }
                    output.cleanup();
                }
            }
            if inner_surface.is_none() && removed_surface.output_ids.is_empty() {
                self.compositor_state.cleanup_outputs();
            }
        }
        let removed_parent_id = removed.and_then(|xwayland_surface| xwayland_surface.parent_id);

        if let Some(parent_id) = &removed_parent_id
            && let Some(parent_xwayland_surface) = self.surfaces.get_mut(parent_id)
        {
            parent_xwayland_surface
                .children
                .retain(|child_surface_id| child_surface_id != surface_id);
        }

        let fallback_focus = removed_parent_id.filter(|id| self.surfaces.contains_key(id));
        if let Some(client_state) = self.client_state_mut() {
            if client_state.last_pointer_surface.as_ref() == Some(surface_id) {
                client_state.last_pointer_surface = fallback_focus.clone();
            }
            if client_state.last_pointer_press_surface.as_ref() == Some(surface_id) {
                client_state.last_pointer_press_surface = None;
            }
            if client_state.last_keyboard_surface.as_ref() == Some(surface_id) {
                client_state.last_keyboard_surface = fallback_focus;
            }
            if client_state
                .pending_popup_enter
                .as_ref()
                .is_some_and(|pending| &pending.surface_id == surface_id)
            {
                client_state.pending_popup_enter = None;
            }
        }

        // this MUST come after removing xwayland_surface, because xwayland_surface's role needs
        // to be destroyed before it's client wl_surface.
        // ultimately, the wayland object should be destroyed in order from:
        // xdg_popup/xdg_toplevel -> xdg_surface -> wl_surface
        self.surface_bimap.remove_by_left(surface_id);

        if self.outer.is_some() {
            for (child_id, inner_surface, x11_surface) in promote_children {
                if self.surfaces.contains_key(&child_id)
                    && x11_surface.alive()
                    && inner_surface.alive()
                {
                    compositor::promote_x11_surface_to_toplevel(self, &inner_surface, x11_surface)
                        .log_and_ignore(loc!());
                }
            }
        }
    }

    #[instrument(
        skip(self, keycode, state),
        fields(keycode = "<redacted>", state = "<redacted>"),
        level = "debug"
    )]
    pub(crate) fn set_key_state(
        &mut self,
        keycode: u32,
        state: KeyState,
        serial: Serial,
    ) -> Result<()> {
        let keyboard = self.compositor_state.seat.get_keyboard().location(loc!())?;

        if args::get_log_priv_data() {
            Span::current().record("keycode", field::debug(&keycode));
            Span::current().record("state", field::debug(&state));
        }

        fn filter(
            _: &mut WprsState,
            modifiers_state: &ModifiersState,
            keysym: KeysymHandle,
        ) -> FilterResult<()> {
            if args::get_log_priv_data() {
                Span::current().record("modifiers_state", field::debug(&modifiers_state));
                Span::current().record("keysym", field::debug(&keysym));
            }
            FilterResult::Forward
        }

        // our keycode is getting offset by 8 for reasons
        // see https://github.com/Smithay/smithay/pull/1536
        let x11_keycode = keycode
            .checked_add(8)
            .context(loc!(), "keycode overflow")?
            .into();
        let time =
            InputTime::from_millis(self.compositor_state.start_time.elapsed().as_millis() as u32);
        match state {
            KeyState::Pressed => {
                if !self.compositor_state.pressed_keys.insert(keycode) {
                    return Ok(());
                }
                keyboard.input::<(), _>(
                    self,
                    x11_keycode,
                    SmithayKeyState::Pressed,
                    serial,
                    time,
                    filter,
                );
            },
            KeyState::Released => {
                if !self.compositor_state.pressed_keys.remove(&keycode) {
                    return Ok(());
                }
                keyboard.input::<(), _>(
                    self,
                    x11_keycode,
                    SmithayKeyState::Released,
                    serial,
                    time,
                    filter,
                );
            },
            KeyState::Repeated => {
                // TODO(smithay): Forward `wl_keyboard::KeyState::Repeated`
                // directly to `wl_keyboard` v10+ clients once Smithay supports
                // per-binding fallback for `wl_keyboard` < 10 and atomic
                // `repeat_info` + `compositor_side_repeat` updates. Smithay
                // advertises `wl_seat` v10 and offers
                // `KeyboardHandle::input_repeat`, but `WlSurface::key_repeat`
                // silently skips `wl_keyboard` < 10 and `RepeatInfo::Disable`
                // (rate 0) neither carries a fallback rate nor distinguishes
                // compositor-side repeat from disabled repeat, so
                // `change_repeat_info(0, 0)` + `input_repeat` would drop
                // repeats for v4..9 (and mixed-version) clients. Also,
                // `input_repeat` is a no-op unless `set_compositor_side_repeat`
                // is enabled, and toggling it alongside `change_repeat_info`
                // emits duplicate `repeat_info` events. Synthesize `Released` +
                // `Pressed` so both v4..9 and v10+ clients receive repeats.
                if self.compositor_state.pressed_keys.contains(&keycode) {
                    keyboard.input::<(), _>(
                        self,
                        x11_keycode,
                        SmithayKeyState::Released,
                        serial,
                        time,
                        filter,
                    );
                }
                keyboard.input::<(), _>(
                    self,
                    x11_keycode,
                    SmithayKeyState::Pressed,
                    serial,
                    time,
                    filter,
                );
                self.compositor_state.pressed_keys.insert(keycode);
            },
        }

        Ok(())
    }

    pub(crate) fn release_all_pressed_keys(&mut self) -> Result<()> {
        let pressed: Vec<u32> = self.compositor_state.pressed_keys.iter().copied().collect();
        for keycode in pressed {
            self.set_key_state(keycode, KeyState::Released, SERIAL_COUNTER.next_serial())
                .location(loc!())?;
        }
        Ok(())
    }

    pub(crate) fn compositor_surface_from_id(
        &self,
        compositor_surface_id: &CompositorObjectId,
    ) -> Option<CompositorWlSurface> {
        let client = self.dh.get_client(compositor_surface_id.clone()).ok()?;
        client
            .object_from_protocol_id(&self.dh, compositor_surface_id.protocol_id())
            .ok()
    }

    pub fn compositor_surface_from_client_surface(
        &self,
        client_surface: &ClientWlSurface,
    ) -> Option<CompositorWlSurface> {
        let compositor_surface_id = self.surface_bimap.get_by_right(&client_surface.id())?;
        self.compositor_surface_from_id(compositor_surface_id)
    }

    pub(crate) fn enter_surfaces_on_output(&self, output_id: u32, output: &Output) {
        for (surface_id, xwayland_surface) in &self.surfaces {
            if xwayland_surface.output_ids.contains(&output_id)
                && let Some(surface) = self.compositor_surface_from_id(surface_id)
            {
                output.enter(&surface);
            }
        }
    }

    pub(crate) fn remove_output_from_surfaces(&mut self, output_id: u32, output: Option<&Output>) {
        let surface_ids: Vec<_> = self.surfaces.keys().cloned().collect();
        for surface_id in surface_ids {
            if let Some(output) = output
                && let Some(surface) = self.compositor_surface_from_id(&surface_id)
            {
                output.leave(&surface);
            }
            if let Some(xwayland_surface) = self.surfaces.get_mut(&surface_id) {
                xwayland_surface.output_ids.remove(&output_id);
            }
        }
    }

    pub fn sync_surface_outputs(&mut self, surface: &ClientWlSurface) {
        let (Some(compositor_surface), Some(outputs)) = (
            self.compositor_surface_from_client_surface(surface),
            surface.data::<SurfaceData<()>>().map(SurfaceData::outputs),
        ) else {
            return;
        };

        let new_ids: HashSet<u32> = HashSet::from_iter(outputs.filter_map(|output| {
            output
                .data::<OutputData>()
                .map(|data| data.with_output_info(|info| info.id))
        }));

        let output_rects = self.compositor_state.output_logical_rects();
        let Some(compositor_surface_id) = self.surface_bimap.get_by_right(&surface.id()).cloned()
        else {
            return;
        };
        let has_popup_children = self.has_mapped_popup_children(&compositor_surface_id);
        let Some(xwayland_surface) = self.surfaces.get_mut(&compositor_surface_id) else {
            return;
        };

        compositor_utils::update_surface_outputs(
            &compositor_surface,
            &new_ids,
            &xwayland_surface.output_ids,
            |id| {
                self.compositor_state
                    .outputs
                    .get(id)
                    .map(|(output, _)| output)
            },
        );

        xwayland_surface.output_ids = new_ids;
        let single_output_pref = (xwayland_surface.output_ids.len() == 1)
            .then(|| {
                let id = *xwayland_surface.output_ids.iter().next()?;
                Some((id, xwayland_surface.preferred_fractional_scale?))
            })
            .flatten();

        // When a configured toplevel with no active child popups moves onto a
        // different output, move its X11 geometry into that output so
        // RandR-aware apps query the right monitor bounds.
        if let Some(Role::XdgToplevel(toplevel)) = &xwayland_surface.role
            && toplevel.configured
            && !has_popup_children
            && let Some(x11_surface) = &xwayland_surface.x11_surface
        {
            let geo = x11_root_geometry(x11_surface);
            if compositor::toplevel_needs_output_reposition(
                &output_rects,
                &xwayland_surface.output_ids,
                geo,
            ) {
                let new_loc = compositor::compute_toplevel_x11_location(
                    &output_rects,
                    &xwayland_surface.output_ids,
                    (geo.size.w, geo.size.h),
                    false,
                );
                x11_surface
                    .configure(Rectangle::new(new_loc.into_smithay(), geo.size))
                    .log_and_ignore(loc!());
            }
        }
        if let Some((output_id, pref_scale)) = single_output_pref {
            self.compositor_state
                .output_fractional_scales
                .insert(output_id, pref_scale);
            self.recompute_xwayland_client_scale();
        }
    }
}

impl Drop for WprsState {
    fn drop(&mut self) {
        self.stop_portal_settings_watcher();
        self.stop_outer_reconnect_driver();
        self.stop_x11_shape_mirror();
        self.teardown_outer_session_for_drop();
        self.drain_all_retired_inner_globals();
        for token in self.registration_tokens.drain(..) {
            self.event_loop_handle.remove(token);
        }
    }
}

pub fn xsurface_from_client_surface<'a>(
    surface_bimap: &BiMap<CompositorObjectId, ClientObjectId>,
    surfaces: &'a mut HashMap<CompositorObjectId, XWaylandSurface>,
    surface: &ClientWlSurface,
) -> Option<&'a mut XWaylandSurface> {
    debug!(
        "xsurface_from_client_surface, {:?}, {:?}",
        surface.id(),
        surfaces
    );
    let compositor_surface_id = surface_bimap.get_by_right(&surface.id())?;
    surfaces.get_mut(compositor_surface_id)
}

pub fn xsurface_from_x11_surface<'a>(
    surfaces: &'a mut HashMap<CompositorObjectId, XWaylandSurface>,
    surface: &X11Surface,
) -> Option<&'a mut XWaylandSurface> {
    surfaces.values_mut().find(|xws| {
        xws.x11_surface
            .as_ref()
            .map(|s| s == surface)
            .unwrap_or(false)
    })
}
