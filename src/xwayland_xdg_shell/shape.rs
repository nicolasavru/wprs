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

//! X11 `SHAPE` extension tracking, frame input mirroring, alpha masking, and
//! Wayland input-region translation for `Xwayland` windows.
//!
//! `Xwayland`'s `wl_shm` backend always allocates `XRGB8888` buffers for
//! depth-24 windows even when `wBoundingShape` is set, and does not derive
//! Wayland input regions from `SK::BOUNDING`. In addition, upstream
//! `smithay::xwayland::X11Wm` reparents managed windows into frame windows
//! without mirroring client X11 `SHAPE` masks or subscribing to
//! `shape::NotifyEvent`.
//!
//! This module:
//! 1. Mirrors the client window's effective X11 input shape
//!    (`SK::BOUNDING ∩ SK::INPUT`) onto the reparented frame window's
//!    `SK::INPUT` mask without setting `SK::BOUNDING` on the frame (so
//!    expanding/moving a window's shape and painting immediately never races
//!    with and gets clipped by a stale frame bounding mask).
//!    TODO: Simplify frame input mirroring once upstream
//!    `smithay::xwayland::X11Wm` mirrors client X11 `SHAPE` masks onto its
//!    reparented frame windows.
//! 2. Tracks active `SK::BOUNDING` and custom `SK::INPUT` rectangle lists for
//!    both managed and override-redirect windows so `xwayland-xdg-shell` can
//!    promote shaped buffers to `ARGB8888` with `alpha = 0` outside the
//!    bounding shape and synthesize accurate Wayland `input_region`s.

use std::collections::HashMap;
use std::collections::HashSet;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::sync::Arc;

use calloop::Interest;
use calloop::LoopHandle;
use calloop::Mode;
use calloop::RegistrationToken;
use calloop::generic::Generic;
use x11rb::connection::Connection;
use x11rb::errors::ConnectionError;
use x11rb::errors::ReplyError;
use x11rb::protocol::Event;
use x11rb::protocol::shape;
use x11rb::protocol::shape::SK;
use x11rb::protocol::shape::SO;
use x11rb::protocol::xproto::ConnectionExt;
use x11rb::protocol::xproto::Rectangle as X11Rectangle;
use x11rb::rust_connection::RustConnection;

use crate::buffer_pointer::BufferPointer;
use crate::prelude::*;
use crate::serialization::geometry::Rectangle as SerRectangle;
#[cfg(test)]
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::RectangleKind;
use crate::serialization::wayland::Region;
use crate::serialization::wayland::RegionRect;
use crate::xwayland_xdg_shell::WprsState;

/// Snapshot of an `XWaylandSurface`'s latest committed unmasked pixels held
/// while an X11 `SK::BOUNDING` shape is active so dynamic reshapes or unshapes
/// update outer pixels without requiring an X11 repaint.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct RetainedBuffer {
    pub(crate) metadata: BufferMetadata,
    pub(crate) pixels: Vec<u8>,
}

impl RetainedBuffer {
    /// Returns `stride * height` in bytes for `metadata`, or `None` if any
    /// dimension is non-positive or overflows `usize`.
    pub(crate) fn byte_len(metadata: BufferMetadata) -> Option<usize> {
        let _width = usize::try_from(metadata.width).ok().filter(|&w| w > 0)?;
        let stride = usize::try_from(metadata.stride).ok().filter(|&s| s > 0)?;
        let height = usize::try_from(metadata.height).ok().filter(|&h| h > 0)?;
        stride.checked_mul(height)
    }

    /// Copies the first `stride * height` bytes from `raw` into a
    /// [`RetainedBuffer`], returning `None` if `raw` is shorter or empty.
    pub(crate) fn from_slice(metadata: BufferMetadata, raw: &[u8]) -> Option<Self> {
        let len = Self::byte_len(metadata)?;
        if len == 0 || raw.len() < len {
            return None;
        }
        Some(Self {
            metadata,
            pixels: raw[..len].to_vec(),
        })
    }

    /// Copies a full frame from `data` into a newly allocated
    /// [`RetainedBuffer`].
    pub(crate) fn from_buffer_pointer(
        metadata: BufferMetadata,
        data: BufferPointer<u8>,
    ) -> Result<Self> {
        metadata.validate().location(loc!())?;
        let len = Self::byte_len(metadata).context(loc!(), "Retained buffer size overflow.")?;
        if data.len() < len {
            bail!(
                "Buffer data shorter than metadata ({} < {len}).",
                data.len()
            );
        }
        let mut pixels = vec![0u8; len];
        let (src, _) = data.split_at(len);
        src.copy_to_nonoverlapping(&mut pixels);
        Ok(Self { metadata, pixels })
    }

    /// Updates `self` in place from `data`, reallocating if dimensions, stride,
    /// or format changed.
    pub(crate) fn update_from_buffer_pointer(
        &mut self,
        metadata: BufferMetadata,
        data: BufferPointer<u8>,
    ) -> Result<()> {
        metadata.validate().location(loc!())?;
        let len = Self::byte_len(metadata).context(loc!(), "Retained buffer size overflow.")?;
        if data.len() < len {
            bail!(
                "Buffer data shorter than metadata ({} < {len}).",
                data.len()
            );
        }
        let (src, _) = data.split_at(len);
        self.metadata = metadata;
        self.pixels.resize(len, 0);
        src.copy_to_nonoverlapping(&mut self.pixels);
        Ok(())
    }
}

/// Action to synchronize a reparented frame window's `SK::INPUT` mask with its
/// client window's effective X11 shape (`SK::BOUNDING ∩ SK::INPUT`).
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum FrameInputShapeAction {
    Reset { frame_win: u32 },
    FromBounding { frame_win: u32, client_win: u32 },
    FromInput { frame_win: u32, client_win: u32 },
    FromBoundingAndInput { frame_win: u32, client_win: u32 },
}

/// Computes the default unshaped X11 bounding/input rectangle for a window of
/// interior size `(width, height)` and `border_width`.
pub(crate) fn default_window_shape_rect(
    width: u16,
    height: u16,
    border_width: u16,
) -> X11Rectangle {
    let bw_i16 = i16::try_from(border_width).unwrap_or(i16::MAX);
    let twice_bw = border_width.saturating_mul(2);
    X11Rectangle {
        x: -bw_i16,
        y: -bw_i16,
        width: width.saturating_add(twice_bw),
        height: height.saturating_add(twice_bw),
    }
}

fn x11_rect_eq(a: X11Rectangle, b: X11Rectangle) -> bool {
    a.x == b.x && a.y == b.y && a.width == b.width && a.height == b.height
}

/// Returns `true` when `input_rects` (from `shape::get_rectangles(..., SK::INPUT)`)
/// represents an explicit non-default input shape that must be mirrored onto
/// the reparented frame window.
///
/// Copying a default full-window `SK::INPUT` rectangle onto `frame_win` would
/// freeze the frame's input mask at its initial size when a normal rectangular
/// window is resized. When `bounding_extents` is `Some(extents)` (the window
/// has a custom bounding shape), an unset `SK::INPUT` may also be reported by
/// the X server as either the window rectangle or the bounding extents box, so
/// both single-rectangle defaults are treated as unset.
pub(crate) fn should_mirror_initial_input_shape(
    input_rects: &[X11Rectangle],
    width: u16,
    height: u16,
    border_width: u16,
    bounding_extents: Option<X11Rectangle>,
) -> bool {
    let [single] = input_rects else {
        return true;
    };
    let default_rect = default_window_shape_rect(width, height, border_width);
    if x11_rect_eq(*single, default_rect) {
        return false;
    }
    if bounding_extents.is_some_and(|extents| x11_rect_eq(*single, extents)) {
        return false;
    }
    true
}

/// Plans how a reparented frame window's `SK::INPUT` mask should reflect its
/// client window's active `SK::BOUNDING` and custom `SK::INPUT` shapes.
pub(crate) fn plan_frame_input_shape(
    frame_win: Option<u32>,
    client_win: u32,
    has_bounding: bool,
    has_custom_input: bool,
) -> Option<FrameInputShapeAction> {
    let frame_win = frame_win?;
    Some(match (has_bounding, has_custom_input) {
        (false, false) => FrameInputShapeAction::Reset { frame_win },
        (true, false) => FrameInputShapeAction::FromBounding {
            frame_win,
            client_win,
        },
        (false, true) => FrameInputShapeAction::FromInput {
            frame_win,
            client_win,
        },
        (true, true) => FrameInputShapeAction::FromBoundingAndInput {
            frame_win,
            client_win,
        },
    })
}

/// Applies an X11 `SK::BOUNDING` rectangle list to raw BGRA/BGRX pixels in
/// `src`, writing premultiplied `ARGB8888` pixels into `dst`.
///
/// Pixels outside `bounding_rects` are zeroed (`[0, 0, 0, 0]`). Pixels inside
/// `bounding_rects` are copied from `src`, with alpha forced to `0xFF` when
/// `force_opaque_alpha` is `true` (for `Xrgb8888` source buffers whose X byte
/// is undefined).
pub(crate) fn apply_bounding_shape_mask(
    src: &[u8],
    dst: &mut [u8],
    width: i32,
    height: i32,
    stride: i32,
    force_opaque_alpha: bool,
    bounding_rects: &[X11Rectangle],
) {
    let (Ok(w), Ok(h), Ok(s)) = (
        usize::try_from(width),
        usize::try_from(height),
        usize::try_from(stride),
    ) else {
        return;
    };
    let Some(row_bytes) = w.checked_mul(4) else {
        return;
    };
    let Some(byte_len) = s.checked_mul(h) else {
        return;
    };
    if row_bytes > s || byte_len > src.len() || byte_len > dst.len() {
        return;
    }

    dst[..byte_len].fill(0);
    for rect in bounding_rects {
        let x0 = i32::from(rect.x).clamp(0, width) as usize;
        let y0 = i32::from(rect.y).clamp(0, height) as usize;
        let x1 = (i32::from(rect.x) + i32::from(rect.width)).clamp(0, width) as usize;
        let y1 = (i32::from(rect.y) + i32::from(rect.height)).clamp(0, height) as usize;
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        for y in y0..y1 {
            let row_start = y * s;
            let col_start = row_start + x0 * 4;
            let col_end = row_start + x1 * 4;
            let dst_slice = &mut dst[col_start..col_end];
            dst_slice.copy_from_slice(&src[col_start..col_end]);
            if force_opaque_alpha {
                for px in dst_slice.as_chunks_mut::<4>().0 {
                    px[3] = 0xFF;
                }
            }
        }
    }
}

/// Builds a masked `ARGB8888` [`RetainedBuffer`] from `unmasked` and
/// `bounding_rects`.
#[cfg(test)]
pub(crate) fn masked_retained_buffer(
    unmasked: &RetainedBuffer,
    bounding_rects: &[X11Rectangle],
) -> Option<RetainedBuffer> {
    let byte_len = RetainedBuffer::byte_len(unmasked.metadata)?;
    if unmasked.pixels.len() < byte_len {
        return None;
    }
    let mut pixels = vec![0u8; byte_len];
    apply_bounding_shape_mask(
        &unmasked.pixels,
        &mut pixels,
        unmasked.metadata.width,
        unmasked.metadata.height,
        unmasked.metadata.stride,
        unmasked.metadata.format != BufferFormat::Argb8888,
        bounding_rects,
    );
    Some(RetainedBuffer {
        metadata: BufferMetadata {
            format: BufferFormat::Argb8888,
            ..unmasked.metadata
        },
        pixels,
    })
}

fn scaled_region_rect(x0: i32, y0: i32, x1: i32, y1: i32, scale: i32) -> Option<RegionRect> {
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let scale = scale.max(1);
    let sx0 = x0.div_euclid(scale);
    let sy0 = y0.div_euclid(scale);
    let sx1 = (x1 + scale - 1).div_euclid(scale);
    let sy1 = (y1 + scale - 1).div_euclid(scale);
    let w = sx1 - sx0;
    let h = sy1 - sy0;
    if w <= 0 || h <= 0 {
        return None;
    }
    Some(RegionRect {
        kind: RectangleKind::Add,
        rect: SerRectangle::new(sx0, sy0, w, h),
    })
}

/// Computes the Wayland surface-local input [`Region`] induced by an X11
/// window's active `SK::BOUNDING` and/or custom `SK::INPUT` shapes
/// (`bounding ∩ input`).
///
/// Returns `None` when neither shape is active so callers preserve `Xwayland`'s
/// own `wl_surface` input region.
pub(crate) fn x11_shape_input_region(
    bounding_rects: Option<&[X11Rectangle]>,
    input_rects: Option<&[X11Rectangle]>,
    buffer_scale: i32,
) -> Option<Region> {
    match (bounding_rects, input_rects) {
        (None, None) => None,
        (Some(rects), None) | (None, Some(rects)) => {
            let region_rects = rects.iter().filter_map(|r| {
                let x0 = i32::from(r.x);
                let y0 = i32::from(r.y);
                let x1 = x0 + i32::from(r.width);
                let y1 = y0 + i32::from(r.height);
                scaled_region_rect(x0, y0, x1, y1, buffer_scale)
            });
            Some(Region::from_rects(region_rects))
        },
        (Some(bounding), Some(input)) => {
            let mut intersected = Vec::new();
            for b in bounding {
                let bx0 = i32::from(b.x);
                let by0 = i32::from(b.y);
                let bx1 = bx0 + i32::from(b.width);
                let by1 = by0 + i32::from(b.height);
                for i in input {
                    let ix0 = i32::from(i.x);
                    let iy0 = i32::from(i.y);
                    let ix1 = ix0 + i32::from(i.width);
                    let iy1 = iy0 + i32::from(i.height);
                    if let Some(rr) = scaled_region_rect(
                        bx0.max(ix0),
                        by0.max(iy0),
                        bx1.min(ix1),
                        by1.min(iy1),
                        buffer_scale,
                    ) {
                        intersected.push(rr);
                    }
                }
            }
            Some(Region::from_rects(intersected))
        },
    }
}

fn apply_frame_input_shape(
    conn: &RustConnection,
    action: FrameInputShapeAction,
) -> std::result::Result<(), ConnectionError> {
    match action {
        FrameInputShapeAction::Reset { frame_win } => {
            shape::mask(conn, SO::SET, SK::INPUT, frame_win, 0, 0, x11rb::NONE)?.ignore_error();
        },
        FrameInputShapeAction::FromBounding {
            frame_win,
            client_win,
        } => {
            shape::combine(
                conn,
                SO::SET,
                SK::INPUT,
                SK::BOUNDING,
                frame_win,
                0,
                0,
                client_win,
            )?
            .ignore_error();
        },
        FrameInputShapeAction::FromInput {
            frame_win,
            client_win,
        } => {
            shape::combine(
                conn,
                SO::SET,
                SK::INPUT,
                SK::INPUT,
                frame_win,
                0,
                0,
                client_win,
            )?
            .ignore_error();
        },
        FrameInputShapeAction::FromBoundingAndInput {
            frame_win,
            client_win,
        } => {
            shape::combine(
                conn,
                SO::SET,
                SK::INPUT,
                SK::BOUNDING,
                frame_win,
                0,
                0,
                client_win,
            )?
            .ignore_error();
            shape::combine(
                conn,
                SO::INTERSECT,
                SK::INPUT,
                SK::INPUT,
                frame_win,
                0,
                0,
                client_win,
            )?
            .ignore_error();
        },
    }
    Ok(())
}

#[derive(Debug)]
struct X11ConnFd(Arc<RustConnection>);

impl AsFd for X11ConnFd {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.stream().as_fd()
    }
}

#[derive(Debug, Default)]
pub(crate) struct TrackedWindowShape {
    pub(crate) frame_win: Option<u32>,
    pub(crate) bounding_rects: Option<Vec<X11Rectangle>>,
    pub(crate) input_rects: Option<Vec<X11Rectangle>>,
}

#[derive(Debug, Default, Clone, Copy)]
struct PendingShapeUpdate {
    bounding: Option<bool>,
    input: Option<bool>,
}

/// Mirrors X11 `SHAPE` bounding and input masks onto reparented frame windows
/// and caches each shaped window's rectangle lists for Wayland alpha masking
/// and input-region synthesis.
#[derive(Debug)]
pub(crate) struct X11ShapeMirror {
    conn: Arc<RustConnection>,
    tracked_windows: HashMap<u32, TrackedWindowShape>,
    source_token: Option<RegistrationToken>,
}

impl X11ShapeMirror {
    /// Connects to the `Xwayland` display, checks `SHAPE` extension support,
    /// and registers a non-blocking `calloop` event source for `shape::NotifyEvent`.
    ///
    /// Returns `None` without failing startup if the connection or `SHAPE`
    /// extension is unavailable.
    pub(crate) fn connect_and_register(
        display_number: u32,
        loop_handle: &LoopHandle<'static, WprsState>,
    ) -> Option<Self> {
        let display_name = format!(":{display_number}");
        let (conn, _screen_num) = match RustConnection::connect(Some(&display_name)) {
            Ok(pair) => pair,
            Err(err) => {
                warn!(
                    display = %display_name,
                    "Failed to connect X11 SHAPE mirror; disabling SHAPE mirroring: {err}"
                );
                return None;
            },
        };

        let version = match shape::query_version(&conn)
            .map_err(ReplyError::from)
            .and_then(x11rb::cookie::Cookie::reply)
        {
            Ok(reply) => reply,
            Err(err) => {
                warn!(
                    display = %display_name,
                    "X11 SHAPE extension unavailable; disabling SHAPE mirroring: {err}"
                );
                return None;
            },
        };
        debug!(
            display = %display_name,
            major = version.major_version,
            minor = version.minor_version,
            "Initialized X11 SHAPE mirror."
        );

        let conn = Arc::new(conn);
        let source = Generic::new(X11ConnFd(Arc::clone(&conn)), Interest::READ, Mode::Level);
        let source_token =
            match loop_handle.insert_source(source, |readiness, _fd, state: &mut WprsState| {
                Ok(state.dispatch_x11_shape_events(readiness.error))
            }) {
                Ok(token) => token,
                Err(err) => {
                    warn!("Failed to register X11 SHAPE mirror event source: {err}");
                    return None;
                },
            };

        Some(Self {
            conn,
            tracked_windows: HashMap::new(),
            source_token: Some(source_token),
        })
    }

    pub(crate) fn take_source_token(&mut self) -> Option<RegistrationToken> {
        self.source_token.take()
    }

    pub(crate) fn is_tracking(&self, client_win: u32) -> bool {
        self.tracked_windows.contains_key(&client_win)
    }

    pub(crate) fn window_shape(
        &self,
        client_win: u32,
    ) -> Option<(Option<&[X11Rectangle]>, Option<&[X11Rectangle]>)> {
        let tracked = self.tracked_windows.get(&client_win)?;
        Some((
            tracked.bounding_rects.as_deref(),
            tracked.input_rects.as_deref(),
        ))
    }

    /// Drains all buffered and socket-ready X11 events without blocking,
    /// coalesces bursts of `shape::NotifyEvent`s per window, mirrors updates
    /// onto reparented frame windows, refreshes cached rectangle lists, and
    /// returns the set of client window IDs whose shapes changed.
    pub(crate) fn drain_events(&mut self) -> std::result::Result<HashSet<u32>, ConnectionError> {
        let mut changed_windows = HashSet::new();

        loop {
            let mut batch: HashMap<u32, PendingShapeUpdate> = HashMap::new();
            while let Some(event) = self.conn.poll_for_event()? {
                match event {
                    Event::ShapeNotify(notify) => {
                        if !self.tracked_windows.contains_key(&notify.affected_window) {
                            continue;
                        }
                        match notify.shape_kind {
                            SK::BOUNDING => {
                                batch.entry(notify.affected_window).or_default().bounding =
                                    Some(notify.shaped);
                            },
                            SK::INPUT => {
                                batch.entry(notify.affected_window).or_default().input =
                                    Some(notify.shaped);
                            },
                            _ => {},
                        }
                    },
                    Event::Error(err) => {
                        debug!("Ignoring transient X11 SHAPE mirror error: {err:?}");
                    },
                    _ => {},
                }
            }

            if batch.is_empty() {
                break;
            }

            let mut pending_rect_queries = Vec::new();
            let mut updated_windows = Vec::new();

            for (client_win, update) in batch {
                let Some(tracked) = self.tracked_windows.get_mut(&client_win) else {
                    continue;
                };

                if let Some(shaped) = update.bounding {
                    if shaped {
                        let cookie = shape::get_rectangles(&*self.conn, client_win, SK::BOUNDING)?;
                        pending_rect_queries.push((client_win, SK::BOUNDING, cookie));
                    } else {
                        tracked.bounding_rects = None;
                        changed_windows.insert(client_win);
                    }
                }

                if let Some(shaped) = update.input {
                    if shaped {
                        let cookie = shape::get_rectangles(&*self.conn, client_win, SK::INPUT)?;
                        pending_rect_queries.push((client_win, SK::INPUT, cookie));
                    } else {
                        tracked.input_rects = None;
                        changed_windows.insert(client_win);
                    }
                }
                updated_windows.push(client_win);
            }

            if !pending_rect_queries.is_empty() {
                self.conn.flush()?;
            }

            for (client_win, kind, cookie) in pending_rect_queries {
                match cookie.reply() {
                    Ok(reply) => {
                        if let Some(tracked) = self.tracked_windows.get_mut(&client_win) {
                            if kind == SK::BOUNDING {
                                tracked.bounding_rects = Some(reply.rectangles);
                            } else if kind == SK::INPUT {
                                tracked.input_rects = Some(reply.rectangles);
                            }
                            changed_windows.insert(client_win);
                        }
                    },
                    Err(ReplyError::ConnectionError(err)) => return Err(err),
                    Err(ReplyError::X11Error(err)) => {
                        debug!(
                            client_win,
                            ?kind,
                            "Ignoring X11 error reading updated SHAPE rectangles: {err:?}"
                        );
                    },
                }
            }

            let mut sent_frame_requests = false;
            for client_win in updated_windows {
                if let Some(tracked) = self.tracked_windows.get(&client_win)
                    && let Some(action) = plan_frame_input_shape(
                        tracked.frame_win,
                        client_win,
                        tracked.bounding_rects.is_some(),
                        tracked.input_rects.is_some(),
                    )
                {
                    apply_frame_input_shape(&self.conn, action)?;
                    sent_frame_requests = true;
                }
            }
            if sent_frame_requests {
                self.conn.flush()?;
            }
        }

        Ok(changed_windows)
    }

    fn track_window_inner(
        &mut self,
        client_win: u32,
        frame_win: Option<u32>,
    ) -> std::result::Result<HashSet<u32>, ConnectionError> {
        self.tracked_windows.insert(
            client_win,
            TrackedWindowShape {
                frame_win,
                bounding_rects: None,
                input_rects: None,
            },
        );

        // Subscribe to `ShapeNotify` BEFORE querying current extents so updates
        // racing with the initial query are delivered as events instead of lost.
        shape::select_input(&*self.conn, client_win, true)?.ignore_error();
        let extents_cookie = shape::query_extents(&*self.conn, client_win)?;
        let input_rects_cookie = shape::get_rectangles(&*self.conn, client_win, SK::INPUT)?;
        let geo_cookie = self.conn.get_geometry(client_win)?;

        let extents_res = extents_cookie.reply();
        let input_rects_res = input_rects_cookie.reply();
        let geo_res = geo_cookie.reply();

        let (extents, input_rects, geo) = match (extents_res, input_rects_res, geo_res) {
            (Ok(extents), Ok(input_rects), Ok(geo)) => (extents, input_rects, geo),
            (Err(ReplyError::ConnectionError(err)), _, _)
            | (_, Err(ReplyError::ConnectionError(err)), _)
            | (_, _, Err(ReplyError::ConnectionError(err))) => return Err(err),
            (ext_r, inp_r, geo_r) => {
                debug!(
                    client_win,
                    ?frame_win,
                    extents_err = ?ext_r.err(),
                    input_rects_err = ?inp_r.err(),
                    geo_err = ?geo_r.err(),
                    "Skipping X11 SHAPE sync for concurrently destroyed window."
                );
                self.tracked_windows.remove(&client_win);
                return self.drain_events();
            },
        };

        let bounding_rects = if extents.bounding_shaped {
            let rects_res = shape::get_rectangles(&*self.conn, client_win, SK::BOUNDING)?.reply();
            match rects_res {
                Ok(reply) => Some(reply.rectangles),
                Err(ReplyError::ConnectionError(err)) => return Err(err),
                Err(ReplyError::X11Error(err)) => {
                    debug!(
                        client_win,
                        "Skipping initial bounding SHAPE rects for destroyed window: {err:?}"
                    );
                    self.tracked_windows.remove(&client_win);
                    return self.drain_events();
                },
            }
        } else {
            None
        };

        let bounding_extents = extents.bounding_shaped.then_some(X11Rectangle {
            x: extents.bounding_shape_extents_x,
            y: extents.bounding_shape_extents_y,
            width: extents.bounding_shape_extents_width,
            height: extents.bounding_shape_extents_height,
        });
        let custom_input_rects = if should_mirror_initial_input_shape(
            &input_rects.rectangles,
            geo.width,
            geo.height,
            geo.border_width,
            bounding_extents,
        ) {
            Some(input_rects.rectangles)
        } else {
            None
        };

        let applied_frame_shape = if let Some(action) = plan_frame_input_shape(
            frame_win,
            client_win,
            bounding_rects.is_some(),
            custom_input_rects.is_some(),
        ) && !matches!(action, FrameInputShapeAction::Reset { .. })
        {
            apply_frame_input_shape(&self.conn, action)?;
            true
        } else {
            false
        };

        if let Some(tracked) = self.tracked_windows.get_mut(&client_win) {
            tracked.bounding_rects = bounding_rects;
            tracked.input_rects = custom_input_rects;
        }

        if applied_frame_shape {
            // Round-trip sync so `Xwayland` applies the mirrored frame input
            // shape before Smithay sends `MapWindow(frame_win)` on its separate
            // XWM connection.
            match self.conn.get_input_focus()?.reply() {
                Ok(_) => {},
                Err(ReplyError::ConnectionError(err)) => return Err(err),
                Err(ReplyError::X11Error(err)) => {
                    debug!("Ignoring X11 error during SHAPE sync barrier: {err:?}");
                },
            }
        } else {
            self.conn.flush()?;
        }

        self.drain_events()
    }

    /// Starts tracking `client_win` (and optional reparented `frame_win`),
    /// mirroring any pre-existing bounding or custom input shape onto
    /// `frame_win` and caching its rectangle lists.
    ///
    /// Returns `None` if the underlying X11 connection died and should be torn
    /// down; otherwise returns any other client window IDs whose shapes changed
    /// while draining queued events.
    pub(crate) fn track_window(
        &mut self,
        client_win: u32,
        frame_win: Option<u32>,
    ) -> Option<HashSet<u32>> {
        match self.track_window_inner(client_win, frame_win) {
            Ok(changed) => Some(changed),
            Err(err) => {
                debug!("X11 SHAPE mirror connection failed while tracking window: {err}");
                None
            },
        }
    }

    fn untrack_window_inner(
        &mut self,
        client_win: u32,
    ) -> std::result::Result<HashSet<u32>, ConnectionError> {
        if self.tracked_windows.remove(&client_win).is_none() {
            return Ok(HashSet::new());
        }
        shape::select_input(&*self.conn, client_win, false)?.ignore_error();
        self.conn.flush()?;
        self.drain_events()
    }

    /// Stops tracking `client_win` after it unmaps or is destroyed.
    ///
    /// Returns `None` if the underlying X11 connection died and should be torn
    /// down; otherwise returns any other client window IDs whose shapes changed
    /// while draining queued events.
    pub(crate) fn untrack_window(&mut self, client_win: u32) -> Option<HashSet<u32>> {
        match self.untrack_window_inner(client_win) {
            Ok(changed) => Some(changed),
            Err(err) => {
                debug!("X11 SHAPE mirror connection failed while untracking window: {err}");
                None
            },
        }
    }
}

#[cfg(test)]
#[path = "shape_tests.rs"]
mod tests;
