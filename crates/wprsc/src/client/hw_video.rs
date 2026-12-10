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

//! Host Wayland `zwp_linux_dmabuf_v1` probing and zero-copy `NV12` presentation
//! for hardware-decoded video frames (`VK_KHR_video_decode_*`).

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::fd::AsFd;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::Region as SctkRegion;
use smithay_client_toolkit::compositor::Surface;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::Backend;
use smithay_client_toolkit::reexports::client::backend::ObjectData;
use smithay_client_toolkit::reexports::client::backend::ObjectId;
use smithay_client_toolkit::reexports::client::backend::protocol::Message;
use smithay_client_toolkit::reexports::client::backend::protocol::same_interface;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform;
use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor::WlSubcompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_subsurface::WlSubsurface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport::WpViewport;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
use wprs_proto::prelude::*;
use wprs_proto::serialization::framing::TileRect;
use wprs_proto::serialization::geometry::Point;
use wprs_proto::serialization::geometry::Size;
use wprs_proto::serialization::wayland::BufferMetadata;
use wprs_proto::serialization::wayland::LocalDmabufFormat;
use wprs_proto::serialization::wayland::LocalDmabufHostCaps;
use wprs_proto::serialization::wayland::MAX_LOCAL_DMABUF_FORMATS;
use wprs_proto::serialization::wayland::ViewportState;

use crate::client::RemoteBufferState;
use crate::client::WprsClientState;
use crate::client::smithay_handlers::SubSurfaceData;
use crate::local_dmabuf::HostDmabufParamsFactory;
use crate::local_dmabuf::host_caps_from_format_pairs;
use crate::video::vulkan_decode::HwDecodedVideoFrame;
use crate::video::vulkan_decode::HwVideoSlotLease;

/// Upper bound on host `zwp_linux_dmabuf_feedback_v1.format_table` read size
/// during startup probing (4 MiB = 262,144 16-byte format entries).
const MAX_FORMAT_TABLE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Default)]
struct DmabufProbeState {
    v3_pairs: Vec<(u32, u64)>,
    main_device: Option<u64>,
    table_entries: Vec<(u32, u64)>,
    pending_tranche: Vec<u16>,
    tranches: Vec<Vec<u16>>,
    feedback_done: bool,
}

impl Dispatch<ZwpLinuxDmabufV1, ()> for DmabufProbeState {
    fn event(
        state: &mut Self,
        proxy: &ZwpLinuxDmabufV1,
        event: zwp_linux_dmabuf_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zwp_linux_dmabuf_v1::Event::Modifier {
            format,
            modifier_hi,
            modifier_lo,
        } = event
            && proxy.version() < 4
        {
            let modifier = (u64::from(modifier_hi) << 32) | u64::from(modifier_lo);
            state.v3_pairs.push((format, modifier));
        }
    }
}

impl Dispatch<ZwpLinuxDmabufFeedbackV1, ()> for DmabufProbeState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpLinuxDmabufFeedbackV1,
        event: zwp_linux_dmabuf_feedback_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_linux_dmabuf_feedback_v1::Event::MainDevice { device } => {
                if let Ok(bytes) = <[u8; 8]>::try_from(device.as_slice()) {
                    let dev = u64::from_ne_bytes(bytes);
                    state.main_device = (dev != 0).then_some(dev);
                }
            },
            zwp_linux_dmabuf_feedback_v1::Event::FormatTable { fd, size } => {
                let len = size as usize;
                if len > 0 && len <= MAX_FORMAT_TABLE_BYTES && len.is_multiple_of(16) {
                    let mut buf = vec![0u8; len];
                    let mut file = File::from(fd);
                    if file.read_exact(&mut buf).is_ok() {
                        state.table_entries.clear();
                        state.table_entries.reserve(len / 16);
                        for chunk in buf.as_chunks::<16>().0 {
                            let fourcc =
                                u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            let modifier = u64::from_ne_bytes([
                                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13],
                                chunk[14], chunk[15],
                            ]);
                            state.table_entries.push((fourcc, modifier));
                        }
                    }
                }
            },
            zwp_linux_dmabuf_feedback_v1::Event::TrancheFormats { indices } => {
                state.pending_tranche.clear();
                for chunk in indices.as_chunks::<2>().0 {
                    state
                        .pending_tranche
                        .push(u16::from_ne_bytes([chunk[0], chunk[1]]));
                }
            },
            zwp_linux_dmabuf_feedback_v1::Event::TrancheDone => {
                let tranche = std::mem::take(&mut state.pending_tranche);
                state.tranches.push(tranche);
            },
            zwp_linux_dmabuf_feedback_v1::Event::Done => {
                state.feedback_done = true;
            },
            _ => {},
        }
    }
}

impl DmabufProbeState {
    fn into_host_caps(self, is_v4_or_newer: bool) -> Option<LocalDmabufHostCaps> {
        if !is_v4_or_newer {
            let caps = host_caps_from_format_pairs(self.v3_pairs, false);
            return (!caps.formats.is_empty()).then_some(caps);
        }
        if !self.feedback_done {
            return None;
        }
        let mut formats = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for tranche in &self.tranches {
            for &idx in tranche {
                if formats.len() >= MAX_LOCAL_DMABUF_FORMATS {
                    break;
                }
                let Some(&(fourcc, modifier)) = self.table_entries.get(usize::from(idx)) else {
                    continue;
                };
                let wire = LocalDmabufFormat { fourcc, modifier };
                if wire.fourcc != 0 && seen.insert(wire) {
                    formats.push(wire);
                }
            }
        }
        if formats.is_empty() {
            for &(fourcc, modifier) in &self.table_entries {
                if formats.len() >= MAX_LOCAL_DMABUF_FORMATS {
                    break;
                }
                let wire = LocalDmabufFormat { fourcc, modifier };
                if wire.fourcc != 0 && seen.insert(wire) {
                    formats.push(wire);
                }
            }
        }
        (!formats.is_empty()).then_some(LocalDmabufHostCaps {
            main_device: self.main_device,
            formats,
            supports_explicit_sync: false,
        })
    }
}

/// Probes the host Wayland compositor's `zwp_linux_dmabuf_v1` (v3..=5) formats
/// and DRM `main_device` in a single roundtrip before connecting to `wprsd`,
/// destroying all temporary Wayland proxies cleanly before returning.
pub fn probe_host_dmabuf_caps(
    conn: &Connection,
    globals: &GlobalList,
) -> Option<LocalDmabufHostCaps> {
    let mut probe_queue = conn.new_event_queue::<DmabufProbeState>();
    let probe_qh = probe_queue.handle();
    let dmabuf = globals
        .bind::<ZwpLinuxDmabufV1, _, _>(&probe_qh, 3..=5, ())
        .ok()?;
    let is_v4 = dmabuf.version() >= 4;
    let feedback = is_v4.then(|| dmabuf.get_default_feedback(&probe_qh, ()));
    let mut state = DmabufProbeState::default();
    let rt_ok = probe_queue.roundtrip(&mut state).is_ok();
    if let Some(fb) = feedback {
        fb.destroy();
    }
    dmabuf.destroy();
    let _ = conn.flush();
    if !rt_ok {
        return None;
    }
    state.into_host_caps(is_v4)
}

/// Lock-free `ObjectData` attached to each cached host `NV12` `dmabuf`
/// `wl_buffer` exported by Vulkan Video decode.
///
/// Never acquires any mutex or calls back into `wayland-backend`; clears
/// `in_use` with `Ordering::Release` on `wl_buffer.release` or proxy
/// destruction so `"wprsc-decode"` can safely reuse the output slot.
#[derive(Debug)]
pub(crate) struct HwVideoDmabufBufferData {
    in_use: Arc<AtomicBool>,
}

impl HwVideoDmabufBufferData {
    pub(crate) fn new(in_use: Arc<AtomicBool>) -> Self {
        Self { in_use }
    }
}

impl ObjectData for HwVideoDmabufBufferData {
    fn event(
        self: Arc<Self>,
        _handle: &Backend,
        msg: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData>> {
        assert!(
            same_interface(msg.sender_id.interface(), wl_buffer::WlBuffer::interface()),
            "HwVideoDmabufBufferData received event for non-wl_buffer interface.",
        );
        assert_eq!(msg.opcode, 0, "Unexpected wl_buffer event opcode.");
        self.in_use.store(false, Ordering::Release);
        None
    }

    fn destroyed(&self, _: ObjectId) {
        self.in_use.store(false, Ordering::Release);
    }
}

#[derive(Debug)]
struct CachedHwVideoDmabuf {
    session_id: u64,
    buffer: wl_buffer::WlBuffer,
    in_use: Arc<AtomicBool>,
}

impl Drop for CachedHwVideoDmabuf {
    fn drop(&mut self) {
        self.buffer.destroy();
        self.in_use.store(false, Ordering::Release);
    }
}

/// Explicit parent `wp_viewport` override applied when attaching a coded-padded
/// or downscaled full-surface `NV12` `dmabuf` directly onto the parent
/// `wl_surface`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) struct ViewportOverride {
    pub(crate) src_w: f64,
    pub(crate) src_h: f64,
    pub(crate) dst_size: Size<i32>,
}

/// Planned host Wayland presentation geometry for a hardware-decoded `NV12`
/// video frame.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(crate) enum HwVideoPresentationMode {
    /// Attach the exported `NV12` `dmabuf` directly onto the parent
    /// `wl_surface` (full-surface video).
    DirectOnParent {
        viewport_override: Option<ViewportOverride>,
    },
    /// Attach the exported `NV12` `dmabuf` onto a synchronized click-through
    /// child `wl_subsurface` positioned at `position_logical` (mixed-window
    /// sub-rect video).
    Subsurface {
        position_logical: Point<i32>,
        src_crop_px: Option<(f64, f64)>,
        dst_size_logical: Option<Size<i32>>,
    },
}

/// Plans whether a hardware-decoded `NV12` frame should attach directly onto
/// the parent `wl_surface` or onto a synchronized click-through
/// `wl_subsurface`, computing exact `wp_viewport` source-crop and logical
/// destination bounds that satisfy Wayland `viewporter.xml` invariants.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_hw_video_presentation(
    dst_rect: TileRect,
    coded_width: u32,
    coded_height: u32,
    encoded_width: u32,
    encoded_height: u32,
    metadata: BufferMetadata,
    buffer_scale: i32,
    buffer_transform: Transform,
    parent_viewport_state: ViewportState,
    has_viewporter: bool,
) -> Result<HwVideoPresentationMode> {
    if coded_width == 0
        || coded_height == 0
        || encoded_width == 0
        || encoded_height == 0
        || encoded_width > coded_width
        || encoded_height > coded_height
    {
        bail!(
            "Invalid NV12 coded/encoded dimensions ({coded_width}x{coded_height}, encoded {encoded_width}x{encoded_height})."
        );
    }
    if metadata.width <= 0 || metadata.height <= 0 || dst_rect.w == 0 || dst_rect.h == 0 {
        bail!(
            "Invalid surface or video destination rect ({}x{}, rect {:?}).",
            metadata.width,
            metadata.height,
            dst_rect
        );
    }
    let meta_w = metadata.width as u32;
    let meta_h = metadata.height as u32;
    let end_x = dst_rect
        .x
        .checked_add(dst_rect.w)
        .context(loc!(), "Video destination rect x overflow.")?;
    let end_y = dst_rect
        .y
        .checked_add(dst_rect.h)
        .context(loc!(), "Video destination rect y overflow.")?;
    if end_x > meta_w || end_y > meta_h {
        bail!("Video destination rect {dst_rect:?} exceeds surface bounds {meta_w}x{meta_h}.");
    }

    let scale = buffer_scale.max(1) as u32;
    let is_full =
        dst_rect.x == 0 && dst_rect.y == 0 && dst_rect.w == meta_w && dst_rect.h == meta_h;

    if is_full {
        if coded_width == meta_w
            && coded_height == meta_h
            && encoded_width == meta_w
            && encoded_height == meta_h
        {
            return Ok(HwVideoPresentationMode::DirectOnParent {
                viewport_override: None,
            });
        }
        if !has_viewporter {
            bail!(
                "Host compositor lacks wp_viewporter required to crop/scale NV12 {coded_width}x{coded_height} (encoded {encoded_width}x{encoded_height}) to {meta_w}x{meta_h}."
            );
        }
        if buffer_transform != Transform::Normal || parent_viewport_state.src.is_some() {
            bail!(
                "Cannot apply direct NV12 viewport crop on surface with non-normal transform or explicit viewport source."
            );
        }
        let dst_size = if let Some(dst) = parent_viewport_state.dst {
            if dst.w <= 0 || dst.h <= 0 {
                bail!("Parent wp_viewport destination size must be positive.");
            }
            dst
        } else {
            if !meta_w.is_multiple_of(scale) || !meta_h.is_multiple_of(scale) {
                bail!("Surface size {meta_w}x{meta_h} is not divisible by buffer_scale {scale}.");
            }
            let lw = (meta_w / scale) as i32;
            let lh = (meta_h / scale) as i32;
            if lw <= 0 || lh <= 0 {
                bail!("Computed logical surface size {lw}x{lh} is non-positive.");
            }
            Size { w: lw, h: lh }
        };
        // `wp_viewport.set_source` is evaluated after dividing by `buffer_scale`.
        // Floor in 1/256 `wl_fixed` units so `src_w256 <= (coded_width * 256) / scale`.
        let src_w256 = (u64::from(encoded_width) * 256) / u64::from(scale);
        let src_h256 = (u64::from(encoded_height) * 256) / u64::from(scale);
        if src_w256 == 0 || src_h256 == 0 {
            bail!("Scaled NV12 source viewport collapsed to zero.");
        }
        return Ok(HwVideoPresentationMode::DirectOnParent {
            viewport_override: Some(ViewportOverride {
                src_w: (src_w256 as f64) / 256.0,
                src_h: (src_h256 as f64) / 256.0,
                dst_size,
            }),
        });
    }

    if buffer_transform != Transform::Normal || parent_viewport_state.src.is_some() {
        bail!(
            "Cannot position sub-rect NV12 video subsurface on surface with non-normal transform or explicit viewport source."
        );
    }
    let (parent_logical_w, parent_logical_h) = if let Some(dst) = parent_viewport_state.dst {
        if dst.w <= 0 || dst.h <= 0 {
            bail!("Parent wp_viewport destination size must be positive.");
        }
        (dst.w as u32, dst.h as u32)
    } else {
        if !meta_w.is_multiple_of(scale) || !meta_h.is_multiple_of(scale) {
            bail!("Surface size {meta_w}x{meta_h} is not divisible by buffer_scale {scale}.");
        }
        (meta_w / scale, meta_h / scale)
    };
    if parent_logical_w == 0 || parent_logical_h == 0 {
        bail!("Computed parent logical size is zero.");
    }

    let map_coord = |coord: u32, logical_span: u32, meta_span: u32| -> i32 {
        ((u64::from(coord) * u64::from(logical_span) + u64::from(meta_span) / 2)
            / u64::from(meta_span)) as i32
    };
    let x0 = map_coord(dst_rect.x, parent_logical_w, meta_w);
    let y0 = map_coord(dst_rect.y, parent_logical_h, meta_h);
    let x1 = map_coord(end_x, parent_logical_w, meta_w);
    let y1 = map_coord(end_y, parent_logical_h, meta_h);
    let dst_w = (x1 - x0).max(1);
    let dst_h = (y1 - y0).max(1);

    let needs_viewport = coded_width != dst_w as u32
        || coded_height != dst_h as u32
        || encoded_width != coded_width
        || encoded_height != coded_height;
    let (src_crop_px, dst_size_logical) = if needs_viewport {
        if !has_viewporter {
            bail!(
                "Host compositor lacks wp_viewporter required to crop/scale sub-rect NV12 {coded_width}x{coded_height} to {dst_w}x{dst_h}."
            );
        }
        (
            Some((f64::from(encoded_width), f64::from(encoded_height))),
            Some(Size { w: dst_w, h: dst_h }),
        )
    } else {
        (None, None)
    };

    Ok(HwVideoPresentationMode::Subsurface {
        position_logical: Point { x: x0, y: y0 },
        src_crop_px,
        dst_size_logical,
    })
}

#[derive(Debug)]
struct OwnedWpViewport(WpViewport);

impl Drop for OwnedWpViewport {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

#[derive(Debug)]
struct OwnedHwVideoSubsurface(WlSubsurface);

impl Drop for OwnedHwVideoSubsurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Synchronized, click-through child `wl_subsurface` presenting hardware-decoded
/// `NV12` sub-rect video directly above a parent `RemoteSurface` and strictly
/// below any remote child subsurfaces and `WindowBorder` strips.
#[derive(Debug)]
pub(crate) struct HwVideoSubsurface {
    // Dropped in strict Wayland teardown order inside `Drop`:
    // `wp_viewport` -> `wl_subsurface` -> `wl_surface`.
    viewport: Option<OwnedWpViewport>,
    subsurface: Option<OwnedHwVideoSubsurface>,
    surface: Option<Surface>,
    last_position: Option<Point<i32>>,
    last_src: Option<(f64, f64)>,
    last_dst: Option<Size<i32>>,
    mapped: bool,
}

impl HwVideoSubsurface {
    fn new(
        parent_surface: &WlSurface,
        compositor: &CompositorState,
        subcompositor: &WlSubcompositor,
        viewporter: Option<&WpViewporter>,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<Self> {
        let surface = Surface::new(compositor, qh).context(
            loc!(),
            "Failed to create wl_surface for hardware video subsurface.",
        )?;
        let wl_surface = surface.wl_surface();
        let empty_region = SctkRegion::new(compositor).context(
            loc!(),
            "Failed to create empty wl_region for hardware video subsurface.",
        )?;
        wl_surface.set_input_region(Some(empty_region.wl_region()));
        drop(empty_region);

        let subsurface =
            subcompositor.get_subsurface(wl_surface, parent_surface, qh, SubSurfaceData);
        subsurface.set_sync();
        subsurface.place_above(parent_surface);

        let viewport = viewporter.map(|vp| OwnedWpViewport(vp.get_viewport(wl_surface, qh, ())));

        Ok(Self {
            viewport,
            subsurface: Some(OwnedHwVideoSubsurface(subsurface)),
            surface: Some(surface),
            last_position: None,
            last_src: None,
            last_dst: None,
            mapped: false,
        })
    }

    fn wl_surface(&self) -> &WlSurface {
        self.surface
            .as_ref()
            .expect("live HwVideoSubsurface must own its wl_surface")
            .wl_surface()
    }

    fn wl_subsurface(&self) -> &WlSubsurface {
        &self
            .subsurface
            .as_ref()
            .expect("live HwVideoSubsurface must own its wl_subsurface")
            .0
    }

    fn ensure_placed_above_parent(&self, parent_surface: &WlSurface) {
        self.wl_subsurface().place_above(parent_surface);
    }

    fn present(
        &mut self,
        wl_buffer: &wl_buffer::WlBuffer,
        coded_w: i32,
        coded_h: i32,
        position: Point<i32>,
        src_crop_px: Option<(f64, f64)>,
        dst_size: Option<Size<i32>>,
    ) {
        if self.last_position != Some(position) {
            self.wl_subsurface().set_position(position.x, position.y);
            self.last_position = Some(position);
        }
        if self.last_src != src_crop_px
            && let Some(viewport) = &self.viewport
        {
            match src_crop_px {
                Some((w, h)) => viewport.0.set_source(0.0, 0.0, w, h),
                None => viewport.0.set_source(-1.0, -1.0, -1.0, -1.0),
            }
            self.last_src = src_crop_px;
        }
        if self.last_dst != dst_size
            && let Some(viewport) = &self.viewport
        {
            match dst_size {
                Some(sz) => viewport.0.set_destination(sz.w, sz.h),
                None => viewport.0.set_destination(-1, -1),
            }
            self.last_dst = dst_size;
        }
        let wl_surface = self.wl_surface();
        wl_surface.attach(Some(wl_buffer), 0, 0);
        wl_surface.damage_buffer(0, 0, coded_w, coded_h);
        wl_surface.commit();
        self.mapped = true;
    }

    fn update_geometry_only(
        &mut self,
        position: Point<i32>,
        src_crop_px: Option<(f64, f64)>,
        dst_size: Option<Size<i32>>,
    ) {
        if !self.mapped {
            return;
        }
        let mut changed = false;
        if self.last_position != Some(position) {
            self.wl_subsurface().set_position(position.x, position.y);
            self.last_position = Some(position);
            changed = true;
        }
        if self.last_src != src_crop_px
            && let Some(viewport) = &self.viewport
        {
            match src_crop_px {
                Some((w, h)) => viewport.0.set_source(0.0, 0.0, w, h),
                None => viewport.0.set_source(-1.0, -1.0, -1.0, -1.0),
            }
            self.last_src = src_crop_px;
            changed = true;
        }
        if self.last_dst != dst_size
            && let Some(viewport) = &self.viewport
        {
            match dst_size {
                Some(sz) => viewport.0.set_destination(sz.w, sz.h),
                None => viewport.0.set_destination(-1, -1),
            }
            self.last_dst = dst_size;
            changed = true;
        }
        if changed {
            self.wl_surface().commit();
        }
    }
}

impl Drop for HwVideoSubsurface {
    fn drop(&mut self) {
        self.viewport = None;
        self.subsurface = None;
        self.surface = None;
    }
}

#[derive(Debug)]
struct StagedHwVideoFrame {
    state: RemoteBufferState,
    slot_id: u64,
    slot_lease: HwVideoSlotLease,
    coded_width: u32,
    coded_height: u32,
    encoded_width: u32,
    encoded_height: u32,
    dst_rect: TileRect,
    metadata: BufferMetadata,
    presentation: Option<HwVideoPresentationMode>,
}

/// Outcome returned by [`RemoteSurfaceHwVideoState::present_dirty`] for
/// `RemoteSurface::draw_buffer_impl`.
pub(crate) enum HwVideoDrawOutcome {
    /// No dirty hardware video frame was staged.
    None,
    /// Attach `buffer` directly onto the parent `wl_surface` with optional
    /// `viewport_override`.
    DirectOnParent {
        buffer: wl_buffer::WlBuffer,
        coded_w: i32,
        coded_h: i32,
        surface_size: Size<i32>,
        viewport_override: Option<ViewportOverride>,
    },
    /// Already attached and committed onto the synchronized child
    /// `HwVideoSubsurface`; parent `wl_surface` just needs its own commit.
    SubsurfaceCommitted { surface_size: Size<i32> },
}

/// Per-`RemoteSurface` hardware-decoded `NV12` `dmabuf` presentation state.
#[derive(Debug, Default)]
pub(crate) struct RemoteSurfaceHwVideoState {
    subsurface: Option<HwVideoSubsurface>,
    staged: Option<StagedHwVideoFrame>,
    teardown_on_next_commit: bool,
    applied_parent_viewport_override: Option<ViewportOverride>,
    cached_buffers: HashMap<u64, CachedHwVideoDmabuf>,
    retired_buffers: Vec<CachedHwVideoDmabuf>,
}

impl RemoteSurfaceHwVideoState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn has_prepared(&self) -> bool {
        self.staged
            .as_ref()
            .is_some_and(|s| s.state == RemoteBufferState::Prepared)
    }

    pub(crate) fn has_dirty(&self) -> bool {
        self.staged
            .as_ref()
            .is_some_and(|s| s.state == RemoteBufferState::Dirty)
    }

    pub(crate) fn is_active(&self) -> bool {
        self.staged.is_some() || self.subsurface.is_some()
    }

    pub(crate) fn subsurface_wl_surface(&self) -> Option<&WlSurface> {
        self.subsurface.as_ref().map(HwVideoSubsurface::wl_surface)
    }

    pub(crate) fn has_parent_viewport_override(&self) -> bool {
        self.applied_parent_viewport_override.is_some()
    }

    pub(crate) fn applied_parent_viewport_override(&self) -> Option<ViewportOverride> {
        self.applied_parent_viewport_override
    }

    pub(crate) fn set_applied_parent_viewport_override(&mut self, ov: Option<ViewportOverride>) {
        self.applied_parent_viewport_override = ov;
    }

    pub(crate) fn ensure_subsurface_above_parent(&self, parent_surface: &WlSurface) {
        if let Some(sub) = &self.subsurface {
            sub.ensure_placed_above_parent(parent_surface);
        }
    }

    /// Imports an exported `NV12` `dmabuf` into a cached host `wl_buffer` (on
    /// first use of `slot_id`) and stages `frame` as `Prepared`.
    pub(crate) fn import_and_stage(
        &mut self,
        frame: HwDecodedVideoFrame,
        dmabuf_factory: Option<&HostDmabufParamsFactory>,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<()> {
        let HwDecodedVideoFrame {
            session_id,
            slot_id,
            export_planes,
            in_use_by_compositor,
            slot_lease,
            coded_width,
            coded_height,
            encoded_width,
            encoded_height,
            dst_rect,
            metadata,
        } = frame;

        let stale_ids: Vec<u64> = self
            .cached_buffers
            .iter()
            .filter_map(|(&id, entry)| (entry.session_id != session_id).then_some(id))
            .collect();
        for id in stale_ids {
            if let Some(old) = self.cached_buffers.remove(&id) {
                self.retired_buffers.push(old);
            }
        }

        if let Some(planes) = export_planes {
            let factory = dmabuf_factory.context(
                loc!(),
                "Host compositor lacks zwp_linux_dmabuf_v1 for hardware-decoded NV12 import.",
            )?;
            let width = i32::try_from(planes.width)
                .context(loc!(), "Exported NV12 dmabuf width exceeds i32.")?;
            let height = i32::try_from(planes.height)
                .context(loc!(), "Exported NV12 dmabuf height exceeds i32.")?;
            if planes.planes.is_empty() || planes.planes.len() > 4 {
                bail!(
                    "Invalid exported NV12 dmabuf plane count: {}.",
                    planes.planes.len()
                );
            }
            let raw_params = factory.create_hw_video_params(qh);
            let modifier_hi = (planes.modifier >> 32) as u32;
            let modifier_lo = planes.modifier as u32;
            for (idx, plane) in planes.planes.iter().enumerate() {
                raw_params.add(
                    plane.fd.as_fd(),
                    idx as u32,
                    plane.offset,
                    plane.stride,
                    modifier_hi,
                    modifier_lo,
                );
            }
            let data = Arc::new(HwVideoDmabufBufferData::new(Arc::clone(
                &in_use_by_compositor,
            )));
            let buffer: wl_buffer::WlBuffer = match raw_params.send_constructor(
                zwp_linux_buffer_params_v1::Request::CreateImmed {
                    width,
                    height,
                    format: planes.fourcc,
                    flags: WEnum::Value(zwp_linux_buffer_params_v1::Flags::empty()),
                },
                data as Arc<dyn ObjectData>,
            ) {
                Ok(buf) => buf,
                Err(err) => {
                    raw_params.destroy();
                    return Err(anyhow!(
                        "Failed issuing zwp_linux_buffer_params_v1.create_immed for NV12 video slot {slot_id}: {err:?}"
                    ));
                },
            };
            raw_params.destroy();
            if let Some(old) = self.cached_buffers.insert(
                slot_id,
                CachedHwVideoDmabuf {
                    session_id,
                    buffer,
                    in_use: in_use_by_compositor,
                },
            ) {
                self.retired_buffers.push(old);
            }
        } else if !self.cached_buffers.contains_key(&slot_id) {
            bail!("Missing cached host wl_buffer for hardware video slot {slot_id}.");
        }

        self.teardown_on_next_commit = false;
        self.staged = Some(StagedHwVideoFrame {
            state: RemoteBufferState::Prepared,
            slot_id,
            slot_lease,
            coded_width,
            coded_height,
            encoded_width,
            encoded_height,
            dst_rect,
            metadata,
            presentation: None,
        });
        Ok(())
    }

    /// Promotes a `Prepared` hardware-decoded frame matching `new_metadata` to
    /// `Dirty`. Returns `Ok(true)` if a prepared hardware video frame was
    /// consumed.
    pub(crate) fn promote_prepared(&mut self, new_metadata: BufferMetadata) -> Result<bool> {
        let Some(staged) = &mut self.staged else {
            return Ok(false);
        };
        if staged.state != RemoteBufferState::Prepared {
            return Ok(false);
        }
        if staged.metadata != new_metadata {
            bail!(
                "Prepared hardware video frame ({:?}) did not match commit ({new_metadata:?}).",
                staged.metadata
            );
        }
        staged.state = RemoteBufferState::Dirty;
        Ok(true)
    }

    /// Plans the presentation mode for the staged hardware video frame and
    /// lazily materializes [`HwVideoSubsurface`] when sub-rect presentation is
    /// required.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_presentation_for_commit(
        &mut self,
        parent_surface: &WlSurface,
        buffer_scale: i32,
        buffer_transform: Transform,
        parent_viewport_state: ViewportState,
        compositor: &CompositorState,
        subcompositor: &WlSubcompositor,
        viewporter: Option<&WpViewporter>,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<Option<ViewportOverride>> {
        let Some(staged) = &mut self.staged else {
            return Ok(None);
        };
        let mode = plan_hw_video_presentation(
            staged.dst_rect,
            staged.coded_width,
            staged.coded_height,
            staged.encoded_width,
            staged.encoded_height,
            staged.metadata,
            buffer_scale,
            buffer_transform,
            parent_viewport_state,
            viewporter.is_some(),
        )?;
        if let HwVideoPresentationMode::Subsurface {
            position_logical,
            src_crop_px,
            dst_size_logical,
        } = mode
        {
            if self.subsurface.is_none() {
                self.subsurface = Some(HwVideoSubsurface::new(
                    parent_surface,
                    compositor,
                    subcompositor,
                    viewporter,
                    qh,
                )?);
            } else if staged.state == RemoteBufferState::Clean
                && let Some(sub) = &mut self.subsurface
            {
                sub.update_geometry_only(position_logical, src_crop_px, dst_size_logical);
            }
        }
        staged.presentation = Some(mode);
        Ok(match mode {
            HwVideoPresentationMode::DirectOnParent { viewport_override } => viewport_override,
            HwVideoPresentationMode::Subsurface { .. } => None,
        })
    }

    /// Marks the active hardware video overlay/session for atomic teardown on
    /// the next committed non-video frame (avoiding a 1-frame flicker).
    pub(crate) fn mark_teardown_pending(&mut self) {
        self.teardown_on_next_commit = true;
        if self
            .staged
            .as_ref()
            .is_some_and(|s| s.state == RemoteBufferState::Prepared)
        {
            self.staged = None;
        }
    }

    /// Executes a pending teardown right before attaching a non-video buffer to
    /// the parent `wl_surface`. Returns `true` if a parent viewport override
    /// needs restoring.
    pub(crate) fn apply_pending_teardown_if_any(&mut self) -> bool {
        if !self.teardown_on_next_commit {
            return false;
        }
        self.teardown_on_next_commit = false;
        self.subsurface = None;
        self.staged = None;
        self.retire_all_cached_buffers();
        self.applied_parent_viewport_override.take().is_some()
    }

    /// Presents a `Dirty` hardware-decoded `NV12` frame.
    pub(crate) fn present_dirty(&mut self) -> Result<HwVideoDrawOutcome> {
        let Some(staged) = &mut self.staged else {
            return Ok(HwVideoDrawOutcome::None);
        };
        if staged.state != RemoteBufferState::Dirty {
            return Ok(HwVideoDrawOutcome::None);
        }
        let Some(mode) = staged.presentation else {
            bail!("Hardware video presentation mode was not planned before draw.");
        };
        let Some(cached) = self.cached_buffers.get(&staged.slot_id) else {
            bail!(
                "Cached host wl_buffer missing for hardware video slot {}.",
                staged.slot_id
            );
        };
        let wl_buffer = cached.buffer.clone();
        let coded_w = staged.coded_width as i32;
        let coded_h = staged.coded_height as i32;
        let surface_size = Size {
            w: staged.metadata.width,
            h: staged.metadata.height,
        };
        staged.state = RemoteBufferState::Clean;

        match mode {
            HwVideoPresentationMode::DirectOnParent { viewport_override } => {
                self.subsurface = None;
                staged.slot_lease.disarm();
                Ok(HwVideoDrawOutcome::DirectOnParent {
                    buffer: wl_buffer,
                    coded_w,
                    coded_h,
                    surface_size,
                    viewport_override,
                })
            },
            HwVideoPresentationMode::Subsurface {
                position_logical,
                src_crop_px,
                dst_size_logical,
            } => {
                let sub = self
                    .subsurface
                    .as_mut()
                    .context(loc!(), "HwVideoSubsurface missing for sub-rect NV12 draw.")?;
                sub.present(
                    &wl_buffer,
                    coded_w,
                    coded_h,
                    position_logical,
                    src_crop_px,
                    dst_size_logical,
                );
                staged.slot_lease.disarm();
                Ok(HwVideoDrawOutcome::SubsurfaceCommitted { surface_size })
            },
        }
    }

    /// Clears staged frames, destroys the child subsurface, and retires all
    /// cached `wl_buffer`s immediately (used on `drop_buffer` / `clear_buffer` /
    /// switching to `LocalShm`/`LocalDmabuf`/`SinglePixel`). Returns `true` if
    /// a parent viewport override needs restoring.
    pub(crate) fn clear_for_switch_or_unmap(&mut self) -> bool {
        self.teardown_on_next_commit = false;
        self.subsurface = None;
        self.staged = None;
        self.retire_all_cached_buffers();
        self.applied_parent_viewport_override.take().is_some()
    }

    /// Clears any unattached `Prepared`/`Dirty` staged frames across a
    /// disconnect while preserving the currently displayed host `wl_buffer` and
    /// subsurface until reconnect resync replaces them.
    pub(crate) fn prepare_for_reconnect_preserve(&mut self) {
        self.teardown_on_next_commit = false;
        if let Some(staged) = &mut self.staged {
            if staged.state == RemoteBufferState::Clean {
                staged.slot_lease.disarm();
            } else {
                self.staged = None;
            }
        }
    }

    /// Destroys retired host `wl_buffer` proxies strictly after a parent
    /// `wl_surface.commit()` has detached them.
    pub(crate) fn flush_retired_buffers(&mut self) {
        self.retired_buffers.clear();
    }

    /// Phase 1 of `RemoteSurface::drop`: destroys the child `HwVideoSubsurface`
    /// strictly before the parent `wl_surface` is destroyed.
    pub(crate) fn teardown_for_surface_drop_phase1(&mut self) {
        self.subsurface = None;
    }

    /// Phase 2 of `RemoteSurface::drop`: destroys all cached and retired host
    /// `wl_buffer` proxies strictly after the parent `wl_surface` is destroyed.
    pub(crate) fn teardown_for_surface_drop_phase2(&mut self) {
        self.staged = None;
        self.cached_buffers.clear();
        self.retired_buffers.clear();
        self.applied_parent_viewport_override = None;
        self.teardown_on_next_commit = false;
    }

    fn retire_all_cached_buffers(&mut self) {
        for (_, buf) in self.cached_buffers.drain() {
            self.retired_buffers.push(buf);
        }
    }
}

#[cfg(test)]
#[path = "hw_video_tests.rs"]
mod tests;
