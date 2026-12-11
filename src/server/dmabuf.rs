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

//! Linux DMA-BUF (`zwp_linux_dmabuf_v1`), explicit DRM syncobj
//! (`wp_linux_drm_syncobj_manager_v1`), async GPU fence blockers, and
//! damage-cropped worker-thread `GlesRenderer` readback for `wprsd`.

#[cfg(feature = "dmabuf")]
use std::collections::HashSet;
#[cfg(feature = "dmabuf")]
use std::ffi::CStr;
#[cfg(feature = "dmabuf")]
use std::fs;
#[cfg(feature = "dmabuf")]
use std::fs::OpenOptions;
#[cfg(feature = "dmabuf")]
use std::io;
#[cfg(feature = "dmabuf")]
use std::mem::size_of;
#[cfg(feature = "dmabuf")]
use std::os::fd::AsFd;
#[cfg(feature = "dmabuf")]
use std::os::fd::AsRawFd;
#[cfg(feature = "dmabuf")]
use std::os::fd::BorrowedFd;
#[cfg(feature = "dmabuf")]
use std::os::fd::FromRawFd;
#[cfg(feature = "dmabuf")]
use std::os::fd::OwnedFd;
#[cfg(feature = "dmabuf")]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(feature = "dmabuf")]
use std::path::Path;
#[cfg(feature = "dmabuf")]
use std::path::PathBuf;
#[cfg(feature = "dmabuf")]
use std::sync::Arc;
#[cfg(feature = "dmabuf")]
use std::sync::Mutex;
#[cfg(feature = "dmabuf")]
use std::sync::atomic::AtomicBool;
#[cfg(feature = "dmabuf")]
use std::sync::atomic::Ordering;
#[cfg(feature = "dmabuf")]
use std::sync::mpsc;
#[cfg(feature = "dmabuf")]
use std::thread;
#[cfg(feature = "dmabuf")]
use std::thread::JoinHandle;

#[cfg(feature = "dmabuf")]
use nix::libc;
#[cfg(feature = "dmabuf")]
use nix::poll::PollFd;
#[cfg(feature = "dmabuf")]
use nix::poll::PollFlags;
#[cfg(feature = "dmabuf")]
use nix::poll::PollTimeout;
#[cfg(feature = "dmabuf")]
use nix::poll::poll;
#[cfg(feature = "dmabuf")]
use smithay::backend::allocator::Buffer;
use smithay::backend::allocator::Fourcc;
#[cfg(feature = "dmabuf")]
use smithay::backend::allocator::dmabuf::Dmabuf;
#[cfg(feature = "dmabuf")]
use smithay::backend::allocator::format::FormatSet;
use smithay::backend::allocator::format::has_alpha;
#[cfg(feature = "dmabuf")]
use smithay::backend::drm::DrmDeviceFd;
#[cfg(feature = "dmabuf")]
use smithay::backend::drm::DrmNode;
#[cfg(feature = "dmabuf")]
use smithay::backend::drm::NodeType;
#[cfg(feature = "dmabuf")]
use smithay::backend::egl::EGLContext;
#[cfg(feature = "dmabuf")]
use smithay::backend::egl::EGLDevice;
#[cfg(feature = "dmabuf")]
use smithay::backend::egl::EGLDisplay;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::Bind;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::ExportMem;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::Frame;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::ImportDma;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::Offscreen;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::Renderer;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::TextureFilter;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::gles::GlesError;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::gles::GlesRenderbuffer;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::gles::GlesRenderer;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::gles::GlesTexture;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::sync::Fence;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::EventSource;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::Interest;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::LoopHandle;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::Mode;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::Poll;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::PostAction;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::Readiness;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::Token;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::TokenFactory;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::channel as calloop_channel;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::generic::Generic;
#[cfg(feature = "dmabuf")]
use smithay::reexports::wayland_server::DisplayHandle;
#[cfg(feature = "dmabuf")]
use smithay::reexports::wayland_server::Resource;
#[cfg(feature = "dmabuf")]
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
#[cfg(feature = "dmabuf")]
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
#[cfg(feature = "dmabuf")]
use smithay::utils::Buffer as BufferCoord;
#[cfg(feature = "dmabuf")]
use smithay::utils::DeviceFd;
#[cfg(feature = "dmabuf")]
use smithay::utils::Physical;
#[cfg(feature = "dmabuf")]
use smithay::utils::Rectangle as SmithayRectangle;
#[cfg(feature = "dmabuf")]
use smithay::utils::Size as SmithaySize;
#[cfg(feature = "dmabuf")]
use smithay::utils::Transform as SmithayTransform;
#[cfg(feature = "dmabuf")]
use smithay::wayland::compositor;
#[cfg(feature = "dmabuf")]
use smithay::wayland::compositor::Blocker;
#[cfg(feature = "dmabuf")]
use smithay::wayland::compositor::BlockerState;
#[cfg(feature = "dmabuf")]
use smithay::wayland::compositor::BufferAssignment as SmithayBufferAssignment;
#[cfg(feature = "dmabuf")]
use smithay::wayland::compositor::CompositorHandler;
#[cfg(feature = "dmabuf")]
use smithay::wayland::compositor::SurfaceAttributes;
#[cfg(feature = "dmabuf")]
use smithay::wayland::compositor::SurfaceData;
#[cfg(feature = "dmabuf")]
use smithay::wayland::dmabuf::DmabufFeedbackBuilder;
#[cfg(feature = "dmabuf")]
use smithay::wayland::dmabuf::DmabufGlobal;
#[cfg(feature = "dmabuf")]
use smithay::wayland::dmabuf::DmabufState;
#[cfg(feature = "dmabuf")]
use smithay::wayland::dmabuf::get_dmabuf;
#[cfg(feature = "dmabuf")]
use smithay::wayland::drm_syncobj::DrmSyncPoint;
#[cfg(feature = "dmabuf")]
use smithay::wayland::drm_syncobj::DrmSyncobjCachedState;
#[cfg(feature = "dmabuf")]
use smithay::wayland::drm_syncobj::DrmSyncobjState;
#[cfg(feature = "dmabuf")]
use smithay::wayland::drm_syncobj::supports_syncobj_eventfd;

use crate::args::DmabufConfig;
use crate::args::DmabufMode;
use crate::buffer_pointer::BufferPointer;
use crate::prelude::*;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
#[cfg(feature = "dmabuf")]
use crate::serialization::wayland::WlSurfaceId;
use crate::server::PendingDamage;
#[cfg(feature = "dmabuf")]
use crate::server::WprsServerState;

/// Pixel rectangle in buffer coordinates selected for GLES readback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DmabufReadRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl DmabufReadRect {
    /// Returns the full-buffer rectangle `(0, 0, w, h)`.
    #[inline]
    pub const fn full(w: i32, h: i32) -> Self {
        Self { x: 0, y: 0, w, h }
    }

    /// Returns whether this rectangle covers the entire `w x h` buffer.
    #[inline]
    pub const fn is_full(self, buf_w: i32, buf_h: i32) -> bool {
        self.x == 0 && self.y == 0 && self.w == buf_w && self.h == buf_h
    }

    /// Returns the tightly packed 4-byte-per-pixel byte count for this rectangle.
    #[inline]
    pub fn byte_len(self) -> Option<usize> {
        let w = usize::try_from(self.w).ok()?;
        let h = usize::try_from(self.h).ok()?;
        w.checked_mul(h)?.checked_mul(4)
    }
}

/// Chooses the buffer-space rectangle to read back from GLES for a dmabuf
/// frame of dimensions `(buf_w, buf_h)`.
///
/// When a prior CPU backing with matching dimensions and pixel format exists
/// and the clamped bounding box of `damage_rects` covers strictly less than
/// `75%` of total buffer pixels, reads back only that bounding box; otherwise
/// falls back to the full buffer `(0, 0, buf_w, buf_h)`.
pub fn plan_dmabuf_read_rect(
    buf_w: i32,
    buf_h: i32,
    damage_rects: Option<&[Rectangle<i32>]>,
    has_matching_cpu_backing: bool,
) -> DmabufReadRect {
    assert!(
        buf_w > 0 && buf_h > 0,
        "dmabuf dimensions must be positive: {buf_w}x{buf_h}"
    );
    let full = DmabufReadRect::full(buf_w, buf_h);
    if !has_matching_cpu_backing {
        return full;
    }
    let Some(rects) = damage_rects else {
        return full;
    };
    if rects.is_empty() {
        return full;
    }

    let mut min_x = buf_w;
    let mut min_y = buf_h;
    let mut max_x = 0i32;
    let mut max_y = 0i32;

    for rect in rects {
        if rect.size.w <= 0 || rect.size.h <= 0 {
            continue;
        }
        let x0 = rect.loc.x.clamp(0, buf_w);
        let y0 = rect.loc.y.clamp(0, buf_h);
        let x1 = rect.loc.x.saturating_add(rect.size.w).clamp(0, buf_w);
        let y1 = rect.loc.y.saturating_add(rect.size.h).clamp(0, buf_h);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        min_x = min_x.min(x0);
        min_y = min_y.min(y0);
        max_x = max_x.max(x1);
        max_y = max_y.max(y1);
    }

    if max_x <= min_x || max_y <= min_y {
        return full;
    }

    let bbox_w = max_x - min_x;
    let bbox_h = max_y - min_y;
    let bbox_area = (bbox_w as u64) * (bbox_h as u64);
    let full_area = (buf_w as u64) * (buf_h as u64);
    if bbox_area.saturating_mul(4) < full_area.saturating_mul(3) {
        DmabufReadRect {
            x: min_x,
            y: min_y,
            w: bbox_w,
            h: bbox_h,
        }
    } else {
        full
    }
}

/// Maps a DRM `Fourcc` to the 32-bit BGRA/BGRX wire [`BufferFormat`] used by
/// `wprsd`'s `LocalShm` / `speshka` / `AV1` encoding pipeline.
#[inline]
pub fn target_buffer_format_for_fourcc(fourcc: Fourcc) -> BufferFormat {
    if has_alpha(fourcc) {
        BufferFormat::Argb8888
    } else {
        BufferFormat::Xrgb8888
    }
}

/// Validates dmabuf import parameters against positive dimensions, plane count,
/// advertised format membership, and [`BufferMetadata::validate`] bounds.
pub fn validate_dmabuf_import_params(
    width: i32,
    height: i32,
    num_planes: usize,
    format_supported: bool,
    target_format: BufferFormat,
) -> Result<BufferMetadata> {
    if num_planes == 0 {
        bail!("dmabuf import rejected: buffer has 0 planes.");
    }
    if !format_supported {
        bail!("dmabuf import rejected: format/modifier is not advertised by this compositor.");
    }
    if width <= 0 || height <= 0 {
        bail!("dmabuf import rejected: non-positive dimensions {width}x{height}.");
    }
    let stride = width
        .checked_mul(4)
        .context(loc!(), "dmabuf import rejected: RGBA stride overflow.")?;
    let metadata = BufferMetadata {
        width,
        height,
        stride,
        format: target_format,
    };
    metadata.validate().location(loc!())?;
    Ok(metadata)
}

/// Derives validated tightly packed 32-bit BGRA/BGRX [`BufferMetadata`] for an
/// imported [`Dmabuf`] (positive dimensions, non-empty planes, non-overflowing
/// RGBA byte size).
#[cfg(feature = "dmabuf")]
pub(crate) fn dmabuf_buffer_metadata(dmabuf: &Dmabuf) -> Result<BufferMetadata> {
    let target_format = target_buffer_format_for_fourcc(dmabuf.format().code);
    let size = dmabuf.size();
    validate_dmabuf_import_params(size.w, size.h, dmabuf.num_planes(), true, target_format)
}

/// Validates a client-submitted [`Dmabuf`] during
/// `DmabufHandler::dmabuf_imported` against advertised `supported_formats` and
/// [`BufferMetadata::validate`] bounds.
#[cfg(feature = "dmabuf")]
pub(crate) fn validate_dmabuf_import(
    dmabuf: &Dmabuf,
    supported_formats: &FormatSet,
) -> Result<BufferMetadata> {
    let format = dmabuf.format();
    let target_format = target_buffer_format_for_fourcc(format.code);
    let size = dmabuf.size();
    validate_dmabuf_import_params(
        size.w,
        size.h,
        dmabuf.num_planes(),
        supported_formats.contains(&format),
        target_format,
    )
}

/// Swaps red and blue channels in place (`[R, G, B, A] -> [B, G, R, A]`).
///
/// NOTE: Do NOT use non-temporal streaming loads (`vmovntdqa` /
/// `_mm256_stream_load_si256` / `_mm512_stream_load_si512`) on GLES PBO
/// `glMapBufferRange` mappings: OpenGL ES does not guarantee Write-Combining
/// (WC) memory, and Mesa typically maps PBOs as regular Write-Back (WB)
/// `HOST_CACHED` RAM where `vmovntdqa` regresses throughput. Normal WB-friendly
/// loads/stores and channel swizzles auto-vectorize cleanly without WC
/// assumptions.
#[inline]
pub fn rgba_to_bgra_in_place(pixels: &mut [u8]) {
    let (chunks, rem) = pixels.as_chunks_mut::<4>();
    assert!(
        rem.is_empty(),
        "RGBA pixel slice length must be a multiple of 4"
    );
    for px in chunks {
        px.swap(0, 2);
    }
}

/// Swaps red and blue channels and forces opaque alpha (`0xFF`) in place
/// (`[R, G, B, _] -> [B, G, R, 0xFF]`).
///
/// Uses normal WB-friendly accesses (never `vmovntdqa`); see
/// [`rgba_to_bgra_in_place`].
#[inline]
pub fn rgba_to_bgrx_in_place(pixels: &mut [u8]) {
    let (chunks, rem) = pixels.as_chunks_mut::<4>();
    assert!(
        rem.is_empty(),
        "RGBA pixel slice length must be a multiple of 4"
    );
    for px in chunks {
        px.swap(0, 2);
        px[3] = 0xFF;
    }
}

/// Forces opaque alpha (`0xFF`) in place on tightly packed 4-byte BGRA/BGRX
/// pixels so `Xrgb8888` buffers never carry undefined driver alpha bytes.
#[inline]
pub fn force_opaque_alpha_in_place(pixels: &mut [u8]) {
    let (chunks, rem) = pixels.as_chunks_mut::<4>();
    assert!(
        rem.is_empty(),
        "BGRA pixel slice length must be a multiple of 4"
    );
    for px in chunks {
        px[3] = 0xFF;
    }
}

/// Copies mapped GLES PBO bytes into an owned tightly packed BGRA8/BGRX8
/// buffer using normal WB-friendly memory copies (never `vmovntdqa`), applying
/// R/B channel swizzle and/or opaque alpha normalization as needed.
pub fn copy_and_convert_gles_pixels(
    src: &[u8],
    src_is_rgba: bool,
    target_format: BufferFormat,
) -> Vec<u8> {
    assert!(
        src.len().is_multiple_of(4),
        "mapped GLES pixel length must be a multiple of 4"
    );
    let mut out = src.to_vec();
    match (src_is_rgba, target_format) {
        (true, BufferFormat::Argb8888) => rgba_to_bgra_in_place(&mut out),
        (true, BufferFormat::Xrgb8888) => rgba_to_bgrx_in_place(&mut out),
        (false, BufferFormat::Argb8888) => {},
        (false, BufferFormat::Xrgb8888) => force_opaque_alpha_in_place(&mut out),
    }
    out
}

/// Tightly packed CPU-side BGRA8/BGRX8 backing store retained per dmabuf
/// surface so damage-cropped GLES readbacks splice only updated rows and
/// reconnects/deferred flushes encode directly without re-reading the GPU.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DmabufCpuBacking {
    metadata: BufferMetadata,
    pixels: Vec<u8>,
}

impl DmabufCpuBacking {
    /// Creates a CPU backing from a full-frame tightly packed pixel buffer.
    pub fn new_full(metadata: BufferMetadata, pixels: Vec<u8>) -> Result<Self> {
        let total_pixels = metadata.validate().location(loc!())?;
        let expected_stride = metadata
            .width
            .checked_mul(4)
            .context(loc!(), "CPU backing stride overflow.")?;
        if metadata.stride != expected_stride {
            bail!(
                "DmabufCpuBacking requires tightly packed stride {} (got {}).",
                expected_stride,
                metadata.stride
            );
        }
        let expected_len = total_pixels
            .checked_mul(4)
            .context(loc!(), "CPU backing byte length overflow.")?;
        if pixels.len() != expected_len {
            bail!(
                "DmabufCpuBacking full pixel length mismatch: got {}, expected {expected_len}.",
                pixels.len()
            );
        }
        Ok(Self { metadata, pixels })
    }

    #[inline]
    pub const fn metadata(&self) -> BufferMetadata {
        self.metadata
    }

    #[inline]
    pub const fn matches(&self, metadata: BufferMetadata) -> bool {
        self.metadata.width == metadata.width
            && self.metadata.height == metadata.height
            && self.metadata.stride == metadata.stride
            && matches!(
                (self.metadata.format, metadata.format),
                (BufferFormat::Argb8888, BufferFormat::Argb8888)
                    | (BufferFormat::Xrgb8888, BufferFormat::Xrgb8888)
            )
    }

    #[inline]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    #[inline]
    pub fn as_buffer_pointer(&self) -> BufferPointer<'_, u8> {
        BufferPointer::from_slice(&self.pixels)
    }

    /// Applies a full or damage-cropped GLES readback rectangle into `self`.
    ///
    /// Full-frame readbacks replace the backing buffer directly (supporting
    /// resizes and format switches); sub-rectangle readbacks require matching
    /// dimensions and format and splice each row in place.
    pub fn apply_readback(
        &mut self,
        metadata: BufferMetadata,
        rect: DmabufReadRect,
        rect_pixels: Vec<u8>,
    ) -> Result<()> {
        if rect.is_full(metadata.width, metadata.height) {
            *self = Self::new_full(metadata, rect_pixels).location(loc!())?;
            return Ok(());
        }
        if !self.matches(metadata) {
            bail!(
                "Cannot splice partial readback {rect:?} for {metadata:?} into mismatched backing {:?}.",
                self.metadata
            );
        }
        let expected_len = rect
            .byte_len()
            .context(loc!(), "Partial readback rectangle byte length overflow.")?;
        if rect_pixels.len() != expected_len {
            bail!(
                "Partial readback pixel length mismatch: got {}, expected {expected_len}.",
                rect_pixels.len()
            );
        }
        let end_x = rect
            .x
            .checked_add(rect.w)
            .context(loc!(), "Partial readback x + w overflow.")?;
        let end_y = rect
            .y
            .checked_add(rect.h)
            .context(loc!(), "Partial readback y + h overflow.")?;
        if rect.x < 0
            || rect.y < 0
            || rect.w <= 0
            || rect.h <= 0
            || end_x > metadata.width
            || end_y > metadata.height
        {
            bail!(
                "Partial readback rect {rect:?} exceeds buffer bounds {}x{}.",
                metadata.width,
                metadata.height
            );
        }

        let dst_stride = metadata.stride as usize;
        let src_row_bytes = (rect.w as usize) * 4;
        let x_byte_offset = (rect.x as usize) * 4;
        for row in 0..(rect.h as usize) {
            let src_start = row * src_row_bytes;
            let dst_start = ((rect.y as usize) + row) * dst_stride + x_byte_offset;
            self.pixels[dst_start..dst_start + src_row_bytes]
                .copy_from_slice(&rect_pixels[src_start..src_start + src_row_bytes]);
        }
        Ok(())
    }
}

/// RAII holder that guarantees every dmabuf `WlBuffer` and optional explicit
/// `DrmSyncPoint` release fence are signaled/released on every lifecycle exit
/// (readback completion, superseded commit, unmap, surface destruction,
/// rejection, or server teardown).
#[cfg(feature = "dmabuf")]
pub(crate) struct HeldBufferRelease {
    wl_buffer: Option<WlBuffer>,
    release_point: Option<DrmSyncPoint>,
}

#[cfg(feature = "dmabuf")]
impl HeldBufferRelease {
    pub(crate) fn new(wl_buffer: WlBuffer, release_point: Option<DrmSyncPoint>) -> Self {
        Self {
            wl_buffer: Some(wl_buffer),
            release_point,
        }
    }

    /// Signals any explicit `release_point` and sends `wl_buffer.release()`
    /// immediately.
    pub(crate) fn release_now(self) {
        drop(self);
    }
}

#[cfg(feature = "dmabuf")]
impl Drop for HeldBufferRelease {
    fn drop(&mut self) {
        if let Some(release_point) = self.release_point.take()
            && let Err(err) = release_point.signal()
        {
            warn!(?err, "Failed to signal DRM syncobj release point.");
        }
        if let Some(wl_buffer) = self.wl_buffer.take() {
            wl_buffer.release();
        }
    }
}

/// Unread dmabuf commit waiting for GLES readback (while disconnected, paused,
/// backpressured, or queued behind an active readback on the same surface).
#[cfg(feature = "dmabuf")]
pub(crate) struct PendingDmabufCommit {
    pub(crate) dmabuf: Dmabuf,
    pub(crate) metadata: BufferMetadata,
    pub(crate) release: HeldBufferRelease,
}

/// Per-surface dmabuf CPU backing, generation counter, and pending readback
/// state stored inside [`crate::server::TrackedSurfaceState`].
#[derive(Default)]
pub(crate) struct SurfaceDmabufState {
    /// Incremented whenever the surface detaches, switches to a non-dmabuf
    /// buffer (`wl_shm` / `SinglePixelBuffer`), or is destroyed so any older
    /// in-flight GLES readback discards its stale pixels on return.
    pub(crate) generation: u64,
    /// Tightly packed CPU pixel mirror of the last completed GLES readback.
    pub(crate) cpu_backing: Option<DmabufCpuBacking>,
    /// Active `"wprsd-gl-readback"` job ID for this surface, if any.
    pub(crate) readback_in_flight: Option<u64>,
    /// Latest unread dmabuf commit awaiting GLES readback.
    #[cfg(feature = "dmabuf")]
    pub(crate) pending_dmabuf: Option<PendingDmabufCommit>,
    /// Buffer-space damage accumulated relative to `cpu_backing` for the next
    /// GLES readback.
    pub(crate) readback_damage: PendingDamage,
}

impl SurfaceDmabufState {
    /// Resets dmabuf backing and cancels any pending/in-flight dmabuf updates
    /// (called on unmap, switch to `wl_shm` / `SinglePixelBuffer`, or surface
    /// destruction). Any superseded `pending_dmabuf` immediately releases its
    /// `WlBuffer` and signals its `DrmSyncPoint` via RAII drop.
    pub(crate) fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.cpu_backing = None;
        self.readback_in_flight = None;
        #[cfg(feature = "dmabuf")]
        {
            self.pending_dmabuf = None;
        }
        self.readback_damage = PendingDamage::None;
    }

    /// Returns whether `cpu_backing` exists and matches `metadata`.
    #[cfg(any(feature = "dmabuf", test))]
    #[inline]
    pub(crate) fn has_matching_backing(&self, metadata: BufferMetadata) -> bool {
        self.cpu_backing
            .as_ref()
            .is_some_and(|backing| backing.matches(metadata))
    }

    /// Applies completed readback pixels into `cpu_backing` when `generation`
    /// still matches, returning whether the readback was current (not stale).
    #[cfg(any(feature = "dmabuf", test))]
    pub(crate) fn apply_completed_readback(
        &mut self,
        job_id: u64,
        generation: u64,
        metadata: BufferMetadata,
        rect: DmabufReadRect,
        pixels: Vec<u8>,
    ) -> Result<bool> {
        if self.readback_in_flight == Some(job_id) {
            self.readback_in_flight = None;
        }
        if generation != self.generation {
            return Ok(false);
        }
        match self.cpu_backing.as_mut() {
            Some(backing) => backing.apply_readback(metadata, rect, pixels)?,
            None => {
                if !rect.is_full(metadata.width, metadata.height) {
                    bail!(
                        "Received partial dmabuf readback {rect:?} without an existing CPU backing."
                    );
                }
                self.cpu_backing = Some(DmabufCpuBacking::new_full(metadata, pixels)?);
            },
        }
        Ok(true)
    }

    /// Handles a failed GLES readback job: clears `readback_in_flight` and
    /// drops `cpu_backing` if `generation` is still current so the next commit
    /// performs a full readback instead of splicing onto stale pixels.
    #[cfg(any(feature = "dmabuf", test))]
    pub(crate) fn on_readback_failed(&mut self, job_id: u64, generation: u64) -> bool {
        if self.readback_in_flight == Some(job_id) {
            self.readback_in_flight = None;
        }
        if generation != self.generation {
            return false;
        }
        self.cpu_backing = None;
        self.readback_damage.mark_full();
        true
    }
}

#[cfg(not(feature = "dmabuf"))]
pub(crate) fn init_dmabuf_disabled(config: &DmabufConfig) -> Result<()> {
    match config.mode {
        DmabufMode::Off => Ok(()),
        DmabufMode::Auto => {
            if let Some(node) = &config.drm_render_node {
                warn!(
                    path = ?node,
                    "Explicit --drm-render-node requested in auto mode, but wprsd was compiled without the `dmabuf` feature; continuing in headless wl_shm-only mode."
                );
            } else {
                info!(
                    "wprsd was compiled without the `dmabuf` feature; running in headless wl_shm-only mode."
                );
            }
            Ok(())
        },
        DmabufMode::On => {
            bail!(
                "--dmabuf=on requires wprsd compiled with the `dmabuf` Cargo feature (rebuild with `--features dmabuf` or pass `--dmabuf=off`)."
            );
        },
    }
}

// ---------------------------------------------------------------------------
// `dmabuf`-feature Linux DRM / EGL / GLES readback and fence blocker backend
// ---------------------------------------------------------------------------

/// `struct dma_buf_export_sync_file` from Linux `<linux/dma-buf.h>`.
#[cfg(feature = "dmabuf")]
#[repr(C)]
struct DmaBufExportSyncFile {
    flags: u32,
    fd: i32,
}

#[cfg(feature = "dmabuf")]
const DMA_BUF_SYNC_READ: u32 = 1 << 0;

/// `_IOWR('b', 2, struct dma_buf_export_sync_file)` from Linux
/// `uapi/linux/dma-buf.h` (`asm-generic/ioctl.h`: dir=3, size=8, type='b', nr=2).
#[cfg(feature = "dmabuf")]
const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: libc::Ioctl = {
    const _: () = assert!(size_of::<DmaBufExportSyncFile>() == 8);
    ((3u32 << 30) | ((size_of::<DmaBufExportSyncFile>() as u32) << 16) | ((b'b' as u32) << 8) | 2)
        as libc::Ioctl
};

/// Exports an implicit-sync read `sync_file` file descriptor from a Linux
/// dma-buf fd via `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` (Linux 5.20+).
///
/// The returned `sync_file` fd becomes readable (`POLLIN`) once all prior
/// exclusive/write GPU fences attached to the dma-buf have signaled.
#[cfg(feature = "dmabuf")]
pub fn export_dmabuf_read_sync_file(dmabuf_fd: BorrowedFd<'_>) -> io::Result<OwnedFd> {
    let mut req = DmaBufExportSyncFile {
        flags: DMA_BUF_SYNC_READ,
        fd: -1,
    };
    loop {
        // SAFETY:
        // Operation: `libc::ioctl(dmabuf_fd.as_raw_fd(), DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &mut req)`.
        // Contract from Linux `uapi/linux/dma-buf.h`:
        // - `dmabuf_fd` must be a valid open file descriptor for the duration of the call.
        // - The ioctl argument must point to a writable, properly aligned
        //   `struct dma_buf_export_sync_file` (`#[repr(C)]`, 8 bytes: `u32 flags`, `i32 fd`).
        // Evidence:
        // - `dmabuf_fd: BorrowedFd<'_>` guarantees an open fd for this call's lifetime.
        // - `&mut req` is a stack-local `#[repr(C)] DmaBufExportSyncFile` matching
        //   the kernel UAPI layout (size verified at compile time to 8 bytes).
        // Postcondition:
        // - On `ret == 0`, the kernel wrote a newly created `O_CLOEXEC` sync_file
        //   fd into `req.fd` (validated `>= 0` below before adopting).
        let ret = unsafe {
            libc::ioctl(
                dmabuf_fd.as_raw_fd(),
                DMA_BUF_IOCTL_EXPORT_SYNC_FILE,
                &mut req,
            )
        };
        if ret == 0 {
            if req.fd < 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "DMA_BUF_IOCTL_EXPORT_SYNC_FILE succeeded with negative fd {}",
                        req.fd
                    ),
                ));
            }
            // SAFETY:
            // Operation: `OwnedFd::from_raw_fd(req.fd)`.
            // Contract from `std::os::fd::FromRawFd::from_raw_fd`: `req.fd`
            // must be an open, valid file descriptor with exclusive ownership
            // transferred to the returned `OwnedFd`.
            // Evidence: `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` returned 0 and we
            // verified `req.fd >= 0`; the kernel allocates a fresh file
            // descriptor exclusively for this caller on success.
            return Ok(unsafe { OwnedFd::from_raw_fd(req.fd) });
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

/// Returns whether `err` indicates that `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` is
/// unsupported by the kernel or file descriptor (triggering fallback to
/// Smithay's `dmabuf.generate_blocker(Interest::READ)`).
#[cfg(feature = "dmabuf")]
#[inline]
pub fn is_export_sync_file_unsupported_error(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(libc::ENOTTY | libc::EINVAL | libc::ENOSYS | libc::EOPNOTSUPP)
    )
}

/// Non-blocking `POLLIN` probe for a `sync_file` or readiness fd.
#[cfg(feature = "dmabuf")]
fn is_fd_readable_now(fd: BorrowedFd<'_>) -> bool {
    let mut pfd = [PollFd::new(fd, PollFlags::POLLIN)];
    matches!(poll(&mut pfd, PollTimeout::ZERO), Ok(n) if n > 0)
}

/// Smithay compositor [`Blocker`] released once all exported implicit-sync
/// `sync_file` descriptors become readable.
#[cfg(feature = "dmabuf")]
#[derive(Debug)]
pub struct SyncFileBlocker {
    released: Arc<AtomicBool>,
}

#[cfg(feature = "dmabuf")]
impl Blocker for SyncFileBlocker {
    fn state(&self) -> BlockerState {
        if self.released.load(Ordering::Acquire) {
            BlockerState::Released
        } else {
            BlockerState::Pending
        }
    }
}

#[cfg(feature = "dmabuf")]
#[derive(Debug)]
struct SyncFileSubsource {
    source: Generic<OwnedFd>,
    done: bool,
}

/// `calloop` [`EventSource`] monitoring one or more exported `sync_file` fds
/// with `Interest::READ` and `Mode::OneShot`, releasing [`SyncFileBlocker`]
/// once every fd has signaled.
#[cfg(feature = "dmabuf")]
#[derive(Debug)]
pub struct SyncFileSource {
    released: Arc<AtomicBool>,
    sources: Vec<SyncFileSubsource>,
}

#[cfg(feature = "dmabuf")]
impl SyncFileSource {
    /// Polls every `fd` in `sync_fds` non-blockingly (`POLLIN`, timeout 0) and
    /// returns `None` when all fds are already signaled (zero event-loop
    /// overhead), or `Some((blocker, source))` for the unsignaled subset.
    pub fn from_unsignaled(sync_fds: Vec<OwnedFd>) -> Option<(SyncFileBlocker, Self)> {
        let mut sources = Vec::new();
        for fd in sync_fds {
            if is_fd_readable_now(fd.as_fd()) {
                continue;
            }
            sources.push(SyncFileSubsource {
                source: Generic::new(fd, Interest::READ, Mode::OneShot),
                done: false,
            });
        }
        if sources.is_empty() {
            return None;
        }
        let released = Arc::new(AtomicBool::new(false));
        let blocker = SyncFileBlocker {
            released: Arc::clone(&released),
        };
        Some((blocker, Self { released, sources }))
    }
}

#[cfg(feature = "dmabuf")]
impl EventSource for SyncFileSource {
    type Event = ();
    type Metadata = ();
    type Ret = Result<(), io::Error>;
    type Error = io::Error;

    fn process_events<F>(
        &mut self,
        readiness: Readiness,
        token: Token,
        mut callback: F,
    ) -> Result<PostAction, Self::Error>
    where
        F: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        for sub in &mut self.sources {
            if sub.done {
                continue;
            }
            if matches!(
                sub.source
                    .process_events(readiness, token, |_, _| Ok(PostAction::Remove)),
                Ok(PostAction::Remove)
            ) {
                sub.done = true;
            }
        }
        if self.sources.iter().all(|sub| sub.done) {
            self.released.store(true, Ordering::Release);
            callback((), &mut ())?;
            Ok(PostAction::Remove)
        } else {
            Ok(PostAction::Reregister)
        }
    }

    fn register(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        for sub in &mut self.sources {
            if !sub.done {
                sub.source.register(poll, token_factory)?;
            }
        }
        Ok(())
    }

    fn reregister(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        for sub in &mut self.sources {
            if sub.done {
                // Best-effort removal from epoll; ignore already-removed errors.
                let _ = sub.source.unregister(poll);
            } else {
                sub.source.reregister(poll, token_factory)?;
            }
        }
        Ok(())
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        for sub in &mut self.sources {
            if sub.done {
                // Best-effort removal from epoll; ignore already-removed errors.
                let _ = sub.source.unregister(poll);
            } else {
                sub.source.unregister(poll)?;
            }
        }
        Ok(())
    }
}

/// Extracts and removes any explicit `wp_linux_drm_syncobj_v1` release point
/// from `surface_data`'s committed state without allocating empty cached state
/// for surfaces that never used `linux-drm-syncobj-v1`.
#[cfg(feature = "dmabuf")]
pub(crate) fn take_committed_release_point(surface_data: &SurfaceData) -> Option<DrmSyncPoint> {
    if !surface_data.cached_state.has::<DrmSyncobjCachedState>() {
        return None;
    }
    surface_data
        .cached_state
        .get::<DrmSyncobjCachedState>()
        .current()
        .release_point
        .take()
}

/// `pre_commit_hook` installed on surfaces when `dmabuf` is active: blocks
/// transaction application asynchronously on explicit `DrmSyncPoint` acquire
/// fences (preferred) or implicit `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` read fences
/// (with `Dmabuf::generate_blocker(Interest::READ)` fallback on kernels < 5.20).
#[cfg(feature = "dmabuf")]
pub(crate) fn attach_dmabuf_fence_blocker(
    state: &mut WprsServerState,
    _dh: &DisplayHandle,
    surface: &WlSurface,
) {
    let (acquire_point, maybe_dmabuf) = compositor::with_states(surface, |surface_data| {
        let acquire_point = if surface_data.cached_state.has::<DrmSyncobjCachedState>() {
            surface_data
                .cached_state
                .get::<DrmSyncobjCachedState>()
                .pending()
                .acquire_point
                .clone()
        } else {
            None
        };
        let dmabuf = surface_data
            .cached_state
            .get::<SurfaceAttributes>()
            .pending()
            .buffer
            .as_ref()
            .and_then(|assignment| match assignment {
                SmithayBufferAssignment::NewBuffer(buffer) => get_dmabuf(buffer).cloned().ok(),
                SmithayBufferAssignment::Removed => None,
            });
        (acquire_point, dmabuf)
    });

    let Some(dmabuf) = maybe_dmabuf else {
        return;
    };
    let Some(client) = surface.client() else {
        return;
    };

    // 1. Explicit synchronization (`wp_linux_drm_syncobj_v1`).
    if let Some(acquire_point) = acquire_point {
        if acquire_point.is_signaled() {
            return;
        }
        match acquire_point.generate_blocker() {
            Ok((blocker, source)) => {
                if let Err(err) = state.lh.insert_source(source, move |_, _, data| {
                    let dh = data.dh.clone();
                    data.client_compositor_state(&client)
                        .blocker_cleared(data, &dh);
                    Ok(())
                }) {
                    warn!(?err, "Failed to register explicit DRM syncobj blocker.");
                    return;
                }
                compositor::add_blocker(surface, blocker);
            },
            Err(err) => {
                warn!(
                    ?err,
                    "Failed to create explicit DRM syncobj acquire blocker."
                );
            },
        }
        return;
    }

    // 2. Implicit synchronization via Linux 5.20+ `DMA_BUF_IOCTL_EXPORT_SYNC_FILE`.
    let mut seen_raw_fds = HashSet::new();
    let mut exported_sync_fds = Vec::new();
    let mut fallback_to_dmabuf_poll = false;
    for handle in dmabuf.handles() {
        if !seen_raw_fds.insert(handle.as_raw_fd()) {
            continue;
        }
        match export_dmabuf_read_sync_file(handle) {
            Ok(sync_fd) => exported_sync_fds.push(sync_fd),
            Err(err) => {
                if !is_export_sync_file_unsupported_error(&err) {
                    debug!(
                        ?err,
                        "DMA_BUF_IOCTL_EXPORT_SYNC_FILE failed; falling back to dmabuf poll."
                    );
                }
                fallback_to_dmabuf_poll = true;
                break;
            },
        }
    }

    if !fallback_to_dmabuf_poll {
        if let Some((blocker, source)) = SyncFileSource::from_unsignaled(exported_sync_fds) {
            if let Err(err) = state.lh.insert_source(source, move |_, _, data| {
                let dh = data.dh.clone();
                data.client_compositor_state(&client)
                    .blocker_cleared(data, &dh);
                Ok(())
            }) {
                warn!(?err, "Failed to register implicit sync_file blocker.");
                return;
            }
            compositor::add_blocker(surface, blocker);
        }
        return;
    }

    // 3. Fallback for kernels < 5.20 or non-sync_file-exporting fds.
    if let Ok((blocker, source)) = dmabuf.generate_blocker(Interest::READ) {
        if let Err(err) = state.lh.insert_source(source, move |_, _, data| {
            let dh = data.dh.clone();
            data.client_compositor_state(&client)
                .blocker_cleared(data, &dh);
            Ok(())
        }) {
            warn!(?err, "Failed to register fallback dmabuf poll blocker.");
            return;
        }
        compositor::add_blocker(surface, blocker);
    }
}

/// Reusable offscreen render target and read-format capability cache owned by
/// `"wprsd-gl-readback"` (or a test renderer).
#[cfg(feature = "dmabuf")]
pub(crate) struct DmabufReadbackScratch {
    offscreen: Option<OffscreenScratch>,
    bgra_read_supported: bool,
}

#[cfg(feature = "dmabuf")]
enum OffscreenScratch {
    Renderbuffer {
        buffer: GlesRenderbuffer,
        size: SmithaySize<i32, BufferCoord>,
    },
    Texture {
        texture: GlesTexture,
        size: SmithaySize<i32, BufferCoord>,
    },
}

#[cfg(feature = "dmabuf")]
impl OffscreenScratch {
    fn size(&self) -> SmithaySize<i32, BufferCoord> {
        match self {
            Self::Renderbuffer { size, .. } | Self::Texture { size, .. } => *size,
        }
    }
}

#[cfg(feature = "dmabuf")]
impl Default for DmabufReadbackScratch {
    fn default() -> Self {
        Self {
            offscreen: None,
            bgra_read_supported: true,
        }
    }
}

#[cfg(feature = "dmabuf")]
impl DmabufReadbackScratch {
    fn ensure_offscreen(
        &mut self,
        renderer: &mut GlesRenderer,
        min_w: i32,
        min_h: i32,
    ) -> Result<&mut OffscreenScratch> {
        let needs_alloc = match &self.offscreen {
            Some(existing) => {
                let sz = existing.size();
                sz.w < min_w || sz.h < min_h
            },
            None => true,
        };
        if needs_alloc {
            let next_size = match &self.offscreen {
                Some(existing) => {
                    let sz = existing.size();
                    SmithaySize::from((sz.w.max(min_w), sz.h.max(min_h)))
                },
                None => SmithaySize::from((min_w, min_h)),
            };
            let created = match <GlesRenderer as Offscreen<GlesRenderbuffer>>::create_buffer(
                renderer,
                Fourcc::Abgr8888,
                next_size,
            ) {
                Ok(buffer) => OffscreenScratch::Renderbuffer {
                    buffer,
                    size: next_size,
                },
                Err(GlesError::UnsupportedPixelFormat(_) | GlesError::UnsupportedPixelLayout) => {
                    let texture = <GlesRenderer as Offscreen<GlesTexture>>::create_buffer(
                        renderer,
                        Fourcc::Abgr8888,
                        next_size,
                    )
                    .location(loc!())?;
                    OffscreenScratch::Texture {
                        texture,
                        size: next_size,
                    }
                },
                Err(err) => return Err(err).location(loc!()),
            };
            self.offscreen = Some(created);
        }
        Ok(self.offscreen.as_mut().expect("offscreen just allocated"))
    }
}

#[cfg(feature = "dmabuf")]
fn try_copy_texture_fast_path(
    renderer: &mut GlesRenderer,
    scratch: &mut DmabufReadbackScratch,
    texture: &GlesTexture,
    region: SmithayRectangle<i32, BufferCoord>,
    target_format: BufferFormat,
) -> Option<Vec<u8>> {
    if scratch.bgra_read_supported {
        match renderer.copy_texture(texture, region, Fourcc::Argb8888) {
            Ok(mapping) => {
                let pixels = renderer
                    .map_texture(&mapping)
                    .ok()
                    .map(|bytes| copy_and_convert_gles_pixels(bytes, false, target_format));
                drop(mapping);
                return pixels;
            },
            Err(GlesError::UnsupportedPixelFormat(_)) => {
                scratch.bgra_read_supported = false;
            },
            Err(_) => return None,
        }
    }
    let mapping = renderer
        .copy_texture(texture, region, Fourcc::Abgr8888)
        .ok()?;
    let pixels = renderer
        .map_texture(&mapping)
        .ok()
        .map(|bytes| copy_and_convert_gles_pixels(bytes, true, target_format));
    drop(mapping);
    pixels
}

/// Reads back `read_rect` from an imported `GlesTexture` into tightly packed
/// top-down BGRA8/BGRX8 pixels (`stride == read_rect.w * 4`).
///
/// Uses a direct `copy_texture` fast path when the texture is non-inverted
/// `Argb8888`/`Xrgb8888` and bindable as an FBO, falling back to rendering only
/// `read_rect` into a reused offscreen renderbuffer/texture and reading back
/// via `copy_framebuffer` (handling `TEXTURE_EXTERNAL_OES`, `y_inverted`, YUV,
/// 10-bit, and non-renderable modifiers).
#[cfg(feature = "dmabuf")]
#[instrument(skip(renderer, scratch, texture), level = "debug")]
pub(crate) fn readback_gles_texture(
    renderer: &mut GlesRenderer,
    scratch: &mut DmabufReadbackScratch,
    texture: &GlesTexture,
    source_fourcc: Option<Fourcc>,
    read_rect: DmabufReadRect,
    target_format: BufferFormat,
) -> Result<Vec<u8>> {
    assert!(
        read_rect.w > 0 && read_rect.h > 0,
        "GLES readback rect must have positive dimensions: {read_rect:?}"
    );
    let src_region = SmithayRectangle::<i32, BufferCoord>::new(
        (read_rect.x, read_rect.y).into(),
        (read_rect.w, read_rect.h).into(),
    );

    if !texture.is_y_inverted()
        && matches!(source_fourcc, Some(Fourcc::Argb8888 | Fourcc::Xrgb8888))
        && let Some(pixels) =
            try_copy_texture_fast_path(renderer, scratch, texture, src_region, target_format)
    {
        return Ok(pixels);
    }

    let bgra_read_supported = scratch.bgra_read_supported;
    let mut bgra_unsupported = false;
    let offscreen = scratch
        .ensure_offscreen(renderer, read_rect.w, read_rect.h)
        .location(loc!())?;
    let mut target = match offscreen {
        OffscreenScratch::Renderbuffer { buffer, .. } => renderer.bind(buffer).location(loc!())?,
        OffscreenScratch::Texture {
            texture: offscreen_tex,
            ..
        } => renderer.bind(offscreen_tex).location(loc!())?,
    };

    let output_size = SmithaySize::<i32, Physical>::from((read_rect.w, read_rect.h));
    let dest = SmithayRectangle::<i32, Physical>::from_size(output_size);
    let src = SmithayRectangle::<f64, BufferCoord>::new(
        (f64::from(read_rect.x), f64::from(read_rect.y)).into(),
        (f64::from(read_rect.w), f64::from(read_rect.h)).into(),
    );
    {
        let mut frame = renderer
            .render(&mut target, output_size, SmithayTransform::Normal)
            .location(loc!())?;
        // Passing `opaque_regions = &[dest]` with `alpha = 1.0` instructs
        // Smithay to disable `GL_BLEND` and write exact source RGBA texels
        // straight into the reused offscreen target without blending against
        // stale pixels from earlier surfaces.
        frame
            .render_texture_from_to(
                texture,
                src,
                dest,
                &[dest],
                &[dest],
                SmithayTransform::Normal,
                1.0,
                None,
                &[],
            )
            .location(loc!())?;
        let _sync = frame.finish().location(loc!())?;
    }

    let copy_region =
        SmithayRectangle::<i32, BufferCoord>::from_size((read_rect.w, read_rect.h).into());
    let (mapping, src_is_rgba) = if bgra_read_supported {
        match renderer.copy_framebuffer(&target, copy_region, Fourcc::Argb8888) {
            Ok(mapping) => (mapping, false),
            Err(GlesError::UnsupportedPixelFormat(_)) => {
                bgra_unsupported = true;
                (
                    renderer
                        .copy_framebuffer(&target, copy_region, Fourcc::Abgr8888)
                        .location(loc!())?,
                    true,
                )
            },
            Err(err) => return Err(err).location(loc!()),
        }
    } else {
        (
            renderer
                .copy_framebuffer(&target, copy_region, Fourcc::Abgr8888)
                .location(loc!())?,
            true,
        )
    };

    let bytes = renderer.map_texture(&mapping).location(loc!())?;
    let pixels = copy_and_convert_gles_pixels(bytes, src_is_rgba, target_format);
    drop(mapping);
    drop(target);
    if bgra_unsupported {
        scratch.bgra_read_supported = false;
    }
    Ok(pixels)
}

#[cfg(feature = "dmabuf")]
#[instrument(
    skip(renderer, scratch, dmabuf),
    fields(
        w = dmabuf.width(),
        h = dmabuf.height(),
        rect = ?read_rect,
        format = ?target_format,
    ),
    level = "debug"
)]
fn readback_dmabuf_with_renderer(
    renderer: &mut GlesRenderer,
    scratch: &mut DmabufReadbackScratch,
    dmabuf: &Dmabuf,
    read_rect: DmabufReadRect,
    target_format: BufferFormat,
) -> Result<Vec<u8>> {
    let texture = renderer.import_dmabuf(dmabuf, None).location(loc!())?;
    let source_fourcc = Some(dmabuf.format().code);
    let result = readback_gles_texture(
        renderer,
        scratch,
        &texture,
        source_fourcc,
        read_rect,
        target_format,
    );
    drop(texture);
    if let Err(err) = renderer.cleanup_texture_cache() {
        debug!(?err, "GlesRenderer::cleanup_texture_cache returned error.");
    }
    result
}

/// Work item submitted from `wprsd`'s compositor thread to `"wprsd-gl-readback"`.
#[cfg(feature = "dmabuf")]
pub(crate) struct DmabufReadbackJob {
    pub(crate) job_id: u64,
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
    pub(crate) dmabuf: Dmabuf,
    pub(crate) metadata: BufferMetadata,
    pub(crate) read_rect: DmabufReadRect,
}

/// Completed readback result sent from `"wprsd-gl-readback"` back to `wprsd`'s
/// `calloop` event loop.
#[cfg(feature = "dmabuf")]
pub(crate) struct DmabufReadbackDone {
    pub(crate) job_id: u64,
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
    pub(crate) metadata: BufferMetadata,
    pub(crate) read_rect: DmabufReadRect,
    pub(crate) pixels: Result<Vec<u8>>,
}

/// Main-thread lifecycle record for an active `"wprsd-gl-readback"` job.
///
/// Holds `release` strictly on the compositor thread until `DmabufReadbackDone`
/// arrives (or until `DmabufBackend` joins the worker on shutdown), ensuring
/// `release_point.signal()` and `wl_buffer.release()` never fire while GLES is
/// still reading the `Dmabuf`.
#[cfg(feature = "dmabuf")]
pub(crate) struct InFlightDmabufReadback {
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) _release: HeldBufferRelease,
}

#[cfg(feature = "dmabuf")]
struct DmabufReadbackWorker {
    job_tx: Option<mpsc::Sender<DmabufReadbackJob>>,
    join_handle: Option<JoinHandle<()>>,
}

#[cfg(feature = "dmabuf")]
fn init_worker_gles_renderer(egl_device: EGLDevice) -> Result<(GlesRenderer, FormatSet)> {
    // SAFETY:
    // Operation: `EGLDisplay::new(egl_device)`.
    // Contract from `smithay::backend::egl::EGLDisplay::new`:
    // - No external non-Smithay code may call `eglTerminate` on
    //   the underlying EGLDisplay returned for `egl_device`.
    // Evidence: `wprsd` only accesses EGL through Smithay, and
    // `egl_device` was just enumerated from `EGLDevice::enumerate()`
    // and moved exclusively into this dedicated worker thread.
    let egl_display = unsafe { EGLDisplay::new(egl_device) }
        .context(loc!(), "Failed to initialize EGLDisplay for DRM device.")?;
    let egl_context = EGLContext::new(&egl_display)
        .context(loc!(), "Failed to create EGLContext for GLES readback.")?;
    // SAFETY:
    // Operation: `GlesRenderer::new(egl_context)`.
    // Contract from `smithay::backend::renderer::gles::GlesRenderer::new`:
    // - `egl_context` must not be active (current) on any other thread.
    // Evidence: `egl_context` was just constructed on this worker
    // thread and has never been shared or made current elsewhere.
    let mut renderer = unsafe { GlesRenderer::new(egl_context) }
        .context(loc!(), "Failed to create GlesRenderer for dmabuf readback.")?;
    let _ = renderer.downscale_filter(TextureFilter::Nearest);
    let _ = renderer.upscale_filter(TextureFilter::Nearest);
    let formats = renderer.dmabuf_formats();
    if formats.iter().next().is_none() {
        bail!(
            "EGL display reported zero importable DMA-BUF formats (missing EGL_EXT_image_dma_buf_import)."
        );
    }
    Ok((renderer, formats))
}

#[cfg(feature = "dmabuf")]
impl DmabufReadbackWorker {
    fn spawn(
        egl_device: EGLDevice,
        done_tx: calloop_channel::Sender<DmabufReadbackDone>,
    ) -> Result<(Self, FormatSet)> {
        let (job_tx, job_rx) = mpsc::channel::<DmabufReadbackJob>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<FormatSet>>(1);

        let join_handle = thread::Builder::new()
            .name("wprsd-gl-readback".to_string())
            .spawn(move || {
                let mut renderer = match init_worker_gles_renderer(egl_device) {
                    Ok((renderer, formats)) => {
                        if init_tx.send(Ok(formats)).is_err() {
                            return;
                        }
                        renderer
                    },
                    Err(err) => {
                        // Main thread may already have exited; ignore send error.
                        let _ = init_tx.send(Err(err));
                        return;
                    },
                };

                let mut scratch = DmabufReadbackScratch::default();
                while let Ok(job) = job_rx.recv() {
                    let pixels = readback_dmabuf_with_renderer(
                        &mut renderer,
                        &mut scratch,
                        &job.dmabuf,
                        job.read_rect,
                        job.metadata.format,
                    );
                    let done = DmabufReadbackDone {
                        job_id: job.job_id,
                        surface_id: job.surface_id,
                        generation: job.generation,
                        metadata: job.metadata,
                        read_rect: job.read_rect,
                        pixels,
                    };
                    if done_tx.send(done).is_err() {
                        break;
                    }
                }
            })
            .context(loc!(), "Failed to spawn wprsd-gl-readback worker thread.")?;

        let formats = match init_rx.recv() {
            Ok(Ok(formats)) => formats,
            Ok(Err(err)) => {
                if let Err(panic_err) = join_handle.join() {
                    warn!(?panic_err, "wprsd-gl-readback thread panicked during init.");
                }
                return Err(err);
            },
            Err(_) => {
                if let Err(panic_err) = join_handle.join() {
                    warn!(?panic_err, "wprsd-gl-readback thread panicked during init.");
                }
                bail!("wprsd-gl-readback worker exited before completing EGL initialization.");
            },
        };

        Ok((
            Self {
                job_tx: Some(job_tx),
                join_handle: Some(join_handle),
            },
            formats,
        ))
    }

    fn enqueue(&self, job: DmabufReadbackJob) -> Result<()> {
        self.job_tx
            .as_ref()
            .context(loc!(), "wprsd-gl-readback channel is closed.")?
            .send(job)
            .map_err(|_| anyhow!("wprsd-gl-readback worker thread stopped unexpectedly."))
    }
}

#[cfg(feature = "dmabuf")]
impl Drop for DmabufReadbackWorker {
    fn drop(&mut self) {
        // Close channel before joining so the worker exits its recv loop.
        drop(self.job_tx.take());
        if let Some(handle) = self.join_handle.take()
            && let Err(err) = handle.join()
        {
            warn!(
                ?err,
                "wprsd-gl-readback worker thread panicked on shutdown."
            );
        }
    }
}

#[cfg(feature = "dmabuf")]
struct SelectedRenderNode {
    path: PathBuf,
    drm_node: DrmNode,
    drm_device_fd: DrmDeviceFd,
    egl_device: EGLDevice,
}

#[cfg(feature = "dmabuf")]
fn open_drm_render_node(path: &Path) -> Result<(DrmNode, DrmDeviceFd)> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .with_context(loc!(), || {
            format!("Failed to open DRM render node {path:?}.")
        })?;
    let node = DrmNode::from_file(&file).with_context(loc!(), || {
        format!("{path:?} is not a valid DRM device node.")
    })?;
    let render_node = match node.ty() {
        NodeType::Render => node,
        other => bail!(
            "DRM device {path:?} has node type {other:?}; expected a DRM render node (e.g., /dev/dri/renderD128)."
        ),
    };
    let drm_device_fd = DrmDeviceFd::new(DeviceFd::from(OwnedFd::from(file)));
    Ok((render_node, drm_device_fd))
}

#[cfg(feature = "dmabuf")]
fn has_any_dri_render_node() -> bool {
    let Ok(entries) = fs::read_dir("/dev/dri") else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with("renderD"))
    })
}

/// Probes whether the dynamic linker can load shared library `name` via
/// `dlopen(name, RTLD_LAZY | RTLD_LOCAL)`, immediately closing the temporary
/// handle on success.
///
/// # Safety
///
/// The caller must ensure that `name` refers to a trusted shared library (or a
/// nonexistent name expected to fail resolution) whose ELF initialization
/// routines (`.init_array` / `DT_INIT`) and termination routines
/// (`.fini_array` / `DT_FINI`) preserve Rust memory-safety invariants and do
/// not unwind foreign exceptions across the C ABI boundary.
#[cfg(feature = "dmabuf")]
unsafe fn probe_shared_library(name: &CStr) -> Result<()> {
    // Serializes `dlopen`/`dlerror`/`dlclose` across concurrent probes in this
    // process (POSIX does not mandate thread-local `dlerror` on every target,
    // even though glibc and musl provide it on Linux).
    static DLOPEN_PROBE_LOCK: Mutex<()> = Mutex::new(());
    let _guard = DLOPEN_PROBE_LOCK
        .lock()
        .expect("dlopen probe lock poisoned");

    // SAFETY:
    // Operation: `libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL)`.
    // Contract from POSIX `dlopen(3)` / `libc::dlopen`:
    // - `filename` must point to a valid NUL-terminated C string readable for
    //   the duration of the call.
    // - `flag` must be a valid bitmask containing `RTLD_LAZY` or `RTLD_NOW`.
    // - Any ELF initialization routines executed by loading `name` must
    //   preserve Rust soundness and must not unwind across the C ABI boundary.
    // Evidence:
    // - `name: &CStr` guarantees `name.as_ptr()` is non-null, valid for reads
    //   through its NUL terminator, and remains live for the duration of the
    //   call.
    // - `libc::RTLD_LAZY | libc::RTLD_LOCAL` is a valid POSIX flag mask
    //   matching `libloading::Library::new`.
    // - By this function's `# Safety` precondition, the caller guarantees that
    //   any loaded library's init/fini routines preserve Rust soundness and do
    //   not unwind across FFI.
    // Postcondition:
    // - Returns either null (failure; error recorded for `dlerror()`) or an
    //   opaque non-null dynamic linker handle with an incremented reference
    //   count owned exclusively by this function until `libc::dlclose`.
    let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
    if !handle.is_null() {
        // SAFETY:
        // Operation: `libc::dlclose(handle)`.
        // Contract from POSIX `dlclose(3)` / `libc::dlclose`:
        // - `handle` must be a live, non-null handle previously returned by
        //   `dlopen` that has not already been closed.
        // - No code may dereference symbols resolved solely through this
        //   handle after closing, and any termination routines run when the
        //   reference count drops to zero must preserve Rust soundness.
        // Evidence:
        // - `!handle.is_null()` was verified immediately above; `handle` came
        //   directly from `libc::dlopen` above and has neither been closed nor
        //   shared.
        // - No symbols were resolved from `handle`, so no pointers into the
        //   loaded object escape this function.
        // - By this function's `# Safety` precondition, termination routines
        //   preserve Rust soundness and do not unwind across FFI.
        // Postcondition:
        // - Decrements the shared object's reference count and invalidates
        //   `handle`; `handle` is not used again.
        let close_rc = unsafe { libc::dlclose(handle) };
        if close_rc != 0 {
            debug!(
                library = %name.to_string_lossy(),
                rc = close_rc,
                "dlclose failed after successful shared-library probe."
            );
        }
        return Ok(());
    }

    // SAFETY:
    // Operation: `libc::dlerror()`.
    // Contract from POSIX `dlerror(3)`:
    // - Takes no arguments; returns either null or a pointer to a
    //   NUL-terminated diagnostic string owned by libc that remains valid
    //   until the next `dlopen`/`dlsym`/`dlclose`/`dlerror` call.
    // Evidence: `libc::dlopen` just returned null on this thread while holding
    // `DLOPEN_PROBE_LOCK`, and no intervening `dl*` call occurred.
    let err_ptr = unsafe { libc::dlerror() };
    let err_msg = if err_ptr.is_null() {
        "unknown dlopen error".to_string()
    } else {
        // SAFETY:
        // Operation: `CStr::from_ptr(err_ptr.cast_const())`.
        // Contract from `std::ffi::CStr::from_ptr`:
        // - `ptr` must be non-null and valid for reads of bytes up to and
        //   including a NUL terminator within a single allocation and within
        //   `isize::MAX` bytes.
        // - The pointed-to bytes must not be mutated for the lifetime of the
        //   returned `&CStr`.
        // Evidence:
        // - `!err_ptr.is_null()` was verified on the branch above.
        // - By POSIX `dlerror(3)`, a non-null return value points to a
        //   NUL-terminated human-readable diagnostic string inside a single
        //   libc-owned buffer (well within `isize::MAX` bytes).
        // - On Linux (glibc/musl) `dlerror` storage is thread-local, and
        //   `DLOPEN_PROBE_LOCK` remains held across this expression with no
        //   intervening `dl*` call, so nothing mutates the buffer while the
        //   temporary `&CStr` is live.
        // - `.to_string_lossy().into_owned()` copies the string into an owned
        //   `String` before the temporary `&CStr` and `_guard` drop.
        unsafe { CStr::from_ptr(err_ptr.cast_const()) }
            .to_string_lossy()
            .into_owned()
    };
    Err(anyhow!(
        "Failed to load {}: {err_msg}",
        name.to_string_lossy()
    ))
}

/// Checks whether the platform EGL loader (`libEGL.so.1`, or `libEGL.so` on
/// OpenBSD) can be loaded before invoking Smithay's EGL APIs.
#[cfg(feature = "dmabuf")]
pub(crate) fn probe_libegl_available() -> Result<()> {
    // UPSTREAM WORKAROUND TODO: Remove this preflight probe once upstream
    // Smithay returns `Result` instead of panicking in
    // `smithay::backend::egl::ffi::egl::LIB` (`expect("Failed to load LibEGL")`).
    const LIBEGL_SONAME: &CStr = if cfg!(target_os = "openbsd") {
        c"libEGL.so"
    } else {
        c"libEGL.so.1"
    };

    // SAFETY:
    // Operation: `probe_shared_library(LIBEGL_SONAME)`.
    // Contract from `probe_shared_library`: `LIBEGL_SONAME` must refer to a
    // trusted shared library whose dynamic linker init/fini routines preserve
    // Rust soundness and do not unwind across FFI.
    // Evidence: `LIBEGL_SONAME` is a fixed compile-time constant naming the
    // platform's standard EGL loader (`libEGL.so.1` / OpenBSD `libEGL.so`),
    // matching `smithay::backend::egl::ffi::egl::LIB_NAME` — the same trusted
    // host system library that Smithay's EGL backend loads via `libloading`.
    unsafe { probe_shared_library(LIBEGL_SONAME) }
}

#[cfg(feature = "dmabuf")]
fn select_hardware_render_node(explicit_path: Option<&Path>) -> Result<SelectedRenderNode> {
    if let Some(path) = explicit_path {
        let (drm_node, drm_device_fd) = open_drm_render_node(path)?;
        probe_libegl_available().with_context(loc!(), || {
            format!("EGL runtime library is unavailable for --drm-render-node {path:?}.")
        })?;
        let devices = EGLDevice::enumerate().with_context(loc!(), || {
            format!(
                "Failed to enumerate EGL devices via libEGL.so.1 for --drm-render-node {path:?}."
            )
        })?;
        for device in devices {
            if device.is_software() {
                continue;
            }
            if let Ok(Some(dev_node)) = device.try_get_render_node()
                && dev_node.dev_id() == drm_node.dev_id()
            {
                return Ok(SelectedRenderNode {
                    path: path.to_path_buf(),
                    drm_node,
                    drm_device_fd,
                    egl_device: device,
                });
            }
        }
        bail!(
            "No hardware EGLDevice matches --drm-render-node {path:?} (dev_id={}).",
            drm_node.dev_id()
        );
    }

    if !has_any_dri_render_node() {
        bail!("No /dev/dri/renderD* hardware DRM render nodes found.");
    }

    probe_libegl_available().context(
        loc!(),
        "EGL runtime library is unavailable for hardware DMA-BUF.",
    )?;
    let devices = EGLDevice::enumerate()
        .context(loc!(), "Failed to enumerate EGL devices via libEGL.so.1.")?;
    let mut last_err = None;
    for device in devices {
        if device.is_software() {
            continue;
        }
        let Ok(Some(node)) = device.try_get_render_node() else {
            continue;
        };
        let render_node = match node.ty() {
            NodeType::Render => node,
            _ => match node.node_with_type(NodeType::Render) {
                Some(Ok(rn)) => rn,
                _ => continue,
            },
        };
        let Some(path) = render_node.dev_path() else {
            continue;
        };
        match open_drm_render_node(&path) {
            Ok((opened_node, drm_device_fd)) => {
                return Ok(SelectedRenderNode {
                    path,
                    drm_node: opened_node,
                    drm_device_fd,
                    egl_device: device,
                });
            },
            Err(err) => {
                last_err = Some(err);
            },
        }
    }

    match last_err {
        Some(err) => Err(err),
        None => bail!(
            "No hardware DRM render node EGL device available (software EGL devices such as swrast are skipped)."
        ),
    }
}

/// Active Linux DMA-BUF + explicit DRM syncobj + worker-thread GLES readback
/// backend owned by [`WprsServerState`].
#[cfg(feature = "dmabuf")]
pub(crate) struct DmabufBackend {
    pub(crate) render_node_path: PathBuf,
    pub(crate) _dmabuf_global: DmabufGlobal,
    pub(crate) supported_formats: FormatSet,
    pub(crate) drm_syncobj_state: Option<DrmSyncobjState>,
    worker: DmabufReadbackWorker,
}

#[cfg(feature = "dmabuf")]
impl DmabufBackend {
    fn init_hardware(
        explicit_render_node: Option<&Path>,
        dh: &DisplayHandle,
        lh: &LoopHandle<'static, WprsServerState>,
        dmabuf_state: &mut DmabufState,
    ) -> Result<Self> {
        let selected = select_hardware_render_node(explicit_render_node)?;
        let (done_tx, done_rx) = calloop_channel::channel::<DmabufReadbackDone>();
        let (worker, supported_formats) =
            DmabufReadbackWorker::spawn(selected.egl_device, done_tx)?;

        let default_feedback =
            DmabufFeedbackBuilder::new(selected.drm_node.dev_id(), supported_formats.clone())
                .build()
                .context(loc!(), "Failed to build default zwp_linux_dmabuf feedback.")?;
        let dmabuf_global = dmabuf_state
            .create_global_with_default_feedback::<WprsServerState>(dh, &default_feedback);

        let drm_syncobj_state = if supports_syncobj_eventfd(&selected.drm_device_fd) {
            Some(DrmSyncobjState::new::<WprsServerState>(
                dh,
                selected.drm_device_fd,
            ))
        } else {
            info!(
                render_node = ?selected.path,
                "DRM syncobj eventfd unsupported on render node; disabling wp_linux_drm_syncobj_manager_v1."
            );
            None
        };

        lh.insert_source(done_rx, |event, _, state| {
            if let calloop_channel::Event::Msg(done) = event {
                state.on_dmabuf_readback_done(done);
            }
        })
        .map_err(|err| anyhow!("Failed to register dmabuf readback channel: {err}"))?;

        info!(
            render_node = ?selected.path,
            formats = supported_formats.iter().count(),
            explicit_sync = drm_syncobj_state.is_some(),
            "Initialized Linux DMA-BUF GLES readback backend."
        );

        Ok(Self {
            render_node_path: selected.path,
            _dmabuf_global: dmabuf_global,
            supported_formats,
            drm_syncobj_state,
            worker,
        })
    }

    /// Initializes hardware DMA-BUF support according to `config`.
    ///
    /// - `DmabufMode::Off`: returns `Ok(None)` without probing `/dev/dri` or
    ///   loading `libEGL.so.1`.
    /// - `DmabufMode::Auto`: probes hardware DRM render nodes (skipping
    ///   software EGL devices like Mesa `swrast`); logs one clear message and
    ///   returns `Ok(None)` if unavailable (never fails startup).
    /// - `DmabufMode::On`: requires hardware DMA-BUF + EGL/`GlesRenderer` and
    ///   returns an actionable `Err` if unavailable.
    pub(crate) fn init(
        config: &DmabufConfig,
        dh: &DisplayHandle,
        lh: &LoopHandle<'static, WprsServerState>,
        dmabuf_state: &mut DmabufState,
    ) -> Result<Option<Self>> {
        if config.mode == DmabufMode::Off {
            return Ok(None);
        }

        match Self::init_hardware(config.drm_render_node.as_deref(), dh, lh, dmabuf_state) {
            Ok(backend) => Ok(Some(backend)),
            Err(err) => match config.mode {
                DmabufMode::Off => unreachable!(),
                DmabufMode::On => Err(err).context(
                    loc!(),
                    "Failed to initialize required hardware DMA-BUF backend (--dmabuf=on).",
                ),
                DmabufMode::Auto => {
                    if let Some(node) = &config.drm_render_node {
                        warn!(
                            path = ?node,
                            error = %format!("{err:#}"),
                            "Explicit --drm-render-node failed to initialize in auto mode; continuing in headless wl_shm-only mode."
                        );
                    } else {
                        info!(
                            reason = %format!("{err:#}"),
                            "No hardware DRM render node / EGL backend available; running in headless wl_shm-only mode."
                        );
                    }
                    Ok(None)
                },
            },
        }
    }

    pub(crate) fn enqueue(&self, job: DmabufReadbackJob) -> Result<()> {
        self.worker.enqueue(job)
    }
}

#[cfg(test)]
#[path = "dmabuf_tests.rs"]
mod tests;
