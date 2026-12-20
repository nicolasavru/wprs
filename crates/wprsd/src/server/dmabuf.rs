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

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::HashSet;
#[cfg(feature = "dmabuf")]
use std::ffi::CStr;
use std::fmt;
#[cfg(feature = "dmabuf")]
use std::fs;
#[cfg(feature = "dmabuf")]
use std::fs::OpenOptions;
use std::io;
#[cfg(all(feature = "dmabuf", target_os = "linux"))]
use std::mem::size_of;
use std::num::NonZeroUsize;
use std::os::fd::AsFd;
#[cfg(feature = "dmabuf")]
use std::os::fd::AsRawFd;
use std::os::fd::BorrowedFd;
#[cfg(all(feature = "dmabuf", target_os = "linux"))]
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
#[cfg(feature = "dmabuf")]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(feature = "dmabuf")]
use std::path::Path;
#[cfg(feature = "dmabuf")]
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(any(feature = "dmabuf", test))]
use std::sync::Mutex;
#[cfg(feature = "dmabuf")]
use std::sync::Weak;
#[cfg(feature = "dmabuf")]
use std::sync::atomic::AtomicBool;
#[cfg(any(feature = "dmabuf", test))]
use std::sync::atomic::AtomicU64;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
#[cfg(any(feature = "dmabuf", test))]
use std::sync::atomic::Ordering;
#[cfg(feature = "dmabuf")]
use std::sync::mpsc;
#[cfg(feature = "dmabuf")]
use std::thread;
#[cfg(feature = "dmabuf")]
use std::thread::JoinHandle;
#[cfg(any(feature = "dmabuf", test))]
use std::time::Duration;
use std::time::Instant;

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
use nix::time::ClockId;
#[cfg(feature = "dmabuf")]
use nix::time::clock_gettime;
use smithay::backend::allocator::Buffer;
use smithay::backend::allocator::Format;
use smithay::backend::allocator::Fourcc;
use smithay::backend::allocator::Modifier;
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::allocator::dmabuf::WeakDmabuf;
#[cfg(any(feature = "dmabuf", test))]
use smithay::backend::allocator::format::FormatSet;
use smithay::backend::allocator::format::has_alpha;
#[cfg(feature = "dmabuf")]
use smithay::backend::drm::DrmDeviceFd;
#[cfg(feature = "dmabuf")]
use smithay::backend::drm::DrmNode;
#[cfg(feature = "dmabuf")]
use smithay::backend::drm::NodeType;
#[cfg(feature = "dmabuf")]
use smithay::backend::drm::WeakDrmDeviceFd;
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
use smithay::reexports::calloop;
#[cfg(feature = "dmabuf")]
use smithay::reexports::calloop::EventSource;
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
use smithay::reexports::drm::control::Device as DrmControlDevice;
#[cfg(feature = "dmabuf")]
use smithay::reexports::drm::control::syncobj::Handle as DrmSyncobjHandle;
#[cfg(feature = "dmabuf")]
use smithay::reexports::rustix;
#[cfg(feature = "vulkan")]
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1::TrancheFlags;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_manager_v1;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_surface_v1;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_timeline_v1;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::Weak as WlWeak;
use smithay::reexports::wayland_server::backend::ClientId as WaylandClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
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
use smithay::wayland::compositor;
#[cfg(feature = "dmabuf")]
use smithay::wayland::compositor::Blocker;
#[cfg(feature = "dmabuf")]
use smithay::wayland::compositor::BlockerState;
use smithay::wayland::compositor::BufferAssignment as SmithayBufferAssignment;
use smithay::wayland::compositor::Cacheable;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::HookId;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::compositor::SurfaceData;
#[cfg(feature = "dmabuf")]
use smithay::wayland::dmabuf::DmabufFeedback;
#[cfg(feature = "dmabuf")]
use smithay::wayland::dmabuf::DmabufFeedbackBuilder;
use smithay::wayland::dmabuf::DmabufGlobal;
#[cfg(feature = "dmabuf")]
use smithay::wayland::dmabuf::DmabufState;
use smithay::wayland::dmabuf::get_dmabuf;
#[cfg(feature = "dmabuf")]
use smithay::wayland::drm_syncobj::supports_syncobj_eventfd;

use speshka::buffer_pointer::BufferPointer;
use speshka::filtering;
use speshka::sharding_compression::ShardingCompressor;
use wprs_protocol::args::DmabufConfig;
use wprs_protocol::args::DmabufMode;
use wprs_protocol::local_fd::LocalDmabufBufferHeader;
use wprs_protocol::local_fd::LocalDmabufIdCache;
use wprs_protocol::local_fd::LocalFdChannel;
use wprs_protocol::local_fd::MAX_LOCAL_DMABUF_BUFFERS;
use wprs_protocol::local_fd::MAX_LOCAL_DMABUF_PLANES;
use wprs_protocol::local_fd::MAX_LOCAL_DMABUF_TIMELINES;
use wprs_protocol::local_fd::validate_dmabuf_flags;
use wprs_protocol::local_fd::validate_dmabuf_linear_plane_layout;
#[cfg(target_os = "linux")]
use wprs_protocol::local_fd::validate_dmabuf_plane_fd;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Request;
#[cfg(feature = "vulkan")]
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
#[cfg(any(feature = "vulkan", test))]
use wprs_protocol::serialization::wayland::HdrToneMapMode;
use wprs_protocol::serialization::wayland::LocalDmabufCommit;
use wprs_protocol::serialization::wayland::LocalDmabufHostCaps;
use wprs_protocol::serialization::wayland::LocalDmabufSyncPoint;
use wprs_protocol::serialization::wayland::LocalDmabufTranche;
use wprs_protocol::serialization::wayland::MAX_LOCAL_DMABUF_FORMATS;
use wprs_protocol::serialization::wayland::MAX_LOCAL_DMABUF_TRANCHES;
#[cfg(any(feature = "vulkan", test))]
use wprs_protocol::serialization::wayland::SurfaceColorDescription;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::proto_conv::ClientIdExt;
use crate::proto_conv::WlSurfaceIdExt;
use crate::server::PendingDamage;
use crate::server::WprsServerState;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf_sync::HardwareSyncobjState;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf_sync::SyncobjHandleOps;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf_sync::SyncobjSignalHandle;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf_sync::SyncobjWaitBlocker;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf_sync::SyncobjWaitSource;
#[cfg(feature = "vulkan")]
use crate::server::dmabuf_sync::VulkanBackendActiveFlag;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf_sync::WaitFdHandle;
#[cfg(feature = "vulkan")]
use crate::server::smithay_handlers::color_representation::Nv12ColorRepresentation;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::GpuTileHashKey;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::VramCacheDelta;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::VulkanComputeContext;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::VulkanComputeEngine;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::VulkanDirtyFrame;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::VulkanFrameOutcome;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::VulkanVideoEncodeRequest;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::VulkanVideoProcessOutcome;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::abi::apply_vulkan_frame_in_place;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::abi::build_pixels_from_vulkan_patches;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::pipeline::VulkanProcessError;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::pipeline::vk_format_for_fourcc;
#[cfg(feature = "vulkan")]
use crate::video::tracker::HwVideoEncodeLimits;
#[cfg(feature = "vulkan")]
use crate::video::tracker::PendingVideoRefresh;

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

/// Returns whether `fourcc` is in the Phase 1 GLES DMA-BUF allowlist.
///
/// Includes 8-bit sRGB (`Argb8888`, `Xrgb8888`, `Abgr8888`, `Xbgr8888`) and
/// 10-bit (`Argb2101010`, `Xrgb2101010`, `Abgr2101010`, `Xbgr2101010`), while
/// excluding FP16 (`Abgr16161616f`, `Xbgr16161616f` — which GLES `GL_RGBA8`
/// readback would hard-clamp and darken without linear-to-sRGB OETF), `P010`,
/// `Nv12` and packed YUV (Smithay's EGL DMA-BUF import passes zero YUV matrix/
/// range hints), `R8`, and `Rg88`.
#[inline]
pub fn is_gles_dmabuf_format_allowed(fourcc: Fourcc) -> bool {
    matches!(
        fourcc,
        Fourcc::Argb8888
            | Fourcc::Xrgb8888
            | Fourcc::Abgr8888
            | Fourcc::Xbgr8888
            | Fourcc::Argb2101010
            | Fourcc::Xrgb2101010
            | Fourcc::Abgr2101010
            | Fourcc::Xbgr2101010
    )
}

/// Returns whether `fourcc` is one of the 4 10-bit RGB formats supported for
/// sampled DMA-BUF readback.
#[inline]
pub fn is_10bit_rgb_fourcc(fourcc: Fourcc) -> bool {
    matches!(
        fourcc,
        Fourcc::Argb2101010 | Fourcc::Xrgb2101010 | Fourcc::Abgr2101010 | Fourcc::Xbgr2101010
    )
}

/// Returns whether `fourcc` is one of the 2 FP16 RGB formats supported on
/// Vulkan compute with `CM5` HDR-to-SDR tone-mapping (`59.1.A`).
///
/// Always excluded from the GLES-only allowlist (`is_gles_dmabuf_format_allowed`)
/// because GLES `GL_RGBA8` readback clamps and darkens linear/scRGB FP16.
#[inline]
pub fn is_fp16_rgb_fourcc(fourcc: Fourcc) -> bool {
    matches!(fourcc, Fourcc::Abgr16161616f | Fourcc::Xbgr16161616f)
}

/// Resolves the GPU compute HDR-to-SDR tone-mapping mode (`CM5`) from a
/// surface's committed [`SurfaceColorDescription`] and DMA-BUF [`Fourcc`].
#[cfg(any(feature = "vulkan", test))]
#[inline]
pub fn resolve_dmabuf_hdr_tone_map_mode(
    color_description: Option<&SurfaceColorDescription>,
    fourcc: Fourcc,
) -> HdrToneMapMode {
    if let Some(desc) = color_description {
        let mode = desc.image_description.hdr_tone_map_mode();
        if mode != HdrToneMapMode::Sdr {
            return mode;
        }
    }
    if is_fp16_rgb_fourcc(fourcc) {
        HdrToneMapMode::LinearScRgb { sdr_white_nits: 80 }
    } else {
        HdrToneMapMode::Sdr
    }
}

/// Filters an EGL/GLES [`FormatSet`] to the explicit Phase 1 GLES allowlist.
#[cfg(any(feature = "dmabuf", test))]
pub fn filter_gles_dmabuf_formats(formats: &FormatSet) -> FormatSet {
    formats
        .iter()
        .copied()
        .filter(|fmt| is_gles_dmabuf_format_allowed(fmt.code))
        .collect()
}

/// Filters a [`FormatSet`] to the explicit Vulkan compute allowlist (`CM1`,
/// `CM5`, `59.1.A`): keeps allowlisted 8-bit formats plus 10-bit and FP16
/// (`ABGR16161616F`/`XBGR16161616F`) `(fourcc, modifier)` pairs verified as
/// `SAMPLED_IMAGE` + `DMA_BUF_EXT` `IMPORTABLE` on Vulkan, while excluding
/// `P010`, `NV12` (added separately via Vulkan modifier query), `R8`, and `RG88`.
#[cfg(any(feature = "vulkan", test))]
pub fn filter_vulkan_dmabuf_formats<F>(formats: &FormatSet, mut vk_supports: F) -> FormatSet
where
    F: FnMut(Fourcc, Modifier) -> bool,
{
    formats
        .iter()
        .copied()
        .filter(|fmt| {
            if is_10bit_rgb_fourcc(fmt.code) || is_fp16_rgb_fourcc(fmt.code) {
                return vk_supports(fmt.code, fmt.modifier);
            }
            is_gles_dmabuf_format_allowed(fmt.code)
        })
        .collect()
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
    if num_planes == 0 || num_planes > MAX_LOCAL_DMABUF_PLANES {
        bail!(
            "dmabuf import rejected: unsupported plane count {num_planes} (expected 1..={MAX_LOCAL_DMABUF_PLANES})."
        );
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
pub(crate) fn dmabuf_buffer_metadata(dmabuf: &Dmabuf) -> Result<BufferMetadata> {
    let target_format = target_buffer_format_for_fourcc(dmabuf.format().code);
    let size = dmabuf.size();
    validate_dmabuf_import_params(size.w, size.h, dmabuf.num_planes(), true, target_format)
}

/// Strictly validates a client-submitted [`Dmabuf`] during
/// `DmabufHandler::dmabuf_imported` against `format_supported`, allowed flags,
/// plane count, linear stride/layout bounds, overflow checks, and Linux
/// `fstat` plane FD backing size.
pub(crate) fn validate_dmabuf_import_strict(
    dmabuf: &Dmabuf,
    format_supported: bool,
) -> Result<BufferMetadata> {
    validate_dmabuf_flags(dmabuf.flags().bits())?;
    let format = dmabuf.format();
    let target_format = target_buffer_format_for_fourcc(format.code);
    let size = dmabuf.size();
    let num_planes = dmabuf.num_planes();
    let metadata =
        validate_dmabuf_import_params(size.w, size.h, num_planes, format_supported, target_format)?;

    let height_u32 = size.h as u32;
    let width_u32 = size.w as u32;
    let is_nv12 = format.code == Fourcc::Nv12;
    if is_nv12 && (!width_u32.is_multiple_of(2) || !height_u32.is_multiple_of(2)) {
        bail!(
            "dmabuf import rejected: NV12 requires even dimensions (got {}x{}).",
            size.w,
            size.h
        );
    }
    let is_linear = format.modifier == Modifier::Linear;
    let handles: Vec<BorrowedFd<'_>> = dmabuf.handles().collect();
    let offsets: Vec<u32> = dmabuf.offsets().collect();
    let strides: Vec<u32> = dmabuf.strides().collect();
    if handles.len() != num_planes || offsets.len() != num_planes || strides.len() != num_planes {
        bail!(
            "dmabuf import rejected: inconsistent plane arrays (handles={}, offsets={}, strides={}, num_planes={num_planes}).",
            handles.len(),
            offsets.len(),
            strides.len()
        );
    }

    for idx in 0..num_planes {
        let offset = offsets[idx];
        let stride = strides[idx];
        if stride == 0 {
            bail!("dmabuf import rejected: plane {idx} has stride 0.");
        }
        let plane_height = if is_nv12 && idx == 1 {
            height_u32 / 2
        } else {
            height_u32
        };
        stride
            .checked_mul(plane_height)
            .and_then(|bytes| bytes.checked_add(offset))
            .with_context(loc!(), || {
                format!(
                    "dmabuf import rejected: plane {idx} size overflow (offset={offset}, stride={stride}, height={plane_height})."
                )
            })?;
        if idx == 0 {
            validate_dmabuf_linear_plane_layout(
                format.code as u32,
                u64::from(format.modifier),
                size.w,
                num_planes,
                stride,
            )?;
        } else if is_linear && is_nv12 && idx == 1 && stride < width_u32 {
            bail!(
                "dmabuf import rejected: linear NV12 UV plane stride {stride} < width {width_u32}."
            );
        }
        #[cfg(target_os = "linux")]
        validate_dmabuf_plane_fd(handles[idx], idx, offset, stride, plane_height, is_linear)?;
    }

    Ok(metadata)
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

/// Copies mapped GLES PBO bytes into `out`, reusing `out`'s heap capacity
/// without zero-filling spare bytes, and applies R/B channel swizzle and/or
/// opaque alpha normalization as needed.
///
/// Uses normal WB-friendly memory copies (never `vmovntdqa`); see
/// [`rgba_to_bgra_in_place`].
pub fn copy_and_convert_gles_pixels_into(
    src: &[u8],
    src_is_rgba: bool,
    target_format: BufferFormat,
    out: &mut Vec<u8>,
) {
    assert!(
        src.len().is_multiple_of(4),
        "mapped GLES pixel length must be a multiple of 4"
    );
    out.clear();
    out.extend_from_slice(src);
    match (src_is_rgba, target_format) {
        (true, BufferFormat::Argb8888) => rgba_to_bgra_in_place(out),
        (true, BufferFormat::Xrgb8888) => rgba_to_bgrx_in_place(out),
        (false, BufferFormat::Argb8888) => {},
        (false, BufferFormat::Xrgb8888) => force_opaque_alpha_in_place(out),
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
    let mut out = Vec::with_capacity(src.len());
    copy_and_convert_gles_pixels_into(src, src_is_rgba, target_format, &mut out);
    out
}

/// Single-slot reusable readback `Vec<u8>` handback shared between
/// `"wprsd-gl-readback"` and `wprsd`'s main thread (`on_dmabuf_readback_done`)
/// to avoid per-frame `31–56 MiB` `mmap`/`munmap` TLB shootdowns and
/// cross-thread `free` churn.
#[cfg(any(feature = "dmabuf", test))]
#[derive(Clone, Debug, Default)]
pub(crate) struct ReadbackBufferRecycler {
    slot: Arc<Mutex<Option<(Vec<u8>, Instant)>>>,
}

#[cfg(any(feature = "dmabuf", test))]
impl ReadbackBufferRecycler {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Takes the recycled buffer (cleared, retaining capacity) or returns an
    /// empty `Vec::new()` when the slot is empty.
    pub(crate) fn take(&self) -> Vec<u8> {
        let mut guard = self.slot.lock().unwrap();
        let mut buf = guard.take().map_or_else(Vec::new, |(b, _)| b);
        buf.clear();
        buf
    }

    /// Clears `buf` (preserving capacity) and returns it to the slot, retaining
    /// whichever buffer has the larger capacity if one is already cached.
    pub(crate) fn put(&self, mut buf: Vec<u8>, now: Instant) {
        if buf.capacity() == 0 {
            return;
        }
        buf.clear();
        let mut guard = self.slot.lock().unwrap();
        let replace = guard
            .as_ref()
            .is_none_or(|(existing, _)| buf.capacity() >= existing.capacity());
        if replace {
            *guard = Some((buf, now));
        }
    }

    /// Drops any cached scratch buffer unconditionally (e.g., on disconnect),
    /// returning `true` if a buffer was freed.
    pub(crate) fn clear(&self) -> bool {
        self.slot.lock().unwrap().take().is_some()
    }

    /// Drops the cached scratch buffer if it has been idle for at least
    /// `idle_timeout`, returning `true` if a buffer was freed.
    pub(crate) fn drop_if_idle(&self, now: Instant, idle_timeout: Duration) -> bool {
        let mut guard = self.slot.lock().unwrap();
        if guard
            .as_ref()
            .is_some_and(|(_, last_used)| now.saturating_duration_since(*last_used) >= idle_timeout)
        {
            guard.take();
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub(crate) fn cached_capacity(&self) -> usize {
        self.slot
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |(buf, _)| buf.capacity())
    }
}

/// Per-client cap on concurrently armed async DMA-BUF / syncobj `eventfd`
/// fence blockers (prevents `RLIMIT_NOFILE` exhaustion from unsubmitted points).
pub(crate) const MAX_PENDING_FENCE_BLOCKERS_PER_CLIENT: usize = 32;

/// Global cap on concurrently armed async DMA-BUF / syncobj `eventfd` fence
/// blockers across all Wayland clients.
pub(crate) const MAX_PENDING_FENCE_BLOCKERS_GLOBAL: usize = 256;

#[derive(Debug)]
struct PendingFenceBlocker<T> {
    client_id: ClientId,
    surface_id: WlSurfaceId,
    token: T,
}

/// Tracks active async DMA-BUF / syncobj `calloop` fence-blocker registrations
/// per client and per surface so unsubmitted syncobj points are bounded and
/// unregistered immediately on surface destruction or client disconnect.
#[derive(Debug)]
pub(crate) struct DmabufFenceBlockerTracker<T> {
    max_per_client: usize,
    max_global: usize,
    next_id: u64,
    entries: HashMap<u64, PendingFenceBlocker<T>>,
    per_client_counts: HashMap<ClientId, usize>,
    by_surface: HashMap<WlSurfaceId, Vec<u64>>,
}

impl<T> Default for DmabufFenceBlockerTracker<T> {
    fn default() -> Self {
        Self::with_limits(
            MAX_PENDING_FENCE_BLOCKERS_PER_CLIENT,
            MAX_PENDING_FENCE_BLOCKERS_GLOBAL,
        )
    }
}

impl<T> DmabufFenceBlockerTracker<T> {
    pub(crate) fn with_limits(max_per_client: usize, max_global: usize) -> Self {
        Self {
            max_per_client,
            max_global,
            next_id: 1,
            entries: HashMap::new(),
            per_client_counts: HashMap::new(),
            by_surface: HashMap::new(),
        }
    }

    pub(crate) fn can_register(&self, client_id: ClientId) -> bool {
        let client_count = self.per_client_counts.get(&client_id).copied().unwrap_or(0);
        client_count < self.max_per_client && self.entries.len() < self.max_global
    }

    pub(crate) fn reserve_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("dmabuf fence blocker id overflowed u64");
        id
    }

    pub(crate) fn insert_reserved(
        &mut self,
        id: u64,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        token: T,
    ) {
        let prev = self.entries.insert(
            id,
            PendingFenceBlocker {
                client_id,
                surface_id,
                token,
            },
        );
        assert!(prev.is_none(), "duplicate dmabuf fence blocker id {id}");
        *self.per_client_counts.entry(client_id).or_insert(0) += 1;
        self.by_surface.entry(surface_id).or_default().push(id);
    }

    /// Removes and returns the token for a blocker whose event source fired.
    pub(crate) fn complete(&mut self, id: u64) -> Option<T> {
        let entry = self.entries.remove(&id)?;
        if let Some(count) = self.per_client_counts.get_mut(&entry.client_id) {
            *count -= 1;
            if *count == 0 {
                self.per_client_counts.remove(&entry.client_id);
            }
        }
        if let Some(ids) = self.by_surface.get_mut(&entry.surface_id) {
            ids.retain(|&existing| existing != id);
            if ids.is_empty() {
                self.by_surface.remove(&entry.surface_id);
            }
        }
        Some(entry.token)
    }

    /// Removes and returns all pending blocker tokens belonging to `surface_id`.
    pub(crate) fn take_for_surface(&mut self, surface_id: WlSurfaceId) -> Vec<T> {
        let Some(ids) = self.by_surface.remove(&surface_id) else {
            return Vec::new();
        };
        let mut tokens = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(entry) = self.entries.remove(&id) {
                if let Some(count) = self.per_client_counts.get_mut(&entry.client_id) {
                    *count -= 1;
                    if *count == 0 {
                        self.per_client_counts.remove(&entry.client_id);
                    }
                }
                tokens.push(entry.token);
            }
        }
        tokens
    }

    #[cfg(test)]
    pub(crate) fn total_pending(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn client_pending(&self, client_id: ClientId) -> usize {
        self.per_client_counts.get(&client_id).copied().unwrap_or(0)
    }
}

/// Tightly packed CPU-side BGRA8/BGRX8 backing store retained per dmabuf
/// surface so damage-cropped GLES readbacks splice only updated rows and
/// reconnects/deferred flushes encode directly without re-reading the GPU.
///
/// Backed by [`filtering::ShadowBuffer`] so dormant idle or detached surfaces
/// compress in place via the shared dormant-shadow sweep and decompress lazily
/// on the next partial patch or reconnect sync.
pub struct DmabufCpuBacking {
    metadata: BufferMetadata,
    pixels: filtering::ShadowBuffer,
    last_active: Instant,
}

impl fmt::Debug for DmabufCpuBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DmabufCpuBacking")
            .field("metadata", &self.metadata)
            .field("uncompressed_len", &self.pixels.len())
            .field("compressed_bytes", &self.pixels.compressed_bytes())
            .field("last_active", &self.last_active)
            .finish()
    }
}

impl DmabufCpuBacking {
    fn validate_full_layout(metadata: BufferMetadata, byte_len: usize) -> Result<usize> {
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
        if byte_len != expected_len {
            bail!(
                "DmabufCpuBacking full pixel length mismatch: got {byte_len}, expected {expected_len}."
            );
        }
        Ok(expected_len)
    }

    /// Creates a CPU backing from a full-frame tightly packed pixel buffer.
    pub fn new_full(metadata: BufferMetadata, pixels: Vec<u8>) -> Result<Self> {
        Self::validate_full_layout(metadata, pixels.len())?;
        Ok(Self {
            metadata,
            pixels: filtering::ShadowBuffer::from_pixels(pixels),
            last_active: Instant::now(),
        })
    }

    #[inline]
    pub const fn metadata(&self) -> BufferMetadata {
        self.metadata
    }

    #[inline]
    pub const fn last_active(&self) -> Instant {
        self.last_active
    }

    #[cfg(all(feature = "dmabuf", test))]
    pub(crate) fn set_last_active(&mut self, last_active: Instant) {
        self.last_active = last_active;
    }

    #[inline]
    pub fn is_compressed(&self) -> bool {
        self.pixels.is_compressed()
    }

    #[inline]
    pub fn compressed_bytes(&self) -> Option<usize> {
        self.pixels.compressed_bytes()
    }

    #[inline]
    pub fn is_dormant_compressible(&self) -> bool {
        self.pixels.is_dormant_compressible()
    }

    pub fn compress_dormant(&mut self, compressor: &mut ShardingCompressor) -> bool {
        self.pixels.compress_dormant(compressor)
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

    /// Ensures the backing buffer is decompressed in place and refreshes
    /// `last_active`.
    pub fn ensure_raw(&mut self, compressor: &mut ShardingCompressor) -> &[u8] {
        self.last_active = Instant::now();
        self.pixels.ensure_raw(compressor)
    }

    /// Returns raw pixel bytes; panics if currently dormant-compressed
    /// (call [`Self::ensure_raw`] first).
    #[inline]
    pub fn pixels(&self) -> &[u8] {
        self.pixels.pixels()
    }

    /// Returns a [`BufferPointer`] view over raw pixels; panics if currently
    /// dormant-compressed (call [`Self::ensure_raw`] first).
    #[inline]
    pub fn as_buffer_pointer(&self) -> BufferPointer<'_, u8> {
        BufferPointer::from_slice(self.pixels.pixels())
    }

    fn ensure_raw_mut_with_opt(
        &mut self,
        compressor: Option<&mut ShardingCompressor>,
        byte_len: usize,
    ) -> &mut [u8] {
        if self.pixels.is_compressed() {
            if let Some(compressor) = compressor {
                return self.pixels.ensure_raw_mut(compressor, byte_len);
            }
            let mut fallback = ShardingCompressor::new(NonZeroUsize::MIN, 1)
                .expect("single-worker fallback compressor init failed");
            return self.pixels.ensure_raw_mut(&mut fallback, byte_len);
        }
        let raw = self.pixels.pixels_mut();
        assert_eq!(
            raw.len(),
            byte_len,
            "DmabufCpuBacking raw byte length diverged from metadata"
        );
        raw
    }

    /// Applies a full or damage-cropped GLES readback rectangle into `self`.
    ///
    /// Full-frame readbacks overwrite the existing raw allocation in place when
    /// dimensions match (avoiding per-frame heap/mmap churn) and allocate only
    /// on resize or when replacing compressed storage; sub-rectangle readbacks
    /// lazily decompress if dormant and splice each row in place.
    pub fn apply_readback(
        &mut self,
        metadata: BufferMetadata,
        rect: DmabufReadRect,
        rect_pixels: &[u8],
        compressor: Option<&mut ShardingCompressor>,
    ) -> Result<()> {
        if rect.is_full(metadata.width, metadata.height) {
            let expected_len = Self::validate_full_layout(metadata, rect_pixels.len())?;
            if !self.pixels.is_compressed() && self.pixels.len() == expected_len {
                self.metadata = metadata;
                self.pixels.pixels_mut().copy_from_slice(rect_pixels);
                self.last_active = Instant::now();
            } else {
                self.metadata = metadata;
                self.pixels = filtering::ShadowBuffer::from_pixels(rect_pixels.to_vec());
                self.last_active = Instant::now();
            }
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

        let full_len = (metadata.height as usize) * (metadata.stride as usize);
        let dst = self.ensure_raw_mut_with_opt(compressor, full_len);
        let dst_stride = metadata.stride as usize;
        let src_row_bytes = (rect.w as usize) * 4;
        let x_byte_offset = (rect.x as usize) * 4;
        for row in 0..(rect.h as usize) {
            let src_start = row * src_row_bytes;
            let dst_start = ((rect.y as usize) + row) * dst_stride + x_byte_offset;
            dst[dst_start..dst_start + src_row_bytes]
                .copy_from_slice(&rect_pixels[src_start..src_start + src_row_bytes]);
        }
        self.last_active = Instant::now();
        Ok(())
    }

    /// Creates a fresh full-frame CPU backing by splicing all patches from a
    /// full-frame [`VulkanDirtyFrame`], verifying complete pixel coverage.
    #[cfg(feature = "vulkan")]
    pub fn new_from_vulkan_patches(
        metadata: BufferMetadata,
        frame: &VulkanDirtyFrame,
    ) -> Result<Self> {
        let pixels = build_pixels_from_vulkan_patches(metadata, frame)?;
        Ok(Self {
            metadata,
            pixels: filtering::ShadowBuffer::from_pixels(pixels),
            last_active: Instant::now(),
        })
    }

    /// Splices compacted dirty quadrant patches from Vulkan compute readback
    /// into `self` (lazily decompressing if dormant).
    ///
    /// Returns `Ok(None)` when `self` was replaced (resize or format change,
    /// requiring full scan damage), or `Ok(Some(rects))` with exact tight
    /// dirty buffer-space rectangles spliced into the existing backing.
    #[cfg(feature = "vulkan")]
    pub fn apply_vulkan_patches(
        &mut self,
        metadata: BufferMetadata,
        frame: &VulkanDirtyFrame,
        compressor: Option<&mut ShardingCompressor>,
    ) -> Result<Option<Vec<Rectangle<i32>>>> {
        if !self.matches(metadata) {
            *self = Self::new_from_vulkan_patches(metadata, frame)?;
            return Ok(None);
        }
        let full_len = (metadata.height as usize) * (metadata.stride as usize);
        let dst = self.ensure_raw_mut_with_opt(compressor, full_len);
        apply_vulkan_frame_in_place(dst, metadata, frame)?;
        let mut rects =
            Vec::with_capacity(frame.patches.len() + usize::from(frame.copy_rect.is_some()));
        if let Some(cr) = frame.copy_rect {
            rects.push(Rectangle::new(
                cr.dst_x as i32,
                cr.dst_y as i32,
                cr.w as i32,
                cr.h as i32,
            ));
        }
        for patch in &frame.patches {
            rects.push(Rectangle::new(
                patch.rect.x,
                patch.rect.y,
                patch.rect.w,
                patch.rect.h,
            ));
        }
        self.last_active = Instant::now();
        Ok(Some(rects))
    }
}

// ---------------------------------------------------------------------------
// `wp_linux_drm_syncobj_v1` handler retaining `timeline_fd` for same-kernel
// `SCM_RIGHTS` forwarding alongside optional hardware `DrmDeviceFd` sync
// ---------------------------------------------------------------------------

// TODO: Switch back to `smithay::wayland::drm_syncobj::DrmSyncobjState` once
// `smithay::wayland::drm_syncobj::DrmTimeline` implements `AsFd` (and supports
// local-passthrough-only timelines without a local `DrmDeviceFd`).

#[cfg(any(feature = "dmabuf", test))]
static NEXT_SYNCOBJ_TIMELINE_SERVER_ID: AtomicU64 = AtomicU64::new(1);

/// Signals an `eventfd(2)` descriptor with the required 8-byte `u64` counter
/// increment (`1u64.to_ne_bytes()`).
#[cfg(feature = "dmabuf")]
pub(crate) fn wake_eventfd(eventfd: BorrowedFd<'_>) -> io::Result<usize> {
    rustix::io::write(eventfd, &1u64.to_ne_bytes()).map_err(io::Error::from)
}

#[cfg(feature = "dmabuf")]
struct DrmSyncobjHandleOps;

#[cfg(feature = "dmabuf")]
impl SyncobjHandleOps for DrmSyncobjHandleOps {
    type WeakDevice = WeakDrmDeviceFd;
    type Syncobj = DrmSyncobjHandle;
    type WaitFd = OwnedFd;

    fn empty_weak_device() -> Self::WeakDevice {
        WeakDrmDeviceFd::new()
    }

    fn destroy_syncobj(device: &Self::WeakDevice, syncobj: Self::Syncobj) {
        if let Some(device) = device.upgrade() {
            let _ = device.destroy_syncobj(syncobj);
        }
    }

    fn register_eventfd(
        device: &Self::WeakDevice,
        syncobj: Self::Syncobj,
        point: u64,
        wait_fd: &Self::WaitFd,
        wait_available: bool,
    ) -> io::Result<()> {
        let device = device
            .upgrade()
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        device.syncobj_eventfd(syncobj, point, wait_fd.as_fd(), wait_available)
    }

    fn wake_wait_fd(wait_fd: &Self::WaitFd) {
        // Best-effort wakeup during timeline invalidation.
        let _ = wake_eventfd(wait_fd.as_fd());
    }
}

#[cfg(feature = "dmabuf")]
#[derive(Debug)]
struct HardwareSyncobjHandle {
    state: HardwareSyncobjState<DrmSyncobjHandleOps>,
}

#[cfg(feature = "dmabuf")]
impl HardwareSyncobjHandle {
    fn import(fd: BorrowedFd<'_>, device: &DrmDeviceFd) -> io::Result<Self> {
        let syncobj = device.fd_to_syncobj(fd, false)?;
        Ok(Self {
            state: HardwareSyncobjState::new(device.downgrade(), syncobj),
        })
    }

    fn device(&self) -> &WeakDrmDeviceFd {
        self.state.device()
    }

    fn syncobj(&self) -> DrmSyncobjHandle {
        self.state.syncobj()
    }

    fn register_waiter(
        &mut self,
        point: u64,
        wait_fd: &WaitFdHandle<OwnedFd>,
        wait_available: bool,
    ) -> io::Result<()> {
        self.state.register_waiter(point, wait_fd, wait_available)
    }

    fn invalidate(&mut self) {
        self.state.invalidate();
    }
}

#[derive(Debug)]
struct WprsSyncobjTimelineInner {
    id: u64,
    fd: Arc<OwnedFd>,
    #[cfg(feature = "dmabuf")]
    hardware: Option<Mutex<HardwareSyncobjHandle>>,
    #[cfg(test)]
    test_signal_counter: Option<Arc<AtomicUsize>>,
}

/// Imported `wp_linux_drm_syncobj_timeline_v1` retaining its raw `OwnedFd` for
/// same-kernel `SCM_RIGHTS` passthrough alongside a kernel DRM syncobj handle
/// for validation (`F5`), release signaling (`F1`), and local readback (`F2`).
#[derive(Clone, Debug)]
pub(crate) struct WprsSyncobjTimeline {
    inner: Arc<WprsSyncobjTimelineInner>,
}

impl PartialEq for WprsSyncobjTimeline {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.inner.id == other.inner.id
    }
}

impl Eq for WprsSyncobjTimeline {}

impl WprsSyncobjTimeline {
    #[cfg(feature = "dmabuf")]
    fn new_hardware(device: &DrmDeviceFd, fd: OwnedFd) -> io::Result<Self> {
        let handle = HardwareSyncobjHandle::import(fd.as_fd(), device)?;
        let id = NEXT_SYNCOBJ_TIMELINE_SERVER_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            inner: Arc::new(WprsSyncobjTimelineInner {
                id,
                fd: Arc::new(fd),
                hardware: Some(Mutex::new(handle)),
                #[cfg(test)]
                test_signal_counter: None,
            }),
        })
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(fd: OwnedFd, signal_counter: Option<Arc<AtomicUsize>>) -> Self {
        let id = NEXT_SYNCOBJ_TIMELINE_SERVER_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            inner: Arc::new(WprsSyncobjTimelineInner {
                id,
                fd: Arc::new(fd),
                #[cfg(feature = "dmabuf")]
                hardware: None,
                test_signal_counter: signal_counter,
            }),
        }
    }

    #[inline]
    pub(crate) fn server_id(&self) -> u64 {
        self.inner.id
    }

    #[inline]
    pub(crate) fn as_fd(&self) -> BorrowedFd<'_> {
        self.inner.fd.as_fd()
    }

    #[cfg(feature = "dmabuf")]
    fn query_point(&self, last_submitted: bool) -> io::Result<Option<u64>> {
        let Some(hardware) = self.inner.hardware.as_ref() else {
            return Ok(None);
        };
        let ctx = hardware.lock().unwrap();
        let device = ctx
            .device()
            .upgrade()
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        let mut points = [0u64];
        device.syncobj_timeline_query(&[ctx.syncobj()], &mut points, last_submitted)?;
        Ok(Some(points[0]))
    }
}

/// Blocker released when a hardware `wp_linux_drm_syncobj_v1` acquire point
/// signals via `drmSyncobjEventfd`.
#[cfg(feature = "dmabuf")]
#[derive(Debug)]
pub(crate) struct WprsSyncobjBlocker {
    inner: SyncobjWaitBlocker,
}

#[cfg(feature = "dmabuf")]
impl Blocker for WprsSyncobjBlocker {
    fn state(&self) -> BlockerState {
        if self.inner.is_released() {
            BlockerState::Released
        } else {
            BlockerState::Pending
        }
    }
}

/// `calloop` event source for a hardware `wp_linux_drm_syncobj_v1` acquire
/// point.
#[cfg(feature = "dmabuf")]
#[derive(Debug)]
pub(crate) struct WprsSyncobjSource {
    source: Generic<WaitFdHandle<OwnedFd>>,
    signal: SyncobjSignalHandle,
}

#[cfg(feature = "dmabuf")]
impl EventSource for WprsSyncobjSource {
    type Event = ();
    type Metadata = ();
    type Ret = Result<(), io::Error>;
    type Error = io::Error;

    fn process_events<C>(
        &mut self,
        readiness: Readiness,
        token: Token,
        mut callback: C,
    ) -> Result<PostAction, Self::Error>
    where
        C: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        self.signal.mark_signaled();
        self.source
            .process_events(readiness, token, |_, _| Ok(PostAction::Remove))?;
        callback((), &mut ())?;
        Ok(PostAction::Remove)
    }

    fn register(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.source.register(poll, token_factory)?;
        Ok(())
    }

    fn reregister(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.source.reregister(poll, token_factory)?;
        Ok(())
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        self.source.unregister(poll)?;
        Ok(())
    }
}

/// Explicit DRM syncobj `(timeline, point)` pair attached to a surface commit.
#[derive(Clone, Debug)]
pub(crate) struct WprsSyncobjPoint {
    pub(crate) timeline: WprsSyncobjTimeline,
    pub(crate) point: u64,
}

impl WprsSyncobjPoint {
    /// Signals this timeline point on the local DRM device via
    /// `DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL`.
    pub(crate) fn signal(&self) -> io::Result<()> {
        #[cfg(test)]
        if let Some(counter) = self.timeline.inner.test_signal_counter.as_ref() {
            counter.fetch_add(1, Ordering::AcqRel);
            return Ok(());
        }
        #[cfg(feature = "dmabuf")]
        if let Some(hardware) = self.timeline.inner.hardware.as_ref() {
            let ctx = hardware.lock().unwrap();
            let device = ctx
                .device()
                .upgrade()
                .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
            return device.syncobj_timeline_signal(&[ctx.syncobj()], &[self.point]);
        }
        Ok(())
    }

    /// Returns whether this sync point is already signaled on the hardware
    /// device.
    #[cfg(feature = "dmabuf")]
    pub(crate) fn is_signaled(&self) -> bool {
        match self.timeline.query_point(false) {
            Ok(Some(point)) => point >= self.point,
            Ok(None) => true,
            Err(_) => false,
        }
    }

    /// Returns whether a `dma_fence` has been materialized (submitted) at this
    /// timeline point on the hardware device (or `true` in passthrough-only
    /// mode).
    #[cfg(feature = "vulkan")]
    pub(crate) fn is_submitted(&self) -> bool {
        match self.timeline.query_point(true) {
            Ok(Some(point)) => point >= self.point,
            Ok(None) => true,
            Err(_) => false,
        }
    }

    /// Exports this materialized timeline point's `dma_fence` as a `sync_file`
    /// fd suitable for `VK_KHR_external_semaphore_fd` (`SYNC_FD`, `TEMPORARY`).
    #[cfg(feature = "vulkan")]
    pub(crate) fn export_sync_file(&self) -> io::Result<Option<OwnedFd>> {
        let Some(hardware) = self.timeline.inner.hardware.as_ref() else {
            return Ok(None);
        };
        let ctx = hardware.lock().unwrap();
        let device = ctx
            .device()
            .upgrade()
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        let tmp = device.create_syncobj(false)?;
        let res = device
            .syncobj_timeline_transfer(ctx.syncobj(), tmp, self.point, 0)
            .and_then(|()| device.syncobj_to_fd(tmp, true));
        let _ = device.destroy_syncobj(tmp);
        res.map(Some)
    }

    /// Waits up to `timeout` on the readback worker thread for this explicit
    /// syncobj acquire point to signal (via `drmSyncobjEventfd` + `poll`,
    /// falling back to bounded `DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT`).
    #[cfg(feature = "dmabuf")]
    pub(crate) fn wait_signaled(&self, timeout: Duration) -> Result<()> {
        if self.is_signaled() {
            return Ok(());
        }
        let Some(hardware) = self.timeline.inner.hardware.as_ref() else {
            return Ok(());
        };
        let (device, syncobj) = {
            let ctx = hardware.lock().unwrap();
            let device = ctx
                .device()
                .upgrade()
                .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))
                .context(
                    loc!(),
                    "DRM device closed while waiting for syncobj acquire point.",
                )?;
            (device, ctx.syncobj())
        };
        if let Ok(eventfd) = rustix::event::eventfd(
            0,
            rustix::event::EventfdFlags::CLOEXEC | rustix::event::EventfdFlags::NONBLOCK,
        ) && device
            .syncobj_eventfd(syncobj, self.point, eventfd.as_fd(), false)
            .is_ok()
        {
            return wait_fd_readable(eventfd.as_fd(), timeout);
        }
        let now = clock_gettime(ClockId::CLOCK_MONOTONIC)
            .context(loc!(), "clock_gettime(CLOCK_MONOTONIC) failed.")?;
        #[allow(clippy::useless_conversion)]
        let now_ns = i64::try_from(now.tv_sec())
            .unwrap_or(0)
            .saturating_mul(1_000_000_000)
            .saturating_add(i64::try_from(now.tv_nsec()).unwrap_or(0));
        let timeout_ns = i64::try_from(timeout.as_nanos()).unwrap_or(i64::MAX);
        device
            .syncobj_timeline_wait(
                &[syncobj],
                &[self.point],
                now_ns.saturating_add(timeout_ns),
                true,
                true,
                false,
            )
            .context(loc!(), "Timed out waiting for DRM syncobj acquire point.")?;
        Ok(())
    }

    /// Creates a `calloop` blocker for waiting on this acquire point on a
    /// hardware DRM device (`wait_available = false` waits until signaled;
    /// `wait_available = true` waits until materialized for GPU semaphore
    /// import), or returns `Ok(None)` when operating in passthrough-only mode.
    #[cfg(feature = "dmabuf")]
    pub(crate) fn generate_blocker_with_mode(
        &self,
        wait_available: bool,
    ) -> io::Result<Option<(WprsSyncobjBlocker, WprsSyncobjSource)>> {
        let Some(hardware) = self.timeline.inner.hardware.as_ref() else {
            return Ok(None);
        };
        let fd = WaitFdHandle::new(rustix::event::eventfd(
            0,
            rustix::event::EventfdFlags::CLOEXEC | rustix::event::EventfdFlags::NONBLOCK,
        )?);
        let mut ctx = hardware.lock().unwrap();
        ctx.register_waiter(self.point, &fd, wait_available)?;
        drop(ctx);

        let (inner, wait_source) = SyncobjWaitSource::new_pair(fd);
        let (wait_fd, signal) = wait_source.into_parts();
        let blocker = WprsSyncobjBlocker { inner };
        let source = WprsSyncobjSource {
            source: Generic::new(wait_fd, Interest::READ, Mode::Level),
            signal,
        };
        Ok(Some((blocker, source)))
    }
}

/// Double-buffered `wp_linux_drm_syncobj_surface_v1` acquire/release points.
#[derive(Debug, Default)]
pub(crate) struct WprsSyncobjCachedState {
    pub(crate) acquire_point: Option<WprsSyncobjPoint>,
    pub(crate) release_point: Option<WprsSyncobjPoint>,
}

impl Cacheable for WprsSyncobjCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        Self {
            acquire_point: self.acquire_point.take(),
            release_point: self.release_point.take(),
        }
    }

    fn merge_into(mut self, into: &mut Self, _dh: &DisplayHandle) {
        if self.acquire_point.is_some() && self.release_point.is_some() {
            if let Some(release_point) = into.release_point.take()
                && let Err(err) = release_point.signal()
            {
                warn!(?err, "Failed to signal superseded syncobj release point.");
            }
            into.acquire_point = self.acquire_point.take();
            into.release_point = self.release_point.take();
        }
    }
}

impl Drop for WprsSyncobjCachedState {
    fn drop(&mut self) {
        // Signal any unconsumed release point — including entries stored in
        // Smithay's private `CachedState::cache` for queued transactions (e.g.
        // synchronized subsurfaces or fence-blocked commits) when the surface
        // or client is destroyed, or after `wp_linux_drm_syncobj_surface_v1`
        // itself was destroyed.
        if let Some(release_point) = self.release_point.take()
            && let Err(err) = release_point.signal()
        {
            warn!(
                ?err,
                "Failed to signal syncobj release point on cached state drop."
            );
        }
    }
}

/// Handler trait for `wprsd`'s `wp_linux_drm_syncobj_manager_v1` state.
pub(crate) trait WprsSyncobjHandler {
    fn wprs_syncobj_state(&mut self) -> Option<&mut WprsSyncobjState>;
    fn on_syncobj_timeline_destroyed(&mut self, _server_timeline_id: u64) {}
}

/// Global user data for `wp_linux_drm_syncobj_manager_v1`.
#[derive(Debug, Default)]
pub(crate) struct WprsSyncobjGlobalData;

/// Resource user data for `wp_linux_drm_syncobj_manager_v1`.
#[derive(Debug, Default)]
pub(crate) struct WprsSyncobjManagerData;

/// Resource user data for `wp_linux_drm_syncobj_surface_v1`.
#[derive(Debug)]
pub(crate) struct WprsSyncobjSurfaceData {
    surface: WlWeak<WlSurface>,
    commit_hook_id: HookId,
}

/// Resource user data for `wp_linux_drm_syncobj_timeline_v1`.
#[derive(Debug)]
pub(crate) struct WprsSyncobjTimelineData {
    timeline: WprsSyncobjTimeline,
}

/// Delegate state owning a `wp_linux_drm_syncobj_manager_v1` global.
#[derive(Debug)]
pub(crate) struct WprsSyncobjState {
    global: GlobalId,
    #[cfg(feature = "dmabuf")]
    import_device: Option<DrmDeviceFd>,
    #[cfg(test)]
    allow_unvalidated_test_timelines: bool,
    #[cfg(feature = "dmabuf")]
    known_timelines: Vec<Weak<WprsSyncobjTimelineInner>>,
}

impl WprsSyncobjState {
    #[cfg(feature = "dmabuf")]
    pub(crate) fn new_hardware<D>(dh: &DisplayHandle, import_device: DrmDeviceFd) -> Self
    where
        D: GlobalDispatch<WpLinuxDrmSyncobjManagerV1, WprsSyncobjGlobalData> + 'static,
    {
        let global = dh.create_global::<D, WpLinuxDrmSyncobjManagerV1, WprsSyncobjGlobalData>(
            1,
            WprsSyncobjGlobalData,
        );
        Self {
            global,
            import_device: Some(import_device),
            #[cfg(test)]
            allow_unvalidated_test_timelines: false,
            known_timelines: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn new_for_protocol_test<D>(
        dh: &DisplayHandle,
        allow_unvalidated_test_timelines: bool,
    ) -> Self
    where
        D: GlobalDispatch<WpLinuxDrmSyncobjManagerV1, WprsSyncobjGlobalData> + 'static,
    {
        let global = dh.create_global::<D, WpLinuxDrmSyncobjManagerV1, WprsSyncobjGlobalData>(
            1,
            WprsSyncobjGlobalData,
        );
        Self {
            global,
            #[cfg(feature = "dmabuf")]
            import_device: None,
            allow_unvalidated_test_timelines,
            #[cfg(feature = "dmabuf")]
            known_timelines: Vec::new(),
        }
    }

    pub(crate) fn into_global(self) -> GlobalId {
        #[cfg(feature = "dmabuf")]
        for timeline in self.known_timelines.iter().filter_map(Weak::upgrade) {
            if let Some(hardware) = timeline.hardware.as_ref() {
                hardware.lock().unwrap().invalidate();
            }
        }
        self.global
    }
}

fn syncobj_pre_commit_hook<D: WprsSyncobjHandler>(
    _data: &mut D,
    _dh: &DisplayHandle,
    surface: &WlSurface,
) {
    compositor::with_states(surface, |states| {
        let mut attrs = states.cached_state.get::<SurfaceAttributes>();
        let new_buffer = attrs
            .pending()
            .buffer
            .as_ref()
            .and_then(|buffer| match buffer {
                SmithayBufferAssignment::NewBuffer(buffer) => Some(buffer),
                SmithayBufferAssignment::Removed => None,
            });
        let Some(slot) = states
            .data_map
            .get::<RefCell<Option<WpLinuxDrmSyncobjSurfaceV1>>>()
        else {
            return;
        };
        let slot_guard = slot.borrow();
        let Some(syncobj_surface) = slot_guard.as_ref() else {
            return;
        };
        let mut cached = states.cached_state.get::<WprsSyncobjCachedState>();
        let pending = cached.pending();
        if new_buffer.is_none() {
            if pending.acquire_point.is_some() || pending.release_point.is_some() {
                syncobj_surface.post_error(
                    wp_linux_drm_syncobj_surface_v1::Error::NoBuffer,
                    "sync point set without attached buffer",
                );
            }
            return;
        }
        let buffer = new_buffer.expect("checked is_some above");
        if get_dmabuf(buffer).is_err() {
            syncobj_surface.post_error(
                wp_linux_drm_syncobj_surface_v1::Error::UnsupportedBuffer,
                "sync points with non-dmabuf buffer",
            );
            return;
        }
        let Some(acquire) = pending.acquire_point.as_ref() else {
            syncobj_surface.post_error(
                wp_linux_drm_syncobj_surface_v1::Error::NoAcquirePoint,
                "buffer attached without acquire point",
            );
            return;
        };
        let Some(release) = pending.release_point.as_ref() else {
            syncobj_surface.post_error(
                wp_linux_drm_syncobj_surface_v1::Error::NoReleasePoint,
                "acquire point without release point",
            );
            return;
        };
        if acquire.timeline == release.timeline && release.point <= acquire.point {
            syncobj_surface.post_error(
                wp_linux_drm_syncobj_surface_v1::Error::ConflictingPoints,
                format!(
                    "release point {} is not greater than acquire point {}",
                    release.point, acquire.point
                ),
            );
        }
    });
}

impl GlobalDispatch<WpLinuxDrmSyncobjManagerV1, WprsSyncobjGlobalData> for WprsServerState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpLinuxDrmSyncobjManagerV1>,
        _global_data: &WprsSyncobjGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, WprsSyncobjManagerData);
    }
}

impl Dispatch<WpLinuxDrmSyncobjManagerV1, WprsSyncobjManagerData> for WprsServerState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &WpLinuxDrmSyncobjManagerV1,
        request: wp_linux_drm_syncobj_manager_v1::Request,
        _data: &WprsSyncobjManagerData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_linux_drm_syncobj_manager_v1::Request::GetSurface { id, surface } => {
                let already_exists = compositor::with_states(&surface, |states| {
                    states
                        .data_map
                        .get::<RefCell<Option<WpLinuxDrmSyncobjSurfaceV1>>>()
                        .is_some_and(|v| v.borrow().is_some())
                });
                if already_exists {
                    resource.post_error(
                        wp_linux_drm_syncobj_manager_v1::Error::SurfaceExists,
                        "the surface already has a syncobj_surface object associated",
                    );
                    return;
                }
                let commit_hook_id =
                    compositor::add_pre_commit_hook::<Self, _>(&surface, syncobj_pre_commit_hook);
                let syncobj_surface = data_init.init(
                    id,
                    WprsSyncobjSurfaceData {
                        surface: surface.downgrade(),
                        commit_hook_id,
                    },
                );
                compositor::with_states(&surface, |states| {
                    states
                        .data_map
                        .insert_if_missing(|| RefCell::new(None::<WpLinuxDrmSyncobjSurfaceV1>));
                    if let Some(cell) = states
                        .data_map
                        .get::<RefCell<Option<WpLinuxDrmSyncobjSurfaceV1>>>()
                    {
                        *cell.borrow_mut() = Some(syncobj_surface);
                    }
                });
            },
            wp_linux_drm_syncobj_manager_v1::Request::ImportTimeline { id, fd } => {
                let Some(syncobj_state) = state.wprs_syncobj_state() else {
                    resource.post_error(
                        wp_linux_drm_syncobj_manager_v1::Error::InvalidTimeline,
                        "global orphaned",
                    );
                    return;
                };
                #[cfg(feature = "dmabuf")]
                if let Some(dev) = syncobj_state.import_device.as_ref() {
                    match WprsSyncobjTimeline::new_hardware(dev, fd) {
                        Ok(timeline) => {
                            syncobj_state
                                .known_timelines
                                .push(Arc::downgrade(&timeline.inner));
                            data_init.init(id, WprsSyncobjTimelineData { timeline });
                        },
                        Err(err) => {
                            resource.post_error(
                                wp_linux_drm_syncobj_manager_v1::Error::InvalidTimeline,
                                format!("failed to import syncobj timeline: {err}"),
                            );
                        },
                    }
                    return;
                }
                #[cfg(test)]
                if syncobj_state.allow_unvalidated_test_timelines {
                    let timeline = WprsSyncobjTimeline::new_for_test(fd, None);
                    data_init.init(id, WprsSyncobjTimelineData { timeline });
                    return;
                }
                #[cfg(not(any(feature = "dmabuf", test)))]
                let _ = syncobj_state;
                #[cfg(not(test))]
                let _ = (id, fd, data_init);
                resource.post_error(
                    wp_linux_drm_syncobj_manager_v1::Error::InvalidTimeline,
                    "failed to import syncobj timeline: no DRM render node available for validation",
                );
            },
            wp_linux_drm_syncobj_manager_v1::Request::Destroy => {},
            _ => unreachable!(),
        }
    }
}

impl Dispatch<WpLinuxDrmSyncobjSurfaceV1, WprsSyncobjSurfaceData> for WprsServerState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        resource: &WpLinuxDrmSyncobjSurfaceV1,
        request: wp_linux_drm_syncobj_surface_v1::Request,
        data: &WprsSyncobjSurfaceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_linux_drm_syncobj_surface_v1::Request::Destroy => {
                if let Ok(surface) = data.surface.upgrade() {
                    compositor::remove_pre_commit_hook(&surface, &data.commit_hook_id);
                    compositor::with_states(&surface, |states| {
                        if let Some(cell) = states
                            .data_map
                            .get::<RefCell<Option<WpLinuxDrmSyncobjSurfaceV1>>>()
                        {
                            *cell.borrow_mut() = None;
                        }
                        if states.cached_state.has::<WprsSyncobjCachedState>() {
                            let mut cached = states.cached_state.get::<WprsSyncobjCachedState>();
                            cached.pending().acquire_point = None;
                            if let Some(release_point) = cached.pending().release_point.take()
                                && let Err(err) = release_point.signal()
                            {
                                warn!(
                                    ?err,
                                    "Failed to signal pending syncobj release point on destroy."
                                );
                            }
                        }
                    });
                }
            },
            wp_linux_drm_syncobj_surface_v1::Request::SetAcquirePoint {
                timeline,
                point_hi,
                point_lo,
            } => {
                let Ok(surface) = data.surface.upgrade() else {
                    resource.post_error(
                        wp_linux_drm_syncobj_surface_v1::Error::NoSurface,
                        "Set acquire point for destroyed surface.",
                    );
                    return;
                };
                let sync_point = WprsSyncobjPoint {
                    timeline: timeline
                        .data::<WprsSyncobjTimelineData>()
                        .expect("WpLinuxDrmSyncobjTimelineV1 must carry WprsSyncobjTimelineData")
                        .timeline
                        .clone(),
                    point: (u64::from(point_hi) << 32) | u64::from(point_lo),
                };
                compositor::with_states(&surface, |states| {
                    let mut cached = states.cached_state.get::<WprsSyncobjCachedState>();
                    cached.pending().acquire_point = Some(sync_point);
                });
            },
            wp_linux_drm_syncobj_surface_v1::Request::SetReleasePoint {
                timeline,
                point_hi,
                point_lo,
            } => {
                let Ok(surface) = data.surface.upgrade() else {
                    resource.post_error(
                        wp_linux_drm_syncobj_surface_v1::Error::NoSurface,
                        "Set release point for destroyed surface.",
                    );
                    return;
                };
                let sync_point = WprsSyncobjPoint {
                    timeline: timeline
                        .data::<WprsSyncobjTimelineData>()
                        .expect("WpLinuxDrmSyncobjTimelineV1 must carry WprsSyncobjTimelineData")
                        .timeline
                        .clone(),
                    point: (u64::from(point_hi) << 32) | u64::from(point_lo),
                };
                compositor::with_states(&surface, |states| {
                    let mut cached = states.cached_state.get::<WprsSyncobjCachedState>();
                    cached.pending().release_point = Some(sync_point);
                });
            },
            _ => unreachable!(),
        }
    }
}

impl Dispatch<WpLinuxDrmSyncobjTimelineV1, WprsSyncobjTimelineData> for WprsServerState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WpLinuxDrmSyncobjTimelineV1,
        request: wp_linux_drm_syncobj_timeline_v1::Request,
        _data: &WprsSyncobjTimelineData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_linux_drm_syncobj_timeline_v1::Request::Destroy => {},
            _ => unreachable!(),
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: WaylandClientId,
        _resource: &WpLinuxDrmSyncobjTimelineV1,
        data: &WprsSyncobjTimelineData,
    ) {
        #[cfg(feature = "dmabuf")]
        if let Some(syncobj_state) = state.wprs_syncobj_state() {
            syncobj_state.known_timelines.retain(|t| {
                t.upgrade()
                    .is_some_and(|t| !Arc::ptr_eq(&t, &data.timeline.inner))
            });
        }
        state.on_syncobj_timeline_destroyed(data.timeline.server_id());
    }
}

/// RAII holder that guarantees every dmabuf `WlBuffer` and optional explicit
/// [`WprsSyncobjPoint`] release fence are signaled/released on every lifecycle
/// exit (host release, readback completion, superseded commit, unmap, surface
/// destruction, rejection, disconnect, or server teardown).
pub(crate) struct HeldBufferRelease {
    wl_buffer: Option<WlBuffer>,
    release_point: Option<WprsSyncobjPoint>,
}

impl HeldBufferRelease {
    pub(crate) fn new(wl_buffer: WlBuffer, release_point: Option<WprsSyncobjPoint>) -> Self {
        Self {
            wl_buffer: Some(wl_buffer),
            release_point,
        }
    }

    pub(crate) fn new_empty_with_sync(release_point: Option<WprsSyncobjPoint>) -> Self {
        Self {
            wl_buffer: None,
            release_point,
        }
    }

    /// Disarms `wl_buffer.release()` while keeping any explicit `release_point`
    /// armed to signal on drop (used when a rejected commit attached the same
    /// `WlBuffer` that remains committed on the surface, or when the client
    /// already destroyed the `WlBuffer`).
    pub(crate) fn disarm_wl_buffer(&mut self) {
        self.wl_buffer = None;
    }

    /// Disarms any explicit `release_point` while keeping `wl_buffer.release()`
    /// armed (used when `wprsc` confirms the host compositor committed
    /// `set_release_point` and owns signaling the kernel DRM syncobj).
    pub(crate) fn disarm_release_point(&mut self) {
        self.release_point = None;
    }

    /// Returns whether this holder currently owns an armed explicit syncobj
    /// release point.
    #[inline]
    pub(crate) fn has_release_point(&self) -> bool {
        self.release_point.is_some()
    }

    /// Splits the held `WlBuffer` and optional `release_point` back out without
    /// triggering drop side effects.
    pub(crate) fn into_parts(mut self) -> (Option<WlBuffer>, Option<WprsSyncobjPoint>) {
        (self.wl_buffer.take(), self.release_point.take())
    }

    /// Signals any explicit `release_point` and sends `wl_buffer.release()`
    /// immediately.
    pub(crate) fn release_now(self) {
        drop(self);
    }
}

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

/// Unread dmabuf commit waiting for local passthrough or GLES readback (while
/// disconnected, paused, backpressured, or queued behind an active readback on
/// the same surface).
pub(crate) struct PendingDmabufCommit {
    pub(crate) dmabuf: Dmabuf,
    pub(crate) metadata: BufferMetadata,
    #[cfg(feature = "vulkan")]
    pub(crate) nv12_color: Option<Nv12ColorRepresentation>,
    pub(crate) acquire_point: Option<WprsSyncobjPoint>,
    pub(crate) release: HeldBufferRelease,
}

/// Result of applying a completed worker-thread readback into
/// [`SurfaceDmabufState`].
#[cfg(feature = "dmabuf")]
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum AppliedReadback {
    /// Readback belonged to a superseded surface generation and was discarded.
    Stale,
    /// GPU compute diff found zero dirty quadrants relative to VRAM shadow.
    #[cfg(feature = "vulkan")]
    Unchanged,
    /// Full-frame pixel backing was created or replaced.
    Full,
    /// Partial pixel rectangles were spliced into the existing CPU backing.
    Rects(Vec<Rectangle<i32>>),
}

/// Per-surface dmabuf CPU backing, generation counter, local-passthrough
/// weak-resync handle, and pending readback state stored inside
/// [`crate::server::TrackedSurfaceState`].
#[derive(Default)]
pub(crate) struct SurfaceDmabufState {
    /// Incremented whenever the surface detaches, switches to a non-dmabuf
    /// buffer (`wl_shm` / `SinglePixelBuffer`), or is destroyed so any older
    /// in-flight GLES/Vulkan readback discards its stale pixels on return.
    pub(crate) generation: u64,
    /// Tightly packed CPU pixel mirror of the last completed GLES readback
    /// (`None` on Vulkan-active surfaces, where VRAM `shadow_img` is
    /// authoritative and dirty patches splice directly into `SyncedSurfaceBuffer`).
    pub(crate) cpu_backing: Option<DmabufCpuBacking>,
    /// Metadata of the surface's authoritative VRAM shadow image when driven by
    /// the Vulkan compute path (`cpu_backing == None`, `68.2.A` Stage B).
    #[cfg(feature = "vulkan")]
    pub(crate) vulkan_shadow_meta: Option<BufferMetadata>,
    /// Set when a Vulkan frame completed while `SyncedSurfaceBuffer` was
    /// unavailable (e.g. disconnected or owned by an in-flight encode worker),
    /// requiring a full VRAM `ReadbackShadow` before resuming incremental diffs.
    #[cfg(feature = "vulkan")]
    pub(crate) vulkan_shadow_desynced: bool,
    /// Weak reference to the latest DMA-BUF encoded via an `F11` direct-sampled
    /// or `20.7.A` direct-`NV12` hardware video fast path (bypassing VRAM
    /// shadow), used for best-effort lossless idle/reconnect readback without
    /// starving `wl_buffer.release()`.
    #[cfg(feature = "vulkan")]
    pub(crate) last_direct_video_dmabuf:
        Option<(WeakDmabuf, BufferMetadata, Option<Nv12ColorRepresentation>)>,
    /// Active `"wprsd-gl-readback"` job ID for this surface, if any.
    pub(crate) readback_in_flight: Option<u64>,
    /// Whether this surface has ever dispatched a hardware readback since the
    /// last clear (used to avoid waking the worker for pure `wl_shm` surfaces).
    pub(crate) had_gpu_readback: bool,
    /// Latest unread dmabuf commit awaiting local passthrough or readback.
    pub(crate) pending_dmabuf: Option<PendingDmabufCommit>,
    /// Weak reference to the latest dmabuf forwarded via zero-copy local
    /// passthrough (alongside its optional explicit acquire fence) so a
    /// subsequent remote SSH attach can read it back without pinning released
    /// swapchain buffers across disconnect.
    pub(crate) last_local_dmabuf: Option<(WeakDmabuf, BufferMetadata, Option<WprsSyncobjPoint>)>,
    /// Buffer-space damage accumulated relative to `cpu_backing` for the next
    /// readback.
    pub(crate) readback_damage: PendingDamage,
}

impl SurfaceDmabufState {
    /// Resets dmabuf backing and cancels any pending/in-flight dmabuf updates
    /// (called on unmap, switch to `wl_shm` / `SinglePixelBuffer`, or surface
    /// destruction). Any superseded `pending_dmabuf` immediately releases its
    /// `WlBuffer` and signals its `WprsSyncobjPoint` via RAII drop.
    ///
    /// Returns whether this surface previously dispatched GPU readbacks (so
    /// callers can notify the Vulkan worker to destroy its VRAM shadow).
    pub(crate) fn clear(&mut self) -> bool {
        let had_gpu = std::mem::replace(&mut self.had_gpu_readback, false);
        self.generation = self.generation.wrapping_add(1);
        self.cpu_backing = None;
        #[cfg(feature = "vulkan")]
        {
            self.vulkan_shadow_meta = None;
            self.vulkan_shadow_desynced = false;
            self.last_direct_video_dmabuf = None;
        }
        self.readback_in_flight = None;
        self.pending_dmabuf = None;
        self.last_local_dmabuf = None;
        self.readback_damage = PendingDamage::None;
        had_gpu
    }

    /// Clears stale readback state when transitioning to zero-copy local
    /// passthrough while recording `weak` (and its optional acquire point) for
    /// future remote-attach fallback.
    pub(crate) fn on_local_passthrough_sent(
        &mut self,
        weak: WeakDmabuf,
        metadata: BufferMetadata,
        acquire_point: Option<WprsSyncobjPoint>,
    ) -> bool {
        let had_gpu = std::mem::replace(&mut self.had_gpu_readback, false);
        self.generation = self.generation.wrapping_add(1);
        self.cpu_backing = None;
        #[cfg(feature = "vulkan")]
        {
            self.vulkan_shadow_meta = None;
            self.vulkan_shadow_desynced = false;
            self.last_direct_video_dmabuf = None;
        }
        self.readback_in_flight = None;
        self.pending_dmabuf = None;
        self.readback_damage = PendingDamage::None;
        self.last_local_dmabuf = Some((weak, metadata, acquire_point));
        had_gpu
    }

    /// Returns whether a GLES `cpu_backing` exists and matches `metadata`.
    ///
    /// Used to plan GLES `read_rect` crops so a Vulkan -> GLES fallback on a
    /// surface with `cpu_backing == None` always performs a full GLES readback.
    #[cfg(any(feature = "dmabuf", test))]
    #[inline]
    pub(crate) fn has_matching_cpu_backing(&self, metadata: BufferMetadata) -> bool {
        self.cpu_backing
            .as_ref()
            .is_some_and(|backing| backing.matches(metadata))
    }

    /// Returns whether a matching backing exists (`vulkan_shadow_meta` on
    /// Vulkan surfaces or `cpu_backing` on GLES surfaces).
    #[cfg(any(feature = "dmabuf", test))]
    #[inline]
    pub(crate) fn has_matching_backing(&self, metadata: BufferMetadata) -> bool {
        #[cfg(feature = "vulkan")]
        if let Some(vk_meta) = self.vulkan_shadow_meta {
            return vk_meta.width == metadata.width
                && vk_meta.height == metadata.height
                && vk_meta.stride == metadata.stride
                && matches!(
                    (vk_meta.format, metadata.format),
                    (BufferFormat::Argb8888, BufferFormat::Argb8888)
                        | (BufferFormat::Xrgb8888, BufferFormat::Xrgb8888)
                );
        }
        self.has_matching_cpu_backing(metadata)
    }

    /// Applies completed GLES readback pixels into `cpu_backing` when
    /// `generation` still matches, returning whether the readback was current
    /// (not stale).
    #[cfg(any(feature = "dmabuf", test))]
    pub(crate) fn apply_completed_readback(
        &mut self,
        job_id: u64,
        generation: u64,
        metadata: BufferMetadata,
        rect: DmabufReadRect,
        pixels: &[u8],
        compressor: Option<&mut ShardingCompressor>,
    ) -> Result<bool> {
        if self.readback_in_flight == Some(job_id) {
            self.readback_in_flight = None;
        }
        if generation != self.generation {
            return Ok(false);
        }
        #[cfg(feature = "vulkan")]
        {
            self.vulkan_shadow_meta = None;
            self.vulkan_shadow_desynced = false;
            self.last_direct_video_dmabuf = None;
        }
        match self.cpu_backing.as_mut() {
            Some(backing) => backing.apply_readback(metadata, rect, pixels, compressor)?,
            None => {
                if !rect.is_full(metadata.width, metadata.height) {
                    bail!(
                        "Received partial dmabuf readback {rect:?} without an existing CPU backing."
                    );
                }
                self.cpu_backing = Some(DmabufCpuBacking::new_full(metadata, pixels.to_vec())?);
            },
        }
        Ok(true)
    }

    /// Marks a Vulkan compute readback or VRAM shadow readback complete when
    /// `generation` still matches, dropping any stale GLES `cpu_backing` and
    /// updating `vulkan_shadow_meta` (`68.2.A` Stage B).
    #[cfg(feature = "vulkan")]
    pub(crate) fn complete_vulkan_readback(
        &mut self,
        job_id: u64,
        generation: u64,
        metadata: BufferMetadata,
    ) -> bool {
        if self.readback_in_flight == Some(job_id) {
            self.readback_in_flight = None;
        }
        if generation != self.generation {
            return false;
        }
        self.cpu_backing = None;
        self.vulkan_shadow_meta = Some(metadata);
        self.last_direct_video_dmabuf = None;
        true
    }

    /// Handles a failed GLES/Vulkan readback job: clears `readback_in_flight`
    /// and drops `cpu_backing` / `vulkan_shadow_meta` if `generation` is still
    /// current so the next commit performs a full readback instead of splicing
    /// onto stale pixels.
    #[cfg(any(feature = "dmabuf", test))]
    pub(crate) fn on_readback_failed(&mut self, job_id: u64, generation: u64) -> bool {
        if self.readback_in_flight == Some(job_id) {
            self.readback_in_flight = None;
        }
        if generation != self.generation {
            return false;
        }
        self.cpu_backing = None;
        #[cfg(feature = "vulkan")]
        {
            self.vulkan_shadow_meta = None;
            self.vulkan_shadow_desynced = false;
            self.last_direct_video_dmabuf = None;
        }
        self.readback_damage.mark_full();
        true
    }
}

pub use wprs_protocol::control_server::LocalDmabufServerStats;

/// Sanitized host `zwp_linux_dmabuf_feedback_v1` preference tranche ready for
/// server-side feedback advertisement.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct SanitizedLocalDmabufTranche {
    pub target_device: u64,
    pub scanout: bool,
    pub formats: Vec<Format>,
}

/// Sanitized host `zwp_linux_dmabuf_v1` capabilities ready for server-side
/// feedback advertisement and format matching.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct SanitizedLocalDmabufHostCaps {
    pub main_device: Option<u64>,
    pub formats: Vec<Format>,
    pub format_set: HashSet<Format>,
    pub tranches: Vec<SanitizedLocalDmabufTranche>,
    pub supports_explicit_sync: bool,
}

/// Deduplicates, filters, and bounds a list of wire [`LocalDmabufTranche`]s,
/// returning `(tranches, union_formats, union_format_set)`.
pub fn sanitize_local_dmabuf_tranches(
    raw_tranches: &[LocalDmabufTranche],
    fallback_device: Option<u64>,
) -> (
    Vec<SanitizedLocalDmabufTranche>,
    Vec<Format>,
    HashSet<Format>,
) {
    let mut tranches = Vec::with_capacity(raw_tranches.len().min(MAX_LOCAL_DMABUF_TRANCHES));
    let mut all_formats = Vec::new();
    let mut all_format_set = HashSet::new();
    let mut remaining_formats = MAX_LOCAL_DMABUF_FORMATS;

    for raw in raw_tranches.iter().take(MAX_LOCAL_DMABUF_TRANCHES) {
        if remaining_formats == 0 {
            break;
        }
        let target_device = if raw.target_device != 0 {
            raw.target_device
        } else {
            fallback_device.unwrap_or(0)
        };
        let mut tranche_formats = Vec::with_capacity(raw.formats.len().min(remaining_formats));
        let mut seen_in_tranche = HashSet::new();
        for entry in &raw.formats {
            if remaining_formats == 0 {
                break;
            }
            if entry.fourcc == 0 {
                continue;
            }
            let Ok(code) = Fourcc::try_from(entry.fourcc) else {
                continue;
            };
            let fmt = Format {
                code,
                modifier: Modifier::from(entry.modifier),
            };
            if seen_in_tranche.insert(fmt) {
                tranche_formats.push(fmt);
                remaining_formats -= 1;
                if all_formats.len() < MAX_LOCAL_DMABUF_FORMATS && all_format_set.insert(fmt) {
                    all_formats.push(fmt);
                }
            }
        }
        if !tranche_formats.is_empty() {
            tranches.push(SanitizedLocalDmabufTranche {
                target_device,
                scanout: raw.scanout,
                formats: tranche_formats,
            });
        }
    }

    (tranches, all_formats, all_format_set)
}

/// Deduplicates, filters, and bounds wire [`LocalDmabufHostCaps`] while
/// preserving host tranche preference order, `target_device`, and `scanout`
/// flags.
pub fn sanitize_local_dmabuf_host_caps(caps: &LocalDmabufHostCaps) -> SanitizedLocalDmabufHostCaps {
    let main_device = caps.main_device.filter(|&dev| dev != 0);
    let (mut tranches, mut formats, mut format_set) =
        sanitize_local_dmabuf_tranches(&caps.tranches, main_device);

    for entry in caps.formats.iter().take(MAX_LOCAL_DMABUF_FORMATS) {
        if formats.len() >= MAX_LOCAL_DMABUF_FORMATS {
            break;
        }
        if entry.fourcc == 0 {
            continue;
        }
        let Ok(code) = Fourcc::try_from(entry.fourcc) else {
            continue;
        };
        let fmt = Format {
            code,
            modifier: Modifier::from(entry.modifier),
        };
        if format_set.insert(fmt) {
            formats.push(fmt);
        }
    }

    if tranches.is_empty()
        && let Some(dev) = main_device
        && !formats.is_empty()
    {
        tranches.push(SanitizedLocalDmabufTranche {
            target_device: dev,
            scanout: false,
            formats: formats.clone(),
        });
    }

    SanitizedLocalDmabufHostCaps {
        main_device,
        formats,
        format_set,
        tranches,
        supports_explicit_sync: caps.supports_explicit_sync,
    }
}

/// Planned server-side `zwp_linux_dmabuf_feedback_v1` preference tranche ready
/// for [`smithay::wayland::dmabuf::DmabufFeedbackBuilder`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PlannedDmabufFeedbackTranche {
    pub target_device: u64,
    pub scanout: bool,
    pub formats: Vec<Format>,
}

/// Plans ordered preference tranches and bottom fallback formats for updating
/// a `DmabufGlobal`'s default feedback or per-surface feedback on local attach.
///
/// Preserves each host tranche's `target_device`, `scanout` flag, and
/// preference order. Because Smithay's `DmabufParamsData` validates incoming
/// buffer `Fourcc`s against the global's initial `Fourcc` table, when
/// `hardware_formats` is non-empty each tranche is filtered to `Fourcc`s
/// present in `hardware_formats` (exact `(fourcc, modifier)` intersections
/// first; falling back to `Fourcc`-compatible host formats within that tranche
/// if exact intersection is empty), while `hardware_formats` remains at the
/// bottom as the fallback tranche so apps survive detach and remote attach.
pub fn plan_local_dmabuf_feedback_tranches(
    host_tranches: &[SanitizedLocalDmabufTranche],
    host_formats: &[Format],
    fallback_device: u64,
    hardware_formats: &HashSet<Format>,
) -> (Vec<PlannedDmabufFeedbackTranche>, Vec<Format>) {
    let hw_fourccs: HashSet<Fourcc> = hardware_formats.iter().map(|f| f.code).collect();
    let mut planned = Vec::new();

    let mut push_filtered_tranche = |target_device: u64, scanout: bool, fmts: &[Format]| {
        let filtered: Vec<Format> = if hardware_formats.is_empty() {
            fmts.to_vec()
        } else {
            let exact: Vec<Format> = fmts
                .iter()
                .copied()
                .filter(|fmt| hardware_formats.contains(fmt))
                .collect();
            if !exact.is_empty() {
                exact
            } else {
                fmts.iter()
                    .copied()
                    .filter(|fmt| hw_fourccs.contains(&fmt.code))
                    .collect()
            }
        };
        if !filtered.is_empty() {
            planned.push(PlannedDmabufFeedbackTranche {
                target_device: if target_device != 0 {
                    target_device
                } else {
                    fallback_device
                },
                scanout,
                formats: filtered,
            });
        }
    };

    if !host_tranches.is_empty() {
        for tranche in host_tranches {
            push_filtered_tranche(tranche.target_device, tranche.scanout, &tranche.formats);
        }
    } else if !host_formats.is_empty() {
        push_filtered_tranche(fallback_device, false, host_formats);
    }

    let fallback: Vec<Format> = if hardware_formats.is_empty() {
        host_formats.to_vec()
    } else {
        hardware_formats.iter().copied().collect()
    };
    (planned, fallback)
}

/// Session-scoped `zwp_linux_dmabuf_v1` global created dynamically when no
/// hardware EGL/DRM backend is active and a local `wprsc` advertises host
/// `dmabuf` formats.
pub(crate) struct LocalPassthroughDmabufGlobal {
    pub(crate) global: DmabufGlobal,
    pub(crate) has_feedback: bool,
    pub(crate) main_device: Option<u64>,
    pub(crate) fallback_formats: Vec<Format>,
    pub(crate) advertised_fourccs: HashSet<Fourcc>,
}

const MAX_HELD_LOCAL_DMABUF_COMMITS: usize = 2048;

/// Error returned by [`LocalDmabufServerState::prepare_commit`] when
/// `SOCK_SEQPACKET` fd transfer fails, returning ownership of the app's
/// `WlBuffer`, optional `acquire_point`, and optional `release_point` so the
/// caller can fall back to synchronized readback or release them without
/// leaking.
pub(crate) struct LocalDmabufSendFailure {
    pub(crate) error: io::Error,
    pub(crate) wl_buffer: WlBuffer,
    pub(crate) acquire_point: Option<WprsSyncobjPoint>,
    pub(crate) release_point: Option<WprsSyncobjPoint>,
    pub(crate) evictions: Vec<Request>,
}

struct HeldLocalDmabufCommit {
    release: HeldBufferRelease,
    forwarded_release_sync: bool,
}

/// Per-session server state for zero-copy same-kernel `dmabuf` passthrough.
///
/// Dropping this state on disconnect (`end_session_inner`) immediately drops
/// every [`HeldBufferRelease`] in `held_commits`, firing `wl_buffer.release()`
/// and signaling any `wprsd`-held `WprsSyncobjPoint` so remote apps never hang.
pub(crate) struct LocalDmabufServerState {
    #[cfg(target_os = "linux")]
    fd_channel: LocalFdChannel,
    host_formats: HashSet<Format>,
    surface_formats: HashMap<WlSurfaceId, HashSet<Format>>,
    supports_explicit_sync: bool,
    cached_buffers: LocalDmabufIdCache<WeakDmabuf>,
    cached_timelines: LocalDmabufIdCache<u64>,
    next_commit_seq: u64,
    held_commits: HashMap<(u64, u64), HeldLocalDmabufCommit>,
    synced_surfaces: HashSet<WlSurfaceId>,
    frames_sent: u64,
    buffers_imported: u64,
    timelines_imported: u64,
    buffers_released: u64,
}

impl LocalDmabufServerState {
    pub(crate) fn new(
        fd_channel: LocalFdChannel,
        host_formats: HashSet<Format>,
        supports_explicit_sync: bool,
    ) -> Self {
        #[cfg(not(target_os = "linux"))]
        let _ = fd_channel;
        Self {
            #[cfg(target_os = "linux")]
            fd_channel,
            host_formats,
            surface_formats: HashMap::new(),
            supports_explicit_sync,
            cached_buffers: LocalDmabufIdCache::new(MAX_LOCAL_DMABUF_BUFFERS),
            cached_timelines: LocalDmabufIdCache::new(MAX_LOCAL_DMABUF_TIMELINES),
            next_commit_seq: 1,
            held_commits: HashMap::new(),
            synced_surfaces: HashSet::new(),
            frames_sent: 0,
            buffers_imported: 0,
            timelines_imported: 0,
            buffers_released: 0,
        }
    }

    pub(crate) fn update_host_caps(
        &mut self,
        host_formats: HashSet<Format>,
        supports_explicit_sync: bool,
    ) {
        self.host_formats = host_formats;
        self.supports_explicit_sync = supports_explicit_sync;
    }

    pub(crate) fn set_surface_formats(
        &mut self,
        surface_id: WlSurfaceId,
        formats: HashSet<Format>,
    ) {
        if formats.is_empty() {
            self.surface_formats.remove(&surface_id);
        } else {
            self.surface_formats.insert(surface_id, formats);
        }
    }

    pub(crate) fn remove_surface_formats(&mut self, surface_id: WlSurfaceId) {
        self.surface_formats.remove(&surface_id);
    }

    #[inline]
    pub(crate) fn supports_dmabuf(&self, dmabuf: &Dmabuf) -> bool {
        let fmt = dmabuf.format();
        self.host_formats.contains(&fmt)
            || self
                .surface_formats
                .values()
                .any(|formats| formats.contains(&fmt))
    }

    #[inline]
    pub(crate) fn supports_explicit_sync(&self) -> bool {
        self.supports_explicit_sync
    }

    #[inline]
    pub(crate) fn has_synced_surface(&self, surface_id: WlSurfaceId) -> bool {
        self.synced_surfaces.contains(&surface_id)
    }

    #[inline]
    pub(crate) fn invalidate_surface(&mut self, surface_id: WlSurfaceId) {
        self.synced_surfaces.remove(&surface_id);
    }

    #[cfg(target_os = "linux")]
    fn ensure_buffer_sent(
        &mut self,
        dmabuf: &Dmabuf,
        evictions: &mut Vec<Request>,
    ) -> io::Result<u64> {
        let weak = dmabuf.weak();
        if let Some(id) = self.cached_buffers.lookup_and_touch(&weak) {
            return Ok(id);
        }
        let num_planes = dmabuf.num_planes();
        if num_planes == 0 || num_planes > MAX_LOCAL_DMABUF_PLANES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Unsupported dmabuf plane count {num_planes}."),
            ));
        }
        let size = dmabuf.size();
        let format = dmabuf.format();
        let mut offsets = [0u32; MAX_LOCAL_DMABUF_PLANES];
        let mut strides = [0u32; MAX_LOCAL_DMABUF_PLANES];
        for (dst, off) in offsets.iter_mut().zip(dmabuf.offsets()) {
            *dst = off;
        }
        for (dst, st) in strides.iter_mut().zip(dmabuf.strides()) {
            *dst = st;
        }
        let local_buf_id = self.cached_buffers.allocate_id();
        let header = LocalDmabufBufferHeader {
            local_buf_id,
            width: size.w,
            height: size.h,
            fourcc: format.code as u32,
            modifier: u64::from(format.modifier),
            flags: dmabuf.flags().bits(),
            num_planes: num_planes as u32,
            offsets,
            strides,
        };
        let plane_fds: Vec<BorrowedFd<'_>> = dmabuf.handles().collect();
        self.fd_channel
            .send_local_dmabuf_buffer(&header, &plane_fds)?;
        self.buffers_imported += 1;
        if let Some(evicted_id) = self.cached_buffers.insert_with_id(weak, local_buf_id, None) {
            evictions.push(Request::LocalDmabufDestroyBuffer {
                local_buf_id: evicted_id,
            });
        }
        Ok(local_buf_id)
    }

    #[cfg(target_os = "linux")]
    fn ensure_timeline_sent(
        &mut self,
        timeline: &WprsSyncobjTimeline,
        protected_server_id: Option<u64>,
        evictions: &mut Vec<Request>,
    ) -> io::Result<u64> {
        let server_id = timeline.server_id();
        if let Some(local_id) = self.cached_timelines.lookup_and_touch(&server_id) {
            return Ok(local_id);
        }
        let local_id = self.cached_timelines.allocate_id();
        self.fd_channel
            .send_local_dmabuf_timeline(local_id, timeline.as_fd())?;
        self.timelines_imported += 1;
        if let Some(evicted_id) =
            self.cached_timelines
                .insert_with_id(server_id, local_id, protected_server_id.as_ref())
        {
            evictions.push(Request::LocalDmabufDestroyTimeline {
                timeline_id: evicted_id,
            });
        }
        Ok(local_id)
    }

    /// Prepares a zero-copy local `dmabuf` commit, transferring any uncached
    /// plane/timeline fds once over the shared `SOCK_SEQPACKET` side-channel.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_commit(
        &mut self,
        surface_id: WlSurfaceId,
        dmabuf: &Dmabuf,
        width: i32,
        height: i32,
        frame_seq: u64,
        wl_buffer: WlBuffer,
        acquire_point: Option<WprsSyncobjPoint>,
        release_point: Option<WprsSyncobjPoint>,
    ) -> std::result::Result<(LocalDmabufCommit, Vec<Request>), Box<LocalDmabufSendFailure>> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (surface_id, dmabuf, width, height, frame_seq);
            return Err(Box::new(LocalDmabufSendFailure {
                error: io::Error::new(
                    io::ErrorKind::Unsupported,
                    "Local dmabuf SCM_RIGHTS passthrough requires Linux.",
                ),
                wl_buffer,
                acquire_point,
                release_point,
                evictions: Vec::new(),
            }));
        }

        #[cfg(target_os = "linux")]
        {
            let mut evictions = Vec::new();
            let local_buf_id = match self.ensure_buffer_sent(dmabuf, &mut evictions) {
                Ok(id) => id,
                Err(error) => {
                    return Err(Box::new(LocalDmabufSendFailure {
                        error,
                        wl_buffer,
                        acquire_point,
                        release_point,
                        evictions,
                    }));
                },
            };

            let (acquire_sync, release_sync) = if self.supports_explicit_sync
                && let (Some(acq), Some(rel)) = (acquire_point.as_ref(), release_point.as_ref())
            {
                let acq_server_id = acq.timeline.server_id();
                let acq_id = match self.ensure_timeline_sent(&acq.timeline, None, &mut evictions) {
                    Ok(id) => id,
                    Err(error) => {
                        return Err(Box::new(LocalDmabufSendFailure {
                            error,
                            wl_buffer,
                            acquire_point,
                            release_point,
                            evictions,
                        }));
                    },
                };
                let rel_id = match self.ensure_timeline_sent(
                    &rel.timeline,
                    Some(acq_server_id),
                    &mut evictions,
                ) {
                    Ok(id) => id,
                    Err(error) => {
                        return Err(Box::new(LocalDmabufSendFailure {
                            error,
                            wl_buffer,
                            acquire_point,
                            release_point,
                            evictions,
                        }));
                    },
                };
                (
                    Some(LocalDmabufSyncPoint {
                        timeline_id: acq_id,
                        point: acq.point,
                    }),
                    Some(LocalDmabufSyncPoint {
                        timeline_id: rel_id,
                        point: rel.point,
                    }),
                )
            } else {
                (None, None)
            };

            let commit_seq = self.next_commit_seq;
            self.next_commit_seq = self
                .next_commit_seq
                .checked_add(1)
                .expect("LocalDmabuf commit_seq counter overflowed u64");

            // Keep `held_commits` strictly bounded even if a host compositor
            // omits `wl_buffer.release` under explicit sync.
            if self.held_commits.len() >= MAX_HELD_LOCAL_DMABUF_COMMITS
                && let Some(&oldest_key) = self.held_commits.keys().min_by_key(|&&(_, seq)| seq)
            {
                self.held_commits.remove(&oldest_key);
            }
            // Retain `release_point` inside `held_commits` even when forwarding
            // explicit sync to `wprsc`: if `wprsc` abandons the commit before
            // committing to the host (`release_sync_abandoned == true`) or
            // disconnects mid-flight, dropping `HeldBufferRelease` signals the
            // syncobj release point directly so clients never deadlock. When
            // `wprsc` reports normal host release (`release_sync_abandoned ==
            // false`), `on_buffer_released` disarms `release_point` before drop.
            self.held_commits.insert(
                (local_buf_id, commit_seq),
                HeldLocalDmabufCommit {
                    release: HeldBufferRelease::new(wl_buffer, release_point),
                    forwarded_release_sync: release_sync.is_some(),
                },
            );
            self.synced_surfaces.insert(surface_id);
            self.frames_sent += 1;

            Ok((
                LocalDmabufCommit {
                    local_buf_id,
                    width,
                    height,
                    frame_seq,
                    commit_seq,
                    acquire_sync,
                    release_sync,
                },
                evictions,
            ))
        }
    }

    pub(crate) fn on_buffer_released(
        &mut self,
        local_buf_id: u64,
        commit_seq: u64,
        release_sync_abandoned: bool,
    ) -> bool {
        if let Some(mut entry) = self.held_commits.remove(&(local_buf_id, commit_seq)) {
            if entry.forwarded_release_sync && !release_sync_abandoned {
                entry.release.disarm_release_point();
            }
            entry.release.release_now();
            self.buffers_released += 1;
            true
        } else {
            false
        }
    }

    pub(crate) fn on_buffer_destroyed(&mut self, weak: &WeakDmabuf) -> Option<u64> {
        let local_buf_id = self.cached_buffers.remove(weak)?;
        let stale_keys: Vec<(u64, u64)> = self
            .held_commits
            .keys()
            .copied()
            .filter(|&(buf_id, _)| buf_id == local_buf_id)
            .collect();
        for key in stale_keys {
            if let Some(entry) = self.held_commits.get_mut(&key) {
                entry.release.disarm_wl_buffer();
                if !entry.release.has_release_point() {
                    // Implicit-sync commit: no release_point to track after the
                    // client destroyed its `WlBuffer`, so remove immediately.
                    self.held_commits.remove(&key);
                }
            }
        }
        Some(local_buf_id)
    }

    pub(crate) fn on_timeline_destroyed(&mut self, server_timeline_id: u64) -> Option<u64> {
        self.cached_timelines.remove(&server_timeline_id)
    }

    pub(crate) fn stats(&self, gles_readbacks_dispatched: u64) -> LocalDmabufServerStats {
        LocalDmabufServerStats {
            active: true,
            supports_explicit_sync: self.supports_explicit_sync,
            host_format_count: self.host_formats.len(),
            cached_buffers: self.cached_buffers.len(),
            cached_timelines: self.cached_timelines.len(),
            held_commits: self.held_commits.len(),
            frames_sent: self.frames_sent,
            buffers_imported: self.buffers_imported,
            timelines_imported: self.timelines_imported,
            buffers_released: self.buffers_released,
            gles_readbacks_dispatched,
        }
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
        DmabufMode::On | DmabufMode::Gles => {
            bail!(
                "--dmabuf={} requires wprsd compiled with the `dmabuf` Cargo feature (rebuild with `--features dmabuf` or pass `--dmabuf=off`).",
                config.mode
            );
        },
        DmabufMode::Vulkan => {
            bail!(
                "--dmabuf=vulkan requires wprsd compiled with the `vulkan` Cargo feature (rebuild with `--features vulkan` or pass `--dmabuf=off`)."
            );
        },
    }
}

// ---------------------------------------------------------------------------
// `dmabuf`-feature Linux DRM / EGL / GLES readback and fence blocker backend
// ---------------------------------------------------------------------------

/// `struct dma_buf_export_sync_file` from Linux `<linux/dma-buf.h>`.
#[cfg(all(feature = "dmabuf", target_os = "linux"))]
#[repr(C)]
struct DmaBufExportSyncFile {
    flags: u32,
    fd: i32,
}

#[cfg(all(feature = "dmabuf", target_os = "linux"))]
const DMA_BUF_SYNC_READ: u32 = 1 << 0;

#[cfg(all(feature = "dmabuf", target_os = "linux"))]
nix::ioctl_readwrite!(
    dma_buf_ioctl_export_sync_file,
    b'b',
    2,
    DmaBufExportSyncFile
);

/// Exports an implicit-sync read `sync_file` file descriptor from a Linux
/// dma-buf fd via `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` (Linux 5.20+).
///
/// The returned `sync_file` fd becomes readable (`POLLIN`) once all prior
/// exclusive/write GPU fences attached to the dma-buf have signaled.
#[cfg(all(feature = "dmabuf", target_os = "linux"))]
pub(crate) fn export_dmabuf_read_sync_file(dmabuf_fd: BorrowedFd<'_>) -> io::Result<OwnedFd> {
    const _: () = assert!(size_of::<DmaBufExportSyncFile>() == 8);
    let mut req = DmaBufExportSyncFile {
        flags: DMA_BUF_SYNC_READ,
        fd: -1,
    };
    loop {
        // SAFETY:
        // Operation: `dma_buf_ioctl_export_sync_file(dmabuf_fd.as_raw_fd(), &mut req)`.
        // Contract from Linux `uapi/linux/dma-buf.h`:
        // - `dmabuf_fd` must be a valid open file descriptor for the duration of the call.
        // - The ioctl argument must point to a writable, properly aligned
        //   `struct dma_buf_export_sync_file` (`#[repr(C)]`, 8 bytes: `u32 flags`, `i32 fd`).
        // Evidence:
        // - `dmabuf_fd: BorrowedFd<'_>` guarantees an open fd for this call's lifetime.
        // - `&mut req` is a stack-local `#[repr(C)] DmaBufExportSyncFile` matching
        //   the kernel UAPI layout (size verified at compile time to 8 bytes), and
        //   `nix::ioctl_readwrite!` encodes `_IOWR('b', 2, ...)` using the target
        //   architecture's ioctl bit layout.
        // Postcondition:
        // - On `Ok(_)`, the kernel wrote a newly created `O_CLOEXEC` sync_file
        //   fd into `req.fd` (validated `>= 0` below before adopting).
        match unsafe { dma_buf_ioctl_export_sync_file(dmabuf_fd.as_raw_fd(), &mut req) } {
            Ok(_) => {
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
                // Evidence: `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` succeeded and we
                // verified `req.fd >= 0`; the kernel allocates a fresh file
                // descriptor exclusively for this caller on success.
                return Ok(unsafe { OwnedFd::from_raw_fd(req.fd) });
            },
            Err(nix::errno::Errno::EINTR) => continue,
            Err(errno) => return Err(io::Error::from(errno)),
        }
    }
}

#[cfg(all(feature = "dmabuf", not(target_os = "linux")))]
pub(crate) fn export_dmabuf_read_sync_file(_dmabuf_fd: BorrowedFd<'_>) -> io::Result<OwnedFd> {
    Err(io::Error::from_raw_os_error(libc::ENOSYS))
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

/// Bounded timeout when `"wprsd-gl-readback"` must synchronously wait for an
/// unsignaled acquire fence on a fallback path (caps worst-case stall instead
/// of hanging the worker thread for 5+ seconds on a wedged client fence).
#[cfg(feature = "dmabuf")]
const WORKER_ACQUIRE_WAIT_TIMEOUT: Duration = Duration::from_millis(250);

/// Polls `fd` for `POLLIN` up to `timeout` (handling `EINTR`), returning `Err`
/// on timeout or `POLLNVAL`.
#[cfg(feature = "dmabuf")]
pub(crate) fn wait_fd_readable(fd: BorrowedFd<'_>, timeout: Duration) -> Result<()> {
    if is_fd_readable_now(fd) {
        return Ok(());
    }
    let deadline = Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let timeout_ms = u16::try_from(remaining.as_millis()).unwrap_or(u16::MAX);
        let mut pfd = [PollFd::new(fd, PollFlags::POLLIN)];
        match poll(&mut pfd, PollTimeout::from(timeout_ms)) {
            Ok(0) => bail!("Timed out waiting {timeout:?} for DMA-BUF acquire fence."),
            Ok(_) => {
                let revents = pfd[0].revents().unwrap_or(PollFlags::empty());
                if revents.contains(PollFlags::POLLNVAL) {
                    bail!("Invalid file descriptor while waiting for DMA-BUF acquire fence.");
                }
                if revents.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLHUP) {
                    return Ok(());
                }
            },
            Err(nix::errno::Errno::EINTR) => continue,
            Err(err) => {
                return Err(err)
                    .context(loc!(), "poll() failed waiting for DMA-BUF acquire fence.");
            },
        }
    }
}

/// Waits with a bounded timeout for an exported `sync_file` fd to signal
/// (`POLLIN`), used only when falling back from GPU semaphore wait to CPU wait
/// on the worker thread.
#[cfg(feature = "vulkan")]
pub(crate) fn wait_sync_file_fd(fd: BorrowedFd<'_>) {
    if let Err(err) = wait_fd_readable(fd, WORKER_ACQUIRE_WAIT_TIMEOUT) {
        warn!(
            ?err,
            "Explicit sync_file acquire wait failed on fallback path."
        );
    }
}

/// Waits on either an explicit `acquire_point` or the DMA-BUF's implicit read
/// fences (`DMA_BUF_IOCTL_EXPORT_SYNC_FILE` with `poll` fallback) before
/// importing the DMA-BUF into GLES for readback.
#[cfg(feature = "dmabuf")]
fn wait_dmabuf_acquire_before_readback(
    dmabuf: &Dmabuf,
    acquire_point: Option<&WprsSyncobjPoint>,
    timeout: Duration,
) -> Result<()> {
    if let Some(acquire_point) = acquire_point {
        return acquire_point.wait_signaled(timeout);
    }
    let mut seen_raw_fds = HashSet::new();
    for handle in dmabuf.handles() {
        if !seen_raw_fds.insert(handle.as_raw_fd()) {
            continue;
        }
        match export_dmabuf_read_sync_file(handle) {
            Ok(sync_fd) => wait_fd_readable(sync_fd.as_fd(), timeout)?,
            Err(err) if is_export_sync_file_unsupported_error(&err) => {
                wait_fd_readable(handle, timeout)?;
            },
            Err(err) => {
                debug!(
                    ?err,
                    "DMA_BUF_IOCTL_EXPORT_SYNC_FILE failed on readback worker; polling dmabuf fd directly."
                );
                wait_fd_readable(handle, timeout)?;
            },
        }
    }
    Ok(())
}

/// Extracts and removes any explicit `wp_linux_drm_syncobj_v1` acquire and
/// release points from `surface_data`'s committed state without allocating
/// empty cached state for surfaces that never used `linux-drm-syncobj-v1`.
pub(crate) fn take_committed_syncobj_points(
    surface_data: &SurfaceData,
) -> (Option<WprsSyncobjPoint>, Option<WprsSyncobjPoint>) {
    if !surface_data.cached_state.has::<WprsSyncobjCachedState>() {
        return (None, None);
    }
    let mut cached = surface_data.cached_state.get::<WprsSyncobjCachedState>();
    let current = cached.current();
    (current.acquire_point.take(), current.release_point.take())
}

/// `pre_commit_hook` installed on surfaces when `dmabuf_mode != Off`: blocks
/// transaction application asynchronously on explicit `WprsSyncobjPoint`
/// acquire fences (preferred) or implicit `DMA_BUF_IOCTL_EXPORT_SYNC_FILE`
/// read fences (with `Dmabuf::generate_blocker(Interest::READ)` fallback).
///
/// When the commit is eligible for same-kernel local zero-copy `dmabuf`
/// passthrough, skips `wprsd`'s CPU fence wait completely so the host
/// compositor handles GPU synchronization directly (for explicit sync, only
/// skips `wprsd`'s wait when the host also advertises
/// `wp_linux_drm_syncobj_manager_v1`).
///
/// Enforces per-client and global caps on concurrently armed `eventfd`/fence
/// registrations via `WprsServerState::dmabuf_fence_blockers` so unsubmitted
/// syncobj points cannot exhaust `RLIMIT_NOFILE`.
pub(crate) fn attach_dmabuf_fence_blocker(
    state: &mut WprsServerState,
    _dh: &DisplayHandle,
    surface: &WlSurface,
) {
    let (acquire_point, release_point, maybe_dmabuf) =
        compositor::with_states(surface, |surface_data| {
            let (acquire_point, release_point) =
                if surface_data.cached_state.has::<WprsSyncobjCachedState>() {
                    let mut cached = surface_data.cached_state.get::<WprsSyncobjCachedState>();
                    let pending = cached.pending();
                    (pending.acquire_point.clone(), pending.release_point.clone())
                } else {
                    (None, None)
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
            (acquire_point, release_point, dmabuf)
        });

    let Some(dmabuf) = maybe_dmabuf else {
        return;
    };
    let Some(client) = surface.client() else {
        return;
    };
    let client_id = ClientId::from_client(&client);
    let surface_id = WlSurfaceId::from_surface(surface);

    // Never block an invalid explicit-sync commit that `syncobj_pre_commit_hook`
    // is about to kill with a protocol error.
    if let Some(acq) = acquire_point.as_ref() {
        let Some(rel) = release_point.as_ref() else {
            return;
        };
        if acq.timeline == rel.timeline && rel.point <= acq.point {
            return;
        }
    } else if release_point.is_some() {
        return;
    }

    let local_dmabuf = state
        .active_session()
        .and_then(|session| session.local_dmabuf.as_ref());
    let local_passthrough_eligible = local_dmabuf.is_some_and(|ld| ld.supports_dmabuf(&dmabuf));
    let host_supports_explicit_sync =
        local_dmabuf.is_some_and(LocalDmabufServerState::supports_explicit_sync);

    if local_passthrough_eligible && (acquire_point.is_none() || host_supports_explicit_sync) {
        return;
    }

    // 1. Explicit synchronization (`wp_linux_drm_syncobj_v1`).
    if let Some(acquire_point) = acquire_point {
        #[cfg(feature = "dmabuf")]
        {
            if acquire_point.is_signaled() {
                return;
            }
            #[cfg(feature = "vulkan")]
            let wait_available_for_gpu = state.dmabuf_backend.as_ref().is_some_and(|backend| {
                let fmt = dmabuf.format();
                backend.should_wait_available_for_gpu(
                    local_passthrough_eligible,
                    vk_format_for_fourcc(fmt.code).is_some() && fmt.modifier != Modifier::Invalid,
                )
            });
            #[cfg(not(feature = "vulkan"))]
            let wait_available_for_gpu = false;

            // When Vulkan compute is active and the acquire fence is already
            // materialized in the kernel, skip CPU blocking and let Vulkan's
            // `VK_KHR_external_semaphore_fd` wait directly on the GPU queue.
            #[cfg(feature = "vulkan")]
            if wait_available_for_gpu && acquire_point.is_submitted() {
                return;
            }

            if !state.dmabuf_fence_blockers.can_register(client_id) {
                warn!(
                    client = client_id.0,
                    surface = surface_id.0,
                    "Per-client or global pending DMA-BUF fence blocker cap reached; deferring acquire sync to bounded worker wait."
                );
                return;
            }
            match acquire_point.generate_blocker_with_mode(wait_available_for_gpu) {
                Ok(Some((blocker, source))) => {
                    let blocker_id = state.dmabuf_fence_blockers.reserve_id();
                    match state.lh.insert_source(source, move |_, _, data| {
                        data.dmabuf_fence_blockers.complete(blocker_id);
                        let dh = data.dh.clone();
                        data.client_compositor_state(&client)
                            .blocker_cleared(data, &dh);
                        Ok(())
                    }) {
                        Ok(token) => {
                            state
                                .dmabuf_fence_blockers
                                .insert_reserved(blocker_id, client_id, surface_id, token);
                            compositor::add_blocker(surface, blocker);
                        },
                        Err(err) => {
                            warn!(?err, "Failed to register explicit DRM syncobj blocker.");
                        },
                    }
                },
                Ok(None) => {},
                Err(err) => {
                    warn!(
                        ?err,
                        "Failed to create explicit DRM syncobj acquire blocker."
                    );
                },
            }
        }
        #[cfg(not(feature = "dmabuf"))]
        let _ = acquire_point;
        return;
    }

    // 2. Implicit synchronization via Linux 5.20+ `DMA_BUF_IOCTL_EXPORT_SYNC_FILE`.
    #[cfg(feature = "dmabuf")]
    {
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
                if !state.dmabuf_fence_blockers.can_register(client_id) {
                    warn!(
                        client = client_id.0,
                        surface = surface_id.0,
                        "Per-client or global pending DMA-BUF fence blocker cap reached; deferring implicit sync_file wait to worker."
                    );
                    return;
                }
                let blocker_id = state.dmabuf_fence_blockers.reserve_id();
                match state.lh.insert_source(source, move |_, _, data| {
                    data.dmabuf_fence_blockers.complete(blocker_id);
                    let dh = data.dh.clone();
                    data.client_compositor_state(&client)
                        .blocker_cleared(data, &dh);
                    Ok(())
                }) {
                    Ok(token) => {
                        state
                            .dmabuf_fence_blockers
                            .insert_reserved(blocker_id, client_id, surface_id, token);
                        compositor::add_blocker(surface, blocker);
                    },
                    Err(err) => {
                        warn!(?err, "Failed to register implicit sync_file blocker.");
                    },
                }
            }
            return;
        }
    }

    // 3. Fallback for kernels < 5.20, non-sync_file-exporting fds, or
    //    `--no-default-features` builds.
    if !state.dmabuf_fence_blockers.can_register(client_id) {
        warn!(
            client = client_id.0,
            surface = surface_id.0,
            "Per-client or global pending DMA-BUF fence blocker cap reached; deferring dmabuf poll wait to worker."
        );
        return;
    }
    if let Ok((blocker, source)) = dmabuf.generate_blocker(Interest::READ) {
        let blocker_id = state.dmabuf_fence_blockers.reserve_id();
        match state.lh.insert_source(source, move |_, _, data| {
            data.dmabuf_fence_blockers.complete(blocker_id);
            let dh = data.dh.clone();
            data.client_compositor_state(&client)
                .blocker_cleared(data, &dh);
            Ok(())
        }) {
            Ok(token) => {
                state
                    .dmabuf_fence_blockers
                    .insert_reserved(blocker_id, client_id, surface_id, token);
                compositor::add_blocker(surface, blocker);
            },
            Err(err) => {
                warn!(?err, "Failed to register fallback dmabuf poll blocker.");
            },
        }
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
fn try_copy_texture_fast_path_into(
    renderer: &mut GlesRenderer,
    scratch: &mut DmabufReadbackScratch,
    texture: &GlesTexture,
    region: SmithayRectangle<i32, BufferCoord>,
    target_format: BufferFormat,
    out: &mut Vec<u8>,
) -> bool {
    if scratch.bgra_read_supported {
        match renderer.copy_texture(texture, region, Fourcc::Argb8888) {
            Ok(mapping) => {
                let ok = match renderer.map_texture(&mapping) {
                    Ok(bytes) => {
                        copy_and_convert_gles_pixels_into(bytes, false, target_format, out);
                        true
                    },
                    Err(_) => false,
                };
                drop(mapping);
                return ok;
            },
            Err(GlesError::UnsupportedPixelFormat(_)) => {
                scratch.bgra_read_supported = false;
            },
            Err(_) => return false,
        }
    }
    let Ok(mapping) = renderer.copy_texture(texture, region, Fourcc::Abgr8888) else {
        return false;
    };
    let ok = match renderer.map_texture(&mapping) {
        Ok(bytes) => {
            copy_and_convert_gles_pixels_into(bytes, true, target_format, out);
            true
        },
        Err(_) => false,
    };
    drop(mapping);
    ok
}

/// Reads back `read_rect` from an imported `GlesTexture` into `out` (reusing
/// its allocation without zero-filling spare capacity) as tightly packed
/// top-down BGRA8/BGRX8 pixels (`stride == read_rect.w * 4`).
///
/// Uses a direct `copy_texture` fast path when the texture is non-inverted
/// `Argb8888`/`Xrgb8888` and bindable as an FBO, falling back to rendering only
/// `read_rect` into a reused offscreen renderbuffer/texture and reading back
/// via `copy_framebuffer` (handling `TEXTURE_EXTERNAL_OES`, `y_inverted`,
/// 10-bit, and non-renderable modifiers).
#[cfg(feature = "dmabuf")]
#[instrument(skip(renderer, scratch, texture, out), level = "debug")]
pub(crate) fn readback_gles_texture_into(
    renderer: &mut GlesRenderer,
    scratch: &mut DmabufReadbackScratch,
    texture: &GlesTexture,
    source_fourcc: Option<Fourcc>,
    read_rect: DmabufReadRect,
    target_format: BufferFormat,
    out: &mut Vec<u8>,
) -> Result<()> {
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
        && try_copy_texture_fast_path_into(
            renderer,
            scratch,
            texture,
            src_region,
            target_format,
            out,
        )
    {
        return Ok(());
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
    copy_and_convert_gles_pixels_into(bytes, src_is_rgba, target_format, out);
    drop(mapping);
    drop(target);
    if bgra_unsupported {
        scratch.bgra_read_supported = false;
    }
    Ok(())
}

#[cfg(all(feature = "dmabuf", test))]
pub(crate) fn readback_gles_texture(
    renderer: &mut GlesRenderer,
    scratch: &mut DmabufReadbackScratch,
    texture: &GlesTexture,
    source_fourcc: Option<Fourcc>,
    read_rect: DmabufReadRect,
    target_format: BufferFormat,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    readback_gles_texture_into(
        renderer,
        scratch,
        texture,
        source_fourcc,
        read_rect,
        target_format,
        &mut out,
    )?;
    Ok(out)
}

#[cfg(feature = "dmabuf")]
#[instrument(
    skip(renderer, scratch, dmabuf, acquire_point, out),
    fields(
        w = dmabuf.width(),
        h = dmabuf.height(),
        rect = ?read_rect,
        format = ?target_format,
    ),
    level = "debug"
)]
fn readback_dmabuf_with_renderer_into(
    renderer: &mut GlesRenderer,
    scratch: &mut DmabufReadbackScratch,
    dmabuf: &Dmabuf,
    acquire_point: Option<&WprsSyncobjPoint>,
    read_rect: DmabufReadRect,
    target_format: BufferFormat,
    out: &mut Vec<u8>,
) -> Result<()> {
    wait_dmabuf_acquire_before_readback(dmabuf, acquire_point, WORKER_ACQUIRE_WAIT_TIMEOUT)?;
    let texture = renderer.import_dmabuf(dmabuf, None).location(loc!())?;
    let source_fourcc = Some(dmabuf.format().code);
    let result = readback_gles_texture_into(
        renderer,
        scratch,
        &texture,
        source_fourcc,
        read_rect,
        target_format,
        out,
    );
    drop(texture);
    if let Err(err) = renderer.cleanup_texture_cache() {
        debug!(?err, "GlesRenderer::cleanup_texture_cache returned error.");
    }
    result
}

/// Payload returned by `"wprsd-gl-readback"` for a completed dmabuf readback.
#[cfg(feature = "dmabuf")]
pub(crate) enum DmabufReadbackPayload {
    /// GLES full or damage-cropped tightly packed BGRA8/BGRX8 pixel rectangle.
    GlesRect {
        rect: DmabufReadRect,
        pixels: Vec<u8>,
    },
    /// Headless Vulkan compute VRAM diff/scan/pack outcome.
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanFrameOutcome),
    /// Full-frame pixel readback directly from a surface's authoritative VRAM
    /// shadow image (used on reconnect, deferred-encode resync, or video-mode
    /// fallback after dropping Vulkan `DmabufCpuBacking`).
    #[cfg(feature = "vulkan")]
    VulkanShadowFull { pixels: Vec<u8> },
    /// Targeted quadrant-rect readback from a surface's authoritative VRAM
    /// shadow image (recovers rare in-flight `HostQuadMirror` eviction races
    /// without reading back the entire surface).
    #[cfg(feature = "vulkan")]
    VulkanShadowRects {
        rects: Vec<(DmabufReadRect, Vec<u8>)>,
    },
    /// Headless Vulkan compute diff + zero-copy VRAM hardware video encode
    /// (plus optional strictly-disjoint outside lossless overlay patches).
    #[cfg(feature = "vulkan")]
    VulkanVideo {
        request: VulkanVideoEncodeRequest,
        outcome: VulkanVideoProcessOutcome,
    },
    /// Direct lossless region readback from a surface's existing VRAM shadow
    /// image for idle lossless `speshka` refresh after hardware video pauses.
    #[cfg(feature = "vulkan")]
    VulkanShadowRegion {
        region: PendingVideoRefresh,
        frame: VulkanDirtyFrame,
    },
}

#[cfg(feature = "vulkan")]
pub(crate) struct SignalSyncobjOnDrop(pub(crate) Option<WprsSyncobjPoint>);

#[cfg(feature = "vulkan")]
impl Drop for SignalSyncobjOnDrop {
    fn drop(&mut self) {
        if let Some(rp) = self.0.take()
            && let Err(err) = rp.signal()
        {
            warn!(
                ?err,
                "Failed to signal DRM syncobj release point on readback worker."
            );
        }
    }
}

/// Work item submitted from `wprsd`'s compositor thread to `"wprsd-gl-readback"`.
#[cfg(feature = "dmabuf")]
pub(crate) struct DmabufReadbackJob {
    pub(crate) job_id: u64,
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
    pub(crate) dmabuf: Dmabuf,
    pub(crate) acquire_point: Option<WprsSyncobjPoint>,
    pub(crate) metadata: BufferMetadata,
    pub(crate) read_rect: DmabufReadRect,
    #[cfg(feature = "vulkan")]
    pub(crate) force_full: bool,
    #[cfg(feature = "vulkan")]
    pub(crate) damage_rects: Option<Vec<Rectangle<i32>>>,
    #[cfg(feature = "vulkan")]
    pub(crate) require_lossless: bool,
    #[cfg(feature = "vulkan")]
    pub(crate) release_point: SignalSyncobjOnDrop,
    #[cfg(feature = "vulkan")]
    pub(crate) nv12_color: Option<Nv12ColorRepresentation>,
    #[cfg(feature = "vulkan")]
    pub(crate) hdr_mode: HdrToneMapMode,
    #[cfg(feature = "vulkan")]
    pub(crate) video_request: Option<VulkanVideoEncodeRequest>,
}

/// Completed readback result sent from `"wprsd-gl-readback"` back to `wprsd`'s
/// `calloop` event loop.
#[cfg(feature = "dmabuf")]
pub(crate) struct DmabufReadbackDone {
    pub(crate) job_id: u64,
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
    pub(crate) metadata: BufferMetadata,
    pub(crate) payload: Result<DmabufReadbackPayload>,
}

/// Main-thread lifecycle record for an active `"wprsd-gl-readback"` job.
///
/// Holds `release` strictly on the compositor thread until `DmabufReadbackDone`
/// arrives (or until `DmabufBackend` joins the worker on shutdown), ensuring
/// `wl_buffer.release()` (and any main-thread `release_point`) never fires
/// while the GPU is still reading the `Dmabuf`.
#[cfg(feature = "dmabuf")]
pub(crate) struct InFlightDmabufReadback {
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) _release: Option<HeldBufferRelease>,
    #[cfg(feature = "vulkan")]
    pub(crate) weak_dmabuf: Option<WeakDmabuf>,
    #[cfg(feature = "vulkan")]
    pub(crate) nv12_color: Option<Nv12ColorRepresentation>,
    #[cfg(feature = "vulkan")]
    pub(crate) idle_video_refresh_finish: bool,
}

#[cfg(feature = "dmabuf")]
enum DmabufWorkerCommand {
    Readback(DmabufReadbackJob),
    #[cfg(feature = "vulkan")]
    ReadbackShadow {
        job_id: u64,
        surface_id: WlSurfaceId,
        generation: u64,
        metadata: BufferMetadata,
    },
    #[cfg(feature = "vulkan")]
    ReadbackShadowRegion {
        job_id: u64,
        surface_id: WlSurfaceId,
        generation: u64,
        metadata: BufferMetadata,
        region: PendingVideoRefresh,
    },
    #[cfg(feature = "vulkan")]
    ReadbackShadowRects {
        job_id: u64,
        surface_id: WlSurfaceId,
        generation: u64,
        metadata: BufferMetadata,
        rects: Vec<DmabufReadRect>,
    },
    #[cfg(feature = "vulkan")]
    UpdateTileCacheMirror {
        deltas: Vec<VramCacheDelta>,
    },
    #[cfg(feature = "vulkan")]
    ResetTileCacheMirror {
        new_key: GpuTileHashKey,
        enabled: bool,
    },
    #[cfg(feature = "vulkan")]
    DropVideoSession(WlSurfaceId),
    #[cfg(feature = "vulkan")]
    DestroySurface(WlSurfaceId),
    #[cfg(feature = "vulkan")]
    DestroyBuffer(WeakDmabuf),
}

#[cfg(feature = "dmabuf")]
struct WorkerInitInfo {
    formats: FormatSet,
    #[cfg(feature = "vulkan")]
    vulkan_active: VulkanBackendActiveFlag,
    #[cfg(feature = "vulkan")]
    vulkan_device_name: Option<String>,
    #[cfg(feature = "vulkan")]
    vulkan_staging_cached: bool,
    #[cfg(feature = "vulkan")]
    vulkan_high_priority: bool,
    #[cfg(feature = "vulkan")]
    vulkan_video_high_priority: bool,
    #[cfg(feature = "vulkan")]
    vulkan_video_encode_codecs: Vec<(VideoCodec, HwVideoEncodeLimits)>,
    #[cfg(feature = "vulkan")]
    vulkan_nv12_modifiers: Vec<Modifier>,
}

#[cfg(feature = "dmabuf")]
struct DmabufReadbackWorker {
    cmd_tx: Option<mpsc::Sender<DmabufWorkerCommand>>,
    join_handle: Option<JoinHandle<()>>,
}

#[cfg(feature = "dmabuf")]
fn init_worker_gles_renderer(
    egl_device: EGLDevice,
) -> Result<(GlesRenderer, FormatSet, FormatSet)> {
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
    let raw_formats = renderer.dmabuf_formats();
    let formats = filter_gles_dmabuf_formats(&raw_formats);
    if formats.iter().next().is_none() {
        bail!(
            "EGL display reported zero allowlisted DMA-BUF formats (missing EGL_EXT_image_dma_buf_import or supported 8-bit/10-bit RGB formats)."
        );
    }
    Ok((renderer, raw_formats, formats))
}

#[cfg(feature = "dmabuf")]
impl DmabufReadbackWorker {
    fn spawn(
        egl_device: EGLDevice,
        drm_dev_id: libc::dev_t,
        mode: DmabufMode,
        done_tx: calloop_channel::Sender<DmabufReadbackDone>,
        recycler: ReadbackBufferRecycler,
    ) -> Result<(Self, WorkerInitInfo)> {
        #[cfg(not(feature = "vulkan"))]
        let _ = (drm_dev_id, mode);

        let (cmd_tx, cmd_rx) = mpsc::channel::<DmabufWorkerCommand>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<WorkerInitInfo>>(1);

        let join_handle = thread::Builder::new()
            .name("wprsd-gl-readback".to_string())
            .spawn(move || {
                #[cfg_attr(not(feature = "vulkan"), allow(unused_variables))]
                let (mut renderer, raw_formats, gles_formats) =
                    match init_worker_gles_renderer(egl_device) {
                        Ok(triple) => triple,
                        Err(err) => {
                            // Main thread may already have exited; ignore send error.
                            let _ = init_tx.send(Err(err));
                            return;
                        },
                    };

                #[cfg(feature = "vulkan")]
                let mut vulkan_engine = if mode == DmabufMode::Gles {
                    info!(
                        "DMA-BUF backend forced to EGL/GLES (--dmabuf=gles); skipping Vulkan compute initialization."
                    );
                    None
                } else {
                    let allow_mesa_venus = mode == DmabufMode::Vulkan;
                    match VulkanComputeContext::new_hardware(drm_dev_id, allow_mesa_venus)
                        .and_then(VulkanComputeEngine::new)
                    {
                        Ok(engine) => Some(engine),
                        Err(err) => {
                            if mode == DmabufMode::Vulkan {
                                let _ = init_tx.send(Err(err.context(
                                    "Failed to initialize required Vulkan compute backend (--dmabuf=vulkan).",
                                )));
                                return;
                            }
                            info!(
                                reason = %format!("{err:#}"),
                                "Hardware Vulkan 1.2+ compute unavailable on DRM render node; falling back to EGL/GLES DMA-BUF readback."
                            );
                            None
                        },
                    }
                };

                #[cfg(feature = "vulkan")]
                let vulkan_nv12_modifiers = vulkan_engine
                    .as_mut()
                    .map(VulkanComputeEngine::query_supported_nv12_modifiers)
                    .unwrap_or_default();

                #[cfg(feature = "vulkan")]
                let formats = if let Some(vk) = vulkan_engine.as_mut() {
                    let filtered =
                        filter_vulkan_dmabuf_formats(&raw_formats, |fourcc, modifier| {
                            vk.supports_dmabuf_format_modifier(fourcc, modifier)
                        });
                    let base = if filtered.iter().next().is_some() {
                        filtered
                    } else {
                        gles_formats
                    };
                    if vulkan_nv12_modifiers.is_empty() {
                        base
                    } else {
                        base.iter()
                            .copied()
                            .chain(vulkan_nv12_modifiers.iter().map(|&modifier| Format {
                                code: Fourcc::Nv12,
                                modifier,
                            }))
                            .collect()
                    }
                } else {
                    gles_formats
                };
                #[cfg(not(feature = "vulkan"))]
                let formats = gles_formats;

                #[cfg(feature = "vulkan")]
                let vulkan_active = VulkanBackendActiveFlag::new(vulkan_engine.is_some());

                let init_info = WorkerInitInfo {
                    formats,
                    #[cfg(feature = "vulkan")]
                    vulkan_active: vulkan_active.clone(),
                    #[cfg(feature = "vulkan")]
                    vulkan_device_name: vulkan_engine
                        .as_ref()
                        .map(|e| e.device_name().to_string()),
                    #[cfg(feature = "vulkan")]
                    vulkan_staging_cached: vulkan_engine
                        .as_ref()
                        .is_some_and(VulkanComputeEngine::staging_is_cached),
                    #[cfg(feature = "vulkan")]
                    vulkan_high_priority: vulkan_engine
                        .as_ref()
                        .is_some_and(VulkanComputeEngine::high_priority_queue),
                    #[cfg(feature = "vulkan")]
                    vulkan_video_high_priority: vulkan_engine
                        .as_ref()
                        .is_some_and(VulkanComputeEngine::high_priority_video_queue),
                    #[cfg(feature = "vulkan")]
                    vulkan_video_encode_codecs: vulkan_engine
                        .as_ref()
                        .map(|e| {
                            e.hw_video_encode_codecs()
                                .iter()
                                .filter_map(|&codec| {
                                    e.hw_video_codec_caps(codec)
                                        .map(|caps| (codec, caps.tracker_limits()))
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                    #[cfg(feature = "vulkan")]
                    vulkan_nv12_modifiers,
                };
                if init_tx.send(Ok(init_info)).is_err() {
                    return;
                }

                let mut scratch = DmabufReadbackScratch::default();
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        DmabufWorkerCommand::Readback(job) => {
                            #[cfg(feature = "vulkan")]
                            let mut release_guard = job.release_point;
                            #[cfg(feature = "vulkan")]
                            let mut acquire_point = job.acquire_point;
                            #[cfg(feature = "vulkan")]
                            let mut acquire_sync_fd = None;

                            #[cfg(feature = "vulkan")]
                            let vk_payload = if let Some(vk) = vulkan_engine.as_mut()
                                && vk.can_process_dmabuf(&job.dmabuf)
                            {
                                if let Some(acq) = acquire_point.as_ref()
                                    && !acq.is_signaled()
                                {
                                    match acq.export_sync_file() {
                                        Ok(Some(fd)) => {
                                            acquire_sync_fd = Some(fd);
                                        },
                                        Ok(None) => {},
                                        Err(err) => {
                                            debug!(
                                                ?err,
                                                surface = job.surface_id.0,
                                                "Failed to export sync_file from explicit DRM syncobj acquire point; waiting on worker before Vulkan submit."
                                            );
                                            let _ = acq.wait_signaled(WORKER_ACQUIRE_WAIT_TIMEOUT);
                                            acquire_point = None;
                                        },
                                    }
                                } else {
                                    acquire_point = None;
                                }
                                let mut vk_buf = recycler.take();
                                let res = if let Some(video_req) = job.video_request {
                                    vk.process_dmabuf_video(
                                        job.surface_id,
                                        job.generation,
                                        &job.dmabuf,
                                        job.metadata.format,
                                        job.nv12_color,
                                        job.hdr_mode,
                                        job.force_full,
                                        job.damage_rects.as_deref(),
                                        &mut acquire_sync_fd,
                                        &mut release_guard.0,
                                        video_req,
                                        &mut vk_buf,
                                    )
                                    .map(|outcome| DmabufReadbackPayload::VulkanVideo {
                                        request: video_req,
                                        outcome,
                                    })
                                } else {
                                    vk.process_dmabuf(
                                        job.surface_id,
                                        job.generation,
                                        &job.dmabuf,
                                        job.metadata.format,
                                        job.nv12_color,
                                        job.hdr_mode,
                                        job.force_full,
                                        job.damage_rects.as_deref(),
                                        &mut acquire_sync_fd,
                                        &mut release_guard.0,
                                        job.require_lossless,
                                        &mut vk_buf,
                                    )
                                    .map(DmabufReadbackPayload::Vulkan)
                                };
                                match res {
                                    Ok(payload) => {
                                        if vk_buf.capacity() > 0 {
                                            recycler.put(vk_buf, Instant::now());
                                        }
                                        acquire_point = None;
                                        Some(Ok(payload))
                                    },
                                    Err(VulkanProcessError {
                                        fallback_allowed,
                                        error,
                                    }) => {
                                        recycler.put(vk_buf, Instant::now());
                                        if vk.is_poisoned() {
                                            warn!(
                                                ?error,
                                                surface = job.surface_id.0,
                                                "Vulkan compute engine poisoned; disabling Vulkan backend and falling back to EGL/GLES readback."
                                            );
                                            vulkan_engine = None;
                                            vulkan_active.poison();
                                        } else {
                                            debug!(
                                                ?error,
                                                surface = job.surface_id.0,
                                                format = ?job.dmabuf.format(),
                                                fallback_allowed,
                                                "Vulkan compute DMA-BUF readback failed."
                                            );
                                            vk.destroy_surface(job.surface_id);
                                        }
                                        // Never fall back to GLES once Vulkan already signaled
                                        // `release_point` (`VK7`), for `Fourcc::Nv12` (GLES
                                        // lacks YUV matrix/range hints), or for FP16 (`CM5` —
                                        // GLES `GL_RGBA8` clamps/darkens linear/scRGB FP16).
                                        if fallback_allowed
                                            && job.dmabuf.format().code != Fourcc::Nv12
                                            && !is_fp16_rgb_fourcc(job.dmabuf.format().code)
                                        {
                                            None
                                        } else {
                                            Some(Err(error))
                                        }
                                    },
                                }
                            } else {
                                if let Some(vk) = vulkan_engine.as_mut() {
                                    vk.destroy_surface(job.surface_id);
                                }
                                if job.dmabuf.format().code == Fourcc::Nv12 {
                                    Some(Err(anyhow!(
                                        "NV12 DMA-BUF readback requires an active Vulkan compute engine."
                                    )))
                                } else if is_fp16_rgb_fourcc(job.dmabuf.format().code) {
                                    Some(Err(anyhow!(
                                        "FP16 DMA-BUF readback requires an active Vulkan compute engine for HDR-to-SDR tone-mapping."
                                    )))
                                } else {
                                    None
                                }
                            };

                            #[cfg(not(feature = "vulkan"))]
                            let vk_payload: Option<Result<DmabufReadbackPayload>> = None;

                            let payload = match vk_payload {
                                Some(res) => res,
                                None => {
                                    #[cfg(feature = "vulkan")]
                                    let gles_acquire = {
                                        if let Some(sync_fd) = acquire_sync_fd.take() {
                                            wait_sync_file_fd(sync_fd.as_fd());
                                            None
                                        } else {
                                            acquire_point.take()
                                        }
                                    };
                                    #[cfg(not(feature = "vulkan"))]
                                    let gles_acquire = job.acquire_point;

                                    let mut buf = recycler.take();
                                    match readback_dmabuf_with_renderer_into(
                                        &mut renderer,
                                        &mut scratch,
                                        &job.dmabuf,
                                        gles_acquire.as_ref(),
                                        job.read_rect,
                                        job.metadata.format,
                                        &mut buf,
                                    ) {
                                        Ok(()) => Ok(DmabufReadbackPayload::GlesRect {
                                            rect: job.read_rect,
                                            pixels: buf,
                                        }),
                                        Err(err) => {
                                            recycler.put(buf, Instant::now());
                                            Err(err)
                                        },
                                    }
                                },
                            };

                            // Signal explicit syncobj release point immediately
                            // after GPU readback finishes (before main-thread
                            // CPU compression).
                            #[cfg(feature = "vulkan")]
                            drop(release_guard);

                            let done = DmabufReadbackDone {
                                job_id: job.job_id,
                                surface_id: job.surface_id,
                                generation: job.generation,
                                metadata: job.metadata,
                                payload,
                            };
                            if done_tx.send(done).is_err() {
                                break;
                            }
                        },
                        #[cfg(feature = "vulkan")]
                        DmabufWorkerCommand::ReadbackShadow {
                            job_id,
                            surface_id,
                            generation,
                            metadata,
                        } => {
                            let mut buf = recycler.take();
                            let (done_meta, payload) = if let Some(vk) = vulkan_engine.as_mut() {
                                match vk.readback_shadow(surface_id, &mut buf) {
                                    Ok(actual_meta) => (
                                        actual_meta,
                                        Ok(DmabufReadbackPayload::VulkanShadowFull { pixels: buf }),
                                    ),
                                    Err(err) => {
                                        recycler.put(buf, Instant::now());
                                        if vk.is_poisoned() {
                                            warn!(
                                                ?err,
                                                surface = surface_id.0,
                                                "Vulkan compute engine poisoned during VRAM shadow readback; disabling Vulkan backend."
                                            );
                                            vulkan_engine = None;
                                            vulkan_active.poison();
                                        }
                                        (metadata, Err(err))
                                    },
                                }
                            } else {
                                recycler.put(buf, Instant::now());
                                (
                                    metadata,
                                    Err(anyhow!(
                                        "Vulkan compute engine unavailable for VRAM shadow readback."
                                    )),
                                )
                            };
                            let done = DmabufReadbackDone {
                                job_id,
                                surface_id,
                                generation,
                                metadata: done_meta,
                                payload,
                            };
                            if done_tx.send(done).is_err() {
                                break;
                            }
                        },
                        #[cfg(feature = "vulkan")]
                        DmabufWorkerCommand::ReadbackShadowRects {
                            job_id,
                            surface_id,
                            generation,
                            metadata,
                            rects,
                        } => {
                            let (done_meta, payload) = if let Some(vk) = vulkan_engine.as_mut() {
                                match vk.readback_shadow_rects(surface_id, &rects) {
                                    Ok((actual_meta, buffers)) => (
                                        actual_meta,
                                        Ok(DmabufReadbackPayload::VulkanShadowRects {
                                            rects: rects.into_iter().zip(buffers).collect(),
                                        }),
                                    ),
                                    Err(err) => {
                                        if vk.is_poisoned() {
                                            warn!(
                                                ?err,
                                                surface = surface_id.0,
                                                "Vulkan compute engine poisoned during VRAM shadow rect readback; disabling Vulkan backend."
                                            );
                                            vulkan_engine = None;
                                            vulkan_active.poison();
                                        }
                                        (metadata, Err(err))
                                    },
                                }
                            } else {
                                (
                                    metadata,
                                    Err(anyhow!(
                                        "Vulkan compute engine unavailable for VRAM shadow rect readback."
                                    )),
                                )
                            };
                            let done = DmabufReadbackDone {
                                job_id,
                                surface_id,
                                generation,
                                metadata: done_meta,
                                payload,
                            };
                            if done_tx.send(done).is_err() {
                                break;
                            }
                        },
                        #[cfg(feature = "vulkan")]
                        DmabufWorkerCommand::UpdateTileCacheMirror { deltas } => {
                            if let Some(vk) = vulkan_engine.as_mut() {
                                vk.queue_tile_cache_deltas(deltas);
                            }
                        },
                        #[cfg(feature = "vulkan")]
                        DmabufWorkerCommand::ResetTileCacheMirror { new_key, enabled } => {
                            if let Some(vk) = vulkan_engine.as_mut() {
                                vk.reset_tile_cache_mirror(new_key, enabled);
                            }
                        },
                        #[cfg(feature = "vulkan")]
                        DmabufWorkerCommand::ReadbackShadowRegion {
                            job_id,
                            surface_id,
                            generation,
                            metadata,
                            region,
                        } => {
                            let mut buf = recycler.take();
                            let payload = if let Some(vk) = vulkan_engine.as_mut() {
                                match vk.readback_shadow_region(
                                    surface_id,
                                    metadata.width as u32,
                                    metadata.height as u32,
                                    metadata.format,
                                    region,
                                    &mut buf,
                                ) {
                                    Ok(frame) => {
                                        if buf.capacity() > 0 {
                                            recycler.put(buf, Instant::now());
                                        }
                                        Ok(DmabufReadbackPayload::VulkanShadowRegion {
                                            region,
                                            frame,
                                        })
                                    },
                                    Err(err) => {
                                        recycler.put(buf, Instant::now());
                                        if vk.is_poisoned() {
                                            warn!(
                                                ?err,
                                                surface = surface_id.0,
                                                "Vulkan compute engine poisoned during VRAM shadow region readback; disabling Vulkan backend."
                                            );
                                            vulkan_engine = None;
                                            vulkan_active.poison();
                                        }
                                        Err(err)
                                    },
                                }
                            } else {
                                recycler.put(buf, Instant::now());
                                Err(anyhow!(
                                    "Vulkan compute engine unavailable for VRAM shadow region readback."
                                ))
                            };
                            let done = DmabufReadbackDone {
                                job_id,
                                surface_id,
                                generation,
                                metadata,
                                payload,
                            };
                            if done_tx.send(done).is_err() {
                                break;
                            }
                        },
                        #[cfg(feature = "vulkan")]
                        DmabufWorkerCommand::DropVideoSession(surface_id) => {
                            if let Some(vk) = vulkan_engine.as_mut() {
                                vk.drop_video_session(surface_id);
                            }
                        },
                        #[cfg(feature = "vulkan")]
                        DmabufWorkerCommand::DestroySurface(surface_id) => {
                            if let Some(vk) = vulkan_engine.as_mut() {
                                vk.destroy_surface(surface_id);
                            }
                        },
                        #[cfg(feature = "vulkan")]
                        DmabufWorkerCommand::DestroyBuffer(weak) => {
                            if let Some(vk) = vulkan_engine.as_mut() {
                                vk.evict_buffer(&weak);
                            }
                        },
                    }
                }
            })
            .context(loc!(), "Failed to spawn wprsd-gl-readback worker thread.")?;

        let init_info = match init_rx.recv() {
            Ok(Ok(info)) => info,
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
                bail!("wprsd-gl-readback worker exited before completing GPU initialization.");
            },
        };

        Ok((
            Self {
                cmd_tx: Some(cmd_tx),
                join_handle: Some(join_handle),
            },
            init_info,
        ))
    }

    fn enqueue(&self, job: DmabufReadbackJob) -> Result<()> {
        self.cmd_tx
            .as_ref()
            .context(loc!(), "wprsd-gl-readback channel is closed.")?
            .send(DmabufWorkerCommand::Readback(job))
            .map_err(|_| anyhow!("wprsd-gl-readback worker thread stopped unexpectedly."))
    }

    #[cfg(feature = "vulkan")]
    fn send_control(&self, cmd: DmabufWorkerCommand) {
        if let Some(tx) = self.cmd_tx.as_ref() {
            let _ = tx.send(cmd);
        }
    }
}

#[cfg(feature = "dmabuf")]
impl Drop for DmabufReadbackWorker {
    fn drop(&mut self) {
        // Close channel before joining so the worker exits its recv loop.
        drop(self.cmd_tx.take());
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

/// Opens a DRM render node capable of `DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE` and
/// `DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL` for passthrough-only explicit sync.
///
/// When `explicit_path` is set, only that render node is attempted; otherwise
/// `/dev/dri/renderD*` nodes are scanned in sorted order. Returns `None` if no
/// accessible syncobj-capable DRM render node exists on the host.
#[cfg(feature = "dmabuf")]
pub(crate) fn open_drm_render_node_for_syncobj(
    explicit_path: Option<&Path>,
) -> Option<DrmDeviceFd> {
    if let Some(path) = explicit_path {
        let (_, fd) = open_drm_render_node(path).ok()?;
        return supports_syncobj_eventfd(&fd).then_some(fd);
    }
    let entries = fs::read_dir("/dev/dri").ok()?;
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.starts_with("renderD"))
        })
        .map(|entry| entry.path())
        .collect();
    paths.sort();
    for path in paths {
        if let Ok((_, fd)) = open_drm_render_node(&path)
            && supports_syncobj_eventfd(&fd)
        {
            return Some(fd);
        }
    }
    None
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
    // Serializes concurrent `probe_shared_library` calls against each other
    // (does not synchronize against external `dlopen` callers such as Vulkan
    // loaders; Linux glibc/musl `dlerror` is thread-local, whereas POSIX does
    // not mandate thread-local `dlerror` on every platform such as OpenBSD).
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
        // - On Linux (glibc/musl) `dlerror` storage is thread-local, so no
        //   other thread can mutate this thread's buffer while the temporary
        //   `&CStr` is live (`DLOPEN_PROBE_LOCK` also serializes concurrent
        //   `probe_shared_library` callers; note OpenBSD may use non-thread-
        //   local `dlerror` if another thread calls `dlopen` directly).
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
fn select_hardware_render_node_candidates(
    explicit_path: Option<&Path>,
) -> Result<Vec<SelectedRenderNode>> {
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
                return Ok(vec![SelectedRenderNode {
                    path: path.to_path_buf(),
                    drm_node,
                    drm_device_fd,
                    egl_device: device,
                }]);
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
    let mut candidates = Vec::new();
    let mut seen_dev_ids = HashSet::new();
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
        if !seen_dev_ids.insert(render_node.dev_id()) {
            continue;
        }
        match open_drm_render_node(&path) {
            Ok((opened_node, drm_device_fd)) => {
                candidates.push(SelectedRenderNode {
                    path,
                    drm_node: opened_node,
                    drm_device_fd,
                    egl_device: device,
                });
            },
            Err(err) => {
                debug!(
                    path = ?path,
                    error = %format!("{err:#}"),
                    "Skipping unusable DRM render node candidate."
                );
                last_err = Some(err);
            },
        }
    }

    if !candidates.is_empty() {
        return Ok(candidates);
    }

    match last_err {
        Some(err) => Err(err),
        None => bail!(
            "No hardware DRM render node EGL device available (software EGL devices such as swrast are skipped)."
        ),
    }
}

/// Attempts initialization across ordered hardware render-node `candidates`,
/// continuing past any candidate whose EGL/GLES setup fails.
#[cfg(any(feature = "dmabuf", test))]
fn init_from_candidates<C, T, F>(
    candidates: Vec<C>,
    describe: impl Fn(&C) -> String,
    mut try_init: F,
) -> Result<T>
where
    F: FnMut(C) -> Result<T>,
{
    let mut last_err = None;
    for candidate in candidates {
        let label = describe(&candidate);
        match try_init(candidate) {
            Ok(value) => return Ok(value),
            Err(err) => {
                warn!(
                    render_node = %label,
                    error = %format!("{err:#}"),
                    "Hardware DMA-BUF candidate failed EGL/GLES initialization; trying next candidate."
                );
                last_err = Some(err);
            },
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("No hardware DRM render node candidates available.")))
}

/// Builds a per-surface `zwp_linux_dmabuf_feedback_v1` that places Vulkan-
/// importable `Fourcc::Nv12` modifiers in a top preference tranche above the
/// default fallback table (`20.7.A`).
#[cfg(feature = "vulkan")]
pub(crate) fn build_nv12_preference_feedback(
    main_device: libc::dev_t,
    supported_formats: &FormatSet,
    nv12_modifiers: &[Modifier],
) -> Option<DmabufFeedback> {
    if nv12_modifiers.is_empty() {
        return None;
    }
    let nv12_formats: Vec<Format> = nv12_modifiers
        .iter()
        .map(|&modifier| Format {
            code: Fourcc::Nv12,
            modifier,
        })
        .collect();
    DmabufFeedbackBuilder::new(main_device, supported_formats.clone())
        .add_preference_tranche(main_device, TrancheFlags::Sampling, nv12_formats, 3..=6)
        .build()
        .ok()
}

/// Active Linux DMA-BUF + explicit DRM syncobj + worker-thread GLES/Vulkan
/// readback backend owned by [`WprsServerState`].
#[cfg(feature = "dmabuf")]
pub(crate) struct DmabufBackend {
    pub(crate) render_node_path: PathBuf,
    pub(crate) main_device: libc::dev_t,
    pub(crate) dmabuf_global: DmabufGlobal,
    pub(crate) hardware_default_feedback: DmabufFeedback,
    pub(crate) supported_formats: FormatSet,
    pub(crate) drm_syncobj_state: Option<WprsSyncobjState>,
    #[cfg(feature = "vulkan")]
    vulkan_active: VulkanBackendActiveFlag,
    #[cfg(feature = "vulkan")]
    hw_video_encode_codecs: Vec<(VideoCodec, HwVideoEncodeLimits)>,
    #[cfg(feature = "vulkan")]
    nv12_video_feedback: Option<DmabufFeedback>,
    readback_recycler: ReadbackBufferRecycler,
    worker: DmabufReadbackWorker,
}

#[cfg(feature = "dmabuf")]
impl DmabufBackend {
    fn init_hardware(
        explicit_render_node: Option<&Path>,
        mode: DmabufMode,
        dh: &DisplayHandle,
        lh: &LoopHandle<'static, WprsServerState>,
        dmabuf_state: &mut DmabufState,
    ) -> Result<Self> {
        let candidates = select_hardware_render_node_candidates(explicit_render_node)?;
        let (done_tx, done_rx) = calloop_channel::channel::<DmabufReadbackDone>();
        let readback_recycler = ReadbackBufferRecycler::new();
        let (selected, worker, init_info) = init_from_candidates(
            candidates,
            |c| c.path.display().to_string(),
            |candidate| {
                let main_device = candidate.drm_node.dev_id();
                let (worker, init_info) = DmabufReadbackWorker::spawn(
                    candidate.egl_device,
                    main_device,
                    mode,
                    done_tx.clone(),
                    readback_recycler.clone(),
                )?;
                Ok((
                    (candidate.path, candidate.drm_node, candidate.drm_device_fd),
                    worker,
                    init_info,
                ))
            },
        )?;
        let (render_node_path, drm_node, drm_device_fd) = selected;
        let supported_formats = init_info.formats;

        let main_device = drm_node.dev_id();
        let hardware_default_feedback =
            DmabufFeedbackBuilder::new(main_device, supported_formats.clone())
                .build()
                .context(loc!(), "Failed to build default zwp_linux_dmabuf feedback.")?;
        let dmabuf_global = dmabuf_state
            .create_global_with_default_feedback::<WprsServerState>(dh, &hardware_default_feedback);

        let drm_syncobj_state = if supports_syncobj_eventfd(&drm_device_fd) {
            Some(WprsSyncobjState::new_hardware::<WprsServerState>(
                dh,
                drm_device_fd,
            ))
        } else {
            info!(
                render_node = ?render_node_path,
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

        #[cfg(feature = "vulkan")]
        let vulkan_active = init_info.vulkan_active;
        #[cfg(feature = "vulkan")]
        let hw_video_encode_codecs = init_info.vulkan_video_encode_codecs;
        #[cfg(feature = "vulkan")]
        let nv12_video_feedback = if vulkan_active.is_active() && !hw_video_encode_codecs.is_empty()
        {
            build_nv12_preference_feedback(
                main_device,
                &supported_formats,
                &init_info.vulkan_nv12_modifiers,
            )
        } else {
            None
        };
        #[cfg(feature = "vulkan")]
        let vulkan_video_summary = if hw_video_encode_codecs.is_empty() {
            "disabled".to_string()
        } else {
            hw_video_encode_codecs
                .iter()
                .map(|(codec, _)| codec.as_str())
                .collect::<Vec<_>>()
                .join(",")
        };

        #[cfg(feature = "vulkan")]
        info!(
            render_node = ?render_node_path,
            formats = supported_formats.iter().count(),
            explicit_sync = drm_syncobj_state.is_some(),
            vulkan_compute = init_info.vulkan_device_name.as_deref().unwrap_or("disabled"),
            vulkan_staging_cached = init_info.vulkan_staging_cached,
            vulkan_high_priority = init_info.vulkan_high_priority,
            vulkan_video_high_priority = init_info.vulkan_video_high_priority,
            vulkan_video_encode = %vulkan_video_summary,
            vulkan_nv12_modifiers = init_info.vulkan_nv12_modifiers.len(),
            "Initialized Linux DMA-BUF readback backend."
        );
        #[cfg(not(feature = "vulkan"))]
        info!(
            render_node = ?render_node_path,
            formats = supported_formats.iter().count(),
            explicit_sync = drm_syncobj_state.is_some(),
            "Initialized Linux DMA-BUF GLES readback backend."
        );

        Ok(Self {
            render_node_path,
            main_device,
            dmabuf_global,
            hardware_default_feedback,
            supported_formats,
            drm_syncobj_state,
            #[cfg(feature = "vulkan")]
            vulkan_active,
            #[cfg(feature = "vulkan")]
            hw_video_encode_codecs,
            #[cfg(feature = "vulkan")]
            nv12_video_feedback,
            readback_recycler,
            worker,
        })
    }

    #[inline]
    pub(crate) fn vulkan_active(&self) -> bool {
        #[cfg(feature = "vulkan")]
        {
            self.vulkan_active.is_active()
        }
        #[cfg(not(feature = "vulkan"))]
        {
            false
        }
    }

    #[cfg(feature = "vulkan")]
    #[inline]
    pub(crate) fn should_wait_available_for_gpu(
        &self,
        local_passthrough_eligible: bool,
        format_supported: bool,
    ) -> bool {
        self.vulkan_active
            .should_wait_available_for_gpu(local_passthrough_eligible, format_supported)
    }

    #[cfg(feature = "vulkan")]
    #[inline]
    pub(crate) fn hw_video_encode_codecs(&self) -> &[(VideoCodec, HwVideoEncodeLimits)] {
        &self.hw_video_encode_codecs
    }

    #[cfg(feature = "vulkan")]
    #[inline]
    pub(crate) fn nv12_video_feedback(&self) -> Option<&DmabufFeedback> {
        self.nv12_video_feedback.as_ref()
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn notify_video_session_dropped(&self, surface_id: WlSurfaceId) {
        if self.vulkan_active.is_active() && !self.hw_video_encode_codecs.is_empty() {
            self.worker
                .send_control(DmabufWorkerCommand::DropVideoSession(surface_id));
        }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn enqueue_vulkan_shadow_region_readback(
        &self,
        job_id: u64,
        surface_id: WlSurfaceId,
        generation: u64,
        metadata: BufferMetadata,
        region: PendingVideoRefresh,
    ) -> Result<()> {
        if !self.vulkan_active.is_active() {
            bail!("Vulkan compute backend is not active for VRAM shadow region readback.");
        }
        self.worker
            .cmd_tx
            .as_ref()
            .context(loc!(), "wprsd-gl-readback channel is closed.")?
            .send(DmabufWorkerCommand::ReadbackShadowRegion {
                job_id,
                surface_id,
                generation,
                metadata,
                region,
            })
            .map_err(|_| anyhow!("wprsd-gl-readback worker thread stopped unexpectedly."))
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn notify_surface_destroyed(&self, surface_id: WlSurfaceId) {
        if self.vulkan_active.is_active() {
            self.worker
                .send_control(DmabufWorkerCommand::DestroySurface(surface_id));
        }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn notify_buffer_destroyed(&self, weak: WeakDmabuf) {
        if self.vulkan_active.is_active() {
            self.worker
                .send_control(DmabufWorkerCommand::DestroyBuffer(weak));
        }
    }

    pub(crate) fn recycle_readback_buffer(&self, buf: Vec<u8>, now: Instant) {
        self.readback_recycler.put(buf, now);
    }

    pub(crate) fn clear_recycled_readback_buffer(&self) -> bool {
        self.readback_recycler.clear()
    }

    pub(crate) fn drop_recycled_readback_buffer_if_idle(
        &self,
        now: Instant,
        idle_timeout: Duration,
    ) -> bool {
        self.readback_recycler.drop_if_idle(now, idle_timeout)
    }

    /// Initializes hardware DMA-BUF support according to `config`.
    ///
    /// - `DmabufMode::Off`: returns `Ok(None)` without probing `/dev/dri`,
    ///   `libEGL.so.1`, or `libvulkan.so.1`.
    /// - `DmabufMode::Auto`: probes hardware DRM render nodes (preferring
    ///   Vulkan compute when compiled with `vulkan`, skipping `MESA_VENUS`,
    ///   else GLES); logs one clear message and returns `Ok(None)` if
    ///   unavailable (never fails startup).
    /// - `DmabufMode::On`: requires hardware DMA-BUF (auto Vulkan/GLES) and
    ///   returns an actionable `Err` if unavailable.
    /// - `DmabufMode::Gles`: requires hardware DMA-BUF with EGL/GLES only
    ///   (never loads `libvulkan.so.1`).
    /// - `DmabufMode::Vulkan`: requires hardware DMA-BUF with Vulkan 1.2+
    ///   compute (fails if compiled without `vulkan` or no Vulkan GPU exists).
    pub(crate) fn init(
        config: &DmabufConfig,
        dh: &DisplayHandle,
        lh: &LoopHandle<'static, WprsServerState>,
        dmabuf_state: &mut DmabufState,
    ) -> Result<Option<Self>> {
        if config.mode == DmabufMode::Off {
            return Ok(None);
        }
        #[cfg(not(feature = "vulkan"))]
        if config.mode == DmabufMode::Vulkan {
            bail!(
                "--dmabuf=vulkan requires wprsd compiled with the `vulkan` Cargo feature (rebuild with `--features vulkan` or pass `--dmabuf=gles`)."
            );
        }

        match Self::init_hardware(
            config.drm_render_node.as_deref(),
            config.mode,
            dh,
            lh,
            dmabuf_state,
        ) {
            Ok(backend) => Ok(Some(backend)),
            Err(err) => match config.mode {
                DmabufMode::Off => unreachable!(),
                DmabufMode::On | DmabufMode::Gles | DmabufMode::Vulkan => {
                    Err(err).with_context(loc!(), || {
                        format!(
                            "Failed to initialize required hardware DMA-BUF backend (--dmabuf={}).",
                            config.mode
                        )
                    })
                },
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

    #[cfg(feature = "vulkan")]
    pub(crate) fn enqueue_vulkan_shadow_readback(
        &self,
        job_id: u64,
        surface_id: WlSurfaceId,
        generation: u64,
        metadata: BufferMetadata,
    ) -> Result<()> {
        if !self.vulkan_active.is_active() {
            bail!("Vulkan compute backend is not active for VRAM shadow readback.");
        }
        self.worker
            .cmd_tx
            .as_ref()
            .context(loc!(), "wprsd-gl-readback channel is closed.")?
            .send(DmabufWorkerCommand::ReadbackShadow {
                job_id,
                surface_id,
                generation,
                metadata,
            })
            .map_err(|_| anyhow!("wprsd-gl-readback worker thread stopped unexpectedly."))
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn enqueue_vulkan_shadow_rects_readback(
        &self,
        job_id: u64,
        surface_id: WlSurfaceId,
        generation: u64,
        metadata: BufferMetadata,
        rects: Vec<DmabufReadRect>,
    ) -> Result<()> {
        if !self.vulkan_active.is_active() {
            bail!("Vulkan compute backend is not active for VRAM shadow rect readback.");
        }
        self.worker
            .cmd_tx
            .as_ref()
            .context(loc!(), "wprsd-gl-readback channel is closed.")?
            .send(DmabufWorkerCommand::ReadbackShadowRects {
                job_id,
                surface_id,
                generation,
                metadata,
                rects,
            })
            .map_err(|_| anyhow!("wprsd-gl-readback worker thread stopped unexpectedly."))
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn update_vulkan_tile_cache_mirror(&self, deltas: Vec<VramCacheDelta>) {
        if !self.vulkan_active.is_active() || deltas.is_empty() {
            return;
        }
        self.worker
            .send_control(DmabufWorkerCommand::UpdateTileCacheMirror { deltas });
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn reset_vulkan_tile_cache_mirror(&self, new_key: GpuTileHashKey, enabled: bool) {
        if !self.vulkan_active.is_active() {
            return;
        }
        self.worker
            .send_control(DmabufWorkerCommand::ResetTileCacheMirror { new_key, enabled });
    }
}

#[cfg(kani)]
#[path = "dmabuf_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "dmabuf_tests.rs"]
mod tests;

#[cfg(test)]
#[cfg(loom)]
#[path = "dmabuf_loom.rs"]
mod loom_tests;
