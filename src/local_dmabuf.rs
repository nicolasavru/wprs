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

//! Same-kernel `SCM_RIGHTS` zero-copy `dmabuf` and `wp_linux_drm_syncobj_v1`
//! passthrough framing, cache planning, and `wprsc` host proxy management.
//!
//! Shares the single per-session `SOCK_SEQPACKET` descriptor side-channel
//! established during handshake with [`crate::local_shm`] using distinct
//! datagram kinds (`FD_MSG_KIND_LOCAL_DMABUF_BUFFER = 2` and
//! `FD_MSG_KIND_LOCAL_DMABUF_TIMELINE = 3`).

use std::collections::HashMap;
use std::collections::HashSet;
use std::hash::Hash;
use std::os::fd::AsFd;
#[cfg(target_os = "linux")]
use std::os::fd::BorrowedFd;
use std::os::fd::OwnedFd;
use std::sync::Arc;

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
#[cfg(target_os = "linux")]
use nix::libc;
#[cfg(target_os = "linux")]
use nix::sys::stat;
#[cfg(target_os = "linux")]
use nix::unistd;
#[cfg(target_os = "linux")]
use nix::unistd::Whence;
use smithay::backend::allocator::Format;
use smithay::backend::allocator::Fourcc;
use smithay::backend::allocator::Modifier;
use smithay_client_toolkit::dmabuf::DmabufFeedback;
use smithay_client_toolkit::dmabuf::DmabufFormat;
use smithay_client_toolkit::reexports::client::Connection;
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
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1::TrancheFlags as ClientTrancheFlags;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;

use crate::client::WprsClientState;
pub use crate::local_shm::LocalFdChannel;
use crate::prelude::*;
use crate::serialization::Event;
use crate::serialization::SendType;
use crate::serialization::SerializerWriter;
use crate::serialization::geometry::Size;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::LocalDmabufFormat;
use crate::serialization::wayland::LocalDmabufHostCaps;
use crate::serialization::wayland::LocalDmabufSurfaceFeedback;
use crate::serialization::wayland::LocalDmabufTranche;
use crate::serialization::wayland::MAX_LOCAL_DMABUF_FORMATS;
use crate::serialization::wayland::MAX_LOCAL_DMABUF_TRANCHES;
use crate::serialization::wayland::WlSurfaceId;

#[cfg(test)]
#[path = "local_dmabuf_tests.rs"]
mod tests;

/// Side-channel datagram kind for a cached multi-plane `dmabuf` buffer.
pub const FD_MSG_KIND_LOCAL_DMABUF_BUFFER: u32 = 2;

/// Side-channel datagram kind for a cached `wp_linux_drm_syncobj_v1` timeline.
pub const FD_MSG_KIND_LOCAL_DMABUF_TIMELINE: u32 = 3;

/// Maximum number of `dmabuf` planes carried in a single `SCM_RIGHTS` datagram.
pub const MAX_LOCAL_DMABUF_PLANES: usize = 4;

/// Fixed 72-byte big-endian header for `FD_MSG_KIND_LOCAL_DMABUF_BUFFER`.
pub const FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN: usize = 72;

/// Fixed 12-byte big-endian header for `FD_MSG_KIND_LOCAL_DMABUF_TIMELINE`.
pub const FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN: usize = 12;

/// Maximum number of cached same-kernel `dmabuf` buffers per session.
pub const MAX_LOCAL_DMABUF_BUFFERS: usize = 512;

/// Maximum number of cached same-kernel DRM syncobj timelines per session.
pub const MAX_LOCAL_DMABUF_TIMELINES: usize = 256;

/// Allowed `zwp_linux_buffer_params_v1::Flags` bits accepted for DMA-BUF
/// imports and local passthrough (`Y_INVERT` only; rejects `INTERLACED`,
/// `BOTTOM_FIRST`, and unknown bits).
pub const ALLOWED_LOCAL_DMABUF_FLAGS: u32 = zwp_linux_buffer_params_v1::Flags::YInvert.bits();

/// Validates raw `zwp_linux_buffer_params_v1` flags, rejecting unsupported
/// `INTERLACED` / `BOTTOM_FIRST` flags and unknown bits.
pub fn validate_dmabuf_flags(raw_flags: u32) -> Result<()> {
    let disallowed = raw_flags & !ALLOWED_LOCAL_DMABUF_FLAGS;
    if disallowed != 0 {
        bail!(
            "Unsupported dmabuf flags 0x{raw_flags:x} (only Y_INVERT 0x{:x} is supported).",
            ALLOWED_LOCAL_DMABUF_FLAGS
        );
    }
    Ok(())
}

/// Validates plane count and minimum plane-0 stride for well-known linear
/// DRM pixel formats so malformed client DMA-BUFs cannot trigger fatal host
/// `create_immed` protocol errors.
pub fn validate_dmabuf_linear_plane_layout(
    fourcc: Fourcc,
    modifier: Modifier,
    width: i32,
    num_planes: usize,
    plane0_stride: u32,
) -> Result<()> {
    if modifier != Modifier::Linear {
        return Ok(());
    }
    let width_u32 =
        u32::try_from(width).with_context(loc!(), || format!("Invalid dmabuf width {width}."))?;
    match fourcc {
        Fourcc::Argb8888
        | Fourcc::Xrgb8888
        | Fourcc::Abgr8888
        | Fourcc::Xbgr8888
        | Fourcc::Argb2101010
        | Fourcc::Xrgb2101010
        | Fourcc::Abgr2101010
        | Fourcc::Xbgr2101010 => {
            if num_planes != 1 {
                bail!("Linear 32-bit format {fourcc:?} requires 1 plane (got {num_planes}).");
            }
            let min_stride = width_u32
                .checked_mul(4)
                .context(loc!(), "Linear 32-bit stride overflow.")?;
            if plane0_stride < min_stride {
                bail!(
                    "Linear 32-bit format {fourcc:?} plane 0 stride {plane0_stride} < minimum {min_stride}."
                );
            }
        },
        Fourcc::Abgr16161616f | Fourcc::Xbgr16161616f => {
            if num_planes != 1 {
                bail!("Linear 64-bit format {fourcc:?} requires 1 plane (got {num_planes}).");
            }
            let min_stride = width_u32
                .checked_mul(8)
                .context(loc!(), "Linear 64-bit stride overflow.")?;
            if plane0_stride < min_stride {
                bail!(
                    "Linear 64-bit format {fourcc:?} plane 0 stride {plane0_stride} < minimum {min_stride}."
                );
            }
        },
        Fourcc::Nv12 => {
            if num_planes != 2 {
                bail!("Linear semi-planar format {fourcc:?} requires 2 planes (got {num_planes}).");
            }
            if plane0_stride < width_u32 {
                bail!(
                    "Linear semi-planar format {fourcc:?} plane 0 stride {plane0_stride} < minimum {width_u32}."
                );
            }
        },
        Fourcc::P010 => {
            if num_planes != 2 {
                bail!("Linear semi-planar format {fourcc:?} requires 2 planes (got {num_planes}).");
            }
            let min_stride = width_u32
                .checked_mul(2)
                .context(loc!(), "Linear P010 stride overflow.")?;
            if plane0_stride < min_stride {
                bail!(
                    "Linear semi-planar format {fourcc:?} plane 0 stride {plane0_stride} < minimum {min_stride}."
                );
            }
        },
        _ => {},
    }
    Ok(())
}

/// Validates a Linux DMA-BUF plane file descriptor's type and backing byte
/// size (`fstat`, with `lseek(SEEK_END)` fallback for anonymous inodes whose
/// `st_size` is reported as 0) against `offset`, `stride`, and `height`.
#[cfg(target_os = "linux")]
pub(crate) fn validate_dmabuf_plane_fd(
    fd: BorrowedFd<'_>,
    plane_idx: usize,
    offset: u32,
    stride: u32,
    height: u32,
    is_linear: bool,
) -> Result<()> {
    let st = stat::fstat(fd).with_context(loc!(), || {
        format!("fstat failed for dmabuf plane {plane_idx} fd.")
    })?;
    let file_type = st.st_mode & libc::S_IFMT;
    if matches!(
        file_type,
        libc::S_IFDIR | libc::S_IFIFO | libc::S_IFSOCK | libc::S_IFCHR | libc::S_IFBLK
    ) {
        bail!("Invalid dmabuf plane {plane_idx} fd file type 0o{file_type:o}.");
    }
    let size = if st.st_size > 0 {
        st.st_size as u64
    } else {
        match unistd::lseek(fd, 0, Whence::SeekEnd) {
            Ok(end) if end >= 0 => {
                let _ = unistd::lseek(fd, 0, Whence::SeekSet);
                end as u64
            },
            _ => {
                bail!("dmabuf plane {plane_idx} fd is not seekable and reports no backing size.");
            },
        }
    };
    if size == 0 {
        bail!("dmabuf plane {plane_idx} backing fd has 0 bytes.");
    }
    let off_u64 = u64::from(offset);
    let stride_u64 = u64::from(stride);
    if off_u64 >= size {
        bail!("dmabuf plane {plane_idx} offset {offset} >= backing size {size}.");
    }
    let min_row_end = off_u64
        .checked_add(stride_u64)
        .context(loc!(), "dmabuf plane offset + stride overflow.")?;
    if min_row_end > size {
        bail!("dmabuf plane {plane_idx} offset + stride ({min_row_end}) > backing size {size}.");
    }
    if plane_idx == 0 && is_linear {
        let linear_end = stride_u64
            .checked_mul(u64::from(height))
            .and_then(|bytes| bytes.checked_add(off_u64))
            .context(loc!(), "dmabuf plane 0 linear byte size overflow.")?;
        if linear_end > size {
            bail!("Linear dmabuf plane 0 end ({linear_end}) > backing size {size}.");
        }
    }
    Ok(())
}

/// Fixed binary metadata header sent alongside `1..=4` `SCM_RIGHTS` plane fds
/// over the shared `SOCK_SEQPACKET` descriptor side-channel.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct LocalDmabufBufferHeader {
    pub local_buf_id: u64,
    pub width: i32,
    pub height: i32,
    pub fourcc: u32,
    pub modifier: u64,
    pub flags: u32,
    pub num_planes: u32,
    pub offsets: [u32; MAX_LOCAL_DMABUF_PLANES],
    pub strides: [u32; MAX_LOCAL_DMABUF_PLANES],
}

impl LocalDmabufBufferHeader {
    /// Validates all bounds, flags, plane counts, linear strides, and
    /// `BufferMetadata`-style non-overflow invariants before sending or after
    /// decoding.
    pub fn validate(&self) -> Result<()> {
        if self.local_buf_id == 0 {
            bail!("Invalid local dmabuf local_buf_id 0.");
        }
        if self.width <= 0 || self.height <= 0 {
            bail!(
                "Invalid local dmabuf dimensions: {}x{}.",
                self.width,
                self.height
            );
        }
        if self.fourcc == 0 {
            bail!("Invalid local dmabuf fourcc 0.");
        }
        validate_dmabuf_flags(self.flags)?;
        if self.num_planes == 0 || self.num_planes > MAX_LOCAL_DMABUF_PLANES as u32 {
            bail!(
                "Invalid local dmabuf num_planes {}: expected 1..={MAX_LOCAL_DMABUF_PLANES}.",
                self.num_planes
            );
        }
        let rgba_stride = self
            .width
            .checked_mul(4)
            .context(loc!(), "Local dmabuf width * 4 overflow.")?;
        BufferMetadata {
            width: self.width,
            height: self.height,
            stride: rgba_stride,
            format: BufferFormat::Argb8888,
        }
        .validate()
        .location(loc!())?;

        let height_u32 = self.height as u32;
        let active_planes = self.num_planes as usize;
        for i in 0..active_planes {
            if self.strides[i] == 0 {
                bail!("Invalid local dmabuf plane {i} stride 0.");
            }
            self.strides[i]
                .checked_mul(height_u32)
                .and_then(|bytes| bytes.checked_add(self.offsets[i]))
                .with_context(loc!(), || {
                    format!(
                        "Local dmabuf plane {i} size overflow (offset={}, stride={}, height={}).",
                        self.offsets[i], self.strides[i], height_u32,
                    )
                })?;
        }
        if let Ok(fourcc) = Fourcc::try_from(self.fourcc) {
            validate_dmabuf_linear_plane_layout(
                fourcc,
                Modifier::from(self.modifier),
                self.width,
                active_planes,
                self.strides[0],
            )?;
        }
        for i in active_planes..MAX_LOCAL_DMABUF_PLANES {
            if self.offsets[i] != 0 || self.strides[i] != 0 {
                bail!(
                    "Unused local dmabuf plane {i} must have zero offset/stride (got offset={}, stride={}).",
                    self.offsets[i],
                    self.strides[i],
                );
            }
        }
        Ok(())
    }
}

/// Encodes a [`LocalDmabufBufferHeader`] into its 72-byte big-endian
/// `SOCK_SEQPACKET` wire representation.
pub fn encode_local_dmabuf_buffer_header(
    header: &LocalDmabufBufferHeader,
) -> [u8; FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN] {
    let mut buf = [0u8; FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN];
    buf[0..4].copy_from_slice(&FD_MSG_KIND_LOCAL_DMABUF_BUFFER.to_be_bytes());
    buf[4..12].copy_from_slice(&header.local_buf_id.to_be_bytes());
    buf[12..16].copy_from_slice(&header.width.to_be_bytes());
    buf[16..20].copy_from_slice(&header.height.to_be_bytes());
    buf[20..24].copy_from_slice(&header.fourcc.to_be_bytes());
    buf[24..32].copy_from_slice(&header.modifier.to_be_bytes());
    buf[32..36].copy_from_slice(&header.flags.to_be_bytes());
    buf[36..40].copy_from_slice(&header.num_planes.to_be_bytes());
    for (i, offset) in header.offsets.iter().enumerate() {
        let start = 40 + i * 4;
        buf[start..start + 4].copy_from_slice(&offset.to_be_bytes());
    }
    for (i, stride) in header.strides.iter().enumerate() {
        let start = 56 + i * 4;
        buf[start..start + 4].copy_from_slice(&stride.to_be_bytes());
    }
    buf
}

/// Decodes and validates a 72-byte big-endian `FD_MSG_KIND_LOCAL_DMABUF_BUFFER`
/// header.
pub fn decode_local_dmabuf_buffer_header(
    buf: &[u8; FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN],
) -> Result<LocalDmabufBufferHeader> {
    let kind = u32::from_be_bytes(buf[0..4].try_into().unwrap());
    if kind != FD_MSG_KIND_LOCAL_DMABUF_BUFFER {
        bail!(
            "Unexpected local dmabuf buffer header kind {kind}: expected {FD_MSG_KIND_LOCAL_DMABUF_BUFFER}."
        );
    }
    let mut offsets = [0u32; MAX_LOCAL_DMABUF_PLANES];
    let mut strides = [0u32; MAX_LOCAL_DMABUF_PLANES];
    for i in 0..MAX_LOCAL_DMABUF_PLANES {
        let off_start = 40 + i * 4;
        offsets[i] = u32::from_be_bytes(buf[off_start..off_start + 4].try_into().unwrap());
        let str_start = 56 + i * 4;
        strides[i] = u32::from_be_bytes(buf[str_start..str_start + 4].try_into().unwrap());
    }
    let header = LocalDmabufBufferHeader {
        local_buf_id: u64::from_be_bytes(buf[4..12].try_into().unwrap()),
        width: i32::from_be_bytes(buf[12..16].try_into().unwrap()),
        height: i32::from_be_bytes(buf[16..20].try_into().unwrap()),
        fourcc: u32::from_be_bytes(buf[20..24].try_into().unwrap()),
        modifier: u64::from_be_bytes(buf[24..32].try_into().unwrap()),
        flags: u32::from_be_bytes(buf[32..36].try_into().unwrap()),
        num_planes: u32::from_be_bytes(buf[36..40].try_into().unwrap()),
        offsets,
        strides,
    };
    header.validate().location(loc!())?;
    Ok(header)
}

/// Encodes a 12-byte big-endian `FD_MSG_KIND_LOCAL_DMABUF_TIMELINE` header.
#[inline]
pub fn encode_local_dmabuf_timeline_header(
    timeline_id: u64,
) -> [u8; FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN] {
    let mut buf = [0u8; FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN];
    buf[0..4].copy_from_slice(&FD_MSG_KIND_LOCAL_DMABUF_TIMELINE.to_be_bytes());
    buf[4..12].copy_from_slice(&timeline_id.to_be_bytes());
    buf
}

/// Decodes and validates a 12-byte big-endian
/// `FD_MSG_KIND_LOCAL_DMABUF_TIMELINE` header, returning `timeline_id`.
#[inline]
pub fn decode_local_dmabuf_timeline_header(
    buf: &[u8; FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN],
) -> Result<u64> {
    let kind = u32::from_be_bytes(buf[0..4].try_into().unwrap());
    if kind != FD_MSG_KIND_LOCAL_DMABUF_TIMELINE {
        bail!(
            "Unexpected local dmabuf timeline header kind {kind}: expected {FD_MSG_KIND_LOCAL_DMABUF_TIMELINE}."
        );
    }
    let timeline_id = u64::from_be_bytes(buf[4..12].try_into().unwrap());
    if timeline_id == 0 {
        bail!("Invalid local dmabuf timeline_id 0 in side-channel header.");
    }
    Ok(timeline_id)
}

/// Sanitized host `zwp_linux_dmabuf_feedback_v1` preference tranche preserving
/// target DRM device and `SCANOUT` flag.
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

/// Sanitizes wire [`LocalDmabufTranche`] entries, preserving tranche order,
/// `target_device`, and `scanout` flags while bounding counts and filtering
/// invalid `Fourcc`s.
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
    let mut remaining_budget = MAX_LOCAL_DMABUF_FORMATS;

    for raw in raw_tranches.iter().take(MAX_LOCAL_DMABUF_TRANCHES) {
        if remaining_budget == 0 {
            break;
        }
        let mut tranche_formats = Vec::new();
        let mut tranche_seen = HashSet::new();
        for entry in &raw.formats {
            if remaining_budget == 0 {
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
            if tranche_seen.insert(fmt) {
                tranche_formats.push(fmt);
                remaining_budget -= 1;
                if all_format_set.insert(fmt) {
                    all_formats.push(fmt);
                }
            }
        }
        if !tranche_formats.is_empty() {
            let target_device = if raw.target_device != 0 {
                raw.target_device
            } else {
                fallback_device.unwrap_or(0)
            };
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

fn collect_dmabuf_feedback_tranches(
    feedback: &DmabufFeedback,
) -> (Option<u64>, Vec<LocalDmabufTranche>, Vec<LocalDmabufFormat>) {
    let table = feedback.format_table();
    let raw_dev = feedback.main_device();
    let main_device = (raw_dev != 0).then_some(raw_dev);
    let mut tranches = Vec::new();
    let mut formats = Vec::new();
    let mut seen_union = HashSet::new();
    let mut remaining_tranche_formats = MAX_LOCAL_DMABUF_FORMATS;

    for tranche in feedback.tranches().iter().take(MAX_LOCAL_DMABUF_TRANCHES) {
        if remaining_tranche_formats == 0 {
            break;
        }
        let scanout = matches!(
            tranche.flags,
            WEnum::Value(flags) if flags.contains(ClientTrancheFlags::Scanout)
        );
        let target_device = if tranche.device != 0 {
            tranche.device
        } else {
            raw_dev
        };
        let mut tranche_formats = Vec::new();
        let mut seen_in_tranche = HashSet::new();
        for &idx in &tranche.formats {
            if remaining_tranche_formats == 0 {
                break;
            }
            let Some(entry) = table.get(usize::from(idx)) else {
                continue;
            };
            let wire = LocalDmabufFormat {
                fourcc: entry.format,
                modifier: entry.modifier,
            };
            if wire.fourcc != 0 && seen_in_tranche.insert(wire) {
                tranche_formats.push(wire);
                remaining_tranche_formats -= 1;
                if formats.len() < MAX_LOCAL_DMABUF_FORMATS && seen_union.insert(wire) {
                    formats.push(wire);
                }
            }
        }
        if !tranche_formats.is_empty() {
            tranches.push(LocalDmabufTranche {
                target_device,
                scanout,
                formats: tranche_formats,
            });
        }
    }

    if formats.is_empty() {
        for entry in table {
            if formats.len() >= MAX_LOCAL_DMABUF_FORMATS {
                break;
            }
            let wire = LocalDmabufFormat {
                fourcc: entry.format,
                modifier: entry.modifier,
            };
            if wire.fourcc != 0 && seen_union.insert(wire) {
                formats.push(wire);
            }
        }
    }

    (main_device, tranches, formats)
}

/// Collects deduplicated, capped [`LocalDmabufHostCaps`] from a host
/// `zwp_linux_dmabuf_feedback_v1` update (v4/v5) preserving per-tranche
/// `target_device`, `SCANOUT` flags, and preference order.
pub fn host_caps_from_dmabuf_feedback(
    feedback: &DmabufFeedback,
    supports_explicit_sync: bool,
) -> LocalDmabufHostCaps {
    let (main_device, tranches, formats) = collect_dmabuf_feedback_tranches(feedback);
    LocalDmabufHostCaps {
        main_device,
        formats,
        tranches,
        supports_explicit_sync,
    }
}

/// Collects a per-surface [`LocalDmabufSurfaceFeedback`] update from a host
/// surface's `zwp_linux_dmabuf_feedback_v1` callback.
pub fn surface_feedback_from_dmabuf_feedback(
    surface_id: WlSurfaceId,
    feedback: &DmabufFeedback,
) -> LocalDmabufSurfaceFeedback {
    let (main_device, tranches, _) = collect_dmabuf_feedback_tranches(feedback);
    LocalDmabufSurfaceFeedback {
        surface_id,
        main_device,
        tranches,
    }
}

/// Collects deduplicated, capped [`LocalDmabufHostCaps`] from host
/// `zwp_linux_dmabuf_v1` v3 `modifier` events.
pub fn host_caps_from_v3_modifiers(
    modifiers: &[DmabufFormat],
    supports_explicit_sync: bool,
) -> LocalDmabufHostCaps {
    let mut formats = Vec::with_capacity(modifiers.len().min(MAX_LOCAL_DMABUF_FORMATS));
    let mut seen = HashSet::with_capacity(modifiers.len().min(MAX_LOCAL_DMABUF_FORMATS));
    for entry in modifiers {
        if formats.len() >= MAX_LOCAL_DMABUF_FORMATS {
            break;
        }
        let wire = LocalDmabufFormat {
            fourcc: entry.format,
            modifier: entry.modifier,
        };
        if wire.fourcc != 0 && seen.insert(wire) {
            formats.push(wire);
        }
    }
    LocalDmabufHostCaps {
        main_device: None,
        formats,
        tranches: Vec::new(),
        supports_explicit_sync,
    }
}

#[derive(Debug, Clone, Copy)]
struct CacheEntry {
    id: u64,
    last_used: u64,
}

/// Bounded LRU ID cache assigning monotonically increasing non-zero `u64` wire
/// IDs to local-passthrough buffers (`MAX_LOCAL_DMABUF_BUFFERS`) and timelines
/// (`MAX_LOCAL_DMABUF_TIMELINES`).
#[derive(Debug)]
pub struct LocalDmabufIdCache<K> {
    max_entries: usize,
    next_id: u64,
    clock: u64,
    entries: HashMap<K, CacheEntry>,
}

impl<K: Eq + Hash> LocalDmabufIdCache<K> {
    /// Creates a new cache with capacity `max_entries` (must be `>= 1`).
    pub fn new(max_entries: usize) -> Self {
        assert!(
            max_entries >= 1,
            "LocalDmabufIdCache capacity must be >= 1."
        );
        Self {
            max_entries,
            next_id: 1,
            clock: 0,
            entries: HashMap::new(),
        }
    }

    /// Returns the number of currently cached entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether the cache is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Allocates the next non-zero monotonic wire ID without mutating the map.
    #[inline]
    pub fn allocate_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("LocalDmabufIdCache monotonic u64 ID exhausted");
        id
    }

    /// Looks up `key`, refreshing its LRU timestamp on hit.
    pub fn lookup_and_touch(&mut self, key: &K) -> Option<u64> {
        let entry = self.entries.get_mut(key)?;
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        Some(entry.id)
    }

    /// Inserts `(key, id)` into the cache, evicting the least-recently-used
    /// entry (excluding `protected_key`, if provided) when at capacity.
    ///
    /// Returns the evicted wire ID, if any.
    pub fn insert_with_id(&mut self, key: K, id: u64, protected_key: Option<&K>) -> Option<u64>
    where
        K: Clone,
    {
        assert!(id != 0, "LocalDmabufIdCache IDs must be non-zero.");
        let mut evicted_id = None;
        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            let victim = self
                .entries
                .iter()
                .filter(|(k, _)| protected_key.is_none_or(|protected| *k != protected))
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, entry)| (k.clone(), entry.id));
            if let Some((victim_key, victim_id)) = victim {
                self.entries.remove(&victim_key);
                evicted_id = Some(victim_id);
            }
        }
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(
            key,
            CacheEntry {
                id,
                last_used: self.clock,
            },
        );
        evicted_id
    }

    /// Removes `key` from the cache, returning its wire ID if present.
    pub fn remove(&mut self, key: &K) -> Option<u64> {
        self.entries.remove(key).map(|entry| entry.id)
    }

    /// Clears all entries while preserving the monotonic `next_id` counter.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Lock-free `ObjectData` attached to each cached host `dmabuf` `wl_buffer`
/// imported via `zwp_linux_buffer_params_v1.create_immed`.
///
/// Mirrors [`crate::local_shm::LocalShmBufferData`]'s deadlock-free invariant:
/// `ObjectData::event` and `Drop` never acquire any mutex or call back into
/// `wayland-backend`. Unlike one-shot `LocalShmBufferData`, cached `dmabuf`
/// swapchain buffers stay alive across frames and are destroyed explicitly by
/// [`HostDmabufBuffer::drop`] on `Request::LocalDmabufDestroyBuffer`, LRU
/// eviction, disconnect, or shutdown.
#[derive(Debug)]
pub(crate) struct LocalDmabufBufferData {
    local_buf_id: u64,
    pending_commit_tx: Sender<(u64, bool)>,
    pending_commit_rx: Receiver<(u64, bool)>,
    writer: SerializerWriter<Event>,
}

impl LocalDmabufBufferData {
    pub(crate) fn new(local_buf_id: u64, writer: SerializerWriter<Event>) -> Self {
        let (pending_commit_tx, pending_commit_rx) = crossbeam_channel::unbounded();
        Self {
            local_buf_id,
            pending_commit_tx,
            pending_commit_rx,
            writer,
        }
    }

    /// Records that `commit_seq` was attached to a host `wl_surface` so the
    /// matching `wl_buffer.release` event relays it back to `wprsd`.
    ///
    /// `release_sync_abandoned` is `true` when the original commit carried an
    /// explicit syncobj release point that could not be forwarded to the host
    /// compositor (for example, after dynamic host syncobj removal or dead
    /// timeline), instructing `wprsd` to signal the release point once the host
    /// releases the buffer.
    pub(crate) fn record_commit(&self, commit_seq: u64, release_sync_abandoned: bool) {
        let _ = self
            .pending_commit_tx
            .send((commit_seq, release_sync_abandoned));
    }

    /// Handles a host `wl_buffer.release` event by popping the oldest queued
    /// `(commit_seq, release_sync_abandoned)` and relaying
    /// [`Event::LocalDmabufBufferReleased`].
    pub(crate) fn handle_release(&self) {
        if let Ok((commit_seq, release_sync_abandoned)) = self.pending_commit_rx.try_recv() {
            self.send_released(commit_seq, release_sync_abandoned);
        } else {
            debug!(
                local_buf_id = self.local_buf_id,
                "Ignoring unexpected wl_buffer.release on uncommitted LocalDmabuf buffer.",
            );
        }
    }

    /// Directly emits [`Event::LocalDmabufBufferReleased`] for a commit that
    /// was superseded or dropped before ever being attached to a host surface.
    pub(crate) fn send_released(&self, commit_seq: u64, release_sync_abandoned: bool) {
        self.writer
            .send(SendType::Object(Event::LocalDmabufBufferReleased {
                local_buf_id: self.local_buf_id,
                commit_seq,
                release_sync_abandoned,
            }));
    }
}

impl ObjectData for LocalDmabufBufferData {
    fn event(
        self: Arc<Self>,
        _handle: &Backend,
        msg: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData>> {
        assert!(
            same_interface(msg.sender_id.interface(), wl_buffer::WlBuffer::interface()),
            "LocalDmabufBufferData received event for non-wl_buffer interface.",
        );
        assert_eq!(msg.opcode, 0, "Unexpected wl_buffer event opcode.");
        self.handle_release();
        None
    }

    fn destroyed(&self, _: ObjectId) {}
}

/// Owned host `wl_buffer` created via `zwp_linux_buffer_params_v1.create_immed`
/// and cached in [`LocalDmabufClientState`] for zero-copy frame reuse.
#[derive(Debug)]
pub(crate) struct HostDmabufBuffer {
    buffer: wl_buffer::WlBuffer,
    data: Arc<LocalDmabufBufferData>,
}

impl HostDmabufBuffer {
    pub(crate) fn wl_buffer(&self) -> &wl_buffer::WlBuffer {
        &self.buffer
    }

    pub(crate) fn data(&self) -> &Arc<LocalDmabufBufferData> {
        &self.data
    }
}

impl Drop for HostDmabufBuffer {
    fn drop(&mut self) {
        self.buffer.destroy();
    }
}

/// Marker user data for the direct `zwp_linux_dmabuf_v1` global handle used to
/// construct `zwp_linux_buffer_params_v1` with custom lock-free
/// [`LocalDmabufBufferData`] `ObjectData`.
// TODO: Use `smithay_client_toolkit::dmabuf::DmabufParams` directly once SCTK
// exposes custom `ObjectData` for `create_immed` `wl_buffer` release callbacks.
#[derive(Debug, Copy, Clone)]
pub(crate) struct HostDmabufParamsFactoryData;

/// Marker user data for `zwp_linux_buffer_params_v1` created by
/// [`HostDmabufParamsFactory`].
#[derive(Debug, Copy, Clone)]
pub(crate) struct HostDmabufParamsData {
    pub(crate) local_buf_id: u64,
}

/// RAII wrapper around a bound host `zwp_linux_dmabuf_v1` proxy used to create
/// `zwp_linux_buffer_params_v1` objects for `create_immed` with custom
/// lock-free [`LocalDmabufBufferData`].
#[derive(Debug)]
pub(crate) struct HostDmabufParamsFactory(ZwpLinuxDmabufV1);

impl HostDmabufParamsFactory {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        globals
            .bind::<ZwpLinuxDmabufV1, _, _>(qh, 3..=5, HostDmabufParamsFactoryData)
            .ok()
            .map(Self)
    }

    pub(crate) fn create_params(
        &self,
        local_buf_id: u64,
        qh: &QueueHandle<WprsClientState>,
    ) -> zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1 {
        self.0
            .create_params(qh, HostDmabufParamsData { local_buf_id })
    }
}

impl Drop for HostDmabufParamsFactory {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// RAII wrapper around the host `zwp_linux_dmabuf_feedback_v1` default feedback
/// proxy so `destroy()` runs strictly before `WaylandGlobals` / registry drop.
#[derive(Debug)]
pub(crate) struct HostDmabufDefaultFeedback(ZwpLinuxDmabufFeedbackV1);

impl HostDmabufDefaultFeedback {
    pub(crate) fn new(feedback: ZwpLinuxDmabufFeedbackV1) -> Self {
        Self(feedback)
    }

    pub(crate) fn proxy(&self) -> &ZwpLinuxDmabufFeedbackV1 {
        &self.0
    }
}

impl Drop for HostDmabufDefaultFeedback {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// RAII wrapper around a per-surface host `zwp_linux_dmabuf_feedback_v1` proxy
/// that sends `destroy()` strictly before the associated `wl_surface.destroy()`.
#[derive(Debug)]
pub(crate) struct HostDmabufSurfaceFeedback(ZwpLinuxDmabufFeedbackV1);

impl HostDmabufSurfaceFeedback {
    pub(crate) fn new(feedback: ZwpLinuxDmabufFeedbackV1) -> Self {
        Self(feedback)
    }

    pub(crate) fn proxy(&self) -> &ZwpLinuxDmabufFeedbackV1 {
        &self.0
    }
}

impl Drop for HostDmabufSurfaceFeedback {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Marker `wl_callback` user data used when binding a v3 `zwp_linux_dmabuf_v1`
/// host global so `wprsc` waits for all initial `modifier` events to arrive
/// before advertising [`LocalDmabufHostCaps`] to `wprsd`.
#[derive(Debug, Copy, Clone)]
pub(crate) struct DmabufV3SyncData;

/// RAII wrapper around a host `wp_linux_drm_syncobj_surface_v1` proxy that
/// sends `destroy` on drop.
///
/// Must always be dropped strictly before the associated `wl_surface` is
/// destroyed and strictly before [`HostSyncobjManager`] is dropped.
#[derive(Debug)]
pub(crate) struct HostSyncobjSurface(WpLinuxDrmSyncobjSurfaceV1);

impl HostSyncobjSurface {
    pub(crate) fn set_acquire_point(&self, timeline: &WpLinuxDrmSyncobjTimelineV1, point: u64) {
        self.0
            .set_acquire_point(timeline, (point >> 32) as u32, point as u32);
    }

    pub(crate) fn set_release_point(&self, timeline: &WpLinuxDrmSyncobjTimelineV1, point: u64) {
        self.0
            .set_release_point(timeline, (point >> 32) as u32, point as u32);
    }
}

impl Drop for HostSyncobjSurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// RAII wrapper around a host `wp_linux_drm_syncobj_timeline_v1` proxy that
/// sends `destroy` on drop.
#[derive(Debug)]
pub(crate) struct HostSyncobjTimeline(WpLinuxDrmSyncobjTimelineV1);

impl HostSyncobjTimeline {
    pub(crate) fn proxy(&self) -> &WpLinuxDrmSyncobjTimelineV1 {
        &self.0
    }
}

impl Drop for HostSyncobjTimeline {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Bound host `wp_linux_drm_syncobj_manager_v1` (v1) global with RAII
/// `destroy()` on drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostSyncobjManager {
    global_name: u32,
    manager: WpLinuxDrmSyncobjManagerV1,
}

impl HostSyncobjManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == WpLinuxDrmSyncobjManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            debug!("wp_linux_drm_syncobj_manager_v1 is not available on host compositor.");
            return None;
        };
        match globals.bind::<WpLinuxDrmSyncobjManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("Failed to bind host wp_linux_drm_syncobj_manager_v1: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<WpLinuxDrmSyncobjManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime wp_linux_drm_syncobj_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_surface(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostSyncobjSurface {
        HostSyncobjSurface(self.manager.get_surface(surface, qh, ()))
    }

    pub(crate) fn import_timeline(
        &self,
        fd: &OwnedFd,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostSyncobjTimeline {
        HostSyncobjTimeline(self.manager.import_timeline(fd.as_fd(), qh, ()))
    }
}

impl Drop for HostSyncobjManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostSyncobjManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == WpLinuxDrmSyncobjManagerV1::interface().name {
            data.on_syncobj_manager_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == WpLinuxDrmSyncobjManagerV1::interface().name {
            data.on_syncobj_manager_global_removed(name);
        }
    }
}

/// Pending zero-copy `dmabuf` attachment staged on a `RemoteSurface` until
/// `draw_buffer_impl` commits it to the host `wl_surface`.
///
/// Ownership of `wl_buffer.destroy()` stays strictly in
/// [`LocalDmabufClientState`]. If a staged dirty commit is dropped or
/// overwritten before ever being attached to the host `wl_surface`, `Drop`
/// immediately emits [`Event::LocalDmabufBufferReleased`] so `wprsd` never
/// leaves the remote app's `WlBuffer` pinned.
#[derive(Debug)]
pub(crate) struct LocalDmabufSurfaceBuffer {
    pub(crate) buffer: wl_buffer::WlBuffer,
    pub(crate) buffer_data: Arc<LocalDmabufBufferData>,
    pub(crate) commit_seq: u64,
    pub(crate) size: Size<i32>,
    pub(crate) acquire_sync: Option<(WpLinuxDrmSyncobjTimelineV1, u64)>,
    pub(crate) release_sync: Option<(WpLinuxDrmSyncobjTimelineV1, u64)>,
    /// `true` when the originating `LocalDmabufCommit` carried an explicit
    /// `release_sync` point that the remote app is waiting on.
    pub(crate) had_release_sync: bool,
    pub(crate) dirty: bool,
}

impl LocalDmabufSurfaceBuffer {
    /// Disarms `Drop` without sending `LocalDmabufBufferReleased` (used on
    /// disconnect where `wprsd` already released every held buffer and signaled
    /// every held explicit-sync release point).
    pub(crate) fn disarm_for_disconnect(&mut self) {
        self.dirty = false;
    }
}

impl Drop for LocalDmabufSurfaceBuffer {
    fn drop(&mut self) {
        if self.dirty {
            self.dirty = false;
            self.buffer_data
                .send_released(self.commit_seq, self.had_release_sync);
        }
    }
}

#[derive(Debug)]
struct CachedHostBuffer {
    buf: HostDmabufBuffer,
    last_used: u64,
}

#[derive(Debug)]
struct CachedHostTimeline {
    timeline: HostSyncobjTimeline,
    last_used: u64,
}

/// Client-side cache of host `dmabuf` `wl_buffer` and
/// `wp_linux_drm_syncobj_timeline_v1` objects imported over the shared
/// `SOCK_SEQPACKET` `SCM_RIGHTS` descriptor side-channel.
#[derive(Debug, Default)]
pub(crate) struct LocalDmabufClientState {
    clock: u64,
    buffers: HashMap<u64, CachedHostBuffer>,
    timelines: HashMap<u64, CachedHostTimeline>,
}

impl LocalDmabufClientState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Destroys all cached host `wl_buffer` and `wp_linux_drm_syncobj_timeline_v1`
    /// proxies cleanly.
    pub(crate) fn clear(&mut self) {
        self.buffers.clear();
        self.timelines.clear();
    }

    /// Destroys only cached host `wp_linux_drm_syncobj_timeline_v1` proxies
    /// (e.g. if the host removes `wp_linux_drm_syncobj_manager_v1`).
    pub(crate) fn clear_timelines(&mut self) {
        self.timelines.clear();
    }

    pub(crate) fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    pub(crate) fn timeline_count(&self) -> usize {
        self.timelines.len()
    }

    /// Imports a `dmabuf` received over the `SOCK_SEQPACKET` side-channel into
    /// the host compositor via `zwp_linux_buffer_params_v1.create_immed`.
    pub(crate) fn import_buffer(
        &mut self,
        header: LocalDmabufBufferHeader,
        plane_fds: Vec<OwnedFd>,
        dmabuf_factory: Option<&HostDmabufParamsFactory>,
        format_advertised: bool,
        qh: &QueueHandle<WprsClientState>,
        writer: SerializerWriter<Event>,
    ) {
        if let Err(err) = header.validate() {
            warn!(?err, "Rejecting invalid local dmabuf side-channel header.");
            return;
        }
        let Some(validated_flags) = zwp_linux_buffer_params_v1::Flags::from_bits(header.flags)
        else {
            warn!(
                local_buf_id = header.local_buf_id,
                flags = header.flags,
                "Rejecting local dmabuf side-channel header with unknown flags."
            );
            return;
        };
        if !format_advertised {
            warn!(
                local_buf_id = header.local_buf_id,
                fourcc = header.fourcc,
                modifier = header.modifier,
                "Rejecting local dmabuf import for unadvertised host format/modifier."
            );
            return;
        }
        let num_planes = header.num_planes as usize;
        if plane_fds.len() != num_planes {
            warn!(
                local_buf_id = header.local_buf_id,
                got = plane_fds.len(),
                expected = num_planes,
                "Rejecting local dmabuf side-channel message with mismatched plane fd count.",
            );
            return;
        }
        #[cfg(target_os = "linux")]
        {
            let is_linear = Modifier::from(header.modifier) == Modifier::Linear;
            let height_u32 = header.height as u32;
            for (idx, fd) in plane_fds.iter().enumerate() {
                if let Err(err) = validate_dmabuf_plane_fd(
                    fd.as_fd(),
                    idx,
                    header.offsets[idx],
                    header.strides[idx],
                    height_u32,
                    is_linear,
                ) {
                    warn!(
                        local_buf_id = header.local_buf_id,
                        plane = idx,
                        ?err,
                        "Rejecting local dmabuf import with invalid plane fd."
                    );
                    return;
                }
            }
        }
        let Some(factory) = dmabuf_factory else {
            warn!(
                local_buf_id = header.local_buf_id,
                "Ignoring local dmabuf import: host zwp_linux_dmabuf_v1 unavailable.",
            );
            return;
        };
        let raw_params = factory.create_params(header.local_buf_id, qh);
        let modifier_hi = (header.modifier >> 32) as u32;
        let modifier_lo = header.modifier as u32;
        for (idx, fd) in plane_fds.iter().enumerate() {
            raw_params.add(
                fd.as_fd(),
                idx as u32,
                header.offsets[idx],
                header.strides[idx],
                modifier_hi,
                modifier_lo,
            );
        }
        let data = Arc::new(LocalDmabufBufferData::new(header.local_buf_id, writer));
        let buffer: wl_buffer::WlBuffer = match raw_params.send_constructor(
            zwp_linux_buffer_params_v1::Request::CreateImmed {
                width: header.width,
                height: header.height,
                format: header.fourcc,
                flags: WEnum::Value(validated_flags),
            },
            Arc::clone(&data) as Arc<dyn ObjectData>,
        ) {
            Ok(buffer) => buffer,
            Err(err) => {
                raw_params.destroy();
                warn!(
                    local_buf_id = header.local_buf_id,
                    ?err,
                    "Failed issuing zwp_linux_buffer_params_v1.create_immed on host compositor.",
                );
                return;
            },
        };
        raw_params.destroy();

        if !self.buffers.contains_key(&header.local_buf_id)
            && self.buffers.len() >= MAX_LOCAL_DMABUF_BUFFERS
            && let Some(victim_id) = self
                .buffers
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(&id, _)| id)
        {
            self.buffers.remove(&victim_id);
        }
        self.clock = self.clock.wrapping_add(1);
        self.buffers.insert(
            header.local_buf_id,
            CachedHostBuffer {
                buf: HostDmabufBuffer { buffer, data },
                last_used: self.clock,
            },
        );
    }

    /// Imports a DRM syncobj timeline fd received over the `SOCK_SEQPACKET`
    /// side-channel into the host compositor.
    pub(crate) fn import_timeline(
        &mut self,
        timeline_id: u64,
        fd: OwnedFd,
        syncobj_manager: Option<&HostSyncobjManager>,
        qh: &QueueHandle<WprsClientState>,
    ) {
        if timeline_id == 0 {
            warn!("Rejecting local dmabuf timeline import with timeline_id 0.");
            return;
        }
        let Some(manager) = syncobj_manager else {
            debug!(
                timeline_id,
                "Ignoring local dmabuf timeline import: host wp_linux_drm_syncobj_manager_v1 unavailable.",
            );
            return;
        };
        let timeline = manager.import_timeline(&fd, qh);
        if !self.timelines.contains_key(&timeline_id)
            && self.timelines.len() >= MAX_LOCAL_DMABUF_TIMELINES
            && let Some(victim_id) = self
                .timelines
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(&id, _)| id)
        {
            self.timelines.remove(&victim_id);
        }
        self.clock = self.clock.wrapping_add(1);
        self.timelines.insert(
            timeline_id,
            CachedHostTimeline {
                timeline,
                last_used: self.clock,
            },
        );
    }

    /// Looks up a cached host `dmabuf` buffer, refreshing its LRU timestamp.
    pub(crate) fn get_buffer(
        &mut self,
        local_buf_id: u64,
    ) -> Option<(wl_buffer::WlBuffer, Arc<LocalDmabufBufferData>)> {
        let entry = self.buffers.get_mut(&local_buf_id)?;
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        Some((entry.buf.wl_buffer().clone(), Arc::clone(entry.buf.data())))
    }

    /// Looks up a cached host syncobj timeline proxy, refreshing its LRU
    /// timestamp.
    pub(crate) fn get_timeline(&mut self, timeline_id: u64) -> Option<WpLinuxDrmSyncobjTimelineV1> {
        let entry = self.timelines.get_mut(&timeline_id)?;
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        Some(entry.timeline.proxy().clone())
    }

    /// Destroys a cached host `wl_buffer` on `Request::LocalDmabufDestroyBuffer`.
    pub(crate) fn destroy_buffer(&mut self, local_buf_id: u64) {
        self.buffers.remove(&local_buf_id);
    }

    /// Destroys a cached host syncobj timeline on
    /// `Request::LocalDmabufDestroyTimeline`.
    pub(crate) fn destroy_timeline(&mut self, timeline_id: u64) {
        self.timelines.remove(&timeline_id);
    }
}
