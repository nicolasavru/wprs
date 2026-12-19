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

//! Hybrid-GPU PCI bus ID resolution for DMA-BUF forwarding checks and DRM
//! master drop helpers.

use std::fmt;
use std::fs;
use std::fs::File;
use std::fs::OpenOptions;
use std::io;
use std::os::fd::AsRawFd;
use std::os::fd::BorrowedFd;
use std::os::unix::fs::MetadataExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;

use nix::errno::Errno;
use nix::ioctl_none;
use nix::ioctl_write_ptr;
use nix::sys::stat;

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;

/// `DRM_FORMAT_MOD_LINEAR` from `<drm/drm_fourcc.h>`.
pub const DRM_FORMAT_MOD_LINEAR: u64 = 0;

/// `DRM_FORMAT_MOD_INVALID` (`fourcc_mod_code(NONE, DRM_FORMAT_RESERVED)`).
pub const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

/// `struct drm_auth` from `<drm/drm.h>`.
#[repr(C)]
struct DrmAuth {
    magic: u32,
}

const _: () = assert!(size_of::<DrmAuth>() == 4);

ioctl_write_ptr!(drm_ioctl_auth_magic, b'd', 0x11, DrmAuth);
ioctl_none!(drm_ioctl_drop_master, b'd', 0x1f);

/// Normalized lowercase PCI domain:bus:device.function address (for example `0000:01:00.0`).
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PciBusId(String);

impl PciBusId {
    /// Returns the normalized PCI address string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PciBusId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn is_hex_digits(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parses a PCI bus ID (`DDDD:BB:DD.F` or 5-digit domain `DDDDD:BB:DD.F`) from
/// a `/sys/dev/char/<maj>:<min>/device` symlink target such as
/// `"../../../0000:01:00.0"` or `".../pci0000:00/0000:00:01.0/0000:01:00.0"`.
pub fn parse_pci_bus_id_from_sysfs_target(target: &str) -> Option<PciBusId> {
    let trimmed = target.trim_end_matches('/');
    let leaf = trimmed.rsplit('/').next()?;
    let (domain_bus, dev_fn) = leaf.rsplit_once(':')?;
    let (domain, bus) = domain_bus.split_once(':')?;
    let (dev, func) = dev_fn.split_once('.')?;

    let valid_domain =
        (domain.len() == 4 || domain.len() == 5) && domain.bytes().all(|b| b.is_ascii_hexdigit());
    if valid_domain && is_hex_digits(bus, 2) && is_hex_digits(dev, 2) && is_hex_digits(func, 1) {
        Some(PciBusId(leaf.to_ascii_lowercase()))
    } else {
        None
    }
}

/// Returns the sysfs device symlink path `/sys/dev/char/<maj>:<min>/device` for `dev`.
pub fn sysfs_char_device_path(dev: u64) -> PathBuf {
    let maj = stat::major(dev);
    let min = stat::minor(dev);
    PathBuf::from(format!("/sys/dev/char/{maj}:{min}/device"))
}

/// Resolves the PCI bus ID backing DRM character device `dev` via sysfs.
pub fn pci_bus_id_for_dev(dev: u64) -> Option<PciBusId> {
    if dev == 0 {
        return None;
    }
    let link = fs::read_link(sysfs_char_device_path(dev)).ok()?;
    let target = link.to_str()?;
    parse_pci_bus_id_from_sysfs_target(target)
}

/// Returns whether a DMA-BUF with `modifier` captured on `capture_bus_id` may
/// be forwarded zero-copy to `host_bus_id`.
///
/// Linear buffers (`DRM_FORMAT_MOD_LINEAR`) and explicit opt-in
/// (`allow_cross_gpu == true`) are always allowed. Tiled or implicit-modifier
/// buffers require matching known PCI bus IDs so hybrid-GPU laptops fall back
/// to linear/SHM instead of importing incompatible cross-vendor tiling.
pub fn can_forward_dmabuf(
    capture_bus_id: Option<&PciBusId>,
    host_bus_id: Option<&PciBusId>,
    modifier: u64,
    allow_cross_gpu: bool,
) -> bool {
    if allow_cross_gpu || modifier == DRM_FORMAT_MOD_LINEAR {
        return true;
    }
    match (capture_bus_id, host_bus_id) {
        (Some(capture), Some(host)) => capture == host,
        _ => false,
    }
}

/// Resolves `capture_dev` and `host_dev` to PCI bus IDs (short-circuiting
/// identical non-zero `dev_t` values for non-PCI render nodes) and applies
/// [`can_forward_dmabuf`].
pub fn can_forward_dmabuf_for_devices(
    capture_dev: Option<u64>,
    host_dev: Option<u64>,
    modifier: u64,
    allow_cross_gpu: bool,
) -> bool {
    if allow_cross_gpu || modifier == DRM_FORMAT_MOD_LINEAR {
        return true;
    }
    if let (Some(c), Some(h)) = (capture_dev, host_dev)
        && c != 0
        && c == h
    {
        return true;
    }
    let capture_bus = capture_dev.and_then(pci_bus_id_for_dev);
    let host_bus = host_dev.and_then(pci_bus_id_for_dev);
    can_forward_dmabuf(
        capture_bus.as_ref(),
        host_bus.as_ref(),
        modifier,
        allow_cross_gpu,
    )
}

/// Probes whether `fd` (an open `/dev/dri/card*` descriptor) holds DRM master
/// via `DRM_IOCTL_AUTH_MAGIC(0)` and drops it via `DRM_IOCTL_DROP_MASTER` if so,
/// returning `Ok(true)` when master was held and dropped.
///
/// Linux checks `DRM_MASTER` before validating the magic value, returning
/// `EACCES` when the caller is not master and `EINVAL` (or `0`) when it is.
pub fn drop_drm_master_if_held(fd: BorrowedFd<'_>) -> io::Result<bool> {
    let raw = fd.as_raw_fd();
    let probe = DrmAuth { magic: 0 };
    // SAFETY:
    // `raw` is a live open file descriptor borrowed for the duration of this
    // call (`BorrowedFd`). `probe` is an initialized `DrmAuth` matching the
    // kernel `DRM_IOCTL_AUTH_MAGIC` (`_IOW('d', 0x11, struct drm_auth)`) ABI,
    // and the kernel reads only `size_of::<DrmAuth>()` bytes during the ioctl.
    let auth_res = unsafe { drm_ioctl_auth_magic(raw, &raw const probe) };
    let is_master = match auth_res {
        Ok(_) => true,
        Err(Errno::EINVAL) => true,
        Err(Errno::EACCES | Errno::ENOTTY | Errno::EOPNOTSUPP | Errno::ENOSYS) => false,
        Err(other) => return Err(io::Error::from_raw_os_error(other as i32)),
    };
    if !is_master {
        return Ok(false);
    }
    // SAFETY:
    // `raw` is a live open file descriptor borrowed for the duration of this
    // call, and `DRM_IOCTL_DROP_MASTER` (`_IO('d', 0x1f)`) takes no pointer.
    match unsafe { drm_ioctl_drop_master(raw) } {
        Ok(_) => Ok(true),
        Err(Errno::EACCES | Errno::EINVAL) => Ok(false),
        Err(other) => Err(io::Error::from_raw_os_error(other as i32)),
    }
}

/// Opens a DRM render node matching `preferred_dev` (or the first accessible
/// `/dev/dri/renderD*` node when `preferred_dev` is `None` or unmatched).
pub fn open_drm_render_node(preferred_dev: Option<u64>) -> io::Result<File> {
    let entries = fs::read_dir("/dev/dri")?;
    let mut candidates: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("renderD"))
        })
        .collect();
    candidates.sort();

    if let Some(target_dev) = preferred_dev.filter(|&d| d != 0) {
        let target_bus = pci_bus_id_for_dev(target_dev);
        for path in &candidates {
            let Ok(meta) = fs::metadata(path) else {
                continue;
            };
            let rdev = meta.rdev();
            let same_bus = target_bus
                .as_ref()
                .is_some_and(|bus| pci_bus_id_for_dev(rdev).as_ref() == Some(bus));
            if (rdev == target_dev || same_bus)
                && let Ok(file) = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(nix::libc::O_CLOEXEC)
                    .open(path)
            {
                return Ok(file);
            }
        }
    }

    let mut last_err = io::Error::new(
        io::ErrorKind::NotFound,
        "No DRM render node found under /dev/dri.",
    );
    for path in candidates {
        match OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(nix::libc::O_CLOEXEC)
            .open(&path)
        {
            Ok(file) => return Ok(file),
            Err(err) => last_err = err,
        }
    }
    Err(last_err)
}
