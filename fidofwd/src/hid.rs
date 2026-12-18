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

//! Local FIDO HID device discovery, strict `0xF1D0` filtering, `fidofwd-*`
//! self-loopback guard, report-ID framing, and testable HID traits.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::ffi::CString;
use std::fs;
use std::io;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use hidapi::HidApi;
use hidapi::HidDevice;
use tracing::debug;

use crate::protocol::HID_REPORT_LEN;
use crate::uhid::UNIQ_PREFIX;
use crate::uhid::is_valid_hidraw_name;
use crate::uhid::parse_uevent_hid_uniq;

#[cfg(test)]
#[path = "hid_tests.rs"]
mod tests;

/// FIDO Alliance HID Usage Page (`0xF1D0`).
pub const FIDO_USAGE_PAGE: u16 = 0xF1D0;

/// FIDO U2F / CTAPHID Authenticator Device Usage (`0x01`).
pub const FIDO_USAGE: u16 = 0x01;

/// Metadata for a discovered local HID device.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct HidDeviceMetadata {
    /// OS device path (e.g. `"/dev/hidraw3"`).
    pub path: String,
    /// USB vendor ID.
    pub vendor_id: u16,
    /// USB product ID.
    pub product_id: u16,
    /// HID report descriptor usage page.
    pub usage_page: u16,
    /// HID report descriptor usage (`0` when unpopulated by backend).
    pub usage: u16,
    /// Optional product description string.
    pub product_string: Option<String>,
    /// Optional serial string reported by hidapi.
    pub serial_number: Option<String>,
    /// Optional `HID_UNIQ` value read directly from sysfs uevent.
    pub sysfs_uniq: Option<String>,
}

/// Handle to an opened local physical FIDO HID security key.
pub trait HidDeviceHandle: Send + 'static {
    /// Writes a 64-byte CTAPHID packet to the local security key.
    fn write_report(&mut self, report: &[u8; HID_REPORT_LEN]) -> io::Result<()>;

    /// Reads one 64-byte CTAPHID packet from the local security key, waiting up
    /// to `timeout`. Returns `Ok(None)` on timeout and `Err` on disconnect/I/O
    /// failure.
    fn read_report(&mut self, timeout: Duration) -> io::Result<Option<[u8; HID_REPORT_LEN]>>;

    /// Metadata describing this opened device.
    fn metadata(&self) -> &HidDeviceMetadata;
}

/// Discovery and open backend for local physical FIDO security keys.
pub trait HidBackend: Send + 'static {
    /// Concrete opened device handle type.
    type Device: HidDeviceHandle;

    /// Re-enumerates local HID devices and returns eligible physical FIDO keys
    /// (filtering strictly to `usage_page == 0xF1D0`, skipping `fidofwd-*`
    /// self-loopback virtual devices, and honoring optional `device_path_filter`).
    fn enumerate_fido_devices(
        &mut self,
        device_path_filter: Option<&str>,
    ) -> Result<Vec<HidDeviceMetadata>>;

    /// Opens a physical FIDO device previously returned by
    /// [`Self::enumerate_fido_devices`].
    fn open_device(&mut self, metadata: &HidDeviceMetadata) -> Result<Self::Device>;
}

/// Returns `true` when `(usage_page, usage)` identifies a FIDO CTAPHID device
/// (`usage_page == 0xF1D0` and `usage == 0x01` when populated).
#[inline]
pub const fn is_fido_hid_device(usage_page: u16, usage: u16) -> bool {
    usage_page == FIDO_USAGE_PAGE && (usage == 0 || usage == FIDO_USAGE)
}

/// Returns `true` if either `serial_number` or sysfs `HID_UNIQ` carries the
/// `fidofwd-` virtual device prefix, preventing self-loopback when `fidofwd`
/// and `fidofwdd` run on the same host.
pub fn is_fidofwd_virtual_device(serial_number: Option<&str>, sysfs_uniq: Option<&str>) -> bool {
    serial_number.is_some_and(|s| s.starts_with(UNIQ_PREFIX))
        || sysfs_uniq.is_some_and(|s| s.starts_with(UNIQ_PREFIX))
}

/// Reads `HID_UNIQ` from `<sysfs_hidraw_dir>/<hidrawN>/device/uevent` for a
/// `/dev/hidrawN` path.
pub fn read_sysfs_hid_uniq(sysfs_hidraw_dir: &Path, device_path: &str) -> Option<String> {
    let file_name = Path::new(device_path).file_name()?.to_str()?;
    if !is_valid_hidraw_name(file_name) {
        return None;
    }
    let uevent_path = sysfs_hidraw_dir
        .join(file_name)
        .join("device")
        .join("uevent");
    let content = fs::read_to_string(uevent_path).ok()?;
    parse_uevent_hid_uniq(&content).map(str::to_string)
}

/// Filters candidate HID metadata down to eligible, deduplicated physical FIDO
/// keys matching `device_path_filter`.
pub fn filter_fido_devices(
    candidates: impl IntoIterator<Item = HidDeviceMetadata>,
    device_path_filter: Option<&str>,
) -> Vec<HidDeviceMetadata> {
    let mut seen_paths = HashSet::new();
    let mut selected = Vec::new();
    for dev in candidates {
        if !is_fido_hid_device(dev.usage_page, dev.usage) {
            continue;
        }
        if is_fidofwd_virtual_device(dev.serial_number.as_deref(), dev.sysfs_uniq.as_deref()) {
            debug!(
                path = %dev.path,
                serial = ?dev.serial_number,
                sysfs_uniq = ?dev.sysfs_uniq,
                "Skipping fidofwd virtual device to prevent self-loopback.",
            );
            continue;
        }
        if let Some(filter) = device_path_filter
            && dev.path != filter
        {
            continue;
        }
        if seen_paths.insert(dev.path.clone()) {
            selected.push(dev);
        }
    }
    selected
}

/// Prepends the mandatory leading `0x00` HID report-ID byte required by
/// `hidapi::HidDevice::write`.
pub fn format_hid_write_report(report: &[u8; HID_REPORT_LEN]) -> [u8; HID_REPORT_LEN + 1] {
    let mut buf = [0u8; HID_REPORT_LEN + 1];
    buf[1..].copy_from_slice(report);
    buf
}

/// Normalizes a raw buffer returned by `hidapi::HidDevice::read_timeout` into a
/// 64-byte CTAPHID packet, stripping a leading `0x00` report-ID byte when 65
/// bytes are returned.
pub fn parse_hid_read_report(raw: &[u8]) -> Option<[u8; HID_REPORT_LEN]> {
    if raw.len() == HID_REPORT_LEN {
        let mut out = [0u8; HID_REPORT_LEN];
        out.copy_from_slice(raw);
        Some(out)
    } else if raw.len() == HID_REPORT_LEN + 1 && raw[0] == 0x00 {
        let mut out = [0u8; HID_REPORT_LEN];
        out.copy_from_slice(&raw[1..]);
        Some(out)
    } else {
        None
    }
}

/// Live `hidapi` opened device handle.
pub struct HidApiDevice {
    device: HidDevice,
    metadata: HidDeviceMetadata,
}

impl HidDeviceHandle for HidApiDevice {
    fn write_report(&mut self, report: &[u8; HID_REPORT_LEN]) -> io::Result<()> {
        let wire = format_hid_write_report(report);
        let written = self
            .device
            .write(&wire)
            .map_err(|err| io::Error::other(format!("HID write failed: {err}")))?;
        if written < HID_REPORT_LEN {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                format!("Short HID write: wrote {written} bytes."),
            ));
        }
        Ok(())
    }

    fn read_report(&mut self, timeout: Duration) -> io::Result<Option<[u8; HID_REPORT_LEN]>> {
        let timeout_ms = timeout.as_millis().min(i32::MAX as u128) as i32;
        let mut buf = [0u8; HID_REPORT_LEN + 1];
        let n = self
            .device
            .read_timeout(&mut buf, timeout_ms)
            .map_err(|err| io::Error::other(format!("HID read failed: {err}")))?;
        if n == 0 {
            return Ok(None);
        }
        match parse_hid_read_report(&buf[..n]) {
            Some(pkt) => Ok(Some(pkt)),
            None => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unexpected HID report length {n}."),
            )),
        }
    }

    fn metadata(&self) -> &HidDeviceMetadata {
        &self.metadata
    }
}

/// Live `hidapi` backend (using pure-Rust `linux-native-basic-udev` on Linux).
pub struct HidApiBackend {
    api: HidApi,
    sysfs_hidraw_dir: PathBuf,
}

impl HidApiBackend {
    /// Initializes a live [`HidApiBackend`].
    pub fn try_new() -> Result<Self> {
        let api = HidApi::new().context("Failed to initialize hidapi context.")?;
        Ok(Self {
            api,
            sysfs_hidraw_dir: PathBuf::from("/sys/class/hidraw"),
        })
    }
}

impl HidBackend for HidApiBackend {
    type Device = HidApiDevice;

    fn enumerate_fido_devices(
        &mut self,
        device_path_filter: Option<&str>,
    ) -> Result<Vec<HidDeviceMetadata>> {
        self.api
            .refresh_devices()
            .context("Failed to refresh HID device list.")?;
        let candidates = self.api.device_list().filter_map(|info| {
            let path = info.path().to_str().ok()?.to_string();
            let sysfs_uniq = read_sysfs_hid_uniq(&self.sysfs_hidraw_dir, &path);
            Some(HidDeviceMetadata {
                path,
                vendor_id: info.vendor_id(),
                product_id: info.product_id(),
                usage_page: info.usage_page(),
                usage: info.usage(),
                product_string: info.product_string().map(str::to_string),
                serial_number: info.serial_number().map(str::to_string),
                sysfs_uniq,
            })
        });
        Ok(filter_fido_devices(candidates, device_path_filter))
    }

    fn open_device(&mut self, metadata: &HidDeviceMetadata) -> Result<Self::Device> {
        let c_path = CString::new(metadata.path.as_str()).with_context(|| {
            format!("HID device path {:?} contains interior NUL.", metadata.path)
        })?;
        let device = self
            .api
            .open_path(c_path.as_c_str())
            .with_context(|| format!("Failed to open HID device {}.", metadata.path))?;
        Ok(HidApiDevice {
            device,
            metadata: metadata.clone(),
        })
    }
}
