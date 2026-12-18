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

//! Hardcoded FIDO-only Linux UHID wire codec and device creation, safe
//! `/dev/hidrawN` discovery and ownership assignment, and testable UHID
//! session traits.

#![forbid(unsafe_code)]

use std::fs;
use std::fs::File;
use std::io;
use std::io::Read;
#[cfg(target_os = "linux")]
use std::io::Write;
use std::mem::align_of;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::fcntl::OFlag;
use nix::sys::stat::Mode;
use nix::sys::stat::SFlag;
use nix::unistd::Gid;
use nix::unistd::Uid;
#[cfg(target_os = "linux")]
use tracing::debug;
#[cfg(target_os = "linux")]
use tracing::warn;

use crate::protocol::HID_REPORT_LEN;
use crate::protocol::sanitize_product_label;
use crate::systemd::remove_posix_acl_access;

#[cfg(test)]
#[path = "uhid_tests.rs"]
mod tests;

/// Standard 34-byte FIDO Alliance CTAPHID report descriptor (`Usage Page 0xF1D0`,
/// `Usage 0x01`, 64-byte unnumbered IN and OUT reports).
///
/// `fidofwdd` ALWAYS uses this descriptor and never accepts one from a client.
pub const FIDO_HID_REPORT_DESCRIPTOR: [u8; 34] = [
    0x06, 0xD0, 0xF1, // Usage Page (FIDO Alliance: 0xF1D0)
    0x09, 0x01, //       Usage (U2F HID Authenticator Device: 0x01)
    0xA1, 0x01, //       Collection (Application)
    0x09, 0x20, //         Usage (Input Report Data: 0x20)
    0x15, 0x00, //         Logical Minimum (0)
    0x26, 0xFF, 0x00, //   Logical Maximum (255)
    0x75, 0x08, //         Report Size (8)
    0x95, 0x40, //         Report Count (64)
    0x81, 0x02, //         Input (Data, Variable, Absolute)
    0x09, 0x21, //         Usage (Output Report Data: 0x21)
    0x15, 0x00, //         Logical Minimum (0)
    0x26, 0xFF, 0x00, //   Logical Maximum (255)
    0x75, 0x08, //         Report Size (8)
    0x95, 0x40, //         Report Count (64)
    0x91, 0x02, //         Output (Data, Variable, Absolute)
    0xC0, //             End Collection
];

/// Prefix placed on every virtual device's UHID `uniq` token so both udev rules
/// and the local `fidofwd` self-loopback guard can identify virtual keys.
pub const UNIQ_PREFIX: &str = "fidofwd-";

/// Default USB vendor ID used when a client omits VID/PID metadata.
pub const DEFAULT_VENDOR_ID: u32 = 0x1209;

/// Default USB product ID used when a client omits VID/PID metadata.
pub const DEFAULT_PRODUCT_ID: u32 = 0xF1D0;

/// Default display product name used when a client sends an empty label.
pub const DEFAULT_PRODUCT_NAME: &str = "fidofwd virtual FIDO2 key";

// Linux `<linux/uhid.h>` ABI constants (`struct uhid_event` is packed; union
// alignment comes from `struct uhid_start_req { __u64 dev_flags; }`).
const UHID_DATA_MAX: usize = 4096;
const UHID_CREATE2_PAYLOAD_LEN: usize = 128 + 64 + 64 + 2 + 2 + 4 + 4 + 4 + 4 + UHID_DATA_MAX; // 4372

/// Exact byte size of Linux `struct uhid_event` (`4380` on 64-bit Linux).
pub const UHID_EVENT_SIZE: usize = 4 + UHID_CREATE2_PAYLOAD_LEN.next_multiple_of(align_of::<u64>());

const UHID_DESTROY: u32 = 1;
const UHID_START: u32 = 2;
const UHID_STOP: u32 = 3;
const UHID_OPEN: u32 = 4;
const UHID_CLOSE: u32 = 5;
const UHID_OUTPUT: u32 = 6;
const UHID_GET_REPORT: u32 = 9;
const UHID_GET_REPORT_REPLY: u32 = 10;
const UHID_CREATE2: u32 = 11;
const UHID_INPUT2: u32 = 12;
const UHID_SET_REPORT: u32 = 13;
const UHID_SET_REPORT_REPLY: u32 = 14;

const UHID_BUS_USB: u16 = 3;
const UHID_OUTPUT_REPORT_TYPE: u8 = 1;

const UHID_UNIQ_MAX_LEN: usize = 63;
const UHID_NAME_MAX_LEN: usize = 127;
const UHID_PHYS_MAX_LEN: usize = 63;

static UNIQ_SEQ: AtomicU64 = AtomicU64::new(1);

/// Decoded kernel-to-userspace event read from `/dev/uhid`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum DecodedUhidEvent {
    /// Device started (`UHID_START`).
    Start { dev_flags: u64 },
    /// Device stopped (`UHID_STOP`).
    Stop,
    /// Hidraw node opened by a userspace reader (`UHID_OPEN`).
    Open,
    /// Hidraw node closed (`UHID_CLOSE`).
    Close,
    /// Output report written to `/dev/hidrawN` (`UHID_OUTPUT`).
    Output { rtype: u8, data: Vec<u8> },
    /// Kernel requested a synchronous GET_REPORT (`UHID_GET_REPORT`).
    GetReport { id: u32, rnum: u8, rtype: u8 },
    /// Kernel requested a synchronous SET_REPORT (`UHID_SET_REPORT`).
    SetReport { id: u32, rnum: u8, rtype: u8 },
    /// Unrecognized future kernel UHID event type.
    Unknown(u32),
}

/// Encodes a Linux `UHID_CREATE2` event for the hardcoded FIDO descriptor.
pub fn encode_uhid_create2(
    name: &str,
    phys: &str,
    uniq: &str,
    vendor_id: u32,
    product_id: u32,
    rd_data: &[u8],
) -> [u8; UHID_EVENT_SIZE] {
    assert!(
        name.len() <= UHID_NAME_MAX_LEN,
        "UHID name length {} exceeds {UHID_NAME_MAX_LEN}",
        name.len(),
    );
    assert!(
        phys.len() <= UHID_PHYS_MAX_LEN,
        "UHID phys length {} exceeds {UHID_PHYS_MAX_LEN}",
        phys.len(),
    );
    assert!(
        uniq.len() <= UHID_UNIQ_MAX_LEN,
        "UHID uniq length {} exceeds {UHID_UNIQ_MAX_LEN}",
        uniq.len(),
    );
    assert!(
        rd_data.len() <= UHID_DATA_MAX,
        "UHID descriptor length {} exceeds {UHID_DATA_MAX}",
        rd_data.len(),
    );

    let mut ev = [0u8; UHID_EVENT_SIZE];
    ev[0..4].copy_from_slice(&UHID_CREATE2.to_ne_bytes());
    ev[4..4 + name.len()].copy_from_slice(name.as_bytes());
    ev[132..132 + phys.len()].copy_from_slice(phys.as_bytes());
    ev[196..196 + uniq.len()].copy_from_slice(uniq.as_bytes());
    ev[260..262].copy_from_slice(&(rd_data.len() as u16).to_ne_bytes());
    ev[262..264].copy_from_slice(&UHID_BUS_USB.to_ne_bytes());
    ev[264..268].copy_from_slice(&vendor_id.to_ne_bytes());
    ev[268..272].copy_from_slice(&product_id.to_ne_bytes());
    // version (272..276) and country (276..280) remain zero.
    ev[280..280 + rd_data.len()].copy_from_slice(rd_data);
    ev
}

/// Encodes a Linux `UHID_INPUT2` event carrying a HID IN report.
pub fn encode_uhid_input2(report: &[u8]) -> [u8; UHID_EVENT_SIZE] {
    assert!(
        report.len() <= UHID_DATA_MAX,
        "UHID input report length {} exceeds {UHID_DATA_MAX}",
        report.len(),
    );
    let mut ev = [0u8; UHID_EVENT_SIZE];
    ev[0..4].copy_from_slice(&UHID_INPUT2.to_ne_bytes());
    ev[4..6].copy_from_slice(&(report.len() as u16).to_ne_bytes());
    ev[6..6 + report.len()].copy_from_slice(report);
    ev
}

/// Encodes a Linux `UHID_DESTROY` event.
pub fn encode_uhid_destroy() -> [u8; UHID_EVENT_SIZE] {
    let mut ev = [0u8; UHID_EVENT_SIZE];
    ev[0..4].copy_from_slice(&UHID_DESTROY.to_ne_bytes());
    ev
}

/// Encodes a Linux `UHID_GET_REPORT_REPLY` error reply.
pub fn encode_uhid_get_report_reply(id: u32, err: u16) -> [u8; UHID_EVENT_SIZE] {
    let mut ev = [0u8; UHID_EVENT_SIZE];
    ev[0..4].copy_from_slice(&UHID_GET_REPORT_REPLY.to_ne_bytes());
    ev[4..8].copy_from_slice(&id.to_ne_bytes());
    ev[8..10].copy_from_slice(&err.to_ne_bytes());
    ev
}

/// Encodes a Linux `UHID_SET_REPORT_REPLY` error reply.
pub fn encode_uhid_set_report_reply(id: u32, err: u16) -> [u8; UHID_EVENT_SIZE] {
    let mut ev = [0u8; UHID_EVENT_SIZE];
    ev[0..4].copy_from_slice(&UHID_SET_REPORT_REPLY.to_ne_bytes());
    ev[4..8].copy_from_slice(&id.to_ne_bytes());
    ev[8..10].copy_from_slice(&err.to_ne_bytes());
    ev
}

/// Decodes a raw `struct uhid_event` buffer read from `/dev/uhid`.
pub fn decode_uhid_event(ev: &[u8; UHID_EVENT_SIZE]) -> DecodedUhidEvent {
    let event_type = u32::from_ne_bytes([ev[0], ev[1], ev[2], ev[3]]);
    match event_type {
        UHID_START => {
            let dev_flags =
                u64::from_ne_bytes([ev[4], ev[5], ev[6], ev[7], ev[8], ev[9], ev[10], ev[11]]);
            DecodedUhidEvent::Start { dev_flags }
        },
        UHID_STOP => DecodedUhidEvent::Stop,
        UHID_OPEN => DecodedUhidEvent::Open,
        UHID_CLOSE => DecodedUhidEvent::Close,
        UHID_OUTPUT => {
            let size = usize::from(u16::from_ne_bytes([ev[4100], ev[4101]])).min(UHID_DATA_MAX);
            let rtype = ev[4102];
            DecodedUhidEvent::Output {
                rtype,
                data: ev[4..4 + size].to_vec(),
            }
        },
        UHID_GET_REPORT => {
            let id = u32::from_ne_bytes([ev[4], ev[5], ev[6], ev[7]]);
            DecodedUhidEvent::GetReport {
                id,
                rnum: ev[8],
                rtype: ev[9],
            }
        },
        UHID_SET_REPORT => {
            let id = u32::from_ne_bytes([ev[4], ev[5], ev[6], ev[7]]);
            DecodedUhidEvent::SetReport {
                id,
                rnum: ev[8],
                rtype: ev[9],
            }
        },
        other => DecodedUhidEvent::Unknown(other),
    }
}

/// Parameters describing one virtual FIDO UHID device to create for a peer.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct UhidDeviceSpec {
    /// Sanitized display name (capped to fit UHID's 128-byte buffer).
    pub product_name: String,
    /// Vendor ID metadata.
    pub vendor_id: u32,
    /// Product ID metadata.
    pub product_id: u32,
    /// Connecting peer UID from `SO_PEERCRED`.
    pub peer_uid: u32,
    /// Connecting peer GID from `SO_PEERCRED`.
    pub peer_gid: u32,
}

/// Matched `/sys/class/hidraw/hidrawN` entry for a freshly created UHID device.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct HidrawMatch {
    /// Device node basename (e.g. `"hidraw4"`).
    pub name: String,
    /// Kernel character device major number.
    pub major: u64,
    /// Kernel character device minor number.
    pub minor: u64,
}

/// Event yielded by a [`UhidSessionDevice`] during polling.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum UhidPollEvent {
    /// 64-byte HID OUT report written by a remote application to `/dev/hidrawN`.
    OutputReport([u8; HID_REPORT_LEN]),
    /// Virtual HID device was stopped/closed by the kernel.
    Closed,
}

/// Pollable virtual UHID device handle owned by one `fidofwdd` client session.
pub trait UhidSessionDevice: Send + 'static {
    /// File descriptor polled for readability (`POLLIN`) alongside the socket.
    fn poll_fd(&self) -> BorrowedFd<'_>;

    /// Non-blocking drain of one pending UHID event (`Ok(None)` when none ready).
    fn try_read_event(&mut self) -> io::Result<Option<UhidPollEvent>>;

    /// Injects a 64-byte HID IN report into the virtual device.
    fn write_input_report(&mut self, report: &[u8; HID_REPORT_LEN]) -> io::Result<()>;

    /// Immediately tears down the virtual HID device.
    fn destroy(&mut self) -> io::Result<()>;
}

/// Factory creating isolated virtual FIDO UHID devices for authenticated peers.
pub trait UhidDeviceFactory: Send + Sync + 'static {
    /// Concrete session device type produced by this factory.
    type Device: UhidSessionDevice;

    /// Creates a virtual FIDO-only HID device for `spec` and assigns ownership
    /// of its `/dev/hidrawN` node exclusively to `(spec.peer_uid, spec.peer_gid)`.
    fn create_device(&self, spec: &UhidDeviceSpec) -> Result<Self::Device>;
}

fn read_urandom_u64() -> io::Result<u64> {
    let mut file = File::open("/dev/urandom")?;
    let mut buf = [0u8; 8];
    file.read_exact(&mut buf)?;
    Ok(u64::from_ne_bytes(buf))
}

/// Generates a unique `fidofwd-<pid>-<seq>-<rand_hex>` identifier fitting
/// strictly inside Linux UHID's 64-byte `uniq` field.
pub fn generate_uniq_token() -> io::Result<String> {
    let pid = process::id();
    let seq = UNIQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let rand_val = read_urandom_u64()?;
    let token = format!("{UNIQ_PREFIX}{pid}-{seq}-{rand_val:016x}");
    assert!(
        token.len() <= UHID_UNIQ_MAX_LEN,
        "Generated UHID uniq token length {} exceeds {UHID_UNIQ_MAX_LEN}",
        token.len(),
    );
    Ok(token)
}

/// Validates that `name` is a plain `hidraw<digits>` device node name without
/// path separators or traversal components.
pub fn is_valid_hidraw_name(name: &str) -> bool {
    let Some(suffix) = name.strip_prefix("hidraw") else {
        return false;
    };
    !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit())
}

/// Extracts the exact `HID_UNIQ` value from a sysfs `device/uevent` file.
pub fn parse_uevent_hid_uniq(content: &str) -> Option<&str> {
    content
        .lines()
        .find_map(|line| line.strip_prefix("HID_UNIQ="))
}

/// Parses a sysfs `dev` file containing `<major>:<minor>`.
pub fn parse_sysfs_dev_numbers(content: &str) -> Option<(u64, u64)> {
    let trimmed = content.trim();
    let (major_s, minor_s) = trimmed.split_once(':')?;
    if minor_s.contains(':') {
        return None;
    }
    let major = major_s.parse::<u64>().ok()?;
    let minor = minor_s.parse::<u64>().ok()?;
    Some((major, minor))
}

/// Normalizes a Linux UHID `UHID_OUTPUT` payload for an unnumbered 64-byte
/// FIDO descriptor, stripping an optional leading `0x00` report-ID byte.
pub fn normalize_uhid_output_report(data: &[u8]) -> Option<[u8; HID_REPORT_LEN]> {
    if data.len() == HID_REPORT_LEN {
        let mut out = [0u8; HID_REPORT_LEN];
        out.copy_from_slice(data);
        Some(out)
    } else if data.len() == HID_REPORT_LEN + 1 && data[0] == 0x00 {
        let mut out = [0u8; HID_REPORT_LEN];
        out.copy_from_slice(&data[1..]);
        Some(out)
    } else {
        None
    }
}

/// Scans `sysfs_hidraw_dir` (normally `/sys/class/hidraw`) for a `hidrawN`
/// entry whose `device/uevent` contains an exact `HID_UNIQ=<expected_uniq>`.
pub fn find_hidraw_by_uniq(
    sysfs_hidraw_dir: &Path,
    expected_uniq: &str,
) -> io::Result<Option<HidrawMatch>> {
    for entry in fs::read_dir(sysfs_hidraw_dir)? {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if !is_valid_hidraw_name(name) {
            continue;
        }
        let uevent_path = entry.path().join("device").join("uevent");
        let Ok(uevent_text) = fs::read_to_string(&uevent_path) else {
            continue;
        };
        if parse_uevent_hid_uniq(&uevent_text) != Some(expected_uniq) {
            continue;
        }
        let dev_path = entry.path().join("dev");
        let Ok(dev_text) = fs::read_to_string(&dev_path) else {
            continue;
        };
        let Some((major, minor)) = parse_sysfs_dev_numbers(&dev_text) else {
            continue;
        };
        return Ok(Some(HidrawMatch {
            name: name.to_string(),
            major,
            minor,
        }));
    }
    Ok(None)
}

/// Polls `sysfs_hidraw_dir` until `expected_uniq` appears or `timeout` elapses.
pub fn wait_for_hidraw_by_uniq(
    sysfs_hidraw_dir: &Path,
    expected_uniq: &str,
    timeout: Duration,
    poll_interval: Duration,
) -> Result<HidrawMatch> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(matched) = find_hidraw_by_uniq(sysfs_hidraw_dir, expected_uniq)
            .with_context(|| format!("Failed scanning {}.", sysfs_hidraw_dir.display()))?
        {
            return Ok(matched);
        }
        let now = Instant::now();
        if now >= deadline {
            bail!(
                "Timed out after {:?} waiting for hidraw device with HID_UNIQ={expected_uniq}.",
                timeout,
            );
        }
        thread::sleep(poll_interval.min(deadline - now));
    }
}

/// Outcome of waiting for `systemd-udevd` to finish processing a new `hidraw`
/// node before assigning ownership and stripping ACLs.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum UdevSettleOutcome {
    /// `systemd-udevd` is not active (`<udev_run_dir>/control` absent).
    NotRunning,
    /// `udevd` wrote its initialized database entry (`I:<usec>`).
    Settled {
        /// `true` if `G:uaccess` was still present in the udev database entry,
        /// indicating `71-fidofwd.rules` may not be installed or active.
        uaccess_tagged: bool,
    },
    /// Timed out waiting for `udevd` initialization.
    TimedOut,
}

/// Returns the `systemd-udevd` runtime database path for character device
/// `(major, minor)` (normally `/run/udev/data/c<major>:<minor>`).
pub fn udev_device_db_path(udev_run_dir: &Path, major: u64, minor: u64) -> PathBuf {
    udev_run_dir.join("data").join(format!("c{major}:{minor}"))
}

/// Returns `true` when a `systemd-udevd` database entry carries an `I:`
/// initialized-timestamp line.
pub fn is_udev_db_initialized(content: &str) -> bool {
    content.lines().any(|line| line.starts_with("I:"))
}

/// Returns `true` when a `systemd-udevd` database entry carries the `uaccess`
/// tag (`G:uaccess`).
pub fn udev_db_has_uaccess_tag(content: &str) -> bool {
    content.lines().any(|line| line == "G:uaccess")
}

/// Waits up to `timeout` for `systemd-udevd` to finish evaluating rules for
/// `matched` (detected via `<udev_run_dir>/data/c<major>:<minor>` containing
/// `I:`) so `assign_hidraw_ownership` does not race ahead of `70-uaccess.rules`
/// / `73-seat-late.rules`.
///
/// Returns [`UdevSettleOutcome::NotRunning`] immediately when
/// `<udev_run_dir>/control` does not exist.
pub fn wait_for_udev_initialized(
    udev_run_dir: &Path,
    matched: &HidrawMatch,
    timeout: Duration,
    poll_interval: Duration,
) -> UdevSettleOutcome {
    if fs::symlink_metadata(udev_run_dir.join("control")).is_err() {
        return UdevSettleOutcome::NotRunning;
    }
    let db_path = udev_device_db_path(udev_run_dir, matched.major, matched.minor);
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(content) = fs::read_to_string(&db_path)
            && is_udev_db_initialized(&content)
        {
            return UdevSettleOutcome::Settled {
                uaccess_tagged: udev_db_has_uaccess_tag(&content),
            };
        }
        let now = Instant::now();
        if now >= deadline {
            return UdevSettleOutcome::TimedOut;
        }
        thread::sleep(poll_interval.min(deadline - now));
    }
}

/// Safely opens `<dev_root>/<matched.name>` with `O_NOFOLLOW`, confirms via
/// `fstat` that it is a character device matching `(major, minor)`, sets
/// ownership to `(uid, gid)`, strips any `system.posix_acl_access` ACL left by
/// `systemd-udevd` / `logind`, and sets permissions to `0600` on the open fd.
pub fn assign_hidraw_ownership(
    dev_root: &Path,
    matched: &HidrawMatch,
    uid: Uid,
    gid: Gid,
) -> Result<()> {
    if !is_valid_hidraw_name(&matched.name) {
        bail!("Refusing invalid hidraw device name {:?}.", matched.name);
    }
    let dev_path = dev_root.join(&matched.name);
    let fd = nix::fcntl::open(
        &dev_path,
        OFlag::O_RDONLY | OFlag::O_NONBLOCK | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC,
        Mode::empty(),
    )
    .with_context(|| format!("Failed to safely open {}.", dev_path.display()))?;

    let st = nix::sys::stat::fstat(&fd)
        .with_context(|| format!("Failed to fstat {}.", dev_path.display()))?;
    let file_type = SFlag::from_bits_truncate(st.st_mode) & SFlag::S_IFMT;
    if file_type != SFlag::S_IFCHR {
        bail!(
            "Refusing to chown {}: expected character device, got mode 0o{:o}.",
            dev_path.display(),
            st.st_mode,
        );
    }
    let actual_major = nix::sys::stat::major(st.st_rdev);
    let actual_minor = nix::sys::stat::minor(st.st_rdev);
    if actual_major != matched.major || actual_minor != matched.minor {
        bail!(
            "Refusing to chown {}: device number {actual_major}:{actual_minor} does not match expected {}:{}.",
            dev_path.display(),
            matched.major,
            matched.minor,
        );
    }

    nix::unistd::fchown(&fd, Some(uid), Some(gid)).with_context(|| {
        format!(
            "Failed to fchown {} to {}:{}.",
            dev_path.display(),
            uid.as_raw(),
            gid.as_raw(),
        )
    })?;
    remove_posix_acl_access(fd.as_fd()).with_context(|| {
        format!(
            "Failed to strip system.posix_acl_access from {}.",
            dev_path.display(),
        )
    })?;
    nix::sys::stat::fchmod(&fd, Mode::from_bits_truncate(0o600))
        .with_context(|| format!("Failed to fchmod {} to 0600.", dev_path.display()))?;
    Ok(())
}

/// Sanitizes and bounds a product name for Linux UHID (`<= 127` bytes).
pub fn sanitize_uhid_name(raw: &str) -> String {
    let cleaned = sanitize_product_label(raw);
    let candidate = if cleaned.is_empty() {
        DEFAULT_PRODUCT_NAME.to_string()
    } else {
        cleaned
    };
    candidate.chars().take(UHID_NAME_MAX_LEN).collect()
}

/// Production Linux `/dev/uhid` device using the pure-Rust kernel UHID ABI.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct LinuxUhidDevice {
    file: File,
    uniq: String,
    destroyed: bool,
}

#[cfg(target_os = "linux")]
impl Drop for LinuxUhidDevice {
    fn drop(&mut self) {
        if let Err(err) = self.destroy() {
            debug!(uniq = %self.uniq, "Failed to destroy UHID device on drop: {err}");
        }
    }
}

#[cfg(target_os = "linux")]
impl UhidSessionDevice for LinuxUhidDevice {
    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.file.as_fd()
    }

    fn try_read_event(&mut self) -> io::Result<Option<UhidPollEvent>> {
        let mut buf = [0u8; UHID_EVENT_SIZE];
        loop {
            match self.file.read(&mut buf) {
                Ok(0) => return Ok(Some(UhidPollEvent::Closed)),
                Ok(n) if n < 4 => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("Short read from /dev/uhid: got {n} bytes."),
                    ));
                },
                Ok(_) => match decode_uhid_event(&buf) {
                    DecodedUhidEvent::Output { rtype, data } => {
                        if rtype != UHID_OUTPUT_REPORT_TYPE {
                            debug!(uniq = %self.uniq, rtype, "Ignoring non-output UHID report.");
                            continue;
                        }
                        if let Some(report) = normalize_uhid_output_report(&data) {
                            return Ok(Some(UhidPollEvent::OutputReport(report)));
                        }
                        warn!(
                            uniq = %self.uniq,
                            len = data.len(),
                            "Ignoring malformed UHID output report length.",
                        );
                    },
                    DecodedUhidEvent::Stop => return Ok(Some(UhidPollEvent::Closed)),
                    DecodedUhidEvent::GetReport { id, .. } => {
                        let err_code = nix::errno::Errno::EIO as i32 as u16;
                        let reply = encode_uhid_get_report_reply(id, err_code);
                        self.file.write_all(&reply)?;
                    },
                    DecodedUhidEvent::SetReport { id, .. } => {
                        let err_code = nix::errno::Errno::EIO as i32 as u16;
                        let reply = encode_uhid_set_report_reply(id, err_code);
                        self.file.write_all(&reply)?;
                    },
                    DecodedUhidEvent::Start { .. }
                    | DecodedUhidEvent::Open
                    | DecodedUhidEvent::Close => continue,
                    DecodedUhidEvent::Unknown(event_type) => {
                        debug!(
                            uniq = %self.uniq,
                            event_type,
                            "Ignoring unknown UHID event type.",
                        );
                    },
                },
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                Err(err) => return Err(err),
            }
        }
    }

    fn write_input_report(&mut self, report: &[u8; HID_REPORT_LEN]) -> io::Result<()> {
        let ev = encode_uhid_input2(report);
        self.file.write_all(&ev)
    }

    fn destroy(&mut self) -> io::Result<()> {
        if self.destroyed {
            return Ok(());
        }
        self.destroyed = true;
        let ev = encode_uhid_destroy();
        self.file.write_all(&ev)
    }
}

/// Production Linux factory creating virtual FIDO UHID devices on `/dev/uhid`.
#[cfg(target_os = "linux")]
#[derive(Debug, Clone)]
pub struct LinuxUhidFactory {
    uhid_path: PathBuf,
    sysfs_hidraw_dir: PathBuf,
    dev_root: PathBuf,
    udev_run_dir: PathBuf,
    hidraw_timeout: Duration,
}

#[cfg(target_os = "linux")]
impl Default for LinuxUhidFactory {
    fn default() -> Self {
        Self {
            uhid_path: PathBuf::from("/dev/uhid"),
            sysfs_hidraw_dir: PathBuf::from("/sys/class/hidraw"),
            dev_root: PathBuf::from("/dev"),
            udev_run_dir: PathBuf::from("/run/udev"),
            hidraw_timeout: Duration::from_secs(5),
        }
    }
}

#[cfg(target_os = "linux")]
impl UhidDeviceFactory for LinuxUhidFactory {
    type Device = LinuxUhidDevice;

    fn create_device(&self, spec: &UhidDeviceSpec) -> Result<Self::Device> {
        let uniq = generate_uniq_token().context("Failed to generate UHID uniq token.")?;
        let name = sanitize_uhid_name(&spec.product_name);

        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags((OFlag::O_CLOEXEC | OFlag::O_NONBLOCK).bits())
            .open(&self.uhid_path)
            .with_context(|| format!("Failed to open {}.", self.uhid_path.display()))?;

        let create_event = encode_uhid_create2(
            &name,
            "fidofwd",
            &uniq,
            spec.vendor_id,
            spec.product_id,
            &FIDO_HID_REPORT_DESCRIPTOR,
        );
        file.write_all(&create_event)
            .context("Failed to write UHID_CREATE2 event to /dev/uhid.")?;

        let device = LinuxUhidDevice {
            file,
            uniq: uniq.clone(),
            destroyed: false,
        };

        // If sysfs discovery or ownership assignment fails, dropping `device`
        // immediately writes `UHID_DESTROY` to tear down the virtual device.
        let deadline = Instant::now() + self.hidraw_timeout;
        let matched = wait_for_hidraw_by_uniq(
            &self.sysfs_hidraw_dir,
            &uniq,
            self.hidraw_timeout,
            Duration::from_millis(10),
        )?;
        let settle_budget = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_secs(2));
        match wait_for_udev_initialized(
            &self.udev_run_dir,
            &matched,
            settle_budget,
            Duration::from_millis(10),
        ) {
            UdevSettleOutcome::Settled {
                uaccess_tagged: true,
            } => {
                warn!(
                    hidraw = %matched.name,
                    "systemd-udevd tagged virtual hidraw with uaccess; ensure 71-fidofwd.rules is installed. Stripping POSIX ACL and enforcing 0600.",
                );
            },
            UdevSettleOutcome::Settled {
                uaccess_tagged: false,
            }
            | UdevSettleOutcome::NotRunning => {},
            UdevSettleOutcome::TimedOut => {
                warn!(
                    hidraw = %matched.name,
                    "Timed out waiting for systemd-udevd initialization before assigning hidraw ownership.",
                );
            },
        }
        loop {
            match assign_hidraw_ownership(
                &self.dev_root,
                &matched,
                Uid::from_raw(spec.peer_uid),
                Gid::from_raw(spec.peer_gid),
            ) {
                Ok(()) => break,
                Err(err)
                    if err.root_cause().downcast_ref::<nix::errno::Errno>()
                        == Some(&nix::errno::Errno::ENOENT) =>
                {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(err);
                    }
                    thread::sleep(Duration::from_millis(10).min(deadline - now));
                },
                Err(err) => return Err(err),
            }
        }
        debug!(
            hidraw = %matched.name,
            uniq = %uniq,
            peer_uid = spec.peer_uid,
            peer_gid = spec.peer_gid,
            "Created virtual FIDO UHID device and assigned hidraw ownership.",
        );
        Ok(device)
    }
}
