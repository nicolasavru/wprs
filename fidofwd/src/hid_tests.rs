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

use std::env;
use std::process;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use super::*;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn sample_device(
    path: &str,
    usage_page: u16,
    usage: u16,
    serial: Option<&str>,
    sysfs_uniq: Option<&str>,
) -> HidDeviceMetadata {
    HidDeviceMetadata {
        path: path.to_string(),
        vendor_id: 0x1050,
        product_id: 0x0407,
        usage_page,
        usage,
        product_string: Some("Security Key".to_string()),
        serial_number: serial.map(str::to_string),
        sysfs_uniq: sysfs_uniq.map(str::to_string),
    }
}

#[test]
fn usage_page_and_self_loopback_filtering() {
    assert!(is_fido_hid_device(0xF1D0, 0x01));
    assert!(is_fido_hid_device(0xF1D0, 0x00));
    assert!(!is_fido_hid_device(0xF1D0, 0x02));
    assert!(!is_fido_hid_device(0x0001, 0x06)); // keyboard

    assert!(is_fidofwd_virtual_device(Some("fidofwd-1-1-abc"), None));
    assert!(is_fidofwd_virtual_device(None, Some("fidofwd-1-1-abc")));
    assert!(!is_fidofwd_virtual_device(Some("123456"), Some("123456")));

    let candidates = vec![
        // Keyboard must be skipped.
        sample_device("/dev/hidraw0", 0x0001, 0x06, None, None),
        // Self-loopback virtual key matched via serial_number must be skipped.
        sample_device(
            "/dev/hidraw1",
            0xF1D0,
            0x01,
            Some("fidofwd-99-1-abcd"),
            None,
        ),
        // Self-loopback virtual key matched via sysfs HID_UNIQ must be skipped.
        sample_device(
            "/dev/hidraw2",
            0xF1D0,
            0x01,
            None,
            Some("fidofwd-99-2-ef01"),
        ),
        // Real physical key (duplicated entry for multi-usage descriptor).
        sample_device("/dev/hidraw3", 0xF1D0, 0x01, Some("YK-1234"), Some("")),
        sample_device("/dev/hidraw3", 0xF1D0, 0x01, Some("YK-1234"), Some("")),
        // Second real physical key with usage=0.
        sample_device("/dev/hidraw4", 0xF1D0, 0x00, None, None),
    ];

    let filtered = filter_fido_devices(candidates.clone(), None);
    let paths: Vec<&str> = filtered.iter().map(|d| d.path.as_str()).collect();
    assert_eq!(paths, vec!["/dev/hidraw3", "/dev/hidraw4"]);

    // Explicit device-path filter selects only matching eligible FIDO key,
    // and still refuses self-loopback or non-FIDO paths.
    let single = filter_fido_devices(candidates.clone(), Some("/dev/hidraw4"));
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].path, "/dev/hidraw4");

    assert!(filter_fido_devices(candidates.clone(), Some("/dev/hidraw0")).is_empty());
    assert!(filter_fido_devices(candidates, Some("/dev/hidraw2")).is_empty());
}

#[test]
fn report_id_framing_roundtrip() {
    let mut pkt = [0u8; HID_REPORT_LEN];
    for (i, byte) in pkt.iter_mut().enumerate() {
        *byte = (i as u8).wrapping_add(1);
    }
    let wire = format_hid_write_report(&pkt);
    assert_eq!(wire.len(), 65);
    assert_eq!(wire[0], 0x00);
    assert_eq!(&wire[1..], &pkt);

    assert_eq!(parse_hid_read_report(&pkt), Some(pkt));
    assert_eq!(parse_hid_read_report(&wire), Some(pkt));
    assert_eq!(parse_hid_read_report(&pkt[..63]), None);
    let mut bad = wire;
    bad[0] = 0x05;
    assert_eq!(parse_hid_read_report(&bad), None);
}

#[cfg_attr(miri, ignore)]
#[test]
fn read_sysfs_hid_uniq_reads_uevent_and_rejects_bad_paths() {
    let dir = env::temp_dir().join(format!(
        "fidofwd-hid-test-{}-{}",
        process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(dir.join("hidraw5/device")).unwrap();
    fs::write(
        dir.join("hidraw5/device/uevent"),
        "HID_NAME=fidofwd\nHID_UNIQ=fidofwd-55-1-00112233\n",
    )
    .unwrap();

    assert_eq!(
        read_sysfs_hid_uniq(&dir, "/dev/hidraw5").as_deref(),
        Some("fidofwd-55-1-00112233"),
    );
    assert_eq!(read_sysfs_hid_uniq(&dir, "/dev/hidraw99"), None);
    assert_eq!(read_sysfs_hid_uniq(&dir, "/dev/null"), None);

    fs::remove_dir_all(&dir).unwrap();
}
