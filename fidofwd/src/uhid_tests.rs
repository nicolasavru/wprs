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

use std::os::unix::fs::symlink;
use std::path::PathBuf;

use super::*;

#[test]
fn fido_descriptor_is_standard_34_bytes_f1d0() {
    assert_eq!(FIDO_HID_REPORT_DESCRIPTOR.len(), 34);
    assert_eq!(&FIDO_HID_REPORT_DESCRIPTOR[0..3], &[0x06, 0xD0, 0xF1]);
    assert_eq!(&FIDO_HID_REPORT_DESCRIPTOR[3..5], &[0x09, 0x01]);
    assert_eq!(*FIDO_HID_REPORT_DESCRIPTOR.last().unwrap(), 0xC0);
}

#[test]
fn uhid_wire_codec_matches_linux_uapi_offsets() {
    #[cfg(target_pointer_width = "64")]
    assert_eq!(UHID_EVENT_SIZE, 4380);

    let ev = encode_uhid_create2(
        "test-uhid-device",
        "fidofwd",
        "fidofwd-1-1-abc",
        0x15d9,
        0x0a37,
        &FIDO_HID_REPORT_DESCRIPTOR,
    );
    assert_eq!(
        u32::from_ne_bytes([ev[0], ev[1], ev[2], ev[3]]),
        UHID_CREATE2
    );
    assert_eq!(&ev[4..20], b"test-uhid-device");
    assert_eq!(ev[20], 0);
    assert_eq!(&ev[132..139], b"fidofwd");
    assert_eq!(&ev[196..211], b"fidofwd-1-1-abc");
    assert_eq!(u16::from_ne_bytes([ev[260], ev[261]]), 34);
    assert_eq!(u16::from_ne_bytes([ev[262], ev[263]]), UHID_BUS_USB);
    assert_eq!(
        u32::from_ne_bytes([ev[264], ev[265], ev[266], ev[267]]),
        0x15d9
    );
    assert_eq!(
        u32::from_ne_bytes([ev[268], ev[269], ev[270], ev[271]]),
        0x0a37
    );
    assert_eq!(&ev[280..280 + 34], &FIDO_HID_REPORT_DESCRIPTOR);

    let input_ev = encode_uhid_input2(&[0x5A; HID_REPORT_LEN]);
    assert_eq!(
        u32::from_ne_bytes([input_ev[0], input_ev[1], input_ev[2], input_ev[3]]),
        UHID_INPUT2,
    );
    assert_eq!(u16::from_ne_bytes([input_ev[4], input_ev[5]]), 64);
    assert_eq!(&input_ev[6..70], &[0x5A; HID_REPORT_LEN]);

    let destroy_ev = encode_uhid_destroy();
    assert_eq!(
        u32::from_ne_bytes([destroy_ev[0], destroy_ev[1], destroy_ev[2], destroy_ev[3]]),
        UHID_DESTROY,
    );

    let get_reply = encode_uhid_get_report_reply(42, 5);
    assert_eq!(
        u32::from_ne_bytes([get_reply[0], get_reply[1], get_reply[2], get_reply[3]]),
        UHID_GET_REPORT_REPLY,
    );
    assert_eq!(
        u32::from_ne_bytes([get_reply[4], get_reply[5], get_reply[6], get_reply[7]]),
        42,
    );
    assert_eq!(u16::from_ne_bytes([get_reply[8], get_reply[9]]), 5);

    let set_reply = encode_uhid_set_report_reply(99, 5);
    assert_eq!(
        u32::from_ne_bytes([set_reply[0], set_reply[1], set_reply[2], set_reply[3]]),
        UHID_SET_REPORT_REPLY,
    );
    assert_eq!(
        u32::from_ne_bytes([set_reply[4], set_reply[5], set_reply[6], set_reply[7]]),
        99,
    );
    assert_eq!(u16::from_ne_bytes([set_reply[8], set_reply[9]]), 5);

    // Decode UHID_OUTPUT, UHID_START, UHID_GET_REPORT, UHID_STOP, and Unknown.
    let mut out_raw = [0u8; UHID_EVENT_SIZE];
    out_raw[0..4].copy_from_slice(&UHID_OUTPUT.to_ne_bytes());
    out_raw[4..68].copy_from_slice(&[0xCC; 64]);
    out_raw[4100..4102].copy_from_slice(&64u16.to_ne_bytes());
    out_raw[4102] = UHID_OUTPUT_REPORT_TYPE;
    assert_eq!(
        decode_uhid_event(&out_raw),
        DecodedUhidEvent::Output {
            rtype: UHID_OUTPUT_REPORT_TYPE,
            data: vec![0xCC; 64],
        },
    );

    let mut start_raw = [0u8; UHID_EVENT_SIZE];
    start_raw[0..4].copy_from_slice(&UHID_START.to_ne_bytes());
    start_raw[4..12].copy_from_slice(&0x07u64.to_ne_bytes());
    assert_eq!(
        decode_uhid_event(&start_raw),
        DecodedUhidEvent::Start { dev_flags: 7 },
    );

    let mut get_raw = [0u8; UHID_EVENT_SIZE];
    get_raw[0..4].copy_from_slice(&UHID_GET_REPORT.to_ne_bytes());
    get_raw[4..8].copy_from_slice(&123u32.to_ne_bytes());
    get_raw[8] = 0;
    get_raw[9] = 1;
    assert_eq!(
        decode_uhid_event(&get_raw),
        DecodedUhidEvent::GetReport {
            id: 123,
            rnum: 0,
            rtype: 1,
        },
    );

    let mut stop_raw = [0u8; UHID_EVENT_SIZE];
    stop_raw[0..4].copy_from_slice(&UHID_STOP.to_ne_bytes());
    assert_eq!(decode_uhid_event(&stop_raw), DecodedUhidEvent::Stop);

    let mut unk_raw = [0u8; UHID_EVENT_SIZE];
    unk_raw[0..4].copy_from_slice(&999u32.to_ne_bytes());
    assert_eq!(decode_uhid_event(&unk_raw), DecodedUhidEvent::Unknown(999));
}

#[test]
fn parse_uevent_and_sysfs_helpers() {
    let uevent = "DRIVER=hid-generic\nHID_ID=0003:00001209:0000F1D0\nHID_NAME=fidofwd\nHID_UNIQ=fidofwd-123-1-deadbeef\n";
    assert_eq!(
        parse_uevent_hid_uniq(uevent),
        Some("fidofwd-123-1-deadbeef")
    );
    assert_eq!(parse_uevent_hid_uniq("HID_NAME=foo\n"), None);

    assert_eq!(parse_sysfs_dev_numbers("243:7\n"), Some((243, 7)));
    assert_eq!(parse_sysfs_dev_numbers("243:7:1"), None);
    assert_eq!(parse_sysfs_dev_numbers("bad"), None);

    assert!(is_valid_hidraw_name("hidraw0"));
    assert!(is_valid_hidraw_name("hidraw42"));
    assert!(!is_valid_hidraw_name("hidraw"));
    assert!(!is_valid_hidraw_name("hidraw0/.."));
    assert!(!is_valid_hidraw_name("../hidraw0"));
    assert!(!is_valid_hidraw_name("event0"));
}

#[test]
fn normalize_uhid_output_report_handles_optional_report_id() {
    let mut payload = [0u8; HID_REPORT_LEN];
    for (i, byte) in payload.iter_mut().enumerate() {
        *byte = (i as u8).wrapping_mul(3);
    }
    assert_eq!(normalize_uhid_output_report(&payload), Some(payload));

    let mut prefixed = [0u8; HID_REPORT_LEN + 1];
    prefixed[0] = 0x00;
    prefixed[1..].copy_from_slice(&payload);
    assert_eq!(normalize_uhid_output_report(&prefixed), Some(payload));

    // Non-zero report ID prefix or wrong sizes are rejected.
    prefixed[0] = 0x01;
    assert_eq!(normalize_uhid_output_report(&prefixed), None);
    assert_eq!(normalize_uhid_output_report(&payload[..63]), None);
    assert_eq!(normalize_uhid_output_report(&[0u8; 66]), None);
}

#[test]
fn sanitize_uhid_name_defaults_and_bounds() {
    assert_eq!(sanitize_uhid_name(""), DEFAULT_PRODUCT_NAME);
    assert_eq!(sanitize_uhid_name("\x00\n\t"), DEFAULT_PRODUCT_NAME);
    assert_eq!(sanitize_uhid_name("YubiKey 5"), "YubiKey 5");
}

#[cfg_attr(miri, ignore)]
#[test]
fn generate_uniq_token_is_unique_and_bounded() {
    let a = generate_uniq_token().unwrap();
    let b = generate_uniq_token().unwrap();
    assert!(a.starts_with(UNIQ_PREFIX));
    assert!(b.starts_with(UNIQ_PREFIX));
    assert_ne!(a, b);
    assert!(a.len() <= UHID_UNIQ_MAX_LEN);
    assert!(b.len() <= UHID_UNIQ_MAX_LEN);
}

fn make_temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "fidofwd-uhid-test-{label}-{}-{}",
        process::id(),
        UNIQ_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[cfg_attr(miri, ignore)]
#[test]
fn find_hidraw_by_uniq_matches_exact_token() {
    let root = make_temp_dir("sysfs");

    // Prefix-collision decoy (`fidofwd-1-1-aaa` vs `fidofwd-1-1-aaa2`).
    let decoy = root.join("hidraw0");
    fs::create_dir_all(decoy.join("device")).unwrap();
    fs::write(decoy.join("device/uevent"), "HID_UNIQ=fidofwd-1-1-aaa2\n").unwrap();
    fs::write(decoy.join("dev"), "243:0\n").unwrap();

    // Target match.
    let target = root.join("hidraw3");
    fs::create_dir_all(target.join("device")).unwrap();
    fs::write(
        target.join("device/uevent"),
        "HID_NAME=fidofwd\nHID_UNIQ=fidofwd-1-1-aaa\n",
    )
    .unwrap();
    fs::write(target.join("dev"), "243:3\n").unwrap();

    let found = find_hidraw_by_uniq(&root, "fidofwd-1-1-aaa")
        .unwrap()
        .unwrap();
    assert_eq!(
        found,
        HidrawMatch {
            name: "hidraw3".to_string(),
            major: 243,
            minor: 3,
        }
    );
    assert!(
        find_hidraw_by_uniq(&root, "fidofwd-1-1-missing")
            .unwrap()
            .is_none()
    );

    let err = wait_for_hidraw_by_uniq(
        &root,
        "fidofwd-never-appears",
        Duration::from_millis(20),
        Duration::from_millis(5),
    )
    .unwrap_err();
    assert!(err.to_string().contains("Timed out"));

    fs::remove_dir_all(&root).unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn assign_hidraw_ownership_rejects_symlinks_and_non_char_devices() {
    let root = make_temp_dir("dev");
    let regular = root.join("hidraw1");
    fs::write(&regular, b"not a char dev").unwrap();

    let link = root.join("hidraw2");
    symlink(&regular, &link).unwrap();

    let uid = nix::unistd::getuid();
    let gid = nix::unistd::getgid();

    // Regular file must be rejected by S_IFCHR check.
    let err = assign_hidraw_ownership(
        &root,
        &HidrawMatch {
            name: "hidraw1".to_string(),
            major: 243,
            minor: 1,
        },
        uid,
        gid,
    )
    .unwrap_err();
    assert!(err.to_string().contains("expected character device"));

    // Symlink must be rejected by O_NOFOLLOW (ELOOP).
    let err = assign_hidraw_ownership(
        &root,
        &HidrawMatch {
            name: "hidraw2".to_string(),
            major: 243,
            minor: 2,
        },
        uid,
        gid,
    )
    .unwrap_err();
    assert!(err.to_string().contains("Failed to safely open"));

    // Path traversal name rejected immediately.
    let err = assign_hidraw_ownership(
        &root,
        &HidrawMatch {
            name: "../etc/passwd".to_string(),
            major: 0,
            minor: 0,
        },
        uid,
        gid,
    )
    .unwrap_err();
    assert!(err.to_string().contains("Refusing invalid hidraw"));

    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn udev_db_helpers_parse_initialized_and_uaccess_tags() {
    assert_eq!(
        udev_device_db_path(Path::new("/run/udev"), 243, 7),
        PathBuf::from("/run/udev/data/c243:7"),
    );
    assert!(is_udev_db_initialized(
        "I:23438102\nE:ID_FIDO_TOKEN=1\nG:seat\n"
    ));
    assert!(!is_udev_db_initialized("E:ID_FIDO_TOKEN=1\nG:seat\n"));
    assert!(udev_db_has_uaccess_tag("I:1\nG:seat\nG:uaccess\n"));
    assert!(!udev_db_has_uaccess_tag("I:1\nG:seat\nE:TAG=uaccess\n"));
}

#[cfg_attr(miri, ignore)]
#[test]
fn wait_for_udev_initialized_handles_not_running_settled_and_timeout() {
    let root = make_temp_dir("udev");
    let matched = HidrawMatch {
        name: "hidraw4".to_string(),
        major: 243,
        minor: 4,
    };

    // Without `<udev_run_dir>/control`, returns NotRunning immediately.
    assert_eq!(
        wait_for_udev_initialized(
            &root,
            &matched,
            Duration::from_secs(1),
            Duration::from_millis(5)
        ),
        UdevSettleOutcome::NotRunning,
    );

    // Create control marker without db file -> times out cleanly.
    fs::write(root.join("control"), b"").unwrap();
    assert_eq!(
        wait_for_udev_initialized(
            &root,
            &matched,
            Duration::from_millis(20),
            Duration::from_millis(5),
        ),
        UdevSettleOutcome::TimedOut,
    );

    // Populating `data/c243:4` with `I:` settles cleanly and reports uaccess tag.
    let db_path = udev_device_db_path(&root, 243, 4);
    fs::create_dir_all(db_path.parent().unwrap()).unwrap();
    fs::write(&db_path, "I:999\nE:ID_FIDO_TOKEN=1\nG:seat\n").unwrap();
    assert_eq!(
        wait_for_udev_initialized(
            &root,
            &matched,
            Duration::from_secs(1),
            Duration::from_millis(5)
        ),
        UdevSettleOutcome::Settled {
            uaccess_tagged: false,
        },
    );

    fs::write(&db_path, "I:999\nG:seat\nG:uaccess\n").unwrap();
    assert_eq!(
        wait_for_udev_initialized(
            &root,
            &matched,
            Duration::from_secs(1),
            Duration::from_millis(5)
        ),
        UdevSettleOutcome::Settled {
            uaccess_tagged: true,
        },
    );

    fs::remove_dir_all(&root).unwrap();
}
