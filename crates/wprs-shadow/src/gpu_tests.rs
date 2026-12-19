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

use std::path::PathBuf;

use super::*;

#[test]
fn parses_standard_and_five_digit_domain_pci_targets() {
    let a =
        parse_pci_bus_id_from_sysfs_target("../../../0000:01:00.0").expect("4-digit domain parses");
    assert_eq!(a.as_str(), "0000:01:00.0");
    assert_eq!(a.to_string(), "0000:01:00.0");

    let b =
        parse_pci_bus_id_from_sysfs_target("../../devices/pci0000:00/0000:00:01.0/0001A:0B:1F.7/")
            .expect("5-digit domain normalizes lowercase");
    assert_eq!(b.as_str(), "0001a:0b:1f.7");
}

#[test]
fn rejects_non_pci_sysfs_targets() {
    for bad in [
        "",
        "/",
        "../../../platform/vgem",
        "000:01:00.0",
        "0000:1:00.0",
        "0000:01:0.0",
        "0000:01:00.12",
        "0000:GG:00.0",
    ] {
        assert_eq!(
            parse_pci_bus_id_from_sysfs_target(bad),
            None,
            "target={bad:?}"
        );
    }
}

#[test]
fn cross_gpu_dmabuf_policy_enforced() {
    let igpu = parse_pci_bus_id_from_sysfs_target("0000:00:02.0").expect("valid");
    let dgpu = parse_pci_bus_id_from_sysfs_target("0000:01:00.0").expect("valid");
    let tiled_mod = 0x0100_0000_0000_0001;

    assert!(can_forward_dmabuf(
        Some(&igpu),
        Some(&igpu),
        tiled_mod,
        false
    ));
    assert!(!can_forward_dmabuf(
        Some(&igpu),
        Some(&dgpu),
        tiled_mod,
        false
    ));
    assert!(!can_forward_dmabuf(None, Some(&dgpu), tiled_mod, false));
    assert!(!can_forward_dmabuf(Some(&igpu), None, tiled_mod, false));

    // Linear and explicit cross-GPU opt-in always pass.
    assert!(can_forward_dmabuf(
        Some(&igpu),
        Some(&dgpu),
        DRM_FORMAT_MOD_LINEAR,
        false
    ));
    assert!(can_forward_dmabuf(None, None, DRM_FORMAT_MOD_LINEAR, false));
    assert!(can_forward_dmabuf(
        Some(&igpu),
        Some(&dgpu),
        tiled_mod,
        true
    ));
    assert!(can_forward_dmabuf(None, None, DRM_FORMAT_MOD_INVALID, true));
}

#[test]
fn sysfs_char_device_path_formats_major_minor() {
    let dev = stat::makedev(226, 128);
    assert_eq!(
        sysfs_char_device_path(dev),
        PathBuf::from("/sys/dev/char/226:128/device")
    );
}

#[test]
fn identical_nonzero_dev_short_circuits_same_gpu() {
    let tiled_mod = 0x0100_0000_0000_0002;
    assert!(can_forward_dmabuf_for_devices(
        Some(42),
        Some(42),
        tiled_mod,
        false
    ));
    assert!(can_forward_dmabuf_for_devices(
        None,
        None,
        DRM_FORMAT_MOD_LINEAR,
        false
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn drop_drm_master_on_non_drm_fd_returns_false() {
    use std::os::fd::AsFd;

    let dev_null = File::open("/dev/null").expect("open /dev/null");
    let dropped = drop_drm_master_if_held(dev_null.as_fd()).expect("non-drm ioctl returns false");
    assert!(!dropped);
}
