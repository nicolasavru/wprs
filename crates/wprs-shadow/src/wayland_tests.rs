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

use std::ffi::OsStr;
use std::path::PathBuf;

use super::*;
use crate::gpu::DRM_FORMAT_MOD_LINEAR;

#[test]
fn resolve_wayland_socket_path_handles_absolute_relative_and_missing_runtime_dir() {
    assert_eq!(resolve_wayland_socket_path(None, None).expect("none"), None);
    assert_eq!(
        resolve_wayland_socket_path(Some("/tmp/wprs-0"), None).expect("abs"),
        Some(PathBuf::from("/tmp/wprs-0"))
    );
    assert_eq!(
        resolve_wayland_socket_path(Some("wprs-0"), Some(OsStr::new("/run/user/1000")))
            .expect("rel"),
        Some(PathBuf::from("/run/user/1000/wprs-0"))
    );
    assert!(resolve_wayland_socket_path(Some("wprs-0"), None).is_err());
    assert!(resolve_wayland_socket_path(Some(""), Some(OsStr::new("/run/user/1000"))).is_err());
}

#[test]
fn clamp_damage_rect_clips_negative_and_overflow_bounds() {
    assert_eq!(
        clamp_damage_rect(
            DamageRect {
                x: -10,
                y: 5,
                width: 30,
                height: 1000,
            },
            100,
            50,
        ),
        Some((0, 5, 20, 45))
    );
    assert_eq!(
        clamp_damage_rect(
            DamageRect {
                x: 200,
                y: 10,
                width: 20,
                height: 20,
            },
            100,
            50,
        ),
        None
    );
    assert_eq!(
        clamp_damage_rect(
            DamageRect {
                x: 0,
                y: 0,
                width: 0,
                height: 10,
            },
            100,
            50,
        ),
        None
    );
}

#[test]
fn host_capabilities_filters_and_dedups_supported_dmabuf_modifiers() {
    let mut caps = HostCapabilities {
        dmabuf_version: Some(4),
        syncobj_supported: true,
        host_main_device: Some(0xe280),
        dmabuf_formats: HashMap::new(),
    };
    let tiled = 0x0100_0000_0000_0001;
    caps.dmabuf_formats.insert(
        PixelFormat::Bgra.to_drm_fourcc(),
        vec![tiled, DRM_FORMAT_MOD_LINEAR],
    );
    caps.dmabuf_formats.insert(
        PixelFormat::Bgrx.to_drm_fourcc(),
        vec![DRM_FORMAT_MOD_LINEAR],
    );
    // Unsupported fourcc (NV12) should be ignored.
    caps.dmabuf_formats
        .insert(u32::from_le_bytes(*b"NV12"), vec![0x9999]);

    assert_eq!(
        caps.dmabuf_modifiers_for_supported_formats(),
        vec![DRM_FORMAT_MOD_LINEAR, tiled]
    );
    assert!(caps.supports_dmabuf_format(PixelFormat::Bgra, tiled));
    assert!(caps.supports_dmabuf_format(PixelFormat::Bgra, DRM_FORMAT_MOD_INVALID));
    assert!(!caps.supports_dmabuf_format(PixelFormat::Rgba, DRM_FORMAT_MOD_LINEAR));
}

#[test]
fn pixel_format_maps_to_expected_wl_shm_format() {
    assert_eq!(
        pixel_format_to_wl_shm(PixelFormat::Bgra),
        wl_shm::Format::Argb8888
    );
    assert_eq!(
        pixel_format_to_wl_shm(PixelFormat::Bgrx),
        wl_shm::Format::Xrgb8888
    );
    assert_eq!(
        pixel_format_to_wl_shm(PixelFormat::Rgba),
        wl_shm::Format::Abgr8888
    );
    assert_eq!(
        pixel_format_to_wl_shm(PixelFormat::Rgbx),
        wl_shm::Format::Xbgr8888
    );
}
