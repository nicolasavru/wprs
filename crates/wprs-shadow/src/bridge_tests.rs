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

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::PathBuf;

use super::*;
use crate::args::CursorMode;
use crate::args::parser;
use crate::gpu::DRM_FORMAT_MOD_LINEAR;
use crate::spa_pod::PixelFormat;

#[test]
fn resolve_token_store_honors_override_and_disable_flags() {
    let disabled = parser()
        .run_inner(&["--no-restore-token"][..])
        .expect("parse");
    assert_eq!(resolve_token_store(&disabled).expect("ok"), None);

    let custom = parser()
        .run_inner(&["--restore-token-file", "/tmp/my.token"][..])
        .expect("parse");
    assert_eq!(
        resolve_token_store(&custom)
            .expect("ok")
            .expect("some")
            .path(),
        PathBuf::from("/tmp/my.token").as_path()
    );
}

#[test]
fn build_configs_reflect_cli_and_host_capabilities() {
    let args = parser()
        .run_inner(
            &[
                "--no-interactive",
                "--no-input",
                "--clipboard",
                "--cursor-mode",
                "hidden",
                "--fixed-fps",
                "60",
            ][..],
        )
        .expect("parse");

    let portal_cfg = build_portal_config(&args);
    assert!(!portal_cfg.interactive);
    assert!(!portal_cfg.enable_input);
    assert!(portal_cfg.enable_clipboard);
    assert_eq!(portal_cfg.cursor_mode, CursorMode::Hidden);

    let mut caps = HostCapabilities {
        dmabuf_version: Some(4),
        syncobj_supported: true,
        host_main_device: None,
        dmabuf_formats: HashMap::new(),
    };
    caps.dmabuf_formats.insert(
        PixelFormat::Bgra.to_drm_fourcc(),
        vec![DRM_FORMAT_MOD_LINEAR],
    );

    let pw_cfg = build_pipewire_config(&args, &caps);
    assert_eq!(pw_cfg.fixed_fps, NonZeroU32::new(60));
    assert!(pw_cfg.allow_dmabuf);
    assert!(pw_cfg.enable_sync_timeline);
    assert_eq!(pw_cfg.dmabuf_modifiers, vec![DRM_FORMAT_MOD_LINEAR]);

    let shm_only_caps = HostCapabilities::default();
    let shm_cfg = build_pipewire_config(&args, &shm_only_caps);
    assert!(!shm_cfg.allow_dmabuf);
    assert!(!shm_cfg.enable_sync_timeline);
    assert!(shm_cfg.dmabuf_modifiers.is_empty());
}
