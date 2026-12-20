// Copyright 2024 Google LLC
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

//! Server daemon (`wprsd`) and URL-opener (`wprs-open`) crate for `wprs`.

pub mod compositor_utils;
#[cfg(kani)]
pub mod kani_collections;
pub mod local_shm;
pub mod proto_conv;
pub mod serial_map;
pub mod server;
pub mod video;
pub mod xdg_session_protocol;
pub mod xwayland_listen;

use wprs_protocol::control_server::BuildInfo;

/// Returns build, schema-hash, SIMD-tier, and Cargo-feature metadata for
/// `wprsd`.
pub fn build_info() -> BuildInfo {
    let features: Vec<&str> = [
        (cfg!(feature = "av1"), "av1"),
        (cfg!(feature = "dmabuf"), "dmabuf"),
        (cfg!(feature = "vulkan"), "vulkan"),
        (cfg!(feature = "quic"), "quic"),
        (cfg!(feature = "tracy"), "tracy"),
    ]
    .into_iter()
    .filter(|&(enabled, _)| enabled)
    .map(|(_, name)| name)
    .collect();
    BuildInfo::with_features(&features)
}
