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

//! Headless Vulkan 1.2+ compute DMA-BUF diff/scan/pack backend for `wprsd`.
//!
//! Performs per-surface `128x128` quadrant VRAM diffing, tight dirty bounding
//! box computation, solid/opaque/128-bit hash scanning, and indirect compacted
//! staging readback directly on the GPU so clean frames transfer 0 pixel bytes
//! and partial edits transfer only dirty pixels over PCIe.

pub mod abi;
pub(crate) mod context;
pub(crate) mod pipeline;
pub(crate) mod video_encode;
pub(crate) mod video_encode_av1_abi;
pub mod wc_read;

pub use abi::VulkanDirtyFrame;
pub use abi::VulkanDirtyPatch;
pub(crate) use context::VulkanComputeContext;
pub(crate) use pipeline::VulkanComputeEngine;
pub use pipeline::VulkanFrameOutcome;
pub(crate) use pipeline::VulkanVideoEncodeRequest;
pub(crate) use pipeline::VulkanVideoProcessOutcome;

#[cfg(test)]
#[path = "vulkan_tests.rs"]
mod tests;
