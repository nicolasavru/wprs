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

//! Shared fuzzing harnesses for untrusted `wprs` wire, codec, browser, proxy,
//! XWayland, and companion-daemon parsers.
//!
//! Each `fuzz_targets/*.rs` binary delegates to its matching function here so
//! both `libFuzzer` runs and `tests/corpus_smoke.rs` exercise identical logic.

pub mod bitstream_parse;
pub mod companion_wire;
pub mod decompress_and_unfilter;
pub mod framed_read;
pub mod rkyv_wire;
pub mod speshka_tile_decoders;
pub mod web_proxy_parsers;
pub mod wprsc_web_wire;
pub mod wprst_and_endpoint;
pub mod xwayland_x11_parsers;
