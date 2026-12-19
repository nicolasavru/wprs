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

//! Browser WebAssembly client core for `wprs`.
//!
//! Speaks the native `wprs-protocol` wire protocol incrementally over arbitrary
//! binary chunk boundaries, decodes `speshka` tiled frames with lockstep
//! S3-FIFO [`speshka::filtering::ClientTileCache`] state (both single-threaded
//! and split across a Web Worker pool), forwards `VideoFrame` AV1 OBUs
//! zero-copy to browser WebCodecs `VideoDecoder`, and tracks mapped surfaces,
//! rootless toplevels, subsurfaces, popups, cursors, pointer constraints, text
//! input, and clipboard selections.
//!
//! Exports a minimal C-ABI (`extern "C"`) interface in [`ffi`] backed by a
//! safe `u32` handle table and requiring zero `wasm-bindgen` / `js-sys` /
//! `web-sys` dependencies so the browser can instantiate `wprsc_web.wasm`
//! directly and read BGRA pixel buffers and video bitstreams zero-copy from
//! WASM linear memory.

pub mod client;
pub mod ffi;
pub mod protocol;
pub mod surface;
pub mod vram_l1;
pub mod worker;
