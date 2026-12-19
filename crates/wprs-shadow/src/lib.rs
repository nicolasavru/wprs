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

//! Live remote-desktop shadowing bridge for `wprsd`.
//!
//! `wprs-shadow` runs on the remote host as an ordinary Wayland client of
//! `wprsd`, presenting one `xdg_toplevel` window per captured monitor without
//! modifying the `wprs` wire protocol. It acquires streams and optional input
//! access through `xdg-desktop-portal` (`RemoteDesktop`, `ScreenCast`, and
//! optional `Clipboard`), captures frames via runtime-loaded
//! `libpipewire-0.3.so.0` (supporting both SHM and zero-copy DMA-BUF with
//! PipeWire 1.2+ explicit sync), and injects input back through EIS (`reis`).

#[cfg(not(target_os = "linux"))]
compile_error!("wprs-shadow is only supported on Linux.");

pub mod args;
pub mod bridge;
pub mod gpu;
pub mod input;
pub mod pipewire;
pub mod pipewire_abi;
pub mod portal;
pub mod spa_pod;
pub mod syncobj;
pub mod systemd;
pub mod time;
pub mod token;
pub mod wayland;
