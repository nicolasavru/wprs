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

//! Wire protocol, transport, framing, control/config, and schema hash crate for
//! `wprs`.

pub mod args;
pub mod child_supervisor;
pub mod constants;
pub mod control_server;
pub mod error_utils;
pub mod fallible_entry;
pub mod file_dnd;
pub mod host_color;
pub mod local_fd;
pub mod loopback_forward;
pub mod pipe_pump;
pub mod prelude;
#[cfg(feature = "quic")]
pub mod quic;
pub mod selection;
pub mod serialization;
pub mod state_dir;
pub mod systemd;
pub mod time;
#[cfg(feature = "tracy-allocator")]
mod tracy_allocator;
pub mod transport;
pub mod url_open;
pub mod utils;
#[cfg(feature = "wayland-client")]
pub mod wayland_source;
pub mod wire_trace;
