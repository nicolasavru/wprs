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

//! Standalone FIDO2/CTAPHID virtual security key forwarder over Unix stream
//! sockets.
//!
//! `fidofwdd` runs on a remote host (typically under systemd socket activation)
//! and creates isolated, hardcoded FIDO-only `/dev/uhid` virtual keys whose
//! `/dev/hidrawN` nodes are safely assigned (`O_NOFOLLOW` + `fstat` + `fchown`
//! + `fchmod 0600`) to the connecting user's `SO_PEERCRED` identity.
//!
//! `fidofwd` runs on the local workstation, discovers local physical FIDO keys
//! (`usage_page == 0xF1D0`, skipping `fidofwd-*` virtual devices), inspects
//! CTAPHID/CTAP2 commands to display a floating Wayland touch prompt with the
//! sanitized `rpId` and Cancel (`Esc`) support, and bridges 64-byte HID reports
//! over the forwarded Unix socket.

pub mod client;
pub mod ctaphid;
pub mod font;
pub mod hid;
pub mod prompt;
pub mod protocol;
pub mod server;
pub mod systemd;
pub mod time;
pub mod uhid;
