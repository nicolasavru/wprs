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

//! Privileged Linux-PAM session helper for multi-user `wprs-web-proxy`
//! privilege separation.

pub mod config;
pub mod fd_passing;
pub mod leader;
pub mod pam;
pub mod passwd;
pub mod protocol;
pub mod rate_limit;
pub mod server;
pub mod session_manager;
pub mod systemd;
pub mod time;
pub mod worker;
pub mod zeroize;
