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

#[cfg(not(target_arch = "wasm32"))]
pub mod args;
#[cfg(target_arch = "wasm32")]
pub mod args {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    static LOG_PRIV_DATA: AtomicBool = AtomicBool::new(false);

    pub fn set_log_priv_data(val: bool) {
        LOG_PRIV_DATA.store(val, Ordering::Relaxed);
    }

    pub fn get_log_priv_data() -> bool {
        LOG_PRIV_DATA.load(Ordering::Relaxed)
    }
}
#[cfg(target_os = "linux")]
pub mod child_supervisor;
pub mod constants;
#[cfg(not(target_arch = "wasm32"))]
pub mod control_server;
pub mod error_utils;
#[cfg(not(target_arch = "wasm32"))]
pub mod fallible_entry;
#[cfg(not(target_arch = "wasm32"))]
pub mod file_dnd;
#[cfg(not(target_arch = "wasm32"))]
pub mod host_color;
#[cfg(not(target_arch = "wasm32"))]
pub mod local_fd;
#[cfg(not(target_arch = "wasm32"))]
pub mod loopback_forward;
#[cfg(not(target_arch = "wasm32"))]
pub mod pipe_pump;
pub mod prelude;
#[cfg(all(feature = "quic", not(target_arch = "wasm32")))]
pub mod quic;
pub mod selection;
pub mod serialization;
#[cfg(not(target_arch = "wasm32"))]
pub mod state_dir;
#[cfg(not(target_arch = "wasm32"))]
pub mod systemd;
#[cfg(not(target_arch = "wasm32"))]
pub mod time;
#[cfg(all(feature = "tracy-allocator", not(target_arch = "wasm32")))]
mod tracy_allocator;
#[cfg(not(target_arch = "wasm32"))]
pub mod transport;
#[cfg(target_arch = "wasm32")]
pub mod transport {
    use crate::prelude::*;

    #[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
    #[repr(u8)]
    pub enum TransportLane {
        Primary = 0,
        Interactive = 1,
        Bulk = 2,
    }

    impl TryFrom<u8> for TransportLane {
        type Error = anyhow::Error;

        fn try_from(value: u8) -> Result<Self> {
            match value {
                0 => Ok(Self::Primary),
                1 => Ok(Self::Interactive),
                2 => Ok(Self::Bulk),
                _ => bail!("Unknown transport lane id {value}."),
            }
        }
    }
}
#[cfg(not(target_arch = "wasm32"))]
pub mod url_open;
#[cfg(not(target_arch = "wasm32"))]
pub mod utils;
#[cfg(all(feature = "wayland-client", not(target_arch = "wasm32")))]
pub mod wayland_source;
#[cfg(not(target_arch = "wasm32"))]
pub mod wire_trace;
pub(crate) mod zstd_codec;

impl crate::serialization::wayland::VideoCodec {
    /// Returns the canonical lowercase identifier for telemetry and web-client
    /// action payloads.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Av1 => "av1",
            Self::H264 => "h264",
            Self::H265 => "h265",
        }
    }
}
