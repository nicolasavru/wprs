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

//! Standalone Opus audio forwarder over Unix stream sockets.
//!
//! `audiofwdd` runs on a remote host (typically under user systemd socket
//! activation), ensures a persistent PulseAudio/PipeWire null sink exists so
//! remote applications keep playing across detach/reattach and daemon restarts,
//! captures 48 kHz stereo PCM only while a client is connected, suppresses
//! silence via DTX, and streams Opus frames with bounded send latency. When a
//! client explicitly opts into reverse microphone forwarding, `audiofwdd`
//! lazily creates a persistent virtual PulseAudio/PipeWire source
//! (`audiofwd_mic`) and plays decoded mono VoIP Opus frames into it.
//!
//! `audiofwd` runs on the local workstation, connects over a forwarded Unix
//! socket (for example via SSH `-L`), absorbs WAN jitter through an adaptive
//! jitter buffer with PI fractional resampling and Opus FEC/PLC fade-out, plays
//! decoded PCM through PulseAudio/PipeWire while auto-pausing local playback
//! during extended DTX silence, and optionally captures local mono microphone
//! audio when `--mic` is enabled (strictly disabled by default).

pub mod av_sync;
pub mod client;
pub mod codec;
pub mod coreaudio;
pub mod dtx;
pub mod jitter;
pub mod pipewire;
pub mod pipewire_abi;
pub mod protocol;
pub mod pulse;
#[cfg(feature = "quic")]
pub mod quic;
pub mod server;
pub mod spa_pod;
pub mod systemd;
pub mod time;
