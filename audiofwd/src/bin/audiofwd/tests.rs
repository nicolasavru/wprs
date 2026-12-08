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

use super::*;

#[test]
fn cli_args_parse_defaults_and_overrides() {
    let defaults = Args::try_parse_from(["audiofwd"]).unwrap();
    assert_eq!(defaults.socket, None);
    assert_eq!(defaults.device, None);
    assert_eq!(defaults.bitrate_kbps, None);
    assert_eq!(defaults.dtx, None);
    assert_eq!(defaults.min_jitter_ms, 40);
    assert_eq!(defaults.max_jitter_ms, 240);
    assert!(defaults.reconnect);
    assert!(!defaults.mic);
    assert_eq!(defaults.mic_device, None);
    assert_eq!(defaults.mic_bitrate_kbps, DEFAULT_MIC_BITRATE_KBPS);
    assert!(defaults.mic_dtx);
    assert_eq!(defaults.log_level, "info");

    let jitter = build_jitter_config(defaults.min_jitter_ms, defaults.max_jitter_ms).unwrap();
    assert_eq!(jitter.min_frames, 2);
    assert_eq!(jitter.initial_frames, 3);
    assert_eq!(jitter.max_frames, 12);

    let custom = Args::try_parse_from([
        "audiofwd",
        "--socket",
        "/tmp/audio.sock",
        "--device",
        "alsa_output.default",
        "--bitrate-kbps",
        "192",
        "--dtx=false",
        "--min-jitter-ms",
        "60",
        "--max-jitter-ms",
        "300",
        "--reconnect=false",
        "--mic",
        "--mic-device",
        "alsa_input.usb-mic",
        "--mic-bitrate-kbps",
        "48",
        "--mic-dtx=false",
        "--log-level",
        "debug",
    ])
    .unwrap();
    assert_eq!(custom.socket, Some(PathBuf::from("/tmp/audio.sock")));
    assert_eq!(custom.device.as_deref(), Some("alsa_output.default"));
    assert_eq!(custom.bitrate_kbps, Some(192));
    assert_eq!(custom.dtx, Some(false));
    assert_eq!(custom.min_jitter_ms, 60);
    assert_eq!(custom.max_jitter_ms, 300);
    assert!(!custom.reconnect);
    assert!(custom.mic);
    assert_eq!(custom.mic_device.as_deref(), Some("alsa_input.usb-mic"));
    assert_eq!(custom.mic_bitrate_kbps, 48);
    assert!(!custom.mic_dtx);
    assert_eq!(custom.log_level, "debug");

    // Explicit `--mic=false` and space-separated `--mic-dtx false` parse cleanly.
    let explicit = Args::try_parse_from(["audiofwd", "--mic=false", "--mic-dtx", "false"]).unwrap();
    assert!(!explicit.mic);
    assert!(!explicit.mic_dtx);

    assert!(build_jitter_config(10, 240).is_err());
    assert!(build_jitter_config(100, 60).is_err());
    assert!(Args::try_parse_from(["audiofwd", "--bitrate-kbps", "10"]).is_err());
    assert!(Args::try_parse_from(["audiofwd", "--mic-bitrate-kbps", "10"]).is_err());
    assert!(Args::try_parse_from(["audiofwd", "--mic-bitrate-kbps", "600"]).is_err());
}
