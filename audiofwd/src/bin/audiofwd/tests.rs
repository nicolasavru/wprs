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
    assert_eq!(defaults.frame_ms, None);
    assert_eq!(defaults.min_jitter_ms, 40);
    assert_eq!(defaults.max_jitter_ms, 240);
    assert_eq!(defaults.av_sync_shm, None);
    assert_eq!(defaults.output_latency_ms, None);
    assert!(defaults.reconnect);
    // Microphone forwarding MUST stay strictly disabled by default.
    assert!(!defaults.mic);
    assert_eq!(defaults.mic_device, None);
    assert_eq!(defaults.mic_bitrate_kbps, DEFAULT_MIC_BITRATE_KBPS);
    assert!(defaults.mic_dtx);
    assert_eq!(defaults.log_level, "info");

    let jitter = build_jitter_config(
        defaults.min_jitter_ms,
        defaults.max_jitter_ms,
        FrameDuration::Ms20,
    )
    .unwrap();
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
        "--frame-ms",
        "10",
        "--min-jitter-ms",
        "20",
        "--max-jitter-ms",
        "120",
        "--av-sync-shm",
        "/run/user/1000/wprs/av-sync.shm",
        "--output-latency-ms",
        "25",
        "--reconnect=false",
        "--mic",
        "--mic-device",
        "alsa_input.usb",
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
    assert_eq!(custom.frame_ms, Some(FrameDuration::Ms10));
    assert_eq!(custom.min_jitter_ms, 20);
    assert_eq!(custom.max_jitter_ms, 120);
    assert_eq!(
        custom.av_sync_shm,
        Some(PathBuf::from("/run/user/1000/wprs/av-sync.shm")),
    );
    assert_eq!(custom.output_latency_ms, Some(25));
    assert!(!custom.reconnect);
    assert!(custom.mic);
    assert_eq!(custom.mic_device.as_deref(), Some("alsa_input.usb"));
    assert_eq!(custom.mic_bitrate_kbps, 48);
    assert!(!custom.mic_dtx);
    assert_eq!(custom.log_level, "debug");

    let jitter10 = build_jitter_config(20, 120, FrameDuration::Ms10).unwrap();
    assert_eq!(jitter10.min_frames, 2);
    assert_eq!(jitter10.max_frames, 12);
    assert_eq!(jitter10.frame_duration_ms, 10);

    assert!(build_jitter_config(10, 240, FrameDuration::Ms20).is_err());
    assert!(build_jitter_config(100, 60, FrameDuration::Ms20).is_err());
    assert!(Args::try_parse_from(["audiofwd", "--bitrate-kbps", "10"]).is_err());
    assert!(Args::try_parse_from(["audiofwd", "--mic-bitrate-kbps", "8"]).is_err());
    assert!(Args::try_parse_from(["audiofwd", "--frame-ms", "15"]).is_err());

    assert_eq!(defaults.backend, AudioBackend::Auto);
    let pw = Args::try_parse_from(["audiofwd", "--backend", "pipewire"]).unwrap();
    assert_eq!(pw.backend, AudioBackend::PipeWire);
    let pulse = Args::try_parse_from(["audiofwd", "--backend", "pulse"]).unwrap();
    assert_eq!(pulse.backend, AudioBackend::Pulse);
    let coreaudio = Args::try_parse_from(["audiofwd", "--backend", "coreaudio"]).unwrap();
    assert_eq!(coreaudio.backend, AudioBackend::CoreAudio);
    assert!(Args::try_parse_from(["audiofwd", "--backend", "alsa"]).is_err());

    #[cfg(feature = "quic")]
    {
        assert_eq!(defaults.quic_connect, None);
        assert_eq!(defaults.quic_key, None);
        let dummy_id = "00".repeat(32);
        let target = format!("{dummy_id}@127.0.0.1:4433");
        let quic_args = Args::try_parse_from([
            "audiofwd",
            "--quic-connect",
            &target,
            "--quic-key",
            "/tmp/client.key",
        ])
        .unwrap();
        assert_eq!(quic_args.quic_connect.as_deref(), Some(target.as_str()));
        assert_eq!(quic_args.quic_key, Some(PathBuf::from("/tmp/client.key")));
        // --quic-connect and --socket conflict cleanly.
        assert!(
            Args::try_parse_from([
                "audiofwd",
                "--socket",
                "/tmp/audio.sock",
                "--quic-connect",
                &target,
            ])
            .is_err()
        );
    }
}
