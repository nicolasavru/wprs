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
    let defaults = Args::try_parse_from(["audiofwdd"]).unwrap();
    assert_eq!(defaults.socket, None);
    assert_eq!(defaults.sink_name, DEFAULT_SINK_NAME);
    assert_eq!(defaults.sink_description, DEFAULT_SINK_DESCRIPTION);
    assert!(defaults.set_default_sink);
    assert!(!defaults.no_create_sink);
    assert_eq!(defaults.bitrate_kbps, DEFAULT_BITRATE_KBPS);
    assert!(defaults.dtx);
    assert!(defaults.allow_mic);
    assert_eq!(defaults.mic_source_name, DEFAULT_MIC_SOURCE_NAME);
    assert_eq!(
        defaults.mic_source_description,
        DEFAULT_MIC_SOURCE_DESCRIPTION,
    );
    assert!(defaults.set_default_mic_source);
    assert!(!defaults.no_create_mic_source);
    assert_eq!(defaults.log_level, "info");
    validate_args(&defaults).unwrap();

    let custom = Args::try_parse_from([
        "audiofwdd",
        "--socket",
        "/tmp/audio.sock",
        "--sink-name",
        "custom_sink",
        "--sink-description",
        "CustomSink",
        "--set-default-sink=false",
        "--no-create-sink",
        "--bitrate-kbps",
        "256",
        "--dtx=false",
        "--allow-mic=false",
        "--mic-source-name",
        "custom_mic",
        "--mic-source-description",
        "CustomMic",
        "--set-default-mic-source=false",
        "--no-create-mic-source",
        "--log-level",
        "debug",
    ])
    .unwrap();
    assert_eq!(custom.socket, Some(PathBuf::from("/tmp/audio.sock")));
    assert_eq!(custom.sink_name, "custom_sink");
    assert_eq!(custom.sink_description, "CustomSink");
    assert!(!custom.set_default_sink);
    assert!(custom.no_create_sink);
    assert_eq!(custom.bitrate_kbps, 256);
    assert!(!custom.dtx);
    assert!(!custom.allow_mic);
    assert_eq!(custom.mic_source_name, "custom_mic");
    assert_eq!(custom.mic_source_description, "CustomMic");
    assert!(!custom.set_default_mic_source);
    assert!(custom.no_create_mic_source);
    assert_eq!(custom.log_level, "debug");
    validate_args(&custom).unwrap();

    // Space-separated booleans and bare flags also parse cleanly.
    let space_bools = Args::try_parse_from([
        "audiofwdd",
        "--set-default-sink",
        "false",
        "--dtx",
        "false",
        "--allow-mic",
        "false",
        "--set-default-mic-source",
        "false",
    ])
    .unwrap();
    assert!(!space_bools.set_default_sink);
    assert!(!space_bools.dtx);
    assert!(!space_bools.allow_mic);
    assert!(!space_bools.set_default_mic_source);

    // Colliding playback sink and virtual mic backing sink are rejected.
    let colliding = Args::try_parse_from([
        "audiofwdd",
        "--sink-name",
        "foo_sink",
        "--mic-source-name",
        "foo",
    ])
    .unwrap();
    assert!(validate_args(&colliding).is_err());

    // Out-of-range bitrate is rejected.
    assert!(Args::try_parse_from(["audiofwdd", "--bitrate-kbps", "8"]).is_err());
    assert!(Args::try_parse_from(["audiofwdd", "--bitrate-kbps", "600"]).is_err());
}
