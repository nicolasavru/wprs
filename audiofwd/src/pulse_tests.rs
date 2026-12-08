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

use std::cell::RefCell;

use super::*;
use crate::protocol::FRAME_SAMPLES_INTERLEAVED;
use crate::protocol::MONO_FRAME_SAMPLES;

#[test]
fn pulse_identifier_description_and_device_validation() {
    assert!(validate_pulse_identifier("audiofwd_sink", "sink_name").is_ok());
    assert!(validate_pulse_identifier("sink-1.prod", "sink_name").is_ok());
    assert!(validate_pulse_identifier("", "sink_name").is_err());
    assert!(validate_pulse_identifier("bad sink", "sink_name").is_err());
    assert!(validate_pulse_identifier("bad=sink", "sink_name").is_err());
    assert!(validate_pulse_identifier("bad\nsink", "sink_name").is_err());
    assert!(validate_pulse_identifier(&"a".repeat(129), "sink_name").is_err());

    assert_eq!(
        mic_backing_sink_name(DEFAULT_MIC_SOURCE_NAME).unwrap(),
        "audiofwd_mic_sink",
    );
    assert!(mic_backing_sink_name(&"a".repeat(123)).is_ok());
    assert!(mic_backing_sink_name(&"a".repeat(124)).is_err());
    assert!(mic_backing_sink_name("bad mic").is_err());

    assert!(validate_pulse_description("audiofwd").is_ok());
    assert!(validate_pulse_description("audiofwd-virtual:sink").is_ok());
    assert!(validate_pulse_description("").is_err());
    assert!(validate_pulse_description("has space").is_err());
    assert!(validate_pulse_description("has=eq").is_err());
    assert!(validate_pulse_description("has\"quote").is_err());
    assert!(validate_pulse_description("has\x07ctrl").is_err());

    assert!(validate_pulse_device("alsa_output.pci-0000_00_1f.3.analog-stereo").is_ok());
    assert!(validate_pulse_device("@DEFAULT_SINK@").is_ok());
    assert!(validate_pulse_device("").is_err());
    assert!(validate_pulse_device("bad device").is_err());
    assert!(validate_pulse_device("bad\tdevice").is_err());
}

#[test]
fn parse_short_devices_extracts_column_one_names() {
    let sample = "\
0\talsa_output.pci-0000_00_1f.3.analog-stereo\tPipeWire\ts32le 2ch 48000Hz\tIDLE\n\
54\taudiofwd_sink\tPipeWire\ts16le 2ch 48000Hz\tSUSPENDED\n\
\n";
    assert_eq!(
        parse_short_devices(sample),
        vec![
            "alsa_output.pci-0000_00_1f.3.analog-stereo",
            "audiofwd_sink"
        ],
    );
}

#[test]
fn ensure_persistent_null_sink_reuses_existing_without_loading() {
    let calls: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let outcome = ensure_persistent_null_sink_with("audiofwd_sink", "audiofwd", true, |args| {
        calls
            .borrow_mut()
            .push(args.iter().map(|s| (*s).to_string()).collect());
        Ok("42\taudiofwd_sink\tPipeWire\ts16le 2ch 48000Hz\tSUSPENDED\n".to_string())
    })
    .unwrap();

    assert_eq!(outcome, NullSinkOutcome::Reused);
    assert_eq!(calls.borrow().len(), 1);
    assert_eq!(calls.borrow()[0], vec!["list", "short", "sinks"]);
}

#[test]
fn ensure_persistent_null_sink_creates_and_optionally_sets_default() {
    let calls: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let outcome = ensure_persistent_null_sink_with("audiofwd_sink", "audiofwd", true, |args| {
        calls
            .borrow_mut()
            .push(args.iter().map(|s| (*s).to_string()).collect());
        match args[0] {
            "list" => Ok("0\tother_sink\tPipeWire\ts16le 2ch 48000Hz\tIDLE\n".to_string()),
            "load-module" => Ok("77\n".to_string()),
            "set-default-sink" => Ok(String::new()),
            other => panic!("unexpected pactl subcommand {other}"),
        }
    })
    .unwrap();

    assert_eq!(
        outcome,
        NullSinkOutcome::Created {
            module_id: Some(77)
        },
    );
    assert_eq!(
        *calls.borrow(),
        vec![
            vec!["list", "short", "sinks"],
            vec![
                "load-module",
                "module-null-sink",
                "sink_name=audiofwd_sink",
                "sink_properties=device.description=audiofwd",
                "rate=48000",
                "channels=2",
                "format=s16le",
            ],
            vec!["set-default-sink", "audiofwd_sink"],
        ],
    );

    // When set_default is false, set-default-sink must not be invoked.
    let no_default_calls: RefCell<Vec<String>> = RefCell::new(Vec::new());
    let outcome2 = ensure_persistent_null_sink_with("custom_sink", "custom", false, |args| {
        no_default_calls.borrow_mut().push(args[0].to_string());
        match args[0] {
            "list" => Ok(String::new()),
            "load-module" => Ok("12\n".to_string()),
            other => panic!("unexpected pactl subcommand {other}"),
        }
    })
    .unwrap();
    assert_eq!(
        outcome2,
        NullSinkOutcome::Created {
            module_id: Some(12)
        },
    );
    assert_eq!(*no_default_calls.borrow(), vec!["list", "load-module"]);

    // Invalid sink name must fail before calling pactl.
    let mut called = false;
    assert!(
        ensure_persistent_null_sink_with("bad name", "audiofwd", true, |_| {
            called = true;
            Ok(String::new())
        })
        .is_err()
    );
    assert!(!called);
}

#[test]
fn ensure_persistent_virtual_mic_reuses_when_both_exist() {
    let calls: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let outcome = ensure_persistent_virtual_mic_with(
        DEFAULT_MIC_SOURCE_NAME,
        DEFAULT_MIC_SOURCE_DESCRIPTION,
        "audiofwd_mic_sink",
        true,
        Some(DEFAULT_SINK_NAME),
        |args| {
            calls
                .borrow_mut()
                .push(args.iter().map(|s| (*s).to_string()).collect());
            match args[2] {
                "sources" => Ok(
                    "10\taudiofwd_mic\tPipeWire\tfloat32le 1ch 48000Hz\tSUSPENDED\n".to_string(),
                ),
                "sinks" => Ok(
                    "11\taudiofwd_mic_sink\tPipeWire\tfloat32le 1ch 48000Hz\tSUSPENDED\n"
                        .to_string(),
                ),
                other => panic!("unexpected list kind {other}"),
            }
        },
    )
    .unwrap();

    assert_eq!(outcome, VirtualMicOutcome::Reused);
    assert_eq!(
        *calls.borrow(),
        vec![
            vec!["list", "short", "sources"],
            vec!["list", "short", "sinks"],
        ],
    );
}

#[test]
fn ensure_persistent_virtual_mic_creates_and_restores_default_sink() {
    let calls: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let outcome = ensure_persistent_virtual_mic_with(
        DEFAULT_MIC_SOURCE_NAME,
        DEFAULT_MIC_SOURCE_DESCRIPTION,
        "audiofwd_mic_sink",
        true,
        Some(DEFAULT_SINK_NAME),
        |args| {
            calls
                .borrow_mut()
                .push(args.iter().map(|s| (*s).to_string()).collect());
            match args[0] {
                "list" => Ok(String::new()),
                "get-default-sink" => Ok("alsa_output.usb\n".to_string()),
                "load-module" if args[1] == "module-null-sink" => Ok("101\n".to_string()),
                "load-module" if args[1] == "module-remap-source" => Ok("102\n".to_string()),
                "set-default-sink" | "set-default-source" => Ok(String::new()),
                other => panic!("unexpected pactl command {other}"),
            }
        },
    )
    .unwrap();

    assert_eq!(
        outcome,
        VirtualMicOutcome::Created {
            sink_module_id: Some(101),
            source_module_id: Some(102),
        },
    );
    assert_eq!(
        *calls.borrow(),
        vec![
            vec!["list", "short", "sources"],
            vec!["list", "short", "sinks"],
            vec!["get-default-sink"],
            vec![
                "load-module",
                "module-null-sink",
                "sink_name=audiofwd_mic_sink",
                "rate=48000",
                "channels=1",
                "channel_map=mono",
                "sink_properties=device.description=audiofwd_mic_sink",
            ],
            vec!["set-default-sink", "alsa_output.usb"],
            vec![
                "load-module",
                "module-remap-source",
                "master=audiofwd_mic_sink.monitor",
                "source_name=audiofwd_mic",
                "rate=48000",
                "channels=1",
                "channel_map=mono",
                "source_properties=device.description=audiofwd_mic",
            ],
            vec!["set-default-source", "audiofwd_mic"],
        ],
    );

    // When get-default-sink returns empty/@DEFAULT_SINK@, falls back to preferred_default_sink
    // and skips set-default-source when set_default_source == false.
    let fallback_calls: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let outcome2 = ensure_persistent_virtual_mic_with(
        "custom_mic",
        "CustomMic",
        "custom_mic_sink",
        false,
        Some(DEFAULT_SINK_NAME),
        |args| {
            fallback_calls
                .borrow_mut()
                .push(args.iter().map(|s| (*s).to_string()).collect());
            match args[0] {
                "list" => Ok(String::new()),
                "get-default-sink" => Ok("@DEFAULT_SINK@\n".to_string()),
                "load-module" if args[1] == "module-null-sink" => Ok("201\n".to_string()),
                "load-module" if args[1] == "module-remap-source" => Ok("202\n".to_string()),
                "set-default-sink" => Ok(String::new()),
                other => panic!("unexpected pactl command {other}"),
            }
        },
    )
    .unwrap();
    assert_eq!(
        outcome2,
        VirtualMicOutcome::Created {
            sink_module_id: Some(201),
            source_module_id: Some(202),
        },
    );
    assert!(fallback_calls.borrow().contains(&vec![
        "set-default-sink".to_string(),
        DEFAULT_SINK_NAME.to_string()
    ]));
    assert!(
        !fallback_calls
            .borrow()
            .iter()
            .any(|c| c[0] == "set-default-source")
    );

    // If module-remap-source fails, the freshly loaded backing null sink is rolled back.
    let rollback_calls: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let err = ensure_persistent_virtual_mic_with(
        "fail_mic",
        "FailMic",
        "fail_mic_sink",
        true,
        Some(DEFAULT_SINK_NAME),
        |args| {
            rollback_calls
                .borrow_mut()
                .push(args.iter().map(|s| (*s).to_string()).collect());
            match args[0] {
                "list" => Ok(String::new()),
                "get-default-sink" => Ok("audiofwd_sink\n".to_string()),
                "load-module" if args[1] == "module-null-sink" => Ok("301\n".to_string()),
                "load-module" if args[1] == "module-remap-source" => {
                    bail!("simulated remap failure")
                },
                "set-default-sink" | "unload-module" => Ok(String::new()),
                other => panic!("unexpected pactl command {other}"),
            }
        },
    );
    assert!(err.is_err());
    assert!(
        rollback_calls
            .borrow()
            .contains(&vec!["unload-module".to_string(), "301".to_string()])
    );

    // Invalid identifiers fail before touching pactl.
    let mut called = false;
    assert!(
        ensure_persistent_virtual_mic_with("same", "same", "same", true, None, |_| {
            called = true;
            Ok(String::new())
        })
        .is_err()
    );
    assert!(!called);
}

#[cfg_attr(miri, ignore)]
#[test]
fn pulse_cli_capture_reads_exact_frames_stereo_and_mono_and_reaps_fast() {
    // 1. Stereo capture reading exact 3840-byte frame from a child process.
    let mut stereo_cmd = Command::new("sh");
    stereo_cmd.args(["-c", "head -c 3840 /dev/zero | tr '\\0' '\\1'"]);
    let mut cap = PulseCliCapture::spawn_command(stereo_cmd, ChannelLayout::Stereo).unwrap();
    assert_eq!(cap.layout(), ChannelLayout::Stereo);
    let mut wrong_buf = [0i16; MONO_FRAME_SAMPLES];
    assert!(cap.try_read_frame(&mut wrong_buf).is_err());

    let mut out = [0i16; FRAME_SAMPLES_INTERLEAVED];
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match cap.try_read_frame(&mut out).unwrap() {
            CaptureRead::Frame => break,
            CaptureRead::WouldBlock => {
                assert!(Instant::now() < deadline, "timed out reading stereo frame");
                let mut fds = [PollFd::new(cap.poll_fd(), PollFlags::POLLIN)];
                let _ = nix::poll::poll(&mut fds, PollTimeout::from(50u16));
            },
            CaptureRead::Eof => panic!("unexpected EOF before stereo frame"),
        }
    }
    assert!(out.iter().all(|&s| s == 0x0101));

    // 2. Mono capture reading exact 1920-byte frame from a child process.
    let mut mono_cmd = Command::new("sh");
    mono_cmd.args(["-c", "head -c 1920 /dev/zero | tr '\\0' '\\2'"]);
    let mut mono_cap = PulseCliCapture::spawn_command(mono_cmd, ChannelLayout::Mono).unwrap();
    assert_eq!(mono_cap.layout(), ChannelLayout::Mono);
    let mut mono_out = [0i16; MONO_FRAME_SAMPLES];
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match mono_cap.try_read_frame(&mut mono_out).unwrap() {
            CaptureRead::Frame => break,
            CaptureRead::WouldBlock => {
                assert!(Instant::now() < deadline, "timed out reading mono frame");
                let mut fds = [PollFd::new(mono_cap.poll_fd(), PollFlags::POLLIN)];
                let _ = nix::poll::poll(&mut fds, PollTimeout::from(50u16));
            },
            CaptureRead::Eof => panic!("unexpected EOF before mono frame"),
        }
    }
    assert!(mono_out.iter().all(|&s| s == 0x0202));

    // 3. Suspended child (produces zero output, sleeps) must reap promptly on Drop.
    let mut sleep_cmd = Command::new("sleep");
    sleep_cmd.arg("30");
    let suspended = PulseCliCapture::spawn_command(sleep_cmd, ChannelLayout::Mono).unwrap();
    let start = Instant::now();
    drop(suspended);
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "dropping suspended capture child took too long: {:?}",
        start.elapsed(),
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn pulse_cli_playback_lazy_starts_writes_and_pauses_cleanly() {
    for layout in [ChannelLayout::Stereo, ChannelLayout::Mono] {
        // Use `cat` as a real subprocess sink accepting raw bytes on stdin until EOF.
        let mut playback =
            PulseCliPlayback::from_command_spec("cat".to_string(), Vec::new(), layout);
        assert_eq!(playback.layout(), layout);
        assert!(!playback.is_active());

        let wrong_len = match layout {
            ChannelLayout::Stereo => MONO_FRAME_SAMPLES,
            ChannelLayout::Mono => FRAME_SAMPLES_INTERLEAVED,
        };
        assert!(playback.write_frame(&vec![0i16; wrong_len]).is_err());

        let frame = vec![42i16; layout.frame_samples()];
        playback.write_frame(&frame).unwrap();
        assert!(playback.is_active());

        let start = Instant::now();
        playback.pause_idle().unwrap();
        assert!(!playback.is_active());
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "pause_idle took too long: {:?}",
            start.elapsed(),
        );

        // Resuming after pause_idle spawns a fresh helper cleanly.
        playback.write_frame(&frame).unwrap();
        assert!(playback.is_active());
        playback.pause_idle().unwrap();
        assert!(!playback.is_active());
    }
}
