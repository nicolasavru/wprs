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
use std::time::Instant;

use super::*;
use crate::protocol::FRAME_PCM_BYTES;
use crate::protocol::FRAME_SAMPLES_INTERLEAVED;
use crate::protocol::MONO_FRAME_SAMPLES;

#[test]
fn pulse_identifier_description_and_device_validation() {
    assert!(validate_pulse_identifier("audiofwd_sink", "sink_name").is_ok());
    assert!(validate_pulse_identifier("sink-1.prod", "sink_name").is_ok());
    assert!(validate_pulse_identifier("", "sink_name").is_err());
    assert!(validate_pulse_identifier("-sink", "sink_name").is_err());
    assert!(validate_pulse_identifier("--server=evil", "sink_name").is_err());
    assert!(validate_pulse_identifier("bad sink", "sink_name").is_err());
    assert!(validate_pulse_identifier("bad=sink", "sink_name").is_err());
    assert!(validate_pulse_identifier("bad\nsink", "sink_name").is_err());
    assert!(validate_pulse_identifier(&"a".repeat(129), "sink_name").is_err());

    assert_eq!(
        mic_backing_sink_name("audiofwd_mic").unwrap(),
        "audiofwd_mic_sink",
    );
    assert!(mic_backing_sink_name("-bad").is_err());
    assert!(mic_backing_sink_name(&"a".repeat(124)).is_err());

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
fn ensure_persistent_null_sink_creates_with_priority_session_zero_and_double_dash() {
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
                "sink_properties=device.description=audiofwd priority.session=0",
                "rate=48000",
                "channels=2",
                "format=s16le",
            ],
            vec!["set-default-sink", "--", "audiofwd_sink"],
        ],
    );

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

    let mut called = false;
    assert!(
        ensure_persistent_null_sink_with("-bad-sink", "audiofwd", true, |_| {
            called = true;
            Ok(String::new())
        })
        .is_err()
    );
    assert!(!called);
}

#[test]
fn ensure_persistent_virtual_mic_sets_priority_session_zero_restores_sink_and_uses_double_dash() {
    let calls: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let outcome = ensure_persistent_virtual_mic_with(
        "audiofwd_mic",
        "audiofwd-mic",
        "audiofwd_mic_sink",
        true,
        Some("audiofwd_sink"),
        |args| {
            calls
                .borrow_mut()
                .push(args.iter().map(|s| (*s).to_string()).collect());
            match (args[0], args.get(1).copied()) {
                ("list", Some("short")) => Ok("0\taudiofwd_sink\tPipeWire\n".to_string()),
                ("get-default-sink", None) => Ok("audiofwd_sink\n".to_string()),
                ("load-module", Some("module-null-sink")) => Ok("101\n".to_string()),
                ("set-default-sink", Some("--")) => Ok(String::new()),
                ("load-module", Some("module-remap-source")) => Ok("102\n".to_string()),
                ("set-default-source", Some("--")) => Ok(String::new()),
                other => panic!("unexpected pactl call {other:?}"),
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
                "sink_properties=device.description=audiofwd_mic_sink priority.session=0 node.passive=true",
            ],
            vec!["set-default-sink", "--", "audiofwd_sink"],
            vec![
                "load-module",
                "module-remap-source",
                "master=audiofwd_mic_sink.monitor",
                "source_name=audiofwd_mic",
                "rate=48000",
                "channels=1",
                "channel_map=mono",
                "source_properties=device.description=audiofwd-mic",
            ],
            vec!["set-default-source", "--", "audiofwd_mic"],
        ],
    );

    // Reuses cleanly when both source and backing sink already exist.
    let reuse_calls: RefCell<usize> = RefCell::new(0);
    let reused = ensure_persistent_virtual_mic_with(
        "audiofwd_mic",
        "audiofwd-mic",
        "audiofwd_mic_sink",
        true,
        None,
        |args| {
            *reuse_calls.borrow_mut() += 1;
            match args[2] {
                "sources" => Ok("1\taudiofwd_mic\tPipeWire\n".to_string()),
                "sinks" => Ok("2\taudiofwd_mic_sink\tPipeWire\n".to_string()),
                other => panic!("unexpected list {other}"),
            }
        },
    )
    .unwrap();
    assert_eq!(reused, VirtualMicOutcome::Reused);
    assert_eq!(*reuse_calls.borrow(), 2);
}

#[test]
fn mono_mic_capture_args_include_phone_role_echo_cancel_and_pipewire_latency() {
    assert_eq!(pipewire_latency_env(FrameDuration::Ms10), "480/48000");
    assert_eq!(pipewire_latency_env(FrameDuration::Ms20), "960/48000");

    let mic_args = build_capture_args(
        Some("alsa_input.usb"),
        ChannelLayout::Mono,
        FrameDuration::Ms10,
        "audiofwd-mic-capture",
    );
    assert!(mic_args.iter().any(|arg| arg == "--channels=1"));
    assert!(mic_args.iter().any(|arg| arg == "--latency-msec=10"));
    assert!(
        mic_args
            .iter()
            .any(|arg| arg == "--property=media.role=phone")
    );
    assert!(
        mic_args
            .iter()
            .any(|arg| arg == "--property=filter.want=echo-cancel")
    );
    assert!(mic_args.iter().any(|arg| arg == "--device=alsa_input.usb"));

    let stereo_args = build_capture_args(
        Some("audiofwd_sink.monitor"),
        ChannelLayout::Stereo,
        FrameDuration::Ms20,
        "audiofwd-capture",
    );
    assert!(stereo_args.iter().any(|arg| arg == "--channels=2"));
    assert!(
        !stereo_args
            .iter()
            .any(|arg| arg == "--property=media.role=phone")
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn configure_child_process_scrubs_systemd_env_vars() {
    let mut cmd = Command::new("sh");
    cmd.env("LISTEN_PID", "99999")
        .env("LISTEN_FDS", "1")
        .env("LISTEN_FDNAMES", "audiofwdd.socket")
        .env("NOTIFY_SOCKET", "/run/fake-notify")
        .args([
            "-c",
            "printf '%s|%s|%s|%s' \"$LISTEN_PID\" \"$LISTEN_FDS\" \"$LISTEN_FDNAMES\" \"$NOTIFY_SOCKET\"",
        ]);
    configure_child_process(&mut cmd);
    let output = cmd.output().unwrap();
    assert!(output.status.success());
    assert_eq!(String::from_utf8_lossy(&output.stdout), "|||");
}

#[cfg_attr(miri, ignore)]
#[test]
fn pulse_cli_capture_reads_exact_frame_and_drops_nonblocking() {
    let mut cmd = Command::new("sh");
    cmd.args(["-c", "head -c 3840 /dev/zero | tr '\\0' '\\1'"]);
    let mut cap =
        PulseCliCapture::spawn_command(cmd, ChannelLayout::Stereo, FRAME_PCM_BYTES).unwrap();
    let mut out = [0i16; FRAME_SAMPLES_INTERLEAVED];
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match cap.try_read_frame(&mut out).unwrap() {
            CaptureRead::Frame => break,
            CaptureRead::WouldBlock => {
                assert!(Instant::now() < deadline, "timed out reading frame");
                let mut fds = [PollFd::new(cap.poll_fd(), PollFlags::POLLIN)];
                let _ = nix::poll::poll(&mut fds, PollTimeout::from(50u16));
            },
            CaptureRead::Eof => panic!("unexpected EOF before frame"),
        }
    }
    assert!(out.iter().all(|&s| s == 0x0101));

    let mut sleep_cmd = Command::new("sleep");
    sleep_cmd.arg("30");
    let suspended =
        PulseCliCapture::spawn_command(sleep_cmd, ChannelLayout::Stereo, FRAME_PCM_BYTES).unwrap();
    let start = Instant::now();
    drop(suspended);
    assert!(
        start.elapsed() < Duration::from_millis(100),
        "dropping suspended capture child blocked event loop: {:?}",
        start.elapsed(),
    );
}

#[cfg_attr(miri, ignore)]
#[test]
fn pulse_cli_playback_lazy_starts_pauses_nonblocking_and_backs_off_on_exit() {
    let mut playback =
        PulseCliPlayback::from_command_spec("cat".to_string(), Vec::new(), ChannelLayout::Stereo);
    assert!(!playback.is_active());

    let frame = [42i16; FRAME_SAMPLES_INTERLEAVED];
    playback.write_frame(&frame).unwrap();
    assert!(playback.is_active());

    let start = Instant::now();
    playback.pause_idle().unwrap();
    assert!(!playback.is_active());
    assert!(
        start.elapsed() < Duration::from_millis(100),
        "pause_idle blocked event loop: {:?}",
        start.elapsed(),
    );

    // Mono virtual-mic playback also pauses non-blockingly!
    let mut mono_sluggish = PulseCliPlayback::from_command_spec(
        "sleep".to_string(),
        vec!["30".to_string()],
        ChannelLayout::Mono,
    );
    let mono_frame = [7i16; MONO_FRAME_SAMPLES];
    mono_sluggish.write_frame(&mono_frame).unwrap();
    let start = Instant::now();
    mono_sluggish.pause_idle().unwrap();
    assert!(
        start.elapsed() < Duration::from_millis(100),
        "pause_idle on sluggish mono child blocked event loop: {:?}",
        start.elapsed(),
    );

    // Failing helper backs off instead of spinning at 50 fork+exec/sec.
    let mut failing = PulseCliPlayback::from_command_spec(
        "sh".to_string(),
        vec!["-c".to_string(), "echo boom >&2; exit 1".to_string()],
        ChannelLayout::Stereo,
    );
    let mut hit_err = false;
    for _ in 0..20 {
        if failing.write_frame(&frame).is_err() {
            hit_err = true;
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    assert!(hit_err, "expected failing helper to surface pipe error");
    assert!(!failing.is_active());
    assert!(failing.next_spawn_allowed_at.is_some());

    for _ in 0..5 {
        failing.write_frame(&frame).unwrap();
        assert!(!failing.is_active());
    }
}
