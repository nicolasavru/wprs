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

use std::hint::black_box;
use std::time::Duration;

use audiofwd::jitter::HARD_MAX_JITTER_FRAMES;
use audiofwd::jitter::JitterBuffer;
use audiofwd::jitter::JitterConfig;
use audiofwd::protocol as audio_proto;
use audiofwd::spa_pod;
use fidofwd::ctaphid;
use fidofwd::ctaphid::CTAPHID_CBOR;
use fidofwd::ctaphid::CTAPHID_LOCK;
use fidofwd::ctaphid::CTAPHID_MSG;
use fidofwd::ctaphid::CTAPHID_VENDOR_FIRST;
use fidofwd::ctaphid::CommandPolicy;
use fidofwd::ctaphid::CtapHidMessage;
use fidofwd::ctaphid::CtapHidReassembler;
use fidofwd::ctaphid::CtapHidTracker;
use fidofwd::ctaphid::HostPacketAction;
use fidofwd::protocol as fido_proto;
use shellfwd::fontconfig;
use shellfwd::notifications;
use shellfwd::protocol as shell_proto;
use shellfwd::theme;
use shellfwd::tray;

fn is_forbidden_display_char(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{061C}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
        )
}

fn fuzz_fidofwd_frames(data: &[u8]) {
    let mut decoder = fido_proto::FrameDecoder::new();
    let mut pos = 0usize;
    let mut step = 1usize;
    while pos < data.len() {
        let end = (pos + step).min(data.len());
        let chunk = &data[pos..end];
        pos = end;
        step = (step * 3) % 29 + 1;
        if decoder.push_bytes(chunk).is_err() {
            assert!(
                decoder.buffered_len() <= fido_proto::MAX_DECODER_BUFFER_BYTES,
                "fidofwd FrameDecoder exceeded MAX_DECODER_BUFFER_BYTES"
            );
            break;
        }
        assert!(
            decoder.buffered_len() <= fido_proto::MAX_DECODER_BUFFER_BYTES,
            "fidofwd FrameDecoder exceeded MAX_DECODER_BUFFER_BYTES"
        );
        loop {
            match decoder.next_frame() {
                Ok(Some(frame)) => {
                    let wire = fido_proto::encode_frame_vec(&frame)
                        .expect("decoded fidofwd Frame must serialize");
                    let reparsed = fido_proto::read_frame(&mut wire.as_slice())
                        .expect("serialized fidofwd Frame must round-trip");
                    assert_eq!(reparsed, frame);
                },
                Ok(None) => break,
                Err(_) => return,
            }
        }
    }

    if let Some((&kind, payload)) = data.split_first() {
        drop(fido_proto::decode_frame_payload(kind, payload));
    }
    let text = String::from_utf8_lossy(data);
    let label = fido_proto::sanitize_product_label(&text);
    assert!(label.len() <= fido_proto::MAX_PRODUCT_LABEL_LEN);
    let err_msg = fido_proto::sanitize_error_message(&text);
    assert!(err_msg.len() <= fido_proto::MAX_ERROR_MESSAGE_LEN);
}

fn fuzz_fidofwd_ctaphid(data: &[u8]) {
    let Some((&flags, rest)) = data.split_first() else {
        return;
    };
    let policy = CommandPolicy {
        allow_client_pin: (flags & 0x01) != 0,
        allow_admin_commands: (flags & 0x02) != 0,
    };

    let mut reassembler = CtapHidReassembler::new();
    let mut tracker = CtapHidTracker::new();
    let mut strict_tracker = CtapHidTracker::new();
    let strict_policy = CommandPolicy::default();

    let mut cursor = rest;
    for _ in 0..32 {
        let Some((&dir, tail)) = cursor.split_first() else {
            break;
        };
        if tail.len() < fido_proto::HID_REPORT_LEN {
            break;
        }
        let pkt: [u8; fido_proto::HID_REPORT_LEN] = tail[..fido_proto::HID_REPORT_LEN]
            .try_into()
            .expect("64-byte slice");
        cursor = &tail[fido_proto::HID_REPORT_LEN..];

        if dir & 0x01 == 0 {
            if let Some(msg) = reassembler.push_packet(&pkt)
                && let Some(inspected) = ctaphid::inspect_host_message(&msg)
            {
                assert!(
                    !inspected
                        .prompt
                        .rp_id
                        .as_deref()
                        .is_some_and(|s| s.chars().any(is_forbidden_display_char)),
                    "sanitized rp_id must not contain control or bidi chars"
                );
            }
            assert!(
                reassembler.in_flight_len() <= ctaphid::MAX_CONCURRENT_CIDS,
                "CtapHidReassembler exceeded MAX_CONCURRENT_CIDS"
            );

            let action = tracker.filter_and_track_host_packet(&pkt, policy);
            black_box(action);

            // Under default strict allowlist policy, destructive admin CTAP2 commands,
            // CTAPHID_LOCK, and vendor commands (0xC0..=0xFF) must never be forwarded.
            let strict_action = strict_tracker.filter_and_track_host_packet(&pkt, strict_policy);
            if let HostPacketAction::Forward { packets, .. } = &strict_action
                && let Some(first) = packets.first()
            {
                let cmd = first[4];
                assert_ne!(cmd, CTAPHID_LOCK, "strict policy forwarded CTAPHID_LOCK");
                assert!(
                    cmd < CTAPHID_VENDOR_FIRST,
                    "strict policy forwarded vendor CTAPHID command 0x{cmd:02x}"
                );
                if cmd == CTAPHID_CBOR {
                    let bcnt = usize::from(u16::from_be_bytes([first[5], first[6]]));
                    if bcnt > 0 {
                        let ctap2_cmd = first[7];
                        assert!(
                            !matches!(ctap2_cmd, 0x07 | 0x09 | 0x0A | 0x0C | 0x0D | 0x41),
                            "strict policy forwarded destructive CTAP2 command 0x{ctap2_cmd:02x}"
                        );
                    }
                }
            }
        } else {
            drop(tracker.on_device_packet(&pkt));
            drop(strict_tracker.on_device_packet(&pkt));
        }
    }

    // Direct CBOR map parser + display text sanitization + U2F APDU inspection.
    if let Ok(entries) = ctaphid::parse_canonical_cbor_map(rest) {
        black_box(entries.len());
    }
    let msg_cbor = CtapHidMessage {
        cid: 1,
        cmd: CTAPHID_CBOR,
        payload: rest[..rest.len().min(ctaphid::MAX_CTAPHID_PAYLOAD)].to_vec(),
    };
    black_box(ctaphid::inspect_host_message(&msg_cbor));
    let msg_u2f = CtapHidMessage {
        cid: 1,
        cmd: CTAPHID_MSG,
        payload: rest[..rest.len().min(ctaphid::MAX_CTAPHID_PAYLOAD)].to_vec(),
    };
    black_box(ctaphid::inspect_host_message(&msg_u2f));

    let text = String::from_utf8_lossy(rest);
    let max_chars = usize::from(flags >> 2) + 1;
    let sanitized = ctaphid::sanitize_display_text(&text, max_chars);
    assert!(sanitized.chars().count() <= max_chars);
    assert!(!sanitized.chars().any(is_forbidden_display_char));
}

fn fuzz_audiofwd(data: &[u8]) {
    let Some((&sub, rest)) = data.split_first() else {
        return;
    };
    match sub % 4 {
        0 => {
            let mut decoder = audio_proto::FrameDecoder::new();
            let mut pos = 0usize;
            let mut step = 1usize;
            while pos < rest.len() {
                let end = (pos + step).min(rest.len());
                let chunk = &rest[pos..end];
                pos = end;
                step = (step * 5) % 41 + 1;
                if decoder.push_bytes(chunk).is_err() {
                    assert!(decoder.buffered_len() <= audio_proto::MAX_DECODER_BUFFER_BYTES);
                    break;
                }
                assert!(decoder.buffered_len() <= audio_proto::MAX_DECODER_BUFFER_BYTES);
                loop {
                    match decoder.next_frame() {
                        Ok(Some(frame)) => {
                            let wire = audio_proto::encode_frame_vec(&frame)
                                .expect("decoded audiofwd Frame must serialize");
                            let reparsed = audio_proto::read_frame(&mut wire.as_slice())
                                .expect("serialized audiofwd Frame must round-trip");
                            assert_eq!(reparsed, frame);
                        },
                        Ok(None) => break,
                        Err(_) => return,
                    }
                }
            }
            if let Some((&kind, payload)) = rest.split_first() {
                drop(audio_proto::decode_frame_payload(kind, payload));
            }
        },
        1 => {
            if let Ok(frame) = audio_proto::decode_audio_datagram(rest) {
                black_box(frame);
            }
            let text = String::from_utf8_lossy(rest);
            let sanitized = audio_proto::sanitize_error_message(&text);
            assert!(!sanitized.contains('\0'));
        },
        2 => {
            let Ok(cfg) = JitterConfig::try_new(2, 16, 4, 3) else {
                return;
            };
            let mut jb = JitterBuffer::new(cfg);
            let mut now_ms = 0u64;
            let mut cursor = rest;
            for _ in 0..96 {
                let Some((&op, tail)) = cursor.split_first() else {
                    break;
                };
                cursor = tail;
                match op % 5 {
                    0 => {
                        if cursor.len() < 5 {
                            break;
                        }
                        let seq = u32::from_le_bytes(cursor[0..4].try_into().expect("4 bytes"));
                        let dt = u64::from(cursor[4]);
                        cursor = &cursor[5..];
                        now_ms = now_ms.saturating_add(dt);
                        jb.push_audio(seq, vec![0xFC, 0xFF, 0xFE], Duration::from_millis(now_ms));
                    },
                    1 => {
                        if cursor.len() < 4 {
                            break;
                        }
                        let seq = u32::from_le_bytes(cursor[0..4].try_into().expect("4 bytes"));
                        cursor = &cursor[4..];
                        jb.push_silence(seq, Duration::from_millis(now_ms));
                    },
                    2 => {
                        black_box(jb.tick_playout());
                    },
                    3 => {
                        let extra = usize::from(op >> 4);
                        jb.set_extra_target_frames(extra);
                    },
                    _ => {
                        let threshold = u64::from(op);
                        jb.drop_stale_audio(|ts| ts < threshold);
                    },
                }
                assert!(
                    jb.buffered_audio_frames() <= HARD_MAX_JITTER_FRAMES,
                    "JitterBuffer exceeded HARD_MAX_JITTER_FRAMES"
                );
            }
        },
        _ => {
            drop(spa_pod::parse_audio_format(rest));
        },
    }
}

fn fuzz_shellfwd(data: &[u8]) {
    let Some((&sub, rest)) = data.split_first() else {
        return;
    };
    match sub % 4 {
        0 => {
            let mut decoder = shell_proto::FrameDecoder::new();
            let mut pos = 0usize;
            let mut step = 1usize;
            while pos < rest.len() {
                let end = (pos + step).min(rest.len());
                let chunk = &rest[pos..end];
                pos = end;
                step = (step * 7) % 53 + 1;
                if decoder.push_bytes(chunk).is_err() {
                    assert!(decoder.buffered_len() <= shell_proto::MAX_DECODER_BUFFER_BYTES);
                    break;
                }
                assert!(decoder.buffered_len() <= shell_proto::MAX_DECODER_BUFFER_BYTES);
                loop {
                    match decoder.next_frame() {
                        Ok(Some(frame)) => {
                            assert!(
                                shell_proto::validate_frame(&frame).is_ok(),
                                "shellfwd FrameDecoder returned invalid Frame"
                            );
                            let wire = shell_proto::encode_frame_vec(&frame)
                                .expect("validated shellfwd Frame must serialize");
                            let reparsed = shell_proto::read_frame(&mut wire.as_slice())
                                .expect("serialized shellfwd Frame must round-trip");
                            assert_eq!(reparsed, frame);
                        },
                        Ok(None) => break,
                        Err(_) => return,
                    }
                }
            }
            if let Ok(frame) = shell_proto::decode_frame_payload(rest) {
                assert!(shell_proto::validate_frame(&frame).is_ok());
                let mut wire = Vec::new();
                shell_proto::encode_frame(&frame, &mut wire)
                    .expect("validated shellfwd Frame must encode");
            }
        },
        1 => {
            let text = String::from_utf8_lossy(rest);
            let escaped = notifications::escape_notification_body(&text);
            assert!(
                !escaped.contains('<') && !escaped.contains('>'),
                "escaped notification body must not contain raw HTML angle brackets"
            );
            let mut parts = text.split('\x1f');
            let app_name = parts.next().unwrap_or("");
            let app_icon = parts.next().unwrap_or("");
            let summary = parts.next().unwrap_or("");
            let body = parts.next().unwrap_or("");
            let desktop_entry = parts.next().map(str::to_string);
            let sound_name = parts.next().map(str::to_string);
            let category = parts.next().map(str::to_string);
            let actions: Vec<String> = parts.take(16).map(str::to_string).collect();

            let hints = shell_proto::NotificationHints {
                desktop_entry,
                sound_name,
                category,
                ..shell_proto::NotificationHints::default()
            };
            let req = notifications::build_notify_request(
                1, 0, app_name, app_icon, summary, body, actions, hints, -1,
            );
            assert!(
                req.hints
                    .desktop_entry
                    .as_deref()
                    .is_none_or(shell_proto::is_safe_hint_identifier)
            );
            assert!(
                req.hints
                    .sound_name
                    .as_deref()
                    .is_none_or(shell_proto::is_safe_hint_identifier)
            );
            assert!(
                req.app_icon.is_empty() || shell_proto::is_safe_icon_name(&req.app_icon),
                "sanitized app_icon must satisfy is_safe_icon_name"
            );
            assert!(
                shell_proto::validate_frame(&shell_proto::Frame::Notify(req)).is_ok(),
                "build_notify_request must always produce a valid Notify frame"
            );
            drop(notifications::sanitize_capabilities(
                text.lines().take(32).map(str::to_string).collect(),
            ));
        },
        2 => {
            drop(tray::decode_png_to_tray_pixmap(rest));
            let text = String::from_utf8_lossy(rest);
            let (service, sender) = text.split_once('\n').unwrap_or((&text, ":1.42"));
            drop(tray::parse_sni_service_arg(service, sender));
            black_box(tray::is_valid_dbus_object_path(service));
            black_box(tray::is_valid_dbus_bus_name(sender));
            black_box(tray::sanitize_scroll_orientation(service));
            black_box(tray::sanitize_menu_event_id(service));
            if let Ok(snapshot) = ciborium::from_reader::<shell_proto::TrayItemSnapshot, _>(rest) {
                let sanitized = tray::sanitize_tray_item_snapshot(snapshot);
                black_box(
                    shell_proto::validate_frame(&shell_proto::Frame::TrayItemUpsert(sanitized))
                        .is_ok(),
                );
            }
            if let Ok(menu) = ciborium::from_reader::<shell_proto::TrayMenuSnapshot, _>(rest) {
                let sanitized = tray::sanitize_tray_menu_snapshot(menu);
                black_box(
                    shell_proto::validate_frame(&shell_proto::Frame::TrayMenuUpdate(sanitized))
                        .is_ok(),
                );
            }
        },
        _ => {
            if let Ok(raw_settings) =
                ciborium::from_reader::<shell_proto::AppearanceSettings, _>(rest)
            {
                let clean = theme::sanitize_appearance_settings(raw_settings);
                let xml = fontconfig::render_fontconfig_overlay_xml(&clean);
                assert!(xml.contains("<fontconfig>"));
            }
            let text = String::from_utf8_lossy(rest);
            let (pat, ns) = text
                .split_once('\n')
                .unwrap_or((&text, "org.freedesktop.appearance"));
            black_box(theme::namespace_matches(pat, ns));
        },
    }
}

pub fn fuzz(data: &[u8]) {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    match selector % 4 {
        0 => fuzz_fidofwd_frames(rest),
        1 => fuzz_fidofwd_ctaphid(rest),
        2 => fuzz_audiofwd(rest),
        _ => fuzz_shellfwd(rest),
    }
}
