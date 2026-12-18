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

use std::io::Cursor;

use super::*;

fn sample_rgba_image(width: i32, height: i32) -> NotificationImage {
    let rowstride = width * 4;
    let data = vec![0xAA; (height * rowstride) as usize];
    NotificationImage {
        width,
        height,
        rowstride,
        has_alpha: true,
        bits_per_sample: 8,
        channels: 4,
        data,
    }
}

fn sample_notify_request() -> NotifyRequest {
    NotifyRequest {
        remote_id: 7,
        replaces_remote_id: 3,
        app_name: "Firefox".to_string(),
        app_icon: "firefox".to_string(),
        summary: "Download complete".to_string(),
        body: "report.pdf saved".to_string(),
        actions: vec![
            "default".to_string(),
            "Open".to_string(),
            "show".to_string(),
            "Show in folder".to_string(),
        ],
        hints: NotificationHints {
            urgency: Some(2),
            category: Some("transfer.complete".to_string()),
            desktop_entry: Some("firefox".to_string()),
            transient: Some(false),
            resident: Some(true),
            action_icons: Some(false),
            suppress_sound: Some(true),
            sound_name: Some("complete".to_string()),
            image_data: Some(sample_rgba_image(4, 3)),
            image_path: Some("dialog-information".to_string()),
        },
        expire_timeout: 5000,
    }
}

#[test]
fn header_roundtrip_and_invalid_magic() {
    let mut wire = Vec::new();
    write_header(&mut wire).unwrap();
    assert_eq!(wire, MAGIC_HEADER);

    read_header(&mut Cursor::new(&wire)).unwrap();

    let mut bad = wire.clone();
    bad[8] = 0x02;
    let err = read_header(&mut Cursor::new(&bad)).unwrap_err();
    assert!(matches!(err, ProtocolError::InvalidMagic(_)));
}

#[test]
fn all_frame_variants_roundtrip() {
    let frames = [
        Frame::ClientHello {
            capabilities: CAP_NOTIFICATIONS,
        },
        Frame::ServerHello {
            capabilities: CAP_NOTIFICATIONS,
        },
        Frame::Notify(sample_notify_request()),
        Frame::CloseNotification { remote_id: 42 },
        Frame::ActionInvoked {
            remote_id: 42,
            action_key: "open".to_string(),
        },
        Frame::NotificationClosed {
            remote_id: 42,
            reason: 2,
        },
        Frame::CapabilitiesUpdate {
            capabilities: vec![
                "body".to_string(),
                "actions".to_string(),
                "icon-static".to_string(),
            ],
        },
        Frame::Ping,
        Frame::Pong,
        Frame::Error("Something went wrong".to_string()),
    ];

    let mut wire = Vec::new();
    for frame in &frames {
        write_frame(&mut wire, frame).unwrap();
    }

    let mut cursor = Cursor::new(&wire);
    for expected in &frames {
        let decoded = read_frame(&mut cursor).unwrap();
        assert_eq!(&decoded, expected);
    }
    assert_eq!(cursor.position() as usize, wire.len());
}

#[test]
fn frame_decoder_handles_chunked_delivery_and_compaction() {
    let first = Frame::ClientHello {
        capabilities: CAP_NOTIFICATIONS,
    };
    let second = Frame::Notify(sample_notify_request());
    let third = Frame::Ping;

    let mut wire = Vec::new();
    encode_frame(&first, &mut wire).unwrap();
    encode_frame(&second, &mut wire).unwrap();
    encode_frame(&third, &mut wire).unwrap();

    let mut decoder = FrameDecoder::new();
    let mut decoded = Vec::new();
    for chunk in wire.chunks(3) {
        decoder.push_bytes(chunk).unwrap();
        while let Some(frame) = decoder.next_frame().unwrap() {
            decoded.push(frame);
        }
    }
    assert_eq!(decoded, vec![first, second, third]);
    assert_eq!(decoder.buffered_len(), 0);
}

#[test]
fn rejects_oversized_and_zero_length_headers_before_allocating() {
    // 2 MiB + 1 byte must be rejected immediately from the 4-byte header.
    let too_big = ((MAX_FRAME_LEN as u32) + 1).to_be_bytes();
    let err = read_frame(&mut Cursor::new(too_big)).unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::FrameTooLarge { len } if len == MAX_FRAME_LEN + 1
    ));

    let mut decoder = FrameDecoder::new();
    decoder.push_bytes(&too_big).unwrap();
    let err = decoder.next_frame().unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::FrameTooLarge { len } if len == MAX_FRAME_LEN + 1
    ));

    let zero_hdr = 0u32.to_be_bytes();
    assert!(matches!(
        read_frame(&mut Cursor::new(zero_hdr)),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    let mut decoder = FrameDecoder::new();
    decoder.push_bytes(&zero_hdr).unwrap();
    assert!(matches!(
        decoder.next_frame(),
        Err(ProtocolError::InvalidPayload { .. })
    ));
}

#[test]
fn frame_decoder_enforces_buffer_limit_and_compacts() {
    let mut decoder = FrameDecoder::with_max_buffer_bytes(64);
    let ping = encode_frame_vec(&Frame::Ping).unwrap();
    assert!(ping.len() < 32);

    // Repeated push+drain succeeds indefinitely under the small cap.
    for _ in 0..20 {
        decoder.push_bytes(&ping).unwrap();
        assert!(decoder.has_complete_frame());
        assert_eq!(decoder.next_frame().unwrap(), Some(Frame::Ping));
    }
    assert_eq!(decoder.buffered_len(), 0);

    // Pushing unconsumed bytes past the cap fails immediately without growing.
    let err = decoder.push_bytes(&[0u8; 65]).unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::BufferLimitExceeded {
            buffered: 65,
            limit: 64
        }
    ));
    assert_eq!(decoder.buffered_len(), 0);
}

#[test]
fn rejects_corrupt_cbor_and_trailing_bytes() {
    assert!(matches!(
        decode_frame_payload(&[0xFF, 0xFF]),
        Err(ProtocolError::InvalidPayload { .. })
    ));

    let mut encoded = encode_frame_vec(&Frame::Ping).unwrap();
    let mut payload = encoded[FRAME_HEADER_LEN..].to_vec();
    payload.push(0x00);
    assert!(matches!(
        decode_frame_payload(&payload),
        Err(ProtocolError::InvalidPayload { .. })
    ));

    // Re-encode with the trailing byte inside the length prefix.
    encoded.clear();
    encoded.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    encoded.extend_from_slice(&payload);
    assert!(matches!(
        read_frame(&mut Cursor::new(&encoded)),
        Err(ProtocolError::InvalidPayload { .. })
    ));
}

#[test]
fn max_size_512x512_rgba_image_fits_inside_frame_limit() {
    let img = sample_rgba_image(512, 512);
    assert_eq!(img.data.len(), MAX_IMAGE_BYTES);
    img.validate().unwrap();

    let mut req = sample_notify_request();
    req.hints.image_data = Some(img);
    let encoded = encode_frame_vec(&Frame::Notify(req.clone())).unwrap();
    let payload_len = encoded.len() - FRAME_HEADER_LEN;
    assert!(
        payload_len <= MAX_FRAME_LEN,
        "1 MiB RGBA image encoded to {payload_len} bytes (> {MAX_FRAME_LEN})",
    );
    // Native CBOR byte string keeps overhead tiny (well under 1.05 MiB).
    assert!(payload_len < MAX_IMAGE_BYTES + 4096);

    let decoded = read_frame(&mut Cursor::new(&encoded)).unwrap();
    assert_eq!(decoded, Frame::Notify(req));
}

#[test]
fn notification_image_validation_checks_bounds_stride_and_overflow() {
    // Valid RGB (3 channels, no alpha) with padded rowstride and unpadded last row.
    let rgb = NotificationImage {
        width: 3,
        height: 2,
        rowstride: 12,
        has_alpha: false,
        bits_per_sample: 8,
        channels: 3,
        data: vec![1u8; 12 + 9],
    };
    rgb.validate().unwrap();

    // Missing 1 byte from last row.
    let mut short = rgb.clone();
    short.data.pop();
    assert!(short.validate().is_err());

    // Dimension bounds.
    let mut zero_w = rgb.clone();
    zero_w.width = 0;
    assert!(zero_w.validate().is_err());

    let mut neg_h = rgb.clone();
    neg_h.height = -1;
    assert!(neg_h.validate().is_err());

    let mut huge_dim = sample_rgba_image(1, 1);
    huge_dim.width = MAX_IMAGE_DIM + 1;
    assert!(huge_dim.validate().is_err());

    // bits_per_sample != 8.
    let mut bps16 = rgb.clone();
    bps16.bits_per_sample = 16;
    assert!(bps16.validate().is_err());

    // channels mismatch with has_alpha.
    let mut bad_ch = rgb.clone();
    bad_ch.has_alpha = true;
    assert!(bad_ch.validate().is_err());

    // rowstride < width * channels.
    let mut small_stride = rgb;
    small_stride.rowstride = 8;
    assert!(small_stride.validate().is_err());

    // Huge rowstride on 1-row image rejected to protect local daemons.
    let huge_stride = NotificationImage {
        width: 1,
        height: 1,
        rowstride: i32::MAX,
        has_alpha: true,
        bits_per_sample: 8,
        channels: 4,
        data: vec![0; 4],
    };
    assert!(huge_stride.validate().is_err());

    // Data > 1 MiB.
    let mut over_cap = sample_rgba_image(512, 512);
    over_cap.data.push(0);
    assert!(over_cap.validate().is_err());
}

#[test]
fn frame_validation_rejects_invalid_fields() {
    let mut zero_id = sample_notify_request();
    zero_id.remote_id = 0;
    assert!(validate_frame(&Frame::Notify(zero_id)).is_err());

    let mut odd_actions = sample_notify_request();
    odd_actions.actions = vec!["only_key".to_string()];
    assert!(validate_frame(&Frame::Notify(odd_actions)).is_err());

    let mut too_many_actions = sample_notify_request();
    too_many_actions.actions = vec!["a".to_string(); MAX_ACTIONS_ENTRIES + 2];
    assert!(validate_frame(&Frame::Notify(too_many_actions)).is_err());

    let mut bad_urgency = sample_notify_request();
    bad_urgency.hints.urgency = Some(3);
    assert!(validate_frame(&Frame::Notify(bad_urgency)).is_err());

    let mut path_icon = sample_notify_request();
    path_icon.app_icon = "/usr/share/icons/foo.png".to_string();
    assert!(validate_frame(&Frame::Notify(path_icon)).is_err());

    let mut uri_image_path = sample_notify_request();
    uri_image_path.hints.image_path = Some("file:///tmp/secret.png".to_string());
    assert!(validate_frame(&Frame::Notify(uri_image_path)).is_err());

    for bad_ident in [
        "../evil",
        "/usr/share/applications/foo.desktop",
        "dir\\name",
        "file:foo",
        "bad name",
        "bad\nname",
        "",
    ] {
        let mut bad_de = sample_notify_request();
        bad_de.hints.desktop_entry = Some(bad_ident.to_string());
        assert!(
            validate_frame(&Frame::Notify(bad_de)).is_err(),
            "desktop_entry should reject {bad_ident:?}",
        );

        let mut bad_sound = sample_notify_request();
        bad_sound.hints.sound_name = Some(bad_ident.to_string());
        assert!(
            validate_frame(&Frame::Notify(bad_sound)).is_err(),
            "sound_name should reject {bad_ident:?}",
        );
    }

    assert!(validate_frame(&Frame::CloseNotification { remote_id: 0 }).is_err());
    assert!(
        validate_frame(&Frame::ActionInvoked {
            remote_id: 1,
            action_key: String::new(),
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::NotificationClosed {
            remote_id: 0,
            reason: 1,
        })
        .is_err()
    );
    assert!(
        validate_frame(&Frame::CapabilitiesUpdate {
            capabilities: vec!["bad\ncap".to_string()],
        })
        .is_err()
    );
}

#[test]
fn write_queue_enforces_cap_and_partial_flushes() {
    struct PartialWriter {
        max_per_write: usize,
        would_block_after: usize,
        writes: usize,
        out: Vec<u8>,
    }

    impl Write for PartialWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.writes >= self.would_block_after {
                return Err(io::Error::from(io::ErrorKind::WouldBlock));
            }
            self.writes += 1;
            let n = buf.len().min(self.max_per_write);
            self.out.extend_from_slice(&buf[..n]);
            Ok(n)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut q = WriteQueue::new(10);
    assert!(q.is_empty());
    assert!(q.enqueue(b"hello".to_vec()));
    assert!(q.enqueue(b"world".to_vec()));
    assert!(!q.enqueue(b"!".to_vec()));
    assert_eq!(q.queued_bytes(), 10);

    let mut writer = PartialWriter {
        max_per_write: 3,
        would_block_after: 2,
        writes: 0,
        out: Vec::new(),
    };
    q.flush_to(&mut writer).unwrap();
    assert_eq!(writer.out, b"hello");
    assert_eq!(q.queued_bytes(), 5);

    writer.would_block_after = 10;
    q.flush_to(&mut writer).unwrap();
    assert_eq!(writer.out, b"helloworld");
    assert!(q.is_empty());
}
