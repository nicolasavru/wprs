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

struct ShortWriter {
    max_per_write: usize,
    written: Vec<u8>,
    block_after_writes: usize,
    writes: usize,
}

impl Write for ShortWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.writes >= self.block_after_writes {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, "would block"));
        }
        self.writes += 1;
        let n = buf.len().min(self.max_per_write);
        self.written.extend_from_slice(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn header_roundtrip_and_invalid_magic() {
    let mut wire = Vec::new();
    write_header(&mut wire).unwrap();
    assert_eq!(wire, MAGIC_HEADER);

    let mut cur = Cursor::new(&wire);
    read_header(&mut cur).unwrap();

    let mut bad = *MAGIC_HEADER;
    bad[7] = 0x02;
    let err = read_header(&mut Cursor::new(&bad)).unwrap_err();
    assert!(matches!(err, ProtocolError::InvalidMagic(got) if got == bad));

    let err = read_header(&mut Cursor::new(&MAGIC_HEADER[..4])).unwrap_err();
    assert!(matches!(err, ProtocolError::UnexpectedEof));
}

#[test]
fn all_frame_variants_roundtrip() {
    let mut out_report = [0u8; HID_REPORT_LEN];
    let mut in_report = [0u8; HID_REPORT_LEN];
    for i in 0..HID_REPORT_LEN {
        out_report[i] = i as u8;
        in_report[i] = (0xFF - i) as u8;
    }

    let frames = [
        Frame::Hello(HelloMetadata::new(
            Some("YubiKey 5C NFC"),
            Some((0x1050, 0x0407)),
        )),
        Frame::Hello(HelloMetadata::new(None, None)),
        Frame::DeviceReady,
        Frame::Error("Session limit reached.".to_string()),
        Frame::HidOut(out_report),
        Frame::HidIn(in_report),
        Frame::Ping,
        Frame::Pong,
    ];

    for frame in &frames {
        let mut wire = Vec::new();
        write_frame(&mut wire, frame).unwrap();
        let decoded = read_frame(&mut Cursor::new(&wire)).unwrap();
        assert_eq!(&decoded, frame);
    }
}

#[test]
fn sanitize_product_label_strips_controls_and_caps_length() {
    assert_eq!(
        sanitize_product_label("  YubiKey\t\n\x005C   NFC \u{202E}evil  "),
        "YubiKey5C NFC evil",
    );

    let long = "A".repeat(100);
    let sanitized = sanitize_product_label(&long);
    assert_eq!(sanitized.len(), MAX_PRODUCT_LABEL_LEN);
    assert!(sanitized.bytes().all(|b| b == b'A'));
}

#[test]
fn sanitize_error_message_caps_utf8_safely() {
    let raw = format!("err:\x07\n{}", "é".repeat(200));
    let sanitized = sanitize_error_message(&raw);
    assert!(sanitized.len() <= MAX_ERROR_MESSAGE_LEN);
    assert!(!sanitized.chars().any(char::is_control));
}

#[test]
fn decoder_rejects_oversized_and_malformed_frames() {
    // Payload length 257 > MAX_PAYLOAD_LEN.
    let err = read_frame(&mut Cursor::new(&[KIND_ERROR, 0x01, 0x01])).unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::PayloadTooLarge {
            kind: KIND_ERROR,
            len: 257
        }
    ));

    // Unknown frame kind.
    let err = read_frame(&mut Cursor::new(&[0xFE, 0x00, 0x00])).unwrap_err();
    assert!(matches!(err, ProtocolError::UnknownFrameKind(0xFE)));

    // HidOut with 63 bytes or 65 bytes must be rejected.
    let err = decode_frame_payload(KIND_HID_OUT, &[0u8; 63]).unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::InvalidPayload {
            kind: KIND_HID_OUT,
            ..
        }
    ));
    let err = decode_frame_payload(KIND_HID_IN, &[0u8; 65]).unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::InvalidPayload {
            kind: KIND_HID_IN,
            ..
        }
    ));

    // Hello with unknown flags, oversized label_len, trailing bytes, or control chars.
    assert!(matches!(
        decode_frame_payload(KIND_HELLO, &[0x02, 0, 0, 0, 0, 0]),
        Err(ProtocolError::InvalidPayload {
            kind: KIND_HELLO,
            ..
        })
    ));
    assert!(matches!(
        decode_frame_payload(KIND_HELLO, &[0x00, 0, 0, 0, 0, 65]),
        Err(ProtocolError::InvalidPayload {
            kind: KIND_HELLO,
            ..
        })
    ));
    assert!(matches!(
        decode_frame_payload(KIND_HELLO, &[0x00, 0, 0, 0, 0, 1, b'\n']),
        Err(ProtocolError::InvalidPayload {
            kind: KIND_HELLO,
            ..
        })
    ));
    assert!(matches!(
        decode_frame_payload(KIND_HELLO, &[0x00, 0, 0, 0, 0, 1, b'a', b'b']),
        Err(ProtocolError::InvalidPayload {
            kind: KIND_HELLO,
            ..
        })
    ));

    // Empty-payload frames with stray payload bytes.
    for kind in [KIND_DEVICE_READY, KIND_PING, KIND_PONG] {
        assert!(matches!(
            decode_frame_payload(kind, &[0x00]),
            Err(ProtocolError::InvalidPayload { .. })
        ));
    }

    // Invalid UTF-8 in Error frame.
    assert!(matches!(
        decode_frame_payload(KIND_ERROR, &[0xFF, 0xFE]),
        Err(ProtocolError::InvalidPayload {
            kind: KIND_ERROR,
            ..
        })
    ));
}

#[test]
fn incremental_frame_decoder_handles_byte_by_byte_and_pipelining() {
    let f1 = Frame::Ping;
    let f2 = Frame::HidOut([0xAB; HID_REPORT_LEN]);
    let f3 = Frame::Hello(HelloMetadata::new(Some("TestKey"), Some((0x1209, 0xF1D0))));

    let mut wire = Vec::new();
    encode_frame(&f1, &mut wire).unwrap();
    encode_frame(&f2, &mut wire).unwrap();
    encode_frame(&f3, &mut wire).unwrap();

    let mut decoder = FrameDecoder::new();
    let mut decoded = Vec::new();
    for &byte in &wire {
        decoder.push_bytes(&[byte]).unwrap();
        while let Some(frame) = decoder.next_frame().unwrap() {
            decoded.push(frame);
        }
    }
    assert_eq!(decoded, vec![f1.clone(), f2.clone(), f3.clone()]);
    assert_eq!(decoder.buffered_len(), 0);

    // Push all frames in one shot and drain all of them.
    decoder.push_bytes(&wire).unwrap();
    let mut batch = Vec::new();
    while let Some(frame) = decoder.next_frame().unwrap() {
        batch.push(frame);
    }
    assert_eq!(batch, vec![f1, f2, f3]);
    assert_eq!(decoder.buffered_len(), 0);
}

#[test]
fn frame_decoder_enforces_buffer_cap_and_compacts_consumed_prefix() {
    let mut decoder = FrameDecoder::new();
    assert_eq!(decoder.remaining_capacity(), MAX_DECODER_BUFFER_BYTES);
    assert!(!decoder.has_complete_frame());

    // Repeatedly feed valid frames up to well past MAX_DECODER_BUFFER_BYTES
    // while draining, proving consumed prefix compaction prevents false overflow.
    let hid_frame = Frame::HidOut([0x5A; HID_REPORT_LEN]);
    let encoded = encode_frame_vec(&hid_frame).unwrap();
    for _ in 0..200 {
        decoder.push_bytes(&encoded).unwrap();
        assert!(decoder.has_complete_frame());
        assert_eq!(decoder.next_frame().unwrap(), Some(hid_frame.clone()));
    }
    assert_eq!(decoder.buffered_len(), 0);
    assert!(!decoder.has_complete_frame());

    // Pushing more unconsumed bytes than MAX_DECODER_BUFFER_BYTES fails loudly.
    let half = vec![0u8; MAX_DECODER_BUFFER_BYTES / 2];
    decoder.push_bytes(&half).unwrap();
    decoder.push_bytes(&half).unwrap();
    assert_eq!(decoder.remaining_capacity(), 0);
    let err = decoder.push_bytes(&[0x01]).unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::BufferOverflow {
            buffered,
            incoming: 1,
            max,
        } if buffered == MAX_DECODER_BUFFER_BYTES && max == MAX_DECODER_BUFFER_BYTES
    ));
}

#[test]
fn write_queue_enforces_cap_and_handles_partial_writes() {
    let mut queue = WriteQueue::new(16);
    assert!(queue.enqueue(vec![1, 2, 3, 4, 5, 6, 7, 8]));
    assert!(queue.enqueue(vec![9, 10, 11, 12, 13, 14, 15, 16]));
    assert!(!queue.enqueue(vec![17]));
    assert_eq!(queue.queued_bytes(), 16);

    let mut writer = ShortWriter {
        max_per_write: 3,
        written: Vec::new(),
        block_after_writes: 3,
        writes: 0,
    };
    queue.flush_to(&mut writer).unwrap();
    assert_eq!(writer.written, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(queue.queued_bytes(), 8);

    writer.block_after_writes = 10;
    queue.flush_to(&mut writer).unwrap();
    assert!(queue.is_empty());
    assert_eq!(writer.written, (1u8..=16).collect::<Vec<_>>());
}
