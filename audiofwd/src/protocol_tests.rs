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
    fail_with_would_block_after: Option<usize>,
    writes_done: usize,
    written: Vec<u8>,
}

impl ShortWriter {
    fn new(max_per_write: usize, fail_with_would_block_after: Option<usize>) -> Self {
        Self {
            max_per_write,
            fail_with_would_block_after,
            writes_done: 0,
            written: Vec::new(),
        }
    }
}

impl Write for ShortWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(limit) = self.fail_with_would_block_after
            && self.writes_done >= limit
        {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        self.writes_done += 1;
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
    assert_eq!(wire.as_slice(), MAGIC_HEADER);

    let mut cur = Cursor::new(&wire);
    read_header(&mut cur).unwrap();

    let mut bad = Cursor::new(b"AUDIOFWD\x02");
    assert!(matches!(
        read_header(&mut bad),
        Err(ProtocolError::InvalidMagic(_))
    ));

    let mut truncated = Cursor::new(b"AUDIO");
    assert!(matches!(
        read_header(&mut truncated),
        Err(ProtocolError::UnexpectedEof)
    ));
}

#[test]
fn all_frame_variants_roundtrip_via_incremental_decoder() {
    let frames = vec![
        Frame::ClientHello {
            requested_bitrate_kbps: None,
            requested_dtx: None,
            flags: 0,
        },
        Frame::ClientHello {
            requested_bitrate_kbps: Some(192),
            requested_dtx: Some(true),
            flags: HELLO_FLAG_MIC_ENABLED | 0x0002,
        },
        Frame::ClientHello {
            requested_bitrate_kbps: Some(MIN_BITRATE_KBPS),
            requested_dtx: Some(false),
            flags: 0,
        },
        Frame::ServerHello {
            sample_rate: SAMPLE_RATE,
            channels: STEREO_CHANNELS,
            frame_samples: FRAME_SAMPLES_PER_CH as u16,
            bitrate_bps: 128_000,
            dtx_enabled: true,
            flags: HELLO_FLAG_MIC_ENABLED,
        },
        Frame::AudioPacket {
            stream_id: STREAM_PLAYBACK,
            seq: 42,
            timestamp_samples: 42 * FRAME_SAMPLES_PER_CH as u64,
            opus_data: vec![0xFC, 0xAA, 0xBB, 0xCC],
        },
        Frame::AudioPacket {
            stream_id: STREAM_MIC,
            seq: u32::MAX,
            timestamp_samples: u64::MAX - 959,
            opus_data: vec![0x55; MAX_OPUS_PACKET_LEN],
        },
        Frame::Silence {
            stream_id: STREAM_PLAYBACK,
            seq: 43,
            timestamp_samples: 43 * FRAME_SAMPLES_PER_CH as u64,
        },
        Frame::Silence {
            stream_id: STREAM_MIC,
            seq: 44,
            timestamp_samples: 44 * FRAME_SAMPLES_PER_CH as u64,
        },
        Frame::Ping,
        Frame::Pong,
        Frame::Error("Sink unavailable".to_string()),
    ];

    let mut wire = Vec::new();
    for frame in &frames {
        encode_frame(frame, &mut wire).unwrap();
    }

    // Feed 1 byte at a time to exercise every header/payload split boundary.
    let mut decoder = FrameDecoder::new();
    let mut decoded = Vec::new();
    for chunk in wire.chunks(1) {
        decoder.push_bytes(chunk);
        while let Some(frame) = decoder.next_frame().unwrap() {
            decoded.push(frame);
        }
    }
    assert_eq!(decoded, frames);
    assert_eq!(decoder.buffered_len(), 0);
}

#[test]
fn blocking_write_and_read_frame_roundtrip() {
    let frame = Frame::AudioPacket {
        stream_id: STREAM_PLAYBACK,
        seq: 7,
        timestamp_samples: 6720,
        opus_data: vec![1, 2, 3, 4, 5],
    };
    let mut wire = Vec::new();
    write_frame(&mut wire, &frame).unwrap();
    let mut cur = Cursor::new(wire);
    assert_eq!(read_frame(&mut cur).unwrap(), frame);
}

#[test]
fn decode_rejects_malformed_and_oversized_frames() {
    // Oversized payload rejected immediately on header in FrameDecoder.
    let mut decoder = FrameDecoder::new();
    let too_large = (MAX_PAYLOAD_LEN + 1) as u16;
    decoder.push_bytes(&[
        KIND_AUDIO_PACKET,
        too_large.to_be_bytes()[0],
        too_large.to_be_bytes()[1],
    ]);
    assert!(matches!(
        decoder.next_frame(),
        Err(ProtocolError::PayloadTooLarge {
            kind: KIND_AUDIO_PACKET,
            len: 4097
        })
    ));

    // Unknown frame kind.
    assert!(matches!(
        decode_frame_payload(0xFE, &[]),
        Err(ProtocolError::UnknownFrameKind(0xFE))
    ));

    // Empty opus_data rejected on both encode and decode.
    assert!(matches!(
        encode_frame_vec(&Frame::AudioPacket {
            stream_id: STREAM_PLAYBACK,
            seq: 1,
            timestamp_samples: 0,
            opus_data: Vec::new(),
        }),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    assert!(matches!(
        decode_frame_payload(KIND_AUDIO_PACKET, &[0u8; AUDIO_PACKET_HEADER_LEN]),
        Err(ProtocolError::InvalidPayload { .. })
    ));

    // Out-of-range bitrate in ClientHello rejected on encode & decode.
    assert!(matches!(
        encode_frame_vec(&Frame::ClientHello {
            requested_bitrate_kbps: Some(8),
            requested_dtx: None,
            flags: 0,
        }),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    assert!(matches!(
        encode_frame_vec(&Frame::ClientHello {
            requested_bitrate_kbps: Some(511),
            requested_dtx: None,
            flags: 0,
        }),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    // ClientHello with non-zero reserved byte or unknown mask bits.
    assert!(matches!(
        decode_frame_payload(KIND_CLIENT_HELLO, &[0, 0, 0x80, 0, 0, 0]),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    assert!(matches!(
        decode_frame_payload(KIND_CLIENT_HELLO, &[0, 0, 0x00, 0, 0, 1]),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    // ClientHello with dtx value bit set while presence bit clear.
    assert!(matches!(
        decode_frame_payload(
            KIND_CLIENT_HELLO,
            &[0, 0, CLIENT_HELLO_MASK_DTX_VALUE, 0, 0, 0]
        ),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    // ClientHello with non-zero bitrate when presence bit clear.
    assert!(matches!(
        decode_frame_payload(KIND_CLIENT_HELLO, &[0, 0, 0, 0, 128, 0]),
        Err(ProtocolError::InvalidPayload { .. })
    ));

    // ServerHello invalid boolean / zero rate.
    let mut bad_sh = encode_frame_vec(&Frame::ServerHello {
        sample_rate: SAMPLE_RATE,
        channels: STEREO_CHANNELS,
        frame_samples: FRAME_SAMPLES_PER_CH as u16,
        bitrate_bps: 128_000,
        dtx_enabled: true,
        flags: 0,
    })
    .unwrap();
    bad_sh[FRAME_HEADER_LEN + 11] = 2;
    assert!(matches!(
        decode_frame_payload(KIND_SERVER_HELLO, &bad_sh[FRAME_HEADER_LEN..]),
        Err(ProtocolError::InvalidPayload { .. })
    ));

    // Silence wrong length, Ping/Pong non-empty, invalid UTF-8 Error.
    assert!(matches!(
        decode_frame_payload(KIND_SILENCE, &[0u8; 12]),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    assert!(matches!(
        decode_frame_payload(KIND_PING, &[1]),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    assert!(matches!(
        decode_frame_payload(KIND_PONG, &[1]),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    assert!(matches!(
        decode_frame_payload(KIND_ERROR, &[0xFF, 0xFE]),
        Err(ProtocolError::InvalidPayload { .. })
    ));
}

#[test]
fn sanitize_error_message_strips_controls_and_truncates_utf8() {
    assert_eq!(
        sanitize_error_message("  hello\x00\x07\n\tworld\r\n "),
        "hello world",
    );
    let long = "é".repeat(200);
    let sanitized = sanitize_error_message(&long);
    assert!(sanitized.len() <= MAX_ERROR_MESSAGE_LEN);
    assert!(sanitized.len().is_multiple_of(2));
}

#[test]
fn write_queue_drops_oldest_unsent_audio_without_corrupting_partial_front() {
    let mut q = WriteQueue::new(4096);
    let make_pkt = |seq: u32| {
        encode_frame_vec(&Frame::AudioPacket {
            stream_id: STREAM_PLAYBACK,
            seq,
            timestamp_samples: u64::from(seq) * 960,
            opus_data: vec![seq as u8; 20],
        })
        .unwrap()
    };

    // Enqueue 3 audio frames with cap = 3.
    assert_eq!(q.enqueue_audio_bounded(make_pkt(1), 3), 0);
    assert_eq!(q.enqueue_audio_bounded(make_pkt(2), 3), 0);
    assert_eq!(q.enqueue_audio_bounded(make_pkt(3), 3), 0);
    assert_eq!(q.queued_audio_frames(), 3);

    // Partially flush 5 bytes of frame 1 so frame 1 is in-flight on the wire.
    let mut partial = ShortWriter::new(5, Some(1));
    q.flush_to(&mut partial).unwrap();
    assert_eq!(partial.written.len(), 5);

    // Enqueue frame 4 with cap = 3: must NOT drop in-flight frame 1; must drop frame 2!
    assert_eq!(q.enqueue_audio_bounded(make_pkt(4), 3), 1);
    assert_eq!(q.queued_audio_frames(), 3);

    // Flush everything remaining and verify valid wire frames: 1, 3, 4.
    let mut rest = ShortWriter::new(64, None);
    q.flush_to(&mut rest).unwrap();
    assert!(q.is_empty());
    assert_eq!(q.queued_audio_frames(), 0);

    let mut combined = partial.written;
    combined.extend_from_slice(&rest.written);
    let mut decoder = FrameDecoder::new();
    decoder.push_bytes(&combined);
    let mut seqs = Vec::new();
    while let Some(frame) = decoder.next_frame().unwrap() {
        match frame {
            Frame::AudioPacket { seq, .. } => seqs.push(seq),
            other => panic!("unexpected frame {other:?}"),
        }
    }
    assert_eq!(seqs, vec![1, 3, 4]);
}

#[test]
fn write_queue_preserves_control_frames_when_dropping_audio() {
    let mut q = WriteQueue::new(1024);
    assert!(q.enqueue_frame(&Frame::Pong).unwrap());
    let pkt1 = encode_frame_vec(&Frame::AudioPacket {
        stream_id: STREAM_PLAYBACK,
        seq: 10,
        timestamp_samples: 0,
        opus_data: vec![0x11; 16],
    })
    .unwrap();
    let pkt2 = encode_frame_vec(&Frame::AudioPacket {
        stream_id: STREAM_PLAYBACK,
        seq: 11,
        timestamp_samples: 960,
        opus_data: vec![0x22; 16],
    })
    .unwrap();
    assert_eq!(q.enqueue_audio_bounded(pkt1, 1), 0);
    assert_eq!(q.enqueue_audio_bounded(pkt2, 1), 1);

    let mut writer = ShortWriter::new(1024, None);
    q.flush_to(&mut writer).unwrap();

    let mut decoder = FrameDecoder::new();
    decoder.push_bytes(&writer.written);
    assert_eq!(decoder.next_frame().unwrap(), Some(Frame::Pong));
    assert!(matches!(
        decoder.next_frame().unwrap(),
        Some(Frame::AudioPacket { seq: 11, .. })
    ));
    assert_eq!(decoder.next_frame().unwrap(), None);
}

#[test]
fn write_queue_sheds_mic_audio_and_silence_and_makes_room_for_control_frames() {
    // Tight byte cap holds two mic frames, then a Ping control frame reclaims
    // space by shedding the oldest unsent droppable frame instead of failing.
    let mic1 = Frame::AudioPacket {
        stream_id: STREAM_MIC,
        seq: 1,
        timestamp_samples: 0,
        opus_data: vec![0xA1; 32],
    };
    let mic_silence = Frame::Silence {
        stream_id: STREAM_MIC,
        seq: 2,
        timestamp_samples: 960,
    };
    let mic3 = Frame::AudioPacket {
        stream_id: STREAM_MIC,
        seq: 3,
        timestamp_samples: 1920,
        opus_data: vec![0xA3; 32],
    };
    assert!(mic1.is_droppable_audio());
    assert!(mic_silence.is_droppable_audio());
    assert!(!Frame::Ping.is_droppable_audio());
    assert!(!Frame::Pong.is_droppable_audio());

    let pkt_len = encode_frame_vec(&mic1).unwrap().len();
    let silence_len = encode_frame_vec(&mic_silence).unwrap().len();
    let mut q = WriteQueue::new(pkt_len + silence_len);

    assert_eq!(q.enqueue_audio_frame_bounded(&mic1, 4).unwrap(), 0);
    assert_eq!(q.enqueue_audio_frame_bounded(&mic_silence, 4).unwrap(), 0);
    assert_eq!(q.queued_audio_frames(), 2);

    // Enqueueing a non-droppable Ping when at max_bytes sheds mic1 so Ping fits.
    assert!(q.enqueue_frame(&Frame::Ping).unwrap());
    assert_eq!(q.queued_audio_frames(), 1);

    // Adding mic3 under max_audio_frames=1 drops the unsent Silence marker,
    // preserving Ping.
    assert_eq!(q.enqueue_audio_frame_bounded(&mic3, 1).unwrap(), 1);
    assert_eq!(q.queued_audio_frames(), 1);

    let mut writer = ShortWriter::new(1024, None);
    q.flush_to(&mut writer).unwrap();

    let mut decoder = FrameDecoder::new();
    decoder.push_bytes(&writer.written);
    assert_eq!(decoder.next_frame().unwrap(), Some(Frame::Ping));
    assert_eq!(decoder.next_frame().unwrap(), Some(mic3));
    assert_eq!(decoder.next_frame().unwrap(), None);
}

#[test]
#[should_panic(expected = "non-droppable control frame")]
fn write_queue_enqueue_audio_frame_bounded_rejects_control_frame() {
    let mut q = WriteQueue::new(1024);
    let _ = q.enqueue_audio_frame_bounded(&Frame::Ping, 4);
}
