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
fn frame_duration_conversions_cover_10ms_and_20ms() {
    assert_eq!(FrameDuration::from_ms(10).unwrap(), FrameDuration::Ms10);
    assert_eq!(FrameDuration::from_ms(20).unwrap(), FrameDuration::Ms20);
    assert!(FrameDuration::from_ms(15).is_err());

    assert_eq!(
        FrameDuration::from_samples_per_ch(480).unwrap(),
        FrameDuration::Ms10,
    );
    assert_eq!(
        FrameDuration::from_samples_per_ch(960).unwrap(),
        FrameDuration::Ms20,
    );
    assert!(FrameDuration::from_samples_per_ch(240).is_err());

    assert_eq!(FrameDuration::Ms10.stereo_samples(), 960);
    assert_eq!(FrameDuration::Ms10.stereo_pcm_bytes(), 1920);
    assert_eq!(FrameDuration::Ms10.mono_samples(), 480);
    assert_eq!(FrameDuration::Ms10.mono_pcm_bytes(), 960);
    assert_eq!(FrameDuration::Ms10.hello_flag(), HELLO_FLAG_FRAME_10MS);
    assert_eq!(FrameDuration::Ms20.stereo_samples(), 1920);
    assert_eq!(FrameDuration::Ms20.stereo_pcm_bytes(), 3840);
    assert_eq!(FrameDuration::Ms20.mono_samples(), 960);
    assert_eq!(FrameDuration::Ms20.mono_pcm_bytes(), 1920);
    assert_eq!(FrameDuration::Ms20.hello_flag(), 0);
    assert_ne!(HELLO_FLAG_MIC_ENABLED, HELLO_FLAG_FRAME_10MS);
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
            flags: HELLO_FLAG_FRAME_10MS,
        },
        Frame::ClientHello {
            requested_bitrate_kbps: Some(MIN_BITRATE_KBPS),
            requested_dtx: Some(false),
            flags: 0,
        },
        Frame::ServerHello {
            sample_rate: SAMPLE_RATE,
            channels: STEREO_CHANNELS,
            frame_samples: FRAME_SAMPLES_PER_CH_10MS as u16,
            bitrate_bps: 128_000,
            dtx_enabled: true,
            flags: HELLO_FLAG_FRAME_10MS,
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
            stream_id: STREAM_MIC,
            seq: 44,
            timestamp_samples: 44 * MONO_FRAME_SAMPLES as u64,
        },
        Frame::Silence {
            stream_id: STREAM_PLAYBACK,
            seq: 43,
            timestamp_samples: 43 * FRAME_SAMPLES_PER_CH as u64,
        },
        Frame::Ping,
        Frame::Pong,
        Frame::Error("Sink unavailable".to_string()),
        Frame::ClockSync {
            stream_id: STREAM_PLAYBACK,
            timestamp_samples: 96_000,
            monotonic_us: 123_456_789_012,
        },
    ];

    let mut wire = Vec::new();
    for frame in &frames {
        encode_frame(frame, &mut wire).unwrap();
    }

    // Feed 1 byte at a time to exercise every header/payload split boundary.
    let mut decoder = FrameDecoder::new();
    let mut decoded = Vec::new();
    for chunk in wire.chunks(1) {
        decoder.push_bytes(chunk).unwrap();
        while let Some(frame) = decoder.next_frame().unwrap() {
            decoded.push(frame);
        }
    }
    assert_eq!(decoded, frames);
    assert_eq!(decoder.buffered_len(), 0);
}

#[test]
fn encode_audio_packet_into_matches_frame_encode() {
    let mut via_helper = Vec::new();
    encode_audio_packet_into(
        STREAM_PLAYBACK,
        99,
        95_040,
        &[0xDE, 0xAD, 0xBE, 0xEF],
        &mut via_helper,
    )
    .unwrap();
    let via_enum = encode_frame_vec(&Frame::AudioPacket {
        stream_id: STREAM_PLAYBACK,
        seq: 99,
        timestamp_samples: 95_040,
        opus_data: vec![0xDE, 0xAD, 0xBE, 0xEF],
    })
    .unwrap();
    assert_eq!(via_helper, via_enum);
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
fn frame_decoder_enforces_hard_buffer_cap_and_compacts_consumed_prefix() {
    let mut decoder = FrameDecoder::with_max_bytes(128);
    assert_eq!(decoder.remaining_capacity(), 128);
    assert!(!decoder.has_complete_frame());

    // Push a valid 64-byte frame, consume it, then push another 120 bytes:
    // compaction reclaims the consumed prefix cleanly.
    let pkt = encode_frame_vec(&Frame::AudioPacket {
        stream_id: STREAM_PLAYBACK,
        seq: 1,
        timestamp_samples: 0,
        opus_data: vec![0xAA; 48],
    })
    .unwrap();
    assert_eq!(pkt.len(), 64);
    decoder.push_bytes(&pkt).unwrap();
    assert!(decoder.has_complete_frame());
    assert!(matches!(
        decoder.next_frame().unwrap(),
        Some(Frame::AudioPacket { seq: 1, .. })
    ));
    assert_eq!(decoder.remaining_capacity(), 128);

    // Oversized push past cap returns BufferOverflow without growing buffer.
    decoder.push_bytes(&[0u8; 100]).unwrap();
    assert_eq!(decoder.remaining_capacity(), 28);
    assert!(matches!(
        decoder.push_bytes(&[0u8; 29]),
        Err(ProtocolError::BufferOverflow {
            buffered: 100,
            incoming: 29,
            max: 128
        })
    ));
    assert_eq!(decoder.buffered_len(), 100);
}

#[test]
fn decode_rejects_malformed_and_oversized_frames() {
    // Oversized payload rejected immediately on header in FrameDecoder.
    let mut decoder = FrameDecoder::new();
    let too_large = (MAX_PAYLOAD_LEN + 1) as u16;
    decoder
        .push_bytes(&[
            KIND_AUDIO_PACKET,
            too_large.to_be_bytes()[0],
            too_large.to_be_bytes()[1],
        ])
        .unwrap();
    assert!(decoder.has_complete_frame());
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

    // Silence/ClockSync wrong length, Ping/Pong non-empty, invalid UTF-8 Error.
    assert!(matches!(
        decode_frame_payload(KIND_SILENCE, &[0u8; 12]),
        Err(ProtocolError::InvalidPayload { .. })
    ));
    assert!(matches!(
        decode_frame_payload(KIND_CLOCK_SYNC, &[0u8; 16]),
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
    decoder.push_bytes(&combined).unwrap();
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
fn write_queue_preserves_control_frames_and_reclaims_unsent_audio_for_control() {
    let mut q = WriteQueue::new(64);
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
    assert_eq!(pkt1.len(), 32);
    assert_eq!(q.enqueue_audio_bounded(pkt1, 4), 0);
    assert_eq!(q.enqueue_audio_bounded(pkt2, 4), 0);
    assert_eq!(q.queued_bytes(), 64);

    // Queue is full of droppable audio; control frame must reclaim space by shedding pkt1!
    assert!(q.enqueue_frame(&Frame::Pong).unwrap());

    let mut writer = ShortWriter::new(1024, None);
    q.flush_to(&mut writer).unwrap();

    let mut decoder = FrameDecoder::new();
    decoder.push_bytes(&writer.written).unwrap();
    assert!(matches!(
        decoder.next_frame().unwrap(),
        Some(Frame::AudioPacket { seq: 11, .. })
    ));
    assert_eq!(decoder.next_frame().unwrap(), Some(Frame::Pong));
    assert_eq!(decoder.next_frame().unwrap(), None);
}

#[test]
fn audio_datagram_round_trip_and_bounds_validation() {
    let mut dgram = Vec::new();
    encode_audio_datagram_into(
        STREAM_MIC,
        42,
        0x0001_0000_0000_03c0,
        &[0xDE, 0xAD, 0xBE],
        &mut dgram,
    )
    .unwrap();
    assert_eq!(dgram.len(), AUDIO_PACKET_HEADER_LEN + 3);
    assert_eq!(
        decode_audio_datagram(&dgram).unwrap(),
        Frame::AudioPacket {
            stream_id: STREAM_MIC,
            seq: 42,
            timestamp_samples: 0x0001_0000_0000_03c0,
            opus_data: vec![0xDE, 0xAD, 0xBE],
        },
    );

    let mut empty_out = Vec::new();
    assert!(matches!(
        encode_audio_datagram_into(STREAM_PLAYBACK, 0, 0, &[], &mut empty_out),
        Err(ProtocolError::InvalidPayload { .. }),
    ));
    assert!(matches!(
        encode_audio_datagram_into(
            STREAM_PLAYBACK,
            0,
            0,
            &vec![0x11; MAX_OPUS_PACKET_LEN + 1],
            &mut empty_out,
        ),
        Err(ProtocolError::PayloadTooLarge { .. }),
    ));
    assert!(matches!(
        decode_audio_datagram(&[0u8; AUDIO_PACKET_HEADER_LEN]),
        Err(ProtocolError::InvalidPayload { .. }),
    ));
    assert!(matches!(
        decode_audio_datagram(&vec![0u8; MAX_PAYLOAD_LEN + 1]),
        Err(ProtocolError::PayloadTooLarge { .. }),
    ));
}
