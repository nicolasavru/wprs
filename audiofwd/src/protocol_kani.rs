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

//! Kani bounded model-checking proofs for `audiofwd` `FrameDecoder` buffer
//! cap enforcement and `WriteQueue` byte/audio-frame accounting.

use std::io;
use std::io::Write;

use super::FRAME_HEADER_LEN;
use super::Frame;
use super::FrameDecoder;
use super::KIND_PING;
use super::KIND_PONG;
use super::MAX_DECODER_BUFFER_BYTES;
use super::MAX_PAYLOAD_LEN;
use super::ProtocolError;
use super::WriteQueue;
use super::encode_frame;

const KANI_CHUNK_CAP: usize = 3;

/// Fixed-capacity monotonic-cursor stack queue substituting
/// `std::collections::VecDeque` inside `WriteQueue` exclusively under
/// `#[cfg(kani)]` (O(1) `pop_front` with zero shifting loops).
#[derive(Debug)]
pub(super) struct KaniChunkQueue<T> {
    slots: [Option<T>; KANI_CHUNK_CAP],
    head: usize,
    tail: usize,
}

impl<T> KaniChunkQueue<T> {
    pub(super) const fn new() -> Self {
        Self {
            slots: [const { None }; KANI_CHUNK_CAP],
            head: 0,
            tail: 0,
        }
    }

    pub(super) fn front(&self) -> Option<&T> {
        if self.head == self.tail {
            None
        } else {
            self.slots[self.head].as_ref()
        }
    }

    pub(super) fn push_back(&mut self, value: T) {
        assert!(
            self.tail < KANI_CHUNK_CAP,
            "KaniChunkQueue capacity exceeded"
        );
        self.slots[self.tail] = Some(value);
        self.tail += 1;
    }

    pub(super) fn pop_front(&mut self) -> Option<T> {
        if self.head == self.tail {
            return None;
        }
        let first = self.slots[self.head].take();
        self.head += 1;
        first
    }

    pub(super) fn remove(&mut self, rel_idx: usize) -> Option<T> {
        let len = self.tail - self.head;
        if rel_idx >= len {
            return None;
        }
        let pos = self.head + rel_idx;
        let item = self.slots[pos].take();
        if pos + 1 < self.tail {
            self.slots[pos] = self.slots[pos + 1].take();
        }
        if pos + 2 < self.tail {
            self.slots[pos + 1] = self.slots[pos + 2].take();
        }
        self.tail -= 1;
        item
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &T> {
        self.slots[self.head..self.tail]
            .iter()
            .map(|s| s.as_ref().unwrap())
    }
}

#[allow(dead_code)]
fn stub_write_zero_error() -> io::Error {
    io::Error::from(io::ErrorKind::WriteZero)
}

#[allow(dead_code)]
fn stub_unreachable_decode_frame_payload(
    _kind: u8,
    _payload: &[u8],
) -> Result<Frame, ProtocolError> {
    unreachable!("oversized header must reject before decode_frame_payload")
}

#[allow(dead_code)]
fn stub_sanitize_error_message(_raw: &str) -> String {
    unreachable!("Ping/Pong roundtrip never invokes sanitize_error_message")
}

struct SymbolicPartialWriter {
    max_per_call: usize,
    remaining_writes: u8,
    fail_mode: u8,
    written: [u8; 16],
    written_len: usize,
}

impl Write for SymbolicPartialWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self.fail_mode {
            1 => {
                self.fail_mode = 0;
                return Err(io::Error::from(io::ErrorKind::Interrupted));
            },
            2 => {
                return Err(io::Error::from(io::ErrorKind::WouldBlock));
            },
            _ => {},
        }
        if self.remaining_writes == 0 {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        self.remaining_writes -= 1;
        let n = buf.len().min(self.max_per_call);
        if n >= 1 {
            self.written[self.written_len] = buf[0];
        }
        if n == 2 {
            self.written[self.written_len + 1] = buf[1];
        }
        self.written_len += n;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn assert_write_queue_invariants(q: &WriteQueue) {
    let mut total_bytes = 0usize;
    let mut audio_frames = 0usize;
    for (idx, chunk) in q.chunks.iter().enumerate() {
        let start = if idx == 0 { q.front_offset } else { 0 };
        assert!(start < chunk.bytes.len());
        total_bytes += chunk.bytes.len() - start;
        if chunk.droppable_audio {
            audio_frames += 1;
        }
    }
    assert_eq!(q.queued_bytes(), total_bytes);
    assert_eq!(q.queued_audio_frames(), audio_frames);
    assert!(q.queued_bytes() <= q.max_bytes);
    assert_eq!(q.is_empty(), total_bytes == 0);
}

#[kani::proof]
#[kani::unwind(6)]
#[kani::stub(super::decode_frame_payload, stub_unreachable_decode_frame_payload)]
fn verify_frame_decoder_buffer_cap_and_oversized_header() {
    let max_bytes: usize = kani::any();
    kani::assume((FRAME_HEADER_LEN..=8).contains(&max_bytes));
    let mut dec = FrameDecoder {
        buf: Vec::with_capacity(8),
        offset: 0,
        max_bytes,
    };
    let data = [0u8; 8];

    for _ in 0..3usize {
        let incoming: usize = kani::any();
        kani::assume(incoming <= 4);
        let before = dec.buffered_len();
        let res = dec.push_bytes(&data[..incoming]);
        if before + incoming > max_bytes {
            assert!(matches!(
                res,
                Err(ProtocolError::BufferOverflow {
                    buffered,
                    incoming: inc,
                    max,
                }) if buffered == before && inc == incoming && max == max_bytes
            ));
            assert_eq!(dec.buffered_len(), before);
        } else {
            assert!(res.is_ok());
            assert_eq!(dec.buffered_len(), before + incoming);
        }
        std::mem::forget(res);
        assert!(dec.buffered_len() <= max_bytes);
        assert_eq!(dec.remaining_capacity(), max_bytes - dec.buffered_len());
    }

    let mut default_dec = FrameDecoder {
        buf: Vec::with_capacity(4),
        offset: 0,
        max_bytes: MAX_DECODER_BUFFER_BYTES,
    };
    assert_eq!(default_dec.remaining_capacity(), MAX_DECODER_BUFFER_BYTES);
    let kind: u8 = kani::any();
    let declared_len: u16 = kani::any();
    kani::assume(usize::from(declared_len) > MAX_PAYLOAD_LEN);
    let len_be = declared_len.to_be_bytes();
    default_dec
        .push_bytes(&[kind, len_be[0], len_be[1]])
        .unwrap();
    assert!(default_dec.has_complete_frame());
    let err = default_dec.next_frame().unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::PayloadTooLarge { kind: k, len }
            if k == kind && len == usize::from(declared_len)
    ));
    std::mem::forget(err);
}

#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(super::sanitize_error_message, stub_sanitize_error_message)]
fn verify_frame_decoder_chunked_control_roundtrip() {
    let (frame, wire) = if kani::any() {
        (Frame::Ping, [KIND_PING, 0, 0])
    } else {
        (Frame::Pong, [KIND_PONG, 0, 0])
    };
    let mut encoded = Vec::with_capacity(FRAME_HEADER_LEN);
    encode_frame(&frame, &mut encoded).unwrap();
    assert_eq!(encoded.as_slice(), &wire);

    let mut dec = FrameDecoder {
        buf: Vec::with_capacity(FRAME_HEADER_LEN),
        offset: 0,
        max_bytes: FRAME_HEADER_LEN,
    };
    match kani::any::<u8>() & 3 {
        0 => dec.push_bytes(&wire).unwrap(),
        1 => {
            dec.push_bytes(&wire[..1]).unwrap();
            assert!(!dec.has_complete_frame());
            assert_eq!(dec.next_frame().unwrap(), None);
            dec.push_bytes(&wire[1..]).unwrap();
        },
        2 => {
            dec.push_bytes(&wire[..2]).unwrap();
            assert!(!dec.has_complete_frame());
            assert_eq!(dec.next_frame().unwrap(), None);
            dec.push_bytes(&wire[2..]).unwrap();
        },
        _ => {
            dec.push_bytes(&[]).unwrap();
            dec.push_bytes(&wire).unwrap();
        },
    }
    assert!(dec.has_complete_frame());
    assert_eq!(dec.next_frame().unwrap(), Some(frame));
    assert_eq!(dec.buffered_len(), 0);
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_write_queue_partial_front_protected_on_bounded_audio_enqueue() {
    let max_bytes: usize = if kani::any() { 4 } else { 6 };
    let max_audio: usize = kani::any();
    kani::assume(max_audio <= 2);

    let mut q = WriteQueue::new(max_bytes);
    // Seed a partially written 3-byte front audio frame (`front_offset == 1`,
    // 2 unsent bytes remaining — in-flight wire frame that MUST NEVER be
    // dropped) plus one unsent 2-byte droppable audio chunk behind it.
    assert_eq!(q.enqueue_audio_bounded(vec![1, 2, 3], 2), 0);
    q.front_offset = 1;
    q.queued_bytes = 2;
    assert_eq!(q.enqueue_audio_bounded(vec![4, 5], 2), 0);

    _ = q.enqueue_audio_bounded(vec![0xB0, 0xB1], max_audio);
    assert_write_queue_invariants(&q);
    assert_eq!(q.front_offset, 1);
    let front = &q.chunks.front().unwrap().bytes;
    assert!(front.len() == 3 && front[0] == 1 && front[1] == 2 && front[2] == 3);
    std::mem::forget(q);
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_write_queue_partial_front_protected_on_clear_and_control() {
    let max_bytes: usize = if kani::any() { 4 } else { 6 };
    let mut q = WriteQueue::new(max_bytes);
    assert_eq!(q.enqueue_audio_bounded(vec![1, 2, 3], 2), 0);
    q.front_offset = 1;
    q.queued_bytes = 2;
    assert_eq!(q.enqueue_audio_bounded(vec![4, 5], 2), 0);

    if kani::any() {
        let dropped = q.clear_unsent_audio();
        assert_eq!(dropped, 1);
        assert_eq!(q.queued_bytes(), 2);
    } else {
        // Control frames shed unsent droppable audio (`[4, 5]`) when needed to
        // fit within `max_bytes`, while NEVER shedding the partially written
        // front audio frame (`[1, 2, 3]` with `front_offset == 1`).
        assert!(q.enqueue(vec![0xA0, 0xA1]));
        assert_eq!(q.queued_bytes(), max_bytes);
    }
    assert_write_queue_invariants(&q);
    assert_eq!(q.front_offset, 1);
    let front = &q.chunks.front().unwrap().bytes;
    assert!(front.len() == 3 && front[0] == 1 && front[1] == 2 && front[2] == 3);
    std::mem::forget(q);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(super::write_zero_error, stub_write_zero_error)]
fn verify_write_queue_partial_flush_and_interrupted_conservation() {
    let mut q = WriteQueue::new(6);
    assert_eq!(q.enqueue_audio_bounded(vec![1, 2], 2), 0);
    assert!(q.enqueue(vec![3, 4]));
    let expected = [1u8, 2, 3, 4];

    let mut writer = SymbolicPartialWriter {
        max_per_call: if kani::any() { 1 } else { 2 },
        remaining_writes: kani::any::<u8>() % 3,
        fail_mode: kani::any::<u8>() % 3,
        written: [0u8; 16],
        written_len: 0,
    };
    let r = q.flush_to(&mut writer);
    assert!(r.is_ok());
    std::mem::forget(r);

    assert_write_queue_invariants(&q);
    assert_eq!(writer.written_len + q.queued_bytes(), 4);
    if writer.written_len >= 1 {
        assert_eq!(writer.written[0], expected[0]);
    }
    if writer.written_len >= 2 {
        assert_eq!(writer.written[1], expected[1]);
    }
    if writer.written_len >= 3 {
        assert_eq!(writer.written[2], expected[2]);
    }
    if writer.written_len >= 4 {
        assert_eq!(writer.written[3], expected[3]);
    }
    std::mem::forget(q);
}
