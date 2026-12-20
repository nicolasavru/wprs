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

//! Kani bounded model-checking proofs for `fidofwd` wire framing,
//! `FrameDecoder` buffer cap enforcement, and `WriteQueue` byte accounting.

use std::io;
use std::io::Write;

use super::FRAME_HEADER_LEN;
use super::Frame;
use super::FrameDecoder;
use super::HELLO_FIXED_PREFIX_LEN;
use super::HELLO_FLAG_HAS_VID_PID;
use super::KIND_DEVICE_READY;
use super::KIND_HELLO;
use super::KIND_HID_IN;
use super::KIND_HID_OUT;
use super::KIND_PING;
use super::KIND_PONG;
use super::MAX_DECODER_BUFFER_BYTES;
use super::MAX_PAYLOAD_LEN;
use super::MAX_PRODUCT_LABEL_LEN;
use super::ProtocolError;
use super::WriteQueue;
use super::decode_frame_payload;
use super::encode_frame;
use super::is_valid_product_label_bytes;

const KANI_CHUNK_CAP: usize = 2;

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

static ZERO_OVERFLOW_BUF: [u8; MAX_DECODER_BUFFER_BYTES + 1] = [0u8; MAX_DECODER_BUFFER_BYTES + 1];

struct SymbolicPartialWriter {
    max_per_call: usize,
    remaining_writes: u8,
    fail_mode: u8,
    written: [u8; 12],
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

fn exact_queued_bytes(q: &WriteQueue) -> usize {
    let mut total = 0usize;
    let mut idx = 0usize;
    let mut cur = q.chunks.head;
    while cur < q.chunks.tail {
        let chunk = q.chunks.slots[cur].as_ref().unwrap();
        let start = if idx == 0 { q.front_offset } else { 0 };
        assert!(start < chunk.len());
        total += chunk.len() - start;
        cur += 1;
        idx += 1;
    }
    total
}

#[kani::proof]
#[kani::unwind(8)]
fn verify_frame_decoder_buffer_cap_and_compaction() {
    let initial_len: usize = kani::any();
    let offset: usize = kani::any();
    kani::assume(initial_len <= 6 && offset <= initial_len);
    let mut buf = Vec::with_capacity(10);
    buf.resize(initial_len, 0u8);
    let mut dec = FrameDecoder { buf, offset };

    let buffered_before = initial_len - offset;
    assert_eq!(dec.buffered_len(), buffered_before);
    assert_eq!(
        dec.remaining_capacity(),
        MAX_DECODER_BUFFER_BYTES - buffered_before
    );

    let overflow_len = MAX_DECODER_BUFFER_BYTES - buffered_before + 1;
    let overflow_res = dec.push_bytes(&ZERO_OVERFLOW_BUF[..overflow_len]);
    assert!(matches!(
        overflow_res,
        Err(ProtocolError::BufferOverflow {
            buffered,
            incoming,
            max,
        }) if buffered == buffered_before
            && incoming == overflow_len
            && max == MAX_DECODER_BUFFER_BYTES
    ));
    assert_eq!(dec.buffered_len(), buffered_before);
    assert!(dec.buffered_len() <= MAX_DECODER_BUFFER_BYTES);

    let add_len: usize = kani::any();
    kani::assume(add_len <= 4);
    assert!(dec.push_bytes(&ZERO_OVERFLOW_BUF[..add_len]).is_ok());
    assert_eq!(dec.buffered_len(), buffered_before + add_len);
    assert!(dec.buffered_len() <= MAX_DECODER_BUFFER_BYTES);
    assert_eq!(
        dec.remaining_capacity(),
        MAX_DECODER_BUFFER_BYTES - dec.buffered_len()
    );
}

#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(super::sanitize_error_message, stub_sanitize_error_message)]
fn verify_frame_decoder_chunked_control_roundtrip() {
    // Keep the encoded frame kind concrete (`Ping`) while verifying every
    // 2-chunk split boundary (`0..=3`); `sanitize_error_message` is stubbed
    // as `unreachable!` so CBMC proves `KIND_ERROR` is never hit and avoids
    // bit-blasting Unicode `char::is_control` tables.
    let wire = [KIND_PING, 0, 0];
    let mut encoded = Vec::with_capacity(FRAME_HEADER_LEN);
    encode_frame(&Frame::Ping, &mut encoded).unwrap();
    assert_eq!(encoded.as_slice(), &wire);

    let mut dec = FrameDecoder {
        buf: Vec::with_capacity(8),
        offset: 0,
    };
    match kani::any::<u8>() & 3 {
        0 => {
            dec.push_bytes(&wire).unwrap();
            assert!(dec.has_complete_frame());
        },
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
            assert!(!dec.has_complete_frame());
            dec.push_bytes(&wire).unwrap();
        },
    }
    assert!(dec.buffered_len() <= MAX_DECODER_BUFFER_BYTES);
    assert!(dec.has_complete_frame());
    assert_eq!(dec.next_frame().unwrap(), Some(Frame::Ping));
    assert_eq!(dec.buffered_len(), 0);
}

#[kani::proof]
#[kani::unwind(5)]
#[kani::stub(super::decode_frame_payload, stub_unreachable_decode_frame_payload)]
fn verify_frame_decoder_oversized_header_rejection() {
    // Any symbolic `kind` with `declared_len > MAX_PAYLOAD_LEN` is rejected
    // immediately from the 3-byte header before touching `decode_frame_payload`.
    let mut dec = FrameDecoder {
        buf: Vec::with_capacity(FRAME_HEADER_LEN),
        offset: 0,
    };
    let kind: u8 = kani::any();
    let declared_len: u16 = kani::any();
    kani::assume(usize::from(declared_len) > MAX_PAYLOAD_LEN);
    let len_be = declared_len.to_be_bytes();
    dec.push_bytes(&[kind, len_be[0], len_be[1]]).unwrap();
    assert!(dec.has_complete_frame());
    let err = dec.next_frame().unwrap_err();
    assert!(matches!(
        err,
        ProtocolError::PayloadTooLarge { kind: k, len }
            if k == kind && len == usize::from(declared_len)
    ));
    std::mem::forget(err);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(super::write_zero_error, stub_write_zero_error)]
fn verify_write_queue_accounting_and_partial_flush() {
    let max_bytes: usize = kani::any();
    kani::assume(max_bytes <= 4);
    let mut q = WriteQueue::new(max_bytes);
    let mut expected = [0u8; 4];
    let mut expected_len = 0usize;

    // Two distinct symbolic enqueues covering empty, accepted, and over-cap
    // rejected chunks without reusing one `vec!` allocation site across steps.
    let len0: u8 = kani::any::<u8>() % 3;
    let c0: Vec<u8> = match len0 {
        0 => Vec::new(),
        1 => vec![1],
        _ => vec![1, 2],
    };
    let c0_len = c0.len();
    let acc0 = q.enqueue(c0);
    if c0_len == 0 {
        assert!(acc0);
        assert_eq!(q.queued_bytes(), 0);
    } else if c0_len <= max_bytes {
        assert!(acc0);
        assert_eq!(q.queued_bytes(), c0_len);
        expected[0] = 1;
        if c0_len == 2 {
            expected[1] = 2;
        }
        expected_len = c0_len;
    } else {
        assert!(!acc0);
        assert_eq!(q.queued_bytes(), 0);
    }
    assert!(q.queued_bytes() <= max_bytes);

    let len1: u8 = kani::any::<u8>() % 3;
    let c1: Vec<u8> = match len1 {
        0 => Vec::new(),
        1 => vec![11],
        _ => vec![11, 12],
    };
    let c1_len = c1.len();
    let before1 = q.queued_bytes();
    let acc1 = q.enqueue(c1);
    if c1_len == 0 {
        assert!(acc1);
        assert_eq!(q.queued_bytes(), before1);
    } else if before1 + c1_len <= max_bytes {
        assert!(acc1);
        assert_eq!(q.queued_bytes(), before1 + c1_len);
        expected[expected_len] = 11;
        if c1_len == 2 {
            expected[expected_len + 1] = 12;
        }
        expected_len += c1_len;
    } else {
        assert!(!acc1);
        assert_eq!(q.queued_bytes(), before1);
    }
    assert!(q.queued_bytes() <= max_bytes);
    assert_eq!(q.is_empty(), q.queued_bytes() == 0);
    assert_eq!(q.queued_bytes(), exact_queued_bytes(&q));

    // Single symbolic flush covering full drain, partial write, `Interrupted`
    // retry, and `WouldBlock` pause, verifying byte-for-byte conservation:
    // `written ++ remaining_in_queue == expected`.
    let mut writer = SymbolicPartialWriter {
        max_per_call: if kani::any() { 1 } else { 2 },
        remaining_writes: kani::any::<u8>() % 3,
        fail_mode: kani::any::<u8>() % 3,
        written: [0u8; 12],
        written_len: 0,
    };
    let res = q.flush_to(&mut writer);
    assert!(res.is_ok());
    std::mem::forget(res);

    assert!(q.queued_bytes() <= max_bytes);
    assert_eq!(q.queued_bytes(), exact_queued_bytes(&q));
    assert_eq!(writer.written_len + q.queued_bytes(), expected_len);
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
    let mut pos = writer.written_len;
    if q.chunks.head < q.chunks.tail {
        let first = q.chunks.slots[q.chunks.head].as_ref().unwrap();
        let tail0 = &first[q.front_offset..];
        assert!(tail0.len() <= 2);
        if !tail0.is_empty() {
            assert_eq!(tail0[0], expected[pos]);
            pos += 1;
        }
        if tail0.len() == 2 {
            assert_eq!(tail0[1], expected[pos]);
            pos += 1;
        }
    }
    if q.chunks.head + 1 < q.chunks.tail {
        let second = q.chunks.slots[q.chunks.head + 1].as_ref().unwrap();
        assert!(second.len() <= 2);
        if !second.is_empty() {
            assert_eq!(second[0], expected[pos]);
            pos += 1;
        }
        if second.len() == 2 {
            assert_eq!(second[1], expected[pos]);
            pos += 1;
        }
    }
    assert_eq!(pos, expected_len);
    std::mem::forget(q);
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_decode_frame_payload_bounds() {
    let kind: u8 = kani::any();
    let oversized = decode_frame_payload(kind, &ZERO_OVERFLOW_BUF[..MAX_PAYLOAD_LEN + 1]);
    assert!(matches!(
        oversized,
        Err(ProtocolError::PayloadTooLarge { kind: k, len })
            if k == kind && len == MAX_PAYLOAD_LEN + 1
    ));
    std::mem::forget(oversized);

    let flags: u8 = kani::any();
    let label_len: u8 = kani::any();
    let b0: u8 = kani::any();
    let raw = [flags, 0x10, 0x50, 0x04, 0x07, label_len, b0];
    let payload: &[u8] = if kani::any() {
        &raw[..HELLO_FIXED_PREFIX_LEN]
    } else {
        &raw[..HELLO_FIXED_PREFIX_LEN + 1]
    };
    let actual_extra = payload.len() - HELLO_FIXED_PREFIX_LEN;
    let expected_ok = (flags & !HELLO_FLAG_HAS_VID_PID == 0)
        && usize::from(label_len) <= MAX_PRODUCT_LABEL_LEN
        && usize::from(label_len) == actual_extra
        && is_valid_product_label_bytes(&payload[HELLO_FIXED_PREFIX_LEN..]);
    let decoded = decode_frame_payload(KIND_HELLO, payload);
    match &decoded {
        Ok(Frame::Hello(meta)) => {
            assert!(expected_ok);
            assert_eq!(meta.product_label.len(), actual_extra);
            assert_eq!(
                meta.vid_pid.is_some(),
                (flags & HELLO_FLAG_HAS_VID_PID) != 0
            );
        },
        Ok(_) => unreachable!("KIND_HELLO must decode to Frame::Hello"),
        Err(_) => {
            assert!(!expected_ok);
        },
    }
    std::mem::forget(decoded);

    assert!(decode_frame_payload(KIND_HID_OUT, &[0u8; 2]).is_err());
    assert!(decode_frame_payload(KIND_HID_IN, &[0u8; 2]).is_err());
    assert!(decode_frame_payload(KIND_PING, &[0]).is_err());
    assert!(decode_frame_payload(KIND_PONG, &[0]).is_err());
    assert!(decode_frame_payload(KIND_DEVICE_READY, &[0]).is_err());
    let bad_kind: u8 = kani::any();
    kani::assume(!(1..=7).contains(&bad_kind));
    let unk = decode_frame_payload(bad_kind, &[]);
    assert!(matches!(
        unk,
        Err(ProtocolError::UnknownFrameKind(k)) if k == bad_kind
    ));
    std::mem::forget(unk);
}
