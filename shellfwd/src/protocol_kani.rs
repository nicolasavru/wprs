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

//! Kani bounded model-checking proofs for `shellfwd` `FrameDecoder` buffer
//! caps, `WriteQueue` byte accounting, and image/pixmap/menu wire bounds.

use std::io;
use std::io::Write;

use super::FRAME_HEADER_LEN;
use super::Frame;
use super::FrameDecoder;
use super::MAX_FRAME_LEN;
use super::MAX_IMAGE_BYTES;
use super::MAX_IMAGE_DIM;
use super::MAX_MENU_DEPTH;
use super::MAX_TRAY_PIXMAP_BYTES;
use super::MAX_TRAY_PIXMAP_DIM;
use super::NotificationImage;
use super::ProtocolError;
use super::TrayMenuItem;
use super::TrayPixmap;
use super::WriteQueue;
use super::validate_tray_menu_tree_from_depth;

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
fn stub_is_safe_icon_name(_raw: &str) -> bool {
    unreachable!("empty icon_name never calls is_safe_icon_name")
}

#[allow(dead_code)]
fn stub_unreachable_decode_frame_payload(_payload: &[u8]) -> Result<Frame, ProtocolError> {
    unreachable!("zero or > MAX_FRAME_LEN header must reject before decode_frame_payload")
}

struct SymbolicPartialWriter {
    max_per_call: usize,
    remaining_writes: u8,
    fail_mode: u8,
    written: [u8; 8],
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
#[kani::unwind(6)]
#[kani::stub(super::decode_frame_payload, stub_unreachable_decode_frame_payload)]
fn verify_frame_decoder_buffer_cap_and_header_rejection() {
    let limit: usize = kani::any();
    kani::assume((FRAME_HEADER_LEN..=8).contains(&limit));
    let mut dec = FrameDecoder {
        buf: Vec::with_capacity(8),
        offset: 0,
        max_buffer_bytes: limit,
    };
    let data = [0u8; 8];

    for _ in 0..2usize {
        let incoming: usize = kani::any();
        kani::assume(incoming <= 4);
        let before = dec.buffered_len();
        let res = dec.push_bytes(&data[..incoming]);
        if before + incoming > limit {
            assert!(matches!(
                res,
                Err(ProtocolError::BufferLimitExceeded {
                    buffered,
                    limit: lim,
                }) if buffered == before + incoming && lim == limit
            ));
            assert_eq!(dec.buffered_len(), before);
        } else {
            assert!(res.is_ok());
            assert_eq!(dec.buffered_len(), before + incoming);
        }
        std::mem::forget(res);
        assert!(dec.buffered_len() <= limit);
    }

    let mut hdr_dec = FrameDecoder {
        buf: Vec::with_capacity(FRAME_HEADER_LEN),
        offset: 0,
        max_buffer_bytes: FRAME_HEADER_LEN,
    };
    let declared_len: u32 = kani::any();
    kani::assume(declared_len == 0 || (declared_len as usize) > MAX_FRAME_LEN);
    hdr_dec.push_bytes(&declared_len.to_be_bytes()).unwrap();
    assert!(hdr_dec.has_complete_frame());
    let err = hdr_dec.next_frame().unwrap_err();
    if declared_len == 0 {
        assert!(matches!(err, ProtocolError::InvalidPayload { .. }));
    } else {
        assert!(matches!(
            err,
            ProtocolError::FrameTooLarge { len } if len == declared_len as usize
        ));
    }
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

    let mut writer = SymbolicPartialWriter {
        max_per_call: if kani::any() { 1 } else { 2 },
        remaining_writes: kani::any::<u8>() % 3,
        fail_mode: kani::any::<u8>() % 3,
        written: [0u8; 8],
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
fn verify_notification_image_and_tray_pixmap_validate_bounds() {
    let data_len: usize = kani::any();
    kani::assume(data_len <= 16);
    let img = NotificationImage {
        width: kani::any(),
        height: kani::any(),
        rowstride: kani::any(),
        has_alpha: kani::any(),
        bits_per_sample: kani::any(),
        channels: kani::any(),
        data: vec![0u8; data_len],
    };
    if img.validate().is_ok() {
        assert!((1..=MAX_IMAGE_DIM).contains(&img.width));
        assert!((1..=MAX_IMAGE_DIM).contains(&img.height));
        assert_eq!(img.bits_per_sample, 8);
        assert_eq!(img.channels, if img.has_alpha { 4 } else { 3 });
        let w = img.width as usize;
        let h = img.height as usize;
        let stride = img.rowstride as usize;
        let ch = img.channels as usize;
        assert!(stride <= MAX_IMAGE_BYTES);
        assert!(stride >= w * ch);
        assert!((h - 1) * stride + w * ch <= img.data.len());
    }

    let pm_len: usize = kani::any();
    kani::assume(pm_len <= 16);
    let pm = TrayPixmap {
        width: kani::any(),
        height: kani::any(),
        argb32: vec![0u8; pm_len],
    };
    if pm.validate().is_ok() {
        assert!((1..=MAX_TRAY_PIXMAP_DIM).contains(&pm.width));
        assert!((1..=MAX_TRAY_PIXMAP_DIM).contains(&pm.height));
        let expected = (pm.width as usize) * (pm.height as usize) * 4;
        assert!(expected <= MAX_TRAY_PIXMAP_BYTES);
        assert_eq!(pm.argb32.len(), expected);
    }
}

const KANI_MENU_STACK_CAP: usize = 4;

/// Fixed-capacity DFS stack substituting the temporary `Vec` inside
/// `validate_tray_menu_tree_from_depth` exclusively under `#[cfg(kani)]`.
pub(super) struct KaniMenuStack<'a> {
    items: [Option<(&'a TrayMenuItem, usize)>; KANI_MENU_STACK_CAP],
    len: usize,
}

impl<'a> KaniMenuStack<'a> {
    pub(super) const fn new() -> Self {
        Self {
            items: [None; KANI_MENU_STACK_CAP],
            len: 0,
        }
    }

    pub(super) fn push(&mut self, item: (&'a TrayMenuItem, usize)) {
        assert!(
            self.len < KANI_MENU_STACK_CAP,
            "KaniMenuStack capacity exceeded"
        );
        self.items[self.len] = Some(item);
        self.len += 1;
    }

    pub(super) fn pop(&mut self) -> Option<(&'a TrayMenuItem, usize)> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        self.items[self.len].take()
    }
}

#[kani::proof]
#[kani::unwind(3)]
#[kani::stub(super::is_safe_icon_name, stub_is_safe_icon_name)]
fn verify_validate_tray_menu_tree_depth_and_toggle_bounds() {
    let start_depth: usize = kani::any();
    kani::assume(start_depth <= MAX_MENU_DEPTH + 2);
    let leaf_toggle: i32 = kani::any();
    let has_child: bool = kani::any();
    let max_node_depth = if has_child {
        start_depth + 1
    } else {
        start_depth
    };
    let expected_ok = max_node_depth <= MAX_MENU_DEPTH && (-1..=1).contains(&leaf_toggle);

    let root = if has_child {
        TrayMenuItem {
            children: vec![TrayMenuItem {
                toggle_state: leaf_toggle,
                ..TrayMenuItem::default()
            }],
            ..TrayMenuItem::default()
        }
    } else {
        TrayMenuItem {
            toggle_state: leaf_toggle,
            ..TrayMenuItem::default()
        }
    };
    assert_eq!(
        validate_tray_menu_tree_from_depth(&root, start_depth).is_ok(),
        expected_ok
    );
    std::mem::forget(root);
}
