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
use std::hint::black_box;
use std::io::Cursor;

use rkyv::rancor::Error as RancorError;
use rkyv::util::AlignedVec;
use wprs_protocol::serialization::ArchivedEvent;
use wprs_protocol::serialization::ArchivedRequest;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::Serializable;
use wprs_protocol::serialization::archived_request_transport_lane;
use wprs_protocol::serialization::deserialize_object;
use wprs_protocol::serialization::framing::ObjectDecompressor;
use wprs_protocol::serialization::peek_request_transport_lane;

const MAX_FRAMED_OBJECTS: usize = 8;

thread_local! {
    static ALIGNED_SCRATCH: RefCell<AlignedVec> = RefCell::new(AlignedVec::new());
    static OBJ_DECOMPRESSOR: RefCell<ObjectDecompressor> =
        RefCell::new(ObjectDecompressor::new().expect("ObjectDecompressor::new"));
}

fn copy_aligned<T>(data: &[u8], f: impl FnOnce(&[u8]) -> T) -> T {
    ALIGNED_SCRATCH.with(|cell| {
        let mut aligned = cell.borrow_mut();
        aligned.clear();
        aligned.extend_from_slice(data);
        f(&aligned)
    })
}

fn check_request(buf: &[u8]) {
    let peeked_lane = rkyv::access::<ArchivedRequest, RancorError>(buf)
        .ok()
        .map(archived_request_transport_lane);

    if let Ok(req) = deserialize_object::<Request>(buf) {
        let lane = req.transport_lane();
        assert_eq!(
            peeked_lane,
            Some(lane),
            "archived_request_transport_lane must match deserialized Request::transport_lane"
        );
        black_box(req.priority());
    }
}

fn check_event(buf: &[u8]) {
    if let Ok(archived) = rkyv::access::<ArchivedEvent, RancorError>(buf) {
        let validated = Event::validate_archived(archived).is_ok();
        let deserialized = deserialize_object::<Event>(buf);
        assert_eq!(
            validated,
            deserialized.is_ok(),
            "Event::validate_archived must agree with deserialize_object"
        );
        if let Ok(mut event) = deserialized {
            black_box(event.priority());
            black_box(event.transport_lane());
            drop(event.try_coalesce(Event::SessionLocked(false)));
        }
    }
}

fn fuzz_framed_requests(data: &[u8]) {
    let mut cursor = Cursor::new(data);
    OBJ_DECOMPRESSOR.with(|cell| {
        let mut decomp = cell.borrow_mut();
        drop(peek_request_transport_lane(&mut decomp, data));
        drop(decomp.read_framed_slice_with(data, |buf| {
            check_request(buf);
            Ok(())
        }));
        for _ in 0..MAX_FRAMED_OBJECTS {
            if cursor.position() as usize >= data.len() {
                break;
            }
            let res = decomp.read_framed_with(&mut cursor, |buf| {
                check_request(buf);
                Ok(())
            });
            if res.is_err() {
                break;
            }
        }
    });
}

fn fuzz_framed_events(data: &[u8]) {
    let mut cursor = Cursor::new(data);
    OBJ_DECOMPRESSOR.with(|cell| {
        let mut decomp = cell.borrow_mut();
        drop(decomp.read_framed_slice_with(data, |buf| {
            check_event(buf);
            Ok(())
        }));
        for _ in 0..MAX_FRAMED_OBJECTS {
            if cursor.position() as usize >= data.len() {
                break;
            }
            let res = decomp.read_framed_with(&mut cursor, |buf| {
                check_event(buf);
                Ok(())
            });
            if res.is_err() {
                break;
            }
        }
    });
}

pub fn fuzz(data: &[u8]) {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    match selector & 0x03 {
        0 => copy_aligned(rest, check_request),
        1 => copy_aligned(rest, check_event),
        2 => fuzz_framed_requests(rest),
        _ => fuzz_framed_events(rest),
    }
}
