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

#![no_main]

use std::cell::RefCell;
use std::hint::black_box;
use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use rkyv::rancor::Error as RancorError;
use rkyv::util::AlignedVec;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::Serializable;
use wprs_proto::serialization::framing::ObjectDecompressor;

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
    if let Ok(req) = rkyv::from_bytes::<Request, RancorError>(buf) {
        black_box(req.priority());
    }
}

fn check_event(buf: &[u8]) {
    if let Ok(event) = rkyv::from_bytes::<Event, RancorError>(buf) {
        black_box(event.priority());
        black_box(event.can_coalesce_with(&Event::SessionLocked(false)));
    }
}

fn fuzz_framed_requests(data: &[u8]) {
    let mut cursor = Cursor::new(data);
    OBJ_DECOMPRESSOR.with(|cell| {
        let mut decomp = cell.borrow_mut();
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

fuzz_target!(|data: &[u8]| {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    match selector & 0x03 {
        0 => copy_aligned(rest, check_request),
        1 => copy_aligned(rest, check_event),
        2 => fuzz_framed_requests(rest),
        _ => fuzz_framed_events(rest),
    }
});
