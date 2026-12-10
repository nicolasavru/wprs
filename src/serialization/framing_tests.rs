// Copyright 2025 Google LLC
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

use super::*;
use crate::serialization::MessageType;
use crate::serialization::wayland::BufferFormat;

#[test]
fn test_usize_framed_write_u32_overflow() {
    assert!(
        ((u32::MAX as usize) + 1)
            .framed_write(&mut Vec::new())
            .is_err()
    );
}

#[test]
fn test_vec_u8_framed_read_short_read_and_roundtrip() {
    assert!(Vec::<u8>::framed_read(&mut [0u8, 0, 0, 4, 1, 2].as_slice()).is_err());
    assert!(Vec::<u8>::framed_read(&mut [0xFFu8; 4].as_slice()).is_err());
    assert_eq!(
        Vec::<u8>::framed_read(&mut [0u8, 0, 0, 2, 1, 2].as_slice()).unwrap(),
        vec![1, 2]
    );
}

#[test]
fn test_fixed_width_helpers_roundtrip_and_short_read() {
    let mut wire = Vec::new();
    write_fixed::<7, _>(&mut wire, |cur| {
        cur.put_u8(0xAA);
        cur.put_u16(0x1234);
        cur.put_u32(0xDEAD_BEEF);
    })
    .unwrap();
    assert_eq!(wire, [0xAA, 0x12, 0x34, 0xDE, 0xAD, 0xBE, 0xEF]);

    let decoded = read_fixed::<7, _, _>(&mut wire.as_slice(), |cur| {
        Ok((cur.get_u8(), cur.get_u16(), cur.get_u32()))
    })
    .unwrap();
    assert_eq!(decoded, (0xAA, 0x1234, 0xDEAD_BEEF));

    assert!(
        read_fixed::<7, _, _>(&mut wire[..6].as_ref(), |cur| {
            Ok((cur.get_u8(), cur.get_u16(), cur.get_u32()))
        })
        .is_err()
    );
}

#[test]
fn test_wire_enum_tags_and_invalid_values() {
    assert_eq!(u8::from(BufferFormat::Argb8888), 0);
    assert_eq!(u8::from(BufferFormat::Xrgb8888), 1);
    assert_eq!(
        decode_tag::<BufferFormat>(0, "BufferFormat").unwrap(),
        BufferFormat::Argb8888
    );
    assert_eq!(
        decode_tag::<BufferFormat>(1, "BufferFormat").unwrap(),
        BufferFormat::Xrgb8888
    );
    assert!(decode_tag::<BufferFormat>(2, "BufferFormat").is_err());

    assert_eq!(u8::from(MessageType::Object), 0);
    assert_eq!(u8::from(MessageType::RawBuffer), 1);
    let mut wire = Vec::new();
    MessageType::Object.framed_write(&mut wire).unwrap();
    MessageType::RawBuffer.framed_write(&mut wire).unwrap();
    assert_eq!(wire, [0, 1]);
    let mut cur = wire.as_slice();
    assert_eq!(
        MessageType::framed_read(&mut cur).unwrap(),
        MessageType::Object
    );
    assert_eq!(
        MessageType::framed_read(&mut cur).unwrap(),
        MessageType::RawBuffer
    );
    assert!(read_tag::<MessageType, _>(&mut [2u8].as_slice(), "MessageType").is_err());
    assert!(read_tag::<MessageType, _>(&mut [].as_slice(), "MessageType").is_err());
}

#[test]
fn test_u64_framed_roundtrip_and_short_read() {
    for val in [0u64, 1, 123_456_789_012, u64::MAX] {
        let mut wire = Vec::new();
        val.framed_write(&mut wire).unwrap();
        assert_eq!(wire.len(), 8);
        assert_eq!(u64::framed_read(&mut wire.as_slice()).unwrap(), val);
    }
    assert!(u64::framed_read(&mut [0u8; 7].as_slice()).is_err());
}
