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
use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use wprs_proto::serialization::ClientHandshake;
use wprs_proto::serialization::MessageType;
use wprs_proto::serialization::ServerHandshake;
use wprs_proto::serialization::framing::CompressedTile;
use wprs_proto::serialization::framing::CompressedTileStream;
use wprs_proto::serialization::framing::Framed;
use wprs_proto::serialization::framing::ObjectDecompressor;
use wprs_proto::serialization::framing::RawBufferHeader;
use wprs_proto::serialization::framing::TILE_PIXELS;
use wprs_proto::serialization::framing::TileRect;
use wprs_proto::serialization::framing::TileStreamMarker;
use wprs_proto::serialization::framing::VideoFrame;

thread_local! {
    static OBJ_DECOMPRESSOR: RefCell<ObjectDecompressor> =
        RefCell::new(ObjectDecompressor::new().expect("ObjectDecompressor::new"));
}

fn fuzz_raw_buffer_header(data: &[u8]) {
    let mut cursor = Cursor::new(data);
    if let Ok(header) = RawBufferHeader::framed_read(&mut cursor) {
        assert!(
            header.validate().is_ok(),
            "RawBufferHeader::framed_read accepted invalid header: {header:?}"
        );
        let mut wire = Vec::new();
        header
            .framed_write(&mut wire)
            .expect("validated RawBufferHeader must serialize");
        let reparsed = RawBufferHeader::framed_read(&mut wire.as_slice())
            .expect("serialized RawBufferHeader must round-trip");
        assert_eq!(reparsed, header);
    }
}

fn fuzz_compressed_tile(data: &[u8]) {
    let Some((&cfg, mut rest)) = data.split_first() else {
        return;
    };
    let has_alpha = (cfg & 0x01) != 0;
    let n_rects = usize::from((cfg >> 1) & 0x03) + 1;
    let wide_strip = (cfg & 0x08) != 0;

    let mut tile_rects = Vec::with_capacity(n_rects);
    for _ in 0..n_rects {
        let Some((spec, tail)) = rest.split_at_checked(4) else {
            return;
        };
        rest = tail;
        let w = if wide_strip {
            (u32::from(spec[0]) + 1) * 16
        } else {
            u32::from(spec[0]) + 1
        };
        let h = (u32::from(spec[1]) + 1).min((TILE_PIXELS as u32) / w);
        let x = u32::from(spec[2]) * 16;
        let y = u32::from(spec[3]) * 16;
        tile_rects.push(TileRect { x, y, w, h });
    }

    let mut cursor = Cursor::new(rest);
    for _ in 0..8 {
        if CompressedTile::read_framed(&tile_rects, has_alpha, &mut cursor).is_err() {
            break;
        }
    }
}

fn fuzz_tile_stream(data: &[u8]) {
    let mut cursor = Cursor::new(data);
    let outcome = CompressedTileStream::read_from_stream_with_interleave(
        &mut cursor,
        |stream| {
            drop(stream);
            Ok(())
        },
        |s| OBJ_DECOMPRESSOR.with(|cell| cell.borrow_mut().read_framed_with(s, |_| Ok(()))),
    );
    drop(outcome);
}

fn fuzz_video_frame(data: &[u8]) {
    let mut cursor = Cursor::new(data);
    if let Ok(frame) = VideoFrame::framed_read(&mut cursor) {
        assert!(
            frame.validate().is_ok(),
            "VideoFrame::framed_read accepted invalid frame: {frame:?}"
        );
        let mut wire = Vec::new();
        frame
            .framed_write(&mut wire)
            .expect("validated VideoFrame must serialize");
        let reparsed = VideoFrame::framed_read(&mut wire.as_slice())
            .expect("serialized VideoFrame must round-trip");
        assert_eq!(reparsed, frame);
    }
}

fn fuzz_client_handshake(data: &[u8]) {
    let mut cursor = Cursor::new(data);
    if let Ok(hs) = ClientHandshake::read_from(&mut cursor) {
        let mut wire = Vec::new();
        hs.write_to(&mut wire)
            .expect("decoded ClientHandshake must serialize");
        let reparsed = ClientHandshake::read_from(&mut wire.as_slice())
            .expect("serialized ClientHandshake must round-trip");
        assert_eq!(reparsed, hs);
    }
}

fn fuzz_server_handshake(data: &[u8]) {
    let mut cursor = Cursor::new(data);
    if let Ok(hs) = ServerHandshake::read_from(&mut cursor) {
        let mut wire = Vec::new();
        hs.write_to(&mut wire)
            .expect("decoded ServerHandshake must serialize");
        let reparsed = ServerHandshake::read_from(&mut wire.as_slice())
            .expect("serialized ServerHandshake must round-trip");
        assert_eq!(reparsed, hs);
    }
}

fn fuzz_vec_and_markers(data: &[u8]) {
    let mut cursor = Cursor::new(data);
    if let Ok(bytes) = <Vec<u8> as Framed>::framed_read(&mut cursor) {
        let mut wire = Vec::new();
        bytes
            .framed_write(&mut wire)
            .expect("decoded Vec<u8> must serialize");
        let reparsed = <Vec<u8> as Framed>::framed_read(&mut wire.as_slice())
            .expect("serialized Vec<u8> must round-trip");
        assert_eq!(reparsed, bytes);
    }
    let mut tag_cursor = Cursor::new(data);
    drop(MessageType::framed_read(&mut tag_cursor));
    drop(TileStreamMarker::framed_read(&mut tag_cursor));
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    match selector % 7 {
        0 => fuzz_raw_buffer_header(rest),
        1 => fuzz_compressed_tile(rest),
        2 => fuzz_tile_stream(rest),
        3 => fuzz_video_frame(rest),
        4 => fuzz_client_handshake(rest),
        5 => fuzz_server_handshake(rest),
        _ => fuzz_vec_and_markers(rest),
    }
});
