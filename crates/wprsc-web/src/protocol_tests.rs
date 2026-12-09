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

use rkyv::util::AlignedVec;
use speshka::format::BufferFormat;
use speshka::format::BufferMetadata;
use speshka::format::CompressedTile;
use speshka::format::Framed;
use speshka::format::LeafPayload;
use speshka::format::RawBufferHeader;
use speshka::format::TileCacheConfig;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use speshka::format::TileStreamMarker;
use wprs_proto::serialization::ClientHandshake;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::HandshakeStatus;
use wprs_proto::serialization::MessageType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::ServerHandshake;
use wprs_proto::serialization::TileCacheResumeToken;
use wprs_proto::serialization::VideoCodec;
use wprs_proto::serialization::VideoColorSpace;
use wprs_proto::serialization::VideoFrame;
use wprs_proto::serialization::deserialize_object;
use wprs_proto::serialization::framing::ObjectCompressor;
use wprs_proto::serialization::framing::ObjectDecompressor;
use wprs_proto::serialization::serialization_version;
use wprs_proto::serialization::serialize_object_into;
use wprs_proto::serialization::wayland::WlSurfaceId;

use crate::protocol::WireItem;
use crate::protocol::WireReader;
use crate::protocol::WireWriter;

fn encode_server_object(req: &Request, out: &mut Vec<u8>) {
    let mut comp = ObjectCompressor::new_pure_rust();
    let raw = serialize_object_into(req, AlignedVec::new()).unwrap();
    MessageType::Object.framed_write(out).unwrap();
    comp.write_framed(&raw, out).unwrap();
}

#[test]
fn incremental_byte_by_byte_stream_handshake_object_rawbuffer_interleave_and_video() {
    let mut wire = Vec::new();
    let server_hs = ServerHandshake {
        status: HandshakeStatus::Accepted,
        server_version: serialization_version().to_string(),
        local_shm_probe: false,
    };
    server_hs.write_to(&mut wire).unwrap();

    encode_server_object(&Request::HeartbeatAck { seq: 42 }, &mut wire);

    // RawBuffer with 2 Solid tiles and an interleaved HeartbeatAck between them.
    let rect0 = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let rect1 = TileRect {
        x: 16,
        y: 0,
        w: 16,
        h: 16,
    };
    let header = RawBufferHeader {
        frame_seq: 7,
        client: 1,
        surface: 2,
        metadata: BufferMetadata {
            width: 32,
            height: 16,
            stride: 128,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        cache_seq: 0,
        tile_rects: vec![rect0, rect1],
    };
    let tile0 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
    };
    let tile1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([40, 50, 60, 0xFF])),
    };

    MessageType::RawBuffer.framed_write(&mut wire).unwrap();
    header.framed_write(&mut wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut wire).unwrap();
    tile0.write_framed(rect0, false, &mut wire).unwrap();

    // Interleaved high-priority object mid-RawBuffer.
    TileStreamMarker::InterleavedObject
        .framed_write(&mut wire)
        .unwrap();
    let mut comp = ObjectCompressor::new_pure_rust();
    let interleaved =
        serialize_object_into(&Request::HeartbeatAck { seq: 99 }, AlignedVec::new()).unwrap();
    comp.write_framed(&interleaved, &mut wire).unwrap();

    TileStreamMarker::Tile.framed_write(&mut wire).unwrap();
    tile1.write_framed(rect1, false, &mut wire).unwrap();

    // Sub-rect VideoFrame.
    let vf = VideoFrame {
        frame_seq: 8,
        client: ClientId(1),
        surface: WlSurfaceId(2),
        metadata: BufferMetadata {
            width: 640,
            height: 360,
            stride: 640 * 4,
            format: BufferFormat::Xrgb8888,
        },
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x: 64,
        dst_y: 32,
        dst_width: 320,
        dst_height: 180,
        encoded_width: 320,
        encoded_height: 180,
        is_keyframe: true,
        payload: vec![0x12, 0x00, 0x0A, 0x04, 0xAA, 0xBB],
    };
    MessageType::VideoFrame.framed_write(&mut wire).unwrap();
    vf.framed_write(&mut wire).unwrap();

    MessageType::Displaced.framed_write(&mut wire).unwrap();

    // Feed 1 byte at a time to exercise every partial-read boundary.
    let mut reader = WireReader::new();
    let mut items = Vec::new();
    for b in &wire {
        reader.push_bytes(&[*b]).unwrap();
        while let Some(item) = reader.next_item().unwrap() {
            items.push(item);
        }
    }

    assert_eq!(reader.buffered_len(), 0);
    assert_eq!(items.len(), 6);
    assert!(matches!(&items[0], WireItem::Handshake(hs) if *hs == server_hs));
    assert!(matches!(
        items[1],
        WireItem::Request(Request::HeartbeatAck { seq: 42 })
    ));
    assert!(matches!(
        items[2],
        WireItem::Request(Request::HeartbeatAck { seq: 99 })
    ));
    match &items[3] {
        WireItem::RawBuffer {
            header: got_hdr,
            tiles,
        } => {
            assert_eq!(got_hdr, &header);
            assert_eq!(tiles.as_slice(), &[tile0, tile1]);
        },
        other => panic!("expected RawBuffer, got {other:?}"),
    }
    assert!(matches!(&items[4], WireItem::VideoFrame(got) if *got == vf));
    assert!(matches!(items[5], WireItem::Displaced));
}

// Upstream `rkyv 0.8`'s `ArchivedVec::as_slice` dereferences `RelPtr` outside
// `&self`'s Stacked Borrows tag; run under Tree Borrows via
// `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn wire_writer_roundtrips_handshake_and_compressed_large_event() {
    let mut writer = WireWriter::new();
    let hs = ClientHandshake::new(
        true,
        false,
        serialization_version(),
        TileCacheResumeToken::NONE,
        TileCacheConfig::from_l2_bytes(16 * 1024 * 1024),
        vec![VideoCodec::Av1],
    );
    writer.write_client_handshake(&hs).unwrap();
    writer.write_event(&Event::Heartbeat { seq: 123 }).unwrap();
    writer.write_event(&Event::FrameAck { seq: 456 }).unwrap();

    // Large event > 4096 bytes exercises pure-Rust RFC 8878 raw-block Zstd framing.
    let big_data = vec![0x5Au8; 12_000];
    writer
        .write_event(&Event::Selection(
            wprs_proto::serialization::wayland::SelectionMessage::Data {
                transfer_id: wprs_proto::serialization::wayland::TransferId(7),
                chunk: wprs_proto::serialization::wayland::DataToTransfer::final_chunk(
                    big_data.clone(),
                ),
            },
        ))
        .unwrap();

    let out = writer.take_outbound();
    assert!(!writer.has_outbound());

    let mut cursor = out.as_slice();
    let decoded_hs = ClientHandshake::read_from(&mut cursor).unwrap();
    assert_eq!(decoded_hs, hs);

    let mut decomp = ObjectDecompressor::new_pure_rust();
    for expected in [
        Event::Heartbeat { seq: 123 },
        Event::FrameAck { seq: 456 },
        Event::Selection(wprs_proto::serialization::wayland::SelectionMessage::Data {
            transfer_id: wprs_proto::serialization::wayland::TransferId(7),
            chunk: wprs_proto::serialization::wayland::DataToTransfer::final_chunk(big_data),
        }),
    ] {
        let mt = MessageType::framed_read(&mut cursor).unwrap();
        assert_eq!(mt, MessageType::Object);
        let ev = decomp
            .read_framed_with(&mut cursor, deserialize_object::<Event>)
            .unwrap();
        assert_eq!(ev, expected);
    }
    assert!(cursor.is_empty());
}
