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
use wprs_protocol::serialization::ClientHandshake;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::HandshakeStatus;
use wprs_protocol::serialization::MessageType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::ServerHandshake;
use wprs_protocol::serialization::TileCacheResumeToken;
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::VideoColorSpace;
use wprs_protocol::serialization::VideoFrame;
use wprs_protocol::serialization::deserialize_object;
use wprs_protocol::serialization::framing::ObjectCompressor;
use wprs_protocol::serialization::framing::ObjectDecompressor;
use wprs_protocol::serialization::serialization_version;
use wprs_protocol::serialization::serialize_object_into;
use wprs_protocol::serialization::wayland::DataToTransfer;
use wprs_protocol::serialization::wayland::SelectionMessage;
use wprs_protocol::serialization::wayland::TransferId;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::protocol::MAX_WIRE_BUFFER_BYTES;
use crate::protocol::WireItem;
use crate::protocol::WireReader;
use crate::protocol::WireWriter;

fn encode_server_object(req: &Request, out: &mut Vec<u8>) {
    let mut comp = ObjectCompressor::new(1).unwrap();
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

    encode_server_object(
        &Request::HeartbeatAck {
            seq: 42,
            uplink_congested: false,
        },
        &mut wire,
    );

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
        dict_ops: Vec::new(),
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
    let mut comp = ObjectCompressor::new(1).unwrap();
    let interleaved = serialize_object_into(
        &Request::HeartbeatAck {
            seq: 99,
            uplink_congested: true,
        },
        AlignedVec::new(),
    )
    .unwrap();
    comp.write_framed(&interleaved, &mut wire).unwrap();

    TileStreamMarker::Tile.framed_write(&mut wire).unwrap();
    tile1.write_framed(rect1, false, &mut wire).unwrap();

    // Sub-rect VideoFrame with non-zero capture_ts_us (76-byte header).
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
        capture_ts_us: 12_345_678,
        payload: vec![0x12, 0x00, 0x0A, 0x04, 0xAA, 0xBB],
    };
    MessageType::VideoFrame.framed_write(&mut wire).unwrap();
    vf.framed_write(&mut wire).unwrap();

    MessageType::Displaced.framed_write(&mut wire).unwrap();

    let mut reader = WireReader::new().unwrap();
    let mut items = Vec::new();
    for b in &wire {
        reader.push_bytes(&[*b]).unwrap();
        while let Some(item) = reader.next_item().unwrap() {
            items.push(item);
        }
    }

    assert_eq!(reader.buffered_len(), 0);
    // Incremental streaming order (`27.1`):
    // 0: Handshake, 1: HeartbeatAck(42), 2: RawBufferStart(header),
    // 3: RawBufferTileChunk([tile0]), 4: Interleaved HeartbeatAck(99),
    // 5: RawBufferTileChunk([tile1]), 6: RawBufferEnd,
    // 7: VideoFrame, 8: Displaced.
    assert_eq!(items.len(), 9);
    assert!(matches!(&items[0], WireItem::Handshake(hs) if *hs == server_hs));
    assert!(matches!(
        items[1],
        WireItem::Request(Request::HeartbeatAck {
            seq: 42,
            uplink_congested: false
        })
    ));
    assert!(matches!(&items[2], WireItem::RawBufferStart(got_hdr) if *got_hdr == header));
    assert!(matches!(&items[3], WireItem::RawBufferTileChunk(ts) if ts.as_slice() == [tile0]));
    assert!(matches!(
        items[4],
        WireItem::Request(Request::HeartbeatAck {
            seq: 99,
            uplink_congested: true
        })
    ));
    assert!(matches!(&items[5], WireItem::RawBufferTileChunk(ts) if ts.as_slice() == [tile1]));
    assert!(matches!(items[6], WireItem::RawBufferEnd));
    assert!(matches!(&items[7], WireItem::VideoFrame(got) if *got == vf));
    assert!(matches!(items[8], WireItem::Displaced));

    // Verify object-only lane reader rejects RawBuffer and accepts Objects.
    let mut lane_reader = WireReader::new_object_lane().unwrap();
    let mut obj_wire = Vec::new();
    encode_server_object(
        &Request::HeartbeatAck {
            seq: 7,
            uplink_congested: false,
        },
        &mut obj_wire,
    );
    lane_reader.push_bytes(&obj_wire).unwrap();
    assert!(matches!(
        lane_reader.next_item().unwrap(),
        Some(WireItem::Request(Request::HeartbeatAck { seq: 7, .. }))
    ));
    lane_reader
        .push_bytes(&[MessageType::RawBuffer as u8])
        .unwrap();
    assert!(lane_reader.next_item().is_err());
}

#[test]
fn wire_reader_enforces_max_buffer_bytes() {
    let cap = if cfg!(miri) {
        1024
    } else {
        MAX_WIRE_BUFFER_BYTES
    };
    let mut reader = WireReader::with_max_buffer_bytes(cap).unwrap();
    let err = reader.push_bytes(&vec![0u8; cap + 1]);
    assert!(err.is_err());
    assert_eq!(reader.buffered_len(), 0);
}

// Upstream `rkyv 0.8`'s `ArchivedVec::as_slice` dereferences `RelPtr` outside
// `&self`'s Stacked Borrows tag; run under Tree Borrows via
// `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn wire_writer_separates_interactive_and_bulk_queues() {
    let mut writer = WireWriter::new().unwrap();
    writer
        .write_event(&Event::Heartbeat {
            seq: 1,
            last_rtt_us: None,
        })
        .unwrap();
    writer
        .write_bulk_event(&Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(5),
            chunk: DataToTransfer::final_chunk(b"bulk-payload".to_vec()),
        }))
        .unwrap();
    assert!(writer.has_outbound());
    assert!(writer.has_bulk_outbound());

    let interactive = writer.take_outbound();
    assert!(!writer.has_outbound());
    assert!(writer.has_bulk_outbound());
    let bulk = writer.take_bulk_chunk();
    assert!(!writer.has_bulk_outbound());
    assert_eq!(writer.bulk_queued_bytes(), 0);

    let mut decomp = ObjectDecompressor::new().unwrap();
    let mut cur = interactive.as_slice();
    assert_eq!(
        MessageType::framed_read(&mut cur).unwrap(),
        MessageType::Object
    );
    let ev = decomp
        .read_framed_with(&mut cur, deserialize_object::<Event>)
        .unwrap();
    assert_eq!(
        ev,
        Event::Heartbeat {
            seq: 1,
            last_rtt_us: None
        }
    );

    let mut bcur = bulk.as_slice();
    assert_eq!(
        MessageType::framed_read(&mut bcur).unwrap(),
        MessageType::Object
    );
    let bev = decomp
        .read_framed_with(&mut bcur, deserialize_object::<Event>)
        .unwrap();
    assert_eq!(
        bev,
        Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(5),
            chunk: DataToTransfer::final_chunk(b"bulk-payload".to_vec()),
        })
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn wire_writer_roundtrips_handshake_and_compressed_large_event() {
    let mut writer = WireWriter::new().unwrap();
    let hs = ClientHandshake::new(
        true,
        false,
        serialization_version(),
        TileCacheResumeToken::NONE,
        TileCacheConfig::from_l2_bytes(16 * 1024 * 1024),
        vec![VideoCodec::Av1],
    );
    writer.write_client_handshake(&hs).unwrap();
    writer
        .write_event(&Event::Heartbeat {
            seq: 123,
            last_rtt_us: None,
        })
        .unwrap();
    writer
        .write_event(&Event::FrameAck {
            seq: 456,
            queue_depth: 0,
            decode_us: 0,
            client_recv_us: 0,
            cache_state_digest: 0xABCD,
        })
        .unwrap();

    // Large event > 4096 bytes exercises C libzstd object compression.
    let big_data = vec![0x5Au8; 12_000];
    writer
        .write_event(&Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(7),
            chunk: DataToTransfer::final_chunk(big_data.clone()),
        }))
        .unwrap();

    let out = writer.take_outbound();
    assert!(!writer.has_outbound());

    let mut cursor = out.as_slice();
    let decoded_hs = ClientHandshake::read_from(&mut cursor).unwrap();
    assert_eq!(decoded_hs, hs);

    let mut decomp = ObjectDecompressor::new().unwrap();
    for expected in [
        Event::Heartbeat {
            seq: 123,
            last_rtt_us: None,
        },
        Event::FrameAck {
            seq: 456,
            queue_depth: 0,
            decode_us: 0,
            client_recv_us: 0,
            cache_state_digest: 0xABCD,
        },
        Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(7),
            chunk: DataToTransfer::final_chunk(big_data),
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
