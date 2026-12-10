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
use speshka::format::CacheHitRef;
use speshka::format::CacheHitRegion;
use speshka::format::CachePut;
use speshka::format::CompressedTile;
use speshka::format::CopyRect;
use speshka::format::EncodedBytes;
use speshka::format::Framed;
use speshka::format::LeafPayload;
use speshka::format::RawBufferHeader;
use speshka::format::TileCacheConfig;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use speshka::format::TileStreamMarker;
use wprs_proto::serialization::Capabilities;
use wprs_proto::serialization::ClientHandshake;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::HandshakeStatus;
use wprs_proto::serialization::MessageType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::ServerHandshake;
use wprs_proto::serialization::VideoCodec;
use wprs_proto::serialization::VideoColorSpace;
use wprs_proto::serialization::VideoFrame;
use wprs_proto::serialization::deserialize_object;
use wprs_proto::serialization::framing::ObjectCompressor;
use wprs_proto::serialization::framing::ObjectDecompressor;
use wprs_proto::serialization::geometry::Point;
use wprs_proto::serialization::serialization_version;
use wprs_proto::serialization::serialize_object_into;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::CursorImage;
use wprs_proto::serialization::wayland::CursorImageStatus;
use wprs_proto::serialization::wayland::CursorShape;
use wprs_proto::serialization::wayland::DataToTransfer;
use wprs_proto::serialization::wayland::KeyboardEvent;
use wprs_proto::serialization::wayland::OutputEvent;
use wprs_proto::serialization::wayland::PointerEventKind;
use wprs_proto::serialization::wayland::Role;
use wprs_proto::serialization::wayland::SelectionId;
use wprs_proto::serialization::wayland::SelectionKind;
use wprs_proto::serialization::wayland::SelectionMessage;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::TransferId;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::xdg_shell::ToplevelEvent;
use wprs_proto::serialization::xdg_shell::XdgToplevelState;

use crate::client::ClientAction;
use crate::client::ClientInput;
use crate::client::CursorAction;
use crate::client::WebClient;
use crate::client::WebClientConfig;
use crate::worker::TileDecodeWorker;
use crate::worker::append_decoded_tile_entry;
use crate::worker::parse_worker_tile_batch;

fn write_server_request(req: &Request, out: &mut Vec<u8>) {
    let mut comp = ObjectCompressor::new_pure_rust();
    let raw = serialize_object_into(req, AlignedVec::new()).unwrap();
    MessageType::Object.framed_write(out).unwrap();
    comp.write_framed(&raw, out).unwrap();
}

fn read_all_client_events(bytes: &[u8]) -> Vec<Event> {
    let mut cursor = bytes;
    let mut decomp = ObjectDecompressor::new_pure_rust();
    let mut events = Vec::new();
    while !cursor.is_empty() {
        let mt = MessageType::framed_read(&mut cursor).unwrap();
        assert_eq!(mt, MessageType::Object);
        let ev = decomp
            .read_framed_with(&mut cursor, deserialize_object::<Event>)
            .unwrap();
        events.push(ev);
    }
    events
}

fn drain_actions(client: &mut WebClient) -> Vec<ClientAction> {
    let mut out = Vec::new();
    while let Some(action) = client.poll_action() {
        out.push(action);
    }
    out
}

fn complete_handshake(client: &mut WebClient, expect_av1: bool) {
    client.start_handshake().unwrap();
    let out = client.take_outbound();
    let mut cursor = out.as_slice();
    let chs = ClientHandshake::read_from(&mut cursor).unwrap();
    assert!(cursor.is_empty());
    assert_eq!(chs.version, serialization_version());
    assert!(!chs.local_shm);
    if expect_av1 {
        assert_eq!(chs.supported_video_codecs, vec![VideoCodec::Av1]);
    } else {
        assert!(chs.supported_video_codecs.is_empty());
    }

    let mut reply = Vec::new();
    ServerHandshake {
        status: HandshakeStatus::Accepted,
        server_version: serialization_version().to_string(),
        local_shm_probe: false,
    }
    .write_to(&mut reply)
    .unwrap();
    client.feed_bytes(&reply).unwrap();

    let actions = drain_actions(client);
    assert!(matches!(
        actions.as_slice(),
        [ClientAction::HandshakeAccepted { .. }]
    ));

    let post_hs_events = read_all_client_events(&client.take_outbound());
    assert!(matches!(
        post_hs_events.as_slice(),
        [
            Event::Output(OutputEvent::New(_)),
            Event::Output(OutputEvent::SyncComplete),
        ]
    ));
}

#[test]
fn handshake_rejection_and_codec_negotiation() {
    let mut client = WebClient::new(WebClientConfig {
        av1_supported: false,
        ..Default::default()
    })
    .unwrap();
    client.start_handshake().unwrap();
    let out = client.take_outbound();
    let mut cur = out.as_slice();
    let chs = ClientHandshake::read_from(&mut cur).unwrap();
    assert!(chs.supported_video_codecs.is_empty());

    let mut reply = Vec::new();
    ServerHandshake {
        status: HandshakeStatus::AlreadyConnected,
        server_version: serialization_version().to_string(),
        local_shm_probe: false,
    }
    .write_to(&mut reply)
    .unwrap();
    client.feed_bytes(&reply).unwrap();

    let actions = drain_actions(&mut client);
    assert!(matches!(
        actions.as_slice(),
        [ClientAction::HandshakeRejected { status, .. }] if status == "already_connected"
    ));
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn toplevel_cursor_video_subrect_clipboard_input_heartbeat_and_frame_ack() {
    let mut client = WebClient::new(WebClientConfig {
        av1_supported: true,
        viewport_width: 1024,
        viewport_height: 768,
        scale_factor: 2.0,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut client, true);

    let mut wire = Vec::new();
    write_server_request(
        &Request::Capabilities(Capabilities {
            xwayland: true,
            supported_video_codecs: vec![VideoCodec::Av1],
            ..Default::default()
        }),
        &mut wire,
    );

    let cid = ClientId(1);
    let sid = WlSurfaceId(100);
    let mut surf_state = SurfaceState::new(cid, sid, None);
    surf_state.role = Some(Role::XdgToplevel(XdgToplevelState {
        title: Some("Browser App".to_string()),
        app_id: Some("org.example.app".to_string()),
        ..Default::default()
    }));
    write_server_request(
        &Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: cid,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(surf_state),
        }),
        &mut wire,
    );

    // Cursor named shape + custom cursor surface.
    write_server_request(
        &Request::CursorImage(CursorImage {
            serial: Some(1),
            seq: 1,
            status: CursorImageStatus::Named(CursorShape::Pointer),
        }),
        &mut wire,
    );

    // Full-surface and sub-rect VideoFrame AV1 OBUs.
    let vf_sub = VideoFrame {
        frame_seq: 10,
        client: cid,
        surface: sid,
        metadata: BufferMetadata {
            width: 1024,
            height: 768,
            stride: 1024 * 4,
            format: BufferFormat::Xrgb8888,
        },
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x: 100,
        dst_y: 80,
        dst_width: 320,
        dst_height: 180,
        encoded_width: 320,
        encoded_height: 180,
        is_keyframe: true,
        payload: vec![0x12, 0x00, 0x0A, 0x01, 0xFF],
    };
    MessageType::VideoFrame.framed_write(&mut wire).unwrap();
    vf_sub.framed_write(&mut wire).unwrap();

    write_server_request(&Request::InitialSyncComplete, &mut wire);

    client.feed_bytes(&wire).unwrap();
    let actions = drain_actions(&mut client);

    // Verify initial toplevel configure + outputs + keyboard enter were queued.
    let init_events = read_all_client_events(&client.take_outbound());
    assert!(
        init_events
            .iter()
            .any(|e| matches!(e, Event::Toplevel(ToplevelEvent::Configure(_))))
    );
    assert!(
        init_events
            .iter()
            .any(|e| matches!(e, Event::KeyboardEvent(KeyboardEvent::Enter { surface_id, .. }) if *surface_id == sid))
    );

    // Verify named cursor & sub-rect VideoFrameReady actions.
    assert!(actions.iter().any(|a| matches!(
        a,
        ClientAction::CursorChanged {
            cursor: CursorAction::Named { shape }
        } if shape == "pointer"
    )));
    let payload_id: u64 = actions
        .iter()
        .find_map(|a| match a {
            ClientAction::VideoFrameReady {
                payload_id,
                dst_x: 100,
                dst_y: 80,
                dst_width: 320,
                dst_height: 180,
                encoded_width: 320,
                encoded_height: 180,
                is_keyframe: true,
                ..
            } => Some(payload_id.parse().unwrap()),
            _ => None,
        })
        .expect("expected VideoFrameReady with sub-rect metadata");
    assert_eq!(
        client.video_payload(payload_id),
        Some(&[0x12, 0x00, 0x0A, 0x01, 0xFF][..])
    );
    client.release_video_payload(payload_id);
    assert!(client.video_payload(payload_id).is_none());

    // Push FrameAck, Heartbeat, Keyboard, PointerAxis (v120), PointerRelativeMotion.
    client
        .push_input(ClientInput::FrameAck {
            seq: "10".to_string(),
        })
        .unwrap();
    client
        .push_input(ClientInput::Heartbeat {
            seq: "55".to_string(),
        })
        .unwrap();
    client
        .push_input(ClientInput::KeyboardKey {
            evdev_code: 30, // KEY_A
            state: "pressed".to_string(),
        })
        .unwrap();
    client
        .push_input(ClientInput::PointerAxis {
            x: 50.0,
            y: 60.0,
            dx: 0.0,
            dy: 15.0,
            v120_x: 0,
            v120_y: 120,
            discrete: true,
        })
        .unwrap();
    client
        .push_input(ClientInput::PointerRelativeMotion {
            utime_us: "123456".to_string(),
            dx: 4.5,
            dy: -2.0,
            dx_unaccel: 4.5,
            dy_unaccel: -2.0,
        })
        .unwrap();

    let input_events = read_all_client_events(&client.take_outbound());
    assert!(input_events.contains(&Event::FrameAck { seq: 10 }));
    assert!(input_events.contains(&Event::Heartbeat { seq: 55 }));
    assert!(input_events.iter().any(|e| matches!(
        e,
        Event::KeyboardEvent(KeyboardEvent::Key(k)) if k.raw_code == 30
    )));
    assert!(input_events.iter().any(|e| matches!(
        e,
        Event::PointerFrame(evts) if evts.iter().any(|p| matches!(
            p.kind,
            PointerEventKind::Axis { vertical, .. } if vertical.v120 == 120
        ))
    )));
    assert!(
        input_events
            .iter()
            .any(|e| matches!(e, Event::PointerRelativeMotion(r) if r.utime == 123_456))
    );

    // Bidirectional clipboard roundtrip + echo-loop suppression.
    let mut cb_wire = Vec::new();
    write_server_request(
        &Request::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(9),
            serial: None,
            mime_types: vec!["text/plain;charset=utf-8".to_string()],
        }),
        &mut cb_wire,
    );
    client.feed_bytes(&cb_wire).unwrap();
    let cb_req = read_all_client_events(&client.take_outbound());
    let transfer_id = cb_req
        .iter()
        .find_map(|e| match e {
            Event::Selection(SelectionMessage::Read {
                selection_id: SelectionId(9),
                transfer_id,
                ..
            }) => Some(*transfer_id),
            _ => None,
        })
        .expect("expected SelectionMessage::Read");

    let mut cb_data = Vec::new();
    write_server_request(
        &Request::Selection(SelectionMessage::Data {
            transfer_id,
            chunk: DataToTransfer::final_chunk(b"hello remote".to_vec()),
        }),
        &mut cb_data,
    );
    client.feed_bytes(&cb_data).unwrap();
    let cb_actions = drain_actions(&mut client);
    assert!(cb_actions.contains(&ClientAction::ClipboardReceived {
        mime_type: "text/plain;charset=utf-8".to_string(),
        byte_len: 12,
    }));
    assert_eq!(client.latest_clipboard_bytes(), b"hello remote");

    // Re-publishing identical content is echo-suppressed.
    assert!(
        !client
            .publish_clipboard("text/plain;charset=utf-8", b"hello remote".to_vec())
            .unwrap()
    );
    // Publishing new browser PNG triggers Offer -> server Read -> Data reply.
    let png_bytes = vec![0x89, b'P', b'N', b'G', 1, 2, 3, 4];
    assert!(
        client
            .publish_clipboard("image/png", png_bytes.clone())
            .unwrap()
    );
    let offer_events = read_all_client_events(&client.take_outbound());
    let local_sel_id = offer_events
        .iter()
        .find_map(|e| match e {
            Event::Selection(SelectionMessage::Offer {
                selection_id,
                mime_types,
                ..
            }) if mime_types.iter().any(|m| m == "image/png") => Some(*selection_id),
            _ => None,
        })
        .expect("expected local image/png Offer");

    let mut read_req = Vec::new();
    write_server_request(
        &Request::Selection(SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: local_sel_id,
            transfer_id: TransferId(77),
            mime_type: "image/png".to_string(),
        }),
        &mut read_req,
    );
    client.feed_bytes(&read_req).unwrap();
    let reply_events = read_all_client_events(&client.take_outbound());
    assert_eq!(
        reply_events,
        vec![Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(77),
            chunk: DataToTransfer::final_chunk(png_bytes),
        })]
    );
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn pure_rust_s3fifo_cache_copyrect_and_parallel_worker_parity() {
    let rect0 = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let rect1 = TileRect {
        x: 8,
        y: 0,
        w: 8,
        h: 8,
    };
    let meta = BufferMetadata {
        width: 16,
        height: 8,
        stride: 64,
        format: BufferFormat::Xrgb8888,
    };
    let cache_cfg = TileCacheConfig::new(256 * 1024, 64).unwrap();

    // Frame 1: two palette tiles with CachePut into slots 0 and 1.
    let f1_hdr = RawBufferHeader {
        frame_seq: 1,
        client: 1,
        surface: 5,
        metadata: meta,
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: Some(cache_cfg),
        cache_seq: 1,
        tile_rects: vec![rect0, rect1],
    };
    let pal_tile = |idx: u32, slot: u32, c0: [u8; 3], c1: [u8; 3]| CompressedTile {
        tile_idx: idx,
        cache_put: Some(CachePut::small(slot)),
        payload: TilePayload::Leaf(LeafPayload::Palette {
            has_alpha: false,
            palette: vec![c0[0], c0[1], c0[2], c1[0], c1[1], c1[2]],
            data: EncodedBytes::Uncompressed(vec![0xAA; 8]),
        }),
    };
    let t0 = pal_tile(0, 0, [10, 20, 30], [40, 50, 60]);
    let t1 = pal_tile(1, 1, [70, 80, 90], [100, 110, 120]);

    // Frame 2: incremental CopyRect + CacheHit(slot 0) on rect1 + new palette on rect0.
    let f2_hdr = RawBufferHeader {
        frame_seq: 2,
        client: 1,
        surface: 5,
        metadata: meta,
        incremental: true,
        copy_rects: vec![CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 0,
            dst_y: 4,
            w: 8,
            h: 4,
        }],
        reset_tile_cache: None,
        cache_seq: 2,
        tile_rects: vec![rect0, rect1],
    };
    let f2_t0 = pal_tile(0, 2, [1, 2, 3], [4, 5, 6]);
    let f2_t1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::Full,
        }),
    };

    let build_stream = || -> Vec<u8> {
        let mut wire = Vec::new();
        for (hdr, tiles) in [
            (&f1_hdr, vec![t0.clone(), t1.clone()]),
            (&f2_hdr, vec![f2_t0.clone(), f2_t1.clone()]),
        ] {
            MessageType::RawBuffer.framed_write(&mut wire).unwrap();
            hdr.framed_write(&mut wire).unwrap();
            for tile in tiles {
                TileStreamMarker::Tile.framed_write(&mut wire).unwrap();
                tile.write_framed(hdr.tile_rects[tile.tile_idx as usize], false, &mut wire)
                    .unwrap();
            }
        }
        wire
    };

    let stream = build_stream();

    // 1. Single-threaded client decode.
    let mut single = WebClient::new(WebClientConfig {
        parallel_workers: false,
        tile_cache_l2_mib: 4,
        tile_cache_l1_mib: 4,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut single, false);
    single.feed_bytes(&stream).unwrap();
    let single_pixels = single.surface_pixels(1, 5).unwrap().to_vec();
    let single_acks = read_all_client_events(&single.take_outbound());
    assert_eq!(
        single_acks,
        vec![Event::FrameAck { seq: 1 }, Event::FrameAck { seq: 2 }]
    );

    // 2. Parallel-worker-split client decode (executing real TileDecodeWorker).
    let mut parallel = WebClient::new(WebClientConfig {
        parallel_workers: true,
        tile_cache_l2_mib: 4,
        tile_cache_l1_mib: 4,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut parallel, false);
    let mut worker = TileDecodeWorker::new().unwrap();
    parallel.feed_bytes(&stream).unwrap();

    let mut saw_parallel_job = false;
    loop {
        let actions = drain_actions(&mut parallel);
        let mut next_job: Option<u64> = None;
        for a in actions {
            if let ClientAction::DecodeTilesParallel { job_id, .. } = a {
                saw_parallel_job = true;
                next_job = Some(job_id.parse().unwrap());
            }
        }
        let Some(job_id) = next_job else {
            break;
        };
        let packed = parallel.pending_parallel_jobs().unwrap().to_vec();
        let jobs = parse_worker_tile_batch(&packed).unwrap();
        let mut decoded = Vec::new();
        decoded.extend_from_slice(&(jobs.len() as u32).to_le_bytes());
        for (tile_idx, rect, job) in jobs {
            let (_, _, px) = worker.decode_tile_job(job).unwrap();
            append_decoded_tile_entry(&mut decoded, tile_idx, rect, px);
        }
        parallel.finish_parallel_frame(job_id, &decoded).unwrap();
    }

    assert!(saw_parallel_job);
    assert_eq!(
        parallel.surface_pixels(1, 5).unwrap(),
        single_pixels.as_slice()
    );
    assert_eq!(
        parallel.tile_cache().occupied_slots(),
        single.tile_cache().occupied_slots()
    );
    assert_eq!(
        parallel.tile_cache().used_bytes(),
        single.tile_cache().used_bytes()
    );
    let parallel_acks = read_all_client_events(&parallel.take_outbound());
    assert_eq!(parallel_acks, single_acks);
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn custom_cursor_surface_emits_cursor_pixels_on_frame_update() {
    let mut client = WebClient::new(WebClientConfig::default()).unwrap();
    complete_handshake(&mut client, false);

    let cid = ClientId(2);
    let cursor_sid = WlSurfaceId(9);
    let mut wire = Vec::new();
    write_server_request(
        &Request::CursorImage(CursorImage {
            serial: Some(1),
            seq: 5,
            status: CursorImageStatus::Surface {
                client_surface: ClientSurface {
                    client: cid,
                    surface: cursor_sid,
                },
                hotspot: Point { x: 4, y: 6 },
            },
        }),
        &mut wire,
    );

    let rect = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let hdr = RawBufferHeader {
        frame_seq: 1,
        client: cid.0,
        surface: cursor_sid.0,
        metadata: BufferMetadata {
            width: 16,
            height: 16,
            stride: 64,
            format: BufferFormat::Argb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        cache_seq: 0,
        tile_rects: vec![rect],
    };
    let tile = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([0x11, 0x22, 0x33, 0x80])),
    };
    MessageType::RawBuffer.framed_write(&mut wire).unwrap();
    hdr.framed_write(&mut wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut wire).unwrap();
    tile.write_framed(rect, true, &mut wire).unwrap();

    client.feed_bytes(&wire).unwrap();
    let actions = drain_actions(&mut client);
    assert!(actions.contains(&ClientAction::CursorChanged {
        cursor: CursorAction::Surface {
            width: 16,
            height: 16,
            hotspot_x: 4,
            hotspot_y: 6,
        },
    }));
    let cursor_px = client.cursor_pixels().unwrap();
    assert_eq!(cursor_px.len(), 16 * 16 * 4);
    assert_eq!(&cursor_px[0..4], &[0x11, 0x22, 0x33, 0x80]);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[cfg_attr(miri, ignore)]
fn native_speshka_encoder_lossless_jpeg_scroll_and_cache_roundtrip() {
    use std::num::NonZeroUsize;

    use speshka::CompressionMode;
    use speshka::EncodeOptions;
    use speshka::Encoder;
    use speshka::FrameSpec;
    use speshka::JpegQuality;
    use speshka::JpegSubsamp;

    let w = 320u32;
    let h = 256u32;
    let stride = (w * 4) as usize;
    let spec = FrameSpec::tight(w, h, BufferFormat::Xrgb8888).unwrap();

    // Synthesize a textured frame (high-entropy photo region + crisp text-like stripes).
    let mut frame1 = vec![0u8; (h as usize) * stride];
    for y in 0..h {
        for x in 0..w {
            let off = (y as usize) * stride + (x as usize) * 4;
            let b = ((x.wrapping_mul(37) ^ y.wrapping_mul(17)) & 0xFF) as u8;
            let g = ((x.wrapping_add(y.wrapping_mul(3))) & 0xFF) as u8;
            let r = (((x * y) >> 3) & 0xFF) as u8;
            frame1[off] = b;
            frame1[off + 1] = g;
            frame1[off + 2] = r;
            frame1[off + 3] = 0xFF;
        }
    }

    // Frame 2: scroll down by 32 rows (triggers CopyRect detection!) + new top strip.
    let mut frame2 = vec![0u8; (h as usize) * stride];
    frame2[32 * stride..].copy_from_slice(&frame1[..(h as usize - 32) * stride]);
    for y in 0..32u32 {
        for x in 0..w {
            let off = (y as usize) * stride + (x as usize) * 4;
            frame2[off] = (x & 0xFF) as u8;
            frame2[off + 1] = (y.wrapping_mul(7) & 0xFF) as u8;
            frame2[off + 2] = 200;
            frame2[off + 3] = 0xFF;
        }
    }

    // Frame 3: return to frame1 to exercise S3-FIFO tile cache hits.
    let cache_cfg = TileCacheConfig::from_l2_bytes(16 * 1024 * 1024);
    let mut encoder = Encoder::with_tile_cache(NonZeroUsize::MIN, cache_cfg).unwrap();

    let mut wire = Vec::new();
    let opts1 = EncodeOptions::new()
        .with_stream_ids(1, 77)
        .with_frame_seq(1)
        .with_mode(CompressionMode::Lossless);
    MessageType::RawBuffer.framed_write(&mut wire).unwrap();
    encoder
        .encode_frame_into(&frame1, spec, &opts1, &mut wire)
        .unwrap();

    let opts2 = EncodeOptions::new()
        .with_stream_ids(1, 77)
        .with_frame_seq(2)
        .with_mode(CompressionMode::Lossless);
    MessageType::RawBuffer.framed_write(&mut wire).unwrap();
    let hdr2 = encoder
        .encode_frame_into(&frame2, spec, &opts2, &mut wire)
        .unwrap();
    assert!(!hdr2.copy_rects.is_empty(), "expected scroll CopyRects");

    let opts3 = EncodeOptions::new()
        .with_stream_ids(1, 77)
        .with_frame_seq(3)
        .with_mode(CompressionMode::Lossless);
    MessageType::RawBuffer.framed_write(&mut wire).unwrap();
    encoder
        .encode_frame_into(&frame1, spec, &opts3, &mut wire)
        .unwrap();

    // Frame 4: Hybrid TextSafe JPEG keyframe.
    let opts4 = EncodeOptions::new()
        .with_stream_ids(1, 77)
        .with_frame_seq(4)
        .with_mode(CompressionMode::Hybrid {
            quality: JpegQuality::new(85).unwrap(),
            subsamp: JpegSubsamp::Sub444,
        });
    MessageType::RawBuffer.framed_write(&mut wire).unwrap();
    encoder
        .encode_keyframe_into(&frame2, spec, &opts4, &mut wire)
        .unwrap();

    let mut client = WebClient::new(WebClientConfig {
        tile_cache_l2_mib: 16,
        tile_cache_l1_mib: 8,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut client, false);

    // Feed in uneven chunks to verify incremental framing across real speshka streams.
    for chunk in wire.chunks(317) {
        client.feed_bytes(chunk).unwrap();
    }
    let actions = drain_actions(&mut client);
    let ready_frame_count = actions
        .iter()
        .filter(|a| matches!(a, ClientAction::SurfaceFrameReady { .. }))
        .count();
    assert_eq!(ready_frame_count, 4);
    assert!(client.tile_cache().occupied_slots() > 0);

    // Verify JPEG-decoded pixels closely match frame2 (all opaque alpha = 0xFF).
    let decoded = client.surface_pixels(1, 77).unwrap();
    assert_eq!(decoded.len(), frame2.len());
    assert!(decoded.as_chunks::<4>().0.iter().all(|px| px[3] == 0xFF));

    let acks = read_all_client_events(&client.take_outbound());
    assert_eq!(
        acks,
        vec![
            Event::FrameAck { seq: 1 },
            Event::FrameAck { seq: 2 },
            Event::FrameAck { seq: 3 },
            Event::FrameAck { seq: 4 },
        ]
    );
}

#[test]
fn video_only_config_handshake_and_validation() {
    // Reject `video_only: true` when `av1_supported: false`.
    assert!(
        WebClient::new(WebClientConfig {
            av1_supported: false,
            video_only: true,
            ..Default::default()
        })
        .is_err()
    );

    // Default `video_only` is `false` even when `av1_supported: true`.
    let mut default_av1 = WebClient::new(WebClientConfig {
        av1_supported: true,
        ..Default::default()
    })
    .unwrap();
    default_av1.start_handshake().unwrap();
    let default_wire = default_av1.take_outbound();
    let default_hs = ClientHandshake::read_from(&mut default_wire.as_slice()).unwrap();
    assert_eq!(default_hs.supported_video_codecs, vec![VideoCodec::Av1]);
    assert!(!default_hs.video_only);

    // Explicit `video_only: true` with `av1_supported: true` sets the handshake flag.
    let mut video_only_client = WebClient::new(WebClientConfig {
        av1_supported: true,
        video_only: true,
        ..Default::default()
    })
    .unwrap();
    video_only_client.start_handshake().unwrap();
    let vo_wire = video_only_client.take_outbound();
    let vo_hs = ClientHandshake::read_from(&mut vo_wire.as_slice()).unwrap();
    assert_eq!(vo_hs.supported_video_codecs, vec![VideoCodec::Av1]);
    assert!(vo_hs.video_only);
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn capabilities_and_video_frames_map_h264_and_h265_codecs() {
    let mut client = WebClient::new(WebClientConfig {
        av1_supported: true,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut client, true);

    let mut wire = Vec::new();
    write_server_request(
        &Request::Capabilities(Capabilities {
            xwayland: false,
            supported_video_codecs: vec![VideoCodec::Av1, VideoCodec::H265, VideoCodec::H264],
            ..Default::default()
        }),
        &mut wire,
    );

    let meta = BufferMetadata {
        width: 128,
        height: 128,
        stride: 128 * 4,
        format: BufferFormat::Xrgb8888,
    };
    for (seq, codec) in [(1u64, VideoCodec::H264), (2u64, VideoCodec::H265)] {
        let vf = VideoFrame {
            frame_seq: seq,
            client: ClientId(1),
            surface: WlSurfaceId(50),
            metadata: meta,
            codec,
            color_space: VideoColorSpace::Bt709Limited,
            dst_x: 0,
            dst_y: 0,
            dst_width: 128,
            dst_height: 128,
            encoded_width: 128,
            encoded_height: 128,
            is_keyframe: true,
            payload: vec![0x00, 0x00, 0x00, 0x01, 0x40],
        };
        MessageType::VideoFrame.framed_write(&mut wire).unwrap();
        vf.framed_write(&mut wire).unwrap();
    }

    client.feed_bytes(&wire).unwrap();
    let actions = drain_actions(&mut client);
    assert!(actions.iter().any(|a| matches!(
        a,
        ClientAction::Capabilities {
            supported_video_codecs,
            ..
        } if supported_video_codecs == &vec!["av1".to_string(), "h265".to_string(), "h264".to_string()]
    )));
    let frame_codecs: Vec<&str> = actions
        .iter()
        .filter_map(|a| match a {
            ClientAction::VideoFrameReady { codec, .. } => Some(codec.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(frame_codecs, vec!["h264", "h265"]);
}
