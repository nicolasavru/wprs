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

use std::collections::BTreeMap;
use std::io::Cursor;
use std::num::NonZeroUsize;
use std::path::Path;
use std::path::PathBuf;

use audiofwd::codec::ChannelLayout;
use audiofwd::protocol as audio_proto;
use audiofwd::spa_pod;
use fidofwd::ctaphid;
use fidofwd::protocol as fido_proto;
use rkyv::util::AlignedVec;
use shellfwd::protocol as shell_proto;
use speshka::Encoder;
use speshka::format::AlphaChannel;
use speshka::format::BandDictKind;
use speshka::format::BandDictMeta;
use speshka::format::BandDictOp;
use speshka::format::BufferFormat;
use speshka::format::BufferMetadata;
use speshka::format::CompressedTile;
use speshka::format::CompressedTileStream;
use speshka::format::CompressionMode;
use speshka::format::CopyRect;
use speshka::format::EncodeOptions;
use speshka::format::EncodedBytes;
use speshka::format::FrameSpec;
use speshka::format::Framed;
use speshka::format::JpegQuality;
use speshka::format::JpegSubsamp;
use speshka::format::LeafPayload;
use speshka::format::RawBufferHeader;
use speshka::format::TileCacheConfig;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use wprs_protocol::serialization::Capabilities;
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
use wprs_protocol::serialization::framing::ObjectCompressor;
use wprs_protocol::serialization::serialization_version;
use wprs_protocol::serialization::serialize_object_into;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::wire_trace;
use wprs_protocol::wire_trace::WireTraceHeader;
use wprs_protocol::wire_trace::WireTraceRecord;
use wprs_protocol::wire_trace::WireTraceWriter;
use wprsc::video::bitstream::PROBE_IDR_128X128_AV1;
use wprsc::video::bitstream::PROBE_IDR_128X128_H264;
use wprsc::video::bitstream::PROBE_IDR_128X128_H265;
use wprsc_web::worker;

const MAX_TOTAL_CORPUS_BYTES: usize = 100 * 1024;
const MIN_SEEDS_PER_TARGET: usize = 4;

fn with_prefix(prefix: &[u8], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(prefix.len() + body.len());
    out.extend_from_slice(prefix);
    out.extend_from_slice(body);
    out
}

fn synthetic_frame_pixels(w: usize, h: usize, variant: u8) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            match variant {
                // UI-like text/blocks (exercises Solid, Palette, BandRepRow).
                0 => {
                    let is_glyph = (x % 7 < 3 && y % 11 < 7) || (y == h / 2);
                    if is_glyph {
                        out[idx..idx + 4].copy_from_slice(&[0x22, 0x24, 0x28, 0xFF]);
                    } else if x < w / 2 {
                        out[idx..idx + 4].copy_from_slice(&[0xFA, 0xFA, 0xFA, 0xFF]);
                    } else {
                        out[idx..idx + 4].copy_from_slice(&[0xE8, 0xF0, 0xF8, 0xFF]);
                    }
                },
                // Smooth gradient + high-frequency texture (exercises Hybrid JPEG / StripRans).
                1 => {
                    let b = ((x * 255) / w.max(1)) as u8;
                    let g = ((y * 255) / h.max(1)) as u8;
                    let r = ((x.wrapping_mul(17) ^ y.wrapping_mul(31)) & 0xFF) as u8;
                    out[idx..idx + 4].copy_from_slice(&[b, g, r, 0xFF]);
                },
                // Shifted version of variant 0 for incremental CopyRect + CacheHit.
                _ => {
                    let sy = (y + 8) % h;
                    let is_glyph = (x % 7 < 3 && sy % 11 < 7) || (sy == h / 2);
                    if is_glyph {
                        out[idx..idx + 4].copy_from_slice(&[0x22, 0x24, 0x28, 0xFF]);
                    } else if x < w / 2 {
                        out[idx..idx + 4].copy_from_slice(&[0xFA, 0xFA, 0xFA, 0xFF]);
                    } else {
                        out[idx..idx + 4].copy_from_slice(&[0xE8, 0xF0, 0xF8, 0xFF]);
                    }
                },
            }
        }
    }
    out
}

fn encode_speshka_frame(w: u32, h: u32, mode: CompressionMode, variant: u8) -> Vec<u8> {
    let mut enc = Encoder::new(NonZeroUsize::MIN).expect("Encoder::new(1)");
    let spec = FrameSpec::tight(w, h, BufferFormat::Xrgb8888).expect("valid FrameSpec");
    let pixels = synthetic_frame_pixels(w as usize, h as usize, variant);
    let mut opts = EncodeOptions::new();
    opts.mode = mode;
    enc.encode_frame(&pixels, spec, &opts)
        .expect("encode_frame succeeds")
}

fn encode_speshka_pair_cached() -> Vec<u8> {
    let cfg = TileCacheConfig::new(256 * 1024, 64).expect("valid TileCacheConfig");
    let mut enc = Encoder::with_tile_cache(NonZeroUsize::MIN, cfg).expect("Encoder with cache");
    let spec = FrameSpec::tight(64, 64, BufferFormat::Xrgb8888).expect("valid FrameSpec");
    let f1 = synthetic_frame_pixels(64, 64, 0);
    let f2 = synthetic_frame_pixels(64, 64, 2);
    let mut opts = EncodeOptions::new();
    opts.frame_seq = 1;
    let mut wire = enc.encode_frame(&f1, spec, &opts).expect("frame 1");
    opts.frame_seq = 2;
    let frame2 = enc.encode_frame(&f2, spec, &opts).expect("frame 2");
    wire.extend_from_slice(&frame2);
    wire
}

fn extract_first_jpeg_from_hybrid(subsamp: JpegSubsamp) -> (u32, u32, u8, Vec<u8>) {
    let quality = JpegQuality::new(82).expect("valid quality");
    let wire = encode_speshka_frame(64, 64, CompressionMode::Hybrid { quality, subsamp }, 1);
    let mut captured: Option<CompressedTileStream> = None;
    let mut cursor = Cursor::new(wire.as_slice());
    CompressedTileStream::read_from_stream(&mut cursor, |stream| {
        captured = Some(stream);
        Ok(())
    })
    .expect("read hybrid stream");
    let stream = captured.expect("captured hybrid stream");
    let mut found: Option<(u32, u32, u8, Vec<u8>)> = None;
    for tile in stream.tiles {
        let Ok(tile) = tile else {
            break;
        };
        let rect = stream.header.tile_rects[tile.tile_idx as usize];
        match tile.payload {
            TilePayload::Leaf(LeafPayload::Jpeg { quality, data, .. }) => {
                found = Some((rect.w, rect.h, quality.get(), data));
                break;
            },
            TilePayload::Split(subs) => {
                for sub in subs {
                    if let LeafPayload::Jpeg { quality, data, .. } = sub.payload {
                        found = Some((sub.rect.w, sub.rect.h, quality.get(), data));
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            },
            _ => {},
        }
    }
    found.expect("Hybrid gradient frame must emit at least one JPEG tile")
}

fn framed_read_seeds() -> Vec<(&'static str, Vec<u8>)> {
    let mut seeds = Vec::new();

    // 0: RawBufferHeader with CopyRect, TileCacheConfig reset, BandDictOp, cache_seq, and tiles.
    let header = RawBufferHeader {
        frame_seq: 42,
        client: 1,
        surface: 2,
        metadata: BufferMetadata {
            width: 128,
            height: 64,
            stride: 512,
            format: BufferFormat::Xrgb8888,
        },
        incremental: true,
        copy_rects: vec![CopyRect {
            src_x: 0,
            src_y: 8,
            dst_x: 0,
            dst_y: 0,
            w: 64,
            h: 48,
        }],
        reset_tile_cache: Some(TileCacheConfig::new(256 * 1024, 64).expect("valid cache cfg")),
        dict_ops: vec![BandDictOp::Define {
            dict_id: 1,
            meta: BandDictMeta {
                dict_pad_h: 8,
                dict_bg: [0xFA, 0xFA, 0xFA],
            },
            kind: BandDictKind::RawContent,
            data: EncodedBytes::Uncompressed(vec![0x11; 32]),
        }],
        cache_seq: 7,
        tile_rects: vec![TileRect {
            x: 0,
            y: 0,
            w: 64,
            h: 64,
        }],
    };
    let mut hdr_wire = Vec::new();
    header.framed_write(&mut hdr_wire).expect("header wire");
    seeds.push(("00_raw_buffer_header", with_prefix(&[0], &hdr_wire)));

    // 1: CompressedTile (Solid + Palette).
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let mut tile_wire = vec![0x00, 7, 7, 0, 0];
    let solid = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([0x10, 0x20, 0x30, 0xFF])),
    };
    solid
        .write_framed(rect, false, &mut tile_wire)
        .expect("solid tile");
    let pal = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Palette {
            has_alpha: false,
            palette: vec![0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF],
            data: EncodedBytes::Uncompressed(vec![0x55; 8]),
        }),
    };
    pal.write_framed(rect, false, &mut tile_wire)
        .expect("palette tile");
    seeds.push((
        "01_compressed_tile_solid_palette",
        with_prefix(&[1], &tile_wire),
    ));

    // 2: Full CompressedTileStream.
    let stream_wire = encode_speshka_frame(64, 64, CompressionMode::Lossless, 0);
    seeds.push(("02_tile_stream", with_prefix(&[2], &stream_wire)));

    // 3: VideoFrame.
    let vf = VideoFrame {
        frame_seq: 9,
        client: ClientId(1),
        surface: WlSurfaceId(2),
        metadata: BufferMetadata {
            width: 64,
            height: 64,
            stride: 256,
            format: BufferFormat::Xrgb8888,
        },
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        is_keyframe: true,
        dst_x: 0,
        dst_y: 0,
        dst_width: 64,
        dst_height: 64,
        encoded_width: 64,
        encoded_height: 64,
        capture_ts_us: 0,
        payload: vec![0x12, 0x00, 0x0A, 0x00],
    };
    let mut vf_wire = Vec::new();
    vf.framed_write(&mut vf_wire).expect("vf wire");
    seeds.push(("03_video_frame", with_prefix(&[3], &vf_wire)));

    // 4: ClientHandshake.
    let chs = ClientHandshake {
        force: true,
        local_shm: false,
        video_only: false,
        version: serialization_version().to_string(),
        cache_resume: TileCacheResumeToken::NONE,
        tile_cache_l2: TileCacheConfig::new(256 * 1024, 64).expect("valid cfg"),
        supported_video_codecs: vec![VideoCodec::Av1],
    };
    let mut chs_wire = Vec::new();
    chs.write_to(&mut chs_wire).expect("client handshake");
    seeds.push(("04_client_handshake", with_prefix(&[4], &chs_wire)));

    // 5: ServerHandshake.
    let shs = ServerHandshake {
        status: HandshakeStatus::Accepted,
        server_version: serialization_version().to_string(),
        local_shm_probe: false,
    };
    let mut shs_wire = Vec::new();
    shs.write_to(&mut shs_wire).expect("server handshake");
    seeds.push(("05_server_handshake", with_prefix(&[5], &shs_wire)));

    // 6: BandDictOp.
    let mut op_wire = Vec::new();
    BandDictOp::Define {
        dict_id: 3,
        meta: BandDictMeta {
            dict_pad_h: 4,
            dict_bg: [0, 0, 0],
        },
        kind: BandDictKind::RawContent,
        data: EncodedBytes::Uncompressed(vec![0x42; 24]),
    }
    .write_framed(&mut op_wire)
    .expect("band dict op");
    seeds.push(("06_band_dict_op", with_prefix(&[6], &op_wire)));

    // 7: Vec<u8> + markers.
    let mut vec_wire = Vec::new();
    vec![1u8, 2, 3, 4]
        .framed_write(&mut vec_wire)
        .expect("vec framed");
    seeds.push(("07_vec_and_markers", with_prefix(&[7], &vec_wire)));

    seeds
}

fn rkyv_wire_seeds() -> Vec<(&'static str, Vec<u8>)> {
    let mut seeds = Vec::new();
    let req_sync = Request::InitialSyncComplete;
    let req_caps = Request::Capabilities(Capabilities {
        xwayland: true,
        xwayland_display: Some(100),
        xwayland_xauthority: None,
        server_instance_id: [0x01; 16],
        remote_host_id: [0x02; 16],
        tile_cache_session_id: [0x11; 16],
        tile_cache_resumed: false,
        supported_video_codecs: vec![VideoCodec::Av1],
        local_shm: false,
    });
    let ev_lock = Event::SessionLocked(true);
    let ev_hb = Event::Heartbeat {
        seq: 123,
        last_rtt_us: Some(12_000),
    };

    let b0 = serialize_object_into(&req_sync, AlignedVec::new()).expect("rkyv req sync");
    let b1 = serialize_object_into(&req_caps, AlignedVec::new()).expect("rkyv req caps");
    let b2 = serialize_object_into(&ev_lock, AlignedVec::new()).expect("rkyv ev lock");
    let b3 = serialize_object_into(&ev_hb, AlignedVec::new()).expect("rkyv ev hb");

    seeds.push(("00_request_initial_sync", with_prefix(&[0], &b0)));
    seeds.push(("01_request_capabilities", with_prefix(&[0], &b1)));
    seeds.push(("02_event_session_locked", with_prefix(&[1], &b2)));
    seeds.push(("03_event_heartbeat", with_prefix(&[1], &b3)));

    let mut comp = ObjectCompressor::new(1).expect("ObjectCompressor::new");
    let mut framed_reqs = Vec::new();
    comp.write_framed(&b0, &mut framed_reqs)
        .expect("frame req 0");
    comp.write_framed(&b1, &mut framed_reqs)
        .expect("frame req 1");
    seeds.push(("04_framed_requests", with_prefix(&[2], &framed_reqs)));

    let mut framed_evs = Vec::new();
    comp.write_framed(&b2, &mut framed_evs).expect("frame ev 0");
    comp.write_framed(&b3, &mut framed_evs).expect("frame ev 1");
    seeds.push(("05_framed_events", with_prefix(&[3], &framed_evs)));

    seeds
}

fn decompress_and_unfilter_seeds() -> Vec<(&'static str, Vec<u8>)> {
    let lossless_ui = encode_speshka_frame(64, 64, CompressionMode::Lossless, 0);
    let lossless_grad = encode_speshka_frame(64, 64, CompressionMode::Lossless, 1);
    let hybrid_444 = encode_speshka_frame(
        64,
        64,
        CompressionMode::Hybrid {
            quality: JpegQuality::new(82).expect("q"),
            subsamp: JpegSubsamp::Sub444,
        },
        1,
    );
    let hybrid_420 = encode_speshka_frame(
        64,
        64,
        CompressionMode::Hybrid {
            quality: JpegQuality::new(75).expect("q"),
            subsamp: JpegSubsamp::Sub420,
        },
        1,
    );
    let cached_pair = encode_speshka_pair_cached();

    vec![
        ("00_lossless_ui_native", with_prefix(&[0x01], &lossless_ui)),
        (
            "01_lossless_grad_padded",
            with_prefix(&[0x06], &lossless_grad),
        ),
        ("02_hybrid_444_native", with_prefix(&[0x05], &hybrid_444)),
        ("03_hybrid_420_pure_rust", with_prefix(&[0x25], &hybrid_420)),
        (
            "04_two_frame_cached_overlay",
            with_prefix(&[0x41], &cached_pair),
        ),
        ("05_puts_only_eviction", with_prefix(&[0x0B], &cached_pair)),
    ]
}

fn speshka_tile_decoders_seeds() -> Vec<(&'static str, Vec<u8>)> {
    let mut seeds = Vec::new();

    let (w444, h444, q444, j444) = extract_first_jpeg_from_hybrid(JpegSubsamp::Sub444);
    seeds.push((
        "00_direct_jpeg_444_opaque",
        with_prefix(
            &[0, (w444 - 1) as u8, (h444 - 1) as u8, q444 - 1, 0x04],
            &j444,
        ),
    ));

    let (w420, h420, q420, j420) = extract_first_jpeg_from_hybrid(JpegSubsamp::Sub420);
    seeds.push((
        "01_direct_jpeg_420_alpha",
        with_prefix(
            &[0, (w420 - 1) as u8, (h420 - 1) as u8, q420 - 1, 0x05],
            &j420,
        ),
    ));

    // Direct worker-framed Palette tile.
    let rect8 = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let mut pal_wire = Vec::new();
    TilePayload::Leaf(LeafPayload::Palette {
        has_alpha: false,
        palette: vec![0x10, 0x20, 0x30, 0xE0, 0xF0, 0xFF],
        data: EncodedBytes::Uncompressed(vec![0xAA; 8]),
    })
    .write_worker_framed(rect8, false, &mut pal_wire)
    .expect("worker palette");
    seeds.push((
        "02_single_tile_palette",
        with_prefix(&[1, 7, 7, 0x02, 0x00], &pal_wire),
    ));

    // Direct worker-framed BandRepRow tile.
    let mut brep_wire = Vec::new();
    TilePayload::Leaf(LeafPayload::BandRepRow {
        dict_id: 0,
        is_rep: vec![0xFE],
        fallback_bg: None,
        color: EncodedBytes::Uncompressed(vec![0x20; 24]),
        alpha: AlphaChannel::Omitted,
    })
    .write_worker_framed(rect8, false, &mut brep_wire)
    .expect("worker band_reprow");
    seeds.push((
        "03_single_tile_band_reprow",
        with_prefix(&[1, 7, 7, 0x12, 0x00], &brep_wire),
    ));

    // Direct CopyRects.
    seeds.push((
        "04_copy_rects_disjoint",
        vec![
            2, 63, 63, 4, 2, // width=64, height=64, pad=4, n=2
            0, 8, 0, 0, 32, 24, // rect 1
            32, 0, 32, 8, 32, 24, // rect 2
        ],
    ));

    // High-level Decoder::decode_frame (native & pure-rust).
    let frame = encode_speshka_frame(32, 32, CompressionMode::Lossless, 0);
    seeds.push(("05_codec_decoder_native", with_prefix(&[3, 0, 31], &frame)));
    seeds.push((
        "06_codec_decoder_pure_rust",
        with_prefix(&[3, 1, 31], &frame),
    ));

    seeds
}

fn companion_wire_seeds() -> Vec<(&'static str, Vec<u8>)> {
    let mut seeds = Vec::new();

    // 0: fidofwd framed wire stream.
    let mut fido_wire = Vec::new();
    fido_proto::encode_frame(&fido_proto::Frame::Ping, &mut fido_wire).expect("fido ping");
    fido_proto::encode_frame(&fido_proto::Frame::HidOut([0x11; 64]), &mut fido_wire)
        .expect("fido hid");
    fido_proto::encode_frame(&fido_proto::Frame::DeviceReady, &mut fido_wire).expect("fido ready");
    seeds.push(("00_fidofwd_frames", with_prefix(&[0], &fido_wire)));

    // 1: fidofwd CTAPHID packets (MakeCredential CBOR + Reset destructive command).
    let mut ctap_seed = vec![0x00]; // default strict policy
    let mut cbor_body = vec![0x01]; // authenticatorMakeCredential
    // Canonical CBOR map: { 2: { "id": "example.com" } }
    let mut map_bytes = Vec::new();
    let val = ciborium::Value::Map(vec![(
        ciborium::Value::Integer(2.into()),
        ciborium::Value::Map(vec![(
            ciborium::Value::Text("id".to_string()),
            ciborium::Value::Text("example.com".to_string()),
        )]),
    )]);
    ciborium::into_writer(&val, &mut map_bytes).expect("cbor");
    cbor_body.extend_from_slice(&map_bytes);
    let mut pkt1 = [0u8; 64];
    pkt1[0..4].copy_from_slice(&0x0102_0304u32.to_be_bytes());
    pkt1[4] = ctaphid::CTAPHID_CBOR;
    pkt1[5..7].copy_from_slice(&(cbor_body.len() as u16).to_be_bytes());
    pkt1[7..7 + cbor_body.len()].copy_from_slice(&cbor_body);
    ctap_seed.push(0); // host->dev
    ctap_seed.extend_from_slice(&pkt1);
    // Destructive CTAP2 Reset packet (0x07) to exercise strict allowlist block.
    let mut pkt2 = [0u8; 64];
    pkt2[0..4].copy_from_slice(&0x0102_0304u32.to_be_bytes());
    pkt2[4] = ctaphid::CTAPHID_CBOR;
    pkt2[5..7].copy_from_slice(&1u16.to_be_bytes());
    pkt2[7] = 0x07;
    ctap_seed.push(0);
    ctap_seed.extend_from_slice(&pkt2);
    seeds.push(("01_fidofwd_ctaphid_cbor", with_prefix(&[1], &ctap_seed)));

    // 2: audiofwd framed stream.
    let mut audio_wire = Vec::new();
    audio_proto::encode_frame(
        &audio_proto::Frame::ClientHello {
            requested_bitrate_kbps: Some(96),
            requested_dtx: Some(true),
            flags: 0,
        },
        &mut audio_wire,
    )
    .expect("audio hello");
    audio_proto::encode_frame(
        &audio_proto::Frame::AudioPacket {
            stream_id: 0,
            seq: 1,
            timestamp_samples: 960,
            opus_data: vec![0xFC, 0xFF, 0xFE],
        },
        &mut audio_wire,
    )
    .expect("audio pkt");
    audio_proto::encode_frame(&audio_proto::Frame::Ping, &mut audio_wire).expect("audio ping");
    seeds.push(("02_audiofwd_frames", with_prefix(&[2, 0], &audio_wire)));

    // 3: audiofwd QUIC datagram.
    let mut dgram = Vec::new();
    audio_proto::encode_audio_datagram_into(0, 7, 960 * 7, &[0xFC, 0xFF, 0xFE], &mut dgram)
        .expect("audio dgram");
    seeds.push(("03_audiofwd_datagram", with_prefix(&[2, 1], &dgram)));

    // 4: audiofwd PipeWire SPA pod.
    let pod = spa_pod::build_audio_enum_format_param(ChannelLayout::Stereo, 48_000);
    seeds.push(("04_audiofwd_spa_pod", with_prefix(&[2, 3], &pod.to_bytes())));

    // 5: shellfwd framed CBOR stream.
    let mut shell_wire = Vec::new();
    shell_proto::encode_frame(
        &shell_proto::Frame::ClientHello { capabilities: 0x07 },
        &mut shell_wire,
    )
    .expect("shell hello");
    shell_proto::encode_frame(
        &shell_proto::Frame::Notify(shell_proto::NotifyRequest {
            remote_id: 1,
            replaces_remote_id: 0,
            app_name: "term".to_string(),
            app_icon: "utilities-terminal".to_string(),
            summary: "Build done".to_string(),
            body: "All green".to_string(),
            actions: vec!["default".to_string(), "Open".to_string()],
            hints: shell_proto::NotificationHints::default(),
            expire_timeout: 5000,
        }),
        &mut shell_wire,
    )
    .expect("shell notify");
    seeds.push(("05_shellfwd_frames", with_prefix(&[3, 0], &shell_wire)));

    // 6: shellfwd notification markup & hint sanitization.
    let markup = b"app\x1fbad/icon\x1fSum\x1f<a href=\"https://evil.example\">click</a> <img src=x>\x1f../../etc/passwd\x1f/bin/sh\x1femail.arrived\x1fdefault\x1fOpen";
    seeds.push(("06_shellfwd_markup_sanitize", with_prefix(&[3, 1], markup)));

    // 7: shellfwd theme CBOR.
    let mut theme_cbor = Vec::new();
    ciborium::into_writer(&shell_proto::AppearanceSettings::default(), &mut theme_cbor)
        .expect("theme cbor");
    seeds.push(("07_shellfwd_theme_cbor", with_prefix(&[3, 3], &theme_cbor)));

    seeds
}

fn wprsc_web_wire_seeds() -> Vec<(&'static str, Vec<u8>)> {
    let mut seeds = Vec::new();

    let mut wire = Vec::new();
    ServerHandshake {
        status: HandshakeStatus::Accepted,
        server_version: serialization_version().to_string(),
        local_shm_probe: false,
    }
    .write_to(&mut wire)
    .expect("shs");
    let mut comp = ObjectCompressor::new(1).expect("comp");
    let req_bytes =
        serialize_object_into(&Request::InitialSyncComplete, AlignedVec::new()).expect("rkyv");
    MessageType::Object.framed_write(&mut wire).expect("mt obj");
    comp.write_framed(&req_bytes, &mut wire).expect("obj wire");
    MessageType::RawBuffer
        .framed_write(&mut wire)
        .expect("mt raw");
    let frame = encode_speshka_frame(32, 32, CompressionMode::Lossless, 0);
    wire.extend_from_slice(&frame);

    seeds.push(("00_wire_reader_stream", with_prefix(&[0, 0], &wire)));
    seeds.push(("01_web_client_session", with_prefix(&[1, 0x0C], &wire)));

    let mut obj_only = Vec::new();
    MessageType::Object
        .framed_write(&mut obj_only)
        .expect("mt obj");
    let hb_bytes = serialize_object_into(
        &Request::HeartbeatAck {
            seq: 5,
            uplink_congested: false,
        },
        AlignedVec::new(),
    )
    .expect("hb");
    comp.write_framed(&hb_bytes, &mut obj_only)
        .expect("hb frame");
    seeds.push((
        "02_wire_reader_object_lane",
        with_prefix(&[0, 1], &obj_only),
    ));

    seeds.push((
        "03_client_input_viewport",
        with_prefix(
            &[2],
            br#"{"type":"viewport_resize","width":1280,"height":720,"scale_factor":2.0}"#,
        ),
    ));
    seeds.push((
        "04_client_input_text",
        with_prefix(
            &[2],
            br#"{"type":"text_input_commit","text":"hello world"}"#,
        ),
    ));

    let rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let tile = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([0x10, 0x20, 0x30, 0xFF])),
    };
    let (_, batch) =
        worker::pack_worker_tile_batch(&[rect], &[tile], false, false).expect("pack batch");
    seeds.push(("05_worker_tile_batch", with_prefix(&[3, 0], &batch)));

    seeds
}

fn web_proxy_parsers_seeds() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        (
            "00_ws_upgrade_headers",
            with_prefix(
                &[0, 0x03],
                b"Host: localhost:8443\nOrigin: https://localhost:8443\nUpgrade: websocket\nConnection: Upgrade\nSec-WebSocket-Version: 13\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\nX-Forwarded-Proto: https\nX-Forwarded-For: 198.51.100.7\n",
            ),
        ),
        (
            "01_wt_authority_origin",
            with_prefix(&[0, 0x07], b"localhost:8443\nhttps://localhost:8443\n"),
        ),
        (
            "02_session_cookie",
            with_prefix(
                &[1, 0x01],
                b"Cookie: other=1; wprs_session=0123456789abcdef0123456789abcdef\n",
            ),
        ),
        (
            "03_desktop_entry",
            with_prefix(
                &[2],
                b"org.example.term\n[Desktop Entry]\nType=Application\nName=Terminal\nExec=foot --title \"Hello World\" %U\n",
            ),
        ),
        (
            "04_session_control_json",
            with_prefix(
                &[3, 0],
                br#"{"type":"open_session","username":"alice","password":"secret","client_ip":"127.0.0.1"}"#,
            ),
        ),
        (
            "05_pam_env_and_ratelimit",
            with_prefix(&[3, 1], b"XDG_SESSION_ID=c1\nPATH=/usr/bin:/bin\n=invalid\n"),
        ),
    ]
}

fn xwayland_x11_parsers_seeds() -> Vec<(&'static str, Vec<u8>)> {
    let mut seeds = Vec::new();

    seeds.push((
        "00_strings_mimes_nul",
        with_prefix(
            &[0],
            b"Terminal \x00hidden\ntext/plain;charset=utf-8\nimage/png\nMULTIPLE\nSAVE_TARGETS\n",
        ),
    ));

    // _GTK_FRAME_EXTENTS (24,24,24,24 in 800x600) + valid 2x2 _NET_WM_ICON.
    let mut ext_icon = Vec::new();
    for v in [24i32, 24, 24, 24, 800, 600] {
        ext_icon.extend_from_slice(&v.to_le_bytes());
    }
    for w in [2u32, 2, 0x80FF_0000, 0xFF00_FF00, 0xFF00_00FF, 0xFFFF_FFFF] {
        ext_icon.extend_from_slice(&w.to_le_bytes());
    }
    seeds.push(("01_gtk_extents_and_icon", with_prefix(&[1], &ext_icon)));

    // SHAPE bounding + input rects with fractional scale 1.25.
    let mut shape_seed = vec![63, 63, 0x07]; // 64x64, bounding+input+opaque
    shape_seed.extend_from_slice(&1.25f64.to_le_bytes());
    shape_seed.push(2); // split=2
    for (x, y, w, h) in [(0i16, 0i16, 32u16, 32u16), (16, 16, 48, 48), (8, 8, 40, 40)] {
        shape_seed.extend_from_slice(&x.to_le_bytes());
        shape_seed.extend_from_slice(&y.to_le_bytes());
        shape_seed.extend_from_slice(&w.to_le_bytes());
        shape_seed.extend_from_slice(&h.to_le_bytes());
    }
    seeds.push(("02_shape_bounding_input", with_prefix(&[2], &shape_seed)));

    // Motif hints + Dialog role + viewport.
    let mut motif = Vec::new();
    motif.extend_from_slice(&0x03u32.to_le_bytes()); // decor bits
    motif.extend_from_slice(&0x3Eu32.to_le_bytes()); // func bits
    motif.push(0x0B); // flags: has decor+func+transient
    motif.push(2); // Dialog
    motif.extend_from_slice(&1920i32.to_le_bytes());
    motif.extend_from_slice(&1080i32.to_le_bytes());
    motif.push(2); // scale
    motif.push(0); // Normal transform
    motif.extend_from_slice(b"org.example.App");
    seeds.push(("03_motif_role_viewport", with_prefix(&[3], &motif)));

    seeds
}

fn wprst_and_endpoint_seeds() -> Vec<(&'static str, Vec<u8>)> {
    let mut seeds = Vec::new();

    // 0: Valid .wprst wire trace with SurfaceSeed + TileFrame + SurfaceDestroyed.
    let mut trace_buf = Vec::new();
    let hdr = WireTraceHeader {
        version: wire_trace::WIRE_TRACE_VERSION,
        flags: 0,
        start_unix_ns: 1_700_000_000_000_000_000,
        tile_cache_l1_bytes: 256 * 1024,
        tile_cache_l2_config: TileCacheConfig::new(256 * 1024, 64).expect("cfg"),
        schema_hash: serialization_version().to_string(),
        build_version: "0.1.0".to_string(),
        simd_tier: speshka::detected_simd_tier().to_string(),
    };
    let mut writer = WireTraceWriter::new(&mut trace_buf, &hdr).expect("trace writer");
    let client = ClientId(1);
    let surface = WlSurfaceId(2);
    let bgra = synthetic_frame_pixels(32, 32, 0);
    let seed_zstd = wire_trace::encode_surface_seed_bgra(&bgra).expect("seed zstd");
    writer
        .write_record(&WireTraceRecord::SurfaceSeed {
            timestamp_ns: 1000,
            client,
            surface,
            metadata: BufferMetadata {
                width: 32,
                height: 32,
                stride: 128,
                format: BufferFormat::Xrgb8888,
            },
            zstd_bgra: seed_zstd.clone(),
        })
        .expect("write seed");
    let frame_wire = encode_speshka_frame(32, 32, CompressionMode::Lossless, 0);
    let mut cur = Cursor::new(frame_wire.as_slice());
    let mut captured: Option<CompressedTileStream> = None;
    CompressedTileStream::read_from_stream(&mut cur, |s| {
        captured = Some(s);
        Ok(())
    })
    .expect("read frame");
    let stream = captured.expect("captured frame");
    let frame_hdr = stream.header;
    let tiles: Vec<CompressedTile> = stream.tiles.into_iter().map(|t| t.expect("tile")).collect();
    let wire_bytes = wire_trace::tile_frame_wire_bytes(&frame_hdr, &tiles);
    writer
        .write_record(&WireTraceRecord::TileFrame {
            timestamp_ns: 2000,
            wire_bytes,
            header: frame_hdr,
            tiles,
        })
        .expect("write tile frame");
    writer
        .write_record(&WireTraceRecord::SurfaceDestroyed {
            timestamp_ns: 3000,
            client,
            surface,
        })
        .expect("write destroy");
    drop(writer);
    seeds.push(("00_wprst_valid_trace", with_prefix(&[0], &trace_buf)));

    // 1: QUIC and vsock endpoints.
    seeds.push((
        "01_quic_endpoint",
        with_prefix(
            &[1],
            b"quic://0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef@127.0.0.1:4443?relay=disabled&mdns=false",
        ),
    ));
    seeds.push(("02_vsock_endpoint", with_prefix(&[1], b"vsock://2:5000")));

    // 2: Control server JSON (quic_bootstrap) and open-url.
    seeds.push((
        "03_control_quic_bootstrap",
        with_prefix(
            &[2],
            br#"{"cmd":"quic_bootstrap","client_id":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","ttl_s":60}"#,
        ),
    ));
    seeds.push((
        "04_open_url_and_filter",
        with_prefix(&[2], b"https://example.com/docs?q=1"),
    ));

    // 3: Surface seed Zstd decode.
    let expected_len = (bgra.len() as u16).to_le_bytes();
    seeds.push((
        "05_surface_seed_zstd",
        with_prefix(&[3, expected_len[0], expected_len[1]], &seed_zstd),
    ));

    seeds
}

fn push_len_prefixed_frame(out: &mut Vec<u8>, au: &[u8]) {
    let len = u16::try_from(au.len()).expect("seed AU fits in u16");
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(au);
}

fn bitstream_parse_seeds() -> Vec<(&'static str, Vec<u8>)> {
    let mut seeds = Vec::new();

    // 0: Single-frame AV1 probe IDR.
    seeds.push(("00_av1_probe_idr", with_prefix(&[0], PROBE_IDR_128X128_AV1)));

    // 1: Multi-frame stateful AV1 sequence (2 frames, 4 DPB slots).
    let mut av1_seq = vec![1, 2];
    push_len_prefixed_frame(&mut av1_seq, PROBE_IDR_128X128_AV1);
    push_len_prefixed_frame(&mut av1_seq, PROBE_IDR_128X128_AV1);
    seeds.push(("01_av1_multi_frame", av1_seq));

    // 2: Single-frame H.264 Annex-B probe IDR.
    seeds.push((
        "02_h264_probe_idr",
        with_prefix(&[2], PROBE_IDR_128X128_H264),
    ));

    // 3: Multi-frame H.264 sequence (probe IDR + non-IDR P-slice + truncated AU).
    let mut h264_seq = vec![3, 2];
    push_len_prefixed_frame(&mut h264_seq, PROBE_IDR_128X128_H264);
    let h264_p_slice: &[u8] = &[0x00, 0x00, 0x01, 0x41, 0x9A, 0x24, 0x6C, 0x80];
    push_len_prefixed_frame(&mut h264_seq, h264_p_slice);
    push_len_prefixed_frame(
        &mut h264_seq,
        &PROBE_IDR_128X128_H264[..PROBE_IDR_128X128_H264.len() / 2],
    );
    seeds.push(("03_h264_multi_frame", h264_seq));

    // 4: Single-frame H.265 Annex-B probe IDR.
    seeds.push((
        "04_h265_probe_idr",
        with_prefix(&[4], PROBE_IDR_128X128_H265),
    ));

    // 5: Multi-frame H.265 sequence (probe IDR + trailing P-slice + truncated AU).
    let mut h265_seq = vec![5, 2];
    push_len_prefixed_frame(&mut h265_seq, PROBE_IDR_128X128_H265);
    let h265_p_slice: &[u8] = &[0x00, 0x00, 0x01, 0x02, 0x01, 0xD0, 0x10, 0x40, 0x80];
    push_len_prefixed_frame(&mut h265_seq, h265_p_slice);
    push_len_prefixed_frame(
        &mut h265_seq,
        &PROBE_IDR_128X128_H265[..PROBE_IDR_128X128_H265.len() / 2],
    );
    seeds.push(("05_h265_multi_frame", h265_seq));

    // 6: AV1 global motion bit-tree + short-signaling order hints + more_rbsp_data.
    let mut gm = vec![
        6, 0xF0, // flags: non-intra, low-precision MV, valid slots
        0,    // primary_ref_frame
        5,    // order_hint
        8,    // order_hint_bits
        3,    // last_frame_idx
        4,    // gold_frame_idx
        1, 2, 3, 4, 7, 0, 0, 0, // ref_order_hint[0..8]
    ];
    gm.extend_from_slice(&[0x50, 0x00, 0x00, 0x80]);
    seeds.push(("06_av1_gm_and_refs", gm));

    // 7: Truncated/mutated Annex-B + RBSP emulation prevention (`00 00 03`) + LEB128.
    let mut trunc = vec![7];
    trunc.extend_from_slice(&PROBE_IDR_128X128_H264[..36]);
    trunc.extend_from_slice(&[0x00, 0x00, 0x03, 0x03, 0x80, 0x80, 0x01]);
    seeds.push(("07_peek_and_trunc_annex_b", trunc));

    seeds
}

fn build_all_corpora() -> BTreeMap<&'static str, Vec<(&'static str, Vec<u8>)>> {
    let mut map = BTreeMap::new();
    map.insert("bitstream_parse", bitstream_parse_seeds());
    map.insert("framed_read", framed_read_seeds());
    map.insert("rkyv_wire", rkyv_wire_seeds());
    map.insert("decompress_and_unfilter", decompress_and_unfilter_seeds());
    map.insert("speshka_tile_decoders", speshka_tile_decoders_seeds());
    map.insert("companion_wire", companion_wire_seeds());
    map.insert("wprsc_web_wire", wprsc_web_wire_seeds());
    map.insert("web_proxy_parsers", web_proxy_parsers_seeds());
    map.insert("xwayland_x11_parsers", xwayland_x11_parsers_seeds());
    map.insert("wprst_and_endpoint", wprst_and_endpoint_seeds());
    map
}

fn run_target(target: &str, data: &[u8]) {
    match target {
        "bitstream_parse" => wprs_fuzz::bitstream_parse::fuzz(data),
        "framed_read" => wprs_fuzz::framed_read::fuzz(data),
        "rkyv_wire" => wprs_fuzz::rkyv_wire::fuzz(data),
        "decompress_and_unfilter" => wprs_fuzz::decompress_and_unfilter::fuzz(data),
        "speshka_tile_decoders" => wprs_fuzz::speshka_tile_decoders::fuzz(data),
        "companion_wire" => wprs_fuzz::companion_wire::fuzz(data),
        "wprsc_web_wire" => wprs_fuzz::wprsc_web_wire::fuzz(data),
        "web_proxy_parsers" => wprs_fuzz::web_proxy_parsers::fuzz(data),
        "xwayland_x11_parsers" => wprs_fuzz::xwayland_x11_parsers::fuzz(data),
        "wprst_and_endpoint" => wprs_fuzz::wprst_and_endpoint::fuzz(data),
        other => panic!("unknown fuzz target {other:?}"),
    }
}

fn corpus_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("corpus")
}

#[cfg(test)]
mod corpus_smoke_tests {
    use std::env;
    use std::fs;
    use std::path::PathBuf;

    use super::MAX_TOTAL_CORPUS_BYTES;
    use super::MIN_SEEDS_PER_TARGET;
    use super::build_all_corpora;
    use super::corpus_root;
    use super::run_target;

    #[test]
    fn checked_in_corpora_replay_cleanly_and_stay_bounded() {
        let generated = build_all_corpora();
        let root = corpus_root();

        if env::var_os("WPRS_UPDATE_FUZZ_CORPUS").is_some() {
            for (target, seeds) in &generated {
                let dir = root.join(target);
                fs::create_dir_all(&dir).expect("create corpus dir");
                for (name, bytes) in seeds {
                    fs::write(dir.join(name), bytes).expect("write seed");
                }
            }
        }

        let mut total_bytes = 0usize;
        let mut total_files = 0usize;
        for (target, expected_seeds) in &generated {
            let dir = root.join(target);
            assert!(
                dir.is_dir(),
                "missing checked-in corpus directory {}",
                dir.display()
            );
            let mut entries: Vec<PathBuf> = fs::read_dir(&dir)
                .expect("read corpus dir")
                .map(|e| e.expect("dir entry").path())
                .filter(|p| p.is_file())
                .collect();
            entries.sort();
            assert!(
                entries.len() >= MIN_SEEDS_PER_TARGET,
                "target {target} has only {} seeds (expected >= {MIN_SEEDS_PER_TARGET})",
                entries.len()
            );

            for path in &entries {
                let bytes = fs::read(path).expect("read seed");
                total_bytes += bytes.len();
                total_files += 1;
                run_target(target, &bytes);
            }

            for (name, expected_bytes) in expected_seeds {
                let path = dir.join(name);
                assert!(
                    path.is_file(),
                    "missing expected deterministic seed {}",
                    path.display()
                );
                run_target(target, expected_bytes);
            }
        }

        assert!(
            total_bytes <= MAX_TOTAL_CORPUS_BYTES,
            "checked-in corpus total {total_bytes} B exceeds {MAX_TOTAL_CORPUS_BYTES} B cap across {total_files} files"
        );
    }
}
