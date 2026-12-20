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
use wprs_protocol::serialization::Capabilities;
use wprs_protocol::serialization::ClientHandshake;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::HandshakeStatus;
use wprs_protocol::serialization::HostProtocolCaps;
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
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::serialization_version;
use wprs_protocol::serialization::serialize_object_into;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::ContentType;
use wprs_protocol::serialization::wayland::CursorImage;
use wprs_protocol::serialization::wayland::CursorImageStatus;
use wprs_protocol::serialization::wayland::CursorShape;
use wprs_protocol::serialization::wayland::DataToTransfer;
use wprs_protocol::serialization::wayland::KeyboardEvent;
use wprs_protocol::serialization::wayland::OutputEvent;
use wprs_protocol::serialization::wayland::PointerConstraintEvent;
use wprs_protocol::serialization::wayland::PointerConstraintId;
use wprs_protocol::serialization::wayland::PointerConstraintKind;
use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
use wprs_protocol::serialization::wayland::PointerConstraintRequest;
use wprs_protocol::serialization::wayland::PointerEventKind;
use wprs_protocol::serialization::wayland::RepeatInfo;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::SelectionId;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::SelectionMessage;
use wprs_protocol::serialization::wayland::Subpixel;
use wprs_protocol::serialization::wayland::SurfaceEvent;
use wprs_protocol::serialization::wayland::SurfaceEventPayload;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::TextInputCommitAction;
use wprs_protocol::serialization::wayland::TextInputContentPurpose;
use wprs_protocol::serialization::wayland::TextInputContentType;
use wprs_protocol::serialization::wayland::TextInputEvent;
use wprs_protocol::serialization::wayland::TextInputId;
use wprs_protocol::serialization::wayland::TextInputRequest;
use wprs_protocol::serialization::wayland::TextInputStateUpdate;
use wprs_protocol::serialization::wayland::TransferId;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;
use wprs_protocol::serialization::xdg_shell::WindowState;
use wprs_protocol::serialization::xdg_shell::XdgToplevelState;

use crate::client::CLIPBOARD_CHUNK_BYTES;
use crate::client::ClientAction;
use crate::client::ClientInput;
use crate::client::CursorAction;
use crate::client::WebClient;
use crate::client::WebClientConfig;
use crate::worker::TileDecodeWorker;
use crate::worker::append_decoded_tile_entry;
use crate::worker::parse_worker_tile_batch;

fn write_server_request(req: &Request, out: &mut Vec<u8>) {
    let mut comp = ObjectCompressor::new(1).unwrap();
    let raw = serialize_object_into(req, AlignedVec::new()).unwrap();
    MessageType::Object.framed_write(out).unwrap();
    comp.write_framed(&raw, out).unwrap();
}

fn read_all_client_events(bytes: &[u8]) -> Vec<Event> {
    let mut cursor = bytes;
    let mut decomp = ObjectDecompressor::new().unwrap();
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
    assert_eq!(post_hs_events.len(), 4);
    match &post_hs_events[0] {
        Event::Output(out_ev) => match out_ev.as_ref() {
            OutputEvent::New(info) => {
                // `20.9a.A`: browser reports Subpixel::None (never HorizontalRgb).
                assert_eq!(info.subpixel, Subpixel::None);
            },
            other => panic!("expected OutputEvent::New, got {other:?}"),
        },
        other => panic!("expected Event::Output, got {other:?}"),
    }
    assert!(matches!(
        &post_hs_events[1],
        Event::Output(ev) if matches!(ev.as_ref(), OutputEvent::SyncComplete)
    ));
    assert!(matches!(
        &post_hs_events[2],
        Event::HostProtocolCaps(caps)
            if caps.contains(HostProtocolCaps::CURSOR_SHAPE)
                && caps.contains(HostProtocolCaps::TEXT_INPUT_V3)
    ));
    // `57.4.A` `P4`: browser disables remote server-side key repeat immediately.
    assert_eq!(
        post_hs_events[3],
        Event::KeyboardEvent(KeyboardEvent::RepeatInfo(RepeatInfo::Disable))
    );
}

#[test]
fn handshake_rejection_and_codec_negotiation_and_refresh_rate() {
    let mut client = WebClient::new(WebClientConfig {
        av1_supported: false,
        refresh_rate_mhz: 120_000,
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

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn reconnect_preserves_tile_cache_and_dirty_flag_blocks_stale_resume() {
    let mut client = WebClient::new(WebClientConfig {
        tile_cache_l2_mib: 4,
        tile_cache_l1_mib: 4,
        refresh_rate_mhz: 144_000,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut client, false);

    let session_id = [0x42u8; 16];
    let mut wire = Vec::new();
    write_server_request(
        &Request::Capabilities(Capabilities {
            tile_cache_session_id: session_id,
            tile_cache_resumed: false,
            ..Default::default()
        }),
        &mut wire,
    );

    let rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let meta = BufferMetadata {
        width: 8,
        height: 8,
        stride: 32,
        format: BufferFormat::Xrgb8888,
    };
    let cache_cfg = TileCacheConfig::new(256 * 1024, 64).unwrap();
    let hdr = RawBufferHeader {
        frame_seq: 1,
        client: 1,
        surface: 10,
        metadata: meta,
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: Some(cache_cfg),
        cache_seq: 9,
        dict_ops: Vec::new(),
        tile_rects: vec![rect],
    };
    let tile = CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(0)),
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
    };
    MessageType::RawBuffer.framed_write(&mut wire).unwrap();
    hdr.framed_write(&mut wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut wire).unwrap();
    tile.write_framed(rect, false, &mut wire).unwrap();
    client.feed_bytes(&wire).unwrap();
    assert_eq!(client.last_cache_seq(), 9);
    assert!(!client.tile_cache_dirty());
    assert_eq!(client.tile_cache().occupied_slots(), 1);

    // Reconnect preserving tile cache -> advertises TileCacheResumeToken (`9d`).
    client
        .reset_for_reconnect(WebClientConfig {
            tile_cache_l2_mib: 4,
            tile_cache_l1_mib: 4,
            ..Default::default()
        })
        .unwrap();
    client.start_handshake().unwrap();
    let out = client.take_outbound();
    let mut cur = out.as_slice();
    let hs = ClientHandshake::read_from(&mut cur).unwrap();
    assert_eq!(
        hs.cache_resume,
        TileCacheResumeToken {
            session_id,
            last_applied_seq: 9,
            state_digest: client.tile_cache().state_digest(),
        }
    );
    assert_eq!(client.tile_cache().occupied_slots(), 1);

    // Accept resumed handshake, then inject a corrupt CacheHit to trigger a
    // decode error: `tile_cache_dirty` must become true and `last_cache_seq`
    // must NOT advance (`R7`).
    let mut reply = Vec::new();
    ServerHandshake {
        status: HandshakeStatus::Accepted,
        server_version: serialization_version().to_string(),
        local_shm_probe: false,
    }
    .write_to(&mut reply)
    .unwrap();
    write_server_request(
        &Request::Capabilities(Capabilities {
            tile_cache_session_id: session_id,
            tile_cache_resumed: true,
            ..Default::default()
        }),
        &mut reply,
    );
    client.feed_bytes(&reply).unwrap();
    let _ = client.take_outbound();

    let bad_hdr = RawBufferHeader {
        frame_seq: 2,
        client: 1,
        surface: 10,
        metadata: meta,
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        cache_seq: 10,
        dict_ops: Vec::new(),
        tile_rects: vec![rect],
    };
    let bad_tile = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 55, // empty slot -> decode error!
            region: CacheHitRegion::Full,
        }),
    };
    let mut bad_wire = Vec::new();
    MessageType::RawBuffer.framed_write(&mut bad_wire).unwrap();
    bad_hdr.framed_write(&mut bad_wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut bad_wire).unwrap();
    bad_tile.write_framed(rect, false, &mut bad_wire).unwrap();
    assert!(client.feed_bytes(&bad_wire).is_err());
    assert!(client.tile_cache_dirty());
    assert_eq!(client.last_cache_seq(), 9);

    // Next reconnect MUST NOT advertise a dirty resume token (`R7`).
    client
        .reset_for_reconnect(WebClientConfig {
            tile_cache_l2_mib: 4,
            tile_cache_l1_mib: 4,
            ..Default::default()
        })
        .unwrap();
    client.start_handshake().unwrap();
    let out2 = client.take_outbound();
    let mut cur2 = out2.as_slice();
    let hs2 = ClientHandshake::read_from(&mut cur2).unwrap();
    assert_eq!(hs2.cache_resume, TileCacheResumeToken::NONE);
    assert!(!client.tile_cache_dirty());
    assert_eq!(client.last_cache_seq(), 0);
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn on_surface_removed_scrubs_focus_hover_and_activates_fallback_across_destroy_paths() {
    let mut client = WebClient::new(WebClientConfig::default()).unwrap();
    complete_handshake(&mut client, false);

    let cid = ClientId(1);
    let s1 = WlSurfaceId(10);
    let s2 = WlSurfaceId(20);
    let mut wire = Vec::new();
    for (sid, title) in [(s1, "One"), (s2, "Two")] {
        let mut st = SurfaceState::new(cid, sid, None);
        st.role = Some(Role::XdgToplevel(XdgToplevelState {
            title: Some(title.to_string()),
            ..Default::default()
        }));
        write_server_request(
            &Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: cid,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(Box::new(st)),
            }),
            &mut wire,
        );
    }
    client.feed_bytes(&wire).unwrap();
    let _ = client.take_outbound();
    let _ = drain_actions(&mut client);

    // Move pointer onto active s1 so hovered_surface = Some(s1).
    client.pointer_motion(10.0, 10.0).unwrap();
    let _ = client.take_outbound();

    // Destroy s1 via ToplevelRequestPayload::Destroyed -> must activate s2,
    // send Configure(ACTIVATED) + KeyboardEvent::Enter(s2), and scrub stale hover (`R11`).
    let mut destroy_wire = Vec::new();
    write_server_request(
        &Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: cid,
                surface: s1,
            },
            payload: ToplevelRequestPayload::Destroyed,
        }),
        &mut destroy_wire,
    );
    client.feed_bytes(&destroy_wire).unwrap();
    let events = read_all_client_events(&client.take_outbound());
    assert!(events.iter().any(|e| matches!(
        e,
        Event::Toplevel(ToplevelEvent::Configure(cfg))
            if cfg.surface_id == s2 && cfg.state.contains(WindowState::ACTIVATED)
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        Event::KeyboardEvent(KeyboardEvent::Enter { surface_id, .. }) if *surface_id == s2
    )));
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn visibility_changed_and_tab_switch_pause_background_toplevels() {
    let mut client = WebClient::new(WebClientConfig::default()).unwrap();
    complete_handshake(&mut client, false);

    let cid = ClientId(1);
    let s1 = WlSurfaceId(10);
    let s2 = WlSurfaceId(20);
    let mut wire = Vec::new();
    for sid in [s1, s2] {
        let mut st = SurfaceState::new(cid, sid, None);
        st.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
        write_server_request(
            &Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: cid,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(Box::new(st)),
            }),
            &mut wire,
        );
    }
    client.feed_bytes(&wire).unwrap();
    let init_events = read_all_client_events(&client.take_outbound());
    // s1 is active, so s2 must be paused (`W3`).
    assert!(init_events.contains(&Event::Surface(SurfaceEvent {
        surface_id: s2,
        payload: SurfaceEventPayload::Paused(true),
    })));

    // Hide browser tab -> s1 is also paused.
    client
        .push_input(ClientInput::VisibilityChanged { visible: false })
        .unwrap();
    let hide_events = read_all_client_events(&client.take_outbound());
    assert!(hide_events.contains(&Event::Surface(SurfaceEvent {
        surface_id: s1,
        payload: SurfaceEventPayload::Paused(true),
    })));

    // Unhide tab -> s1 resumes while s2 stays paused.
    client
        .push_input(ClientInput::VisibilityChanged { visible: true })
        .unwrap();
    let show_events = read_all_client_events(&client.take_outbound());
    assert!(show_events.contains(&Event::Surface(SurfaceEvent {
        surface_id: s1,
        payload: SurfaceEventPayload::Paused(false),
    })));
    assert!(!show_events.contains(&Event::Surface(SurfaceEvent {
        surface_id: s2,
        payload: SurfaceEventPayload::Paused(false),
    })));
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn hidpi_fractional_scale_broadcasts_to_all_surfaces_and_sub_1_dpr() {
    let mut client = WebClient::new(WebClientConfig {
        viewport_width: 1000,
        viewport_height: 600,
        scale_factor: 1.5,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut client, false);

    let cid = ClientId(1);
    let s1 = WlSurfaceId(10);
    let sub = WlSurfaceId(11);
    let mut wire = Vec::new();
    let mut st1 = SurfaceState::new(cid, s1, None);
    st1.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    write_server_request(
        &Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: cid,
                surface: s1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(st1)),
        }),
        &mut wire,
    );
    let st2 = SurfaceState::new(cid, sub, None);
    write_server_request(
        &Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: cid,
                surface: sub,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(st2)),
        }),
        &mut wire,
    );
    client.feed_bytes(&wire).unwrap();
    let _ = client.take_outbound();

    // Browser zoom < 100% (`scale_factor = 0.75`, `B10`) updates ALL surfaces.
    client
        .push_input(ClientInput::ViewportResize {
            width: 1200,
            height: 800,
            scale_factor: 0.75,
            physical_width: 900,
            physical_height: 600,
            refresh_rate_mhz: 120_000,
        })
        .unwrap();
    let evs = read_all_client_events(&client.take_outbound());
    assert!(evs.iter().any(|e| matches!(
        e,
        Event::Output(out) if matches!(
            out.as_ref(),
            OutputEvent::Update(info)
                if info.scale_factor == 1
                    && info.mode.dimensions.w == 900
                    && info.mode.refresh_rate == 120_000
        )
    )));
    for target in [s1, sub] {
        assert!(evs.contains(&Event::Surface(SurfaceEvent {
            surface_id: target,
            payload: SurfaceEventPayload::PreferredFractionalScale(90),
        })));
    }
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn pointer_constraint_text_input_keymap_and_video_pli_and_resize_clears_pixels() {
    let mut client = WebClient::new(WebClientConfig {
        av1_supported: true,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut client, true);

    let cid = ClientId(1);
    let sid = WlSurfaceId(50);
    let cs = ClientSurface {
        client: cid,
        surface: sid,
    };
    let mut wire = Vec::new();
    let mut st = SurfaceState::new(cid, sid, None);
    st.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    st.content_type = ContentType::Video;
    write_server_request(
        &Request::Surface(SurfaceRequest {
            surface: cs,
            payload: SurfaceRequestPayload::Commit(Box::new(st)),
        }),
        &mut wire,
    );
    write_server_request(
        &Request::PointerConstraint(PointerConstraintRequest::Create {
            id: PointerConstraintId(7),
            surface: cs,
            kind: PointerConstraintKind::Locked,
            lifetime: PointerConstraintLifetime::Persistent,
            region: None,
        }),
        &mut wire,
    );
    write_server_request(
        &Request::TextInput(TextInputRequest::Commit {
            id: TextInputId(3),
            surface: cs,
            commit_serial: 11,
            action: TextInputCommitAction::Enable(TextInputStateUpdate {
                content_type: Some(TextInputContentType {
                    hint: 0x01,
                    purpose: TextInputContentPurpose::Email,
                }),
                ..Default::default()
            }),
        }),
        &mut wire,
    );
    client.feed_bytes(&wire).unwrap();
    let actions = drain_actions(&mut client);
    assert!(actions.contains(&ClientAction::PointerConstraintChanged {
        locked: true,
        surface_id: Some("50".to_string()),
    }));
    assert!(actions.contains(&ClientAction::TextInputChanged {
        active: true,
        purpose: 6, // Email
        hint: 0x01,
    }));
    let _ = client.take_outbound();

    // Activate pointer lock, commit IME text, set keymap, and request PLI.
    client
        .push_input(ClientInput::PointerLockChanged { locked: true })
        .unwrap();
    client
        .push_input(ClientInput::TextInputCommit {
            text: "こんにちは".to_string(),
        })
        .unwrap();
    client
        .push_input(ClientInput::SetKeymap {
            keymap: "xkb_keymap { }".to_string(),
        })
        .unwrap();
    client
        .push_input(ClientInput::RequestVideoKeyframe {
            client_id: "1".to_string(),
            surface_id: "50".to_string(),
        })
        .unwrap();

    let evs = read_all_client_events(&client.take_outbound());
    assert!(
        evs.contains(&Event::PointerConstraint(PointerConstraintEvent::Active {
            id: PointerConstraintId(7),
        }))
    );
    assert!(evs.iter().any(|e| matches!(
        e,
        Event::TextInput(TextInputEvent::Done(done))
            if done.target_id == TextInputId(3)
                && done.serial == 11
                && done.commit_string.as_ref().and_then(|c| c.0.as_deref()) == Some("こんにちは")
    )));
    assert!(evs.contains(&Event::KeyboardEvent(KeyboardEvent::Keymap(
        "xkb_keymap { }".to_string()
    ))));
    assert!(evs.contains(&Event::Surface(SurfaceEvent {
        surface_id: sid,
        payload: SurfaceEventPayload::VideoKeyframeRequested,
    })));

    // Populate CPU pixels then feed a resized VideoFrame -> stale CPU pixels
    // must be cleared (`W4`) and VideoFrameReady carries content_type + capture_ts_us (`E6`).
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let mut frame_wire = Vec::new();
    let hdr = RawBufferHeader {
        frame_seq: 1,
        client: 1,
        surface: 50,
        metadata: BufferMetadata {
            width: 16,
            height: 16,
            stride: 64,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        cache_seq: 0,
        dict_ops: Vec::new(),
        tile_rects: vec![rect],
    };
    MessageType::RawBuffer
        .framed_write(&mut frame_wire)
        .unwrap();
    hdr.framed_write(&mut frame_wire).unwrap();
    TileStreamMarker::Tile
        .framed_write(&mut frame_wire)
        .unwrap();
    CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
    }
    .write_framed(rect, false, &mut frame_wire)
    .unwrap();
    client.feed_bytes(&frame_wire).unwrap();
    assert!(client.surface_pixels(1, 50).is_some());

    let mut vf_wire = Vec::new();
    let vf = VideoFrame {
        frame_seq: 2,
        client: cid,
        surface: sid,
        metadata: BufferMetadata {
            width: 320,
            height: 180,
            stride: 320 * 4,
            format: BufferFormat::Xrgb8888,
        },
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Limited,
        dst_x: 0,
        dst_y: 0,
        dst_width: 320,
        dst_height: 180,
        encoded_width: 320,
        encoded_height: 180,
        is_keyframe: true,
        capture_ts_us: 987_654,
        payload: vec![0x12, 0x00, 0x0A, 0x01],
    };
    MessageType::VideoFrame.framed_write(&mut vf_wire).unwrap();
    vf.framed_write(&mut vf_wire).unwrap();
    client.feed_bytes(&vf_wire).unwrap();
    assert!(client.surface_pixels(1, 50).is_none());
    let vf_actions = drain_actions(&mut client);
    assert!(vf_actions.iter().any(|a| matches!(
        a,
        ClientAction::VideoFrameReady {
            content_type,
            capture_ts_us,
            ..
        } if content_type == "video" && capture_ts_us == "987654"
    )));
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn multi_mime_clipboard_preserves_entries_and_routes_to_bulk_queue() {
    let mut client = WebClient::new(WebClientConfig::default()).unwrap();
    complete_handshake(&mut client, false);

    let offered = client
        .publish_clipboard_entries(vec![
            ("image/png".to_string(), b"small-png-bytes".to_vec()),
            ("text/plain;charset=utf-8".to_string(), b"caption".to_vec()),
        ])
        .unwrap();
    assert!(offered);
    let offer_events = read_all_client_events(&client.take_outbound());
    let (sel_id, offered_mimes) = offer_events
        .iter()
        .find_map(|e| match e {
            Event::Selection(SelectionMessage::Offer {
                selection_id,
                mime_types,
                ..
            }) => Some((*selection_id, mime_types.clone())),
            _ => None,
        })
        .expect("expected Offer");
    assert!(offered_mimes.iter().any(|m| m == "image/png"));
    assert!(
        offered_mimes
            .iter()
            .any(|m| m == "text/plain;charset=utf-8")
    );

    let mut read_req = Vec::new();
    write_server_request(
        &Request::Selection(SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: sel_id,
            transfer_id: TransferId(98),
            mime_type: "image/png".to_string(),
        }),
        &mut read_req,
    );
    client.feed_bytes(&read_req).unwrap();
    assert!(!client.has_outbound());
    assert!(client.has_bulk_outbound());
    let evs = read_all_client_events(&client.take_bulk_chunk());
    assert_eq!(evs.len(), 1);
    assert!(matches!(
        &evs[0],
        Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(98),
            chunk,
        }) if chunk.data == b"small-png-bytes" && chunk.eof
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn multi_mime_clipboard_and_chunked_bulk_reply() {
    let mut client = WebClient::new(WebClientConfig::default()).unwrap();
    complete_handshake(&mut client, false);

    // Publish BOTH image/png and text/plain simultaneously without clobbering (`B8`).
    let big_png = vec![0x42u8; CLIPBOARD_CHUNK_BYTES * 2 + 123];
    let offered = client
        .publish_clipboard_entries(vec![
            ("image/png".to_string(), big_png.clone()),
            ("text/plain;charset=utf-8".to_string(), b"caption".to_vec()),
        ])
        .unwrap();
    assert!(offered);
    let offer_events = read_all_client_events(&client.take_outbound());
    let (sel_id, offered_mimes) = offer_events
        .iter()
        .find_map(|e| match e {
            Event::Selection(SelectionMessage::Offer {
                selection_id,
                mime_types,
                ..
            }) => Some((*selection_id, mime_types.clone())),
            _ => None,
        })
        .expect("expected Offer");
    assert!(offered_mimes.iter().any(|m| m == "image/png"));
    assert!(
        offered_mimes
            .iter()
            .any(|m| m == "text/plain;charset=utf-8")
    );

    // Reading image/png chunks into 3 paced bulk events (`P3`) without touching interactive queue.
    let mut read_req = Vec::new();
    write_server_request(
        &Request::Selection(SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: sel_id,
            transfer_id: TransferId(99),
            mime_type: "image/png".to_string(),
        }),
        &mut read_req,
    );
    client.feed_bytes(&read_req).unwrap();
    assert!(!client.has_outbound());
    assert!(client.has_bulk_outbound());

    let mut reconstructed = Vec::new();
    let mut chunk_count = 0usize;
    let mut saw_eof = false;
    while client.has_bulk_outbound() {
        let chunk_wire = client.take_bulk_chunk();
        let evs = read_all_client_events(&chunk_wire);
        assert_eq!(evs.len(), 1);
        match &evs[0] {
            Event::Selection(SelectionMessage::Data {
                transfer_id: TransferId(99),
                chunk,
            }) => {
                assert!(chunk.data.len() <= CLIPBOARD_CHUNK_BYTES);
                reconstructed.extend_from_slice(&chunk.data);
                saw_eof = chunk.eof;
                chunk_count += 1;
            },
            other => panic!("unexpected bulk event: {other:?}"),
        }
    }
    assert_eq!(chunk_count, 3);
    assert!(saw_eof);
    assert_eq!(reconstructed, big_png);
}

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
            payload: SurfaceRequestPayload::Commit(Box::new(surf_state)),
        }),
        &mut wire,
    );

    write_server_request(
        &Request::CursorImage(CursorImage {
            serial: Some(1),
            seq: 1,
            status: CursorImageStatus::Named(CursorShape::Pointer),
        }),
        &mut wire,
    );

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
        capture_ts_us: 44_000,
        payload: vec![0x12, 0x00, 0x0A, 0x01, 0xFF],
    };
    MessageType::VideoFrame.framed_write(&mut wire).unwrap();
    vf_sub.framed_write(&mut wire).unwrap();

    write_server_request(&Request::InitialSyncComplete, &mut wire);

    client.feed_bytes(&wire).unwrap();
    let actions = drain_actions(&mut client);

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
                capture_ts_us,
                ..
            } if capture_ts_us == "44000" => Some(payload_id.parse().unwrap()),
            _ => None,
        })
        .expect("expected VideoFrameReady with sub-rect metadata");
    assert_eq!(
        client.video_payload(payload_id),
        Some(&[0x12, 0x00, 0x0A, 0x01, 0xFF][..])
    );
    client.release_video_payload(payload_id);
    assert!(client.video_payload(payload_id).is_none());

    // Direct numeric high-frequency inputs (`G6`).
    client.frame_ack(10).unwrap();
    client.heartbeat(55).unwrap();
    client.keyboard_key(30, true).unwrap();
    client
        .pointer_axis(50.0, 60.0, 0.0, 15.0, 0, 120, true, false, true)
        .unwrap();
    client
        .pointer_relative_motion(123_456, 4.5, -2.0, 4.5, -2.0)
        .unwrap();

    let input_events = read_all_client_events(&client.take_outbound());
    assert!(
        input_events
            .iter()
            .any(|e| matches!(e, Event::FrameAck { seq: 10, .. }))
    );
    assert!(input_events.contains(&Event::Heartbeat {
        seq: 55,
        last_rtt_us: None,
    }));
    assert!(input_events.iter().any(|e| matches!(
        e,
        Event::KeyboardEvent(KeyboardEvent::Key(k)) if k.raw_code == 30
    )));
    assert!(input_events.iter().any(|e| matches!(
        e,
        Event::PointerFrame(evts) if evts.iter().any(|p| matches!(
            p.kind,
            PointerEventKind::Axis { vertical, .. } if vertical.v120 == 120 && vertical.stop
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

    assert!(
        !client
            .publish_clipboard("text/plain;charset=utf-8", b"hello remote".to_vec())
            .unwrap()
    );
}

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
    let rect2 = TileRect {
        x: 16,
        y: 0,
        w: 8,
        h: 8,
    };
    let meta = BufferMetadata {
        width: 24,
        height: 8,
        stride: 96,
        format: BufferFormat::Xrgb8888,
    };
    let cache_cfg = TileCacheConfig::new(256 * 1024, 64).unwrap();

    // Frame 1: two palette tiles + one Solid tile (tests W2 Solid main-thread fill + worker offload).
    let f1_hdr = RawBufferHeader {
        frame_seq: 1,
        client: 1,
        surface: 5,
        metadata: meta,
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: Some(cache_cfg),
        cache_seq: 1,
        dict_ops: Vec::new(),
        tile_rects: vec![rect0, rect1, rect2],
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
    let t2 = CompressedTile {
        tile_idx: 2,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([11, 22, 33, 0xFF])),
    };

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
        dict_ops: Vec::new(),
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

    let mut stream = Vec::new();
    for (hdr, tiles) in [(&f1_hdr, vec![t0, t1, t2]), (&f2_hdr, vec![f2_t0, f2_t1])] {
        MessageType::RawBuffer.framed_write(&mut stream).unwrap();
        hdr.framed_write(&mut stream).unwrap();
        for tile in tiles {
            TileStreamMarker::Tile.framed_write(&mut stream).unwrap();
            tile.write_framed(hdr.tile_rects[tile.tile_idx as usize], false, &mut stream)
                .unwrap();
        }
    }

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

    let mut parallel = WebClient::new(WebClientConfig {
        parallel_workers: true,
        tile_cache_l2_mib: 4,
        tile_cache_l1_mib: 4,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut parallel, false);
    let mut worker = TileDecodeWorker::new().unwrap();

    let mut saw_dict_sync = false;
    let mut saw_chunks = 0usize;
    let mut frame_ready_count = 0usize;
    // Feed the wire stream in small byte slices to prove incremental streaming
    // emits `DecodeTileChunk` actions BEFORE the end of the frame (`27.1`).
    let mut offset = 0usize;
    while offset < stream.len() {
        let end = (offset + 48).min(stream.len());
        parallel.feed_bytes(&stream[offset..end]).unwrap();
        offset = end;

        loop {
            let actions = drain_actions(&mut parallel);
            let mut next_chunks: Vec<(u64, u32)> = Vec::new();
            for a in actions {
                match a {
                    ClientAction::SyncWorkerDicts { sync_id, .. } => {
                        saw_dict_sync = true;
                        let sid: u64 = sync_id.parse().unwrap();
                        let bytes = parallel.worker_dict_sync(sid).unwrap().to_vec();
                        worker.apply_dict_sync(&bytes).unwrap();
                        parallel.release_worker_dict_sync(sid);
                    },
                    ClientAction::DecodeTileChunk {
                        frame_id,
                        chunk_id,
                        tile_count,
                        ..
                    } => {
                        assert!(tile_count > 0);
                        saw_chunks += 1;
                        next_chunks.push((frame_id.parse().unwrap(), chunk_id));
                    },
                    ClientAction::SurfaceFrameReady { .. } => {
                        frame_ready_count += 1;
                    },
                    _ => {},
                }
            }
            if next_chunks.is_empty() {
                break;
            }
            for (frame_id, chunk_id) in next_chunks {
                let packed = parallel.pending_chunk_jobs(chunk_id).unwrap().to_vec();
                let jobs = parse_worker_tile_batch(&packed).unwrap();
                let mut decoded = Vec::new();
                decoded.extend_from_slice(&(jobs.len() as u32).to_le_bytes());
                for (tile_idx, rect, job) in jobs {
                    let (_, _, px) = worker.decode_tile_job(job).unwrap();
                    append_decoded_tile_entry(&mut decoded, tile_idx, rect, px);
                }
                parallel
                    .finish_tile_chunk(frame_id, chunk_id, &decoded)
                    .unwrap();
            }
        }
    }

    assert!(saw_dict_sync);
    assert!(saw_chunks >= 2);
    assert_eq!(frame_ready_count, 2);
    assert_eq!(
        parallel.surface_pixels(1, 5).unwrap(),
        single_pixels.as_slice()
    );
    assert_eq!(
        parallel.tile_cache().occupied_slots(),
        single.tile_cache().occupied_slots()
    );
    assert_eq!(
        parallel.tile_cache().state_digest(),
        single.tile_cache().state_digest()
    );
    let parallel_acks = read_all_client_events(&parallel.take_outbound());
    assert_eq!(parallel_acks, single_acks);
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn streaming_chunk_inline_fallback_and_multi_lane_interactive_bypass() {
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
    let hdr = RawBufferHeader {
        frame_seq: 10,
        client: 1,
        surface: 8,
        metadata: meta,
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: Some(TileCacheConfig::new(256 * 1024, 32).unwrap()),
        cache_seq: 1,
        dict_ops: Vec::new(),
        tile_rects: vec![rect0, rect1],
    };
    let t0 = CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(0)),
        payload: TilePayload::Leaf(LeafPayload::Palette {
            has_alpha: false,
            palette: vec![1, 2, 3, 4, 5, 6],
            data: EncodedBytes::Uncompressed(vec![0x55; 8]),
        }),
    };
    let t1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([9, 8, 7, 0xFF])),
    };

    let mut primary_stream = Vec::new();
    MessageType::RawBuffer
        .framed_write(&mut primary_stream)
        .unwrap();
    hdr.framed_write(&mut primary_stream).unwrap();
    TileStreamMarker::Tile
        .framed_write(&mut primary_stream)
        .unwrap();
    t0.write_framed(rect0, false, &mut primary_stream).unwrap();
    let split_after_t0 = primary_stream.len();
    TileStreamMarker::Tile
        .framed_write(&mut primary_stream)
        .unwrap();
    t1.write_framed(rect1, false, &mut primary_stream).unwrap();

    let mut client = WebClient::new(WebClientConfig {
        parallel_workers: true,
        multi_lane: true,
        tile_cache_l2_mib: 4,
        tile_cache_l1_mib: 4,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut client, false);

    // Feed only header + tile 0 on Primary lane (tile 1 hasn't arrived yet).
    client
        .feed_lane_bytes(0, &primary_stream[..split_after_t0])
        .unwrap();
    let actions_mid = drain_actions(&mut client);
    let (frame_id, chunk_id) = actions_mid
        .iter()
        .find_map(|a| match a {
            ClientAction::DecodeTileChunk {
                frame_id, chunk_id, ..
            } => Some((frame_id.parse::<u64>().unwrap(), *chunk_id)),
            _ => None,
        })
        .expect("tile 0 should dispatch immediately mid-frame");

    // While Primary is mid-RawBuffer, Interactive lane (`1`) must still deliver
    // HeartbeatAck immediately with zero HOL blocking (`20.8.A`).
    let mut interactive_wire = Vec::new();
    write_server_request(
        &Request::HeartbeatAck {
            seq: 55,
            uplink_congested: false,
        },
        &mut interactive_wire,
    );
    client.feed_lane_bytes(1, &interactive_wire).unwrap();
    let inter_actions = drain_actions(&mut client);
    assert!(inter_actions.iter().any(|a| matches!(
        a,
        ClientAction::HeartbeatAck { seq, .. } if seq == "55"
    )));

    // Finish primary stream (tile 1 Solid arrives and RawBufferEnd waits for chunk_id).
    client
        .feed_lane_bytes(0, &primary_stream[split_after_t0..])
        .unwrap();
    assert!(drain_actions(&mut client).is_empty());

    // Simulate worker failure -> inline fallback completes the frame cleanly
    // and routes FrameAck onto the Interactive outbound lane!
    client.fallback_tile_chunk(frame_id, chunk_id).unwrap();
    let done_actions = drain_actions(&mut client);
    assert!(
        done_actions
            .iter()
            .any(|a| matches!(a, ClientAction::SurfaceFrameReady { .. }))
    );
    assert!(client.has_interactive_outbound());
    assert!(!client.has_outbound());
    let inter_evs = read_all_client_events(&client.take_interactive_outbound());
    assert!(
        inter_evs
            .iter()
            .any(|e| matches!(e, Event::FrameAck { seq: 10, .. }))
    );
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn custom_cursor_surface_emits_scaled_cursor_pixels_on_frame_update() {
    let mut client = WebClient::new(WebClientConfig::default()).unwrap();
    complete_handshake(&mut client, false);

    let cid = ClientId(2);
    let cursor_sid = WlSurfaceId(9);
    let mut wire = Vec::new();
    let mut cur_state = SurfaceState::new(cid, cursor_sid, None);
    cur_state.buffer_scale = 2;
    write_server_request(
        &Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: cid,
                surface: cursor_sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(cur_state)),
        }),
        &mut wire,
    );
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
        w: 32,
        h: 32,
    };
    let hdr = RawBufferHeader {
        frame_seq: 1,
        client: cid.0,
        surface: cursor_sid.0,
        metadata: BufferMetadata {
            width: 32,
            height: 32,
            stride: 128,
            format: BufferFormat::Argb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        cache_seq: 0,
        dict_ops: Vec::new(),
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
            width: 32,
            height: 32,
            logical_width: 16,
            logical_height: 16,
            scale: 2,
            hotspot_x: 4,
            hotspot_y: 6,
        },
    }));
    let cursor_px = client.cursor_pixels().unwrap();
    assert_eq!(cursor_px.len(), 32 * 32 * 4);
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

    for chunk in wire.chunks(317) {
        client.feed_bytes(chunk).unwrap();
    }
    let actions = drain_actions(&mut client);
    let ready_frame_count = actions
        .iter()
        .filter(|a| matches!(a, ClientAction::SurfaceFrameReady { .. }))
        .count();
    assert_eq!(ready_frame_count, 4);
    assert!(client.surface_pixels(1, 77).unwrap().len() == (h as usize) * stride);
}

fn parse_vram_opcodes(cmds: &[u8]) -> Vec<u8> {
    assert!(cmds.len() >= 8);
    let magic = u32::from_le_bytes([cmds[0], cmds[1], cmds[2], cmds[3]]);
    assert_eq!(magic, crate::vram_l1::VRAM_CMD_MAGIC);
    let count = u32::from_le_bytes([cmds[4], cmds[5], cmds[6], cmds[7]]);
    let mut pos = 8usize;
    let mut ops = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let op = cmds[pos];
        ops.push(op);
        match op {
            crate::vram_l1::CMD_COPY_RECT
            | crate::vram_l1::CMD_COPY_FROM_L1
            | crate::vram_l1::CMD_WGSL_SOLID => pos += 16,
            crate::vram_l1::CMD_PROMOTE_TO_L1 => pos += 12,
            crate::vram_l1::CMD_UPLOAD_CPU_TILE => {
                let len = u32::from_le_bytes([
                    cmds[pos + 12],
                    cmds[pos + 13],
                    cmds[pos + 14],
                    cmds[pos + 15],
                ]) as usize;
                pos += 16 + len;
            },
            crate::vram_l1::CMD_WGSL_PALETTE => {
                let pal_count = u16::from_le_bytes([cmds[pos + 12], cmds[pos + 13]]) as usize;
                let idx_len = u32::from_le_bytes([
                    cmds[pos + 16],
                    cmds[pos + 17],
                    cmds[pos + 18],
                    cmds[pos + 19],
                ]) as usize;
                pos += 20 + pal_count * 4 + idx_len;
            },
            crate::vram_l1::CMD_WGSL_BAND_REPROW => {
                let h = u16::from_le_bytes([cmds[pos + 14], cmds[pos + 15]]) as usize;
                let n_bands = u16::from_le_bytes([cmds[pos + 16], cmds[pos + 17]]) as usize;
                let col_ranks_len = u32::from_le_bytes([
                    cmds[pos + 20],
                    cmds[pos + 21],
                    cmds[pos + 22],
                    cmds[pos + 23],
                ]) as usize;
                let stream_len = u32::from_le_bytes([
                    cmds[pos + 24],
                    cmds[pos + 25],
                    cmds[pos + 26],
                    cmds[pos + 27],
                ]) as usize;
                pos += 28 + h * 4 + n_bands * 16 + col_ranks_len * 2 + stream_len;
            },
            other => panic!("unexpected VRAM opcode {other}"),
        }
    }
    assert_eq!(pos, cmds.len());
    ops
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn vram_l1_zero_cpu_pixels_promote_copy_from_l1_cursor_cpu_and_vram_lost() {
    let cfg = WebClientConfig {
        vram_l1_enabled: true,
        vram_wgsl_enabled: true,
        tile_cache_l2_mib: 16,
        tile_cache_l1_mib: 32,
        ..Default::default()
    };
    let mut vram_client = WebClient::new(cfg).unwrap();
    complete_handshake(&mut vram_client, false);

    let mut cpu_client = WebClient::new(WebClientConfig {
        vram_l1_enabled: false,
        vram_wgsl_enabled: false,
        tile_cache_l2_mib: 16,
        tile_cache_l1_mib: 8,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut cpu_client, false);

    let cid = ClientId(1);
    let toplevel_sid = WlSurfaceId(10);
    let cursor_sid = WlSurfaceId(20);

    // Register toplevel (10) and cursor (20).
    let mut setup_wire = Vec::new();
    let mut tl_state = SurfaceState::new(cid, toplevel_sid, None);
    tl_state.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    write_server_request(
        &Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: cid,
                surface: toplevel_sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(tl_state)),
        }),
        &mut setup_wire,
    );
    let mut cur_state = SurfaceState::new(cid, cursor_sid, None);
    cur_state.role = Some(Role::Cursor(Point { x: 2, y: 2 }));
    write_server_request(
        &Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: cid,
                surface: cursor_sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(cur_state)),
        }),
        &mut setup_wire,
    );
    write_server_request(
        &Request::CursorImage(CursorImage {
            serial: Some(1),
            seq: 1,
            status: CursorImageStatus::Surface {
                client_surface: ClientSurface {
                    client: cid,
                    surface: cursor_sid,
                },
                hotspot: Point { x: 2, y: 2 },
            },
        }),
        &mut setup_wire,
    );
    vram_client.feed_bytes(&setup_wire).unwrap();
    cpu_client.feed_bytes(&setup_wire).unwrap();
    let _ = drain_actions(&mut vram_client);
    let _ = drain_actions(&mut cpu_client);
    let _ = vram_client.take_outbound();
    let _ = cpu_client.take_outbound();

    // Frame 1 on toplevel (16x8): tile 0 Solid + CachePut(slot 0), tile 1 Palette 1-bpp.
    let r0 = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let r1 = TileRect {
        x: 8,
        y: 0,
        w: 8,
        h: 8,
    };
    let hdr1 = RawBufferHeader {
        frame_seq: 1,
        client: 1,
        surface: 10,
        metadata: BufferMetadata {
            width: 16,
            height: 8,
            stride: 64,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: Some(TileCacheConfig::from_l2_bytes(16 * 1024 * 1024)),
        cache_seq: 1,
        dict_ops: Vec::new(),
        tile_rects: vec![r0, r1],
    };
    let t0 = CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut {
            slot_id: 0,
            admit_main: false,
        }),
        payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
    };
    let t1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Palette {
            has_alpha: false,
            palette: vec![1, 2, 3, 4, 5, 6],
            data: EncodedBytes::Uncompressed(vec![0xAA; 8]),
        }),
    };
    let mut f1_wire = Vec::new();
    MessageType::RawBuffer.framed_write(&mut f1_wire).unwrap();
    hdr1.framed_write(&mut f1_wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut f1_wire).unwrap();
    t0.write_framed(r0, false, &mut f1_wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut f1_wire).unwrap();
    t1.write_framed(r1, false, &mut f1_wire).unwrap();

    vram_client.feed_bytes(&f1_wire).unwrap();
    cpu_client.feed_bytes(&f1_wire).unwrap();

    let acts1 = drain_actions(&mut vram_client);
    assert!(
        acts1.iter().any(|a| matches!(
            a,
            ClientAction::VramFrameReady {
                width: 16,
                height: 8,
                cmd_len,
                ..
            } if *cmd_len > 8
        )),
        "expected VramFrameReady on toplevel"
    );
    assert!(vram_client.surface_pixels(1, 10).is_none());
    assert_eq!(vram_client.surface_store().total_pixel_bytes(), 0);
    assert_eq!(vram_client.vram_l1_occupied(), 1);
    assert_eq!(
        parse_vram_opcodes(vram_client.last_vram_cmds()),
        vec![
            crate::vram_l1::CMD_WGSL_SOLID,
            crate::vram_l1::CMD_WGSL_PALETTE,
            crate::vram_l1::CMD_PROMOTE_TO_L1,
        ]
    );
    assert_eq!(
        vram_client.tile_cache().state_digest(),
        cpu_client.tile_cache().state_digest()
    );

    // Cursor surface (8x8) MUST stay on CPU pixel path even when VRAM L1 is enabled.
    let cur_rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let cur_hdr = RawBufferHeader {
        frame_seq: 2,
        client: 1,
        surface: 20,
        metadata: BufferMetadata {
            width: 8,
            height: 8,
            stride: 32,
            format: BufferFormat::Argb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        cache_seq: 1,
        dict_ops: Vec::new(),
        tile_rects: vec![cur_rect],
    };
    let cur_tile = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([0x44, 0x55, 0x66, 0xFF])),
    };
    let mut cur_wire = Vec::new();
    MessageType::RawBuffer.framed_write(&mut cur_wire).unwrap();
    cur_hdr.framed_write(&mut cur_wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut cur_wire).unwrap();
    cur_tile
        .write_framed(cur_rect, true, &mut cur_wire)
        .unwrap();

    vram_client.feed_bytes(&cur_wire).unwrap();
    let cur_acts = drain_actions(&mut vram_client);
    assert!(cur_acts.iter().any(
        |a| matches!(a, ClientAction::SurfaceFrameReady { surface_id, .. } if surface_id == "20")
    ));
    assert!(vram_client.surface_pixels(1, 20).is_some());
    assert!(vram_client.cursor_pixels().is_some());

    // Frame 2 on toplevel: CacheHit on slot 0 -> emits CMD_COPY_FROM_L1 (0 B upload!).
    let hdr2 = RawBufferHeader {
        frame_seq: 3,
        client: 1,
        surface: 10,
        metadata: BufferMetadata {
            width: 16,
            height: 8,
            stride: 64,
            format: BufferFormat::Xrgb8888,
        },
        incremental: true,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        cache_seq: 2,
        dict_ops: Vec::new(),
        tile_rects: vec![r1],
    };
    let hit_tile = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::Full,
        }),
    };
    let mut f2_wire = Vec::new();
    MessageType::RawBuffer.framed_write(&mut f2_wire).unwrap();
    hdr2.framed_write(&mut f2_wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut f2_wire).unwrap();
    hit_tile.write_framed(r1, false, &mut f2_wire).unwrap();

    vram_client.feed_bytes(&f2_wire).unwrap();
    cpu_client.feed_bytes(&f2_wire).unwrap();
    let _ = drain_actions(&mut vram_client);
    let _ = drain_actions(&mut cpu_client);
    assert_eq!(
        parse_vram_opcodes(vram_client.last_vram_cmds()),
        vec![crate::vram_l1::CMD_COPY_FROM_L1]
    );
    assert_eq!(
        vram_client.tile_cache().state_digest(),
        cpu_client.tile_cache().state_digest()
    );

    // VramLost clears VRAM L1 atlas and requests BufferResyncRequested for toplevel 10 only.
    let _ = vram_client.take_outbound();
    vram_client
        .push_input(ClientInput::VramLost {
            vram_l1_enabled: true,
            vram_wgsl_enabled: false,
        })
        .unwrap();
    assert_eq!(vram_client.vram_l1_occupied(), 0);
    assert!(vram_client.last_vram_cmds().is_empty());
    let lost_evs = read_all_client_events(&vram_client.take_outbound());
    assert!(lost_evs.iter().any(|e| matches!(
        e,
        Event::Surface(SurfaceEvent {
            surface_id,
            payload: SurfaceEventPayload::BufferResyncRequested,
        }) if *surface_id == toplevel_sid
    )));
    assert!(!lost_evs.iter().any(|e| matches!(
        e,
        Event::Surface(SurfaceEvent {
            surface_id,
            payload: SurfaceEventPayload::BufferResyncRequested,
        }) if *surface_id == cursor_sid
    )));

    // Frame 3 (full keyframe with CacheHit slot 0 after VramLost, WGSL disabled):
    // falls back to L2 CPU tile decode + CMD_UPLOAD_CPU_TILE + re-promotes to VRAM L1!
    let hdr3 = RawBufferHeader {
        frame_seq: 4,
        client: 1,
        surface: 10,
        metadata: BufferMetadata {
            width: 16,
            height: 8,
            stride: 64,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        cache_seq: 3,
        dict_ops: Vec::new(),
        tile_rects: vec![r0, r1],
    };
    let hit0 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::Full,
        }),
    };
    let hit1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
    };
    let mut f3_wire = Vec::new();
    MessageType::RawBuffer.framed_write(&mut f3_wire).unwrap();
    hdr3.framed_write(&mut f3_wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut f3_wire).unwrap();
    hit0.write_framed(r0, false, &mut f3_wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut f3_wire).unwrap();
    hit1.write_framed(r1, false, &mut f3_wire).unwrap();

    vram_client.feed_bytes(&f3_wire).unwrap();
    assert_eq!(vram_client.vram_l1_occupied(), 1);
    assert_eq!(
        parse_vram_opcodes(vram_client.last_vram_cmds()),
        vec![
            crate::vram_l1::CMD_UPLOAD_CPU_TILE,
            crate::vram_l1::CMD_UPLOAD_CPU_TILE,
            crate::vram_l1::CMD_PROMOTE_TO_L1,
        ]
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[cfg_attr(miri, ignore)]
fn vram_l1_wgsl_matches_cpu_client_digest_on_real_speshka_stream() {
    use std::num::NonZeroUsize;

    use speshka::CompressionMode;
    use speshka::EncodeOptions;
    use speshka::Encoder;
    use speshka::FrameSpec;

    let w = 256u32;
    let h = 256u32;
    let stride = (w * 4) as usize;
    let spec = FrameSpec::tight(w, h, BufferFormat::Xrgb8888).unwrap();

    let mut frame_a = vec![0u8; (h as usize) * stride];
    for y in 0..h {
        for x in 0..w {
            let off = (y as usize) * stride + (x as usize) * 4;
            frame_a[off] = if (x / 16 + y / 16) % 2 == 0 { 24 } else { 240 };
            frame_a[off + 1] = if (x / 16 + y / 16) % 2 == 0 { 28 } else { 220 };
            frame_a[off + 2] = if (x / 16 + y / 16) % 2 == 0 { 36 } else { 200 };
            frame_a[off + 3] = 0xFF;
        }
    }
    let mut frame_b = vec![0u8; (h as usize) * stride];
    for px in frame_b.as_chunks_mut::<4>().0 {
        *px = [50, 60, 70, 0xFF];
    }

    let cache_cfg = TileCacheConfig::from_l2_bytes(16 * 1024 * 1024);
    let mut encoder = Encoder::with_tile_cache(NonZeroUsize::MIN, cache_cfg).unwrap();

    let mut wire1 = Vec::new();
    let opts1 = EncodeOptions::new()
        .with_stream_ids(1, 50)
        .with_frame_seq(1)
        .with_mode(CompressionMode::Lossless);
    MessageType::RawBuffer.framed_write(&mut wire1).unwrap();
    encoder
        .encode_frame_into(&frame_a, spec, &opts1, &mut wire1)
        .unwrap();

    let mut wire2 = Vec::new();
    let opts2 = EncodeOptions::new()
        .with_stream_ids(1, 50)
        .with_frame_seq(2)
        .with_mode(CompressionMode::Lossless);
    MessageType::RawBuffer.framed_write(&mut wire2).unwrap();
    encoder
        .encode_frame_into(&frame_b, spec, &opts2, &mut wire2)
        .unwrap();

    // Tab switch back to frame_a -> hits L2 & VRAM L1!
    let mut wire3 = Vec::new();
    let opts3 = EncodeOptions::new()
        .with_stream_ids(1, 50)
        .with_frame_seq(3)
        .with_mode(CompressionMode::Lossless);
    MessageType::RawBuffer.framed_write(&mut wire3).unwrap();
    encoder
        .encode_frame_into(&frame_a, spec, &opts3, &mut wire3)
        .unwrap();

    let mut vram_client = WebClient::new(WebClientConfig {
        tile_cache_l2_mib: 16,
        tile_cache_l1_mib: 32,
        vram_l1_enabled: true,
        vram_wgsl_enabled: true,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut vram_client, false);

    let mut cpu_client = WebClient::new(WebClientConfig {
        tile_cache_l2_mib: 16,
        tile_cache_l1_mib: 8,
        vram_l1_enabled: false,
        vram_wgsl_enabled: false,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut cpu_client, false);

    for wire in [&wire1, &wire2, &wire3] {
        vram_client.feed_bytes(wire).unwrap();
        cpu_client.feed_bytes(wire).unwrap();
        assert_eq!(
            vram_client.tile_cache().state_digest(),
            cpu_client.tile_cache().state_digest()
        );
        assert!(vram_client.surface_pixels(1, 50).is_none());
        assert_eq!(vram_client.surface_store().total_pixel_bytes(), 0);
    }

    // Frame 3 returned to frame_a and MUST have used VRAM L1 CopyFromL1!
    let ops3 = parse_vram_opcodes(vram_client.last_vram_cmds());
    assert!(
        ops3.contains(&crate::vram_l1::CMD_COPY_FROM_L1),
        "expected CMD_COPY_FROM_L1 on tab-switch back to frame_a, got {ops3:?}"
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

    // Reject invalid `video_only: true` on `reset_for_reconnect` too.
    assert!(
        default_av1
            .reset_for_reconnect(WebClientConfig {
                av1_supported: false,
                video_only: true,
                ..Default::default()
            })
            .is_err()
    );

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

    // `video_only: true` is also allowed when only H.264/H.265 WebCodecs are supported (`9c`).
    let mut h264_only = WebClient::new(WebClientConfig {
        av1_supported: false,
        h264_supported: true,
        h265_supported: true,
        video_only: true,
        ..Default::default()
    })
    .unwrap();
    h264_only.start_handshake().unwrap();
    let h26x_wire = h264_only.take_outbound();
    let h26x_hs = ClientHandshake::read_from(&mut h26x_wire.as_slice()).unwrap();
    assert_eq!(
        h26x_hs.supported_video_codecs,
        vec![VideoCodec::H265, VideoCodec::H264]
    );
    assert!(h26x_hs.video_only);
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn negotiated_h264_and_h265_video_frames_emit_actions_and_advertise_video_full_range() {
    let mut client = WebClient::new(WebClientConfig {
        av1_supported: true,
        h264_supported: true,
        h265_supported: true,
        ..Default::default()
    })
    .unwrap();
    client.start_handshake().unwrap();
    let hs_wire = client.take_outbound();
    let hs = ClientHandshake::read_from(&mut hs_wire.as_slice()).unwrap();
    assert_eq!(
        hs.supported_video_codecs,
        vec![VideoCodec::Av1, VideoCodec::H265, VideoCodec::H264]
    );
    let shs = ServerHandshake {
        status: HandshakeStatus::Accepted,
        server_version: serialization_version().to_string(),
        local_shm_probe: false,
    };
    let mut shs_bytes = Vec::new();
    shs.write_to(&mut shs_bytes).unwrap();
    client.feed_bytes(&shs_bytes).unwrap();
    let _ = drain_actions(&mut client);

    // Verify `HostProtocolCaps` includes `VIDEO_FULL_RANGE`.
    let events = read_all_client_events(&client.take_outbound());
    assert!(events.iter().any(|ev| matches!(
        ev,
        Event::HostProtocolCaps(caps) if caps.contains(HostProtocolCaps::VIDEO_FULL_RANGE)
    )));

    let meta = BufferMetadata {
        width: 128,
        height: 128,
        stride: 128 * 4,
        format: BufferFormat::Xrgb8888,
    };
    for (seq, codec, expected_str) in [
        (1u64, VideoCodec::H264, "h264"),
        (2u64, VideoCodec::H265, "h265"),
    ] {
        let vf = VideoFrame {
            frame_seq: seq,
            client: ClientId(1),
            surface: WlSurfaceId(7),
            metadata: meta,
            codec,
            color_space: VideoColorSpace::Bt709Full,
            dst_x: 0,
            dst_y: 0,
            dst_width: 128,
            dst_height: 128,
            encoded_width: 128,
            encoded_height: 128,
            is_keyframe: true,
            capture_ts_us: 0,
            payload: vec![0x00, 0x00, 0x00, 0x01, 0x67, 0x4D, 0x40, 0x1E],
        };
        let mut wire = Vec::new();
        MessageType::VideoFrame.framed_write(&mut wire).unwrap();
        vf.framed_write(&mut wire).unwrap();
        client.feed_bytes(&wire).unwrap();
        let actions = drain_actions(&mut client);
        assert!(actions.iter().any(|a| matches!(
            a,
            ClientAction::VideoFrameReady {
                codec: c,
                ..
            } if c == expected_str
        )));
    }
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn rejects_unnegotiated_h264_and_h265_video_frames() {
    let mut client = WebClient::new(WebClientConfig {
        av1_supported: true,
        ..Default::default()
    })
    .unwrap();
    complete_handshake(&mut client, true);

    let mut caps_wire = Vec::new();
    write_server_request(
        &Request::Capabilities(Capabilities {
            xwayland: false,
            supported_video_codecs: vec![VideoCodec::Av1, VideoCodec::H265, VideoCodec::H264],
            ..Default::default()
        }),
        &mut caps_wire,
    );
    client.feed_bytes(&caps_wire).unwrap();
    let actions = drain_actions(&mut client);
    assert!(actions.iter().any(|a| matches!(
        a,
        ClientAction::CapabilitiesUpdated {
            av1_enabled: true,
            ..
        }
    )));

    let meta = BufferMetadata {
        width: 128,
        height: 128,
        stride: 128 * 4,
        format: BufferFormat::Xrgb8888,
    };
    for (seq, codec) in [(1u64, VideoCodec::H264), (2u64, VideoCodec::H265)] {
        let mut wire = Vec::new();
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
            capture_ts_us: 0,
            payload: vec![0x00, 0x00, 0x00, 0x01, 0x40],
        };
        MessageType::VideoFrame.framed_write(&mut wire).unwrap();
        vf.framed_write(&mut wire).unwrap();
        let err = client
            .feed_bytes(&wire)
            .expect_err("unnegotiated codec frame must fail cleanly");
        assert!(
            err.to_string().contains("unnegotiated"),
            "unexpected error for {codec:?}: {err}"
        );
    }
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn display_p3_sdr_advertises_color_management_and_tags_composite_layers() {
    use wprs_protocol::serialization::wayland::ColorManagerHostCaps;
    use wprs_protocol::serialization::wayland::ColorRenderIntent;
    use wprs_protocol::serialization::wayland::ParametricImageDescription;
    use wprs_protocol::serialization::wayland::SurfaceColorDescription;

    let mut client = WebClient::new(WebClientConfig {
        display_p3_supported: true,
        ..Default::default()
    })
    .unwrap();
    client.start_handshake().unwrap();
    let _ = client.take_outbound();

    let mut reply = Vec::new();
    ServerHandshake {
        status: HandshakeStatus::Accepted,
        server_version: serialization_version().to_string(),
        local_shm_probe: false,
    }
    .write_to(&mut reply)
    .unwrap();
    client.feed_bytes(&reply).unwrap();
    let _ = drain_actions(&mut client);

    let events = read_all_client_events(&client.take_outbound());
    assert!(events.iter().any(|ev| matches!(
        ev,
        Event::HostProtocolCaps(caps) if caps.contains(HostProtocolCaps::COLOR_MANAGEMENT)
    )));
    assert!(events.contains(&Event::ColorManagerHostCaps(Box::new(
        ColorManagerHostCaps::web_display_p3_sdr()
    ))));

    // Commit a Display-P3 toplevel surface with an 8x8 buffer and verify
    // `CompositeLayer.color_space == "display-p3"`.
    let cid = ClientId(1);
    let sid = WlSurfaceId(99);
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let meta = BufferMetadata {
        width: 8,
        height: 8,
        stride: 32,
        format: BufferFormat::Xrgb8888,
    };
    let hdr = RawBufferHeader {
        frame_seq: 1,
        client: cid.0,
        surface: sid.0,
        metadata: meta,
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        cache_seq: 0,
        dict_ops: Vec::new(),
        tile_rects: vec![rect],
    };
    let tile = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
    };
    let mut st = SurfaceState::new(cid, sid, None);
    st.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    st.color_description = Some(SurfaceColorDescription {
        image_description: ParametricImageDescription::display_p3_sdr(),
        render_intent: ColorRenderIntent::Perceptual,
    });
    let mut wire = Vec::new();
    MessageType::RawBuffer.framed_write(&mut wire).unwrap();
    hdr.framed_write(&mut wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut wire).unwrap();
    tile.write_framed(rect, false, &mut wire).unwrap();
    write_server_request(
        &Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: cid,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(st)),
        }),
        &mut wire,
    );
    client.feed_bytes(&wire).unwrap();

    let layers = client.surface_store().composite_layers();
    assert_eq!(layers.len(), 1);
    assert_eq!(layers[0].color_space, "display-p3");

    // Unsetting color_description reverts layer color_space to "srgb".
    let mut st_srgb = SurfaceState::new(cid, sid, None);
    st_srgb.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    let mut wire2 = Vec::new();
    write_server_request(
        &Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: cid,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(st_srgb)),
        }),
        &mut wire2,
    );
    client.feed_bytes(&wire2).unwrap();
    let layers2 = client.surface_store().composite_layers();
    assert_eq!(layers2.len(), 1);
    assert_eq!(layers2[0].color_space, "srgb");
}
