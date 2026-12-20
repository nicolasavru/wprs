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

//! Asynchronous decode pipeline responsiveness, ordering, and teardown tests.

use std::env;
use std::fs;
use std::fs::File;
use std::fs::OpenOptions;
use std::io::Read;
use std::io::Seek;
use std::io::SeekFrom;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::process;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::shell::WaylandSurface;
use speshka::filtering;
use wayland_protocols::xdg::shell::server::xdg_wm_base::XdgWmBase as ServerXdgWmBase;
use wayland_server::Display;
use wayland_server::Resource;
use wayland_server::protocol::wl_compositor::WlCompositor as ServerWlCompositor;
use wayland_server::protocol::wl_data_device_manager::WlDataDeviceManager as ServerWlDataDeviceManager;
use wayland_server::protocol::wl_keyboard as server_keyboard;
use wayland_server::protocol::wl_seat::WlSeat as ServerWlSeat;
use wayland_server::protocol::wl_shm::WlShm as ServerWlShm;
use wayland_server::protocol::wl_subcompositor::WlSubcompositor as ServerWlSubcompositor;
use wprs_protocol::serialization::Capabilities;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::framing::CompressedTileStream;
use wprs_protocol::serialization::wayland;
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::CursorImage;
use wprs_protocol::serialization::wayland::CursorImageStatus;
use wprs_protocol::serialization::wayland::CursorShape;
use wprs_protocol::serialization::wayland::DataToTransfer;
use wprs_protocol::serialization::wayland::SelectionId;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::SelectionMessage;
use wprs_protocol::serialization::wayland::SurfaceEvent;
use wprs_protocol::serialization::wayland::SurfaceEventPayload;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::ClientDndHarness;
use super::DummyClientData;
use super::HostXdgReq;
use super::MockHostState;
use super::make_client_surface_state;
use crate::client::ClientOptions;
use crate::client::WprsClientState;

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsc_async_decode_calloop_responsiveness_during_slow_wan_frame() {
    use std::time::Instant;

    use calloop::EventLoop;
    use calloop::channel as calloop_channel;
    use calloop::timer::TimeoutAction;
    use calloop::timer::Timer;
    use smithay_client_toolkit::reexports::calloop_wayland_source::WaylandSource;
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;
    use wprs_protocol::serialization::wayland::KeyInner;
    use wprs_protocol::serialization::wayland::KeyState;
    use wprs_protocol::serialization::wayland::KeyboardEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;

    use crate::client::HeartbeatTickAction;

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        event_queue,
        mut event_loop,
        mut client,
        rx: events_rx,
        ..
    } = ClientDndHarness::new();
    host.hold_committed_buffers = true;

    let drain_events = || -> Vec<Event> {
        let mut out = Vec::new();
        while let Ok(msg) = events_rx.try_recv() {
            if let SendType::Object(ev) = msg {
                out.push(ev);
            }
        }
        out
    };

    let (reader_tx, reader_rx) = calloop_channel::sync_channel::<(u64, RecvType<Request>)>(64);
    event_loop
        .handle()
        .insert_source(reader_rx, |event, _, state: &mut WprsClientState| {
            if let calloop_channel::Event::Msg((_, msg)) = event {
                state.handle_request(msg);
            }
        })
        .unwrap();
    let decode_results = client.take_decode_result_channel().unwrap();
    event_loop
        .handle()
        .insert_source(decode_results, |event, _, state: &mut WprsClientState| {
            if let calloop_channel::Event::Msg(result) = event {
                state.handle_decode_result(result);
            }
        })
        .unwrap();
    event_loop
        .handle()
        .insert_source(
            Timer::from_duration(Duration::from_millis(15)),
            |_, _, state: &mut WprsClientState| match state
                .handle_heartbeat_tick(wprs_protocol::time::BootTime::now())
            {
                HeartbeatTickAction::Continue => {
                    TimeoutAction::ToDuration(Duration::from_millis(15))
                },
                HeartbeatTickAction::TimedOut => TimeoutAction::Drop,
            },
        )
        .unwrap();
    WaylandSource::new(conn, event_queue)
        .insert(event_loop.handle())
        .unwrap();

    let pump = |event_loop: &mut EventLoop<WprsClientState>,
                client: &mut WprsClientState,
                display: &mut Display<MockHostState>,
                host: &mut MockHostState,
                wait: Duration| {
        event_loop.dispatch(Some(wait), client).unwrap();
        client.conn.flush().unwrap();
        display.dispatch_clients(host).unwrap();
        display.flush_clients().unwrap();
        event_loop.dispatch(Some(Duration::ZERO), client).unwrap();
        client.conn.flush().unwrap();
        display.dispatch_clients(host).unwrap();
        display.flush_clients().unwrap();
    };

    let client_id = ClientId(1);
    let sid = WlSurfaceId(901);
    let sid_rel = WlSurfaceId(902);
    let meta = BufferMetadata {
        width: 8,
        height: 8,
        stride: 32,
        format: BufferFormat::Xrgb8888,
    };
    let make_solid_stream = |surface: WlSurfaceId, seq: u64, px: [u8; 4]| {
        let (tx, rx) = crossbeam_channel::unbounded();
        let stream = CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: seq,
                client: client_id.0,
                surface: surface.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 8,
                    h: 8,
                }],
            },
            tiles: rx,
        };
        let tile = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid(px)),
        };
        (stream, tx, tile)
    };
    let make_commit = |surface: WlSurfaceId| {
        let mut st = make_client_surface_state(client_id, surface, None);
        st.buffer = Some(BufferAssignment::New(meta));
        RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(st)),
        }))
    };

    // 1. Commit initial frames on `sid` and `sid_rel` so we have mapped
    //    surfaces, held `wl_buffer`s (one on `sid_rel` to observe live
    //    `wl_buffer.release` during `sid`'s decode), a pending frame
    //    callback, pointer/keyboard focus, and a clipboard send pipe.
    let (stream0, tx0, tile0) = make_solid_stream(sid_rel, 100, [0x44, 0x55, 0x66, 0xFF]);
    tx0.send(Ok(tile0)).unwrap();
    drop(tx0);
    reader_tx.send((1, RecvType::RawBuffer(stream0))).unwrap();
    reader_tx.send((1, make_commit(sid_rel))).unwrap();

    let (stream1, tx1, tile1) = make_solid_stream(sid, 1, [0x11, 0x22, 0x33, 0xFF]);
    tx1.send(Ok(tile1)).unwrap();
    drop(tx1);
    reader_tx.send((1, RecvType::RawBuffer(stream1))).unwrap();
    reader_tx.send((1, make_commit(sid))).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while host.held_buffers.is_empty() || host.pending_frame_callbacks.len() < 2 {
        assert!(Instant::now() < deadline, "initial frames did not commit");
        pump(
            &mut event_loop,
            &mut client,
            &mut display,
            &mut host,
            Duration::from_millis(2),
        );
    }
    assert!(
        drain_events()
            .iter()
            .any(|ev| matches!(ev, Event::FrameAck { seq: 1, .. }))
    );
    assert!(
        !client
            .remote_display
            .clients
            .get(&client_id)
            .unwrap()
            .surfaces
            .get(&sid_rel)
            .unwrap()
            .buffer
            .as_ref()
            .unwrap()
            .active_buffer
            .is_released()
            || !host.held_buffers.is_empty(),
        "host must hold at least one committed buffer"
    );

    let host_surf = host.surfaces.last().unwrap().clone();
    let host_surf_id = host_surf.id().protocol_id();
    let host_ptr = host.pointer.clone().unwrap();
    let host_kbd = host.keyboard.clone().unwrap();
    let host_wm_base = host.xdg_wm_base.clone().unwrap();

    // Enter pointer & keyboard (with a real XKB keymap so SCTK forwards key
    // events) on `host_surf`, and establish a clipboard selection transfer.
    let xkb_ctx = xkbcommon::xkb::Context::new(xkbcommon::xkb::CONTEXT_NO_FLAGS);
    let keymap = xkbcommon::xkb::Keymap::new_from_names(
        &xkb_ctx,
        "",
        "",
        "us",
        "",
        None,
        xkbcommon::xkb::KEYMAP_COMPILE_NO_FLAGS,
    )
    .expect("compile us keymap");
    let mut keymap_bytes = keymap
        .get_as_string(xkbcommon::xkb::KEYMAP_FORMAT_TEXT_V1)
        .into_bytes();
    keymap_bytes.push(0);
    static NEXT_KEYMAP_SEQ: AtomicU64 = AtomicU64::new(1);
    let keymap_path = env::temp_dir().join(format!(
        "wprs-async-decode-keymap-{}-{}",
        process::id(),
        NEXT_KEYMAP_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    let mut keymap_file: File = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&keymap_path)
        .unwrap();
    let _ = fs::remove_file(&keymap_path);
    keymap_file.write_all(&keymap_bytes).unwrap();
    keymap_file.seek(SeekFrom::Start(0)).unwrap();
    host_kbd.keymap(
        server_keyboard::KeymapFormat::XkbV1,
        keymap_file.as_fd(),
        keymap_bytes.len() as u32,
    );
    host_ptr.enter(10, &host_surf, 4.0, 4.0);
    host_ptr.frame();
    host_kbd.enter(11, &host_surf, Vec::new());
    client.input.last_implicit_grab_serial = Some(12);
    reader_tx
        .send((
            1,
            RecvType::Object(Request::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id: SelectionId(1),
                serial: None,
                mime_types: vec!["text/plain".to_string()],
            })),
        ))
        .unwrap();
    for _ in 0..4 {
        pump(
            &mut event_loop,
            &mut client,
            &mut display,
            &mut host,
            Duration::from_millis(1),
        );
    }
    let host_source = host.last_source.clone().unwrap();
    let (clip_r, clip_w) = wprs_protocol::pipe_pump::create_cloexec_pipe().unwrap();
    host_source.send("text/plain".to_string(), clip_w.as_fd());
    drop(clip_w);
    let mut transfer_id = None;
    let deadline = Instant::now() + Duration::from_secs(10);
    while transfer_id.is_none() {
        assert!(
            Instant::now() < deadline,
            "did not observe send request transfer_id"
        );
        pump(
            &mut event_loop,
            &mut client,
            &mut display,
            &mut host,
            Duration::from_millis(2),
        );
        for ev in drain_events() {
            if let Event::Selection(SelectionMessage::Read {
                transfer_id: tid, ..
            }) = ev
            {
                transfer_id = Some(tid);
            }
        }
    }
    let transfer_id = transfer_id.unwrap();
    host.xdg_reqs.clear();
    host.pongs.clear();
    host.cursor_set_has_surface.clear();
    let _ = drain_events();

    // 2. Dispatch Frame 2 whose tile channel stays held open on this thread
    //    (simulating slow WAN tile delivery), followed by Commit(2).
    //    First re-commit `sid_rel` so its buffer is currently held by `host`
    //    and we can directly assert `is_released()` flips `false -> true`
    //    during `sid`'s decode.
    let (stream_rel2, tx_rel2, tile_rel2) =
        make_solid_stream(sid_rel, 101, [0x77, 0x88, 0x99, 0xFF]);
    tx_rel2.send(Ok(tile_rel2)).unwrap();
    drop(tx_rel2);
    for cb in host.pending_frame_callbacks.drain(..) {
        cb.done(50);
    }
    display.flush_clients().unwrap();
    reader_tx
        .send((1, RecvType::RawBuffer(stream_rel2)))
        .unwrap();
    reader_tx.send((1, make_commit(sid_rel))).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while client
        .remote_display
        .clients
        .get(&client_id)
        .unwrap()
        .surfaces
        .get(&sid_rel)
        .unwrap()
        .buffer
        .as_ref()
        .is_none_or(|b| b.active_buffer.is_released())
    {
        assert!(
            Instant::now() < deadline,
            "sid_rel buffer did not become active"
        );
        pump(
            &mut event_loop,
            &mut client,
            &mut display,
            &mut host,
            Duration::from_millis(2),
        );
    }
    // Re-commit `sid` with a pending frame callback too while keeping `sid_rel`'s
    // held buffer releaseable directly via `host.held_buffers`.
    let held_rel_buf = host.held_buffers.pop().unwrap();
    let (stream1b, tx1b, tile1b) = make_solid_stream(sid, 102, [0x11, 0x22, 0x33, 0xFF]);
    tx1b.send(Ok(tile1b)).unwrap();
    drop(tx1b);
    reader_tx.send((1, RecvType::RawBuffer(stream1b))).unwrap();
    reader_tx.send((1, make_commit(sid))).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while host.pending_frame_callbacks.len() < 2 {
        assert!(Instant::now() < deadline, "sid frame callback did not arm");
        pump(
            &mut event_loop,
            &mut client,
            &mut display,
            &mut host,
            Duration::from_millis(2),
        );
    }
    host.held_buffers.push(held_rel_buf);
    host.xdg_reqs.clear();
    let _ = drain_events();

    let (stream2, tx2, tile2) = make_solid_stream(sid, 2, [0xAA, 0xBB, 0xCC, 0xFF]);

    reader_tx.send((1, RecvType::RawBuffer(stream2))).unwrap();
    reader_tx.send((1, make_commit(sid))).unwrap();
    let in_flight_deadline = Instant::now() + Duration::from_secs(5);
    while !client.decode_pipeline.is_in_flight() {
        assert!(
            Instant::now() < in_flight_deadline,
            "Frame 2 must enter async decode off the main thread"
        );
        pump(
            &mut event_loop,
            &mut client,
            &mut display,
            &mut host,
            Duration::from_millis(2),
        );
    }
    assert!(
        client
            .remote_display
            .clients
            .get(&client_id)
            .unwrap()
            .surfaces
            .get(&sid)
            .unwrap()
            .decoding
    );

    // 3. While Frame 2 is blocked waiting for tiles, fire ALL non-blocked sources:
    //    (a) Host Wayland: xdg_wm_base.ping, wl_pointer.motion, wl_keyboard.key,
    //        wl_buffer.release, wl_surface.frame callback;
    //    (b) Heartbeat Timer tick;
    //    (c) Interleaved HeartbeatAck & CursorImage(Hidden | Named);
    //    (d) Chunked SelectionMessage::Data!
    host_wm_base.ping(0xCAFE);
    host_ptr.motion(100, 12.0, 24.0);
    host_ptr.frame();
    host_kbd.key(101, 100, 30, server_keyboard::KeyState::Pressed);
    for old_buf in host.held_buffers.drain(..) {
        old_buf.release();
    }
    for cb in host.pending_frame_callbacks.drain(..) {
        cb.done(100);
    }
    display.flush_clients().unwrap();

    let clip_reader = thread::spawn(move || {
        let mut got = Vec::new();
        File::from(clip_r).read_to_end(&mut got).unwrap();
        got
    });
    reader_tx
        .send((
            1,
            RecvType::Object(Request::CursorImage(CursorImage {
                serial: None,
                seq: 10,
                status: CursorImageStatus::Hidden,
            })),
        ))
        .unwrap();
    let named_cursor_during = CursorImage {
        serial: None,
        seq: 11,
        status: CursorImageStatus::Named(CursorShape::Default),
    };
    reader_tx
        .send((
            1,
            RecvType::Object(Request::CursorImage(named_cursor_during)),
        ))
        .unwrap();
    reader_tx
        .send((
            1,
            RecvType::Object(Request::Selection(SelectionMessage::Data {
                transfer_id,
                chunk: DataToTransfer::chunk(b"hello-".to_vec(), false),
            })),
        ))
        .unwrap();
    reader_tx
        .send((
            1,
            RecvType::Object(Request::Selection(SelectionMessage::Data {
                transfer_id,
                chunk: DataToTransfer::final_chunk(b"during-decode".to_vec()),
            })),
        ))
        .unwrap();

    let mut saw_pointer_motion = false;
    let mut saw_key_press = false;
    let mut saw_heartbeat = false;
    let mut sent_hb_ack = false;
    let mut saw_frame2_ack = false;

    // `tx2` stays held open on this thread so Frame 2 remains deterministically
    // blocked in decode until every responsive check below completes.
    let check_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < check_deadline {
        pump(
            &mut event_loop,
            &mut client,
            &mut display,
            &mut host,
            Duration::from_millis(5),
        );
        for ev in drain_events() {
            match ev {
                Event::PointerFrame(frames)
                    if frames
                        .iter()
                        .any(|p| matches!(p.kind, PointerEventKind::Motion { .. })) =>
                {
                    saw_pointer_motion = true;
                },
                Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
                    raw_code: 30,
                    state: KeyState::Pressed,
                    ..
                })) => {
                    saw_key_press = true;
                },
                Event::Heartbeat {
                    seq,
                    last_rtt_us: _,
                } => {
                    saw_heartbeat = true;
                    if !sent_hb_ack {
                        sent_hb_ack = true;
                        reader_tx
                            .send((
                                1,
                                RecvType::Object(Request::HeartbeatAck {
                                    seq,
                                    uplink_congested: false,
                                }),
                            ))
                            .unwrap();
                    }
                },
                Event::FrameAck { seq: 2, .. } => {
                    saw_frame2_ack = true;
                },
                _ => {},
            }
        }
        if !host.pongs.is_empty()
            && saw_pointer_motion
            && saw_key_press
            && saw_heartbeat
            && sent_hb_ack
            && client.heartbeat.oldest_unacked_sent_at.is_none()
            && !host.cursor_set_has_surface.is_empty()
            && client.input.current_cursor_image == Some(named_cursor_during)
            && client.pipe_pump.is_empty()
            && client
                .remote_display
                .clients
                .get(&client_id)
                .unwrap()
                .surfaces
                .get(&sid_rel)
                .unwrap()
                .buffer
                .as_ref()
                .unwrap()
                .active_buffer
                .is_released()
        {
            break;
        }
    }

    // Everything above MUST have dispatched while Frame 2 was STILL in flight!
    assert!(
        client.decode_pipeline.is_in_flight(),
        "all responsive checks must complete before slow WAN tiles finish"
    );
    assert!(
        client
            .remote_display
            .clients
            .get(&client_id)
            .unwrap()
            .surfaces
            .get(&sid_rel)
            .unwrap()
            .buffer
            .as_ref()
            .unwrap()
            .active_buffer
            .is_released(),
        "wl_buffer.release must transition active buffer to released during decode"
    );
    assert!(!saw_frame2_ack, "Frame 2 cannot ack before tiles arrive");
    assert_eq!(
        host.pongs,
        vec![0xCAFE],
        "xdg_wm_base.ping must receive pong during decode"
    );
    assert!(
        saw_pointer_motion,
        "wl_pointer motion must forward during decode"
    );
    assert!(saw_key_press, "wl_keyboard key must forward during decode");
    assert!(saw_heartbeat, "Heartbeat timer must tick during decode");
    assert!(
        client.heartbeat.oldest_unacked_sent_at.is_none(),
        "HeartbeatAck must clear pending heartbeat during decode"
    );
    assert!(
        host.cursor_set_has_surface.first() == Some(&false),
        "CursorImage(Hidden) must send set_cursor(None) during decode: {:?}",
        host.cursor_set_has_surface
    );
    assert_eq!(
        client.input.current_cursor_image,
        Some(named_cursor_during),
        "CursorImage(Named) must apply during decode"
    );
    assert_eq!(
        clip_reader.join().unwrap(),
        b"hello-during-decode",
        "chunked SelectionMessage::Data must complete during decode"
    );
    let surf_during = client
        .remote_display
        .clients
        .get(&client_id)
        .unwrap()
        .surfaces
        .get(&sid)
        .unwrap();
    assert!(
        surf_during.frame_callback_completed,
        "wl_surface.frame must mark frame_callback_completed during decode"
    );
    assert!(
        !host.xdg_reqs.iter().any(|r| matches!(
            r,
            HostXdgReq::SurfaceCommit { surface_id } if *surface_id == host_surf_id
        )),
        "wl_surface.frame must NOT emit a spurious bare commit while decoding: {:?}",
        host.xdg_reqs
    );

    // 4. Release Frame 2's tile -> decode finishes, FrameAck(2) fires,
    //    queued Commit(2) attaches & commits bit-exact pixels!
    tx2.send(Ok(tile2)).unwrap();
    drop(tx2);
    let finish_deadline = Instant::now() + Duration::from_secs(10);
    while client.decode_pipeline.is_in_flight() || host.held_buffers.is_empty() {
        assert!(
            Instant::now() < finish_deadline,
            "Frame 2 did not finish and commit"
        );
        pump(
            &mut event_loop,
            &mut client,
            &mut display,
            &mut host,
            Duration::from_millis(2),
        );
        for ev in drain_events() {
            if matches!(ev, Event::FrameAck { seq: 2, .. }) {
                saw_frame2_ack = true;
            }
        }
    }
    assert!(saw_frame2_ack, "Frame 2 must emit FrameAck once decoded");
    assert!(
        host.xdg_reqs.contains(&HostXdgReq::SurfaceAttach {
            surface_id: host_surf_id,
            has_buffer: true,
            x: 0,
            y: 0,
        }),
        "queued Commit(2) must attach Frame 2 once decoded: {:?}",
        host.xdg_reqs
    );
    assert!(
        host.xdg_reqs.contains(&HostXdgReq::SurfaceCommit {
            surface_id: host_surf_id,
        }),
        "queued Commit(2) must commit Frame 2 once decoded: {:?}",
        host.xdg_reqs
    );
    let bytes = client
        .copy_active_buffer_bytes_for_test(client_id, sid)
        .unwrap();
    let stride = filtering::padded_shm_stride(meta) as usize;
    for y in 0..8usize {
        for x in 0..8usize {
            let off = y * stride + x * 4;
            assert_eq!(&bytes[off..off + 4], &[0xAA, 0xBB, 0xCC, 0xFF]);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_async_decode_strict_ordering_subsurfaces_and_tile_cache_lockstep() {
    use wprs_protocol::serialization::framing::CacheHitRef;
    use wprs_protocol::serialization::framing::CacheHitRegion;
    use wprs_protocol::serialization::framing::CachePut;
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    h.host.hold_committed_buffers = true;
    let client_id = ClientId(2);
    let parent_id = WlSurfaceId(910);
    let child_id = WlSurfaceId(911);
    let meta = BufferMetadata {
        width: 256,
        height: 256,
        stride: 256 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let full_rect = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };
    let sp = |id, x, y| wayland::SubsurfacePosition {
        id,
        position: (x, y).into(),
    };

    // 1. Pipelined `RawBuffer(1) -> Commit(1) -> RawBuffer(2) -> Commit(2)`
    //    on the same surface while Frame 1 is paused on `tx1`: Frame 1 puts
    //    slot 7 and Frame 2 hits slot 7 via `CacheHit` -> exact wire commit
    //    order and `ClientTileCache` lockstep!
    let (tx1, rx1) = crossbeam_channel::unbounded();
    let (tx2, rx2) = crossbeam_channel::unbounded();
    tx2.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 7,
            region: CacheHitRegion::Full,
        }),
    }))
    .unwrap();
    drop(tx2);

    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: client_id.0,
                surface: parent_id.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![full_rect],
            },
            tiles: rx1,
        }));
    let mut commit1 = make_client_surface_state(client_id, parent_id, None);
    commit1.buffer = Some(BufferAssignment::New(meta));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: parent_id,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(commit1)),
        })));
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 2,
                client: client_id.0,
                surface: parent_id.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![full_rect],
            },
            tiles: rx2,
        }));
    let mut commit2 = make_client_surface_state(client_id, parent_id, None);
    commit2.buffer = Some(BufferAssignment::New(meta));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: parent_id,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(commit2)),
        })));

    assert!(h.client.decode_pipeline.is_in_flight());
    assert_eq!(h.client.decode_pipeline.pending_ordered_len(), 3);
    assert!(h.drain_events().is_empty());

    // Release Frame 1 -> drains Commit(1), dispatches Frame 2 (which hits
    // slot 7 populated by Frame 1!), then drains Commit(2).
    tx1.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(7)),
        payload: TilePayload::Leaf(LeafPayload::Solid([0x12, 0x34, 0x56, 0xFF])),
    }))
    .unwrap();
    drop(tx1);
    h.client.drain_pending_decode();
    h.sync();
    h.fire_frame_callbacks();

    let events = h.drain_events();
    assert!(
        matches!(
            events.as_slice(),
            [
                Event::FrameAck {
                    seq: 1,
                    queue_depth: 1,
                    ..
                },
                Event::FrameAck {
                    seq: 2,
                    queue_depth: 0,
                    ..
                }
            ]
        ),
        "unexpected FrameAck events: {events:?}"
    );
    let bytes = h
        .client
        .copy_active_buffer_bytes_for_test(client_id, parent_id)
        .unwrap();
    assert_eq!(&bytes[0..4], &[0x12, 0x34, 0x56, 0xFF]);

    // 2. Parent + synchronized subsurface ordering:
    //    `RawBuffer(child, 3) -> Commit(child, sync) -> RawBuffer(parent, 4) -> Commit(parent)`
    //    all queued while child decode is paused; once child finishes, host MUST
    //    receive child attach+commit STRICTLY BEFORE parent attach+commit!
    let mut init_parent = make_client_surface_state(client_id, parent_id, None);
    init_parent.z_ordered_children = vec![sp(parent_id, 0, 0), sp(child_id, 10, 20)];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: parent_id,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(init_parent)),
        })));
    h.sync();
    h.fire_frame_callbacks();
    h.host.xdg_reqs.clear();
    let _ = h.drain_events();

    let (tx_sub, rx_sub) = crossbeam_channel::unbounded();
    let (tx_par, rx_par) = crossbeam_channel::unbounded();
    tx_par
        .send(Ok(CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([0x55, 0x66, 0x77, 0xFF])),
        }))
        .unwrap();
    drop(tx_par);

    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 3,
                client: client_id.0,
                surface: child_id.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![full_rect],
            },
            tiles: rx_sub,
        }));
    let mut child_commit = make_client_surface_state(
        client_id,
        child_id,
        Some(wayland::Role::SubSurface(wayland::SubSurfaceState {
            parent: parent_id,
            location: (10, 20).into(),
            sync: true,
        })),
    );
    child_commit.buffer = Some(BufferAssignment::New(meta));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: child_id,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(child_commit)),
        })));
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 4,
                client: client_id.0,
                surface: parent_id.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![full_rect],
            },
            tiles: rx_par,
        }));
    let mut parent_commit = make_client_surface_state(client_id, parent_id, None);
    parent_commit.z_ordered_children = vec![sp(parent_id, 0, 0), sp(child_id, 10, 20)];
    parent_commit.buffer = Some(BufferAssignment::New(meta));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: parent_id,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(parent_commit)),
        })));

    tx_sub
        .send(Ok(CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([0x99, 0x88, 0x77, 0xFF])),
        }))
        .unwrap();
    drop(tx_sub);
    h.client.drain_pending_decode();
    h.sync();

    let events = h.drain_events();
    assert!(
        matches!(
            events.as_slice(),
            [
                Event::FrameAck { seq: 3, .. },
                Event::FrameAck { seq: 4, .. }
            ]
        ),
        "unexpected FrameAck events: {events:?}"
    );
    let child_proto = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&child_id)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let parent_proto = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&parent_id)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let child_commit_pos = h
        .host
        .xdg_reqs
        .iter()
        .position(|r| {
            *r == HostXdgReq::SurfaceCommit {
                surface_id: child_proto,
            }
        })
        .expect("child subsurface commit must be sent");
    let parent_commit_pos = h
        .host
        .xdg_reqs
        .iter()
        .position(|r| {
            *r == HostXdgReq::SurfaceCommit {
                surface_id: parent_proto,
            }
        })
        .expect("parent commit must be sent");
    assert!(
        child_commit_pos < parent_commit_pos,
        "sync subsurface commit must precede parent commit: {:?}",
        h.host.xdg_reqs
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_async_decode_cursor_seq_error_resync_capabilities_and_teardown() {
    use wprs_protocol::serialization::framing::CacheHitRef;
    use wprs_protocol::serialization::framing::CacheHitRegion;
    use wprs_protocol::serialization::framing::CachePut;
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    let client_id = ClientId(5);
    let sid_main = WlSurfaceId(920);
    let sid_cursor = WlSurfaceId(921);
    let _cursor_host = h.create_remote_surface(5, 921);
    let meta = BufferMetadata {
        width: 256,
        height: 256,
        stride: 256 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let full_rect = TileRect {
        x: 0,
        y: 0,
        w: 256,
        h: 256,
    };

    // 1. Cursor seq monotonicity across async queue:
    //    `RawBuffer(1)` is in flight -> `CursorImage(Surface, seq=1)` queues
    //    behind it -> `CursorImage(Named, seq=2)` bypasses immediately ->
    //    when Frame 1 completes, stale `Surface(1)` must NOT clobber `Named(2)`!
    let (tx1, rx1) = crossbeam_channel::unbounded();
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: client_id.0,
                surface: sid_main.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![full_rect],
            },
            tiles: rx1,
        }));
    let stale_surface_cursor = CursorImage {
        serial: None,
        seq: 1,
        status: CursorImageStatus::Surface {
            client_surface: ClientSurface {
                client: client_id,
                surface: sid_cursor,
            },
            hotspot: (1, 2).into(),
        },
    };
    let named_cursor = CursorImage {
        serial: None,
        seq: 2,
        status: CursorImageStatus::Named(CursorShape::Default),
    };
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(stale_surface_cursor)));
    assert_eq!(h.client.input.current_cursor_image, None);

    h.client
        .handle_request(RecvType::Object(Request::CursorImage(named_cursor)));
    assert_eq!(
        h.client.input.current_cursor_image,
        Some(named_cursor),
        "Named cursor must bypass in-flight decode immediately"
    );

    tx1.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([0x10, 0x20, 0x30, 0xFF])),
    }))
    .unwrap();
    drop(tx1);
    h.client.drain_pending_decode();
    assert!(matches!(
        h.drain_events().as_slice(),
        [Event::FrameAck { seq: 1, .. }]
    ));
    assert_eq!(
        h.client.input.current_cursor_image,
        Some(named_cursor),
        "queued stale Surface cursor must not clobber newer Named cursor"
    );

    // Newer Surface cursor (seq 3) queued behind a RawBuffer DOES apply once decoded.
    let newer_surface_cursor = CursorImage {
        serial: None,
        seq: 3,
        status: CursorImageStatus::Surface {
            client_surface: ClientSurface {
                client: client_id,
                surface: sid_cursor,
            },
            hotspot: (5, 6).into(),
        },
    };
    let (tx1b, rx1b) = crossbeam_channel::unbounded();
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 10,
                client: client_id.0,
                surface: sid_main.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![full_rect],
            },
            tiles: rx1b,
        }));
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(newer_surface_cursor)));
    assert_ne!(
        h.client.input.current_cursor_image,
        Some(newer_surface_cursor)
    );
    tx1b.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([0x15, 0x25, 0x35, 0xFF])),
    }))
    .unwrap();
    drop(tx1b);
    h.client.drain_pending_decode();
    assert!(matches!(
        h.drain_events().as_slice(),
        [Event::FrameAck { seq: 10, .. }]
    ));
    assert_eq!(
        h.client.input.current_cursor_image,
        Some(newer_surface_cursor),
        "newer queued Surface cursor must apply once decode finishes"
    );

    // 2. `RawBuffer(err) -> Commit(1) -> RawBuffer(2) -> Commit(2)`:
    //    incremental frame for unknown surface fails prepare, runs
    //    `decompress_cache_puts_only` (populating slot 42), emits
    //    `BufferResyncRequested` BEFORE `FrameAck(2)`, queued Commit(1)
    //    handles missing buffer cleanly, and Frame 2 hits slot 42 bit-exact!
    let sid_missing = WlSurfaceId(922);
    let sid_ok = WlSurfaceId(923);
    let (tx_err, rx_err) = crossbeam_channel::unbounded();
    let (tx_ok, rx_ok) = crossbeam_channel::unbounded();
    tx_ok
        .send(Ok(CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: 42,
                region: CacheHitRegion::Full,
            }),
        }))
        .unwrap();
    drop(tx_ok);

    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 2,
                client: client_id.0,
                surface: sid_missing.0,
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![full_rect],
            },
            tiles: rx_err,
        }));
    let mut missing_commit = make_client_surface_state(client_id, sid_missing, None);
    missing_commit.buffer = Some(BufferAssignment::New(meta));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_missing,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(missing_commit)),
        })));
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 3,
                client: client_id.0,
                surface: sid_ok.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![full_rect],
            },
            tiles: rx_ok,
        }));
    let mut ok_commit = make_client_surface_state(client_id, sid_ok, None);
    ok_commit.buffer = Some(BufferAssignment::New(meta));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_ok,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(ok_commit)),
        })));

    tx_err
        .send(Ok(CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut::small(42)),
            payload: TilePayload::Leaf(LeafPayload::Solid([0xDE, 0xAD, 0xBE, 0xFF])),
        }))
        .unwrap();
    drop(tx_err);
    h.client.drain_pending_decode();
    h.sync();

    let events = h.drain_events();
    let resync_pos = events
        .iter()
        .position(|e| {
            *e == Event::Surface(SurfaceEvent {
                surface_id: sid_missing,
                payload: SurfaceEventPayload::BufferResyncRequested,
            })
        })
        .expect("failed RawBuffer must emit BufferResyncRequested");
    let ack2_pos = events
        .iter()
        .position(|e| matches!(e, Event::FrameAck { seq: 2, .. }))
        .expect("failed RawBuffer must emit FrameAck(2)");
    let ack3_pos = events
        .iter()
        .position(|e| matches!(e, Event::FrameAck { seq: 3, .. }))
        .expect("subsequent RawBuffer must emit FrameAck(3)");
    assert!(
        resync_pos < ack2_pos,
        "resync must precede FrameAck(2): {events:?}"
    );
    assert!(
        ack2_pos < ack3_pos,
        "FrameAck order must be preserved: {events:?}"
    );

    let ok_bytes = h
        .client
        .copy_active_buffer_bytes_for_test(client_id, sid_ok)
        .unwrap();
    assert_eq!(&ok_bytes[0..4], &[0xDE, 0xAD, 0xBE, 0xFF]);

    // 3. `RawBuffer(4) -> Capabilities`: clears tile cache strictly AFTER
    //    Frame 4 completes (not concurrently!).
    let (tx_cap, rx_cap) = crossbeam_channel::unbounded();
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 4,
                client: client_id.0,
                surface: sid_ok.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![full_rect],
            },
            tiles: rx_cap,
        }));
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: true,
            ..Capabilities::default()
        })));
    assert_eq!(
        h.client.capabilities.get(Duration::ZERO),
        None,
        "Capabilities must queue behind in-flight decode"
    );
    tx_cap
        .send(Ok(CompressedTile {
            tile_idx: 0,
            cache_put: Some(CachePut::small(43)),
            payload: TilePayload::Leaf(LeafPayload::Solid([0x01, 0x02, 0x03, 0xFF])),
        }))
        .unwrap();
    drop(tx_cap);
    h.client.drain_pending_decode();
    assert!(matches!(
        h.drain_events().as_slice(),
        [Event::FrameAck { seq: 4, .. }]
    ));
    assert_eq!(
        h.client.capabilities.get(Duration::ZERO),
        Some(Capabilities {
            xwayland: true,
            ..Capabilities::default()
        })
    );
    assert_eq!(
        h.client
            .with_tile_cache_for_test(|tc| (tc.occupied_slots(), tc.used_bytes())),
        (0, 0),
        "Capabilities must clear tile cache after Frame 4 finishes"
    );

    // 4. `RawBuffer(5) -> Surface(Destroyed)` waits for Frame 5 before teardown.
    let (tx_dest, rx_dest) = crossbeam_channel::unbounded();
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 5,
                client: client_id.0,
                surface: sid_ok.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![full_rect],
            },
            tiles: rx_dest,
        }));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_ok,
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    assert!(
        h.client
            .remote_display
            .clients
            .get(&client_id)
            .unwrap()
            .surfaces
            .contains_key(&sid_ok),
        "Surface(Destroyed) must wait for in-flight decode"
    );
    tx_dest
        .send(Ok(CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([0x04, 0x05, 0x06, 0xFF])),
        }))
        .unwrap();
    drop(tx_dest);
    h.client.drain_pending_decode();
    assert!(matches!(
        h.drain_events().as_slice(),
        [Event::FrameAck { seq: 5, .. }]
    ));
    assert!(
        !h.client
            .remote_display
            .clients
            .get(&client_id)
            .unwrap()
            .surfaces
            .contains_key(&sid_ok)
    );
    assert!(
        h.client
            .object_bimap
            .get_by_left(&ClientSurface {
                client: client_id,
                surface: sid_ok,
            })
            .is_none()
    );

    // 5. `RawBuffer(6) -> ClientDisconnected` waits for Frame 6 before tearing down client.
    let (tx_disc, rx_disc) = crossbeam_channel::unbounded();
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 6,
                client: client_id.0,
                surface: sid_main.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![full_rect],
            },
            tiles: rx_disc,
        }));
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(client_id)));
    assert!(
        h.client.remote_display.clients.contains_key(&client_id),
        "ClientDisconnected must wait for in-flight decode"
    );
    tx_disc
        .send(Ok(CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([0x07, 0x08, 0x09, 0xFF])),
        }))
        .unwrap();
    drop(tx_disc);
    h.client.drain_pending_decode();
    assert!(matches!(
        h.drain_events().as_slice(),
        [Event::FrameAck { seq: 6, .. }]
    ));
    assert!(!h.client.remote_display.clients.contains_key(&client_id));
    assert!(
        h.client
            .object_bimap
            .left_values()
            .all(|cs| cs.client != client_id)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_drop_wprs_client_state_mid_decode_unblocks_stalled_socket() {
    let sock_path =
        std::env::temp_dir().join(format!("wprs_drop_mid_decode_{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&sock_path);

    let mut server =
        wprs_protocol::serialization::Serializer::<Request, Event>::new_server(&sock_path).unwrap();
    let server_rx = server.reader().unwrap();
    let mut client_ser =
        wprs_protocol::serialization::Serializer::<Event, Request>::new_client(&sock_path).unwrap();
    let client_rx = client_ser.reader().unwrap();

    // Activate server connection.
    let (conn_id, msg) = server_rx.recv().unwrap();
    assert!(matches!(msg, RecvType::Connected(_)));
    assert!(server.activate_connection(conn_id));

    // Build a minimal host Wayland display + WprsClientState bound to `client_ser`.
    let mut display: Display<MockHostState> = Display::new().unwrap();
    let mut dh = display.handle();
    dh.create_global::<MockHostState, ServerWlShm, _>(1, ());
    dh.create_global::<MockHostState, ServerWlCompositor, _>(5, ());
    dh.create_global::<MockHostState, ServerWlSubcompositor, _>(1, ());
    dh.create_global::<MockHostState, ServerXdgWmBase, _>(5, ());
    dh.create_global::<MockHostState, ServerWlDataDeviceManager, _>(3, ());
    dh.create_global::<MockHostState, ServerWlSeat, _>(7, ());

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    let server_client = dh
        .insert_client(server_sock, Arc::new(DummyClientData))
        .unwrap();
    let mut host = MockHostState {
        client: Some(server_client),
        ..Default::default()
    };
    let conn = Connection::from_socket(client_sock).unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    let bg = thread::spawn(move || {
        while !done_bg.load(Ordering::Acquire) {
            display.dispatch_clients(&mut host).unwrap();
            display.flush_clients().unwrap();
            thread::sleep(Duration::from_millis(1));
        }
        display.dispatch_clients(&mut host).unwrap();
        display.flush_clients().unwrap();
        (display, host)
    });
    let (globals, event_queue) = registry_queue_init::<WprsClientState>(&conn).unwrap();
    done.store(true, Ordering::Release);
    let (_display, _host) = bg.join().unwrap();

    let event_loop: calloop::EventLoop<WprsClientState> = calloop::EventLoop::try_new().unwrap();
    let mut client = WprsClientState::new(
        event_queue.handle(),
        globals,
        conn,
        client_ser,
        event_loop.handle(),
        ClientOptions::default(),
    )
    .unwrap();
    let _decode_results = client.take_decode_result_channel().unwrap();

    // Start streaming a 1-tile RawBuffer from the server and hold `tiles_tx`
    // open so `read_loop` stays blocked waiting for tile 0 while
    // `"wprsc-decode"` is blocked on `tiles_rx.recv()`.
    let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
    server.writer().send(SendType::RawBuffer(
        wprs_protocol::serialization::framing::StreamingCompressedTiles {
            header: wprs_protocol::serialization::framing::RawBufferHeader {
                frame_seq: 1,
                client: 7,
                surface: 70,
                metadata: wayland::BufferMetadata {
                    width: 16,
                    height: 16,
                    stride: 64,
                    format: wayland::BufferFormat::Xrgb8888,
                },
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![wprs_protocol::serialization::framing::TileRect {
                    x: 0,
                    y: 0,
                    w: 16,
                    h: 16,
                }],
            },
            tiles: tiles_rx,
        },
    ));

    let (_, raw_msg) = client_rx.recv().unwrap();
    assert!(matches!(raw_msg, RecvType::RawBuffer(_)));
    client.handle_request(raw_msg);
    assert!(client.decode_pipeline.is_in_flight());

    // Dropping `client` while `tiles_tx` and `server` remain alive must
    // shut down the active UnixStream and join `"wprsc-decode"` promptly
    // rather than hanging forever.
    let (dropped_tx, dropped_rx) = crossbeam_channel::bounded(1);
    let watchdog = thread::spawn(move || {
        let hung = dropped_rx.recv_timeout(Duration::from_secs(10)).is_err();
        drop(tiles_tx);
        drop(server);
        hung
    });
    drop(client);
    let _ = dropped_tx.send(());
    assert!(
        !watchdog.join().unwrap(),
        "WprsClientState::drop hung while RawBuffer decode was stalled on open socket",
    );
    let _ = std::fs::remove_file(&sock_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_drop_wprs_client_state_drops_queued_raw_buffer_before_joining_worker() {
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    let client_id = ClientId(9);
    let surface_id = WlSurfaceId(90);
    let meta = BufferMetadata {
        width: 16,
        height: 16,
        stride: 64,
        format: BufferFormat::Xrgb8888,
    };
    let make_header = |frame_seq| RawBufferHeader {
        frame_seq,
        client: client_id.0,
        surface: surface_id.0,
        metadata: meta,
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        }],
    };

    // Frame 1 stays blocked inside `"wprsc-decode"` on `rx1`; Frame 2 queues
    // inside `DecodePipeline::pending_ordered_requests` holding `rx2`.
    let (tx1, rx1) = crossbeam_channel::unbounded();
    let (tx2, rx2) = crossbeam_channel::bounded(0);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: make_header(1),
            tiles: rx1,
        }));
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: make_header(2),
            tiles: rx2,
        }));
    assert!(h.client.decode_pipeline.is_in_flight());
    assert_eq!(h.client.decode_pipeline.pending_ordered_len(), 1);

    // Only release Frame 1 AFTER `rx2` is dropped. If `DecodePipeline::drop`
    // tried to join `"wprsc-decode"` before clearing `pending_ordered_requests`,
    // `tx2.send_timeout` would time out after 10 s, drop `tx1` to unblock
    // `drop(client)`, and fail the assertion below.
    let unblock_thread = thread::spawn(move || {
        let res = tx2.send_timeout(
            Err(anyhow::anyhow!("expected drop disconnect")),
            Duration::from_secs(10),
        );
        drop(tx1);
        assert!(
            matches!(
                res,
                Err(crossbeam_channel::SendTimeoutError::Disconnected(_))
            ),
            "queued RawBuffer receiver must drop before worker join: {res:?}",
        );
    });

    drop(h.client);
    unblock_thread.join().unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_is_immediate_request_bypasses_decode_hol_safely() {
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;
    use wprs_protocol::serialization::wayland::TextInputCommitAction;
    use wprs_protocol::serialization::wayland::TextInputId;
    use wprs_protocol::serialization::wayland::TextInputRequest;
    use wprs_protocol::serialization::xdg_shell::Move;
    use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
    use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;

    let mut h = ClientDndHarness::new();
    let client_id = ClientId(10);
    let win_id = WlSurfaceId(100);
    let cursor_id = WlSurfaceId(101);
    let win_cs = ClientSurface {
        client: client_id,
        surface: win_id,
    };
    let cursor_cs = ClientSurface {
        client: client_id,
        surface: cursor_id,
    };
    let _win = h.create_remote_surface(10, 100);
    let _cursor = h.create_remote_surface(10, 101);

    // Block decode pipeline on `win_id`.
    let meta = BufferMetadata {
        width: 16,
        height: 16,
        stride: 64,
        format: BufferFormat::Xrgb8888,
    };
    let (tx1, rx1) = crossbeam_channel::unbounded();
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: client_id.0,
                surface: win_id.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 16,
                    h: 16,
                }],
            },
            tiles: rx1,
        }));
    assert!(h.client.decode_pipeline.is_in_flight());

    let cursor_req = RecvType::Object(Request::CursorImage(CursorImage {
        serial: None,
        seq: 1,
        status: CursorImageStatus::Surface {
            client_surface: cursor_cs,
            hotspot: (0, 0).into(),
        },
    }));
    // Unbuffered cursor cannot bypass; buffered idle cursor bypasses immediately.
    assert!(!h.client.is_immediate_request(&cursor_req));
    h.client
        .remote_display
        .clients
        .get_mut(&client_id)
        .unwrap()
        .surfaces
        .get_mut(&cursor_id)
        .unwrap()
        .has_committed_buffer = true;
    assert!(h.client.is_immediate_request(&cursor_req));

    // Unconfigured surface cannot bypass Toplevel::Move; TextInput::Commit bypasses
    // until a pending TextInput or Surface::Destroyed is queued ahead of it.
    let move_req = RecvType::Object(Request::Toplevel(ToplevelRequest {
        surface: win_cs,
        payload: ToplevelRequestPayload::Move(Move { serial: 7 }),
    }));
    assert!(!h.client.is_immediate_request(&move_req));

    let ti_commit = RecvType::Object(Request::TextInput(TextInputRequest::Commit {
        id: TextInputId(1),
        surface: win_cs,
        commit_serial: 1,
        action: TextInputCommitAction::Disable,
    }));
    assert!(h.client.is_immediate_request(&ti_commit));

    let ti_deactivate = RecvType::Object(Request::TextInput(TextInputRequest::Deactivate {
        id: TextInputId(1),
    }));
    assert!(h.client.is_immediate_request(&ti_deactivate));

    // Queueing `Surface::Destroyed` for `cursor_cs` and `win_cs` blocks bypass.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cursor_cs,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    assert!(!h.client.is_immediate_request(&cursor_req));

    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: win_cs,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    assert!(!h.client.is_immediate_request(&ti_commit));
    assert!(h.client.is_immediate_request(&ti_deactivate));

    // `PointerConstraint` and `PointerWarp` on a live non-pending-destroyed
    // surface bypass decode HoL, and stay queued once a matching constraint ID
    // or surface destroy is pending ahead of them.
    let _other = h.create_remote_surface(10, 102);
    let other_cs = ClientSurface {
        client: client_id,
        surface: WlSurfaceId(102),
    };
    let pc_id = wprs_protocol::serialization::wayland::PointerConstraintId(42);
    let pc_create = RecvType::Object(Request::PointerConstraint(
        wprs_protocol::serialization::wayland::PointerConstraintRequest::Create {
            id: pc_id,
            surface: other_cs,
            kind: wprs_protocol::serialization::wayland::PointerConstraintKind::Locked,
            lifetime: wprs_protocol::serialization::wayland::PointerConstraintLifetime::Oneshot,
            region: None,
        },
    ));
    let warp_other = RecvType::Object(Request::PointerWarp(
        wprs_protocol::serialization::wayland::PointerWarpRequest {
            surface: other_cs,
            position: (4.0, 5.0).into(),
            serial: 9,
        },
    ));
    let warp_win = RecvType::Object(Request::PointerWarp(
        wprs_protocol::serialization::wayland::PointerWarpRequest {
            surface: win_cs,
            position: (1.0, 2.0).into(),
            serial: 9,
        },
    ));
    assert!(h.client.is_immediate_request(&pc_create));
    assert!(h.client.is_immediate_request(&warp_other));
    assert!(!h.client.is_immediate_request(&warp_win));

    drop(tx1);
    drop(h.client);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_f1_commit_decoupled_from_frame_callback_and_single_frame_in_flight() {
    let mut h = ClientDndHarness::new();
    let cid = ClientId(11);
    let sid = WlSurfaceId(110);
    let cs = ClientSurface {
        client: cid,
        surface: sid,
    };
    let _host_surf = h.create_remote_surface(11, 110);

    let send_spb = |h: &mut ClientDndHarness, r: u32| {
        let mut st = make_client_surface_state(cid, sid, None);
        st.buffer = Some(
            wprs_protocol::serialization::wayland::BufferAssignment::SinglePixel(
                wprs_protocol::serialization::wayland::SinglePixelBuffer {
                    r,
                    g: 0,
                    b: 0,
                    a: u32::MAX,
                },
            ),
        );
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: cs,
                payload: SurfaceRequestPayload::Commit(Box::new(st)),
            })));
        h.sync();
    };

    send_spb(&mut h, 1);
    let commits_after_1 = h.host.xdg_reqs.len();
    let surf = h
        .client
        .remote_display
        .clients
        .get(&cid)
        .unwrap()
        .surfaces
        .get(&sid)
        .unwrap();
    assert!(!surf.frame_callback_completed);

    // Second commit while `frame_callback_completed == false` MUST still publish
    // immediately instead of stalling behind the pending `wl_surface.frame`.
    send_spb(&mut h, 2);
    assert!(
        h.host.xdg_reqs.len() > commits_after_1,
        "Expected second commit to publish while frame_callback_completed == false"
    );
}

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_f7_corrupt_av1_emits_pli_without_clearing_buffer_or_tile_cache() {
    use wprs_protocol::serialization::VideoCodec;
    use wprs_protocol::serialization::VideoColorSpace;
    use wprs_protocol::serialization::VideoFrame;
    use wprs_protocol::serialization::framing::CachePut;
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    let cid = ClientId(12);
    let sid = WlSurfaceId(120);
    let _host_surf = h.create_remote_surface(12, 120);
    let meta = BufferMetadata {
        width: 128,
        height: 128,
        stride: 128 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let (tx, rx) = crossbeam_channel::unbounded();
    tx.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(7)),
        payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 0xFF])),
    }))
    .unwrap();
    drop(tx);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: cid.0,
                surface: sid.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 128,
                    h: 128,
                }],
            },
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    let _ = h.drain_events();
    let occupied_before = h.client.with_tile_cache_for_test(|tc| tc.occupied_slots());
    assert!(occupied_before > 0);
    assert!(
        h.client
            .remote_display
            .clients
            .get(&cid)
            .unwrap()
            .surfaces
            .get(&sid)
            .unwrap()
            .buffer
            .is_some()
    );

    // Send corrupt AV1 payload: must emit `VideoKeyframeRequested` (PLI) before
    // `FrameAck`, preserve the existing `RemoteBuffer`, and keep `ClientTileCache`.
    h.client.handle_request(RecvType::VideoFrame(VideoFrame {
        frame_seq: 2,
        client: cid,
        surface: sid,
        metadata: meta,
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x: 0,
        dst_y: 0,
        dst_width: 128,
        dst_height: 128,
        encoded_width: 128,
        encoded_height: 128,
        is_keyframe: true,
        capture_ts_us: 0,
        payload: vec![0xFF, 0xFF, 0x00, 0xDE, 0xAD],
    }));
    h.client.drain_pending_decode();
    let events = h.drain_events();
    assert!(
        matches!(
            events.as_slice(),
            [
                Event::Surface(SurfaceEvent {
                    surface_id,
                    payload: SurfaceEventPayload::VideoKeyframeRequested,
                }),
                Event::FrameAck { seq: 2, .. },
            ] if *surface_id == sid
        ),
        "Expected VideoKeyframeRequested before FrameAck, got {events:?}"
    );
    assert_eq!(
        h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
        occupied_before
    );
    assert!(
        h.client
            .remote_display
            .clients
            .get(&cid)
            .unwrap()
            .surfaces
            .get(&sid)
            .unwrap()
            .buffer
            .is_some()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pending_ordered_requests_overflow_disconnects_transport() {
    use wprs_protocol::serialization::DisconnectReason;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    use crate::client::decode_worker::MAX_PENDING_ORDERED_FRAMES;

    let mut h = ClientDndHarness::new();
    let client_id = ClientId(42);
    let surface_id = WlSurfaceId(9);
    let _surf = h.create_remote_surface(client_id.0, surface_id.0);

    let make_header = |frame_seq| RawBufferHeader {
        frame_seq,
        client: client_id.0,
        surface: surface_id.0,
        metadata: BufferMetadata {
            width: 16,
            height: 16,
            stride: 64,
            format: BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        }],
    };

    // Pin `"wprsc-decode"` on Frame 0 so subsequent frames queue behind it.
    let (tx0, rx0) = crossbeam_channel::bounded(1);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: make_header(1),
            tiles: rx0,
        }));
    assert!(h.client.decode_pipeline.is_in_flight());

    let mut held_txs = Vec::new();
    for seq in 2..=(MAX_PENDING_ORDERED_FRAMES as u64 + 1) {
        let (tx, rx) = crossbeam_channel::bounded(1);
        held_txs.push(tx);
        h.client
            .handle_request(RecvType::RawBuffer(CompressedTileStream {
                header: make_header(seq),
                tiles: rx,
            }));
    }
    assert!(!h.client.transport_closed);
    assert_eq!(
        h.client.decode_pipeline.pending_ordered_len(),
        MAX_PENDING_ORDERED_FRAMES
    );

    // `(MAX_PENDING_ORDERED_FRAMES + 1)`th queued frame overflows and
    // disconnects cleanly, clearing the queue.
    let (tx_over, rx_over) = crossbeam_channel::bounded(1);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: make_header(MAX_PENDING_ORDERED_FRAMES as u64 + 2),
            tiles: rx_over,
        }));
    assert!(h.client.transport_closed);
    assert!(matches!(
        h.client.last_disconnect_reason,
        Some(DisconnectReason::TransportError(_))
    ));
    assert_eq!(h.client.decode_pipeline.pending_ordered_len(), 0);
    drop((tx0, tx_over, held_txs));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_client_sinks_reject_invalid_viewport_and_nul_strings() {
    use wprs_protocol::serialization::geometry::Point;
    use wprs_protocol::serialization::geometry::Rectangle;
    use wprs_protocol::serialization::geometry::Size;
    use wprs_protocol::serialization::wayland::DataDestinationRequest;
    use wprs_protocol::serialization::wayland::DataRequest;
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::wayland::SurfaceState;
    use wprs_protocol::serialization::wayland::TransferId;
    use wprs_protocol::serialization::wayland::ViewportState;
    use wprs_protocol::serialization::xdg_shell::XdgToplevelState;

    let mut h = ClientDndHarness::new();
    let cid = ClientId(7);
    let sid = WlSurfaceId(11);
    let cs = ClientSurface {
        client: cid,
        surface: sid,
    };

    // Initial toplevel commit with valid title & app_id.
    let mut init_state = SurfaceState::new(cid, sid, None);
    init_state.role = Some(Role::XdgToplevel(XdgToplevelState {
        title: Some("Clean Title".to_string()),
        app_id: Some("clean.app".to_string()),
        ..XdgToplevelState::default()
    }));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs,
            payload: SurfaceRequestPayload::Commit(Box::new(init_state)),
        })));
    h.sync();

    // Commit carrying interior NUL title/app_id and NaN/negative viewport
    // must be ignored cleanly without panicking in Wayland marshallers.
    let mut bad_state = SurfaceState::new(cid, sid, None);
    bad_state.role = Some(Role::XdgToplevel(XdgToplevelState {
        title: Some("bad\0title".to_string()),
        app_id: Some("bad\0app".to_string()),
        ..XdgToplevelState::default()
    }));
    bad_state.viewport_state = Some(ViewportState {
        src: Some(Rectangle {
            loc: Point {
                x: f64::NAN,
                y: 0.0,
            },
            size: Size { w: 10.0, h: 10.0 },
        }),
        dst: None,
    });
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs,
            payload: SurfaceRequestPayload::Commit(Box::new(bad_state)),
        })));
    h.sync();

    // NUL MIME types on DnDAcceptMimeType / DnDRequestDataTransfer must not panic.
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType {
            offer_id: 1,
            mime_type: Some("text/\0plain".to_string()),
        }),
    )));
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDRequestDataTransfer {
            offer_id: 1,
            mime_type: "text/\0plain".to_string(),
            transfer_id: TransferId(99),
        }),
    )));
    h.sync();
}

#[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
#[test]
#[cfg_attr(miri, ignore)]
fn test_sm2_hw_decode_disabled_emits_update_video_decode_codecs_and_persists_flag() {
    use crate::client::decode_worker::DecodeError;
    use crate::client::decode_worker::DecodeResult;
    use crate::client::decode_worker::TileCacheDecodeOutcome;

    let mut h = ClientDndHarness::new();
    let _ = h.drain_events();
    let cid = ClientId(3);
    let sid = WlSurfaceId(9);
    let session_gen = h.client.decode_pipeline.session_gen();
    h.client.decode_pipeline.mark_in_flight_for_test();

    h.client.handle_decode_result(DecodeResult {
        session_gen,
        client_id: cid,
        surface_id: sid,
        frame_seq: 1,
        decode_us: 100,
        client_recv_us: 1000,
        outcome: Err(DecodeError::VideoKeyframe {
            err: anyhow::anyhow!("simulated Vulkan Video runtime poison"),
            restored_buffer: None,
        }),
        cache_outcome: TileCacheDecodeOutcome::Unchanged,
        evicted_video: false,
        hw_decode_disabled: true,
    });

    assert!(h.client.hw_video_decode_runtime_disabled);
    assert!(!h.client.decode_pipeline.has_hw_video_decode());
    let events = h.drain_events();
    assert!(
        events.iter().any(|ev| matches!(
            ev,
            Event::UpdateVideoDecodeCodecs(codecs)
                if *codecs == crate::video::supported_video_codecs()
        )),
        "expected Event::UpdateVideoDecodeCodecs with software fallback codecs, got {events:?}"
    );
}
