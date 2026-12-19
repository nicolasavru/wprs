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

use std::ptr;
use std::slice;

use speshka::Framed;
use speshka::format::BufferFormat;
use speshka::format::BufferMetadata;
use speshka::format::CompressedTile;
use speshka::format::EncodedBytes;
use speshka::format::LeafPayload;
use speshka::format::RawBufferHeader;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use speshka::format::TileStreamMarker;
use wprs_protocol::serialization::HandshakeStatus;
use wprs_protocol::serialization::MessageType;
use wprs_protocol::serialization::ServerHandshake;
use wprs_protocol::serialization::serialization_version;

use crate::ffi::wprsc_web_action_ptr;
use crate::ffi::wprsc_web_alloc;
use crate::ffi::wprsc_web_bulk_chunk_ptr;
use crate::ffi::wprsc_web_chunk_jobs_ptr;
use crate::ffi::wprsc_web_client_free;
use crate::ffi::wprsc_web_client_new;
use crate::ffi::wprsc_web_dealloc;
use crate::ffi::wprsc_web_feed_bytes;
use crate::ffi::wprsc_web_frame_ack;
use crate::ffi::wprsc_web_has_bulk_outbound;
use crate::ffi::wprsc_web_heartbeat;
use crate::ffi::wprsc_web_interactive_outbound_ptr;
use crate::ffi::wprsc_web_keyboard_key;
use crate::ffi::wprsc_web_keyboard_modifiers;
use crate::ffi::wprsc_web_last_error_len;
use crate::ffi::wprsc_web_last_error_ptr;
use crate::ffi::wprsc_web_outbound_ptr;
use crate::ffi::wprsc_web_pointer_axis;
use crate::ffi::wprsc_web_pointer_leave;
use crate::ffi::wprsc_web_pointer_motion;
use crate::ffi::wprsc_web_pointer_relative_motion;
use crate::ffi::wprsc_web_poll_action;
use crate::ffi::wprsc_web_publish_clipboard;
use crate::ffi::wprsc_web_publish_clipboard_multi;
use crate::ffi::wprsc_web_push_input_json;
use crate::ffi::wprsc_web_reset_for_reconnect;
use crate::ffi::wprsc_web_start_handshake;
use crate::ffi::wprsc_web_surface_pixels_len;
use crate::ffi::wprsc_web_surface_pixels_ptr;
use crate::ffi::wprsc_web_take_bulk_chunk;
use crate::ffi::wprsc_web_take_interactive_outbound;
use crate::ffi::wprsc_web_take_outbound;
use crate::ffi::wprsc_web_vram_cmds_len;
use crate::ffi::wprsc_web_vram_cmds_ptr;
use crate::ffi::wprsc_web_worker_decode_tile;
use crate::ffi::wprsc_web_worker_dict_sync_ptr;
use crate::ffi::wprsc_web_worker_free;
use crate::ffi::wprsc_web_worker_new;
use crate::ffi::wprsc_web_worker_result_ptr;
use crate::ffi::wprsc_web_worker_result_rect;
use crate::ffi::wprsc_web_worker_result_tile_idx;
use crate::worker::pack_worker_tile_batch;
use crate::worker::parse_worker_tile_batch;

#[test]
fn ffi_handle_table_null_empty_ptrs_and_lifecycle() {
    // Handle 0 (invalid) returns error codes and null pointers safely (`U54`).
    assert_eq!(wprsc_web_start_handshake(0), -1);
    assert!(wprsc_web_outbound_ptr(0).is_null());
    assert!(wprsc_web_surface_pixels_ptr(0, 1, 0, 1, 0).is_null());
    assert_eq!(wprsc_web_surface_pixels_len(0, 1, 0, 1, 0), 0);
    wprsc_web_client_free(0);

    // Alloc/dealloc roundtrip (16-byte aligned).
    let buf = wprsc_web_alloc(64);
    assert!(!buf.is_null());
    assert_eq!((buf as usize) % 16, 0);
    // SAFETY: `buf` is valid for 64 writable bytes from `wprsc_web_alloc(64)`.
    unsafe {
        ptr::write_bytes(buf, 0x5A, 64);
        wprsc_web_dealloc(buf, 64);
    }
    assert!(wprsc_web_alloc(0).is_null());

    // Create client with JSON config.
    let cfg = br#"{"viewport_width":1024,"viewport_height":768,"scale_factor":1.5,"refresh_rate_mhz":120000}"#;
    // SAFETY: `cfg` is valid initialized bytes disjoint from WASM internal buffers.
    let handle = unsafe { wprsc_web_client_new(cfg.as_ptr(), cfg.len()) };
    assert_ne!(handle, 0);

    // Empty views must return `ptr::null()` (`U53`).
    assert!(wprsc_web_outbound_ptr(handle).is_null());
    assert!(wprsc_web_interactive_outbound_ptr(handle).is_null());
    assert!(wprsc_web_bulk_chunk_ptr(handle).is_null());
    assert!(wprsc_web_chunk_jobs_ptr(handle, 1).is_null());
    assert!(wprsc_web_worker_dict_sync_ptr(handle, 1, 0).is_null());
    assert!(wprsc_web_action_ptr(handle).is_null());
    assert!(wprsc_web_last_error_ptr(handle).is_null());
    assert_eq!(wprsc_web_last_error_len(handle), 0);
    assert_eq!(wprsc_web_has_bulk_outbound(handle), 0);
    assert_eq!(wprsc_web_take_bulk_chunk(handle), 0);
    assert_eq!(wprsc_web_take_interactive_outbound(handle), 0);

    assert_eq!(wprsc_web_start_handshake(handle), 0);
    let out_len = wprsc_web_take_outbound(handle);
    assert!(out_len > 32);
    let out_ptr = wprsc_web_outbound_ptr(handle);
    assert!(!out_ptr.is_null());
    // SAFETY: `out_ptr` is valid for `out_len` bytes until the next mutating FFI call.
    let hs_bytes = unsafe { slice::from_raw_parts(out_ptr, out_len) };
    assert!(!hs_bytes.is_empty());

    // Feed ServerHandshake Accepted.
    let mut server_reply = Vec::new();
    ServerHandshake {
        status: HandshakeStatus::Accepted,
        server_version: serialization_version().to_string(),
        local_shm_probe: false,
    }
    .write_to(&mut server_reply)
    .unwrap();
    // SAFETY: `server_reply` is valid initialized bytes.
    assert_eq!(
        unsafe { wprsc_web_feed_bytes(handle, server_reply.as_ptr(), server_reply.len()) },
        0
    );

    let act_len = wprsc_web_poll_action(handle);
    assert!(act_len > 0);
    let act_ptr = wprsc_web_action_ptr(handle);
    assert!(!act_ptr.is_null());
    // SAFETY: `act_ptr` is valid for `act_len` bytes until next FFI call.
    let act_json = std::str::from_utf8(unsafe { slice::from_raw_parts(act_ptr, act_len) }).unwrap();
    assert!(act_json.contains("handshake_accepted"));

    // Drain initial outbound, then exercise direct numeric FFI exports (`G6`).
    let _ = wprsc_web_take_outbound(handle);
    assert_eq!(wprsc_web_heartbeat(handle, 7, 0), 0);
    assert_eq!(wprsc_web_frame_ack(handle, 9, 0), 0);
    assert_eq!(wprsc_web_keyboard_key(handle, 30, 1), 0);
    assert_eq!(wprsc_web_keyboard_modifiers(handle, 1, 0, 0, 0), 0);
    assert_eq!(wprsc_web_pointer_motion(handle, 10.0, 20.0), 0);
    assert_eq!(
        wprsc_web_pointer_axis(handle, 10.0, 20.0, 0.0, 12.0, 0, 120, 1, 0, 0),
        0
    );
    assert_eq!(
        wprsc_web_pointer_relative_motion(handle, 100, 0, 1.5, -2.5, 1.5, -2.5),
        0
    );
    assert_eq!(wprsc_web_pointer_leave(handle), 0);
    assert!(wprsc_web_take_outbound(handle) > 0);

    // Externally-tagged low-frequency JSON control input (`G6`).
    let vis_json = br#"{"visibility_changed":{"visible":false}}"#;
    // SAFETY: `vis_json` is valid initialized bytes.
    assert_eq!(
        unsafe { wprsc_web_push_input_json(handle, vis_json.as_ptr(), vis_json.len()) },
        0
    );

    // Multi-MIME clipboard publish + single-MIME publish.
    let mime = b"text/plain";
    let text = b"hello";
    // SAFETY: `mime` and `text` are valid initialized slices.
    assert_eq!(
        unsafe {
            wprsc_web_publish_clipboard(
                handle,
                mime.as_ptr(),
                mime.len(),
                text.as_ptr(),
                text.len(),
            )
        },
        1
    );

    let mut multi = Vec::new();
    multi.extend_from_slice(&2u32.to_le_bytes());
    multi.extend_from_slice(&(9u32).to_le_bytes());
    multi.extend_from_slice(b"image/png");
    multi.extend_from_slice(&(4u32).to_le_bytes());
    multi.extend_from_slice(&[1, 2, 3, 4]);
    multi.extend_from_slice(&(10u32).to_le_bytes());
    multi.extend_from_slice(b"text/plain");
    multi.extend_from_slice(&(2u32).to_le_bytes());
    multi.extend_from_slice(b"ok");
    // SAFETY: `multi` is valid initialized bytes.
    assert_eq!(
        unsafe { wprsc_web_publish_clipboard_multi(handle, multi.as_ptr(), multi.len()) },
        1
    );

    // Reset for reconnect (`9d`).
    // SAFETY: `cfg` is valid initialized bytes.
    assert_eq!(
        unsafe { wprsc_web_reset_for_reconnect(handle, cfg.as_ptr(), cfg.len()) },
        0
    );

    // Free handle; subsequent calls with stale handle MUST safely return error (`U54`).
    wprsc_web_client_free(handle);
    assert_eq!(wprsc_web_start_handshake(handle), -1);
    assert_eq!(wprsc_web_heartbeat(handle, 1, 0), -1);
    assert!(wprsc_web_vram_cmds_ptr(handle).is_null());
    assert_eq!(wprsc_web_vram_cmds_len(handle), 0);
    wprsc_web_client_free(handle);
}

#[test]
fn ffi_vram_cmds_exports_stage_valid_binary_stream() {
    let cfg = br#"{"vram_l1_enabled":true,"vram_wgsl_enabled":true}"#;
    // SAFETY: `cfg` is valid initialized bytes.
    let handle = unsafe { wprsc_web_client_new(cfg.as_ptr(), cfg.len()) };
    assert_ne!(handle, 0);
    assert!(wprsc_web_vram_cmds_ptr(handle).is_null());
    assert_eq!(wprsc_web_vram_cmds_len(handle), 0);

    let rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };
    let hdr = RawBufferHeader {
        frame_seq: 1,
        client: 1,
        surface: 10,
        metadata: BufferMetadata {
            width: 8,
            height: 8,
            stride: 32,
            format: BufferFormat::Xrgb8888,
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
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
    };
    let mut wire = Vec::new();
    let hs = ServerHandshake::accepted_with_local_shm_probe(serialization_version(), false);
    hs.write_to(&mut wire).unwrap();
    MessageType::RawBuffer.framed_write(&mut wire).unwrap();
    hdr.framed_write(&mut wire).unwrap();
    TileStreamMarker::Tile.framed_write(&mut wire).unwrap();
    tile.write_framed(rect, false, &mut wire).unwrap();

    // SAFETY: `wire` is valid initialized bytes.
    assert_eq!(
        unsafe { wprsc_web_feed_bytes(handle, wire.as_ptr(), wire.len()) },
        0
    );
    let len = wprsc_web_vram_cmds_len(handle);
    assert_eq!(len, 8 + 16);
    let ptr = wprsc_web_vram_cmds_ptr(handle);
    assert!(!ptr.is_null());
    // SAFETY: `ptr` is valid for `len` bytes until the next mutating FFI call.
    let cmds = unsafe { slice::from_raw_parts(ptr, len) };
    assert_eq!(
        u32::from_le_bytes([cmds[0], cmds[1], cmds[2], cmds[3]]),
        crate::vram_l1::VRAM_CMD_MAGIC
    );
    assert_eq!(cmds[8], crate::vram_l1::CMD_WGSL_SOLID);

    wprsc_web_client_free(handle);
    assert!(wprsc_web_vram_cmds_ptr(handle).is_null());
    assert_eq!(wprsc_web_vram_cmds_len(handle), 0);
}

#[test]
fn ffi_worker_handle_table_decode_and_stale_handle_safety() {
    let wh = wprsc_web_worker_new();
    assert_ne!(wh, 0);
    assert!(wprsc_web_worker_result_ptr(wh).is_null());

    let rect = TileRect {
        x: 8,
        y: 16,
        w: 8,
        h: 8,
    };
    let tile = CompressedTile {
        tile_idx: 3,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Palette {
            has_alpha: false,
            palette: vec![10, 20, 30, 40, 50, 60],
            data: EncodedBytes::Uncompressed(vec![0xFF; 8]),
        }),
    };
    let (_, packed) = pack_worker_tile_batch(&[rect; 4], &[tile], false, false).unwrap();
    let jobs = parse_worker_tile_batch(&packed).unwrap();
    let job = jobs[0].2;

    // SAFETY: `job` is a valid initialized byte slice.
    let decoded_len = unsafe { wprsc_web_worker_decode_tile(wh, job.as_ptr(), job.len()) };
    assert_eq!(decoded_len, 8 * 8 * 4);
    assert_eq!(wprsc_web_worker_result_tile_idx(wh), 3);
    assert_eq!(wprsc_web_worker_result_rect(wh, 0), 8);
    assert_eq!(wprsc_web_worker_result_rect(wh, 1), 16);
    assert_eq!(wprsc_web_worker_result_rect(wh, 2), 8);
    assert_eq!(wprsc_web_worker_result_rect(wh, 3), 8);
    let px_ptr = wprsc_web_worker_result_ptr(wh);
    assert!(!px_ptr.is_null());
    // SAFETY: `px_ptr` points to `decoded_len` bytes until the next worker call.
    let px = unsafe { slice::from_raw_parts(px_ptr, decoded_len as usize) };
    assert_eq!(&px[0..4], &[40, 50, 60, 0xFF]);

    wprsc_web_worker_free(wh);
    // Stale worker handle safely fails (`U54`).
    // SAFETY: `job` is a valid slice.
    assert_eq!(
        unsafe { wprsc_web_worker_decode_tile(wh, job.as_ptr(), job.len()) },
        -1
    );
    assert!(wprsc_web_worker_result_ptr(wh).is_null());
}
