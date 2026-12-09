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

use speshka::format::BufferFormat;
use speshka::format::CompressedTile;
use speshka::format::LeafPayload;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use wprs_proto::serialization::HandshakeStatus;
use wprs_proto::serialization::ServerHandshake;
use wprs_proto::serialization::serialization_version;

use crate::client::ClientAction;
use crate::ffi::wprsc_web_action_ptr;
use crate::ffi::wprsc_web_alloc;
use crate::ffi::wprsc_web_destroy;
use crate::ffi::wprsc_web_feed_bytes;
use crate::ffi::wprsc_web_free;
use crate::ffi::wprsc_web_new;
use crate::ffi::wprsc_web_outbound_ptr;
use crate::ffi::wprsc_web_poll_action;
use crate::ffi::wprsc_web_push_input;
use crate::ffi::wprsc_web_start_handshake;
use crate::ffi::wprsc_web_take_outbound;
use crate::ffi::wprsc_web_worker_decode_tile;
use crate::ffi::wprsc_web_worker_destroy;
use crate::ffi::wprsc_web_worker_new;
use crate::ffi::wprsc_web_worker_output_ptr;
use crate::worker::encode_worker_tile_job;

#[test]
fn ffi_alloc_client_handshake_and_worker_roundtrip() {
    // SAFETY: Tests exercise the FFI ABI contracts in exact sequence and free
    // every allocated buffer/handle before returning.
    unsafe {
        let buf = wprsc_web_alloc(64);
        assert!(!buf.is_null());
        wprsc_web_free(buf, 64);
        assert!(wprsc_web_alloc(0).is_null());

        let cfg = br#"{"av1_supported":true,"viewport_width":800,"viewport_height":600}"#;
        let handle = wprsc_web_new(cfg.as_ptr(), cfg.len());
        assert!(!handle.is_null());

        assert_eq!(wprsc_web_start_handshake(handle), 0);
        let out_len = wprsc_web_take_outbound(handle);
        assert!(out_len > 0);
        let out_ptr = wprsc_web_outbound_ptr(handle);
        assert!(!out_ptr.is_null());

        let mut reply = Vec::new();
        ServerHandshake {
            status: HandshakeStatus::Accepted,
            server_version: serialization_version().to_string(),
            local_shm_probe: false,
        }
        .write_to(&mut reply)
        .unwrap();
        assert_eq!(wprsc_web_feed_bytes(handle, reply.as_ptr(), reply.len()), 0);

        let act_len = wprsc_web_poll_action(handle);
        assert!(act_len > 0);
        let act_bytes = slice::from_raw_parts(wprsc_web_action_ptr(handle), act_len);
        let action: ClientAction = serde_json::from_slice(act_bytes).unwrap();
        assert!(matches!(action, ClientAction::HandshakeAccepted { .. }));

        let hb = br#"{"type":"heartbeat","seq":"7"}"#;
        assert_eq!(wprsc_web_push_input(handle, hb.as_ptr(), hb.len()), 0);
        assert!(wprsc_web_take_outbound(handle) > 0);

        // Null safety checks.
        assert_eq!(wprsc_web_start_handshake(ptr::null_mut()), -1);
        wprsc_web_destroy(handle);

        // Worker FFI roundtrip.
        let worker = wprsc_web_worker_new();
        assert!(!worker.is_null());
        let rect = TileRect {
            x: 0,
            y: 0,
            w: 4,
            h: 4,
        };
        let tile = CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
        };
        let job = encode_worker_tile_job(&tile, rect, BufferFormat::Xrgb8888).unwrap();
        let decoded_len = wprsc_web_worker_decode_tile(worker, job.as_ptr(), job.len());
        assert_eq!(decoded_len, 4 * 4 * 4);
        let px = slice::from_raw_parts(wprsc_web_worker_output_ptr(worker), decoded_len as usize);
        assert_eq!(&px[0..4], &[1, 2, 3, 0xFF]);
        wprsc_web_worker_destroy(worker);
    }
}
