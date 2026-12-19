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

use std::hint::black_box;
use std::io::Cursor;
use std::net::SocketAddr;
use std::path::Path;
use std::str::FromStr;

use wprs_protocol::args::BorderWidth;
use wprs_protocol::args::CompressionKind;
use wprs_protocol::args::FramerateSetting;
use wprs_protocol::args::TileCacheL1MiB;
use wprs_protocol::args::TileCacheL2MiB;
use wprs_protocol::args::UngrabChord;
use wprs_protocol::args::XwaylandBackend;
use wprs_protocol::control_server::WprscControlRequest;
use wprs_protocol::control_server::WprsdControlRequest;
use wprs_protocol::control_server::WprsdQuicBootstrapResponse;
use wprs_protocol::file_dnd;
use wprs_protocol::file_dnd::FileDropMimeKind;
use wprs_protocol::host_color::HostColor;
use wprs_protocol::local_fd;
use wprs_protocol::state_dir;
use wprs_protocol::systemd;
use wprs_protocol::systemd::SystemdEnv;
use wprs_protocol::transport;
use wprs_protocol::transport::QuicEndpoint;
use wprs_protocol::transport::TransportEndpoint;
use wprs_protocol::url_open;
use wprs_protocol::utils;
use wprs_protocol::wire_trace;
use wprs_protocol::wire_trace::WireTraceReader;
use wprs_protocol::wire_trace::WireTraceRecord;
use wprs_replay::ReplayConfig;
use wprs_replay::WireTraceReplayer;

const MAX_REPLAY_RECORDS: usize = 16;
const MAX_REPLAY_CANVAS_BYTES: usize = 2 * 1024 * 1024;

fn fuzz_wire_trace(data: &[u8]) {
    if let Ok(mut inspect_reader) = WireTraceReader::new(Cursor::new(data)) {
        drop(wire_trace::inspect_trace(&mut inspect_reader, true));
    }

    let Ok(mut reader) = WireTraceReader::new(Cursor::new(data)) else {
        return;
    };
    let header = reader.header().clone();
    let mut replayer = WireTraceReplayer::new(
        header,
        ReplayConfig {
            threads: Some(1),
            tile_cache_l1_bytes: Some(256 * 1024),
        },
    )
    .ok();

    for _ in 0..MAX_REPLAY_RECORDS {
        let Ok(Some(record)) = reader.next_record() else {
            break;
        };
        let canvas_too_large = match &record {
            WireTraceRecord::TileFrame { header, .. } => {
                (header.metadata.width as usize)
                    .saturating_mul(header.metadata.height as usize)
                    .saturating_mul(4)
                    > MAX_REPLAY_CANVAS_BYTES
            },
            WireTraceRecord::SurfaceSeed { metadata, .. } => {
                (metadata.width as usize)
                    .saturating_mul(metadata.height as usize)
                    .saturating_mul(4)
                    > MAX_REPLAY_CANVAS_BYTES
            },
            WireTraceRecord::VideoFrame { .. }
            | WireTraceRecord::ResetTileCache { .. }
            | WireTraceRecord::SurfaceDestroyed { .. } => false,
        };
        if !canvas_too_large && let Some(rep) = replayer.as_mut() {
            let res = rep.replay_record(record, &mut |frame| {
                black_box((frame.kind, frame.metadata.width, frame.metadata.height));
                Ok(())
            });
            if res.is_err() {
                break;
            }
        }
    }
    if let Some(mut rep) = replayer {
        black_box(rep.finish_stats());
    }
}

fn fuzz_endpoints_and_transport(data: &[u8]) {
    let text = String::from_utf8_lossy(data);
    if let Ok(ep) = TransportEndpoint::from_str(&text) {
        drop(ep.validate_for_client(false));
        drop(ep.validate_for_client(true));
        let rendered = ep.to_string();
        if let Ok(reparsed) = TransportEndpoint::from_str(&rendered) {
            assert_eq!(reparsed, ep, "TransportEndpoint Display/FromStr round-trip");
        }
    }
    if let Ok(qep) = QuicEndpoint::from_str(&text) {
        drop(qep.validate_for_client());
        let rendered = qep.to_string();
        let reparsed = QuicEndpoint::from_str(&rendered)
            .expect("serialized QuicEndpoint must round-trip through FromStr");
        assert_eq!(reparsed, qep);
    }
    if let Ok(norm) = transport::normalize_quic_endpoint_id(&text) {
        let bytes = transport::parse_quic_endpoint_id_bytes(&norm)
            .expect("normalized QUIC endpoint ID must parse as 32 bytes");
        assert_eq!(transport::format_hex_32(&bytes), norm);
    }
    drop(transport::parse_vsock_allowed_cid(&text));
    if let Ok(sock) = SocketAddr::from_str(&text) {
        drop(transport::validate_tcp_addr_policy(&sock, false, "connect"));
        drop(transport::validate_tcp_addr_policy(&sock, true, "connect"));
    }
    black_box(transport::parse_linux_tcp_info(data));
}

fn fuzz_control_and_config_parsers(data: &[u8]) {
    let text = String::from_utf8_lossy(data);

    if let Ok(req) = serde_json::from_str::<WprsdControlRequest>(&text) {
        black_box(req);
    }
    if let Ok(req) = serde_json::from_str::<WprscControlRequest>(&text) {
        black_box(req);
    }
    if let Ok(resp) = serde_json::from_str::<WprsdQuicBootstrapResponse>(&text) {
        black_box(resp);
    }

    drop(url_open::validate_open_url(&text));
    drop(file_dnd::parse_uri_list_for_file_drop(
        FileDropMimeKind::UriList,
        data,
    ));
    drop(file_dnd::parse_uri_list_for_file_drop(
        FileDropMimeKind::GnomeCopiedFiles,
        data,
    ));
    drop(utils::parse_log_filter(&text));
    drop(wire_trace::validate_record_wire_path(Path::new(&*text)));
    black_box(state_dir::parse_id_128_hex(&text));

    drop(HostColor::from_str(&text));
    drop(BorderWidth::from_str(&text));
    drop(FramerateSetting::from_str(&text));
    drop(CompressionKind::from_str(&text));
    drop(UngrabChord::from_str(&text));
    drop(TileCacheL1MiB::from_str(&text));
    drop(TileCacheL2MiB::from_str(&text));
    drop(XwaylandBackend::from_str(&text));

    let mut lines = text.lines();
    let env = SystemdEnv {
        listen_pid: lines.next().map(str::to_string),
        listen_fds: lines.next().map(str::to_string),
        listen_fdnames: lines.next().map(str::to_string),
        notify_socket: None,
        watchdog_usec: lines.next().map(str::to_string),
        watchdog_pid: lines.next().map(str::to_string),
    };
    drop(systemd::parse_listen_fds_env(&env, 1234));

    if data.len() >= 24 {
        let fourcc = u32::from_le_bytes(data[0..4].try_into().expect("4 bytes"));
        let modifier = u64::from_le_bytes(data[4..12].try_into().expect("8 bytes"));
        let width = i32::from_le_bytes(data[12..16].try_into().expect("4 bytes"));
        let num_planes = usize::from(data[16]);
        let stride = u32::from_le_bytes(data[17..21].try_into().expect("4 bytes"));
        let flags = u32::from_le_bytes([data[21], data[22], data[23], 0]);
        drop(local_fd::validate_dmabuf_flags(flags));
        drop(local_fd::validate_dmabuf_linear_plane_layout(
            fourcc, modifier, width, num_planes, stride,
        ));
    }
}

fn fuzz_surface_seed(data: &[u8]) {
    if data.len() < 4 {
        return;
    }
    let expected = usize::from(u16::from_le_bytes([data[0], data[1]]));
    drop(wire_trace::decode_surface_seed_bgra(&data[2..], expected));
}

pub fn fuzz(data: &[u8]) {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    match selector % 4 {
        0 => fuzz_wire_trace(rest),
        1 => fuzz_endpoints_and_transport(rest),
        2 => fuzz_control_and_config_parsers(rest),
        _ => fuzz_surface_seed(rest),
    }
}
