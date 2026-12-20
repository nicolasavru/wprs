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

#[cfg(not(target_os = "macos"))]
use std::env;
use std::io::Cursor;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::AtomicU64;

use super::*;
use crate::serialization::JpegSubsamp;

#[test]
fn read_bounded_line_enforces_exact_cap_and_strips_newline() {
    let mut reader = Cursor::new(b"caps\nsecond\n".as_slice());
    assert_eq!(
        read_bounded_line(&mut reader, MAX_CONTROL_LINE_BYTES).unwrap(),
        Some("caps".to_string())
    );
    assert_eq!(
        read_bounded_line(&mut reader, MAX_CONTROL_LINE_BYTES).unwrap(),
        Some("second".to_string())
    );
    assert_eq!(
        read_bounded_line(&mut reader, MAX_CONTROL_LINE_BYTES).unwrap(),
        None
    );

    // Exact cap including `\n` succeeds.
    let mut exact = vec![b'a'; 15];
    exact.push(b'\n');
    let mut exact_reader = Cursor::new(exact.as_slice());
    let line = read_bounded_line(&mut exact_reader, 16)
        .unwrap()
        .expect("exact-cap line must succeed");
    assert_eq!(line.len(), 15);

    // One byte over cap fails without allocating past the cap + 1 limit.
    let mut oversized = vec![b'b'; 16];
    oversized.push(b'\n');
    let mut oversized_reader = Cursor::new(oversized.as_slice());
    let err = read_bounded_line(&mut oversized_reader, 16).unwrap_err();
    assert!(err.to_string().contains("maximum length"), "got: {err}");

    // Unterminated oversized input also fails cleanly.
    let huge = vec![b'c'; MAX_CONTROL_LINE_BYTES + 128];
    let mut huge_reader = Cursor::new(huge.as_slice());
    let err = read_bounded_line(&mut huge_reader, MAX_CONTROL_LINE_BYTES).unwrap_err();
    assert!(err.to_string().contains("maximum length"), "got: {err}");

    // Invalid UTF-8 fails cleanly.
    let mut bad_utf8 = Cursor::new([0xffu8, 0xfe, b'\n'].as_slice());
    let err = read_bounded_line(&mut bad_utf8, 16).unwrap_err();
    assert!(err.to_string().contains("UTF-8"), "got: {err}");
}

#[test]
fn build_info_current_reports_version_schema_simd_and_features() {
    let info = BuildInfo::current();
    assert_eq!(info.version, env!("CARGO_PKG_VERSION"));
    assert_eq!(info.schema_hash, serialization::serialization_version());
    assert!(!info.schema_hash.is_empty());
    assert_eq!(info.simd_tier, speshka::detected_simd_tier());
    assert!(!info.simd_tier.is_empty());
    let encoded = serde_json::to_string(&info).unwrap();
    let decoded: BuildInfo = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, info);
}

#[test]
fn control_reply_channel_delivers_ok_err_timeout_and_drop_signals() {
    let (tx_ok, rx_ok) = control_reply_channel::<u32>();
    assert!(!tx_ok.is_closed());
    assert!(rx_ok.try_recv().is_none());
    tx_ok.send(Ok(42));
    assert_eq!(rx_ok.recv_timeout(Duration::from_secs(1)).unwrap(), 42);

    let (tx_err, rx_err) = control_reply_channel::<u32>();
    tx_err.send(Err(anyhow!("control boom")));
    let err = rx_err.try_recv().unwrap().unwrap_err();
    assert!(err.to_string().contains("control boom"), "got: {err}");

    let (tx_drop, rx_drop) = control_reply_channel::<u32>();
    drop(tx_drop);
    let closed_err = rx_drop.try_recv().unwrap().unwrap_err();
    assert!(
        closed_err.to_string().contains("closed before a reply"),
        "got: {closed_err}"
    );

    let (tx_rx_drop, rx_rx_drop) = control_reply_channel::<u32>();
    assert!(!tx_rx_drop.is_closed());
    drop(rx_rx_drop);
    assert!(tx_rx_drop.is_closed());

    let (_tx_timeout, rx_timeout) = control_reply_channel::<u32>();
    let timeout_err = rx_timeout.recv_timeout(Duration::ZERO).unwrap_err();
    assert!(
        timeout_err.to_string().contains("Timed out"),
        "got: {timeout_err}"
    );
}

#[test]
fn wprsc_and_wprsd_control_request_json_roundtrip() {
    let caps = WprscControlRequest::Caps;
    assert_eq!(serde_json::to_string(&caps).unwrap(), r#"{"cmd":"caps"}"#);
    assert_eq!(
        serde_json::from_str::<WprscControlRequest>(r#"{"cmd":"caps"}"#).unwrap(),
        caps
    );

    // Omitted `include_server` defaults to `false`.
    let info_default: WprscControlRequest = serde_json::from_str(r#"{"cmd":"info"}"#).unwrap();
    assert_eq!(
        info_default,
        WprscControlRequest::Info {
            include_server: false,
        }
    );
    let info_full = WprscControlRequest::Info {
        include_server: true,
    };
    let info_full_json = serde_json::to_string(&info_full).unwrap();
    assert_eq!(
        serde_json::from_str::<WprscControlRequest>(&info_full_json).unwrap(),
        info_full
    );

    let hybrid = CompressionMode::Hybrid {
        quality: crate::serialization::framing::JpegQuality::new(82).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    for req in [
        WprscControlRequest::SetCompressionMode {
            mode: CompressionMode::Lossless,
            adaptive_hybrid: None,
        },
        WprscControlRequest::SetCompressionMode {
            mode: hybrid,
            adaptive_hybrid: None,
        },
        WprscControlRequest::SetCompressionMode {
            mode: hybrid,
            adaptive_hybrid: Some(false),
        },
        WprscControlRequest::SetCompressionMode {
            mode: hybrid,
            adaptive_hybrid: Some(true),
        },
        WprscControlRequest::SetCompressionMode {
            mode: CompressionMode::Video,
            adaptive_hybrid: None,
        },
    ] {
        let encoded = serde_json::to_string(&req).unwrap();
        let decoded: WprscControlRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, req);
    }

    // Omitting `adaptive_hybrid` deserializes to `None` for backwards compatibility.
    assert_eq!(
        serde_json::from_str::<WprscControlRequest>(
            r#"{"cmd":"set_compression_mode","mode":"Lossless"}"#,
        )
        .unwrap(),
        WprscControlRequest::SetCompressionMode {
            mode: CompressionMode::Lossless,
            adaptive_hybrid: None,
        }
    );
    assert_eq!(
        serde_json::from_str::<WprscControlRequest>(
            r#"{"cmd":"set_compression_mode","mode":"Video"}"#,
        )
        .unwrap(),
        WprscControlRequest::SetCompressionMode {
            mode: CompressionMode::Video,
            adaptive_hybrid: None,
        }
    );
    assert_eq!(
        serde_json::from_str::<WprsdControlRequest>(
            r#"{"cmd":"set_compression_mode","mode":"Video"}"#,
        )
        .unwrap(),
        WprsdControlRequest::SetCompressionMode {
            mode: CompressionMode::Video,
            adaptive_hybrid: None,
        }
    );

    // Invalid JPEG quality fails deserialization loudly.
    assert!(
        serde_json::from_str::<WprscControlRequest>(
            r#"{"cmd":"set_compression_mode","mode":{"Hybrid":{"quality":0,"subsamp":"Sub444"}}}"#,
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<WprscControlRequest>(
            r#"{"cmd":"set_compression_mode","mode":{"Hybrid":{"quality":101,"subsamp":"Sub444"}}}"#,
        )
        .is_err()
    );

    for req in [
        WprsdControlRequest::OpenUrl {
            url: "https://example.com/path?a=1#frag".to_string(),
        },
        WprsdControlRequest::Info,
        WprsdControlRequest::SetCompressionMode {
            mode: CompressionMode::Lossless,
            adaptive_hybrid: None,
        },
        WprsdControlRequest::SetCompressionMode {
            mode: hybrid,
            adaptive_hybrid: Some(false),
        },
        WprsdControlRequest::SetCompressionMode {
            mode: hybrid,
            adaptive_hybrid: Some(true),
        },
        WprsdControlRequest::SetCompressionMode {
            mode: CompressionMode::Video,
            adaptive_hybrid: None,
        },
        WprsdControlRequest::SetLogLevel {
            filter: "info,wprs::server=debug".to_string(),
            target: LogTarget::All,
        },
        WprsdControlRequest::SetLogLevel {
            filter: "trace".to_string(),
            target: LogTarget::File,
        },
    ] {
        let encoded = serde_json::to_string(&req).unwrap();
        let decoded: WprsdControlRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, req);
    }

    // Omitted `target` / `scope` default to `All` / `Both`.
    let default_client_log: WprscControlRequest =
        serde_json::from_str(r#"{"cmd":"set_log_level","filter":"debug"}"#).unwrap();
    assert_eq!(
        default_client_log,
        WprscControlRequest::SetLogLevel {
            filter: "debug".to_string(),
            target: LogTarget::All,
            scope: LogScope::Both,
        }
    );
    let default_server_log: WprsdControlRequest =
        serde_json::from_str(r#"{"cmd":"set_log_level","filter":"debug"}"#).unwrap();
    assert_eq!(
        default_server_log,
        WprsdControlRequest::SetLogLevel {
            filter: "debug".to_string(),
            target: LogTarget::All,
        }
    );

    for req in [
        WprscControlRequest::SetLogLevel {
            filter: "debug".to_string(),
            target: LogTarget::Stderr,
            scope: LogScope::Client,
        },
        WprscControlRequest::SetLogLevel {
            filter: "info,wprs::server=trace".to_string(),
            target: LogTarget::File,
            scope: LogScope::Server,
        },
    ] {
        let encoded = serde_json::to_string(&req).unwrap();
        let decoded: WprscControlRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, req);
    }

    let resp = SetLogLevelResponse {
        client: Some(LogLevels {
            stderr: "debug".to_string(),
            file: Some("trace".to_string()),
        }),
        server: Some(LogLevels {
            stderr: "info,wprs::server=debug".to_string(),
            file: None,
        }),
    };
    let resp_json = serde_json::to_string(&resp).unwrap();
    assert_eq!(
        serde_json::from_str::<SetLogLevelResponse>(&resp_json).unwrap(),
        resp
    );

    // `SetDebugOverlay` defaults omitted `action` to `Toggle`, round-trips all
    // actions, and rejects invalid action strings loudly.
    let default_overlay: WprscControlRequest =
        serde_json::from_str(r#"{"cmd":"set_debug_overlay"}"#).unwrap();
    assert_eq!(
        default_overlay,
        WprscControlRequest::SetDebugOverlay {
            action: DebugOverlayAction::Toggle,
        }
    );
    for (action, expected_json) in [
        (
            DebugOverlayAction::On,
            r#"{"cmd":"set_debug_overlay","action":"on"}"#,
        ),
        (
            DebugOverlayAction::Off,
            r#"{"cmd":"set_debug_overlay","action":"off"}"#,
        ),
        (
            DebugOverlayAction::Toggle,
            r#"{"cmd":"set_debug_overlay","action":"toggle"}"#,
        ),
    ] {
        let req = WprscControlRequest::SetDebugOverlay { action };
        let encoded = serde_json::to_string(&req).unwrap();
        assert_eq!(encoded, expected_json);
        assert_eq!(
            serde_json::from_str::<WprscControlRequest>(&encoded).unwrap(),
            req
        );
    }
    assert!(
        serde_json::from_str::<WprscControlRequest>(
            r#"{"cmd":"set_debug_overlay","action":"maybe"}"#,
        )
        .is_err()
    );

    for enabled in [false, true] {
        let overlay_resp = SetDebugOverlayResponse { enabled };
        let encoded = serde_json::to_string(&overlay_resp).unwrap();
        assert_eq!(
            serde_json::from_str::<SetDebugOverlayResponse>(&encoded).unwrap(),
            overlay_resp
        );
    }

    // `WprscInfo` backwards-compatibly defaults omitted `debug_overlay` to `false`.
    let info_without_overlay = serde_json::json!({
        "build": BuildInfo::current(),
        "pid": 123,
        "connected": true,
        "transport_closed": false,
        "local_fd_channel_active": false,
        "session_locked": false,
        "compression_mode": "Lossless",
        "capabilities": null,
        "tile_cache": ClientTileCacheSummary::default(),
        "local_shm_pools": 0,
        "local_dmabuf_buffers": 0,
        "local_dmabuf_timelines": 0,
        "surfaces": [],
        "server_info": null,
        "server_info_error": null,
    });
    let parsed_info: WprscInfo = serde_json::from_value(info_without_overlay).unwrap();
    assert!(!parsed_info.debug_overlay);
}

#[test]
fn response_from_result_and_write_roundtrip() {
    let ok_resp: Response = Ok("payload".to_string()).into();
    let err_resp: Response = Err(anyhow!("boom")).into();
    let mut wire = Vec::new();
    write_response(&mut wire, &ok_resp).unwrap();
    write_response(&mut wire, &err_resp).unwrap();

    let mut reader = Cursor::new(wire.as_slice());
    let line1 = read_bounded_line(&mut reader, 1024).unwrap().unwrap();
    let line2 = read_bounded_line(&mut reader, 1024).unwrap().unwrap();
    assert_eq!(serde_json::from_str::<Response>(&line1).unwrap(), ok_resp);
    assert_eq!(serde_json::from_str::<Response>(&line2).unwrap(), err_resp);
}

#[test]
fn active_client_guard_caps_and_releases() {
    let counter = Arc::new(AtomicUsize::new(0));
    let mut guards = Vec::new();
    for _ in 0..MAX_CONCURRENT_CONTROL_CLIENTS {
        guards.push(
            ActiveClientGuard::try_acquire(&counter).expect("acquire below limit must succeed"),
        );
    }
    assert!(ActiveClientGuard::try_acquire(&counter).is_none());
    drop(guards.pop());
    assert!(ActiveClientGuard::try_acquire(&counter).is_some());
}

fn temp_control_socket_path(tag: &str) -> PathBuf {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    // Keep Unix socket paths below macOS's 103-byte `sun_path` limit when `$TMPDIR` is long.
    #[cfg(target_os = "macos")]
    let base = PathBuf::from("/tmp");
    #[cfg(not(target_os = "macos"))]
    let base = env::temp_dir();
    base.join(format!("wprs-ctrl-test-{tag}-{}-{seq}.sock", process::id()))
}

#[test]
#[cfg_attr(miri, ignore)]
fn send_request_roundtrip_ok_err_and_oversized_rejection() {
    let sock = temp_control_socket_path("roundtrip");
    let guard = start(&sock, |input| match input {
        "caps" => Ok("{\"xwayland\":true}".to_string()),
        "fail" => bail!("rejected by handler"),
        other => bail!("unknown command {other}"),
    })
    .expect("start control server");

    // 1. Backwards-compatible plain `caps` command succeeds.
    let payload = send_request(&sock, "caps", Duration::from_secs(5)).unwrap();
    assert_eq!(payload, "{\"xwayland\":true}");

    // 2. Handler `Err` returns `Err` with payload.
    let err = send_request(&sock, "fail", Duration::from_secs(5)).unwrap_err();
    assert!(
        err.to_string().contains("rejected by handler"),
        "got: {err}"
    );

    // 3. Client-side rejects multiline and >MAX_CONTROL_LINE_BYTES requests locally.
    assert!(send_request(&sock, "a\nb", Duration::from_secs(5)).is_err());
    let too_large = "x".repeat(MAX_CONTROL_LINE_BYTES);
    assert!(send_request(&sock, &too_large, Duration::from_secs(5)).is_err());

    // 4. Server-side enforces the MAX_CONTROL_LINE_BYTES cap directly on raw sockets without OOM/panic.
    let mut raw = UnixStream::connect(&sock).unwrap();
    raw.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    raw.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
    let oversized_wire = vec![b'z'; MAX_CONTROL_LINE_BYTES + 1024];
    // Write may partially fail with EPIPE once the server closes the stream
    // after hitting the cap; ignore write error and verify the error reply.
    let _ = raw.write_all(&oversized_wire);
    let mut reader = BufReader::new(raw);
    let reply_line = read_bounded_line(&mut reader, MAX_CONTROL_LINE_BYTES)
        .unwrap()
        .expect("server should send structured error before closing");
    let reply: Response = serde_json::from_str(&reply_line).unwrap();
    assert_eq!(reply.status, Status::Err);
    assert!(
        reply.payload.contains("maximum length"),
        "unexpected payload: {}",
        reply.payload
    );

    // 5. Server remains healthy after rejecting an oversized connection.
    let still_ok = send_request(&sock, "caps", Duration::from_secs(5)).unwrap();
    assert_eq!(still_ok, "{\"xwayland\":true}");

    drop(guard);
}

#[test]
#[cfg_attr(miri, ignore)]
fn send_request_times_out_when_handler_stalls() {
    let sock = temp_control_socket_path("timeout");
    let guard = start(&sock, |_input| {
        thread::sleep(Duration::from_millis(400));
        Ok("late".to_string())
    })
    .expect("start slow control server");

    let err = send_request(&sock, "slow", Duration::from_millis(50)).unwrap_err();
    let io_err = err
        .chain()
        .find_map(|cause| cause.downcast_ref::<std::io::Error>())
        .unwrap_or_else(|| panic!("expected io::Error timeout cause, got: {err:#}"));
    assert!(
        matches!(
            io_err.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        ),
        "expected WouldBlock/TimedOut, got {io_err:?}"
    );

    drop(guard);
}

#[test]
#[cfg_attr(miri, ignore)]
fn idle_clients_time_out_and_release_concurrent_slots() {
    let sock = temp_control_socket_path("idle-slots");
    let guard = start_with_io_timeout(
        &sock,
        |input| Ok(format!("echo:{input}")),
        Duration::from_millis(120),
    )
    .expect("start control server with short io timeout");

    // Occupy all MAX_CONCURRENT_CONTROL_CLIENTS slots with silent connections.
    let mut idle_streams = Vec::with_capacity(MAX_CONCURRENT_CONTROL_CLIENTS);
    for _ in 0..MAX_CONCURRENT_CONTROL_CLIENTS {
        idle_streams.push(UnixStream::connect(&sock).expect("connect idle client"));
    }

    // After the server's idle read timeout elapses, all slots must be released
    // without requiring the idle clients to close first.
    thread::sleep(Duration::from_millis(300));
    let reply = send_request(&sock, "ping", Duration::from_secs(2))
        .expect("server must reclaim timed-out idle slots");
    assert_eq!(reply, "echo:ping");

    drop(idle_streams);
    drop(guard);
}

#[test]
fn wire_record_control_requests_and_info_roundtrip() {
    let start_req = WprscControlRequest::StartWireRecord {
        path: "/tmp/session.wprst".to_string(),
    };
    let start_json = serde_json::to_string(&start_req).unwrap();
    assert!(start_json.contains(r#""cmd":"start_wire_record""#));
    assert_eq!(
        serde_json::from_str::<WprscControlRequest>(&start_json).unwrap(),
        start_req
    );

    let stop_req = WprscControlRequest::StopWireRecord;
    let stop_json = serde_json::to_string(&stop_req).unwrap();
    assert_eq!(stop_json, r#"{"cmd":"stop_wire_record"}"#);
    assert_eq!(
        serde_json::from_str::<WprscControlRequest>(&stop_json).unwrap(),
        stop_req
    );

    let status = WireRecordStatus {
        active: true,
        path: Some("/tmp/session.wprst".to_string()),
        frames_recorded: 12,
        video_frames_recorded: 3,
        bytes_written: 65_536,
        dropped_frames: 1,
        awaiting_sync: false,
        last_error: None,
    };
    let status_json = serde_json::to_string(&status).unwrap();
    assert_eq!(
        serde_json::from_str::<WireRecordStatus>(&status_json).unwrap(),
        status
    );

    // Backwards compatibility: WprscInfo JSON without `wire_record` defaults to None.
    let info_without_record = serde_json::json!({
        "build": BuildInfo::current(),
        "pid": 123,
        "connected": true,
        "transport_closed": false,
        "local_fd_channel_active": false,
        "session_locked": false,
        "compression_mode": "Lossless",
        "capabilities": null,
        "tile_cache": ClientTileCacheSummary::default(),
        "local_shm_pools": 0,
        "local_dmabuf_buffers": 0,
        "local_dmabuf_timelines": 0,
        "surfaces": [],
        "server_info": null,
        "server_info_error": null,
    });
    let parsed_without: WprscInfo = serde_json::from_value(info_without_record).unwrap();
    assert_eq!(parsed_without.wire_record, None);

    let mut info_with_record = parsed_without;
    info_with_record.wire_record = Some(status.clone());
    let roundtripped: WprscInfo =
        serde_json::from_str(&serde_json::to_string(&info_with_record).unwrap()).unwrap();
    assert_eq!(roundtripped.wire_record, Some(status));
}

#[test]
fn quic_bootstrap_control_protocol_and_info_compat() {
    let req = WprsdControlRequest::QuicBootstrap {
        client_id: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
        ttl_s: Some(300),
    };
    let req_json = serde_json::to_string(&req).unwrap();
    assert!(req_json.contains(r#""cmd":"quic_bootstrap""#));
    assert_eq!(
        serde_json::from_str::<WprsdControlRequest>(&req_json).unwrap(),
        req
    );

    // Optional `ttl_s` defaults to `None` when omitted.
    let req_default_ttl: WprsdControlRequest = serde_json::from_str(
        r#"{"cmd":"quic_bootstrap","client_id":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
    )
    .unwrap();
    assert_eq!(
        req_default_ttl,
        WprsdControlRequest::QuicBootstrap {
            client_id: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                .to_string(),
            ttl_s: None,
        }
    );

    let resp = WprsdQuicBootstrapResponse {
        endpoint_id: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".to_string(),
        direct_addrs: vec!["0.0.0.0:4443".to_string()],
        relay_url: Some("default".to_string()),
        mdns: true,
        expires_in_s: 300,
    };
    let resp_json = serde_json::to_string(&resp).unwrap();
    assert_eq!(
        serde_json::from_str::<WprsdQuicBootstrapResponse>(&resp_json).unwrap(),
        resp
    );

    // `compiled_features()` tracks `cfg!(feature = "quic")` accurately.
    let features = BuildInfo::current().features;
    assert_eq!(features.iter().any(|f| f == "quic"), cfg!(feature = "quic"));
}

#[test]
fn fullscreen_control_protocol_and_info_compat() {
    // Default action deserializes to `Toggle` when omitted.
    assert_eq!(
        serde_json::from_str::<WprscControlRequest>(r#"{"cmd":"set_fullscreen"}"#).unwrap(),
        WprscControlRequest::SetFullscreen {
            action: FullscreenAction::Toggle,
        }
    );
    for (action, expected_json) in [
        (
            FullscreenAction::On,
            r#"{"cmd":"set_fullscreen","action":"on"}"#,
        ),
        (
            FullscreenAction::Off,
            r#"{"cmd":"set_fullscreen","action":"off"}"#,
        ),
        (
            FullscreenAction::Toggle,
            r#"{"cmd":"set_fullscreen","action":"toggle"}"#,
        ),
    ] {
        let req = WprscControlRequest::SetFullscreen { action };
        let encoded = serde_json::to_string(&req).unwrap();
        assert_eq!(encoded, expected_json);
        assert_eq!(
            serde_json::from_str::<WprscControlRequest>(&encoded).unwrap(),
            req
        );
    }
    assert!(
        serde_json::from_str::<WprscControlRequest>(
            r#"{"cmd":"set_fullscreen","action":"maybe"}"#,
        )
        .is_err()
    );

    let resp = SetFullscreenResponse {
        enabled: true,
        updated_toplevels: 2,
    };
    let encoded_resp = serde_json::to_string(&resp).unwrap();
    assert_eq!(
        serde_json::from_str::<SetFullscreenResponse>(&encoded_resp).unwrap(),
        resp
    );

    // Backwards compatibility: `WprscInfo` JSON without new nested-desktop
    // fields defaults them cleanly.
    let legacy_info = serde_json::json!({
        "build": BuildInfo::current(),
        "pid": 123,
        "connected": true,
        "transport_closed": false,
        "local_fd_channel_active": false,
        "session_locked": false,
        "compression_mode": "Lossless",
        "capabilities": null,
        "tile_cache": ClientTileCacheSummary::default(),
        "local_shm_pools": 0,
        "local_dmabuf_buffers": 0,
        "local_dmabuf_timelines": 0,
        "surfaces": [],
        "server_info": null,
        "server_info_error": null,
    });
    let parsed: WprscInfo = serde_json::from_value(legacy_info).unwrap();
    assert!(!parsed.fullscreen);
    assert_eq!(parsed.ungrab_chord, "");
    assert_eq!(parsed.shortcuts_inhibited_toplevels, 0);
    assert_eq!(parsed.escaped_toplevels, 0);
    assert!(!parsed.standby);
    assert_eq!(parsed.output_count, 0);
}

#[test]
fn reattach_control_protocol_roundtrip() {
    assert_eq!(
        serde_json::from_str::<WprscControlRequest>(r#"{"cmd":"reattach"}"#).unwrap(),
        WprscControlRequest::Reattach { force: None }
    );
    for (req, expected_json) in [
        (
            WprscControlRequest::Reattach { force: None },
            r#"{"cmd":"reattach"}"#,
        ),
        (
            WprscControlRequest::Reattach { force: Some(true) },
            r#"{"cmd":"reattach","force":true}"#,
        ),
        (
            WprscControlRequest::Reattach { force: Some(false) },
            r#"{"cmd":"reattach","force":false}"#,
        ),
    ] {
        let encoded = serde_json::to_string(&req).unwrap();
        assert_eq!(encoded, expected_json);
        assert_eq!(
            serde_json::from_str::<WprscControlRequest>(&encoded).unwrap(),
            req
        );
    }

    for (state, expected_json) in [
        (ReattachState::Reattaching, r#"{"state":"reattaching"}"#),
        (
            ReattachState::AlreadyConnected,
            r#"{"state":"already_connected"}"#,
        ),
        (
            ReattachState::AlreadyConnecting,
            r#"{"state":"already_connecting"}"#,
        ),
    ] {
        let resp = ReattachResponse { state };
        let encoded = serde_json::to_string(&resp).unwrap();
        assert_eq!(encoded, expected_json);
        assert_eq!(
            serde_json::from_str::<ReattachResponse>(&encoded).unwrap(),
            resp
        );
    }
}
