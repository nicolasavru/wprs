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

use std::time::Duration;

use super::*;

#[test]
fn resolve_stream_region_prefers_mapping_id_then_geometry_then_index() {
    let regions = vec![
        EiRegionInfo {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            scale: 1.0,
            mapping_id: Some("left".to_string()),
        },
        EiRegionInfo {
            x: 1920,
            y: 0,
            width: 2560,
            height: 1440,
            scale: 1.0,
            mapping_id: Some("right".to_string()),
        },
    ];

    // Exact mapping_id wins even when stream_index points elsewhere.
    let by_id = StreamMapping {
        stream_id: 1,
        stream_index: 0,
        mapping_id: Some("right".to_string()),
        portal_position: Some((0, 0)),
        portal_size: Some((1920, 1080)),
    };
    assert_eq!(
        resolve_stream_region(&by_id, &regions).map(|r| r.x),
        Some(1920)
    );

    // Geometry fallback when mapping_id is absent.
    let by_geom = StreamMapping {
        stream_id: 2,
        stream_index: 0,
        mapping_id: None,
        portal_position: Some((1920, 0)),
        portal_size: Some((2560, 1440)),
    };
    assert_eq!(
        resolve_stream_region(&by_geom, &regions).map(|r| r.width),
        Some(2560)
    );

    // Index fallback when neither mapping_id nor geometry matches.
    let by_index = StreamMapping {
        stream_id: 3,
        stream_index: 1,
        mapping_id: None,
        portal_position: None,
        portal_size: None,
    };
    assert_eq!(
        resolve_stream_region(&by_index, &regions).map(|r| r.x),
        Some(1920)
    );

    assert_eq!(resolve_stream_region(&by_index, &[]), None);
}

#[test]
fn coordinate_mapping_and_cursor_scaling() {
    let region = EiRegionInfo {
        x: 1920,
        y: 100,
        width: 2560,
        height: 1440,
        scale: 2.0,
        mapping_id: None,
    };

    let center = map_surface_to_region((640.0, 360.0), (1280, 720), &region).expect("center");
    assert!((center.0 - 3200.0).abs() < 0.01);
    assert!((center.1 - 820.0).abs() < 0.01);

    // Out-of-bounds surface coords clamp to region bounds; invalid dims return None.
    let clamped = map_surface_to_region((-50.0, 9999.0), (1280, 720), &region).expect("clamped");
    assert_eq!(clamped, (1920.0, 1540.0));
    assert_eq!(map_surface_to_region((10.0, 10.0), (0, 720), &region), None);
    assert_eq!(
        map_surface_to_region((f64::NAN, 10.0), (1280, 720), &region),
        None
    );

    let px = map_surface_to_stream_pixels((640.0, 360.0), (1280, 720), (2560, 1440)).expect("px");
    assert_eq!(px, (1280.0, 720.0));

    // Remote cursor at (200, 100) with hotspot (10, 20) in a 2000x1000 stream
    // rendered into a 1000x500 HiDPI surface -> top-left (190, 80) * 0.5 = (95, 40).
    assert_eq!(
        map_cursor_to_surface(200, 100, 10, 20, (2000, 1000), (1000, 500)),
        (95, 40)
    );
}

#[test]
fn plan_scroll_frame_enforces_ei_mutual_exclusion() {
    // Wheel tick uses scroll_discrete only and suppresses stop on the moving Y axis.
    let wheel = plan_scroll_frame(0.0, 15.0, 0, 120, 0, 1, true, true);
    assert_eq!(wheel.discrete, Some((0, 120)));
    assert_eq!(wheel.continuous, None);
    assert_eq!(wheel.stop, Some((true, false)));

    // Continuous touchpad motion suppresses stop on moving axis, preserves orthogonal stop.
    let touch = plan_scroll_frame(4.5, 0.0, 0, 0, 0, 0, true, true);
    assert_eq!(touch.discrete, None);
    assert_eq!(touch.continuous, Some((4.5, 0.0)));
    assert_eq!(touch.stop, Some((false, true)));

    // Pure stop frame.
    let stop_only = plan_scroll_frame(0.0, 0.0, 0, 0, 0, 0, false, true);
    assert_eq!(stop_only.discrete, None);
    assert_eq!(stop_only.continuous, None);
    assert_eq!(stop_only.stop, Some((false, true)));
}

#[test]
fn cursor_divergence_tracker_hides_matching_and_shows_divergent_or_unhovered() {
    let mut tracker = CursorDivergenceTracker::new(4.0, Duration::from_millis(80));
    let t0 = BootTime::from_duration(Duration::from_millis(1_000));

    // Local pointer is outside window -> show remote cursor when visible.
    assert!(tracker.on_remote_cursor(1, 500, 300, true, t0));
    // Remote cursor hidden -> hide subsurface.
    assert!(!tracker.on_remote_cursor(1, 500, 300, false, t0));

    // Local pointer enters and injects (500, 300); remote reports (502, 299) -> within 4 px -> hidden.
    assert!(!tracker.record_injected_position(1, 500.0, 300.0, t0));
    assert!(!tracker.on_remote_cursor(1, 502, 299, true, t0 + Duration::from_millis(10)));

    // Fast local sweep to (700, 300) at t0+20ms; stale in-flight remote cursor
    // at (500, 300) arriving at t0+35ms matches recent trail inside settle grace -> stays hidden.
    assert!(!tracker.record_injected_position(1, 700.0, 300.0, t0 + Duration::from_millis(20),));
    assert!(!tracker.on_remote_cursor(1, 500, 300, true, t0 + Duration::from_millis(35)));

    // After settle grace elapses (t0+150ms), remote cursor still stuck at (500, 300)
    // diverges from latest (700, 300) -> show subsurface!
    assert!(tracker.on_remote_cursor(1, 500, 300, true, t0 + Duration::from_millis(150)));

    // Remote catches up to (701, 300) -> converges and hides again.
    assert!(!tracker.on_remote_cursor(1, 701, 300, true, t0 + Duration::from_millis(160)));

    // Remote app warps cursor to (100, 100) while local pointer is still at (700, 300) -> show!
    assert!(tracker.on_remote_cursor(1, 100, 100, true, t0 + Duration::from_millis(170)));

    // Pointer leaves window -> keep showing remote cursor.
    assert!(tracker.on_pointer_leave(1, t0 + Duration::from_millis(180)));

    // Relative motion clears absolute predictions so remote cursor is shown.
    assert!(!tracker.record_injected_position(1, 100.0, 100.0, t0 + Duration::from_millis(190),));
    assert!(tracker.record_relative_motion(1, t0 + Duration::from_millis(200)));
}

#[test]
#[cfg_attr(miri, ignore)]
fn eis_client_handshake_and_input_roundtrip_against_in_process_eis_server() {
    use std::os::fd::OwnedFd;

    use reis::eis;
    use reis::handshake::EisHandshaker;
    use reis::request::EisRequest;
    use reis::request::EisRequestConverter;

    let (server_sock, client_sock) = UnixStream::pair().expect("unix socket pair");
    let server_ctx = eis::Context::new(server_sock).expect("eis server context");
    let mut server_handshaker = EisHandshaker::new(&server_ctx, 1);

    let mut client = EisClient::new(
        OwnedFd::from(client_sock),
        vec![StreamMapping {
            stream_id: 7,
            stream_index: 0,
            mapping_id: Some("map-dp1".to_string()),
            portal_position: Some((1920, 0)),
            portal_size: Some((2560, 1440)),
        }],
    )
    .expect("eis client");

    // Step 1: client reads server's handshake_version and sends handshake requests.
    assert_eq!(client.poll_readable(), EisPollStatus::Active);

    // Step 2: server completes handshake.
    server_ctx.read().expect("server read handshake");
    let mut handshake_resp = None;
    while let Some(PendingRequestResult::Request(req)) = server_ctx.pending_request() {
        if let Some(resp) = server_handshaker
            .handle_request(req)
            .expect("server handshake")
        {
            handshake_resp = Some(resp);
        }
    }
    let resp = handshake_resp.expect("handshake should complete");
    assert_eq!(resp.name.as_deref(), Some("wprs-shadow"));
    assert_eq!(resp.context_type, eis::handshake::ContextType::Sender);

    let mut converter = EisRequestConverter::new(&server_ctx, resp, 10);
    let all_caps = BitFlags::from(DeviceCapability::Pointer)
        | DeviceCapability::PointerAbsolute
        | DeviceCapability::Keyboard
        | DeviceCapability::Button
        | DeviceCapability::Scroll
        | DeviceCapability::Touch;
    let seat = converter.handle().add_seat(Some("default"), all_caps);
    converter.handle().flush().expect("server flush seat");

    // Step 3: client receives Connection + SeatAdded and binds capabilities.
    assert_eq!(client.poll_readable(), EisPollStatus::Active);

    // Step 4: server receives Bind, creates virtual device with region + mapping_id, resumes it.
    server_ctx.read().expect("server read bind");
    while let Some(PendingRequestResult::Request(req)) = server_ctx.pending_request() {
        converter.handle_request(req).expect("handle bind");
    }
    let mut saw_bind = false;
    while let Some(req) = converter.next_request() {
        if matches!(req, EisRequest::Bind(_)) {
            saw_bind = true;
        }
    }
    assert!(saw_bind, "client must bind seat capabilities");

    let device = seat.add_device(
        Some("virtual-input"),
        eis::device::DeviceType::Virtual,
        all_caps,
        |dev| {
            dev.device().region_mapping_id("map-dp1");
            dev.device().region(1920, 0, 2560, 1440, 1.0);
        },
    );
    device.resumed();
    converter.handle().flush().expect("server flush device");

    // Step 5: client receives DeviceAdded + DeviceResumed and starts emulating.
    assert_eq!(client.poll_readable(), EisPollStatus::Active);
    assert!(client.has_resumed_devices());

    // Inject pointer motion, button, scroll, keyboard key, then release_all_keys.
    assert!(client.inject_pointer_motion_absolute(7, (640.0, 360.0), (1280, 720), 1000));
    assert!(client.inject_pointer_button(272, true, 1001));
    assert!(client.inject_pointer_scroll(
        plan_scroll_frame(0.0, 0.0, 0, 120, 0, 0, false, false),
        1002,
    ));
    assert!(client.inject_keyboard_key(30, true, 1003));
    client.release_all_keys(1004);
    client.shutdown(1005);

    server_ctx.read().expect("server read input events");
    while let Some(PendingRequestResult::Request(req)) = server_ctx.pending_request() {
        converter.handle_request(req).expect("handle input");
    }

    let mut saw_abs = false;
    let mut saw_btn = false;
    let mut saw_scroll = false;
    let mut key_presses = 0;
    let mut key_releases = 0;
    let mut saw_disconnect = false;
    while let Some(req) = converter.next_request() {
        match req {
            EisRequest::PointerMotionAbsolute(ev) => {
                assert!((ev.dx_absolute - 3200.0).abs() < 0.01);
                assert!((ev.dy_absolute - 720.0).abs() < 0.01);
                saw_abs = true;
            },
            EisRequest::Button(ev) => {
                if ev.button == 272 && ev.state == ButtonState::Press {
                    saw_btn = true;
                }
            },
            EisRequest::ScrollDiscrete(ev) => {
                assert_eq!((ev.discrete_dx, ev.discrete_dy), (0, 120));
                saw_scroll = true;
            },
            EisRequest::KeyboardKey(ev) => {
                assert_eq!(ev.key, 30);
                if ev.state == KeyState::Press {
                    key_presses += 1;
                } else {
                    key_releases += 1;
                }
            },
            EisRequest::Disconnect => saw_disconnect = true,
            _ => {},
        }
    }
    assert!(saw_abs);
    assert!(saw_btn);
    assert!(saw_scroll);
    assert_eq!(key_presses, 1);
    assert_eq!(key_releases, 1);
    assert!(saw_disconnect);
}
