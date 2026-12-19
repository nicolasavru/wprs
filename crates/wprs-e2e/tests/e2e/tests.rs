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

//! End-to-end integration tests exercising `RemoteApp <-> wprsd <-> Unix socket <-> wprsc <-> MockHost`.

#![cfg_attr(miri, allow(dead_code, unused_imports))]

use std::env;
use std::fs;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
use std::net::Ipv4Addr;
use std::net::Shutdown;
use std::net::SocketAddrV4;
use std::net::TcpListener;
use std::net::TcpStream;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::process::Command;
use std::process::Output;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use nix::libc;
use nix::sys::stat::Mode;
use nix::time::ClockId;
use nix::time::clock_gettime;
use nix::unistd::mkfifo;
use smithay::backend::allocator::Format;
use smithay::backend::allocator::Fourcc;
use smithay::backend::allocator::Modifier;
use smithay::backend::input::Axis;
use smithay::input::dnd::DndAction as SmithayDndAction;
use smithay::input::pointer::CursorIcon;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2 as host_tablet_ring;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2 as host_tablet_strip;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2 as host_tablet_pad;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2 as host_tablet_tool;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2 as host_tablet;
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as HostDecoMode;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel as host_xdg_toplevel;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_shm as host_wl_shm;
use smithay::utils::Point;
use smithay::utils::Rectangle;
use smithay::utils::Size;
use smithay::wayland::background_effect::Capability as BackgroundEffectCapability;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction as ClientDndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_v1::Type as ClientContentType;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as ClientCursorShape;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1::Mode as ClientDecoMode;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel as client_xdg_toplevel;
use url::Url;
use wayland_protocols_experimental::session_management::v1::client::xx_session_manager_v1::Error as ClientXxSessionManagerError;
use wayland_protocols_experimental::session_management::v1::client::xx_session_manager_v1::Reason as ClientXxSessionReason;
use wayland_protocols_experimental::session_management::v1::client::xx_session_v1::Error as ClientXxSessionError;
use wprs_protocol::args::AdaptiveHybridConfig;
use wprs_protocol::args::BorderWidth;
use wprs_protocol::args::DmabufConfig;
use wprs_protocol::args::DmabufMode;
use wprs_protocol::args::DoubleTapKey;
use wprs_protocol::args::FramerateSetting;
use wprs_protocol::args::HostColor;
use wprs_protocol::args::UngrabChord;
use wprs_protocol::args::VideoModeConfig;
use wprsc::client::ClientOptions;
use wprsc::client::HOST_FRAME_WITHHELD_THRESHOLD;
use wprsc::client::HeartbeatTickAction;
use wprsc::client::ReconnectConfig;
use wprs_protocol::host_color::derive_host_color;
use wprs_protocol::constants;
use wprs_protocol::control_server;
use wprs_protocol::file_dnd;
use wprs_protocol::file_dnd::FileDropMimeKind;
use wprs_protocol::file_dnd::MIME_GNOME_COPIED_FILES;
use wprs_protocol::file_dnd::MIME_URI_LIST;
use wprs_protocol::file_dnd::ParsedUriList;
use wprs_protocol::loopback_forward::LoopbackDialAddrs;
use wprs_protocol::selection::DataControlProtocol;
use wprs_protocol::serialization::ClientConnectOptions;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::DisconnectReason;
use wprs_protocol::serialization::OpenUrlRequest;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::ServerOptions;
use wprs_protocol::serialization::TileCacheConfig;
use wprs_protocol::serialization::TileCacheResumeToken;
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::geometry::Rectangle as WireRectangle;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::ContentType;
use wprs_protocol::serialization::wayland::DEFAULT_TOPLEVEL_ICON_SIZES;
use wprs_protocol::serialization::wayland::PointerConstraintKind;
use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
use wprs_protocol::serialization::wayland::RectangleKind;
use wprs_protocol::serialization::wayland::Region;
use wprs_protocol::serialization::wayland::SinglePixelBuffer;
use wprs_protocol::serialization::wayland::TextInputChangeCause;
use wprs_protocol::serialization::wayland::TextInputContentPurpose;
use wprs_protocol::serialization::wayland::TextInputContentType;
use wprs_protocol::serialization::wayland::TextInputSurroundingText;
use wprs_protocol::serialization::wayland::ToplevelIcon;
use wprs_protocol::serialization::wayland::ToplevelIconBuffer;
use wprs_protocol::state_dir;
use wprs_protocol::time::BootTime;
use wprs_protocol::transport::TransportEndpoint;
#[cfg(feature = "av1")]
use wprsd::video::tracker::ActiveVideoRegion;
#[cfg(feature = "av1")]
use wprsd::video::tracker::VideoRect;
use wprsc::xdg_session_protocol::client::xdg_session_manager_v1::Reason as ClientXdgSessionReason;
use wprsd::xdg_session_protocol::server::xdg_session_manager_v1::Reason as HostSessionReason;

use crate::harness::DEFAULT_TIMEOUT;
use crate::harness::E2eConfig;
use crate::harness::E2eHarness;
use crate::mock_host::HostCursorEvent;
use crate::mock_host::HostTabletFeedbackRecord;
use crate::mock_host::MockHost;
use crate::mock_host::MockHostDataControl;
use crate::remote_app::AppDndEvent;
use crate::remote_app::AppIdleNotifyEvent;
use crate::remote_app::AppIdleNotifyEventKind;
use crate::remote_app::AppKeyboardEvent;
use crate::remote_app::AppKeyboardShortcutsInhibitEvent;
use crate::remote_app::AppKeyboardShortcutsInhibitEventKind;
use crate::remote_app::AppPointerConstraintEventKind;
use crate::remote_app::AppPointerEvent;
use crate::remote_app::AppPointerGestureEvent;
use crate::remote_app::AppPresentationOutcome;
use crate::remote_app::AppRegistryEvent;
use crate::remote_app::AppRelativePointerEvent;
use crate::remote_app::AppSelectionFocusEvent;
use crate::remote_app::AppSessionConfigureTrace;
use crate::remote_app::AppSessionEvent;
use crate::remote_app::AppShmBuffer;
use crate::remote_app::AppTabletEvent;
use crate::remote_app::AppTextInputEvent;
use crate::remote_app::AppToplevel;
use crate::remote_app::AppTouchEvent;
use crate::remote_app::PopupPlacement;
use crate::remote_app::RemoteApp;

/// Generates a deterministic BGRA8888 (`Argb8888`) test frame with a smooth
/// gradient region on the left and sharp UI-like stripe/box geometry on the right.
fn make_mixed_frame(width: usize, height: usize, ui_split_x: usize, seed: u8) -> Vec<u8> {
    let mut buf = vec![0u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 4;
            if x < ui_split_x {
                let fx = (x as f64) / (ui_split_x.max(1) as f64);
                let fy = (y as f64) / (height.max(1) as f64);
                let r =
                    (128.0 + 80.0 * (fx * 5.0 + f64::from(seed)).sin() + 35.0 * (fy * 3.0).cos())
                        .clamp(8.0, 247.0) as u8;
                let g = (128.0
                    + 70.0 * (fy * 6.0 + f64::from(seed) * 0.5).sin()
                    + 40.0 * ((fx + fy) * 4.0).cos())
                .clamp(8.0, 247.0) as u8;
                let b = (128.0
                    + 75.0 * ((fx - fy) * 5.0 + f64::from(seed) * 0.3).cos()
                    + 30.0 * (fx * 9.0).sin())
                .clamp(8.0, 247.0) as u8;
                let a = if (y / 32) % 3 == 1 && (x / 32) % 2 == 0 {
                    180
                } else {
                    255
                };
                buf[idx] = b;
                buf[idx + 1] = g;
                buf[idx + 2] = r;
                buf[idx + 3] = a;
            } else {
                let in_glyph = (x % 8 == 1 || x % 8 == 2 || y % 12 == 2)
                    && ((x / 8 + y / 12 + usize::from(seed)) % 2 == 0);
                let px = if in_glyph {
                    [0x24, 0x22, 0x20, 0xFF]
                } else {
                    [0xFA, 0xF8, 0xF6, 0xFF]
                };
                buf[idx..idx + 4].copy_from_slice(&px);
            }
        }
    }
    buf
}

/// Generates a deterministic compact BGRA pattern for small surfaces, popups,
/// and subsurfaces.
fn make_pattern_frame(width: usize, height: usize, seed: u8) -> Vec<u8> {
    let mut buf = vec![0u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 4;
            buf[idx] = ((x * 5 + y * 3 + usize::from(seed) * 17) & 0xFF) as u8;
            buf[idx + 1] = ((x * 2 + y * 7 + usize::from(seed) * 29) & 0xFF) as u8;
            buf[idx + 2] = ((x * 11 + y + usize::from(seed) * 43) & 0xFF) as u8;
            buf[idx + 3] = 0xFF;
        }
    }
    buf
}

fn patch_ui_rect(
    buf: &mut [u8],
    width: usize,
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
    bg: [u8; 4],
    fg: [u8; 4],
) {
    for y in ry..ry + rh {
        for x in rx..rx + rw {
            let idx = (y * width + x) * 4;
            let px = if (x - rx).is_multiple_of(4) || (y - ry).is_multiple_of(4) {
                fg
            } else {
                bg
            };
            buf[idx..idx + 4].copy_from_slice(&px);
        }
    }
}

/// Creates a remote toplevel, waits for the host's initial configure, acks it,
/// attaches and commits an initial buffer, and waits until the mock host
/// receives commit #1.
fn map_initial_toplevel(
    h: &mut E2eHarness,
    title: &str,
    app_id: &str,
    decoration_mode: Option<ClientDecoMode>,
    width: i32,
    height: i32,
    pixels: &[u8],
) -> (AppToplevel, AppShmBuffer) {
    let host_idx = h.host.toplevel_count();
    let toplevel = h.app.create_toplevel(title, app_id, decoration_mode);
    let xdg_id = toplevel.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "initial toplevel configure", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == xdg_id)
    });
    let init_cfg = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_id)
        .expect("Initial toplevel configure must exist.")
        .clone();

    toplevel.xdg_surface.ack_configure(init_cfg.serial);
    toplevel
        .xdg_surface
        .set_window_geometry(0, 0, width, height);
    let buf = h
        .app
        .create_shm_buffer(width, height, wl_shm::Format::Argb8888, pixels);
    toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, width, height);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(DEFAULT_TIMEOUT, "initial toplevel buffer on host", |h| {
        h.host.toplevel_count() > host_idx
            && h.host
                .toplevel_buffer(host_idx)
                .is_some_and(|snap| snap.commit_count >= 1)
    });
    (toplevel, buf)
}

fn commit_toplevel_frame(
    h: &mut E2eHarness,
    toplevel: &AppToplevel,
    width: i32,
    height: i32,
    damage: (i32, i32, i32, i32),
    pixels: &[u8],
    expected_commit_count: usize,
) -> AppShmBuffer {
    let buf = h
        .app
        .create_shm_buffer(width, height, wl_shm::Format::Argb8888, pixels);
    toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
    toplevel
        .surface
        .damage_buffer(damage.0, damage.1, damage.2, damage.3);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        &format!("host toplevel commit #{expected_commit_count}"),
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|snap| snap.commit_count >= expected_commit_count)
        },
    );
    buf
}

fn fresh_registry_contains(h: &mut E2eHarness, interface: &str) -> bool {
    let (_reg, log) = h.app.create_tracked_registry();
    h.roundtrip_app();
    log.lock().unwrap().iter().any(
        |ev| matches!(ev, AppRegistryEvent::Global { interface: seen, .. } if seen == interface),
    )
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_surface_commits_lossless_and_partial_damage() {
    let mut h = E2eHarness::with_default_options("lossless-pixels");

    let (w, h_px, ui_split_x) = (384usize, 384usize, 256usize);
    let frame1 = make_mixed_frame(w, h_px, ui_split_x, 1);

    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Lossless Test Window",
        "org.wprs.e2e.lossless",
        Some(ClientDecoMode::ServerSide),
        w as i32,
        h_px as i32,
        &frame1,
    );

    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("Lossless Test Window"),
    );
    assert_eq!(
        h.host.toplevel_app_id(0).as_deref(),
        Some("org.wprs.e2e.lossless"),
    );
    assert_eq!(
        h.host.toplevel_requested_decoration_mode(0),
        Some(HostDecoMode::ServerSide),
    );
    let host_snap1 = h.host.toplevel_buffer(0).expect("Host frame 1 missing.");
    assert_eq!(
        (host_snap1.width, host_snap1.height),
        (w as i32, h_px as i32)
    );
    assert_eq!(host_snap1.format, host_wl_shm::Format::Argb8888);
    assert_eq!(
        host_snap1.pixels, frame1,
        "Frame 1 lossless pixel mismatch."
    );

    // Frame 2: incremental partial damage update.
    let mut frame2 = frame1.clone();
    patch_ui_rect(
        &mut frame2,
        w,
        48,
        80,
        112,
        72,
        [0x10, 0x90, 0xE0, 0xFF],
        [0xF0, 0xE8, 0xD0, 0xFF],
    );
    let _buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (48, 80, 112, 72),
        &frame2,
        2,
    );
    let host_snap2 = h.host.toplevel_buffer(0).expect("Host frame 2 missing.");
    assert_eq!(
        host_snap2.pixels, frame2,
        "Frame 2 incremental pixel mismatch."
    );

    // Frame 3: full redraw back to Frame 1 content.
    let _buf3 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 0, w as i32, h_px as i32),
        &frame1,
        3,
    );
    let host_snap3 = h.host.toplevel_buffer(0).expect("Host frame 3 missing.");
    assert_eq!(
        host_snap3.pixels, frame1,
        "Frame 3 switchback pixel mismatch.",
    );
}

fn assert_hybrid_frame_matches(
    got: &[u8],
    expected: &[u8],
    width: usize,
    height: usize,
    ui_split_x: usize,
    label: &str,
) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: buffer length mismatch."
    );

    let mut photo_abs_err: u64 = 0;
    let mut photo_channels: u64 = 0;
    let mut photo_max_err: u8 = 0;

    for y in 0..height {
        for x in 0..width {
            let off = (y * width + x) * 4;
            if x >= ui_split_x {
                assert_eq!(
                    &got[off..off + 4],
                    &expected[off..off + 4],
                    "{label}: text-safe UI pixel mismatch at ({x}, {y}).",
                );
            } else {
                // Alpha must stay strictly lossless even in Hybrid TurboJPEG tiles.
                assert_eq!(
                    got[off + 3],
                    expected[off + 3],
                    "{label}: alpha channel mismatch at ({x}, {y}).",
                );
                for ch in 0..3 {
                    let diff = got[off + ch].abs_diff(expected[off + ch]);
                    photo_abs_err += u64::from(diff);
                    photo_channels += 1;
                    photo_max_err = photo_max_err.max(diff);
                }
            }
        }
    }

    let mean_err = photo_abs_err as f64 / photo_channels.max(1) as f64;
    assert!(
        mean_err <= 8.0 && photo_max_err <= 40,
        "{label}: Hybrid photo error too high (mean={mean_err:.2}, max={photo_max_err}).",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_surface_commits_hybrid_textsafe_and_incremental() {
    let options = ClientOptions {
        compression_mode: CompressionMode::hybrid_default(),
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::new("hybrid-pixels", options);

    let (w, h_px, ui_split_x) = (384usize, 384usize, 256usize);
    let frame1 = make_mixed_frame(w, h_px, ui_split_x, 3);

    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Hybrid Test Window",
        "org.wprs.e2e.hybrid",
        Some(ClientDecoMode::ClientSide),
        w as i32,
        h_px as i32,
        &frame1,
    );

    let host_frame1 = h
        .host
        .toplevel_buffer(0)
        .expect("Host hybrid frame 1 missing.")
        .pixels
        .clone();
    assert_hybrid_frame_matches(&host_frame1, &frame1, w, h_px, ui_split_x, "Hybrid frame 1");
    assert_ne!(
        host_frame1, frame1,
        "Hybrid frame 1 photo region should exercise lossy TurboJPEG encoding.",
    );

    // Frame 2: incremental partial damage update inside the text-safe UI region (`x >= ui_split_x`).
    let mut frame2 = frame1.clone();
    patch_ui_rect(
        &mut frame2,
        w,
        ui_split_x + 16,
        64,
        96,
        80,
        [0x18, 0x20, 0x28, 0xFF],
        [0xFA, 0xF8, 0xF4, 0xFF],
    );
    let _buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        ((ui_split_x + 16) as i32, 64, 96, 80),
        &frame2,
        2,
    );
    let host_frame2 = h
        .host
        .toplevel_buffer(0)
        .expect("Host hybrid frame 2 missing.")
        .pixels
        .clone();
    assert_hybrid_frame_matches(&host_frame2, &frame2, w, h_px, ui_split_x, "Hybrid frame 2");
    // Untouched photo region (`x < ui_split_x`) must match Frame 1 bit-for-bit (zero generation loss).
    for y in 0..h_px {
        let row_start = y * w * 4;
        let row_end = (y * w + ui_split_x) * 4;
        assert_eq!(
            &host_frame2[row_start..row_end],
            &host_frame1[row_start..row_end],
            "Hybrid frame 2 untouched photo row {y} drifted.",
        );
    }

    // Reconnecting with a default lossless client resets `wprsd`'s session
    // compression mode back to bit-exact lossless.
    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd detaches hybrid client", |h| {
        !h.server.state().serializer.other_end_connected()
    });
    h.reconnect_client_on_fresh_host(ClientOptions::default());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh lossless host receives bit-exact resynced buffer",
        |h| h.host.toplevel_count() == 1 && h.host.toplevel_buffer(0).is_some(),
    );
    let lossless_resync = h
        .host
        .toplevel_buffer(0)
        .expect("Lossless resync buffer missing.")
        .pixels
        .clone();
    assert_eq!(
        lossless_resync, frame2,
        "Reconnecting a lossless client must reset session compression mode to bit-exact Lossless.",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_configure_and_resize_roundtrip() {
    let mut h = E2eHarness::with_default_options("configure-resize");

    let (w1, h1) = (240i32, 180i32);
    let pixels1 = make_pattern_frame(w1 as usize, h1 as usize, 11);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Resizable Window",
        "org.wprs.e2e.resize",
        None,
        w1,
        h1,
        &pixels1,
    );
    assert_eq!(
        h.host.toplevel_window_geometry(0),
        Some(Rectangle::new((0, 0).into(), (w1, h1).into())),
    );
    assert_eq!(
        h.host.toplevel_buffer(0).expect("Initial buffer.").pixels,
        pixels1,
    );

    // Mock host sends a resize configure with Activated + Maximized + Resizing.
    let (w2, h2) = (420i32, 300i32);
    let prev_cfg_count = h.app.state.toplevel_configures.len();
    h.host.send_toplevel_configure(
        0,
        Some((w2, h2)),
        &[
            host_xdg_toplevel::State::Activated,
            host_xdg_toplevel::State::Maximized,
            host_xdg_toplevel::State::Resizing,
        ],
    );

    h.pump_until(DEFAULT_TIMEOUT, "remote app resize configure", |h| {
        h.app.state.toplevel_configures.len() > prev_cfg_count
    });
    let resize_cfg = h
        .app
        .state
        .toplevel_configures
        .last()
        .expect("Resize configure missing.")
        .clone();
    assert_eq!((resize_cfg.width, resize_cfg.height), (w2, h2));
    assert!(
        resize_cfg
            .states
            .contains(&client_xdg_toplevel::State::Activated)
    );
    assert!(
        resize_cfg
            .states
            .contains(&client_xdg_toplevel::State::Maximized)
    );
    assert!(
        resize_cfg
            .states
            .contains(&client_xdg_toplevel::State::Resizing)
    );

    // Remote app acks configure, updates window geometry, and commits resized buffer.
    let pixels2 = make_pattern_frame(w2 as usize, h2 as usize, 22);
    toplevel.xdg_surface.ack_configure(resize_cfg.serial);
    toplevel.xdg_surface.set_window_geometry(0, 0, w2, h2);
    let _buf2 = commit_toplevel_frame(&mut h, &toplevel, w2, h2, (0, 0, w2, h2), &pixels2, 2);

    let host_snap = h.host.toplevel_buffer(0).expect("Resized host buffer.");
    assert_eq!((host_snap.width, host_snap.height), (w2, h2));
    assert_eq!(host_snap.pixels, pixels2, "Resized pixel parity mismatch.");
    assert_eq!(
        h.host.toplevel_window_geometry(0),
        Some(Rectangle::new((0, 0).into(), (w2, h2).into())),
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_drag_resize_pacing_coalesces_burst_and_flushes_on_commit_and_release() {
    let mut h = E2eHarness::with_default_options("drag-resize-pacing");

    // 1. Map toplevel and commit initial `320x240` buffer.
    let (w0, h0) = (320i32, 240i32);
    let pixels0 = make_pattern_frame(w0 as usize, h0 as usize, 15);
    let (toplevel, _buf0) = map_initial_toplevel(
        &mut h,
        "Drag Resize Window",
        "org.wprs.e2e.drag-resize",
        None,
        w0,
        h0,
        &pixels0,
    );
    let host_surface = h.host.toplevel_surface(0);
    let app_surface_id = toplevel.surface.id();
    let base_cfg_count = h.app.state.toplevel_configures.len();

    // 2. Host sends a burst of 6 `Resizing` configures while the remote app
    //    withholds commits. Follow with a FIFO pointer sentinel on the same
    //    `MockHost -> wprsc -> wprsd -> RemoteApp` channel to prove deterministically
    //    that all 6 host configures were processed by `wprsc` before asserting.
    let resizing_states = [
        host_xdg_toplevel::State::Activated,
        host_xdg_toplevel::State::Resizing,
    ];
    for &(w, h_px) in &[
        (360, 260),
        (400, 280),
        (440, 300),
        (480, 320),
        (520, 340),
        (560, 360),
    ] {
        h.host
            .send_toplevel_configure(0, Some((w, h_px)), &resizing_states);
    }
    h.host.pointer_motion(&host_surface, 17.0, 23.0);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "first resizing configure and burst sentinel on remote app",
        |h| {
            h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Enter { surface_id, x, y, .. }
                        if *surface_id == app_surface_id
                            && (*x - 17.0).abs() < 1e-3
                            && (*y - 23.0).abs() < 1e-3
                )
            })
        },
    );

    // 3. Remote app must have received ONLY the first resizing configure (`360x260`).
    let burst_cfgs = &h.app.state.toplevel_configures[base_cfg_count..];
    assert_eq!(
        burst_cfgs.len(),
        1,
        "Expected only 1 in-flight resizing configure from 6-configure burst, got: {burst_cfgs:?}",
    );
    let cfg_360 = burst_cfgs[0].clone();
    assert_eq!((cfg_360.width, cfg_360.height), (360, 260));
    assert!(
        cfg_360
            .states
            .contains(&client_xdg_toplevel::State::Resizing),
    );

    // 4. Remote app acks & commits `360x260` -> host receives exact `360x260`
    //    pixels and `wprsc` immediately flushes ONLY the coalesced latest
    //    resizing configure (`560x360`), skipping `400`, `440`, `480`, `520`.
    let pixels_360 = make_pattern_frame(360, 260, 25);
    toplevel.xdg_surface.ack_configure(cfg_360.serial);
    toplevel.xdg_surface.set_window_geometry(0, 0, 360, 260);
    let _buf_360 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        360,
        260,
        (0, 0, 360, 260),
        &pixels_360,
        2,
    );
    let host_snap2 = h
        .host
        .toplevel_buffer(0)
        .expect("Host 360x260 buffer missing.");
    assert_eq!((host_snap2.width, host_snap2.height), (360, 260));
    assert_eq!(host_snap2.pixels, pixels_360, "360x260 pixel mismatch.");

    // Send a FIFO sentinel after host observed commit #2 (`wprsc` already enqueued
    // the flushed `560x360` configure before flushing the commit to `MockHost`).
    h.host.pointer_motion(&host_surface, 41.0, 53.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "coalesced 560x360 configure and commit sentinel on remote app",
        |h| {
            h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Motion { x, y }
                        if (*x - 41.0).abs() < 1e-3 && (*y - 53.0).abs() < 1e-3
                )
            })
        },
    );

    let after_commit_cfgs = &h.app.state.toplevel_configures[base_cfg_count..];
    assert_eq!(
        after_commit_cfgs.len(),
        2,
        "Expected exactly [360x260, 560x360] after commit, got: {after_commit_cfgs:?}",
    );
    let cfg_560 = after_commit_cfgs[1].clone();
    assert_eq!((cfg_560.width, cfg_560.height), (560, 360));
    assert!(
        cfg_560
            .states
            .contains(&client_xdg_toplevel::State::Resizing),
    );

    // 5. While `560x360` is still in flight (no commit yet), host sends another
    //    `Resizing` configure (`600x380`) followed immediately by release
    //    (`!Resizing`, `620x400`). `wprsc` must immediately flush `620x400`
    //    without waiting for `560x360` to commit and drop `600x380`.
    h.host
        .send_toplevel_configure(0, Some((600, 380)), &resizing_states);
    h.host
        .send_toplevel_configure(0, Some((620, 400)), &[host_xdg_toplevel::State::Activated]);
    h.host.pointer_motion(&host_surface, 79.0, 83.0);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "release 620x400 configure and sentinel on remote app",
        |h| {
            h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Motion { x, y }
                        if (*x - 79.0).abs() < 1e-3 && (*y - 83.0).abs() < 1e-3
                )
            })
        },
    );

    let after_release_cfgs = &h.app.state.toplevel_configures[base_cfg_count..];
    assert_eq!(
        after_release_cfgs.len(),
        3,
        "Expected exactly [360x260, 560x360, 620x400] after release, got: {after_release_cfgs:?}",
    );
    let cfg_620 = after_release_cfgs[2].clone();
    assert_eq!((cfg_620.width, cfg_620.height), (620, 400));
    assert!(
        cfg_620
            .states
            .contains(&client_xdg_toplevel::State::Activated),
    );
    assert!(
        !cfg_620
            .states
            .contains(&client_xdg_toplevel::State::Resizing),
    );

    // App commits `620x400` and host verifies bit-exact pixels and geometry;
    // committing must also NOT resurrect the dropped `600x380` configure.
    let pixels_620 = make_pattern_frame(620, 400, 35);
    toplevel.xdg_surface.ack_configure(cfg_620.serial);
    toplevel.xdg_surface.set_window_geometry(0, 0, 620, 400);
    let _buf_620 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        620,
        400,
        (0, 0, 620, 400),
        &pixels_620,
        3,
    );
    let host_snap3 = h
        .host
        .toplevel_buffer(0)
        .expect("Host 620x400 buffer missing.");
    assert_eq!((host_snap3.width, host_snap3.height), (620, 400));
    assert_eq!(host_snap3.pixels, pixels_620, "620x400 pixel mismatch.");
    assert_eq!(
        h.host.toplevel_window_geometry(0),
        Some(Rectangle::new((0, 0).into(), (620, 400).into())),
    );

    h.host.pointer_motion(&host_surface, 91.0, 97.0);
    h.pump_until(DEFAULT_TIMEOUT, "post-release commit sentinel", |h| {
        h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::Motion { x, y }
                    if (*x - 91.0).abs() < 1e-3 && (*y - 97.0).abs() < 1e-3
            )
        })
    });
    assert_eq!(
        h.app.state.toplevel_configures.len(),
        base_cfg_count + 3,
        "Post-release commit must not emit a stale queued configure.",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_subsurfaces_sync_desync_and_position() {
    let mut h = E2eHarness::with_default_options("subsurfaces");

    let parent_pixels = make_pattern_frame(320, 240, 5);
    let (parent, _parent_buf) = map_initial_toplevel(
        &mut h,
        "Subsurface Parent",
        "org.wprs.e2e.subsurface",
        None,
        320,
        240,
        &parent_pixels,
    );
    let host_parent_id = h.host.toplevel_surface(0).id();

    // Synchronized child placed ABOVE parent at (30, 40).
    let child_sync = h.app.create_subsurface(&parent.surface, 30, 40, true);
    child_sync.subsurface.place_above(&parent.surface);
    let sync_pixels = make_pattern_frame(96, 64, 33);
    let sync_buf = h
        .app
        .create_shm_buffer(96, 64, wl_shm::Format::Argb8888, &sync_pixels);
    child_sync.surface.attach(Some(&sync_buf.wl_buffer), 0, 0);
    child_sync.surface.damage_buffer(0, 0, 96, 64);
    child_sync.surface.commit();
    h.app.flush();

    // Pump full roundtrips without committing parent: synchronized child's buffer
    // must NOT be committed on the host before the parent commits.
    for _ in 0..3 {
        h.roundtrip_app();
        h.pump_once();
    }
    let has_any_child_buffer = h
        .host
        .state
        .surfaces
        .iter()
        .any(|(id, rec)| *id != host_parent_id && rec.buffer.is_some());
    assert!(
        !has_any_child_buffer,
        "Synchronized subsurface buffer appeared on mock host before parent commit.",
    );

    // Commit parent to flush synchronized child and its position.
    parent.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "synchronized subsurface committed on host",
        |h| {
            let z = h.host.toplevel_z_order(0);
            z.len() == 2
                && z.iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.buffer.is_some())
                })
        },
    );

    let z_order = h.host.toplevel_z_order(0).to_vec();
    let host_sync_id = z_order
        .iter()
        .find(|id| **id != host_parent_id)
        .expect("Missing host record for child_sync.")
        .clone();
    let host_sync = h
        .host
        .surface_record(&host_sync_id)
        .expect("Missing host record for child_sync.");
    assert_eq!(host_sync.subsurface_location, Some((30, 40)));
    assert_eq!(host_sync.subsurface_sync, Some(true));
    assert_eq!(
        host_sync
            .buffer
            .as_ref()
            .expect("child_sync buffer.")
            .pixels,
        sync_pixels,
    );

    // Desynchronized child: attach + commit once with parent to establish
    // initial role/position, then commit a second buffer WITHOUT committing parent.
    let child_desync = h.app.create_subsurface(&parent.surface, 120, 80, false);
    child_desync.subsurface.place_above(&child_sync.surface);
    let desync_pixels1 = make_pattern_frame(80, 60, 55);
    let desync_buf1 = h
        .app
        .create_shm_buffer(80, 60, wl_shm::Format::Argb8888, &desync_pixels1);
    child_desync
        .surface
        .attach(Some(&desync_buf1.wl_buffer), 0, 0);
    child_desync.surface.damage_buffer(0, 0, 80, 60);
    child_desync.surface.commit();
    parent.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "desynchronized subsurface mapped on host",
        |h| {
            let z = h.host.toplevel_z_order(0);
            z.len() == 3
                && z.iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.buffer.is_some())
                })
        },
    );
    let host_desync_id = h
        .host
        .toplevel_z_order(0)
        .iter()
        .find(|id| **id != host_parent_id && **id != host_sync_id)
        .expect("Missing host desync id.")
        .clone();
    let host_desync_rec = h
        .host
        .surface_record(&host_desync_id)
        .expect("Missing host desync record.");
    assert_eq!(host_desync_rec.subsurface_location, Some((120, 80)));
    assert_eq!(host_desync_rec.subsurface_sync, Some(false));
    assert_eq!(
        host_desync_rec
            .buffer
            .as_ref()
            .expect("desync buffer 1.")
            .pixels,
        desync_pixels1,
    );

    // Commit frame #2 on desynchronized child WITHOUT committing parent.
    let desync_pixels2 = make_pattern_frame(80, 60, 66);
    let desync_buf2 = h
        .app
        .create_shm_buffer(80, 60, wl_shm::Format::Argb8888, &desync_pixels2);
    let prev_parent_commits = h
        .host
        .toplevel_buffer(0)
        .expect("Parent buffer.")
        .commit_count;
    let prev_desync_commits = host_desync_rec
        .buffer
        .as_ref()
        .expect("Desync buffer 1.")
        .commit_count;
    child_desync
        .surface
        .attach(Some(&desync_buf2.wl_buffer), 0, 0);
    child_desync.surface.damage_buffer(0, 0, 80, 60);
    child_desync.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "desynchronized subsurface independent frame #2 on host",
        |h| {
            h.host
                .surface_record(&host_desync_id)
                .and_then(|rec| rec.buffer.as_ref())
                .is_some_and(|snap| snap.commit_count > prev_desync_commits)
        },
    );
    assert_eq!(
        h.host
            .surface_record(&host_desync_id)
            .and_then(|rec| rec.buffer.as_ref())
            .expect("Desync buffer 2.")
            .pixels,
        desync_pixels2,
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Parent buffer.")
            .commit_count,
        prev_parent_commits,
        "Parent must not need a commit to flush a desynchronized subsurface.",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_popup_configure_pixels_and_reposition() {
    let mut h = E2eHarness::with_default_options("popup");

    let parent_pixels = make_pattern_frame(320, 240, 7);
    let (parent, _parent_buf) = map_initial_toplevel(
        &mut h,
        "Popup Parent",
        "org.wprs.e2e.popup",
        None,
        320,
        240,
        &parent_pixels,
    );

    let initial_placement = PopupPlacement {
        width: 120,
        height: 80,
        anchor_x: 10,
        anchor_y: 20,
        anchor_w: 40,
        anchor_h: 30,
        offset_x: 5,
        offset_y: 7,
    };
    // BottomLeft anchor of (10, 20, 40, 30) is (10, 50); BottomRight gravity + offset (5, 7) => (15, 57).
    let expected_initial_geo = Rectangle::new((15, 57).into(), (120, 80).into());

    let popup = h.app.create_popup(&parent.xdg_surface, initial_placement);
    let popup_xdg_id = popup.xdg_surface.id();

    h.pump_until(DEFAULT_TIMEOUT, "initial popup configure", |h| {
        h.app
            .state
            .popup_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == popup_xdg_id)
    });
    let init_cfg = h.app.state.popup_configures[0].clone();
    assert_eq!(
        (init_cfg.x, init_cfg.y, init_cfg.width, init_cfg.height),
        (15, 57, 120, 80),
    );

    let popup_pixels1 = make_pattern_frame(120, 80, 71);
    popup.xdg_surface.ack_configure(init_cfg.serial);
    popup.xdg_surface.set_window_geometry(0, 0, 120, 80);
    let popup_buf1 = h
        .app
        .create_shm_buffer(120, 80, wl_shm::Format::Argb8888, &popup_pixels1);
    popup.surface.attach(Some(&popup_buf1.wl_buffer), 0, 0);
    popup.surface.damage_buffer(0, 0, 120, 80);
    popup.surface.commit();
    h.app.flush();

    h.pump_until(DEFAULT_TIMEOUT, "popup buffer #1 on mock host", |h| {
        h.host.popup_count() == 1
            && h.host
                .popup_buffer(0)
                .is_some_and(|snap| snap.commit_count >= 1)
    });
    assert_eq!(h.host.popup_geometry(0), expected_initial_geo);
    assert_eq!(
        h.host.popup_buffer(0).expect("Popup buffer #1.").pixels,
        popup_pixels1,
    );

    // Reposition popup and verify reposition configure + new buffer.
    let reposition_placement = PopupPlacement {
        width: 140,
        height: 90,
        anchor_x: 10,
        anchor_y: 20,
        anchor_w: 40,
        anchor_h: 30,
        offset_x: 20,
        offset_y: 15,
    };
    let expected_reposition_geo = Rectangle::new((30, 65).into(), (140, 90).into());
    h.app.reposition_popup(&popup, reposition_placement, 77);

    h.pump_until(DEFAULT_TIMEOUT, "popup reposition reaches mock host", |h| {
        !h.host.state.popup_reposition_requests.is_empty()
            && h.app
                .state
                .popup_configures
                .iter()
                .any(|cfg| cfg.reposition_token == Some(77))
    });
    let repo_cfg = h
        .app
        .state
        .popup_configures
        .iter()
        .rfind(|cfg| cfg.reposition_token == Some(77))
        .expect("Popup reposition configure missing.")
        .clone();
    assert_eq!(
        h.host.state.popup_reposition_requests[0].1,
        expected_reposition_geo
    );

    let popup_pixels2 = make_pattern_frame(140, 90, 72);
    popup.xdg_surface.ack_configure(repo_cfg.serial);
    popup.xdg_surface.set_window_geometry(0, 0, 140, 90);
    let popup_buf2 = h
        .app
        .create_shm_buffer(140, 90, wl_shm::Format::Argb8888, &popup_pixels2);
    popup.surface.attach(Some(&popup_buf2.wl_buffer), 0, 0);
    popup.surface.damage_buffer(0, 0, 140, 90);
    popup.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "repositioned popup buffer #2 on host",
        |h| {
            h.host
                .popup_buffer(0)
                .is_some_and(|snap| snap.commit_count >= 2)
        },
    );
    assert_eq!(h.host.popup_geometry(0), expected_reposition_geo);
    assert_eq!(
        h.host.popup_buffer(0).expect("Popup buffer #2.").pixels,
        popup_pixels2,
    );

    // Host dismissal (`xdg_popup.popup_done`) reaches the remote app.
    h.host.dismiss_popup(0);
    h.pump_until(DEFAULT_TIMEOUT, "popup_done reaches remote app", |h| {
        h.app.state.popup_done_surfaces.contains(&popup_xdg_id)
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_input_pointer_keyboard_modifiers_and_focus() {
    const BTN_LEFT: u32 = 0x110;
    const KEY_A: u32 = 30;

    let mut h = E2eHarness::with_default_options("input");

    let pixels = make_pattern_frame(320, 240, 19);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Input Window",
        "org.wprs.e2e.input",
        None,
        320,
        240,
        &pixels,
    );
    let app_surface_id = toplevel.surface.id();
    let host_surface = h.host.toplevel_surface(0);

    // Pointer enter at (25.5, 40.25).
    h.host.pointer_motion(&host_surface, 25.5, 40.25);
    h.pump_until(DEFAULT_TIMEOUT, "pointer enter on remote app", |h| {
        h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::Enter { surface_id, x, y, .. }
                    if *surface_id == app_surface_id
                        && (*x - 25.5).abs() < 1e-3
                        && (*y - 40.25).abs() < 1e-3
            )
        })
    });

    // Pointer motion to (110.75, 88.5).
    h.host.pointer_motion(&host_surface, 110.75, 88.5);
    h.pump_until(DEFAULT_TIMEOUT, "pointer motion on remote app", |h| {
        h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::Motion { x, y }
                    if (*x - 110.75).abs() < 1e-3 && (*y - 88.5).abs() < 1e-3
            )
        })
    });

    // Pointer button press & release.
    h.host.pointer_button(BTN_LEFT, true);
    h.pump_until(DEFAULT_TIMEOUT, "pointer button press", |h| {
        h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::Button {
                    button: BTN_LEFT,
                    pressed: true,
                    ..
                }
            )
        })
    });

    h.host.pointer_button(BTN_LEFT, false);
    h.pump_until(DEFAULT_TIMEOUT, "pointer button release", |h| {
        h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::Button {
                    button: BTN_LEFT,
                    pressed: false,
                    ..
                }
            )
        })
    });

    // Pointer vertical scroll axis with v120.
    h.host.pointer_axis_v120(Axis::Vertical, 15.0, 120);
    h.pump_until(DEFAULT_TIMEOUT, "pointer axis_value120", |h| {
        h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::AxisValue120 {
                    axis: wl_pointer::Axis::VerticalScroll,
                    value120: 120,
                }
            )
        })
    });
    assert!(
        h.app.state.pointer_events.iter().any(|ev| matches!(
            ev,
            AppPointerEvent::Axis {
                axis: wl_pointer::Axis::VerticalScroll,
                value,
            } if (*value - 15.0).abs() < 1e-2
        )),
        "Expected matching wl_pointer.axis event alongside axis_value120.",
    );

    // Keyboard focus enter.
    h.host.keyboard_focus(Some(&host_surface));
    h.pump_until(DEFAULT_TIMEOUT, "keyboard enter on remote app", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
            )
        })
    });

    // Keyboard CapsLock modifier update (locked = 2).
    h.host.keyboard_set_modifiers(0, 0, 2, 0);
    h.pump_until(DEFAULT_TIMEOUT, "keyboard modifiers update", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Modifiers {
                    locked: 2,
                    group: 0,
                    ..
                }
            )
        })
    });

    // Keyboard key press & release.
    h.host.keyboard_key(KEY_A, true);
    h.pump_until(DEFAULT_TIMEOUT, "keyboard key press", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_A,
                    pressed: true,
                    ..
                }
            )
        })
    });

    h.host.keyboard_key(KEY_A, false);
    h.pump_until(DEFAULT_TIMEOUT, "keyboard key release", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_A,
                    pressed: false,
                    ..
                }
            )
        })
    });

    // Keyboard focus leave.
    h.host.keyboard_focus(None);
    h.pump_until(DEFAULT_TIMEOUT, "keyboard leave on remote app", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Leave { surface_id, serial: _ } if *surface_id == app_surface_id
            )
        })
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_clipboard_bidirectional_and_dnd_roundtrip() {
    const KEY_C: u32 = 46;
    const MIME_UTF8: &str = "text/plain;charset=utf-8";
    const MIME_PLAIN: &str = "text/plain";

    let mut h = E2eHarness::with_default_options("clipboard-dnd");

    let pixels = make_pattern_frame(256, 256, 31);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Data Transfer Window",
        "org.wprs.e2e.data",
        None,
        256,
        256,
        &pixels,
    );
    let app_surface_id = toplevel.surface.id();
    let host_surface = h.host.toplevel_surface(0);

    // Focus keyboard and send a key press so `wprsc` acquires a valid implicit
    // grab serial and `wprsd` sets data-device focus on the remote app client.
    h.host.keyboard_focus(Some(&host_surface));
    h.pump_until(DEFAULT_TIMEOUT, "keyboard enter for clipboard", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
            )
        })
    });
    h.host.keyboard_key(KEY_C, true);
    h.pump_until(DEFAULT_TIMEOUT, "key press serial for clipboard", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_C,
                    pressed: true,
                    ..
                }
            )
        })
    });
    let key_serial = h
        .app
        .state
        .keyboard_events
        .iter()
        .find_map(|ev| match ev {
            AppKeyboardEvent::Key {
                serial,
                key: KEY_C,
                pressed: true,
            } => Some(*serial),
            _ => None,
        })
        .expect("Key press serial missing.");
    h.host.keyboard_key(KEY_C, false);

    // 1. Clipboard: Remote App -> Mock Host (150 KiB multi-chunk payload).
    let app_clipboard_payload: Vec<u8> = (0..150 * 1024)
        .map(|i| b'A' + ((i * 7 + (i >> 8)) % 26) as u8)
        .collect();
    let _app_source =
        h.app
            .set_clipboard_selection(MIME_UTF8, app_clipboard_payload.clone(), key_serial);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "mock host receives client clipboard selection",
        |h| {
            h.host
                .client_clipboard_mime_types()
                .is_some_and(|mimes| mimes.iter().any(|m| m == MIME_UTF8))
        },
    );
    let mut host_reader = h.host.request_client_clipboard(MIME_UTF8);
    let host_received = h.read_pipe_to_end(&mut host_reader, "host reads remote app clipboard");
    assert_eq!(
        host_received, app_clipboard_payload,
        "Remote-to-host clipboard bytes mismatch.",
    );

    // 2. Clipboard: Mock Host -> Remote App (150 KiB distinct multi-chunk payload).
    // Clear the self-offer delivered by `wprsd` during step 1 so `pump_until`
    // waits specifically for the fresh host clipboard offer.
    h.app.state.selection_offer = None;
    let host_clipboard_payload: Vec<u8> = (0..150 * 1024)
        .map(|i| b'a' + ((i * 11 + (i >> 7) + 3) % 26) as u8)
        .collect();
    h.host
        .set_host_clipboard(vec![MIME_UTF8.to_string()], host_clipboard_payload.clone());

    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives host clipboard offer",
        |h| {
            h.app
                .state
                .selection_offer
                .as_ref()
                .is_some_and(|offer| offer.mime_types.iter().any(|m| m == MIME_UTF8))
        },
    );
    let mut app_reader = h.app.receive_selection_offer(MIME_UTF8);
    let app_received = h.read_pipe_to_end(&mut app_reader, "remote app reads host clipboard");
    assert_eq!(
        app_received, host_clipboard_payload,
        "Host-to-remote clipboard bytes mismatch.",
    );

    // 3. Drag-and-Drop: Mock Host -> Remote App (enter, accept/actions, motion, drop, receive, finish).
    let dnd_payload: Vec<u8> = (0..80 * 1024)
        .map(|i| b'0' + ((i * 5 + (i >> 6)) % 10) as u8)
        .collect();
    let dnd_handle = h.host.start_host_dnd(
        vec![MIME_PLAIN.to_string()],
        &[SmithayDndAction::Copy],
        dnd_payload.clone(),
    );
    h.host.pointer_motion(&host_surface, 32.0, 48.0);

    h.pump_until(DEFAULT_TIMEOUT, "remote app receives DnD enter", |h| {
        h.app.state.dnd_events.iter().any(|ev| {
            matches!(
                ev,
                AppDndEvent::Enter { surface_id, mime_types, .. }
                    if *surface_id == app_surface_id
                        && mime_types.iter().any(|m| m == MIME_PLAIN)
            )
        })
    });
    let enter_serial = h
        .app
        .state
        .dnd_events
        .iter()
        .find_map(|ev| match ev {
            AppDndEvent::Enter { serial, x, y, .. } => {
                assert!((*x - 32.0).abs() < 1e-3 && (*y - 48.0).abs() < 1e-3);
                Some(*serial)
            },
            _ => None,
        })
        .expect("DnD enter event missing.");

    h.app
        .accept_dnd_offer(enter_serial, MIME_PLAIN, ClientDndAction::Copy);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host DnD accept and Copy action negotiated",
        |h| {
            dnd_handle.accepted_mime().as_deref() == Some(MIME_PLAIN)
                && dnd_handle.chosen_action() == SmithayDndAction::Copy
                && h.app
                    .state
                    .dnd_events
                    .iter()
                    .any(|ev| matches!(ev, AppDndEvent::Action(ClientDndAction::Copy)))
        },
    );

    // Motion during drag.
    h.host.pointer_motion(&host_surface, 64.0, 96.0);
    h.pump_until(DEFAULT_TIMEOUT, "remote app receives DnD motion", |h| {
        h.app.state.dnd_events.iter().any(|ev| {
            matches!(
                ev,
                AppDndEvent::Motion { x, y }
                    if (*x - 64.0).abs() < 1e-3 && (*y - 96.0).abs() < 1e-3
            )
        })
    });

    // Drop and read payload end-to-end.
    h.host.dnd_drop();
    h.pump_until(DEFAULT_TIMEOUT, "remote app receives DnD drop", |h| {
        dnd_handle.dropped()
            && h.app
                .state
                .dnd_events
                .iter()
                .any(|ev| matches!(ev, AppDndEvent::Drop))
    });
    assert_eq!(h.host.state.last_dnd_drop_validated, Some(true));

    let mut dnd_reader = h.app.receive_dnd_offer(MIME_PLAIN);
    let dropped_bytes = h.read_pipe_to_end(&mut dnd_reader, "remote app reads DnD payload");
    assert_eq!(
        dropped_bytes, dnd_payload,
        "Host-to-remote DnD payload mismatch.",
    );

    h.app.finish_dnd_offer();
    h.pump_until(DEFAULT_TIMEOUT, "host DnD source observes finished", |_| {
        dnd_handle.finished()
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_primary_selection_bidirectional() {
    const MIME_UTF8: &str = "text/plain;charset=utf-8";
    const BTN_LEFT: u32 = 0x110;

    let mut h = E2eHarness::with_default_options("primary-selection");

    let pixels = make_pattern_frame(320, 240, 31);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Primary Selection Window",
        "org.wprs.e2e.primary",
        None,
        320,
        240,
        &pixels,
    );
    let app_surface_id = toplevel.surface.id();
    let host_surface = h.host.toplevel_surface(0);

    // Focus keyboard and click pointer so `wprsd` maps the pointer press serial
    // and `wprsc` records an implicit grab serial for primary selection.
    h.host.keyboard_focus(Some(&host_surface));
    h.host.pointer_motion(&host_surface, 20.0, 20.0);
    h.host.pointer_button(BTN_LEFT, true);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "pointer press serial for primary selection",
        |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Button {
                        button: BTN_LEFT,
                        pressed: true,
                        ..
                    }
                )
            })
        },
    );
    let press_serial = h
        .app
        .state
        .pointer_events
        .iter()
        .find_map(|ev| match *ev {
            AppPointerEvent::Button {
                serial,
                button: BTN_LEFT,
                pressed: true,
            } => Some(serial),
            _ => None,
        })
        .expect("Pointer press serial missing.");
    h.host.pointer_button(BTN_LEFT, false);

    // 1. Primary selection: Remote App -> Mock Host (150 KiB multi-chunk payload).
    let app_primary_payload: Vec<u8> = (0..150 * 1024)
        .map(|i| b'A' + ((i * 13 + (i >> 7)) % 26) as u8)
        .collect();
    let _app_primary_source =
        h.app
            .set_primary_selection(MIME_UTF8, app_primary_payload.clone(), press_serial);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "mock host receives client primary selection",
        |h| {
            h.host
                .client_primary_mime_types()
                .is_some_and(|mimes| mimes.iter().any(|m| m == MIME_UTF8))
        },
    );
    let mut host_reader = h.host.request_client_primary(MIME_UTF8);
    let host_received = h.read_pipe_to_end(&mut host_reader, "host reads remote app primary");
    assert_eq!(
        host_received, app_primary_payload,
        "Remote-to-host primary selection bytes mismatch.",
    );

    // 2. Primary selection: Mock Host -> Remote App (150 KiB multi-chunk payload).
    h.app.state.primary_selection_offer = None;
    let host_primary_payload: Vec<u8> = (0..150 * 1024)
        .map(|i| b'a' + ((i * 17 + (i >> 6) + 5) % 26) as u8)
        .collect();
    h.host
        .set_host_primary(vec![MIME_UTF8.to_string()], host_primary_payload.clone());

    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives host primary offer",
        |h| {
            h.app
                .state
                .primary_selection_offer
                .as_ref()
                .is_some_and(|offer| offer.mime_types.iter().any(|m| m == MIME_UTF8))
        },
    );
    let mut app_reader = h.app.receive_primary_offer(MIME_UTF8);
    let app_received = h.read_pipe_to_end(&mut app_reader, "remote app reads host primary");
    assert_eq!(
        app_received, host_primary_payload,
        "Host-to-remote primary selection bytes mismatch.",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_selection_offer_replacement_and_repeated_sets_with_mapped_serial() {
    const MIME_UTF8: &str = "text/plain;charset=utf-8";
    const BTN_LEFT: u32 = 0x110;

    let mut h = E2eHarness::with_default_options("selection-replacement");

    let pixels = make_pattern_frame(320, 240, 37);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Selection Replacement Window",
        "org.wprs.e2e.sel-replace",
        None,
        320,
        240,
        &pixels,
    );
    let app_surface_id = toplevel.surface.id();
    let host_surface = h.host.toplevel_surface(0);

    // Focus keyboard and click once (no key press) so both mapped serial and
    // fallback implicit grab serial are established from one click.
    h.host.keyboard_focus(Some(&host_surface));
    h.host.pointer_motion(&host_surface, 25.0, 25.0);
    h.host.pointer_button(BTN_LEFT, true);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "focus and click before repeated selections",
        |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Button {
                        button: BTN_LEFT,
                        pressed: true,
                        ..
                    }
                )
            })
        },
    );
    let press_serial = h
        .app
        .state
        .pointer_events
        .iter()
        .find_map(|ev| match *ev {
            AppPointerEvent::Button {
                serial,
                button: BTN_LEFT,
                pressed: true,
            } => Some(serial),
            _ => None,
        })
        .expect("Pointer press serial missing.");
    h.host.pointer_button(BTN_LEFT, false);

    // 1. Repeated clipboard selections with mapped serial AND with unmapped
    //    fallback serial (must NEVER consume `last_implicit_grab_serial`).
    let _src_clip1 =
        h.app
            .set_clipboard_selection(MIME_UTF8, b"clip-mapped-1".to_vec(), press_serial);
    h.pump_until(DEFAULT_TIMEOUT, "first mapped clipboard set", |h| {
        h.host.client_clipboard_set_count() >= 1
    });

    let _src_clip2 =
        h.app
            .set_clipboard_selection(MIME_UTF8, b"clip-mapped-2".to_vec(), press_serial);
    h.pump_until(DEFAULT_TIMEOUT, "second mapped clipboard set", |h| {
        h.host.client_clipboard_set_count() >= 2
    });
    let mut r_clip2 = h.host.request_client_clipboard(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut r_clip2, "host reads second mapped clipboard"),
        b"clip-mapped-2",
    );

    // Unmapped client serial (`0xDEAD_BEEF`) exercises wprsc's fallback serial
    // twice in a row without a new host input event.
    let _src_clip3 =
        h.app
            .set_clipboard_selection(MIME_UTF8, b"clip-fallback-1".to_vec(), 0xDEAD_BEEF);
    h.pump_until(DEFAULT_TIMEOUT, "first fallback clipboard set", |h| {
        h.host.client_clipboard_set_count() >= 3
    });
    let _src_clip4 =
        h.app
            .set_clipboard_selection(MIME_UTF8, b"clip-fallback-2".to_vec(), 0xDEAD_BEEF);
    h.pump_until(DEFAULT_TIMEOUT, "second fallback clipboard set", |h| {
        h.host.client_clipboard_set_count() >= 4
    });
    let mut r_clip4 = h.host.request_client_clipboard(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut r_clip4, "host reads second fallback clipboard"),
        b"clip-fallback-2",
    );

    // Repeated primary selections within the same click also both succeed.
    let _src_prim1 = h
        .app
        .set_primary_selection(MIME_UTF8, b"prim-1".to_vec(), press_serial);
    h.pump_until(DEFAULT_TIMEOUT, "first primary set", |h| {
        h.host.client_primary_set_count() >= 1
    });
    let _src_prim2 = h
        .app
        .set_primary_selection(MIME_UTF8, b"prim-2".to_vec(), 0xDEAD_BEEF);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "second primary set via fallback serial",
        |h| h.host.client_primary_set_count() >= 2,
    );
    let mut r_prim2 = h.host.request_client_primary(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut r_prim2, "host reads second primary"),
        b"prim-2",
    );

    // 2. Stale selection offer replacement: old host clipboard & primary offers
    //    return clean empty EOF once superseded, while new offers return fresh
    //    bytes and clearing Clipboard does not disturb Primary.
    h.app.state.selection_offer = None;
    h.app.state.primary_selection_offer = None;
    h.host
        .set_host_clipboard(vec![MIME_UTF8.to_string()], b"host-clip-old".to_vec());
    h.host
        .set_host_primary(vec![MIME_UTF8.to_string()], b"host-prim-old".to_vec());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives initial host clipboard and primary offers",
        |h| h.app.state.selection_offer.is_some() && h.app.state.primary_selection_offer.is_some(),
    );
    let stale_clip_offer = h.app.state.selection_offer.as_ref().unwrap().offer.clone();
    let stale_prim_offer = h
        .app
        .state
        .primary_selection_offer
        .as_ref()
        .unwrap()
        .offer
        .clone();

    h.host
        .set_host_clipboard(vec![MIME_UTF8.to_string()], b"host-clip-new".to_vec());
    h.host
        .set_host_primary(vec![MIME_UTF8.to_string()], b"host-prim-new".to_vec());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives replacement host clipboard and primary offers",
        |h| {
            h.app
                .state
                .selection_offer
                .as_ref()
                .is_some_and(|o| o.offer.id() != stale_clip_offer.id())
                && h.app
                    .state
                    .primary_selection_offer
                    .as_ref()
                    .is_some_and(|o| o.offer.id() != stale_prim_offer.id())
        },
    );

    let mut stale_clip_reader = h.app.receive_data_offer(&stale_clip_offer, MIME_UTF8);
    assert!(
        h.read_pipe_to_end(&mut stale_clip_reader, "stale clipboard offer returns EOF")
            .is_empty(),
        "Superseded clipboard offer must complete with empty EOF.",
    );
    let mut fresh_clip_reader = h.app.receive_selection_offer(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut fresh_clip_reader, "fresh clipboard offer bytes"),
        b"host-clip-new",
    );

    let mut stale_prim_reader = h
        .app
        .receive_primary_data_offer(&stale_prim_offer, MIME_UTF8);
    assert!(
        h.read_pipe_to_end(&mut stale_prim_reader, "stale primary offer returns EOF")
            .is_empty(),
        "Superseded primary offer must complete with empty EOF.",
    );
    let mut fresh_prim_reader = h.app.receive_primary_offer(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut fresh_prim_reader, "fresh primary offer bytes"),
        b"host-prim-new",
    );

    // Clearing host primary clears only Primary on remote app; Clipboard stays intact.
    h.host.clear_host_primary();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app observes cleared primary",
        |h| h.app.state.primary_selection_offer.is_none(),
    );
    assert!(
        h.app.state.selection_offer.is_some(),
        "Clearing host primary selection must not clear host clipboard.",
    );
    let mut still_clip_reader = h.app.receive_selection_offer(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(
            &mut still_clip_reader,
            "clipboard remains readable after primary clear"
        ),
        b"host-clip-new",
    );

    // Clearing host clipboard destroys the host offer (SCTK's wl_data_device
    // does not invoke `DataDeviceHandler::selection` on NULL), so a subsequent
    // read from the stale clipboard offer returns clean empty EOF.
    h.host.clear_host_clipboard();
    for _ in 0..4 {
        h.pump_once();
    }
    let mut cleared_clip_reader = h.app.receive_selection_offer(MIME_UTF8);
    assert!(
        h.read_pipe_to_end(
            &mut cleared_clip_reader,
            "cleared host clipboard returns EOF"
        )
        .is_empty(),
        "Reading after host clipboard clear must return empty EOF.",
    );

    // Remote app setting then explicitly clearing Clipboard & Primary propagates
    // empty clears cleanly to `MockHost`.
    let _src_clip_clear =
        h.app
            .set_clipboard_selection(MIME_UTF8, b"to-clear-clip".to_vec(), press_serial);
    let _src_prim_clear =
        h.app
            .set_primary_selection(MIME_UTF8, b"to-clear-prim".to_vec(), press_serial);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "mock host observes both remote selections before clear",
        |h| {
            h.host.client_clipboard_mime_types().is_some()
                && h.host.client_primary_mime_types().is_some()
        },
    );
    h.app.clear_clipboard_selection(press_serial);
    h.app.clear_primary_selection(press_serial);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "mock host observes both remote selections cleared",
        |h| {
            h.host.client_clipboard_mime_types().is_none()
                && h.host.client_primary_mime_types().is_none()
        },
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_disconnect_and_reconnect_resyncs_toplevel_subsurface_and_input() {
    const KEY_B: u32 = 48;

    let mut h = E2eHarness::with_default_options("reconnect");

    let top_pixels1 = make_pattern_frame(256, 192, 101);
    let (toplevel, _top_buf1) = map_initial_toplevel(
        &mut h,
        "Persistent Window",
        "org.wprs.e2e.reconnect",
        None,
        256,
        192,
        &top_pixels1,
    );
    let app_surface_id = toplevel.surface.id();

    // Attach a synchronized subsurface at (24, 36).
    let sub = h.app.create_subsurface(&toplevel.surface, 24, 36, true);
    let sub_pixels1 = make_pattern_frame(80, 64, 102);
    let sub_buf1 = h
        .app
        .create_shm_buffer(80, 64, wl_shm::Format::Argb8888, &sub_pixels1);
    sub.surface.attach(Some(&sub_buf1.wl_buffer), 0, 0);
    sub.surface.damage_buffer(0, 0, 80, 64);
    sub.surface.commit();
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "initial toplevel + subsurface synced to first host",
        |h| {
            let z = h.host.toplevel_z_order(0);
            z.len() == 2
                && z.iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.buffer.is_some())
                })
        },
    );

    // Focus keyboard on first host.
    let first_host_surface = h.host.toplevel_surface(0);
    h.host.keyboard_focus(Some(&first_host_surface));
    h.pump_until(DEFAULT_TIMEOUT, "keyboard enter on first session", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
            )
        })
    });

    // Drop the first `wprsc` cleanly while the remote app keeps running.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd processes disconnect, clears connected flag, and releases keyboard focus",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.app.state.keyboard_events.iter().any(|ev| {
                    matches!(
                        ev,
                        AppKeyboardEvent::Leave { surface_id, .. } if *surface_id == app_surface_id
                    )
                })
        },
    );
    // Confirm the remote app connection to `wprsd` remains healthy while detached.
    h.roundtrip_app();

    // Connect a brand-new `wprsc` instance to the SAME `wprsd` socket against a
    // fresh `MockHost`.
    h.reconnect_client_on_fresh_host(ClientOptions::default());

    h.pump_until(
        DEFAULT_TIMEOUT,
        "toplevel + subsurface resynced to fresh host and prior keyboard focus cleared",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.toplevel_z_order(0).len() == 2
                && h.host.toplevel_z_order(0).iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.buffer.is_some())
                })
                && h.app.state.keyboard_events.iter().any(|ev| {
                    matches!(
                        ev,
                        AppKeyboardEvent::Leave { surface_id, .. } if *surface_id == app_surface_id
                    )
                })
        },
    );

    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("Persistent Window"),
    );
    assert_eq!(
        h.host.toplevel_app_id(0).as_deref(),
        Some("org.wprs.e2e.reconnect"),
    );
    let new_host_parent_id = h.host.toplevel_surface(0).id();
    let new_z = h.host.toplevel_z_order(0).to_vec();
    let new_host_sub_id = new_z
        .iter()
        .find(|id| **id != new_host_parent_id)
        .expect("Resynced subsurface id missing.")
        .clone();

    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Resynced toplevel buffer.")
            .pixels,
        top_pixels1,
        "Resynced toplevel pixel mismatch.",
    );
    let new_sub_rec = h
        .host
        .surface_record(&new_host_sub_id)
        .expect("Resynced subsurface record missing.");
    assert_eq!(new_sub_rec.subsurface_location, Some((24, 36)));
    assert_eq!(
        new_sub_rec
            .buffer
            .as_ref()
            .expect("Resynced subsurface buffer.")
            .pixels,
        sub_pixels1,
        "Resynced subsurface pixel mismatch.",
    );

    // Subsequent commits on both toplevel and subsurface continue working bit-exact.
    let top_pixels2 = make_pattern_frame(256, 192, 201);
    let sub_pixels2 = make_pattern_frame(80, 64, 202);
    let sub_buf2 = h
        .app
        .create_shm_buffer(80, 64, wl_shm::Format::Argb8888, &sub_pixels2);
    sub.surface.attach(Some(&sub_buf2.wl_buffer), 0, 0);
    sub.surface.damage_buffer(0, 0, 80, 64);
    sub.surface.commit();

    let prev_top_commits = h
        .host
        .toplevel_buffer(0)
        .expect("Resynced toplevel buffer.")
        .commit_count;
    let prev_sub_commits = h
        .host
        .surface_record(&new_host_sub_id)
        .and_then(|r| r.buffer.as_ref())
        .expect("Resynced subsurface buffer.")
        .commit_count;
    let _top_buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        256,
        192,
        (0, 0, 256, 192),
        &top_pixels2,
        prev_top_commits + 1,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "post-reconnect subsurface commit #2 on new host",
        |h| {
            h.host
                .surface_record(&new_host_sub_id)
                .and_then(|r| r.buffer.as_ref())
                .is_some_and(|snap| snap.commit_count > prev_sub_commits)
        },
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Post-reconnect toplevel buffer.")
            .pixels,
        top_pixels2,
    );
    assert_eq!(
        h.host
            .surface_record(&new_host_sub_id)
            .and_then(|r| r.buffer.as_ref())
            .expect("Post-reconnect subsurface buffer.")
            .pixels,
        sub_pixels2,
    );

    // Subsequent input events on the new host continue reaching the remote app.
    let new_host_surface = h.host.toplevel_surface(0);
    h.host.pointer_motion(&new_host_surface, 77.5, 44.25);
    h.pump_until(DEFAULT_TIMEOUT, "post-reconnect pointer enter", |h| {
        h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::Enter { surface_id, x, y, .. }
                    if *surface_id == app_surface_id
                        && (*x - 77.5).abs() < 1e-3
                        && (*y - 44.25).abs() < 1e-3
            )
        })
    });

    h.host.keyboard_focus(Some(&new_host_surface));
    h.pump_until(DEFAULT_TIMEOUT, "post-reconnect keyboard enter", |h| {
        h.app
            .state
            .keyboard_events
            .iter()
            .filter(|ev| {
                matches!(ev, AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id)
            })
            .count()
            >= 2
    });
    h.host.keyboard_key(KEY_B, true);
    h.host.keyboard_key(KEY_B, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "post-reconnect key press and release",
        |h| {
            let saw_press = h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Key {
                        key: KEY_B,
                        pressed: true,
                        ..
                    }
                )
            });
            let saw_release = h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Key {
                        key: KEY_B,
                        pressed: false,
                        ..
                    }
                )
            });
            saw_press && saw_release
        },
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_skip_zombie_roleless_commit_and_nonreactive_popup_configure() {
    let mut h = E2eHarness::with_default_options("zombie-roleless-popup");
    let baseline_surfaces = h.host.state.surfaces.len();

    let parent_pixels = make_pattern_frame(320, 240, 11);
    let (parent, _parent_buf) = map_initial_toplevel(
        &mut h,
        "Main Window",
        "org.wprs.e2e.zombie.main",
        Some(ClientDecoMode::ClientSide),
        320,
        240,
        &parent_pixels,
    );

    let popup_placement = PopupPlacement {
        width: 120,
        height: 80,
        anchor_x: 16,
        anchor_y: 20,
        anchor_w: 24,
        anchor_h: 16,
        offset_x: 4,
        offset_y: 4,
    };
    let popup = h.app.create_popup(&parent.xdg_surface, popup_placement);
    let popup_xdg_id = popup.xdg_surface.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "initial non-reactive popup configure",
        |h| {
            h.app
                .state
                .popup_configures
                .iter()
                .any(|cfg| cfg.xdg_surface_id == popup_xdg_id)
        },
    );
    let init_popup_cfg = h
        .app
        .state
        .popup_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == popup_xdg_id)
        .expect("Initial popup configure must exist.")
        .clone();
    popup.xdg_surface.ack_configure(init_popup_cfg.serial);
    popup.xdg_surface.set_window_geometry(0, 0, 120, 80);
    let popup_pixels = make_pattern_frame(120, 80, 44);
    let popup_buf = h
        .app
        .create_shm_buffer(120, 80, wl_shm::Format::Argb8888, &popup_pixels);
    popup.surface.attach(Some(&popup_buf.wl_buffer), 0, 0);
    popup.surface.damage_buffer(0, 0, 120, 80);
    popup.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "popup mapped on host", |h| {
        h.host.popup_count() == 1
            && h.host
                .popup_buffer(0)
                .is_some_and(|snap| snap.commit_count >= 1)
    });

    // Extra host configure on an already-mapped non-reactive popup is ignored.
    let configures_before_spurious = h.app.state.popup_configures.len();
    h.host.send_spurious_popup_configure(0, 99, 77, 150, 95);
    for _ in 0..8 {
        h.roundtrip_app();
        h.pump_once();
    }
    assert_eq!(
        h.app.state.popup_configures.len(),
        configures_before_spurious,
        "Extra host xdg_popup.configure on non-reactive popup must be ignored cleanly.",
    );
    assert_eq!(h.host.popup_count(), 1);

    // Teardown via role destroy + trailing attach(NULL) + commit creates zero
    // zombie host `wl_surface` objects.
    let created_before_teardown = h.host.state.created_surfaces;

    popup.xdg_popup.destroy();
    popup.xdg_surface.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host popup destroyed", |h| {
        h.host.popup_count() == 0
    });
    popup.surface.attach(None, 0, 0);
    popup.surface.commit();
    h.app.flush();
    for _ in 0..6 {
        h.roundtrip_app();
        h.pump_once();
    }
    assert_eq!(
        h.host.state.created_surfaces, created_before_teardown,
        "Trailing roleless unmap commit on torn-down popup created a zombie host surface.",
    );
    popup.surface.destroy();
    h.app.flush();

    let parent_surface = parent.destroy_role();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host toplevel destroyed", |h| {
        h.host.toplevel_count() == 0
    });
    parent_surface.attach(None, 0, 0);
    parent_surface.commit();
    h.app.flush();
    for _ in 0..6 {
        h.roundtrip_app();
        h.pump_once();
    }
    assert_eq!(
        h.host.state.created_surfaces, created_before_teardown,
        "Trailing roleless unmap commit on torn-down toplevel created a zombie host surface.",
    );
    parent_surface.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "all host surfaces cleaned up", |h| {
        h.host.state.surfaces.len() == baseline_surfaces
    });
    assert_eq!(
        h.host.state.created_surfaces, created_before_teardown,
        "No zombie host wl_surface may be created during teardown.",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_initial_window_geometry_atomic_and_configure_bounds() {
    let mut h = E2eHarness::with_default_options("window-geometry-configure-bounds");
    h.host.set_initial_toplevel_bounds(Some((1920, 1040)));
    h.host.set_ignore_unmapped_window_geometry(true);

    // 1. Create a CSD toplevel and verify initial `configure_bounds(1920, 1040)`.
    let toplevel = h.app.create_toplevel(
        "CSD Geometry Bounds",
        "org.wprs.e2e.geometry.bounds",
        Some(ClientDecoMode::ClientSide),
    );
    let xdg_id = toplevel.xdg_surface.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "initial toplevel configure with bounds",
        |h| {
            h.app
                .state
                .toplevel_configures
                .iter()
                .any(|c| c.xdg_surface_id == xdg_id)
        },
    );
    let init_cfg = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|c| c.xdg_surface_id == xdg_id)
        .expect("Initial toplevel configure missing.")
        .clone();
    assert_eq!(init_cfg.configure_bounds, Some((1920, 1040)));

    // 2. App maps a CSD buffer (`252x202`) with non-zero drop-shadow margins
    //    (`window_geometry = (26, 23, 200, 150)`).
    let (buf_w, buf_h) = (252i32, 202i32);
    let csd_geom = Rectangle::new((26, 23).into(), (200, 150).into());
    let pixels = make_pattern_frame(buf_w as usize, buf_h as usize, 187);
    toplevel.xdg_surface.ack_configure(init_cfg.serial);
    toplevel.xdg_surface.set_window_geometry(26, 23, 200, 150);
    let _buf = commit_toplevel_frame(
        &mut h,
        &toplevel,
        buf_w,
        buf_h,
        (0, 0, buf_w, buf_h),
        &pixels,
        1,
    );

    assert_eq!(h.host.toplevel_window_geometry(0), Some(csd_geom));
    assert_eq!(
        h.host.toplevel_window_geometry_on_bufferless_commit(0),
        None
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Initial CSD buffer.")
            .pixels,
        pixels,
    );

    // 3. Host compositor updates `configure_bounds` to `(1280, 720)` and then
    //    clears bounds (`None` -> `(0, 0)` per xdg-shell v4).
    let prev_cfg_count = h.app.state.toplevel_configures.len();
    h.host.send_toplevel_configure_with_bounds(
        0,
        None,
        Some((1280, 720)),
        &[host_xdg_toplevel::State::Activated],
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives updated configure_bounds(1280, 720)",
        |h| h.app.state.toplevel_configures.len() > prev_cfg_count,
    );
    assert_eq!(
        h.app
            .state
            .toplevel_configures
            .last()
            .expect("Updated bounds configure missing.")
            .configure_bounds,
        Some((1280, 720)),
    );

    let prev_cfg_count = h.app.state.toplevel_configures.len();
    h.host.send_toplevel_configure_with_bounds(
        0,
        None,
        None,
        &[host_xdg_toplevel::State::Activated],
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives cleared configure_bounds(0, 0)",
        |h| h.app.state.toplevel_configures.len() > prev_cfg_count,
    );
    assert_eq!(
        h.app
            .state
            .toplevel_configures
            .last()
            .expect("Cleared bounds configure missing.")
            .configure_bounds,
        Some((0, 0)),
    );

    // 4. Disconnect `wprsc` and reconnect on a fresh host compositor that drops
    //    unmapped `set_window_geometry` commits and advertises
    //    `configure_bounds(1600, 900)`: without the remote app committing any
    //    new frame, `wprsc` must emit `set_window_geometry(26, 23, 200, 150)`
    //    atomically on the first mapped commit after `ack_configure` and
    //    forward `configure_bounds(1600, 900)`.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd detaches and suspends mapped toplevel",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.app
                    .state
                    .toplevel_configures
                    .last()
                    .is_some_and(|c| c.states.contains(&client_xdg_toplevel::State::Suspended))
        },
    );
    h.roundtrip_app();
    let cfg_count_before_reconnect = h.app.state.toplevel_configures.len();

    let mut fresh_host = MockHost::new();
    fresh_host.set_initial_toplevel_bounds(Some((1600, 900)));
    fresh_host.set_ignore_unmapped_window_geometry(true);
    h.reconnect_client_on_host(ClientOptions::default(), fresh_host);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "resynced CSD toplevel mapped on fresh host and bounds forwarded",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.toplevel_buffer(0).is_some()
                && h.app.state.toplevel_configures[cfg_count_before_reconnect..]
                    .iter()
                    .any(|c| c.configure_bounds == Some((1600, 900)))
        },
    );

    assert_eq!(
        h.host.toplevel_window_geometry_on_bufferless_commit(0),
        None,
        "wprsc must not emit set_window_geometry on unmapped pre-configure commits",
    );
    assert_eq!(
        h.host.toplevel_window_geometry(0),
        Some(csd_geom),
        "wprsc must apply CSD window_geometry atomically on the mapped commit after initial configure",
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Resynced CSD buffer.")
            .pixels,
        pixels,
    );
    assert_eq!(
        h.app
            .state
            .toplevel_configures
            .last()
            .expect("Reconnect bounds configure missing.")
            .configure_bounds,
        Some((1600, 900)),
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_remote_data_control_headless_ext_and_wlr_bidirectional() {
    const MIME_UTF8: &str = "text/plain;charset=utf-8";

    let mut h = E2eHarness::with_unfocused_mock_host(
        "remote-data-control-headless",
        ClientOptions::default(),
        MockHost::with_data_control(MockHostDataControl::ExtV1),
    );
    let wlr_idx = h.add_extra_remote_app();

    // Zero remote or host windows mapped, zero keyboard focus, zero input serials.
    assert_eq!(h.host.toplevel_count(), 0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc binds host ext_data_control_v1",
        |h| {
            h.client
                .as_ref()
                .unwrap()
                .state
                .active_data_control_protocol()
                == Some(DataControlProtocol::ExtV1)
                && h.host.has_bound_data_control_device()
        },
    );

    // 1. Headless remote `ext_data_control_v1` sets 150 KiB Clipboard + Primary ->
    //    syncs to MockHost AND is locally readable by headless `zwlr_data_control_v1`.
    let ext_clip_payload: Vec<u8> = (0..150 * 1024)
        .map(|i| b'A' + ((i * 7 + (i >> 6)) % 26) as u8)
        .collect();
    let ext_prim_payload: Vec<u8> = (0..90 * 1024)
        .map(|i| b'a' + ((i * 11 + (i >> 5)) % 26) as u8)
        .collect();
    let _ext_clip_src = h
        .app
        .set_ext_dc_clipboard(MIME_UTF8, ext_clip_payload.clone());
    let _ext_prim_src = h
        .app
        .set_ext_dc_primary(MIME_UTF8, ext_prim_payload.clone());

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost and headless wlr client receive remote ext_data_control selections",
        |h| {
            h.host
                .client_clipboard_mime_types()
                .is_some_and(|m| m.iter().any(|s| s == MIME_UTF8))
                && h.host
                    .client_primary_mime_types()
                    .is_some_and(|m| m.iter().any(|s| s == MIME_UTF8))
                && h.extra_apps[wlr_idx]
                    .state
                    .wlr_dc_clipboard_offer
                    .as_ref()
                    .is_some_and(|o| o.mime_types.iter().any(|m| m == MIME_UTF8))
                && h.extra_apps[wlr_idx]
                    .state
                    .wlr_dc_primary_offer
                    .as_ref()
                    .is_some_and(|o| o.mime_types.iter().any(|m| m == MIME_UTF8))
        },
    );

    let mut host_clip_reader = h.host.request_client_clipboard(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut host_clip_reader, "host reads remote ext clipboard"),
        ext_clip_payload,
    );
    let mut host_prim_reader = h.host.request_client_primary(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut host_prim_reader, "host reads remote ext primary"),
        ext_prim_payload,
    );

    let mut local_wlr_clip_reader = h.extra_apps[wlr_idx].receive_wlr_dc_clipboard(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(
            &mut local_wlr_clip_reader,
            "headless wlr client reads remote ext clipboard locally"
        ),
        ext_clip_payload,
    );
    let mut local_wlr_prim_reader = h.extra_apps[wlr_idx].receive_wlr_dc_primary(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(
            &mut local_wlr_prim_reader,
            "headless wlr client reads remote ext primary locally"
        ),
        ext_prim_payload,
    );

    // 2. Headless `zwlr_data_control_v1` replaces both Clipboard + Primary ->
    //    cancels `h.app`'s `ext` sources, updates MockHost, and is locally readable
    //    by `h.app` via `ext_data_control_v1`.
    h.app.state.ext_dc_clipboard_offer = None;
    h.app.state.ext_dc_primary_offer = None;
    let clip_sets_before = h.host.client_clipboard_set_count();
    let prim_sets_before = h.host.client_primary_set_count();
    let wlr_clip_payload = b"headless-wlr-clipboard-bytes".to_vec();
    let wlr_prim_payload = b"headless-wlr-primary-bytes".to_vec();
    let _wlr_clip_src =
        h.extra_apps[wlr_idx].set_wlr_dc_clipboard(MIME_UTF8, wlr_clip_payload.clone());
    let _wlr_prim_src =
        h.extra_apps[wlr_idx].set_wlr_dc_primary(MIME_UTF8, wlr_prim_payload.clone());

    h.pump_until(
        DEFAULT_TIMEOUT,
        "wlr selections replace ext sources and propagate to host and ext client",
        |h| {
            h.app.state.ext_dc_cancelled_count == 2
                && h.host.client_clipboard_set_count() > clip_sets_before
                && h.host.client_primary_set_count() > prim_sets_before
                && h.app
                    .state
                    .ext_dc_clipboard_offer
                    .as_ref()
                    .is_some_and(|o| o.mime_types.iter().any(|m| m == MIME_UTF8))
                && h.app
                    .state
                    .ext_dc_primary_offer
                    .as_ref()
                    .is_some_and(|o| o.mime_types.iter().any(|m| m == MIME_UTF8))
        },
    );

    let mut host_clip2 = h.host.request_client_clipboard(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut host_clip2, "host reads remote wlr clipboard"),
        wlr_clip_payload,
    );
    let mut host_prim2 = h.host.request_client_primary(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut host_prim2, "host reads remote wlr primary"),
        wlr_prim_payload,
    );
    let mut local_ext_clip = h.app.receive_ext_dc_clipboard(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(
            &mut local_ext_clip,
            "headless ext client reads remote wlr clipboard locally"
        ),
        wlr_clip_payload,
    );

    // 3. Host sets Clipboard + Primary -> both headless `ext` and `wlr` clients
    //    receive and read bit-exact bytes.
    h.app.state.ext_dc_clipboard_offer = None;
    h.app.state.ext_dc_primary_offer = None;
    h.extra_apps[wlr_idx].state.wlr_dc_clipboard_offer = None;
    h.extra_apps[wlr_idx].state.wlr_dc_primary_offer = None;

    let host_clip_payload: Vec<u8> = (0..140 * 1024)
        .map(|i| b'0' + ((i * 13 + (i >> 7)) % 10) as u8)
        .collect();
    let host_prim_payload = b"host-primary-to-headless-dc".to_vec();
    h.host
        .set_host_clipboard(vec![MIME_UTF8.to_string()], host_clip_payload.clone());
    h.host
        .set_host_primary(vec![MIME_UTF8.to_string()], host_prim_payload.clone());

    h.pump_until(
        DEFAULT_TIMEOUT,
        "headless ext and wlr clients receive host clipboard and primary",
        |h| {
            h.app.state.ext_dc_clipboard_offer.is_some()
                && h.app.state.ext_dc_primary_offer.is_some()
                && h.extra_apps[wlr_idx]
                    .state
                    .wlr_dc_clipboard_offer
                    .as_ref()
                    .is_some_and(|o| o.mime_types.iter().any(|m| m == MIME_UTF8))
                && h.extra_apps[wlr_idx]
                    .state
                    .wlr_dc_primary_offer
                    .as_ref()
                    .is_some_and(|o| o.mime_types.iter().any(|m| m == MIME_UTF8))
        },
    );
    let mut ext_host_clip = h.app.receive_ext_dc_clipboard(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut ext_host_clip, "headless ext reads host clipboard"),
        host_clip_payload,
    );
    let mut wlr_host_prim = h.extra_apps[wlr_idx].receive_wlr_dc_primary(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut wlr_host_prim, "headless wlr reads host primary"),
        host_prim_payload,
    );

    // 4. Clearing Clipboard & Primary from headless `ext_data_control_v1` clears
    //    both `MockHost` and `extra_apps[wlr_idx]`.
    let _src_c = h.app.set_ext_dc_clipboard(MIME_UTF8, b"temp-c".to_vec());
    let _src_p = h.app.set_ext_dc_primary(MIME_UTF8, b"temp-p".to_vec());
    h.pump_until(DEFAULT_TIMEOUT, "host sees temporary selections", |h| {
        h.host.client_clipboard_mime_types().is_some()
            && h.host.client_primary_mime_types().is_some()
    });
    h.app.clear_ext_dc_clipboard();
    h.app.clear_ext_dc_primary();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host and wlr client observe cleared selections",
        |h| {
            h.host.client_clipboard_mime_types().is_none()
                && h.host.client_primary_mime_types().is_none()
                && h.extra_apps[wlr_idx].state.wlr_dc_clipboard_offer.is_none()
                && h.extra_apps[wlr_idx].state.wlr_dc_primary_offer.is_none()
        },
    );
    h.extra_apps[wlr_idx].clear_wlr_dc_clipboard();
    assert_eq!(h.host.toplevel_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_host_data_control_ext_wlr_background_sync_zero_serials_and_finished_fallback() {
    const MIME_UTF8: &str = "text/plain;charset=utf-8";
    const BTN_LEFT: u32 = 0x110;

    // 1. Host advertises BOTH `ext_data_control_v1` and `zwlr_data_control_v1`:
    //    `wprsc` selects `ExtV1`, syncs Clipboard & Primary bidirectionally
    //    with ZERO focused windows and ZERO input serials, then falls back
    //    automatically to `wl_data_device` + `zwp_primary_selection_device_v1`
    //    when the host revokes the device with `finished`.
    {
        let mut h = E2eHarness::with_unfocused_mock_host(
            "host-dc-ext-and-fallback",
            ClientOptions::default(),
            MockHost::with_data_control(MockHostDataControl::BothExtAndWlr),
        );
        assert_eq!(h.host.toplevel_count(), 0);
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsc binds host ext_data_control_v1 over wlr",
            |h| {
                h.client
                    .as_ref()
                    .unwrap()
                    .state
                    .active_data_control_protocol()
                    == Some(DataControlProtocol::ExtV1)
                    && h.host.has_bound_data_control_device()
            },
        );

        let remote_clip = b"bg-remote-clip-no-serial".to_vec();
        let remote_prim = b"bg-remote-prim-no-serial".to_vec();
        let _src_clip = h.app.set_ext_dc_clipboard(MIME_UTF8, remote_clip.clone());
        let _src_prim = h.app.set_ext_dc_primary(MIME_UTF8, remote_prim.clone());
        h.pump_until(
            DEFAULT_TIMEOUT,
            "unfocused host receives remote clipboard & primary via ext_data_control",
            |h| {
                h.host.state.dc_ext_set_count >= 2
                    && h.host.client_clipboard_mime_types().is_some()
                    && h.host.client_primary_mime_types().is_some()
            },
        );
        assert_eq!(
            h.host.state.dc_wlr_set_count, 0,
            "wprsc must prefer ext_data_control_v1 over zwlr_data_control_v1"
        );
        let mut hr_clip = h.host.request_client_clipboard(MIME_UTF8);
        assert_eq!(
            h.read_pipe_to_end(&mut hr_clip, "host reads ext background clipboard"),
            remote_clip,
        );
        let mut hr_prim = h.host.request_client_primary(MIME_UTF8);
        assert_eq!(
            h.read_pipe_to_end(&mut hr_prim, "host reads ext background primary"),
            remote_prim,
        );

        // Host -> Remote background sync while unfocused (zero windows!).
        h.app.state.ext_dc_clipboard_offer = None;
        h.host
            .set_host_clipboard(vec![MIME_UTF8.to_string()], b"host-bg-clip".to_vec());
        h.pump_until(
            DEFAULT_TIMEOUT,
            "remote app receives host background clipboard",
            |h| h.app.state.ext_dc_clipboard_offer.is_some(),
        );
        let mut rr_clip = h.app.receive_ext_dc_clipboard(MIME_UTF8);
        assert_eq!(
            h.read_pipe_to_end(&mut rr_clip, "remote reads host background clipboard"),
            b"host-bg-clip",
        );

        // Host revokes data-control device via `finished` -> `wprsc` destroys it
        // and falls back seamlessly to `wl_data_device` + `zwp_primary_selection_device_v1`.
        h.host.revoke_data_control();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsc handles finished and destroys revoked data-control device",
            |h| {
                h.client
                    .as_ref()
                    .unwrap()
                    .state
                    .active_data_control_protocol()
                    .is_none()
                    && h.host.state.dc_device_destroy_count >= 1
            },
        );

        // Map + focus a toplevel and click to supply a fallback serial, then
        // verify bidirectional clipboard + primary over `wl_data_device` / primary!
        let pixels = make_pattern_frame(160, 120, 47);
        let (toplevel, _buf) = map_initial_toplevel(
            &mut h,
            "Fallback Window",
            "org.wprs.e2e.dc-fallback",
            None,
            160,
            120,
            &pixels,
        );
        let host_surface = h.host.toplevel_surface(0);
        let app_surface_id = toplevel.surface.id();
        h.focus_host_data_device();
        h.host.keyboard_focus(Some(&host_surface));
        h.host.pointer_motion(&host_surface, 20.0, 20.0);
        h.host.pointer_button(BTN_LEFT, true);
        h.pump_until(DEFAULT_TIMEOUT, "focus and click after revocation", |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Button {
                        button: BTN_LEFT,
                        pressed: true,
                        ..
                    }
                )
            })
        });
        let press_serial = h
            .app
            .state
            .pointer_events
            .iter()
            .find_map(|ev| match *ev {
                AppPointerEvent::Button {
                    serial,
                    button: BTN_LEFT,
                    pressed: true,
                } => Some(serial),
                _ => None,
            })
            .unwrap();
        h.host.pointer_button(BTN_LEFT, false);

        // Host -> Remote via fallback `wl_data_device`!
        h.app.state.selection_offer = None;
        h.host
            .set_host_clipboard(vec![MIME_UTF8.to_string()], b"fallback-host-clip".to_vec());
        h.pump_until(
            DEFAULT_TIMEOUT,
            "remote app receives host clipboard via wl_data_device fallback",
            |h| h.app.state.selection_offer.is_some(),
        );
        let mut fb_in = h.app.receive_selection_offer(MIME_UTF8);
        assert_eq!(
            h.read_pipe_to_end(&mut fb_in, "remote reads fallback host clipboard"),
            b"fallback-host-clip",
        );

        // Remote -> Host via fallback `wl_data_device` + `zwp_primary_selection_device_v1`!
        let clip_sets_before = h.host.client_clipboard_set_count();
        let prim_sets_before = h.host.client_primary_set_count();
        let _fb_clip_src = h.app.set_clipboard_selection(
            MIME_UTF8,
            b"fallback-remote-clip".to_vec(),
            press_serial,
        );
        let _fb_prim_src =
            h.app
                .set_primary_selection(MIME_UTF8, b"fallback-remote-prim".to_vec(), press_serial);
        h.pump_until(
            DEFAULT_TIMEOUT,
            "host receives remote clipboard and primary via wl_data_device fallback",
            |h| {
                h.host.client_clipboard_set_count() > clip_sets_before
                    && h.host.client_primary_set_count() > prim_sets_before
            },
        );
        let mut fb_out_clip = h.host.request_client_clipboard(MIME_UTF8);
        assert_eq!(
            h.read_pipe_to_end(&mut fb_out_clip, "host reads fallback remote clipboard"),
            b"fallback-remote-clip",
        );
        let mut fb_out_prim = h.host.request_client_primary(MIME_UTF8);
        assert_eq!(
            h.read_pipe_to_end(&mut fb_out_prim, "host reads fallback remote primary"),
            b"fallback-remote-prim",
        );
    }

    // 2. Host advertises `zwlr_data_control_v1` v2 only: background bidirectional
    //    Clipboard & Primary sync with ZERO windows and ZERO serials.
    {
        let mut h = E2eHarness::with_unfocused_mock_host(
            "host-dc-wlr-v2",
            ClientOptions::default(),
            MockHost::with_data_control(MockHostDataControl::WlrV2),
        );
        assert_eq!(h.host.toplevel_count(), 0);
        h.pump_until(DEFAULT_TIMEOUT, "wprsc binds host wlr v2", |h| {
            h.client
                .as_ref()
                .unwrap()
                .state
                .active_data_control_protocol()
                == Some(DataControlProtocol::WlrV2)
                && h.host.has_bound_data_control_device()
        });

        let _src_clip = h
            .app
            .set_wlr_dc_clipboard(MIME_UTF8, b"wlr-v2-bg-clip".to_vec());
        let _src_prim = h
            .app
            .set_wlr_dc_primary(MIME_UTF8, b"wlr-v2-bg-prim".to_vec());
        h.pump_until(
            DEFAULT_TIMEOUT,
            "unfocused wlr v2 host receives clipboard & primary",
            |h| {
                h.host.state.dc_wlr_set_count >= 2
                    && h.host.client_clipboard_mime_types().is_some()
                    && h.host.client_primary_mime_types().is_some()
            },
        );
        assert_eq!(h.host.state.dc_ext_set_count, 0);
        let mut r_clip = h.host.request_client_clipboard(MIME_UTF8);
        assert_eq!(
            h.read_pipe_to_end(&mut r_clip, "wlr v2 host reads clipboard"),
            b"wlr-v2-bg-clip",
        );
        let mut r_prim = h.host.request_client_primary(MIME_UTF8);
        assert_eq!(
            h.read_pipe_to_end(&mut r_prim, "wlr v2 host reads primary"),
            b"wlr-v2-bg-prim",
        );

        h.app.state.wlr_dc_primary_offer = None;
        h.host
            .set_host_primary(vec![MIME_UTF8.to_string()], b"host-wlr-v2-prim".to_vec());
        h.pump_until(
            DEFAULT_TIMEOUT,
            "remote receives host wlr v2 primary",
            |h| h.app.state.wlr_dc_primary_offer.is_some(),
        );
        let mut rr_prim = h.app.receive_wlr_dc_primary(MIME_UTF8);
        assert_eq!(
            h.read_pipe_to_end(&mut rr_prim, "remote reads host wlr v2 primary"),
            b"host-wlr-v2-prim",
        );
    }

    // 3. Host advertises `zwlr_data_control_v1` v1 only: Clipboard syncs in the
    //    background with ZERO serials while Primary continues working over
    //    `zwp_primary_selection_device_v1`!
    {
        let mut h = E2eHarness::with_unfocused_mock_host(
            "host-dc-wlr-v1",
            ClientOptions::default(),
            MockHost::with_data_control(MockHostDataControl::WlrV1),
        );
        assert_eq!(h.host.toplevel_count(), 0);
        h.pump_until(DEFAULT_TIMEOUT, "wprsc binds host wlr v1", |h| {
            h.client
                .as_ref()
                .unwrap()
                .state
                .active_data_control_protocol()
                == Some(DataControlProtocol::WlrV1)
                && h.host.has_bound_data_control_device()
        });

        // Clipboard works in the background with ZERO windows and ZERO serials.
        let _src_clip = h
            .app
            .set_ext_dc_clipboard(MIME_UTF8, b"wlr-v1-bg-clip".to_vec());
        h.pump_until(
            DEFAULT_TIMEOUT,
            "unfocused wlr v1 host receives clipboard without serial",
            |h| {
                h.host.state.dc_wlr_set_count >= 1 && h.host.client_clipboard_mime_types().is_some()
            },
        );
        let mut r_clip = h.host.request_client_clipboard(MIME_UTF8);
        assert_eq!(
            h.read_pipe_to_end(&mut r_clip, "wlr v1 host reads clipboard"),
            b"wlr-v1-bg-clip",
        );

        // Primary continues working via `zwp_primary_selection_device_v1` once focused!
        h.focus_host_data_device();
        h.app.state.ext_dc_primary_offer = None;
        h.host.set_host_primary(
            vec![MIME_UTF8.to_string()],
            b"host-primary-via-zwp-on-wlr-v1".to_vec(),
        );
        h.pump_until(
            DEFAULT_TIMEOUT,
            "remote receives host primary via zwp_primary_selection fallback on wlr v1",
            |h| h.app.state.ext_dc_primary_offer.is_some(),
        );
        let mut r_prim = h.app.receive_ext_dc_primary(MIME_UTF8);
        assert_eq!(
            h.read_pipe_to_end(&mut r_prim, "remote reads primary on wlr v1 host"),
            b"host-primary-via-zwp-on-wlr-v1",
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_focus_gated_clipboard_without_data_control_or_primary_selection() {
    const MIME_UTF8: &str = "text/plain;charset=utf-8";
    const BTN_LEFT: u32 = 0x110;

    let mut h = E2eHarness::with_mock_host(
        "focus-gated-clipboard-no-primary",
        ClientOptions::default(),
        MockHost::without_primary_selection_or_data_control(),
    );
    assert!(
        h.client
            .as_ref()
            .unwrap()
            .state
            .active_data_control_protocol()
            .is_none(),
        "Host must not advertise ext_data_control or zwlr_data_control.",
    );

    // Map two toplevel surfaces on the same remote app.
    let pixels1 = make_pattern_frame(320, 240, 41);
    let (toplevel1, _buf1) = map_initial_toplevel(
        &mut h,
        "Focus Gated Window 1",
        "org.wprs.e2e.focus_gated.1",
        None,
        320,
        240,
        &pixels1,
    );
    let app_surface1_id = toplevel1.surface.id();
    let host_surface1 = h.host.toplevel_surface(0);

    let pixels2 = make_pattern_frame(320, 240, 42);
    let (toplevel2, _buf2) = map_initial_toplevel(
        &mut h,
        "Focus Gated Window 2",
        "org.wprs.e2e.focus_gated.2",
        None,
        320,
        240,
        &pixels2,
    );
    let app_surface2_id = toplevel2.surface.id();
    let host_surface2 = h.host.toplevel_surface(1);

    // Focus window 1 and click so `wprsd`/`wprsc` have a valid host input serial.
    h.host.keyboard_focus(Some(&host_surface1));
    h.host.pointer_motion(&host_surface1, 20.0, 20.0);
    h.host.pointer_button(BTN_LEFT, true);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives enter and pointer press serial",
        |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface1_id
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Button {
                        button: BTN_LEFT,
                        pressed: true,
                        ..
                    }
                )
            })
        },
    );
    let press_serial = h
        .app
        .state
        .pointer_events
        .iter()
        .find_map(|ev| match *ev {
            AppPointerEvent::Button {
                serial,
                button: BTN_LEFT,
                pressed: true,
            } => Some(serial),
            _ => None,
        })
        .expect("Pointer press serial missing.");
    h.host.pointer_button(BTN_LEFT, false);

    // 1. Remote app copies BOTH clipboard and primary selection: host receives
    //    clipboard payload cleanly while primary is ignored without disturbing
    //    clipboard.
    let remote_clip_payload = b"remote-clipboard-payload-v1".to_vec();
    let _remote_clip_src =
        h.app
            .set_clipboard_selection(MIME_UTF8, remote_clip_payload.clone(), press_serial);
    let _remote_prim_src =
        h.app
            .set_primary_selection(MIME_UTF8, b"remote-primary-ignored".to_vec(), press_serial);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives remote clipboard without primary selection global",
        |h| {
            h.host
                .client_clipboard_mime_types()
                .is_some_and(|mimes| mimes.iter().any(|m| m == MIME_UTF8))
        },
    );
    let mut host_reader = h.host.request_client_clipboard(MIME_UTF8);
    let host_got = h.read_pipe_to_end(&mut host_reader, "host reads remote clipboard");
    assert_eq!(host_got, remote_clip_payload);
    assert_eq!(
        h.host.client_primary_set_count(),
        0,
        "wprsc must cleanly ignore primary selection when host lacks the protocol.",
    );

    // 2. Host unfocuses remote app, updates host clipboard while unfocused,
    //    then returns focus to window 1: remote app must receive
    //    `wl_data_device.selection` strictly BEFORE `wl_keyboard.enter` and
    //    read the fresh host clipboard text (never stale).
    h.host.keyboard_focus(None);
    h.pump_until(DEFAULT_TIMEOUT, "remote app receives keyboard leave", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Leave { surface_id, .. } if *surface_id == app_surface1_id
            )
        })
    });

    let fresh_host_payload = b"fresh-host-clipboard-while-unfocused".to_vec();
    h.host
        .set_host_clipboard(vec![MIME_UTF8.to_string()], fresh_host_payload.clone());
    for _ in 0..4 {
        h.pump_once();
    }

    h.app.state.selection_focus_events.clear();
    h.app.state.selection_offer = None;
    h.host.keyboard_focus(Some(&host_surface1));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives fresh host selection and keyboard enter on focus return",
        |h| {
            h.app
                .state
                .selection_focus_events
                .contains(&AppSelectionFocusEvent::KeyboardEnter {
                    surface_id: app_surface1_id.clone(),
                })
        },
    );
    let sel_idx = h
        .app
        .state
        .selection_focus_events
        .iter()
        .position(|ev| *ev == AppSelectionFocusEvent::Selection { has_offer: true })
        .expect("wl_data_device.selection(Some) missing on focus return.");
    let enter_idx = h
        .app
        .state
        .selection_focus_events
        .iter()
        .position(|ev| {
            *ev == AppSelectionFocusEvent::KeyboardEnter {
                surface_id: app_surface1_id.clone(),
            }
        })
        .expect("wl_keyboard.enter missing on focus return.");
    assert!(
        sel_idx < enter_idx,
        "wl_data_device.selection must arrive strictly before wl_keyboard.enter on focus return: {:?}",
        h.app.state.selection_focus_events,
    );

    let mut app_reader = h.app.receive_selection_offer(MIME_UTF8);
    let app_got = h.read_pipe_to_end(&mut app_reader, "remote app reads fresh host clipboard");
    assert_eq!(
        app_got, fresh_host_payload,
        "Remote app must read the fresh host clipboard text, never stale data.",
    );

    // 3. Host updates clipboard again and switches directly to window 2
    //    WITHOUT sending `wl_keyboard.leave` (missed-leave surface switch):
    //    remote app must still see `wl_data_device.selection` strictly BEFORE
    //    `wl_keyboard.enter` on window 2 and read the latest host text.
    let switched_host_payload = b"fresh-host-clipboard-on-surface-switch".to_vec();
    h.app.state.selection_offer = None;
    h.host
        .set_host_clipboard(vec![MIME_UTF8.to_string()], switched_host_payload.clone());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd receives updated host clipboard before surface switch",
        |h| h.app.state.selection_offer.is_some(),
    );

    h.app.state.selection_focus_events.clear();
    h.app.state.selection_offer = None;
    h.host.keyboard_enter_without_leave(&host_surface2);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives missed-leave enter on window 2",
        |h| {
            h.app
                .state
                .selection_focus_events
                .contains(&AppSelectionFocusEvent::KeyboardEnter {
                    surface_id: app_surface2_id.clone(),
                })
        },
    );
    let sel_idx2 = h
        .app
        .state
        .selection_focus_events
        .iter()
        .position(|ev| *ev == AppSelectionFocusEvent::Selection { has_offer: true })
        .expect("wl_data_device.selection(Some) missing on missed-leave surface switch.");
    let enter_idx2 = h
        .app
        .state
        .selection_focus_events
        .iter()
        .position(|ev| {
            *ev == AppSelectionFocusEvent::KeyboardEnter {
                surface_id: app_surface2_id.clone(),
            }
        })
        .expect("wl_keyboard.enter missing on missed-leave surface switch.");
    assert!(
        sel_idx2 < enter_idx2,
        "wl_data_device.selection must arrive strictly before wl_keyboard.enter on missed-leave switch: {:?}",
        h.app.state.selection_focus_events,
    );

    let mut app_reader2 = h.app.receive_selection_offer(MIME_UTF8);
    let app_got2 = h.read_pipe_to_end(
        &mut app_reader2,
        "remote app reads host clipboard after missed-leave surface switch",
    );
    assert_eq!(app_got2, switched_host_payload);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_keyboard_repeat_info_and_v10_compositor_repeat() {
    const KEY_A: u32 = 30;

    // 1. Fresh app binding `wl_keyboard` before any host `RepeatInfo` arrives
    //    must receive the default `(rate=25, delay=600)` repeat info.
    let mut h = E2eHarness::without_client("keyboard-repeat-forwarding");
    assert_eq!(
        h.app.state.keyboard_events,
        vec![AppKeyboardEvent::RepeatInfo {
            rate: 25,
            delay: 600,
        }],
        "Fresh app should receive default (25 Hz, 600 ms) repeat_info before host connects.",
    );

    // 2. Attach `wprsc` on `MockHost`, map a toplevel, and focus keyboard.
    h.reconnect_client_on_host(ClientOptions::default(), MockHost::new());
    let pixels = make_pattern_frame(160, 120, 41);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Repeat Info Window",
        "org.wprs.e2e.keyboard_repeat",
        None,
        160,
        120,
        &pixels,
    );
    let app_surface_id = toplevel.surface.id();
    let host_surface = h.host.toplevel_surface(0);

    h.host.keyboard_focus(Some(&host_surface));
    h.pump_until(DEFAULT_TIMEOUT, "keyboard enter on remote app", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
            )
        })
    });
    h.roundtrip_app();
    h.app.state.keyboard_events.clear();

    // 3. Host compositor advertising `wl_seat` v10 compositor-driven repeat
    //    (`repeat_info(0, 600)` -> `RepeatInfo::Disable`) disables client-side
    //    repeat on the remote app (`repeat_info(0, 0)`) and forwards
    //    `Pressed` -> `Repeated` -> `Released` cleanly.
    h.host.keyboard_set_repeat_info(0, 600);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives disabled repeat_info(0, 0)",
        |h| {
            h.app
                .state
                .keyboard_events
                .contains(&AppKeyboardEvent::RepeatInfo { rate: 0, delay: 0 })
        },
    );
    h.app.state.keyboard_events.clear();

    h.host.keyboard_key(KEY_A, true);
    h.host.keyboard_repeat_key(&host_surface, KEY_A);
    h.host.keyboard_repeat_key(&host_surface, KEY_A);
    h.host.keyboard_key(KEY_A, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives press, two synthesized repeats, and release",
        |h| {
            h.app
                .state
                .keyboard_events
                .iter()
                .filter(|ev| matches!(ev, AppKeyboardEvent::Key { .. }))
                .count()
                == 6
        },
    );
    h.roundtrip_app();
    let key_events: Vec<(u32, bool)> = h
        .app
        .state
        .keyboard_events
        .iter()
        .filter_map(|ev| match ev {
            AppKeyboardEvent::Key { key, pressed, .. } => Some((*key, *pressed)),
            _ => None,
        })
        .collect();
    assert_eq!(
        key_events,
        vec![
            (KEY_A, true),
            (KEY_A, false),
            (KEY_A, true),
            (KEY_A, false),
            (KEY_A, true),
            (KEY_A, false),
        ],
    );
    h.app.state.keyboard_events.clear();

    // 4. Host compositor advertising client-side repeat (`repeat_info(33, 500)`)
    //    forwards `(33, 500)` directly to the remote app.
    h.host.keyboard_set_repeat_info(33, 500);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives client-side repeat_info(33, 500)",
        |h| {
            h.app
                .state
                .keyboard_events
                .contains(&AppKeyboardEvent::RepeatInfo {
                    rate: 33,
                    delay: 500,
                })
        },
    );
    h.roundtrip_app();
    let repeat_events: Vec<(i32, i32)> = h
        .app
        .state
        .keyboard_events
        .iter()
        .filter_map(|ev| match ev {
            AppKeyboardEvent::RepeatInfo { rate, delay } => Some((*rate, *delay)),
            _ => None,
        })
        .collect();
    // TODO(smithay): Expect a single `(33, 500)` once Smithay lets
    // `compositor_side_repeat` and `(rate, delay)` update atomically; until
    // then `set_compositor_side_repeat(false)` emits the prior `(0, 0)` before
    // `change_repeat_info(33, 500)`.
    assert_eq!(repeat_events, vec![(0, 0), (33, 500)]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_content_type_v1_forwarding_transitions_destroy_and_reconnect() {
    let mut h = E2eHarness::with_default_options("content-type-forwarding");

    // 1. Map a toplevel and commit with default `None`: `MockHost` must see
    //    `None` without `wprsc` creating a `wp_content_type_v1` unnecessarily.
    let frame1 = make_pattern_frame(256, 192, 41);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Content Type Window",
        "org.wprs.e2e.content_type",
        None,
        256,
        192,
        &frame1,
    );
    assert_eq!(h.host.toplevel_content_type(0), ContentType::None);
    assert!(
        !h.host.toplevel_has_content_type_state(0),
        "Default ContentType::None must not create or touch wp_content_type_v1 on the host.",
    );

    // 2. Remote app creates `wp_content_type_v1`, sets `Video`, and commits
    //    without attaching a new buffer (content-type-only commit).
    let content_type = h.app.get_surface_content_type(&toplevel.surface);
    content_type.set_content_type(ClientContentType::Video);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(DEFAULT_TIMEOUT, "host observes ContentType::Video", |h| {
        h.host.toplevel_content_type(0) == ContentType::Video
    });
    assert!(h.host.toplevel_has_content_type_state(0));
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Toplevel buffer must remain intact.")
            .pixels,
        frame1,
    );

    // 3. Content-type-only transitions `Video -> Photo -> Game` must not be
    //    deduplicated away by `wprsd` even without attaching a new buffer.
    for (client_ty, wire_ty, label) in [
        (
            ClientContentType::Photo,
            ContentType::Photo,
            "host observes ContentType::Photo",
        ),
        (
            ClientContentType::Game,
            ContentType::Game,
            "host observes ContentType::Game",
        ),
    ] {
        content_type.set_content_type(client_ty);
        toplevel.surface.commit();
        h.app.flush();
        h.pump_until(DEFAULT_TIMEOUT, label, |h| {
            h.host.toplevel_content_type(0) == wire_ty
        });
    }

    // 4. Disconnect and reconnect `wprsc` on a fresh `MockHost`: `wprsd` must
    //    automatically resync `ContentType::Game` onto the new host.
    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd observes client disconnect", |h| {
        !h.server.state().serializer.other_end_connected()
    });
    h.roundtrip_app();

    h.reconnect_client_on_fresh_host(ClientOptions::default());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives resynced toplevel with ContentType::Game",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.toplevel_buffer(0).is_some()
                && h.host.toplevel_content_type(0) == ContentType::Game
        },
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Resynced toplevel buffer missing.")
            .pixels,
        frame1,
    );

    // 5. Remote app destroys `wp_content_type_v1` and commits: `MockHost` must
    //    reset back to `ContentType::None`.
    content_type.destroy();
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host resets content type to ContentType::None after destroy",
        |h| h.host.toplevel_content_type(0) == ContentType::None,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_content_type_v1_noop_when_host_lacks_global() {
    let mut h = E2eHarness::with_mock_host(
        "content-type-no-host-global",
        ClientOptions::default(),
        MockHost::with_content_type(false),
    );

    let frame1 = make_pattern_frame(256, 192, 53);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "No ContentType Global Window",
        "org.wprs.e2e.content_type.noop",
        None,
        256,
        192,
        &frame1,
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Initial buffer missing.")
            .pixels,
        frame1,
    );

    // Remote app sets `Video` against `wprsd`, commits content-type-only, then
    // commits a second buffer; `wprsc` must treat missing host global as a
    // clean no-op without disrupting pixel updates.
    let content_type = h.app.get_surface_content_type(&toplevel.surface);
    content_type.set_content_type(ClientContentType::Video);
    toplevel.surface.commit();
    h.app.flush();
    h.roundtrip_app();

    let frame2 = make_pattern_frame(256, 192, 59);
    let _buf2 = commit_toplevel_frame(&mut h, &toplevel, 256, 192, (0, 0, 256, 192), &frame2, 2);
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Second buffer missing.")
            .pixels,
        frame2,
    );
    assert_eq!(h.host.toplevel_content_type(0), ContentType::None);
    assert!(!h.host.toplevel_has_content_type_state(0));
    content_type.destroy();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_fractional_scale_v1_forwarding_ordering_viewport_reconnect_and_teardown() {
    let mut h = E2eHarness::with_mock_host(
        "fractional-scale-forwarding",
        ClientOptions::default(),
        MockHost::with_fractional_scale(true, Some(150)),
    );

    // 1. Ordering A (`get_fractional_scale` called BEFORE host sends `150`):
    //    Create toplevel 1 and request fractional scale immediately before
    //    mapping; it gets initial fallback `120`, then `150` once `wprsc`
    //    creates the host surface and forwards host `preferred_scale(150)`.
    let t1 = h.app.create_toplevel(
        "Fractional Scale Window 1",
        "org.wprs.e2e.fractional_scale.1",
        None,
    );
    let fs1 = h.app.get_fractional_scale(&t1.surface);
    let xdg_id1 = t1.xdg_surface.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "t1 receives initial configure and host preferred_scale(150)",
        |h| {
            h.app
                .state
                .toplevel_configures
                .iter()
                .any(|cfg| cfg.xdg_surface_id == xdg_id1)
                && h.app.surface_fractional_scales(&t1.surface).last() == Some(&150)
        },
    );
    let init_cfg1 = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_id1)
        .expect("Missing initial configure for t1.")
        .serial;
    t1.xdg_surface.ack_configure(init_cfg1);
    let frame1 = make_pattern_frame(160, 120, 61);
    let buf1 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame1);
    t1.surface.attach(Some(&buf1.wl_buffer), 0, 0);
    t1.surface.damage_buffer(0, 0, 160, 120);
    t1.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host commits t1 initial buffer", |h| {
        h.host.toplevel_count() == 1
            && h.host.toplevel_has_fractional_scale(0)
            && h.host.toplevel_buffer(0).is_some()
    });
    assert_eq!(
        h.app.surface_fractional_scales(&t1.surface).last(),
        Some(&150)
    );

    // 2. Ordering B (host sends `PreferredFractionalScale(150)` BEFORE remote
    //    app calls `get_fractional_scale`):
    //    Map toplevel 2 without calling `get_fractional_scale`, wait until
    //    `wprsd` stores host scale `150`, then call `get_fractional_scale` and
    //    confirm the app immediately receives exact `[150]` (no `120` prefix).
    let frame2 = make_pattern_frame(128, 96, 67);
    let (t2, _buf2) = map_initial_toplevel(
        &mut h,
        "Fractional Scale Window 2",
        "org.wprs.e2e.fractional_scale.2",
        None,
        128,
        96,
        &frame2,
    );
    let t2_pid = t2.surface.id().protocol_id();
    let t2_wid = *h
        .server
        .state()
        .object_map
        .iter()
        .find_map(|(wid, oid)| (oid.protocol_id() == t2_pid).then_some(wid))
        .expect("t2 must exist in server object_map.");
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd stores host PreferredFractionalScale(150) for t2",
        |h| h.server.state().surface_preferred_fractional_scale(t2_wid) == Some(150),
    );
    let fs2 = h.app.get_fractional_scale(&t2.surface);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "t2 immediately receives pre-stored preferred_scale(150)",
        |h| !h.app.surface_fractional_scales(&t2.surface).is_empty(),
    );
    assert_eq!(h.app.surface_fractional_scales(&t2.surface), &[150]);

    // 3. Dynamic scale transition `150 -> 210` (1.75x) + duplicate diff-skip.
    let scales_before_210 = h.app.surface_fractional_scales(&t1.surface).len();
    h.host.set_toplevel_fractional_scale(0, 210);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "t1 receives dynamic preferred_scale(210)",
        |h| h.app.surface_fractional_scales(&t1.surface).last() == Some(&210),
    );
    let scales_after_210 = h.app.surface_fractional_scales(&t1.surface).len();
    assert_eq!(scales_after_210, scales_before_210 + 1);
    // Repeated identical scale must not emit a duplicate event.
    h.host.set_toplevel_fractional_scale(0, 210);
    h.roundtrip_app();
    assert_eq!(
        h.app.surface_fractional_scales(&t1.surface).len(),
        scales_after_210,
    );

    // 4. Fractional-scaled buffer + `wp_viewport.set_destination(logical_w, logical_h)`:
    //    Logical `160x120` at `1.75x` (`210 / 120`) renders at `280x210` px
    //    with `buffer_scale = 1` and `wp_viewport` destination `(160, 120)`.
    let vp1 = h.app.get_viewport(&t1.surface);
    vp1.set_destination(160, 120);
    let scaled_frame = make_pattern_frame(280, 210, 73);
    let scaled_buf = h
        .app
        .create_shm_buffer(280, 210, wl_shm::Format::Argb8888, &scaled_frame);
    t1.surface.set_buffer_scale(1);
    t1.surface.attach(Some(&scaled_buf.wl_buffer), 0, 0);
    t1.surface.damage_buffer(0, 0, 280, 210);
    t1.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives 280x210 fractional-scaled buffer with 160x120 viewport",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|snap| snap.width == 280 && snap.height == 210)
                && h.host.toplevel_viewport_dst(0) == Some(Size::from((160, 120)))
        },
    );
    let host_snap = h
        .host
        .toplevel_buffer(0)
        .expect("Fractional-scaled host buffer missing.");
    assert_eq!(host_snap.pixels, scaled_frame);
    assert_eq!(h.host.toplevel_buffer_scale(0), 1);
    assert_eq!(
        h.host.toplevel_viewport_dst(0),
        Some(Size::from((160, 120))),
    );
    assert_eq!(
        h.app.surface_fractional_scales(&t1.surface).len(),
        scales_after_210,
    );

    // 5. Reconnect onto a fresh host advertising `180` (1.5x):
    //    disconnect clears server session state, fresh `wprsc` creates fresh
    //    `WpFractionalScaleV1` objects, and both toplevels receive `180` while
    //    `t1`'s viewport destination & pixels resync cleanly.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd processes client disconnect and clears session fractional scales",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.server
                    .state()
                    .surface_preferred_fractional_scale(t2_wid)
                    .is_none()
        },
    );
    h.roundtrip_app();

    h.reconnect_client_on_host(
        ClientOptions::default(),
        MockHost::with_fractional_scale(true, Some(180)),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host re-delivers preferred_scale(180) and resyncs viewport",
        |h| {
            h.host.toplevel_count() == 2
                && h.app.surface_fractional_scales(&t1.surface).last() == Some(&180)
                && h.app.surface_fractional_scales(&t2.surface).last() == Some(&180)
                && (0..h.host.toplevel_count()).any(|idx| {
                    h.host
                        .toplevel_buffer(idx)
                        .is_some_and(|snap| snap.width == 280 && snap.height == 210)
                        && h.host.toplevel_viewport_dst(idx) == Some(Size::from((160, 120)))
                })
        },
    );
    assert!(h.host.state.fractional_scale_created_count >= 2);
    let resynced_t1 = (0..h.host.toplevel_count())
        .find(|&idx| {
            h.host
                .toplevel_buffer(idx)
                .is_some_and(|snap| snap.width == 280 && snap.height == 210)
        })
        .expect("Resynced fractional-scaled t1 missing on fresh host.");
    assert_eq!(
        h.host.toplevel_buffer(resynced_t1).unwrap().pixels,
        scaled_frame,
    );
    assert_eq!(
        h.host.toplevel_viewport_dst(resynced_t1),
        Some(Size::from((160, 120))),
    );

    // 6. Clean destroy teardown: destroying `wp_fractional_scale_v1`,
    //    `wp_viewport`, and both toplevels removes them on the host without
    //    protocol errors.
    fs2.destroy();
    t2.destroy();
    fs1.destroy();
    vp1.destroy();
    t1.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down destroyed fractional-scaled toplevels cleanly",
        |h| h.host.toplevel_count() == 0,
    );
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_fractional_scale_v1_fallback_and_noop_when_host_lacks_global() {
    let mut h = E2eHarness::with_mock_host(
        "fractional-scale-no-host-global",
        ClientOptions::default(),
        MockHost::with_fractional_scale(false, None),
    );

    let frame1 = make_pattern_frame(256, 192, 79);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "No Fractional Scale Global Window",
        "org.wprs.e2e.fractional_scale.noop",
        None,
        256,
        192,
        &frame1,
    );
    assert!(!h.host.toplevel_has_fractional_scale(0));
    assert_eq!(h.host.state.fractional_scale_created_count, 0);
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Initial buffer missing.")
            .pixels,
        frame1,
    );

    // Remote app still gets `wp_fractional_scale_v1` from `wprsd` and receives
    // fallback integer scale `120` (1.0x), then tracks host integer output
    // scale changes (`1 -> 2 -> 1`) cleanly without errors.
    let fs = h.app.get_fractional_scale(&toplevel.surface);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives fallback preferred_scale(120)",
        |h| h.app.surface_fractional_scales(&toplevel.surface) == [120],
    );

    h.host.enter_toplevel_on_default_output(0);
    h.host.set_default_output_scale(2);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives fallback preferred_scale(240) on 2x output",
        |h| h.app.surface_fractional_scales(&toplevel.surface).last() == Some(&240),
    );

    h.host.set_default_output_scale(1);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives fallback preferred_scale(120) after returning to 1x",
        |h| h.app.surface_fractional_scales(&toplevel.surface).last() == Some(&120),
    );

    // Pixel commits continue working normally without host fractional-scale.
    let frame2 = make_pattern_frame(256, 192, 83);
    let _buf2 = commit_toplevel_frame(&mut h, &toplevel, 256, 192, (0, 0, 256, 192), &frame2, 2);
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Second buffer missing.")
            .pixels,
        frame2,
    );
    assert!(!h.host.toplevel_has_fractional_scale(0));
    assert_eq!(h.host.state.fractional_scale_created_count, 0);

    fs.destroy();
    toplevel.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down fallback toplevel cleanly",
        |h| h.host.toplevel_count() == 0,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_cursor_shape_v1_forwarding_transitions_and_reconnect() {
    let mut h = E2eHarness::with_mock_host(
        "cursor-shape-forwarding",
        ClientOptions::default(),
        MockHost::with_cursor_shape(true),
    );

    let frame = make_pattern_frame(160, 120, 89);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Cursor Shape Window",
        "org.wprs.e2e.cursor_shape.native",
        None,
        160,
        120,
        &frame,
    );

    // Move host pointer onto the toplevel and wait for the remote app's enter serial.
    let host_surface = h.host.state.toplevels[0].wl_surface().clone();
    h.host.clear_cursor_events();
    h.host.pointer_motion(&host_surface, 24.0, 32.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives wl_pointer.enter for cursor-shape test",
        |h| h.app.last_pointer_enter_serial().is_some(),
    );
    let enter_serial = h
        .app
        .last_pointer_enter_serial()
        .expect("Missing remote app pointer enter serial.");

    let shape_device = h.app.get_cursor_shape_device();
    assert_eq!(shape_device.version(), 2);

    // 1. Named shapes: Text -> Pointer -> Move (zero cursor surface allocation).
    let created_surfaces_before_shapes = h.host.state.created_surfaces;
    shape_device.set_shape(enter_serial, ClientCursorShape::Text);
    shape_device.set_shape(enter_serial, ClientCursorShape::Pointer);
    shape_device.set_shape(enter_serial, ClientCursorShape::Move);
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives Named(Text), Named(Pointer), Named(Move)",
        |h| h.host.cursor_events().len() >= 3,
    );
    assert_eq!(
        h.host.state.created_surfaces, created_surfaces_before_shapes,
        "Native wp_cursor_shape_v1 shapes must not allocate host cursor surfaces."
    );

    // 2. Transition to custom bitmap cursor surface via wl_pointer.set_cursor.
    let cursor_surface = h.app.create_surface();
    let cursor_pixels = make_pattern_frame(16, 16, 97);
    let cursor_buf = h
        .app
        .create_shm_buffer(16, 16, wl_shm::Format::Argb8888, &cursor_pixels);
    cursor_surface.attach(Some(&cursor_buf.wl_buffer), 0, 0);
    cursor_surface.damage_buffer(0, 0, 16, 16);
    cursor_surface.commit();
    h.app
        .set_cursor_surface(enter_serial, Some(&cursor_surface), 4, 5);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives custom bitmap cursor Surface",
        |h| h.host.cursor_events().len() >= 4,
    );

    // 3. Transition to Hidden, then back to Named(Wait).
    h.app.set_cursor_surface(enter_serial, None, 0, 0);
    h.pump_until(DEFAULT_TIMEOUT, "host receives Hidden cursor", |h| {
        h.host.cursor_events().len() >= 5
    });

    shape_device.set_shape(enter_serial, ClientCursorShape::Wait);
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host receives Named(Wait) cursor", |h| {
        h.host.cursor_events().len() >= 6
    });

    // Verify exact transition order and bitmap surface contents/hotspot.
    let events = h.host.cursor_events();
    assert_eq!(events.len(), 6, "Unexpected host cursor events: {events:?}");
    assert_eq!(events[0], HostCursorEvent::Named(CursorIcon::Text));
    assert_eq!(events[1], HostCursorEvent::Named(CursorIcon::Pointer));
    assert_eq!(events[2], HostCursorEvent::Named(CursorIcon::Move));
    let HostCursorEvent::Surface {
        surface_id: host_cursor_id,
        hotspot,
    } = &events[3]
    else {
        panic!(
            "Expected HostCursorEvent::Surface at index 3, got {:?}",
            events[3]
        );
    };
    assert_eq!(*hotspot, Point::from((4, 5)));
    let host_cursor_buf = h
        .host
        .surface_record(host_cursor_id)
        .and_then(|rec| rec.buffer.as_ref())
        .expect("Host cursor surface missing committed buffer.");
    assert_eq!(host_cursor_buf.width, 16);
    assert_eq!(host_cursor_buf.height, 16);
    assert_eq!(host_cursor_buf.pixels, cursor_pixels);
    assert_eq!(events[4], HostCursorEvent::Hidden);
    assert_eq!(events[5], HostCursorEvent::Named(CursorIcon::Wait));

    // 4. Verify v2-only shapes (DndAsk, AllResize) and Default transition.
    h.host.clear_cursor_events();
    shape_device.set_shape(enter_serial, ClientCursorShape::DndAsk);
    shape_device.set_shape(enter_serial, ClientCursorShape::AllResize);
    shape_device.set_shape(enter_serial, ClientCursorShape::Default);
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives v2 shapes DndAsk, AllResize, and Default",
        |h| h.host.cursor_events().len() >= 3,
    );
    assert_eq!(
        h.host.cursor_events(),
        &[
            HostCursorEvent::Named(CursorIcon::DndAsk),
            HostCursorEvent::Named(CursorIcon::AllResize),
            HostCursorEvent::Named(CursorIcon::Default),
        ]
    );

    // 5. Re-enter after pointer leave refreshes host enter serial cleanly.
    h.host.pointer_leave();
    h.pump_until(DEFAULT_TIMEOUT, "remote app receives pointer leave", |h| {
        h.app
            .state
            .pointer_events
            .iter()
            .any(|ev| matches!(ev, AppPointerEvent::Leave { .. }))
    });
    let prev_enter_count = h
        .app
        .state
        .pointer_events
        .iter()
        .filter(|ev| matches!(ev, AppPointerEvent::Enter { .. }))
        .count();
    h.host.clear_cursor_events();
    h.host.pointer_motion(&host_surface, 40.0, 40.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives second pointer enter",
        |h| {
            h.app
                .state
                .pointer_events
                .iter()
                .filter(|ev| matches!(ev, AppPointerEvent::Enter { .. }))
                .count()
                > prev_enter_count
        },
    );
    let enter_serial_2 = h
        .app
        .last_pointer_enter_serial()
        .expect("Missing second pointer enter serial.");
    assert_ne!(enter_serial_2, enter_serial);
    shape_device.set_shape(enter_serial_2, ClientCursorShape::Crosshair);
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives Named(Crosshair) after re-enter",
        |h| {
            h.host
                .cursor_events()
                .contains(&HostCursorEvent::Named(CursorIcon::Crosshair))
        },
    );

    // 6. Reconnect onto a fresh host advertising wp_cursor_shape_v1.
    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd processes disconnect", |h| {
        !h.server.state().serializer.other_end_connected()
    });
    h.reconnect_client_on_host(ClientOptions::default(), MockHost::with_cursor_shape(true));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host resyncs toplevel after reconnect",
        |h| h.host.toplevel_count() == 1 && h.host.toplevel_buffer(0).is_some(),
    );

    let prev_enter_count = h
        .app
        .state
        .pointer_events
        .iter()
        .filter(|ev| matches!(ev, AppPointerEvent::Enter { .. }))
        .count();
    let fresh_host_surface = h.host.state.toplevels[0].wl_surface().clone();
    h.host.clear_cursor_events();
    h.host.pointer_motion(&fresh_host_surface, 12.0, 12.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives pointer enter after reconnect",
        |h| {
            h.app
                .state
                .pointer_events
                .iter()
                .filter(|ev| matches!(ev, AppPointerEvent::Enter { .. }))
                .count()
                > prev_enter_count
        },
    );
    let enter_serial_3 = h
        .app
        .last_pointer_enter_serial()
        .expect("Missing post-reconnect pointer enter serial.");
    shape_device.set_shape(enter_serial_3, ClientCursorShape::Grab);
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives Named(Grab) after reconnect",
        |h| {
            h.host
                .cursor_events()
                .contains(&HostCursorEvent::Named(CursorIcon::Grab))
        },
    );

    shape_device.destroy();
    cursor_surface.destroy();
    toplevel.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down cursor-shape toplevel cleanly",
        |h| h.host.toplevel_count() == 0,
    );
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_cursor_shape_v1_fallback_when_host_lacks_global() {
    let mut h = E2eHarness::with_mock_host(
        "cursor-shape-fallback",
        ClientOptions::default(),
        MockHost::with_cursor_shape(false),
    );
    assert!(
        !fresh_registry_contains(&mut h, "wp_cursor_shape_manager_v1"),
        "Fresh registry must not see wp_cursor_shape_manager_v1 when host omits it.",
    );

    let frame = make_pattern_frame(160, 120, 101);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Cursor Shape Fallback Window",
        "org.wprs.e2e.cursor_shape.fallback",
        None,
        160,
        120,
        &frame,
    );

    let host_surface = h.host.state.toplevels[0].wl_surface().clone();
    h.host.clear_cursor_events();
    h.host.pointer_motion(&host_surface, 20.0, 20.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives wl_pointer.enter on legacy host",
        |h| h.app.last_pointer_enter_serial().is_some(),
    );
    let enter_serial = h
        .app
        .last_pointer_enter_serial()
        .expect("Missing remote app pointer enter serial.");

    // Remote app still gets wp_cursor_shape_v1 from wprsd and requests Text;
    // wprsc falls back cleanly to xcursor theme bitmap cursor on the host.
    let shape_device = h.app.get_cursor_shape_device();
    shape_device.set_shape(enter_serial, ClientCursorShape::Text);
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "legacy host receives themed bitmap cursor fallback for Named(Text)",
        |h| {
            h.host
                .cursor_events()
                .iter()
                .any(|ev| matches!(ev, HostCursorEvent::Surface { .. }))
        },
    );
    assert!(
        !h.host
            .cursor_events()
            .iter()
            .any(|ev| matches!(ev, HostCursorEvent::Named(_))),
        "Host without wp_cursor_shape_manager_v1 must never receive Named events."
    );
    let HostCursorEvent::Surface {
        surface_id: themed_surf_id,
        ..
    } = h.host.cursor_events().last().unwrap()
    else {
        unreachable!();
    };
    let themed_buf = h
        .host
        .surface_record(themed_surf_id)
        .and_then(|rec| rec.buffer.as_ref())
        .expect("Themed fallback cursor surface must have a committed SHM buffer.");
    assert!(themed_buf.width > 0 && themed_buf.height > 0);

    // Transitions to Hidden, custom remote Surface, and back to Named(Pointer)
    // all work seamlessly on the legacy host.
    h.host.clear_cursor_events();
    h.app.set_cursor_surface(enter_serial, None, 0, 0);
    h.pump_until(DEFAULT_TIMEOUT, "legacy host receives Hidden cursor", |h| {
        h.host.cursor_events().contains(&HostCursorEvent::Hidden)
    });

    let cursor_surface = h.app.create_surface();
    let cursor_pixels = make_pattern_frame(16, 16, 103);
    let cursor_buf = h
        .app
        .create_shm_buffer(16, 16, wl_shm::Format::Argb8888, &cursor_pixels);
    cursor_surface.attach(Some(&cursor_buf.wl_buffer), 0, 0);
    cursor_surface.damage_buffer(0, 0, 16, 16);
    cursor_surface.commit();
    h.app
        .set_cursor_surface(enter_serial, Some(&cursor_surface), 2, 3);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "legacy host receives custom remote cursor Surface",
        |h| {
            h.host.cursor_events().iter().any(|ev| {
                matches!(
                    ev,
                    HostCursorEvent::Surface { hotspot, .. } if *hotspot == Point::from((2, 3))
                )
            })
        },
    );
    let HostCursorEvent::Surface {
        surface_id: custom_surf_id,
        ..
    } = h.host.cursor_events().last().unwrap()
    else {
        unreachable!();
    };
    assert_eq!(
        h.host
            .surface_record(custom_surf_id)
            .and_then(|rec| rec.buffer.as_ref())
            .expect("Custom cursor buffer missing.")
            .pixels,
        cursor_pixels,
    );

    let events_before_pointer = h.host.cursor_events().len();
    shape_device.set_shape(enter_serial, ClientCursorShape::Pointer);
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "legacy host receives themed fallback for Named(Pointer)",
        |h| h.host.cursor_events().len() > events_before_pointer,
    );
    assert!(matches!(
        h.host.cursor_events().last(),
        Some(HostCursorEvent::Surface { .. })
    ));

    shape_device.destroy();
    cursor_surface.destroy();
    toplevel.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "legacy host tears down fallback cursor toplevel cleanly",
        |h| h.host.toplevel_count() == 0,
    );
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_single_pixel_buffer_v1_forwarding_transitions_and_reconnect() {
    let mut h = E2eHarness::with_mock_host(
        "single-pixel-forwarding",
        ClientOptions::default(),
        MockHost::with_single_pixel_buffer(true),
    );

    let toplevel = h.app.create_toplevel(
        "Single Pixel Window",
        "org.wprs.e2e.single_pixel.native",
        None,
    );
    let xdg_id = toplevel.xdg_surface.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "single-pixel toplevel receives initial configure",
        |h| {
            h.app
                .state
                .toplevel_configures
                .iter()
                .any(|cfg| cfg.xdg_surface_id == xdg_id)
        },
    );
    let init_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_id)
        .expect("Initial configure missing.")
        .serial;
    toplevel.xdg_surface.ack_configure(init_serial);

    let viewport = h.app.get_viewport(&toplevel.surface);
    viewport.set_source(0.0, 0.0, 1.0, 1.0);
    viewport.set_destination(320, 240);
    toplevel.xdg_surface.set_window_geometry(0, 0, 320, 240);

    // 1. Translucent single-pixel buffer with `wp_viewport` source + destination.
    let color1 = SinglePixelBuffer {
        r: 0x8000_0000,
        g: 0x4000_0000,
        b: 0x2000_0000,
        a: 0x8000_0000,
    };
    let (spb1, released1) = h
        .app
        .create_single_pixel_buffer(color1.r, color1.g, color1.b, color1.a);
    toplevel.surface.attach(Some(&spb1), 0, 0);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes translucent SinglePixelBuffer color1 and remote wl_buffer released",
        |h| {
            released1.load(Ordering::Acquire)
                && h.host
                    .toplevel_single_pixel_buffer(0)
                    .is_some_and(|snap| snap.color == color1)
        },
    );
    assert!(
        h.host.toplevel_buffer(0).is_none(),
        "Native wp_single_pixel_buffer_v1 host must not receive a wl_shm buffer."
    );
    let snap1 = h
        .host
        .toplevel_single_pixel_buffer(0)
        .expect("Missing color1 snapshot.");
    assert_eq!(
        snap1.buffer_damage,
        vec![Rectangle::new((0, 0).into(), (1, 1).into())]
    );
    assert_eq!(
        h.host.toplevel_viewport_src(0),
        Some(Rectangle::new((0.0, 0.0).into(), (1.0, 1.0).into()))
    );
    assert_eq!(
        h.host.toplevel_viewport_dst(0),
        Some(Size::from((320, 240)))
    );
    assert_eq!(h.host.state.single_pixel_buffers_destroyed, 0);

    // 2. Opaque single-pixel buffer with updated destination size -> replaces
    //    `color1` and destroys the released host `wl_buffer`.
    let color2 = SinglePixelBuffer {
        r: 0,
        g: u32::MAX,
        b: 0x7FFF_FFFF,
        a: u32::MAX,
    };
    let (spb2, released2) = h
        .app
        .create_single_pixel_buffer(color2.r, color2.g, color2.b, color2.a);
    viewport.set_destination(480, 360);
    toplevel.xdg_surface.set_window_geometry(0, 0, 480, 360);
    toplevel.surface.attach(Some(&spb2), 0, 0);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes opaque SinglePixelBuffer color2 and destroys color1",
        |h| {
            released2.load(Ordering::Acquire)
                && h.host
                    .toplevel_single_pixel_buffer(0)
                    .is_some_and(|snap| snap.color == color2)
                && h.host.state.single_pixel_buffers_destroyed >= 1
        },
    );
    assert!(h.host.toplevel_buffer(0).is_none());
    assert_eq!(
        h.host.toplevel_viewport_dst(0),
        Some(Size::from((480, 360)))
    );
    assert_eq!(h.host.state.single_pixel_buffers_destroyed, 1);

    // 3. Transition `SPB -> wl_shm`: full pattern frame renders bit-exact and
    //    destroys the previous host single-pixel `wl_buffer`.
    let frame_a = make_pattern_frame(320, 240, 107);
    let shm_buf_a = h
        .app
        .create_shm_buffer(320, 240, wl_shm::Format::Argb8888, &frame_a);
    viewport.set_source(-1.0, -1.0, -1.0, -1.0);
    viewport.set_destination(-1, -1);
    toplevel.xdg_surface.set_window_geometry(0, 0, 320, 240);
    toplevel.surface.attach(Some(&shm_buf_a.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 320, 240);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes wl_shm frame_a and destroys color2",
        |h| {
            h.host.toplevel_buffer(0).is_some()
                && h.host.toplevel_single_pixel_buffer(0).is_none()
                && h.host.state.single_pixel_buffers_destroyed >= 2
        },
    );
    assert_eq!(
        h.host.toplevel_buffer(0).expect("Missing frame_a.").pixels,
        frame_a
    );
    assert_eq!(h.host.state.single_pixel_buffers_destroyed, 2);

    // 4. Transition `wl_shm -> SPB(color3)`.
    let color3 = SinglePixelBuffer {
        r: u32::MAX,
        g: 0x8000_0000,
        b: 0,
        a: 0xC000_0000,
    };
    let (spb3, released3) = h
        .app
        .create_single_pixel_buffer(color3.r, color3.g, color3.b, color3.a);
    viewport.set_destination(320, 240);
    toplevel.surface.attach(Some(&spb3), 0, 0);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes SinglePixelBuffer color3 after wl_shm",
        |h| {
            released3.load(Ordering::Acquire)
                && h.host
                    .toplevel_single_pixel_buffer(0)
                    .is_some_and(|snap| snap.color == color3)
        },
    );
    assert!(h.host.toplevel_buffer(0).is_none());
    assert_eq!(
        h.host.toplevel_viewport_dst(0),
        Some(Size::from((320, 240)))
    );

    // 5. Transition `SPB(color3) -> wl_shm(frame_a)` with the exact same pixels
    //    as step 3 renders bit-exact and destroys `color3`.
    let shm_buf_a2 = h
        .app
        .create_shm_buffer(320, 240, wl_shm::Format::Argb8888, &frame_a);
    viewport.set_destination(-1, -1);
    toplevel.surface.attach(Some(&shm_buf_a2.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 320, 240);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes returned identical wl_shm frame_a and destroys color3",
        |h| {
            h.host.toplevel_buffer(0).is_some()
                && h.host.toplevel_single_pixel_buffer(0).is_none()
                && h.host.state.single_pixel_buffers_destroyed >= 3
        },
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Missing returned frame_a.")
            .pixels,
        frame_a
    );
    assert_eq!(h.host.state.single_pixel_buffers_destroyed, 3);

    // 6. Switch back to `SPB(color3)` with viewport, then disconnect/reconnect
    //    onto a fresh host: `wprsd` must replay `color3` + viewport cleanly.
    let (spb3_again, released3_again) = h
        .app
        .create_single_pixel_buffer(color3.r, color3.g, color3.b, color3.a);
    viewport.set_destination(320, 240);
    toplevel.surface.attach(Some(&spb3_again), 0, 0);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes SinglePixelBuffer color3 before reconnect",
        |h| {
            released3_again.load(Ordering::Acquire)
                && h.host
                    .toplevel_single_pixel_buffer(0)
                    .is_some_and(|snap| snap.color == color3)
        },
    );

    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd observes disconnect", |h| {
        !h.server.state().serializer.other_end_connected()
    });
    h.roundtrip_app();

    h.reconnect_client_on_host(
        ClientOptions::default(),
        MockHost::with_single_pixel_buffer(true),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host replays SinglePixelBuffer color3 and viewport after reconnect",
        |h| {
            h.host.toplevel_count() == 1
                && h.host
                    .toplevel_single_pixel_buffer(0)
                    .is_some_and(|snap| snap.color == color3)
        },
    );
    assert!(h.host.toplevel_buffer(0).is_none());
    assert_eq!(
        h.host.toplevel_viewport_dst(0),
        Some(Size::from((320, 240)))
    );

    // 7. `attach(NULL)` unmaps cleanly and destroys the host single-pixel `wl_buffer`.
    toplevel.surface.attach(None, 0, 0);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes unmap and destroys detached single-pixel wl_buffer",
        |h| {
            h.host.toplevel_single_pixel_buffer(0).is_none()
                && h.host.toplevel_buffer(0).is_none()
                && h.host.state.single_pixel_buffers_destroyed >= 1
        },
    );
    assert_eq!(h.host.state.single_pixel_buffers_destroyed, 1);

    spb1.destroy();
    spb2.destroy();
    spb3.destroy();
    spb3_again.destroy();
    viewport.destroy();
    toplevel.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down single-pixel toplevel cleanly",
        |h| h.host.toplevel_count() == 0,
    );
    h.roundtrip_app();
    drop((shm_buf_a, shm_buf_a2));
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_single_pixel_buffer_v1_shm_fallback_when_host_lacks_global() {
    let mut h = E2eHarness::with_mock_host(
        "single-pixel-shm-fallback",
        ClientOptions::default(),
        MockHost::with_single_pixel_buffer(false),
    );

    let toplevel = h.app.create_toplevel(
        "Single Pixel Fallback Window",
        "org.wprs.e2e.single_pixel.fallback",
        None,
    );
    let xdg_id = toplevel.xdg_surface.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fallback single-pixel toplevel receives initial configure",
        |h| {
            h.app
                .state
                .toplevel_configures
                .iter()
                .any(|cfg| cfg.xdg_surface_id == xdg_id)
        },
    );
    let init_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_id)
        .expect("Initial configure missing.")
        .serial;
    toplevel.xdg_surface.ack_configure(init_serial);

    let viewport = h.app.get_viewport(&toplevel.surface);
    viewport.set_destination(320, 240);
    toplevel.xdg_surface.set_window_geometry(0, 0, 320, 240);

    // 1. Translucent single-pixel buffer -> 1x1 `Argb8888` `wl_shm` with exact
    //    rounded BGRA bytes + `damage_buffer(0, 0, 1, 1)` + viewport destination.
    let translucent = SinglePixelBuffer {
        r: 0x8000_0000,
        g: 0x7FFF_FFFF,
        b: 0x4000_0000,
        a: 0x8000_0000,
    };
    let (spb1, released1) = h.app.create_single_pixel_buffer(
        translucent.r,
        translucent.g,
        translucent.b,
        translucent.a,
    );
    toplevel.surface.attach(Some(&spb1), 0, 0);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "legacy host receives 1x1 Argb8888 fallback wl_shm buffer",
        |h| released1.load(Ordering::Acquire) && h.host.toplevel_buffer(0).is_some(),
    );
    assert!(h.host.toplevel_single_pixel_buffer(0).is_none());
    let snap1 = h
        .host
        .toplevel_buffer(0)
        .expect("Missing translucent fallback shm snapshot.");
    assert_eq!((snap1.width, snap1.height), (1, 1));
    assert_eq!(snap1.format, host_wl_shm::Format::Argb8888);
    assert_eq!(snap1.pixels, vec![64, 127, 128, 128]);
    assert_eq!(
        snap1.buffer_damage,
        vec![Rectangle::new((0, 0).into(), (1, 1).into())]
    );
    assert_eq!(
        h.host.toplevel_viewport_dst(0),
        Some(Size::from((320, 240)))
    );

    // 2. Opaque single-pixel buffer -> 1x1 `Xrgb8888` `wl_shm` with updated viewport.
    let opaque = SinglePixelBuffer {
        r: u32::MAX,
        g: 0,
        b: 0x8000_0000,
        a: u32::MAX,
    };
    let (spb2, released2) = h
        .app
        .create_single_pixel_buffer(opaque.r, opaque.g, opaque.b, opaque.a);
    viewport.set_destination(640, 480);
    toplevel.xdg_surface.set_window_geometry(0, 0, 640, 480);
    toplevel.surface.attach(Some(&spb2), 0, 0);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "legacy host receives 1x1 Xrgb8888 fallback wl_shm buffer",
        |h| {
            released2.load(Ordering::Acquire)
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|snap| snap.commit_count >= 2)
        },
    );
    let snap2 = h
        .host
        .toplevel_buffer(0)
        .expect("Missing opaque fallback shm snapshot.");
    assert_eq!((snap2.width, snap2.height), (1, 1));
    assert_eq!(snap2.format, host_wl_shm::Format::Xrgb8888);
    assert_eq!(snap2.pixels, vec![128, 0, 255, 255]);
    assert_eq!(
        snap2.buffer_damage,
        vec![Rectangle::new((0, 0).into(), (1, 1).into())]
    );
    assert_eq!(
        h.host.toplevel_viewport_dst(0),
        Some(Size::from((640, 480)))
    );

    // 3. Transition to regular `wl_shm` frame and back to translucent SPB, then
    //    reconnect onto another host lacking `wp_single_pixel_buffer_manager_v1`.
    let frame = make_pattern_frame(160, 120, 109);
    let shm_buf = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame);
    viewport.set_destination(-1, -1);
    toplevel.xdg_surface.set_window_geometry(0, 0, 160, 120);
    toplevel.surface.attach(Some(&shm_buf.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "legacy host receives full wl_shm frame after fallback SPB",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|snap| snap.width == 160 && snap.height == 120)
        },
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, frame);

    let (spb3, released3) = h.app.create_single_pixel_buffer(
        translucent.r,
        translucent.g,
        translucent.b,
        translucent.a,
    );
    viewport.set_destination(320, 240);
    toplevel.xdg_surface.set_window_geometry(0, 0, 320, 240);
    toplevel.surface.attach(Some(&spb3), 0, 0);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "legacy host returns to 1x1 Argb8888 fallback wl_shm buffer",
        |h| {
            released3.load(Ordering::Acquire)
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|snap| snap.width == 1 && snap.height == 1)
        },
    );
    let snap4 = h.host.toplevel_buffer(0).unwrap();
    assert_eq!(snap4.format, host_wl_shm::Format::Argb8888);
    assert_eq!(snap4.pixels, vec![64, 127, 128, 128]);

    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd observes fallback disconnect", |h| {
        !h.server.state().serializer.other_end_connected()
    });
    h.roundtrip_app();

    h.reconnect_client_on_host(
        ClientOptions::default(),
        MockHost::with_single_pixel_buffer(false),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh legacy host replays 1x1 Argb8888 fallback wl_shm buffer and viewport",
        |h| h.host.toplevel_count() == 1 && h.host.toplevel_buffer(0).is_some(),
    );
    let replayed = h.host.toplevel_buffer(0).unwrap();
    assert_eq!((replayed.width, replayed.height), (1, 1));
    assert_eq!(replayed.format, host_wl_shm::Format::Argb8888);
    assert_eq!(replayed.pixels, vec![64, 127, 128, 128]);
    assert_eq!(
        h.host.toplevel_viewport_dst(0),
        Some(Size::from((320, 240)))
    );

    // 4. `attach(NULL)` detaches cleanly.
    toplevel.surface.attach(None, 0, 0);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "legacy host observes unmap after fallback SPB",
        |h| h.host.toplevel_buffer(0).is_none(),
    );

    spb1.destroy();
    spb2.destroy();
    spb3.destroy();
    viewport.destroy();
    toplevel.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "legacy host tears down fallback single-pixel toplevel cleanly",
        |h| h.host.toplevel_count() == 0,
    );
    h.roundtrip_app();
    drop(shm_buf);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_toplevel_icon_v1_forwarding_update_reconnect_and_clear() {
    let mut h = E2eHarness::with_mock_host(
        "toplevel-icon-forwarding",
        ClientOptions::default(),
        MockHost::with_toplevel_icon(Some(vec![24, 48])),
    );

    // 1. Remote app binds `xdg_toplevel_icon_manager_v1` and receives host
    //    preferred sizes `[24, 48]` + `done`.
    h.app.bind_toplevel_icon_manager();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives host preferred toplevel icon sizes and done",
        |h| h.app.state.toplevel_icon_sizes_done,
    );
    assert_eq!(h.app.state.toplevel_icon_sizes, vec![24, 48]);

    let frame = make_pattern_frame(160, 120, 121);
    let (toplevel, _frame_buf) = map_initial_toplevel(
        &mut h,
        "Icon Window",
        "org.wprs.e2e.toplevel_icon",
        None,
        160,
        120,
        &frame,
    );

    // 2. Set icon1 with name `"org.example.app"` + 32x32 @ scale 1 ARGB8888 +
    //    64x64 @ scale 2 XRGB8888, destroy icon + buffers immediately after
    //    `set_icon`, then commit.
    let icon1_32 = make_pattern_frame(32, 32, 11);
    let icon1_64 = make_pattern_frame(64, 64, 22);
    let expected_icon1 = ToplevelIcon {
        name: Some("org.example.app".to_string()),
        buffers: vec![
            ToplevelIconBuffer {
                size: 32,
                scale: 1,
                format: BufferFormat::Argb8888,
                data: icon1_32.clone(),
            },
            ToplevelIconBuffer {
                size: 64,
                scale: 2,
                format: BufferFormat::Xrgb8888,
                data: icon1_64.clone(),
            },
        ],
    };
    {
        let buf32 = h
            .app
            .create_shm_buffer(32, 32, wl_shm::Format::Argb8888, &icon1_32);
        let buf64 = h
            .app
            .create_shm_buffer(64, 64, wl_shm::Format::Xrgb8888, &icon1_64);
        let icon1 = h.app.create_toplevel_icon();
        icon1.set_name("org.example.app".to_string());
        icon1.add_buffer(&buf32.wl_buffer, 1);
        icon1.add_buffer(&buf64.wl_buffer, 2);
        h.app.set_toplevel_icon(&toplevel, Some(&icon1));
        icon1.destroy();
    }
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives exact icon1 name and pixel buffers at scale 1 and 2",
        |h| h.host.toplevel_icon(0) == Some(&expected_icon1),
    );
    assert_eq!(h.host.state.toplevel_icon_created, 1);
    assert_eq!(h.host.state.toplevel_icon_buffer_destroyed_before_icon, 0);

    // 3. Update to icon2 -> MockHost receives exact icon2 and destroys icon1
    //    strictly before its backing `wl_buffer`s.
    let icon2_16 = make_pattern_frame(16, 16, 33);
    let expected_icon2 = ToplevelIcon {
        name: Some("org.example.updated".to_string()),
        buffers: vec![ToplevelIconBuffer {
            size: 16,
            scale: 1,
            format: BufferFormat::Argb8888,
            data: icon2_16.clone(),
        }],
    };
    {
        let buf16 = h
            .app
            .create_shm_buffer(16, 16, wl_shm::Format::Argb8888, &icon2_16);
        let icon2 = h.app.create_toplevel_icon();
        icon2.set_name("org.example.updated".to_string());
        icon2.add_buffer(&buf16.wl_buffer, 1);
        h.app.set_toplevel_icon(&toplevel, Some(&icon2));
        icon2.destroy();
    }
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost updates to exact icon2 and destroys previous host icon cleanly",
        |h| {
            h.host.toplevel_icon(0) == Some(&expected_icon2)
                && h.host.state.toplevel_icon_destroyed >= 1
        },
    );
    assert_eq!(h.host.state.toplevel_icon_buffer_destroyed_before_icon, 0);

    // 4. Reconnect onto a fresh host advertising `[24, 48]` -> icon2 replays
    //    automatically with exact name and pixels.
    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd observes disconnect", |h| {
        !h.server.state().serializer.other_end_connected()
    });
    h.roundtrip_app();

    h.reconnect_client_on_host(
        ClientOptions::default(),
        MockHost::with_toplevel_icon(Some(vec![24, 48])),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host replays icon2 on reconnect",
        |h| h.host.toplevel_count() == 1 && h.host.toplevel_icon(0) == Some(&expected_icon2),
    );
    assert_eq!(h.host.state.toplevel_icon_buffer_destroyed_before_icon, 0);

    // 5. Clear icon via `set_icon(None)` -> host resets toplevel icon to `None`
    //    and destroys the active host icon cleanly.
    h.app.set_toplevel_icon(&toplevel, None);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost clears toplevel icon after set_icon(None)",
        |h| h.host.toplevel_icon(0).is_none() && h.host.state.toplevel_icon_destroyed >= 1,
    );
    assert_eq!(h.host.state.toplevel_icon_buffer_destroyed_before_icon, 0);

    toplevel.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost tears down toplevel cleanly",
        |h| h.host.toplevel_count() == 0,
    );
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_toplevel_icon_v1_noop_when_host_lacks_global() {
    let mut h = E2eHarness::with_mock_host(
        "toplevel-icon-noop",
        ClientOptions::default(),
        MockHost::with_toplevel_icon(None),
    );

    // Remote app still receives default sizes + `done` from `wprsd`.
    h.app.bind_toplevel_icon_manager();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives default toplevel icon sizes and done",
        |h| h.app.state.toplevel_icon_sizes_done,
    );
    assert_eq!(
        h.app.state.toplevel_icon_sizes,
        DEFAULT_TOPLEVEL_ICON_SIZES
            .into_iter()
            .map(|s| s as i32)
            .collect::<Vec<_>>(),
    );

    let frame1 = make_pattern_frame(160, 120, 131);
    let (toplevel, _frame_buf1) = map_initial_toplevel(
        &mut h,
        "No-Op Icon Window",
        "org.wprs.e2e.toplevel_icon.noop",
        None,
        160,
        120,
        &frame1,
    );

    // Setting an icon when the host omits `xdg_toplevel_icon_manager_v1` is a
    // clean no-op on `wprsc` with zero errors.
    let icon_pixels = make_pattern_frame(32, 32, 44);
    {
        let icon_buf = h
            .app
            .create_shm_buffer(32, 32, wl_shm::Format::Argb8888, &icon_pixels);
        let icon = h.app.create_toplevel_icon();
        icon.set_name("org.example.noop".to_string());
        icon.add_buffer(&icon_buf.wl_buffer, 1);
        h.app.set_toplevel_icon(&toplevel, Some(&icon));
        icon.destroy();
    }
    toplevel.surface.commit();
    h.app.flush();
    h.roundtrip_app();

    // Subsequent frame renders bit-exactly, confirming zero protocol disruption.
    let frame2 = make_pattern_frame(160, 120, 137);
    let frame_buf2 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame2);
    toplevel.surface.attach(Some(&frame_buf2.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host renders second frame bit-exactly after no-op icon update",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|snap| snap.commit_count >= 2 && snap.pixels == frame2)
        },
    );
    assert_eq!(h.host.state.toplevel_icon_created, 0);
    assert_eq!(h.host.state.toplevel_icon_set_count, 0);
    assert!(h.host.toplevel_icon(0).is_none());

    toplevel.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down no-op icon toplevel cleanly",
        |h| h.host.toplevel_count() == 0,
    );
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_activation_v1_host_token_forwarding_activate_and_disconnect() {
    use crate::mock_host::MockHostActivationTokenCommit;

    let mut h = E2eHarness::with_mock_host(
        "xdg-activation-forwarding",
        ClientOptions::default(),
        MockHost::with_xdg_activation(true),
    );

    // 1. Map two toplevel surfaces: initiating window A and target window B.
    let frame_a = make_pattern_frame(160, 120, 141);
    let (toplevel_a, _buf_a) = map_initial_toplevel(
        &mut h,
        "Activator Window A",
        "org.wprs.e2e.activation.a",
        None,
        160,
        120,
        &frame_a,
    );
    let frame_b = make_pattern_frame(160, 120, 149);
    let (toplevel_b, _buf_b) = map_initial_toplevel(
        &mut h,
        "Target Window B",
        "org.wprs.e2e.activation.b",
        None,
        160,
        120,
        &frame_b,
    );
    let host_surface_a = h.host.toplevel_surface(0);
    let host_surface_b = h.host.toplevel_surface(1);
    let host_surface_a_id = host_surface_a.id();
    let host_surface_b_id = host_surface_b.id();

    // 2. Inject a real host pointer click on Window A so `SerialMap` maps the
    //    remote button serial back to the exact host button serial.
    h.host.pointer_motion(&host_surface_a, 24.0, 24.0);
    h.host.pointer_button(0x110, true);
    let expected_host_serial = h
        .host
        .state
        .last_pointer_button_serial
        .expect("MockHost must record pointer button serial.");
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives pointer button press on Window A",
        |h| {
            h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Button {
                        button: 0x110,
                        pressed: true,
                        ..
                    }
                )
            })
        },
    );
    let remote_button_serial = h
        .app
        .state
        .pointer_events
        .iter()
        .find_map(|ev| match *ev {
            AppPointerEvent::Button {
                serial,
                button: 0x110,
                pressed: true,
            } => Some(serial),
            _ => None,
        })
        .expect("Remote app must have pointer button press serial.");

    // 3. Remote App A creates a token with mapped serial + surface A + app_id
    //    and receives the exact host-minted token via `done`.
    let (tok_a, received_tok_a) = h.app.request_activation_token(
        Some(remote_button_serial),
        Some(&toplevel_a.surface),
        Some("org.wprs.e2e.activation.b"),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives host-minted activation token",
        |_| received_tok_a.lock().unwrap().is_some(),
    );
    let host_token = received_tok_a.lock().unwrap().clone().unwrap();
    assert_eq!(host_token, "host-tok-1");
    assert_eq!(
        h.host.state.activation_token_commits,
        vec![MockHostActivationTokenCommit {
            token: "host-tok-1".to_string(),
            serial: Some(expected_host_serial),
            surface_id: Some(host_surface_a_id),
            app_id: Some("org.wprs.e2e.activation.b".to_string()),
        }]
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc destroys completed host xdg_activation_token_v1 proxy",
        |h| h.host.state.activation_tokens_destroyed == 1,
    );
    tok_a.destroy();
    h.app.flush();

    // 4. Remote App activates Window B with the host-minted token AND with a
    //    direct external host token (modeling host -> remote XDG_ACTIVATION_TOKEN).
    h.app.activate_surface(&host_token, &toplevel_b.surface);
    h.app
        .activate_surface("external-host-token-42", &toplevel_b.surface);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives both host-minted and external activate requests",
        |h| h.host.state.activation_requests.len() == 2,
    );
    assert_eq!(
        h.host.state.activation_requests,
        vec![
            ("host-tok-1".to_string(), host_surface_b_id.clone()),
            ("external-host-token-42".to_string(), host_surface_b_id),
        ]
    );

    // 5. Disconnecting `wprsc` while a host token request is pending completes
    //    the remote app's token with a fallback token instead of hanging.
    h.host.state.hold_activation_tokens = true;
    let (tok_pending, received_pending) = h.app.request_activation_token(
        None,
        Some(&toplevel_a.surface),
        Some("org.wprs.e2e.pending"),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost holds pending activation token and wprsd tracks it",
        |h| {
            h.host.state.pending_activation_tokens.len() == 1
                && h.server.state().pending_activation_token_count() == 1
        },
    );
    assert_eq!(*received_pending.lock().unwrap(), None);

    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "disconnect completes pending remote activation token with fallback",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.server.state().pending_activation_token_count() == 0
                && received_pending.lock().unwrap().is_some()
        },
    );
    let disconnect_fallback = received_pending.lock().unwrap().clone().unwrap();
    assert!(!disconnect_fallback.is_empty());
    assert_ne!(disconnect_fallback, host_token);
    tok_pending.destroy();

    toplevel_b.destroy();
    toplevel_a.destroy();
    h.app.flush();
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_activation_v1_fallback_and_noop_when_host_lacks_global() {
    let mut h = E2eHarness::with_mock_host(
        "xdg-activation-missing-global",
        ClientOptions::default(),
        MockHost::with_xdg_activation(false),
    );

    let frame1 = make_pattern_frame(160, 120, 151);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "No-Activation Window",
        "org.wprs.e2e.activation.missing",
        None,
        160,
        120,
        &frame1,
    );

    // 1. Token creation still completes with a non-empty fallback token (never
    //    hangs!) even when the host lacks `xdg_activation_v1`.
    let (tok, received_tok) = h.app.request_activation_token(
        None,
        Some(&toplevel.surface),
        Some("org.wprs.e2e.activation.missing"),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives fallback activation token when host omits global",
        |_| received_tok.lock().unwrap().is_some(),
    );
    let fallback_token = received_tok.lock().unwrap().clone().unwrap();
    assert!(!fallback_token.is_empty());
    tok.destroy();

    // 2. Calling `activate` is a clean no-op with zero protocol errors.
    h.app.activate_surface(&fallback_token, &toplevel.surface);
    h.roundtrip_app();

    // 3. Subsequent frame renders bit-exactly, confirming zero disruption.
    let frame2 = make_pattern_frame(160, 120, 157);
    let buf2 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame2);
    toplevel.surface.attach(Some(&buf2.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host renders second frame bit-exactly after no-op activation",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|snap| snap.commit_count >= 2 && snap.pixels == frame2)
        },
    );
    assert_eq!(h.host.state.activation_tokens_created, 0);
    assert!(h.host.state.activation_requests.is_empty());

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_pointer_gestures_v1_v3_swipe_pinch_hold_and_disconnect() {
    let mut h = E2eHarness::with_mock_host(
        "pointer-gestures-v3",
        ClientOptions::default(),
        MockHost::with_pointer_gestures(Some(3)),
    );
    assert_eq!(h.host.state.pg_swipe_created, 1);
    assert_eq!(h.host.state.pg_pinch_created, 1);
    assert_eq!(h.host.state.pg_hold_created, 1);

    let frame = make_pattern_frame(160, 120, 163);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Pointer Gestures v3 Window",
        "org.wprs.e2e.pointer_gestures.v3",
        None,
        160,
        120,
        &frame,
    );
    let host_surface = h.host.toplevel_surface(0);
    let app_surface_id = toplevel.surface.id();

    // 1. Full swipe (begin -> update -> end), pinch (begin -> update -> end),
    //    and v3 hold (begin -> end normal & cancelled) roundtrip with exact
    //    wl_fixed-representable values, timestamps, fingers, surface, and
    //    SerialMap translation.
    let host_swipe_serial = h.host.send_swipe_begin(&host_surface, 1_000, 3);
    h.host.send_swipe_update(&host_surface, 1_016, 14.25, -8.5);
    h.host.send_swipe_end(&host_surface, 1_032, false);

    h.host.send_pinch_begin(&host_surface, 2_000, 2);
    h.host
        .send_pinch_update(&host_surface, 2_016, 3.5, -2.25, 1.375, -22.5);
    h.host.send_pinch_end(&host_surface, 2_032, false);

    h.host.send_hold_begin(&host_surface, 3_000, 3);
    h.host.send_hold_end(&host_surface, 3_250, false);

    h.host.send_hold_begin(&host_surface, 3_500, 4);
    h.host.send_hold_end(&host_surface, 3_600, true);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives full swipe, pinch, and hold v3 gesture sequences",
        |h| h.app.state.pointer_gesture_events.len() == 10,
    );

    let events = h.app.state.pointer_gesture_events.clone();
    let remote_swipe_serial = match &events[0] {
        AppPointerGestureEvent::SwipeBegin {
            serial,
            time: 1_000,
            surface_id,
            fingers: 3,
        } if *surface_id == app_surface_id => *serial,
        other => panic!("unexpected SwipeBegin: {other:?}"),
    };
    assert_eq!(
        events[1],
        AppPointerGestureEvent::SwipeUpdate {
            time: 1_016,
            dx: 14.25,
            dy: -8.5,
        }
    );
    assert!(matches!(
        events[2],
        AppPointerGestureEvent::SwipeEnd {
            time: 1_032,
            cancelled: false,
            ..
        }
    ));
    assert!(matches!(
        &events[3],
        AppPointerGestureEvent::PinchBegin {
            time: 2_000,
            surface_id,
            fingers: 2,
            ..
        } if *surface_id == app_surface_id
    ));
    assert_eq!(
        events[4],
        AppPointerGestureEvent::PinchUpdate {
            time: 2_016,
            dx: 3.5,
            dy: -2.25,
            scale: 1.375,
            rotation: -22.5,
        }
    );
    assert!(matches!(
        events[5],
        AppPointerGestureEvent::PinchEnd {
            time: 2_032,
            cancelled: false,
            ..
        }
    ));
    assert!(matches!(
        &events[6],
        AppPointerGestureEvent::HoldBegin {
            time: 3_000,
            surface_id,
            fingers: 3,
            ..
        } if *surface_id == app_surface_id
    ));
    assert!(matches!(
        events[7],
        AppPointerGestureEvent::HoldEnd {
            time: 3_250,
            cancelled: false,
            ..
        }
    ));
    assert!(matches!(
        &events[8],
        AppPointerGestureEvent::HoldBegin {
            time: 3_500,
            surface_id,
            fingers: 4,
            ..
        } if *surface_id == app_surface_id
    ));
    assert!(matches!(
        events[9],
        AppPointerGestureEvent::HoldEnd {
            time: 3_600,
            cancelled: true,
            ..
        }
    ));

    // Verify `SerialMap` translated `remote_swipe_serial` back to `host_swipe_serial`
    // via a real `xdg_activation_token_v1.set_serial` request.
    let (tok, received_tok) = h.app.request_activation_token(
        Some(remote_swipe_serial),
        Some(&toplevel.surface),
        Some("org.wprs.e2e.pointer_gestures.v3"),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "activation token roundtrip confirms gesture serial translation",
        |_| received_tok.lock().unwrap().is_some(),
    );
    assert_eq!(
        h.host.state.activation_token_commits[0].serial,
        Some(host_swipe_serial),
    );
    tok.destroy();

    // 2. Active gesture cancellation on `wprsc` disconnect: remote app receives
    //    exact single `PinchEnd { cancelled: true }` and is not wedged after
    //    reconnect.
    h.app.state.pointer_gesture_events.clear();
    h.host.send_pinch_begin(&host_surface, 5_000, 2);
    h.host
        .send_pinch_update(&host_surface, 5_010, 1.0, -1.0, 1.25, 5.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives PinchBegin + PinchUpdate before disconnect",
        |h| h.app.state.pointer_gesture_events.len() == 2,
    );

    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc disconnect cancels active pinch on remote app",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.app.state.pointer_gesture_events.len() == 3
        },
    );
    assert!(matches!(
        h.app.state.pointer_gesture_events[2],
        AppPointerGestureEvent::PinchEnd {
            time: 5_010,
            cancelled: true,
            ..
        }
    ));
    h.roundtrip_app();
    assert_eq!(
        h.app.state.pointer_gesture_events.len(),
        3,
        "disconnect must not emit duplicate PinchEnd events",
    );

    // Reconnect on a fresh v3 host and verify gestures still work cleanly.
    h.app.state.pointer_gesture_events.clear();
    h.reconnect_client_on_host(
        ClientOptions::default(),
        MockHost::with_pointer_gestures(Some(3)),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives resynced toplevel after reconnect",
        |h| h.host.toplevel_count() == 1 && h.host.toplevel_buffer(0).is_some(),
    );
    let host_surface2 = h.host.toplevel_surface(0);
    h.host.send_hold_begin(&host_surface2, 6_000, 2);
    h.host.send_hold_end(&host_surface2, 6_050, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives post-reconnect Hold gesture",
        |h| h.app.state.pointer_gesture_events.len() == 2,
    );
    assert!(matches!(
        &h.app.state.pointer_gesture_events[0],
        AppPointerGestureEvent::HoldBegin {
            time: 6_000,
            surface_id,
            fingers: 2,
            ..
        } if *surface_id == app_surface_id
    ));
    assert!(matches!(
        h.app.state.pointer_gesture_events[1],
        AppPointerGestureEvent::HoldEnd {
            time: 6_050,
            cancelled: false,
            ..
        }
    ));

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_pointer_gestures_v1_v2_and_missing_global_degradation() {
    // 1. Host advertises v2: swipe and pinch forward normally, zero v3 hold
    //    requests are issued, and teardown releases the v2 manager + destroys
    //    swipe/pinch cleanly.
    let mut h_v2 = E2eHarness::with_mock_host(
        "pointer-gestures-v2",
        ClientOptions::default(),
        MockHost::with_pointer_gestures(Some(2)),
    );
    assert_eq!(h_v2.host.state.pg_swipe_created, 1);
    assert_eq!(h_v2.host.state.pg_pinch_created, 1);
    assert_eq!(h_v2.host.state.pg_hold_created, 0);

    let frame = make_pattern_frame(160, 120, 167);
    let (toplevel_v2, _buf_v2) = map_initial_toplevel(
        &mut h_v2,
        "Pointer Gestures v2 Window",
        "org.wprs.e2e.pointer_gestures.v2",
        None,
        160,
        120,
        &frame,
    );
    let host_surface_v2 = h_v2.host.toplevel_surface(0);
    let app_surface_v2 = toplevel_v2.surface.id();

    h_v2.host.send_swipe_begin(&host_surface_v2, 100, 3);
    h_v2.host
        .send_swipe_update(&host_surface_v2, 110, -4.5, 6.25);
    h_v2.host.send_swipe_end(&host_surface_v2, 120, false);
    h_v2.host.send_pinch_begin(&host_surface_v2, 200, 2);
    h_v2.host
        .send_pinch_update(&host_surface_v2, 210, 0.5, 0.5, 0.75, 10.0);
    h_v2.host.send_pinch_end(&host_surface_v2, 220, true);

    h_v2.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives v2 swipe and pinch gestures",
        |h| h.app.state.pointer_gesture_events.len() == 6,
    );
    assert!(matches!(
        &h_v2.app.state.pointer_gesture_events[0],
        AppPointerGestureEvent::SwipeBegin {
            time: 100,
            surface_id,
            fingers: 3,
            ..
        } if *surface_id == app_surface_v2
    ));
    assert_eq!(
        h_v2.app.state.pointer_gesture_events[1],
        AppPointerGestureEvent::SwipeUpdate {
            time: 110,
            dx: -4.5,
            dy: 6.25,
        }
    );
    assert!(matches!(
        h_v2.app.state.pointer_gesture_events[2],
        AppPointerGestureEvent::SwipeEnd {
            time: 120,
            cancelled: false,
            ..
        }
    ));
    assert_eq!(
        h_v2.app.state.pointer_gesture_events[4],
        AppPointerGestureEvent::PinchUpdate {
            time: 210,
            dx: 0.5,
            dy: 0.5,
            scale: 0.75,
            rotation: 10.0,
        }
    );
    assert!(matches!(
        h_v2.app.state.pointer_gesture_events[5],
        AppPointerGestureEvent::PinchEnd {
            time: 220,
            cancelled: true,
            ..
        }
    ));
    assert_eq!(h_v2.host.state.pg_hold_created, 0);

    // Dropping `wprsc` flushes gesture `destroy` + v2 manager `release()` cleanly.
    h_v2.disconnect_client();
    h_v2.host.dispatch();
    assert_eq!(h_v2.host.state.pg_gestures_destroyed, 2);
    assert_eq!(h_v2.host.state.pg_manager_released, 1);

    toplevel_v2.destroy();
    h_v2.app.flush();
    h_v2.roundtrip_app();

    // 2. Host omits `zwp_pointer_gestures_v1` entirely: clean no-op with
    //    normal pointer motion, button, and scroll continuing to work.
    let mut h_absent = E2eHarness::with_mock_host(
        "pointer-gestures-absent",
        ClientOptions::default(),
        MockHost::with_pointer_gestures(None),
    );
    assert_eq!(h_absent.host.state.pg_swipe_created, 0);
    assert_eq!(h_absent.host.state.pg_pinch_created, 0);
    assert_eq!(h_absent.host.state.pg_hold_created, 0);

    let (toplevel_absent, _buf_absent) = map_initial_toplevel(
        &mut h_absent,
        "No Pointer Gestures Window",
        "org.wprs.e2e.pointer_gestures.absent",
        None,
        160,
        120,
        &frame,
    );
    let host_surface_absent = h_absent.host.toplevel_surface(0);
    let app_surface_absent = toplevel_absent.surface.id();

    h_absent
        .host
        .pointer_motion(&host_surface_absent, 30.0, 40.0);
    h_absent.host.pointer_button(0x110, true);
    h_absent.host.pointer_button(0x110, false);
    h_absent.host.pointer_axis_v120(Axis::Vertical, 15.0, 120);

    h_absent.pump_until(
        DEFAULT_TIMEOUT,
        "normal pointer events work when host omits zwp_pointer_gestures_v1",
        |h| {
            h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Enter { surface_id, .. } if *surface_id == app_surface_absent
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Button {
                        button: 0x110,
                        pressed: false,
                        ..
                    }
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::AxisValue120 {
                        axis: wl_pointer::Axis::VerticalScroll,
                        value120: 120,
                    }
                )
            })
        },
    );
    assert!(h_absent.app.state.pointer_gesture_events.is_empty());

    toplevel_absent.destroy();
    h_absent.app.flush();
    h_absent.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h_absent.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_relative_pointer_v1_roundtrip_same_frame_and_reconnect() {
    let mut h = E2eHarness::with_mock_host(
        "relative-pointer-v1",
        ClientOptions::default(),
        MockHost::with_relative_pointer(true),
    );
    assert_eq!(h.host.state.rp_created, 1);

    let frame = make_pattern_frame(160, 120, 173);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Relative Pointer v1 Window",
        "org.wprs.e2e.relative_pointer.v1",
        None,
        160,
        120,
        &frame,
    );
    let host_surface = h.host.toplevel_surface(0);
    let app_surface_id = toplevel.surface.id();

    // 1. Same-frame `wl_pointer.enter` + `relative_motion` (64-bit `utime > u32::MAX`)
    //    + `wl_pointer.frame`: `Enter` must arrive strictly before the first
    //    relative delta so the initial delta is never dropped.
    let utime1: u64 = (0x0000_0005u64 << 32) | 0xCAFE_BABEu64;
    h.host.pointer_motion_with_relative(
        &host_surface,
        40.0,
        50.0,
        utime1,
        12.25,
        -7.5,
        13.0,
        -8.25,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives same-frame Enter followed by relative_motion",
        |h| h.app.state.relative_pointer_events.len() == 1,
    );
    assert!(matches!(
        &h.app.state.pointer_events[0],
        AppPointerEvent::Enter {
            surface_id,
            x,
            y,
            ..
        } if *surface_id == app_surface_id && *x == 40.0 && *y == 50.0
    ));
    let ev1 = h.app.state.relative_pointer_events[0];
    assert_eq!(
        ev1,
        AppRelativePointerEvent {
            utime_hi: 0x0000_0005,
            utime_lo: 0xCAFE_BABE,
            utime: utime1,
            dx: 12.25,
            dy: -7.5,
            dx_unaccel: 13.0,
            dy_unaccel: -8.25,
            pointer_events_seen: ev1.pointer_events_seen,
        }
    );
    assert!(
        ev1.pointer_events_seen >= 1,
        "wl_pointer.enter must precede same-frame relative_motion",
    );

    // 2. Standalone `relative_motion` with NO `wl_pointer.frame` forwards
    //    immediately without stalling on a subsequent pointer frame.
    let pointer_count_before_standalone = h.app.state.pointer_events.len();
    let utime2: u64 = (0x0000_0006u64 << 32) | 0x0000_1234u64;
    h.host
        .send_relative_motion(&host_surface, utime2, -3.5, 4.75, -3.75, 5.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives standalone relative_motion without wl_pointer.frame",
        |h| h.app.state.relative_pointer_events.len() == 2,
    );
    assert_eq!(
        h.app.state.pointer_events.len(),
        pointer_count_before_standalone,
        "standalone relative_motion must not synthesize wl_pointer events",
    );
    assert_eq!(
        h.app.state.relative_pointer_events[1],
        AppRelativePointerEvent {
            utime_hi: 0x0000_0006,
            utime_lo: 0x0000_1234,
            utime: utime2,
            dx: -3.5,
            dy: 4.75,
            dx_unaccel: -3.75,
            dy_unaccel: 5.0,
            pointer_events_seen: pointer_count_before_standalone,
        }
    );

    // 3. Same-frame `wl_pointer.button` + `relative_motion` + `wl_pointer.frame`
    //    preserves button-before-relative ordering, interleaved absolute motion
    //    continues normally, and `wl_pointer.leave` stops further deltas.
    let utime3: u64 = (0x0000_0007u64 << 32) | 0x1111_2222u64;
    h.host
        .pointer_button_with_relative(&host_surface, 0x110, true, utime3, 2.5, -1.25, 2.75, -1.5);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives same-frame Button followed by relative_motion",
        |h| h.app.state.relative_pointer_events.len() == 3,
    );
    let button_idx = h
        .app
        .state
        .pointer_events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                AppPointerEvent::Button {
                    button: 0x110,
                    pressed: true,
                    ..
                }
            )
        })
        .expect("Button press must arrive before same-frame relative_motion.");
    assert!(
        h.app.state.relative_pointer_events[2].pointer_events_seen > button_idx,
        "same-frame relative_motion must arrive strictly after wl_pointer.button",
    );

    h.host.pointer_button(0x110, false);
    h.host.pointer_motion(&host_surface, 60.0, 70.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives button release and absolute motion",
        |h| {
            h.app.state.pointer_events.iter().any(
                |ev| matches!(ev, AppPointerEvent::Motion { x, y } if *x == 60.0 && *y == 70.0),
            )
        },
    );
    let utime4: u64 = (0x0000_0008u64 << 32) | 0x3333_4444u64;
    h.host
        .send_relative_motion(&host_surface, utime4, 1.5, 2.25, 1.75, 2.5);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives interleaved relative_motion after absolute motion",
        |h| h.app.state.relative_pointer_events.len() == 4,
    );

    h.host.pointer_leave();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives wl_pointer.leave",
        |h| {
            h.app
                .state
                .pointer_events
                .iter()
                .any(|ev| matches!(ev, AppPointerEvent::Leave { surface_id, .. } if *surface_id == app_surface_id))
        },
    );
    let utime5: u64 = (0x0000_0008u64 << 32) | 0x5555_6666u64;
    h.host
        .send_relative_motion(&host_surface, utime5, 99.0, 99.0, 99.0, 99.0);
    h.roundtrip_app();
    assert_eq!(
        h.app.state.relative_pointer_events.len(),
        4,
        "relative_motion after wl_pointer.leave must be dropped",
    );

    // 4. Disconnect sends `zwp_relative_pointer_v1.destroy` and
    //    `zwp_relative_pointer_manager_v1.destroy`; reconnect on a fresh host
    //    restores full relative-pointer forwarding cleanly.
    h.disconnect_client();
    h.host.dispatch();
    assert_eq!(h.host.state.rp_destroyed, 1);
    assert_eq!(h.host.state.rp_manager_destroyed, 1);

    h.reconnect_client_on_host(
        ClientOptions::default(),
        MockHost::with_relative_pointer(true),
    );
    assert_eq!(h.host.state.rp_created, 1);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives resynced toplevel after reconnect",
        |h| h.host.toplevel_count() == 1 && h.host.toplevel_buffer(0).is_some(),
    );
    let host_surface2 = h.host.toplevel_surface(0);
    let utime8: u64 = (0x0000_0009u64 << 32) | 0xDEAD_BEEFu64;
    h.host
        .pointer_motion_with_relative(&host_surface2, 15.0, 25.0, utime8, -5.25, 3.75, -5.5, 4.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives post-reconnect relative_motion",
        |h| h.app.state.relative_pointer_events.len() == 5,
    );
    assert_eq!(h.app.state.relative_pointer_events[4].utime_hi, 0x0000_0009);
    assert_eq!(h.app.state.relative_pointer_events[4].utime_lo, 0xDEAD_BEEF);
    assert_eq!(h.app.state.relative_pointer_events[4].utime, utime8);
    assert_eq!(h.app.state.relative_pointer_events[4].dx, -5.25);
    assert_eq!(h.app.state.relative_pointer_events[4].dy, 3.75);
    assert_eq!(h.app.state.relative_pointer_events[4].dx_unaccel, -5.5);
    assert_eq!(h.app.state.relative_pointer_events[4].dy_unaccel, 4.0);

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_relative_pointer_v1_missing_global_graceful_noop() {
    let mut h = E2eHarness::with_mock_host(
        "relative-pointer-absent",
        ClientOptions::default(),
        MockHost::with_relative_pointer(false),
    );
    assert_eq!(h.host.state.rp_created, 0);

    let frame = make_pattern_frame(160, 120, 179);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "No Relative Pointer Window",
        "org.wprs.e2e.relative_pointer.absent",
        None,
        160,
        120,
        &frame,
    );
    let host_surface = h.host.toplevel_surface(0);
    let app_surface_id = toplevel.surface.id();

    h.host.pointer_motion(&host_surface, 30.0, 40.0);
    h.host.pointer_button(0x110, true);
    h.host.pointer_button(0x110, false);
    h.host.pointer_axis_v120(Axis::Vertical, 15.0, 120);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "normal pointer events work when host omits zwp_relative_pointer_manager_v1",
        |h| {
            h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Button {
                        button: 0x110,
                        pressed: false,
                        ..
                    }
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::AxisValue120 {
                        axis: wl_pointer::Axis::VerticalScroll,
                        value120: 120,
                    }
                )
            })
        },
    );
    assert!(h.app.state.relative_pointer_events.is_empty());
    assert_eq!(h.host.state.rp_created, 0);

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_pointer_constraints_v1_locked_persistent_relative_motion_and_reconnect() {
    let mut h = E2eHarness::with_mock_host(
        "pointer-constraints-locked",
        ClientOptions::default(),
        MockHost::with_pointer_constraints(true),
    );

    let frame = make_pattern_frame(160, 120, 181);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Pointer Constraints Locked Window",
        "org.wprs.e2e.pointer_constraints.locked",
        None,
        160,
        120,
        &frame,
    );
    let host_surface = h.host.toplevel_surface(0);

    // 1. Create a Persistent `lock_pointer` with an initial `wl_region`.
    let init_region = h.app.create_region();
    init_region.add(10, 12, 80, 60);
    let locked = h.app.lock_pointer(
        &toplevel.surface,
        Some(&init_region),
        zwp_pointer_constraints_v1::Lifetime::Persistent,
        1,
    );
    init_region.destroy();
    h.app.flush();

    let expected_init_region = Region::from_rects(vec![(
        RectangleKind::Add,
        WireRectangle {
            loc: (10, 12).into(),
            size: (80, 60).into(),
        },
    )]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives initial Persistent lock_pointer with region",
        |h| {
            h.host.pointer_constraint(&host_surface).is_some_and(|rec| {
                rec.kind == PointerConstraintKind::Locked
                    && rec.lifetime == PointerConstraintLifetime::Persistent
                    && rec.committed_region == Some(expected_init_region.clone())
            })
        },
    );

    // 2. Host enters + activates `locked` in one atomic frame, then delivers
    //    `relative_motion` while locked.
    h.host
        .pointer_enter_and_activate_constraint(&host_surface, 40.0, 50.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives Enter followed by Locked",
        |h| {
            h.app.state.pointer_constraint_events.len() == 1
                && h.app.state.pointer_constraint_events[0].kind
                    == AppPointerConstraintEventKind::Locked
        },
    );
    assert_eq!(h.app.state.pointer_constraint_events[0].tag, 1);
    assert!(
        h.app.state.pointer_constraint_events[0].pointer_events_seen >= 1,
        "wl_pointer.enter must precede same-frame locked event"
    );

    let utime1: u64 = (0x0000_000Au64 << 32) | 0x0000_2000u64;
    h.host
        .send_relative_motion(&host_surface, utime1, 8.5, -4.25, 9.0, -4.5);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives relative_motion while pointer is locked",
        |h| h.app.state.relative_pointer_events.len() == 1,
    );
    assert_eq!(h.app.state.relative_pointer_events[0].dx, 8.5);
    assert_eq!(h.app.state.relative_pointer_events[0].dy, -4.25);

    // 3. Double-buffered `set_region` + `set_cursor_position_hint`: must NOT
    //    apply on host before `wl_surface.commit()`, MUST apply after commit.
    let updated_region = h.app.create_region();
    updated_region.add(4, 6, 90, 70);
    updated_region.subtract(20, 20, 10, 10);
    locked.set_region(Some(&updated_region));
    updated_region.destroy();
    locked.set_cursor_position_hint(22.5, 44.25);
    h.app.flush();
    h.roundtrip_app();
    let rec_before_commit = h
        .host
        .pointer_constraint(&host_surface)
        .expect("Host constraint must still exist before commit.");
    assert_eq!(
        rec_before_commit.committed_region,
        Some(expected_init_region)
    );
    assert_eq!(rec_before_commit.committed_cursor_position_hint, None);

    toplevel.surface.commit();
    h.app.flush();
    let expected_updated_region = Region::from_rects(vec![
        (
            RectangleKind::Add,
            WireRectangle {
                loc: (4, 6).into(),
                size: (90, 70).into(),
            },
        ),
        (
            RectangleKind::Subtract,
            WireRectangle {
                loc: (20, 20).into(),
                size: (10, 10).into(),
            },
        ),
    ]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host applies committed set_region and set_cursor_position_hint",
        |h| {
            h.host.pointer_constraint(&host_surface).is_some_and(|rec| {
                rec.committed_region == Some(expected_updated_region.clone())
                    && rec.committed_cursor_position_hint == Some((22.5, 44.25))
            })
        },
    );

    // 4. `wprsc` disconnect tears down host lock + delivers `Unlocked`;
    //    reconnect on a fresh host resyncs the Persistent lock with its latest
    //    committed region + hint and resumes locking and relative motion.
    h.disconnect_client();
    h.host.dispatch();
    assert_eq!(h.host.state.pc_already_constrained_errors, 0);
    assert_eq!(h.host.state.pc_destroyed_after_surface, 0);
    assert_eq!(h.host.state.pc_manager_destroyed, 1);
    assert!(h.host.state.pc_destroyed >= 1);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives Unlocked when wprsc disconnects",
        |h| {
            h.app.state.pointer_constraint_events.len() == 2
                && h.app.state.pointer_constraint_events[1].kind
                    == AppPointerConstraintEventKind::Unlocked
        },
    );

    h.reconnect_client_on_host(
        ClientOptions::default(),
        MockHost::with_pointer_constraints(true),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives resynced toplevel and Persistent lock after reconnect",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.toplevel_buffer(0).is_some()
                && h.host
                    .pointer_constraint(&h.host.toplevel_surface(0))
                    .is_some_and(|rec| {
                        rec.kind == PointerConstraintKind::Locked
                            && rec.lifetime == PointerConstraintLifetime::Persistent
                            && rec.committed_region == Some(expected_updated_region.clone())
                            && rec.committed_cursor_position_hint == Some((22.5, 44.25))
                    })
        },
    );
    let host_surface2 = h.host.toplevel_surface(0);
    h.host
        .pointer_enter_and_activate_constraint(&host_surface2, 30.0, 35.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives Locked after reconnect",
        |h| {
            h.app.state.pointer_constraint_events.len() == 3
                && h.app.state.pointer_constraint_events[2].kind
                    == AppPointerConstraintEventKind::Locked
        },
    );
    let utime2: u64 = (0x0000_000Bu64 << 32) | 0x0000_3000u64;
    h.host
        .send_relative_motion(&host_surface2, utime2, -6.25, 3.5, -6.5, 3.75);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives relative_motion after reconnect",
        |h| h.app.state.relative_pointer_events.len() == 2,
    );

    locked.destroy();
    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
    assert_eq!(h.host.state.pc_already_constrained_errors, 0);
    assert_eq!(h.host.state.pc_destroyed_after_surface, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_pointer_constraints_v1_confined_oneshot_defunct_recreate_and_already_constrained() {
    let mut h = E2eHarness::with_mock_host(
        "pointer-constraints-oneshot",
        ClientOptions::default(),
        MockHost::with_pointer_constraints(true),
    );

    let frame = make_pattern_frame(160, 120, 183);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Pointer Constraints Oneshot Window",
        "org.wprs.e2e.pointer_constraints.oneshot",
        None,
        160,
        120,
        &frame,
    );
    let host_surface = h.host.toplevel_surface(0);

    // 1. Oneshot `confine_pointer`: activates -> deactivates -> becomes defunct
    //    and destroys its host proxy immediately.
    let confine_region = h.app.create_region();
    confine_region.add(0, 0, 120, 90);
    let confine_1 = h.app.confine_pointer(
        &toplevel.surface,
        Some(&confine_region),
        zwp_pointer_constraints_v1::Lifetime::Oneshot,
        1,
    );
    confine_region.destroy();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives Oneshot confine_pointer",
        |h| {
            h.host.pointer_constraint(&host_surface).is_some_and(|rec| {
                rec.kind == PointerConstraintKind::Confined
                    && rec.lifetime == PointerConstraintLifetime::Oneshot
            })
        },
    );

    h.host
        .pointer_enter_and_activate_constraint(&host_surface, 20.0, 20.0);
    h.pump_until(DEFAULT_TIMEOUT, "remote app receives Confined", |h| {
        h.app.state.pointer_constraint_events.len() == 1
            && h.app.state.pointer_constraint_events[0].kind
                == AppPointerConstraintEventKind::Confined
    });

    h.host.deactivate_pointer_constraint(&host_surface);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives Unconfined and host destroys defunct Oneshot proxy",
        |h| {
            h.app.state.pointer_constraint_events.len() == 2
                && h.app.state.pointer_constraint_events[1].kind
                    == AppPointerConstraintEventKind::Unconfined
                && h.host.pointer_constraint(&host_surface).is_none()
        },
    );

    // 2. Creating a second constraint on the same surface while the defunct
    //    Oneshot resource still exists succeeds cleanly, and destroy+recreate
    //    never triggers `AlreadyConstrained` on the host.
    let confine_2 = h.app.confine_pointer(
        &toplevel.surface,
        None,
        zwp_pointer_constraints_v1::Lifetime::Persistent,
        2,
    );
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives Persistent confine_pointer after Oneshot defunct",
        |h| {
            h.host.pointer_constraint(&host_surface).is_some_and(|rec| {
                rec.kind == PointerConstraintKind::Confined
                    && rec.lifetime == PointerConstraintLifetime::Persistent
            })
        },
    );
    confine_1.destroy();

    // Immediate destroy + recreate cycle in one flush must stay strictly
    // ordered so host destroys `confine_2` before creating `lock_3`.
    confine_2.destroy();
    let lock_3 = h.app.lock_pointer(
        &toplevel.surface,
        None,
        zwp_pointer_constraints_v1::Lifetime::Persistent,
        3,
    );
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host replaces destroyed confine_2 with lock_3 without AlreadyConstrained",
        |h| {
            h.host.pointer_constraint(&host_surface).is_some_and(|rec| {
                rec.kind == PointerConstraintKind::Locked
                    && rec.lifetime == PointerConstraintLifetime::Persistent
            })
        },
    );
    h.host.activate_pointer_constraint(&host_surface);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives Locked for lock_3",
        |h| {
            h.app
                .state
                .pointer_constraint_events
                .last()
                .is_some_and(|ev| ev.tag == 3 && ev.kind == AppPointerConstraintEventKind::Locked)
        },
    );

    // 3. Extra remote app attempting duplicate lock+confine on its own surface
    //    receives `zwp_pointer_constraints_v1::Error::AlreadyConstrained` while
    //    the main app's live constraint remains unaffected.
    let extra_idx = h.add_extra_remote_app();
    h.extra_apps[extra_idx].allow_protocol_error = true;
    let extra_surf = h.extra_apps[extra_idx].create_surface();
    extra_surf.commit();
    let _extra_lock = h.extra_apps[extra_idx].lock_pointer(
        &extra_surf,
        None,
        zwp_pointer_constraints_v1::Lifetime::Persistent,
        10,
    );
    let _extra_dup = h.extra_apps[extra_idx].confine_pointer(
        &extra_surf,
        None,
        zwp_pointer_constraints_v1::Lifetime::Oneshot,
        11,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "extra remote app receives AlreadyConstrained protocol error",
        |h| h.extra_apps[extra_idx].protocol_error.is_some(),
    );
    assert_eq!(
        h.extra_apps[extra_idx]
            .protocol_error
            .as_ref()
            .unwrap()
            .code,
        zwp_pointer_constraints_v1::Error::AlreadyConstrained as u32
    );

    // Main app's constraint is still live and active on host.
    assert!(
        h.host
            .pointer_constraint(&host_surface)
            .is_some_and(|rec| rec.kind == PointerConstraintKind::Locked && rec.active)
    );
    assert_eq!(h.host.state.pc_already_constrained_errors, 0);
    assert_eq!(h.host.state.pc_destroyed_after_surface, 0);

    lock_3.destroy();
    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
    assert_eq!(h.host.state.pc_already_constrained_errors, 0);
    assert_eq!(h.host.state.pc_destroyed_after_surface, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_pointer_constraints_v1_missing_global_graceful_noop() {
    let mut h = E2eHarness::with_mock_host(
        "pointer-constraints-absent",
        ClientOptions::default(),
        MockHost::with_pointer_constraints(false),
    );
    assert_eq!(h.host.state.pc_created, 0);

    let frame = make_pattern_frame(160, 120, 187);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "No Pointer Constraints Window",
        "org.wprs.e2e.pointer_constraints.absent",
        None,
        160,
        120,
        &frame,
    );
    let host_surface = h.host.toplevel_surface(0);
    let app_surface_id = toplevel.surface.id();

    let region = h.app.create_region();
    region.add(0, 0, 100, 100);
    let locked = h.app.lock_pointer(
        &toplevel.surface,
        Some(&region),
        zwp_pointer_constraints_v1::Lifetime::Persistent,
        1,
    );
    locked.set_region(None);
    locked.set_cursor_position_hint(50.0, 50.0);
    toplevel.surface.commit();
    h.app.flush();
    h.roundtrip_app();

    locked.destroy();
    let confined = h.app.confine_pointer(
        &toplevel.surface,
        Some(&region),
        zwp_pointer_constraints_v1::Lifetime::Oneshot,
        2,
    );
    region.destroy();
    confined.set_region(None);
    toplevel.surface.commit();
    h.app.flush();
    h.roundtrip_app();
    confined.destroy();
    h.app.flush();
    h.roundtrip_app();

    // Normal pointer input keeps working cleanly when host omits the global.
    h.host.pointer_motion(&host_surface, 30.0, 40.0);
    h.host.pointer_button(0x110, true);
    h.host.pointer_button(0x110, false);
    h.host.pointer_axis_v120(Axis::Vertical, 15.0, 120);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "normal pointer events work when host omits zwp_pointer_constraints_v1",
        |h| {
            h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Button {
                        button: 0x110,
                        pressed: false,
                        ..
                    }
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::AxisValue120 {
                        axis: wl_pointer::Axis::VerticalScroll,
                        value120: 120,
                    }
                )
            })
        },
    );
    assert!(h.app.state.pointer_constraint_events.is_empty());
    assert_eq!(h.host.state.pc_created, 0);

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_text_input_v3_roundtrip_multi_app_serial_and_reconnect() {
    let mut h = E2eHarness::with_mock_host(
        "text-input-v3-roundtrip",
        ClientOptions::default(),
        MockHost::with_text_input(true),
    );
    assert_eq!(h.host.state.ti_created, 1);

    // 1. Map App 1 and App 2 (two separate Wayland clients with independent
    //    `zwp_text_input_v3` commit counters).
    let frame1 = make_pattern_frame(160, 120, 191);
    let (tl1, _buf1) = map_initial_toplevel(
        &mut h,
        "IME App 1",
        "org.wprs.e2e.text_input.app1",
        None,
        160,
        120,
        &frame1,
    );
    let host_surf1 = h.host.toplevel_surface(0);
    let app1_surf_id = tl1.surface.id();
    let ti1 = h.app.get_text_input(1);
    h.roundtrip_app();

    let extra_idx = h.add_extra_remote_app();
    let frame2 = make_pattern_frame(160, 120, 193);
    let tl2 =
        h.extra_apps[extra_idx].create_toplevel("IME App 2", "org.wprs.e2e.text_input.app2", None);
    let tl2_xdg_id = tl2.xdg_surface.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 2 receives initial toplevel configure",
        |h| {
            h.extra_apps[extra_idx]
                .state
                .toplevel_configures
                .iter()
                .any(|cfg| cfg.xdg_surface_id == tl2_xdg_id)
        },
    );
    let tl2_serial = h.extra_apps[extra_idx]
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == tl2_xdg_id)
        .unwrap()
        .serial;
    let buf2 =
        h.extra_apps[extra_idx].create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame2);
    tl2.xdg_surface.ack_configure(tl2_serial);
    tl2.xdg_surface.set_window_geometry(0, 0, 160, 120);
    tl2.surface.attach(Some(&buf2.wl_buffer), 0, 0);
    tl2.surface.damage_buffer(0, 0, 160, 120);
    tl2.surface.commit();
    h.extra_apps[extra_idx].flush();
    h.pump_until(DEFAULT_TIMEOUT, "App 2 toplevel mapped on host", |h| {
        h.host.toplevel_count() == 2 && h.host.toplevel_buffer(1).is_some()
    });
    let host_surf2 = h.host.toplevel_surface(1);
    let app2_surf_id = tl2.surface.id();
    let ti2 = h.extra_apps[extra_idx].get_text_input(2);
    let sync2 = h.extra_apps[extra_idx].start_sync();
    h.pump_until(DEFAULT_TIMEOUT, "App 2 get_text_input synced", |_| {
        sync2.load(Ordering::Acquire)
    });

    // 2. Host enters App 1 -> ONLY App 1 receives `enter(surf1)`.
    h.host.send_text_input_enter(&host_surf1);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 1 receives zwp_text_input_v3.enter",
        |h| {
            h.app.state.text_input_events
                == vec![AppTextInputEvent::Enter {
                    tag: 1,
                    surface_id: app1_surf_id.clone(),
                }]
        },
    );
    assert!(h.extra_apps[extra_idx].state.text_input_events.is_empty());

    // 3. App 1 enables with UTF-8 surrounding text, change cause, content type,
    //    and cursor rectangle (App 1 local serial = 1, host serial = 1), then
    //    commits an incremental cursor rectangle update (App 1 local serial = 2,
    //    host serial = 2) WITHOUT triggering a second host `enable()`.
    ti1.enable();
    ti1.set_surrounding_text("hello 世界".to_string(), 12, 6);
    ti1.set_text_change_cause(zwp_text_input_v3::ChangeCause::Other);
    ti1.set_content_type(
        zwp_text_input_v3::ContentHint::Spellcheck
            | zwp_text_input_v3::ContentHint::AutoCapitalization,
        zwp_text_input_v3::ContentPurpose::Email,
    );
    ti1.set_cursor_rectangle(10, 20, 2, 18);
    ti1.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives App 1 initial Enable commit",
        |h| h.host.state.ti_commits.len() == 1,
    );
    let c1 = &h.host.state.ti_commits[0];
    assert_eq!(c1.commit_serial, 1);
    assert!(c1.enabled);
    assert!(c1.enable_called);
    assert_eq!(
        c1.surrounding_text,
        Some(TextInputSurroundingText {
            text: "hello 世界".to_string(),
            cursor: 12,
            anchor: 6,
        })
    );
    assert_eq!(c1.text_change_cause, Some(TextInputChangeCause::Other));
    assert_eq!(
        c1.content_type,
        Some(TextInputContentType {
            hint: (zwp_text_input_v3::ContentHint::Spellcheck
                | zwp_text_input_v3::ContentHint::AutoCapitalization)
                .bits(),
            purpose: TextInputContentPurpose::Email,
        })
    );
    assert_eq!(
        c1.cursor_rectangle,
        Some(WireRectangle {
            loc: (10, 20).into(),
            size: (2, 18).into(),
        })
    );

    ti1.set_cursor_rectangle(24, 20, 2, 18);
    ti1.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives App 1 incremental Update commit",
        |h| h.host.state.ti_commits.len() == 2,
    );
    let c2 = &h.host.state.ti_commits[1];
    assert_eq!(c2.commit_serial, 2);
    assert!(c2.enabled);
    assert!(
        !c2.enable_called,
        "Incremental Update must not call enable()"
    );
    assert_eq!(h.host.state.ti_enable_calls, 1);
    assert_eq!(
        c2.cursor_rectangle,
        Some(WireRectangle {
            loc: (24, 20).into(),
            size: (2, 18).into(),
        })
    );

    // 4. Host sends preedit + `done(2)` -> App 1 receives `Preedit` + `Done(2)`.
    h.app.state.text_input_events.clear();
    h.host
        .send_text_input_done(&host_surf1, Some((Some("にほん"), 0, 9)), None, None, 2);
    h.pump_until(DEFAULT_TIMEOUT, "App 1 receives Preedit and Done(2)", |h| {
        h.app.state.text_input_events.len() == 2
    });
    assert_eq!(
        h.app.state.text_input_events,
        vec![
            AppTextInputEvent::Preedit {
                tag: 1,
                text: Some("にほん".to_string()),
                cursor_begin: 0,
                cursor_end: 9,
            },
            AppTextInputEvent::Done { tag: 1, serial: 2 },
        ]
    );

    // 5. Switch focus from App 1 to App 2: App 2 enables with local serial = 1
    //    while host serial advances to 3! Host sends atomic preedit + commit +
    //    delete + `done(3)` -> App 2 MUST receive `Done { serial: 1 }`!
    h.app.state.text_input_events.clear();
    h.host.send_text_input_leave(&host_surf1);
    h.host.send_text_input_enter(&host_surf2);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 1 receives Leave and App 2 receives Enter",
        |h| {
            h.app.state.text_input_events
                == vec![AppTextInputEvent::Leave {
                    tag: 1,
                    surface_id: app1_surf_id.clone(),
                }]
                && h.extra_apps[extra_idx].state.text_input_events
                    == vec![AppTextInputEvent::Enter {
                        tag: 2,
                        surface_id: app2_surf_id.clone(),
                    }]
        },
    );

    ti2.enable();
    ti2.set_surrounding_text("ab".to_string(), 2, 2);
    ti2.commit();
    h.extra_apps[extra_idx].flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives App 2 Enable commit at host serial 3",
        |h| h.host.state.ti_commits.len() == 3,
    );
    assert_eq!(h.host.state.ti_commits[2].commit_serial, 3);
    assert!(h.host.state.ti_commits[2].enable_called);

    h.extra_apps[extra_idx].state.text_input_events.clear();
    h.host.send_text_input_done(
        &host_surf2,
        Some((None, 0, 0)),
        Some(Some("日本")),
        Some((2, 1)),
        3,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 2 receives atomic IME batch with translated local serial 1",
        |h| h.extra_apps[extra_idx].state.text_input_events.len() == 4,
    );
    assert_eq!(
        h.extra_apps[extra_idx].state.text_input_events,
        vec![
            AppTextInputEvent::Preedit {
                tag: 2,
                text: None,
                cursor_begin: 0,
                cursor_end: 0,
            },
            AppTextInputEvent::CommitString {
                tag: 2,
                text: Some("日本".to_string()),
            },
            AppTextInputEvent::DeleteSurrounding {
                tag: 2,
                before_length: 2,
                after_length: 1,
            },
            AppTextInputEvent::Done { tag: 2, serial: 1 },
        ]
    );

    // 6. `disconnect_client()` destroys host `zwp_text_input_v3` and manager
    //    cleanly and sends `leave` to App 2; reconnecting on a fresh host
    //    resets host serial to 1 while App 2's local serial advances to 2!
    h.extra_apps[extra_idx].state.text_input_events.clear();
    h.disconnect_client();
    h.host.dispatch();
    assert_eq!(h.host.state.ti_destroyed, 1);
    assert_eq!(h.host.state.ti_manager_destroyed, 1);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 2 receives Leave on wprsc disconnect",
        |h| {
            h.extra_apps[extra_idx].state.text_input_events
                == vec![AppTextInputEvent::Leave {
                    tag: 2,
                    surface_id: app2_surf_id.clone(),
                }]
        },
    );

    h.reconnect_client_on_host(ClientOptions::default(), MockHost::with_text_input(true));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives both resynced toplevels",
        |h| h.host.toplevel_count() == 2,
    );
    let fresh_app2_idx = (0..h.host.toplevel_count())
        .find(|&idx| h.host.toplevel_app_id(idx).as_deref() == Some("org.wprs.e2e.text_input.app2"))
        .expect("Fresh host must resync App 2 toplevel.");
    let fresh_host_surf2 = h.host.toplevel_surface(fresh_app2_idx);

    h.extra_apps[extra_idx].state.text_input_events.clear();
    h.host.send_text_input_enter(&fresh_host_surf2);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 2 receives Enter on fresh host after reconnect",
        |h| {
            h.extra_apps[extra_idx].state.text_input_events
                == vec![AppTextInputEvent::Enter {
                    tag: 2,
                    surface_id: app2_surf_id.clone(),
                }]
        },
    );

    ti2.enable();
    ti2.commit();
    h.extra_apps[extra_idx].flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives App 2 Enable commit at fresh host serial 1",
        |h| h.host.state.ti_commits.len() == 1,
    );
    assert_eq!(h.host.state.ti_commits[0].commit_serial, 1);

    h.extra_apps[extra_idx].state.text_input_events.clear();
    h.host
        .send_text_input_done(&fresh_host_surf2, None, Some(Some("reconnected")), None, 1);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 2 receives post-reconnect IME commit with translated local serial 2",
        |h| h.extra_apps[extra_idx].state.text_input_events.len() == 2,
    );
    assert_eq!(
        h.extra_apps[extra_idx].state.text_input_events,
        vec![
            AppTextInputEvent::CommitString {
                tag: 2,
                text: Some("reconnected".to_string()),
            },
            AppTextInputEvent::Done { tag: 2, serial: 2 },
        ]
    );

    ti1.destroy();
    ti2.destroy();
    tl1.destroy();
    tl2.destroy();
    drop(buf2);
    h.app.flush();
    h.extra_apps[extra_idx].flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host tears down windows cleanly",
        |h| h.host.toplevel_count() == 0,
    );
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_text_input_v3_missing_global_graceful_noop() {
    const KEY_A: u32 = 30;

    let mut h = E2eHarness::with_mock_host(
        "text-input-v3-absent",
        ClientOptions::default(),
        MockHost::with_text_input(false),
    );
    assert_eq!(h.host.state.ti_created, 0);
    assert!(
        !fresh_registry_contains(&mut h, "zwp_text_input_manager_v3"),
        "Fresh registry must not see zwp_text_input_manager_v3 when host omits it.",
    );

    let frame = make_pattern_frame(160, 120, 197);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "No Text Input Global Window",
        "org.wprs.e2e.text_input.absent",
        None,
        160,
        120,
        &frame,
    );
    let host_surface = h.host.toplevel_surface(0);
    let app_surface_id = toplevel.surface.id();

    let ti = h.app.get_text_input(1);
    ti.enable();
    ti.set_surrounding_text("graceful noop".to_string(), 13, 13);
    ti.set_text_change_cause(zwp_text_input_v3::ChangeCause::InputMethod);
    ti.set_content_type(
        zwp_text_input_v3::ContentHint::None,
        zwp_text_input_v3::ContentPurpose::Normal,
    );
    ti.set_cursor_rectangle(0, 0, 1, 16);
    ti.commit();
    ti.disable();
    ti.commit();
    ti.destroy();
    h.app.flush();
    h.roundtrip_app();

    // Normal `wl_keyboard` input keeps working cleanly when host omits the global.
    h.host.keyboard_focus(Some(&host_surface));
    h.host.keyboard_key(KEY_A, true);
    h.host.keyboard_key(KEY_A, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "normal wl_keyboard events work when host omits zwp_text_input_manager_v3",
        |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
                )
            }) && h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Key {
                        key: KEY_A,
                        pressed: true,
                        ..
                    }
                )
            }) && h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Key {
                        key: KEY_A,
                        pressed: false,
                        ..
                    }
                )
            })
        },
    );
    assert!(h.app.state.text_input_events.is_empty());
    assert_eq!(h.host.state.ti_created, 0);

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_idle_inhibit_v1_refcount_reconnect_and_teardown() {
    let mut h = E2eHarness::with_mock_host(
        "idle-inhibit-v1-roundtrip",
        ClientOptions::default(),
        MockHost::with_idle_inhibit(true),
    );

    // 1. Map two toplevels on `MockHost`.
    let frame_a = make_pattern_frame(160, 120, 211);
    let (tl_a, _buf_a) = map_initial_toplevel(
        &mut h,
        "Idle Inhibit A",
        "org.wprs.e2e.idle_inhibit.a",
        None,
        160,
        120,
        &frame_a,
    );
    let frame_b = make_pattern_frame(160, 120, 223);
    let tl_b = h
        .app
        .create_toplevel("Idle Inhibit B", "org.wprs.e2e.idle_inhibit.b", None);
    let tl_b_xdg_id = tl_b.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "toplevel B initial configure", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == tl_b_xdg_id)
    });
    let tl_b_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == tl_b_xdg_id)
        .unwrap()
        .serial;
    let buf_b = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame_b);
    tl_b.xdg_surface.ack_configure(tl_b_serial);
    tl_b.xdg_surface.set_window_geometry(0, 0, 160, 120);
    tl_b.surface.attach(Some(&buf_b.wl_buffer), 0, 0);
    tl_b.surface.damage_buffer(0, 0, 160, 120);
    tl_b.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "toplevel B mapped on host", |h| {
        h.host.toplevel_count() == 2 && h.host.toplevel_buffer(1).is_some()
    });
    let host_a = h.host.toplevel_surface(0);
    let host_b = h.host.toplevel_surface(1);

    // 2. Multi-inhibitor refcounting on surface A (0 -> 1 -> 2 -> 1 -> 0)
    //    takes effect immediately without committing `tl_a.surface`, creating
    //    only ONE host inhibitor.
    let inh_a1 = h.app.create_idle_inhibitor(&tl_a.surface);
    h.pump_until(DEFAULT_TIMEOUT, "host inhibitor created for A", |h| {
        h.host.is_surface_idle_inhibited(&host_a)
    });
    assert_eq!(h.host.state.ii_created, 1);
    assert_eq!(h.host.active_idle_inhibitor_count(), 1);
    assert_eq!(h.server.state().live_idle_inhibitor_count(), 1);
    assert_eq!(h.server.state().inhibited_surface_count(), 1);

    let inh_a2 = h.app.create_idle_inhibitor(&tl_a.surface);
    h.roundtrip_app();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd tracks 2 inhibitors on A", |h| {
        h.server.state().live_idle_inhibitor_count() == 2
    });
    for _ in 0..4 {
        h.pump_once();
    }
    assert_eq!(
        h.host.state.ii_created, 1,
        "Second inhibitor on same surface must not create a duplicate host inhibitor."
    );
    assert_eq!(h.host.surface_idle_inhibitor_count(&host_a), 1);

    inh_a1.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd drops to 1 inhibitor on A", |h| {
        h.server.state().live_idle_inhibitor_count() == 1
    });
    for _ in 0..4 {
        h.pump_once();
    }
    assert!(h.host.is_surface_idle_inhibited(&host_a));
    assert_eq!(h.host.state.ii_destroyed, 0);

    inh_a2.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host destroys inhibitor for A on 1 -> 0",
        |h| h.host.active_idle_inhibitor_count() == 0,
    );
    assert_eq!(h.host.state.ii_destroyed, 1);
    assert_eq!(h.server.state().inhibited_surface_count(), 0);

    // 3. Re-inhibit both A and B, then uninhibit B so only A stays inhibited.
    let inh_a3 = h.app.create_idle_inhibitor(&tl_a.surface);
    let inh_b1 = h.app.create_idle_inhibitor(&tl_b.surface);
    h.pump_until(DEFAULT_TIMEOUT, "host inhibits both A and B", |h| {
        h.host.is_surface_idle_inhibited(&host_a) && h.host.is_surface_idle_inhibited(&host_b)
    });
    assert_eq!(h.host.active_idle_inhibitor_count(), 2);

    inh_b1.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host uninhibits B while A remains inhibited",
        |h| {
            h.host.is_surface_idle_inhibited(&host_a)
                && !h.host.is_surface_idle_inhibited(&host_b)
                && h.host.active_idle_inhibitor_count() == 1
        },
    );

    // 4. Disconnect and reconnect `wprsc` onto a fresh `MockHost`:
    //    - Old host must have destroyed inhibitor strictly before surface/manager.
    //    - Fresh host must receive resynced inhibitor for A (and NOT B).
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "old host tears down inhibitor and manager",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.host.active_idle_inhibitor_count() == 0
                && h.host.state.ii_manager_destroyed == 1
        },
    );
    assert_eq!(h.host.state.ii_destroyed_after_surface, 0);

    h.reconnect_client_on_host(ClientOptions::default(), MockHost::with_idle_inhibit(true));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host resyncs both toplevels and A's idle inhibitor",
        |h| h.host.toplevel_count() == 2 && h.host.active_idle_inhibitor_count() == 1,
    );
    let idx_a = (0..h.host.toplevel_count())
        .find(|&idx| h.host.toplevel_title(idx).as_deref() == Some("Idle Inhibit A"))
        .expect("Idle Inhibit A must resync on fresh host.");
    let idx_b = (0..h.host.toplevel_count())
        .find(|&idx| h.host.toplevel_title(idx).as_deref() == Some("Idle Inhibit B"))
        .expect("Idle Inhibit B must resync on fresh host.");
    let new_host_a = h.host.toplevel_surface(idx_a);
    let new_host_b = h.host.toplevel_surface(idx_b);
    assert!(h.host.is_surface_idle_inhibited(&new_host_a));
    assert!(!h.host.is_surface_idle_inhibited(&new_host_b));

    // 5. Destroying surface A while `inh_a3` is still alive destroys the host
    //    inhibitor strictly before `wl_surface.destroy`, and later destroying
    //    `inh_a3` is a clean no-op.
    tl_a.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host destroys inhibitor and surface A cleanly",
        |h| h.host.toplevel_count() == 1 && h.host.active_idle_inhibitor_count() == 0,
    );
    assert_eq!(h.host.state.ii_destroyed_after_surface, 0);
    assert_eq!(h.server.state().inhibited_surface_count(), 0);
    assert_eq!(h.server.state().live_idle_inhibitor_count(), 0);

    inh_a3.destroy();
    h.app.flush();
    h.roundtrip_app();
    assert_eq!(h.host.active_idle_inhibitor_count(), 0);

    // 6. Extra remote app creates an inhibitor and disconnects abruptly without
    //    calling `destroy()`: both `wprsd` and `MockHost` must tear it down cleanly.
    let extra_idx = h.add_extra_remote_app();
    let frame_c = make_pattern_frame(160, 120, 229);
    let tl_c = h.extra_apps[extra_idx].create_toplevel(
        "Idle Inhibit C",
        "org.wprs.e2e.idle_inhibit.c",
        None,
    );
    let tl_c_xdg_id = tl_c.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "extra app toplevel configure", |h| {
        h.extra_apps[extra_idx]
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == tl_c_xdg_id)
    });
    let tl_c_serial = h.extra_apps[extra_idx]
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == tl_c_xdg_id)
        .unwrap()
        .serial;
    let buf_c =
        h.extra_apps[extra_idx].create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame_c);
    tl_c.xdg_surface.ack_configure(tl_c_serial);
    tl_c.xdg_surface.set_window_geometry(0, 0, 160, 120);
    tl_c.surface.attach(Some(&buf_c.wl_buffer), 0, 0);
    tl_c.surface.damage_buffer(0, 0, 160, 120);
    tl_c.surface.commit();
    h.extra_apps[extra_idx].flush();
    h.pump_until(DEFAULT_TIMEOUT, "extra app toplevel mapped on host", |h| {
        h.host.toplevel_count() == 2
    });
    let inh_c = h.extra_apps[extra_idx].create_idle_inhibitor(&tl_c.surface);
    h.pump_until(DEFAULT_TIMEOUT, "extra app inhibitor reaches host", |h| {
        h.host.active_idle_inhibitor_count() == 1
    });

    // Drop the extra app connection abruptly without destroying `inh_c` or `tl_c`.
    drop(inh_c);
    drop(tl_c);
    drop(buf_c);
    h.extra_apps.remove(extra_idx);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "abrupt extra app disconnect clears idle inhibitor on wprsd and host",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.active_idle_inhibitor_count() == 0
                && h.server.state().inhibited_surface_count() == 0
                && h.server.state().live_idle_inhibitor_count() == 0
        },
    );
    assert_eq!(h.host.state.ii_destroyed_after_surface, 0);

    tl_b.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "remaining toplevel B destroyed", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_idle_inhibit_v1_missing_host_global_degrades_gracefully() {
    let mut h = E2eHarness::with_mock_host(
        "idle-inhibit-v1-missing-host",
        ClientOptions::default(),
        MockHost::with_idle_inhibit(false),
    );
    let frame1 = make_pattern_frame(160, 120, 233);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "No Idle Inhibit Host",
        "org.wprs.e2e.idle_inhibit.missing",
        None,
        160,
        120,
        &frame1,
    );

    // Remote app still sees `zwp_idle_inhibit_manager_v1` on `wprsd`; creating
    // and destroying inhibitors must be clean no-ops on a host without the
    // global.
    let inh1 = h.app.create_idle_inhibitor(&toplevel.surface);
    let inh2 = h.app.create_idle_inhibitor(&toplevel.surface);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd tracks inhibitors on missing host",
        |h| h.server.state().live_idle_inhibitor_count() == 2,
    );
    assert_eq!(h.host.state.ii_created, 0);
    assert_eq!(h.host.active_idle_inhibitor_count(), 0);
    assert_eq!(
        h.client
            .as_ref()
            .unwrap()
            .state
            .active_idle_inhibitor_count(),
        0
    );

    inh1.destroy();
    inh2.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd clears inhibitors cleanly", |h| {
        h.server.state().live_idle_inhibitor_count() == 0
    });
    assert_eq!(h.host.state.ii_created, 0);

    // Rendering keeps working cleanly.
    let frame2 = make_pattern_frame(160, 120, 239);
    let buf2 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame2);
    toplevel.surface.attach(Some(&buf2.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "second frame rendered cleanly", |h| {
        h.host
            .toplevel_buffer(0)
            .is_some_and(|b| b.pixels == frame2)
    });

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_system_bell_v1_ring_and_reconnect() {
    let mut h = E2eHarness::with_mock_host(
        "system-bell-v1-roundtrip",
        ClientOptions::default(),
        MockHost::with_system_bell(true),
    );

    // 1. Map a toplevel on `MockHost` and ring with both `Some(&surface)` and `None`.
    let frame_a = make_pattern_frame(160, 120, 241);
    let (tl_a, _buf_a) = map_initial_toplevel(
        &mut h,
        "System Bell A",
        "org.wprs.e2e.system_bell.a",
        None,
        160,
        120,
        &frame_a,
    );
    let host_a = h.host.toplevel_surface(0);

    h.app.ring_system_bell(Some(&tl_a.surface));
    h.app.ring_system_bell(None);
    h.pump_until(DEFAULT_TIMEOUT, "host receives both system bells", |h| {
        h.host.state.sb_rings.len() == 2
    });
    assert_eq!(h.host.state.sb_rings, vec![Some(host_a.id()), None]);

    // 2. Disconnect `wprsc` (verifying RAII `destroy()` on old host), ring
    //    while detached (must be suppressed and not replayed), then reconnect
    //    onto a fresh `MockHost` and ring again.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "old host observes xdg_system_bell_v1.destroy and wprsd detaches",
        |h| !h.server.state().serializer.other_end_connected() && h.host.state.sb_destroyed == 1,
    );

    h.app.ring_system_bell(Some(&tl_a.surface));
    h.app.ring_system_bell(None);
    h.roundtrip_app();

    h.reconnect_client_on_host(ClientOptions::default(), MockHost::with_system_bell(true));
    h.pump_until(DEFAULT_TIMEOUT, "toplevel resyncs on fresh host", |h| {
        h.host.toplevel_count() == 1 && h.host.toplevel_buffer(0).is_some()
    });
    for _ in 0..4 {
        h.pump_once();
    }
    assert!(
        h.host.state.sb_rings.is_empty(),
        "Reconnect must not replay bells rung while detached: {:?}",
        h.host.state.sb_rings
    );

    let new_host_a = h.host.toplevel_surface(0);
    h.app.ring_system_bell(Some(&tl_a.surface));
    h.app.ring_system_bell(None);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives post-reconnect system bells",
        |h| h.host.state.sb_rings.len() == 2,
    );
    assert_eq!(h.host.state.sb_rings, vec![Some(new_host_a.id()), None]);

    tl_a.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_system_bell_v1_missing_host_global_degrades_gracefully() {
    let mut h = E2eHarness::with_mock_host(
        "system-bell-v1-missing-host",
        ClientOptions::default(),
        MockHost::with_system_bell(false),
    );
    assert!(
        !fresh_registry_contains(&mut h, "xdg_system_bell_v1"),
        "Fresh registry must not see xdg_system_bell_v1 when host omits it.",
    );
    let frame1 = make_pattern_frame(160, 120, 251);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "No System Bell Host",
        "org.wprs.e2e.system_bell.missing",
        None,
        160,
        120,
        &frame1,
    );

    // Remote app still sees `xdg_system_bell_v1` on `wprsd`; ringing with or
    // without a surface must be clean no-ops when the host compositor omits the
    // global.
    h.app.ring_system_bell(Some(&toplevel.surface));
    h.app.ring_system_bell(None);
    h.roundtrip_app();
    for _ in 0..4 {
        h.pump_once();
    }
    assert!(h.host.state.sb_rings.is_empty());

    // Rendering keeps working cleanly.
    let frame2 = make_pattern_frame(160, 120, 13);
    let buf2 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame2);
    toplevel.surface.attach(Some(&buf2.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "second frame rendered cleanly", |h| {
        h.host
            .toplevel_buffer(0)
            .is_some_and(|b| b.pixels == frame2)
    });

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wl_touch_multitouch_hidpi_serial_map_and_cancel() {
    let mut h = E2eHarness::with_mock_host(
        "wl-touch-multitouch",
        ClientOptions::default(),
        MockHost::with_touch(true),
    );
    assert_eq!(h.host_touch_resource_count(), 1);
    assert!(h.server.state().has_touch_capability());
    h.pump_until(DEFAULT_TIMEOUT, "App 1 binds wl_touch", |h| {
        h.app.state.has_touch_capability && h.app.state.has_touch()
    });

    // Map HiDPI Toplevel A (buffer_scale = 2, 160x120 logical / 320x240 buffer)
    // plus a subsurface on App 1, and Toplevel B on App 2.
    let tl_a = h
        .app
        .create_toplevel("Touch HiDPI A", "org.wprs.e2e.touch.a", None);
    let tl_a_xdg_id = tl_a.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "Toplevel A initial configure", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == tl_a_xdg_id)
    });
    let tl_a_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == tl_a_xdg_id)
        .unwrap()
        .serial;
    let frame_a = make_pattern_frame(320, 240, 17);
    let buf_a = h
        .app
        .create_shm_buffer(320, 240, wl_shm::Format::Argb8888, &frame_a);
    tl_a.xdg_surface.ack_configure(tl_a_serial);
    tl_a.xdg_surface.set_window_geometry(0, 0, 160, 120);
    tl_a.surface.set_buffer_scale(2);
    tl_a.surface.attach(Some(&buf_a.wl_buffer), 0, 0);
    tl_a.surface.damage_buffer(0, 0, 320, 240);
    tl_a.surface.commit();

    let sub_a = h.app.create_subsurface(&tl_a.surface, 20, 15, false);
    let frame_sub = make_pattern_frame(40, 30, 31);
    let buf_sub = h
        .app
        .create_shm_buffer(40, 30, wl_shm::Format::Argb8888, &frame_sub);
    sub_a.surface.attach(Some(&buf_sub.wl_buffer), 0, 0);
    sub_a.surface.damage_buffer(0, 0, 40, 30);
    sub_a.surface.commit();
    tl_a.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host maps HiDPI Toplevel A and subsurface",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.toplevel_buffer(0).is_some()
                && h.host
                    .state
                    .surfaces
                    .values()
                    .any(|rec| rec.subsurface_location == Some((20, 15)) && rec.buffer.is_some())
        },
    );
    let host_a = h.host.toplevel_surface(0);
    assert_eq!(
        h.host
            .state
            .surfaces
            .get(&host_a.id())
            .unwrap()
            .buffer_scale,
        2
    );
    let host_sub = h.host.toplevel_child_surface(0, 0);

    let extra_idx = h.add_extra_remote_app();
    h.pump_until(DEFAULT_TIMEOUT, "App 2 binds wl_touch", |h| {
        h.extra_apps[extra_idx].state.has_touch_capability
            && h.extra_apps[extra_idx].state.has_touch()
    });
    let frame_b = make_pattern_frame(160, 120, 47);
    let tl_b = h.extra_apps[extra_idx].create_toplevel("Touch B", "org.wprs.e2e.touch.b", None);
    let tl_b_xdg_id = tl_b.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "Toplevel B initial configure", |h| {
        h.extra_apps[extra_idx]
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == tl_b_xdg_id)
    });
    let tl_b_serial = h.extra_apps[extra_idx]
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == tl_b_xdg_id)
        .unwrap()
        .serial;
    let buf_b =
        h.extra_apps[extra_idx].create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame_b);
    tl_b.xdg_surface.ack_configure(tl_b_serial);
    tl_b.xdg_surface.set_window_geometry(0, 0, 160, 120);
    tl_b.surface.attach(Some(&buf_b.wl_buffer), 0, 0);
    tl_b.surface.damage_buffer(0, 0, 160, 120);
    tl_b.surface.commit();
    h.extra_apps[extra_idx].flush();
    h.pump_until(DEFAULT_TIMEOUT, "host maps Toplevel B", |h| {
        h.host.toplevel_count() == 2 && h.host.toplevel_buffer(1).is_some()
    });
    let host_b = h.host.toplevel_surface(1);

    // 1. Multi-touch across App 1 HiDPI Toplevel A, App 1 subsurface, and App 2
    //    Toplevel B in one atomic host frame.
    let host_serial_a = h.host.touch_down(&host_a, 1000, 0, 24.5, 36.25);
    h.host.touch_shape(&host_a, 0, 14.5, 9.25);
    h.host.touch_orientation(&host_a, 0, -30.0);
    let host_serial_sub = h.host.touch_down(&host_sub, 1000, 1, 8.25, 11.5);
    let _host_serial_b = h.host.touch_down(&host_b, 1000, 2, 42.75, 18.5);
    h.host.touch_frame(&host_a);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 1 and App 2 receive isolated multi-touch frame",
        |h| {
            h.app.state.touch_events.len() == 5
                && h.extra_apps[extra_idx].state.touch_events.len() == 2
        },
    );
    let (remote_serial_a, remote_serial_sub) = match h.app.state.touch_events.as_slice() {
        [
            AppTouchEvent::Down {
                serial: s0,
                time: 1000,
                surface_id: id0,
                id: 0,
                x: x0,
                y: y0,
            },
            AppTouchEvent::Shape {
                id: 0,
                major: maj,
                minor: min,
            },
            AppTouchEvent::Orientation {
                id: 0,
                orientation: ori,
            },
            AppTouchEvent::Down {
                serial: s1,
                time: 1000,
                surface_id: id1,
                id: 1,
                x: x1,
                y: y1,
            },
            AppTouchEvent::Frame,
        ] => {
            assert_eq!(*id0, tl_a.surface.id());
            assert_eq!((*x0, *y0), (24.5, 36.25));
            assert_eq!((*maj, *min, *ori), (14.5, 9.25, -30.0));
            assert_eq!(*id1, sub_a.surface.id());
            assert_eq!((*x1, *y1), (8.25, 11.5));
            (*s0, *s1)
        },
        other => panic!("Unexpected App 1 touch events: {other:?}"),
    };
    match h.extra_apps[extra_idx].state.touch_events.as_slice() {
        [
            AppTouchEvent::Down {
                time: 1000,
                surface_id,
                id: 2,
                x,
                y,
                ..
            },
            AppTouchEvent::Frame,
        ] => {
            assert_eq!(*surface_id, tl_b.surface.id());
            assert_eq!((*x, *y), (42.75, 18.5));
        },
        other => panic!("Unexpected App 2 touch events: {other:?}"),
    }
    h.app.state.touch_events.clear();
    h.extra_apps[extra_idx].state.touch_events.clear();

    // 2. Motion on slot 0 + Up on slot 1 delivers ONLY to App 1 (zero empty
    //    frame on App 2).
    h.host.touch_motion(&host_a, 1016, 0, 50.25, 60.75);
    let _host_up_sub = h.host.touch_up(&host_a, 1016, 1);
    h.host.touch_frame(&host_a);
    h.pump_until(DEFAULT_TIMEOUT, "App 1 receives motion + up + frame", |h| {
        h.app.state.touch_events.len() == 3
    });
    assert!(matches!(
        h.app.state.touch_events.as_slice(),
        [
            AppTouchEvent::Motion {
                time: 1016,
                id: 0,
                x,
                y,
            },
            AppTouchEvent::Up {
                time: 1016,
                id: 1,
                ..
            },
            AppTouchEvent::Frame,
        ] if (*x, *y) == (50.25, 60.75)
    ));
    let sync2 = h.extra_apps[extra_idx].start_sync();
    h.pump_until(DEFAULT_TIMEOUT, "App 2 sync after App 1 motion", |_| {
        sync2.load(Ordering::Acquire)
    });
    assert!(
        h.extra_apps[extra_idx].state.touch_events.is_empty(),
        "App 2 must not receive empty frame for App 1 touch events: {:?}",
        h.extra_apps[extra_idx].state.touch_events
    );
    h.app.state.touch_events.clear();

    // 3. `SerialMap` roundtrip: touch-initiated `xdg_toplevel.move` and
    //    `xdg_popup.grab` arrive on `MockHost` with the original host serials!
    h.app.request_toplevel_move(&tl_a, remote_serial_a);
    let popup = h.app.create_grabbed_popup(
        &tl_a.xdg_surface,
        PopupPlacement {
            width: 80,
            height: 60,
            anchor_x: 10,
            anchor_y: 10,
            anchor_w: 20,
            anchor_h: 20,
            offset_x: 0,
            offset_y: 0,
        },
        remote_serial_sub,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives touch-initiated move and popup grab with original host serials",
        |h| !h.host.state.move_requests.is_empty() && !h.host.state.popup_grabs.is_empty(),
    );
    assert_eq!(
        h.host.state.move_requests,
        vec![(host_a.id(), host_serial_a)]
    );
    assert_eq!(h.host.state.popup_grabs[0].1, host_serial_sub);
    popup.xdg_popup.destroy();
    popup.xdg_surface.destroy();
    popup.surface.destroy();
    h.app.flush();

    // 4. Post-frame `wl_touch.cancel` delivers Cancel to BOTH App 1 (slot 0)
    //    and App 2 (slot 2), and touch input recovers cleanly afterwards.
    h.host.touch_cancel(&host_a);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "both apps receive post-frame wl_touch.cancel",
        |h| {
            h.app.state.touch_events == vec![AppTouchEvent::Cancel]
                && h.extra_apps[extra_idx].state.touch_events == vec![AppTouchEvent::Cancel]
                && h.server.state().active_touch_slot_count() == 0
        },
    );
    h.app.state.touch_events.clear();
    h.extra_apps[extra_idx].state.touch_events.clear();

    let _ = h.host.touch_down(&host_a, 1050, 0, 11.0, 22.0);
    let _ = h.host.touch_up(&host_a, 1050, 0);
    h.host.touch_frame(&host_a);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 1 receives post-cancel touch down+up+frame",
        |h| h.app.state.touch_events.len() == 3,
    );
    assert!(matches!(
        h.app.state.touch_events.as_slice(),
        [
            AppTouchEvent::Down { id: 0, .. },
            AppTouchEvent::Up { id: 0, .. },
            AppTouchEvent::Frame,
        ]
    ));

    sub_a.subsurface.destroy();
    sub_a.surface.destroy();
    tl_a.destroy();
    tl_b.destroy();
    drop(buf_sub);
    drop(buf_a);
    drop(buf_b);
    h.app.flush();
    h.extra_apps[extra_idx].flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down windows cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wl_touch_dynamic_capability_and_reconnect() {
    // 1. Start on a non-touch host: neither `wprsd` nor `RemoteApp` advertises
    //    `Capability::Touch`, while normal `wl_pointer` input works cleanly.
    let mut h = E2eHarness::with_mock_host(
        "wl-touch-dynamic-lifecycle",
        ClientOptions::default(),
        MockHost::with_touch(false),
    );
    assert!(!h.server.state().has_touch_capability());
    assert!(!h.app.state.has_touch_capability);
    assert!(!h.app.state.has_touch());
    assert_eq!(h.host_touch_resource_count(), 0);

    let frame = make_pattern_frame(160, 120, 61);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Dynamic Touch Window",
        "org.wprs.e2e.touch.dynamic",
        None,
        160,
        120,
        &frame,
    );
    let host_surface = h.host.toplevel_surface(0);
    let app_surface_id = toplevel.surface.id();

    h.host.pointer_motion(&host_surface, 20.0, 30.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "normal pointer works when host omits touch",
        |h| {
            h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
                )
            })
        },
    );

    // 2. Dynamically enable `Capability::Touch` on `MockHost`: `wprsc` binds
    //    `wl_touch`, `wprsd` advertises `Capability::Touch`, and `RemoteApp`
    //    binds `wl_touch` and receives touch events.
    h.host.add_touch();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "dynamic Capability::Touch propagates end-to-end",
        |h| {
            h.host_touch_resource_count() == 1
                && h.server.state().has_touch_capability()
                && h.app.state.has_touch_capability
                && h.app.state.has_touch()
        },
    );
    let _ = h.host.touch_down(&host_surface, 2000, 0, 15.0, 25.0);
    h.host.touch_frame(&host_surface);
    h.pump_until(DEFAULT_TIMEOUT, "App receives dynamic touch down", |h| {
        h.app.state.touch_events.len() == 2
    });
    h.app.state.touch_events.clear();

    // 3. Dynamically removing `Capability::Touch` cancels active touch, drops
    //    `Capability::Touch` on `wprsd`/`RemoteApp`, and releases host `wl_touch`.
    h.host.remove_touch();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "dynamic remove_touch cancels and drops Capability::Touch end-to-end",
        |h| {
            h.host_touch_resource_count() == 0
                && !h.server.state().has_touch_capability()
                && !h.app.state.has_touch_capability
                && !h.app.state.has_touch()
                && h.app.state.touch_events == vec![AppTouchEvent::Cancel]
        },
    );
    h.app.state.touch_events.clear();

    // 4. Re-enable touch, touch down, then detach `wprsc`: App receives Cancel
    //    and loses `Capability::Touch`. Reconnect to a non-touch host (stays
    //    absent), then reconnect to a touch host (re-advertises and forwards).
    h.host.add_touch();
    h.pump_until(DEFAULT_TIMEOUT, "touch re-enabled before detach", |h| {
        h.host_touch_resource_count() == 1
            && h.app.state.has_touch_capability
            && h.app.state.has_touch()
    });
    let _ = h.host.touch_down(&host_surface, 2030, 2, 5.0, 6.0);
    h.host.touch_frame(&host_surface);
    h.pump_until(DEFAULT_TIMEOUT, "App receives pre-detach touch down", |h| {
        h.app.state.touch_events.len() == 2
    });
    h.app.state.touch_events.clear();

    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "detach cancels active touch and removes Capability::Touch",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && !h.server.state().has_touch_capability()
                && h.server.state().active_touch_slot_count() == 0
                && !h.app.state.has_touch_capability
                && !h.app.state.has_touch()
                && h.app.state.touch_events == vec![AppTouchEvent::Cancel]
        },
    );
    h.app.state.touch_events.clear();

    // Reconnect to a non-touch host: capability remains absent.
    h.reconnect_client_on_host(ClientOptions::default(), MockHost::with_touch(false));
    h.pump_until(DEFAULT_TIMEOUT, "toplevel resyncs on non-touch host", |h| {
        h.host.toplevel_count() == 1 && h.host.toplevel_buffer(0).is_some()
    });
    h.roundtrip_app();
    assert!(!h.server.state().has_touch_capability());
    assert!(!h.app.state.has_touch_capability);
    assert!(!h.app.state.has_touch());

    // Disconnect and reconnect to a touch-capable host: capability re-appears
    // and multi-touch forwarding resumes cleanly.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd detaches before touch reconnect",
        |h| !h.server.state().serializer.other_end_connected(),
    );
    h.reconnect_client_on_host(ClientOptions::default(), MockHost::with_touch(true));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "toplevel and touch capability resync on touch host",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.toplevel_buffer(0).is_some()
                && h.host_touch_resource_count() == 1
                && h.server.state().has_touch_capability()
                && h.app.state.has_touch_capability
                && h.app.state.has_touch()
        },
    );
    let new_host_surface = h.host.toplevel_surface(0);
    let _ = h.host.touch_down(&new_host_surface, 2040, 0, 12.0, 34.0);
    let _ = h.host.touch_up(&new_host_surface, 2040, 0);
    h.host.touch_frame(&new_host_surface);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App receives post-reconnect touch down+up+frame",
        |h| h.app.state.touch_events.len() == 3,
    );
    assert!(matches!(
        h.app.state.touch_events.as_slice(),
        [
            AppTouchEvent::Down { id: 0, x, y, .. },
            AppTouchEvent::Up { id: 0, .. },
            AppTouchEvent::Frame,
        ] if (*x, *y) == (12.0, 34.0)
    ));

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_keyboard_shortcuts_inhibit_v1_roundtrip_and_reconnect() {
    let mut h = E2eHarness::with_mock_host(
        "ksi-v1-roundtrip",
        ClientOptions::default(),
        MockHost::with_keyboard_shortcuts_inhibit(true),
    );
    let frame_a = make_pattern_frame(160, 120, 71);
    let (tl_a, _buf_a) = map_initial_toplevel(
        &mut h,
        "Shortcuts Inhibit A",
        "org.wprs.e2e.ksi.a",
        None,
        160,
        120,
        &frame_a,
    );
    let frame_b = make_pattern_frame(160, 120, 73);
    let (tl_b, _buf_b) = map_initial_toplevel(
        &mut h,
        "Shortcuts Inhibit B",
        "org.wprs.e2e.ksi.b",
        None,
        160,
        120,
        &frame_b,
    );
    let host_a = h.host.toplevel_surface(0);
    let host_b = h.host.toplevel_surface(1);

    // 1. Inhibit on A -> host receives inhibitor -> host activates & deactivates
    //    -> remote app receives truthful Active / Inactive events.
    let inh_a = h.app.inhibit_keyboard_shortcuts(&tl_a.surface, 1);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives keyboard shortcuts inhibitor on A",
        |h| h.host.is_surface_keyboard_shortcuts_inhibited(&host_a),
    );
    assert_eq!(h.host.state.ksi_created, 1);
    assert_eq!(h.host.state.ksi_already_inhibited_errors, 0);
    assert!(h.app.state.keyboard_shortcuts_inhibit_events.is_empty());

    h.host.activate_keyboard_shortcuts_inhibitor(&host_a);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "RemoteApp receives Active event for inhibitor A",
        |h| {
            h.app.state.keyboard_shortcuts_inhibit_events
                == vec![AppKeyboardShortcutsInhibitEvent {
                    tag: 1,
                    kind: AppKeyboardShortcutsInhibitEventKind::Active,
                }]
        },
    );

    h.host.deactivate_keyboard_shortcuts_inhibitor(&host_a);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "RemoteApp receives Inactive event for inhibitor A",
        |h| h.app.state.keyboard_shortcuts_inhibit_events.len() == 2,
    );
    assert_eq!(
        h.app.state.keyboard_shortcuts_inhibit_events[1],
        AppKeyboardShortcutsInhibitEvent {
            tag: 1,
            kind: AppKeyboardShortcutsInhibitEventKind::Inactive,
        }
    );

    h.host.activate_keyboard_shortcuts_inhibitor(&host_a);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "RemoteApp receives second Active event before detach",
        |h| h.app.state.keyboard_shortcuts_inhibit_events.len() == 3,
    );
    h.app.state.keyboard_shortcuts_inhibit_events.clear();

    let inh_b = h.app.inhibit_keyboard_shortcuts(&tl_b.surface, 2);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives keyboard shortcuts inhibitor on B",
        |h| h.host.is_surface_keyboard_shortcuts_inhibited(&host_b),
    );

    // 2. `wprsc` detach tears down old host inhibitors + manager and sends
    //    Inactive to RemoteApp; destroying B while detached and reconnecting
    //    onto a fresh host resyncs ONLY A.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc disconnect tears down old host inhibitors and deactivates RemoteApp",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.host.state.ksi_manager_destroyed == 1
                && h.host.active_keyboard_shortcuts_inhibitor_count() == 0
                && h.app.state.keyboard_shortcuts_inhibit_events
                    == vec![AppKeyboardShortcutsInhibitEvent {
                        tag: 1,
                        kind: AppKeyboardShortcutsInhibitEventKind::Inactive,
                    }]
        },
    );
    assert_eq!(h.host.state.ksi_destroyed_after_surface, 0);
    h.app.state.keyboard_shortcuts_inhibit_events.clear();

    inh_b.destroy();
    h.app.flush();
    h.roundtrip_app();

    h.reconnect_client_on_host(
        ClientOptions::default(),
        MockHost::with_keyboard_shortcuts_inhibit(true),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host resyncs toplevels and re-inhibits only A",
        |h| h.host.toplevel_count() == 2 && h.host.active_keyboard_shortcuts_inhibitor_count() == 1,
    );
    let new_host_a = (0..h.host.toplevel_count())
        .map(|i| h.host.toplevel_surface(i))
        .find(|s| h.host.is_surface_keyboard_shortcuts_inhibited(s))
        .expect("fresh host must have inhibitor on resynced A");
    h.host.activate_keyboard_shortcuts_inhibitor(&new_host_a);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "RemoteApp receives post-reconnect Active on A",
        |h| {
            h.app.state.keyboard_shortcuts_inhibit_events
                == vec![AppKeyboardShortcutsInhibitEvent {
                    tag: 1,
                    kind: AppKeyboardShortcutsInhibitEventKind::Active,
                }]
        },
    );

    // 3. Destroying Toplevel A while still inhibited tears down the host
    //    inhibitor strictly BEFORE destroying the host `wl_surface`.
    tl_a.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down inhibited toplevel A cleanly",
        |h| h.host.toplevel_count() == 1 && h.host.active_keyboard_shortcuts_inhibitor_count() == 0,
    );
    assert_eq!(h.host.state.ksi_destroyed_after_surface, 0);
    assert_eq!(h.host.state.ksi_already_inhibited_errors, 0);

    inh_a.destroy();
    tl_b.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down remaining window cleanly",
        |h| h.host.toplevel_count() == 0,
    );
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_xwayland_keyboard_grab_v1_bridge_and_coexistence() {
    let mut h = E2eHarness::with_mock_host(
        "xwayland-keyboard-grab-bridge",
        ClientOptions::default(),
        MockHost::with_keyboard_shortcuts_inhibit(true),
    );
    let frame = make_pattern_frame(160, 120, 79);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "XWayland Grab Bridge Window",
        "org.wprs.e2e.xwayland_grab",
        None,
        160,
        120,
        &frame,
    );
    let host_surface = h.host.toplevel_surface(0);

    // 1. Two XWayland grabs on the same surface bridge onto ONE host
    //    `zwp_keyboard_shortcuts_inhibitor_v1`.
    let grab1 = h.app.grab_xwayland_keyboard(&toplevel.surface);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives bridged shortcuts inhibitor for XWayland grab1",
        |h| {
            h.host
                .is_surface_keyboard_shortcuts_inhibited(&host_surface)
        },
    );
    let grab2 = h.app.grab_xwayland_keyboard(&toplevel.surface);
    h.roundtrip_app();
    assert_eq!(h.host.state.ksi_created, 1);
    assert_eq!(h.host.state.ksi_already_inhibited_errors, 0);

    // 2. Host activates the bridged inhibitor; creating a native
    //    `zwp_keyboard_shortcuts_inhibitor_v1` on the same surface coexists
    //    without triggering `already_inhibited` and immediately gets `Active`.
    h.host.activate_keyboard_shortcuts_inhibitor(&host_surface);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd receives host active event while grab holds surface",
        |h| {
            h.server
                .state()
                .keyboard_shortcuts_inhibited_surface_count()
                == 1
        },
    );
    for _ in 0..4 {
        h.pump_once();
    }

    let inh = h.app.inhibit_keyboard_shortcuts(&toplevel.surface, 7);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "coexisting shortcut inhibitor immediately receives Active",
        |h| {
            h.app.state.keyboard_shortcuts_inhibit_events
                == vec![AppKeyboardShortcutsInhibitEvent {
                    tag: 7,
                    kind: AppKeyboardShortcutsInhibitEventKind::Active,
                }]
        },
    );
    assert_eq!(h.host.state.ksi_created, 1);
    assert_eq!(h.host.state.ksi_already_inhibited_errors, 0);

    // 3. Releasing both grabs keeps host inhibitor alive while `inh` is alive.
    grab1.destroy();
    grab2.destroy();
    h.app.flush();
    h.roundtrip_app();
    for _ in 0..4 {
        h.pump_once();
    }
    assert!(
        h.host
            .is_surface_keyboard_shortcuts_inhibited(&host_surface)
    );
    assert_eq!(h.host.state.ksi_destroyed, 0);

    // 4. Adding grab3, then destroying `inh`, keeps host inhibitor alive until
    //    grab3 is destroyed.
    let grab3 = h.app.grab_xwayland_keyboard(&toplevel.surface);
    h.roundtrip_app();
    inh.destroy();
    h.app.flush();
    h.roundtrip_app();
    for _ in 0..4 {
        h.pump_once();
    }
    assert!(
        h.host
            .is_surface_keyboard_shortcuts_inhibited(&host_surface)
    );
    assert_eq!(h.host.state.ksi_destroyed, 0);

    grab3.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "releasing final grab tears down host shortcuts inhibitor",
        |h| h.host.active_keyboard_shortcuts_inhibitor_count() == 0,
    );
    assert_eq!(h.host.state.ksi_destroyed, 1);
    assert_eq!(h.host.state.ksi_destroyed_after_surface, 0);

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_keyboard_shortcuts_inhibit_v1_missing_host_global_degrades_gracefully() {
    let mut h = E2eHarness::with_mock_host(
        "ksi-v1-missing-host",
        ClientOptions::default(),
        MockHost::with_keyboard_shortcuts_inhibit(false),
    );
    let frame1 = make_pattern_frame(160, 120, 83);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "No Shortcuts Inhibit Host",
        "org.wprs.e2e.ksi.missing",
        None,
        160,
        120,
        &frame1,
    );

    // Both shortcut inhibition and XWayland keyboard grab degrade cleanly to
    // no-ops on a host omitting `zwp_keyboard_shortcuts_inhibit_manager_v1`.
    let inh = h.app.inhibit_keyboard_shortcuts(&toplevel.surface, 9);
    let grab = h.app.grab_xwayland_keyboard(&toplevel.surface);
    h.roundtrip_app();
    for _ in 0..4 {
        h.pump_once();
    }
    assert_eq!(h.host.state.ksi_created, 0);
    assert!(h.app.state.keyboard_shortcuts_inhibit_events.is_empty());

    // Rendering keeps working cleanly.
    let frame2 = make_pattern_frame(160, 120, 89);
    let buf2 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame2);
    toplevel.surface.attach(Some(&buf2.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "second frame rendered cleanly", |h| {
        h.host
            .toplevel_buffer(0)
            .is_some_and(|b| b.pixels == frame2)
    });

    grab.destroy();
    inh.destroy();
    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_alpha_modifier_v1_forwarding_subsurface_destroy_and_reconnect() {
    let mut h = E2eHarness::with_default_options("alpha-modifier-forwarding");

    // 1. Map a toplevel with default alpha: `MockHost` must see `None` without
    //    `wprsc` creating a host `wp_alpha_modifier_surface_v1`.
    let frame1 = make_pattern_frame(256, 192, 61);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Alpha Modifier Window",
        "org.wprs.e2e.alpha_modifier",
        None,
        256,
        192,
        &frame1,
    );
    assert_eq!(h.host.toplevel_alpha_multiplier(0), None);
    assert!(
        !h.host.toplevel_has_alpha_modifier_state(0),
        "Default alpha must not create or touch wp_alpha_modifier_surface_v1 on the host.",
    );

    // 2. Bufferless `set_multiplier` with an odd raw `u32` preserves full
    //    32-bit precision end-to-end without disturbing the attached buffer.
    let alpha_tl = h.app.get_alpha_modifier_surface(&toplevel.surface);
    alpha_tl.set_multiplier(0x8000_0001);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes toplevel alpha multiplier 0x8000_0001",
        |h| h.host.toplevel_alpha_multiplier(0) == Some(0x8000_0001),
    );
    assert!(h.host.toplevel_has_alpha_modifier_state(0));
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Toplevel buffer must remain intact.")
            .pixels,
        frame1,
    );

    // 3. Change multiplier to `0` (completely transparent).
    alpha_tl.set_multiplier(0);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes toplevel alpha multiplier 0",
        |h| h.host.toplevel_alpha_multiplier(0) == Some(0),
    );

    // 4. Synchronized subsurface alpha multiplier is deferred until parent
    //    commits and then applied atomically on the host.
    let sub = h.app.create_subsurface(&toplevel.surface, 16, 24, true);
    let sub_pixels = make_pattern_frame(64, 48, 67);
    let sub_buf = h
        .app
        .create_shm_buffer(64, 48, wl_shm::Format::Argb8888, &sub_pixels);
    let alpha_sub = h.app.get_alpha_modifier_surface(&sub.surface);
    alpha_sub.set_multiplier(0x4000_0003);
    sub.surface.attach(Some(&sub_buf.wl_buffer), 0, 0);
    sub.surface.damage_buffer(0, 0, 64, 48);
    sub.surface.commit();
    h.app.flush();

    for _ in 0..3 {
        h.roundtrip_app();
        h.pump_once();
    }
    assert_eq!(
        h.host.toplevel_z_order(0).len(),
        1,
        "Synchronized subsurface must not commit on host before parent commit.",
    );

    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes synchronized subsurface with alpha multiplier 0x4000_0003",
        |h| {
            let parent_id = h.host.state.toplevels[0].wl_surface().id();
            h.host.toplevel_z_order(0).iter().any(|id| {
                *id != parent_id
                    && h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.alpha_multiplier == Some(0x4000_0003))
            })
        },
    );

    // 5. Disconnect and reconnect `wprsc` on a fresh `MockHost`: both toplevel
    //    (`Some(0)`) and subsurface (`Some(0x4000_0003)`) resync automatically.
    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd observes client disconnect", |h| {
        !h.server.state().serializer.other_end_connected()
    });
    h.roundtrip_app();

    h.reconnect_client_on_fresh_host(ClientOptions::default());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives resynced toplevel and subsurface alpha multipliers",
        |h| {
            if h.host.toplevel_count() != 1
                || h.host.toplevel_buffer(0).is_none()
                || h.host.toplevel_alpha_multiplier(0) != Some(0)
            {
                return false;
            }
            let parent_id = h.host.state.toplevels[0].wl_surface().id();
            h.host.toplevel_z_order(0).iter().any(|id| {
                *id != parent_id
                    && h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.alpha_multiplier == Some(0x4000_0003))
            })
        },
    );

    // 6. Setting `u32::MAX` resets host multiplier to default `None`; setting a
    //    new value afterwards cleanly re-creates the host surface modifier.
    alpha_tl.set_multiplier(u32::MAX);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host resets toplevel alpha to None on u32::MAX",
        |h| h.host.toplevel_alpha_multiplier(0).is_none(),
    );

    alpha_tl.set_multiplier(0x1234_5678);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes re-applied toplevel alpha multiplier 0x1234_5678",
        |h| h.host.toplevel_alpha_multiplier(0) == Some(0x1234_5678),
    );

    // 7. Destroying `wp_alpha_modifier_surface_v1` resets to `None` on commit,
    //    and re-creating it on the same surface works cleanly.
    alpha_tl.destroy();
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host resets toplevel alpha to None after destroy",
        |h| h.host.toplevel_alpha_multiplier(0).is_none(),
    );

    let alpha_tl_2 = h.app.get_alpha_modifier_surface(&toplevel.surface);
    alpha_tl_2.set_multiplier(0xAAAA_BBBB);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes recreated toplevel alpha multiplier 0xAAAA_BBBB",
        |h| h.host.toplevel_alpha_multiplier(0) == Some(0xAAAA_BBBB),
    );

    alpha_sub.destroy();
    sub.subsurface.destroy();
    sub.surface.destroy();
    alpha_tl_2.destroy();
    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_alpha_modifier_v1_noop_when_host_lacks_global() {
    let mut h = E2eHarness::with_mock_host(
        "alpha-modifier-no-host-global",
        ClientOptions::default(),
        MockHost::with_alpha_modifier(false),
    );

    let frame1 = make_pattern_frame(256, 192, 71);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "No AlphaModifier Global Window",
        "org.wprs.e2e.alpha_modifier.noop",
        None,
        256,
        192,
        &frame1,
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Initial buffer missing.")
            .pixels,
        frame1,
    );

    // Remote app sets an alpha multiplier against `wprsd`, commits bufferless,
    // then commits a second frame; `wprsc` degrades gracefully without
    // disrupting rendering or protocol health.
    let alpha_tl = h.app.get_alpha_modifier_surface(&toplevel.surface);
    alpha_tl.set_multiplier(0x8000_0000);
    toplevel.surface.commit();
    h.app.flush();
    h.roundtrip_app();

    let frame2 = make_pattern_frame(256, 192, 73);
    let _buf2 = commit_toplevel_frame(&mut h, &toplevel, 256, 192, (0, 0, 256, 192), &frame2, 2);
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Second buffer missing.")
            .pixels,
        frame2,
    );
    assert_eq!(h.host.toplevel_alpha_multiplier(0), None);
    assert!(!h.host.toplevel_has_alpha_modifier_state(0));

    alpha_tl.destroy();
    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_toplevel_tag_v1_roundtrip_pre_commit_live_clear_destroy_and_reconnect() {
    let options = ClientOptions {
        title_prefix: "[remote] ".to_string(),
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::with_mock_host(
        "toplevel-tag-v1-roundtrip",
        options,
        MockHost::with_toplevel_tag(true),
    );

    // 1. Pre-commit `set_toplevel_tag` and `set_toplevel_description` are
    //    forwarded to the host BEFORE the host's initial `wl_surface.commit()`,
    //    and `title_prefix` affects ONLY `title` (never `tag` or `description`).
    let toplevel = h.app.create_toplevel_with_tag(
        "Settings Window",
        "org.wprs.e2e.toplevel_tag",
        None,
        Some("settings"),
        Some("Application Settings"),
    );
    let xdg_id = toplevel.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "initial configure arrives", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == xdg_id)
    });
    let serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_id)
        .unwrap()
        .serial;
    let frame1 = make_pattern_frame(160, 120, 79);
    let buf1 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame1);
    toplevel.xdg_surface.ack_configure(serial);
    toplevel.xdg_surface.set_window_geometry(0, 0, 160, 120);
    toplevel.surface.attach(Some(&buf1.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives initial toplevel with pre-commit tag, description, and pixels",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.toplevel_buffer(0).is_some()
                && h.host.toplevel_tag(0).as_deref() == Some("settings")
                && h.host.toplevel_description(0).as_deref() == Some("Application Settings")
        },
    );
    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("[remote] Settings Window")
    );
    assert!(
        h.host.toplevel_tag_set_before_initial_commit(0),
        "Host must observe pre-commit set_toplevel_tag before initial wl_surface.commit()."
    );
    assert!(
        h.host.toplevel_description_set_before_initial_commit(0),
        "Host must observe pre-commit set_toplevel_description before initial wl_surface.commit()."
    );

    // 2. Live updates apply immediately without a `wl_surface.commit()`, and
    //    clearing via `""` removes only the cleared field.
    let host_surface = h.host.toplevel_surface(0);
    let host_surface_id = host_surface.id();
    let commits_before_live = h
        .host
        .surface_record(&host_surface_id)
        .unwrap()
        .commit_count;
    h.host.state.toplevel_tag_sets.clear();
    h.host.state.toplevel_description_sets.clear();

    h.app.set_toplevel_tag(&toplevel, "e-mail composer");
    h.app.set_toplevel_description(&toplevel, "Compose E-Mail");
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes immediate live tag and description updates",
        |h| {
            h.host.toplevel_tag(0).as_deref() == Some("e-mail composer")
                && h.host.toplevel_description(0).as_deref() == Some("Compose E-Mail")
        },
    );
    assert_eq!(
        h.host
            .surface_record(&host_surface_id)
            .unwrap()
            .commit_count,
        commits_before_live,
        "Live tag/description updates must not emit unsolicited wl_surface.commit()."
    );
    assert_eq!(
        h.host.state.toplevel_tag_sets,
        vec![(host_surface_id.clone(), "e-mail composer".to_string())]
    );
    assert_eq!(
        h.host.state.toplevel_description_sets,
        vec![(host_surface_id.clone(), "Compose E-Mail".to_string())]
    );

    // Clear tag via `""` while leaving description intact.
    h.app.set_toplevel_tag(&toplevel, "");
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host clears toplevel tag on empty string",
        |h| h.host.toplevel_tag(0).is_none(),
    );
    assert_eq!(
        h.host.toplevel_description(0).as_deref(),
        Some("Compose E-Mail")
    );
    assert_eq!(
        h.host.state.toplevel_tag_sets.last(),
        Some(&(host_surface_id.clone(), String::new()))
    );
    assert_eq!(
        h.host
            .surface_record(&host_surface_id)
            .unwrap()
            .commit_count,
        commits_before_live
    );

    // 3. Remote app `xdg_toplevel_tag_manager_v1.destroy()` preserves
    //    previously set description, and re-binding allows further updates.
    h.app.destroy_toplevel_tag_manager();
    h.roundtrip_app();
    for _ in 0..4 {
        h.pump_once();
    }
    assert_eq!(
        h.host.toplevel_description(0).as_deref(),
        Some("Compose E-Mail")
    );
    assert_eq!(h.host.toplevel_tag(0), None);

    // 4. Disconnect `wprsc` (verifying RAII manager `destroy()` on old host),
    //    re-bind manager on remote app and update tag/description while
    //    detached, then reconnect onto a fresh `MockHost` and verify resync.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "old host observes xdg_toplevel_tag_manager_v1.destroy and wprsd detaches",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.host.state.toplevel_tag_manager_destroyed == 1
        },
    );

    h.app.bind_toplevel_tag_manager();
    h.app.set_toplevel_tag(&toplevel, "reconnected-tag");
    h.app
        .set_toplevel_description(&toplevel, "Reconnected Description");
    h.roundtrip_app();

    h.reconnect_client_on_host(
        ClientOptions {
            title_prefix: "[remote] ".to_string(),
            ..ClientOptions::default()
        },
        MockHost::with_toplevel_tag(true),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives resynced toplevel with detached tag and description",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.toplevel_buffer(0).is_some()
                && h.host.toplevel_tag(0).as_deref() == Some("reconnected-tag")
                && h.host.toplevel_description(0).as_deref() == Some("Reconnected Description")
        },
    );
    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("[remote] Settings Window")
    );
    assert!(h.host.toplevel_tag_set_before_initial_commit(0));
    assert!(h.host.toplevel_description_set_before_initial_commit(0));

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_toplevel_tag_v1_missing_host_global_degrades_gracefully() {
    let mut h = E2eHarness::with_mock_host(
        "toplevel-tag-v1-missing-host",
        ClientOptions::default(),
        MockHost::with_toplevel_tag(false),
    );

    // Remote app sets pre-commit tag/description, maps, updates live, clears
    // via `""`, and destroys the manager while host omits the global.
    let toplevel = h.app.create_toplevel_with_tag(
        "No Toplevel Tag Host",
        "org.wprs.e2e.toplevel_tag.missing",
        None,
        Some("main window"),
        Some("Main Window"),
    );
    let xdg_id = toplevel.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "initial configure arrives", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == xdg_id)
    });
    let serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_id)
        .unwrap()
        .serial;
    let frame1 = make_pattern_frame(160, 120, 83);
    let buf1 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame1);
    toplevel.xdg_surface.ack_configure(serial);
    toplevel.xdg_surface.set_window_geometry(0, 0, 160, 120);
    toplevel.surface.attach(Some(&buf1.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "initial frame rendered on host", |h| {
        h.host.toplevel_count() == 1
            && h.host
                .toplevel_buffer(0)
                .is_some_and(|b| b.pixels == frame1)
    });

    h.app.set_toplevel_tag(&toplevel, "updated");
    h.app.set_toplevel_description(&toplevel, "");
    h.app.destroy_toplevel_tag_manager();
    h.roundtrip_app();

    // Subsequent frame renders cleanly with zero host tag calls.
    let frame2 = make_pattern_frame(160, 120, 89);
    let _buf2 = commit_toplevel_frame(&mut h, &toplevel, 160, 120, (0, 0, 160, 120), &frame2, 2);
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Second frame missing.")
            .pixels,
        frame2,
    );
    assert!(h.host.state.toplevel_tag_sets.is_empty());
    assert!(h.host.state.toplevel_description_sets.is_empty());
    assert_eq!(h.host.toplevel_tag(0), None);
    assert_eq!(h.host.toplevel_description(0), None);

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_ext_idle_notify_v1_roundtrip_v1_v2_refcount_and_reconnect() {
    let mut h = E2eHarness::with_mock_host(
        "ext-idle-notify-v1-roundtrip",
        ClientOptions::default(),
        MockHost::with_idle_notify(Some(2)),
    );
    assert_eq!(h.app.idle_notify_advertised_version(), Some(2));
    let extra_idx = h.add_extra_remote_app();

    // 1. Subscribe via v1 (`timeout = 5000` and `timeout = 0`) and v2
    //    (`get_input_idle_notification`), destroy `ext_idle_notifier_v1`
    //    (must preserve live notifications per spec), and verify refcounting
    //    + immediate `idled` delivery for a second client subscribing to an
    //    already-idle key.
    let n_v1 = h.app.get_idle_notification(5_000, 1);
    let n_zero = h.app.get_idle_notification(0, 2);
    let n_v2 = h.app.get_input_idle_notification(5_000, 3);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host creates distinct v1, timeout=0, and v2 idle notifications",
        |h| {
            h.host.active_idle_notification_count() == 3
                && h.host.has_idle_notification(5_000, false)
                && h.host.has_idle_notification(0, false)
                && h.host.has_idle_notification(5_000, true)
        },
    );
    assert_eq!(h.host.state.in_get_idle_calls, 2);
    assert_eq!(h.host.state.in_get_input_idle_calls, 1);

    h.app.destroy_idle_notifier();
    h.roundtrip_app();
    for _ in 0..4 {
        h.pump_once();
    }
    assert_eq!(h.host.active_idle_notification_count(), 3);
    assert_eq!(h.host.state.in_destroyed, 0);

    h.host.send_idle_notify_idled(5_000, false);
    h.host.send_idle_notify_idled(5_000, true);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 1 receives idled for v1 and v2 notifications",
        |h| {
            h.app.state.idle_notify_events
                == vec![
                    AppIdleNotifyEvent {
                        tag: 1,
                        kind: AppIdleNotifyEventKind::Idled,
                    },
                    AppIdleNotifyEvent {
                        tag: 3,
                        kind: AppIdleNotifyEventKind::Idled,
                    },
                ]
        },
    );

    // Extra app subscribes to already-idle `(5000, false)`: refcounted on host
    // (zero extra host creation) and immediately receives `idled`.
    let extra_shared = h.extra_apps[extra_idx].get_idle_notification(5_000, 10);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 2 immediately receives idled on already-idle key",
        |h| {
            h.extra_apps[extra_idx].state.idle_notify_events
                == vec![AppIdleNotifyEvent {
                    tag: 10,
                    kind: AppIdleNotifyEventKind::Idled,
                }]
        },
    );
    assert_eq!(h.host.state.in_get_idle_calls, 2);
    assert_eq!(h.host.active_idle_notification_count(), 3);

    // `timeout = 0` relays `idled` identically.
    h.host.send_idle_notify_idled(0, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 1 receives idled for timeout=0 notification",
        |h| {
            h.app.state.idle_notify_events.last()
                == Some(&AppIdleNotifyEvent {
                    tag: 2,
                    kind: AppIdleNotifyEventKind::Idled,
                })
        },
    );

    // 2. Resumed/idled roundtrip on v2 notification.
    h.app.state.idle_notify_events.clear();
    h.host.send_idle_notify_resumed(5_000, true);
    h.host.send_idle_notify_idled(5_000, true);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "resumed and idled flow cleanly for v2 notification",
        |h| {
            h.app.state.idle_notify_events
                == vec![
                    AppIdleNotifyEvent {
                        tag: 3,
                        kind: AppIdleNotifyEventKind::Resumed,
                    },
                    AppIdleNotifyEvent {
                        tag: 3,
                        kind: AppIdleNotifyEventKind::Idled,
                    },
                ]
        },
    );

    // 3. Abrupt extra-app disconnect cleans up its exclusive key `(9000, true)`
    //    on host while preserving shared `(5000, false)` still held by App 1.
    let extra_exclusive = h.extra_apps[extra_idx].get_input_idle_notification(9_000, 11);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host creates exclusive key for App 2",
        |h| {
            h.host.active_idle_notification_count() == 4
                && h.host.has_idle_notification(9_000, true)
        },
    );
    assert_eq!(h.host.state.in_get_input_idle_calls, 2);

    drop(extra_shared);
    drop(extra_exclusive);
    h.extra_apps.clear();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "abrupt App 2 disconnect destroys exclusive host key while keeping shared key",
        |h| {
            h.host.active_idle_notification_count() == 3
                && !h.host.has_idle_notification(9_000, true)
                && h.host.has_idle_notification(5_000, false)
        },
    );
    assert_eq!(h.host.state.in_destroyed, 1);

    // 4. Detach preserves `idled` on App 1 (no fake `resumed` while detached)
    //    and destroys all host notifications strictly before notifier destroy;
    //    reconnecting onto a fresh host resumes previously-idled live
    //    notifications and resyncs active keys (including detached additions
    //    and omitting detached removals).
    h.app.state.idle_notify_events.clear();
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "old host observes clean idle notification and notifier teardown",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.host.state.in_destroyed == 4
                && h.host.state.in_manager_destroyed == 1
        },
    );
    assert_eq!(h.host.state.in_destroyed_after_manager, 0);

    h.roundtrip_app();
    for _ in 0..4 {
        h.pump_once();
    }
    assert!(
        h.app.state.idle_notify_events.is_empty(),
        "Detach must not send fake resumed events while disconnected.",
    );

    // Destroy `n_zero` and add `n_detached` while detached.
    n_zero.destroy();
    h.app.bind_idle_notifier(2);
    let n_detached = h.app.get_idle_notification(15_000, 4);
    h.roundtrip_app();

    h.reconnect_client_on_host(
        ClientOptions::default(),
        MockHost::with_idle_notify(Some(2)),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "reconnect resumes live previously-idled notifications and resyncs fresh host",
        |h| {
            h.host.active_idle_notification_count() == 3
                && h.host.has_idle_notification(5_000, false)
                && h.host.has_idle_notification(5_000, true)
                && h.host.has_idle_notification(15_000, false)
                && h.app.state.idle_notify_events.len() == 2
        },
    );
    assert_eq!(
        h.app.state.idle_notify_events,
        vec![
            AppIdleNotifyEvent {
                tag: 1,
                kind: AppIdleNotifyEventKind::Resumed,
            },
            AppIdleNotifyEvent {
                tag: 3,
                kind: AppIdleNotifyEventKind::Resumed,
            },
        ],
    );
    assert_eq!(h.host.state.in_get_idle_calls, 2);
    assert_eq!(h.host.state.in_get_input_idle_calls, 1);

    h.app.state.idle_notify_events.clear();
    h.host.send_idle_notify_idled(15_000, false);
    h.host.send_idle_notify_resumed(15_000, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "detached-created notification receives idled and resumed on fresh host",
        |h| {
            h.app.state.idle_notify_events
                == vec![
                    AppIdleNotifyEvent {
                        tag: 4,
                        kind: AppIdleNotifyEventKind::Idled,
                    },
                    AppIdleNotifyEvent {
                        tag: 4,
                        kind: AppIdleNotifyEventKind::Resumed,
                    },
                ]
        },
    );

    // 5. Explicit destruction tears down all host notifications cleanly.
    n_v1.destroy();
    n_v2.destroy();
    n_detached.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host destroys all idle notifications on remote destroy",
        |h| h.host.active_idle_notification_count() == 0 && h.host.state.in_destroyed == 3,
    );
    assert_eq!(h.host.state.in_destroyed_after_manager, 0);
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_ext_idle_notify_v1_host_v1_fallback_for_v2_input_idle() {
    let mut h = E2eHarness::with_mock_host(
        "ext-idle-notify-v1-fallback",
        ClientOptions::default(),
        MockHost::with_idle_notify(Some(1)),
    );

    let n_v2 = h.app.get_input_idle_notification(10_000, 1);
    let n_v1 = h.app.get_idle_notification(20_000, 2);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "v1 host materializes both v2 fallback and v1 idle notifications via get_idle_notification",
        |h| {
            h.host.active_idle_notification_count() == 2
                && h.host.has_idle_notification(10_000, false)
                && h.host.has_idle_notification(20_000, false)
        },
    );
    assert_eq!(h.host.state.in_get_idle_calls, 2);
    assert_eq!(h.host.state.in_get_input_idle_calls, 0);

    h.host.send_idle_notify_idled(10_000, false);
    h.host.send_idle_notify_resumed(10_000, false);
    h.host.send_idle_notify_idled(20_000, false);
    h.host.send_idle_notify_resumed(20_000, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "v1 fallback routes idled/resumed back to v2 input-idle remote notification",
        |h| {
            h.app.state.idle_notify_events
                == vec![
                    AppIdleNotifyEvent {
                        tag: 1,
                        kind: AppIdleNotifyEventKind::Idled,
                    },
                    AppIdleNotifyEvent {
                        tag: 1,
                        kind: AppIdleNotifyEventKind::Resumed,
                    },
                    AppIdleNotifyEvent {
                        tag: 2,
                        kind: AppIdleNotifyEventKind::Idled,
                    },
                    AppIdleNotifyEvent {
                        tag: 2,
                        kind: AppIdleNotifyEventKind::Resumed,
                    },
                ]
        },
    );

    n_v2.destroy();
    n_v1.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "v1 host destroys both notifications cleanly",
        |h| h.host.active_idle_notification_count() == 0 && h.host.state.in_destroyed == 2,
    );
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_ext_idle_notify_v1_missing_host_global_degrades_gracefully() {
    let mut h = E2eHarness::with_mock_host(
        "ext-idle-notify-v1-missing-host",
        ClientOptions::default(),
        MockHost::with_idle_notify(None),
    );

    let toplevel = h.app.create_toplevel(
        "No Idle Notify Host",
        "org.wprs.e2e.idle_notify.missing",
        None,
    );
    let xdg_id = toplevel.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "initial configure arrives", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == xdg_id)
    });
    let serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_id)
        .unwrap()
        .serial;
    let frame1 = make_pattern_frame(160, 120, 91);
    let buf1 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame1);
    toplevel.xdg_surface.ack_configure(serial);
    toplevel.xdg_surface.set_window_geometry(0, 0, 160, 120);
    toplevel.surface.attach(Some(&buf1.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "initial frame rendered on host", |h| {
        h.host.toplevel_count() == 1
            && h.host
                .toplevel_buffer(0)
                .is_some_and(|b| b.pixels == frame1)
    });

    let n_v1 = h.app.get_idle_notification(1_000, 1);
    let n_v2 = h.app.get_input_idle_notification(2_000, 2);
    h.roundtrip_app();
    for _ in 0..4 {
        h.pump_once();
    }
    n_v1.destroy();
    n_v2.destroy();
    h.app.destroy_idle_notifier();
    h.roundtrip_app();

    let frame2 = make_pattern_frame(160, 120, 97);
    let _buf2 = commit_toplevel_frame(&mut h, &toplevel, 160, 120, (0, 0, 160, 120), &frame2, 2);
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Second frame missing.")
            .pixels,
        frame2,
    );
    assert_eq!(h.host.state.in_get_idle_calls, 0);
    assert_eq!(h.host.state.in_get_input_idle_calls, 0);
    assert!(h.app.state.idle_notify_events.is_empty());

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_tablet_v2_stylus_pad_cursor_feedback_serial_map_v1_v2_and_isolation() {
    let mut h = E2eHarness::with_mock_host(
        "zwp-tablet-v2-roundtrip",
        ClientOptions::default(),
        MockHost::with_tablet(Some(2)),
    );
    assert_eq!(h.app.tablet_manager_advertised_version(), Some(2));

    // App 1 binds v2 tablet_seat before devices are announced.
    h.app.bind_tablet_seat(2);
    h.roundtrip_app();

    let tl_a = h
        .app
        .create_toplevel("Tablet A", "org.wprs.e2e.tablet.a", None);
    let xdg_a = tl_a.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "App 1 toplevel configure", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == xdg_a)
    });
    let serial_a = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_a)
        .unwrap()
        .serial;
    let frame_a = make_pattern_frame(160, 120, 41);
    let buf_a = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame_a);
    tl_a.xdg_surface.ack_configure(serial_a);
    tl_a.xdg_surface.set_window_geometry(0, 0, 160, 120);
    tl_a.surface.attach(Some(&buf_a.wl_buffer), 0, 0);
    tl_a.surface.damage_buffer(0, 0, 160, 120);
    tl_a.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "App 1 toplevel mapped on host", |h| {
        h.host.toplevel_count() == 1
    });
    let host_a = h.host.state.toplevels[0].wl_surface().clone();

    // App 2 creates a second window (will late-bind tablet_seat at v1 after devices exist).
    let extra_idx = h.add_extra_remote_app();
    let tl_b = h.extra_apps[extra_idx].create_toplevel("Tablet B", "org.wprs.e2e.tablet.b", None);
    let xdg_b = tl_b.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "App 2 toplevel configure", |h| {
        h.extra_apps[extra_idx]
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == xdg_b)
    });
    let serial_b = h.extra_apps[extra_idx]
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_b)
        .unwrap()
        .serial;
    let frame_b = make_pattern_frame(160, 120, 43);
    let buf_b =
        h.extra_apps[extra_idx].create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame_b);
    tl_b.xdg_surface.ack_configure(serial_b);
    tl_b.xdg_surface.set_window_geometry(0, 0, 160, 120);
    tl_b.surface.attach(Some(&buf_b.wl_buffer), 0, 0);
    tl_b.surface.damage_buffer(0, 0, 160, 120);
    tl_b.surface.commit();
    h.extra_apps[extra_idx].flush();
    h.pump_until(DEFAULT_TIMEOUT, "App 2 toplevel mapped on host", |h| {
        h.host.toplevel_count() == 2
    });

    // 1. Host announces tablet, tool, and pad/group/ring/strip/dial (v2).
    let host_tablet = h.host.create_tablet();
    host_tablet.name("Wacom Intuos Pro".to_string());
    host_tablet.id(0x056a, 0x0357);
    host_tablet.path("/dev/input/event12".to_string());
    host_tablet.bustype(host_tablet::Bustype::Usb);
    host_tablet.done();

    let host_tool = h.host.create_tablet_tool();
    host_tool._type(host_tablet_tool::Type::Pen);
    host_tool.hardware_serial(0x11, 0x22);
    host_tool.hardware_id_wacom(0x33, 0x44);
    host_tool.capability(host_tablet_tool::Capability::Tilt);
    host_tool.capability(host_tablet_tool::Capability::Distance);
    host_tool.capability(host_tablet_tool::Capability::Rotation);
    host_tool.capability(host_tablet_tool::Capability::Slider);
    host_tool.capability(host_tablet_tool::Capability::Wheel);
    host_tool.done();

    let host_pad =
        h.host
            .create_tablet_pad("/dev/input/event13", 6, &[(vec![0, 1, 2], 1, 1, 1, 3)]);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 1 (v2) receives tablet, tool, and pad descriptors",
        |h| {
            h.app
                .state
                .tablet_events
                .contains(&AppTabletEvent::TabletDone)
                && h.app
                    .state
                    .tablet_events
                    .contains(&AppTabletEvent::ToolDone)
                && h.app.state.tablet_events.contains(&AppTabletEvent::PadDone)
        },
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::TabletName("Wacom Intuos Pro".to_string()))
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::TabletId(0x056a, 0x0357))
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::TabletBustype(3))
    );
    assert_eq!(h.app.state.tablets.len(), 1);
    assert_eq!(h.app.state.tablet_tools.len(), 1);
    assert_eq!(h.app.state.tablet_pads.len(), 1);
    assert_eq!(h.app.state.tablet_pad_groups.len(), 1);
    assert_eq!(h.app.state.tablet_pad_rings.len(), 1);
    assert_eq!(h.app.state.tablet_pad_strips.len(), 1);
    assert_eq!(h.app.state.tablet_pad_dials.len(), 1);
    h.app.state.tablet_events.clear();

    // 2. App 2 late-binds at v1: receives all devices WITHOUT v2-only bustype or dial.
    h.extra_apps[extra_idx].bind_tablet_seat(1);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 2 (v1 late-bind) receives descriptors without v2-only events",
        |h| {
            let evs = &h.extra_apps[extra_idx].state.tablet_events;
            evs.contains(&AppTabletEvent::TabletDone)
                && evs.contains(&AppTabletEvent::ToolDone)
                && evs.contains(&AppTabletEvent::PadDone)
        },
    );
    assert!(
        !h.extra_apps[extra_idx]
            .state
            .tablet_events
            .iter()
            .any(|e| matches!(
                e,
                AppTabletEvent::TabletBustype(_) | AppTabletEvent::PadGroupDial(_)
            )),
        "v1 client must not receive v2-only bustype or dial: {:?}",
        h.extra_apps[extra_idx].state.tablet_events
    );
    assert_eq!(h.extra_apps[extra_idx].state.tablets.len(), 1);
    assert_eq!(h.extra_apps[extra_idx].state.tablet_tools.len(), 1);
    assert_eq!(h.extra_apps[extra_idx].state.tablet_pads.len(), 1);
    assert!(h.extra_apps[extra_idx].state.tablet_pad_dials.is_empty());
    h.extra_apps[extra_idx].state.tablet_events.clear();

    // 3. Full stylus stroke on App 1 Toplevel A: verify exact values & App 2 isolation.
    let host_prox_serial = h.host.next_serial();
    let host_down_serial = h.host.next_serial();
    let host_btn_serial = h.host.next_serial();
    host_tool.proximity_in(host_prox_serial, &host_tablet, &host_a);
    host_tool.motion(42.5, 84.25);
    host_tool.pressure(32768);
    host_tool.distance(4096);
    host_tool.tilt(-12.5, 18.75);
    host_tool.rotation(90.25);
    host_tool.slider(-16384);
    host_tool.wheel(15.0, 1);
    host_tool.down(host_down_serial);
    host_tool.button(
        host_btn_serial,
        0x14b,
        host_tablet_tool::ButtonState::Pressed,
    );
    host_tool.frame(1001);
    h.host.flush_clients();

    h.pump_until(DEFAULT_TIMEOUT, "App 1 receives full stylus frame", |h| {
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolFrame(1001))
    });
    assert!(
        h.extra_apps[extra_idx].state.tablet_events.is_empty(),
        "App 2 must stay isolated from App 1 stylus stroke: {:?}",
        h.extra_apps[extra_idx].state.tablet_events
    );
    let remote_prox_serial = h
        .app
        .state
        .tablet_events
        .iter()
        .find_map(|e| match e {
            AppTabletEvent::ToolProximityIn {
                serial,
                tablet_id,
                surface_id,
            } => {
                assert_eq!(*tablet_id, h.app.state.tablets[0].id());
                assert_eq!(*surface_id, tl_a.surface.id());
                Some(*serial)
            },
            _ => None,
        })
        .expect("Missing ToolProximityIn.");
    let remote_down_serial = h
        .app
        .state
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            AppTabletEvent::ToolDown(serial) => Some(serial),
            _ => None,
        })
        .expect("Missing ToolDown.");
    let remote_btn_serial = h
        .app
        .state
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            AppTabletEvent::ToolButton {
                serial,
                button: 0x14b,
                state: 1,
            } => Some(serial),
            _ => None,
        })
        .expect("Missing ToolButton pressed.");
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolMotion(42.5, 84.25))
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolPressure(32768))
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolDistance(4096))
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolTilt(-12.5, 18.75))
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolRotation(90.25))
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolSlider(-16384))
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolWheel(15.0, 1))
    );
    h.app.state.tablet_events.clear();

    // 4. `set_cursor` (custom surface + hide) and `SerialMap` (`xdg_toplevel.move` + `xdg_popup.grab`).
    let cursor_surf = h.app.create_surface();
    let cursor_pixels = make_pattern_frame(16, 16, 7);
    let cursor_buf = h
        .app
        .create_shm_buffer(16, 16, wl_shm::Format::Argb8888, &cursor_pixels);
    cursor_surf.attach(Some(&cursor_buf.wl_buffer), 0, 0);
    cursor_surf.damage_buffer(0, 0, 16, 16);
    cursor_surf.commit();
    h.app.state.tablet_tools[0].set_cursor(remote_prox_serial, Some(&cursor_surf), 4, 8);
    h.app.state.tablet_tools[0].set_cursor(remote_prox_serial, None, 0, 0);
    h.app.request_toplevel_move(&tl_a, remote_down_serial);
    let popup = h.app.create_grabbed_popup(
        &tl_a.xdg_surface,
        PopupPlacement {
            width: 64,
            height: 48,
            anchor_x: 10,
            anchor_y: 10,
            anchor_w: 20,
            anchor_h: 20,
            offset_x: 0,
            offset_y: 0,
        },
        remote_btn_serial,
    );
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives stylus set_cursor, move, and popup grab with original host serials",
        |h| {
            h.host.state.tablet_cursor_requests.len() == 2
                && !h.host.state.move_requests.is_empty()
                && !h.host.state.popup_grabs.is_empty()
        },
    );
    assert_eq!(h.host.state.tablet_cursor_requests[0].0, host_prox_serial);
    assert!(h.host.state.tablet_cursor_requests[0].1.is_some());
    assert_eq!(h.host.state.tablet_cursor_requests[0].2, 4);
    assert_eq!(h.host.state.tablet_cursor_requests[0].3, 8);
    assert_eq!(
        h.host.state.tablet_cursor_requests[1],
        (host_prox_serial, None, 0, 0)
    );
    assert_eq!(
        h.host.state.move_requests,
        vec![(host_a.id(), host_down_serial)]
    );
    assert_eq!(h.host.state.popup_grabs[0].1, host_btn_serial);
    popup.xdg_popup.destroy();
    popup.xdg_surface.destroy();
    popup.surface.destroy();
    cursor_surf.destroy();
    h.app.flush();

    // End stylus stroke cleanly.
    let host_btn_up_serial = h.host.next_serial();
    host_tool.button(
        host_btn_up_serial,
        0x14b,
        host_tablet_tool::ButtonState::Released,
    );
    host_tool.up();
    host_tool.proximity_out();
    host_tool.frame(1020);
    h.host.flush_clients();
    h.pump_until(DEFAULT_TIMEOUT, "App 1 receives stylus stroke end", |h| {
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolFrame(1020))
    });
    assert!(h.app.state.tablet_events.contains(&AppTabletEvent::ToolUp));
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolProximityOut)
    );
    h.app.state.tablet_events.clear();

    // 5. Full pad/group/ring/strip/dial + `set_feedback` roundtrip & isolation.
    let host_pad_enter_serial = h.host.next_serial();
    let host_mode_serial = h.host.next_serial();
    host_pad
        .pad
        .enter(host_pad_enter_serial, &host_tablet, &host_a);
    host_pad.groups[0]
        .group
        .mode_switch(1030, host_mode_serial, 1);
    host_pad
        .pad
        .button(1031, 0, host_tablet_pad::ButtonState::Pressed);
    host_pad.groups[0].rings[0].source(host_tablet_ring::Source::Finger);
    host_pad.groups[0].rings[0].angle(180.5);
    host_pad.groups[0].rings[0].frame(1032);
    host_pad.groups[0].strips[0].source(host_tablet_strip::Source::Finger);
    host_pad.groups[0].strips[0].position(49152);
    host_pad.groups[0].strips[0].frame(1033);
    host_pad.groups[0].dials[0].delta(120);
    host_pad.groups[0].dials[0].frame(1034);
    h.host.flush_clients();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "App 1 receives full pad/ring/strip/dial events",
        |h| {
            h.app
                .state
                .tablet_events
                .contains(&AppTabletEvent::PadDialFrame(1034))
        },
    );
    assert!(
        h.extra_apps[extra_idx].state.tablet_events.is_empty(),
        "App 2 must stay isolated from App 1 pad events: {:?}",
        h.extra_apps[extra_idx].state.tablet_events
    );
    let remote_mode_serial = h
        .app
        .state
        .tablet_events
        .iter()
        .find_map(|e| match *e {
            AppTabletEvent::PadGroupModeSwitch {
                time: 1030,
                serial,
                mode: 1,
            } => Some(serial),
            _ => None,
        })
        .expect("Missing PadGroupModeSwitch.");
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::PadRingAngle(180.5))
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::PadStripPosition(49152))
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::PadDialDelta(120))
    );

    h.app.state.tablet_pads[0].set_feedback(0, "Undo".to_string(), remote_mode_serial);
    h.app.state.tablet_pad_rings[0].set_feedback("Zoom".to_string(), remote_mode_serial);
    h.app.state.tablet_pad_strips[0].set_feedback("Brush".to_string(), remote_mode_serial);
    h.app.state.tablet_pad_dials[0].set_feedback("Rotate".to_string(), remote_mode_serial);
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives all 4 pad/ring/strip/dial set_feedback calls with host serial",
        |h| h.host.state.tablet_feedback_requests.len() == 4,
    );
    assert_eq!(
        h.host.state.tablet_feedback_requests,
        vec![
            HostTabletFeedbackRecord::Button {
                button: 0,
                description: "Undo".to_string(),
                serial: host_mode_serial,
            },
            HostTabletFeedbackRecord::Ring {
                description: "Zoom".to_string(),
                serial: host_mode_serial,
            },
            HostTabletFeedbackRecord::Strip {
                description: "Brush".to_string(),
                serial: host_mode_serial,
            },
            HostTabletFeedbackRecord::Dial {
                description: "Rotate".to_string(),
                serial: host_mode_serial,
            },
        ]
    );
    h.app.state.tablet_events.clear();

    // End pad focus cleanly, then remove pad, tool, and tablet on host.
    let host_pad_leave_serial = h.host.next_serial();
    host_pad.groups[0].rings[0].stop();
    host_pad.groups[0].rings[0].frame(1040);
    host_pad.groups[0].strips[0].stop();
    host_pad.groups[0].strips[0].frame(1041);
    host_pad
        .pad
        .button(1042, 0, host_tablet_pad::ButtonState::Released);
    host_pad.pad.leave(host_pad_leave_serial, &host_a);
    host_pad.pad.removed();
    host_tool.removed();
    host_tablet.removed();
    h.host.flush_clients();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "Both apps observe removed events and host sees RAII destroys",
        |h| {
            let app1_removed = h
                .app
                .state
                .tablet_events
                .iter()
                .any(|e| matches!(e, AppTabletEvent::PadRemoved(_)))
                && h.app
                    .state
                    .tablet_events
                    .iter()
                    .any(|e| matches!(e, AppTabletEvent::ToolRemoved(_)))
                && h.app
                    .state
                    .tablet_events
                    .iter()
                    .any(|e| matches!(e, AppTabletEvent::TabletRemoved(_)));
            let app2_removed = h.extra_apps[extra_idx]
                .state
                .tablet_events
                .iter()
                .any(|e| matches!(e, AppTabletEvent::PadRemoved(_)))
                && h.extra_apps[extra_idx]
                    .state
                    .tablet_events
                    .iter()
                    .any(|e| matches!(e, AppTabletEvent::ToolRemoved(_)))
                && h.extra_apps[extra_idx]
                    .state
                    .tablet_events
                    .iter()
                    .any(|e| matches!(e, AppTabletEvent::TabletRemoved(_)));
            app1_removed
                && app2_removed
                && h.host.state.tablet_pad_dial_destroyed == 1
                && h.host.state.tablet_pad_strip_destroyed == 1
                && h.host.state.tablet_pad_ring_destroyed == 1
                && h.host.state.tablet_pad_group_destroyed == 1
                && h.host.state.tablet_pad_destroyed == 1
                && h.host.state.tablet_tool_destroyed == 1
                && h.host.state.tablet_destroyed == 1
        },
    );

    tl_a.destroy();
    tl_b.destroy();
    h.app.flush();
    h.extra_apps[extra_idx].flush();
    h.pump_until(DEFAULT_TIMEOUT, "windows torn down", |h| {
        h.host.toplevel_count() == 0
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_tablet_v2_detach_and_reconnect_cleanup() {
    let mut h = E2eHarness::with_mock_host(
        "zwp-tablet-v2-detach-reconnect",
        ClientOptions::default(),
        MockHost::with_tablet(Some(2)),
    );
    h.app.bind_tablet_seat(2);
    h.roundtrip_app();

    let toplevel = h.app.create_toplevel(
        "Tablet Detach Reconnect",
        "org.wprs.e2e.tablet.lifecycle",
        None,
    );
    let xdg_id = toplevel.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "initial configure", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == xdg_id)
    });
    let serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_id)
        .unwrap()
        .serial;
    let frame = make_pattern_frame(160, 120, 53);
    let buf = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame);
    toplevel.xdg_surface.ack_configure(serial);
    toplevel.xdg_surface.set_window_geometry(0, 0, 160, 120);
    toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "toplevel mapped", |h| {
        h.host.toplevel_count() == 1
    });
    let host_surface = h.host.state.toplevels[0].wl_surface().clone();

    let host_tablet = h.host.create_tablet();
    host_tablet.name("Host1 Tablet".to_string());
    host_tablet.done();
    let host_tool = h.host.create_tablet_tool();
    host_tool._type(host_tablet_tool::Type::Pen);
    host_tool.done();
    let host_pad = h
        .host
        .create_tablet_pad("/dev/input/event20", 2, &[(vec![0, 1], 1, 1, 0, 1)]);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "App receives host 1 tablet/tool/pad",
        |h| {
            h.app
                .state
                .tablet_events
                .contains(&AppTabletEvent::TabletDone)
                && h.app
                    .state
                    .tablet_events
                    .contains(&AppTabletEvent::ToolDone)
                && h.app.state.tablet_events.contains(&AppTabletEvent::PadDone)
        },
    );
    h.app.state.tablet_events.clear();

    // Enter stylus stroke + active pad ring/strip/button.
    let s1 = h.host.next_serial();
    let s2 = h.host.next_serial();
    let s3 = h.host.next_serial();
    let s4 = h.host.next_serial();
    host_tool.proximity_in(s1, &host_tablet, &host_surface);
    host_tool.down(s2);
    host_tool.button(s3, 0x14b, host_tablet_tool::ButtonState::Pressed);
    host_tool.frame(2000);
    host_pad.pad.enter(s4, &host_tablet, &host_surface);
    host_pad
        .pad
        .button(2001, 0, host_tablet_pad::ButtonState::Pressed);
    host_pad.groups[0].rings[0].angle(45.0);
    host_pad.groups[0].rings[0].frame(2002);
    host_pad.groups[0].strips[0].position(12345);
    host_pad.groups[0].strips[0].frame(2003);
    h.host.flush_clients();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "App observes active stroke and pad focus",
        |h| {
            h.app
                .state
                .tablet_events
                .contains(&AppTabletEvent::ToolFrame(2000))
                && h.app
                    .state
                    .tablet_events
                    .contains(&AppTabletEvent::PadStripFrame(2003))
        },
    );
    h.app.state.tablet_events.clear();

    // 1. Detach `wprsc`: tears down active focus AND emits `removed` on all host 1 devices.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc disconnect removes all host 1 tablet/tool/pad devices",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.server.state().tablet_manager_state.tablet_count() == 0
                && h.server.state().tablet_manager_state.tool_count() == 0
                && h.server.state().tablet_manager_state.pad_count() == 0
                && h.app.state.tablet_events.contains(&AppTabletEvent::ToolUp)
                && h.app
                    .state
                    .tablet_events
                    .contains(&AppTabletEvent::ToolProximityOut)
                && h.app
                    .state
                    .tablet_events
                    .contains(&AppTabletEvent::PadRingStop)
                && h.app
                    .state
                    .tablet_events
                    .contains(&AppTabletEvent::PadStripStop)
                && h.app
                    .state
                    .tablet_events
                    .iter()
                    .any(|e| matches!(e, AppTabletEvent::PadLeave { .. }))
                && h.app
                    .state
                    .tablet_events
                    .iter()
                    .any(|e| matches!(e, AppTabletEvent::PadRemoved(_)))
                && h.app
                    .state
                    .tablet_events
                    .iter()
                    .any(|e| matches!(e, AppTabletEvent::ToolRemoved(_)))
                && h.app
                    .state
                    .tablet_events
                    .iter()
                    .any(|e| matches!(e, AppTabletEvent::TabletRemoved(_)))
        },
    );
    h.app.state.tablet_events.clear();

    // 2. Reconnect to a fresh host with a new tablet: zero ghost tablets, live input works.
    h.reconnect_client_on_host(ClientOptions::default(), MockHost::with_tablet(Some(2)));
    h.pump_until(DEFAULT_TIMEOUT, "toplevel resyncs on host 2", |h| {
        h.host.toplevel_count() == 1 && h.host.toplevel_buffer(0).is_some()
    });
    let host2_surface = h.host.state.toplevels[0].wl_surface().clone();

    let host2_tablet = h.host.create_tablet();
    host2_tablet.name("Huion Kamvas".to_string());
    host2_tablet.done();
    let host2_tool = h.host.create_tablet_tool();
    host2_tool._type(host_tablet_tool::Type::Airbrush);
    host2_tool.done();
    h.host.flush_clients();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "App receives host 2 tablet and tool with zero ghosts",
        |h| {
            h.server.state().tablet_manager_state.tablet_count() == 1
                && h.server.state().tablet_manager_state.tool_count() == 1
                && h.server.state().tablet_manager_state.pad_count() == 0
                && h.app
                    .state
                    .tablet_events
                    .contains(&AppTabletEvent::TabletDone)
                && h.app
                    .state
                    .tablet_events
                    .contains(&AppTabletEvent::ToolDone)
        },
    );
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::TabletName("Huion Kamvas".to_string()))
    );
    assert!(
        !h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::TabletName("Host1 Tablet".to_string()))
    );
    h.app.state.tablet_events.clear();

    let s_h2 = h.host.next_serial();
    host2_tool.proximity_in(s_h2, &host2_tablet, &host2_surface);
    host2_tool.motion(77.25, 88.75);
    host2_tool.frame(3000);
    h.host.flush_clients();
    h.pump_until(DEFAULT_TIMEOUT, "App receives host 2 stylus motion", |h| {
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolFrame(3000))
    });
    assert!(
        h.app
            .state
            .tablet_events
            .contains(&AppTabletEvent::ToolMotion(77.25, 88.75))
    );

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host 2 tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_zwp_tablet_v2_missing_host_global_degrades_gracefully() {
    let mut h = E2eHarness::with_mock_host(
        "zwp-tablet-v2-missing-host",
        ClientOptions::default(),
        MockHost::with_tablet(None),
    );
    assert_eq!(h.app.tablet_manager_advertised_version(), Some(2));

    let toplevel = h
        .app
        .create_toplevel("No Tablet Host", "org.wprs.e2e.tablet.missing", None);
    let xdg_id = toplevel.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "initial configure arrives", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == xdg_id)
    });
    let serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_id)
        .unwrap()
        .serial;
    let frame1 = make_pattern_frame(160, 120, 61);
    let buf1 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame1);
    toplevel.xdg_surface.ack_configure(serial);
    toplevel.xdg_surface.set_window_geometry(0, 0, 160, 120);
    toplevel.surface.attach(Some(&buf1.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "initial frame rendered on host", |h| {
        h.host.toplevel_count() == 1
            && h.host
                .toplevel_buffer(0)
                .is_some_and(|b| b.pixels == frame1)
    });

    h.app.bind_tablet_seat(2);
    h.roundtrip_app();
    for _ in 0..4 {
        h.pump_once();
    }
    assert!(h.app.state.tablet_events.is_empty());
    assert_eq!(h.server.state().tablet_manager_state.tablet_count(), 0);
    assert_eq!(h.server.state().tablet_manager_state.tool_count(), 0);
    assert_eq!(h.server.state().tablet_manager_state.pad_count(), 0);

    h.app.destroy_tablet_seat_and_manager();
    h.roundtrip_app();

    // Verify normal pointer + rendering keep working cleanly.
    let host_surface = h.host.state.toplevels[0].wl_surface().clone();
    h.host.pointer_motion(&host_surface, 25.0, 35.0);
    h.pump_until(DEFAULT_TIMEOUT, "pointer works without host tablet", |h| {
        h.app
            .state
            .pointer_events
            .iter()
            .any(|e| matches!(e, AppPointerEvent::Enter { .. }))
    });
    let frame2 = make_pattern_frame(160, 120, 67);
    let _buf2 = commit_toplevel_frame(&mut h, &toplevel, 160, 120, (0, 0, 160, 120), &frame2, 2);
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Second frame missing.")
            .pixels,
        frame2,
    );

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_pointer_warp_v1_roundtrip_and_reconnect() {
    let mut h = E2eHarness::with_mock_host(
        "pointer-warp-v1-roundtrip",
        ClientOptions::default(),
        MockHost::with_pointer_warp(true),
    );

    // 1. Map a toplevel on `MockHost`, enter the pointer, and verify repeated
    //    `warp_pointer` calls translate exact coordinates and host enter serial
    //    non-destructively.
    let frame_a = make_pattern_frame(160, 120, 241);
    let (tl_a, _buf_a) = map_initial_toplevel(
        &mut h,
        "Pointer Warp A",
        "org.wprs.e2e.pointer_warp.a",
        None,
        160,
        120,
        &frame_a,
    );
    let host_a = h.host.toplevel_surface(0);

    h.host.pointer_motion(&host_a, 24.0, 32.0);
    let host_enter_serial = h
        .host
        .state
        .last_pointer_enter_serial
        .expect("MockHost must record wl_pointer.enter serial.");
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives wl_pointer.enter serial",
        |h| h.app.last_pointer_enter_serial().is_some(),
    );
    let enter_serial = h
        .app
        .last_pointer_enter_serial()
        .expect("Missing remote app pointer enter serial.");

    h.app.warp_pointer(&tl_a.surface, 42.5, 19.25, enter_serial);
    h.app.warp_pointer(&tl_a.surface, 80.0, 12.75, enter_serial);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives both pointer warp requests",
        |h| h.host.state.pw_warps.len() == 2,
    );
    assert_eq!(h.host.state.pw_warps[0].surface, host_a.id());
    assert_eq!(h.host.state.pw_warps[0].x, 42.5);
    assert_eq!(h.host.state.pw_warps[0].y, 19.25);
    assert_eq!(h.host.state.pw_warps[0].serial, host_enter_serial);
    assert_ne!(h.host.state.pw_warps[0].pointer.protocol_id(), 0);
    assert_eq!(h.host.state.pw_warps[1].surface, host_a.id());
    assert_eq!(
        h.host.state.pw_warps[1].pointer,
        h.host.state.pw_warps[0].pointer
    );
    assert_eq!(h.host.state.pw_warps[1].x, 80.0);
    assert_eq!(h.host.state.pw_warps[1].y, 12.75);
    assert_eq!(h.host.state.pw_warps[1].serial, host_enter_serial);

    // 2. Disconnect `wprsc` (verifying RAII `destroy()` on old host), warp
    //    while detached (must be suppressed and never replayed), reconnect
    //    onto a fresh `MockHost`, verify stale serials are ignored, and verify
    //    fresh post-reconnect pointer enter + warp succeeds.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "old host observes wp_pointer_warp_v1.destroy and wprsd detaches",
        |h| !h.server.state().serializer.other_end_connected() && h.host.state.pw_destroyed == 1,
    );

    h.app.warp_pointer(&tl_a.surface, 90.0, 91.0, enter_serial);
    h.roundtrip_app();

    h.reconnect_client_on_host(ClientOptions::default(), MockHost::with_pointer_warp(true));
    h.pump_until(DEFAULT_TIMEOUT, "toplevel resyncs on fresh host", |h| {
        h.host.toplevel_count() == 1 && h.host.toplevel_buffer(0).is_some()
    });
    for _ in 0..4 {
        h.pump_once();
    }
    assert!(
        h.host.state.pw_warps.is_empty(),
        "Reconnect must not replay warps issued while detached: {:?}",
        h.host.state.pw_warps
    );

    // Stale pre-reconnect serial must be rejected on the fresh session.
    h.app.warp_pointer(&tl_a.surface, 92.0, 93.0, enter_serial);
    h.roundtrip_app();
    for _ in 0..4 {
        h.pump_once();
    }
    assert!(
        h.host.state.pw_warps.is_empty(),
        "Stale pre-reconnect serial must not forward after reconnect: {:?}",
        h.host.state.pw_warps
    );

    let new_host_a = h.host.toplevel_surface(0);
    h.app.state.pointer_events.clear();
    h.host.pointer_motion(&new_host_a, 16.0, 24.0);
    let reconnect_host_serial = h
        .host
        .state
        .last_pointer_enter_serial
        .expect("Fresh MockHost must record enter serial.");
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives post-reconnect wl_pointer.enter",
        |h| h.app.last_pointer_enter_serial().is_some(),
    );
    let reconnect_serial = h
        .app
        .last_pointer_enter_serial()
        .expect("Missing post-reconnect enter serial.");

    h.app
        .warp_pointer(&tl_a.surface, 71.25, 82.5, reconnect_serial);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives post-reconnect pointer warp",
        |h| h.host.state.pw_warps.len() == 1,
    );
    assert_eq!(h.host.state.pw_warps[0].surface, new_host_a.id());
    assert_eq!(h.host.state.pw_warps[0].x, 71.25);
    assert_eq!(h.host.state.pw_warps[0].y, 82.5);
    assert_eq!(h.host.state.pw_warps[0].serial, reconnect_host_serial);

    tl_a.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_pointer_warp_v1_missing_host_global_degrades_gracefully() {
    let mut h = E2eHarness::with_mock_host(
        "pointer-warp-v1-missing-host",
        ClientOptions::default(),
        MockHost::with_pointer_warp(false),
    );
    assert!(
        !fresh_registry_contains(&mut h, "wp_pointer_warp_v1"),
        "Fresh registry must not see wp_pointer_warp_v1 when host omits it.",
    );
    let frame1 = make_pattern_frame(160, 120, 251);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "No Pointer Warp Host",
        "org.wprs.e2e.pointer_warp.missing",
        None,
        160,
        120,
        &frame1,
    );
    let host_surface = h.host.toplevel_surface(0);

    // Remote app still binds `wp_pointer_warp_v1` on `wprsd`; entering the
    // surface and warping must be clean no-ops when the host compositor omits
    // the global.
    h.host.pointer_motion(&host_surface, 20.0, 30.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives wl_pointer.enter without host pointer-warp",
        |h| h.app.last_pointer_enter_serial().is_some(),
    );
    let enter_serial = h
        .app
        .last_pointer_enter_serial()
        .expect("Missing remote app pointer enter serial.");

    h.app
        .warp_pointer(&toplevel.surface, 64.0, 48.0, enter_serial);
    h.roundtrip_app();
    for _ in 0..4 {
        h.pump_once();
    }
    assert!(h.host.state.pw_warps.is_empty());

    // Rendering keeps working cleanly.
    let frame2 = make_pattern_frame(160, 120, 13);
    let buf2 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &frame2);
    toplevel.surface.attach(Some(&buf2.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 160, 120);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "second frame rendered cleanly", |h| {
        h.host
            .toplevel_buffer(0)
            .is_some_and(|b| b.pixels == frame2)
    });

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_e2e_wl_fixes_remote_app_and_wprsc_registry_destruction() {
    let mut h = E2eHarness::with_mock_host(
        "wl-fixes-e2e",
        ClientOptions::default(),
        MockHost::with_fixes(true),
    );

    // 1. RemoteApp <-> wprsd `wl_fixes` v1: create a temporary `wl_registry`,
    //    destroy it via `wl_fixes.destroy_registry`, then propagate a real
    //    `MockHost` output add/remove through `wprsc -> wprsd -> RemoteApp`.
    assert_eq!(
        h.app.fixes_global_version(),
        Some(1),
        "wprsd must advertise wl_fixes at version 1."
    );
    let (temp_registry, temp_log) = h.app.create_tracked_registry();
    h.roundtrip_app();
    assert!(
        temp_log.lock().unwrap().iter().any(|ev| matches!(
            ev,
            AppRegistryEvent::Global {
                interface,
                version: 1,
                ..
            } if interface == "wl_fixes"
        )),
        "RemoteApp temporary wl_registry must receive initial globals including wl_fixes v1."
    );

    temp_log.lock().unwrap().clear();
    h.app.state.registry_events.clear();
    h.app.destroy_registry_via_fixes(&temp_registry);
    assert!(!temp_registry.is_alive());
    h.roundtrip_app();

    let (_extra_output, extra_global) = h.host.add_extra_output("MOCK-FIXES-2");
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app primary registry receives propagated wl_output global",
        |h| {
            h.app.state.registry_events.iter().any(|ev| {
                matches!(ev, AppRegistryEvent::Global { interface, .. } if interface == "wl_output")
            })
        },
    );
    let added_output_name = h
        .app
        .state
        .registry_events
        .iter()
        .find_map(|ev| match ev {
            AppRegistryEvent::Global {
                name, interface, ..
            } if interface == "wl_output" => Some(*name),
            _ => None,
        })
        .expect("Primary registry must receive propagated wl_output global.");
    h.roundtrip_app();

    h.host.remove_extra_output(extra_global);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app primary registry receives propagated wl_output global_remove",
        |h| {
            h.app
                .state
                .registry_events
                .contains(&AppRegistryEvent::GlobalRemove {
                    name: added_output_name,
                })
        },
    );
    h.roundtrip_app();
    assert!(
        temp_log.lock().unwrap().is_empty(),
        "Destroyed RemoteApp wl_registry must receive zero events after wl_fixes.destroy_registry: {:?}",
        temp_log.lock().unwrap()
    );

    h.app.destroy_fixes();
    h.roundtrip_app();
    assert!(
        h.app.protocol_error().is_none(),
        "RemoteApp wl_fixes lifecycle must produce zero protocol errors."
    );
    drop(temp_registry);

    // 2. wprsc <-> MockHost `wl_fixes` v1: verify wprsc holds 1 live
    //    `wl_registry` and 1 live `wl_fixes` on MockHost, and dropping wprsc
    //    destroys BOTH on MockHost while the host Wayland socket stays open
    //    and error-free.
    let host_client_before = h.host_client().expect("host_client must be connected.");
    assert_eq!(
        h.host
            .client_object_count(host_client_before, "wl_registry"),
        1
    );
    assert_eq!(
        h.host.client_object_count(host_client_before, "wl_fixes"),
        1
    );

    let (host_conn, host_client) = h.drop_client_keep_host_conn();
    h.host.dispatch();
    assert_eq!(
        h.host.client_object_count(&host_client, "wl_registry"),
        0,
        "wprsc teardown must destroy its host wl_registry via MockHost's Smithay FixesState."
    );
    assert_eq!(
        h.host.client_object_count(&host_client, "wl_fixes"),
        0,
        "wprsc teardown must destroy its host wl_fixes proxy cleanly."
    );

    let (_post_drop_out, post_drop_global) = h.host.add_extra_output("MOCK-POST-DROP");
    h.host.remove_extra_output(post_drop_global);
    h.host.dispatch();
    if let Some(guard) = host_conn.prepare_read() {
        let _ = guard.read();
    }
    assert!(
        host_conn.protocol_error().is_none(),
        "wprsc host Wayland connection must remain error-free after wl_fixes teardown."
    );
    drop(host_conn);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_e2e_wl_fixes_missing_host_global_graceful_degradation() {
    let mut h = E2eHarness::with_mock_host(
        "wl-fixes-missing-host",
        ClientOptions::default(),
        MockHost::with_fixes(false),
    );

    // 1. `wprsd` still advertises `wl_fixes` v1 independently of the host
    //    compositor, and `RemoteApp` destroys a temporary registry cleanly.
    assert_eq!(h.app.fixes_global_version(), Some(1));
    let (temp_registry, temp_log) = h.app.create_tracked_registry();
    h.roundtrip_app();
    temp_log.lock().unwrap().clear();
    h.app.destroy_registry_via_fixes(&temp_registry);
    h.app.destroy_fixes();
    h.roundtrip_app();
    assert!(!temp_registry.is_alive());
    assert!(temp_log.lock().unwrap().is_empty());
    assert!(h.app.protocol_error().is_none());

    // 2. On `MockHost` (which omitted `wl_fixes`), `wprsc` binds zero
    //    `wl_fixes` objects and drops cleanly without protocol errors.
    let host_client_before = h.host_client().expect("host_client must be connected.");
    assert_eq!(
        h.host
            .client_object_count(host_client_before, "wl_registry"),
        1
    );
    assert_eq!(
        h.host.client_object_count(host_client_before, "wl_fixes"),
        0
    );

    let (host_conn, host_client) = h.drop_client_keep_host_conn();
    h.host.dispatch();
    assert_eq!(
        h.host.client_object_count(&host_client, "wl_registry"),
        1,
        "Without host wl_fixes, host wl_registry remains until socket disconnect."
    );
    assert_eq!(h.host.client_object_count(&host_client, "wl_fixes"), 0);
    if let Some(guard) = host_conn.prepare_read() {
        let _ = guard.read();
    }
    assert!(
        host_conn.protocol_error().is_none(),
        "Missing host wl_fixes must degrade gracefully with zero protocol errors."
    );
    drop(host_conn);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_dialog_v1_roundtrip_parent_modal_toggle_destroy_recreate_and_reconnect() {
    use wprs_protocol::serialization::xdg_shell::DialogHint;

    let mut h = E2eHarness::with_mock_host(
        "xdg-dialog-v1-roundtrip",
        ClientOptions::default(),
        MockHost::with_xdg_dialog(true),
    );
    assert_eq!(h.app.xdg_dialog_global_version(), Some(1));
    assert_eq!(
        h.host.state.xdg_dialog_bind_count, 1,
        "wprsc must bind host xdg_wm_dialog_v1 exactly once."
    );

    // 1. Create parent toplevel and map a frame.
    let parent = h
        .app
        .create_toplevel("Parent Window", "org.wprs.e2e.dialog.parent", None);
    let parent_xdg_id = parent.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "parent initial configure arrives", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == parent_xdg_id)
    });
    let parent_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == parent_xdg_id)
        .unwrap()
        .serial;
    let parent_frame = make_pattern_frame(160, 120, 41);
    let parent_buf = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &parent_frame);
    parent.xdg_surface.ack_configure(parent_serial);
    parent.xdg_surface.set_window_geometry(0, 0, 160, 120);
    parent.surface.attach(Some(&parent_buf.wl_buffer), 0, 0);
    parent.surface.damage_buffer(0, 0, 160, 120);
    parent.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "parent frame rendered on host", |h| {
        h.host.toplevel_count() == 1
            && h.host
                .toplevel_buffer(0)
                .is_some_and(|b| b.pixels == parent_frame)
    });
    assert_eq!(h.host.toplevel_dialog_hint(0), DialogHint::None);
    assert_eq!(h.host.state.xdg_dialog_created, 0);

    // 2. Create child modal dialog (pre-commit set_parent + get_xdg_dialog +
    //    set_modal) and verify host observes modal state before initial commit.
    let (child, dialog_1) = h.app.create_toplevel_dialog(
        "Confirm Dialog",
        "org.wprs.e2e.dialog.child",
        Some(&parent),
        true,
    );
    let child_xdg_id = child.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "child initial configure arrives", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == child_xdg_id)
    });
    let child_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == child_xdg_id)
        .unwrap()
        .serial;
    let child_frame = make_pattern_frame(120, 80, 43);
    let child_buf = h
        .app
        .create_shm_buffer(120, 80, wl_shm::Format::Argb8888, &child_frame);
    child.xdg_surface.ack_configure(child_serial);
    child.xdg_surface.set_window_geometry(0, 0, 120, 80);
    child.surface.attach(Some(&child_buf.wl_buffer), 0, 0);
    child.surface.damage_buffer(0, 0, 120, 80);
    child.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "child modal dialog rendered on host",
        |h| {
            h.host.toplevel_count() == 2
                && h.host
                    .toplevel_buffer(1)
                    .is_some_and(|b| b.pixels == child_frame)
                && h.host.toplevel_dialog_hint(1) == DialogHint::Modal
        },
    );
    assert_eq!(
        h.host.toplevel_parent_surface_id(1),
        Some(h.host.toplevel_surface_id(0))
    );
    assert!(
        h.host.toplevel_dialog_set_before_initial_commit(1),
        "Host must receive pre-commit xdg_dialog_v1 setup before initial wl_surface.commit()."
    );
    assert_eq!(h.host.state.xdg_dialog_created, 1);
    assert_eq!(h.host.state.xdg_dialog_destroyed, 0);

    // 3. Live `unset_modal` -> `set_modal` -> `destroy` -> re-create
    //    `xdg_dialog_v1` + `set_modal`, all without extra `wl_surface.commit()`.
    dialog_1.unset_modal();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host observes unset_modal", |h| {
        h.host.toplevel_dialog_hint(1) == DialogHint::Dialog
    });
    assert_eq!(h.host.state.xdg_dialog_destroyed, 0);

    dialog_1.set_modal();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host observes set_modal", |h| {
        h.host.toplevel_dialog_hint(1) == DialogHint::Modal
    });

    dialog_1.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes xdg_dialog_v1.destroy",
        |h| {
            h.host.toplevel_dialog_hint(1) == DialogHint::None
                && h.host.state.xdg_dialog_destroyed == 1
        },
    );

    let dialog_2 = h.app.get_xdg_dialog(&child);
    dialog_2.set_modal();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes recreated modal dialog",
        |h| {
            h.host.toplevel_dialog_hint(1) == DialogHint::Modal
                && h.host.state.xdg_dialog_created == 2
        },
    );
    assert_eq!(h.host.state.xdg_dialog_already_used_errors, 0);

    // 4. Destroying `xdg_wm_dialog_v1` on the remote app leaves live
    //    `xdg_dialog_v1` (`dialog_2`) operational.
    h.app.destroy_xdg_wm_dialog();
    dialog_2.unset_modal();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes unset_modal after remote xdg_wm_dialog_v1.destroy",
        |h| h.host.toplevel_dialog_hint(1) == DialogHint::Dialog,
    );

    // 5. Disconnect `wprsc` (verifying host observes clean `xdg_dialog_v1` and
    //    `xdg_wm_dialog_v1` RAII destruction before toplevel teardown), set
    //    modal while detached, then reconnect onto a fresh `MockHost` and
    //    verify full parent + modal dialog resync.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "old host observes xdg_dialog_v1 + xdg_wm_dialog_v1 RAII destroy",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.host.state.xdg_dialog_destroyed == 2
                && h.host.state.xdg_dialog_manager_destroyed == 1
        },
    );
    assert_eq!(h.host.state.xdg_dialog_destroyed_after_toplevel, 0);

    dialog_2.set_modal();
    h.roundtrip_app();

    h.reconnect_client_on_host(ClientOptions::default(), MockHost::with_xdg_dialog(true));
    assert_eq!(h.host.state.xdg_dialog_bind_count, 1);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives resynced parent and modal child dialog",
        |h| {
            h.host.toplevel_count() == 2
                && h.host.toplevel_buffer(0).is_some()
                && h.host.toplevel_buffer(1).is_some()
                && h.host.toplevel_dialog_hint(1) == DialogHint::Modal
        },
    );
    assert_eq!(h.host.toplevel_dialog_hint(0), DialogHint::None);
    assert_eq!(
        h.host.toplevel_parent_surface_id(1),
        Some(h.host.toplevel_surface_id(0))
    );
    assert!(h.host.toplevel_dialog_set_before_initial_commit(1));

    // Destroying the child toplevel on the remote app (while `dialog_2` still
    // exists) still destroys the host `xdg_dialog_v1` strictly before host
    // `xdg_toplevel.destroy`.
    child.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down child dialog cleanly",
        |h| h.host.toplevel_count() == 1,
    );
    assert_eq!(h.host.state.xdg_dialog_destroyed, 1);
    assert_eq!(h.host.state.xdg_dialog_destroyed_after_toplevel, 0);

    dialog_2.destroy();
    parent.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down parent cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
    assert!(h.app.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_dialog_v1_missing_host_global_degrades_gracefully() {
    use wprs_protocol::serialization::xdg_shell::DialogHint;

    let mut h = E2eHarness::with_mock_host(
        "xdg-dialog-v1-missing-host",
        ClientOptions::default(),
        MockHost::with_xdg_dialog(false),
    );
    assert_eq!(h.app.xdg_dialog_global_version(), Some(1));
    assert_eq!(h.host.state.xdg_dialog_bind_count, 0);

    let parent = h.app.create_toplevel(
        "No Dialog Host Parent",
        "org.wprs.e2e.dialog.missing.parent",
        None,
    );
    let (child, dialog_1) = h.app.create_toplevel_dialog(
        "No Dialog Host Child",
        "org.wprs.e2e.dialog.missing.child",
        Some(&parent),
        true,
    );
    let child_xdg_id = child.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "child initial configure arrives", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == child_xdg_id)
    });
    let child_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == child_xdg_id)
        .unwrap()
        .serial;
    let frame1 = make_pattern_frame(120, 80, 53);
    let buf1 = h
        .app
        .create_shm_buffer(120, 80, wl_shm::Format::Argb8888, &frame1);
    child.xdg_surface.ack_configure(child_serial);
    child.xdg_surface.set_window_geometry(0, 0, 120, 80);
    child.surface.attach(Some(&buf1.wl_buffer), 0, 0);
    child.surface.damage_buffer(0, 0, 120, 80);
    child.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "child frame rendered on host", |h| {
        h.host.toplevel_count() == 2
            && h.host
                .toplevel_buffer(1)
                .is_some_and(|b| b.pixels == frame1)
    });

    // Live modal transitions, destroy + re-create, and manager destroy all
    // succeed cleanly on `wprsd` with zero host dialog calls.
    dialog_1.unset_modal();
    dialog_1.set_modal();
    dialog_1.destroy();
    let dialog_2 = h.app.get_xdg_dialog(&child);
    dialog_2.set_modal();
    h.app.destroy_xdg_wm_dialog();
    h.roundtrip_app();

    let frame2 = make_pattern_frame(120, 80, 59);
    let buf2 = h
        .app
        .create_shm_buffer(120, 80, wl_shm::Format::Argb8888, &frame2);
    child.surface.attach(Some(&buf2.wl_buffer), 0, 0);
    child.surface.damage_buffer(0, 0, 120, 80);
    child.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "second child frame rendered on host",
        |h| {
            h.host
                .toplevel_buffer(1)
                .is_some_and(|b| b.pixels == frame2)
        },
    );
    assert_eq!(h.host.state.xdg_dialog_bind_count, 0);
    assert_eq!(h.host.state.xdg_dialog_created, 0);
    assert!(h.host.state.xdg_dialog_events.is_empty());
    assert_eq!(h.host.toplevel_dialog_hint(1), DialogHint::None);

    dialog_2.destroy();
    child.destroy();
    parent.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down windows cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
    assert!(h.app.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_ext_background_effect_v1_forwarding_subsurface_destroy_and_reconnect() {
    let mut h = E2eHarness::with_default_options("background-effect-forwarding");
    assert_eq!(
        h.app.state.background_effect_capabilities,
        vec![BackgroundEffectCapability::Blur.bits()],
        "wprsd must advertise Capability::Blur to remote apps on bind."
    );

    // 1. Map a toplevel with default empty blur: `MockHost` must see `None`
    //    without `wprsc` creating a host `ext_background_effect_surface_v1`.
    let frame1 = make_pattern_frame(256, 192, 83);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Background Effect Window",
        "org.wprs.e2e.background_effect",
        None,
        256,
        192,
        &frame1,
    );
    assert_eq!(h.host.toplevel_blur_region(0), None);
    assert!(
        !h.host.toplevel_has_background_effect_state(0),
        "Default blur must not create or touch ext_background_effect_surface_v1 on the host.",
    );

    // 2. Bufferless multi-rect add+subtract `set_blur_region` forwards exact
    //    region end-to-end without disturbing the attached buffer.
    let be_tl = h.app.get_background_effect_surface(&toplevel.surface);
    let r1 = h.app.create_region();
    r1.add(0, 0, 256, 192);
    r1.subtract(32, 24, 64, 48);
    be_tl.set_blur_region(Some(&r1));
    // Destroy temporary `wl_region` before commit to exercise copy semantics.
    r1.destroy();
    toplevel.surface.commit();
    h.app.flush();

    let expected_r1 = Region::from_rects(vec![
        (RectangleKind::Add, WireRectangle::new(0, 0, 256, 192)),
        (RectangleKind::Subtract, WireRectangle::new(32, 24, 64, 48)),
    ]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes multi-rect toplevel blur region",
        |h| h.host.toplevel_blur_region(0) == Some(expected_r1.clone()),
    );
    assert!(h.host.toplevel_has_background_effect_state(0));
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Toplevel buffer must remain intact.")
            .pixels,
        frame1,
    );

    // 3. Live update to a new blur region replaces it on the host.
    let r2 = h.app.create_region();
    r2.add(8, 12, 120, 80);
    be_tl.set_blur_region(Some(&r2));
    r2.destroy();
    toplevel.surface.commit();
    h.app.flush();

    let expected_r2 = Region::from_rects(vec![(
        RectangleKind::Add,
        WireRectangle::new(8, 12, 120, 80),
    )]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes updated toplevel blur region",
        |h| h.host.toplevel_blur_region(0) == Some(expected_r2.clone()),
    );

    // 4. Synchronized subsurface blur region waits for parent commit and then
    //    applies atomically on the host.
    let sub = h.app.create_subsurface(&toplevel.surface, 16, 20, true);
    let sub_pixels = make_pattern_frame(64, 48, 89);
    let sub_buf = h
        .app
        .create_shm_buffer(64, 48, wl_shm::Format::Argb8888, &sub_pixels);
    let be_sub = h.app.get_background_effect_surface(&sub.surface);
    let sub_r = h.app.create_region();
    sub_r.add(0, 0, 64, 48);
    be_sub.set_blur_region(Some(&sub_r));
    sub_r.destroy();
    sub.surface.attach(Some(&sub_buf.wl_buffer), 0, 0);
    sub.surface.damage_buffer(0, 0, 64, 48);
    sub.surface.commit();
    h.app.flush();

    for _ in 0..3 {
        h.roundtrip_app();
        h.pump_once();
    }
    assert_eq!(
        h.host.toplevel_z_order(0).len(),
        1,
        "Synchronized subsurface must not commit on host before parent commit.",
    );

    let expected_sub =
        Region::from_rects(vec![(RectangleKind::Add, WireRectangle::new(0, 0, 64, 48))]);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes synchronized subsurface with blur region",
        |h| {
            let parent_id = h.host.state.toplevels[0].wl_surface().id();
            h.host.toplevel_z_order(0).iter().any(|id| {
                *id != parent_id
                    && h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.blur_region == Some(expected_sub.clone()))
            })
        },
    );

    // 5. Disconnect and reconnect `wprsc` on a fresh `MockHost`: both toplevel
    //    and subsurface blur regions resync automatically.
    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd observes client disconnect", |h| {
        !h.server.state().serializer.other_end_connected()
    });
    h.roundtrip_app();

    h.reconnect_client_on_fresh_host(ClientOptions::default());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh host receives resynced toplevel and subsurface blur regions",
        |h| {
            if h.host.toplevel_count() != 1
                || h.host.toplevel_buffer(0).is_none()
                || h.host.toplevel_blur_region(0) != Some(expected_r2.clone())
            {
                return false;
            }
            let parent_id = h.host.state.toplevels[0].wl_surface().id();
            h.host.toplevel_z_order(0).iter().any(|id| {
                *id != parent_id
                    && h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.blur_region == Some(expected_sub.clone()))
            })
        },
    );

    // 6. Clear via `set_blur_region(None)`, re-apply, then clear via empty
    //    `wl_region`, re-apply, then clear via `destroy()` + re-create.
    be_tl.set_blur_region(None);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host clears toplevel blur region on set_blur_region(None)",
        |h| h.host.toplevel_blur_region(0).is_none(),
    );

    let r3 = h.app.create_region();
    r3.add(2, 4, 96, 64);
    be_tl.set_blur_region(Some(&r3));
    r3.destroy();
    toplevel.surface.commit();
    h.app.flush();
    let expected_r3 =
        Region::from_rects(vec![(RectangleKind::Add, WireRectangle::new(2, 4, 96, 64))]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host re-applies toplevel blur region after None",
        |h| h.host.toplevel_blur_region(0) == Some(expected_r3.clone()),
    );

    let empty = h.app.create_region();
    be_tl.set_blur_region(Some(&empty));
    empty.destroy();
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host clears toplevel blur region on empty wl_region",
        |h| h.host.toplevel_blur_region(0).is_none(),
    );

    let r4 = h.app.create_region();
    r4.add(10, 10, 80, 50);
    be_tl.set_blur_region(Some(&r4));
    r4.destroy();
    toplevel.surface.commit();
    h.app.flush();
    let expected_r4 = Region::from_rects(vec![(
        RectangleKind::Add,
        WireRectangle::new(10, 10, 80, 50),
    )]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host applies toplevel blur region before destroy",
        |h| h.host.toplevel_blur_region(0) == Some(expected_r4.clone()),
    );

    be_tl.destroy();
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host clears toplevel blur region on destroy + commit",
        |h| h.host.toplevel_blur_region(0).is_none(),
    );

    let be_tl_2 = h.app.get_background_effect_surface(&toplevel.surface);
    let r5 = h.app.create_region();
    r5.add(16, 16, 100, 100);
    be_tl_2.set_blur_region(Some(&r5));
    r5.destroy();
    toplevel.surface.commit();
    h.app.flush();
    let expected_r5 = Region::from_rects(vec![(
        RectangleKind::Add,
        WireRectangle::new(16, 16, 100, 100),
    )]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host applies blur region on recreated ext_background_effect_surface_v1",
        |h| h.host.toplevel_blur_region(0) == Some(expected_r5.clone()),
    );

    be_sub.destroy();
    sub.subsurface.destroy();
    sub.surface.destroy();
    be_tl_2.destroy();
    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();
    assert!(h.app.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_ext_background_effect_v1_degrades_gracefully_without_host_global_or_blur_capability() {
    let cases = [
        (
            "background-effect-no-host-global",
            MockHost::with_background_effect(false),
        ),
        (
            "background-effect-empty-host-caps",
            MockHost::with_background_effect_capabilities(BackgroundEffectCapability::empty()),
        ),
    ];

    for (tag, host) in cases {
        let mut h = E2eHarness::with_mock_host(tag, ClientOptions::default(), host);
        assert!(
            !fresh_registry_contains(&mut h, "ext_background_effect_manager_v1"),
            "Fresh registry must not see ext_background_effect_manager_v1 without host blur ({tag}).",
        );

        let frame1 = make_pattern_frame(256, 192, 91);
        let (toplevel, _buf1) = map_initial_toplevel(
            &mut h,
            "No Host Blur Window",
            "org.wprs.e2e.background_effect.noop",
            None,
            256,
            192,
            &frame1,
        );
        assert_eq!(
            h.host
                .toplevel_buffer(0)
                .expect("Initial buffer missing.")
                .pixels,
            frame1,
        );

        let be_tl = h.app.get_background_effect_surface(&toplevel.surface);
        let region = h.app.create_region();
        region.add(0, 0, 256, 192);
        be_tl.set_blur_region(Some(&region));
        region.destroy();
        toplevel.surface.commit();
        h.app.flush();
        h.roundtrip_app();

        let frame2 = make_pattern_frame(256, 192, 97);
        let _buf2 =
            commit_toplevel_frame(&mut h, &toplevel, 256, 192, (0, 0, 256, 192), &frame2, 2);
        assert_eq!(
            h.host
                .toplevel_buffer(0)
                .expect("Second buffer missing.")
                .pixels,
            frame2,
        );
        assert_eq!(h.host.toplevel_blur_region(0), None);
        assert!(
            !h.host.toplevel_has_background_effect_state(0),
            "Host without ext_background_effect_manager_v1 or Capability::Blur must not receive get_background_effect ({tag}).",
        );

        be_tl.destroy();
        toplevel.destroy();
        h.app.flush();
        h.pump_until(DEFAULT_TIMEOUT, "host tears down window cleanly", |h| {
            h.host.toplevel_count() == 0
        });
        h.roundtrip_app();
        assert!(h.app.protocol_error().is_none());
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_foreign_v2_cross_client_parenting_live_clear_and_reconnect() {
    let mut h = E2eHarness::with_default_options("xdg-foreign-v2-cross-client");
    let importer_idx = h.add_extra_remote_app();

    assert_eq!(h.app.xdg_exporter_global_version(), Some(1));
    assert_eq!(h.app.xdg_importer_global_version(), Some(1));
    assert_eq!(
        h.extra_apps[importer_idx].xdg_exporter_global_version(),
        Some(1)
    );
    assert_eq!(
        h.extra_apps[importer_idx].xdg_importer_global_version(),
        Some(1)
    );

    // Helper to find a host toplevel index by app_id (independent of arrival order).
    let find_host_idx = |h: &E2eHarness, app_id: &str| -> Option<usize> {
        (0..h.host.toplevel_count())
            .find(|&idx| h.host.toplevel_app_id(idx).as_deref() == Some(app_id))
    };

    // 1. Create and map Client B's child toplevel `C_live` FIRST (deliberately
    //    before Client A creates parent `P`, so creation order is reversed).
    let c_live = h.extra_apps[importer_idx].create_toplevel(
        "Foreign Live Child",
        "org.wprs.e2e.foreign.child_live",
        None,
    );
    let c_live_xdg_id = c_live.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "C_live initial configure arrives", |h| {
        h.extra_apps[importer_idx]
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == c_live_xdg_id)
    });
    let c_live_serial = h.extra_apps[importer_idx]
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == c_live_xdg_id)
        .unwrap()
        .serial;
    let c_live_frame = make_pattern_frame(120, 80, 51);
    let c_live_buf = h.extra_apps[importer_idx].create_shm_buffer(
        120,
        80,
        wl_shm::Format::Argb8888,
        &c_live_frame,
    );
    c_live.xdg_surface.ack_configure(c_live_serial);
    c_live.xdg_surface.set_window_geometry(0, 0, 120, 80);
    c_live.surface.attach(Some(&c_live_buf.wl_buffer), 0, 0);
    c_live.surface.damage_buffer(0, 0, 120, 80);
    c_live.surface.commit();
    h.extra_apps[importer_idx].flush();
    h.pump_until(DEFAULT_TIMEOUT, "C_live rendered on host", |h| {
        find_host_idx(h, "org.wprs.e2e.foreign.child_live")
            .and_then(|idx| h.host.toplevel_buffer(idx))
            .is_some_and(|b| b.pixels == c_live_frame)
    });

    // 2. Create and map Client A's parent toplevel `P` SECOND, then export it.
    let parent_frame = make_pattern_frame(160, 120, 53);
    let (parent, _parent_buf) = map_initial_toplevel(
        &mut h,
        "Foreign Parent",
        "org.wprs.e2e.foreign.parent",
        None,
        160,
        120,
        &parent_frame,
    );

    let exported = h.app.export_toplevel(&parent.surface);
    let exported_id = exported.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "exported handle delivered to Client A",
        |h| {
            h.app
                .state
                .exported_handles
                .iter()
                .any(|(id, _)| *id == exported_id)
        },
    );
    let handle = h
        .app
        .state
        .exported_handles
        .iter()
        .find_map(|(id, handle)| (*id == exported_id).then(|| handle.clone()))
        .expect("Exported handle must be present.");
    assert!(!handle.is_empty());

    // 3. Client B imports `handle`, sets parent on already-mapped `C_live`
    //    WITHOUT committing `C_live`, AND creates pre-commit child `C_pre`
    //    parented to the same imported handle.
    let imported = h.extra_apps[importer_idx].import_toplevel(handle.clone());
    let imported_id = imported.id();
    imported.set_parent_of(&c_live.surface);
    h.extra_apps[importer_idx].flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost observes live cross-client set_parent on C_live",
        |h| {
            let Some(p_idx) = find_host_idx(h, "org.wprs.e2e.foreign.parent") else {
                return false;
            };
            let Some(c_idx) = find_host_idx(h, "org.wprs.e2e.foreign.child_live") else {
                return false;
            };
            h.host.toplevel_parent_surface_id(c_idx) == Some(h.host.toplevel_surface_id(p_idx))
        },
    );

    let c_pre = h.extra_apps[importer_idx].create_toplevel_with_foreign_parent(
        "Foreign Pre-Commit Child",
        "org.wprs.e2e.foreign.child_pre",
        &imported,
    );
    let c_pre_xdg_id = c_pre.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "C_pre initial configure arrives", |h| {
        h.extra_apps[importer_idx]
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == c_pre_xdg_id)
    });
    let c_pre_serial = h.extra_apps[importer_idx]
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == c_pre_xdg_id)
        .unwrap()
        .serial;
    let c_pre_frame = make_pattern_frame(100, 64, 59);
    let c_pre_buf = h.extra_apps[importer_idx].create_shm_buffer(
        100,
        64,
        wl_shm::Format::Argb8888,
        &c_pre_frame,
    );
    c_pre.xdg_surface.ack_configure(c_pre_serial);
    c_pre.xdg_surface.set_window_geometry(0, 0, 100, 64);
    c_pre.surface.attach(Some(&c_pre_buf.wl_buffer), 0, 0);
    c_pre.surface.damage_buffer(0, 0, 100, 64);
    c_pre.surface.commit();
    h.extra_apps[importer_idx].flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost observes C_pre mapped with cross-client parent P",
        |h| {
            let Some(p_idx) = find_host_idx(h, "org.wprs.e2e.foreign.parent") else {
                return false;
            };
            let Some(c_idx) = find_host_idx(h, "org.wprs.e2e.foreign.child_pre") else {
                return false;
            };
            h.host
                .toplevel_buffer(c_idx)
                .is_some_and(|b| b.pixels == c_pre_frame)
                && h.host.toplevel_parent_surface_id(c_idx)
                    == Some(h.host.toplevel_surface_id(p_idx))
        },
    );

    // 4. Detach and reconnect `wprsc` on a fresh MockHost: both `C_live`
    //    (created before `P`) and `C_pre` must deterministically restore
    //    `set_parent(Some(P_host))`.
    h.disconnect_client();
    h.reconnect_client_on_fresh_host(ClientOptions::default());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "Reconnect restores cross-client parent for both C_live and C_pre",
        |h| {
            let Some(p_idx) = find_host_idx(h, "org.wprs.e2e.foreign.parent") else {
                return false;
            };
            let Some(cl_idx) = find_host_idx(h, "org.wprs.e2e.foreign.child_live") else {
                return false;
            };
            let Some(cp_idx) = find_host_idx(h, "org.wprs.e2e.foreign.child_pre") else {
                return false;
            };
            let parent_sid = h.host.toplevel_surface_id(p_idx);
            h.host.toplevel_parent_surface_id(cl_idx).as_ref() == Some(&parent_sid)
                && h.host.toplevel_parent_surface_id(cp_idx).as_ref() == Some(&parent_sid)
        },
    );

    // 5. Revoking export on Client A sends `zxdg_imported_v2.destroyed` to
    //    Client B and clears `parent` on BOTH `C_live` and `C_pre` on MockHost.
    exported.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "Export revocation delivers destroyed and clears both children on host",
        |h| {
            let Some(cl_idx) = find_host_idx(h, "org.wprs.e2e.foreign.child_live") else {
                return false;
            };
            let Some(cp_idx) = find_host_idx(h, "org.wprs.e2e.foreign.child_pre") else {
                return false;
            };
            h.extra_apps[importer_idx]
                .state
                .imported_destroyed
                .contains(&imported_id)
                && h.host.toplevel_parent_surface_id(cl_idx).is_none()
                && h.host.toplevel_parent_surface_id(cp_idx).is_none()
        },
    );

    // 6. Importing the revoked handle immediately delivers `destroyed`.
    let late_import = h.extra_apps[importer_idx].import_toplevel(handle);
    let late_id = late_import.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "Importing revoked handle receives destroyed",
        |h| {
            h.extra_apps[importer_idx]
                .state
                .imported_destroyed
                .contains(&late_id)
        },
    );

    late_import.destroy();
    imported.destroy();
    c_pre.destroy();
    c_live.destroy();
    parent.destroy();
    h.extra_apps[importer_idx].flush();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "all foreign test windows torn down", |h| {
        h.host.toplevel_count() == 0
    });
    assert!(h.app.protocol_error().is_none());
    assert!(h.extra_apps[importer_idx].protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_foreign_v2_importer_destroy_and_abrupt_exporter_disconnect_clear_host_parent() {
    let mut h = E2eHarness::with_default_options("xdg-foreign-v2-teardown");
    let exporter_idx = h.add_extra_remote_app();

    let find_host_idx = |h: &E2eHarness, app_id: &str| -> Option<usize> {
        (0..h.host.toplevel_count())
            .find(|&idx| h.host.toplevel_app_id(idx).as_deref() == Some(app_id))
    };

    // Exporter (extra_apps[0]) creates and maps parent P.
    let p = h.extra_apps[exporter_idx].create_toplevel(
        "Disconnecting Parent",
        "org.wprs.e2e.foreign.dc_parent",
        None,
    );
    let p_xdg_id = p.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "P initial configure arrives", |h| {
        h.extra_apps[exporter_idx]
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == p_xdg_id)
    });
    let p_serial = h.extra_apps[exporter_idx]
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == p_xdg_id)
        .unwrap()
        .serial;
    let p_frame = make_pattern_frame(140, 100, 61);
    let p_buf =
        h.extra_apps[exporter_idx].create_shm_buffer(140, 100, wl_shm::Format::Argb8888, &p_frame);
    p.xdg_surface.ack_configure(p_serial);
    p.xdg_surface.set_window_geometry(0, 0, 140, 100);
    p.surface.attach(Some(&p_buf.wl_buffer), 0, 0);
    p.surface.damage_buffer(0, 0, 140, 100);
    p.surface.commit();
    h.extra_apps[exporter_idx].flush();
    h.pump_until(DEFAULT_TIMEOUT, "P rendered on host", |h| {
        find_host_idx(h, "org.wprs.e2e.foreign.dc_parent")
            .and_then(|idx| h.host.toplevel_buffer(idx))
            .is_some_and(|b| b.pixels == p_frame)
    });

    let exported = h.extra_apps[exporter_idx].export_toplevel(&p.surface);
    let exported_id = exported.id();
    h.pump_until(DEFAULT_TIMEOUT, "handle arrives on exporter", |h| {
        h.extra_apps[exporter_idx]
            .state
            .exported_handles
            .iter()
            .any(|(id, _)| *id == exported_id)
    });
    let handle = h.extra_apps[exporter_idx]
        .state
        .exported_handles
        .iter()
        .find_map(|(id, handle)| (*id == exported_id).then(|| handle.clone()))
        .unwrap();

    // Importer (`h.app`) creates two children C1 and C2 and imports the handle
    // twice (`imp1` -> `C1`, `imp2` -> `C2`).
    let c1_frame = make_pattern_frame(100, 80, 67);
    let (c1, _c1_buf) = map_initial_toplevel(
        &mut h,
        "Child 1",
        "org.wprs.e2e.foreign.dc_c1",
        None,
        100,
        80,
        &c1_frame,
    );
    let c2_frame = make_pattern_frame(100, 80, 71);
    let (c2, _c2_buf) = map_initial_toplevel(
        &mut h,
        "Child 2",
        "org.wprs.e2e.foreign.dc_c2",
        None,
        100,
        80,
        &c2_frame,
    );

    let imp1 = h.app.import_toplevel(handle.clone());
    let imp2 = h.app.import_toplevel(handle);
    let imp2_id = imp2.id();
    imp1.set_parent_of(&c1.surface);
    imp2.set_parent_of(&c2.surface);
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost observes both C1 and C2 parented to P",
        |h| {
            let Some(p_idx) = find_host_idx(h, "org.wprs.e2e.foreign.dc_parent") else {
                return false;
            };
            let Some(c1_idx) = find_host_idx(h, "org.wprs.e2e.foreign.dc_c1") else {
                return false;
            };
            let Some(c2_idx) = find_host_idx(h, "org.wprs.e2e.foreign.dc_c2") else {
                return false;
            };
            let p_sid = h.host.toplevel_surface_id(p_idx);
            h.host.toplevel_parent_surface_id(c1_idx).as_ref() == Some(&p_sid)
                && h.host.toplevel_parent_surface_id(c2_idx).as_ref() == Some(&p_sid)
        },
    );

    // 1. Destroying `imp1` clears ONLY `C1`'s parent on MockHost while `C2`
    //    stays parented to `P`.
    imp1.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "Destroying imp1 clears C1 parent while leaving C2 parented",
        |h| {
            let Some(p_idx) = find_host_idx(h, "org.wprs.e2e.foreign.dc_parent") else {
                return false;
            };
            let Some(c1_idx) = find_host_idx(h, "org.wprs.e2e.foreign.dc_c1") else {
                return false;
            };
            let Some(c2_idx) = find_host_idx(h, "org.wprs.e2e.foreign.dc_c2") else {
                return false;
            };
            h.host.toplevel_parent_surface_id(c1_idx).is_none()
                && h.host.toplevel_parent_surface_id(c2_idx)
                    == Some(h.host.toplevel_surface_id(p_idx))
        },
    );

    // 2. Abruptly disconnect exporter client: `imp2` receives `destroyed`,
    //    `P` is removed on MockHost, and `C2`'s parent clears to `None`.
    drop(exported);
    drop(p);
    drop(p_buf);
    h.extra_apps.remove(exporter_idx);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "Abrupt exporter disconnect notifies imp2, removes P, and clears C2 parent",
        |h| {
            let Some(c2_idx) = find_host_idx(h, "org.wprs.e2e.foreign.dc_c2") else {
                return false;
            };
            find_host_idx(h, "org.wprs.e2e.foreign.dc_parent").is_none()
                && h.app.state.imported_destroyed.contains(&imp2_id)
                && h.host.toplevel_parent_surface_id(c2_idx).is_none()
        },
    );

    imp2.destroy();
    c2.destroy();
    c1.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "remaining windows torn down", |h| {
        h.host.toplevel_count() == 0
    });
    assert!(h.app.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_toplevel_drag_v1_tab_tear_pre_commit_live_reattach_and_existing_window_drag() {
    const BTN_LEFT: u32 = 0x110;
    const MIME_TAB: &str = "application/x-wprs-tab";

    let mut h = E2eHarness::with_mock_host(
        "xdg-toplevel-drag-v1",
        ClientOptions::default(),
        MockHost::with_xdg_toplevel_drag(true),
    );
    assert_eq!(h.app.xdg_toplevel_drag_global_version(), Some(1));
    assert_eq!(h.host.state.xdg_toplevel_drag_bind_count, 1);

    let find_host_idx = |h: &E2eHarness, app_id: &str| -> Option<usize> {
        (0..h.host.toplevel_count())
            .find(|&idx| h.host.toplevel_app_id(idx).as_deref() == Some(app_id))
    };

    // Map the origin browser window.
    let origin_frame = make_pattern_frame(200, 140, 83);
    let (origin, _origin_buf) = map_initial_toplevel(
        &mut h,
        "Origin Browser",
        "org.wprs.e2e.toplevel_drag.origin",
        None,
        200,
        140,
        &origin_frame,
    );
    let origin_idx = find_host_idx(&h, "org.wprs.e2e.toplevel_drag.origin")
        .expect("Origin toplevel must exist on host.");
    let origin_host_surface = h.host.toplevel_surface(origin_idx);
    let origin_host_surface_id = h.host.toplevel_surface_id(origin_idx);

    // 1. Flow A (Chrome-style tab tearing): press BTN_LEFT, create data_source
    //    + xdg_toplevel_drag_v1 before start_drag, create an uncommitted tear
    //    toplevel, attach it BEFORE its initial wl_surface.commit(), commit it,
    //    map it, unmap it, re-attach it live, and finish with a validated drop.
    h.host.pointer_motion(&origin_host_surface, 60.0, 40.0);
    h.host.pointer_button(BTN_LEFT, true);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives initial BTN_LEFT press",
        |h| {
            h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Button {
                        button: BTN_LEFT,
                        pressed: true,
                        ..
                    }
                )
            })
        },
    );
    let serial1 = h
        .app
        .state
        .pointer_events
        .iter()
        .rev()
        .find_map(|ev| match ev {
            AppPointerEvent::Button {
                serial,
                button: BTN_LEFT,
                pressed: true,
            } => Some(*serial),
            _ => None,
        })
        .expect("BTN_LEFT press serial missing.");

    let source1 = h
        .app
        .create_dnd_source(&[MIME_TAB], ClientDndAction::Move, b"tab-1".to_vec());
    let source1_id = source1.id();
    let drag1 = h.app.get_xdg_toplevel_drag(&source1);
    h.app.start_drag(&source1, &origin, serial1);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host starts drag1 and creates xdg_toplevel_drag_v1",
        |h| {
            h.host.state.client_dnd_started_count == 1
                && h.host.state.xdg_toplevel_drag_created == 1
        },
    );
    assert!(h.host.state.xdg_toplevel_drag_attaches.is_empty());

    // Create uncommitted torn-tab toplevel and attach BEFORE its initial commit.
    let tear = h
        .app
        .create_uncommitted_toplevel("Torn Tab", "org.wprs.e2e.toplevel_drag.tear");
    let tear_xdg_id = tear.xdg_surface.id();
    drag1.attach(&tear.xdg_toplevel, -45, -16);
    h.app.flush();
    h.roundtrip_app();
    assert!(
        h.host.state.xdg_toplevel_drag_attaches.is_empty(),
        "Pre-commit attach must wait for tear toplevel's initial wl_surface.commit().",
    );

    // Initial bufferless commit flushes attach strictly before initial host commit.
    tear.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives pre-commit attach and tear receives initial configure",
        |h| {
            h.host.state.xdg_toplevel_drag_attaches.len() == 1
                && h.app
                    .state
                    .toplevel_configures
                    .iter()
                    .any(|cfg| cfg.xdg_surface_id == tear_xdg_id)
        },
    );
    let tear_idx = find_host_idx(&h, "org.wprs.e2e.toplevel_drag.tear")
        .expect("Tear toplevel must exist on host.");
    let tear_host_surface_id = h.host.toplevel_surface_id(tear_idx);
    assert_eq!(h.host.state.xdg_toplevel_drag_attaches.len(), 1);
    let rec0 = &h.host.state.xdg_toplevel_drag_attaches[0];
    assert_eq!(rec0.surface_id, tear_host_surface_id);
    assert_eq!((rec0.x_offset, rec0.y_offset), (-45, -16));
    assert!(
        rec0.before_initial_commit,
        "Pre-commit tab-tear attach must arrive on host before the initial wl_surface.commit().",
    );
    assert!(!rec0.before_start_drag);

    // Map `tear` with pixels.
    let tear_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == tear_xdg_id)
        .expect("Tear configure missing.")
        .serial;
    let tear_frame = make_pattern_frame(160, 100, 89);
    let tear_buf = h
        .app
        .create_shm_buffer(160, 100, wl_shm::Format::Argb8888, &tear_frame);
    tear.xdg_surface.ack_configure(tear_serial);
    tear.xdg_surface.set_window_geometry(0, 0, 160, 100);
    tear.surface.attach(Some(&tear_buf.wl_buffer), 0, 0);
    tear.surface.damage_buffer(0, 0, 160, 100);
    tear.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "tear frame rendered on host", |h| {
        find_host_idx(h, "org.wprs.e2e.toplevel_drag.tear")
            .and_then(|idx| h.host.toplevel_buffer(idx))
            .is_some_and(|b| b.pixels == tear_frame)
    });

    // Unmap `tear` (auto-detaches) and re-attach it live with a new offset.
    tear.surface.attach(None, 0, 0);
    tear.surface.commit();
    drag1.attach(&tear.xdg_toplevel, 14, 22);
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives live re-attach after tear unmap",
        |h| h.host.state.xdg_toplevel_drag_attaches.len() == 2,
    );
    let rec1 = &h.host.state.xdg_toplevel_drag_attaches[1];
    assert_eq!(rec1.surface_id, tear_host_surface_id);
    assert_eq!((rec1.x_offset, rec1.y_offset), (14, 22));
    assert!(!rec1.before_initial_commit);
    assert!(!rec1.before_start_drag);

    // Move pointer over `origin`, accept the DnD offer, and drop -> validated
    // drop delivers `dnd_drop_performed`, app destroys `drag1` cleanly, then
    // finishes the offer -> `dnd_finished`.
    h.host.pointer_motion(&origin_host_surface, 70.0, 50.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives DnD enter on origin",
        |h| {
            h.app
                .state
                .dnd_events
                .iter()
                .any(|ev| matches!(ev, AppDndEvent::Enter { .. }))
        },
    );
    let enter_serial = h
        .app
        .state
        .dnd_events
        .iter()
        .rev()
        .find_map(|ev| match ev {
            AppDndEvent::Enter { serial, .. } => Some(*serial),
            _ => None,
        })
        .expect("DnD enter serial missing.");
    h.app
        .accept_dnd_offer(enter_serial, MIME_TAB, ClientDndAction::Move);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "DnD Move action negotiated before drop",
        |h| {
            h.app
                .state
                .dnd_events
                .iter()
                .any(|ev| matches!(ev, AppDndEvent::Action(ClientDndAction::Move)))
        },
    );
    h.host.dnd_drop();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "source1 receives dnd_drop_performed and host drops xdg_toplevel_drag_v1",
        |h| {
            h.app.state.data_source_drop_performed.contains(&source1_id)
                && h.host.state.xdg_toplevel_drag_destroyed == 1
        },
    );
    drag1.destroy();
    h.app.finish_dnd_offer();
    h.pump_until(DEFAULT_TIMEOUT, "source1 receives dnd_finished", |h| {
        h.app.state.data_source_finished.contains(&source1_id)
    });
    source1.destroy();
    h.app.flush();
    h.roundtrip_app();

    // 2. Flow B (existing window drag): attach already-mapped `origin` BEFORE
    //    `start_drag`, then cancel the drag (drop with no target).
    let prev_btn_count = h.app.state.pointer_events.len();
    h.host.pointer_motion(&origin_host_surface, 80.0, 45.0);
    h.host.pointer_button(BTN_LEFT, true);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives second BTN_LEFT press",
        |h| {
            h.app.state.pointer_events[prev_btn_count..]
                .iter()
                .any(|ev| {
                    matches!(
                        ev,
                        AppPointerEvent::Button {
                            button: BTN_LEFT,
                            pressed: true,
                            ..
                        }
                    )
                })
        },
    );
    let serial2 = h.app.state.pointer_events[prev_btn_count..]
        .iter()
        .rev()
        .find_map(|ev| match ev {
            AppPointerEvent::Button {
                serial,
                button: BTN_LEFT,
                pressed: true,
            } => Some(*serial),
            _ => None,
        })
        .expect("Second BTN_LEFT press serial missing.");

    let source2 = h
        .app
        .create_dnd_source(&[MIME_TAB], ClientDndAction::Move, b"win-drag".to_vec());
    let source2_id = source2.id();
    let drag2 = h.app.get_xdg_toplevel_drag(&source2);
    drag2.attach(&origin.xdg_toplevel, -12, -8);
    h.app.start_drag(&source2, &origin, serial2);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives pre-start_drag attach for existing origin window",
        |h| {
            h.host.state.client_dnd_started_count == 2
                && h.host.state.xdg_toplevel_drag_created == 2
                && h.host.state.xdg_toplevel_drag_attaches.len() == 3
        },
    );
    let rec2 = &h.host.state.xdg_toplevel_drag_attaches[2];
    assert_eq!(rec2.surface_id, origin_host_surface_id);
    assert_eq!((rec2.x_offset, rec2.y_offset), (-12, -8));
    assert!(!rec2.before_initial_commit);
    assert!(
        rec2.before_start_drag,
        "Existing-window attach issued before start_drag must reach host before wl_data_device.start_drag.",
    );

    // Move pointer off surfaces and release -> cancelled.
    h.host.pointer_leave();
    h.host.dnd_drop();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "source2 receives cancelled and host destroys drag2",
        |h| {
            h.app.state.data_source_cancelled.contains(&source2_id)
                && h.host.state.xdg_toplevel_drag_destroyed == 2
        },
    );
    drag2.destroy();
    source2.destroy();
    tear.destroy();
    origin.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "toplevel drag windows torn down", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();

    // Disconnect `wprsc` and verify clean RAII manager teardown and zero errors.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes xdg_toplevel_drag_manager_v1.destroy",
        |h| h.host.state.xdg_toplevel_drag_manager_destroyed == 1,
    );
    assert_eq!(h.host.state.xdg_toplevel_drag_invalid_source_errors, 0);
    assert_eq!(h.host.state.xdg_toplevel_drag_toplevel_attached_errors, 0);
    assert_eq!(h.host.state.xdg_toplevel_drag_ongoing_drag_errors, 0);
    assert!(h.app.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_toplevel_drag_v1_missing_host_global_degrades_gracefully() {
    const BTN_LEFT: u32 = 0x110;
    const MIME_TAB: &str = "application/x-wprs-tab";

    let mut h = E2eHarness::with_mock_host(
        "xdg-toplevel-drag-missing-host",
        ClientOptions::default(),
        MockHost::with_xdg_toplevel_drag(false),
    );
    assert_eq!(h.host.state.xdg_toplevel_drag_bind_count, 0);
    assert!(
        !fresh_registry_contains(&mut h, "xdg_toplevel_drag_manager_v1"),
        "Fresh registry must not see xdg_toplevel_drag_manager_v1 when host omits it.",
    );

    let origin_frame = make_pattern_frame(160, 120, 97);
    let (origin, _origin_buf) = map_initial_toplevel(
        &mut h,
        "Origin Without Host Drag",
        "org.wprs.e2e.toplevel_drag.no_host.origin",
        None,
        160,
        120,
        &origin_frame,
    );
    let origin_host_surface = h.host.toplevel_surface(0);

    h.host.pointer_motion(&origin_host_surface, 40.0, 30.0);
    h.host.pointer_button(BTN_LEFT, true);
    h.pump_until(DEFAULT_TIMEOUT, "remote app receives BTN_LEFT press", |h| {
        h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::Button {
                    button: BTN_LEFT,
                    pressed: true,
                    ..
                }
            )
        })
    });
    let serial = h
        .app
        .state
        .pointer_events
        .iter()
        .rev()
        .find_map(|ev| match ev {
            AppPointerEvent::Button {
                serial,
                button: BTN_LEFT,
                pressed: true,
            } => Some(*serial),
            _ => None,
        })
        .expect("BTN_LEFT press serial missing.");

    let source = h
        .app
        .create_dnd_source(&[MIME_TAB], ClientDndAction::Move, b"fallback".to_vec());
    let source_id = source.id();
    let drag = h.app.get_xdg_toplevel_drag(&source);
    h.app.start_drag(&source, &origin, serial);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "normal DnD starts on host without xdg_toplevel_drag_v1",
        |h| h.host.state.client_dnd_started_count == 1,
    );

    // Pre-commit attach + commit must not fail when host lacks the global.
    let tear = h
        .app
        .create_uncommitted_toplevel("Fallback Tear", "org.wprs.e2e.toplevel_drag.no_host.tear");
    let tear_xdg_id = tear.xdg_surface.id();
    drag.attach(&tear.xdg_toplevel, -20, -10);
    tear.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "tear toplevel still receives configure on host without xdg_toplevel_drag_v1",
        |h| {
            h.host.toplevel_count() == 2
                && h.app
                    .state
                    .toplevel_configures
                    .iter()
                    .any(|cfg| cfg.xdg_surface_id == tear_xdg_id)
        },
    );

    h.host.pointer_leave();
    h.host.dnd_drop();
    h.pump_until(DEFAULT_TIMEOUT, "fallback drag cancelled cleanly", |h| {
        h.app.state.data_source_cancelled.contains(&source_id)
    });

    drag.destroy();
    source.destroy();
    tear.destroy();
    origin.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "fallback test windows torn down", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();

    assert_eq!(h.host.state.xdg_toplevel_drag_created, 0);
    assert!(h.host.state.xdg_toplevel_drag_attaches.is_empty());
    assert!(h.app.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_occluded_suspended_pauses_encode_and_flushes_fresh_frame_on_resume() {
    let mut h = E2eHarness::with_default_options("occluded-suspended");

    let frame1_pixels = make_pattern_frame(320, 240, 11);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Suspended Window",
        "org.wprs.e2e.suspended",
        None,
        320,
        240,
        &frame1_pixels,
    );
    let xdg_id = toplevel.xdg_surface.id();
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Frame 1 buffer missing on host.")
            .pixels,
        frame1_pixels,
    );
    assert_eq!(h.server.state().paused_surface_count(), 0);

    // 1. Mock host marks the toplevel `State::Suspended` (`xdg-shell` v6).
    let configures_before = h.app.state.toplevel_configures.len();
    h.host
        .send_toplevel_configure(0, Some((320, 240)), &[host_xdg_toplevel::State::Suspended]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives State::Suspended and wprsd pauses surface",
        |h| {
            h.server.state().paused_surface_count() == 1
                && h.app.state.toplevel_configures[configures_before..]
                    .iter()
                    .any(|cfg| {
                        cfg.xdg_surface_id == xdg_id
                            && cfg.states.contains(&client_xdg_toplevel::State::Suspended)
                    })
        },
    );

    // 2. While paused, the remote app commits Frame 2 and Frame 3 with disjoint
    //    partial damage rects and `wl_surface.frame` callbacks (modeling a
    //    non-frame-paced client such as XWayland).
    let mut frame2_pixels = frame1_pixels.clone();
    patch_ui_rect(
        &mut frame2_pixels,
        320,
        16,
        20,
        64,
        48,
        [0x10, 0xE0, 0x20, 0xFF],
        [0xF0, 0x10, 0x30, 0xFF],
    );
    let buf2 = h
        .app
        .create_shm_buffer(320, 240, wl_shm::Format::Argb8888, &frame2_pixels);
    let frame_cb2 = h.app.request_frame(&toplevel.surface);
    toplevel.surface.attach(Some(&buf2.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(16, 20, 64, 48);
    toplevel.surface.commit();
    h.app.flush();
    h.roundtrip_app();

    let mut frame3_pixels = frame2_pixels.clone();
    patch_ui_rect(
        &mut frame3_pixels,
        320,
        180,
        140,
        80,
        60,
        [0xE0, 0x40, 0x10, 0xFF],
        [0x20, 0x30, 0xF0, 0xFF],
    );
    let buf3 = h
        .app
        .create_shm_buffer(320, 240, wl_shm::Format::Argb8888, &frame3_pixels);
    let frame_cb3 = h.app.request_frame(&toplevel.surface);
    toplevel.surface.attach(Some(&buf3.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(180, 140, 80, 60);
    toplevel.surface.commit();
    h.app.flush();
    h.roundtrip_app();

    // Advance past `wprsd`'s 16 ms `frame_interval` and pump to confirm zero
    // frames reach `MockHost` and both app `wl_surface.frame` callbacks stay withheld.
    thread::sleep(Duration::from_millis(25));
    for _ in 0..8 {
        h.pump_once();
    }
    h.roundtrip_app();

    assert!(
        !frame_cb2.load(Ordering::Acquire),
        "App frame callback #2 must remain withheld while suspended.",
    );
    assert!(
        !frame_cb3.load(Ordering::Acquire),
        "App frame callback #3 must remain withheld while suspended.",
    );
    let host_snap_while_paused = h
        .host
        .toplevel_buffer(0)
        .expect("Host should still retain Frame 1 while paused.");
    assert_eq!(
        host_snap_while_paused.commit_count, 1,
        "Zero new buffer commits may reach MockHost while suspended.",
    );
    assert_eq!(host_snap_while_paused.pixels, frame1_pixels);

    // 3. Mock host clears `State::Suspended`: remote app receives the un-suspended
    //    configure, both held frame callbacks fire, and `wprsd` immediately flushes
    //    Frame 3 (skipping Frame 2) with exact bit-for-bit pixels.
    let configures_before_resume = h.app.state.toplevel_configures.len();
    h.host
        .send_toplevel_configure(0, Some((320, 240)), &[host_xdg_toplevel::State::Activated]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "resume clears Suspended, fires held frame callbacks, and flushes Frame 3",
        |h| {
            let saw_unsuspended = h.app.state.toplevel_configures[configures_before_resume..]
                .iter()
                .any(|cfg| {
                    cfg.xdg_surface_id == xdg_id
                        && cfg.states.contains(&client_xdg_toplevel::State::Activated)
                        && !cfg.states.contains(&client_xdg_toplevel::State::Suspended)
                });
            saw_unsuspended
                && h.server.state().paused_surface_count() == 0
                && frame_cb2.load(Ordering::Acquire)
                && frame_cb3.load(Ordering::Acquire)
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|snap| snap.commit_count >= 2)
        },
    );

    let host_snap_after_resume = h
        .host
        .toplevel_buffer(0)
        .expect("Host must hold flushed Frame 3 after resume.");
    assert_eq!(
        host_snap_after_resume.commit_count, 2,
        "Frame 2 must be skipped so host observes exactly 2 commits (Frame 1 + Frame 3).",
    );
    assert_eq!(
        host_snap_after_resume.pixels, frame3_pixels,
        "Resumed host pixels must match Frame 3 bit-for-bit across both accumulated damage rects.",
    );
    drop(buf2);
    drop(buf3);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_withheld_host_frame_callback_pauses_and_resumes_on_frame_done() {
    let mut h = E2eHarness::with_default_options("withheld-host-frame");

    // 1. Withhold host `wl_surface.frame` callbacks to model an occluded window
    //    on a compositor without `xdg_toplevel::State::Suspended`.
    h.host.set_withhold_frame_callbacks(true);

    let frame1_pixels = make_pattern_frame(320, 240, 23);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Withheld Frame Window",
        "org.wprs.e2e.withheld",
        None,
        320,
        240,
        &frame1_pixels,
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Frame 1 buffer missing on host.")
            .pixels,
        frame1_pixels,
    );
    assert_eq!(
        h.host.held_frame_callback_count(),
        1,
        "MockHost should hold wprsc's wl_surface.frame callback for Frame 1.",
    );

    // 2. Advance synthetic clock past `HOST_FRAME_WITHHELD_THRESHOLD` without sleeping
    //    and verify `wprsc` emits `Paused(true)` to `wprsd`.
    h.client
        .as_mut()
        .expect("wprsc must be connected.")
        .state
        .poll_withheld_frames(Instant::now() + HOST_FRAME_WITHHELD_THRESHOLD);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd pauses surface after withheld host frame callback",
        |h| h.server.state().paused_surface_count() == 1,
    );

    // 3. Commit Frame 2 and Frame 3 while paused; confirm zero wire frames reach
    //    `MockHost` and both remote app frame callbacks stay withheld.
    let mut frame2_pixels = frame1_pixels.clone();
    patch_ui_rect(
        &mut frame2_pixels,
        320,
        24,
        16,
        72,
        56,
        [0x30, 0xC0, 0xE0, 0xFF],
        [0x15, 0x25, 0x35, 0xFF],
    );
    let buf2 = h
        .app
        .create_shm_buffer(320, 240, wl_shm::Format::Argb8888, &frame2_pixels);
    let frame_cb2 = h.app.request_frame(&toplevel.surface);
    toplevel.surface.attach(Some(&buf2.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(24, 16, 72, 56);
    toplevel.surface.commit();
    h.app.flush();
    h.roundtrip_app();

    let mut frame3_pixels = frame2_pixels.clone();
    patch_ui_rect(
        &mut frame3_pixels,
        320,
        160,
        120,
        96,
        64,
        [0xD0, 0xF0, 0x20, 0xFF],
        [0x40, 0x10, 0x70, 0xFF],
    );
    let buf3 = h
        .app
        .create_shm_buffer(320, 240, wl_shm::Format::Argb8888, &frame3_pixels);
    let frame_cb3 = h.app.request_frame(&toplevel.surface);
    toplevel.surface.attach(Some(&buf3.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(160, 120, 96, 64);
    toplevel.surface.commit();
    h.app.flush();
    h.roundtrip_app();

    thread::sleep(Duration::from_millis(25));
    for _ in 0..8 {
        h.pump_once();
    }
    h.roundtrip_app();

    assert!(
        !frame_cb2.load(Ordering::Acquire),
        "App frame callback #2 must remain withheld while host frame is withheld.",
    );
    assert!(
        !frame_cb3.load(Ordering::Acquire),
        "App frame callback #3 must remain withheld while host frame is withheld.",
    );
    let host_snap_while_paused = h
        .host
        .toplevel_buffer(0)
        .expect("Host should still retain Frame 1 while paused.");
    assert_eq!(
        host_snap_while_paused.commit_count, 1,
        "Zero new buffer commits may reach MockHost while host frame is withheld.",
    );
    assert_eq!(host_snap_while_paused.pixels, frame1_pixels);

    // 4. Release the withheld host `wl_surface.frame`: `wprsc` immediately sends
    //    `Paused(false)`, `wprsd` fires held app frame callbacks, and `MockHost`
    //    receives Frame 3's exact bit-for-bit pixels (skipping Frame 2).
    h.host.set_withhold_frame_callbacks(false);
    h.host.release_held_frame_callbacks();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host frame completion resumes wprsd and flushes Frame 3",
        |h| {
            h.server.state().paused_surface_count() == 0
                && frame_cb2.load(Ordering::Acquire)
                && frame_cb3.load(Ordering::Acquire)
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|snap| snap.commit_count >= 2)
        },
    );

    let host_snap_after_resume = h
        .host
        .toplevel_buffer(0)
        .expect("Host must hold flushed Frame 3 after host frame completion.");
    assert_eq!(
        host_snap_after_resume.commit_count, 2,
        "Frame 2 must be skipped so host observes exactly 2 commits (Frame 1 + Frame 3).",
    );
    assert_eq!(
        host_snap_after_resume.pixels, frame3_pixels,
        "Resumed host pixels must match Frame 3 bit-for-bit across both accumulated damage rects.",
    );
    drop(buf2);
    drop(buf3);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_lock_screen_pauses_all_surfaces_blocks_clipboard_and_resumes_on_unlock() {
    const MIME_UTF8: &str = "text/plain;charset=utf-8";
    const KEY_A: u32 = 30;
    const INITIAL_SECRET: &[u8] = b"top-secret-local-clipboard";
    const UPDATED_SECRET: &[u8] = b"updated-secret-while-locked";

    let mut h = E2eHarness::with_default_options("lock-screen-pause");

    // 1. Map two toplevels (`win_visible`, `win_suspended`), suspend the second,
    //    focus the first, and advertise a local host clipboard secret.
    let vis_frame1 = make_pattern_frame(320, 240, 31);
    let (win_visible, _vis_buf1) = map_initial_toplevel(
        &mut h,
        "Visible Window",
        "org.wprs.e2e.lock.visible",
        None,
        320,
        240,
        &vis_frame1,
    );
    let susp_frame1 = make_pattern_frame(320, 240, 37);
    let (win_suspended, _susp_buf1) = map_initial_toplevel(
        &mut h,
        "Suspended Window",
        "org.wprs.e2e.lock.suspended",
        None,
        320,
        240,
        &susp_frame1,
    );
    assert_eq!(h.host.toplevel_count(), 2);
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Visible Frame 1 missing.")
            .pixels,
        vis_frame1,
    );
    assert_eq!(
        h.host
            .toplevel_buffer(1)
            .expect("Suspended Frame 1 missing.")
            .pixels,
        susp_frame1,
    );

    let susp_xdg_id = win_suspended.xdg_surface.id();
    h.host
        .send_toplevel_configure(1, Some((320, 240)), &[host_xdg_toplevel::State::Suspended]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "win_suspended becomes individually paused",
        |h| {
            h.server.state().paused_surface_count() == 1
                && h.app.state.toplevel_configures.iter().any(|cfg| {
                    cfg.xdg_surface_id == susp_xdg_id
                        && cfg.states.contains(&client_xdg_toplevel::State::Suspended)
                })
        },
    );

    let vis_app_surface_id = win_visible.surface.id();
    let vis_host_surface = h.host.toplevel_surface(0);
    h.host.keyboard_focus(Some(&vis_host_surface));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app keyboard focus before lock",
        |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == vis_app_surface_id
                )
            })
        },
    );

    h.host
        .set_host_clipboard(vec![MIME_UTF8.to_string()], INITIAL_SECRET.to_vec());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives initial host clipboard offer",
        |h| {
            h.app
                .state
                .selection_offer
                .as_ref()
                .is_some_and(|offer| offer.mime_types.iter().any(|m| m == MIME_UTF8))
        },
    );
    let pre_lock_offer = h
        .app
        .state
        .selection_offer
        .as_ref()
        .expect("Initial selection offer must exist.")
        .offer
        .clone();
    let mut pre_lock_reader = h.app.receive_selection_offer(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut pre_lock_reader, "pre-lock host clipboard paste"),
        INITIAL_SECRET,
    );

    // 2. Lock the host session (`logind` Lock / `LockedHint = true`): `wprsd`
    //    marks the session locked, clears host clipboard offer, and pauses all
    //    existing and newly created surfaces while keeping heartbeats alive.
    h.client
        .as_mut()
        .expect("wprsc must be connected.")
        .state
        .set_session_locked(true);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd locks session and clears host clipboard offer",
        |h| h.server.state().is_session_locked() && h.app.state.selection_offer.is_none(),
    );
    assert_eq!(
        h.server.state().paused_surface_count(),
        1,
        "Per-surface paused flag for win_suspended must stay preserved while locked.",
    );

    // Heartbeat must keep working while locked without false timeout.
    assert_eq!(
        h.client
            .as_mut()
            .expect("wprsc must be connected.")
            .state
            .handle_heartbeat_tick(BootTime::now()),
        HeartbeatTickAction::Continue,
    );

    // Input events on the host must be suppressed while locked.
    let key_events_before_lock_input = h.app.state.keyboard_events.len();
    let ptr_events_before_lock_input = h.app.state.pointer_events.len();
    h.host.keyboard_key(KEY_A, true);
    h.host.keyboard_key(KEY_A, false);
    h.host.pointer_motion(&vis_host_surface, 40.0, 50.0);

    // Commit new frames on `win_visible` and `win_suspended` while locked.
    let mut vis_frame2 = vis_frame1.clone();
    patch_ui_rect(
        &mut vis_frame2,
        320,
        24,
        32,
        96,
        64,
        [0x10, 0xF0, 0x40, 0xFF],
        [0x30, 0x20, 0xE0, 0xFF],
    );
    let vis_buf2 = h
        .app
        .create_shm_buffer(320, 240, wl_shm::Format::Argb8888, &vis_frame2);
    let vis_cb2 = h.app.request_frame(&win_visible.surface);
    win_visible.surface.attach(Some(&vis_buf2.wl_buffer), 0, 0);
    win_visible.surface.damage_buffer(24, 32, 96, 64);
    win_visible.surface.commit();

    let mut susp_frame2 = susp_frame1.clone();
    patch_ui_rect(
        &mut susp_frame2,
        320,
        40,
        40,
        80,
        60,
        [0xE0, 0x30, 0x10, 0xFF],
        [0x20, 0xE0, 0xD0, 0xFF],
    );
    let susp_buf2 = h
        .app
        .create_shm_buffer(320, 240, wl_shm::Format::Argb8888, &susp_frame2);
    let susp_cb2 = h.app.request_frame(&win_suspended.surface);
    win_suspended
        .surface
        .attach(Some(&susp_buf2.wl_buffer), 0, 0);
    win_suspended.surface.damage_buffer(40, 40, 80, 60);
    win_suspended.surface.commit();

    // Create a brand-new 3rd toplevel while locked and commit its initial frame.
    let win_new = h
        .app
        .create_toplevel("Locked New Window", "org.wprs.e2e.lock.new", None);
    let new_xdg_id = win_new.xdg_surface.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "new toplevel receives initial configure while locked",
        |h| {
            h.app
                .state
                .toplevel_configures
                .iter()
                .any(|cfg| cfg.xdg_surface_id == new_xdg_id)
        },
    );
    let new_init_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == new_xdg_id)
        .expect("Initial configure for new toplevel missing.")
        .serial;
    let new_frame1 = make_pattern_frame(240, 180, 73);
    let new_buf1 = h
        .app
        .create_shm_buffer(240, 180, wl_shm::Format::Argb8888, &new_frame1);
    win_new.xdg_surface.ack_configure(new_init_serial);
    win_new.xdg_surface.set_window_geometry(0, 0, 240, 180);
    let new_cb1 = h.app.request_frame(&win_new.surface);
    win_new.surface.attach(Some(&new_buf1.wl_buffer), 0, 0);
    win_new.surface.damage_buffer(0, 0, 240, 180);
    win_new.surface.commit();
    h.app.flush();
    h.roundtrip_app();

    // Remote app tries to paste using the pre-lock offer while locked -> 0 bytes (clean EOF).
    let mut locked_paste_reader = h.app.receive_data_offer(&pre_lock_offer, MIME_UTF8);
    let leaked_before_update = h.read_pipe_to_end(
        &mut locked_paste_reader,
        "locked paste attempt returns immediate EOF",
    );
    assert!(
        leaked_before_update.is_empty(),
        "Zero local clipboard bytes may leak while locked; got {} bytes.",
        leaked_before_update.len(),
    );

    // Host updates local clipboard while locked: offer must stay hidden and
    // zero bytes may leak while locked, while `wprsc` remembers it for unlock.
    h.host
        .set_host_clipboard(vec![MIME_UTF8.to_string()], UPDATED_SECRET.to_vec());
    thread::sleep(Duration::from_millis(25));
    for _ in 0..8 {
        h.pump_once();
    }
    h.roundtrip_app();

    assert!(
        h.app.state.selection_offer.is_none(),
        "Host clipboard update must not be advertised to remote apps while locked.",
    );
    let mut locked_paste_reader2 = h.app.receive_data_offer(&pre_lock_offer, MIME_UTF8);
    let leaked_after_update = h.read_pipe_to_end(
        &mut locked_paste_reader2,
        "locked paste attempt after host clipboard change returns EOF",
    );
    assert!(
        leaked_after_update.is_empty(),
        "Zero updated local clipboard bytes may leak while locked.",
    );

    // Verify zero wire pixel frames reached MockHost, all frame callbacks stay
    // withheld, and input stayed suppressed while locked.
    assert!(
        !vis_cb2.load(Ordering::Acquire),
        "win_visible frame callback must remain withheld while locked.",
    );
    assert!(
        !susp_cb2.load(Ordering::Acquire),
        "win_suspended frame callback must remain withheld while locked.",
    );
    assert!(
        !new_cb1.load(Ordering::Acquire),
        "win_new frame callback must remain withheld while locked.",
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("win_visible Frame 1 must remain intact.")
            .commit_count,
        1,
        "Zero new wire frames may reach MockHost for win_visible while locked.",
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, vis_frame1,);
    assert_eq!(
        h.host
            .toplevel_buffer(1)
            .expect("win_suspended Frame 1 must remain intact.")
            .commit_count,
        1,
        "Zero new wire frames may reach MockHost for win_suspended while locked.",
    );
    assert!(
        h.host.toplevel_buffer(2).is_none(),
        "Zero pixel frames may reach MockHost for win_new while locked.",
    );
    assert_eq!(
        h.app.state.keyboard_events.len(),
        key_events_before_lock_input,
        "New keyboard events must be suppressed while locked.",
    );
    assert_eq!(
        h.app.state.pointer_events.len(),
        ptr_events_before_lock_input,
        "New pointer events must be suppressed while locked.",
    );

    // 3. Unlock the host session: `win_visible` and `win_new` immediately flush
    //    their latest bit-exact pixels and fire held frame callbacks,
    //    `win_suspended` STAYS paused, and the latest host clipboard is
    //    re-advertised and readable.
    h.client
        .as_mut()
        .expect("wprsc must be connected.")
        .state
        .set_session_locked(false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "unlock resumes non-suspended surfaces and re-advertises host clipboard",
        |h| {
            !h.server.state().is_session_locked()
                && vis_cb2.load(Ordering::Acquire)
                && new_cb1.load(Ordering::Acquire)
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|snap| snap.commit_count >= 2)
                && h.host
                    .toplevel_buffer(2)
                    .is_some_and(|snap| snap.commit_count >= 1)
                && h.app
                    .state
                    .selection_offer
                    .as_ref()
                    .is_some_and(|offer| offer.mime_types.iter().any(|m| m == MIME_UTF8))
        },
    );

    let vis_after = h
        .host
        .toplevel_buffer(0)
        .expect("win_visible Frame 2 missing after unlock.");
    assert_eq!(vis_after.commit_count, 2);
    assert_eq!(
        vis_after.pixels, vis_frame2,
        "win_visible pixels after unlock must match Frame 2 bit-for-bit.",
    );

    let new_after = h
        .host
        .toplevel_buffer(2)
        .expect("win_new Frame 1 missing after unlock.");
    assert_eq!(new_after.commit_count, 1);
    assert_eq!(
        new_after.pixels, new_frame1,
        "win_new pixels after unlock must match Frame 1 bit-for-bit.",
    );

    // Confirm `win_suspended` stays paused after unlock.
    thread::sleep(Duration::from_millis(25));
    for _ in 0..8 {
        h.pump_once();
    }
    h.roundtrip_app();
    assert_eq!(h.server.state().paused_surface_count(), 1);
    assert!(
        !susp_cb2.load(Ordering::Acquire),
        "win_suspended frame callback must remain withheld after unlock.",
    );
    let susp_after = h
        .host
        .toplevel_buffer(1)
        .expect("win_suspended Frame 1 must remain intact.");
    assert_eq!(susp_after.commit_count, 1);
    assert_eq!(susp_after.pixels, susp_frame1);

    // Remote app pastes the updated local host clipboard cleanly after unlock.
    let mut post_unlock_reader = h.app.receive_selection_offer(MIME_UTF8);
    assert_eq!(
        h.read_pipe_to_end(&mut post_unlock_reader, "post-unlock host clipboard paste"),
        UPDATED_SECRET,
        "Remote app must read the latest local clipboard bytes after unlock.",
    );

    drop(vis_buf2);
    drop(susp_buf2);
    drop(new_buf1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_2d_copyrect_scroll_horizontal_and_hinted_diagonal() {
    let mut h = E2eHarness::with_default_options("copyrect-2d");
    let (w, h_px) = (768usize, 512usize);
    let (doc_w, doc_h) = (w + 300, h_px + 300);
    let mut doc = vec![0u8; doc_w * doc_h * 4];
    for y in 0..doc_h {
        for x in 0..doc_w {
            let off = (y * doc_w + x) * 4;
            let mut z = (x as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 27;
            if ((z >> 40) & 3) == 0 {
                doc[off] = (z & 0xFF) as u8;
                doc[off + 1] = ((z >> 8) & 0xFF) as u8;
                doc[off + 2] = ((z >> 16) & 0xFF) as u8;
            } else {
                doc[off] = 232u8.wrapping_sub(((x / 40 + y / 24) & 31) as u8);
                doc[off + 1] = 236u8.wrapping_sub(((x / 24 + y / 32) & 31) as u8);
                doc[off + 2] = 242;
            }
            doc[off + 3] = 0xFF;
        }
    }
    let crop = |ox: usize, oy: usize| -> Vec<u8> {
        let mut out = vec![0u8; w * h_px * 4];
        for y in 0..h_px {
            let s = ((oy + y) * doc_w + ox) * 4;
            let d = y * w * 4;
            out[d..d + w * 4].copy_from_slice(&doc[s..s + w * 4]);
        }
        out
    };

    let (mut ox, mut oy) = (150usize, 150usize);
    let f0 = crop(ox, oy);
    let (toplevel, _buf0) = map_initial_toplevel(
        &mut h,
        "CopyRect 2D E2E",
        "org.wprs.e2e.copyrect",
        Some(ClientDecoMode::ServerSide),
        w as i32,
        h_px as i32,
        &f0,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, f0);

    // Commit vertical scroll up, vertical scroll down, horizontal scroll left,
    // and diagonal pan through the full `wprsd -> wire -> wprsc -> host` pipeline.
    let mut commit_count = 1usize;
    let mut held = Vec::new();
    for (step, (dx, dy)) in [
        ("vert_up", (0isize, -48isize)),
        ("vert_up_smooth", (0, -32)),
        ("horiz_left", (-64, 0)),
        ("vert_down", (0, 64)),
        ("diag_pan", (-36, -24)),
    ] {
        ox = (ox as isize - dx) as usize;
        oy = (oy as isize - dy) as usize;
        let next = crop(ox, oy);
        commit_count += 1;
        let buf = commit_toplevel_frame(
            &mut h,
            &toplevel,
            w as i32,
            h_px as i32,
            (0, 0, w as i32, h_px as i32),
            &next,
            commit_count,
        );
        let snap = h.host.toplevel_buffer(0).expect("host buffer missing");
        assert_eq!(
            snap.pixels, next,
            "E2E host pixel mismatch after 2D CopyRect step {step}"
        );
        held.push(buf);
    }
    assert_eq!(held.len(), 5);
}

fn make_adaptive_mixed_frame(width: usize, height: usize, ui_split_x: usize, seed: u8) -> Vec<u8> {
    let mut pixels = vec![0u8; width * height * 4];
    for y in 0..height {
        // Unique 16-bit row signature embedded in crisp 2-color UI blocks.
        let row_bits = ((y as u32)
            .wrapping_mul(2654435761)
            .wrapping_add(u32::from(seed).wrapping_mul(97)))
            ^ ((y as u32) << 7);
        for x in 0..width {
            let off = (y * width + x) * 4;
            if x < ui_split_x {
                let cell = (x / 8) as u32;
                let bit = (row_bits >> (cell & 31)) & 1;
                let band = ((y / 16) as u8).wrapping_add(seed) & 1;
                if (bit == 1) ^ (band == 1 && (x % 8) < 4) {
                    // Crisp dark ink pixel.
                    pixels[off] = 0x24;
                    pixels[off + 1] = 0x1E;
                    pixels[off + 2] = 0x1A;
                    pixels[off + 3] = 0xFF;
                } else {
                    // Crisp light paper background.
                    pixels[off] = 0xF2;
                    pixels[off + 1] = 0xF4;
                    pixels[off + 2] = 0xF6;
                    pixels[off + 3] = 0xFF;
                }
            } else {
                let px = x - ui_split_x;
                let hash = ((px as u32)
                    .wrapping_mul(17)
                    .wrapping_add((y as u32).wrapping_mul(31))
                    .wrapping_add(u32::from(seed).wrapping_mul(53)))
                    as u8;
                let b = ((px * 2 + y / 2 + usize::from(seed) * 7) & 0xFF) as u8;
                let g = ((y * 2 + px / 3 + usize::from(hash & 0x1F)) & 0xFF) as u8;
                let r = (((px + y) * 3 / 2 + usize::from(seed) * 19 + usize::from(hash & 0x0F))
                    & 0xFF) as u8;
                let a = 0x40u8.wrapping_add(((px * 3 + y * 5 + usize::from(seed)) & 0xBF) as u8);
                pixels[off] = b;
                pixels[off + 1] = g;
                pixels[off + 2] = r;
                pixels[off + 3] = a;
            }
        }
    }
    pixels
}

/// Computes mean absolute RGB channel error across `x >= ui_split_x` and
/// asserts that the lossless UI region `x < ui_split_x` AND all alpha bytes
/// match `expected` bit-for-bit.
fn photo_rgb_mae_and_assert_lossless_ui(
    actual: &[u8],
    expected: &[u8],
    width: usize,
    height: usize,
    ui_split_x: usize,
    label: &str,
) -> f64 {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: buffer length mismatch."
    );
    let mut rgb_err_sum = 0u64;
    let mut photo_channels = 0u64;
    for y in 0..height {
        let ui_start = y * width * 4;
        let ui_end = ui_start + ui_split_x * 4;
        assert_eq!(
            &actual[ui_start..ui_end],
            &expected[ui_start..ui_end],
            "{label}: lossless UI half drifted on row {y}.",
        );
        for x in ui_split_x..width {
            let off = (y * width + x) * 4;
            assert_eq!(
                actual[off + 3],
                expected[off + 3],
                "{label}: alpha channel drifted at ({x}, {y}).",
            );
            for c in 0..3 {
                rgb_err_sum += u64::from(actual[off + c].abs_diff(expected[off + c]));
            }
            photo_channels += 3;
        }
    }
    rgb_err_sum as f64 / photo_channels as f64
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_adaptive_hybrid_stepdown_cache_reuse_and_selective_idle_sharp_refresh() {
    let options = ClientOptions {
        compression_mode: CompressionMode::hybrid_default(),
        tile_cache_l2: TileCacheConfig::DEFAULT,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::with_wan_throttle("adaptive-hybrid", options);

    // Enable `--framerate auto` and confirm resolution against `MockHost`'s 60 Hz output.
    h.server
        .state_mut()
        .set_framerate_setting(FramerateSetting::Auto);
    assert_eq!(h.server.state().resolved_base_framerate_hz(), 60);

    // Configure deterministic, fast-converging adaptive Hybrid thresholds.
    let adaptive_cfg = AdaptiveHybridConfig {
        step_down_bps: 40_000_000,
        ramp_up_bps: 60_000_000,
        step_down_queue_delay_ms: 30,
        ramp_up_queue_delay_ms: 10,
        step_down_confirm_samples: 2,
        step_down_cooldown_ms: 20,
        ramp_up_confirm_samples: 8,
        ramp_up_hold_ms: 5_000,
        optimize_coding_max_bps_high_workers: 150_000_000,
        optimize_coding_max_bps_low_workers: 40_000_000,
        idle_refresh_delay_ms: 450,
        min_adaptive_framerate: 20,
        ..AdaptiveHybridConfig::default()
    };
    h.server
        .state_mut()
        .set_adaptive_hybrid_config(adaptive_cfg)
        .expect("AdaptiveHybridConfig must validate.");

    // 768x512 split at x = 384:
    // - x in 0..256:   2 pure lossless 256x256 UI tiles (8 lossless quadrants)
    // - x in 256..512: 2 mixed Split 256x256 tiles (4 lossless UI quads + 4 photo quads)
    // - x in 512..768: 2 pure photo 256x256 tiles (8 photo quads -> 2 coalesced 256x256 tiles)
    // Total: 12 lossless UI quadrants, 12 photo quadrants, 6 coalesced refresh tiles.
    let (w, h_px, ui_split_x) = (768usize, 512usize, 384usize);
    let frame_a = make_adaptive_mixed_frame(w, h_px, ui_split_x, 1);

    // 1. Baseline Tier-0 unconstrained commit: stays sharp (`tier_idx == 0`),
    //    `optimize_jpeg_coding == false`, zero degraded quadrants, and caches
    //    Frame A's tiles at Tier 0 (`Q90 4:4:4`).
    let (toplevel, _buf_a1) = map_initial_toplevel(
        &mut h,
        "Adaptive Hybrid Window",
        "org.wprs.e2e.adaptive_hybrid",
        Some(ClientDecoMode::ClientSide),
        w as i32,
        h_px as i32,
        &frame_a,
    );
    h.pump_until(DEFAULT_TIMEOUT, "Frame A FrameAck reaches wprsd", |h| {
        h.server.state().in_flight_frame_count() == 0 && !h.server.state().has_encode_in_flight()
    });
    let st_baseline = h
        .server
        .state()
        .adaptive_hybrid_status()
        .expect("Active session must report adaptive status.");
    assert_eq!(st_baseline.tier_idx, 0);
    assert!(!st_baseline.optimize_jpeg_coding);
    assert_eq!(h.server.state().total_degraded_quad_count(), 0);
    let tier0_wire_bytes = st_baseline
        .last_wire_bytes
        .expect("Frame A must record wire_bytes.");
    let host_frame_a = h
        .host
        .toplevel_buffer(0)
        .expect("Host Frame A missing.")
        .pixels
        .clone();
    let _ = photo_rgb_mae_and_assert_lossless_ui(
        &host_frame_a,
        &frame_a,
        w,
        h_px,
        ui_split_x,
        "Frame A Tier 0",
    );

    // Helper: commit a full frame across the WAN throttle proxy at `wan_s2c_bps`
    // (0 = unthrottled) so `wprsc`'s reader thread observes real wire-transfer
    // latency before stamping `recv_done_us`, then pump to completion.
    let commit_paced = |h: &mut E2eHarness,
                        frame: &[u8],
                        expected_commits: usize,
                        wan_s2c_bps: u64|
     -> (AppShmBuffer, Vec<u8>, u64) {
        h.set_wan_s2c_bps(wan_s2c_bps);
        let buf = h
            .app
            .create_shm_buffer(w as i32, h_px as i32, wl_shm::Format::Argb8888, frame);
        toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
        toplevel.surface.damage_buffer(0, 0, w as i32, h_px as i32);
        toplevel.surface.commit();
        h.app.flush();

        h.pump_until(
            DEFAULT_TIMEOUT,
            "host commits paced frame and wprsd receives FrameAck",
            |h| {
                h.host
                    .toplevel_buffer(0)
                    .is_some_and(|snap| snap.commit_count >= expected_commits)
                    && h.server.state().in_flight_frame_count() == 0
                    && !h.server.state().has_encode_in_flight()
            },
        );
        h.set_wan_s2c_bps(0);
        let pixels = h
            .host
            .toplevel_buffer(0)
            .expect("Host buffer missing after paced commit.")
            .pixels
            .clone();
        let wire_bytes = h
            .server
            .state()
            .adaptive_hybrid_status()
            .unwrap()
            .last_wire_bytes
            .unwrap();
        (buf, pixels, wire_bytes)
    };

    // 2. Drive real WAN latency/throughput pressure (`10 Mbps` wire cap) across
    //    6 distinct frames -> steps down with `optimize_jpeg_coding == true`
    //    (even on contended 2-core debug/ASan hosts where streaming encode
    //    overlaps early slice transmission and the breakeven is 40 Mbps),
    //    strictly smaller wire bytes than Tier 0, and ONLY the 12 photo
    //    quadrants marked degraded (ZERO lossless UI quadrants!).
    let mut commit_count = 1usize;
    let mut last_wan_wire_bytes = 0u64;
    let mut held_bufs = Vec::new();
    for seed in 2u8..=7u8 {
        commit_count += 1;
        let frame = make_adaptive_mixed_frame(w, h_px, ui_split_x, seed);
        let (buf, host_px, wire_bytes) = commit_paced(&mut h, &frame, commit_count, 10_000_000);
        let _ = photo_rgb_mae_and_assert_lossless_ui(
            &host_px,
            &frame,
            w,
            h_px,
            ui_split_x,
            "WAN stepped-down frame",
        );
        last_wan_wire_bytes = wire_bytes;
        held_bufs.push(buf);
    }

    let st_wan = h.server.state().adaptive_hybrid_status().unwrap();
    assert!(
        st_wan.tier_idx >= 1,
        "Expected adaptive step-down under WAN pressure, got {st_wan:?}."
    );
    assert!(
        st_wan.optimize_jpeg_coding,
        "Expected WAN-gated optimize_jpeg_coding to engage, got {st_wan:?}."
    );
    assert!(
        last_wan_wire_bytes < tier0_wire_bytes,
        "Stepped-down optimized frame ({last_wan_wire_bytes} B) must be smaller than Tier-0 frame ({tier0_wire_bytes} B)."
    );
    assert_eq!(
        h.server.state().total_degraded_quad_count(),
        12,
        "ONLY the 12 photo quadrants (not the 12 lossless UI quadrants) may be marked degraded."
    );

    // 3. Higher-quality `Lossy` tile-cache reuse while stepped down:
    //    returning to Frame A while at Tier 1/2 (`Q85/Q70 4:2:0`) MUST hit the
    //    Tier-0 (`Q90 4:4:4`) cached slots, reproducing `host_frame_a`
    //    bit-for-bit across the photo region with tiny wire bytes and clearing
    //    degraded quadrants back to 0!
    commit_count += 1;
    let (buf_a2, host_frame_a_reused, cache_hit_wire_bytes) =
        commit_paced(&mut h, &frame_a, commit_count, 0);
    held_bufs.push(buf_a2);
    assert_eq!(
        host_frame_a_reused, host_frame_a,
        "Stepped-down return to Frame A must reuse Tier-0 Q90 4:4:4 cached tiles bit-for-bit."
    );
    assert!(
        cache_hit_wire_bytes < 1024,
        "Full higher-quality tile cache reuse should send only tiny CacheHit refs (got {cache_hit_wire_bytes} B)."
    );
    assert_eq!(
        h.server.state().total_degraded_quad_count(),
        0,
        "Reusing Tier-0 cached tiles must clear all degraded quadrant marks."
    );

    // 4. Commit a fresh uncached Frame 6 while STILL stepped down -> degraded
    //    photo quadrants -> wait idle -> selective idle sharp refresh re-encodes
    //    ONLY the 6 coalesced photo tile rects (4 mixed 128x128 + 2 pure 256x256)
    //    back to Tier 0 sharp quality while lossless UI stays bit-exact and no
    //    spurious repeat refreshes fire!
    assert!(
        h.server.state().adaptive_hybrid_status().unwrap().tier_idx >= 1,
        "Controller must remain stepped down due to ramp_up_hold_ms."
    );
    let frame6 = make_adaptive_mixed_frame(w, h_px, ui_split_x, 8);
    commit_count += 1;
    let (buf6, host_frame6_degraded, _) = commit_paced(&mut h, &frame6, commit_count, 0);
    held_bufs.push(buf6);
    assert_eq!(
        h.server.state().total_degraded_quad_count(),
        12,
        "Uncached stepped-down Frame 6 must mark ONLY its 12 photo quadrants degraded."
    );
    let mae_before_refresh = photo_rgb_mae_and_assert_lossless_ui(
        &host_frame6_degraded,
        &frame6,
        w,
        h_px,
        ui_split_x,
        "Frame 6 before idle refresh",
    );

    // Stay completely idle (no app commits) until selective idle sharp refresh runs.
    // Under contention after the 15 Mbps step-down burst, `LinkEstimator` may
    // still classify the link as WAN-constrained (`< WAN_CONSTRAINED_MAX_BPS` or `>= WAN_CONSTRAINED_MIN_RTT`),
    // sending 12 uncoalesced cursor-centered 128x128 photo quads (possibly over
    // >1 wave) instead of 6 coalesced rects (4 mixed 128x128 + 2 full 256x256).
    let st_before_refresh = h.server.state().adaptive_hybrid_status().unwrap();
    let is_wan_before = !st_before_refresh.fast_link
        && (st_before_refresh
            .estimated_bps
            .is_some_and(|bps| bps < wprsd::server::link_estimator::WAN_CONSTRAINED_MAX_BPS)
            || st_before_refresh
                .min_rtt
                .is_some_and(|rtt| rtt >= wprs_protocol::constants::WAN_CONSTRAINED_MIN_RTT));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "selective idle sharp refresh updates degraded photo tiles to Tier 0",
        |h| {
            let Some(st) = h.server.state().adaptive_hybrid_status() else {
                return false;
            };
            st.idle_refresh_frames >= 1
                && h.server.state().total_degraded_quad_count() == 0
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
                && h.host.toplevel_buffer(0).is_some_and(|snap| {
                    snap.commit_count >= commit_count + st.idle_refresh_frames as usize
                })
        },
    );

    let st_refreshed = h.server.state().adaptive_hybrid_status().unwrap();
    let refresh_frames = st_refreshed.idle_refresh_frames;
    let expected_after_refresh = commit_count + refresh_frames as usize;
    if !is_wan_before {
        assert_eq!(refresh_frames, 1);
        assert_eq!(
            st_refreshed.idle_refresh_tiles, 6,
            "Unconstrained idle sharp refresh must re-encode ONLY the 6 coalesced photo rects (got {st_refreshed:?})."
        );
    } else if refresh_frames == 1 {
        assert_eq!(
            st_refreshed.idle_refresh_tiles, 12,
            "Single-wave WAN idle sharp refresh must re-encode ONLY the 12 uncoalesced photo quads (got {st_refreshed:?})."
        );
    } else {
        assert!(
            (6..=12).contains(&st_refreshed.idle_refresh_tiles),
            "Multi-wave WAN idle sharp refresh must re-encode only photo quads (6..=12, got {st_refreshed:?})."
        );
    }
    let host_frame6_sharp = h
        .host
        .toplevel_buffer(0)
        .expect("Host Frame 6 missing after idle refresh.")
        .pixels
        .clone();
    assert_ne!(
        host_frame6_sharp, host_frame6_degraded,
        "Idle sharp refresh must replace degraded photo tiles with sharper Tier-0 pixels."
    );
    let mae_after_refresh = photo_rgb_mae_and_assert_lossless_ui(
        &host_frame6_sharp,
        &frame6,
        w,
        h_px,
        ui_split_x,
        "Frame 6 after idle refresh",
    );
    // Tier-1 (`Q85 4:2:0`) -> Tier-0 (`Q91_059 4:4:4`) cuts photo RGB MAE
    // roughly in half (`~5.36 -> ~2.72`, `~1.97x`), while Tier-2 drops `>2.5x`.
    assert!(
        mae_after_refresh * 1.5 < mae_before_refresh,
        "Tier-0 sharp refresh must substantially reduce photo RGB MAE (before={mae_before_refresh:.3}, after={mae_after_refresh:.3})."
    );

    // Wait past another `idle_refresh_delay_ms`: ZERO further idle refreshes may fire.
    let idle_check_end = Instant::now() + Duration::from_millis(500);
    while Instant::now() < idle_check_end {
        h.pump_once();
        thread::sleep(Duration::from_millis(10));
    }
    let st_final = h.server.state().adaptive_hybrid_status().unwrap();
    assert_eq!(st_final.idle_refresh_frames, refresh_frames);
    assert_eq!(
        h.host.toplevel_buffer(0).unwrap().commit_count,
        expected_after_refresh,
        "No spurious repeat idle refreshes may fire after all degraded quadrants are sharp."
    );

    drop(held_bufs);
}

/// Generates a `width x height` high-entropy BGRA frame whose lossless wire
/// size stays close to `width * height * 4` bytes, with independent streams per
/// `seed` (so successive frames never match via 2D `CopyRect` translation).
fn make_high_entropy_frame(width: usize, height: usize, seed: u64) -> Vec<u8> {
    let mut pixels = vec![0u8; width * height * 4];
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03);
    for chunk in pixels.as_chunks_mut::<8>().0 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes());
    }
    pixels
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_focused_surface_jumps_ahead_of_deferred_background_surface() {
    let options = ClientOptions {
        compression_mode: CompressionMode::Lossless,
        tile_cache_l2: TileCacheConfig::DEFAULT,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::new("focused-first-scheduling", options);

    let (w, h_px) = (512usize, 512usize);
    let bg_frame0 = make_pattern_frame(w, h_px, 1);
    let (bg_tl, _bg_buf0) = map_initial_toplevel(
        &mut h,
        "Background Bulk Window",
        "org.wprs.e2e.bg",
        None,
        w as i32,
        h_px as i32,
        &bg_frame0,
    );
    let host_bg_id = h.host.toplevel_surface(0).id();

    let fg_frame0 = make_pattern_frame(w, h_px, 2);
    let (fg_tl, _fg_buf0) = map_initial_toplevel(
        &mut h,
        "Focused Interactive Window",
        "org.wprs.e2e.fg",
        None,
        w as i32,
        h_px as i32,
        &fg_frame0,
    );
    let host_fg_surface = h.host.toplevel_surface(1);
    let host_fg_id = host_fg_surface.id();

    // Third small window used solely to fill the `MAX_IN_FLIGHT_FRAMES` (3)
    // credit slots so `bg_tl`, `fg_tl`, and `fg_sub` each start with an open
    // host frame callback and emit exactly one host commit in strict wire order.
    let filler_init = vec![0x11u8; 64 * 64 * 4];
    let (filler_tl, _filler_buf0) = map_initial_toplevel(
        &mut h,
        "Credit Saturation Window",
        "org.wprs.e2e.filler",
        None,
        64,
        64,
        &filler_init,
    );

    // Attach a desynchronized subsurface onto the focused window so we verify
    // both the focused toplevel AND its subsurface tree jump ahead of `bg_tl`.
    let fg_sub = h.app.create_subsurface(&fg_tl.surface, 16, 16, false);
    let fg_sub_frame0 = make_pattern_frame(128, 128, 3);
    let fg_sub_buf0 = h
        .app
        .create_shm_buffer(128, 128, wl_shm::Format::Argb8888, &fg_sub_frame0);
    fg_sub.surface.attach(Some(&fg_sub_buf0.wl_buffer), 0, 0);
    fg_sub.surface.damage_buffer(0, 0, 128, 128);
    fg_sub.surface.commit();
    fg_tl.surface.commit();
    h.app.flush();

    h.pump_until(DEFAULT_TIMEOUT, "focused subsurface mapped on host", |h| {
        let z = h.host.toplevel_z_order(1);
        z.len() == 2
            && z.iter().all(|id| {
                h.host
                    .surface_record(id)
                    .is_some_and(|rec| rec.buffer.is_some())
            })
            && h.server.state().in_flight_frame_count() == 0
            && !h.server.state().has_encode_in_flight()
    });
    let host_fg_sub_id = h
        .host
        .toplevel_z_order(1)
        .iter()
        .find(|id| **id != host_fg_id)
        .expect("Focused subsurface missing from z-order.")
        .clone();

    // Give pointer focus to `filler_tl` (so it can saturate all 3
    // `MAX_IN_FLIGHT_FRAMES` slots including the interactive headroom slot)
    // and then newer keyboard focus to `fg_tl` so `fg_tl` + `fg_sub` rank
    // highest while `bg_tl` stays `Background`.
    let host_filler_surface = h.host.toplevel_surface(2);
    h.host.pointer_motion(&host_filler_surface, 8.0, 8.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives pointer enter on filler_tl",
        |h| !h.app.state.pointer_events.is_empty(),
    );

    // Give keyboard focus to `fg_tl` and wait for `wprsd` + `RemoteApp` to observe it.
    let app_fg_surface_id = fg_tl.surface.id();
    h.host.keyboard_focus(Some(&host_fg_surface));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives keyboard focus on fg_tl",
        |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_fg_surface_id
                )
            })
        },
    );

    h.host.state.buffer_commit_order.clear();
    let bg_commits_before = h.host.toplevel_buffer(0).unwrap().commit_count;
    let fg_commits_before = h.host.toplevel_buffer(1).unwrap().commit_count;
    let sub_commits_before = h
        .host
        .surface_record(&host_fg_sub_id)
        .unwrap()
        .buffer
        .as_ref()
        .unwrap()
        .commit_count;

    // 1. Saturate all `MAX_IN_FLIGHT_FRAMES` (3) credits on `filler_tl` without
    //    pumping `wprsc` so zero `FrameAck`s arrive.
    let mut held_bufs = vec![fg_sub_buf0];
    for step in 1u8..=3u8 {
        let mut solid = vec![0u8; 64 * 64 * 4];
        for px in solid.as_chunks_mut::<4>().0 {
            *px = [step * 30, 0x40, 0x80, 0xFF];
        }
        let buf = h
            .app
            .create_shm_buffer(64, 64, wl_shm::Format::Argb8888, &solid);
        filler_tl.surface.attach(Some(&buf.wl_buffer), 0, 0);
        filler_tl.surface.damage_buffer(0, 0, 64, 64);
        filler_tl.surface.commit();
        h.app.flush();
        h.pump_app_and_server_until(
            DEFAULT_TIMEOUT,
            "saturation frame completes Phase B on wprsd",
            |h| {
                h.server.state().in_flight_frame_count() == usize::from(step)
                    && !h.server.state().has_encode_in_flight()
            },
        );
        held_bufs.push(buf);
    }
    assert_eq!(h.server.state().deferred_surface_count(), 0);

    // 2. While credits are exhausted, defer `bg_tl` (large full damage) FIRST,
    //    then `fg_tl` (small 64x64 damage, focused) SECOND, then `fg_sub`
    //    (128x128 damage, same focused subsurface tree) THIRD.
    let bg_deferred = make_pattern_frame(w, h_px, 41);
    let bg_def_buf = h.app.create_shm_buffer(
        w as i32,
        h_px as i32,
        wl_shm::Format::Argb8888,
        &bg_deferred,
    );
    bg_tl.surface.attach(Some(&bg_def_buf.wl_buffer), 0, 0);
    bg_tl.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    bg_tl.surface.commit();
    h.app.flush();
    h.pump_app_and_server_until(DEFAULT_TIMEOUT, "bg_tl queued as deferred #1", |h| {
        h.server.state().deferred_surface_count() == 1
    });
    held_bufs.push(bg_def_buf);

    let mut fg_deferred = fg_frame0.clone();
    patch_ui_rect(
        &mut fg_deferred,
        w,
        32,
        48,
        64,
        64,
        [0x12, 0xA4, 0xE8, 0xFF],
        [0xF8, 0xF0, 0xDC, 0xFF],
    );
    let fg_def_buf = h.app.create_shm_buffer(
        w as i32,
        h_px as i32,
        wl_shm::Format::Argb8888,
        &fg_deferred,
    );
    fg_tl.surface.attach(Some(&fg_def_buf.wl_buffer), 0, 0);
    fg_tl.surface.damage_buffer(32, 48, 64, 64);
    fg_tl.surface.commit();
    h.app.flush();
    h.pump_app_and_server_until(DEFAULT_TIMEOUT, "fg_tl queued as deferred #2", |h| {
        h.server.state().deferred_surface_count() == 2
    });
    held_bufs.push(fg_def_buf);

    let fg_sub_deferred = make_pattern_frame(128, 128, 42);
    let fg_sub_def_buf =
        h.app
            .create_shm_buffer(128, 128, wl_shm::Format::Argb8888, &fg_sub_deferred);
    fg_sub.surface.attach(Some(&fg_sub_def_buf.wl_buffer), 0, 0);
    fg_sub.surface.damage_buffer(0, 0, 128, 128);
    fg_sub.surface.commit();
    h.app.flush();
    h.pump_app_and_server_until(DEFAULT_TIMEOUT, "fg_sub queued as deferred #3", |h| {
        h.server.state().deferred_surface_count() == 3
    });
    held_bufs.push(fg_sub_def_buf);

    // 3. Pump the full stack: `fg_tl` (focused + smallest damage) and `fg_sub`
    //    (focused tree) MUST both flush ahead of earlier-deferred `bg_tl`.
    h.pump_until(
        DEFAULT_TIMEOUT,
        "all deferred focused and background frames commit on host",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|s| s.commit_count > bg_commits_before)
                && h.host
                    .toplevel_buffer(1)
                    .is_some_and(|s| s.commit_count > fg_commits_before)
                && h.host
                    .surface_record(&host_fg_sub_id)
                    .and_then(|r| r.buffer.as_ref())
                    .is_some_and(|s| s.commit_count > sub_commits_before)
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
                && h.server.state().deferred_surface_count() == 0
        },
    );

    let deferred_commit_order: Vec<_> = h
        .host
        .state
        .buffer_commit_order
        .iter()
        .filter(|id| **id == host_bg_id || **id == host_fg_id || **id == host_fg_sub_id)
        .cloned()
        .collect();
    assert_eq!(
        deferred_commit_order,
        vec![host_fg_id, host_fg_sub_id.clone(), host_bg_id],
        "Focused toplevel and its subsurface must flush strictly ahead of earlier-deferred background toplevel.",
    );
    assert_eq!(
        h.host.toplevel_buffer(0).unwrap().pixels,
        bg_deferred,
        "Background toplevel pixels must remain bit-exact after prioritized flush.",
    );
    assert_eq!(
        h.host.toplevel_buffer(1).unwrap().pixels,
        fg_deferred,
        "Focused toplevel pixels must remain bit-exact after prioritized flush.",
    );
    assert_eq!(
        h.host
            .surface_record(&host_fg_sub_id)
            .unwrap()
            .buffer
            .as_ref()
            .unwrap()
            .pixels,
        fg_sub_deferred,
        "Focused subsurface pixels must remain bit-exact after prioritized flush.",
    );

    // 4. Verify connection-wide tile-cache lockstep across both surfaces:
    //    switch `fg_tl` to `bg_deferred` pixels (cross-surface cache hit!) and
    //    switch `bg_tl` back to `bg_frame0` (temporal cache hit!).
    let fg_cross_buf = h.app.create_shm_buffer(
        w as i32,
        h_px as i32,
        wl_shm::Format::Argb8888,
        &bg_deferred,
    );
    fg_tl.surface.attach(Some(&fg_cross_buf.wl_buffer), 0, 0);
    fg_tl.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    fg_tl.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "cross-surface tile cache replay on fg_tl",
        |h| {
            h.host
                .toplevel_buffer(1)
                .is_some_and(|s| s.commit_count >= fg_commits_before + 2)
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );
    assert_eq!(
        h.host.toplevel_buffer(1).unwrap().pixels,
        bg_deferred,
        "Cross-surface tile-cache replay on fg_tl must be bit-exact.",
    );
    let cross_hit_bytes = h
        .server
        .state()
        .adaptive_hybrid_status()
        .unwrap()
        .last_wire_bytes
        .unwrap();
    assert!(
        cross_hit_bytes < 1024,
        "Cross-surface tile-cache replay should emit only tiny CacheHit refs (got {cross_hit_bytes} B).",
    );

    let bg_return_buf =
        h.app
            .create_shm_buffer(w as i32, h_px as i32, wl_shm::Format::Argb8888, &bg_frame0);
    bg_tl.surface.attach(Some(&bg_return_buf.wl_buffer), 0, 0);
    bg_tl.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    bg_tl.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "temporal tile cache replay on bg_tl",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|s| s.commit_count >= bg_commits_before + 2)
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );
    assert_eq!(
        h.host.toplevel_buffer(0).unwrap().pixels,
        bg_frame0,
        "Temporal tile-cache replay on bg_tl must be bit-exact.",
    );
    let temporal_hit_bytes = h
        .server
        .state()
        .adaptive_hybrid_status()
        .unwrap()
        .last_wire_bytes
        .unwrap();
    assert!(
        temporal_hit_bytes < 1024,
        "Temporal tile-cache replay should emit only tiny CacheHit refs (got {temporal_hit_bytes} B).",
    );

    drop(fg_cross_buf);
    drop(bg_return_buf);
    drop(held_bufs);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_byte_capped_backpressure_holds_second_large_frame_until_ack() {
    let options = ClientOptions {
        compression_mode: CompressionMode::Lossless,
        tile_cache_l2: TileCacheConfig::DEFAULT,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::with_wan_throttle("byte-capped-backpressure", options);

    let (w, h_px) = (384usize, 384usize);
    // Map two toplevels with solid-color buffers (< 1 KiB wire each) so
    // `min_rtt` settles cleanly while `estimated_bps` remains unset (`None`).
    let solid_a = vec![0x24u8; w * h_px * 4];
    let solid_b = vec![0x68u8; w * h_px * 4];
    let (tl1, _init_buf1) = map_initial_toplevel(
        &mut h,
        "Byte Cap Window 1",
        "org.wprs.e2e.bytecap.1",
        None,
        w as i32,
        h_px as i32,
        &solid_a,
    );
    let (tl2, _init_buf2) = map_initial_toplevel(
        &mut h,
        "Byte Cap Window 2",
        "org.wprs.e2e.bytecap.2",
        None,
        w as i32,
        h_px as i32,
        &solid_b,
    );
    h.pump_until(DEFAULT_TIMEOUT, "initial solid frames acknowledged", |h| {
        h.server.state().in_flight_frame_count() == 0 && !h.server.state().has_encode_in_flight()
    });
    assert_eq!(h.server.state().in_flight_wire_byte_budget(), None);

    // 1. Calibrate a constrained link (`25 Mbps` -> ~100 KiB 32 ms budget) in
    //    `Lossless` mode with one wire-throttled ~590 KiB high-entropy frame.
    h.set_wan_s2c_bps(25_000_000);
    let cal_frame = make_high_entropy_frame(w, h_px, 1);
    let cal_buf =
        h.app
            .create_shm_buffer(w as i32, h_px as i32, wl_shm::Format::Argb8888, &cal_frame);
    tl1.surface.attach(Some(&cal_buf.wl_buffer), 0, 0);
    tl1.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    tl1.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "calibration frame lands on host and updates link estimator",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|s| s.commit_count >= 2)
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );
    h.set_wan_s2c_bps(0);

    let cal_wire_bytes = h
        .server
        .state()
        .adaptive_hybrid_status()
        .unwrap()
        .last_wire_bytes
        .expect("Calibration frame must record wire bytes.");
    let byte_budget = h
        .server
        .state()
        .in_flight_wire_byte_budget()
        .expect("Lossless link estimator must derive an in-flight byte budget.");
    assert!(
        cal_wire_bytes > 400_000,
        "Expected incompressible 384x384 frame > 400 KiB, got {cal_wire_bytes} B.",
    );
    assert!(
        byte_budget < cal_wire_bytes,
        "Constrained-link 32 ms byte budget ({byte_budget} B) must be smaller than one large frame ({cal_wire_bytes} B).",
    );

    // 2. Min-1-frame non-deadlock invariant: with 0 frames in flight, Frame A
    //    (~590 KiB > byte_budget) MUST still encode and transmit onto the wire.
    let frame_a = make_high_entropy_frame(w, h_px, 2);
    let buf_a = h
        .app
        .create_shm_buffer(w as i32, h_px as i32, wl_shm::Format::Argb8888, &frame_a);
    tl1.surface.attach(Some(&buf_a.wl_buffer), 0, 0);
    tl1.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    tl1.surface.commit();
    h.app.flush();
    h.pump_app_and_server_until(
        DEFAULT_TIMEOUT,
        "Frame A finishes encoding despite exceeding byte budget",
        |h| {
            h.server.state().in_flight_frame_count() == 1
                && !h.server.state().has_encode_in_flight()
        },
    );
    let frame_a_in_flight_bytes = h.server.state().in_flight_wire_bytes();
    assert!(
        frame_a_in_flight_bytes >= byte_budget,
        "Frame A in-flight wire bytes ({frame_a_in_flight_bytes} B) must meet or exceed byte budget ({byte_budget} B).",
    );

    // 3. While Frame A is unacknowledged (`in_flight == 1 < MAX_IN_FLIGHT_FRAMES == 3`),
    //    commit Frame B on `tl2`: the byte cap MUST defer Frame B instead of
    //    filling the remaining frame-count credits.
    let frame_b = make_high_entropy_frame(w, h_px, 3);
    let buf_b = h
        .app
        .create_shm_buffer(w as i32, h_px as i32, wl_shm::Format::Argb8888, &frame_b);
    tl2.surface.attach(Some(&buf_b.wl_buffer), 0, 0);
    tl2.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    tl2.surface.commit();
    let sync_done = h.app.start_sync();
    h.pump_app_and_server_until(
        DEFAULT_TIMEOUT,
        "wprsd processes Frame B commit and holds it deferred under byte cap",
        |_| sync_done.load(Ordering::Acquire),
    );
    assert_eq!(
        h.server.state().in_flight_frame_count(),
        1,
        "Byte cap must hold Frame B back while Frame A exceeds budget (even with 2 frame credits free).",
    );
    assert!(
        !h.server.state().has_encode_in_flight(),
        "No Phase-B encode may start for Frame B while byte budget is exceeded.",
    );
    assert_eq!(
        h.server.state().deferred_surface_count(),
        1,
        "Frame B must remain queued in deferred_surfaces until Frame A is ACKed.",
    );

    // 4. Pump the full stack so `wprsc` ACKs Frame A -> `wprsd` immediately
    //    flushes Frame B and both surfaces land bit-exact on `MockHost`.
    h.pump_until(
        DEFAULT_TIMEOUT,
        "Frame A ACK flushes deferred Frame B to host",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|s| s.commit_count >= 3)
                && h.host
                    .toplevel_buffer(1)
                    .is_some_and(|s| s.commit_count >= 2)
                && h.server.state().in_flight_frame_count() == 0
                && h.server.state().in_flight_wire_bytes() == 0
                && !h.server.state().has_encode_in_flight()
                && h.server.state().deferred_surface_count() == 0
        },
    );
    assert_eq!(
        h.host.toplevel_buffer(0).unwrap().pixels,
        frame_a,
        "Frame A pixels must match bit-for-bit.",
    );
    assert_eq!(
        h.host.toplevel_buffer(1).unwrap().pixels,
        frame_b,
        "Deferred Frame B pixels must match bit-for-bit after byte-cap release.",
    );
    drop((cal_buf, buf_a, buf_b));
}

fn scroll_frame_up(
    prev: &[u8],
    exposed_rows: &[u8],
    width: usize,
    height: usize,
    scroll_dy: usize,
) -> Vec<u8> {
    let row_bytes = width * 4;
    let kept_rows = height - scroll_dy;
    let mut out = vec![0u8; height * row_bytes];
    out[..kept_rows * row_bytes].copy_from_slice(&prev[scroll_dy * row_bytes..]);
    out[kept_rows * row_bytes..].copy_from_slice(&exposed_rows[..scroll_dy * row_bytes]);
    out
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_tight_host_damage_buffer_on_full_app_damage_and_scroll() {
    let options = ClientOptions {
        compression_mode: CompressionMode::Lossless,
        tile_cache_l2: TileCacheConfig::DEFAULT,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::new("tight-host-damage", options);

    let (w, h_px) = (512usize, 512usize);
    let frame1 = make_adaptive_mixed_frame(w, h_px, w, 5);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Tight Damage Window",
        "org.wprs.e2e.tight_damage",
        None,
        w as i32,
        h_px as i32,
        &frame1,
    );

    let snap1 = h.host.toplevel_buffer(0).expect("Host frame 1 missing.");
    assert_eq!(snap1.pixels, frame1, "Frame 1 pixel mismatch.");
    assert_eq!(
        snap1.buffer_damage,
        vec![Rectangle::new((0, 0).into(), (i32::MAX, i32::MAX).into())],
        "Initial full buffer commit must emit Full damage_buffer.",
    );

    // Frame 2: `RemoteApp` modifies ONLY a `24x32` region at `(140, 180)` while
    // submitting full-window `damage_buffer(0, 0, 512, 512)`. `wprsc` must emit
    // ONLY the tight pixel-diffed rect to `MockHost` with bit-exact pixels.
    let mut frame2 = frame1.clone();
    patch_ui_rect(
        &mut frame2,
        w,
        140,
        180,
        24,
        32,
        [0x12, 0xA8, 0xF0, 0xFF],
        [0xF4, 0xD0, 0x20, 0xFF],
    );
    let _buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 0, w as i32, h_px as i32),
        &frame2,
        2,
    );
    let snap2 = h.host.toplevel_buffer(0).expect("Host frame 2 missing.");
    assert_eq!(snap2.pixels, frame2, "Frame 2 pixel mismatch.");
    assert_eq!(
        snap2.buffer_damage,
        vec![Rectangle::new((140, 180).into(), (24, 32).into())],
        "Full-window app damage on a 24x32 edit must emit ONLY the tight 24x32 damage_buffer rect.",
    );
    let area2: u64 = snap2
        .buffer_damage
        .iter()
        .map(|r| (r.size.w as u64) * (r.size.h as u64))
        .sum();
    assert!(
        area2 * 100 < (w * h_px) as u64,
        "Damaged area ({area2} px) must stay strictly < 1% of full surface ({} px).",
        w * h_px,
    );

    // Frame 3: second small `16x20` edit in a different quadrant, again with
    // full-window app damage `(0, 0, 512, 512)`.
    let mut frame3 = frame2.clone();
    patch_ui_rect(
        &mut frame3,
        w,
        300,
        70,
        16,
        20,
        [0xE8, 0x22, 0x44, 0xFF],
        [0x18, 0x30, 0x90, 0xFF],
    );
    let _buf3 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 0, w as i32, h_px as i32),
        &frame3,
        3,
    );
    let snap3 = h.host.toplevel_buffer(0).expect("Host frame 3 missing.");
    assert_eq!(snap3.pixels, frame3, "Frame 3 pixel mismatch.");
    assert_eq!(
        snap3.buffer_damage,
        vec![Rectangle::new((300, 70).into(), (16, 20).into())],
        "Second small edit with full-window app damage must emit ONLY (300, 70, 16, 20).",
    );

    // Frame 4: vertical scroll up by 32px PLUS a `16x16` edit inside the
    // scrolled viewport at `(40, 40)` (covered by `copy_dst`). `wprsc` must
    // deduplicate the contained interior edit rect so `MockHost` does not
    // receive redundant overlapping `damage_buffer` rects, while keeping
    // bit-exact pixel parity across the entire scrolled + edited surface.
    let scroll_dy = 32usize;
    let exposed = make_adaptive_mixed_frame(w, scroll_dy, w, 83);
    let mut frame4 = scroll_frame_up(&frame3, &exposed, w, h_px, scroll_dy);
    patch_ui_rect(
        &mut frame4,
        w,
        40,
        40,
        16,
        16,
        [0x08, 0xC8, 0x48, 0xFF],
        [0xF8, 0xF8, 0x10, 0xFF],
    );
    let _buf4 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 0, w as i32, h_px as i32),
        &frame4,
        4,
    );
    let snap4 = h.host.toplevel_buffer(0).expect("Host frame 4 missing.");
    assert_eq!(
        snap4.pixels, frame4,
        "Frame 4 scrolled + edited pixel mismatch."
    );
    assert!(
        !snap4.buffer_damage.is_empty(),
        "Frame 4 must emit non-empty damage_buffer.",
    );
    assert!(
        !snap4
            .buffer_damage
            .contains(&Rectangle::new((40, 40).into(), (16, 16).into())),
        "Contained interior edit (40, 40, 16, 16) must be deduplicated against scroll copy_dst: {:?}",
        snap4.buffer_damage,
    );
    let covers_point = |x: i32, y: i32| {
        snap4.buffer_damage.iter().any(|r| {
            x >= r.loc.x && y >= r.loc.y && x < r.loc.x + r.size.w && y < r.loc.y + r.size.h
        })
    };
    assert!(
        covers_point(40, 40) && covers_point(55, 55) && covers_point(264, 496),
        "Scroll damage must still cover both scrolled viewport and newly revealed rows: {:?}",
        snap4.buffer_damage,
    );
    for y in 0..h_px {
        for x in 0..w {
            let off = (y * w + x) * 4;
            if frame4[off..off + 4] != frame3[off..off + 4] {
                assert!(
                    covers_point(x as i32, y as i32),
                    "Changed pixel ({x}, {y}) was omitted from buffer_damage: {:?}",
                    snap4.buffer_damage,
                );
            }
        }
    }
}

fn make_opaque_video_frame(width: usize, height: usize, frame_idx: usize) -> Vec<u8> {
    let tri = |v: usize| -> u8 {
        let p = v % 510;
        if p <= 255 { p as u8 } else { (510 - p) as u8 }
    };
    let cx = (width / 2) as isize + ((frame_idx as isize * 19) % 73) - 36;
    let cy = (height / 2) as isize + ((frame_idx as isize * 11) % 53) - 26;
    let mut pixels = vec![0u8; width * height * 4];
    for y in 0..height {
        let dy = y as isize - cy;
        for x in 0..width {
            let dx = x as isize - cx;
            let off = (y * width + x) * 4;
            // Smooth non-rigid motion: expanding radial field plus opposing
            // horizontal/vertical waves so genuine video is not mistaken for a
            // rigid 2D desktop scroll while remaining compressible for AV1.
            let radial =
                ((dx * dx + dy * dy) as usize / 256).wrapping_add(frame_idx.wrapping_mul(19));
            let wave = ((x * 3 + y * 5 + frame_idx * 17) / 4) & 0x3F;
            let counter_wave = (((width - x) * 3 + y * 4 + frame_idx * 13) / 4) & 0x3F;
            let b = tri(x * 220 / width.max(1) + radial + wave);
            let g = tri(y * 220 / height.max(1) + frame_idx * 11 + counter_wave / 2);
            let r = tri((x + y) * 180 / (width + height).max(1) + radial / 2 + wave / 3);
            pixels[off] = b;
            pixels[off + 1] = g;
            pixels[off + 2] = r;
            pixels[off + 3] = 0xFF;
        }
    }
    pixels
}

fn rgb_psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sse = 0.0f64;
    let mut samples = 0.0f64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            let d = f64::from(pa[c]) - f64::from(pb[c]);
            sse += d * d;
        }
        samples += 3.0;
    }
    let mse = sse / samples.max(1.0);
    if mse <= 1e-12 {
        99.0
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn e2e_subsurface_scoped_av1_video_mode_and_idle_lossless_refresh() {
    let options = ClientOptions {
        compression_mode: CompressionMode::hybrid_default(),
        tile_cache_l2: TileCacheConfig::DEFAULT,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::new("subsurface-av1-video-mode", options);
    assert!(h.server.state().peer_supports_av1());
    let caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("Capabilities must be received after handshake.");
    assert_eq!(caps.supported_video_codecs, vec![VideoCodec::Av1]);

    // Disable adaptive Hybrid idle refresh to prove AV1's idle lossless refresh
    // works independently, and bypass the localhost bandwidth ceiling so AV1
    // engages deterministically over the local Unix socket.
    h.server
        .state_mut()
        .set_adaptive_hybrid_config(AdaptiveHybridConfig {
            enabled: false,
            ..AdaptiveHybridConfig::default()
        })
        .unwrap();
    h.server
        .state_mut()
        .set_video_mode_config(VideoModeConfig {
            enabled: true,
            enter_frames: 4,
            min_fps: 1,
            // Leave comfortable headroom over sibling 512x512 parent commits
            // under ASan + UBSan on contended runners while keeping the pause
            // phase fast.
            exit_idle_ms: 1_000,
            max_bandwidth_bps: 0,
            max_encoder_threads: 2,
            preset: 12,
            ..VideoModeConfig::default()
        })
        .unwrap();

    // Parent toplevel: crisp 2-color TextSafe UI (must stay 100% lossless speshka).
    let (pw, ph) = (512usize, 512usize);
    let parent_frame0 = make_adaptive_mixed_frame(pw, ph, pw, 1);
    let (parent, _parent_buf0) = map_initial_toplevel(
        &mut h,
        "Browser With Video Subsurface",
        "org.wprs.e2e.video",
        None,
        pw as i32,
        ph as i32,
        &parent_frame0,
    );
    let host_parent_id = h.host.toplevel_surface(0).id();

    // Child desynchronized `<video>` subsurface (`384x256` at `(64, 128)`).
    let (cw, ch) = (384usize, 256usize);
    let child = h.app.create_subsurface(&parent.surface, 64, 128, false);
    child.subsurface.place_above(&parent.surface);

    let mut held_bufs: Vec<AppShmBuffer> = Vec::new();
    let video0 = make_opaque_video_frame(cw, ch, 0);
    let child_buf0 =
        h.app
            .create_shm_buffer(cw as i32, ch as i32, wl_shm::Format::Xrgb8888, &video0);
    child.surface.attach(Some(&child_buf0.wl_buffer), 0, 0);
    child.surface.damage_buffer(0, 0, cw as i32, ch as i32);
    child.surface.commit();
    parent.surface.commit();
    h.app.flush();
    held_bufs.push(child_buf0);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "child video subsurface mapped on mock host",
        |h| {
            let z = h.host.toplevel_z_order(0);
            z.len() == 2
                && z.iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.buffer.is_some())
                })
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );

    let z_order = h.host.toplevel_z_order(0).to_vec();
    let host_child_id = z_order
        .into_iter()
        .find(|id| *id != host_parent_id)
        .expect("Expected child subsurface ID in host z-order.");

    // Stream 8 video frames on the child subsurface while also updating crisp
    // text UI on the parent toplevel. Child enters AV1 after `enter_frames = 4`
    // while parent stays 100% lossless `speshka`.
    let mut child_commits = h
        .host
        .surface_record(&host_child_id)
        .unwrap()
        .buffer
        .as_ref()
        .unwrap()
        .commit_count;
    let mut parent_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    let mut last_video_pixels = video0;
    let mut last_parent_pixels = parent_frame0;

    for idx in 1..=8usize {
        last_video_pixels = make_opaque_video_frame(cw, ch, idx);
        let cbuf = h.app.create_shm_buffer(
            cw as i32,
            ch as i32,
            wl_shm::Format::Xrgb8888,
            &last_video_pixels,
        );
        child.surface.attach(Some(&cbuf.wl_buffer), 0, 0);
        child.surface.damage_buffer(0, 0, cw as i32, ch as i32);
        child.surface.commit();
        held_bufs.push(cbuf);
        child_commits += 1;

        if idx % 2 == 0 {
            last_parent_pixels = make_adaptive_mixed_frame(pw, ph, pw, (idx as u8) + 10);
            let pbuf = h.app.create_shm_buffer(
                pw as i32,
                ph as i32,
                wl_shm::Format::Argb8888,
                &last_parent_pixels,
            );
            parent.surface.attach(Some(&pbuf.wl_buffer), 0, 0);
            parent.surface.damage_buffer(0, 0, pw as i32, ph as i32);
            parent.surface.commit();
            held_bufs.push(pbuf);
            parent_commits += 1;
        }
        h.app.flush();

        h.pump_until(
            DEFAULT_TIMEOUT,
            &format!("video subsurface frame {idx} delivered and ACKed"),
            |h| {
                h.host
                    .surface_record(&host_child_id)
                    .and_then(|rec| rec.buffer.as_ref())
                    .is_some_and(|b| b.commit_count >= child_commits)
                    && h.host
                        .toplevel_buffer(0)
                        .is_some_and(|b| b.commit_count >= parent_commits)
                    && h.server.state().in_flight_frame_count() == 0
                    && !h.server.state().has_encode_in_flight()
            },
        );
    }

    // Verify child entered AV1 video mode and encoded multiple AV1 frames,
    // while parent toplevel never entered AV1 and remained bit-exact lossless.
    let encoded_av1_frames = h.server.state().video_frames_encoded();
    assert!(
        encoded_av1_frames >= 4,
        "Expected >= 4 AV1 frames on child subsurface after enter_frames=4, got {encoded_av1_frames}."
    );
    let server_surface_ids: Vec<_> = h.server.state().object_map.keys().copied().collect();
    let active_video_surfaces: Vec<_> = server_surface_ids
        .iter()
        .copied()
        .filter(|&sid| h.server.state().is_surface_in_video_mode(sid))
        .collect();
    assert_eq!(
        active_video_surfaces.len(),
        1,
        "Exactly the child video subsurface (and NOT the parent UI toplevel) must be in AV1 mode: {active_video_surfaces:?}"
    );
    let child_server_id = active_video_surfaces[0];

    let snap_parent = h.host.toplevel_buffer(0).expect("Missing parent buffer.");
    assert_eq!(
        snap_parent.pixels, last_parent_pixels,
        "Parent crisp-UI toplevel must remain 100% bit-exact lossless while child streams AV1."
    );

    let snap_child_av1 = h
        .host
        .surface_record(&host_child_id)
        .unwrap()
        .buffer
        .as_ref()
        .expect("Missing child AV1 buffer.");
    assert_eq!(
        snap_child_av1.buffer_damage,
        vec![Rectangle::new((0, 0).into(), (i32::MAX, i32::MAX).into())],
        "Decoded AV1 frame must emit full buffer_damage on MockHost."
    );
    let av1_psnr = rgb_psnr(&last_video_pixels, &snap_child_av1.pixels);
    assert!(
        av1_psnr > 28.0,
        "Decoded AV1 subsurface PSNR must be > 28 dB, got {av1_psnr:.2} dB."
    );
    assert!(
        snap_child_av1
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 0xFF),
        "Decoded AV1 pixels must set alpha to 0xFF."
    );

    // Pause video updates: after `exit_idle_ms` (1000 ms), wprsd must exit AV1,
    // drop the encoder, and snap the child subsurface to bit-exact native lossless!
    let expected_idle_child_commits = child_commits + 1;
    h.pump_until(
        DEFAULT_TIMEOUT,
        "idle native-resolution lossless refresh after AV1 pause",
        |h| {
            h.server.state().video_idle_lossless_refreshes() == 1
                && !h.server.state().is_surface_in_video_mode(child_server_id)
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
                && h.host
                    .surface_record(&host_child_id)
                    .and_then(|rec| rec.buffer.as_ref())
                    .is_some_and(|b| b.commit_count >= expected_idle_child_commits)
        },
    );

    let snap_child_lossless = h
        .host
        .surface_record(&host_child_id)
        .unwrap()
        .buffer
        .as_ref()
        .expect("Missing child buffer after idle lossless refresh.");
    assert_eq!(
        snap_child_lossless.pixels, last_video_pixels,
        "Idle lossless refresh after AV1 pause must restore 100% bit-exact native pixels."
    );

    // Follow-up tiny edit on the child subsurface after idle refresh must diff
    // incrementally against the coherent ShadowBuffer with 100% bit-exact pixels.
    let mut edited_video = last_video_pixels;
    patch_ui_rect(
        &mut edited_video,
        cw,
        32,
        32,
        16,
        16,
        [0x10, 0xF0, 0x20, 0xFF],
        [0xF0, 0x10, 0xE0, 0xFF],
    );
    let edit_buf = h.app.create_shm_buffer(
        cw as i32,
        ch as i32,
        wl_shm::Format::Xrgb8888,
        &edited_video,
    );
    child.surface.attach(Some(&edit_buf.wl_buffer), 0, 0);
    child.surface.damage_buffer(32, 32, 16, 16);
    child.surface.commit();
    h.app.flush();
    held_bufs.push(edit_buf);
    let expected_edit_commits = expected_idle_child_commits + 1;

    h.pump_until(
        DEFAULT_TIMEOUT,
        "post-idle incremental speshka edit on child subsurface",
        |h| {
            h.host
                .surface_record(&host_child_id)
                .and_then(|rec| rec.buffer.as_ref())
                .is_some_and(|b| b.commit_count >= expected_edit_commits)
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );

    let snap_child_edit = h
        .host
        .surface_record(&host_child_id)
        .unwrap()
        .buffer
        .as_ref()
        .expect("Missing child buffer after post-idle edit.");
    assert_eq!(
        snap_child_edit.pixels, edited_video,
        "Incremental speshka diff after AV1 idle lossless refresh must be 100% bit-exact."
    );
    assert_eq!(
        h.server.state().video_frames_encoded(),
        encoded_av1_frames,
        "Post-idle small UI edit must not re-enter AV1 video mode."
    );

    drop(held_bufs);
}

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn e2e_flattened_surface_subrect_av1_region_tracking_and_idle_refresh() {
    let options = ClientOptions {
        compression_mode: CompressionMode::hybrid_default(),
        tile_cache_l2: TileCacheConfig::DEFAULT,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::new("subrect-av1-region-tracking", options);
    assert!(h.server.state().peer_supports_av1());

    h.server
        .state_mut()
        .set_adaptive_hybrid_config(AdaptiveHybridConfig {
            enabled: false,
            ..AdaptiveHybridConfig::default()
        })
        .unwrap();
    h.server
        .state_mut()
        .set_video_mode_config(VideoModeConfig {
            enabled: true,
            enter_frames: 4,
            min_fps: 1,
            exit_idle_ms: 1_000,
            max_bandwidth_bps: 0,
            max_encoder_threads: 2,
            preset: 12,
            ..VideoModeConfig::default()
        })
        .unwrap();

    // Flattened 1024x768 desktop surface with crisp lossless UI around the
    // borders/corners and an embedded 384x256 photographic video at (256, 256).
    let (w, ht) = (1024usize, 768usize);
    let (vx, vy, vw, vh) = (256usize, 256usize, 384usize, 256usize);
    let blit_video = |desktop: &mut [u8], frame_idx: usize| {
        let video = make_opaque_video_frame(vw, vh, frame_idx);
        for y in 0..vh {
            let src_off = y * vw * 4;
            let dst_off = ((vy + y) * w + vx) * 4;
            desktop[dst_off..dst_off + vw * 4].copy_from_slice(&video[src_off..src_off + vw * 4]);
        }
    };
    let extract_subrect = |desktop: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vw * vh * 4);
        for y in 0..vh {
            let off = ((vy + y) * w + vx) * 4;
            out.extend_from_slice(&desktop[off..off + vw * 4]);
        }
        out
    };
    let assert_outside_bit_exact = |got: &[u8], expected: &[u8], label: &str| {
        for y in 0..ht {
            for x in 0..w {
                if !(x >= vx && x < vx + vw && y >= vy && y < vy + vh) {
                    let off = (y * w + x) * 4;
                    assert_eq!(
                        &got[off..off + 4],
                        &expected[off..off + 4],
                        "{label}: pixel ({x},{y}) outside video sub-rect was corrupted",
                    );
                }
            }
        }
    };

    let mut desktop = make_adaptive_mixed_frame(w, ht, w, 1);
    blit_video(&mut desktop, 0);
    let (toplevel, buf0) = map_initial_toplevel(
        &mut h,
        "Nested Desktop With Embedded Video",
        "org.wprs.e2e.video.subrect",
        None,
        w as i32,
        ht as i32,
        &desktop,
    );
    let mut held_bufs: Vec<AppShmBuffer> = vec![buf0];
    h.pump_until(
        DEFAULT_TIMEOUT,
        "initial flattened desktop frame settled",
        |h| {
            h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );

    let mut commits = h.host.toplevel_buffer(0).unwrap().commit_count;

    // Stream 8 video frames inside (256, 256, 384, 256) (only 12.5% of the
    // 1024x768 surface, well below full-surface `min_dirty_pct = 30%`).
    // Alternate full-surface and tight Wayland damage to exercise both the
    // damage-containment fast path and the outside-rect strip scan.
    for idx in 1..=8usize {
        blit_video(&mut desktop, idx);
        let buf = h
            .app
            .create_shm_buffer(w as i32, ht as i32, wl_shm::Format::Argb8888, &desktop);
        toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
        if idx % 2 == 0 {
            toplevel.surface.damage_buffer(0, 0, w as i32, ht as i32);
        } else {
            toplevel
                .surface
                .damage_buffer(vx as i32, vy as i32, vw as i32, vh as i32);
        }
        toplevel.surface.commit();
        h.app.flush();
        held_bufs.push(buf);
        commits += 1;

        h.pump_until(
            DEFAULT_TIMEOUT,
            &format!("sub-rect video frame {idx} delivered and ACKed"),
            |h| {
                h.host
                    .toplevel_buffer(0)
                    .is_some_and(|b| b.commit_count >= commits)
                    && h.server.state().in_flight_frame_count() == 0
                    && !h.server.state().has_encode_in_flight()
            },
        );
    }

    // 1. Verify wprsd entered sub-rect AV1 mode for `(256, 256, 384, 256)` (NOT full surface).
    let expected_rect = VideoRect {
        x: vx as u32,
        y: vy as u32,
        width: vw as u32,
        height: vh as u32,
    };
    let active_regions: Vec<_> = h
        .server
        .state()
        .object_map
        .keys()
        .copied()
        .filter_map(|sid| {
            h.server
                .state()
                .surface_active_video_region(sid)
                .map(|r| (sid, r))
        })
        .collect();
    assert_eq!(
        active_regions.len(),
        1,
        "Expected exactly one active video surface: {active_regions:?}",
    );
    let (server_sid, active_region) = active_regions[0];
    assert_eq!(
        active_region,
        ActiveVideoRegion::SubRect(expected_rect),
        "Flattened desktop must lock onto SubRect(256, 256, 384, 256), not FullSurface.",
    );
    let av1_frames_before_ui = h.server.state().video_frames_encoded();
    assert!(
        av1_frames_before_ui >= 4,
        "Expected >= 4 sub-rect AV1 frames after enter_frames=4, got {av1_frames_before_ui}.",
    );

    // 2. Verify wprsc composited AV1 inside `(256, 256, 384, 256)` while keeping
    //    surrounding lossless UI 100% bit-exact AND posting tight `damage_buffer`.
    let snap_av1 = h.host.toplevel_buffer(0).expect("Missing AV1 host buffer.");
    assert_eq!(
        snap_av1.buffer_damage,
        vec![Rectangle::new(
            (vx as i32, vy as i32).into(),
            (vw as i32, vh as i32).into(),
        )],
        "Sub-rect AV1 frame must emit tight wl_surface.damage_buffer covering only (256,256,384,256).",
    );
    assert_outside_bit_exact(&snap_av1.pixels, &desktop, "during sub-rect AV1");
    let sub_psnr = rgb_psnr(
        &extract_subrect(&desktop),
        &extract_subrect(&snap_av1.pixels),
    );
    assert!(
        sub_psnr > 28.0,
        "Decoded sub-rect AV1 PSNR must be > 28 dB, got {sub_psnr:.2} dB.",
    );

    // 3. Single-frame UI update outside `(256, 256, 384, 256)` (corner clock/terminal
    //    patch at `(16, 16, 64, 32)`) alongside video motion must fall back cleanly
    //    to lossless incremental `speshka` without dropping or corrupting UI pixels,
    //    and stay in sub-rect AV1 mode so the next video-only frame resumes AV1!
    patch_ui_rect(
        &mut desktop,
        w,
        16,
        16,
        64,
        32,
        [0x15, 0xE5, 0x35, 0xFF],
        [0xF0, 0x20, 0xC0, 0xFF],
    );
    blit_video(&mut desktop, 9);
    let ui_buf = h
        .app
        .create_shm_buffer(w as i32, ht as i32, wl_shm::Format::Argb8888, &desktop);
    toplevel.surface.attach(Some(&ui_buf.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, w as i32, ht as i32);
    toplevel.surface.commit();
    h.app.flush();
    held_bufs.push(ui_buf);
    commits += 1;

    h.pump_until(
        DEFAULT_TIMEOUT,
        "mixed UI-outside-subrect incremental speshka frame delivered",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|b| b.commit_count >= commits)
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );

    assert_eq!(
        h.server.state().video_frames_encoded(),
        av1_frames_before_ui + 1,
        "Commit with disjoint UI changes outside video sub-rect must keep encoding sub-rect AV1 alongside lossless speshka tiles.",
    );
    assert_eq!(
        h.server.state().surface_active_video_region(server_sid),
        Some(ActiveVideoRegion::SubRect(expected_rect)),
        "Single-frame UI update outside sub-rect must keep SubRect AV1 armed.",
    );
    let snap_ui = h
        .host
        .toplevel_buffer(0)
        .expect("Missing host buffer after UI update.");
    assert_outside_bit_exact(&snap_ui.pixels, &desktop, "after corner UI update");

    // Next video-only commit resumes AV1 seamlessly (forced keyframe) while
    // preserving the newly updated corner UI patch 100% bit-exact!
    blit_video(&mut desktop, 10);
    let resume_buf =
        h.app
            .create_shm_buffer(w as i32, ht as i32, wl_shm::Format::Argb8888, &desktop);
    toplevel.surface.attach(Some(&resume_buf.wl_buffer), 0, 0);
    toplevel
        .surface
        .damage_buffer(vx as i32, vy as i32, vw as i32, vh as i32);
    toplevel.surface.commit();
    h.app.flush();
    held_bufs.push(resume_buf);
    commits += 1;

    h.pump_until(
        DEFAULT_TIMEOUT,
        "sub-rect AV1 resumed after single-frame UI fallback",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|b| b.commit_count >= commits)
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );
    assert_eq!(
        h.server.state().video_frames_encoded(),
        av1_frames_before_ui + 2,
        "Video-only commit after disjoint UI update must keep streaming sub-rect AV1.",
    );
    let snap_resumed = h
        .host
        .toplevel_buffer(0)
        .expect("Missing host buffer after AV1 resume.");
    assert_eq!(
        snap_resumed.buffer_damage,
        vec![Rectangle::new(
            (vx as i32, vy as i32).into(),
            (vw as i32, vh as i32).into(),
        )],
    );
    assert_outside_bit_exact(&snap_resumed.pixels, &desktop, "after AV1 resume");
    let resume_psnr = rgb_psnr(
        &extract_subrect(&desktop),
        &extract_subrect(&snap_resumed.pixels),
    );
    assert!(
        resume_psnr > 28.0,
        "Resumed sub-rect AV1 PSNR must be > 28 dB, got {resume_psnr:.2} dB.",
    );

    // 4. Pause video updates -> idle lossless refresh must exit sub-rect AV1,
    //    refresh ONLY the tiles covering `(256, 256, 384, 256)`, and restore
    //    100% bit-exact pixels across the entire 1024x768 desktop surface.
    let expected_idle_commits = commits + 1;
    h.pump_until(
        DEFAULT_TIMEOUT,
        "scoped idle lossless refresh after sub-rect AV1 pause",
        |h| {
            h.server.state().video_idle_lossless_refreshes() == 1
                && h.server
                    .state()
                    .surface_active_video_region(server_sid)
                    .is_none()
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|b| b.commit_count >= expected_idle_commits)
        },
    );

    let snap_idle = h
        .host
        .toplevel_buffer(0)
        .expect("Missing host buffer after idle lossless refresh.");
    assert!(
        !snap_idle.buffer_damage.is_empty()
            && snap_idle.buffer_damage.iter().all(|r| {
                r.loc.x >= vx as i32
                    && r.loc.y >= vy as i32
                    && r.loc.x + r.size.w <= (vx + vw) as i32
                    && r.loc.y + r.size.h <= (vy + vh) as i32
            }),
        "Scoped idle lossless refresh damage must stay strictly within (256,256,384,256), got {:?}",
        snap_idle.buffer_damage,
    );
    assert_eq!(
        snap_idle.pixels, desktop,
        "Scoped idle lossless refresh must restore 100% bit-exact pixels across the entire desktop.",
    );

    drop(held_bufs);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_video_codec_negotiation_empty_client_codecs_stays_on_speshka() {
    let options = ClientOptions {
        compression_mode: CompressionMode::hybrid_default(),
        tile_cache_l2: TileCacheConfig::DEFAULT,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::with_config(
        "video-codec-negotiation-empty",
        options,
        E2eConfig {
            supported_video_codecs: Vec::new(),
            ..E2eConfig::default()
        },
    );

    assert!(
        !h.server.state().peer_supports_av1(),
        "wprsd must disable AV1 when client advertises empty supported_video_codecs."
    );
    let caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("Capabilities must be received after handshake.");
    assert!(
        caps.supported_video_codecs.is_empty(),
        "Capabilities.supported_video_codecs must advertise empty intersection when client supports no codecs."
    );

    // Enable aggressive video_mode thresholds that would immediately enter AV1
    // if the client had advertised AV1 support.
    h.server
        .state_mut()
        .set_adaptive_hybrid_config(AdaptiveHybridConfig {
            enabled: false,
            ..AdaptiveHybridConfig::default()
        })
        .unwrap();
    h.server
        .state_mut()
        .set_video_mode_config(VideoModeConfig {
            enabled: true,
            enter_frames: 4,
            min_fps: 1,
            exit_idle_ms: 500,
            max_bandwidth_bps: 0,
            max_encoder_threads: 2,
            preset: 12,
            ..VideoModeConfig::default()
        })
        .unwrap();

    let (pw, ph) = (512usize, 512usize);
    let parent_frame0 = make_adaptive_mixed_frame(pw, ph, pw, 1);
    let (parent, _parent_buf0) = map_initial_toplevel(
        &mut h,
        "No-AV1 Client Video Subsurface",
        "org.wprs.e2e.video.no_av1",
        None,
        pw as i32,
        ph as i32,
        &parent_frame0,
    );
    let host_parent_id = h.host.toplevel_surface(0).id();

    let (cw, ch) = (384usize, 256usize);
    let child = h.app.create_subsurface(&parent.surface, 64, 128, false);
    child.subsurface.place_above(&parent.surface);

    let mut held_bufs: Vec<AppShmBuffer> = Vec::new();
    let video0 = make_opaque_video_frame(cw, ch, 0);
    let child_buf0 =
        h.app
            .create_shm_buffer(cw as i32, ch as i32, wl_shm::Format::Xrgb8888, &video0);
    child.surface.attach(Some(&child_buf0.wl_buffer), 0, 0);
    child.surface.damage_buffer(0, 0, cw as i32, ch as i32);
    child.surface.commit();
    parent.surface.commit();
    h.app.flush();
    held_bufs.push(child_buf0);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "child video subsurface mapped without AV1",
        |h| {
            let z = h.host.toplevel_z_order(0);
            z.len() == 2
                && z.iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.buffer.is_some())
                })
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );

    let host_child_id = h
        .host
        .toplevel_z_order(0)
        .iter()
        .find(|id| **id != host_parent_id)
        .cloned()
        .expect("Expected child subsurface ID in host z-order.");

    let base_child_commits = h
        .host
        .surface_record(&host_child_id)
        .unwrap()
        .buffer
        .as_ref()
        .unwrap()
        .commit_count;
    let mut last_video_pixels = video0;
    for idx in 1..=8usize {
        last_video_pixels = make_opaque_video_frame(cw, ch, idx);
        let cbuf = h.app.create_shm_buffer(
            cw as i32,
            ch as i32,
            wl_shm::Format::Xrgb8888,
            &last_video_pixels,
        );
        child.surface.attach(Some(&cbuf.wl_buffer), 0, 0);
        child.surface.damage_buffer(0, 0, cw as i32, ch as i32);
        child.surface.commit();
        h.app.flush();
        held_bufs.push(cbuf);
        let expected_commits = base_child_commits + idx;

        h.pump_until(
            DEFAULT_TIMEOUT,
            &format!("speshka frame {idx} delivered and ACKed"),
            |h| {
                h.host
                    .surface_record(&host_child_id)
                    .and_then(|rec| rec.buffer.as_ref())
                    .is_some_and(|b| b.commit_count >= expected_commits)
                    && h.server.state().in_flight_frame_count() == 0
                    && !h.server.state().has_encode_in_flight()
            },
        );
    }

    assert_eq!(
        h.server.state().video_frames_encoded(),
        0,
        "wprsd must stay on speshka when client advertised no video codecs."
    );
    assert!(
        h.server
            .state()
            .object_map
            .keys()
            .all(|&sid| !h.server.state().is_surface_in_video_mode(sid)),
        "No surface may enter AV1 video mode when client did not advertise VideoCodec::Av1."
    );
    let snap = h
        .host
        .surface_record(&host_child_id)
        .unwrap()
        .buffer
        .as_ref()
        .expect("Missing child speshka buffer.");
    let psnr = rgb_psnr(&last_video_pixels, &snap.pixels);
    assert!(
        psnr > 28.0,
        "Speshka fallback frames must render cleanly with PSNR > 28 dB, got {psnr:.2} dB."
    );

    drop(held_bufs);
}

#[cfg(not(feature = "av1"))]
#[test]
#[cfg_attr(miri, ignore)]
fn e2e_server_without_av1_ignores_client_av1_advertisement() {
    let options = ClientOptions {
        compression_mode: CompressionMode::hybrid_default(),
        tile_cache_l2: TileCacheConfig::DEFAULT,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::with_config(
        "server-without-av1-ignores-client-av1",
        options,
        E2eConfig {
            supported_video_codecs: vec![VideoCodec::Av1],
            ..E2eConfig::default()
        },
    );

    assert!(
        !h.server.state().peer_supports_av1(),
        "wprsd compiled without `av1` must never enable AV1 even when a client advertises VideoCodec::Av1."
    );
    let caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("Capabilities must be received after handshake.");
    assert!(
        caps.supported_video_codecs.is_empty(),
        "wprsd compiled without `av1` must advertise empty video codecs."
    );

    h.server
        .state_mut()
        .set_video_mode_config(VideoModeConfig {
            enabled: true,
            enter_frames: 4,
            min_fps: 1,
            max_bandwidth_bps: 0,
            ..VideoModeConfig::default()
        })
        .unwrap();

    let (w, ht) = (384usize, 256usize);
    let mut last_pixels = make_opaque_video_frame(w, ht, 0);
    let (win, _buf0) = map_initial_toplevel(
        &mut h,
        "Server Without AV1",
        "org.wprs.e2e.video.server_no_av1",
        None,
        w as i32,
        ht as i32,
        &last_pixels,
    );
    let mut held_bufs: Vec<AppShmBuffer> = Vec::new();
    let base_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    for idx in 1..=6usize {
        last_pixels = make_opaque_video_frame(w, ht, idx);
        let buf =
            h.app
                .create_shm_buffer(w as i32, ht as i32, wl_shm::Format::Xrgb8888, &last_pixels);
        win.surface.attach(Some(&buf.wl_buffer), 0, 0);
        win.surface.damage_buffer(0, 0, w as i32, ht as i32);
        win.surface.commit();
        h.app.flush();
        held_bufs.push(buf);
        let expected_commits = base_commits + idx;
        h.pump_until(DEFAULT_TIMEOUT, "speshka frame delivered", |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|b| b.commit_count >= expected_commits)
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        });
    }

    assert_eq!(h.server.state().video_frames_encoded(), 0);
    let snap = h.host.toplevel_buffer(0).expect("Missing toplevel buffer.");
    let psnr = rgb_psnr(&last_pixels, &snap.pixels);
    assert!(
        psnr > 28.0,
        "Non-AV1 server must keep delivering clean speshka frames, got PSNR {psnr:.2} dB."
    );
    drop(held_bufs);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_displace_existing_client_resyncs_and_cleanly_exits_old_client() {
    const KEY_B: u32 = 48;

    let mut h = E2eHarness::with_default_options("displace-active");

    let top_pixels1 = make_pattern_frame(256, 192, 111);
    let (toplevel, _top_buf1) = map_initial_toplevel(
        &mut h,
        "Displaced Window",
        "org.wprs.e2e.displace",
        None,
        256,
        192,
        &top_pixels1,
    );
    let app_surface_id = toplevel.surface.id();

    let sub = h.app.create_subsurface(&toplevel.surface, 20, 28, true);
    let sub_pixels1 = make_pattern_frame(80, 64, 112);
    let sub_buf1 = h
        .app
        .create_shm_buffer(80, 64, wl_shm::Format::Argb8888, &sub_pixels1);
    sub.surface.attach(Some(&sub_buf1.wl_buffer), 0, 0);
    sub.surface.damage_buffer(0, 0, 80, 64);
    sub.surface.commit();
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "initial toplevel + subsurface synced to first host",
        |h| {
            let z = h.host.toplevel_z_order(0);
            z.len() == 2
                && z.iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.buffer.is_some())
                })
        },
    );

    // Focus keyboard on host #1 so displacement must trigger `wl_keyboard.leave`
    // via `handle_disconnect` strictly before resyncing onto host #2.
    let first_host_surface = h.host.toplevel_surface(0);
    h.host.keyboard_focus(Some(&first_host_surface));
    h.pump_until(DEFAULT_TIMEOUT, "keyboard enter on first host", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
            )
        })
    });

    // Connect wprsc #2 while wprsc #1 is still live and attached.
    let (mut old_client, mut old_host, _old_host_client) =
        h.displace_client_on_fresh_host(ClientOptions::default());

    // 1. Displaced wprsc #1 observes transport closure with `DisconnectReason::Displaced`
    //    and tears down its host windows cleanly on drop.
    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !old_client.state.is_transport_closed() {
        old_client.pump();
        old_host.dispatch();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for displaced wprsc #1 to observe transport closure.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    let reason = old_client
        .state
        .disconnect_reason()
        .expect("Displaced wprsc #1 must record DisconnectReason::Displaced.");
    assert_eq!(reason, DisconnectReason::Displaced);
    assert!(!reason.should_reconnect());

    old_client.close();
    let teardown_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while old_host.toplevel_count() > 0 {
        old_host.dispatch();
        assert!(
            Instant::now() < teardown_deadline,
            "Timed out waiting for displaced wprsc #1 to tear down host #1 toplevels.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(old_host.toplevel_count(), 0);

    // 2. wprsd ran full disconnect cleanup (`wl_keyboard.leave`) before
    //    resyncing the toplevel + subsurface bit-exact onto host #2.
    h.pump_until(
        DEFAULT_TIMEOUT,
        "resynced toplevel + subsurface and disconnect keyboard leave after displacement",
        |h| {
            let saw_leave = h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Leave { surface_id, .. } if *surface_id == app_surface_id
                )
            });
            if !saw_leave || h.host.toplevel_count() != 1 {
                return false;
            }
            let z = h.host.toplevel_z_order(0);
            z.len() == 2
                && z.iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.buffer.is_some())
                })
        },
    );

    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("Displaced Window"),
    );
    assert_eq!(
        h.host.toplevel_app_id(0).as_deref(),
        Some("org.wprs.e2e.displace"),
    );
    let new_host_parent_id = h.host.toplevel_surface(0).id();
    let new_z = h.host.toplevel_z_order(0).to_vec();
    assert_eq!(new_z[0], new_host_parent_id);
    let new_host_sub_id = new_z[1].clone();
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Resynced toplevel buffer missing.")
            .pixels,
        top_pixels1,
    );
    let new_sub_rec = h
        .host
        .surface_record(&new_host_sub_id)
        .expect("Resynced subsurface record missing.");
    assert_eq!(new_sub_rec.subsurface_location, Some((20, 28)));
    assert_eq!(
        new_sub_rec
            .buffer
            .as_ref()
            .expect("Resynced subsurface buffer missing.")
            .pixels,
        sub_pixels1,
    );

    // 3. Subsequent frame commits and pointer + keyboard input work on host #2.
    let top_pixels2 = make_pattern_frame(256, 192, 113);
    let prev_commits = h
        .host
        .toplevel_buffer(0)
        .expect("Resynced toplevel buffer missing.")
        .commit_count;
    let _top_buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        256,
        192,
        (0, 0, 256, 192),
        &top_pixels2,
        prev_commits + 1,
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Post-displacement toplevel buffer missing.")
            .pixels,
        top_pixels2,
    );

    let new_host_surface = h.host.toplevel_surface(0);
    h.host.pointer_motion(&new_host_surface, 64.0, 48.0);
    h.pump_until(DEFAULT_TIMEOUT, "post-displacement pointer enter", |h| {
        h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::Enter { surface_id, x, y, .. }
                    if *surface_id == app_surface_id
                        && (*x - 64.0).abs() < 1e-3
                        && (*y - 48.0).abs() < 1e-3
            )
        })
    });

    h.host.keyboard_focus(Some(&new_host_surface));
    h.pump_until(DEFAULT_TIMEOUT, "post-displacement keyboard enter", |h| {
        h.app
            .state
            .keyboard_events
            .iter()
            .filter(|ev| matches!(ev, AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id))
            .count()
            >= 2
    });
    h.host.keyboard_key(KEY_B, true);
    h.host.keyboard_key(KEY_B, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "post-displacement key press and release",
        |h| {
            let saw_press = h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Key {
                        key: KEY_B,
                        pressed: true,
                        ..
                    }
                )
            });
            let saw_release = h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Key {
                        key: KEY_B,
                        pressed: false,
                        ..
                    }
                )
            });
            saw_press && saw_release
        },
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_no_force_and_server_policy_reject_second_client_without_disrupting_active() {
    const KEY_B: u32 = 48;

    // Part A: Incoming `--no-force` (`force: false`) is rejected by default
    // server while wprsc #1 stays connected and responsive.
    {
        let mut h = E2eHarness::with_default_options("no-force-e2e");
        let frame1 = make_pattern_frame(192, 144, 121);
        let (toplevel, _buf1) = map_initial_toplevel(
            &mut h,
            "No-Force Window",
            "org.wprs.e2e.no_force",
            None,
            192,
            144,
            &frame1,
        );
        let app_surface_id = toplevel.surface.id();

        let mut rejected_host = MockHost::new();
        let err = h
            .try_connect_extra_client(
                &mut rejected_host,
                ClientOptions::default(),
                ClientConnectOptions {
                    force: false,
                    ..Default::default()
                },
            )
            .err()
            .expect("Incoming --no-force client must be rejected.");
        assert_eq!(err, DisconnectReason::AlreadyConnected);
        assert!(!err.should_reconnect());

        // Active client remains healthy: new frame + keyboard roundtrip succeed.
        let frame2 = make_pattern_frame(192, 144, 122);
        let prev_commits = h
            .host
            .toplevel_buffer(0)
            .expect("Frame 1 buffer missing.")
            .commit_count;
        let _buf2 = commit_toplevel_frame(
            &mut h,
            &toplevel,
            192,
            144,
            (0, 0, 192, 144),
            &frame2,
            prev_commits + 1,
        );
        assert_eq!(
            h.host
                .toplevel_buffer(0)
                .expect("Frame 2 buffer missing.")
                .pixels,
            frame2,
        );
        let active_client = h.client.as_ref().expect("Active wprsc must stay present.");
        assert!(!active_client.state.is_transport_closed());
        assert_eq!(active_client.state.disconnect_reason(), None);

        let host_surface = h.host.toplevel_surface(0);
        h.host.keyboard_focus(Some(&host_surface));
        h.pump_until(DEFAULT_TIMEOUT, "active host keyboard enter", |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
                )
            })
        });
        h.host.keyboard_key(KEY_B, true);
        h.host.keyboard_key(KEY_B, false);
        h.pump_until(DEFAULT_TIMEOUT, "active host key roundtrip", |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Key {
                        key: KEY_B,
                        pressed: false,
                        ..
                    }
                )
            })
        });
    }

    // Part B: Server `--no-force-disconnect` (`allow_force_disconnect: false`)
    // rejects even a `force: true` client while active, then allows attachment
    // after clean disconnect.
    {
        let mut h = E2eHarness::with_server_options(
            "server-no-force-e2e",
            ClientOptions::default(),
            ServerOptions {
                allow_force_disconnect: false,
                allow_local_shm: false,
            },
        );
        let frame1 = make_pattern_frame(192, 144, 131);
        let (toplevel, _buf1) = map_initial_toplevel(
            &mut h,
            "Protected Window",
            "org.wprs.e2e.server_no_force",
            None,
            192,
            144,
            &frame1,
        );

        let mut rejected_host = MockHost::new();
        let err = h
            .try_connect_extra_client(
                &mut rejected_host,
                ClientOptions::default(),
                ClientConnectOptions {
                    force: true,
                    ..Default::default()
                },
            )
            .err()
            .expect("Server disallowing force-disconnect must reject second client.");
        assert_eq!(err, DisconnectReason::AlreadyConnected);

        // Active client stays undisturbed and receives a fresh frame.
        let frame2 = make_pattern_frame(192, 144, 132);
        let prev_commits = h
            .host
            .toplevel_buffer(0)
            .expect("Frame 1 buffer missing.")
            .commit_count;
        let _buf2 = commit_toplevel_frame(
            &mut h,
            &toplevel,
            192,
            144,
            (0, 0, 192, 144),
            &frame2,
            prev_commits + 1,
        );
        assert_eq!(
            h.host
                .toplevel_buffer(0)
                .expect("Frame 2 buffer missing.")
                .pixels,
            frame2,
        );

        // Once wprsc #1 disconnects cleanly, wprsc #2 attaches and resyncs.
        h.disconnect_client();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsd detached after clean disconnect",
            |h| !h.server.state().serializer.other_end_connected(),
        );
        h.reconnect_client_on_fresh_host(ClientOptions::default());
        h.pump_until(
            DEFAULT_TIMEOUT,
            "resynced window on replacement host",
            |h| {
                h.host.toplevel_count() == 1
                    && h.host
                        .toplevel_buffer(0)
                        .is_some_and(|buf| buf.pixels == frame2)
            },
        );
    }
}

#[cfg(not(miri))]
struct ChildGuard {
    child: Option<std::process::Child>,
}

#[cfg(not(miri))]
impl ChildGuard {
    fn new(child: std::process::Child) -> Self {
        Self { child: Some(child) }
    }

    fn pid(&self) -> u32 {
        self.child
            .as_ref()
            .expect("ChildGuard child already waited.")
            .id()
    }

    fn send_sigterm_and_wait(&mut self) -> std::process::ExitStatus {
        let mut child = self.child.take().expect("ChildGuard child already waited.");
        let pid = nix::unistd::Pid::from_raw(
            i32::try_from(child.id()).expect("child PID must fit in i32"),
        );
        nix::sys::signal::kill(pid, nix::sys::signal::Signal::SIGTERM)
            .unwrap_or_else(|err| panic!("Failed to send SIGTERM to wprsd (pid {pid}): {err}"));
        let deadline = Instant::now() + DEFAULT_TIMEOUT;
        loop {
            if let Some(status) = child.try_wait().expect("Failed waiting on wprsd child.") {
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "Timed out waiting for wprsd (pid {pid}) to exit after SIGTERM."
            );
            thread::sleep(Duration::from_millis(5));
        }
    }
}

#[cfg(not(miri))]
impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(not(miri))]
struct SystemdTempDir {
    path: std::path::PathBuf,
}

#[cfg(not(miri))]
impl SystemdTempDir {
    fn new(tag: &str) -> Self {
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::AtomicU64;

        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let base = std::env::temp_dir();
        let pid = std::process::id();
        loop {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("wprs-sd-e2e-{pid}-{id}-{tag}"));
            match std::fs::create_dir(&path) {
                Ok(()) => {
                    // Explicit 0o700 so a concurrent `bind_user_socket` `umask(0o177)`
                    // window in parallel test threads can never leave this dir non-traversable.
                    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700))
                        .expect("Failed to chmod temp E2E dir.");
                    return Self { path };
                },
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("Failed to create temp dir {}: {err}", path.display()),
            }
        }
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

#[cfg(not(miri))]
impl Drop for SystemdTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(not(miri))]
fn wait_for_notify_datagram(
    notify_rx: &std::os::unix::net::UnixDatagram,
    seen: &mut Vec<String>,
    expected: &str,
    timeout: Duration,
) {
    let deadline = Instant::now() + timeout;
    let mut buf = [0u8; 512];
    loop {
        if seen.iter().any(|msg| msg == expected) {
            return;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            panic!("Timed out waiting for sd_notify {expected:?}; received datagrams: {seen:?}");
        };
        notify_rx
            .set_read_timeout(Some(remaining.min(Duration::from_millis(200))))
            .expect("Failed to set notify socket read timeout.");
        match notify_rx.recv(&mut buf) {
            Ok(n) => {
                let msg = String::from_utf8(buf[..n].to_vec())
                    .expect("sd_notify datagram must be valid UTF-8.");
                seen.push(msg);
            },
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {},
            Err(err) => panic!("Error reading sd_notify datagram: {err}"),
        }
    }
}

#[cfg(not(miri))]
fn verify_remote_app_frame_through_external_wprsd(
    wayland_sock: &std::path::Path,
    transport_sock: &std::path::Path,
    shm_dir: &std::path::Path,
    seed: u8,
) -> (
    crate::remote_app::RemoteApp,
    crate::harness::WprscNode,
    MockHost,
) {
    let app_stream = std::os::unix::net::UnixStream::connect(wayland_sock)
        .expect("Failed to connect RemoteApp to inherited Wayland socket.");
    let mut app = crate::remote_app::RemoteApp::from_socket(app_stream, shm_dir.to_path_buf());

    let mut host = MockHost::new();
    let (mut client, _host_client) = crate::harness::WprscNode::try_connect(
        transport_sock,
        &mut host,
        ClientOptions::default(),
        ClientConnectOptions::default(),
    )
    .expect("Failed to connect WprscNode to external wprsd.");

    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !app.state.is_ready() || client.state.capabilities.get(Duration::ZERO).is_none() {
        app.pump();
        client.pump();
        host.dispatch();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for RemoteApp globals and WprscNode capabilities."
        );
        thread::sleep(Duration::from_millis(1));
    }

    let toplevel = app.create_toplevel("Systemd Activated Window", "org.wprs.e2e.systemd", None);
    let xdg_id = toplevel.xdg_surface.id();
    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !app
        .state
        .toplevel_configures
        .iter()
        .any(|cfg| cfg.xdg_surface_id == xdg_id)
    {
        app.pump();
        client.pump();
        host.dispatch();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for initial xdg_surface configure from external wprsd."
        );
        thread::sleep(Duration::from_millis(1));
    }
    let serial = app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_id)
        .unwrap()
        .serial;
    toplevel.xdg_surface.ack_configure(serial);

    let pixels = make_pattern_frame(128, 96, seed);
    let buf = app.create_shm_buffer(128, 96, wl_shm::Format::Argb8888, &pixels);
    toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 128, 96);
    toplevel.surface.commit();
    app.flush();

    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !host
        .toplevel_buffer(0)
        .is_some_and(|snap| snap.width == 128 && snap.height == 96 && snap.pixels == pixels)
    {
        app.pump();
        client.pump();
        host.dispatch();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for bit-exact frame through external wprsd."
        );
        thread::sleep(Duration::from_millis(1));
    }

    drop(buf);
    toplevel.destroy();
    app.flush();
    (app, client, host)
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_systemd_socket_activation_notify_watchdog_and_restart() {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixDatagram;
    use std::os::unix::net::UnixListener;
    use std::os::unix::process::CommandExt;
    use std::process::Command;

    let temp_dir = SystemdTempDir::new("sd-activation");
    let transport_sock = temp_dir.path().join("wprs.sock");
    let wayland_sock = temp_dir.path().join("wprs-activated");
    let notify_sock = temp_dir.path().join("notify.sock");
    let missing_cfg = temp_dir.path().join("nonexistent.ron");

    // Service manager binds both sockets and retains ownership across restarts.
    let manager_transport = UnixListener::bind(&transport_sock).unwrap();
    let manager_wayland = UnixListener::bind(&wayland_sock).unwrap();
    let notify_rx = UnixDatagram::bind(&notify_sock).unwrap();

    // Executable probe script acting as the XWayland backend to inspect what
    // child processes inherit from `wprsd`. Read `/proc/self/status` first with
    // POSIX shell builtins instead of spawning `grep` against `/proc/$$/status`:
    // across `vfork()`, `dash` blocks all catchable signals in the parent and
    // then restores an empty mask (`rt_sigprocmask(SIG_SETMASK, [])`), so a
    // spawned `grep` racing ahead of the restore observes a transiently
    // non-zero `SigBlk`, and any earlier external command (`env`, `readlink`)
    // would wipe inherited blocked signals before the probe reads them.
    let probe_script = temp_dir.path().join("probe_xwayland.sh");
    let probe_done = temp_dir.path().join("probe.done");
    let probe_env = temp_dir.path().join("probe.env");
    let probe_fds = temp_dir.path().join("probe.fds");
    let probe_sigblk = temp_dir.path().join("probe.sigblk");
    std::fs::write(
        &probe_script,
        format!(
            concat!(
                "#!/bin/sh\n",
                "while IFS= read -r line; do case \"$line\" in SigBlk:*) printf '%s\\n' \"$line\" > '{}'; break ;; esac; done < /proc/self/status\n",
                "env > '{}'\n",
                ": > '{}'\n",
                "for fd in 3 4; do [ -e \"/proc/$$/fd/$fd\" ] && readlink \"/proc/$$/fd/$fd\" >> '{}' || true; done\n",
                "touch '{}'\n",
                "exec sleep 60\n",
            ),
            probe_sigblk.display(),
            probe_env.display(),
            probe_fds.display(),
            probe_fds.display(),
            probe_done.display(),
        ),
    )
    .unwrap();
    std::fs::set_permissions(&probe_script, std::fs::Permissions::from_mode(0o755)).unwrap();

    let spawn_activated_wprsd = |xwayland_args: &[&str]| -> ChildGuard {
        let src_transport = manager_transport.as_raw_fd();
        let src_wayland = manager_wayland.as_raw_fd();
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg("export LISTEN_PID=$$ WATCHDOG_PID=$$; exec \"$@\"")
            .arg("--")
            .arg(crate::harness::workspace_bin("wprsd"))
            .arg("--config-file")
            .arg(&missing_cfg)
            .args(xwayland_args)
            .env("XDG_RUNTIME_DIR", temp_dir.path())
            .env("LISTEN_FDS", "2")
            .env("LISTEN_FDNAMES", "wprs:wayland")
            .env("NOTIFY_SOCKET", &notify_sock)
            .env("WATCHDOG_USEC", "200000")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        // SAFETY:
        // Operation: `CommandExt::pre_exec` with `libc::fcntl(F_DUPFD_CLOEXEC)`
        // and `libc::dup2`.
        // Contract: Only async-signal-safe syscalls execute in the forked child
        // before `exec`. `fcntl` and `dup2` are async-signal-safe per POSIX
        // `signal-safety(7)`. Moving both source fds to temporary slots `>= 10`
        // with `FD_CLOEXEC` avoids any collision with target slots `3`/`4` and
        // guarantees `dup2` clears `FD_CLOEXEC` on fds `3` and `4`.
        unsafe {
            cmd.pre_exec(move || {
                let tmp_t = nix::libc::fcntl(src_transport, nix::libc::F_DUPFD_CLOEXEC, 10);
                if tmp_t < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                let tmp_w = nix::libc::fcntl(src_wayland, nix::libc::F_DUPFD_CLOEXEC, 10);
                if tmp_w < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if nix::libc::dup2(tmp_t, 3) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if nix::libc::dup2(tmp_w, 4) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        ChildGuard::new(
            cmd.spawn()
                .expect("Failed to spawn socket-activated wprsd."),
        )
    };

    // --- Run 1: full socket activation, notify, watchdog, child hygiene, SIGTERM ---
    {
        let probe_path_str = probe_script.to_str().unwrap();
        let mut wprsd = spawn_activated_wprsd(&[
            "--xwayland",
            "xwayland-satellite",
            "--xwayland-path",
            probe_path_str,
        ]);
        let _pid = wprsd.pid();

        let mut seen = Vec::new();
        wait_for_notify_datagram(
            &notify_rx,
            &mut seen,
            "READY=1\nSTATUS=Listening (detached)",
            DEFAULT_TIMEOUT,
        );

        // Lazy activation: query the dynamically pre-bound X11 display via the
        // control socket and connect to trigger the XWayland probe script.
        let control_sock = temp_dir.path().join("wprsd-ctrl.sock");
        let ctrl_deadline = Instant::now() + DEFAULT_TIMEOUT;
        while !control_sock.exists() {
            assert!(
                Instant::now() < ctrl_deadline,
                "Timed out waiting for wprsd control socket."
            );
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            !probe_done.exists(),
            "XWayland backend must remain unspawned until an X11 client connects."
        );
        let mut ctrl_stream = UnixStream::connect(&control_sock).unwrap();
        ctrl_stream.set_read_timeout(Some(DEFAULT_TIMEOUT)).unwrap();
        std::io::Write::write_all(&mut ctrl_stream, b"{\"cmd\":\"info\"}\n").unwrap();
        let mut info_line = String::new();
        std::io::BufRead::read_line(&mut std::io::BufReader::new(ctrl_stream), &mut info_line)
            .unwrap();
        let info_resp: serde_json::Value = serde_json::from_str(&info_line).unwrap();
        let info_payload: serde_json::Value =
            serde_json::from_str(info_resp["payload"].as_str().unwrap()).unwrap();
        let x11_display = info_payload["xwayland_display"].as_u64().unwrap() as u32;
        let _x11_trigger = UnixStream::connect(format!("/tmp/.X11-unix/X{x11_display}")).unwrap();

        // Verify XWayland child observed scrubbed systemd env, FD_CLOEXEC on
        // inherited listening sockets, derived WAYLAND_DISPLAY, and unblocked signals.
        let deadline = Instant::now() + DEFAULT_TIMEOUT;
        while !probe_done.exists() {
            assert!(
                Instant::now() < deadline,
                "Timed out waiting for XWayland probe script to complete."
            );
            thread::sleep(Duration::from_millis(5));
        }
        let child_env = std::fs::read_to_string(&probe_env).unwrap();
        assert!(
            child_env
                .lines()
                .any(|l| l == "WAYLAND_DISPLAY=wprs-activated"),
            "Expected derived WAYLAND_DISPLAY=wprs-activated in child env:\n{child_env}"
        );
        for scrubbed in [
            "LISTEN_PID=",
            "LISTEN_FDS=",
            "LISTEN_FDNAMES=",
            "NOTIFY_SOCKET=",
            "WATCHDOG_USEC=",
            "WATCHDOG_PID=",
        ] {
            assert!(
                !child_env.lines().any(|l| l.starts_with(scrubbed)),
                "Child process unexpectedly inherited {scrubbed}:\n{child_env}"
            );
        }
        let leaked_fds = std::fs::read_to_string(&probe_fds).unwrap();
        assert!(
            !leaked_fds.contains("socket:"),
            "Child process inherited listening socket fd(s): {leaked_fds:?}"
        );
        let sigblk_line = std::fs::read_to_string(&probe_sigblk).unwrap();
        let sigblk_hex = sigblk_line
            .trim()
            .strip_prefix("SigBlk:")
            .expect("Missing SigBlk line.")
            .trim();
        let sigblk_mask = u64::from_str_radix(sigblk_hex, 16).unwrap();
        let sigint_bit = 1u64 << (nix::libc::SIGINT as u32 - 1);
        let sigterm_bit = 1u64 << (nix::libc::SIGTERM as u32 - 1);
        assert_eq!(
            sigblk_mask & (sigint_bit | sigterm_bit),
            0,
            "Child process inherited blocked SIGINT/SIGTERM: SigBlk={sigblk_hex}"
        );

        // Connect real RemoteApp + WprscNode over the pre-bound sockets.
        let (app, client, host) = verify_remote_app_frame_through_external_wprsd(
            &wayland_sock,
            &transport_sock,
            temp_dir.path(),
            41,
        );
        wait_for_notify_datagram(
            &notify_rx,
            &mut seen,
            "STATUS=Client attached",
            DEFAULT_TIMEOUT,
        );
        wait_for_notify_datagram(&notify_rx, &mut seen, "WATCHDOG=1", DEFAULT_TIMEOUT);

        // Detaching client updates live STATUS back to detached.
        seen.clear();
        client.close();
        drop(host);
        drop(app);
        wait_for_notify_datagram(
            &notify_rx,
            &mut seen,
            "STATUS=Listening (detached)",
            DEFAULT_TIMEOUT,
        );

        // SIGTERM triggers STOPPING=1 and clean exit 0.
        let status = wprsd.send_sigterm_and_wait();
        assert!(
            status.success(),
            "wprsd exited non-zero on SIGTERM: {status:?}"
        );
        wait_for_notify_datagram(&notify_rx, &mut seen, "STOPPING=1", DEFAULT_TIMEOUT);
    }

    // Both systemd-owned sockets MUST remain bound on disk without `.lock` files.
    assert!(transport_sock.exists());
    assert!(wayland_sock.exists());
    assert!(!wayland_sock.with_extension("lock").exists());

    // --- Run 2: restart wprsd reusing the exact same parent-held listener fds ---
    {
        let mut wprsd2 = spawn_activated_wprsd(&["--xwayland", "disabled"]);
        let mut seen = Vec::new();
        wait_for_notify_datagram(
            &notify_rx,
            &mut seen,
            "READY=1\nSTATUS=Listening (detached)",
            DEFAULT_TIMEOUT,
        );

        let (app2, client2, host2) = verify_remote_app_frame_through_external_wprsd(
            &wayland_sock,
            &transport_sock,
            temp_dir.path(),
            83,
        );
        wait_for_notify_datagram(
            &notify_rx,
            &mut seen,
            "STATUS=Client attached",
            DEFAULT_TIMEOUT,
        );

        client2.close();
        drop(host2);
        drop(app2);

        let status = wprsd2.send_sigterm_and_wait();
        assert!(
            status.success(),
            "Restarted wprsd exited non-zero on SIGTERM: {status:?}"
        );
        wait_for_notify_datagram(&notify_rx, &mut seen, "STOPPING=1", DEFAULT_TIMEOUT);
    }

    assert!(transport_sock.exists());
    assert!(wayland_sock.exists());
    drop((manager_transport, manager_wayland, notify_rx));
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wprsd_cli_wayland_fd_and_socket_preservation() {
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixDatagram;
    use std::os::unix::net::UnixListener;
    use std::os::unix::process::CommandExt;
    use std::process::Command;

    let temp_dir = SystemdTempDir::new("cli-wayland-fd");
    let transport_sock = temp_dir.path().join("wprs.sock");
    let wayland_sock = temp_dir.path().join("custom-wl.sock");
    let notify_sock = temp_dir.path().join("notify.sock");
    let missing_cfg = temp_dir.path().join("nonexistent.ron");

    let manager_wayland = UnixListener::bind(&wayland_sock).unwrap();
    let notify_rx = UnixDatagram::bind(&notify_sock).unwrap();
    let src_wayland = manager_wayland.as_raw_fd();

    let mut cmd = Command::new(crate::harness::workspace_bin("wprsd"));
    cmd.arg("--config-file")
        .arg(&missing_cfg)
        .arg("--socket")
        .arg(&transport_sock)
        .arg("--wayland-fd")
        .arg("4")
        .arg("--xwayland")
        .arg("disabled")
        .env("XDG_RUNTIME_DIR", temp_dir.path())
        .env("NOTIFY_SOCKET", &notify_sock)
        .env_remove("LISTEN_PID")
        .env_remove("LISTEN_FDS")
        .env_remove("LISTEN_FDNAMES")
        .env_remove("WATCHDOG_USEC")
        .env_remove("WATCHDOG_PID")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // SAFETY:
    // Operation: `CommandExt::pre_exec` with `libc::fcntl(F_DUPFD_CLOEXEC)` and
    // `libc::dup2`.
    // Contract: Only POSIX async-signal-safe syscalls execute before `exec`;
    // moving `src_wayland` to slot `>= 10` before `dup2(..., 4)` prevents fd
    // collisions and clears `FD_CLOEXEC` on fd `4`.
    unsafe {
        cmd.pre_exec(move || {
            let tmp_w = nix::libc::fcntl(src_wayland, nix::libc::F_DUPFD_CLOEXEC, 10);
            if tmp_w < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if nix::libc::dup2(tmp_w, 4) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let mut wprsd = ChildGuard::new(
        cmd.spawn()
            .expect("Failed to spawn wprsd with --wayland-fd."),
    );
    let mut seen = Vec::new();
    wait_for_notify_datagram(
        &notify_rx,
        &mut seen,
        "READY=1\nSTATUS=Listening (detached)",
        DEFAULT_TIMEOUT,
    );

    let (app, client, host) = verify_remote_app_frame_through_external_wprsd(
        &wayland_sock,
        &transport_sock,
        temp_dir.path(),
        97,
    );
    wait_for_notify_datagram(
        &notify_rx,
        &mut seen,
        "STATUS=Client attached",
        DEFAULT_TIMEOUT,
    );

    client.close();
    drop(host);
    drop(app);

    let status = wprsd.send_sigterm_and_wait();
    assert!(
        status.success(),
        "wprsd (--wayland-fd) exited non-zero on SIGTERM: {status:?}"
    );
    wait_for_notify_datagram(&notify_rx, &mut seen, "STOPPING=1", DEFAULT_TIMEOUT);

    // Pre-bound Wayland socket passed via `--wayland-fd` MUST NOT be unlinked.
    assert!(wayland_sock.exists());
    assert!(!wayland_sock.with_extension("lock").exists());
    drop((manager_wayland, notify_rx));
}

#[test]
#[cfg(not(miri))]
fn e2e_wprsc_auto_reconnect_across_stall_and_wprsd_restart() {
    const KEY_A: u32 = 30;
    const KEY_B: u32 = 48;

    let mut h =
        E2eHarness::with_auto_reconnect("auto-reconnect-restart", ClientOptions::default(), true);
    assert_eq!(h.client.as_ref().unwrap().state.connected_sessions(), 1);
    assert_eq!(h.client.as_ref().unwrap().state.reconnect_attempts(), 0);
    assert!(!h.client.as_ref().unwrap().state.is_transport_stopped());

    // Map a remote window and verify bit-exact pixels + keyboard input.
    let pixels1 = make_pattern_frame(192, 128, 31);
    let (toplevel1, _buf1) = map_initial_toplevel(
        &mut h,
        "Before Stall",
        "org.wprs.e2e.reconn",
        None,
        192,
        128,
        &pixels1,
    );
    let app_surface1_id = toplevel1.surface.id();
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Initial toplevel buffer missing.")
            .pixels,
        pixels1,
    );

    let host_surface1 = h.host.toplevel_surface(0);
    h.host.keyboard_focus(Some(&host_surface1));
    h.pump_until(DEFAULT_TIMEOUT, "initial keyboard enter", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface1_id
            )
        })
    });
    h.host.keyboard_key(KEY_A, true);
    h.host.keyboard_key(KEY_A, false);
    h.pump_until(DEFAULT_TIMEOUT, "initial KEY_A press/release", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_A,
                    pressed: false,
                    ..
                }
            )
        })
    });

    // Part A: Deterministic heartbeat stall timeout -> wprsc keeps the mapped
    // host toplevel in place with a `[reconnecting] ` title prefix, stays alive
    // on the SAME MockHost Wayland connection, and automatically reconnects to
    // the SAME wprsd #1 so RemoteApp #1's window re-binds in place with the
    // exact same host WlSurface/XdgToplevel identity, bit-exact pixels, and
    // working keyboard input.
    let initial_surface_id = h.host.toplevel_surface_id(0);
    let initial_xdg_id = h.host.toplevel_xdg_id(0);
    let commits_before_stall = h.host.toplevel_buffer(0).unwrap().commit_count;
    let t0 = BootTime::now();
    assert_eq!(
        h.client.as_mut().unwrap().state.drive_heartbeat_tick(t0),
        HeartbeatTickAction::Continue,
    );
    assert_eq!(
        h.client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(t0 + constants::STALL_TIMEOUT),
        HeartbeatTickAction::TimedOut,
    );
    assert!(h.client.as_ref().unwrap().state.is_transport_closed());
    assert!(!h.client.as_ref().unwrap().state.is_transport_stopped());
    assert_eq!(
        h.client.as_ref().unwrap().state.disconnect_reason(),
        Some(DisconnectReason::StallTimeout),
    );
    h.host.dispatch();
    assert_eq!(
        h.host.toplevel_count(),
        1,
        "Configured host toplevel must stay mapped in place on retryable disconnect.",
    );
    assert_eq!(h.host.toplevel_surface_id(0), initial_surface_id);
    assert_eq!(h.host.toplevel_xdg_id(0), initial_xdg_id);
    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("[reconnecting] Before Stall"),
    );

    h.pump_until(
        DEFAULT_TIMEOUT,
        "auto-reconnect after stall timeout and in-place window rebind",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.connected_sessions() == 2
                && !client.state.is_transport_closed()
                && client.state.capabilities.get(Duration::ZERO).is_some()
                && client.state.initial_sync_completed_sessions() >= 2
                && client.state.preserved_surface_count() == 0
                && h.host.toplevel_count() == 1
                && h.host.toplevel_title(0).as_deref() == Some("Before Stall")
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|b| b.commit_count > commits_before_stall)
        },
    );
    assert!(h.client.as_ref().unwrap().state.reconnect_attempts() >= 1);
    assert_eq!(h.host.toplevel_surface_id(0), initial_surface_id);
    assert_eq!(h.host.toplevel_xdg_id(0), initial_xdg_id);
    assert_eq!(h.host.toplevel_title(0).as_deref(), Some("Before Stall"));
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Resynced toplevel buffer after stall reconnect missing.")
            .pixels,
        pixels1,
    );

    // Keyboard input works immediately on the re-bound focused window (replayed
    // keyboard enter restores remote focus without moving host focus).
    h.pump_until(DEFAULT_TIMEOUT, "post-stall replayed keyboard enter", |h| {
        h.app
            .state
            .keyboard_events
            .iter()
            .filter(|ev| matches!(ev, AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface1_id))
            .count()
            >= 2
    });
    h.host.keyboard_key(KEY_B, true);
    h.host.keyboard_key(KEY_B, false);
    h.pump_until(DEFAULT_TIMEOUT, "post-stall KEY_B release", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_B,
                    pressed: false,
                    ..
                }
            )
        })
    });

    // Part B: Kill wprsd #1 completely, verify wprsc preserves the host window
    // while retrying in backoff, then bring up wprsd #2 (distinct
    // `server_instance_id`) on the SAME socket path and verify wprsc tears down
    // the old preserved window immediately on Capabilities and maps wprsd #2's
    // fresh window with a distinct host object ID!
    drop(toplevel1);
    let attempts_before_restart = h.client.as_ref().unwrap().state.reconnect_attempts();
    h.stop_server();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc detects wprsd #1 shutdown, preserves window, and retries in backoff",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.is_transport_closed()
                && !client.state.is_transport_stopped()
                && h.host.toplevel_count() == 1
                && h.host.toplevel_title(0).as_deref() == Some("[reconnecting] Before Stall")
                && client.state.reconnect_attempts() > attempts_before_restart
        },
    );
    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("[reconnecting] Before Stall"),
    );

    h.start_restarted_server(ServerOptions::default());
    h.wait_for_reconnected_session(CompressionMode::default(), TileCacheConfig::DEFAULT);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc tears down old preserved window on restarted server Capabilities",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.preserved_surface_count() == 0 && h.host.toplevel_count() == 0
        },
    );
    assert_eq!(h.client.as_ref().unwrap().state.connected_sessions(), 3);
    assert!(!h.client.as_ref().unwrap().state.is_transport_closed());

    let pixels2 = make_pattern_frame(160, 96, 73);
    let (toplevel2, _buf2) = map_initial_toplevel(
        &mut h,
        "After Restart",
        "org.wprs.e2e.reconn2",
        None,
        160,
        96,
        &pixels2,
    );
    let app_surface2_id = toplevel2.surface.id();
    assert_ne!(h.host.toplevel_surface_id(0), initial_surface_id);
    assert_ne!(h.host.toplevel_xdg_id(0), initial_xdg_id);
    assert_eq!(h.host.toplevel_title(0).as_deref(), Some("After Restart"));
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Restarted wprsd #2 toplevel buffer missing.")
            .pixels,
        pixels2,
    );

    let host_surface2 = h.host.toplevel_surface(0);
    h.host.keyboard_focus(Some(&host_surface2));
    h.pump_until(DEFAULT_TIMEOUT, "wprsd #2 keyboard enter", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface2_id
            )
        })
    });
    h.host.keyboard_key(KEY_A, true);
    h.host.keyboard_key(KEY_A, false);
    h.pump_until(DEFAULT_TIMEOUT, "wprsd #2 KEY_A release", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_A,
                    pressed: false,
                    ..
                }
            )
        })
    });
}

#[test]
#[cfg(not(miri))]
fn e2e_wprsc_auto_reconnect_stops_on_displaced_and_no_force() {
    let mut h =
        E2eHarness::with_auto_reconnect("auto-reconnect-displaced", ClientOptions::default(), true);
    let pixels = make_pattern_frame(128, 96, 47);
    let (_toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Displaced Auto",
        "org.wprs.e2e.disp",
        None,
        128,
        96,
        &pixels,
    );
    assert_eq!(h.host.toplevel_count(), 1);

    // 1. `--no-force` with `auto_reconnect = true` fails immediately with
    //    `DisconnectReason::AlreadyConnected` without entering backoff.
    let mut rejected_host = MockHost::new();
    let no_force_config = ReconnectConfig {
        endpoint: TransportEndpoint::Unix(h.socket_path()),
        fallback_endpoint: None,
        allow_insecure_tcp: false,
        tcp_bbr: false,
        quic_dialer: None,
        connect_options: ClientConnectOptions {
            force: false,
            ..Default::default()
        },
        auto_reconnect: true,
        standby_on_displace: false,
        on_displace_command: None,
        control_socket_path: None,
        initial_backoff: Duration::from_millis(20),
        max_backoff: Duration::from_millis(100),
        stability_window: Duration::from_secs(5),
        heartbeat_interval: Duration::from_secs(60),
    };
    let reject_err = crate::harness::WprscNode::connect_with_reconnect_config(
        &mut rejected_host,
        ClientOptions::default(),
        no_force_config,
    )
    .err()
    .expect("--no-force must fail immediately against an occupied wprsd.");
    assert_eq!(reject_err, DisconnectReason::AlreadyConnected);
    assert!(!reject_err.should_reconnect());
    assert_eq!(h.client.as_ref().unwrap().state.connected_sessions(), 1);
    assert_eq!(h.client.as_ref().unwrap().state.reconnect_attempts(), 0);

    // 2. Displacing wprsc #1 (which has auto_reconnect = true) with wprsc #2
    //    must stop wprsc #1 permanently with `DisconnectReason::Displaced`,
    //    tear down host #1's windows, and NEVER ping-pong against wprsc #2.
    let (mut old_client, mut old_host, _old_host_client) =
        h.displace_client_on_fresh_host(ClientOptions::default());

    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !old_client.state.is_transport_stopped() || old_host.toplevel_count() > 0 {
        old_client.pump();
        old_host.dispatch();
        h.pump_once();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for displaced auto-reconnect wprsc #1 to stop and tear down windows.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        old_client.state.disconnect_reason(),
        Some(DisconnectReason::Displaced),
    );
    assert!(old_client.state.is_transport_closed());
    assert_eq!(old_client.state.reconnect_attempts(), 0);
    assert_eq!(old_client.state.connected_sessions(), 1);
    assert_eq!(old_host.toplevel_count(), 0);

    // Pump both clients past multiple 20 ms backoff intervals and verify zero
    // reconnect attempts from displaced wprsc #1 and an undisturbed wprsc #2.
    let observe_until = Instant::now() + Duration::from_millis(150);
    while Instant::now() < observe_until {
        old_client.pump();
        old_host.dispatch();
        h.pump_once();
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(old_client.state.reconnect_attempts(), 0);
    assert_eq!(old_client.state.connected_sessions(), 1);
    assert!(old_client.state.is_transport_stopped());
    assert!(h.server.state().serializer.other_end_connected());
    assert!(!h.client.as_ref().unwrap().state.is_transport_closed());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc #2 receives resynced toplevel",
        |h| h.host.toplevel_count() == 1 && h.host.toplevel_buffer(0).is_some(),
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("wprsc #2 toplevel buffer missing.")
            .pixels,
        pixels,
    );

    old_client.close();

    // 3. With `auto_reconnect = false`, even a retryable server shutdown stops
    //    the client immediately without attempting any reconnect.
    let mut no_retry =
        E2eHarness::with_auto_reconnect("no-auto-reconnect-stop", ClientOptions::default(), false);
    no_retry.stop_server();
    no_retry.pump_until(
        DEFAULT_TIMEOUT,
        "no-auto-reconnect client stops immediately on server close",
        |h| h.client.as_ref().unwrap().state.is_transport_stopped(),
    );
    let no_retry_state = &no_retry.client.as_ref().unwrap().state;
    assert_eq!(no_retry_state.reconnect_attempts(), 0);
    assert_eq!(no_retry_state.connected_sessions(), 1);
    assert!(no_retry_state.is_transport_closed());
    assert!(
        no_retry_state
            .disconnect_reason()
            .is_some_and(|r| r.should_reconnect())
    );
}

#[test]
#[cfg(not(miri))]
fn e2e_wprsc_auto_reconnect_waits_for_wprsd_startup() {
    let temp_dir = SystemdTempDir::new("auto-reconnect-startup");
    let socket_path = temp_dir.path().join("wprs.sock");

    // With auto_reconnect disabled, connecting before wprsd exists fails immediately.
    let mut fail_host = MockHost::new();
    let fail_cfg = ReconnectConfig {
        endpoint: TransportEndpoint::Unix(socket_path.clone()),
        fallback_endpoint: None,
        allow_insecure_tcp: false,
        tcp_bbr: false,
        quic_dialer: None,
        connect_options: ClientConnectOptions::default(),
        auto_reconnect: false,
        standby_on_displace: false,
        on_displace_command: None,
        control_socket_path: None,
        initial_backoff: Duration::from_millis(20),
        max_backoff: Duration::from_millis(100),
        stability_window: Duration::from_secs(5),
        heartbeat_interval: Duration::from_secs(60),
    };
    let err = crate::harness::WprscNode::connect_with_reconnect_config(
        &mut fail_host,
        ClientOptions::default(),
        fail_cfg,
    )
    .err()
    .expect("--no-auto-reconnect must fail immediately when socket does not exist.");
    assert!(matches!(err, DisconnectReason::TransportError(_)));

    // With auto_reconnect enabled, wprsc starts cleanly in backoff mode before
    // wprsd binds the socket, retries non-blockingly, and connects + renders
    // once wprsd starts.
    let mut host = MockHost::new();
    let cfg = ReconnectConfig {
        endpoint: TransportEndpoint::Unix(socket_path.clone()),
        fallback_endpoint: None,
        allow_insecure_tcp: false,
        tcp_bbr: false,
        quic_dialer: None,
        connect_options: ClientConnectOptions::default(),
        auto_reconnect: true,
        standby_on_displace: false,
        on_displace_command: None,
        control_socket_path: None,
        initial_backoff: Duration::from_millis(20),
        max_backoff: Duration::from_millis(100),
        stability_window: Duration::from_secs(5),
        heartbeat_interval: Duration::from_secs(60),
    };
    let (mut client, _host_client) = crate::harness::WprscNode::connect_with_reconnect_config(
        &mut host,
        ClientOptions::default(),
        cfg,
    )
    .expect("auto-reconnect wprsc should start waiting for wprsd.");
    assert!(client.state.is_transport_closed());
    assert!(!client.state.is_transport_stopped());
    assert_eq!(client.state.connected_sessions(), 0);

    let retry_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while client.state.reconnect_attempts() == 0 {
        client.pump();
        host.dispatch();
        assert!(
            Instant::now() < retry_deadline,
            "Timed out waiting for startup reconnect attempt while wprsd is absent.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert!(!client.state.is_transport_stopped());

    // Now start wprsd + RemoteApp on that socket path.
    let mut server =
        crate::harness::WprsdNode::new_with_options(&socket_path, ServerOptions::default());
    let (server_app_sock, client_app_sock) =
        std::os::unix::net::UnixStream::pair().expect("UnixStream::pair failed.");
    server.insert_app_client(server_app_sock);
    let mut app =
        crate::remote_app::RemoteApp::from_socket(client_app_sock, temp_dir.path().to_path_buf());

    let connect_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while client.state.connected_sessions() != 1
        || client.state.capabilities.get(Duration::ZERO).is_none()
        || server.state().outputs.is_empty()
        || !app.state.is_ready()
    {
        app.pump();
        server.pump();
        client.pump();
        host.dispatch();
        assert!(
            Instant::now() < connect_deadline,
            "Timed out waiting for wprsc to connect after wprsd started.",
        );
        thread::sleep(Duration::from_millis(1));
    }

    let toplevel = app.create_toplevel("Startup Reconnect", "org.wprs.e2e.startup", None);
    let xdg_id = toplevel.xdg_surface.id();
    let cfg_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !app
        .state
        .toplevel_configures
        .iter()
        .any(|cfg| cfg.xdg_surface_id == xdg_id)
    {
        app.pump();
        server.pump();
        client.pump();
        host.dispatch();
        assert!(
            Instant::now() < cfg_deadline,
            "Timed out waiting for toplevel configure after startup auto-connect.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    let serial = app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == xdg_id)
        .unwrap()
        .serial;
    toplevel.xdg_surface.ack_configure(serial);

    let pixels = make_pattern_frame(128, 96, 89);
    let buf = app.create_shm_buffer(128, 96, wl_shm::Format::Argb8888, &pixels);
    toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 128, 96);
    toplevel.surface.commit();
    app.flush();

    let frame_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while host.toplevel_buffer(0).is_none() {
        app.pump();
        server.pump();
        client.pump();
        host.dispatch();
        assert!(
            Instant::now() < frame_deadline,
            "Timed out waiting for frame after startup auto-connect.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        host.toplevel_buffer(0)
            .expect("Startup auto-connect frame missing.")
            .pixels,
        pixels,
    );

    client.close();
    drop(app);
    drop(server);
    drop(host);
}

#[cfg(not(miri))]
fn make_unique_tile_frame(width: usize, height: usize, seed: u64) -> Vec<u8> {
    // Deterministic per-pixel pseudo-random texture so every 128x128 quadrant
    // across the entire frame is unique (zero intra-frame cache hits on cold
    // send) and incompressible enough to exercise real tile-cache wire savings.
    let mut pixels = vec![0u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let mut h = ((x as u64) << 32) ^ (y as u64) ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            h ^= h >> 31;
            let idx = (y * width + x) * 4;
            pixels[idx] = (h & 0xFF) as u8;
            pixels[idx + 1] = ((h >> 8) & 0xFF) as u8;
            pixels[idx + 2] = ((h >> 16) & 0xFF) as u8;
            pixels[idx + 3] = 0xFF;
        }
    }
    pixels
}

#[test]
#[cfg(not(miri))]
fn e2e_reconnect_preserves_ram_tile_cache_on_same_wprsd() {
    let mut h = E2eHarness::with_auto_reconnect(
        "reconnect-warm-tile-cache",
        ClientOptions::default(),
        true,
    );

    // Map a 512x512 multi-tile unique colorful window so initial sync populates
    // all 4x 256x256 tiles (16x unique 128x128 quadrants) in both
    // ServerTileCache and ClientTileCache with 0 intra-frame hits.
    let pixels1 = make_unique_tile_frame(512, 512, 41);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Warm Cache Window",
        "org.wprs.e2e.warmcache",
        None,
        512,
        512,
        &pixels1,
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Initial 512x512 buffer missing.")
            .pixels,
        pixels1,
    );

    // Wait until Phase-B completion has updated server tile-cache stats and
    // wprsc holds the exact matching 24-byte resume token.
    h.pump_until(
        DEFAULT_TIMEOUT,
        "initial frame commits warm RAM tile cache on server and client",
        |h| {
            let s = h.server.state().tile_cache_stats();
            let c_tok = h.client.as_ref().unwrap().state.tile_cache_resume_token();
            s.committed_seq > 0
                && s.session_id != [0u8; 16]
                && c_tok.session_id == s.session_id
                && c_tok.last_applied_seq == s.committed_seq
        },
    );

    let cold_stats = h.server.state().tile_cache_stats();
    assert!(!cold_stats.last_connect_resumed);
    assert_ne!(cold_stats.session_id, [0u8; 16]);
    assert_eq!(cold_stats.last_frame_hits, 0);
    assert!(
        cold_stats.last_frame_puts >= 4,
        "Expected cold 512x512 frame to insert >= 4 tiles into cache, got {cold_stats:?}",
    );
    let cold_wire_bytes = cold_stats.last_frame_wire_bytes;
    assert!(
        cold_wire_bytes > 500_000,
        "Cold 512x512 incompressible texture frame should exceed 500 KiB on wire, got {cold_wire_bytes}",
    );
    let initial_session_id = cold_stats.session_id;
    let initial_token = h.client.as_ref().unwrap().state.tile_cache_resume_token();
    assert_ne!(cold_stats.state_digest, 0);
    assert_eq!(
        initial_token,
        TileCacheResumeToken {
            session_id: initial_session_id,
            last_applied_seq: cold_stats.committed_seq,
            state_digest: cold_stats.state_digest,
        },
    );

    // Simulate a 1-hour laptop lid-close suspend jump RIGHT AFTER healthy
    // server activity (`oldest_unacked_sent_at == None`): a single
    // `CLOCK_BOOTTIME` tick detects timeout immediately without waiting
    // another `STALL_TIMEOUT`, keeps the host window mapped in place with a
    // `[reconnecting] ` title prefix, and preserves the 24-byte resume token.
    let initial_surface_id = h.host.toplevel_surface_id(0);
    let initial_xdg_id = h.host.toplevel_xdg_id(0);
    let commits_before_first_reconnect = h.host.toplevel_buffer(0).unwrap().commit_count;
    let wake_boot_time = BootTime::now() + Duration::from_secs(3600);
    assert_eq!(
        h.client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(wake_boot_time),
        HeartbeatTickAction::TimedOut,
    );
    assert!(h.client.as_ref().unwrap().state.is_transport_closed());
    assert_eq!(
        h.client.as_ref().unwrap().state.tile_cache_resume_token(),
        initial_token,
        "Retryable disconnect while idle must preserve the 24-byte resume token.",
    );
    h.host.dispatch();
    assert_eq!(h.host.toplevel_count(), 1);
    assert_eq!(h.host.toplevel_surface_id(0), initial_surface_id);
    assert_eq!(h.host.toplevel_xdg_id(0), initial_xdg_id);
    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("[reconnecting] Warm Cache Window"),
    );

    // Wait for auto-reconnect to the SAME wprsd and full in-place window resync.
    h.pump_until(
        DEFAULT_TIMEOUT,
        "auto-reconnect resumes warm RAM tile cache and re-binds 512x512 window in place",
        |h| {
            let client = h.client.as_ref().unwrap();
            let s = h.server.state().tile_cache_stats();
            client.state.connected_sessions() == 2
                && !client.state.is_transport_closed()
                && client.state.capabilities.get(Duration::ZERO).is_some()
                && client.state.initial_sync_completed_sessions() >= 2
                && client.state.preserved_surface_count() == 0
                && h.host.toplevel_count() == 1
                && h.host.toplevel_title(0).as_deref() == Some("Warm Cache Window")
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|b| b.commit_count > commits_before_first_reconnect)
                && s.committed_seq > initial_token.last_applied_seq
        },
    );
    assert_eq!(h.host.toplevel_surface_id(0), initial_surface_id);
    assert_eq!(h.host.toplevel_xdg_id(0), initial_xdg_id);
    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("Warm Cache Window"),
    );

    let resumed_stats = h.server.state().tile_cache_stats();
    assert!(
        resumed_stats.last_connect_resumed,
        "Same-wprsd reconnect with matching 24-byte token must resume RAM tile cache: {resumed_stats:?}",
    );
    assert_eq!(resumed_stats.session_id, initial_session_id);
    assert_eq!(
        resumed_stats.last_frame_hits, 4,
        "Reconnect resync frame must serve all 4x 256x256 tiles from cache: {resumed_stats:?}",
    );
    assert_eq!(
        resumed_stats.last_frame_puts, 0,
        "Unchanged window resync after warm resume must insert 0 new tiles: {resumed_stats:?}",
    );
    // Exact wire size: 42 B fixed header + 8 B cache_seq + 4 * 8 B compact
    // TileRects + 4 * 9 B CacheHit tiles = 118 B (vs >500 KiB cold).
    assert_eq!(
        resumed_stats.last_frame_wire_bytes, 118,
        "Warm cache-hit reconnect frame wire size mismatch (cold={cold_wire_bytes} B).",
    );
    let client_caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("Reconnected Capabilities missing.");
    assert!(client_caps.tile_cache_resumed);
    assert_eq!(client_caps.tile_cache_session_id, initial_session_id);
    assert!(
        h.client
            .as_ref()
            .unwrap()
            .state
            .last_connect_tile_cache_resumed()
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("Resumed toplevel buffer missing.")
            .pixels,
        pixels1,
    );

    // Subsequent incremental frame after warm resume stays bit-exact and keeps
    // S3-FIFO lockstep intact for a second reconnect as well.
    let mut pixels2 = pixels1.clone();
    patch_ui_rect(
        &mut pixels2,
        512,
        16,
        16,
        96,
        96,
        [0x10, 0xE0, 0x30, 0xFF],
        [0xE0, 0x20, 0x50, 0xFF],
    );
    let prev_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        512,
        512,
        (0, 0, 128, 128),
        &pixels2,
        prev_commits + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels2);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "incremental update advances lockstep cache sequence",
        |h| {
            let s = h.server.state().tile_cache_stats();
            let c_tok = h.client.as_ref().unwrap().state.tile_cache_resume_token();
            s.committed_seq > resumed_stats.committed_seq
                && c_tok.session_id == initial_session_id
                && c_tok.last_applied_seq == s.committed_seq
        },
    );
    let seq_before_second_reconnect = h.server.state().tile_cache_stats().committed_seq;
    let commits_before_second_reconnect = h.host.toplevel_buffer(0).unwrap().commit_count;

    // Second suspend-wake reconnect resumes AGAIN in place with 100% cache hits
    // and bit-exact pixels2.
    assert_eq!(
        h.client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(BootTime::now() + Duration::from_secs(7200)),
        HeartbeatTickAction::TimedOut,
    );
    h.host.dispatch();
    assert_eq!(h.host.toplevel_count(), 1);
    assert_eq!(h.host.toplevel_surface_id(0), initial_surface_id);
    assert_eq!(h.host.toplevel_xdg_id(0), initial_xdg_id);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "second warm reconnect resumes cache and renders updated pixels2 in place",
        |h| {
            let client = h.client.as_ref().unwrap();
            let s = h.server.state().tile_cache_stats();
            client.state.connected_sessions() == 3
                && !client.state.is_transport_closed()
                && client.state.initial_sync_completed_sessions() >= 3
                && client.state.preserved_surface_count() == 0
                && h.host.toplevel_count() == 1
                && h.host.toplevel_title(0).as_deref() == Some("Warm Cache Window")
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|b| b.commit_count > commits_before_second_reconnect)
                && s.committed_seq > seq_before_second_reconnect
        },
    );
    let second_stats = h.server.state().tile_cache_stats();
    assert!(second_stats.last_connect_resumed);
    assert_eq!(second_stats.session_id, initial_session_id);
    assert!(second_stats.last_frame_hits >= 4);
    assert_eq!(second_stats.last_frame_puts, 0);
    assert_eq!(h.host.toplevel_surface_id(0), initial_surface_id);
    assert_eq!(h.host.toplevel_xdg_id(0), initial_xdg_id);
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels2);
}

#[test]
#[cfg(not(miri))]
fn e2e_reconnect_resets_tile_cache_on_wprsd_restart_or_seq_mismatch() {
    let mut h = E2eHarness::with_auto_reconnect(
        "reconnect-cold-reset-cache",
        ClientOptions::default(),
        true,
    );

    let pixels1 = make_unique_tile_frame(512, 512, 53);
    let (toplevel1, _buf1) = map_initial_toplevel(
        &mut h,
        "Before Restart Cache",
        "org.wprs.e2e.coldcache",
        None,
        512,
        512,
        &pixels1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels1);
    h.pump_until(DEFAULT_TIMEOUT, "session 1 commits tile cache", |h| {
        let s = h.server.state().tile_cache_stats();
        let c_tok = h.client.as_ref().unwrap().state.tile_cache_resume_token();
        s.committed_seq > 0
            && c_tok.session_id == s.session_id
            && c_tok.last_applied_seq == s.committed_seq
    });
    let session_id_1 = h.server.state().tile_cache_stats().session_id;
    assert_ne!(session_id_1, [0u8; 16]);

    // Part A: Restart wprsd -> reconnecting wprsc sends old 24-byte token,
    // fresh wprsd rejects resume (`tile_cache_resumed == false`, new session ID),
    // client clears stale cache cleanly, and fresh window renders bit-exact.
    drop(toplevel1);
    h.stop_server();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc detects wprsd #1 exit and enters backoff",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.is_transport_closed() && !client.state.is_transport_stopped()
        },
    );

    h.start_restarted_server(ServerOptions::default());
    h.wait_for_reconnected_session(CompressionMode::default(), TileCacheConfig::DEFAULT);
    assert_eq!(h.client.as_ref().unwrap().state.connected_sessions(), 2);
    let stats_after_restart = h.server.state().tile_cache_stats();
    assert!(!stats_after_restart.last_connect_resumed);
    assert_ne!(stats_after_restart.session_id, [0u8; 16]);
    assert_ne!(stats_after_restart.session_id, session_id_1);
    assert!(
        !h.client
            .as_ref()
            .unwrap()
            .state
            .last_connect_tile_cache_resumed()
    );

    let pixels2 = make_unique_tile_frame(512, 512, 67);
    let (_toplevel2, _buf2) = map_initial_toplevel(
        &mut h,
        "After Restart Cache",
        "org.wprs.e2e.coldcache2",
        None,
        512,
        512,
        &pixels2,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels2);
    h.pump_until(DEFAULT_TIMEOUT, "wprsd #2 commits tile cache", |h| {
        h.server.state().tile_cache_stats().committed_seq > 0
    });
    let stats_s2 = h.server.state().tile_cache_stats();
    assert!(stats_s2.committed_seq >= 1);

    // Part B: Sequence/digest mismatch (client sends matching session_id_2 but
    // stale `last_applied_seq = committed_seq - 1` with wrong digest) -> wprsd
    // rejects resume, mints a new session ID, sends cold full sync, and renders
    // 100% bit-exact pixels.
    let mut seq_mismatch_host = MockHost::new();
    let (mut seq_mismatch_client, _hc_seq) = h
        .try_connect_extra_client(
            &mut seq_mismatch_host,
            ClientOptions::default(),
            ClientConnectOptions {
                force: true,
                tile_cache_l2: TileCacheConfig::DEFAULT,
                cache_resume: TileCacheResumeToken {
                    session_id: stats_s2.session_id,
                    last_applied_seq: stats_s2.committed_seq - 1,
                    state_digest: stats_s2.state_digest ^ 0xDEAD_BEEF,
                },
                allow_local_shm: false,
                ..ClientConnectOptions::default()
            },
        )
        .expect("Sequence-mismatch replacement client must attach cleanly.");

    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while seq_mismatch_host.toplevel_count() < 1
        || seq_mismatch_host.toplevel_buffer(0).is_none()
        || h.server.state().tile_cache_stats().committed_seq == 0
    {
        h.server.pump();
        seq_mismatch_client.pump();
        seq_mismatch_host.dispatch();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for cold resync after sequence mismatch.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    let stats_s3 = h.server.state().tile_cache_stats();
    assert!(!stats_s3.last_connect_resumed);
    assert_ne!(stats_s3.session_id, stats_s2.session_id);
    assert_eq!(stats_s3.last_frame_hits, 0);
    assert!(stats_s3.last_frame_puts >= 4);
    assert!(!seq_mismatch_client.state.last_connect_tile_cache_resumed());
    assert_eq!(
        seq_mismatch_host.toplevel_buffer(0).unwrap().pixels,
        pixels2
    );

    // Part C: TileCacheConfig budget mismatch (client sends matching
    // `(session_id_3, committed_seq_3)` but requests 32 MiB instead of default
    // 128 MiB) -> wprsd rejects resume, reconfigures to 32 MiB, and renders
    // 100% bit-exact pixels.
    let small_l2 = TileCacheConfig::from_l2_bytes(32 * 1024 * 1024);
    let mut cfg_mismatch_host = MockHost::new();
    let (mut cfg_mismatch_client, _hc_cfg) = h
        .try_connect_extra_client(
            &mut cfg_mismatch_host,
            ClientOptions {
                tile_cache_l2: small_l2,
                ..Default::default()
            },
            ClientConnectOptions {
                force: true,
                tile_cache_l2: small_l2,
                cache_resume: TileCacheResumeToken {
                    session_id: stats_s3.session_id,
                    last_applied_seq: stats_s3.committed_seq,
                    state_digest: stats_s3.state_digest,
                },
                allow_local_shm: false,
                ..ClientConnectOptions::default()
            },
        )
        .expect("Config-mismatch replacement client must attach cleanly.");

    let deadline2 = Instant::now() + DEFAULT_TIMEOUT;
    while cfg_mismatch_host.toplevel_count() < 1
        || cfg_mismatch_host.toplevel_buffer(0).is_none()
        || h.server.state().tile_cache_stats().committed_seq == 0
    {
        h.server.pump();
        cfg_mismatch_client.pump();
        cfg_mismatch_host.dispatch();
        assert!(
            Instant::now() < deadline2,
            "Timed out waiting for cold resync after TileCacheConfig mismatch.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    let stats_s4 = h.server.state().tile_cache_stats();
    assert!(!stats_s4.last_connect_resumed);
    assert_ne!(stats_s4.session_id, stats_s3.session_id);
    assert_eq!(h.server.state().current_tile_cache_config(), small_l2);
    assert_eq!(stats_s4.last_frame_hits, 0);
    assert!(stats_s4.last_frame_puts >= 4);
    assert!(!cfg_mismatch_client.state.last_connect_tile_cache_resumed());
    assert_eq!(
        cfg_mismatch_host.toplevel_buffer(0).unwrap().pixels,
        pixels2
    );

    cfg_mismatch_client.close();
    seq_mismatch_client.close();
}

#[test]
#[cfg(not(miri))]
fn e2e_reconnect_mid_flight_wal_rollback_warm_resumes_and_bounds_fallback() {
    let mut h =
        E2eHarness::with_auto_reconnect("reconnect-wal-rollback", ClientOptions::default(), true);

    // 1. Map a 512x512 unique-tile window (`pixels1`) and wait until client and
    //    server both commit and ACK at `seq1`.
    let pixels1 = make_unique_tile_frame(512, 512, 101);
    let (toplevel, buf1) = map_initial_toplevel(
        &mut h,
        "WAL Rollback Window",
        "org.wprs.e2e.wal_rollback",
        None,
        512,
        512,
        &pixels1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels1);
    h.pump_until(DEFAULT_TIMEOUT, "session 1 commits and acks seq1", |h| {
        let s = h.server.state().tile_cache_stats();
        let c_tok = h.client.as_ref().unwrap().state.tile_cache_resume_token();
        s.committed_seq > 0
            && c_tok.session_id == s.session_id
            && c_tok.last_applied_seq == s.committed_seq
            && c_tok.state_digest == s.state_digest
            && h.server.state().in_flight_frame_count() == 0
    });
    let stats_seq1 = h.server.state().tile_cache_stats();
    let tok1 = h.client.as_ref().unwrap().state.tile_cache_resume_token();
    assert_ne!(tok1.state_digest, 0);

    // 2. Commit 3 distinct un-ACKed in-flight frames on `wprsd` WITHOUT pumping
    //    `wprsc` so `wprsd` commits `seq1 + 1`, `seq1 + 2`, `seq1 + 3` while
    //    `wprsc`'s `ClientTileCache` stays strictly at `tok1` (`seq1`):
    //    - Frame 2: `pixels2` (4 fresh CachePuts)
    //    - Frame 3: `pixels3` (4 fresh CachePuts)
    //    - Frame 4: `buf1` (`pixels1`, 4 CacheHits bumping freq on seq1 slots)
    let pixels2 = make_unique_tile_frame(512, 512, 202);
    let pixels3 = make_unique_tile_frame(512, 512, 303);
    let buf2 = h
        .app
        .create_shm_buffer(512, 512, wl_shm::Format::Argb8888, &pixels2);
    let buf3 = h
        .app
        .create_shm_buffer(512, 512, wl_shm::Format::Argb8888, &pixels3);

    let commit_server_only = |h: &mut E2eHarness, buf: &AppShmBuffer, target_committed_seq: u64| {
        toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
        toplevel.surface.damage_buffer(0, 0, 512, 512);
        toplevel.surface.commit();
        h.app.flush();
        let deadline = Instant::now() + DEFAULT_TIMEOUT;
        while h.server.state().tile_cache_stats().committed_seq < target_committed_seq {
            h.app.pump();
            h.server.pump();
            assert!(
                Instant::now() < deadline,
                "Timed out waiting for wprsd to commit unacked seq {target_committed_seq}",
            );
            thread::sleep(Duration::from_millis(1));
        }
    };

    commit_server_only(&mut h, &buf2, stats_seq1.committed_seq + 1);
    commit_server_only(&mut h, &buf3, stats_seq1.committed_seq + 2);
    commit_server_only(&mut h, &buf1, stats_seq1.committed_seq + 3);

    let stats_ahead = h.server.state().tile_cache_stats();
    assert_eq!(stats_ahead.committed_seq, stats_seq1.committed_seq + 3);
    assert_ne!(stats_ahead.state_digest, stats_seq1.state_digest);
    // Client has not decoded frames 2..=4, so its resume token is still `tok1`.
    assert_eq!(
        h.client.as_ref().unwrap().state.tile_cache_resume_token(),
        tok1,
    );

    // 3. Simulate abrupt disconnect (`CLOCK_BOOTTIME` timeout) while 3 unacked
    //    frames are in flight -> `wprsc` auto-reconnects with `tok1` -> `wprsd`
    //    rolls back 3 frames via WAL (`seq1 + 3 -> seq1`), confirms warm resume,
    //    and resyncs `pixels1` with 4 CacheHits, 0 CachePuts, and exact pixels!
    assert_eq!(
        h.client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(BootTime::now() + Duration::from_secs(3600)),
        HeartbeatTickAction::TimedOut,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "auto-reconnect rolls back 3 unacked frames via WAL and warm-resumes",
        |h| {
            let client = h.client.as_ref().unwrap();
            let s = h.server.state().tile_cache_stats();
            client.state.connected_sessions() == 2
                && !client.state.is_transport_closed()
                && client.state.capabilities.get(Duration::ZERO).is_some()
                && h.host.toplevel_count() == 1
                && h.host.toplevel_buffer(0).is_some()
                && s.committed_seq == stats_seq1.committed_seq + 1
                && client.state.tile_cache_resume_token().last_applied_seq == s.committed_seq
                && client.state.tile_cache_resume_token().state_digest == s.state_digest
        },
    );
    let resumed_stats = h.server.state().tile_cache_stats();
    assert!(
        resumed_stats.last_connect_resumed,
        "Mid-flight 3-frame WAL rollback must warm-resume: {resumed_stats:?}",
    );
    assert_eq!(resumed_stats.session_id, stats_seq1.session_id);
    assert_eq!(
        resumed_stats.last_frame_hits, 4,
        "Post-rollback resync must serve all 4 tiles as CacheHits: {resumed_stats:?}",
    );
    assert_eq!(
        resumed_stats.last_frame_puts, 0,
        "Post-rollback resync must emit 0 CachePuts: {resumed_stats:?}",
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels1);

    // 4. Subsequent frame after WAL rollback stays in full XOR digest lockstep
    //    (FrameAck does not trigger a cold reset).
    let prev_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf4 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        512,
        512,
        (0, 0, 512, 512),
        &pixels2,
        prev_commits + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels2);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "post-rollback frame advances lockstep digest cleanly",
        |h| {
            let s = h.server.state().tile_cache_stats();
            let c_tok = h.client.as_ref().unwrap().state.tile_cache_resume_token();
            s.committed_seq > resumed_stats.committed_seq
                && c_tok.session_id == stats_seq1.session_id
                && c_tok.last_applied_seq == s.committed_seq
                && c_tok.state_digest == s.state_digest
        },
    );
    let post_rollback_stats = h.server.state().tile_cache_stats();
    assert_eq!(post_rollback_stats.session_id, stats_seq1.session_id);

    // 5. Reachable WAL seq with corrupted `state_digest` MUST cold-reset cleanly.
    //    Commit one un-ACKed frame so `post_rollback_stats.committed_seq` is
    //    explicitly present inside the WAL, then attach a replacement client
    //    claiming that exact seq with a corrupted digest.
    commit_server_only(&mut h, &buf3, post_rollback_stats.committed_seq + 1);
    let mut bad_digest_host = MockHost::new();
    let (mut bad_digest_client, _hc_bad) = h
        .try_connect_extra_client(
            &mut bad_digest_host,
            ClientOptions::default(),
            ClientConnectOptions {
                force: true,
                tile_cache_l2: TileCacheConfig::DEFAULT,
                cache_resume: TileCacheResumeToken {
                    session_id: post_rollback_stats.session_id,
                    last_applied_seq: post_rollback_stats.committed_seq,
                    state_digest: post_rollback_stats.state_digest ^ 1,
                },
                ..ClientConnectOptions::default()
            },
        )
        .expect("Corrupted-digest replacement client must attach cleanly.");

    let deadline_bad = Instant::now() + DEFAULT_TIMEOUT;
    while bad_digest_host.toplevel_count() < 1
        || bad_digest_host.toplevel_buffer(0).is_none()
        || h.server.state().tile_cache_stats().committed_seq == 0
    {
        h.server.pump();
        bad_digest_client.pump();
        bad_digest_host.dispatch();
        assert!(
            Instant::now() < deadline_bad,
            "Timed out waiting for cold reset after corrupted WAL resume digest.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    let stats_after_bad = h.server.state().tile_cache_stats();
    assert!(!stats_after_bad.last_connect_resumed);
    assert_ne!(stats_after_bad.session_id, post_rollback_stats.session_id);
    assert_eq!(stats_after_bad.last_frame_hits, 0);
    assert!(stats_after_bad.last_frame_puts >= 4);
    assert_eq!(bad_digest_host.toplevel_buffer(0).unwrap().pixels, pixels3);

    // 6. Pruned / beyond-WAL seq: commit & ACK 2 more frames on `bad_digest_client`
    //    so `FrameAck` prunes `stats_after_bad.committed_seq` out of the WAL, then
    //    attach a replacement client presenting that historic `(session_id, seq, digest)`.
    //    `wprsd` must cold-reset cleanly with bit-exact pixels.
    for (buf, expected_px) in [(&buf1, &pixels1), (&buf2, &pixels2)] {
        let prev_seq = h.server.state().tile_cache_stats().committed_seq;
        toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
        toplevel.surface.damage_buffer(0, 0, 512, 512);
        toplevel.surface.commit();
        h.app.flush();
        let deadline_adv = Instant::now() + DEFAULT_TIMEOUT;
        while h.server.state().tile_cache_stats().committed_seq <= prev_seq
            || h.server.state().in_flight_frame_count() > 0
            || bad_digest_host.toplevel_buffer(0).unwrap().pixels != *expected_px
        {
            h.app.pump();
            h.server.pump();
            bad_digest_client.pump();
            bad_digest_host.dispatch();
            assert!(
                Instant::now() < deadline_adv,
                "Timed out advancing session past pruned seq {prev_seq}.",
            );
            thread::sleep(Duration::from_millis(1));
        }
    }
    assert!(h.server.state().tile_cache_stats().committed_seq >= stats_after_bad.committed_seq + 2);

    let mut beyond_host = MockHost::new();
    let (mut beyond_client, _hc_beyond) = h
        .try_connect_extra_client(
            &mut beyond_host,
            ClientOptions::default(),
            ClientConnectOptions {
                force: true,
                tile_cache_l2: TileCacheConfig::DEFAULT,
                cache_resume: TileCacheResumeToken {
                    session_id: stats_after_bad.session_id,
                    last_applied_seq: stats_after_bad.committed_seq,
                    state_digest: stats_after_bad.state_digest,
                },
                ..ClientConnectOptions::default()
            },
        )
        .expect("Pruned-WAL replacement client must attach cleanly.");

    let deadline_beyond = Instant::now() + DEFAULT_TIMEOUT;
    while beyond_host.toplevel_count() < 1
        || beyond_host.toplevel_buffer(0).is_none()
        || h.server.state().tile_cache_stats().committed_seq == 0
    {
        h.server.pump();
        beyond_client.pump();
        beyond_host.dispatch();
        assert!(
            Instant::now() < deadline_beyond,
            "Timed out waiting for cold reset on pruned/beyond-WAL seq.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    let stats_after_beyond = h.server.state().tile_cache_stats();
    assert!(!stats_after_beyond.last_connect_resumed);
    assert_ne!(stats_after_beyond.session_id, stats_after_bad.session_id);
    assert_eq!(stats_after_beyond.last_frame_hits, 0);
    assert!(stats_after_beyond.last_frame_puts >= 4);
    assert_eq!(beyond_host.toplevel_buffer(0).unwrap().pixels, pixels2);

    beyond_client.close();
    bad_digest_client.close();
}

#[test]
#[cfg(not(miri))]
fn e2e_in_place_window_preservation_across_reconnect() {
    const KEY_A: u32 = 30;
    const KEY_B: u32 = 48;

    let mut h = E2eHarness::with_auto_reconnect_mock_host_and_backoff(
        "in-place-preserve-reconnect",
        ClientOptions {
            title_prefix: "[remote] ".to_string(),
            ..Default::default()
        },
        true,
        MockHost::with_alpha_modifier(true),
        Duration::from_millis(150),
    );

    // 1. Map Window #1 (with two synchronized `wl_subsurface` children S1 and
    //    S2, where S2 will close while detached), Window #2 (transient child
    //    via `xdg_toplevel.set_parent`), and an `xdg_popup`.
    let pixels1 = make_pattern_frame(192, 128, 17);
    let (toplevel1, _buf1) = map_initial_toplevel(
        &mut h,
        "Primary",
        "org.wprs.e2e.preserve1",
        None,
        192,
        128,
        &pixels1,
    );
    let sub1 = h.app.create_subsurface(&toplevel1.surface, 16, 20, true);
    let sub1_pixels = make_pattern_frame(64, 48, 29);
    let sub1_buf = h
        .app
        .create_shm_buffer(64, 48, wl_shm::Format::Argb8888, &sub1_pixels);
    sub1.surface.attach(Some(&sub1_buf.wl_buffer), 0, 0);
    sub1.surface.damage_buffer(0, 0, 64, 48);
    sub1.surface.commit();
    let sub2 = h.app.create_subsurface(&toplevel1.surface, 88, 20, true);
    let sub2_pixels = make_pattern_frame(48, 48, 37);
    let sub2_buf = h
        .app
        .create_shm_buffer(48, 48, wl_shm::Format::Argb8888, &sub2_pixels);
    sub2.surface.attach(Some(&sub2_buf.wl_buffer), 0, 0);
    sub2.surface.damage_buffer(0, 0, 48, 48);
    sub2.surface.commit();
    toplevel1.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives both subsurface children on window #1",
        |h| {
            h.host.toplevel_child_surface_count(0) == 2
                && h.host
                    .surface_record(&h.host.toplevel_child_surface(0, 0).id())
                    .and_then(|r| r.buffer.as_ref())
                    .is_some()
                && h.host
                    .surface_record(&h.host.toplevel_child_surface(0, 1).id())
                    .and_then(|r| r.buffer.as_ref())
                    .is_some()
        },
    );

    let pixels2 = make_pattern_frame(144, 96, 43);
    let toplevel2 = h
        .app
        .create_toplevel("Transient", "org.wprs.e2e.preserve2", None);
    toplevel2
        .xdg_toplevel
        .set_parent(Some(&toplevel1.xdg_toplevel));
    let tl2_xdg_id = toplevel2.xdg_surface.id();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "window #2 initial configure", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|c| c.xdg_surface_id == tl2_xdg_id)
    });
    let tl2_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|c| c.xdg_surface_id == tl2_xdg_id)
        .unwrap()
        .serial;
    toplevel2.xdg_surface.ack_configure(tl2_serial);
    let buf2 = h
        .app
        .create_shm_buffer(144, 96, wl_shm::Format::Argb8888, &pixels2);
    toplevel2.surface.attach(Some(&buf2.wl_buffer), 0, 0);
    toplevel2.surface.damage_buffer(0, 0, 144, 96);
    toplevel2.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host receives window #2 buffer", |h| {
        h.host.toplevel_count() == 2 && h.host.toplevel_buffer(1).is_some()
    });

    let popup = h.app.create_popup(
        &toplevel1.xdg_surface,
        PopupPlacement {
            width: 80,
            height: 40,
            anchor_x: 10,
            anchor_y: 10,
            anchor_w: 20,
            anchor_h: 20,
            offset_x: 0,
            offset_y: 0,
        },
    );
    let popup_xdg_id = popup.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "initial popup configure", |h| {
        h.app
            .state
            .popup_configures
            .iter()
            .any(|c| c.xdg_surface_id == popup_xdg_id)
    });
    let popup_serial = h
        .app
        .state
        .popup_configures
        .iter()
        .find(|c| c.xdg_surface_id == popup_xdg_id)
        .unwrap()
        .serial;
    popup.xdg_surface.ack_configure(popup_serial);
    let popup_pixels = make_pattern_frame(80, 40, 61);
    let popup_buf = h
        .app
        .create_shm_buffer(80, 40, wl_shm::Format::Argb8888, &popup_pixels);
    popup.surface.attach(Some(&popup_buf.wl_buffer), 0, 0);
    popup.surface.damage_buffer(0, 0, 80, 40);
    popup.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host receives popup buffer", |h| {
        h.host.popup_count() == 1 && h.host.popup_buffer(0).is_some()
    });

    let host_tl1_surface = h.host.toplevel_surface(0);
    let host_tl1_surface_id = h.host.toplevel_surface_id(0);
    let host_tl1_xdg_id = h.host.toplevel_xdg_id(0);
    let child_a_id = h.host.toplevel_child_surface(0, 0).id();
    let child_b_id = h.host.toplevel_child_surface(0, 1).id();
    let (host_sub1_id, host_sub2_id) = if h
        .host
        .surface_record(&child_a_id)
        .unwrap()
        .buffer
        .as_ref()
        .unwrap()
        .width
        == 64
    {
        (child_a_id, child_b_id)
    } else {
        (child_b_id, child_a_id)
    };
    assert_eq!(
        h.host
            .surface_record(&host_sub1_id)
            .unwrap()
            .buffer
            .as_ref()
            .unwrap()
            .width,
        64,
    );
    assert_eq!(
        h.host
            .surface_record(&host_sub2_id)
            .unwrap()
            .buffer
            .as_ref()
            .unwrap()
            .width,
        48,
    );
    let host_tl2_surface_id = h.host.toplevel_surface_id(1);
    let host_tl2_xdg_id = h.host.toplevel_xdg_id(1);
    let app_tl1_surface_id = toplevel1.surface.id();
    let app_tl1_xdg_id = toplevel1.xdg_surface.id();
    let tl1_commits_before = h.host.toplevel_buffer(0).unwrap().commit_count;

    // Focus Window #1 so keyboard/pointer focus lives on it across disconnect.
    h.host.keyboard_focus(Some(&host_tl1_surface));
    h.host.pointer_motion(&host_tl1_surface, 20.0, 20.0);
    h.pump_until(DEFAULT_TIMEOUT, "initial focus on window #1", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(ev, AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_tl1_surface_id)
        }) && h.app.state.pointer_events.iter().any(|ev| {
            matches!(ev, AppPointerEvent::Enter { surface_id, .. } if *surface_id == app_tl1_surface_id)
        })
    });
    h.app.state.keyboard_events.clear();
    h.app.state.pointer_events.clear();
    h.app.state.toplevel_configures.clear();
    h.app.state.toplevel_closes.clear();

    // 2. Trigger retryable disconnect (suspend-wake `StallTimeout`).
    assert_eq!(
        h.client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(BootTime::now() + Duration::from_secs(3600)),
        HeartbeatTickAction::TimedOut,
    );
    assert!(h.client.as_ref().unwrap().state.is_transport_closed());
    h.host.dispatch();

    // Immediately after disconnect: popup destroyed, BOTH toplevels + subsurface
    // stay mapped in place with exact same IDs, pixels intact, `[reconnecting] `
    // title prefix, and `wp_alpha_modifier_v1` dimming!
    assert_eq!(
        h.host.popup_count(),
        0,
        "Popups must tear down on disconnect."
    );
    assert_eq!(h.host.toplevel_count(), 2);
    assert_eq!(h.host.toplevel_surface_id(0), host_tl1_surface_id);
    assert_eq!(h.host.toplevel_xdg_id(0), host_tl1_xdg_id);
    assert_eq!(h.host.toplevel_child_surface_count(0), 2);
    let detached_children = [
        h.host.toplevel_child_surface(0, 0).id(),
        h.host.toplevel_child_surface(0, 1).id(),
    ];
    assert!(detached_children.contains(&host_sub1_id));
    assert!(detached_children.contains(&host_sub2_id));
    assert_eq!(h.host.toplevel_surface_id(1), host_tl2_surface_id);
    assert_eq!(h.host.toplevel_xdg_id(1), host_tl2_xdg_id);
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels1);
    assert_eq!(h.host.toplevel_buffer(1).unwrap().pixels, pixels2);
    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("[reconnecting] [remote] Primary"),
    );
    assert_eq!(
        h.host.toplevel_title(1).as_deref(),
        Some("[reconnecting] [remote] Transient"),
    );
    let dim_tl1 = h
        .host
        .toplevel_alpha_multiplier(0)
        .expect("Preserved window #1 must be dimmed via wp_alpha_modifier_v1.");
    let dim_tl2 = h
        .host
        .toplevel_alpha_multiplier(1)
        .expect("Preserved window #2 must be dimmed via wp_alpha_modifier_v1.");
    let dim_sub1 = h
        .host
        .surface_alpha_multiplier(&host_sub1_id)
        .expect("Preserved subsurface S1 must be dimmed via wp_alpha_modifier_v1.");
    let dim_sub2 = h
        .host
        .surface_alpha_multiplier(&host_sub2_id)
        .expect("Preserved subsurface S2 must be dimmed via wp_alpha_modifier_v1.");
    assert!(dim_tl1 < u32::MAX && dim_tl1 > u32::MAX / 2);
    assert_eq!(dim_tl1, dim_tl2);
    assert_eq!(dim_tl1, dim_sub1);
    assert_eq!(dim_tl1, dim_sub2);

    // 3. While detached: send keyboard/pointer input (must be suppressed!),
    //    send host resize `WindowConfigure` (320x240) and `request_close` to
    //    Window #1 (must be cached and replayed on rebind!), and destroy Window
    //    #2 on `wprsd` (must be pruned on `InitialSyncComplete`!).
    h.host.keyboard_key(KEY_A, true);
    h.host.keyboard_key(KEY_A, false);
    h.host.pointer_motion(&host_tl1_surface, 44.0, 55.0);
    h.host
        .send_toplevel_configure(0, Some((320, 240)), &[host_xdg_toplevel::State::Activated]);
    h.host.send_toplevel_close(0);
    h.client.as_mut().unwrap().pump();
    assert!(
        h.client.as_ref().unwrap().state.is_transport_closed(),
        "wprsc must still be detached while processing cached host events.",
    );

    sub2.subsurface.destroy();
    sub2.surface.destroy();
    toplevel1.surface.commit();
    toplevel2.destroy();
    h.app.flush();
    h.pump_app_and_server_until(
        DEFAULT_TIMEOUT,
        "wprsd destroys window #2 and subsurface S2 while wprsc is detached",
        |h| h.server.state().xdg_shell_state.toplevel_surfaces().len() == 1,
    );
    assert!(
        !h.app
            .state
            .keyboard_events
            .iter()
            .any(|ev| matches!(ev, AppKeyboardEvent::Key { .. })),
        "Keyboard input must be suppressed while detached: {:?}",
        h.app.state.keyboard_events,
    );
    assert!(
        !h.app
            .state
            .pointer_events
            .iter()
            .any(|ev| matches!(ev, AppPointerEvent::Motion { .. })),
        "Pointer input must be suppressed while detached: {:?}",
        h.app.state.pointer_events,
    );
    assert!(h.app.state.toplevel_configures.is_empty());
    assert!(h.app.state.toplevel_closes.is_empty());

    // 4. Auto-reconnect to the SAME `wprsd` and wait for `InitialSyncComplete`.
    h.pump_until(
        DEFAULT_TIMEOUT,
        "auto-reconnect re-binds window #1 + S1 in place and prunes window #2",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.connected_sessions() == 2
                && !client.state.is_transport_closed()
                && client.state.initial_sync_completed_sessions() >= 2
                && client.state.preserved_surface_count() == 0
                && h.host.toplevel_count() == 1
                && h.host.toplevel_child_surface_count(0) == 1
                && h.host.toplevel_title(0).as_deref() == Some("[remote] Primary")
                && h.host.toplevel_alpha_multiplier(0).is_none()
                && h.host.surface_alpha_multiplier(&host_sub1_id).is_none()
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|b| b.commit_count > tl1_commits_before)
        },
    );

    // Window #1 and its subsurface S1 kept EXACT SAME host object IDs, restored
    // exact title and default alpha (`None`), and pruned Window #2 and closed
    // subsurface S2 cleanly!
    assert_eq!(h.host.toplevel_count(), 1);
    assert_eq!(h.host.toplevel_surface_id(0), host_tl1_surface_id);
    assert_eq!(h.host.toplevel_xdg_id(0), host_tl1_xdg_id);
    assert_eq!(h.host.toplevel_child_surface_count(0), 1);
    assert_eq!(h.host.toplevel_child_surface(0, 0).id(), host_sub1_id);
    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("[remote] Primary"),
    );
    assert_eq!(h.host.toplevel_alpha_multiplier(0), None);
    assert_eq!(h.host.surface_alpha_multiplier(&host_sub1_id), None);

    // Cached host resize configure (320x240) and `request_close` sent while
    // detached were BOTH replayed to RemoteApp on rebind!
    h.pump_until(
        DEFAULT_TIMEOUT,
        "replayed host resize configure and close arrive at RemoteApp",
        |h| {
            h.app
                .state
                .toplevel_configures
                .iter()
                .any(|c| c.xdg_surface_id == app_tl1_xdg_id && c.width == 320 && c.height == 240)
                && h.app.state.toplevel_closes.contains(&app_tl1_xdg_id)
        },
    );

    // Live pixel updates render bit-exact on the re-bound window, and live
    // keyboard + pointer input works again!
    let pixels1_updated = make_pattern_frame(192, 128, 91);
    let prev_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf1_updated = commit_toplevel_frame(
        &mut h,
        &toplevel1,
        192,
        128,
        (0, 0, 192, 128),
        &pixels1_updated,
        prev_commits + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels1_updated);
    assert_eq!(h.host.toplevel_surface_id(0), host_tl1_surface_id);

    h.app.state.keyboard_events.clear();
    h.app.state.pointer_events.clear();
    h.host.keyboard_key(KEY_B, true);
    h.host.keyboard_key(KEY_B, false);
    h.host.pointer_motion(&host_tl1_surface, 88.0, 66.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "live keyboard and pointer input work after in-place rebind",
        |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Key {
                        key: KEY_B,
                        pressed: false,
                        ..
                    }
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Motion { x, y }
                        if (*x - 88.0).abs() < 0.01 && (*y - 66.0).abs() < 0.01
                )
            })
        },
    );
    drop(popup);
    drop(sub1);
    drop(toplevel1);
}

#[test]
#[cfg(not(miri))]
fn e2e_in_place_preservation_tears_down_on_wprsd_restart_and_displacement() {
    // Part 1: `wprsd` restart (distinct `server_instance_id`) reuses
    // `ClientId(1), WlSurfaceId(1)` -> old preserved window is torn down
    // immediately on `Capabilities` and the restarted app gets a distinct host
    // `WlSurface` / `XdgToplevel` object ID (zero collision!).
    let mut h = E2eHarness::with_auto_reconnect(
        "in-place-restart-teardown",
        ClientOptions::default(),
        true,
    );
    let server_id_1 = h.server.state().instance_id();
    assert_ne!(server_id_1, [0u8; 16]);

    let pixels1 = make_pattern_frame(160, 112, 23);
    let (toplevel1, _buf1) = map_initial_toplevel(
        &mut h,
        "Server One App",
        "org.wprs.e2e.s1",
        None,
        160,
        112,
        &pixels1,
    );
    let host_surface_1 = h.host.toplevel_surface_id(0);
    let host_xdg_1 = h.host.toplevel_xdg_id(0);

    drop(toplevel1);
    h.stop_server();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc preserves window while backing off after wprsd #1 stops",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.is_transport_closed()
                && !client.state.is_transport_stopped()
                && client.state.preserved_surface_count() == 1
                && h.host.toplevel_count() == 1
                && h.host.toplevel_title(0).as_deref() == Some("[reconnecting] Server One App")
        },
    );
    assert_eq!(h.host.toplevel_surface_id(0), host_surface_1);
    assert_eq!(h.host.toplevel_xdg_id(0), host_xdg_1);
    assert_eq!(
        h.host.toplevel_title(0).as_deref(),
        Some("[reconnecting] Server One App"),
    );

    h.start_restarted_server(ServerOptions::default());
    let server_id_2 = h.server.state().instance_id();
    assert_ne!(server_id_2, [0u8; 16]);
    assert_ne!(server_id_2, server_id_1);

    h.wait_for_reconnected_session(CompressionMode::default(), TileCacheConfig::DEFAULT);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "restarted wprsd Capabilities immediately tears down old preserved window",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.preserved_surface_count() == 0 && h.host.toplevel_count() == 0
        },
    );

    let pixels2 = make_pattern_frame(160, 112, 79);
    let (_toplevel2, _buf2) = map_initial_toplevel(
        &mut h,
        "Server Two App",
        "org.wprs.e2e.s2",
        None,
        160,
        112,
        &pixels2,
    );
    assert_eq!(h.host.toplevel_count(), 1);
    assert_ne!(h.host.toplevel_surface_id(0), host_surface_1);
    assert_ne!(h.host.toplevel_xdg_id(0), host_xdg_1);
    assert_eq!(h.host.toplevel_title(0).as_deref(), Some("Server Two App"));
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels2);

    // Part 2: `DisconnectReason::Displaced` (new `wprsc --force` attaching)
    // tears down preserved windows IMMEDIATELY even with `auto_reconnect = true`.
    let (mut old_client, mut old_host, _old_hc) =
        h.displace_client_on_fresh_host(ClientOptions::default());
    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !old_client.state.is_transport_stopped() || old_host.toplevel_count() > 0 {
        old_client.pump();
        old_host.dispatch();
        assert!(
            Instant::now() < deadline,
            "Displaced client must stop and tear down windows immediately.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        old_client.state.disconnect_reason(),
        Some(DisconnectReason::Displaced),
    );
    assert_eq!(old_client.state.preserved_surface_count(), 0);
    assert_eq!(old_host.toplevel_count(), 0);
    old_client.close();
    drop(h);

    // Part 3: `--no-auto-reconnect` tears down all windows IMMEDIATELY on
    // retryable disconnect without preserving them.
    let mut h_no_auto = E2eHarness::with_auto_reconnect(
        "in-place-no-auto-reconnect",
        ClientOptions::default(),
        false,
    );
    let pixels3 = make_pattern_frame(128, 96, 37);
    let (_toplevel3, _buf3) = map_initial_toplevel(
        &mut h_no_auto,
        "No Auto Reconnect",
        "org.wprs.e2e.noauto",
        None,
        128,
        96,
        &pixels3,
    );
    assert_eq!(h_no_auto.host.toplevel_count(), 1);

    assert_eq!(
        h_no_auto
            .client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(BootTime::now() + Duration::from_secs(3600)),
        HeartbeatTickAction::TimedOut,
    );
    h_no_auto.host.dispatch();
    assert!(
        h_no_auto
            .client
            .as_ref()
            .unwrap()
            .state
            .is_transport_stopped()
    );
    assert_eq!(
        h_no_auto
            .client
            .as_ref()
            .unwrap()
            .state
            .preserved_surface_count(),
        0,
    );
    assert_eq!(
        h_no_auto.host.toplevel_count(),
        0,
        "--no-auto-reconnect must tear down windows immediately on disconnect.",
    );
}

#[test]
#[cfg(not(miri))]
fn e2e_locked_host_reconnect_and_unlock_replays_focus_without_initial_sync_deadlock() {
    const KEY_A: u32 = 30;
    const KEY_B: u32 = 48;
    let hybrid_mode = CompressionMode::Hybrid {
        quality: wprs_protocol::serialization::framing::JpegQuality::new(80).unwrap(),
        subsamp: wprs_protocol::serialization::framing::JpegSubsamp::Sub420,
    };

    let mut h = E2eHarness::with_auto_reconnect_mock_host_and_backoff(
        "locked-reconnect-r1-r4",
        ClientOptions {
            compression_mode: hybrid_mode,
            ..Default::default()
        },
        true,
        MockHost::with_alpha_modifier(true),
        Duration::from_millis(100),
    );

    // 1. Map two toplevels W1 (focused) and W2 (will be closed while detached).
    let pixels1 = make_pattern_frame(160, 120, 41);
    let (toplevel1, _buf1) = map_initial_toplevel(
        &mut h,
        "Locked Win 1",
        "org.wprs.e2e.locked1",
        None,
        160,
        120,
        &pixels1,
    );
    let pixels2 = make_pattern_frame(160, 120, 43);
    let (toplevel2, _buf2) = map_initial_toplevel(
        &mut h,
        "Locked Win 2",
        "org.wprs.e2e.locked2",
        None,
        160,
        120,
        &pixels2,
    );
    let host_tl1_surface = h.host.toplevel_surface(0);
    let host_tl1_surface_id = h.host.toplevel_surface_id(0);
    let app_tl1_surface_id = toplevel1.surface.id();

    // Focus W1 and press KEY_A while unlocked.
    h.host.keyboard_focus(Some(&host_tl1_surface));
    h.host.pointer_motion(&host_tl1_surface, 20.0, 20.0);
    h.host.keyboard_key(KEY_A, true);
    h.pump_until(DEFAULT_TIMEOUT, "W1 focused and KEY_A pressed", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_A,
                    pressed: true,
                    serial: _,
                }
            )
        })
    });
    h.app.state.keyboard_events.clear();
    h.app.state.pointer_events.clear();

    // 2. Lock the host session (without releasing KEY_A or sending Leave):
    //    R4 must immediately clear focus on wprsd and send wl_keyboard.leave / wl_pointer.leave!
    h.client.as_mut().unwrap().state.set_session_locked(true);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "session lock clears keyboard and pointer focus on remote app",
        |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Leave {
                        surface_id,
                        serial: _,
                    } if *surface_id == app_tl1_surface_id
                )
            }) && h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Leave {
                        surface_id,
                        serial: _,
                    } if *surface_id == app_tl1_surface_id
                )
            })
        },
    );
    assert!(
        h.server
            .state()
            .seat
            .get_keyboard()
            .unwrap()
            .pressed_keys()
            .is_empty(),
        "R4: locking must release held keys in wprsd",
    );

    // 3. Disconnect while locked, destroy W2 while detached, and auto-reconnect while STILL locked!
    //    R1 + R2: InitialSyncComplete must still complete while locked (pruning ghost W2)
    //    while preserving W1 in place with zero leaked frames and keeping Hybrid mode!
    let prev_sync_sessions = h
        .client
        .as_ref()
        .unwrap()
        .state
        .initial_sync_completed_sessions();
    assert_eq!(
        h.client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(BootTime::now() + Duration::from_secs(3600)),
        HeartbeatTickAction::TimedOut,
    );
    toplevel2.destroy();
    h.app.flush();
    h.pump_app_and_server_until(
        DEFAULT_TIMEOUT,
        "wprsd destroys W2 while wprsc is detached",
        |h| h.server.state().xdg_shell_state.toplevel_surfaces().len() == 1,
    );

    h.pump_until(
        DEFAULT_TIMEOUT,
        "locked auto-reconnect completes InitialSyncComplete and prunes W2",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.connected_sessions() == 2
                && !client.state.is_transport_closed()
                && client.state.initial_sync_completed_sessions() > prev_sync_sessions
                && h.host.toplevel_count() == 1
        },
    );
    assert_eq!(
        h.host.toplevel_surface_id(0),
        host_tl1_surface_id,
        "W1 must stay preserved in place across locked reconnect",
    );
    assert_eq!(
        h.server.state().compression_mode(),
        hybrid_mode,
        "R2: Hybrid mode must take effect before initial sync",
    );

    // 4. Unlock the host session: R3 must replay keyboard & pointer focus on W1 so
    //    the very next keystroke arrives at the remote app without manual refocus!
    h.app.state.keyboard_events.clear();
    h.app.state.pointer_events.clear();
    h.client.as_mut().unwrap().state.set_session_locked(false);
    h.pump_until(DEFAULT_TIMEOUT, "unlock replays focus to W1", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_tl1_surface_id
            )
        }) && h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::Enter { surface_id, .. } if *surface_id == app_tl1_surface_id
            )
        })
    });

    h.host.keyboard_key(KEY_B, true);
    h.pump_until(DEFAULT_TIMEOUT, "post-unlock keystroke reaches W1", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_B,
                    pressed: true,
                    serial: _,
                }
            )
        })
    });
    drop(toplevel1);
}

struct IsolatedStateDir(PathBuf);

impl IsolatedStateDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let pid = process::id();
        loop {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!("wprs-e2e-state-{pid}-{id}-{tag}"));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("Failed to create temp state dir {}: {err}", path.display()),
            }
        }
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for IsolatedStateDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_session_manager_v1_detach_reattach_restore_and_reconcile() {
    let state_root = IsolatedStateDir::new("xdg-session-lifecycle");
    let server_state_dir = state_root.path().join("wprsd-state");
    let client_state_dir = state_root.path().join("wprsc-state");

    let make_client_options = || ClientOptions {
        state_dir: Some(client_state_dir.clone()),
        desktop_env: "GNOME".to_owned(),
        ..ClientOptions::default()
    };

    // 1. Start wprsd + wprsc #1 against MockHost advertising `xdg_session_manager_v1`.
    let mut h = E2eHarness::with_mock_host_and_server_state_dir(
        "xdg-session-lifecycle",
        make_client_options(),
        MockHost::new(),
        Some(server_state_dir.clone()),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc #1 receives xdg_session_v1.created",
        |h| {
            h.client
                .as_ref()
                .and_then(|c| c.state.host_session_id())
                .is_some()
        },
    );
    let session_id = h
        .client
        .as_ref()
        .unwrap()
        .state
        .host_session_id()
        .unwrap()
        .to_owned();
    let remote_host_id_1 = h.server.state().remote_host_id();
    let inst_id_1 = h.server.state().instance_id();
    let inst_hex_1 = state_dir::format_id_128_hex(inst_id_1);
    assert_ne!(remote_host_id_1, [0u8; 16]);
    assert_eq!(
        h.host.state.xdg_session_get_calls,
        vec![(HostSessionReason::Launch, None)],
    );
    assert_eq!(h.host.state.xdg_session_created_count, 1);
    assert_eq!(h.host.state.xdg_session_restored_count, 0);

    // 2. Map 3 remote toplevels (W1, W2, W3) and verify `restore_toplevel` runs
    //    strictly before initial `wl_surface.commit()` with `"surf:<inst>:<sid>"`.
    let frame1 = make_pattern_frame(160, 112, 11);
    let frame2 = make_pattern_frame(160, 112, 22);
    let frame3 = make_pattern_frame(160, 112, 33);
    let (w1, _b1) =
        map_initial_toplevel(&mut h, "Win 1", "org.wprs.e2e.s1", None, 160, 112, &frame1);
    let (w2, _b2) =
        map_initial_toplevel(&mut h, "Win 2", "org.wprs.e2e.s2", None, 160, 112, &frame2);
    let (w3, _b3) =
        map_initial_toplevel(&mut h, "Win 3", "org.wprs.e2e.s3", None, 160, 112, &frame3);

    assert_eq!(h.host.state.xdg_session_restore_toplevel_calls.len(), 3);
    for (name, before_initial_commit) in &h.host.state.xdg_session_restore_toplevel_calls {
        assert!(
            *before_initial_commit,
            "restore_toplevel({name}) must precede initial wl_surface.commit()",
        );
        assert!(
            name.starts_with(&format!("surf:{inst_hex_1}:")),
            "unexpected session key format: {name}",
        );
    }
    let w1_key = h.host.state.xdg_session_restore_toplevel_calls[0].0.clone();
    let w2_key = h.host.state.xdg_session_restore_toplevel_calls[1].0.clone();
    let w3_key = h.host.state.xdg_session_restore_toplevel_calls[2].0.clone();
    assert_eq!(
        h.host.persisted_session_toplevel_names(&session_id).len(),
        3,
    );

    // Simulate compositor remembering placement/size/maximized state for W1.
    h.host
        .set_saved_toplevel_placement(&session_id, &w1_key, Some((900, 640)), true);

    // 3. Close W3 while attached -> immediate `remove_toplevel(w3_key)`.
    w3.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc removes closed W3 from host session immediately",
        |h| {
            h.host.toplevel_count() == 2
                && h.host.state.xdg_session_remove_toplevel_calls == vec![w3_key.clone()]
        },
    );
    let mut expected_after_w3 = vec![w1_key.clone(), w2_key.clone()];
    expected_after_w3.sort();
    assert_eq!(
        h.host.persisted_session_toplevel_names(&session_id),
        expected_after_w3,
    );
    assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);

    // 4. Clean `wprsc` #1 detach -> sends `xdg_session_v1.destroy()` (NEVER
    //    `remove()`) and does NOT call `remove_toplevel` for surviving W1/W2.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd observes wprsc #1 detach and MockHost receives session.destroy()",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.host.state.xdg_session_destroyed_count == 1
        },
    );
    assert_eq!(h.host.state.xdg_session_removed_count, 0);
    assert_eq!(
        h.host.state.xdg_session_remove_toplevel_calls,
        vec![w3_key.clone()],
    );
    assert_eq!(
        h.host.persisted_session_toplevel_names(&session_id),
        expected_after_w3,
    );
    assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);

    // 5. While detached, close W2 on `wprsd` so only W1 survives.
    w2.destroy();
    h.app.flush();
    h.roundtrip_app();
    h.app.state.toplevel_configures.clear();

    // 6. Start fresh `wprsc` #2 on SAME MockHost + SAME `client_state_dir`:
    //    - calls `get_session(SessionRestore, Some(session_id))` -> `restored`
    //    - calls `restore_toplevel(w1_key)` strictly before initial commit
    //    - receives `xdg_toplevel_session_v1.restored` + restored configure (900x640 Maximized)
    //    - reconciles stale `w2_key` via `remove_toplevel(w2_key)` on `InitialSyncComplete`.
    let w1_xdg_id = w1.xdg_surface.id();
    h.reconnect_client_on_same_host(make_client_options());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc #2 restores W1, reconciles W2, and forwards restored configure",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.initial_sync_completed_sessions() >= 1
                && client.state.restored_toplevel_count() == 1
                && h.host.toplevel_count() == 1
                && h.host.state.xdg_session_restored_count == 1
                && h.host.state.xdg_toplevel_session_restored_event_count == 1
                && h.host
                    .state
                    .xdg_session_remove_toplevel_calls
                    .contains(&w2_key)
                && h.app.state.toplevel_configures.iter().any(|cfg| {
                    cfg.xdg_surface_id == w1_xdg_id
                        && cfg.width == 900
                        && cfg.height == 640
                        && cfg.states.contains(&client_xdg_toplevel::State::Maximized)
                })
        },
    );
    assert_eq!(h.host.state.xdg_session_created_count, 1);
    assert_eq!(
        h.host.state.xdg_session_get_calls,
        vec![
            (HostSessionReason::Launch, None),
            (HostSessionReason::SessionRestore, Some(session_id.clone())),
        ],
    );
    assert!(
        h.host
            .state
            .xdg_session_restore_toplevel_calls
            .iter()
            .all(|(_, before_commit)| *before_commit),
    );
    assert_eq!(
        h.host.persisted_session_toplevel_names(&session_id),
        vec![w1_key.clone()],
    );
    assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);

    // 7. Restart `wprsd` with SAME `server_state_dir` (identical `remote_host_id`,
    //    new `server_instance_id`) -> `wprsc` #3 reuses the SAME host session,
    //    reconciles away stale `w1_key` (`surf:<inst_1>:*`), and maps new W4.
    drop(w1);
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives wprsc #2 session.destroy()",
        |h| h.host.state.xdg_session_destroyed_count == 2,
    );
    assert_eq!(h.host.state.xdg_session_removed_count, 0);

    h.stop_server();
    h.start_restarted_server_with_state_dir(
        ServerOptions::default(),
        Some(server_state_dir.clone()),
    );
    let remote_host_id_2 = h.server.state().remote_host_id();
    let inst_id_2 = h.server.state().instance_id();
    let inst_hex_2 = state_dir::format_id_128_hex(inst_id_2);
    assert_eq!(remote_host_id_2, remote_host_id_1);
    assert_ne!(inst_id_2, inst_id_1);

    h.reconnect_client_on_same_host(make_client_options());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc #3 reuses host session and reconciles stale old-instance W1 key",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.initial_sync_completed_sessions() >= 1
                && h.host.state.xdg_session_restored_count == 2
                && h.host
                    .state
                    .xdg_session_remove_toplevel_calls
                    .contains(&w1_key)
        },
    );
    assert!(
        h.host
            .persisted_session_toplevel_names(&session_id)
            .is_empty(),
        "Old-instance surface keys must be purged after wprsd restart reconciliation.",
    );

    let frame4 = make_pattern_frame(160, 112, 44);
    let (w4, _b4) =
        map_initial_toplevel(&mut h, "Win 4", "org.wprs.e2e.s4", None, 160, 112, &frame4);
    let w4_key = h
        .host
        .state
        .xdg_session_restore_toplevel_calls
        .last()
        .expect("W4 restore_toplevel call must be recorded")
        .0
        .clone();
    assert!(
        w4_key.starts_with(&format!("surf:{inst_hex_2}:")),
        "W4 must use new server_instance_id prefix: {w4_key}",
    );
    assert_eq!(
        h.host.persisted_session_toplevel_names(&session_id),
        vec![w4_key],
    );
    assert_eq!(h.host.state.xdg_session_created_count, 1);
    assert_eq!(h.host.state.xdg_session_removed_count, 0);
    assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);
    drop(w4);
    drop(h);

    // 8. Auto-reconnect live `wprsc` staying alive across `wprsd` restart on the
    //    same `remote_host_id` MUST keep its live `HostXdgSession` (no duplicate
    //    `get_session` / zero `in_use` errors) and reconcile old keys on sync.
    let mut h_auto = E2eHarness::with_auto_reconnect_mock_host_and_state_dir(
        "xdg-session-auto-reconnect",
        make_client_options(),
        true,
        MockHost::new(),
        Duration::from_millis(20),
        Some(server_state_dir.clone()),
    );
    h_auto.pump_until(
        DEFAULT_TIMEOUT,
        "auto-reconnect wprsc creates host session",
        |h| {
            h.client
                .as_ref()
                .and_then(|c| c.state.host_session_id())
                .is_some()
        },
    );
    let auto_session_id = h_auto
        .client
        .as_ref()
        .unwrap()
        .state
        .host_session_id()
        .unwrap()
        .to_owned();
    let frame_a1 = make_pattern_frame(128, 96, 51);
    let (wa1, _ba1) = map_initial_toplevel(
        &mut h_auto,
        "Auto Win 1",
        "org.wprs.e2e.auto1",
        None,
        128,
        96,
        &frame_a1,
    );
    let wa1_key = h_auto.host.state.xdg_session_restore_toplevel_calls[0]
        .0
        .clone();
    drop(wa1);

    h_auto.stop_server();
    h_auto.pump_until(
        DEFAULT_TIMEOUT,
        "auto-reconnect preserves window during wprsd restart",
        |h| h.client.as_ref().unwrap().state.preserved_surface_count() == 1,
    );
    h_auto.start_restarted_server_with_state_dir(ServerOptions::default(), Some(server_state_dir));
    h_auto.wait_for_reconnected_session(CompressionMode::default(), TileCacheConfig::DEFAULT);
    h_auto.pump_until(
        DEFAULT_TIMEOUT,
        "auto-reconnect tears down old window and reconciles old-instance key without reopening session",
        |h| {
            h.host.toplevel_count() == 0
                && h.host
                    .state
                    .xdg_session_remove_toplevel_calls
                    .contains(&wa1_key)
        },
    );
    assert_eq!(h_auto.host.state.xdg_session_get_calls.len(), 1);
    assert_eq!(
        h_auto.client.as_ref().unwrap().state.host_session_id(),
        Some(auto_session_id.as_str()),
    );
    assert_eq!(h_auto.host.state.xdg_session_removed_count, 0);
    assert_eq!(h_auto.host.total_xdg_session_protocol_errors(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_xdg_session_manager_v1_missing_global_and_replaced_session() {
    let state_root = IsolatedStateDir::new("xdg-session-edge-cases");
    let server_state_dir = state_root.path().join("wprsd-state");
    let missing_client_state_dir = state_root.path().join("wprsc-missing");
    let replaced_client_state_dir = state_root.path().join("wprsc-replaced");

    // Part 1: Host without `xdg_session_manager_v1` degrades gracefully with no-op.
    {
        let mut h = E2eHarness::with_mock_host_and_server_state_dir(
            "xdg-session-missing",
            ClientOptions {
                state_dir: Some(missing_client_state_dir.clone()),
                desktop_env: "Sway".to_owned(),
                ..ClientOptions::default()
            },
            MockHost::with_xdg_session_manager(false),
            Some(server_state_dir.clone()),
        );
        let client = h.client.as_ref().unwrap();
        assert!(!client.state.has_xdg_session_manager());
        assert!(!client.state.has_active_host_session());

        let frame = make_pattern_frame(128, 96, 61);
        let (tl, _buf) = map_initial_toplevel(
            &mut h,
            "No Session Mgr",
            "org.wprs.e2e.nosess",
            None,
            128,
            96,
            &frame,
        );
        assert_eq!(h.host.toplevel_count(), 1);
        assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, frame);
        tl.destroy();
        h.app.flush();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "window closes cleanly without session mgr",
            |h| h.host.toplevel_count() == 0,
        );
        assert!(!missing_client_state_dir.join("host-sessions.json").exists());
    }

    // Part 2: `xdg_session_v1.replaced` destroys all inert handles cleanly,
    //         sends no further requests on the replaced session, and keeps
    //         normal window lifecycle working.
    {
        let mut h = E2eHarness::with_mock_host_and_server_state_dir(
            "xdg-session-replaced",
            ClientOptions {
                state_dir: Some(replaced_client_state_dir),
                desktop_env: "GNOME".to_owned(),
                ..ClientOptions::default()
            },
            MockHost::new(),
            Some(server_state_dir.clone()),
        );
        h.pump_until(DEFAULT_TIMEOUT, "session created before replace", |h| {
            h.client
                .as_ref()
                .and_then(|c| c.state.host_session_id())
                .is_some()
        });
        let session_id = h
            .client
            .as_ref()
            .unwrap()
            .state
            .host_session_id()
            .unwrap()
            .to_owned();

        let frame1 = make_pattern_frame(128, 96, 71);
        let (w1, _b1) = map_initial_toplevel(
            &mut h,
            "Before Replace",
            "org.wprs.e2e.rep1",
            None,
            128,
            96,
            &frame1,
        );
        assert_eq!(h.host.state.xdg_toplevel_session_created_count, 1);

        assert!(h.host.replace_active_xdg_session(&session_id));
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsc handles xdg_session_v1.replaced and destroys inert proxies",
            |h| {
                let client = h.client.as_ref().unwrap();
                client.state.host_session_replaced_count() == 1
                    && !client.state.has_active_host_session()
                    && h.host.state.xdg_session_destroyed_count == 1
                    && h.host.state.xdg_toplevel_session_destroyed_count == 1
            },
        );

        // Mapping a new window and closing W1 after `replaced` MUST work
        // normally without sending any requests on the inert session.
        let frame2 = make_pattern_frame(128, 96, 72);
        let (w2, _b2) = map_initial_toplevel(
            &mut h,
            "After Replace",
            "org.wprs.e2e.rep2",
            None,
            128,
            96,
            &frame2,
        );
        assert_eq!(h.host.toplevel_count(), 2);
        assert_eq!(h.host.toplevel_buffer(1).unwrap().pixels, frame2);

        w1.destroy();
        h.app.flush();
        h.pump_until(DEFAULT_TIMEOUT, "W1 closes cleanly after replaced", |h| {
            h.host.toplevel_count() == 1
        });
        w2.destroy();
        h.app.flush();
        h.pump_until(DEFAULT_TIMEOUT, "W2 closes cleanly after replaced", |h| {
            h.host.toplevel_count() == 0
        });

        assert!(!h.client.as_ref().unwrap().state.has_active_host_session());
        assert_eq!(h.host.state.xdg_session_get_calls.len(), 1);
        assert_eq!(h.host.state.xdg_session_requests_on_inert, 0);
        assert_eq!(h.host.state.xdg_session_removed_count, 0);
        assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);
    }

    // Part 3: Dynamic runtime removal of `xdg_session_manager_v1` tears down
    //         session + toplevel session + manager in strict RAII order without
    //         calling `remove()` or disrupting mapped windows.
    {
        let mut h = E2eHarness::with_mock_host_and_server_state_dir(
            "xdg-session-global-remove",
            ClientOptions::default(),
            MockHost::new(),
            Some(server_state_dir),
        );
        h.pump_until(
            DEFAULT_TIMEOUT,
            "session created before global remove",
            |h| {
                h.client
                    .as_ref()
                    .and_then(|c| c.state.host_session_id())
                    .is_some()
            },
        );
        let frame = make_pattern_frame(128, 96, 81);
        let (w1, _b1) = map_initial_toplevel(
            &mut h,
            "Global Remove",
            "org.wprs.e2e.grem",
            None,
            128,
            96,
            &frame,
        );
        assert_eq!(h.host.state.xdg_toplevel_session_created_count, 1);

        h.host.remove_xdg_session_manager_global();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsc tears down session and manager on global_remove",
            |h| {
                let client = h.client.as_ref().unwrap();
                !client.state.has_xdg_session_manager()
                    && !client.state.has_active_host_session()
                    && h.host.state.xdg_session_manager_destroyed == 1
                    && h.host.state.xdg_session_destroyed_count == 1
                    && h.host.state.xdg_toplevel_session_destroyed_count == 1
            },
        );
        w1.destroy();
        h.app.flush();
        h.pump_until(DEFAULT_TIMEOUT, "window closes after global_remove", |h| {
            h.host.toplevel_count() == 0
        });
        assert_eq!(h.host.state.xdg_session_removed_count, 0);
        assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_ff11_xx_session_manager_v1_fallback_and_xdg_precedence() {
    use wprsc::client::HostSessionProtocol;

    let state_root = IsolatedStateDir::new("ff11-xx-session");
    let server_state_dir = state_root.path().join("wprsd-state");
    let xx_client_state_dir = state_root.path().join("wprsc-xx-state");

    // Part 1: Host advertising ONLY `xx_session_manager_v1` (e.g. KWin 6.x).
    {
        let make_client_options = || ClientOptions {
            state_dir: Some(xx_client_state_dir.clone()),
            desktop_env: "KDE".to_owned(),
            ..ClientOptions::default()
        };
        let mut h = E2eHarness::with_mock_host_and_server_state_dir(
            "ff11-xx-only",
            make_client_options(),
            MockHost::with_session_managers(false, true),
            Some(server_state_dir.clone()),
        );
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsc binds xx_session_manager_v1 and receives created",
            |h| {
                h.client
                    .as_ref()
                    .and_then(|c| c.state.host_session_id())
                    .is_some()
            },
        );
        {
            let client = h.client.as_ref().unwrap();
            assert_eq!(
                client.state.host_session_manager_protocol(),
                Some(HostSessionProtocol::Xx),
            );
            assert_eq!(
                client.state.host_session_protocol(),
                Some(HostSessionProtocol::Xx),
            );
        }
        assert_eq!(h.host.state.xdg_session_manager_bind_count, 0);
        assert_eq!(h.host.state.xx_session_manager_bind_count, 1);
        let session_id = h
            .client
            .as_ref()
            .unwrap()
            .state
            .host_session_id()
            .unwrap()
            .to_owned();

        let frame1 = make_pattern_frame(160, 112, 91);
        let frame2 = make_pattern_frame(160, 112, 92);
        let (w1, _b1) = map_initial_toplevel(
            &mut h,
            "XX Win 1",
            "org.wprs.e2e.xx1",
            None,
            160,
            112,
            &frame1,
        );
        let (w2, _b2) = map_initial_toplevel(
            &mut h,
            "XX Win 2",
            "org.wprs.e2e.xx2",
            None,
            160,
            112,
            &frame2,
        );
        assert_eq!(h.host.state.xdg_session_restore_toplevel_calls.len(), 2);
        let w1_key = h.host.state.xdg_session_restore_toplevel_calls[0].0.clone();
        let w2_key = h.host.state.xdg_session_restore_toplevel_calls[1].0.clone();
        h.host
            .set_saved_toplevel_placement(&session_id, &w1_key, Some((880, 620)), true);

        // Closing W2 while attached sends `xx_toplevel_session_v1.remove()`.
        w2.destroy();
        h.app.flush();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "closing W2 removes it via xx_toplevel_session_v1.remove()",
            |h| {
                h.host.toplevel_count() == 1
                    && h.host.state.xx_toplevel_session_removed_names == vec![w2_key.clone()]
            },
        );
        assert_eq!(
            h.host.persisted_session_toplevel_names(&session_id),
            vec![w1_key.clone()],
        );

        // Clean detach flushes debounced host-sessions.json on Drop and sends
        // `xx_session_v1.destroy()` (never `remove()`).
        h.disconnect_client();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsd observes detach and MockHost receives xx_session_v1.destroy()",
            |h| {
                !h.server.state().serializer.other_end_connected()
                    && h.host.state.xdg_session_destroyed_count == 1
            },
        );
        assert_eq!(h.host.state.xdg_session_removed_count, 0);
        h.app.state.toplevel_configures.clear();

        // Reattach fresh wprsc #2 on same xx-only MockHost -> restores W1 and
        // forwards restored configure via `xx_toplevel_session_v1.restored`.
        let w1_xdg_id = w1.xdg_surface.id();
        h.reconnect_client_on_same_host(make_client_options());
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsc #2 restores W1 over xx_session_manager_v1",
            |h| {
                let client = h.client.as_ref().unwrap();
                client.state.initial_sync_completed_sessions() >= 1
                    && client.state.restored_toplevel_count() == 1
                    && h.host.state.xdg_session_restored_count == 1
                    && h.host.state.xdg_toplevel_session_restored_event_count == 1
                    && h.app.state.toplevel_configures.iter().any(|cfg| {
                        cfg.xdg_surface_id == w1_xdg_id
                            && cfg.width == 880
                            && cfg.height == 620
                            && cfg.states.contains(&client_xdg_toplevel::State::Maximized)
                    })
            },
        );
        assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);
        drop(w1);
    }

    // Part 2: When BOTH `xdg_session_manager_v1` and `xx_session_manager_v1`
    //         are advertised, `wprsc` prefers staging `xdg_session_manager_v1`.
    {
        let mut h = E2eHarness::with_mock_host_and_server_state_dir(
            "ff11-xdg-precedence",
            ClientOptions::default(),
            MockHost::with_session_managers(true, true),
            Some(server_state_dir),
        );
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsc creates session preferring xdg over xx",
            |h| {
                h.client
                    .as_ref()
                    .and_then(|c| c.state.host_session_id())
                    .is_some()
            },
        );
        let client = h.client.as_ref().unwrap();
        assert_eq!(
            client.state.host_session_manager_protocol(),
            Some(HostSessionProtocol::Xdg),
        );
        assert_eq!(
            client.state.host_session_protocol(),
            Some(HostSessionProtocol::Xdg),
        );
        assert_eq!(h.host.state.xdg_session_manager_bind_count, 1);
        assert_eq!(h.host.state.xx_session_manager_bind_count, 0);
        assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_r10_preserved_toplevel_rebinds_after_replaced_and_pending_reconcile_defers() {
    let state_root = IsolatedStateDir::new("r10-rebind-pending");
    let server_state_dir = state_root.path().join("wprsd-state");
    let client_state_dir = state_root.path().join("wprsc-state");

    let make_client_options = || ClientOptions {
        state_dir: Some(client_state_dir.clone()),
        desktop_env: "GNOME".to_owned(),
        ..ClientOptions::default()
    };

    // Part 1 (Trace 10A): `replaced` clears host_toplevel_session on mapped W1;
    // auto-reconnect preserves W1 in place and MUST rebind it via `add_toplevel`
    // (NOT `restore_toplevel`) with zero protocol errors and without purging it
    // on `InitialSyncComplete`.
    let mut h = E2eHarness::with_auto_reconnect_mock_host_and_state_dir(
        "r10-rebind",
        make_client_options(),
        true,
        MockHost::new(),
        Duration::from_millis(20),
        Some(server_state_dir),
    );
    h.pump_until(DEFAULT_TIMEOUT, "initial host session created", |h| {
        h.client
            .as_ref()
            .and_then(|c| c.state.host_session_id())
            .is_some()
    });
    let session_id = h
        .client
        .as_ref()
        .unwrap()
        .state
        .host_session_id()
        .unwrap()
        .to_owned();

    let frame1 = make_pattern_frame(160, 112, 101);
    let frame2 = make_pattern_frame(160, 112, 102);
    let (w1, _b1) = map_initial_toplevel(
        &mut h,
        "R10 Win 1",
        "org.wprs.e2e.r10a",
        None,
        160,
        112,
        &frame1,
    );
    let (w2, _b2) = map_initial_toplevel(
        &mut h,
        "R10 Win 2",
        "org.wprs.e2e.r10b",
        None,
        160,
        112,
        &frame2,
    );
    let w1_key = h.host.state.xdg_session_restore_toplevel_calls[0].0.clone();
    let w2_key = h.host.state.xdg_session_restore_toplevel_calls[1].0.clone();
    let w1_host_surface_id = h.host.toplevel_surface_id(0);

    // Emit `replaced` -> wprsc closes inert session & toplevel session handles.
    assert!(h.host.replace_active_xdg_session(&session_id));
    h.pump_until(DEFAULT_TIMEOUT, "wprsc closes replaced host session", |h| {
        let client = h.client.as_ref().unwrap();
        client.state.host_session_replaced_count() == 1
            && !client.state.has_active_host_session()
            && h.host.state.xdg_session_destroyed_count == 1
            && h.host.state.xdg_toplevel_session_destroyed_count == 2
    });

    // Force heartbeat timeout disconnect + auto-reconnect preserving W1 & W2.
    let prev_sync_sessions = h
        .client
        .as_ref()
        .unwrap()
        .state
        .initial_sync_completed_sessions();
    assert_eq!(
        h.client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(BootTime::now() + Duration::from_secs(3600)),
        HeartbeatTickAction::TimedOut,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "auto-reconnect rebinds preserved W1/W2 via add_toplevel",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.connected_sessions() == 2
                && client.state.initial_sync_completed_sessions() > prev_sync_sessions
                && h.host.state.xdg_session_add_toplevel_calls.len() == 2
                && h.host.state.xdg_session_restored_count == 1
        },
    );
    assert_eq!(h.host.toplevel_surface_id(0), w1_host_surface_id);
    assert!(
        h.host
            .state
            .xdg_session_add_toplevel_calls
            .iter()
            .all(|(_, before_commit)| !*before_commit),
        "Preserved mapped windows must rebind via add_toplevel after initial commit.",
    );
    let mut persisted_after_rebind = h.host.persisted_session_toplevel_names(&session_id);
    persisted_after_rebind.sort();
    let mut expected_keys = vec![w1_key.clone(), w2_key.clone()];
    expected_keys.sort();
    assert_eq!(persisted_after_rebind, expected_keys);
    assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);

    // Part 2 (Trace 10B): Close W2 while detached, defer host `restored` reply
    // until AFTER `InitialSyncComplete`, and verify `remove_toplevel(w2_key)`
    // is NOT sent while `Pending` and fires immediately once `restored` arrives.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc disconnects cleanly before Trace 10B",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.host.state.xdg_session_destroyed_count == 2
        },
    );
    w2.destroy();
    h.app.flush();
    h.roundtrip_app();
    h.host.state.xdg_session_remove_toplevel_calls.clear();
    h.host.state.defer_xdg_session_reply = true;

    h.reconnect_client_on_same_host(make_client_options());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "InitialSyncComplete completes while host_session is still Pending",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.initial_sync_completed_sessions() >= 1 && h.host.toplevel_count() == 1
        },
    );
    assert_eq!(
        h.host.state.xdg_session_restored_count, 1,
        "MockHost must still be holding the second restored reply.",
    );
    assert!(
        !h.host
            .state
            .xdg_session_remove_toplevel_calls
            .contains(&w2_key),
        "R10: remove_toplevel must NOT run while HostXdgSession is Pending.",
    );

    // Release the deferred `restored` reply -> deferred reconciliation flushes immediately.
    assert_eq!(h.host.flush_deferred_xdg_session_replies(), 1);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "deferred reconciliation removes stale w2_key once restored arrives",
        |h| {
            h.host.state.xdg_session_restored_count == 2
                && h.host
                    .state
                    .xdg_session_remove_toplevel_calls
                    .contains(&w2_key)
        },
    );
    assert_eq!(
        h.host.persisted_session_toplevel_names(&session_id),
        vec![w1_key],
    );
    assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);
    drop(w1);
}

/// Maps an uncommitted `AppToplevel` by committing initial state, waiting for
/// the initial configure, acking it, and attaching a frame buffer.
fn commit_and_map_uncommitted_toplevel(
    h: &mut E2eHarness,
    extra_idx: Option<usize>,
    toplevel: &AppToplevel,
    width: i32,
    height: i32,
    pixels: &[u8],
    expected_host_count: usize,
) -> AppShmBuffer {
    let xdg_id = toplevel.xdg_surface.id();
    toplevel.surface.commit();
    match extra_idx {
        Some(idx) => h.extra_apps[idx].flush(),
        None => h.app.flush(),
    }
    h.pump_until(DEFAULT_TIMEOUT, "initial configure arrives", |h| {
        let app = extra_idx.map_or(&h.app, |idx| &h.extra_apps[idx]);
        app.state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == xdg_id)
    });
    let serial = {
        let app = extra_idx.map_or(&h.app, |idx| &h.extra_apps[idx]);
        app.state
            .toplevel_configures
            .iter()
            .rfind(|cfg| cfg.xdg_surface_id == xdg_id)
            .expect("Initial configure must be recorded.")
            .serial
    };
    let buf = {
        let app = extra_idx.map_or(&h.app, |idx| &h.extra_apps[idx]);
        app.create_shm_buffer(width, height, wl_shm::Format::Argb8888, pixels)
    };
    toplevel.xdg_surface.ack_configure(serial);
    toplevel
        .xdg_surface
        .set_window_geometry(0, 0, width, height);
    toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, width, height);
    toplevel.surface.commit();
    match extra_idx {
        Some(idx) => h.extra_apps[idx].flush(),
        None => h.app.flush(),
    }
    h.pump_until(
        DEFAULT_TIMEOUT,
        "uncommitted toplevel mapped on host",
        |h| {
            h.host.toplevel_count() == expected_host_count
                && h.host
                    .toplevel_buffer(expected_host_count - 1)
                    .is_some_and(|b| b.pixels == pixels)
        },
    );
    buf
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wprsd_xdg_session_manager_v1_app_restore_rename_and_reconcile() {
    let state_root = IsolatedStateDir::new("wprsd-xdg-app-session");
    let server_state_dir = state_root.path().join("wprsd-state");
    let client_state_dir = state_root.path().join("wprsc-state");

    let make_client_options = || ClientOptions {
        state_dir: Some(client_state_dir.clone()),
        desktop_env: "GNOME".to_owned(),
        ..ClientOptions::default()
    };

    let app_sid_1;
    {
        let mut h = E2eHarness::with_mock_host_and_server_state_dir(
            "wprsd-xdg-app-session",
            make_client_options(),
            MockHost::new(),
            Some(server_state_dir.clone()),
        );
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsc #1 receives xdg_session_v1.created",
            |h| {
                h.client
                    .as_ref()
                    .and_then(|c| c.state.host_session_id())
                    .is_some()
            },
        );
        let host_sid = h
            .client
            .as_ref()
            .unwrap()
            .state
            .host_session_id()
            .unwrap()
            .to_owned();
        assert_eq!(h.app.xdg_session_manager_version(), Some(1));
        assert_eq!(h.app.xx_session_manager_version(), Some(1));

        // 1. App #1 obtains a new `xdg_session_v1`.
        let app_sess_1 = h.app.xdg_get_session(ClientXdgSessionReason::Launch, None);
        let app_sess_1_id = app_sess_1.id();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "App #1 receives xdg_session_v1.created",
            |h| {
                h.app.state.xdg_session_events.iter().any(|(oid, ev)| {
                    *oid == app_sess_1_id && matches!(ev, AppSessionEvent::Created(_))
                })
            },
        );
        app_sid_1 = h
            .app
            .state
            .xdg_session_events
            .iter()
            .find_map(|(oid, ev)| match ev {
                AppSessionEvent::Created(id) if *oid == app_sess_1_id => Some(id.clone()),
                _ => None,
            })
            .expect("Missing xdg_session_v1.created.");
        assert!(state_dir::is_valid_app_session_id(&app_sid_1));

        // 2. Late `add_toplevel` AFTER initial commit: pre-seed a stale
        //    `"app:<sid>:main"` entry on `MockHost` to verify cross-laptop
        //    `remove_toplevel` + `rename("surf:..." -> "app:<sid>:main")` with
        //    zero protocol errors and NO spurious `restored` event.
        let frame_a = make_pattern_frame(160, 112, 17);
        let (win_a, _buf_a) = map_initial_toplevel(
            &mut h,
            "App Win A",
            "org.wprs.e2e.app_sess.a",
            None,
            160,
            112,
            &frame_a,
        );
        let win_a_surf_key = h.host.state.xdg_session_restore_toplevel_calls[0].0.clone();
        assert!(win_a_surf_key.starts_with("surf:"));

        let app_main_key = state_dir::format_app_session_key(&app_sid_1, "main");
        let app_editor_key = state_dir::format_app_session_key(&app_sid_1, "editor");
        let app_scratch_key = state_dir::format_app_session_key(&app_sid_1, "scratch");
        h.host
            .set_saved_toplevel_placement(&host_sid, &app_main_key, Some((500, 400)), false);

        let ts_a = h.app.xdg_add_toplevel(&app_sess_1, &win_a, "main");
        h.pump_until(
            DEFAULT_TIMEOUT,
            "MockHost removes stale key and renames surf:... -> app:<sid>:main",
            |h| {
                h.host
                    .state
                    .xdg_session_remove_toplevel_calls
                    .contains(&app_main_key)
                    && h.host
                        .state
                        .xdg_toplevel_session_rename_calls
                        .contains(&(win_a_surf_key.clone(), app_main_key.clone()))
            },
        );
        assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);
        assert!(h.app.state.xdg_toplevel_restored.is_empty());
        assert_eq!(
            h.host.persisted_session_toplevel_names(&host_sid),
            vec![app_main_key.clone()],
        );

        // 3. Live `xdg_toplevel_session_v1.rename("editor")` moves host saved
        //    placement (800x600 Maximized) onto `"app:<sid>:editor"`.
        h.host
            .set_saved_toplevel_placement(&host_sid, &app_main_key, Some((800, 600)), true);
        ts_a.rename("editor".to_owned());
        h.app.flush();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "MockHost renames app:<sid>:main -> app:<sid>:editor",
            |h| {
                h.host
                    .state
                    .xdg_toplevel_session_rename_calls
                    .contains(&(app_main_key.clone(), app_editor_key.clone()))
            },
        );
        assert_eq!(
            h.host.saved_toplevel_placement(&host_sid, &app_editor_key),
            Some((Some((800, 600)), true)),
        );
        assert_eq!(
            h.host.saved_toplevel_placement(&host_sid, &app_main_key),
            None
        );
        assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);

        // 4. Pre-commit `add_toplevel(B, "scratch")`, map Window B, then clean
        //    app exit (`destroy()` + close windows): both `"app:..."` keys MUST
        //    survive in BOTH `wprsd` (`app-sessions.json`) and `MockHost`.
        let win_b = h
            .app
            .create_toplevel_uncommitted("App Win B", "org.wprs.e2e.app_sess.b", None);
        let ts_b = h.app.xdg_add_toplevel(&app_sess_1, &win_b, "scratch");
        let frame_b = make_pattern_frame(160, 112, 29);
        let _buf_b =
            commit_and_map_uncommitted_toplevel(&mut h, None, &win_b, 160, 112, &frame_b, 2);
        assert!(
            h.host
                .state
                .xdg_session_add_toplevel_calls
                .contains(&(app_scratch_key.clone(), true)),
            "Pre-commit add_toplevel must arrive before initial wl_surface.commit: {:?}",
            h.host.state.xdg_session_add_toplevel_calls,
        );
        assert!(h.app.state.xdg_toplevel_restored.is_empty());

        ts_a.destroy();
        ts_b.destroy();
        app_sess_1.destroy();
        win_a.destroy();
        win_b.destroy();
        h.app.flush();
        h.pump_until(DEFAULT_TIMEOUT, "App #1 windows torn down on host", |h| {
            h.host.toplevel_count() == 0
        });
        h.roundtrip_app();

        let mut expected_keys = vec![app_editor_key.clone(), app_scratch_key.clone()];
        expected_keys.sort();
        assert_eq!(
            h.host.persisted_session_toplevel_names(&host_sid),
            expected_keys,
        );
        h.server.state_mut().flush_app_sessions_store();
        let app_sessions_json = fs::read_to_string(server_state_dir.join("app-sessions.json"))
            .expect("wprsd must persist app-sessions.json.");
        assert!(app_sessions_json.contains(&app_sid_1));
        assert!(app_sessions_json.contains("editor"));
        assert!(app_sessions_json.contains("scratch"));

        // 5. Detach `wprsc` #1 and reconnect `wprsc` #2 on SAME `MockHost` +
        //    SAME `client_state_dir`. App #2 restores `app_sid_1` and calls
        //    `restore_toplevel(A2, "editor")` before commit -> verify
        //    `XdgToplevelSessionRestored` arrives STRICTLY BEFORE initial
        //    `XdgToplevelConfigure(800, 600)` + `Maximized`.
        h.disconnect_client();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsd observes wprsc #1 detach and MockHost sees session.destroy()",
            |h| {
                !h.server.state().serializer.other_end_connected()
                    && h.host.state.xdg_session_destroyed_count == 1
            },
        );
        h.reconnect_client_on_same_host(make_client_options());
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsc #2 restores host session and preserves app keys",
            |h| {
                h.client
                    .as_ref()
                    .is_some_and(|c| c.state.initial_sync_completed_sessions() >= 1)
                    && h.host.state.xdg_session_restored_count == 1
            },
        );
        assert_eq!(
            h.host.persisted_session_toplevel_names(&host_sid),
            expected_keys,
        );

        let app2_idx = h.add_extra_remote_app();
        let app_sess_2 = h.extra_apps[app2_idx]
            .xdg_get_session(ClientXdgSessionReason::SessionRestore, Some(&app_sid_1));
        let app_sess_2_id = app_sess_2.id();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "App #2 receives xdg_session_v1.restored",
            |h| {
                h.extra_apps[app2_idx]
                    .state
                    .xdg_session_events
                    .iter()
                    .any(|(oid, ev)| *oid == app_sess_2_id && *ev == AppSessionEvent::Restored)
            },
        );

        let win_a2 = h.extra_apps[app2_idx].create_toplevel_uncommitted(
            "App Win A Restored",
            "org.wprs.e2e.app_sess.a",
            None,
        );
        let win_a2_xdg_id = win_a2.xdg_surface.id();
        h.extra_apps[app2_idx]
            .state
            .session_and_configure_trace
            .clear();
        let ts_a2 = h.extra_apps[app2_idx].xdg_restore_toplevel(&app_sess_2, &win_a2, "editor");
        let ts_a2_id = ts_a2.id();
        win_a2.surface.commit();
        h.extra_apps[app2_idx].flush();

        h.pump_until(
            DEFAULT_TIMEOUT,
            "App #2 receives truthful restored event strictly before restored 800x600 Maximized configure",
            |h| {
                let st = &h.extra_apps[app2_idx].state;
                st.xdg_toplevel_restored.contains(&ts_a2_id)
                    && st.toplevel_configures.iter().any(|cfg| {
                        cfg.xdg_surface_id == win_a2_xdg_id
                            && cfg.width == 800
                            && cfg.height == 600
                            && cfg.states.contains(&client_xdg_toplevel::State::Maximized)
                    })
            },
        );

        let trace = &h.extra_apps[app2_idx].state.session_and_configure_trace;
        let restored_pos = trace
            .iter()
            .position(|ev| {
                matches!(
                    ev,
                    AppSessionConfigureTrace::XdgToplevelSessionRestored(id) if *id == ts_a2_id
                )
            })
            .expect("Missing XdgToplevelSessionRestored in trace.");
        let toplevel_cfg_pos = trace
            .iter()
            .position(|ev| {
                *ev == AppSessionConfigureTrace::XdgToplevelConfigure {
                    xdg_surface_id: win_a2_xdg_id.clone(),
                    width: 800,
                    height: 600,
                }
            })
            .expect("Missing restored XdgToplevelConfigure(800, 600) in trace.");
        let surface_cfg_pos = trace
            .iter()
            .position(|ev| {
                matches!(
                    ev,
                    AppSessionConfigureTrace::XdgSurfaceConfigure { xdg_surface_id, .. }
                        if *xdg_surface_id == win_a2_xdg_id
                )
            })
            .expect("Missing initial XdgSurfaceConfigure in trace.");
        assert!(
            restored_pos < toplevel_cfg_pos && toplevel_cfg_pos < surface_cfg_pos,
            "xdg_toplevel_session_v1.restored MUST precede initial xdg_toplevel.configure and xdg_surface.configure: {trace:?}",
        );

        // Complete initial mapping of Window A2 so it stays live across the
        // next detach/reconnect too.
        let a2_serial = h.extra_apps[app2_idx]
            .state
            .toplevel_configures
            .iter()
            .rfind(|cfg| cfg.xdg_surface_id == win_a2_xdg_id)
            .unwrap()
            .serial;
        let frame_a2 = make_pattern_frame(160, 112, 31);
        let buf_a2 =
            h.extra_apps[app2_idx].create_shm_buffer(160, 112, wl_shm::Format::Argb8888, &frame_a2);
        win_a2.xdg_surface.ack_configure(a2_serial);
        win_a2.xdg_surface.set_window_geometry(0, 0, 160, 112);
        win_a2.surface.attach(Some(&buf_a2.wl_buffer), 0, 0);
        win_a2.surface.damage_buffer(0, 0, 160, 112);
        win_a2.surface.commit();
        h.extra_apps[app2_idx].flush();
        h.pump_until(DEFAULT_TIMEOUT, "Window A2 mapped on host", |h| {
            h.host.toplevel_count() == 1
        });

        // 6. Truthfulness: `restore_toplevel` for an unknown name MUST NOT emit
        //    `restored` (equivalent to `add_toplevel` per spec).
        let win_c = h.extra_apps[app2_idx].create_toplevel_uncommitted(
            "Never Existed",
            "org.wprs.e2e.app_sess.c",
            None,
        );
        let win_c_xdg_id = win_c.xdg_surface.id();
        let ts_c =
            h.extra_apps[app2_idx].xdg_restore_toplevel(&app_sess_2, &win_c, "never_existed");
        let ts_c_id = ts_c.id();
        win_c.surface.commit();
        h.extra_apps[app2_idx].flush();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "Window C receives initial configure",
            |h| {
                h.extra_apps[app2_idx]
                    .state
                    .toplevel_configures
                    .iter()
                    .any(|cfg| cfg.xdg_surface_id == win_c_xdg_id)
            },
        );
        assert!(
            !h.extra_apps[app2_idx]
                .state
                .xdg_toplevel_restored
                .contains(&ts_c_id),
            "restore_toplevel for unknown name must NOT emit restored.",
        );
        ts_c.destroy();
        win_c.destroy();
        h.extra_apps[app2_idx].flush();
        h.pump_until(DEFAULT_TIMEOUT, "Window C closed cleanly", |h| {
            h.host.toplevel_count() == 1
        });

        // 7. Create a second session `app_sid_2` with `"temp"`, then detach
        //    `wprsc` #2. While detached, remove `"scratch"` via
        //    `remove_toplevel` AND delete `app_sid_2` via `session.remove()`.
        //    Reconnect `wprsc` #3 and verify `ActiveAppSessionKeys` set-diff
        //    reconciliation purges BOTH `"app:<sid1>:scratch"` and
        //    `"app:<sid2>:temp"` from `MockHost` while keeping `"editor"` and
        //    emitting zero duplicate `restored` events on live `win_a2`.
        let app_sess_temp = h.app.xdg_get_session(ClientXdgSessionReason::Launch, None);
        let app_sess_temp_id = app_sess_temp.id();
        h.pump_until(DEFAULT_TIMEOUT, "second xdg session created", |h| {
            h.app.state.xdg_session_events.iter().any(|(oid, ev)| {
                *oid == app_sess_temp_id && matches!(ev, AppSessionEvent::Created(_))
            })
        });
        let app_sid_2 = h
            .app
            .state
            .xdg_session_events
            .iter()
            .find_map(|(oid, ev)| match ev {
                AppSessionEvent::Created(id) if *oid == app_sess_temp_id => Some(id.clone()),
                _ => None,
            })
            .expect("Missing second xdg_session_v1.created.");
        let app_temp_key = state_dir::format_app_session_key(&app_sid_2, "temp");

        let win_d = h
            .app
            .create_toplevel_uncommitted("Temp Win", "org.wprs.e2e.app_sess.d", None);
        let ts_d = h.app.xdg_add_toplevel(&app_sess_temp, &win_d, "temp");
        let frame_d = make_pattern_frame(160, 112, 37);
        let _buf_d =
            commit_and_map_uncommitted_toplevel(&mut h, None, &win_d, 160, 112, &frame_d, 2);
        ts_d.destroy();
        win_d.destroy();
        h.app.flush();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "Temp window closes while keeping app:<sid2>:temp persisted on host",
            |h| {
                h.host.toplevel_count() == 1
                    && h.host
                        .persisted_session_toplevel_names(&host_sid)
                        .contains(&app_temp_key)
            },
        );

        h.disconnect_client();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsd observes wprsc #2 detach before detached removals",
            |h| {
                !h.server.state().serializer.other_end_connected()
                    && h.host.state.xdg_session_destroyed_count == 2
            },
        );

        app_sess_2.remove_toplevel("scratch".to_owned());
        h.extra_apps[app2_idx].flush();
        app_sess_temp.remove();
        h.app.flush();
        h.roundtrip_app();
        let sync2 = h.extra_apps[app2_idx].start_sync();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "App #2 sync after detached remove_toplevel",
            |_| sync2.load(Ordering::Acquire),
        );

        h.reconnect_client_on_same_host(make_client_options());
        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsc #3 reconciles detached remove_toplevel and session.remove keys on InitialSyncComplete",
            |h| {
                h.client
                    .as_ref()
                    .is_some_and(|c| c.state.initial_sync_completed_sessions() >= 1)
                    && h.host.toplevel_count() == 1
                    && h.host
                        .state
                        .xdg_session_remove_toplevel_calls
                        .contains(&app_scratch_key)
                    && h.host
                        .state
                        .xdg_session_remove_toplevel_calls
                        .contains(&app_temp_key)
            },
        );
        let remaining_host_keys = h.host.persisted_session_toplevel_names(&host_sid);
        assert!(remaining_host_keys.contains(&app_editor_key));
        assert!(!remaining_host_keys.contains(&app_scratch_key));
        assert!(!remaining_host_keys.contains(&app_temp_key));
        assert_eq!(
            h.extra_apps[app2_idx].state.xdg_toplevel_restored,
            vec![ts_a2_id],
            "Reconnecting wprsc must not emit a duplicate restored event on already-restored toplevel.",
        );
        assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);
        assert!(h.app.protocol_error().is_none());
        assert!(h.extra_apps[app2_idx].protocol_error().is_none());

        // Destroying `xdg_session_v1` while `win_a2` stays open must detach the
        // host `"app:..."` handle via `destroy()` (switching `win_a2` back to
        // `"surf:..."` so subsequent moves don't mutate the frozen session
        // state) WITHOUT calling `remove_toplevel` on `app_editor_key`.
        let surf_adds_before = h
            .host
            .state
            .xdg_session_add_toplevel_calls
            .iter()
            .filter(|(k, _)| k.starts_with("surf:"))
            .count();
        let editor_removes_before = h
            .host
            .state
            .xdg_session_remove_toplevel_calls
            .iter()
            .filter(|k| *k == &app_editor_key)
            .count();
        ts_a2.destroy();
        app_sess_2.destroy();
        h.extra_apps[app2_idx].flush();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "xdg_session_v1.destroy detaches open toplevel onto surf:... while preserving app_editor_key",
            |h| {
                h.host
                    .state
                    .xdg_session_add_toplevel_calls
                    .iter()
                    .filter(|(k, _)| k.starts_with("surf:"))
                    .count()
                    > surf_adds_before
                    && h.host.toplevel_count() == 1
            },
        );
        assert!(
            h.host
                .persisted_session_toplevel_names(&host_sid)
                .contains(&app_editor_key),
            "xdg_session_v1.destroy() while window is open must preserve persisted app_editor_key on host.",
        );
        let editor_removes_after = h
            .host
            .state
            .xdg_session_remove_toplevel_calls
            .iter()
            .filter(|k| *k == &app_editor_key)
            .count();
        assert_eq!(
            editor_removes_after, editor_removes_before,
            "xdg_session_v1.destroy() must never call remove_toplevel on app_editor_key.",
        );
        win_a2.destroy();
        h.extra_apps[app2_idx].flush();
        h.pump_until(DEFAULT_TIMEOUT, "Window A2 torn down cleanly", |h| {
            h.host.toplevel_count() == 0
        });
    }

    // 8. Truthfulness without host `xdg_session_manager_v1`: even when `wprsd`
    //    has `"editor"` persisted on disk for `app_sid_1`, `restore_toplevel`
    //    MUST NOT emit a fake `restored` event because the host compositor does
    //    not advertise `xdg_session_manager_v1`.
    {
        let mut h_no_host = E2eHarness::with_mock_host_and_server_state_dir(
            "wprsd-xdg-app-session-no-host-mgr",
            ClientOptions::default(),
            MockHost::with_xdg_session_manager(false),
            Some(server_state_dir),
        );
        let sess = h_no_host
            .app
            .xdg_get_session(ClientXdgSessionReason::SessionRestore, Some(&app_sid_1));
        let sess_id = sess.id();
        h_no_host.pump_until(
            DEFAULT_TIMEOUT,
            "wprsd restores persisted app session even without host manager",
            |h| {
                h.app
                    .state
                    .xdg_session_events
                    .iter()
                    .any(|(oid, ev)| *oid == sess_id && *ev == AppSessionEvent::Restored)
            },
        );
        let win = h_no_host.app.create_toplevel_uncommitted(
            "No Host Mgr",
            "org.wprs.e2e.app_sess.nohost",
            None,
        );
        let win_xdg_id = win.xdg_surface.id();
        let ts = h_no_host.app.xdg_restore_toplevel(&sess, &win, "editor");
        win.surface.commit();
        h_no_host.app.flush();
        h_no_host.pump_until(
            DEFAULT_TIMEOUT,
            "initial configure arrives without host xdg_session_manager_v1",
            |h| {
                h.app
                    .state
                    .toplevel_configures
                    .iter()
                    .any(|cfg| cfg.xdg_surface_id == win_xdg_id)
            },
        );
        assert!(
            h_no_host.app.state.xdg_toplevel_restored.is_empty(),
            "Must never fake xdg_toplevel_session_v1.restored when host lacks xdg_session_manager_v1.",
        );
        ts.destroy();
        sess.destroy();
        win.destroy();
        h_no_host.app.flush();
        h_no_host.roundtrip_app();
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wprsd_xx_session_manager_v1_chrome_restore_crash_vs_close() {
    let state_root = IsolatedStateDir::new("wprsd-xx-app-session");
    let server_state_dir = state_root.path().join("wprsd-state");
    let client_state_dir = state_root.path().join("wprsc-state");

    let make_client_options = || ClientOptions {
        state_dir: Some(client_state_dir.clone()),
        desktop_env: "GNOME".to_owned(),
        ..ClientOptions::default()
    };

    let mut h = E2eHarness::with_mock_host_and_server_state_dir(
        "wprsd-xx-app-session",
        make_client_options(),
        MockHost::new(),
        Some(server_state_dir.clone()),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc #1 receives xdg_session_v1.created",
        |h| {
            h.client
                .as_ref()
                .and_then(|c| c.state.host_session_id())
                .is_some()
        },
    );
    let host_sid = h
        .client
        .as_ref()
        .unwrap()
        .state
        .host_session_id()
        .unwrap()
        .to_owned();

    // 1. Chrome-style App #1 binds `xx_session_manager_v1`, gets a new session,
    //    and maps `"win1"` and `"win2"` via `xx_add_toplevel`.
    let chrome1_idx = h.add_extra_remote_app();
    assert_eq!(
        h.extra_apps[chrome1_idx].xx_session_manager_version(),
        Some(1),
    );
    let xx_sess_1 = h.extra_apps[chrome1_idx].xx_get_session(ClientXxSessionReason::Launch, None);
    let xx_sess_1_id = xx_sess_1.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "Chrome App #1 receives xx_session_v1.created",
        |h| {
            h.extra_apps[chrome1_idx]
                .state
                .xx_session_events
                .iter()
                .any(|(oid, ev)| *oid == xx_sess_1_id && matches!(ev, AppSessionEvent::Created(_)))
        },
    );
    let xx_sid = h.extra_apps[chrome1_idx]
        .state
        .xx_session_events
        .iter()
        .find_map(|(oid, ev)| match ev {
            AppSessionEvent::Created(id) if *oid == xx_sess_1_id => Some(id.clone()),
            _ => None,
        })
        .expect("Missing xx_session_v1.created.");
    assert!(state_dir::is_valid_app_session_id(&xx_sid));

    let app_win1_key = state_dir::format_app_session_key(&xx_sid, "win1");
    let app_win2_key = state_dir::format_app_session_key(&xx_sid, "win2");

    let w1 = h.extra_apps[chrome1_idx].create_toplevel_uncommitted(
        "Chrome Win 1",
        "org.chromium.Chromium",
        None,
    );
    let ts1 = h.extra_apps[chrome1_idx].xx_add_toplevel(&xx_sess_1, &w1, "win1");
    let frame1 = make_pattern_frame(160, 112, 41);
    let buf1 =
        commit_and_map_uncommitted_toplevel(&mut h, Some(chrome1_idx), &w1, 160, 112, &frame1, 1);

    let w2 = h.extra_apps[chrome1_idx].create_toplevel_uncommitted(
        "Chrome Win 2",
        "org.chromium.Chromium",
        None,
    );
    let ts2 = h.extra_apps[chrome1_idx].xx_add_toplevel(&xx_sess_1, &w2, "win2");
    let frame2 = make_pattern_frame(160, 112, 43);
    let buf2 =
        commit_and_map_uncommitted_toplevel(&mut h, Some(chrome1_idx), &w2, 160, 112, &frame2, 2);
    assert!(
        h.extra_apps[chrome1_idx]
            .state
            .xx_toplevel_restored
            .is_empty()
    );

    let mut both_keys = vec![app_win1_key.clone(), app_win2_key.clone()];
    both_keys.sort();
    assert_eq!(
        h.host.persisted_session_toplevel_names(&host_sid),
        both_keys,
    );
    h.host
        .set_saved_toplevel_placement(&host_sid, &app_win1_key, Some((1024, 700)), true);

    // 2. Explicit `xdg_toplevel.destroy()` on Window 2 (live close) MUST auto-
    //    remove `"win2"` per `xx-session-management-v1` and notify `MockHost`.
    w2.destroy();
    h.extra_apps[chrome1_idx].flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "explicit xdg_toplevel.destroy removes win2 from wprsd and MockHost",
        |h| {
            h.host.toplevel_count() == 1
                && h.host
                    .state
                    .xdg_session_remove_toplevel_calls
                    .contains(&app_win2_key)
        },
    );
    assert_eq!(
        h.host.persisted_session_toplevel_names(&host_sid),
        vec![app_win1_key.clone()],
    );
    h.server.state_mut().flush_app_sessions_store();
    let json_after_close = fs::read_to_string(server_state_dir.join("app-sessions.json"))
        .expect("app-sessions.json must exist after explicit close.");
    assert!(json_after_close.contains("win1"));
    assert!(!json_after_close.contains("win2"));

    // 3. Abrupt Chrome crash/disconnect (drop proxies + close Wayland socket
    //    WITHOUT sending `xdg_toplevel.destroy()`) MUST PRESERVE `"win1"` in
    //    BOTH `wprsd` and `MockHost`.
    drop(buf1);
    drop(buf2);
    drop(ts1);
    drop(ts2);
    drop(xx_sess_1);
    drop(w1);
    h.extra_apps.clear();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down crashed Chrome Window 1 while preserving app:<sid>:win1",
        |h| h.host.toplevel_count() == 0,
    );
    assert_eq!(
        h.host.persisted_session_toplevel_names(&host_sid),
        vec![app_win1_key.clone()],
    );
    h.server.state_mut().flush_app_sessions_store();
    let json_after_crash = fs::read_to_string(server_state_dir.join("app-sessions.json"))
        .expect("app-sessions.json must survive Chrome crash.");
    assert!(json_after_crash.contains("win1"));

    // 4. Restart `wprsd` with SAME `server_state_dir` and reconnect `wprsc` #2
    //    on SAME `MockHost` + SAME `client_state_dir`. Chrome App #2 recovers
    //    `xx_sid` and calls `xx_restore_toplevel("win1")` before commit ->
    //    verify `xx_toplevel_session_v1.restored(w1_new.xdg_toplevel)` arrives
    //    STRICTLY BEFORE initial `xdg_toplevel.configure(1024, 700)` +
    //    `Maximized`.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives wprsc #1 session.destroy() before wprsd restart",
        |h| h.host.state.xdg_session_destroyed_count == 1,
    );
    h.stop_server();
    h.start_restarted_server_with_state_dir(
        ServerOptions::default(),
        Some(server_state_dir.clone()),
    );
    h.reconnect_client_on_same_host(make_client_options());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc #2 reconnects to restarted wprsd and preserves app:<sid>:win1",
        |h| {
            h.client
                .as_ref()
                .is_some_and(|c| c.state.initial_sync_completed_sessions() >= 1)
                && h.host.state.xdg_session_restored_count == 1
        },
    );
    assert_eq!(
        h.host.saved_toplevel_placement(&host_sid, &app_win1_key),
        Some((Some((1024, 700)), true)),
    );

    let chrome2_idx = h.add_extra_remote_app();
    let xx_sess_2 =
        h.extra_apps[chrome2_idx].xx_get_session(ClientXxSessionReason::Recover, Some(&xx_sid));
    let xx_sess_2_id = xx_sess_2.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "Chrome App #2 receives xx_session_v1.restored",
        |h| {
            h.extra_apps[chrome2_idx]
                .state
                .xx_session_events
                .iter()
                .any(|(oid, ev)| *oid == xx_sess_2_id && *ev == AppSessionEvent::Restored)
        },
    );

    let w1_new = h.extra_apps[chrome2_idx].create_toplevel_uncommitted(
        "Chrome Win 1 Recovered",
        "org.chromium.Chromium",
        None,
    );
    let w1_new_xdg_id = w1_new.xdg_surface.id();
    let w1_new_toplevel_id = w1_new.xdg_toplevel.id();
    h.extra_apps[chrome2_idx]
        .state
        .session_and_configure_trace
        .clear();
    let ts1_new = h.extra_apps[chrome2_idx].xx_restore_toplevel(&xx_sess_2, &w1_new, "win1");
    let ts1_new_id = ts1_new.id();
    w1_new.surface.commit();
    h.extra_apps[chrome2_idx].flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "Chrome App #2 receives xx_toplevel_session_v1.restored before 1024x700 Maximized configure",
        |h| {
            let st = &h.extra_apps[chrome2_idx].state;
            st.xx_toplevel_restored
                .contains(&(ts1_new_id.clone(), w1_new_toplevel_id.clone()))
                && st.toplevel_configures.iter().any(|cfg| {
                    cfg.xdg_surface_id == w1_new_xdg_id
                        && cfg.width == 1024
                        && cfg.height == 700
                        && cfg.states.contains(&client_xdg_toplevel::State::Maximized)
                })
        },
    );

    let trace = &h.extra_apps[chrome2_idx].state.session_and_configure_trace;
    let restored_pos = trace
        .iter()
        .position(|ev| {
            *ev == AppSessionConfigureTrace::XxToplevelSessionRestored {
                session_id: ts1_new_id.clone(),
                toplevel_id: w1_new_toplevel_id.clone(),
            }
        })
        .expect("Missing XxToplevelSessionRestored in trace.");
    let toplevel_cfg_pos = trace
        .iter()
        .position(|ev| {
            *ev == AppSessionConfigureTrace::XdgToplevelConfigure {
                xdg_surface_id: w1_new_xdg_id.clone(),
                width: 1024,
                height: 700,
            }
        })
        .expect("Missing restored XdgToplevelConfigure(1024, 700) in trace.");
    let surface_cfg_pos = trace
        .iter()
        .position(|ev| {
            matches!(
                ev,
                AppSessionConfigureTrace::XdgSurfaceConfigure { xdg_surface_id, .. }
                    if *xdg_surface_id == w1_new_xdg_id
            )
        })
        .expect("Missing initial XdgSurfaceConfigure in trace.");
    assert!(
        restored_pos < toplevel_cfg_pos && toplevel_cfg_pos < surface_cfg_pos,
        "xx_toplevel_session_v1.restored MUST precede initial xdg_toplevel.configure and xdg_surface.configure: {trace:?}",
    );

    // Map recovered Window 1 on host, then call `xx_toplevel_session_v1.remove()`
    // and verify immediate deletion from both `wprsd` and `MockHost`.
    let w1_serial = h.extra_apps[chrome2_idx]
        .state
        .toplevel_configures
        .iter()
        .rfind(|cfg| cfg.xdg_surface_id == w1_new_xdg_id)
        .unwrap()
        .serial;
    let frame_rec = make_pattern_frame(160, 112, 47);
    let buf_rec =
        h.extra_apps[chrome2_idx].create_shm_buffer(160, 112, wl_shm::Format::Argb8888, &frame_rec);
    w1_new.xdg_surface.ack_configure(w1_serial);
    w1_new.xdg_surface.set_window_geometry(0, 0, 160, 112);
    w1_new.surface.attach(Some(&buf_rec.wl_buffer), 0, 0);
    w1_new.surface.damage_buffer(0, 0, 160, 112);
    w1_new.surface.commit();
    h.extra_apps[chrome2_idx].flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "recovered Chrome Window 1 mapped on host",
        |h| h.host.toplevel_count() == 1,
    );

    ts1_new.remove();
    h.extra_apps[chrome2_idx].flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "xx_toplevel_session_v1.remove deletes app:<sid>:win1 from MockHost",
        |h| {
            h.host
                .state
                .xdg_session_remove_toplevel_calls
                .contains(&app_win1_key)
                && !h
                    .host
                    .persisted_session_toplevel_names(&host_sid)
                    .contains(&app_win1_key)
        },
    );
    h.server.state_mut().flush_app_sessions_store();
    let json_after_remove = fs::read_to_string(server_state_dir.join("app-sessions.json"))
        .expect("app-sessions.json readable after xx_toplevel_session_v1.remove.");
    assert!(!json_after_remove.contains("win1"));

    xx_sess_2.destroy();
    w1_new.destroy();
    h.extra_apps[chrome2_idx].flush();
    h.pump_until(DEFAULT_TIMEOUT, "recovered Chrome Window 1 closed", |h| {
        h.host.toplevel_count() == 0
    });

    // 5. Verify `xx` protocol errors using dedicated extra apps:
    //    (a) Same-client `get_session` -> `xx_session_manager_v1::Error::InUse`.
    let err_in_use_idx = h.add_extra_remote_app();
    h.extra_apps[err_in_use_idx].allow_protocol_error = true;
    let dup_s1 = h.extra_apps[err_in_use_idx].xx_get_session(ClientXxSessionReason::Launch, None);
    let dup_s1_id = dup_s1.id();
    h.pump_until(DEFAULT_TIMEOUT, "dup_s1 created", |h| {
        h.extra_apps[err_in_use_idx]
            .state
            .xx_session_events
            .iter()
            .any(|(oid, ev)| *oid == dup_s1_id && matches!(ev, AppSessionEvent::Created(_)))
    });
    let dup_sid = h.extra_apps[err_in_use_idx]
        .state
        .xx_session_events
        .iter()
        .find_map(|(oid, ev)| match ev {
            AppSessionEvent::Created(id) if *oid == dup_s1_id => Some(id.clone()),
            _ => None,
        })
        .expect("Missing dup_s1 created.");
    let _dup_s2 =
        h.extra_apps[err_in_use_idx].xx_get_session(ClientXxSessionReason::Recover, Some(&dup_sid));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "same-client duplicate xx get_session triggers InUse protocol error",
        |h| h.extra_apps[err_in_use_idx].protocol_error.is_some(),
    );
    assert_eq!(
        h.extra_apps[err_in_use_idx]
            .protocol_error
            .as_ref()
            .unwrap()
            .code,
        ClientXxSessionManagerError::InUse as u32,
    );

    //    (b) Post-commit `restore_toplevel` -> `xx_session_v1::Error::AlreadyMapped`.
    let err_mapped_idx = h.add_extra_remote_app();
    h.extra_apps[err_mapped_idx].allow_protocol_error = true;
    let mapped_sess =
        h.extra_apps[err_mapped_idx].xx_get_session(ClientXxSessionReason::Launch, None);
    let mapped_sess_id = mapped_sess.id();
    h.pump_until(DEFAULT_TIMEOUT, "mapped_sess created", |h| {
        h.extra_apps[err_mapped_idx]
            .state
            .xx_session_events
            .iter()
            .any(|(oid, ev)| *oid == mapped_sess_id && matches!(ev, AppSessionEvent::Created(_)))
    });
    let committed_tl = h.extra_apps[err_mapped_idx].create_toplevel(
        "Already Committed",
        "org.chromium.Chromium",
        None,
    );
    let committed_xdg_id = committed_tl.xdg_surface.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "committed_tl receives initial configure before bad restore_toplevel",
        |h| {
            h.extra_apps[err_mapped_idx]
                .state
                .toplevel_configures
                .iter()
                .any(|cfg| cfg.xdg_surface_id == committed_xdg_id)
        },
    );
    let _bad_ts =
        h.extra_apps[err_mapped_idx].xx_restore_toplevel(&mapped_sess, &committed_tl, "too-late");
    h.pump_until(
        DEFAULT_TIMEOUT,
        "post-commit xx restore_toplevel triggers AlreadyMapped protocol error",
        |h| h.extra_apps[err_mapped_idx].protocol_error.is_some(),
    );
    assert_eq!(
        h.extra_apps[err_mapped_idx]
            .protocol_error
            .as_ref()
            .unwrap()
            .code,
        ClientXxSessionError::AlreadyMapped as u32,
    );
    assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_ff11_xx_host_integrates_with_wprsd_app_session_restored_end_to_end() {
    use wprsc::client::HostSessionProtocol;

    let state_root = IsolatedStateDir::new("ff11-xx-host-app-session");
    let server_state_dir = state_root.path().join("wprsd-state");
    let client_state_dir = state_root.path().join("wprsc-state");

    let make_client_options = || ClientOptions {
        state_dir: Some(client_state_dir.clone()),
        desktop_env: "KDE".to_owned(),
        ..ClientOptions::default()
    };

    // Host compositor advertises ONLY `xx_session_manager_v1` (e.g. KWin 6.x),
    // while remote app uses `wprsd`'s `xdg_session_manager_v1` / `xx_session_manager_v1`.
    let mut h = E2eHarness::with_mock_host_and_server_state_dir(
        "ff11-xx-host-app-e2e",
        make_client_options(),
        MockHost::with_session_managers(false, true),
        Some(server_state_dir),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc binds xx_session_manager_v1 and receives created",
        |h| {
            h.client
                .as_ref()
                .and_then(|c| c.state.host_session_id())
                .is_some()
        },
    );
    assert_eq!(
        h.client.as_ref().unwrap().state.host_session_protocol(),
        Some(HostSessionProtocol::Xx),
    );
    let host_sid = h
        .client
        .as_ref()
        .unwrap()
        .state
        .host_session_id()
        .unwrap()
        .to_owned();

    // 1. Remote app creates an `xx_session_v1`, maps window "browser-main",
    //    and renames/persists placement on the `xx`-only host.
    let app1_idx = h.add_extra_remote_app();
    let app_sess1 = h.extra_apps[app1_idx].xx_get_session(ClientXxSessionReason::Launch, None);
    let app_sess1_id = app_sess1.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "app1 receives xx_session_v1.created",
        |h| {
            h.extra_apps[app1_idx]
                .state
                .xx_session_events
                .iter()
                .any(|(oid, ev)| *oid == app_sess1_id && matches!(ev, AppSessionEvent::Created(_)))
        },
    );
    let app_sid = h.extra_apps[app1_idx]
        .state
        .xx_session_events
        .iter()
        .find_map(|(oid, ev)| match ev {
            AppSessionEvent::Created(id) if *oid == app_sess1_id => Some(id.clone()),
            _ => None,
        })
        .expect("Missing xx_session_v1.created.");
    let app_key = state_dir::format_app_session_key(&app_sid, "browser-main");

    let w1 = h.extra_apps[app1_idx].create_toplevel_uncommitted(
        "Browser Main",
        "org.mozilla.firefox",
        None,
    );
    let ts1 = h.extra_apps[app1_idx].xx_add_toplevel(&app_sess1, &w1, "browser-main");
    let frame1 = make_pattern_frame(160, 112, 77);
    let buf1 =
        commit_and_map_uncommitted_toplevel(&mut h, Some(app1_idx), &w1, 160, 112, &frame1, 1);
    assert_eq!(
        h.host.persisted_session_toplevel_names(&host_sid),
        vec![app_key.clone()],
    );
    h.host
        .set_saved_toplevel_placement(&host_sid, &app_key, Some((1100, 720)), true);

    // 2. Simulate abrupt remote app crash/disconnect: `app:<sid>:browser-main`
    //    MUST NOT be removed from the `xx`-only host!
    drop(buf1);
    drop(ts1);
    drop(app_sess1);
    drop(w1);
    h.extra_apps.clear();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "crashed app window closes on xx-only host while preserving app key",
        |h| h.host.toplevel_count() == 0,
    );
    assert_eq!(
        h.host.persisted_session_toplevel_names(&host_sid),
        vec![app_key.clone()],
    );
    assert!(
        h.host.state.xx_toplevel_session_removed_names.is_empty(),
        "Closing/crashing an app-managed toplevel must NOT call xx_toplevel_session_v1.remove().",
    );

    // 3. Restart remote app #2 recovering `app_sid` and restoring "browser-main"
    //    -> host `xx_toplevel_session_v1.restored(toplevel)` MUST propagate
    //    `session_restored = true` back through `wprsc` -> `wprsd` -> remote app
    //    STRICTLY BEFORE initial configure (1100x720 Maximized)!
    let app2_idx = h.add_extra_remote_app();
    let app_sess2 =
        h.extra_apps[app2_idx].xx_get_session(ClientXxSessionReason::Recover, Some(&app_sid));
    let app_sess2_id = app_sess2.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "app2 receives xx_session_v1.restored",
        |h| {
            h.extra_apps[app2_idx]
                .state
                .xx_session_events
                .iter()
                .any(|(oid, ev)| *oid == app_sess2_id && *ev == AppSessionEvent::Restored)
        },
    );

    let w2 = h.extra_apps[app2_idx].create_toplevel_uncommitted(
        "Browser Restored",
        "org.mozilla.firefox",
        None,
    );
    let w2_xdg_id = w2.xdg_surface.id();
    let w2_tl_id = w2.xdg_toplevel.id();
    h.extra_apps[app2_idx]
        .state
        .session_and_configure_trace
        .clear();
    let ts2 = h.extra_apps[app2_idx].xx_restore_toplevel(&app_sess2, &w2, "browser-main");
    let ts2_id = ts2.id();
    w2.surface.commit();
    h.extra_apps[app2_idx].flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives xx_toplevel_session_v1.restored from xx-only host",
        |h| {
            let st = &h.extra_apps[app2_idx].state;
            st.xx_toplevel_restored
                .contains(&(ts2_id.clone(), w2_tl_id.clone()))
                && st.toplevel_configures.iter().any(|cfg| {
                    cfg.xdg_surface_id == w2_xdg_id
                        && cfg.width == 1100
                        && cfg.height == 720
                        && cfg.states.contains(&client_xdg_toplevel::State::Maximized)
                })
        },
    );
    let trace = &h.extra_apps[app2_idx].state.session_and_configure_trace;
    let restored_pos = trace
        .iter()
        .position(|ev| {
            *ev == AppSessionConfigureTrace::XxToplevelSessionRestored {
                session_id: ts2_id.clone(),
                toplevel_id: w2_tl_id.clone(),
            }
        })
        .expect("Missing XxToplevelSessionRestored in trace.");
    let cfg_pos = trace
        .iter()
        .position(|ev| {
            *ev == AppSessionConfigureTrace::XdgToplevelConfigure {
                xdg_surface_id: w2_xdg_id.clone(),
                width: 1100,
                height: 720,
            }
        })
        .expect("Missing restored XdgToplevelConfigure(1100, 720) in trace.");
    assert!(restored_pos < cfg_pos);
    assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);
    drop(ts2);
    drop(app_sess2);
    drop(w2);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_i15_k7_wprsd_app_session_caps_and_debounced_flush() {
    let state_root = IsolatedStateDir::new("i15-k7-wprsd-app-sessions");
    let server_state_dir = state_root.path().join("wprsd-state");
    let app_sessions_path = server_state_dir.join("app-sessions.json");

    {
        let mut h = E2eHarness::with_mock_host_and_server_state_dir(
            "i15-k7-wprsd",
            ClientOptions::default(),
            MockHost::new(),
            Some(server_state_dir),
        );

        // Open 16 active sessions (max per client) -> all 16 succeed (`created`).
        let mut sessions = Vec::new();
        for _ in 0..16 {
            sessions.push(h.app.xdg_get_session(ClientXdgSessionReason::Launch, None));
        }
        h.app.flush();
        h.pump_until(DEFAULT_TIMEOUT, "16 sessions created within cap", |h| {
            h.app
                .state
                .xdg_session_events
                .iter()
                .filter(|(_, ev)| matches!(ev, AppSessionEvent::Created(_)))
                .count()
                == 16
        });

        // K7: 16 rapid session creations must be debounced (no synchronous
        // fsync on wprsd's main calloop before the 250 ms timer fires).
        assert!(
            !app_sessions_path.exists(),
            "K7: app-sessions.json must be debounced rather than written synchronously on calloop.",
        );

        // I15: 17th concurrent active session from the same client is rejected
        // cleanly with `replaced` (inert) without disconnecting the client.
        let overflow_sess = h.app.xdg_get_session(ClientXdgSessionReason::Launch, None);
        let overflow_id = overflow_sess.id();
        h.app.flush();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "17th active session rejected as inert replaced",
            |h| {
                h.app
                    .state
                    .xdg_session_events
                    .iter()
                    .any(|(oid, ev)| *oid == overflow_id && *ev == AppSessionEvent::Replaced)
            },
        );
        assert!(h.app.protocol_error.is_none());

        // Bind a toplevel on session 0 so it is non-empty, then verify
        // explicit `flush_app_sessions_store()` writes it durably.
        let tl = h
            .app
            .create_toplevel_uncommitted("Cap Win", "org.wprs.e2e.cap", None);
        let ts = h.app.xdg_add_toplevel(&sessions[0], &tl, "cap-main");
        let frame = make_pattern_frame(128, 96, 55);
        let _buf = commit_and_map_uncommitted_toplevel(&mut h, None, &tl, 128, 96, &frame, 1);

        h.server.state_mut().flush_app_sessions_store();
        let json = fs::read_to_string(&app_sessions_path)
            .expect("flush_app_sessions_store must persist app-sessions.json.");
        assert!(json.contains("cap-main"));
        drop(ts);
        drop(overflow_sess);
        drop(sessions);
        drop(tl);
    }

    // Drop of WprsdNode also flushes cleanly on shutdown.
    let final_json = fs::read_to_string(&app_sessions_path)
        .expect("app-sessions.json must remain durable after shutdown.");
    assert!(final_json.contains("cap-main"));
}

#[test]
#[cfg(not(miri))]
fn e2e_xwayland_xdg_shell_survives_wprsd_restart() {
    use std::ffi::OsStr;
    use std::os::unix::net::UnixListener;
    use std::process::Command;
    use std::process::Stdio;

    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_server::Display;
    use x11rb::connection::Connection as X11Connection;
    use x11rb::protocol::Event as X11Event;
    use x11rb::protocol::xproto::AtomEnum;
    use x11rb::protocol::xproto::ConnectionExt as XprotoExt;
    use x11rb::protocol::xproto::CreateGCAux;
    use x11rb::protocol::xproto::CreateWindowAux;
    use x11rb::protocol::xproto::EventMask;
    use x11rb::protocol::xproto::MapState;
    use x11rb::protocol::xproto::PropMode;
    use x11rb::protocol::xproto::Rectangle as X11Rect;
    use x11rb::protocol::xproto::WindowClass;
    use x11rb::rust_connection::RustConnection;
    use x11rb::wrapper::ConnectionExt as WrapperExt;
    use xwayland_xdg_shell::xwayland_xdg_shell::WprsState;
    use xwayland_xdg_shell::xwayland_xdg_shell::compositor::DecorationBehavior;
    use xwayland_xdg_shell::xwayland_xdg_shell::compositor::XwaylandOptions;
    use xwayland_xdg_shell::xwayland_xdg_shell::reconnect::OuterReconnectConfig;

    use crate::mock_host::HostBufferSnapshot;

    match Command::new("Xwayland")
        .arg("-help")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
    {
        Ok(_) => {},
        Err(err) if err.kind() == ErrorKind::NotFound => return,
        Err(err) => panic!("Failed probing Xwayland binary: {err}"),
    }

    let mut h =
        E2eHarness::with_auto_reconnect("xwayland-wprsd-restart", ClientOptions::default(), true);
    let wayland_sock = h.socket_path().with_file_name("wprs-xwayland-e2e.sock");
    let bind_wayland_listener = |path: &Path| -> UnixListener {
        let _ = fs::remove_file(path);
        let listener = UnixListener::bind(path).expect("Failed to bind E2E Wayland socket.");
        listener
            .set_nonblocking(true)
            .expect("Failed to set Wayland listener nonblocking.");
        listener
    };
    let mut wl_listener = Some(bind_wayland_listener(&wayland_sock));

    let mut xw_loop: EventLoop<WprsState> =
        EventLoop::try_new().expect("Failed to create xwayland-xdg-shell EventLoop.");
    let mut xw_display: Display<WprsState> =
        Display::new().expect("Failed to create xwayland-xdg-shell inner Display.");
    let mut xw_state = WprsState::new_detached(
        xw_display.handle(),
        xw_loop.handle(),
        DecorationBehavior::AlwaysDisabled,
        XwaylandOptions {
            display: None,
            env: [] as [(&OsStr, &OsStr); 0],
            listen_fds: Vec::new(),
        },
    )
    .expect("Failed to create xwayland-xdg-shell WprsState.");

    let mut reconnect_cfg = OuterReconnectConfig::for_socket_path(wayland_sock.clone(), true);
    reconnect_cfg.initial_backoff = Duration::from_millis(25);
    reconnect_cfg.max_backoff = Duration::from_millis(100);
    xw_state.start_outer_wayland_reconnect(reconnect_cfg, None);

    fn pump_all_until(
        h: &mut E2eHarness,
        wl_listener: &Option<UnixListener>,
        xw_loop: &mut EventLoop<WprsState>,
        xw_display: &mut Display<WprsState>,
        xw_state: &mut WprsState,
        timeout: Duration,
        description: &str,
        mut pred: impl FnMut(&E2eHarness, &WprsState) -> bool,
    ) {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(listener) = wl_listener
                && h.server.is_running()
            {
                while let Ok((stream, _)) = listener.accept() {
                    h.server.insert_app_client(stream);
                }
            }
            xw_display
                .dispatch_clients(xw_state)
                .expect("xw_display dispatch_clients failed.");
            xw_loop
                .dispatch(Some(Duration::ZERO), xw_state)
                .expect("xw_loop dispatch failed.");
            xw_display
                .flush_clients()
                .expect("xw_display flush_clients failed.");
            h.pump_once();
            if pred(h, xw_state) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "Timed out after {timeout:?} waiting for: {description}",
            );
            thread::sleep(Duration::from_millis(2));
        }
    }

    pump_all_until(
        &mut h,
        &wl_listener,
        &mut xw_loop,
        &mut xw_display,
        &mut xw_state,
        DEFAULT_TIMEOUT,
        "Xwayland ready and xwayland-xdg-shell connected to wprsd #1",
        |_, xw| {
            xw.compositor_state.x11_display_number.is_some()
                && xw.outer.is_some()
                && xw.connected_outer_sessions() == 1
                && !xw.compositor_state.outputs.is_empty()
        },
    );

    let x11_display = xw_state
        .compositor_state
        .x11_display_number
        .expect("Xwayland display number missing.");
    let (x11_conn, screen_num) = RustConnection::connect(Some(&format!(":{x11_display}")))
        .expect("Failed to connect x11rb client to Xwayland.");
    let screen = &x11_conn.setup().roots[screen_num];
    let win = x11_conn.generate_id().unwrap();
    let gc_left = x11_conn.generate_id().unwrap();
    let gc_right = x11_conn.generate_id().unwrap();
    x11_conn
        .create_window(
            screen.root_depth,
            win,
            screen.root,
            0,
            0,
            96,
            64,
            0,
            WindowClass::INPUT_OUTPUT,
            screen.root_visual,
            &CreateWindowAux::new()
                .background_pixel(0x0033_88CC)
                .event_mask(EventMask::EXPOSURE | EventMask::STRUCTURE_NOTIFY),
        )
        .unwrap();
    x11_conn
        .change_property8(
            PropMode::REPLACE,
            win,
            AtomEnum::WM_NAME,
            AtomEnum::STRING,
            b"X11 Survives wprsd Restart",
        )
        .unwrap();
    x11_conn
        .change_property8(
            PropMode::REPLACE,
            win,
            AtomEnum::WM_CLASS,
            AtomEnum::STRING,
            b"xapp\0XApp\0",
        )
        .unwrap();
    x11_conn
        .create_gc(gc_left, win, &CreateGCAux::new().foreground(0x0033_88CC))
        .unwrap();
    x11_conn
        .create_gc(gc_right, win, &CreateGCAux::new().foreground(0x00EE_5522))
        .unwrap();
    x11_conn.map_window(win).unwrap();
    x11_conn.flush().unwrap();

    // Paint once as soon as Xwayland sends Expose, then keep the X11 app idle
    // across the entire wprsd restart to verify RetainedBuffer pixel survival.
    let mut painted = false;
    let pixels_match = |buf: &HostBufferSnapshot| -> bool {
        if buf.width != 96 || buf.height != 64 || buf.pixels.len() < 96 * 64 * 4 {
            return false;
        }
        let stride = (buf.width as usize) * 4;
        for y in [4usize, 32, 60] {
            let left = &buf.pixels[y * stride + 12 * 4..y * stride + 12 * 4 + 3];
            let right = &buf.pixels[y * stride + 72 * 4..y * stride + 72 * 4 + 3];
            if left != [0xCC, 0x88, 0x33] || right != [0x22, 0x55, 0xEE] {
                return false;
            }
        }
        true
    };

    pump_all_until(
        &mut h,
        &wl_listener,
        &mut xw_loop,
        &mut xw_display,
        &mut xw_state,
        DEFAULT_TIMEOUT,
        "X11 window mapped on MockHost through wprsd #1 -> wprsc with expected pixels",
        |h, _| {
            while let Ok(Some(ev)) = x11_conn.poll_for_event() {
                if matches!(ev, X11Event::Expose(_)) && !painted {
                    x11_conn
                        .poly_fill_rectangle(
                            win,
                            gc_left,
                            &[X11Rect {
                                x: 0,
                                y: 0,
                                width: 48,
                                height: 64,
                            }],
                        )
                        .unwrap();
                    x11_conn
                        .poly_fill_rectangle(
                            win,
                            gc_right,
                            &[X11Rect {
                                x: 48,
                                y: 0,
                                width: 48,
                                height: 64,
                            }],
                        )
                        .unwrap();
                    x11_conn.flush().unwrap();
                    painted = true;
                }
            }
            painted
                && h.host.toplevel_count() == 1
                && h.host.toplevel_title(0).as_deref() == Some("X11 Survives wprsd Restart")
                && h.host.toplevel_app_id(0).as_deref() == Some("XApp")
                && h.host.toplevel_buffer(0).is_some_and(pixels_match)
        },
    );
    let initial_host_surface_id = h.host.toplevel_surface_id(0);

    // Stop wprsd #1 completely (dropping both transport and Wayland sockets).
    wl_listener = None;
    let _ = fs::remove_file(&wayland_sock);
    h.stop_server();

    pump_all_until(
        &mut h,
        &wl_listener,
        &mut xw_loop,
        &mut xw_display,
        &mut xw_state,
        DEFAULT_TIMEOUT,
        "both xwayland-xdg-shell and wprsc detect wprsd #1 shutdown and retain state",
        |h, xw| {
            xw.outer.is_none()
                && !xw.surfaces.is_empty()
                && h.client
                    .as_ref()
                    .is_some_and(|c| c.state.is_transport_closed())
        },
    );

    // Verify X11 app and window are still alive and viewable while detached,
    // without repainting.
    let attrs = x11_conn
        .get_window_attributes(win)
        .unwrap()
        .reply()
        .expect("X11 window should remain alive while wprsd is down.");
    assert_eq!(attrs.map_state, MapState::VIEWABLE);

    // Start wprsd #2 on the same transport and Wayland socket paths.
    h.start_restarted_server(ServerOptions::default());
    wl_listener = Some(bind_wayland_listener(&wayland_sock));

    pump_all_until(
        &mut h,
        &wl_listener,
        &mut xw_loop,
        &mut xw_display,
        &mut xw_state,
        DEFAULT_TIMEOUT,
        "both wprsc and xwayland-xdg-shell auto-reconnect to wprsd #2 and restore idle X11 pixels on MockHost",
        |h, xw| {
            h.client.as_ref().is_some_and(|c| {
                c.state.connected_sessions() == 2 && !c.state.is_transport_closed()
            }) && xw.outer.is_some()
                && xw.connected_outer_sessions() == 2
                && h.host.toplevel_count() == 1
                && h.host.toplevel_surface_id(0) != initial_host_surface_id
                && h.host.toplevel_title(0).as_deref() == Some("X11 Survives wprsd Restart")
                && h.host.toplevel_app_id(0).as_deref() == Some("XApp")
                && h.host.toplevel_buffer(0).is_some_and(pixels_match)
        },
    );

    // Verify X11 client remained healthy across the full restart.
    let post_attrs = x11_conn
        .get_window_attributes(win)
        .unwrap()
        .reply()
        .expect("X11 window should remain alive after wprsd #2 reconnect.");
    assert_eq!(post_attrs.map_state, MapState::VIEWABLE);

    drop(x11_conn);
    xw_state.stop_for_shutdown();
    drop(xw_state);
    drop(xw_loop);
    drop(xw_display);
    drop(wl_listener);
    let _ = fs::remove_file(&wayland_sock);
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn e2e_local_scm_rights_shm_full_partial_pingpong_and_release() {
    let mut h = E2eHarness::with_config(
        "local-shm-pingpong",
        ClientOptions::default(),
        E2eConfig {
            allow_local_shm: true,
            ..E2eConfig::default()
        },
    );

    let caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("Capabilities must be received after handshake.");
    assert!(
        caps.local_shm,
        "Local same-kernel connection must advertise Capabilities.local_shm == true."
    );
    assert!(h.server.state().local_shm_stats().active);

    // Use a non-64-byte-aligned width (130 * 4 = 520 -> dst_stride = 576) to
    // exercise row stride padding end-to-end as well.
    let w = 130i32;
    let h_px = 96i32;
    let mut pixels = make_pattern_frame(w as usize, h_px as usize, 11);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Local SHM Window",
        "org.wprs.e2e.local_shm",
        None,
        w,
        h_px,
        &pixels,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    assert_eq!(h.server.state().synced_shadow_buffer_count(), 0);
    assert_eq!(h.server.state().tile_cache_stats().committed_seq, 0);
    assert_eq!(h.server.state().local_shm_stats().frames_sent, 1);
    assert_eq!(h.server.state().local_shm_stats().slots_busy, 1);

    // Frame 2: partial damage while Slot 1 is held by MockHost -> allocates
    // Slot 2 (full copy), MockHost switches to Slot 2 and releases Slot 1!
    patch_ui_rect(
        &mut pixels,
        w as usize,
        8,
        12,
        24,
        20,
        [0x11, 0xEE, 0x22, 0xFF],
        [0x33, 0x44, 0x55, 0xFF],
    );
    let prev_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w,
        h_px,
        (8, 12, 24, 20),
        &pixels,
        prev_commits + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    h.pump_until(DEFAULT_TIMEOUT, "slot 1 released after frame 2", |h| {
        h.server.state().local_shm_stats().slots_released >= 1
    });

    // Frame 3: partial damage reuses released Slot 1 (age == 2 ping-pong:
    // copies R2 U R3), MockHost releases Slot 2!
    patch_ui_rect(
        &mut pixels,
        w as usize,
        64,
        40,
        32,
        24,
        [0xFE, 0x20, 0x80, 0xFF],
        [0x10, 0x20, 0x30, 0xFF],
    );
    let prev_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf3 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w,
        h_px,
        (64, 40, 32, 24),
        &pixels,
        prev_commits + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    h.pump_until(DEFAULT_TIMEOUT, "slot 2 released after frame 3", |h| {
        h.server.state().local_shm_stats().slots_released >= 2
    });

    // Frame 4: partial damage reuses released Slot 2 (age == 2 ping-pong:
    // copies R3 U R4)!
    patch_ui_rect(
        &mut pixels,
        w as usize,
        16,
        60,
        40,
        18,
        [0xAA, 0xBB, 0xCC, 0xFF],
        [0x40, 0x50, 0x60, 0xFF],
    );
    let prev_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf4 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w,
        h_px,
        (16, 60, 40, 18),
        &pixels,
        prev_commits + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    h.pump_until(DEFAULT_TIMEOUT, "slot 1 released after frame 4", |h| {
        h.server.state().local_shm_stats().slots_released >= 3
    });

    let stats = h.server.state().local_shm_stats();
    assert!(stats.active);
    assert_eq!(stats.pool_id, 1);
    assert_eq!(stats.frames_sent, 4);
    assert!(
        stats.slot_reuses >= 2,
        "expected >= 2 slot reuses, got {stats:?}"
    );
    assert!(
        stats.partial_damage_frames >= 2,
        "expected >= 2 partial-damage frames, got {stats:?}"
    );
    assert!(
        stats.slots_released >= 3,
        "expected >= 3 slot releases, got {stats:?}"
    );
    assert_eq!(stats.speshka_fallbacks, 0);
    assert_eq!(h.server.state().synced_shadow_buffer_count(), 0);
    assert_eq!(h.server.state().tile_cache_stats().committed_seq, 0);

    // Resize surface to 192x144: old slot releases and new pixels are bit-exact.
    let w2 = 192i32;
    let h2 = 144i32;
    let resized_pixels = make_pattern_frame(w2 as usize, h2 as usize, 77);
    let prev_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf_resized = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w2,
        h2,
        (0, 0, w2, h2),
        &resized_pixels,
        prev_commits + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().width, w2);
    assert_eq!(h.host.toplevel_buffer(0).unwrap().height, h2);
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, resized_pixels);
    h.pump_until(DEFAULT_TIMEOUT, "pre-resize slot released", |h| {
        h.server.state().local_shm_stats().slots_busy == 1
    });

    // Unmap (`attach(NULL)`) releases the active slot cleanly (`slots_busy == 0`).
    let xdg_id = toplevel.xdg_surface.id();
    let cfg_count_before_unmap = h.app.state.toplevel_configures.len();
    let commits_before_unmap = h.host.toplevel_buffer(0).unwrap().commit_count;
    toplevel.surface.attach(None, 0, 0);
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "unmap releases active local SHM slot",
        |h| {
            h.host.toplevel_buffer(0).is_none()
                && h.server.state().local_shm_stats().slots_busy == 0
        },
    );

    // Remap and then destroy the toplevel: `MockHostState::destroyed` releases
    // `record.active_buffer`, returning `slots_busy == 0` on `wprsd`.
    toplevel.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "remap toplevel configure", |h| {
        h.app.state.toplevel_configures.len() > cfg_count_before_unmap
            && h.app
                .state
                .toplevel_configures
                .last()
                .is_some_and(|c| c.xdg_surface_id == xdg_id)
    });
    let remap_serial = h.app.state.toplevel_configures.last().unwrap().serial;
    toplevel.xdg_surface.ack_configure(remap_serial);
    let remap_pixels = make_pattern_frame(w2 as usize, h2 as usize, 99);
    let _buf_remap = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w2,
        h2,
        (0, 0, w2, h2),
        &remap_pixels,
        commits_before_unmap + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, remap_pixels);
    assert_eq!(h.server.state().local_shm_stats().slots_busy, 1);

    toplevel.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "window destroy releases active local SHM slot",
        |h| h.host.toplevel_count() == 0 && h.server.state().local_shm_stats().slots_busy == 0,
    );
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn e2e_local_scm_rights_shm_pool_growth() {
    let mut h = E2eHarness::with_config(
        "local-shm-growth",
        ClientOptions::default(),
        E2eConfig {
            allow_local_shm: true,
            ..E2eConfig::default()
        },
    );

    // 1. Start with a small 128x96 surface (initial pool = 4 MiB, 0 resizes).
    let small_px = make_pattern_frame(128, 96, 15);
    let (tl_small, _buf_small) = map_initial_toplevel(
        &mut h,
        "Small Surface",
        "org.wprs.e2e.local_shm.small",
        None,
        128,
        96,
        &small_px,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, small_px);
    let stats_initial = h.server.state().local_shm_stats();
    assert_eq!(
        stats_initial.pool_size_bytes,
        wprs_protocol::local_fd::INITIAL_LOCAL_SHM_POOL_BYTES
    );
    assert_eq!(stats_initial.pool_resizes, 0);

    // 2. Map a large 1280x1024 surface (5 MiB per slot) while the small surface
    //    is still live, forcing `ftruncate` + `Request::LocalShmPoolResize` +
    //    host `wl_shm_pool.resize` from 4 MiB -> 8 MiB!
    let large_w = 1280i32;
    let large_h = 1024i32;
    let large_px = make_pattern_frame(large_w as usize, large_h as usize, 42);
    let (tl_large, _buf_large) = map_initial_toplevel(
        &mut h,
        "Large Surface",
        "org.wprs.e2e.local_shm.large",
        None,
        large_w,
        large_h,
        &large_px,
    );
    assert_eq!(h.host.toplevel_buffer(1).unwrap().pixels, large_px);

    // 3. Commit a second large frame while frame 1 is still held on MockHost,
    //    requiring two concurrent 5 MiB slots (> 8 MiB -> grows to 16 MiB!).
    let mut large_px2 = large_px;
    patch_ui_rect(
        &mut large_px2,
        large_w as usize,
        200,
        150,
        120,
        90,
        [0xEE, 0x11, 0x99, 0xFF],
        [0x12, 0x34, 0x56, 0xFF],
    );
    let prev_commits = h.host.toplevel_buffer(1).unwrap().commit_count;
    let buf_large2 =
        h.app
            .create_shm_buffer(large_w, large_h, wl_shm::Format::Argb8888, &large_px2);
    tl_large.surface.attach(Some(&buf_large2.wl_buffer), 0, 0);
    tl_large.surface.damage_buffer(200, 150, 120, 90);
    tl_large.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "large toplevel second commit", |h| {
        h.host
            .toplevel_buffer(1)
            .is_some_and(|snap| snap.commit_count > prev_commits)
    });
    assert_eq!(h.host.toplevel_buffer(1).unwrap().pixels, large_px2);
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, small_px);

    let stats_grown = h.server.state().local_shm_stats();
    assert!(
        stats_grown.pool_resizes >= 2,
        "expected >= 2 pool resizes (4 MiB -> 8 MiB -> 16 MiB), got {stats_grown:?}"
    );
    assert!(
        stats_grown.pool_size_bytes >= 16 * 1024 * 1024,
        "expected pool_size_bytes >= 16 MiB, got {stats_grown:?}"
    );
    assert_eq!(stats_grown.speshka_fallbacks, 0);
    assert_eq!(h.server.state().synced_shadow_buffer_count(), 0);

    tl_large.destroy();
    tl_small.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "both surfaces destroyed", |h| {
        h.host.toplevel_count() == 0 && h.server.state().local_shm_stats().slots_busy == 0
    });
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn e2e_local_scm_rights_shm_ssh_proxy_fallback() {
    // Both server and client request `allow_local_shm: true`, routed through a
    // raw byte-stream proxy that strips `SCM_RIGHTS` and chunks bytes like `ssh -L`.
    let mut h =
        E2eHarness::with_raw_byte_proxy("local-shm-ssh-proxy", ClientOptions::default(), true);

    let caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("Capabilities must arrive cleanly after stripped-fd probe fallback.");
    assert!(
        !caps.local_shm,
        "Stripped SCM_RIGHTS proxy must fall back with Capabilities.local_shm == false."
    );
    assert!(!h.server.state().local_shm_stats().active);

    let mut pixels = make_pattern_frame(192, 128, 33);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "SSH Tunneled Window",
        "org.wprs.e2e.ssh_fallback",
        None,
        192,
        128,
        &pixels,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    assert_eq!(h.server.state().synced_shadow_buffer_count(), 1);
    assert_eq!(h.server.state().local_shm_stats().frames_sent, 0);

    // Incremental update renders bit-exact via speshka.
    patch_ui_rect(
        &mut pixels,
        192,
        32,
        24,
        48,
        32,
        [0x22, 0xCC, 0xEE, 0xFF],
        [0x11, 0x22, 0x33, 0xFF],
    );
    let prev_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        192,
        128,
        (32, 24, 48, 32),
        &pixels,
        prev_commits + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    assert!(!h.server.state().local_shm_stats().active);
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn e2e_local_scm_rights_shm_remote_displacement_and_local_reattach() {
    // 1. Start attached with a local `wprsc` (`local_shm == true`).
    let mut h = E2eHarness::with_config(
        "local-shm-displace",
        ClientOptions::default(),
        E2eConfig {
            allow_local_shm: true,
            ..E2eConfig::default()
        },
    );
    assert!(
        h.client
            .as_ref()
            .unwrap()
            .state
            .capabilities
            .get(Duration::ZERO)
            .unwrap()
            .local_shm
    );
    assert!(h.server.state().local_shm_stats().active);

    let mut pixels = make_pattern_frame(160, 120, 51);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Displaceable Window",
        "org.wprs.e2e.local_shm.displace",
        None,
        160,
        120,
        &pixels,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    assert_eq!(h.server.state().synced_shadow_buffer_count(), 0);
    assert_eq!(h.server.state().local_shm_stats().frames_sent, 1);

    // 2. Displace with a remote `wprsc` (`allow_local_shm: false`): old local
    //    client sees `Displaced`, live window re-syncs seamlessly into speshka!
    let (mut old_local_client, mut old_local_host, _old_hc) =
        h.displace_client_on_fresh_host_with_local_shm(ClientOptions::default(), false);
    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while old_local_client.state.disconnect_reason().is_none() {
        old_local_client.pump();
        old_local_host.dispatch();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for displaced local wprsc to observe DisconnectReason::Displaced."
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        old_local_client.state.disconnect_reason(),
        Some(DisconnectReason::Displaced)
    );
    old_local_client.close();
    drop(old_local_host);

    assert!(
        !h.client
            .as_ref()
            .unwrap()
            .state
            .capabilities
            .get(Duration::ZERO)
            .unwrap()
            .local_shm
    );
    assert!(!h.server.state().local_shm_stats().active);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "displaced remote wprsc receives bit-exact speshka resync",
        |h| {
            h.host.toplevel_count() == 1
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|snap| snap.pixels == pixels)
        },
    );
    assert_eq!(h.server.state().synced_shadow_buffer_count(), 1);

    // Incremental update on remote speshka client is bit-exact.
    patch_ui_rect(
        &mut pixels,
        160,
        20,
        20,
        40,
        30,
        [0xF0, 0x0D, 0xCA, 0xFF],
        [0x01, 0x02, 0x03, 0xFF],
    );
    let prev_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        160,
        120,
        (20, 20, 40, 30),
        &pixels,
        prev_commits + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);

    // 3. Displace BACK with a local `wprsc` (`allow_local_shm: true`): upgrades
    //    seamlessly back to `SCM_RIGHTS` with bit-exact resync + incremental update!
    let (old_remote_client, _old_remote_host, _old_remote_hc) =
        h.displace_client_on_fresh_host_with_local_shm(ClientOptions::default(), true);
    old_remote_client.close();

    assert!(
        h.client
            .as_ref()
            .unwrap()
            .state
            .capabilities
            .get(Duration::ZERO)
            .unwrap()
            .local_shm
    );
    assert!(h.server.state().local_shm_stats().active);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "reattached local wprsc receives bit-exact SCM_RIGHTS resync",
        |h| {
            h.host.toplevel_count() == 1
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|snap| snap.pixels == pixels)
        },
    );
    assert_eq!(h.server.state().synced_shadow_buffer_count(), 0);
    assert_eq!(h.server.state().local_shm_stats().frames_sent, 1);

    // Subsequent partial-damage updates render bit-exact via local SHM.
    patch_ui_rect(
        &mut pixels,
        160,
        80,
        60,
        40,
        24,
        [0x12, 0xAB, 0x34, 0xFF],
        [0x99, 0x88, 0x77, 0xFF],
    );
    let prev_commits = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf3 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        160,
        120,
        (80, 60, 40, 24),
        &pixels,
        prev_commits + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    assert_eq!(h.server.state().local_shm_stats().frames_sent, 2);
    assert_eq!(h.server.state().local_shm_stats().speshka_fallbacks, 0);
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn e2e_local_scm_rights_shm_auto_reconnect_preserves_windows() {
    let mut h = E2eHarness::with_auto_reconnect_config(
        "local-shm-autoreconnect",
        ClientOptions::default(),
        true,
        E2eConfig {
            allow_local_shm: true,
            ..E2eConfig::default()
        },
    );
    assert!(
        h.client
            .as_ref()
            .unwrap()
            .state
            .capabilities
            .get(Duration::ZERO)
            .unwrap()
            .local_shm
    );
    assert!(h.server.state().local_shm_stats().active);

    let mut pixels = make_pattern_frame(192, 128, 63);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Preserved Local SHM",
        "org.wprs.e2e.local_shm.preserve",
        None,
        192,
        128,
        &pixels,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    assert_eq!(h.server.state().local_shm_stats().frames_sent, 1);
    assert_eq!(h.server.state().local_shm_stats().slots_busy, 1);

    let initial_surface_id = h.host.toplevel_surface_id(0);
    let initial_xdg_id = h.host.toplevel_xdg_id(0);
    let commits_before = h.host.toplevel_buffer(0).unwrap().commit_count;

    // Trigger retryable StallTimeout disconnect against the SAME running wprsd.
    // The preserved host toplevel keeps its active session-1 `LocalShmBuffer`
    // (pool_id=1, slot_id=1) displayed until session 2 commits a replacement!
    let t0 = BootTime::now();
    assert_eq!(
        h.client.as_mut().unwrap().state.drive_heartbeat_tick(t0),
        HeartbeatTickAction::Continue,
    );
    assert_eq!(
        h.client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(t0 + constants::STALL_TIMEOUT),
        HeartbeatTickAction::TimedOut,
    );
    h.host.dispatch();
    assert_eq!(h.host.toplevel_count(), 1);
    assert_eq!(h.host.toplevel_surface_id(0), initial_surface_id);
    assert_eq!(h.host.toplevel_xdg_id(0), initial_xdg_id);

    // Wait for auto-reconnect to the SAME wprsd, in-place window rebind, and
    // fresh session-2 local SHM frame delivery.
    h.pump_until(
        DEFAULT_TIMEOUT,
        "auto-reconnect rebinds preserved window over new local SHM pool",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.connected_sessions() == 2
                && !client.state.is_transport_closed()
                && client
                    .state
                    .capabilities
                    .get(Duration::ZERO)
                    .is_some_and(|c| c.local_shm)
                && client.state.initial_sync_completed_sessions() >= 2
                && client.state.preserved_surface_count() == 0
                && h.host.toplevel_count() == 1
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|b| b.commit_count > commits_before)
        },
    );

    // Pump extra ticks so MockHost's `wl_buffer.release` for session 1's old
    // `(pool_id=1, slot_id=1)` buffer is definitely dispatched on wprsc and any
    // leaked Event::LocalShmSlotReleased would have arrived on wprsd.
    for _ in 0..8 {
        h.pump_once();
    }

    assert_eq!(h.host.toplevel_surface_id(0), initial_surface_id);
    assert_eq!(h.host.toplevel_xdg_id(0), initial_xdg_id);
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    let post_rebind_stats = h.server.state().local_shm_stats();
    assert!(post_rebind_stats.active);
    assert_eq!(post_rebind_stats.frames_sent, 1);
    assert_eq!(
        post_rebind_stats.slots_busy, 1,
        "Stale wl_buffer.release from session 1 must NEVER release session 2's slot 1: {post_rebind_stats:?}"
    );
    assert_eq!(
        post_rebind_stats.slots_released, 0,
        "Session 2 must have zero releases before a second frame replaces slot 1: {post_rebind_stats:?}"
    );

    // Commit two more partial-damage frames after reconnect to confirm ping-pong
    // slot reuse and bit-exact pixels on the new session's pool.
    patch_ui_rect(
        &mut pixels,
        192,
        16,
        16,
        48,
        32,
        [0x55, 0xFF, 0x22, 0xFF],
        [0x20, 0x30, 0x40, 0xFF],
    );
    let commits_s2_1 = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        192,
        128,
        (16, 16, 48, 32),
        &pixels,
        commits_s2_1 + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    h.pump_until(DEFAULT_TIMEOUT, "session 2 slot 1 released", |h| {
        h.server.state().local_shm_stats().slots_released >= 1
    });

    patch_ui_rect(
        &mut pixels,
        192,
        96,
        64,
        48,
        32,
        [0xEE, 0x99, 0x11, 0xFF],
        [0x05, 0x15, 0x25, 0xFF],
    );
    let commits_s2_2 = h.host.toplevel_buffer(0).unwrap().commit_count;
    let _buf3 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        192,
        128,
        (96, 64, 48, 32),
        &pixels,
        commits_s2_2 + 1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);
    let final_stats = h.server.state().local_shm_stats();
    assert_eq!(final_stats.frames_sent, 3);
    assert!(final_stats.slot_reuses >= 1);
    assert!(final_stats.partial_damage_frames >= 1);
    assert_eq!(final_stats.speshka_fallbacks, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_local_dmabuf_zero_copy_passthrough_syncobj_and_disconnect() {
    let mut h = E2eHarness::with_config(
        "local-dmabuf-passthrough",
        ClientOptions::default(),
        E2eConfig {
            allow_local_shm: true,
            dmabuf_config: DmabufConfig {
                mode: DmabufMode::Auto,
                // Deterministic headless local-passthrough-only mode on any host
                // (with or without `/dev/dri/renderD*`).
                drm_render_node: Some(PathBuf::from("/dev/dri/wprs_e2e_no_hardware_node")),
            },
            ..E2eConfig::default()
        },
    );

    // 1. Local attach delivers `Event::LocalDmabufHostCaps`, activating local
    //    passthrough on `wprsd` and advertising `zwp_linux_dmabuf_v1` to
    //    `RemoteApp`. Because no DRM render node is accessible here, `wprsd`
    //    withholds `wp_linux_drm_syncobj_manager_v1` so it never accepts
    //    unvalidated timeline FDs or strands explicit-sync release points.
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd activates local dmabuf passthrough and advertises dmabuf global to RemoteApp",
        |h| h.server.state().local_dmabuf_stats().active && h.app.has_dmabuf(),
    );
    assert!(
        !h.app.has_syncobj(),
        "wp_linux_drm_syncobj_manager_v1 must not be advertised without an accessible DRM render node"
    );

    // Map an xdg_toplevel first via configure handshake.
    let toplevel = h
        .app
        .create_toplevel("Local DMABUF Window", "org.wprs.e2e.dmabuf", None);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "initial configure for dmabuf toplevel",
        |h| {
            h.app
                .state
                .toplevel_configures
                .iter()
                .any(|cfg| cfg.xdg_surface_id == toplevel.xdg_surface.id())
        },
    );
    let init_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == toplevel.xdg_surface.id())
        .unwrap()
        .serial;
    toplevel.xdg_surface.ack_configure(init_serial);

    // 2. Frame 1: create 1 dmabuf buffer and commit with sub-rect damage.
    let mut magic_payload = vec![0xA5u8; 4 * 4 * 4];
    magic_payload[..24].copy_from_slice(b"WPRS-ZERO-COPY-DMABUF-01");
    let (buf1, _buf1_fd, buf1_releases) = h.app.create_dmabuf_buffer(
        4,
        4,
        Fourcc::Argb8888 as u32,
        u64::from(Modifier::Linear),
        &magic_payload,
    );
    h.app
        .commit_dmabuf(&toplevel.surface, &buf1, None, Some((1, 1, 2, 2)));

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives zero-copy dmabuf Frame 1",
        |h| {
            h.host
                .toplevel_dmabuf(0)
                .is_some_and(|snap| snap.commit_count == 1)
        },
    );
    let snap1 = h.host.toplevel_dmabuf(0).unwrap().clone();
    assert_eq!(snap1.width, 4);
    assert_eq!(snap1.height, 4);
    assert_eq!(snap1.fourcc, Fourcc::Argb8888 as u32);
    assert_eq!(snap1.modifier, u64::from(Modifier::Linear));
    assert_eq!(snap1.plane0_bytes, magic_payload);
    assert_eq!(snap1.acquire_point, None);
    assert_eq!(snap1.release_point, None);
    assert_eq!(
        snap1.buffer_damage,
        vec![Rectangle::new((0, 0).into(), (i32::MAX, i32::MAX).into())],
        "initial dmabuf attach must damage full surface"
    );
    assert_eq!(h.host.state.dmabuf_buffers_imported, 1);
    assert_eq!(h.host.state.syncobj_timelines_imported, 0);
    let stats1 = h.server.state().local_dmabuf_stats();
    assert_eq!(stats1.buffers_imported, 1);
    assert_eq!(stats1.timelines_imported, 0);
    assert_eq!(stats1.gles_readbacks_dispatched, 0);

    // 3. Frame 2: reuse the exact same dmabuf wl_buffer with sub-rect damage —
    //    must hit cache with zero re-imports, exact sub-rect damage, and zero GLES readbacks.
    h.app
        .commit_dmabuf(&toplevel.surface, &buf1, None, Some((1, 1, 2, 2)));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives cached dmabuf Frame 2",
        |h| {
            h.host
                .toplevel_dmabuf(0)
                .is_some_and(|snap| snap.commit_count == 2)
        },
    );
    let snap2 = h.host.toplevel_dmabuf(0).unwrap().clone();
    assert_eq!(snap2.acquire_point, None);
    assert_eq!(snap2.release_point, None);
    assert_eq!(
        snap2.buffer_damage,
        vec![Rectangle::new((1, 1).into(), (2, 2).into())]
    );
    assert_eq!(h.host.state.dmabuf_buffers_imported, 1);
    let stats2 = h.server.state().local_dmabuf_stats();
    assert_eq!(stats2.buffers_imported, 1);
    assert_eq!(stats2.gles_readbacks_dispatched, 0);

    // 4. Host `wl_buffer.release` relays back to `RemoteApp`.
    assert!(h.host.release_toplevel_active_buffer(0));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "RemoteApp observes wl_buffer.release relayed from MockHost",
        |_| buf1_releases.load(Ordering::Acquire) >= 1,
    );

    // 5. Destroy `buf1` (verifying host buffer destruction), switch to a second
    //    dmabuf (`Xrgb8888`), then switch seamlessly to `wl_shm`.
    buf1.destroy();
    let mut magic_payload2 = vec![0x3Cu8; 4 * 4 * 4];
    magic_payload2[..24].copy_from_slice(b"WPRS-ZERO-COPY-DMABUF-02");
    let (buf2, _buf2_fd, buf2_releases) = h.app.create_dmabuf_buffer(
        4,
        4,
        Fourcc::Xrgb8888 as u32,
        u64::from(Modifier::Linear),
        &magic_payload2,
    );
    h.app.commit_dmabuf(&toplevel.surface, &buf2, None, None);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives implicit-sync dmabuf Frame 3 and destroys buf1",
        |h| {
            h.host
                .toplevel_dmabuf(0)
                .is_some_and(|snap| snap.commit_count == 3)
                && h.host.state.dmabuf_buffers_destroyed >= 1
        },
    );
    let snap3 = h.host.toplevel_dmabuf(0).unwrap().clone();
    assert_eq!(snap3.fourcc, Fourcc::Xrgb8888 as u32);
    assert_eq!(snap3.plane0_bytes, magic_payload2);
    assert_eq!(snap3.acquire_point, None);
    assert_eq!(snap3.release_point, None);
    assert_eq!(h.host.state.syncobj_protocol_violations, 0);
    assert_eq!(
        h.server
            .state()
            .local_dmabuf_stats()
            .gles_readbacks_dispatched,
        0
    );

    // Commit a `wl_shm` frame on the same surface, verifying seamless dmabuf -> shm switch.
    let shm_pixels = make_pattern_frame(4, 4, 29);
    let shm_buf = commit_toplevel_frame(&mut h, &toplevel, 4, 4, (0, 0, 4, 4), &shm_pixels, 4);
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, shm_pixels);
    assert_eq!(h.host.state.syncobj_protocol_violations, 0);
    drop(shm_buf);

    // 6. Commit a third dmabuf buffer (held by MockHost without releasing it)
    //    and disconnect `wprsc`: `wprsd` MUST immediately release `buf3` to
    //    `RemoteApp` and withdraw the session-scoped globals.
    let mut magic_payload3 = vec![0x7Eu8; 4 * 4 * 4];
    magic_payload3[..24].copy_from_slice(b"WPRS-ZERO-COPY-DMABUF-03");
    let (buf3, _buf3_fd, buf3_releases) = h.app.create_dmabuf_buffer(
        4,
        4,
        Fourcc::Argb8888 as u32,
        u64::from(Modifier::Linear),
        &magic_payload3,
    );
    h.app.commit_dmabuf(&toplevel.surface, &buf3, None, None);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives dmabuf Frame 5 before disconnect",
        |h| {
            h.host
                .toplevel_dmabuf(0)
                .is_some_and(|snap| snap.commit_count == 5)
        },
    );
    assert_eq!(
        buf3_releases.load(Ordering::Acquire),
        0,
        "buf3 must still be held by host before disconnect"
    );

    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd immediately releases held dmabuf buffer and removes session globals on disconnect",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && !h.server.state().local_dmabuf_stats().active
                && buf3_releases.load(Ordering::Acquire) >= 1
                && h.app.state.dmabuf_removed
        },
    );
    assert_eq!(
        h.host.state.syncobj_surface_destroyed_after_surface, 0,
        "wprsc must always destroy wp_linux_drm_syncobj_surface_v1 before wl_surface"
    );
    assert_eq!(h.host.state.syncobj_protocol_violations, 0);
    let _ = buf2_releases;
    buf2.destroy();
    buf3.destroy();
    toplevel.destroy();
    h.app.flush();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_local_dmabuf_remote_ssh_proxy_fallback() {
    let mut h = E2eHarness::with_raw_byte_proxy_config(
        "local-dmabuf-ssh-proxy",
        ClientOptions::default(),
        E2eConfig {
            allow_local_shm: true,
            dmabuf_config: DmabufConfig {
                mode: DmabufMode::Auto,
                drm_render_node: Some(PathBuf::from("/dev/dri/wprs_e2e_no_hardware_node")),
            },
            ..E2eConfig::default()
        },
    );

    // Over a byte-only proxy (`ssh -L`), `SCM_RIGHTS` is stripped during handshake,
    // so local dmabuf passthrough stays inactive and `wl_shm` + `speshka` works cleanly.
    assert!(!h.server.state().local_dmabuf_stats().active);
    assert!(!h.app.has_dmabuf());
    assert!(!h.app.has_syncobj());

    let frame = make_pattern_frame(64, 48, 17);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Remote SSH Proxy Window",
        "org.wprs.e2e.dmabuf.ssh",
        None,
        64,
        48,
        &frame,
    );
    let snap = h
        .host
        .toplevel_buffer(0)
        .expect("host received wl_shm frame");
    assert_eq!(snap.pixels, frame);
    assert!(!h.server.state().local_dmabuf_stats().active);

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down SSH proxy window", |h| {
        h.host.toplevel_count() == 0
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_local_dmabuf_per_surface_scanout_feedback_isolated() {
    let mut h = E2eHarness::with_config(
        "local-dmabuf-surface-fb",
        ClientOptions::default(),
        E2eConfig {
            allow_local_shm: true,
            dmabuf_config: DmabufConfig {
                mode: DmabufMode::Auto,
                drm_render_node: Some(PathBuf::from("/dev/dri/wprs_e2e_no_hardware_node")),
            },
            ..E2eConfig::default()
        },
    );
    h.pump_until(DEFAULT_TIMEOUT, "dmabuf global advertised", |h| {
        h.server.state().local_dmabuf_stats().active && h.app.has_dmabuf()
    });

    let frame = make_pattern_frame(8, 8, 11);
    let (tl_a, _buf_a) =
        map_initial_toplevel(&mut h, "Window A", "org.wprs.e2e.fb.a", None, 8, 8, &frame);
    let (tl_b, _buf_b) =
        map_initial_toplevel(&mut h, "Window B", "org.wprs.e2e.fb.b", None, 8, 8, &frame);
    assert_eq!(h.host.toplevel_count(), 2);

    let fb_a = h.app.subscribe_dmabuf_surface_feedback(&tl_a.surface);
    let fb_b = h.app.subscribe_dmabuf_surface_feedback(&tl_b.surface);
    h.pump_until(DEFAULT_TIMEOUT, "initial surface feedbacks received", |h| {
        h.app
            .surface_dmabuf_feedback(&tl_a.surface)
            .is_some_and(|s| s.done_count >= 1)
            && h.app
                .surface_dmabuf_feedback(&tl_b.surface)
                .is_some_and(|s| s.done_count >= 1)
    });
    // Wait until wprsc has also subscribed to MockHost's per-surface feedback proxies
    // and any initial host default-as-surface feedback has been delivered.
    h.pump_until(DEFAULT_TIMEOUT, "wprsc binds host surface feedback", |h| {
        h.host.state.surface_dmabuf_feedback_subscriptions >= 2
    });
    for _ in 0..8 {
        h.pump_once();
    }
    let a_done_before = h
        .app
        .surface_dmabuf_feedback(&tl_a.surface)
        .unwrap()
        .done_count;
    let b_done_before = h
        .app
        .surface_dmabuf_feedback(&tl_b.surface)
        .unwrap()
        .done_count;

    let scanout_mod = 0x0100_0000_0000_0007u64;
    let scanout_dev = 0x2002u64;
    let scanout_fmt = [Format {
        code: Fourcc::Argb8888,
        modifier: Modifier::from(scanout_mod),
    }];
    let fallback_fmts = [
        Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::Linear,
        },
        Format {
            code: Fourcc::Xrgb8888,
            modifier: Modifier::Linear,
        },
    ];
    h.host
        .set_toplevel_dmabuf_feedback(0, 1, scanout_dev, true, &scanout_fmt, &fallback_fmts);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "RemoteApp receives per-surface SCANOUT feedback on Window A",
        |h| {
            h.app
                .surface_dmabuf_feedback(&tl_a.surface)
                .is_some_and(|s| s.done_count > a_done_before)
        },
    );
    for _ in 0..8 {
        h.pump_once();
    }

    let snap_a = h
        .app
        .surface_dmabuf_feedback(&tl_a.surface)
        .unwrap()
        .clone();
    let snap_b = h
        .app
        .surface_dmabuf_feedback(&tl_b.surface)
        .unwrap()
        .clone();
    assert!(
        snap_a
            .tranches
            .iter()
            .any(|t| t.scanout && t.target_device == scanout_dev),
        "Window A must receive SCANOUT tranche on {scanout_dev:#x}, got {:?}",
        snap_a.tranches
    );
    assert_eq!(snap_b.done_count, b_done_before);
    assert!(!snap_b.tranches.iter().any(|t| t.scanout));

    // Also verify Window A can immediately import & commit a buffer using the
    // surface-only SCANOUT modifier end-to-end without rejection.
    let mut payload = vec![0x99u8; 4 * 4 * 4];
    payload[..24].copy_from_slice(b"WPRS-SCANOUT-MOD-DMABUF!");
    let (scanout_buf, _scanout_fd, _) =
        h.app
            .create_dmabuf_buffer(4, 4, Fourcc::Argb8888 as u32, scanout_mod, &payload);
    h.app.commit_dmabuf(&tl_a.surface, &scanout_buf, None, None);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives SCANOUT-modifier dmabuf on Window A",
        |h| {
            h.host
                .toplevel_dmabuf(0)
                .is_some_and(|snap| snap.modifier == scanout_mod && snap.plane0_bytes == payload)
        },
    );

    fb_a.destroy();
    fb_b.destroy();
    scanout_buf.destroy();
    tl_a.destroy();
    tl_b.destroy();
    h.app.flush();
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_local_dmabuf_reconnect_delivers_pending_buffer_before_sync_complete() {
    let mut h = E2eHarness::with_auto_reconnect_config(
        "local-dmabuf-reconnect",
        ClientOptions::default(),
        true,
        E2eConfig {
            allow_local_shm: true,
            dmabuf_config: DmabufConfig {
                mode: DmabufMode::Auto,
                drm_render_node: Some(PathBuf::from("/dev/dri/wprs_e2e_no_hardware_node")),
            },
            ..E2eConfig::default()
        },
    );
    h.pump_until(DEFAULT_TIMEOUT, "dmabuf global advertised", |h| {
        h.server.state().local_dmabuf_stats().active && h.app.has_dmabuf()
    });

    let toplevel = h.app.create_toplevel(
        "Reconnect DMABUF Window",
        "org.wprs.e2e.dmabuf.reconnect",
        None,
    );
    h.pump_until(DEFAULT_TIMEOUT, "initial configure", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == toplevel.xdg_surface.id())
    });
    let init_serial = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == toplevel.xdg_surface.id())
        .unwrap()
        .serial;
    toplevel.xdg_surface.ack_configure(init_serial);

    let mut payload1 = vec![0x11u8; 4 * 4 * 4];
    payload1[..24].copy_from_slice(b"WPRS-RECONNECT-FRAME-001");
    let (buf1, _fd1, _) = h.app.create_dmabuf_buffer(
        4,
        4,
        Fourcc::Argb8888 as u32,
        u64::from(Modifier::Linear),
        &payload1,
    );
    // Pre-create `buf2` before disconnect so the app can commit it while detached
    // (after `wprsd` withdraws the session-scoped `zwp_linux_dmabuf_v1` global).
    let mut payload2 = vec![0x22u8; 4 * 4 * 4];
    payload2[..24].copy_from_slice(b"WPRS-RECONNECT-FRAME-002");
    let (buf2, _fd2, buf2_releases) = h.app.create_dmabuf_buffer(
        4,
        4,
        Fourcc::Argb8888 as u32,
        u64::from(Modifier::Linear),
        &payload2,
    );
    h.app.commit_dmabuf(&toplevel.surface, &buf1, None, None);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives initial dmabuf frame",
        |h| {
            h.host
                .toplevel_dmabuf(0)
                .is_some_and(|snap| snap.plane0_bytes == payload1)
        },
    );

    // Trigger retryable StallTimeout disconnect so `wprsc` preserves the window and
    // auto-reconnects via `send_initial_session_state()`.
    let t0 = BootTime::now();
    assert_eq!(
        h.client.as_mut().unwrap().state.drive_heartbeat_tick(t0),
        HeartbeatTickAction::Continue,
    );
    assert_eq!(
        h.client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(t0 + constants::STALL_TIMEOUT),
        HeartbeatTickAction::TimedOut,
    );

    // Wait for `wprsd` to observe the disconnect before pumping `wprsc`'s reconnect.
    h.pump_app_and_server_until(DEFAULT_TIMEOUT, "wprsd observes client disconnect", |h| {
        !h.server.state().serializer.other_end_connected()
    });

    // Commit `buf2` while detached so `wprsd` queues it in `pending_dmabuf`.
    h.app.commit_dmabuf(&toplevel.surface, &buf2, None, None);
    h.pump_app_and_server_until(
        DEFAULT_TIMEOUT,
        "wprsd accepts detached buf2 commit",
        |_| true,
    );
    for _ in 0..8 {
        h.server.pump();
    }
    assert_eq!(
        buf2_releases.load(Ordering::Acquire),
        0,
        "buf2 must remain queued in pending_dmabuf while detached"
    );

    // Resume full pumping: `wprsc` reconnects, sends `LocalDmabufHostCaps` strictly
    // BEFORE `OutputEvent::SyncComplete`, and `wprsd`'s deferred `sync_surface_tree`
    // delivers `buf2` zero-copy on initial sync instead of dropping it.
    h.pump_until(
        DEFAULT_TIMEOUT,
        "auto-reconnect delivers pending dmabuf frame zero-copy on initial sync",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.connected_sessions() == 2
                && !client.state.is_transport_closed()
                && client.state.initial_sync_completed_sessions() >= 2
                && h.host
                    .toplevel_dmabuf(0)
                    .is_some_and(|snap| snap.plane0_bytes == payload2)
        },
    );
    let stats = h.server.state().local_dmabuf_stats();
    assert!(stats.active);
    assert_eq!(stats.frames_sent, 1);
    assert_eq!(stats.gles_readbacks_dispatched, 0);

    buf1.destroy();
    buf2.destroy();
    toplevel.destroy();
    h.app.flush();
}

#[test]
fn e2e_cross_client_serial_hijack_rejected_for_activation_move_and_popup_grab() {
    let mut h = E2eHarness::with_mock_host(
        "cross-client-serial-hijack",
        ClientOptions::default(),
        MockHost::with_xdg_activation(true),
    );
    let attacker_idx = h.add_extra_remote_app();

    let frame_a = make_pattern_frame(160, 120, 11);
    let (toplevel_a, _buf_a) = map_initial_toplevel(
        &mut h,
        "Victim A",
        "org.wprs.e2e.victim",
        None,
        160,
        120,
        &frame_a,
    );
    let host_surface_a = h.host.toplevel_surface(0);

    let toplevel_b =
        h.extra_apps[attacker_idx].create_toplevel("Attacker B", "org.wprs.e2e.attacker", None);
    let tl_b_xdg_id = toplevel_b.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "attacker toplevel configured", |h| {
        h.extra_apps[attacker_idx]
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == tl_b_xdg_id)
    });
    let cfg_b_serial = h.extra_apps[attacker_idx]
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == tl_b_xdg_id)
        .unwrap()
        .serial;
    toplevel_b.xdg_surface.ack_configure(cfg_b_serial);
    let frame_b = make_pattern_frame(120, 80, 22);
    let buf_b =
        h.extra_apps[attacker_idx].create_shm_buffer(120, 80, wl_shm::Format::Argb8888, &frame_b);
    toplevel_b.surface.attach(Some(&buf_b.wl_buffer), 0, 0);
    toplevel_b.surface.damage_buffer(0, 0, 120, 80);
    toplevel_b.surface.commit();
    h.extra_apps[attacker_idx].flush();
    h.pump_until(DEFAULT_TIMEOUT, "host sees both toplevels", |h| {
        h.host.toplevel_count() == 2
    });

    // Click inside Victim A's window so `SerialMap` records Victim A's serial.
    h.host.pointer_motion(&host_surface_a, 24.0, 24.0);
    h.host.pointer_button(0x110, true);
    let expected_host_serial = h
        .host
        .state
        .last_pointer_button_serial
        .expect("MockHost must record pointer button serial.");
    h.pump_until(
        DEFAULT_TIMEOUT,
        "victim app receives pointer button press",
        |h| {
            h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Button {
                        button: 0x110,
                        pressed: true,
                        ..
                    }
                )
            })
        },
    );
    let victim_serial = h
        .app
        .state
        .pointer_events
        .iter()
        .find_map(|ev| match *ev {
            AppPointerEvent::Button {
                serial,
                button: 0x110,
                pressed: true,
            } => Some(serial),
            _ => None,
        })
        .unwrap();

    // Attacker B attempts to hijack Victim A's serial for activation, move, and popup grab.
    let (tok_b, received_tok_b) = h.extra_apps[attacker_idx].request_activation_token(
        Some(victim_serial),
        Some(&toplevel_b.surface),
        Some("org.wprs.e2e.attacker"),
    );
    h.extra_apps[attacker_idx].request_toplevel_move(&toplevel_b, victim_serial);
    let _popup_b = h.extra_apps[attacker_idx].create_grabbed_popup(
        &toplevel_b.xdg_surface,
        PopupPlacement {
            width: 80,
            height: 60,
            anchor_x: 0,
            anchor_y: 0,
            anchor_w: 10,
            anchor_h: 10,
            offset_x: 0,
            offset_y: 0,
        },
        victim_serial,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "attacker activation token completes without victim serial",
        |_| received_tok_b.lock().unwrap().is_some(),
    );
    h.pump_until(DEFAULT_TIMEOUT, "host sees attacker popup", |h| {
        h.host.popup_count() == 1
    });

    assert_eq!(h.host.state.activation_token_commits.len(), 1);
    assert_eq!(
        h.host.state.activation_token_commits[0].serial, None,
        "Attacker must not borrow victim's activation serial."
    );
    assert!(
        h.host.state.move_requests.is_empty(),
        "Attacker move with victim serial must be rejected."
    );
    assert!(
        h.host.state.popup_grabs.is_empty(),
        "Attacker popup grab with victim serial must be rejected."
    );
    tok_b.destroy();

    // Victim A's own move with the same serial succeeds and resolves to `expected_host_serial`.
    h.app.request_toplevel_move(&toplevel_a, victim_serial);
    h.pump_until(DEFAULT_TIMEOUT, "host receives victim move", |h| {
        h.host.state.move_requests.len() == 1
    });
    assert_eq!(h.host.state.move_requests[0].1, expected_host_serial);
}

#[test]
fn e2e_stale_selection_offer_rejected_on_focus_loss_while_data_control_stays_enabled() {
    const MIME_UTF8: &str = "text/plain;charset=utf-8";

    let mut h = E2eHarness::with_mock_host(
        "stale-selection-offer",
        ClientOptions::default(),
        MockHost::with_data_control(MockHostDataControl::ExtV1),
    );
    let dc_idx = h.add_extra_remote_app();

    let frame = make_pattern_frame(120, 90, 33);
    let (_tl, _buf) =
        map_initial_toplevel(&mut h, "App", "org.wprs.e2e.sel", None, 120, 90, &frame);
    let host_surface = h.host.toplevel_surface(0);
    h.host.keyboard_focus(Some(&host_surface));

    let secret = b"top-secret-clipboard".to_vec();
    h.host
        .set_host_clipboard(vec![MIME_UTF8.to_string()], secret.clone());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "focused app and default data-control client receive clipboard offer",
        |h| {
            h.app.state.selection_offer.is_some()
                && h.extra_apps[dc_idx].state.ext_dc_clipboard_offer.is_some()
                && h.extra_apps[dc_idx].state.wlr_dc_clipboard_offer.is_some()
        },
    );
    let stale_offer = h.app.state.selection_offer.as_ref().unwrap().offer.clone();

    // Unfocus the app: `wprsd` clears selection offer and rejects stale reads.
    h.host.keyboard_focus(None);
    h.pump_until(DEFAULT_TIMEOUT, "app receives selection(None)", |h| {
        h.app.state.selection_offer.is_none()
    });
    let mut stale_reader = h.app.receive_data_offer(&stale_offer, MIME_UTF8);
    let stale_bytes = h.read_pipe_to_end(&mut stale_reader, "stale selection read");
    assert!(
        stale_bytes.is_empty(),
        "Unfocused client must not read stale clipboard offer."
    );

    // Data-control remains enabled by default for unfocused clients.
    let mut dc_reader = h.extra_apps[dc_idx].receive_ext_dc_clipboard(MIME_UTF8);
    let dc_bytes = h.read_pipe_to_end(&mut dc_reader, "data-control read");
    assert_eq!(dc_bytes, secret);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_host_protocol_caps_gating_and_decoration_intent() {
    const GATED: [&str; 6] = [
        "wp_pointer_warp_v1",
        "ext_background_effect_manager_v1",
        "xdg_system_bell_v1",
        "wp_cursor_shape_manager_v1",
        "xdg_toplevel_drag_manager_v1",
        "zwp_text_input_manager_v3",
    ];

    // 1. CSD-only host lacking all 6 gated optional globals and xdg_decoration.
    let mut h = E2eHarness::with_mock_host(
        "caps-and-deco-csd",
        ClientOptions::default(),
        MockHost::without_gated_optional_globals(),
    );
    for iface in GATED {
        assert!(
            !fresh_registry_contains(&mut h, iface),
            "Expected {iface} to be hidden on host without it.",
        );
    }

    let frame = make_pattern_frame(160, 120, 41);
    let (mut qt_tl, _qt_buf) = map_initial_toplevel(
        &mut h,
        "Qt6 CSD-only",
        "org.wprs.e2e.qt6.csd",
        None,
        160,
        120,
        &frame,
    );
    let qt_xdg_id = qt_tl.xdg_surface.id();
    let commits_before = h.host.toplevel_total_commit_count(0);
    let cfg_before = h.app.state.toplevel_configures.len();
    let dec = h.app.get_toplevel_decoration(&qt_tl);
    dec.set_mode(ClientDecoMode::ServerSide);
    dec.unset_mode();
    qt_tl.decoration = Some(dec);
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "CSD-only host answers post-map decoration requests immediately with ClientSide",
        |h| {
            h.app.state.toplevel_configures[cfg_before..]
                .iter()
                .filter(|c| c.xdg_surface_id == qt_xdg_id)
                .count()
                >= 3
        },
    );
    let qt_cfgs: Vec<Option<ClientDecoMode>> = h.app.state.toplevel_configures[cfg_before..]
        .iter()
        .filter(|c| c.xdg_surface_id == qt_xdg_id)
        .map(|c| c.decoration_mode)
        .collect();
    assert_eq!(
        qt_cfgs.first().copied(),
        Some(Some(ClientDecoMode::ClientSide))
    );
    assert!(qt_cfgs[1..].iter().all(Option::is_none));
    assert_eq!(h.host.toplevel_total_commit_count(0), commits_before);
    qt_tl.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "Qt6 CSD window destroyed", |h| {
        h.host.toplevel_count() == 0
    });

    // 2. Reconnect to an SSD-default host advertising all optional globals.
    h.disconnect_client();
    h.reconnect_client_on_host(
        ClientOptions::default(),
        MockHost::with_default_decoration_mode(HostDecoMode::ServerSide),
    );
    for iface in GATED {
        assert!(
            fresh_registry_contains(&mut h, iface),
            "Expected {iface} to reappear after reconnecting to capable host.",
        );
    }

    // GTK4-style window without a decoration object must NOT get a host decoration.
    let (gtk_tl, _gtk_buf) = map_initial_toplevel(
        &mut h,
        "GTK4 Frameless",
        "org.wprs.e2e.gtk4.csd",
        None,
        160,
        120,
        &frame,
    );
    assert!(
        !h.host.toplevel_has_decoration(0),
        "NoDecorationObject must not create a host zxdg_toplevel_decoration_v1.",
    );

    // Post-map ServerDefault -> ClientSide -> ServerSide -> destroy without synthetic commit.
    let gtk_xdg_id = gtk_tl.xdg_surface.id();
    let ssd_commits_before = h.host.toplevel_total_commit_count(0);
    let cfg_len = h.app.state.toplevel_configures.len();
    let deco = h.app.get_toplevel_decoration(&gtk_tl);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "post-map ServerDefault creates host decoration and configures ServerSide",
        |h| {
            h.host.toplevel_has_decoration(0)
                && h.app.state.toplevel_configures[cfg_len..].iter().any(|c| {
                    c.xdg_surface_id == gtk_xdg_id
                        && c.decoration_mode == Some(ClientDecoMode::ServerSide)
                })
        },
    );
    let cfg_len2 = h.app.state.toplevel_configures.len();
    deco.set_mode(ClientDecoMode::ClientSide);
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "post-map set_mode(ClientSide) updates host decoration",
        |h| {
            h.host.toplevel_requested_decoration_mode(0) == Some(HostDecoMode::ClientSide)
                && h.app.state.toplevel_configures[cfg_len2..].iter().any(|c| {
                    c.xdg_surface_id == gtk_xdg_id
                        && c.decoration_mode == Some(ClientDecoMode::ClientSide)
                })
        },
    );
    let cfg_len3 = h.app.state.toplevel_configures.len();
    deco.unset_mode();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "post-map unset_mode restores host default ServerSide",
        |h| {
            h.host.toplevel_requested_decoration_mode(0).is_none()
                && h.app.state.toplevel_configures[cfg_len3..].iter().any(|c| {
                    c.xdg_surface_id == gtk_xdg_id
                        && c.decoration_mode == Some(ClientDecoMode::ServerSide)
                })
        },
    );
    assert_eq!(h.host.toplevel_total_commit_count(0), ssd_commits_before);
    deco.destroy();
    gtk_tl.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "destroying remote decoration destroys host decoration",
        |h| !h.host.toplevel_has_decoration(0),
    );

    gtk_tl.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "GTK4 window destroyed", |h| {
        h.host.toplevel_count() == 0
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_window_border_overlay() {
    let options = ClientOptions {
        border_color: HostColor::Auto,
        border_width: BorderWidth::new(4).unwrap(),
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::new("window-border-overlay", options);

    // Wait for `Capabilities` so we can verify deterministic color derivation
    // from `wprsd`'s `remote_host_id`.
    h.pump_until(DEFAULT_TIMEOUT, "wprsc receives capabilities", |h| {
        h.client
            .as_ref()
            .unwrap()
            .state
            .capabilities
            .get(Duration::ZERO)
            .is_some()
    });
    let caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("Capabilities must be populated.");
    assert_ne!(caps.remote_host_id, [0u8; 16]);
    let expected_rgba = derive_host_color(caps.remote_host_id, caps.server_instance_id, "");
    let [er, eg, eb, ea] = expected_rgba.to_single_pixel_rgba32();
    let expected_spb = SinglePixelBuffer {
        r: er,
        g: eg,
        b: eb,
        a: ea,
    };

    // 1. Map a 360x260 CSD toplevel with inset window_geometry (20, 30, 320, 200).
    let toplevel = h.app.create_toplevel(
        "Bordered Window",
        "org.wprs.e2e.border",
        Some(ClientDecoMode::ClientSide),
    );
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(DEFAULT_TIMEOUT, "initial configure arrives", |h| {
        !h.app.state.toplevel_configures.is_empty()
    });
    let serial = h.app.state.toplevel_configures.last().unwrap().serial;
    toplevel.xdg_surface.ack_configure(serial);
    toplevel.xdg_surface.set_window_geometry(20, 30, 320, 200);
    let pixels = make_pattern_frame(360, 260, 77);
    let buf = h
        .app
        .create_shm_buffer(360, 260, wl_shm::Format::Argb8888, &pixels);
    toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
    toplevel.surface.damage_buffer(0, 0, 360, 260);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes toplevel with 4 mapped border strips",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.toplevel_buffer(0).is_some()
                && h.host.toplevel_child_surface_count(0) == 4
                && (0..4).all(|i| {
                    let id = h.host.toplevel_child_surface(0, i).id();
                    h.host
                        .surface_record(&id)
                        .is_some_and(|r| r.single_pixel_buffer.is_some())
                })
        },
    );

    let host_parent_id = h.host.toplevel_surface_id(0);
    let mut border_ids = Vec::with_capacity(4);
    let mut observed_rects = Vec::with_capacity(4);
    for i in 0..4 {
        let child_id = h.host.toplevel_child_surface(0, i).id();
        let rec = h
            .host
            .surface_record(&child_id)
            .expect("Missing border strip record.");
        assert_eq!(rec.subsurface_sync, Some(true));
        assert_eq!(rec.input_region, Some(Region::new()));
        assert_eq!(
            rec.single_pixel_buffer
                .as_ref()
                .expect("Missing border single-pixel buffer.")
                .color,
            expected_spb
        );
        let loc = rec.subsurface_location.expect("Missing strip location.");
        let dst = rec.viewport_dst.expect("Missing strip viewport_dst.");
        observed_rects.push((loc.0, loc.1, dst.w, dst.h));
        border_ids.push(child_id);
    }
    observed_rects.sort_unstable();
    let mut expected_rects = vec![
        (20, 30, 320, 4),
        (20, 226, 320, 4),
        (20, 34, 4, 192),
        (336, 34, 4, 192),
    ];
    expected_rects.sort_unstable();
    assert_eq!(observed_rects, expected_rects);

    let z_order = h.host.toplevel_z_order(0);
    assert_eq!(z_order.len(), 5);
    assert_eq!(z_order[0], host_parent_id);
    for id in &border_ids {
        assert!(z_order[1..].contains(id));
    }

    // 2. Attach a remote child subsurface above the toplevel -> all 4 border
    //    strips must remain strictly ABOVE the remote child subsurface.
    let child_sub = h.app.create_subsurface(&toplevel.surface, 40, 50, true);
    child_sub.subsurface.place_above(&toplevel.surface);
    let child_pixels = make_pattern_frame(64, 48, 88);
    let child_buf = h
        .app
        .create_shm_buffer(64, 48, wl_shm::Format::Argb8888, &child_pixels);
    child_sub.surface.attach(Some(&child_buf.wl_buffer), 0, 0);
    child_sub.surface.damage_buffer(0, 0, 64, 48);
    child_sub.surface.commit();
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes remote child subsurface stacked below the 4 border strips",
        |h| {
            let z = h.host.toplevel_z_order(0);
            z.len() == 6 && z[2..].iter().all(|id| border_ids.contains(id))
        },
    );

    // 3. Host fullscreen configure hides all 4 border strips; exiting restores them.
    h.host.send_toplevel_configure(
        0,
        Some((1920, 1080)),
        &[host_xdg_toplevel::State::Fullscreen],
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "fullscreen hides all 4 border strips",
        |h| {
            border_ids.iter().all(|id| {
                h.host
                    .surface_record(id)
                    .is_some_and(|r| r.single_pixel_buffer.is_none())
            })
        },
    );

    h.host.send_toplevel_configure(0, Some((320, 200)), &[]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "exiting fullscreen restores all 4 border strips",
        |h| {
            border_ids.iter().all(|id| {
                h.host.surface_record(id).is_some_and(|r| {
                    r.single_pixel_buffer
                        .as_ref()
                        .is_some_and(|spb| spb.color == expected_spb)
                })
            })
        },
    );

    // 4. Destroying the remote surfaces cleans up all border surfaces and the
    //    host single-pixel buffer with zero leaks.
    let destroyed_before = h.host.state.single_pixel_buffers_destroyed;
    child_sub.subsurface.destroy();
    child_sub.surface.destroy();
    toplevel.destroy();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down toplevel, border strips, and single-pixel buffer with zero leaks",
        |h| {
            h.host.toplevel_count() == 0
                && h.host.state.surfaces.is_empty()
                && h.host.state.single_pixel_buffers_destroyed > destroyed_before
        },
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_host_icon_badge() {
    let options = ClientOptions {
        border_color: HostColor::Auto,
        border_width: BorderWidth::new(4).unwrap(),
        icon_badge_color: HostColor::Auto,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::with_mock_host(
        "host-icon-badge",
        options,
        MockHost::with_toplevel_icon(Some(vec![24, 48])),
    );

    // Wait for `Capabilities` and derive the deterministic host color shared by
    // both the window border strips and the composited icon badge dot.
    h.pump_until(DEFAULT_TIMEOUT, "wprsc receives capabilities", |h| {
        h.client
            .as_ref()
            .unwrap()
            .state
            .capabilities
            .get(Duration::ZERO)
            .is_some()
    });
    let caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("Capabilities must be populated.");
    assert_ne!(caps.remote_host_id, [0u8; 16]);
    let expected_rgba = derive_host_color(caps.remote_host_id, caps.server_instance_id, "");
    let expected_bgra = expected_rgba.to_premultiplied_bgra8();
    let [er, eg, eb, ea] = expected_rgba.to_single_pixel_rgba32();
    let expected_spb = SinglePixelBuffer {
        r: er,
        g: eg,
        b: eb,
        a: ea,
    };

    h.app.bind_toplevel_icon_manager();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives host preferred toplevel icon sizes",
        |h| h.app.state.toplevel_icon_sizes_done,
    );

    let frame = make_pattern_frame(160, 120, 42);
    let (toplevel, _frame_buf) = map_initial_toplevel(
        &mut h,
        "Badged Window",
        "org.wprs.e2e.icon_badge",
        None,
        160,
        120,
        &frame,
    );

    // Confirm all 4 border strips carry the deterministic per-host color.
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host observes 4 mapped border strips with deterministic host color",
        |h| {
            h.host.toplevel_child_surface_count(0) == 4
                && (0..4).all(|i| {
                    let id = h.host.toplevel_child_surface(0, i).id();
                    h.host.surface_record(&id).is_some_and(|r| {
                        r.single_pixel_buffer
                            .as_ref()
                            .is_some_and(|spb| spb.color == expected_spb)
                    })
                })
        },
    );

    // 1. Set a buffer-bearing icon with `set_name` + 32x32 ARGB8888 (scale 1)
    //    + 64x64 XRGB8888 (scale 2). `wprsc` composites the host-colored badge
    //    dot in the bottom-right corner and omits `set_name`.
    let fill_bgra = |size: usize, bgra: [u8; 4]| -> Vec<u8> {
        let mut out = Vec::with_capacity(size * size * 4);
        for _ in 0..size * size {
            out.extend_from_slice(&bgra);
        }
        out
    };
    let bg32 = [0x10, 0x20, 0x30, 0xc0];
    let bg64 = [0x40, 0x50, 0x60, 0xff];
    let icon_32 = fill_bgra(32, bg32);
    let icon_64 = fill_bgra(64, bg64);
    {
        let buf32 = h
            .app
            .create_shm_buffer(32, 32, wl_shm::Format::Argb8888, &icon_32);
        let buf64 = h
            .app
            .create_shm_buffer(64, 64, wl_shm::Format::Xrgb8888, &icon_64);
        let icon = h.app.create_toplevel_icon();
        icon.set_name("org.example.badged".to_string());
        icon.add_buffer(&buf32.wl_buffer, 1);
        icon.add_buffer(&buf64.wl_buffer, 2);
        h.app.set_toplevel_icon(&toplevel, Some(&icon));
        icon.destroy();
    }
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives badged toplevel icon buffers",
        |h| {
            h.host
                .toplevel_icon(0)
                .is_some_and(|icon| icon.buffers.len() == 2)
        },
    );

    let host_icon = h
        .host
        .toplevel_icon(0)
        .expect("MockHost must have committed toplevel icon.");
    assert_eq!(
        host_icon.name, None,
        "badged buffer-bearing icon must omit set_name so host uses badged pixels"
    );
    assert_eq!(host_icon.buffers[0].size, 32);
    assert_eq!(host_icon.buffers[0].scale, 1);
    assert_eq!(host_icon.buffers[0].format, BufferFormat::Argb8888);
    assert_eq!(host_icon.buffers[1].size, 64);
    assert_eq!(host_icon.buffers[1].scale, 2);
    assert_eq!(host_icon.buffers[1].format, BufferFormat::Xrgb8888);

    let pixel_at = |data: &[u8], size: usize, x: usize, y: usize| -> [u8; 4] {
        let offset = (y * size + x) * 4;
        data[offset..offset + 4].try_into().unwrap()
    };
    assert_eq!(pixel_at(&host_icon.buffers[0].data, 32, 0, 0), bg32);
    assert_eq!(
        pixel_at(&host_icon.buffers[0].data, 32, 24, 24),
        expected_bgra,
        "32x32 icon badge center must match exact deterministic border host color"
    );
    assert_eq!(pixel_at(&host_icon.buffers[1].data, 64, 0, 0), bg64);
    assert_eq!(
        pixel_at(&host_icon.buffers[1].data, 64, 48, 48),
        expected_bgra,
        "64x64 icon badge center must match exact deterministic border host color"
    );
    assert_eq!(h.host.state.toplevel_icon_buffer_destroyed_before_icon, 0);

    // 2. Switching to a name-only icon preserves `set_name` untouched.
    {
        let icon = h.app.create_toplevel_icon();
        icon.set_name("org.example.theme-only".to_string());
        h.app.set_toplevel_icon(&toplevel, Some(&icon));
        icon.destroy();
    }
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives untouched name-only icon",
        |h| {
            h.host.toplevel_icon(0).is_some_and(|icon| {
                icon.name.as_deref() == Some("org.example.theme-only") && icon.buffers.is_empty()
            })
        },
    );
    assert_eq!(h.host.state.toplevel_icon_buffer_destroyed_before_icon, 0);

    toplevel.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost tears down toplevel and borders cleanly",
        |h| h.host.toplevel_count() == 0 && h.host.state.surfaces.is_empty(),
    );
    assert_eq!(h.host.state.toplevel_icon_buffer_destroyed_before_icon, 0);
}

fn run_wprs_open_while_pumping(
    h: &mut E2eHarness,
    args: &[&str],
    env_ctrl_sock: Option<&Path>,
) -> Output {
    let owned_args: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
    let owned_env = env_ctrl_sock.map(Path::to_path_buf);
    let handle = thread::spawn(move || {
        let mut cmd = Command::new(crate::harness::workspace_bin("wprs-open"));
        cmd.args(&owned_args);
        match owned_env {
            Some(path) => {
                cmd.env("WPRS_CONTROL_SOCKET", path);
            },
            None => {
                cmd.env_remove("WPRS_CONTROL_SOCKET");
            },
        }
        cmd.output().expect("Failed to execute wprs-open binary.")
    });
    h.pump_until(DEFAULT_TIMEOUT, "wprs-open command completes", |_| {
        handle.is_finished()
    });
    handle.join().expect("wprs-open helper thread panicked.")
}

fn wait_for_recorded_argv(records_dir: &Path, index: usize) -> Vec<String> {
    let path = records_dir.join(format!("{index}.txt"));
    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !path.exists() {
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for opener script record at {}",
            path.display(),
        );
        thread::sleep(Duration::from_millis(10));
    }
    fs::read_to_string(&path)
        .expect("Failed to read opener script record.")
        .lines()
        .map(str::to_string)
        .collect()
}

#[test]
fn e2e_open_url_disabled_by_default_and_opt_in_forwarding() {
    let mut h = E2eHarness::with_default_options("open-url");
    let ctrl_sock = h.temp_dir_path().join("wprsd-ctrl.sock");
    let _ctrl_guard = h.server.start_control_socket(&ctrl_sock);

    let records_dir = h.temp_dir_path().join("opener-records");
    fs::create_dir_all(&records_dir).expect("Failed to create opener records dir.");
    let script_path = h.temp_dir_path().join("record-opener.sh");
    let script = format!(
        concat!(
            "#!/bin/sh\n",
            "dir='{dir}'\n",
            "i=0\n",
            "while [ -e \"$dir/$i.txt\" ]; do i=$((i + 1)); done\n",
            "tmp=\"$dir/$i.tmp\"\n",
            ": > \"$tmp\"\n",
            "for arg in \"$@\"; do\n",
            "    printf '%s\\n' \"$arg\" >> \"$tmp\"\n",
            "done\n",
            "mv \"$tmp\" \"$dir/$i.txt\"\n",
        ),
        dir = records_dir.display(),
    );
    fs::write(&script_path, script).expect("Failed to write opener recording script.");
    fs::set_permissions(&script_path, fs::Permissions::from_mode(0o755))
        .expect("Failed to mark opener recording script executable.");

    // 1. Disabled by default (`allow_open_url: false`), even when an opener command
    //    is configured: wprs-open exits non-zero and the opener script never runs.
    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd observes disconnect", |h| {
        !h.server.state().serializer.other_end_connected() && !h.server.state().has_session()
    });
    h.reconnect_client_on_same_host(ClientOptions {
        allow_open_url: false,
        open_url_command: Some(script_path.to_string_lossy().into_owned()),
        ..ClientOptions::default()
    });

    let ctrl_str = ctrl_sock.to_str().unwrap();
    let disabled_out = run_wprs_open_while_pumping(
        &mut h,
        &["--control-socket", ctrl_str, "https://example.com/disabled"],
        None,
    );
    assert!(
        !disabled_out.status.success(),
        "wprs-open must fail when wprsc leaves URL opening disabled.",
    );
    let disabled_stderr = String::from_utf8_lossy(&disabled_out.stderr);
    assert!(
        disabled_stderr.contains("Opening remote URLs is disabled in wprsc"),
        "unexpected stderr: {disabled_stderr}",
    );
    assert!(
        !records_dir.join("0.txt").exists(),
        "Disabled wprsc must never spawn the local opener.",
    );

    // 2. Opt-in enabled (`allow_open_url: true`) forwards validated URLs end-to-end
    //    with `--` option separation.
    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd observes second disconnect", |h| {
        !h.server.state().serializer.other_end_connected() && !h.server.state().has_session()
    });
    h.reconnect_client_on_same_host(ClientOptions {
        allow_open_url: true,
        open_url_command: Some(script_path.to_string_lossy().into_owned()),
        ..ClientOptions::default()
    });

    let ok1 = run_wprs_open_while_pumping(
        &mut h,
        &[
            "--control-socket",
            ctrl_str,
            "https://example.com/path?a=1#frag",
        ],
        None,
    );
    assert!(
        ok1.status.success(),
        "wprs-open must succeed when enabled; stderr: {}",
        String::from_utf8_lossy(&ok1.stderr),
    );
    assert_eq!(
        wait_for_recorded_argv(&records_dir, 0),
        vec!["--", "https://example.com/path?a=1#frag"],
    );

    // WPRS_CONTROL_SOCKET env var + `--` CLI separator also work cleanly.
    let ok2 = run_wprs_open_while_pumping(
        &mut h,
        &["--", "https://example.org:8443/hello"],
        Some(&ctrl_sock),
    );
    assert!(
        ok2.status.success(),
        "wprs-open with WPRS_CONTROL_SOCKET must succeed; stderr: {}",
        String::from_utf8_lossy(&ok2.stderr),
    );
    assert_eq!(
        wait_for_recorded_argv(&records_dir, 1),
        vec!["--", "https://example.org:8443/hello"],
    );

    // 3. Invalid `file:///etc/passwd` rejected at ALL THREE boundaries:
    //    (a) wprs-open CLI
    let bad_cli = run_wprs_open_while_pumping(
        &mut h,
        &["--control-socket", ctrl_str, "file:///etc/passwd"],
        None,
    );
    assert!(!bad_cli.status.success());
    assert!(
        String::from_utf8_lossy(&bad_cli.stderr).contains("Unsupported URL scheme"),
        "stderr: {}",
        String::from_utf8_lossy(&bad_cli.stderr),
    );

    //    (b) wprsd control socket
    let ctrl_sock_clone = ctrl_sock.clone();
    let bad_server_handle = thread::spawn(move || {
        control_server::send_request(
            &ctrl_sock_clone,
            r#"{"cmd":"open_url","url":"file:///etc/passwd"}"#,
            DEFAULT_TIMEOUT,
        )
    });
    h.pump_until(DEFAULT_TIMEOUT, "wprsd rejects invalid control URL", |_| {
        bad_server_handle.is_finished()
    });
    let bad_server_err = bad_server_handle.join().unwrap().unwrap_err();
    assert!(
        bad_server_err
            .to_string()
            .contains("Unsupported URL scheme"),
        "got: {bad_server_err}",
    );

    //    (c) wprsc wire boundary (inject raw Request::OpenUrl bypassing wprsd
    //        validation; strict FIFO ordering guarantees it is processed before
    //        the valid 3rd URL below without spawning or consuming rate-limit budget).
    assert!(
        h.server
            .state()
            .serializer
            .writer()
            .send(SendType::Object(Request::OpenUrl(OpenUrlRequest {
                request_id: 99_001,
                url: "file:///etc/passwd".to_string(),
            })))
    );

    // 4. Fill the remaining 3 rate-limit slots (total 5 opens in window), then
    //    verify the 6th request is rate-limited cleanly.
    for (idx, url) in [
        (2usize, "https://example.com/3"),
        (3usize, "https://example.com/4"),
        (4usize, "https://example.com/5"),
    ] {
        let out = run_wprs_open_while_pumping(&mut h, &["--control-socket", ctrl_str, url], None);
        assert!(
            out.status.success(),
            "open #{idx} ({url}) should succeed; stderr: {}",
            String::from_utf8_lossy(&out.stderr),
        );
        assert_eq!(wait_for_recorded_argv(&records_dir, idx), vec!["--", url]);
    }

    let rate_limited = run_wprs_open_while_pumping(
        &mut h,
        &["--control-socket", ctrl_str, "https://example.com/6"],
        None,
    );
    assert!(
        !rate_limited.status.success(),
        "6th URL within 10s window must be rate-limited.",
    );
    let rate_stderr = String::from_utf8_lossy(&rate_limited.stderr);
    assert!(
        rate_stderr.contains("Too many open-URL requests"),
        "unexpected rate-limit stderr: {rate_stderr}",
    );
    assert!(
        !records_dir.join("5.txt").exists(),
        "Rate-limited request must not spawn the opener.",
    );

    // 5. Disconnecting wprsc fails in-flight open-URL requests immediately (no stall),
    //    and subsequent requests while detached fail immediately.
    let (reply_tx, reply_rx) = control_server::control_reply_channel();
    h.server
        .state_mut()
        .handle_open_url_control_request("https://example.com/in-flight".to_string(), reply_tx);
    assert_eq!(h.server.state().pending_open_url_count(), 1);
    assert!(reply_rx.try_recv().is_none());

    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd observes disconnect and fails pending open URL",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && !h.server.state().has_session()
                && h.server.state().pending_open_url_count() == 0
        },
    );
    let disc_err = reply_rx
        .try_recv()
        .expect("Disconnect must immediately wake pending open-URL waiter.")
        .unwrap_err();
    assert!(
        disc_err.to_string().contains("disconnected"),
        "unexpected disconnect error: {disc_err}",
    );

    let detached_out = run_wprs_open_while_pumping(
        &mut h,
        &["--control-socket", ctrl_str, "https://example.com/detached"],
        None,
    );
    assert!(!detached_out.status.success());
    let detached_stderr = String::from_utf8_lossy(&detached_out.stderr);
    assert!(
        detached_stderr.contains("No wprsc client is currently connected."),
        "unexpected detached stderr: {detached_stderr}",
    );
}

fn write_recording_opener_script(records_dir: &Path, script_path: &Path) {
    fs::create_dir_all(records_dir).expect("Failed to create opener records dir.");
    let script = format!(
        concat!(
            "#!/bin/sh\n",
            "dir='{dir}'\n",
            "i=0\n",
            "while [ -e \"$dir/$i.txt\" ]; do i=$((i + 1)); done\n",
            "tmp=\"$dir/$i.tmp\"\n",
            ": > \"$tmp\"\n",
            "for arg in \"$@\"; do\n",
            "    printf '%s\\n' \"$arg\" >> \"$tmp\"\n",
            "done\n",
            "mv \"$tmp\" \"$dir/$i.txt\"\n",
        ),
        dir = records_dir.display(),
    );
    fs::write(script_path, script).expect("Failed to write opener recording script.");
    fs::set_permissions(script_path, fs::Permissions::from_mode(0o755))
        .expect("Failed to mark opener recording script executable.");
}

#[test]
fn e2e_open_url_loopback_forwarding() {
    let mut h = E2eHarness::with_default_options("open-url-loopback");
    let ctrl_sock = h.temp_dir_path().join("wprsd-ctrl.sock");
    let _ctrl_guard = h.server.start_control_socket(&ctrl_sock);
    let ctrl_str = ctrl_sock.to_str().unwrap().to_string();

    let records_dir = h.temp_dir_path().join("opener-records");
    let script_path = h.temp_dir_path().join("record-opener.sh");
    write_recording_opener_script(&records_dir, &script_path);
    let script_str = script_path.to_string_lossy().into_owned();

    // Route wprsd's loopback dialer to 127.0.0.2 so remote (127.0.0.2) and
    // local (127.0.0.1) loopback listeners coexist on the test host without
    // a self-connect loop.
    let remote_ip = Ipv4Addr::new(127, 0, 0, 2);
    h.server
        .state_mut()
        .set_loopback_dial_addrs(LoopbackDialAddrs::new(Some(remote_ip), None).unwrap());

    // 1. Full OAuth callback roundtrip: wprs-open -> wprsd -> wire -> wprsc
    //    binds 127.0.0.1:<port> before spawning opener, then tunnels HTTP/1.1
    //    callback traffic back to the remote server on 127.0.0.2:<port>.
    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd observes disconnect", |h| {
        !h.server.state().serializer.other_end_connected()
    });
    h.reconnect_client_on_same_host(ClientOptions {
        allow_open_url: true,
        allow_open_url_loopback: true,
        open_url_command: Some(script_str.clone()),
        ..ClientOptions::default()
    });

    let remote_listener = TcpListener::bind(SocketAddrV4::new(remote_ip, 0)).unwrap();
    let oauth_port = remote_listener.local_addr().unwrap().port();
    assert!(oauth_port >= wprs_protocol::url_open::MIN_LOOPBACK_FORWARD_PORT);

    let remote_thread = thread::spawn(move || {
        let (mut stream, _) = remote_listener.accept().unwrap();
        stream
            .set_read_timeout(Some(DEFAULT_TIMEOUT))
            .expect("Failed to set read timeout.");
        let mut req = Vec::new();
        stream.read_to_end(&mut req).unwrap();
        assert!(
            String::from_utf8_lossy(&req)
                .starts_with("GET /callback?code=oauth-token-42 HTTP/1.1\r\n"),
            "unexpected forwarded HTTP request: {:?}",
            String::from_utf8_lossy(&req),
        );
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nLOGIN-DONE")
            .unwrap();
        stream.shutdown(Shutdown::Write).unwrap();
    });

    let oauth_url = format!(
        "https://accounts.example.com/authorize?client_id=demo&redirect_uri=http%3A%2F%2F127.0.0.1%3A{oauth_port}%2Fcallback"
    );
    let open_out =
        run_wprs_open_while_pumping(&mut h, &["--control-socket", &ctrl_str, &oauth_url], None);
    assert!(
        open_out.status.success(),
        "OAuth wprs-open must succeed; stderr: {}",
        String::from_utf8_lossy(&open_out.stderr),
    );
    assert_eq!(
        wait_for_recorded_argv(&records_dir, 0),
        vec!["--", &oauth_url],
    );
    assert!(h.server.state().is_loopback_port_authorized(oauth_port));

    let browser_thread = thread::spawn(move || {
        let mut stream =
            TcpStream::connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, oauth_port)).unwrap();
        stream
            .set_read_timeout(Some(DEFAULT_TIMEOUT))
            .expect("Failed to set browser read timeout.");
        stream
            .write_all(
                b"GET /callback?code=oauth-token-42 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        stream.shutdown(Shutdown::Write).unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        resp
    });
    h.pump_until(
        DEFAULT_TIMEOUT,
        "OAuth callback HTTP roundtrip completes over wprs wire",
        |h| browser_thread.is_finished() && h.server.state().active_loopback_conn_count() == 0,
    );
    let resp = browser_thread.join().unwrap();
    remote_thread.join().unwrap();
    assert_eq!(
        resp,
        b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nLOGIN-DONE"
    );

    // 2. `--allow-open-url-loopback=false` kill switch skips binding local port
    //    while still opening the URL.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd observes disconnect before kill switch",
        |h| !h.server.state().serializer.other_end_connected() && !h.server.state().has_session(),
    );
    h.reconnect_client_on_same_host(ClientOptions {
        allow_open_url: true,
        allow_open_url_loopback: false,
        open_url_command: Some(script_str.clone()),
        ..ClientOptions::default()
    });

    let kill_port = {
        let tmp = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        tmp.local_addr().unwrap().port()
    };
    let kill_url = format!("http://127.0.0.1:{kill_port}/dev");
    let kill_out =
        run_wprs_open_while_pumping(&mut h, &["--control-socket", &ctrl_str, &kill_url], None);
    assert!(
        kill_out.status.success(),
        "wprs-open with loopback kill switch must succeed; stderr: {}",
        String::from_utf8_lossy(&kill_out.stderr),
    );
    assert_eq!(
        wait_for_recorded_argv(&records_dir, 1),
        vec!["--", &kill_url],
    );
    // Local port must remain unbound because loopback forwarding is disabled.
    let probe = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, kill_port)).unwrap();
    drop(probe);

    // 3. Remote AddrInUse fails loudly, does not spawn browser, and revokes
    //    server port authorization.
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd observes disconnect before AddrInUse",
        |h| !h.server.state().serializer.other_end_connected() && !h.server.state().has_session(),
    );
    h.reconnect_client_on_same_host(ClientOptions {
        allow_open_url: true,
        allow_open_url_loopback: true,
        open_url_command: Some(script_str),
        ..ClientOptions::default()
    });

    let busy_listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
    let busy_port = busy_listener.local_addr().unwrap().port();
    let busy_url = format!("http://localhost:{busy_port}/busy");
    let busy_out =
        run_wprs_open_while_pumping(&mut h, &["--control-socket", &ctrl_str, &busy_url], None);
    assert!(
        !busy_out.status.success(),
        "Remote AddrInUse must fail loudly.",
    );
    let busy_stderr = String::from_utf8_lossy(&busy_out.stderr);
    assert!(
        busy_stderr.contains("already in use"),
        "unexpected AddrInUse stderr: {busy_stderr}",
    );
    assert!(
        !records_dir.join("2.txt").exists(),
        "AddrInUse failure must not launch local browser.",
    );
    assert!(
        !h.server.state().is_loopback_port_authorized(busy_port),
        "Failed OpenUrlResult must revoke server loopback port authorization.",
    );
    drop(busy_listener);

    // 4. Disconnect cleanup immediately unbinds local port and revokes server
    //    authorization.
    let disc_port = {
        let tmp = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        tmp.local_addr().unwrap().port()
    };
    let disc_url = format!("http://127.0.0.1:{disc_port}/dev");
    let disc_out =
        run_wprs_open_while_pumping(&mut h, &["--control-socket", &ctrl_str, &disc_url], None);
    assert!(
        disc_out.status.success(),
        "wprs-open before disconnect must succeed; stderr: {}",
        String::from_utf8_lossy(&disc_out.stderr),
    );
    assert_eq!(
        wait_for_recorded_argv(&records_dir, 2),
        vec!["--", &disc_url],
    );
    assert!(h.server.state().is_loopback_port_authorized(disc_port));
    assert_eq!(
        TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, disc_port))
            .unwrap_err()
            .kind(),
        ErrorKind::AddrInUse,
        "wprsc must hold local loopback listener while connected.",
    );

    h.disconnect_client();
    h.pump_until(DEFAULT_TIMEOUT, "wprsd observes final disconnect", |h| {
        !h.server.state().serializer.other_end_connected()
            && !h.server.state().has_session()
            && h.server.state().authorized_loopback_port_count() == 0
    });
    assert_eq!(h.server.state().authorized_loopback_port_count(), 0);
    let rebound = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, disc_port)).unwrap();
    drop(rebound);

    // 4b. Browser spawn failure rolls back a newly bound local listener AND
    //     revokes server port authorization immediately.
    let nonexistent_opener = h.temp_dir_path().join("no-such-browser-binary");
    h.reconnect_client_on_same_host(ClientOptions {
        allow_open_url: true,
        allow_open_url_loopback: true,
        open_url_command: Some(nonexistent_opener.to_string_lossy().into_owned()),
        ..ClientOptions::default()
    });
    let rollback_port = {
        let tmp = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        tmp.local_addr().unwrap().port()
    };
    let rollback_url = format!("http://127.0.0.1:{rollback_port}/rollback");
    let rollback_out = run_wprs_open_while_pumping(
        &mut h,
        &["--control-socket", &ctrl_str, &rollback_url],
        None,
    );
    assert!(
        !rollback_out.status.success(),
        "Broken opener binary must fail wprs-open.",
    );
    assert!(
        !h.server.state().is_loopback_port_authorized(rollback_port),
        "Failed browser launch must revoke server port authorization.",
    );
    let rollback_probe =
        TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, rollback_port)).unwrap();
    drop(rollback_probe);

    // 5. Same-host (`local_shm == true`) session treats local AddrInUse as a
    //    passthrough (the target app's server is already locally reachable).
    let local_records_dir = h.temp_dir_path().join("local-opener-records");
    let local_script_path = h.temp_dir_path().join("local-record-opener.sh");
    write_recording_opener_script(&local_records_dir, &local_script_path);
    let mut h_local = E2eHarness::with_config(
        "open-url-loopback-same-host",
        ClientOptions {
            allow_open_url: true,
            allow_open_url_loopback: true,
            open_url_command: Some(local_script_path.to_string_lossy().into_owned()),
            ..ClientOptions::default()
        },
        E2eConfig {
            allow_local_shm: true,
            ..E2eConfig::default()
        },
    );
    h_local.pump_until(
        DEFAULT_TIMEOUT,
        "same-host wprsc observes local_shm capability",
        |h| {
            h.client
                .as_ref()
                .is_some_and(|c| c.state.capabilities.is_local_shm())
        },
    );
    let local_ctrl_sock = h_local.temp_dir_path().join("wprsd-local-ctrl.sock");
    let _local_ctrl_guard = h_local.server.start_control_socket(&local_ctrl_sock);
    let local_ctrl_str = local_ctrl_sock.to_str().unwrap().to_string();

    let same_host_listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
    let same_host_port = same_host_listener.local_addr().unwrap().port();
    let same_host_url = format!("http://127.0.0.1:{same_host_port}/local");
    let same_host_out = run_wprs_open_while_pumping(
        &mut h_local,
        &["--control-socket", &local_ctrl_str, &same_host_url],
        None,
    );
    assert!(
        same_host_out.status.success(),
        "Same-host AddrInUse must pass through cleanly; stderr: {}",
        String::from_utf8_lossy(&same_host_out.stderr),
    );
    assert_eq!(
        wait_for_recorded_argv(&local_records_dir, 0),
        vec!["--", &same_host_url],
    );
    drop(same_host_listener);
}

#[test]
fn e2e_cross_machine_file_dnd_bidirectional_and_safety() {
    const BTN_LEFT: u32 = 0x110;

    // -------------------------------------------------------------------------
    // 1. Disabled by default (`allow_file_dnd: false`): `text/uri-list` passes
    //    through raw with zero staging directories created and zero `Move` clamping.
    // -------------------------------------------------------------------------
    {
        let mut h = E2eHarness::with_default_options("file-dnd-disabled");
        let server_drops = h.temp_dir_path().join("server-drops-disabled");
        let client_drops = h.temp_dir_path().join("client-drops-disabled");
        h.server
            .state_mut()
            .set_file_drop_staging_dir(server_drops.clone());
        h.client
            .as_mut()
            .unwrap()
            .state
            .set_file_drop_staging_dir(client_drops.clone());

        let pixels = make_pattern_frame(240, 180, 17);
        let (toplevel, _buf) = map_initial_toplevel(
            &mut h,
            "Disabled File DnD",
            "org.wprs.e2e.file_dnd_disabled",
            None,
            240,
            180,
            &pixels,
        );
        let app_surface_id = toplevel.surface.id();
        let host_surface = h.host.toplevel_surface(0);

        let src_file = h.temp_dir_path().join("raw-file.txt");
        fs::write(&src_file, b"disabled-mode-body").unwrap();
        let raw_uri_list = format!("{}\r\n", Url::from_file_path(&src_file).unwrap()).into_bytes();

        let dnd_handle = h.host.start_host_dnd(
            vec![MIME_URI_LIST.to_string()],
            &[SmithayDndAction::Copy, SmithayDndAction::Move],
            raw_uri_list.clone(),
        );
        h.host.pointer_motion(&host_surface, 40.0, 40.0);
        h.pump_until(DEFAULT_TIMEOUT, "disabled DnD enter", |h| {
            h.app.state.dnd_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppDndEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
                )
            })
        });
        let (enter_serial, source_actions) = h
            .app
            .state
            .dnd_events
            .iter()
            .find_map(|ev| match ev {
                AppDndEvent::Enter {
                    serial,
                    source_actions,
                    ..
                } => Some((*serial, *source_actions)),
                _ => None,
            })
            .expect("DnD enter event missing.");
        assert_eq!(
            source_actions,
            ClientDndAction::Copy | ClientDndAction::Move,
            "Disabled allow_file_dnd must not clamp source actions.",
        );
        h.app.accept_dnd_offer_with_preferred(
            enter_serial,
            MIME_URI_LIST,
            ClientDndAction::Copy | ClientDndAction::Move,
            ClientDndAction::Move,
        );
        h.pump_until(
            DEFAULT_TIMEOUT,
            "disabled DnD Move action negotiated",
            |h| {
                dnd_handle.chosen_action() == SmithayDndAction::Move
                    && h.app
                        .state
                        .dnd_events
                        .iter()
                        .any(|ev| matches!(ev, AppDndEvent::Action(ClientDndAction::Move)))
            },
        );

        h.host.dnd_drop();
        h.pump_until(DEFAULT_TIMEOUT, "disabled DnD drop delivered", |h| {
            dnd_handle.dropped()
                && h.app
                    .state
                    .dnd_events
                    .iter()
                    .any(|ev| matches!(ev, AppDndEvent::Drop))
        });
        let mut reader = h.app.receive_dnd_offer(MIME_URI_LIST);
        let received = h.read_pipe_to_end(&mut reader, "disabled mode reads raw URI list");
        assert_eq!(
            received, raw_uri_list,
            "Disabled allow_file_dnd must forward raw text/uri-list untouched.",
        );
        h.app.finish_dnd_offer();
        h.pump_until(DEFAULT_TIMEOUT, "disabled DnD finished", |_| {
            dnd_handle.finished()
        });
        assert!(
            !server_drops.exists() && !client_drops.exists(),
            "Disabled allow_file_dnd must never create staging directories.",
        );
    }

    // -------------------------------------------------------------------------
    // 2. Enabled (`allow_file_dnd: true`): bidirectional streaming, Copy-only
    //    clamping, pre-drop peek denial, FIFO rejection, https passthrough,
    //    passive clipboard isolation, and disconnect cleanup.
    // -------------------------------------------------------------------------
    let mut h = E2eHarness::with_config(
        "file-dnd-enabled",
        ClientOptions {
            allow_file_dnd: true,
            ..ClientOptions::default()
        },
        E2eConfig::default(),
    );
    let server_drops = h.temp_dir_path().join("server-drops");
    let client_drops = h.temp_dir_path().join("client-drops");
    h.server
        .state_mut()
        .set_file_drop_staging_dir(server_drops.clone());
    h.client
        .as_mut()
        .unwrap()
        .state
        .set_file_drop_staging_dir(client_drops.clone());

    let pixels = make_pattern_frame(280, 200, 41);
    let (toplevel, _buf) = map_initial_toplevel(
        &mut h,
        "Enabled File DnD",
        "org.wprs.e2e.file_dnd_enabled",
        None,
        280,
        200,
        &pixels,
    );
    let app_surface_id = toplevel.surface.id();
    let host_surface = h.host.toplevel_surface(0);

    // 2A. Local -> Remote: multi-file text/uri-list (spaces, colliding basename,
    //     > 128 KiB multi-chunk payload), Copy-only clamping, and pre-drop peek rejection.
    let src_dir_1 = h.temp_dir_path().join("local_src_1");
    let src_dir_2 = h.temp_dir_path().join("local_src_2");
    fs::create_dir_all(&src_dir_1).unwrap();
    fs::set_permissions(&src_dir_1, fs::Permissions::from_mode(0o700)).unwrap();
    fs::create_dir_all(&src_dir_2).unwrap();
    fs::set_permissions(&src_dir_2, fs::Permissions::from_mode(0o700)).unwrap();

    let large_local_bytes: Vec<u8> = (0..(150 * 1024))
        .map(|i| ((i * 29 + (i >> 7) + 11) & 0xFF) as u8)
        .collect();
    let small_local_bytes = b"second-colliding-file-contents".to_vec();
    let local_file_1 = src_dir_1.join("quarterly report.bin");
    let local_file_2 = src_dir_2.join("quarterly report.bin");
    let local_file_3 = src_dir_1.join("empty.txt");
    fs::write(&local_file_1, &large_local_bytes).unwrap();
    fs::write(&local_file_2, &small_local_bytes).unwrap();
    fs::write(&local_file_3, b"").unwrap();

    let local_uri_list = format!(
        "# drag comment\r\n{}\r\n{}\r\n{}\r\n",
        Url::from_file_path(&local_file_1).unwrap(),
        Url::from_file_path(&local_file_2).unwrap(),
        Url::from_file_path(&local_file_3).unwrap(),
    )
    .into_bytes();

    let dnd_handle = h.host.start_host_dnd(
        vec![MIME_URI_LIST.to_string()],
        &[
            SmithayDndAction::Copy,
            SmithayDndAction::Move,
            SmithayDndAction::Ask,
        ],
        local_uri_list.clone(),
    );
    h.host.pointer_motion(&host_surface, 48.0, 52.0);
    h.pump_until(DEFAULT_TIMEOUT, "local->remote file DnD enter", |h| {
        h.app.state.dnd_events.iter().any(|ev| {
            matches!(
                ev,
                AppDndEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
            )
        })
    });
    let (enter_serial, enter_source_actions) = h
        .app
        .state
        .dnd_events
        .iter()
        .rev()
        .find_map(|ev| match ev {
            AppDndEvent::Enter {
                serial,
                source_actions,
                ..
            } => Some((*serial, *source_actions)),
            _ => None,
        })
        .expect("Local->remote DnD enter missing.");
    assert_eq!(
        enter_source_actions,
        ClientDndAction::Copy,
        "Local->remote file DnD must clamp advertised source_actions strictly to Copy.",
    );

    // Remote destination asks for Move|Copy preferring Move -> clamped strictly to Copy.
    h.app.accept_dnd_offer_with_preferred(
        enter_serial,
        MIME_URI_LIST,
        ClientDndAction::Copy | ClientDndAction::Move,
        ClientDndAction::Move,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "local->remote file DnD clamped strictly to Copy",
        |h| {
            dnd_handle.accepted_mime().as_deref() == Some(MIME_URI_LIST)
                && dnd_handle.chosen_action() == SmithayDndAction::Copy
                && h.app
                    .state
                    .dnd_events
                    .iter()
                    .any(|ev| matches!(ev, AppDndEvent::Action(ClientDndAction::Copy)))
        },
    );
    assert!(
        !h.app
            .state
            .dnd_events
            .iter()
            .any(|ev| matches!(ev, AppDndEvent::Action(ClientDndAction::Move))),
        "Remote destination must never observe Move action on file DnD.",
    );

    // C4: Pre-drop hover `receive("text/uri-list", fd)` (Chromium/Electron
    // `OnDragEnter` prefetch) stays pending with zero disclosure before drop
    // (stages nothing), then delivers the rewritten staged `file://` URIs
    // directly onto the held pipe once `dnd_drop()` occurs.
    let mut deferred_hover_reader = h.app.receive_dnd_offer(MIME_URI_LIST);
    for _ in 0..8 {
        h.pump_once();
        assert!(
            !deferred_hover_reader.poll(),
            "C4: pre-drop text/uri-list receive must stay pending until drop (zero premature EOF)."
        );
        assert!(
            deferred_hover_reader.data().is_empty(),
            "C4: pre-drop text/uri-list receive must disclose zero bytes before drop."
        );
    }
    assert!(
        !server_drops.exists(),
        "Pre-drop hover receive must stage nothing before explicit drop."
    );

    // Explicit drop -> fulfills the held pre-drop pipe with rewritten file:// URIs
    // inside 0700 staging dir with 0600 files.
    h.host.dnd_drop();
    h.pump_until(DEFAULT_TIMEOUT, "local->remote file DnD drop", |h| {
        dnd_handle.dropped()
            && h.app
                .state
                .dnd_events
                .iter()
                .any(|ev| matches!(ev, AppDndEvent::Drop))
    });
    let rewritten_bytes = h.read_pipe_to_end(
        &mut deferred_hover_reader,
        "remote app reads deferred hover URI list",
    );
    let ParsedUriList::Files(staged_remote_paths) =
        file_dnd::parse_uri_list_for_file_drop(FileDropMimeKind::UriList, &rewritten_bytes)
            .expect("Rewritten local->remote URI list must parse cleanly.")
    else {
        panic!("Expected staged file paths in rewritten local->remote URI list.");
    };
    assert_eq!(staged_remote_paths.len(), 3);
    let server_drop_dir = staged_remote_paths[0].parent().unwrap().to_path_buf();
    assert!(
        server_drop_dir.starts_with(&server_drops),
        "Staged remote files must reside inside server staging dir: {}",
        server_drop_dir.display(),
    );
    assert_eq!(
        fs::metadata(&server_drops).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert_eq!(
        fs::metadata(&server_drop_dir).unwrap().permissions().mode() & 0o777,
        0o700
    );
    for p in &staged_remote_paths {
        assert_eq!(fs::metadata(p).unwrap().permissions().mode() & 0o777, 0o600);
    }
    assert_eq!(
        staged_remote_paths[0].file_name().unwrap(),
        "quarterly report.bin"
    );
    assert_eq!(
        staged_remote_paths[1].file_name().unwrap(),
        "quarterly report (2).bin"
    );
    assert_eq!(staged_remote_paths[2].file_name().unwrap(), "empty.txt");
    assert_eq!(
        fs::read(&staged_remote_paths[0]).unwrap(),
        large_local_bytes
    );
    assert_eq!(
        fs::read(&staged_remote_paths[1]).unwrap(),
        small_local_bytes
    );
    assert_eq!(fs::read(&staged_remote_paths[2]).unwrap(), b"");
    assert_eq!(h.server.state().staged_file_drop_count(), 1);

    h.app.finish_dnd_offer();
    h.pump_until(DEFAULT_TIMEOUT, "local->remote file DnD finished", |_| {
        dnd_handle.finished()
    });

    // 2A2. C4: Pre-drop hover receive followed by `dnd_leave()` (no drop)
    //      closes the held pipe cleanly with 0-byte EOF and stages nothing new.
    h.app.state.dnd_events.clear();
    let leave_handle = h.host.start_host_dnd(
        vec![MIME_URI_LIST.to_string()],
        &[SmithayDndAction::Copy],
        local_uri_list,
    );
    h.host.pointer_motion(&host_surface, 55.0, 55.0);
    h.pump_until(DEFAULT_TIMEOUT, "C4 leave DnD enter", |h| {
        h.app
            .state
            .dnd_events
            .iter()
            .any(|ev| matches!(ev, AppDndEvent::Enter { .. }))
    });
    let mut leave_hover_reader = h.app.receive_dnd_offer(MIME_URI_LIST);
    for _ in 0..4 {
        h.pump_once();
        assert!(!leave_hover_reader.poll());
    }
    h.host.pointer_leave();
    let leave_bytes = h.read_pipe_to_end(&mut leave_hover_reader, "C4 hover leave closes pipe");
    assert!(
        leave_bytes.is_empty(),
        "C4: hover leave without drop must close deferred pipe with 0-byte EOF."
    );
    h.host.dnd_drop();
    h.pump_once();
    assert_eq!(h.server.state().staged_file_drop_count(), 1);
    drop(leave_handle);

    // 2A3. I19: Dropping a symlink to a regular file is refused via O_NOFOLLOW
    //      without leaking contents or staging anything new.
    let secret_target = h.temp_dir_path().join("symlink-secret.txt");
    fs::write(&secret_target, b"do-not-follow-symlink").unwrap();
    let symlink_src = h.temp_dir_path().join("evil-link.txt");
    std::os::unix::fs::symlink(&secret_target, &symlink_src).unwrap();
    let symlink_uri_list =
        format!("{}\r\n", Url::from_file_path(&symlink_src).unwrap()).into_bytes();
    h.app.state.dnd_events.clear();
    let symlink_handle = h.host.start_host_dnd(
        vec![MIME_URI_LIST.to_string()],
        &[SmithayDndAction::Copy],
        symlink_uri_list,
    );
    h.host.pointer_motion(&host_surface, 58.0, 58.0);
    h.pump_until(DEFAULT_TIMEOUT, "symlink DnD enter", |h| {
        h.app
            .state
            .dnd_events
            .iter()
            .any(|ev| matches!(ev, AppDndEvent::Enter { .. }))
    });
    let symlink_serial = h
        .app
        .state
        .dnd_events
        .iter()
        .find_map(|ev| match ev {
            AppDndEvent::Enter { serial, .. } => Some(*serial),
            _ => None,
        })
        .unwrap();
    h.app
        .accept_dnd_offer(symlink_serial, MIME_URI_LIST, ClientDndAction::Copy);
    h.pump_until(DEFAULT_TIMEOUT, "symlink DnD accepted", |_| {
        symlink_handle.accepted_mime().as_deref() == Some(MIME_URI_LIST)
            && symlink_handle.chosen_action() == SmithayDndAction::Copy
    });
    h.host.dnd_drop();
    h.pump_until(DEFAULT_TIMEOUT, "symlink DnD drop", |h| {
        symlink_handle.dropped()
            && h.app
                .state
                .dnd_events
                .iter()
                .any(|ev| matches!(ev, AppDndEvent::Drop))
    });
    let mut symlink_reader = h.app.receive_dnd_offer(MIME_URI_LIST);
    let symlink_bytes = h.read_pipe_to_end(&mut symlink_reader, "I19 symlink drag rejected");
    assert!(
        symlink_bytes.is_empty(),
        "I19: symlink drag must fail with empty EOF, got {} bytes.",
        symlink_bytes.len(),
    );
    assert_eq!(h.server.state().staged_file_drop_count(), 1);
    h.app.finish_dnd_offer();
    h.pump_until(DEFAULT_TIMEOUT, "symlink DnD finished", |_| {
        symlink_handle.finished()
    });

    // 2B. Safety: dropping a real `mkfifo` FIFO fails cleanly without blocking
    //     calloop and stages nothing new.
    let fifo_path = h.temp_dir_path().join("trap.fifo");
    mkfifo(&fifo_path, Mode::S_IRUSR | Mode::S_IWUSR).unwrap();
    let fifo_uri_list = format!("{}\r\n", Url::from_file_path(&fifo_path).unwrap()).into_bytes();
    h.app.state.dnd_events.clear();
    let fifo_handle = h.host.start_host_dnd(
        vec![MIME_URI_LIST.to_string()],
        &[SmithayDndAction::Copy],
        fifo_uri_list,
    );
    h.host.pointer_motion(&host_surface, 60.0, 60.0);
    h.pump_until(DEFAULT_TIMEOUT, "fifo DnD enter", |h| {
        h.app
            .state
            .dnd_events
            .iter()
            .any(|ev| matches!(ev, AppDndEvent::Enter { .. }))
    });
    let fifo_serial = h
        .app
        .state
        .dnd_events
        .iter()
        .find_map(|ev| match ev {
            AppDndEvent::Enter { serial, .. } => Some(*serial),
            _ => None,
        })
        .unwrap();
    h.app
        .accept_dnd_offer(fifo_serial, MIME_URI_LIST, ClientDndAction::Copy);
    h.pump_until(DEFAULT_TIMEOUT, "fifo DnD accepted", |_| {
        fifo_handle.accepted_mime().as_deref() == Some(MIME_URI_LIST)
            && fifo_handle.chosen_action() == SmithayDndAction::Copy
    });
    h.host.dnd_drop();
    h.pump_until(DEFAULT_TIMEOUT, "fifo DnD drop", |h| {
        fifo_handle.dropped()
            && h.app
                .state
                .dnd_events
                .iter()
                .any(|ev| matches!(ev, AppDndEvent::Drop))
    });
    let mut fifo_reader = h.app.receive_dnd_offer(MIME_URI_LIST);
    let fifo_received = h.read_pipe_to_end(&mut fifo_reader, "FIFO drop yields empty EOF");
    assert!(
        fifo_received.is_empty(),
        "FIFO drop must fail cleanly with empty EOF, got {} bytes.",
        fifo_received.len(),
    );
    assert_eq!(
        h.server.state().staged_file_drop_count(),
        1,
        "Rejected FIFO drop must not stage anything.",
    );
    h.app.finish_dnd_offer();
    h.pump_until(DEFAULT_TIMEOUT, "fifo DnD finished", |_| {
        fifo_handle.finished()
    });

    // 2C. Safety: non-file `https://example.com` `text/uri-list` drop passes through untouched.
    let https_uri_list = b"https://example.com/browser-tab?a=1\r\n".to_vec();
    h.app.state.dnd_events.clear();
    let https_handle = h.host.start_host_dnd(
        vec![MIME_URI_LIST.to_string()],
        &[SmithayDndAction::Copy],
        https_uri_list.clone(),
    );
    h.host.pointer_motion(&host_surface, 70.0, 70.0);
    h.pump_until(DEFAULT_TIMEOUT, "https DnD enter", |h| {
        h.app
            .state
            .dnd_events
            .iter()
            .any(|ev| matches!(ev, AppDndEvent::Enter { .. }))
    });
    let https_serial = h
        .app
        .state
        .dnd_events
        .iter()
        .find_map(|ev| match ev {
            AppDndEvent::Enter { serial, .. } => Some(*serial),
            _ => None,
        })
        .unwrap();
    h.app
        .accept_dnd_offer(https_serial, MIME_URI_LIST, ClientDndAction::Copy);
    h.pump_until(DEFAULT_TIMEOUT, "https DnD accepted", |_| {
        https_handle.accepted_mime().as_deref() == Some(MIME_URI_LIST)
            && https_handle.chosen_action() == SmithayDndAction::Copy
    });
    h.host.dnd_drop();
    h.pump_until(DEFAULT_TIMEOUT, "https DnD drop", |h| {
        https_handle.dropped()
            && h.app
                .state
                .dnd_events
                .iter()
                .any(|ev| matches!(ev, AppDndEvent::Drop))
    });
    let mut https_reader = h.app.receive_dnd_offer(MIME_URI_LIST);
    let https_received = h.read_pipe_to_end(&mut https_reader, "https URI list passthrough");
    assert_eq!(https_received, https_uri_list);
    assert_eq!(h.server.state().staged_file_drop_count(), 1);
    h.app.finish_dnd_offer();
    h.pump_until(DEFAULT_TIMEOUT, "https DnD finished", |_| {
        https_handle.finished()
    });

    // 2D. Safety: passive clipboard `text/uri-list` is NEVER intercepted or staged.
    h.host.keyboard_focus(Some(&host_surface));
    h.pump_until(DEFAULT_TIMEOUT, "keyboard focus for passive clipboard check", |h| {
        h.app
            .state
            .keyboard_events
            .iter()
            .any(|ev| matches!(ev, AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id))
    });
    let clip_uri_list = format!("{}\r\n", Url::from_file_path(&local_file_2).unwrap()).into_bytes();
    h.app.state.selection_offer = None;
    h.host
        .set_host_clipboard(vec![MIME_URI_LIST.to_string()], clip_uri_list.clone());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives passive clipboard text/uri-list offer",
        |h| {
            h.app
                .state
                .selection_offer
                .as_ref()
                .is_some_and(|offer| offer.mime_types.iter().any(|m| m == MIME_URI_LIST))
        },
    );
    let mut clip_reader = h.app.receive_selection_offer(MIME_URI_LIST);
    let clip_received = h.read_pipe_to_end(&mut clip_reader, "passive clipboard text/uri-list");
    assert_eq!(
        clip_received, clip_uri_list,
        "Passive clipboard text/uri-list must never be intercepted or rewritten.",
    );
    assert_eq!(h.server.state().staged_file_drop_count(), 1);

    // 2E. Remote -> Local: `x-special/gnome-copied-files` with `"cut"` header,
    //     > 128 KiB file, Move|Copy clamped to Copy on host WlDataSource + remote
    //     ActionSelected, pre-drop peek denied, and rewritten payload always `"copy\n"`.
    let (host_local_sock, local_client_sock) =
        UnixStream::pair().expect("Failed to create UnixStream pair for native local host app.");
    let _local_host_client = h.host.insert_client(host_local_sock);
    let mut local_app = RemoteApp::from_socket(local_client_sock, h.temp_dir_path().to_path_buf());
    let local_ready_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !local_app.state.is_basic_dnd_ready() {
        assert!(
            Instant::now() < local_ready_deadline,
            "Native local host app did not bind Wayland globals.",
        );
        h.pump_once();
        local_app.pump();
    }
    let local_toplevel =
        local_app.create_toplevel("Local Drop Target", "org.wprs.e2e.local_drop", None);
    let local_xdg_id = local_toplevel.xdg_surface.id();
    let local_cfg_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !local_app
        .state
        .toplevel_configures
        .iter()
        .any(|cfg| cfg.xdg_surface_id == local_xdg_id)
    {
        assert!(
            Instant::now() < local_cfg_deadline,
            "Native local host window did not receive initial xdg_surface.configure.",
        );
        h.pump_once();
        local_app.pump();
    }
    let local_cfg_serial = local_app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == local_xdg_id)
        .unwrap()
        .serial;
    local_toplevel.xdg_surface.ack_configure(local_cfg_serial);
    let local_buf = local_app.create_shm_buffer(
        160,
        120,
        wl_shm::Format::Argb8888,
        &make_pattern_frame(160, 120, 77),
    );
    local_toplevel
        .surface
        .attach(Some(&local_buf.wl_buffer), 0, 0);
    local_toplevel.surface.commit();
    local_app.flush();
    let local_map_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while h.host.toplevel_count() < 2 {
        assert!(
            Instant::now() < local_map_deadline,
            "Native local host window did not map on MockHost.",
        );
        h.pump_once();
        local_app.pump();
    }
    let local_host_surface = h.host.toplevel_surface(1);

    // Prepare remote source files (> 128 KiB multi-chunk + second file) and `"cut\n"` payload.
    let remote_src_dir = h.temp_dir_path().join("remote_src");
    fs::create_dir_all(&remote_src_dir).unwrap();
    fs::set_permissions(&remote_src_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let large_remote_bytes: Vec<u8> = (0..(140 * 1024))
        .map(|i| ((i * 19 + (i >> 6) + 5) & 0xFF) as u8)
        .collect();
    let small_remote_bytes = b"remote-second-file".to_vec();
    let remote_file_1 = remote_src_dir.join("remote data.bin");
    let remote_file_2 = remote_src_dir.join("notes.txt");
    fs::write(&remote_file_1, &large_remote_bytes).unwrap();
    fs::write(&remote_file_2, &small_remote_bytes).unwrap();

    let remote_gnome_cut_payload = format!(
        "cut\n{}\n{}",
        Url::from_file_path(&remote_file_1).unwrap(),
        Url::from_file_path(&remote_file_2).unwrap(),
    )
    .into_bytes();

    // Press BTN_LEFT on remote window to acquire a valid drag serial.
    let prev_btn_count = h.app.state.pointer_events.len();
    h.host.pointer_motion(&host_surface, 64.0, 64.0);
    h.host.pointer_button(BTN_LEFT, true);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app gets BTN_LEFT press for drag",
        |h| {
            h.app.state.pointer_events[prev_btn_count..]
                .iter()
                .any(|ev| {
                    matches!(
                        ev,
                        AppPointerEvent::Button {
                            button: BTN_LEFT,
                            pressed: true,
                            ..
                        }
                    )
                })
        },
    );
    let drag_serial = h.app.state.pointer_events[prev_btn_count..]
        .iter()
        .rev()
        .find_map(|ev| match ev {
            AppPointerEvent::Button {
                serial,
                button: BTN_LEFT,
                pressed: true,
            } => Some(*serial),
            _ => None,
        })
        .expect("Drag press serial missing.");

    let remote_source = h.app.create_dnd_source(
        &[MIME_GNOME_COPIED_FILES],
        ClientDndAction::Copy | ClientDndAction::Move,
        remote_gnome_cut_payload,
    );
    let remote_source_id = remote_source.id();
    h.app.start_drag(&remote_source, &toplevel, drag_serial);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives remote file drag start",
        |h| h.host.state.client_dnd_started_count == 1,
    );

    // Drag onto the native local host app window.
    h.host.pointer_motion(&local_host_surface, 30.0, 30.0);
    let enter_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !local_app
        .state
        .dnd_events
        .iter()
        .any(|ev| matches!(ev, AppDndEvent::Enter { .. }))
    {
        assert!(
            Instant::now() < enter_deadline,
            "Native local host app did not receive DnD enter.",
        );
        h.pump_once();
        local_app.pump();
    }
    let (local_enter_serial, local_source_actions) = local_app
        .state
        .dnd_events
        .iter()
        .find_map(|ev| match ev {
            AppDndEvent::Enter {
                serial,
                source_actions,
                ..
            } => Some((*serial, *source_actions)),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        local_source_actions,
        ClientDndAction::Copy,
        "Remote->local file drag must clamp host WlDataSource actions strictly to Copy.",
    );

    // Local host app requests Move|Copy preferring Move -> clamped strictly to Copy on both sides.
    local_app.accept_dnd_offer_with_preferred(
        local_enter_serial,
        MIME_GNOME_COPIED_FILES,
        ClientDndAction::Copy | ClientDndAction::Move,
        ClientDndAction::Move,
    );
    let action_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !(local_app
        .state
        .dnd_events
        .iter()
        .any(|ev| matches!(ev, AppDndEvent::Action(ClientDndAction::Copy)))
        && h.app
            .state
            .data_source_actions
            .iter()
            .any(|(id, act)| *id == remote_source_id && *act == ClientDndAction::Copy))
    {
        assert!(
            Instant::now() < action_deadline,
            "Remote->local file DnD Copy action was not delivered to both sides.",
        );
        h.pump_once();
        local_app.pump();
    }
    assert!(
        !h.app
            .state
            .data_source_actions
            .iter()
            .any(|(id, act)| *id == remote_source_id && *act == ClientDndAction::Move),
        "Remote file drag source must never observe Move action.",
    );

    // Pre-drop hover peek by local host app MUST return empty EOF and stage nothing on wprsc.
    let mut local_peek_reader = local_app.receive_dnd_offer(MIME_GNOME_COPIED_FILES);
    let peek_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !local_peek_reader.poll() {
        assert!(
            Instant::now() < peek_deadline,
            "Remote->local pre-drop hover peek timed out.",
        );
        h.pump_once();
        local_app.pump();
    }
    assert!(
        local_peek_reader.data().is_empty(),
        "Remote->local pre-drop hover peek must return empty EOF.",
    );
    assert!(
        !client_drops.exists(),
        "Remote->local pre-drop peek must not stage anything on wprsc.",
    );

    // Drop onto native local host app and read rewritten `"copy\nfile://..."` payload.
    h.host.dnd_drop();
    let drop_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !(h
        .app
        .state
        .data_source_drop_performed
        .contains(&remote_source_id)
        && local_app
            .state
            .dnd_events
            .iter()
            .any(|ev| matches!(ev, AppDndEvent::Drop)))
    {
        assert!(
            Instant::now() < drop_deadline,
            "Remote->local DnD drop was not delivered.",
        );
        h.pump_once();
        local_app.pump();
    }

    let mut local_drop_reader = local_app.receive_dnd_offer(MIME_GNOME_COPIED_FILES);
    let recv_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !local_drop_reader.poll() {
        assert!(
            Instant::now() < recv_deadline,
            "Timed out reading rewritten remote->local gnome-copied-files drop.",
        );
        h.pump_once();
        local_app.pump();
    }
    let rewritten_gnome = local_drop_reader.data();
    let rewritten_gnome_str =
        std::str::from_utf8(rewritten_gnome).expect("Rewritten gnome-copied-files must be UTF-8.");
    assert!(
        rewritten_gnome_str.starts_with("copy\n"),
        "Rewritten x-special/gnome-copied-files must ALWAYS start with \"copy\\n\" (never \"cut\"): {rewritten_gnome_str:?}",
    );
    assert!(!rewritten_gnome_str.starts_with("cut"));

    let ParsedUriList::Files(staged_local_paths) =
        file_dnd::parse_uri_list_for_file_drop(FileDropMimeKind::GnomeCopiedFiles, rewritten_gnome)
            .expect("Rewritten remote->local gnome-copied-files must parse cleanly.")
    else {
        panic!("Expected staged file paths in rewritten remote->local payload.");
    };
    assert_eq!(staged_local_paths.len(), 2);
    let client_drop_dir = staged_local_paths[0].parent().unwrap().to_path_buf();
    assert!(
        client_drop_dir.starts_with(&client_drops),
        "Staged local files must reside inside client staging dir: {}",
        client_drop_dir.display(),
    );
    assert_eq!(
        fs::metadata(&client_drops).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert_eq!(
        fs::metadata(&client_drop_dir).unwrap().permissions().mode() & 0o777,
        0o700
    );
    for p in &staged_local_paths {
        assert_eq!(fs::metadata(p).unwrap().permissions().mode() & 0o777, 0o600);
    }
    assert_eq!(
        fs::read(&staged_local_paths[0]).unwrap(),
        large_remote_bytes
    );
    assert_eq!(
        fs::read(&staged_local_paths[1]).unwrap(),
        small_remote_bytes
    );
    assert_eq!(h.client.as_ref().unwrap().state.staged_file_drop_count(), 1);

    local_app.finish_dnd_offer();
    let finish_deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !h.app.state.data_source_finished.contains(&remote_source_id) {
        assert!(
            Instant::now() < finish_deadline,
            "Remote drag source did not observe dnd_finished.",
        );
        h.pump_once();
        local_app.pump();
    }
    remote_source.destroy();
    h.app.flush();
    local_toplevel.destroy();
    local_app.flush();

    // 2F. Disconnect immediately cleans up staged drop dirs on BOTH wprsc and wprsd.
    assert!(server_drop_dir.exists());
    assert!(client_drop_dir.exists());
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsd observes disconnect and clears staged file drops",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && !h.server.state().has_session()
                && h.server.state().staged_file_drop_count() == 0
        },
    );
    assert!(
        !server_drop_dir.exists(),
        "Disconnect must immediately clean up wprsd staged drop dir.",
    );
    assert!(
        !client_drop_dir.exists(),
        "Disconnect must immediately clean up wprsc staged drop dir.",
    );
    assert_eq!(h.server.state().staged_file_drop_count(), 0);
}

fn send_control_while_pumping(
    h: &mut E2eHarness,
    sock_path: &Path,
    line: String,
) -> anyhow::Result<String> {
    let path = sock_path.to_path_buf();
    let handle = thread::spawn(move || control_server::send_request(&path, &line, DEFAULT_TIMEOUT));
    h.pump_until(DEFAULT_TIMEOUT, "control request completion", |_| {
        handle.is_finished()
    });
    handle.join().expect("control client thread panicked")
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_info_and_ctl_live_telemetry_and_compression_mode() {
    use wprs_protocol::args::XwaylandBackend;
    use wprs_protocol::control_server::BuildInfo;
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::WprscInfo;
    use wprs_protocol::control_server::WprsdControlRequest;
    use wprs_protocol::control_server::WprsdInfo;
    use wprs_protocol::serialization::Capabilities;
    use wprs_protocol::serialization::JpegSubsamp;

    // 1. `--build-info` works offline on both `wprsc` and `wprsd` with no Wayland
    //    display and a nonexistent config path, emitting clean JSON and matching schemas.
    let wprsc_build_out = Command::new(crate::harness::workspace_bin("wprsc"))
        .arg("--build-info")
        .env_remove("WAYLAND_DISPLAY")
        .env("XDG_CONFIG_HOME", "/nonexistent/wprs-e2e-config")
        .output()
        .expect("failed running wprsc --build-info");
    assert!(
        wprsc_build_out.status.success(),
        "wprsc --build-info failed: {}",
        String::from_utf8_lossy(&wprsc_build_out.stderr)
    );
    assert!(
        wprsc_build_out.stderr.is_empty(),
        "wprsc --build-info must not write stderr noise, got: {}",
        String::from_utf8_lossy(&wprsc_build_out.stderr)
    );
    let wprsc_build: BuildInfo = serde_json::from_slice(&wprsc_build_out.stdout)
        .expect("wprsc --build-info must emit valid BuildInfo JSON");

    let wprsd_build_out = Command::new(crate::harness::workspace_bin("wprsd"))
        .arg("--build-info")
        .env_remove("WAYLAND_DISPLAY")
        .env("XDG_CONFIG_HOME", "/nonexistent/wprs-e2e-config")
        .output()
        .expect("failed running wprsd --build-info");
    assert!(
        wprsd_build_out.status.success(),
        "wprsd --build-info failed: {}",
        String::from_utf8_lossy(&wprsd_build_out.stderr)
    );
    assert!(
        wprsd_build_out.stderr.is_empty(),
        "wprsd --build-info must not write stderr noise, got: {}",
        String::from_utf8_lossy(&wprsd_build_out.stderr)
    );
    let wprsd_build: BuildInfo = serde_json::from_slice(&wprsd_build_out.stdout)
        .expect("wprsd --build-info must emit valid BuildInfo JSON");
    assert_eq!(wprsc_build.version, env!("CARGO_PKG_VERSION"));
    assert_eq!(wprsd_build.version, env!("CARGO_PKG_VERSION"));
    assert_eq!(wprsc_build.schema_hash, wprsd_build.schema_hash);
    assert_eq!(
        wprsc_build.schema_hash,
        wprs_protocol::serialization::serialization_version()
    );
    assert_eq!(
        wprsc_build.simd_tier,
        speshka::filtering::detected_simd_tier()
    );

    // 2. Live E2E session with both control sockets active.
    let options = ClientOptions {
        compression_mode: CompressionMode::Lossless,
        tile_cache_l2: TileCacheConfig::DEFAULT,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::new("info-and-ctl", options);
    h.server
        .state_mut()
        .set_wayland_display("wprs-e2e-0".to_string());
    h.server
        .state_mut()
        .set_xwayland_backend(XwaylandBackend::XwaylandXdgShell);

    let wprsd_ctrl = h.temp_dir_path().join("wprsd-ctrl.sock");
    let _wprsd_ctrl_guard = h.server.start_control_socket(&wprsd_ctrl);
    let wprsc_ctrl = h.temp_dir_path().join("wprsc-ctrl.sock");
    let _wprsc_ctrl_guard = h
        .client
        .as_ref()
        .expect("client must be connected")
        .start_control_socket(&wprsc_ctrl);

    let (w, h_px) = (256usize, 256usize);
    let frame1 = make_pattern_frame(w, h_px, 5);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Info & Ctl Window",
        "org.wprs.e2e.info",
        None,
        w as i32,
        h_px as i32,
        &frame1,
    );
    let mut frame2 = frame1.clone();
    patch_ui_rect(
        &mut frame2,
        w,
        16,
        16,
        64,
        64,
        [0x11, 0x22, 0x33, 0xFF],
        [0xEE, 0xDD, 0xCC, 0xFF],
    );
    let _buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (16, 16, 64, 64),
        &frame2,
        2,
    );
    // Commit frame1 again to guarantee tile cache activity and FrameAck samples.
    let _buf3 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 0, w as i32, h_px as i32),
        &frame1,
        3,
    );
    // Wait until wprsd has received at least one FrameAck delivery sample.
    h.pump_until(DEFAULT_TIMEOUT, "wprsd records delivery sample", |h| {
        h.server.state().collect_info().link_estimator.samples >= 1
    });

    // 3. Typed JSON `{"cmd":"caps"}` on `wprsc-ctrl.sock`.
    let caps_payload = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Caps).unwrap(),
    )
    .expect("caps request must succeed");
    let caps: Option<Capabilities> = serde_json::from_str(&caps_payload).unwrap();
    assert!(caps.is_some());

    // 4. `WprscControlRequest::Info { include_server: true }` returns both live
    //    `WprscInfo` and live `WprsdInfo` over the wire with surface ID mapping,
    //    tile cache, shadow buffer, and link estimator telemetry.
    let info_payload = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: true,
        })
        .unwrap(),
    )
    .expect("wprsc info request must succeed");
    let client_info: WprscInfo = serde_json::from_str(&info_payload).unwrap();
    assert!(client_info.connected);
    assert!(!client_info.transport_closed);
    assert_eq!(client_info.compression_mode, CompressionMode::Lossless);
    assert!(client_info.tile_cache.enabled);
    assert!(client_info.tile_cache.l2_entries > 0);
    assert!(client_info.server_info_error.is_none());

    let mapped = client_info
        .surfaces
        .iter()
        .find(|s| s.role == "toplevel")
        .expect("live toplevel must appear in SurfaceIdMapping");
    assert_eq!(mapped.size, Some([w as i32, h_px as i32]));
    assert_eq!(mapped.buffer_kind, "compressed");
    assert!(mapped.host_object_id > 0);

    let server_info = client_info
        .server_info
        .as_ref()
        .expect("include_server=true must populate server_info");
    assert!(server_info.connected);
    assert_eq!(server_info.wayland_display.as_deref(), Some("wprs-e2e-0"));
    assert_eq!(server_info.xwayland_backend, "xwayland-xdg-shell");
    assert_eq!(server_info.compression_mode, CompressionMode::Lossless);
    assert_eq!(server_info.build.schema_hash, client_info.build.schema_hash);
    assert!(server_info.surface_count >= 1);
    assert_eq!(server_info.shadow_buffers.raw_surfaces, 1);
    assert_eq!(server_info.shadow_buffers.raw_bytes, w * h_px * 4);
    assert!(server_info.tile_cache.enabled);
    assert!(server_info.tile_cache.entries > 0);
    assert!(server_info.tile_cache.puts > 0);
    assert!(server_info.link_estimator.samples >= 1);
    assert!(server_info.link_estimator.min_rtt_ms.is_some());
    assert!(server_info.link_estimator.ewma_rtt_ms.is_some());

    // 5. `WprscControlRequest::SetCompressionMode` switches compression mode live
    //    on both `wprsc` and `wprsd`, observable via direct `WprsdControlRequest::Info`.
    #[derive(serde::Deserialize)]
    struct ModeDe(
        #[serde(with = "wprs_protocol::serialization::framing::serde_compression_mode")]
        CompressionMode,
    );
    let hybrid = CompressionMode::Hybrid {
        quality: wprs_protocol::args::JpegQuality::new(80).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    let set_reply = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetCompressionMode {
            mode: hybrid,
            adaptive_hybrid: Some(false),
        })
        .unwrap(),
    )
    .expect("set_compression_mode to hybrid must succeed");
    assert_eq!(
        serde_json::from_str::<ModeDe>(&set_reply).unwrap().0,
        hybrid
    );
    h.pump_until(DEFAULT_TIMEOUT, "wprsd applies hybrid fixed mode", |h| {
        h.server.state().compression_mode == hybrid
            && !h.server.state().collect_info().adaptive_hybrid_enabled
    });

    let direct_server_payload = send_control_while_pumping(
        &mut h,
        &wprsd_ctrl,
        serde_json::to_string(&WprsdControlRequest::Info).unwrap(),
    )
    .expect("direct wprsd info request must succeed");
    let direct_server: WprsdInfo = serde_json::from_str(&direct_server_payload).unwrap();
    assert_eq!(direct_server.compression_mode, hybrid);
    assert_eq!(direct_server.effective_compression_mode, hybrid);
    assert!(!direct_server.adaptive_hybrid_enabled);
    assert_eq!(direct_server.adaptive_tier, None);

    // Re-enable adaptive hybrid live and confirm on wprsd.
    let adaptive_reply = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetCompressionMode {
            mode: hybrid,
            adaptive_hybrid: Some(true),
        })
        .unwrap(),
    )
    .expect("set_compression_mode to adaptive hybrid must succeed");
    assert_eq!(
        serde_json::from_str::<ModeDe>(&adaptive_reply).unwrap().0,
        hybrid
    );
    h.pump_until(DEFAULT_TIMEOUT, "wprsd applies adaptive hybrid mode", |h| {
        h.server.state().collect_info().adaptive_hybrid_enabled
    });
    let adaptive_server: WprsdInfo = serde_json::from_str(
        &send_control_while_pumping(
            &mut h,
            &wprsd_ctrl,
            serde_json::to_string(&WprsdControlRequest::Info).unwrap(),
        )
        .expect("direct wprsd info request must succeed"),
    )
    .unwrap();
    assert!(adaptive_server.adaptive_hybrid_enabled);
    assert_eq!(adaptive_server.adaptive_tier, Some(0));

    // Switch back to Lossless live and confirm on wprsd.
    let reset_reply = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetCompressionMode {
            mode: CompressionMode::Lossless,
            adaptive_hybrid: None,
        })
        .unwrap(),
    )
    .expect("set_compression_mode back to lossless must succeed");
    assert_eq!(
        serde_json::from_str::<ModeDe>(&reset_reply).unwrap().0,
        CompressionMode::Lossless
    );
    h.pump_until(DEFAULT_TIMEOUT, "wprsd applies lossless mode", |h| {
        h.server.state().compression_mode == CompressionMode::Lossless
    });

    toplevel.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down info-and-ctl window",
        |h| h.host.toplevel_count() == 0,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_dynamic_log_level_reload_over_control_sockets_and_wire() {
    use std::io;
    use std::io::Write;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::PoisonError;

    use tracing::Dispatch;
    use tracing::Level;
    use tracing_subscriber::fmt::MakeWriter;
    use wprs_protocol::control_server::LogLevels;
    use wprs_protocol::control_server::LogScope;
    use wprs_protocol::control_server::SetLogLevelResponse;
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::WprscInfo;
    use wprs_protocol::control_server::WprsdControlRequest;
    use wprs_protocol::control_server::WprsdInfo;
    use wprs_protocol::serialization::LogTarget;
    use wprs_protocol::utils::LogReloader;
    use wprs_protocol::utils::build_reloadable_tracing_subscriber;

    #[derive(Clone, Default)]
    struct CaptureBuf(Arc<Mutex<Vec<u8>>>);

    impl CaptureBuf {
        fn text(&self) -> String {
            let guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            String::from_utf8(guard.clone()).expect("captured log bytes must be UTF-8")
        }
    }

    impl Write for CaptureBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl<'a> MakeWriter<'a> for CaptureBuf {
        type Writer = Self;

        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    let client_stderr = CaptureBuf::default();
    let client_file = CaptureBuf::default();
    let (client_sub, client_file_writer, client_ctrl) = build_reloadable_tracing_subscriber(
        client_stderr.clone(),
        Level::INFO,
        Some((client_file.clone(), Level::WARN)),
    );
    let client_file_writer = client_file_writer.expect("client file writer must exist");
    let client_dispatch = Dispatch::new(client_sub);

    let server_stderr = CaptureBuf::default();
    let (server_sub, _, server_ctrl) = build_reloadable_tracing_subscriber(
        server_stderr.clone(),
        Level::INFO,
        None::<(Vec<u8>, Level)>,
    );
    let server_dispatch = Dispatch::new(server_sub);

    let mut h = E2eHarness::new("dynamic-log-level", ClientOptions::default());
    h.server
        .state_mut()
        .set_log_reloader(LogReloader::from_controller(server_ctrl));
    h.client
        .as_mut()
        .expect("client must be connected")
        .state
        .set_log_reloader(LogReloader::from_controller(client_ctrl));

    let wprsd_ctrl = h.temp_dir_path().join("wprsd-ctrl.sock");
    let _wprsd_ctrl_guard = h.server.start_control_socket(&wprsd_ctrl);
    let wprsc_ctrl = h.temp_dir_path().join("wprsc-ctrl.sock");
    let _wprsc_ctrl_guard = h
        .client
        .as_ref()
        .expect("client must be connected")
        .start_control_socket(&wprsc_ctrl);

    // 1. Initial `WprscInfo { include_server: true }` exposes live `log_levels`
    //    for both daemons, and initial `INFO` suppresses `debug!`/`trace!`.
    let initial_info_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: true,
        })
        .unwrap(),
    )
    .expect("initial info request must succeed");
    let initial_info: WprscInfo = serde_json::from_str(&initial_info_json).unwrap();
    assert_eq!(
        initial_info.log_levels,
        Some(LogLevels {
            stderr: "info".to_string(),
            file: Some("warn".to_string()),
        })
    );
    assert_eq!(
        initial_info
            .server_info
            .as_ref()
            .expect("server_info present")
            .log_levels,
        Some(LogLevels {
            stderr: "info".to_string(),
            file: None,
        })
    );

    tracing::dispatcher::with_default(&client_dispatch, || {
        tracing::debug!("e2e-cli-before-debug");
    });
    tracing::dispatcher::with_default(&server_dispatch, || {
        tracing::debug!("e2e-srv-before-debug");
    });
    assert!(!client_stderr.text().contains("e2e-cli-before-debug"));
    assert!(!server_stderr.text().contains("e2e-srv-before-debug"));

    // 2. `scope=client`, `target=stderr` updates only client stderr.
    let cli_resp_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetLogLevel {
            filter: "debug".to_string(),
            target: LogTarget::Stderr,
            scope: LogScope::Client,
        })
        .unwrap(),
    )
    .expect("client-only SetLogLevel must succeed");
    let cli_resp: SetLogLevelResponse = serde_json::from_str(&cli_resp_json).unwrap();
    assert_eq!(
        cli_resp,
        SetLogLevelResponse {
            client: Some(LogLevels {
                stderr: "debug".to_string(),
                file: Some("warn".to_string()),
            }),
            server: None,
        }
    );
    tracing::dispatcher::with_default(&client_dispatch, || {
        tracing::debug!("e2e-cli-after-debug");
    });
    tracing::dispatcher::with_default(&server_dispatch, || {
        tracing::debug!("e2e-srv-still-info");
    });
    assert!(client_stderr.text().contains("e2e-cli-after-debug"));
    assert!(!server_stderr.text().contains("e2e-srv-still-info"));

    // 3. `scope=server` with module-scoped directive updates only `wprsd` over the wire.
    let srv_resp_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetLogLevel {
            filter: "warn,wprs::e2e_log_target=trace".to_string(),
            target: LogTarget::All,
            scope: LogScope::Server,
        })
        .unwrap(),
    )
    .expect("server-only SetLogLevel must succeed");
    let srv_resp: SetLogLevelResponse = serde_json::from_str(&srv_resp_json).unwrap();
    assert_eq!(
        srv_resp,
        SetLogLevelResponse {
            client: None,
            server: Some(LogLevels {
                stderr: "warn,wprs::e2e_log_target=trace".to_string(),
                file: None,
            }),
        }
    );
    tracing::dispatcher::with_default(&server_dispatch, || {
        tracing::info!("e2e-srv-info-suppressed");
        tracing::trace!(target: "wprs::e2e_log_target", "e2e-srv-scoped-trace-ok");
    });
    assert!(!server_stderr.text().contains("e2e-srv-info-suppressed"));
    assert!(server_stderr.text().contains("e2e-srv-scoped-trace-ok"));

    // 4. `scope=both`, `target=all` updates both daemons and reflects in `Info`.
    let both_resp_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetLogLevel {
            filter: "info,wprsd::server=debug".to_string(),
            target: LogTarget::All,
            scope: LogScope::Both,
        })
        .unwrap(),
    )
    .expect("both-scope SetLogLevel must succeed");
    let both_resp: SetLogLevelResponse = serde_json::from_str(&both_resp_json).unwrap();
    assert_eq!(
        both_resp,
        SetLogLevelResponse {
            client: Some(LogLevels {
                stderr: "info,wprsd::server=debug".to_string(),
                file: Some("info,wprsd::server=debug".to_string()),
            }),
            server: Some(LogLevels {
                stderr: "info,wprsd::server=debug".to_string(),
                file: None,
            }),
        }
    );

    // 5. `scope=both`, `target=file` fails atomically when `wprsd` has no `--log-file`,
    //    leaving `wprsc`'s file filter untouched; `scope=client`, `target=file` succeeds.
    let both_file_err = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetLogLevel {
            filter: "trace".to_string(),
            target: LogTarget::File,
            scope: LogScope::Both,
        })
        .unwrap(),
    )
    .expect_err("scope=both target=file must fail when wprsd has no --log-file");
    assert!(
        both_file_err.to_string().contains("--log-file"),
        "got: {both_file_err}"
    );
    assert_eq!(
        h.client
            .as_ref()
            .unwrap()
            .state
            .current_log_levels()
            .unwrap()
            .file
            .as_deref(),
        Some("info,wprsd::server=debug"),
    );

    let cli_file_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetLogLevel {
            filter: "trace".to_string(),
            target: LogTarget::File,
            scope: LogScope::Client,
        })
        .unwrap(),
    )
    .expect("scope=client target=file must succeed");
    let cli_file_resp: SetLogLevelResponse = serde_json::from_str(&cli_file_json).unwrap();
    assert_eq!(
        cli_file_resp.client.as_ref().unwrap().file.as_deref(),
        Some("trace")
    );
    tracing::dispatcher::with_default(&client_dispatch, || {
        tracing::trace!("e2e-cli-file-only-trace");
    });
    client_file_writer
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .flush()
        .unwrap();
    assert!(!client_stderr.text().contains("e2e-cli-file-only-trace"));
    assert!(client_file.text().contains("e2e-cli-file-only-trace"));

    // 6. Direct `WprsdControlRequest::SetLogLevel` on `wprsd-ctrl.sock` works
    //    and reflects in direct `WprsdControlRequest::Info`.
    let direct_set_json = send_control_while_pumping(
        &mut h,
        &wprsd_ctrl,
        serde_json::to_string(&WprsdControlRequest::SetLogLevel {
            filter: "error".to_string(),
            target: LogTarget::Stderr,
        })
        .unwrap(),
    )
    .expect("direct wprsd SetLogLevel must succeed");
    assert_eq!(
        serde_json::from_str::<LogLevels>(&direct_set_json).unwrap(),
        LogLevels {
            stderr: "error".to_string(),
            file: None,
        }
    );
    let direct_info_json = send_control_while_pumping(
        &mut h,
        &wprsd_ctrl,
        serde_json::to_string(&WprsdControlRequest::Info).unwrap(),
    )
    .expect("direct wprsd Info must succeed");
    let direct_info: WprsdInfo = serde_json::from_str(&direct_info_json).unwrap();
    assert_eq!(
        direct_info.log_levels,
        Some(LogLevels {
            stderr: "error".to_string(),
            file: None,
        })
    );

    // 7. After `wprsd` stops, `scope=server` and `scope=both` fail fast without
    //    mutating `wprsc`, while `scope=client` still succeeds.
    h.server.stop();
    h.pump_until(DEFAULT_TIMEOUT, "wprsc observes transport close", |h| {
        h.client
            .as_ref()
            .is_some_and(|c| c.state.is_transport_closed())
    });

    let disc_srv_err = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetLogLevel {
            filter: "debug".to_string(),
            target: LogTarget::All,
            scope: LogScope::Server,
        })
        .unwrap(),
    )
    .expect_err("scope=server must fail fast when disconnected");
    assert!(
        disc_srv_err.to_string().contains("Not connected"),
        "got: {disc_srv_err}"
    );

    let disc_both_err = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetLogLevel {
            filter: "error".to_string(),
            target: LogTarget::Stderr,
            scope: LogScope::Both,
        })
        .unwrap(),
    )
    .expect_err("scope=both must fail fast when disconnected");
    assert!(
        disc_both_err.to_string().contains("Not connected"),
        "got: {disc_both_err}"
    );
    assert_eq!(
        h.client
            .as_ref()
            .unwrap()
            .state
            .current_log_levels()
            .unwrap()
            .stderr,
        "info,wprsd::server=debug",
    );

    let disc_cli_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetLogLevel {
            filter: "warn".to_string(),
            target: LogTarget::Stderr,
            scope: LogScope::Client,
        })
        .unwrap(),
    )
    .expect("scope=client must still succeed when disconnected");
    let disc_cli_resp: SetLogLevelResponse = serde_json::from_str(&disc_cli_json).unwrap();
    assert_eq!(disc_cli_resp.client.unwrap().stderr, "warn");
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_debug_overlay_heatmap_live_toggle_and_cursor_exemption() {
    use wprs_protocol::control_server::DebugOverlayAction;
    use wprs_protocol::control_server::SetDebugOverlayResponse;
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::WprscInfo;

    let options = ClientOptions {
        compression_mode: CompressionMode::hybrid_default(),
        tile_cache_l2: TileCacheConfig::DEFAULT,
        debug_overlay: false,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::new("debug-overlay", options);
    let wprsc_ctrl = h.temp_dir_path().join("wprsc-ctrl.sock");
    let _wprsc_ctrl_guard = h
        .client
        .as_ref()
        .expect("client must be connected")
        .start_control_socket(&wprsc_ctrl);

    let (w, h_px) = (512usize, 512usize);
    let pixel_at = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
        let off = (y * w + x) * 4;
        [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
    };
    let fill_solid_tile = |buf: &mut [u8], x0: usize, y0: usize, bgra: [u8; 4]| {
        for y in y0..y0 + 256 {
            for x in x0..x0 + 256 {
                let off = (y * w + x) * 4;
                buf[off..off + 4].copy_from_slice(&bgra);
            }
        }
    };
    let fill_palette_tile = |buf: &mut [u8], x0: usize, y0: usize, bg: [u8; 4], fg: [u8; 4]| {
        for y in y0..y0 + 256 {
            for x in x0..x0 + 256 {
                let is_fg = (y % 16 == 4 || y % 16 == 5) && ((x / 8) % 2 == 0);
                let px = if is_fg { fg } else { bg };
                let off = (y * w + x) * 4;
                buf[off..off + 4].copy_from_slice(&px);
            }
        }
    };
    let fill_photo_tile = |buf: &mut [u8], x0: usize, y0: usize, seed: usize| {
        for y in 0..256 {
            for x in 0..256 {
                // Smooth low-gradient continuous-tone photo so Hybrid chooses JPEG
                // while Lossless chooses AosZstd (> 256 unique colors).
                let v_b = (60 + ((x * 2 + y + seed * 17) % 140)) as u8;
                let v_g = (70 + ((x + y * 2 + seed * 29) % 130)) as u8;
                let v_r = (65 + (((x + y) * 3 / 2 + seed * 41) % 135)) as u8;
                let off = ((y0 + y) * w + (x0 + x)) * 4;
                buf[off..off + 4].copy_from_slice(&[v_b, v_g, v_r, 0xFF]);
            }
        }
    };

    // Frame 1 (debug_overlay = false):
    // - (0, 0): Solid gray [128, 128, 128, 0xFF]
    // - (256, 0): 2-color Palette UI
    // - (0, 256): Continuous-tone photo (JPEG in Hybrid, cached in L2)
    // - (256, 256): Continuous-tone photo (cached in L2)
    let mut frame1 = vec![0u8; w * h_px * 4];
    let neutral_gray = [128u8, 128, 128, 0xFF];
    fill_solid_tile(&mut frame1, 0, 0, neutral_gray);
    fill_palette_tile(
        &mut frame1,
        256,
        0,
        [128, 128, 128, 0xFF],
        [140, 140, 140, 0xFF],
    );
    fill_photo_tile(&mut frame1, 0, 256, 1);
    fill_photo_tile(&mut frame1, 256, 256, 2);

    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Debug Overlay E2E",
        "org.wprs.e2e.debug-overlay",
        Some(ClientDecoMode::ServerSide),
        w as i32,
        h_px as i32,
        &frame1,
    );

    let info_off_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: false,
        })
        .unwrap(),
    )
    .expect("initial info must succeed");
    let info_off: WprscInfo = serde_json::from_str(&info_off_json).unwrap();
    assert!(!info_off.debug_overlay);

    let snap1 = h.host.toplevel_buffer(0).expect("Host frame 1 missing.");
    assert_eq!(pixel_at(&snap1.pixels, 128, 128), neutral_gray);
    assert_eq!(snap1.commit_count, 1);

    // Live toggle ON while the toplevel is idle: host immediately receives a
    // repainted frame with dimmed unchanged pixels.
    let on_reply_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetDebugOverlay {
            action: DebugOverlayAction::On,
        })
        .unwrap(),
    )
    .expect("SetDebugOverlay On must succeed");
    assert_eq!(
        serde_json::from_str::<SetDebugOverlayResponse>(&on_reply_json).unwrap(),
        SetDebugOverlayResponse { enabled: true }
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "idle toplevel repaints on overlay ON",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|snap| snap.commit_count >= 2)
        },
    );
    let idle_on_snap = h.host.toplevel_buffer(0).unwrap();
    let dimmed_gray = pixel_at(&idle_on_snap.pixels, 128, 128);
    assert!(
        dimmed_gray[0] < neutral_gray[0]
            && dimmed_gray[1] < neutral_gray[1]
            && dimmed_gray[2] < neutral_gray[2]
            && dimmed_gray[3] == 0xFF,
        "idle toggle ON must dim static pixels: got {dimmed_gray:?}",
    );

    let info_on_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: false,
        })
        .unwrap(),
    )
    .expect("info with overlay ON must succeed");
    assert!(
        serde_json::from_str::<WprscInfo>(&info_on_json)
            .unwrap()
            .debug_overlay
    );

    // Frame 2 (Hybrid + overlay ON):
    // - (0, 0) stays unchanged -> dimmed ONCE (exact same dimmed_gray, never compounded)
    // - (256, 0) changes to Solid [120, 120, 120, 0xFF] -> Solid cyan/teal tint + 1-px border
    // - (0, 256) changes to Palette UI -> Palette green tint
    // - (256, 256) changes to fresh smooth photo -> Jpeg warm orange/amber tint
    let mut frame2 = frame1.clone();
    fill_solid_tile(&mut frame2, 256, 0, [120, 120, 120, 0xFF]);
    fill_palette_tile(
        &mut frame2,
        0,
        256,
        [120, 120, 120, 0xFF],
        [160, 160, 160, 0xFF],
    );
    fill_photo_tile(&mut frame2, 256, 256, 9);
    let _buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 0, w as i32, h_px as i32),
        &frame2,
        3,
    );
    let snap2 = h.host.toplevel_buffer(0).unwrap();
    assert_eq!(
        pixel_at(&snap2.pixels, 128, 128),
        dimmed_gray,
        "unchanged pixels must not compound dimming across frames",
    );
    let solid_interior = pixel_at(&snap2.pixels, 256 + 64, 64);
    let solid_border = pixel_at(&snap2.pixels, 256, 0);
    assert!(
        solid_interior[0] > solid_interior[2] && solid_interior[1] > solid_interior[2],
        "Solid tile must receive cyan/teal tint: got {solid_interior:?}",
    );
    assert!(
        solid_border[0] > solid_interior[0] && solid_border[2] < solid_interior[2],
        "Solid tile 1-px border must have higher opacity than fill: border={solid_border:?} fill={solid_interior:?}",
    );
    let pal_interior = pixel_at(&snap2.pixels, 64, 256 + 64);
    assert!(
        pal_interior[1] > pal_interior[0] && pal_interior[1] > pal_interior[2],
        "Palette tile must receive green tint: got {pal_interior:?}",
    );
    // Average across the JPEG tile interior to verify warm orange/amber shift (R > B).
    let (mut jpeg_r, mut jpeg_b) = (0u64, 0u64);
    let (mut clean_r, mut clean_b) = (0u64, 0u64);
    for y in 256 + 16..512 - 16 {
        for x in 256 + 16..512 - 16 {
            let obs = pixel_at(&snap2.pixels, x, y);
            let cln = pixel_at(&frame2, x, y);
            jpeg_r += u64::from(obs[2]);
            jpeg_b += u64::from(obs[0]);
            clean_r += u64::from(cln[2]);
            clean_b += u64::from(cln[0]);
        }
    }
    let obs_rb_delta = jpeg_r as i64 - jpeg_b as i64;
    let clean_rb_delta = clean_r as i64 - clean_b as i64;
    assert!(
        obs_rb_delta > clean_rb_delta + 1_000_000,
        "Jpeg tile must shift strongly toward orange/amber (R > B): obs_delta={obs_rb_delta}, clean_delta={clean_rb_delta}",
    );

    // Switch live to Lossless mode so Frame 3 exercises both `AosZstd` (blue tint)
    // and `CacheHit` (yellow/gold tint on cached tile from Frame 1).
    let _ = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetCompressionMode {
            mode: CompressionMode::Lossless,
            adaptive_hybrid: None,
        })
        .unwrap(),
    )
    .expect("SetCompressionMode Lossless must succeed");
    h.pump_until(DEFAULT_TIMEOUT, "wprsd switches to Lossless", |h| {
        h.server.state().compression_mode == CompressionMode::Lossless
    });

    // Frame 3 (Lossless):
    // - (0, 256) gets a brand-new high-color tile -> Lossless `AosZstd` (blue tint: B > R)
    //   and admits it into the lossless L2 tile cache.
    let mut frame3 = frame2.clone();
    fill_photo_tile(&mut frame3, 0, 256, 23);
    let _buf3 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 0, w as i32, h_px as i32),
        &frame3,
        4,
    );
    let snap3 = h.host.toplevel_buffer(0).unwrap();
    let (mut aos_b, mut aos_r, mut aos_clean_b, mut aos_clean_r) = (0u64, 0u64, 0u64, 0u64);
    for y in 256 + 16..512 - 16 {
        for x in 16..256 - 16 {
            let obs = pixel_at(&snap3.pixels, x, y);
            let cln = pixel_at(&frame3, x, y);
            aos_b += u64::from(obs[0]);
            aos_r += u64::from(obs[2]);
            aos_clean_b += u64::from(cln[0]);
            aos_clean_r += u64::from(cln[2]);
        }
    }
    assert!(
        (aos_b as i64 - aos_r as i64) > (aos_clean_b as i64 - aos_clean_r as i64) + 1_000_000,
        "AosZstd tile must shift strongly toward blue",
    );

    // Frame 4 changes `(0, 256)` to a different high-color tile, then Frame 5
    // reverts `(0, 256)` back to seed 23 so `wprsd` emits `CacheHit`
    // (yellow/gold tint: R,G > B).
    let mut frame4_alt = frame3.clone();
    fill_photo_tile(&mut frame4_alt, 0, 256, 31);
    let _buf4_alt = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 256, 256, 256),
        &frame4_alt,
        5,
    );
    let _buf5_hit = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 256, 256, 256),
        &frame3,
        6,
    );
    let snap5_hit = h.host.toplevel_buffer(0).unwrap();
    let (mut hit_r, mut hit_b, mut hit_clean_r, mut hit_clean_b) = (0u64, 0u64, 0u64, 0u64);
    for y in 256 + 16..512 - 16 {
        for x in 16..256 - 16 {
            let obs = pixel_at(&snap5_hit.pixels, x, y);
            let cln = pixel_at(&frame3, x, y);
            hit_r += u64::from(obs[2]);
            hit_b += u64::from(obs[0]);
            hit_clean_r += u64::from(cln[2]);
            hit_clean_b += u64::from(cln[0]);
        }
    }
    assert!(
        (hit_r as i64 - hit_b as i64) > (hit_clean_r as i64 - hit_clean_b as i64) + 1_000_000,
        "CacheHit tile must shift strongly toward yellow/gold",
    );

    // Frame 6: rich frame followed by Frame 7 vertical scroll by 48 px to verify
    // CopyRect destination keeps un-dimmed interior pixels.
    let frame6_base = make_mixed_frame(w, h_px, 256, 11);
    let _buf6_base = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 0, w as i32, h_px as i32),
        &frame6_base,
        7,
    );
    let scroll_dy = 48usize;
    let exposed = make_mixed_frame(w, scroll_dy, 256, 91);
    let frame7_scroll = scroll_frame_up(&frame6_base, &exposed, w, h_px, scroll_dy);
    let _buf7_scroll = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 0, w as i32, h_px as i32),
        &frame7_scroll,
        8,
    );
    let snap7_scroll = h.host.toplevel_buffer(0).unwrap();
    // Inside the scrolled CopyRect interior (away from the 2-px aqua border and
    // newly exposed bottom strip), clean pixels remain un-dimmed.
    assert_eq!(
        pixel_at(&snap7_scroll.pixels, 128, 128),
        pixel_at(&frame7_scroll, 128, 128),
        "CopyRect interior must remain un-dimmed",
    );

    // Custom cursor surface committed while debug_overlay == true must remain
    // bit-exact clean (never tinted).
    let host_surface = h.host.state.toplevels[0].wl_surface().clone();
    h.host.clear_cursor_events();
    h.host.pointer_motion(&host_surface, 40.0, 40.0);
    h.pump_until(DEFAULT_TIMEOUT, "app receives pointer enter", |h| {
        h.app.last_pointer_enter_serial().is_some()
    });
    let enter_serial = h
        .app
        .last_pointer_enter_serial()
        .expect("Missing remote app pointer enter serial.");
    let cursor_surface = h.app.create_surface();
    let cursor_pixels = make_pattern_frame(16, 16, 42);
    let cursor_buf = h
        .app
        .create_shm_buffer(16, 16, wl_shm::Format::Argb8888, &cursor_pixels);
    cursor_surface.attach(Some(&cursor_buf.wl_buffer), 0, 0);
    cursor_surface.damage_buffer(0, 0, 16, 16);
    cursor_surface.commit();
    h.app
        .set_cursor_surface(enter_serial, Some(&cursor_surface), 1, 2);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives custom cursor surface",
        |h| {
            h.host
                .cursor_events()
                .iter()
                .any(|ev| matches!(ev, HostCursorEvent::Surface { .. }))
        },
    );
    let HostCursorEvent::Surface {
        surface_id: cursor_host_id,
        ..
    } = h.host.cursor_events().last().unwrap().clone()
    else {
        unreachable!();
    };
    h.pump_until(
        DEFAULT_TIMEOUT,
        "custom cursor pixels remain clean without overlay",
        |h| {
            h.host
                .surface_record(&cursor_host_id)
                .and_then(|rec| rec.buffer.as_ref())
                .is_some_and(|buf| buf.pixels == cursor_pixels)
        },
    );

    // Live toggle OFF via `Toggle` while the toplevel is completely idle: host
    // immediately repaints bit-exact clean `frame7_scroll`.
    let off_reply_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetDebugOverlay {
            action: DebugOverlayAction::Toggle,
        })
        .unwrap(),
    )
    .expect("SetDebugOverlay Toggle (to Off) must succeed");
    assert_eq!(
        serde_json::from_str::<SetDebugOverlayResponse>(&off_reply_json).unwrap(),
        SetDebugOverlayResponse { enabled: false }
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "idle toplevel restores clean pixels on overlay OFF",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|snap| snap.commit_count >= 9)
        },
    );
    assert_eq!(
        h.host.toplevel_buffer(0).unwrap().pixels,
        frame7_scroll,
        "toggle OFF must restore bit-exact clean pixels on idle window",
    );

    // Subsequent incremental frame while overlay is OFF must also stay bit-exact
    // clean with zero stale overlay artifacts from any prior swapchain back buffer.
    let mut frame8 = frame7_scroll.clone();
    patch_ui_rect(
        &mut frame8,
        w,
        40,
        40,
        96,
        64,
        [0x22, 0xCC, 0x44, 0xFF],
        [0xEE, 0xEE, 0xEE, 0xFF],
    );
    let _buf8 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (40, 40, 96, 64),
        &frame8,
        10,
    );
    assert_eq!(
        h.host.toplevel_buffer(0).unwrap().pixels,
        frame8,
        "post-toggle-OFF incremental frame must be bit-exact clean",
    );

    toplevel.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host tears down debug-overlay window",
        |h| h.host.toplevel_count() == 0,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wire_recorder_startup_live_toggle_and_offline_replay() {
    use std::fs;
    use std::fs::File;
    use std::io::BufReader;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    use wprs_protocol::control_server::WireRecordStatus;
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::WprscInfo;
    use wprs_protocol::wire_trace::WireTraceReader;
    use wprs_replay::ReencodeConfig;
    use wprs_replay::ReplayConfig;
    use wprs_replay::WireTraceReplayer;

    static NEXT_TRACE_ID: AtomicU64 = AtomicU64::new(1);
    let trace_id = NEXT_TRACE_ID.fetch_add(1, Ordering::Relaxed);
    let startup_trace = std::env::temp_dir().join(format!(
        "wprs_e2e_startup_rec_{}_{trace_id}.wprst",
        std::process::id(),
    ));
    let _ = fs::remove_file(&startup_trace);

    let options = ClientOptions {
        compression_mode: CompressionMode::Lossless,
        tile_cache_l2: TileCacheConfig::DEFAULT,
        record_wire: Some(startup_trace.clone()),
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::new("wire-record", options);
    let wprsc_ctrl = h.temp_dir_path().join("wprsc-ctrl.sock");
    let _wprsc_ctrl_guard = h
        .client
        .as_ref()
        .expect("client must be connected")
        .start_control_socket(&wprsc_ctrl);

    let (w, h_px) = (512usize, 512usize);

    // Part A: startup `--record-wire` capture across full + scroll CopyRect + CacheHit frames.
    let frame1 = make_mixed_frame(w, h_px, 256, 11);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Wire Record E2E",
        "org.wprs.e2e.wire-record",
        Some(ClientDecoMode::ServerSide),
        w as i32,
        h_px as i32,
        &frame1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, frame1);

    let scroll_dy = 48usize;
    let exposed = make_mixed_frame(w, scroll_dy, 256, 91);
    let frame2 = scroll_frame_up(&frame1, &exposed, w, h_px, scroll_dy);
    let _buf2 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 0, w as i32, h_px as i32),
        &frame2,
        2,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, frame2);

    // Restore `frame1` to exercise L2 `CacheHit` tiles.
    let _buf3 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (0, 0, w as i32, h_px as i32),
        &frame1,
        3,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, frame1);

    // Stop startup recording cleanly via control socket.
    let stop_a_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::StopWireRecord).unwrap(),
    )
    .expect("StopWireRecord for startup trace must succeed");
    let stop_a: WireRecordStatus = serde_json::from_str(&stop_a_json).unwrap();
    assert!(!stop_a.active);
    assert_eq!(stop_a.frames_recorded, 3);
    assert_eq!(stop_a.dropped_frames, 0);
    assert_eq!(stop_a.last_error, None);
    #[cfg(unix)]
    {
        let mode = fs::metadata(&startup_trace).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "startup trace must be 0600");
    }

    // Replay startup trace offline and verify exact bit-for-bit pixel parity.
    let expected_a = [&frame1, &frame2, &frame1];
    let mut reader_a =
        WireTraceReader::new(BufReader::new(File::open(&startup_trace).unwrap())).unwrap();
    let mut replayer_a = WireTraceReplayer::new(
        reader_a.header().clone(),
        ReplayConfig {
            threads: Some(2),
            tile_cache_l1_bytes: None,
        },
    )
    .unwrap();
    let mut replayed_a = Vec::new();
    let stats_a = replayer_a
        .replay_frames(&mut reader_a, |rf| {
            replayed_a.push(rf.pixels.to_vec());
            Ok(())
        })
        .unwrap();
    assert_eq!(stats_a.tile_frames, 3);
    assert!(
        stats_a.per_tile_counts.copy_rect > 0,
        "startup trace must capture CopyRect scroll"
    );
    assert!(
        stats_a.per_tile_counts.cache_hit > 0,
        "startup trace must capture CacheHit tiles"
    );
    assert_eq!(replayed_a.len(), expected_a.len());
    for (idx, (got, exp)) in replayed_a.iter().zip(expected_a.iter()).enumerate() {
        assert_eq!(got, *exp, "startup trace frame {idx} pixel mismatch");
    }

    // Run offline A/B re-encode on startup trace and verify lossless parity.
    let mut reenc_reader_a =
        WireTraceReader::new(BufReader::new(File::open(&startup_trace).unwrap())).unwrap();
    let reenc_a = wprs_replay::reencode_trace(
        &mut reenc_reader_a,
        ReencodeConfig {
            mode: CompressionMode::Lossless,
            tile_cache_l2_config: TileCacheConfig::DEFAULT,
            tile_cache_l1_bytes: None,
            threads: Some(2),
        },
    )
    .unwrap();
    assert_eq!(reenc_a.frames, 3);
    assert!(reenc_a.lossless_parity_ok);
    assert!(reenc_a.tile_cache_hits > 0);

    // Part B: live mid-session `StartWireRecord` while tile cache is warm and
    // toplevel is already mapped -> `BufferResyncRequested` without dropping
    // local buffer -> incremental updates -> `SurfaceDestroyed` -> `StopWireRecord`.
    let live_trace = h.temp_dir_path().join("live-session.wprst");
    let start_b_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::StartWireRecord {
            path: live_trace.to_string_lossy().into_owned(),
        })
        .unwrap(),
    )
    .expect("live StartWireRecord must succeed");
    let start_b: WireRecordStatus = serde_json::from_str(&start_b_json).unwrap();
    assert!(start_b.active);
    assert!(
        start_b.awaiting_sync,
        "mid-session start with warm tile cache must arm awaiting_sync"
    );
    assert_eq!(start_b.last_error, None);

    // Host window keeps displaying `frame1` with zero flicker.
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, frame1);

    // Round-trip `QueryServerInfo` on the FIFO `Primary` lane so `wprsd` is
    // guaranteed to have processed `BufferResyncRequested` before `frame4` is
    // committed over the separate Wayland socket.
    let info_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: true,
        })
        .unwrap(),
    )
    .expect("Info while recording must succeed");
    let info: WprscInfo = serde_json::from_str(&info_json).unwrap();
    assert!(info.wire_record.as_ref().is_some_and(|wr| wr.active));
    assert!(info.server_info.is_some());

    let mut frame4 = frame1.clone();
    patch_ui_rect(
        &mut frame4,
        w,
        32,
        32,
        96,
        64,
        [0x10, 0xA0, 0xE0, 0xFF],
        [0xF0, 0xF0, 0xF0, 0xFF],
    );
    let _buf4 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (32, 32, 96, 64),
        &frame4,
        4,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, frame4);

    let mut frame5 = frame4.clone();
    patch_ui_rect(
        &mut frame5,
        w,
        160,
        160,
        80,
        48,
        [0xCC, 0x33, 0x55, 0xFF],
        [0x11, 0x11, 0x11, 0xFF],
    );
    let _buf5 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        w as i32,
        h_px as i32,
        (160, 160, 80, 48),
        &frame5,
        5,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, frame5);

    toplevel.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down wire-record window", |h| {
        h.host.toplevel_count() == 0
    });

    let stop_b_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::StopWireRecord).unwrap(),
    )
    .expect("StopWireRecord for live trace must succeed");
    let stop_b: WireRecordStatus = serde_json::from_str(&stop_b_json).unwrap();
    assert!(!stop_b.active);
    assert!(!stop_b.awaiting_sync);
    assert_eq!(stop_b.frames_recorded, 2);
    assert_eq!(stop_b.dropped_frames, 0);
    assert_eq!(stop_b.last_error, None);
    #[cfg(unix)]
    {
        let mode = fs::metadata(&live_trace).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "live trace must be 0600");
    }

    // Replay live trace offline and verify exact bit-for-bit pixel parity.
    let expected_b = [&frame4, &frame5];
    let mut reader_b =
        WireTraceReader::new(BufReader::new(File::open(&live_trace).unwrap())).unwrap();
    let mut replayer_b = WireTraceReplayer::new(
        reader_b.header().clone(),
        ReplayConfig {
            threads: Some(2),
            tile_cache_l1_bytes: None,
        },
    )
    .unwrap();
    let mut replayed_b = Vec::new();
    let stats_b = replayer_b
        .replay_frames(&mut reader_b, |rf| {
            replayed_b.push(rf.pixels.to_vec());
            Ok(())
        })
        .unwrap();
    assert_eq!(stats_b.tile_frames, 2);
    assert!(
        stats_b.surfaces_destroyed >= 1,
        "live trace must record SurfaceDestroyed on window teardown"
    );
    assert_eq!(replayed_b.len(), expected_b.len());
    for (idx, (got, exp)) in replayed_b.iter().zip(expected_b.iter()).enumerate() {
        assert_eq!(got, *exp, "live trace frame {idx} pixel mismatch");
    }

    let mut reenc_reader_b =
        WireTraceReader::new(BufReader::new(File::open(&live_trace).unwrap())).unwrap();
    let reenc_b = wprs_replay::reencode_trace(
        &mut reenc_reader_b,
        ReencodeConfig {
            mode: CompressionMode::Lossless,
            tile_cache_l2_config: TileCacheConfig::DEFAULT,
            tile_cache_l1_bytes: None,
            threads: Some(2),
        },
    )
    .unwrap();
    assert_eq!(reenc_b.frames, 2);
    assert!(reenc_b.lossless_parity_ok);

    let _ = fs::remove_file(&startup_trace);
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wire_recorder_zero_open_windows_with_warm_cache_resyncs() {
    use std::fs::File;
    use std::io::BufReader;

    use wprs_protocol::control_server::WireRecordStatus;
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::WprscInfo;
    use wprs_protocol::wire_trace::WireTraceReader;
    use wprs_replay::ReplayConfig;
    use wprs_replay::WireTraceReplayer;

    let options = ClientOptions {
        compression_mode: CompressionMode::Lossless,
        tile_cache_l2: TileCacheConfig::DEFAULT,
        ..ClientOptions::default()
    };
    let mut h = E2eHarness::new("wire-record-zero-win", options);
    let wprsc_ctrl = h.temp_dir_path().join("wprsc-ctrl.sock");
    let _wprsc_ctrl_guard = h
        .client
        .as_ref()
        .expect("client must be connected")
        .start_control_socket(&wprsc_ctrl);

    let (w, h_px) = (256usize, 256usize);
    let frame1 = make_mixed_frame(w, h_px, 128, 3);
    let (toplevel1, _buf1) = map_initial_toplevel(
        &mut h,
        "Warmup Window",
        "org.wprs.e2e.wire-record-zero-win",
        Some(ClientDecoMode::ServerSide),
        w as i32,
        h_px as i32,
        &frame1,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, frame1);

    // Close the only window so zero surfaces remain open while the L2 tile
    // cache is still warm.
    toplevel1.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host tears down warmup window", |h| {
        h.host.toplevel_count() == 0
    });

    // Start recording with 0 open windows -> awaiting_sync must arm and emit
    // sentinel WlSurfaceId(0) BufferResyncRequested so wprsd resets its cache.
    let trace_path = h.temp_dir_path().join("zero-win.wprst");
    let start_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::StartWireRecord {
            path: trace_path.to_string_lossy().into_owned(),
        })
        .unwrap(),
    )
    .expect("StartWireRecord with 0 open windows must succeed");
    let started: WireRecordStatus = serde_json::from_str(&start_json).unwrap();
    assert!(started.active);
    assert!(started.awaiting_sync);

    // Round-trip `QueryServerInfo` on the FIFO `Primary` lane so `wprsd` has
    // processed the sentinel `BufferResyncRequested` before the Wayland commit.
    let sync_info_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: true,
        })
        .unwrap(),
    )
    .expect("Info sync barrier must succeed");
    let sync_info: WprscInfo = serde_json::from_str(&sync_info_json).unwrap();
    assert!(sync_info.server_info.is_some());

    // Map a new window and commit a frame: wprsd must attach in-band
    // `reset_tile_cache`, clearing `awaiting_sync` and recording the frame.
    let frame2 = make_mixed_frame(w, h_px, 128, 17);
    let (_toplevel2, _buf2) = map_initial_toplevel(
        &mut h,
        "Recorded Window",
        "org.wprs.e2e.wire-record-zero-win",
        Some(ClientDecoMode::ServerSide),
        w as i32,
        h_px as i32,
        &frame2,
    );
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, frame2);

    let stop_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::StopWireRecord).unwrap(),
    )
    .expect("StopWireRecord must succeed");
    let stopped: WireRecordStatus = serde_json::from_str(&stop_json).unwrap();
    assert!(!stopped.active);
    assert!(!stopped.awaiting_sync);
    assert!(stopped.frames_recorded >= 1);
    assert_eq!(stopped.dropped_frames, 0);
    assert_eq!(stopped.last_error, None);

    let mut reader =
        WireTraceReader::new(BufReader::new(File::open(&trace_path).unwrap())).unwrap();
    let mut replayer = WireTraceReplayer::new(
        reader.header().clone(),
        ReplayConfig {
            threads: Some(2),
            tile_cache_l1_bytes: None,
        },
    )
    .unwrap();
    let mut replayed = Vec::new();
    let _stats = replayer
        .replay_frames(&mut reader, |rf| {
            replayed.push(rf.pixels.to_vec());
            Ok(())
        })
        .unwrap();
    assert_eq!(replayed.last().unwrap(), &frame2);
    let _ = fs::remove_file(&trace_path);
}

#[test]
#[cfg(not(miri))]
fn e2e_direct_tcp_loopback_session_reconnect_and_displacement() {
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::transport::TransportBindOptions;
    use wprs_protocol::transport::TransportConnectOptions;

    // Loopback plaintext TCP must be rejected unless `allow_insecure_tcp` is enabled.
    let loopback_ep = TransportEndpoint::Tcp {
        host: "127.0.0.1".to_string(),
        port: 0,
    };
    assert!(
        Serializer::<Request, Event>::new_server_at_endpoint(
            &loopback_ep,
            &TransportBindOptions::default(),
            ServerOptions::default(),
        )
        .is_err(),
        "Loopback TCP server bind must fail without allow_insecure_tcp."
    );

    let mut h = E2eHarness::with_tcp_loopback_auto_reconnect(
        "direct-tcp-e2e",
        ClientOptions::default(),
        true,
        E2eConfig {
            allow_local_shm: true,
            ..E2eConfig::default()
        },
    );
    assert!(
        matches!(
            h.endpoint(),
            TransportEndpoint::Tcp { host, port } if host == "127.0.0.1" && *port != 0
        ),
        "expected bound loopback TCP endpoint, got {}",
        h.endpoint()
    );

    // Even when both sides enable `allow_local_shm`, TCP streams never probe or
    // negotiate `SCM_RIGHTS` local SHM.
    let initial_caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("TCP session must negotiate capabilities.");
    assert!(!initial_caps.local_shm);
    assert!(
        Serializer::<Event, Request>::new_client_at_endpoint(
            h.endpoint(),
            TransportConnectOptions::default(),
            ClientConnectOptions::default(),
        )
        .is_err(),
        "Loopback TCP client connect must fail without allow_insecure_tcp."
    );

    // 1. Surface commit + exact pixel roundtrip over TCP.
    let pixels_v1 = make_pattern_frame(128, 96, 61);
    let (_toplevel_v1, _buf_v1) = map_initial_toplevel(
        &mut h,
        "TCP Direct v1",
        "org.wprs.e2e.tcp",
        None,
        128,
        96,
        &pixels_v1,
    );
    assert_eq!(h.host.toplevel_count(), 1);
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("TCP toplevel buffer missing.")
            .pixels,
        pixels_v1,
    );

    // 2. Auto-reconnect over TCP after stopping and restarting wprsd on the
    //    same bound loopback port.
    h.stop_server();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "TCP wprsc detects server stop and enters reconnecting mode",
        |h| {
            let state = &h.client.as_ref().unwrap().state;
            state.is_transport_closed() && !state.is_transport_stopped()
        },
    );

    h.start_restarted_server(ServerOptions {
        allow_local_shm: true,
        ..ServerOptions::default()
    });
    h.wait_for_reconnected_session(CompressionMode::Lossless, TileCacheConfig::DEFAULT);
    assert_eq!(h.client.as_ref().unwrap().state.connected_sessions(), 2);
    let reconnected_caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("reconnected TCP session must negotiate capabilities.");
    assert!(!reconnected_caps.local_shm);

    let pixels_v2 = make_pattern_frame(160, 120, 73);
    let (_toplevel_v2, _buf_v2) = map_initial_toplevel(
        &mut h,
        "TCP Direct v2",
        "org.wprs.e2e.tcp",
        None,
        160,
        120,
        &pixels_v2,
    );
    assert_eq!(h.host.toplevel_count(), 1);
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("reconnected TCP toplevel buffer missing.")
            .pixels,
        pixels_v2,
    );

    // 3. Client displacement over TCP: client #1 stops permanently with
    //    `Displaced` and client #2 receives the resynced toplevel with exact
    //    pixels and `local_shm == false`.
    let (mut old_client, mut old_host, _old_host_client) =
        h.displace_client_on_fresh_host_with_local_shm(ClientOptions::default(), true);
    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !old_client.state.is_transport_stopped() || old_host.toplevel_count() > 0 {
        old_client.pump();
        old_host.dispatch();
        h.pump_once();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for displaced TCP wprsc #1 to stop and tear down windows.",
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        old_client.state.disconnect_reason(),
        Some(DisconnectReason::Displaced),
    );
    assert!(old_client.state.is_transport_closed());
    assert_eq!(old_host.toplevel_count(), 0);
    old_client.close();

    let displaced_caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("displacing TCP wprsc #2 must negotiate capabilities.");
    assert!(!displaced_caps.local_shm);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "displacing TCP wprsc #2 receives resynced toplevel",
        |h| h.host.toplevel_count() == 1 && h.host.toplevel_buffer(0).is_some(),
    );
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("displacing TCP wprsc #2 toplevel buffer missing.")
            .pixels,
        pixels_v2,
    );
}

#[test]
#[cfg(all(feature = "quic", not(miri)))]
fn e2e_quic_iroh_wayland_authz_multistream_0rtt_and_displacement() {
    use std::sync::Arc;

    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::WprscInfo;
    use wprs_protocol::control_server::WprsdControlRequest;
    use wprs_protocol::control_server::WprsdQuicBootstrapResponse;
    use wprs_protocol::quic::QuicClientEndpoint;
    use wprs_protocol::quic::SecretKey;
    use wprs_protocol::quic::format_endpoint_id;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::Request;
    use wprs_protocol::serialization::Serializer;
    use wprs_protocol::transport::MultiStreamDialer;
    use wprs_protocol::transport::QuicRelaySetting;

    const MIME_UTF8: &str = "text/plain;charset=utf-8";
    const KEY_C: u32 = 46;

    let server_key = SecretKey::generate();
    let client1_key = SecretKey::generate();
    let server_id_hex = format_endpoint_id(server_key.public());

    let (mut h, _bootstrap, _client1_ep) = E2eHarness::with_quic_auto_reconnect(
        "quic-iroh-e2e",
        server_key,
        client1_key,
        ClientOptions::default(),
        true,
        E2eConfig {
            allow_local_shm: true,
            ..E2eConfig::default()
        },
    );
    assert!(h.endpoint().is_quic());

    // Even when both sides enable `allow_local_shm`, QUIC streams never
    // negotiate `SCM_RIGHTS` local SHM.
    let initial_caps = h
        .client
        .as_ref()
        .unwrap()
        .state
        .capabilities
        .get(Duration::ZERO)
        .expect("QUIC session must negotiate capabilities.");
    assert!(!initial_caps.local_shm);

    // 1. Unauthorized peer must be rejected at TLS 1.3 handshake without
    //    disrupting the active authorized session.
    let rogue_ep: Arc<dyn MultiStreamDialer> =
        QuicClientEndpoint::new(SecretKey::generate(), QuicRelaySetting::Disabled, false).unwrap();
    let rogue_err = Serializer::<Event, Request>::new_client_at_endpoint_with_dialer(
        h.endpoint(),
        wprs_protocol::transport::TransportConnectOptions::default(),
        Some(&rogue_ep),
        ClientConnectOptions::default(),
    )
    .err()
    .expect("unauthorized QUIC peer must be rejected at handshake");
    assert!(
        matches!(rogue_err, DisconnectReason::TransportError(_)),
        "expected TransportError for unauthorized QUIC peer, got {rogue_err:?}"
    );
    assert!(h.server.state().serializer.other_end_connected());
    assert!(!h.client.as_ref().unwrap().state.is_transport_closed());

    // 2. Live control-socket telemetry reports QUIC transport kind, initial
    //    1-RTT (`quic_used_0rtt == Some(false)`), and server EndpointId/addrs.
    let wprsd_ctrl = h.temp_dir_path().join("wprsd-ctrl.sock");
    let wprsc_ctrl = h.temp_dir_path().join("wprsc-ctrl.sock");
    let _wprsd_ctrl_guard = h.server.start_control_socket(&wprsd_ctrl);
    let _wprsc_ctrl_guard = h.client.as_ref().unwrap().start_control_socket(&wprsc_ctrl);

    let info_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: true,
        })
        .unwrap(),
    )
    .expect("wprsc info over QUIC must succeed");
    let client_info: WprscInfo = serde_json::from_str(&info_json).unwrap();
    assert_eq!(client_info.transport_kind.as_deref(), Some("quic"));
    assert_eq!(client_info.quic_used_0rtt, Some(false));
    let server_info = client_info
        .server_info
        .as_ref()
        .expect("include_server=true must populate WprsdInfo over QUIC");
    assert_eq!(
        server_info.quic_endpoint_id.as_deref(),
        Some(server_id_hex.as_str())
    );
    assert!(!server_info.quic_listen_addrs.is_empty());

    // 3. Surface commit + exact pixel roundtrip over Stream 0 (Primary).
    let pixels_v1 = make_pattern_frame(160, 120, 83);
    let (toplevel_v1, _buf_v1) = map_initial_toplevel(
        &mut h,
        "QUIC Wayland v1",
        "org.wprs.e2e.quic",
        None,
        160,
        120,
        &pixels_v1,
    );
    let app_surface_id = toplevel_v1.surface.id();
    let host_surface = h.host.toplevel_surface(0);
    assert_eq!(
        h.host
            .toplevel_buffer(0)
            .expect("QUIC toplevel buffer missing.")
            .pixels,
        pixels_v1,
    );

    // 4. Interactive pointer + keyboard input over Stream 1 (Interactive) AND
    //    150 KiB multi-chunk clipboard transfer over Stream 2 (Bulk).
    h.host.pointer_motion(&host_surface, 42.5, 51.25);
    h.pump_until(DEFAULT_TIMEOUT, "QUIC pointer enter on remote app", |h| {
        h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::Enter { surface_id, x, y, .. }
                    if *surface_id == app_surface_id
                        && (*x - 42.5).abs() < 1e-3
                        && (*y - 51.25).abs() < 1e-3
            )
        })
    });

    h.host.keyboard_focus(Some(&host_surface));
    h.pump_until(DEFAULT_TIMEOUT, "QUIC keyboard enter", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id
            )
        })
    });
    h.host.keyboard_key(KEY_C, true);
    h.pump_until(DEFAULT_TIMEOUT, "QUIC keyboard key press", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_C,
                    pressed: true,
                    ..
                }
            )
        })
    });
    let key_serial = h
        .app
        .state
        .keyboard_events
        .iter()
        .find_map(|ev| match ev {
            AppKeyboardEvent::Key {
                serial,
                key: KEY_C,
                pressed: true,
            } => Some(*serial),
            _ => None,
        })
        .expect("QUIC key press serial missing.");
    h.host.keyboard_key(KEY_C, false);

    let bulk_clipboard: Vec<u8> = (0..150 * 1024)
        .map(|i| b'a' + ((i * 11 + (i >> 7)) % 26) as u8)
        .collect();
    let _app_source = h
        .app
        .set_clipboard_selection(MIME_UTF8, bulk_clipboard.clone(), key_serial);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "QUIC host receives remote clipboard offer",
        |h| {
            h.host
                .client_clipboard_mime_types()
                .is_some_and(|mimes| mimes.iter().any(|m| m == MIME_UTF8))
        },
    );
    let mut host_reader = h.host.request_client_clipboard(MIME_UTF8);
    let host_received = h.read_pipe_to_end(&mut host_reader, "QUIC Stream 2 bulk clipboard");
    assert_eq!(host_received, bulk_clipboard);

    // 5. 0-RTT auto-reconnect: drop active server connection while keeping
    //    wprsd's QuicListener running -> wprsc reconnects automatically using
    //    its warm TLS ticket cache with `used_0rtt() == true`.
    h.server.state().serializer.disconnect_active_connection();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "QUIC wprsc auto-reconnects via 0-RTT",
        |h| {
            let state = &h.client.as_ref().unwrap().state;
            state.connected_sessions() == 2 && !state.is_transport_closed()
        },
    );
    h.wait_for_reconnected_session(CompressionMode::Lossless, TileCacheConfig::DEFAULT);
    assert_eq!(
        h.client
            .as_ref()
            .unwrap()
            .state
            .collect_info()
            .quic_used_0rtt,
        Some(true),
        "auto-reconnect reusing persistent QuicClientEndpoint must complete via 0-RTT"
    );

    let info_0rtt_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: false,
        })
        .unwrap(),
    )
    .expect("wprsc info after 0-RTT reconnect must succeed");
    let info_0rtt: WprscInfo = serde_json::from_str(&info_0rtt_json).unwrap();
    assert_eq!(info_0rtt.transport_kind.as_deref(), Some("quic"));
    assert_eq!(info_0rtt.quic_used_0rtt, Some(true));

    // Commit a fresh frame after 0-RTT reconnect and verify pixel parity.
    let pixels_v2 = make_pattern_frame(160, 120, 97);
    let buf_v2 = h
        .app
        .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &pixels_v2);
    toplevel_v1.surface.attach(Some(&buf_v2.wl_buffer), 0, 0);
    toplevel_v1.surface.damage_buffer(0, 0, 160, 120);
    toplevel_v1.surface.commit();
    h.pump_until(DEFAULT_TIMEOUT, "post-0-RTT frame pixels reach host", |h| {
        h.host
            .toplevel_buffer(0)
            .is_some_and(|b| b.pixels == pixels_v2)
    });

    // 6. Dynamic one-shot `quic_bootstrap` via `wprsd-ctrl.sock` authorizes
    //    client #2, which displaces client #1 cleanly (`Displaced`, zero
    //    ping-pong) and receives the resynced toplevel with exact pixels.
    let client2_key = SecretKey::generate();
    let client2_id = format_endpoint_id(client2_key.public());
    let bootstrap_json = send_control_while_pumping(
        &mut h,
        &wprsd_ctrl,
        serde_json::to_string(&WprsdControlRequest::QuicBootstrap {
            client_id: client2_id,
            ttl_s: Some(60),
        })
        .unwrap(),
    )
    .expect("wprsd quic_bootstrap must succeed");
    let bootstrap_resp: WprsdQuicBootstrapResponse = serde_json::from_str(&bootstrap_json).unwrap();
    assert_eq!(bootstrap_resp.endpoint_id, server_id_hex);
    assert!(!bootstrap_resp.direct_addrs.is_empty());
    assert_eq!(bootstrap_resp.expires_in_s, 60);

    let client2_dialer: Arc<dyn MultiStreamDialer> =
        QuicClientEndpoint::new(client2_key, QuicRelaySetting::Disabled, false).unwrap();
    let (mut old_client, mut old_host, _old_host_client) =
        h.displace_quic_client_on_fresh_host(client2_dialer, ClientOptions::default());

    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !old_client.state.is_transport_stopped() || old_host.toplevel_count() > 0 {
        old_client.pump();
        old_host.dispatch();
        h.pump_once();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for displaced QUIC wprsc #1 to stop and tear down windows."
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        old_client.state.disconnect_reason(),
        Some(DisconnectReason::Displaced),
    );
    assert!(old_client.state.is_transport_closed());
    assert_eq!(old_host.toplevel_count(), 0);
    old_client.close();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "displacing QUIC wprsc #2 receives resynced toplevel",
        |h| {
            h.host.toplevel_count() == 1
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|b| b.pixels == pixels_v2)
        },
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_wp_presentation_time() {
    let mut h = E2eHarness::new("wp-presentation-time", ClientOptions::default());

    // 1. `wp_presentation` is advertised at v2 with `CLOCK_MONOTONIC`.
    assert_eq!(h.app.presentation_global_version(), Some(2));
    assert_eq!(
        h.app.presentation_clock_id(),
        Some(libc::CLOCK_MONOTONIC as u32)
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app binds host wl_output with 60 Hz mode",
        |h| {
            h.app
                .output_ids()
                .first()
                .and_then(|id| h.app.output_refresh_mhz(id))
                == Some(60_000)
        },
    );
    let out_id = h.app.output_ids()[0].clone();

    // Map a primary toplevel and a small credit-saturation filler toplevel.
    let (w, h_px) = (64usize, 64usize);
    let init_pixels = make_pattern_frame(w, h_px, 1);
    let (tl, _buf0) = map_initial_toplevel(
        &mut h,
        "Presentation Main",
        "org.wprs.e2e.presentation",
        None,
        w as i32,
        h_px as i32,
        &init_pixels,
    );
    let filler_init = vec![0x11u8; w * h_px * 4];
    let (filler_tl, _filler_buf0) = map_initial_toplevel(
        &mut h,
        "Presentation Filler",
        "org.wprs.e2e.presentation.filler",
        None,
        w as i32,
        h_px as i32,
        &filler_init,
    );

    h.host.enter_toplevel_on_default_output(0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "primary toplevel enters default output and drains in-flight frames",
        |h| {
            h.app.surface_outputs(&tl.surface) == [out_id.clone()]
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );
    // Normal interactive desktop commits must stay mailbox (zero host `wp_fifo_v1` requests).
    assert_eq!(h.host.host_fifo_counts(), (0, 0));
    assert!(
        h.host.host_presentation_feedback_count() >= 1,
        "wprsc must bind host wp_presentation and probe scanout phase"
    );

    // 2. Normal committed toplevel frame receives `sync_output` + `presented`
    //    at MockHost's real 60 Hz refresh (`16_666_667` ns), monotonic `seq`,
    //    `flags == 0`, and `ts >= frame_callback_time` in remote
    //    `CLOCK_MONOTONIC` WITHOUT waiting for `wprsc` / `MockHost` RTT.
    let frame1_pixels = make_pattern_frame(w, h_px, 2);
    let buf1 = h.app.create_shm_buffer(
        w as i32,
        h_px as i32,
        wl_shm::Format::Argb8888,
        &frame1_pixels,
    );
    let frame_cb1 = h.app.request_frame_with_time(&tl.surface);
    let (_fb1, rec1) = h.app.request_presentation_feedback(&tl.surface);
    tl.surface.attach(Some(&buf1.wl_buffer), 0, 0);
    tl.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    tl.surface.commit();
    h.app.flush();

    h.pump_app_and_server_until(
        DEFAULT_TIMEOUT,
        "frame callback and wp_presentation_feedback deliver without WAN RTT",
        |_| frame_cb1.lock().unwrap().is_some() && rec1.lock().unwrap().outcome.is_some(),
    );
    assert!(
        h.server.state().in_flight_frame_count() >= 1,
        "presentation feedback must deliver on wprsd pacing without waiting for wprsc FrameAck"
    );
    let cb1_ms = frame_cb1.lock().unwrap().expect("frame callback timestamp");
    let snap1 = rec1.lock().unwrap().clone();
    assert_eq!(snap1.sync_outputs, vec![out_id.clone()]);
    let (ts1_ns, seq1) = match snap1.outcome {
        Some(AppPresentationOutcome::Presented {
            tv_nsec,
            refresh,
            seq,
            flags,
            ..
        }) => {
            assert!(tv_nsec < 1_000_000_000, "invalid tv_nsec: {tv_nsec}");
            assert_eq!(refresh, 16_666_667, "60 Hz refresh must be 16_666_667 ns");
            assert!(seq >= 1, "sequence must start >= 1");
            assert_eq!(flags, 0, "software/network-paced flags must be 0");
            (snap1.timestamp_ns().unwrap(), seq)
        },
        other => panic!("expected Presented outcome, got {other:?}"),
    };
    let ts1_ms = (ts1_ns / 1_000_000) as u32;
    assert!(
        ts1_ms.wrapping_sub(cb1_ms) < 60_000,
        "presented timestamp ({ts1_ms} ms) must be >= frame callback ({cb1_ms} ms)"
    );

    h.pump_until(
        DEFAULT_TIMEOUT,
        "frame 1 pixels reach MockHost and credits drain",
        |h| {
            h.host
                .toplevel_buffer(0)
                .is_some_and(|b| b.pixels == frame1_pixels)
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );

    // 3. Backpressure supersede: fill the background credit budget
    //    (`MAX_IN_FLIGHT_FRAMES - 1 = 2`, since 1 interactive credit is
    //    reserved with >= 2 mapped surfaces) on `filler_tl` without pumping
    //    `wprsc`, queue Frame A then Frame B on unfocused `tl`. Superseded
    //    Frame A must emit `discarded` immediately; Frame B must emit
    //    `presented` once credits drain.
    let mut held_bufs = Vec::new();
    for step in 1u8..=2u8 {
        let mut solid = vec![0u8; w * h_px * 4];
        for px in solid.as_chunks_mut::<4>().0 {
            *px = [step * 35, 0x50, 0x90, 0xFF];
        }
        let buf = h
            .app
            .create_shm_buffer(w as i32, h_px as i32, wl_shm::Format::Argb8888, &solid);
        filler_tl.surface.attach(Some(&buf.wl_buffer), 0, 0);
        filler_tl.surface.damage_buffer(0, 0, w as i32, h_px as i32);
        filler_tl.surface.commit();
        h.app.flush();
        h.pump_app_and_server_until(
            DEFAULT_TIMEOUT,
            "filler saturation frame consumes frame credit",
            |h| {
                h.server.state().in_flight_frame_count() == usize::from(step)
                    && !h.server.state().has_encode_in_flight()
            },
        );
        held_bufs.push(buf);
    }
    assert_eq!(h.server.state().deferred_surface_count(), 0);

    let frame_a_pixels = make_pattern_frame(w, h_px, 11);
    let buf_a = h.app.create_shm_buffer(
        w as i32,
        h_px as i32,
        wl_shm::Format::Argb8888,
        &frame_a_pixels,
    );
    let (_fb_a, rec_a) = h.app.request_presentation_feedback(&tl.surface);
    tl.surface.attach(Some(&buf_a.wl_buffer), 0, 0);
    tl.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    tl.surface.commit();
    h.app.flush();
    h.pump_app_and_server_until(
        DEFAULT_TIMEOUT,
        "Frame A deferred under backpressure",
        |h| h.server.state().deferred_surface_count() == 1,
    );
    assert!(
        rec_a.lock().unwrap().outcome.is_none(),
        "deferred Frame A feedback must remain pending until superseded or transmitted"
    );

    let frame_b_pixels = make_pattern_frame(w, h_px, 12);
    let buf_b = h.app.create_shm_buffer(
        w as i32,
        h_px as i32,
        wl_shm::Format::Argb8888,
        &frame_b_pixels,
    );
    let (_fb_b, rec_b) = h.app.request_presentation_feedback(&tl.surface);
    tl.surface.attach(Some(&buf_b.wl_buffer), 0, 0);
    tl.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    tl.surface.commit();
    h.app.flush();
    h.pump_app_and_server_until(
        DEFAULT_TIMEOUT,
        "superseded Frame A receives discarded before credits free",
        |_| rec_a.lock().unwrap().outcome == Some(AppPresentationOutcome::Discarded),
    );
    assert!(
        rec_b.lock().unwrap().outcome.is_none(),
        "latest deferred Frame B must remain pending while still backpressured"
    );

    h.pump_until(
        DEFAULT_TIMEOUT,
        "Frame B flushes to host and receives presented",
        |h| {
            rec_b.lock().unwrap().outcome.is_some()
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|b| b.pixels == frame_b_pixels)
                && h.server.state().in_flight_frame_count() == 0
                && !h.server.state().has_encode_in_flight()
        },
    );
    let snap_b = rec_b.lock().unwrap().clone();
    assert_eq!(snap_b.sync_outputs, vec![out_id.clone()]);
    let (ts_b_ns, seq_b) = match snap_b.outcome {
        Some(AppPresentationOutcome::Presented {
            refresh,
            seq,
            flags,
            ..
        }) => {
            assert_eq!(refresh, 16_666_667);
            assert!(seq >= seq1, "seq must be monotonic: {seq} < {seq1}");
            assert_eq!(flags, 0);
            (snap_b.timestamp_ns().unwrap(), seq)
        },
        other => panic!("expected Frame B Presented, got {other:?}"),
    };
    assert!(
        ts_b_ns >= ts1_ns,
        "presented timestamps must be monotonic: {ts_b_ns} < {ts1_ns}"
    );
    drop(held_bufs);

    // 4. Unmapping (`attach(None)` + `commit()`) and destroying a surface with
    //    pending feedback both emit `discarded`.
    let (_fb_unmap, rec_unmap) = h.app.request_presentation_feedback(&filler_tl.surface);
    filler_tl.surface.attach(None, 0, 0);
    filler_tl.surface.commit();

    let transient = h.app.create_surface();
    let (_fb_destroy, rec_destroy) = h.app.request_presentation_feedback(&transient);
    transient.destroy();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "unmap and destroy feedbacks emit discarded",
        |_| {
            rec_unmap.lock().unwrap().outcome == Some(AppPresentationOutcome::Discarded)
                && rec_destroy.lock().unwrap().outcome == Some(AppPresentationOutcome::Discarded)
        },
    );

    // 5. Host output refresh rate update (`60 Hz -> 144 Hz`) propagates to
    //    subsequent `presented.refresh` nanoseconds cleanly.
    h.host.set_default_output_refresh(144_000);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app observes updated 144 Hz wl_output mode",
        |h| h.app.output_refresh_mhz(&out_id) == Some(144_000),
    );

    let frame_144_pixels = make_pattern_frame(w, h_px, 21);
    let buf_144 = h.app.create_shm_buffer(
        w as i32,
        h_px as i32,
        wl_shm::Format::Argb8888,
        &frame_144_pixels,
    );
    let frame_cb_144 = h.app.request_frame_with_time(&tl.surface);
    let (_fb_144, rec_144) = h.app.request_presentation_feedback(&tl.surface);
    tl.surface.attach(Some(&buf_144.wl_buffer), 0, 0);
    tl.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    tl.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "144 Hz frame delivers updated refresh_ns and monotonic seq/ts",
        |_| frame_cb_144.lock().unwrap().is_some() && rec_144.lock().unwrap().outcome.is_some(),
    );
    let cb_144_ms = frame_cb_144
        .lock()
        .unwrap()
        .expect("144 Hz frame callback timestamp");
    let snap_144 = rec_144.lock().unwrap().clone();
    assert_eq!(snap_144.sync_outputs, vec![out_id.clone()]);
    let (ts_144_ns, seq_144) = match snap_144.outcome {
        Some(AppPresentationOutcome::Presented {
            tv_nsec,
            refresh,
            seq,
            flags,
            ..
        }) => {
            assert!(tv_nsec < 1_000_000_000);
            assert_eq!(refresh, 6_944_444, "144 Hz refresh must be 6_944_444 ns");
            assert!(seq >= seq_b, "seq must be monotonic: {seq} < {seq_b}");
            assert_eq!(flags, 0);
            (snap_144.timestamp_ns().unwrap(), seq)
        },
        other => panic!("expected 144 Hz Presented outcome, got {other:?}"),
    };
    assert!(
        ts_144_ns >= ts_b_ns,
        "presented timestamps must stay monotonic across refresh change: {ts_144_ns} < {ts_b_ns}"
    );
    let ts_144_ms = (ts_144_ns / 1_000_000) as u32;
    assert!(
        ts_144_ms.wrapping_sub(cb_144_ms) < 60_000,
        "144 Hz presented timestamp ({ts_144_ms} ms) must be >= frame callback ({cb_144_ms} ms)"
    );

    // 6. End-to-end `wp_fifo_v1` and `wp_commit_timing_v1` forwarding: remote
    //    requests forward to `MockHost` while keeping regular surfaces mailbox.
    let fifo = h.app.get_fifo(&tl.surface);
    let commit_timer = h.app.get_commit_timer(&tl.surface);
    let frame_fifo_pixels = make_pattern_frame(w, h_px, 31);
    let buf_fifo = h.app.create_shm_buffer(
        w as i32,
        h_px as i32,
        wl_shm::Format::Argb8888,
        &frame_fifo_pixels,
    );
    let ts_now = clock_gettime(ClockId::CLOCK_MONOTONIC)
        .expect("CLOCK_MONOTONIC clock_gettime must succeed");
    let now_ns = u64::try_from(ts_now.tv_sec())
        .unwrap_or(0)
        .saturating_mul(1_000_000_000)
        .saturating_add(u64::try_from(ts_now.tv_nsec()).unwrap_or(0));
    let target_ns = now_ns + 20_000_000;
    let target_sec = target_ns / 1_000_000_000;
    let target_nsec = (target_ns % 1_000_000_000) as u32;
    fifo.set_barrier();
    commit_timer.set_timestamp((target_sec >> 32) as u32, target_sec as u32, target_nsec);
    tl.surface.attach(Some(&buf_fifo.wl_buffer), 0, 0);
    tl.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    tl.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost receives forwarded wp_fifo_v1 set_barrier and wp_commit_timing_v1 timestamp",
        |h| h.host.host_fifo_counts().0 >= 1 && !h.host.host_commit_timing_timestamps().is_empty(),
    );
    for &(_sec, nsec) in h.host.host_commit_timing_timestamps() {
        assert!(nsec < 1_000_000_000, "invalid host tv_nsec: {nsec}");
    }

    // 7. End-to-end host VRR (`refresh == 0`): when MockHost reports
    //    `refresh == 0` on `wp_presentation_feedback`, `wprsc` forwards
    //    `Event::OutputPresentationFeedback` and `wprsd` switches the remote
    //    client's `presented.refresh` to `0` (`Refresh::Unknown`).
    h.host.set_host_presentation_refresh_override(Some(0));
    // Trigger an output update so `wprsc` resets its presentation probe throttle
    // immediately rather than sleeping 250 ms in the test.
    h.host.set_default_output_refresh(120_000);
    let before_probes = h.host.host_presentation_feedback_count();
    let frame_vrr_probe_pixels = make_pattern_frame(w, h_px, 41);
    let buf_vrr_probe = h.app.create_shm_buffer(
        w as i32,
        h_px as i32,
        wl_shm::Format::Argb8888,
        &frame_vrr_probe_pixels,
    );
    tl.surface.attach(Some(&buf_vrr_probe.wl_buffer), 0, 0);
    tl.surface.damage_buffer(0, 0, w as i32, h_px as i32);
    tl.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "MockHost delivers VRR (refresh=0) presentation probe and wprsd receives it",
        |h| h.host.host_presentation_feedback_count() > before_probes,
    );
    // Wait for `Event::OutputPresentationFeedback` to reach `wprsd`, then commit
    // and assert the remote app observes `refresh == 0` (`Refresh::Unknown`).
    let vrr_deadline = Instant::now() + DEFAULT_TIMEOUT;
    let mut saw_vrr_refresh_zero = false;
    let mut vrr_seed = 42u8;
    while !saw_vrr_refresh_zero && Instant::now() < vrr_deadline {
        vrr_seed = vrr_seed.wrapping_add(1);
        let p = make_pattern_frame(w, h_px, vrr_seed);
        let b = h
            .app
            .create_shm_buffer(w as i32, h_px as i32, wl_shm::Format::Argb8888, &p);
        let (_fb_vrr, rec_vrr) = h.app.request_presentation_feedback(&tl.surface);
        tl.surface.attach(Some(&b.wl_buffer), 0, 0);
        tl.surface.damage_buffer(0, 0, w as i32, h_px as i32);
        tl.surface.commit();
        h.app.flush();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "VRR probe frame receives presentation feedback",
            |_| rec_vrr.lock().unwrap().outcome.is_some(),
        );
        if matches!(
            rec_vrr.lock().unwrap().outcome,
            Some(AppPresentationOutcome::Presented { refresh: 0, .. })
        ) {
            saw_vrr_refresh_zero = true;
        }
    }
    assert!(
        saw_vrr_refresh_zero,
        "wprsd must propagate host VRR refresh == 0 to remote wp_presentation_feedback"
    );

    fifo.destroy();
    commit_timer.destroy();
    let _ = (
        seq_144,
        out_id,
        buf1,
        buf_a,
        buf_b,
        buf_144,
        buf_fifo,
        buf_vrr_probe,
    );
}

#[test]
#[cfg(not(miri))]
fn e2e_ungrab_chord_combo_and_double_tap_shortcuts_inhibit_and_pointer_constraints() {
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::WprscInfo;

    const KEY_LEFTCTRL: u32 = 29;
    const KEY_A: u32 = 30;
    const KEY_G: u32 = 34;
    const KEY_LEFTSHIFT: u32 = 42;
    const KEY_B: u32 = 48;
    const KEY_LEFTALT: u32 = 56;
    const KEY_RIGHTCTRL: u32 = 97;

    // Part 1: Default `Ctrl+Alt+Shift+G` chord toggles remote shortcuts inhibit
    // + persistent pointer lock on toplevel A, and local forced-grab override
    // on un-inhibited toplevel B without leaking swallowed keystrokes or
    // emitting spurious `KeyboardShortcutsInhibitEvent`s for local overrides.
    let mut h = E2eHarness::new("ungrab-chord-combo", ClientOptions::default());
    let wprsc_ctrl = h.temp_dir_path().join("wprsc-ungrab-ctrl.sock");
    let _wprsc_ctrl_guard = h.client.as_ref().unwrap().start_control_socket(&wprsc_ctrl);

    let frame_a = make_pattern_frame(160, 120, 41);
    let frame_b = make_pattern_frame(160, 120, 42);
    let (tl_a, _buf_a) = map_initial_toplevel(
        &mut h,
        "Nested A",
        "org.wprs.e2e.ungrab.a",
        None,
        160,
        120,
        &frame_a,
    );
    let (tl_b, _buf_b) = map_initial_toplevel(
        &mut h,
        "Nested B",
        "org.wprs.e2e.ungrab.b",
        None,
        160,
        120,
        &frame_b,
    );
    let host_a = h.host.toplevel_surface(0);
    let host_b = h.host.toplevel_surface(1);
    let app_a_id = tl_a.surface.id();
    let app_b_id = tl_b.surface.id();

    let inh_a = h.app.inhibit_keyboard_shortcuts(&tl_a.surface, 1);
    let lock_a = h.app.lock_pointer(
        &tl_a.surface,
        None,
        zwp_pointer_constraints_v1::Lifetime::Persistent,
        10,
    );
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives shortcuts inhibitor and persistent pointer lock on toplevel A",
        |h| {
            h.host.is_surface_keyboard_shortcuts_inhibited(&host_a)
                && h.host.pointer_constraint(&host_a).is_some_and(|rec| {
                    rec.kind == PointerConstraintKind::Locked
                        && rec.lifetime == PointerConstraintLifetime::Persistent
                })
        },
    );
    h.host.activate_keyboard_shortcuts_inhibitor(&host_a);
    h.host
        .pointer_enter_and_activate_constraint(&host_a, 40.0, 40.0);
    h.host.keyboard_focus(Some(&host_a));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app sees active shortcuts inhibit, active pointer lock, and keyboard focus on A",
        |h| {
            h.app.state.keyboard_shortcuts_inhibit_events
                == vec![AppKeyboardShortcutsInhibitEvent {
                    tag: 1,
                    kind: AppKeyboardShortcutsInhibitEventKind::Active,
                }]
                && h.app.state.pointer_constraint_events.len() == 1
                && h.app.state.pointer_constraint_events[0].kind
                    == AppPointerConstraintEventKind::Locked
                && h.app.state.keyboard_events.iter().any(|ev| {
                    matches!(
                        ev,
                        AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_a_id
                    )
                })
        },
    );
    h.app.state.keyboard_shortcuts_inhibit_events.clear();
    h.app.state.pointer_constraint_events.clear();
    h.app.state.keyboard_events.clear();

    // Trigger `Ctrl+Alt+Shift+G` (including a synthetic repeat of G) + sentinel `KEY_A`.
    h.host.keyboard_key(KEY_LEFTCTRL, true);
    h.host.keyboard_key(KEY_LEFTALT, true);
    h.host.keyboard_key(KEY_LEFTSHIFT, true);
    h.host.keyboard_key(KEY_G, true);
    h.host.keyboard_repeat_key(&host_a, KEY_G);
    h.host.keyboard_key(KEY_G, false);
    h.host.keyboard_key(KEY_LEFTSHIFT, false);
    h.host.keyboard_key(KEY_LEFTALT, false);
    h.host.keyboard_key(KEY_LEFTCTRL, false);
    h.host.keyboard_key(KEY_A, true);
    h.host.keyboard_key(KEY_A, false);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "ungrab chord releases host inhibitor + pointer lock, updates title, and forwards sentinel",
        |h| {
            !h.host.is_surface_keyboard_shortcuts_inhibited(&host_a)
                && h.host.pointer_constraint(&host_a).is_none()
                && h.host.toplevel_title(0).as_deref() == Some("Nested A [ungrabbed]")
                && h.app.state.keyboard_shortcuts_inhibit_events
                    == vec![AppKeyboardShortcutsInhibitEvent {
                        tag: 1,
                        kind: AppKeyboardShortcutsInhibitEventKind::Inactive,
                    }]
                && h.app.state.pointer_constraint_events.len() == 1
                && h.app.state.pointer_constraint_events[0].kind
                    == AppPointerConstraintEventKind::Unlocked
                && h.app.state.keyboard_events.iter().any(|ev| {
                    matches!(
                        ev,
                        AppKeyboardEvent::Key {
                            key: KEY_A,
                            pressed: false,
                            ..
                        }
                    )
                })
        },
    );
    assert!(
        !h.app
            .state
            .keyboard_events
            .iter()
            .any(|ev| matches!(ev, AppKeyboardEvent::Key { key: KEY_G, .. })),
        "swallowed chord key G (press/repeat/release) must never reach RemoteApp: {:?}",
        h.app.state.keyboard_events
    );

    let info_escaped_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: false,
        })
        .unwrap(),
    )
    .expect("WprscControlRequest::Info while escaped must succeed");
    let info_escaped: WprscInfo =
        serde_json::from_str(&info_escaped_json).expect("WprscInfo JSON must deserialize");
    assert_eq!(info_escaped.ungrab_chord, "Ctrl+Alt+Shift+G");
    assert_eq!(info_escaped.escaped_toplevels, 1);
    assert_eq!(info_escaped.shortcuts_inhibited_toplevels, 0);

    // Session lock -> unlock must keep escaped toplevel A suppressed.
    h.client.as_mut().unwrap().state.set_session_locked(true);
    h.pump_until(DEFAULT_TIMEOUT, "server observes session lock", |h| {
        h.server.state().is_session_locked()
    });
    h.client.as_mut().unwrap().state.set_session_locked(false);
    h.pump_until(DEFAULT_TIMEOUT, "server observes session unlock", |h| {
        !h.server.state().is_session_locked()
    });
    h.host.keyboard_key(KEY_B, true);
    h.host.keyboard_key(KEY_B, false);
    h.pump_until(DEFAULT_TIMEOUT, "post-unlock sentinel B arrives", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_B,
                    pressed: false,
                    ..
                }
            )
        })
    });
    assert!(!h.host.is_surface_keyboard_shortcuts_inhibited(&host_a));
    assert!(h.host.pointer_constraint(&host_a).is_none());

    // Trigger `Ctrl+Alt+Shift+G` again -> re-grabs remote inhibitor + persistent pointer lock.
    h.app.state.keyboard_shortcuts_inhibit_events.clear();
    h.app.state.pointer_constraint_events.clear();
    h.app.state.keyboard_events.clear();
    h.host.keyboard_key(KEY_LEFTCTRL, true);
    h.host.keyboard_key(KEY_LEFTALT, true);
    h.host.keyboard_key(KEY_LEFTSHIFT, true);
    h.host.keyboard_key(KEY_G, true);
    h.host.keyboard_key(KEY_G, false);
    h.host.keyboard_key(KEY_LEFTSHIFT, false);
    h.host.keyboard_key(KEY_LEFTALT, false);
    h.host.keyboard_key(KEY_LEFTCTRL, false);
    h.host.keyboard_key(KEY_A, true);
    h.host.keyboard_key(KEY_A, false);

    h.pump_until(
        DEFAULT_TIMEOUT,
        "re-grab restores host shortcuts inhibitor, persistent pointer lock, and clean title",
        |h| {
            h.host.is_surface_keyboard_shortcuts_inhibited(&host_a)
                && h.host.pointer_constraint(&host_a).is_some()
                && h.host.toplevel_title(0).as_deref() == Some("Nested A")
                && h.app.state.keyboard_events.iter().any(|ev| {
                    matches!(
                        ev,
                        AppKeyboardEvent::Key {
                            key: KEY_A,
                            pressed: false,
                            ..
                        }
                    )
                })
        },
    );
    assert!(
        !h.app
            .state
            .keyboard_events
            .iter()
            .any(|ev| matches!(ev, AppKeyboardEvent::Key { key: KEY_G, .. })),
        "re-grab chord key G must also be swallowed"
    );
    h.host.activate_keyboard_shortcuts_inhibitor(&host_a);
    h.host.activate_pointer_constraint(&host_a);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app sees re-activated shortcuts inhibit and pointer lock on A",
        |h| {
            h.app.state.keyboard_shortcuts_inhibit_events
                == vec![AppKeyboardShortcutsInhibitEvent {
                    tag: 1,
                    kind: AppKeyboardShortcutsInhibitEventKind::Active,
                }]
                && h.app.state.pointer_constraint_events.len() == 1
                && h.app.state.pointer_constraint_events[0].kind
                    == AppPointerConstraintEventKind::Locked
        },
    );

    // Focus un-inhibited toplevel B and engage local ForcedGrabbed via chord.
    h.app.state.keyboard_shortcuts_inhibit_events.clear();
    h.app.state.keyboard_events.clear();
    h.host.keyboard_focus(Some(&host_b));
    h.pump_until(DEFAULT_TIMEOUT, "keyboard focus moves to B", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_b_id
            )
        })
    });
    h.host.keyboard_key(KEY_LEFTCTRL, true);
    h.host.keyboard_key(KEY_LEFTALT, true);
    h.host.keyboard_key(KEY_LEFTSHIFT, true);
    h.host.keyboard_key(KEY_G, true);
    h.host.keyboard_key(KEY_G, false);
    h.host.keyboard_key(KEY_LEFTSHIFT, false);
    h.host.keyboard_key(KEY_LEFTALT, false);
    h.host.keyboard_key(KEY_LEFTCTRL, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "local ForcedGrabbed inhibits shortcuts on host B and appends [grabbed] title suffix",
        |h| {
            h.host.is_surface_keyboard_shortcuts_inhibited(&host_b)
                && h.host.toplevel_title(1).as_deref() == Some("Nested B [grabbed]")
        },
    );
    h.host.activate_keyboard_shortcuts_inhibitor(&host_b);
    h.host.keyboard_key(KEY_A, true);
    h.host.keyboard_key(KEY_A, false);
    h.pump_until(DEFAULT_TIMEOUT, "sentinel A on locally grabbed B", |h| {
        h.app.state.keyboard_events.iter().any(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_A,
                    pressed: false,
                    ..
                }
            )
        })
    });
    assert!(
        h.app.state.keyboard_shortcuts_inhibit_events.is_empty(),
        "local ForcedGrabbed inhibitor must never emit KeyboardShortcutsInhibitEvent to RemoteApp"
    );

    let info_grabbed_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: false,
        })
        .unwrap(),
    )
    .expect("WprscControlRequest::Info while B is locally grabbed must succeed");
    let info_grabbed: WprscInfo =
        serde_json::from_str(&info_grabbed_json).expect("WprscInfo JSON must deserialize");
    assert_eq!(info_grabbed.escaped_toplevels, 0);
    assert_eq!(info_grabbed.shortcuts_inhibited_toplevels, 2);

    // Toggle B off -> destroys local host inhibitor and restores clean title
    // (does not leave a non-remote-grabbed window stuck in `Escaped`).
    h.host.keyboard_key(KEY_LEFTCTRL, true);
    h.host.keyboard_key(KEY_LEFTALT, true);
    h.host.keyboard_key(KEY_LEFTSHIFT, true);
    h.host.keyboard_key(KEY_G, true);
    h.host.keyboard_key(KEY_G, false);
    h.host.keyboard_key(KEY_LEFTSHIFT, false);
    h.host.keyboard_key(KEY_LEFTALT, false);
    h.host.keyboard_key(KEY_LEFTCTRL, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "toggling locally grabbed B off releases host inhibitor and restores clean title",
        |h| {
            !h.host.is_surface_keyboard_shortcuts_inhibited(&host_b)
                && h.host.toplevel_title(1).as_deref() == Some("Nested B")
        },
    );
    assert!(h.app.state.keyboard_shortcuts_inhibit_events.is_empty());

    // Pointer-constraint-only window B (no remote shortcuts inhibit):
    // escape releases pointer lock -> `[ungrabbed]`, re-grab restores ONLY the
    // pointer lock -> clean `"Nested B"` without creating a spurious shortcuts
    // inhibitor.
    let lock_b = h.app.lock_pointer(
        &tl_b.surface,
        None,
        zwp_pointer_constraints_v1::Lifetime::Persistent,
        11,
    );
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host receives persistent pointer lock on un-inhibited toplevel B",
        |h| {
            h.host.pointer_constraint(&host_b).is_some_and(|rec| {
                rec.kind == PointerConstraintKind::Locked
                    && rec.lifetime == PointerConstraintLifetime::Persistent
            })
        },
    );
    h.host
        .pointer_enter_and_activate_constraint(&host_b, 20.0, 20.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app observes active pointer lock on B",
        |h| {
            h.app
                .state
                .pointer_constraint_events
                .iter()
                .any(|ev| ev.tag == 11 && ev.kind == AppPointerConstraintEventKind::Locked)
        },
    );
    h.app.state.pointer_constraint_events.clear();
    h.host.keyboard_key(KEY_LEFTCTRL, true);
    h.host.keyboard_key(KEY_LEFTALT, true);
    h.host.keyboard_key(KEY_LEFTSHIFT, true);
    h.host.keyboard_key(KEY_G, true);
    h.host.keyboard_key(KEY_G, false);
    h.host.keyboard_key(KEY_LEFTSHIFT, false);
    h.host.keyboard_key(KEY_LEFTALT, false);
    h.host.keyboard_key(KEY_LEFTCTRL, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "escape chord releases pointer-lock-only B and sets [ungrabbed]",
        |h| {
            h.host.pointer_constraint(&host_b).is_none()
                && !h.host.is_surface_keyboard_shortcuts_inhibited(&host_b)
                && h.host.toplevel_title(1).as_deref() == Some("Nested B [ungrabbed]")
                && h.app
                    .state
                    .pointer_constraint_events
                    .iter()
                    .any(|ev| ev.tag == 11 && ev.kind == AppPointerConstraintEventKind::Unlocked)
        },
    );
    h.host.keyboard_key(KEY_LEFTCTRL, true);
    h.host.keyboard_key(KEY_LEFTALT, true);
    h.host.keyboard_key(KEY_LEFTSHIFT, true);
    h.host.keyboard_key(KEY_G, true);
    h.host.keyboard_key(KEY_G, false);
    h.host.keyboard_key(KEY_LEFTSHIFT, false);
    h.host.keyboard_key(KEY_LEFTALT, false);
    h.host.keyboard_key(KEY_LEFTCTRL, false);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "re-grab on pointer-lock-only B restores pointer lock and clean title without shortcuts inhibit",
        |h| {
            h.host.pointer_constraint(&host_b).is_some()
                && !h.host.is_surface_keyboard_shortcuts_inhibited(&host_b)
                && h.host.toplevel_title(1).as_deref() == Some("Nested B")
        },
    );
    lock_b.destroy();

    // Destroy B and disconnect client: all host proxies tear down cleanly with zero errors.
    tl_b.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "toplevel B destroyed on host", |h| {
        h.host.toplevel_count() == 1
    });
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "client disconnect tears down remaining host inhibitor and pointer lock",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.host.active_keyboard_shortcuts_inhibitor_count() == 0
                && h.host.state.pc_constraints.is_empty()
        },
    );
    assert_eq!(h.host.state.ksi_destroyed_after_surface, 0);
    assert_eq!(h.host.state.ksi_already_inhibited_errors, 0);
    assert_eq!(h.host.state.pc_destroyed_after_surface, 0);
    assert_eq!(h.host.state.pc_already_constrained_errors, 0);
    drop((inh_a, lock_a, tl_a));

    // Part 2: `Right-Ctrl` double-tap cancels on intervening keys, swallows
    // the second tap + repeats, marks a `Oneshot` pointer lock defunct on
    // escape, and restores only the remote shortcuts inhibitor on re-grab.
    let mut h_dt = E2eHarness::new(
        "ungrab-chord-double-tap",
        ClientOptions {
            ungrab_chord: UngrabChord::DoubleTap(DoubleTapKey::RightCtrl),
            ..ClientOptions::default()
        },
    );
    let frame_dt = make_pattern_frame(160, 120, 43);
    let (tl_dt, _buf_dt) = map_initial_toplevel(
        &mut h_dt,
        "Double Tap",
        "org.wprs.e2e.ungrab.dt",
        None,
        160,
        120,
        &frame_dt,
    );
    let host_dt = h_dt.host.toplevel_surface(0);
    let app_dt_id = tl_dt.surface.id();

    let inh_dt = h_dt.app.inhibit_keyboard_shortcuts(&tl_dt.surface, 20);
    let lock_oneshot = h_dt.app.lock_pointer(
        &tl_dt.surface,
        None,
        zwp_pointer_constraints_v1::Lifetime::Oneshot,
        21,
    );
    h_dt.app.flush();

    h_dt.pump_until(
        DEFAULT_TIMEOUT,
        "host receives inhibitor and oneshot pointer lock",
        |h| {
            h.host.is_surface_keyboard_shortcuts_inhibited(&host_dt)
                && h.host.pointer_constraint(&host_dt).is_some_and(|rec| {
                    rec.kind == PointerConstraintKind::Locked
                        && rec.lifetime == PointerConstraintLifetime::Oneshot
                })
        },
    );
    h_dt.host.activate_keyboard_shortcuts_inhibitor(&host_dt);
    h_dt.host
        .pointer_enter_and_activate_constraint(&host_dt, 30.0, 30.0);
    h_dt.host.keyboard_focus(Some(&host_dt));
    h_dt.pump_until(
        DEFAULT_TIMEOUT,
        "remote app observes active inhibitor, active oneshot lock, and focus",
        |h| {
            h.app.state.keyboard_shortcuts_inhibit_events
                == vec![AppKeyboardShortcutsInhibitEvent {
                    tag: 20,
                    kind: AppKeyboardShortcutsInhibitEventKind::Active,
                }]
                && h.app.state.pointer_constraint_events.len() == 1
                && h.app.state.pointer_constraint_events[0].kind
                    == AppPointerConstraintEventKind::Locked
                && h.app.state.keyboard_events.iter().any(|ev| {
                    matches!(
                        ev,
                        AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_dt_id
                    )
                })
        },
    );
    h_dt.app.state.keyboard_shortcuts_inhibit_events.clear();
    h_dt.app.state.pointer_constraint_events.clear();
    h_dt.app.state.keyboard_events.clear();

    // Tap 1 + intervening KEY_B cancels pending tap; next single tap must NOT ungrab.
    h_dt.host.keyboard_key(KEY_RIGHTCTRL, true);
    h_dt.host.keyboard_key(KEY_RIGHTCTRL, false);
    h_dt.host.keyboard_key(KEY_B, true);
    h_dt.host.keyboard_key(KEY_B, false);
    h_dt.host.keyboard_key(KEY_RIGHTCTRL, true);
    h_dt.host.keyboard_key(KEY_RIGHTCTRL, false);
    h_dt.pump_until(
        DEFAULT_TIMEOUT,
        "two single Right-Ctrl taps separated by B reach RemoteApp without ungrabbing",
        |h| {
            let rctrl_releases = h
                .app
                .state
                .keyboard_events
                .iter()
                .filter(|ev| {
                    matches!(
                        ev,
                        AppKeyboardEvent::Key {
                            key: KEY_RIGHTCTRL,
                            pressed: false,
                            ..
                        }
                    )
                })
                .count();
            rctrl_releases == 2
        },
    );
    assert!(h_dt.host.is_surface_keyboard_shortcuts_inhibited(&host_dt));
    assert!(h_dt.host.pointer_constraint(&host_dt).is_some());

    // Immediate second tap of Right-Ctrl (within 400 ms) + repeat + sentinel KEY_A.
    h_dt.host.keyboard_key(KEY_RIGHTCTRL, true);
    h_dt.host.keyboard_repeat_key(&host_dt, KEY_RIGHTCTRL);
    h_dt.host.keyboard_key(KEY_RIGHTCTRL, false);
    h_dt.host.keyboard_key(KEY_A, true);
    h_dt.host.keyboard_key(KEY_A, false);
    h_dt.pump_until(
        DEFAULT_TIMEOUT,
        "Right-Ctrl double-tap ungrabs, swallows second tap, and deactivates oneshot lock",
        |h| {
            !h.host.is_surface_keyboard_shortcuts_inhibited(&host_dt)
                && h.host.pointer_constraint(&host_dt).is_none()
                && h.host.toplevel_title(0).as_deref() == Some("Double Tap [ungrabbed]")
                && h.app.state.keyboard_shortcuts_inhibit_events
                    == vec![AppKeyboardShortcutsInhibitEvent {
                        tag: 20,
                        kind: AppKeyboardShortcutsInhibitEventKind::Inactive,
                    }]
                && h.app.state.pointer_constraint_events.len() == 1
                && h.app.state.pointer_constraint_events[0].kind
                    == AppPointerConstraintEventKind::Unlocked
                && h.app.state.keyboard_events.iter().any(|ev| {
                    matches!(
                        ev,
                        AppKeyboardEvent::Key {
                            key: KEY_A,
                            pressed: false,
                            ..
                        }
                    )
                })
        },
    );
    let rctrl_presses = h_dt
        .app
        .state
        .keyboard_events
        .iter()
        .filter(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_RIGHTCTRL,
                    pressed: true,
                    ..
                }
            )
        })
        .count();
    let rctrl_releases = h_dt
        .app
        .state
        .keyboard_events
        .iter()
        .filter(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Key {
                    key: KEY_RIGHTCTRL,
                    pressed: false,
                    ..
                }
            )
        })
        .count();
    assert_eq!(
        rctrl_presses, 2,
        "triggering second tap press must be swallowed"
    );
    assert_eq!(
        rctrl_releases, 2,
        "triggering second tap repeat and release must be swallowed"
    );

    // Double-tap again -> restores shortcuts inhibitor, while defunct Oneshot stays gone.
    h_dt.host.keyboard_key(KEY_RIGHTCTRL, true);
    h_dt.host.keyboard_key(KEY_RIGHTCTRL, false);
    h_dt.host.keyboard_key(KEY_RIGHTCTRL, true);
    h_dt.host.keyboard_key(KEY_RIGHTCTRL, false);
    h_dt.pump_until(
        DEFAULT_TIMEOUT,
        "second double-tap restores shortcuts inhibitor while oneshot lock remains defunct",
        |h| {
            h.host.is_surface_keyboard_shortcuts_inhibited(&host_dt)
                && h.host.toplevel_title(0).as_deref() == Some("Double Tap")
        },
    );
    assert!(
        h_dt.host.pointer_constraint(&host_dt).is_none(),
        "defunct Oneshot pointer lock must not re-materialize on re-grab"
    );

    h_dt.disconnect_client();
    h_dt.pump_until(
        DEFAULT_TIMEOUT,
        "double-tap client disconnect cleans up host proxies",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.host.active_keyboard_shortcuts_inhibitor_count() == 0
                && h.host.state.pc_constraints.is_empty()
        },
    );
    assert_eq!(h_dt.host.state.ksi_destroyed_after_surface, 0);
    assert_eq!(h_dt.host.state.ksi_already_inhibited_errors, 0);
    assert_eq!(h_dt.host.state.pc_destroyed_after_surface, 0);
    assert_eq!(h_dt.host.state.pc_already_constrained_errors, 0);
    drop((inh_dt, lock_oneshot, tl_dt));
}

#[test]
#[cfg(not(miri))]
fn e2e_fullscreen_flag_ctl_and_xdg_session_per_monitor_placement() {
    use wprs_protocol::control_server::FullscreenAction;
    use wprs_protocol::control_server::SetFullscreenResponse;
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::WprscInfo;

    let state_root = IsolatedStateDir::new("fullscreen-xdg-session");
    let server_state_dir = state_root.path().join("wprsd-state");
    let client_state_dir = state_root.path().join("wprsc-state");

    let make_client_options = || ClientOptions {
        fullscreen: true,
        border_color: HostColor::Auto,
        border_width: BorderWidth::new(4).unwrap(),
        state_dir: Some(client_state_dir.clone()),
        desktop_env: "GNOME".to_owned(),
        ..ClientOptions::default()
    };

    // 1. Multi-output MockHost (`MOCK-1` 1920x1080, `MOCK-2` 1280x720) with
    //    `--fullscreen` and auto-reconnect enabled.
    let mut host = MockHost::new();
    let (_out2, _out2_global) = host.add_extra_output("MOCK-2");
    let mut h = E2eHarness::with_auto_reconnect_mock_host_and_state_dir(
        "fullscreen-xdg-session",
        make_client_options(),
        true,
        host,
        Duration::from_millis(20),
        Some(server_state_dir),
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc #1 receives xdg_session_v1.created",
        |h| {
            h.client
                .as_ref()
                .and_then(|c| c.state.host_session_id())
                .is_some()
        },
    );
    let session_id = h
        .client
        .as_ref()
        .unwrap()
        .state
        .host_session_id()
        .unwrap()
        .to_owned();

    let wprsc_ctrl = h.temp_dir_path().join("wprsc-fullscreen-ctrl.sock");
    let wprsc_ctrl_guard = h.client.as_ref().unwrap().start_control_socket(&wprsc_ctrl);

    // 2. Map W1: `restore_toplevel` runs before initial commit AND pre-commit
    //    `set_fullscreen(None)` (output == None) puts W1 into Fullscreen with
    //    host border strips suppressed.
    let frame1 = make_pattern_frame(320, 200, 61);
    let (w1, _buf1) = map_initial_toplevel(
        &mut h,
        "Nested Desktop",
        "org.wprs.e2e.fullscreen",
        None,
        320,
        200,
        &frame1,
    );
    let w1_xdg_id = w1.xdg_surface.id();
    let host_w1_id = h.host.toplevel_surface_id(0);

    assert_eq!(h.host.state.xdg_session_restore_toplevel_calls.len(), 1);
    let (w1_key, before_initial_commit) =
        h.host.state.xdg_session_restore_toplevel_calls[0].clone();
    assert!(
        before_initial_commit,
        "restore_toplevel must precede initial wl_surface.commit()"
    );
    assert_eq!(
        h.host.fullscreen_requests(),
        &[(host_w1_id.clone(), None, true)],
        "--fullscreen must pass output=None so the compositor chooses/restores monitor placement"
    );
    assert!(h.host.toplevel_is_fullscreen(0));
    assert_eq!(h.host.toplevel_output_name(0).as_deref(), Some("MOCK-1"));
    assert_eq!(
        h.host.toplevel_child_surface_count(0),
        0,
        "fullscreen must suppress host border strips"
    );
    assert!(
        h.app.state.toplevel_configures.iter().any(|cfg| {
            cfg.xdg_surface_id == w1_xdg_id
                && cfg.width == 1920
                && cfg.height == 1080
                && cfg.states.contains(&client_xdg_toplevel::State::Fullscreen)
        }),
        "remote app must receive initial fullscreen configure"
    );

    let info_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: false,
        })
        .unwrap(),
    )
    .expect("WprscControlRequest::Info must succeed");
    let info: WprscInfo =
        serde_json::from_str(&info_json).expect("WprscInfo JSON must deserialize");
    assert!(info.fullscreen);

    // 3. Runtime `wprs ctl` fullscreen Off -> Toggle (On) -> On (idempotent).
    h.app.state.toplevel_configures.clear();
    let off_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetFullscreen {
            action: FullscreenAction::Off,
        })
        .unwrap(),
    )
    .expect("SetFullscreen Off must succeed");
    let off_resp: SetFullscreenResponse =
        serde_json::from_str(&off_json).expect("SetFullscreenResponse JSON must deserialize");
    assert_eq!(
        off_resp,
        SetFullscreenResponse {
            enabled: false,
            updated_toplevels: 1,
        }
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "SetFullscreen Off unfullscreens host toplevel, notifies RemoteApp, and shows border strips",
        |h| {
            !h.host.toplevel_is_fullscreen(0)
                && h.host.toplevel_child_surface_count(0) == 4
                && (0..4).all(|i| {
                    let id = h.host.toplevel_child_surface(0, i).id();
                    h.host
                        .surface_record(&id)
                        .is_some_and(|rec| rec.single_pixel_buffer.is_some())
                })
                && h.app.state.toplevel_configures.iter().any(|cfg| {
                    cfg.xdg_surface_id == w1_xdg_id
                        && !cfg.states.contains(&client_xdg_toplevel::State::Fullscreen)
                })
        },
    );
    let border_ids: Vec<_> = (0..4)
        .map(|i| h.host.toplevel_child_surface(0, i).id())
        .collect();

    h.app.state.toplevel_configures.clear();
    let toggle_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetFullscreen {
            action: FullscreenAction::Toggle,
        })
        .unwrap(),
    )
    .expect("SetFullscreen Toggle (to On) must succeed");
    let toggle_resp: SetFullscreenResponse =
        serde_json::from_str(&toggle_json).expect("SetFullscreenResponse JSON must deserialize");
    assert_eq!(
        toggle_resp,
        SetFullscreenResponse {
            enabled: true,
            updated_toplevels: 1,
        }
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "SetFullscreen Toggle re-enables fullscreen on host, notifies RemoteApp, and hides borders",
        |h| {
            h.host.toplevel_is_fullscreen(0)
                && border_ids.iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.single_pixel_buffer.is_none())
                })
                && h.app.state.toplevel_configures.iter().any(|cfg| {
                    cfg.xdg_surface_id == w1_xdg_id
                        && cfg.states.contains(&client_xdg_toplevel::State::Fullscreen)
                })
        },
    );
    assert_eq!(
        h.host.fullscreen_requests(),
        &[
            (host_w1_id.clone(), None, true),
            (host_w1_id.clone(), None, false),
            (host_w1_id.clone(), None, true),
        ]
    );

    let on_json = send_control_while_pumping(
        &mut h,
        &wprsc_ctrl,
        serde_json::to_string(&WprscControlRequest::SetFullscreen {
            action: FullscreenAction::On,
        })
        .unwrap(),
    )
    .expect("SetFullscreen On (idempotent) must succeed");
    let on_resp: SetFullscreenResponse =
        serde_json::from_str(&on_json).expect("SetFullscreenResponse JSON must deserialize");
    assert_eq!(
        on_resp,
        SetFullscreenResponse {
            enabled: true,
            updated_toplevels: 1,
        }
    );

    // 4. In-place auto-reconnect across stall timeout: wprsd resyncs
    //    `fullscreen: None`, and client-requested fullscreen MUST stay intact.
    let fs_reqs_before_stall = h.host.fullscreen_requests().len();
    let commits_before_stall = h.host.toplevel_buffer(0).unwrap().commit_count;
    let t0 = BootTime::now();
    assert_eq!(
        h.client.as_mut().unwrap().state.drive_heartbeat_tick(t0),
        HeartbeatTickAction::Continue,
    );
    assert_eq!(
        h.client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(t0 + constants::STALL_TIMEOUT),
        HeartbeatTickAction::TimedOut,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "in-place auto-reconnect completes and keeps client fullscreen intact",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.connected_sessions() == 2
                && !client.state.is_transport_closed()
                && client.state.initial_sync_completed_sessions() >= 2
                && client.state.preserved_surface_count() == 0
                && h.host.toplevel_count() == 1
                && h.host.toplevel_surface_id(0) == host_w1_id
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|b| b.commit_count > commits_before_stall)
        },
    );
    assert!(
        h.host.toplevel_is_fullscreen(0),
        "in-place reconnect must not undo client-requested fullscreen"
    );
    assert!(
        !h.host.fullscreen_requests()[fs_reqs_before_stall..]
            .iter()
            .any(|(_, _, is_fs)| !*is_fs),
        "reconnect resync must not emit unset_fullscreen"
    );

    // 5. Persist saved placement on `MOCK-2` (1280x720) with a compositor that
    //    overrides pre-commit fullscreen during `restore_toplevel`, detach
    //    wprsc #1, and start fresh wprsc #2 with `--fullscreen`.
    h.host.set_saved_toplevel_output_placement(
        &session_id,
        &w1_key,
        Some((800, 600)),
        Some("MOCK-2"),
        true,
    );
    drop(wprsc_ctrl_guard);
    h.disconnect_client();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc #1 detaches cleanly and closes host xdg_session_v1",
        |h| {
            !h.server.state().serializer.other_end_connected()
                && h.host.state.xdg_session_destroyed_count == 1
                && h.host.toplevel_count() == 0
        },
    );

    h.app.state.toplevel_configures.clear();
    let fs_reqs_before_restart = h.host.fullscreen_requests().len();
    let restore_calls_before_restart = h.host.state.xdg_session_restore_toplevel_calls.len();
    h.reconnect_client_on_same_host(make_client_options());
    h.pump_until(
        DEFAULT_TIMEOUT,
        "wprsc #2 restores W1 on MOCK-2 and re-applies fullscreen(None) onto MOCK-2 (1280x720)",
        |h| {
            let client = h.client.as_ref().unwrap();
            client.state.initial_sync_completed_sessions() >= 1
                && client.state.restored_toplevel_count() == 1
                && h.host.toplevel_count() == 1
                && h.host.state.xdg_session_restored_count == 1
                && h.host.state.xdg_toplevel_session_restored_event_count == 1
                && h.host.toplevel_is_fullscreen(0)
                && h.host.toplevel_output_name(0).as_deref() == Some("MOCK-2")
                && h.app.state.toplevel_configures.iter().any(|cfg| {
                    cfg.xdg_surface_id == w1_xdg_id
                        && cfg.width == 1280
                        && cfg.height == 720
                        && cfg.states.contains(&client_xdg_toplevel::State::Fullscreen)
                })
        },
    );

    let new_restore_calls =
        &h.host.state.xdg_session_restore_toplevel_calls[restore_calls_before_restart..];
    assert_eq!(new_restore_calls, &[(w1_key, true)]);

    let host_w1_restarted_id = h.host.toplevel_surface_id(0);
    let new_fs_reqs = &h.host.fullscreen_requests()[fs_reqs_before_restart..];
    assert_eq!(
        new_fs_reqs,
        &[
            (host_w1_restarted_id.clone(), None, true),
            (host_w1_restarted_id, None, true),
        ],
        "wprsc #2 must issue initial set_fullscreen(None) plus exactly one post-restore retry without hardcoding an output"
    );
    assert_eq!(
        h.host.toplevel_output_name(0).as_deref(),
        Some("MOCK-2"),
        "restored toplevel must stay on MOCK-2 rather than snapping back to MOCK-1"
    );
    assert_eq!(h.host.toplevel_child_surface_count(0), 0);
    assert_eq!(h.host.total_xdg_session_protocol_errors(), 0);
    drop(w1);
}

#[test]
#[cfg(not(miri))]
fn e2e_client_fullscreen_deterministic_multi_output_pinning_and_inhibit_shortcuts() {
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::WprscInfo;

    let mut host = MockHost::new();
    // Simulate a kiosk compositor like labwc/sway without `xdg_session_manager_v1`
    // and add a second output spatially to the LEFT of `MOCK-1` (0, 0) so
    // layout order (`MOCK-LEFT` then `MOCK-1`) differs from registry ID order.
    host.remove_xdg_session_manager_global();
    let (_left_out, left_global) = host.add_extra_output_at("MOCK-LEFT", (-1280, 0));

    let mut h = E2eHarness::with_auto_reconnect_mock_host_and_state_dir(
        "multi-output-pin",
        ClientOptions {
            fullscreen: true,
            inhibit_shortcuts: true,
            ..ClientOptions::default()
        },
        true,
        host,
        Duration::from_millis(20),
        None,
    );
    let ctrl_sock = h.temp_dir_path().join("wprsc-multi-out-ctrl.sock");
    let _ctrl_guard = h.client.as_ref().unwrap().start_control_socket(&ctrl_sock);

    let info_json = send_control_while_pumping(
        &mut h,
        &ctrl_sock,
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: false,
        })
        .unwrap(),
    )
    .expect("WprscControlRequest::Info must succeed");
    let info: WprscInfo = serde_json::from_str(&info_json).expect("WprscInfo must deserialize");
    assert!(info.fullscreen);
    assert_eq!(info.output_count, 2);

    // 1. First toplevel pins deterministically to leftmost monitor `MOCK-LEFT`
    //    (1280x720) with host `zwp_keyboard_shortcuts_inhibitor_v1` active.
    let frame1 = make_pattern_frame(320, 200, 71);
    let (w1, _buf1) = map_initial_toplevel(
        &mut h,
        "Output 1",
        "org.wprs.e2e.pin1",
        None,
        320,
        200,
        &frame1,
    );
    let host_w1_id = h.host.toplevel_surface_id(0);
    assert!(h.host.toplevel_is_fullscreen(0));
    assert_eq!(h.host.toplevel_output_name(0).as_deref(), Some("MOCK-LEFT"));
    assert!(
        h.host
            .fullscreen_requests()
            .iter()
            .any(|(id, out, fs)| id == &host_w1_id && out.is_some() && *fs),
        "first fullscreen toplevel must pass an explicit wl_output"
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "W1 activates client-driven zwp_keyboard_shortcuts_inhibitor_v1",
        |h| h.host.active_keyboard_shortcuts_inhibitor_count() == 1,
    );

    // 2. Second toplevel pins deterministically to `MOCK-1` (1920x1080) without
    //    piling onto `MOCK-LEFT`.
    let frame2 = make_pattern_frame(320, 200, 73);
    let (w2, _buf2) = map_initial_toplevel(
        &mut h,
        "Output 2",
        "org.wprs.e2e.pin2",
        None,
        320,
        200,
        &frame2,
    );
    assert!(h.host.toplevel_is_fullscreen(1));
    assert_eq!(h.host.toplevel_output_name(1).as_deref(), Some("MOCK-1"));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "W2 also activates client-driven zwp_keyboard_shortcuts_inhibitor_v1",
        |h| h.host.active_keyboard_shortcuts_inhibitor_count() == 2,
    );
    let info2: WprscInfo = serde_json::from_str(
        &send_control_while_pumping(
            &mut h,
            &ctrl_sock,
            serde_json::to_string(&WprscControlRequest::Info {
                include_server: false,
            })
            .unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(info2.shortcuts_inhibited_toplevels, 2);

    // 3. Unplugging `MOCK-LEFT` dynamically re-pins W1 onto surviving `MOCK-1`.
    h.host.remove_extra_output(left_global);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "unplugging MOCK-LEFT re-pins W1 to MOCK-1",
        |h| {
            h.host.toplevel_output_name(0).as_deref() == Some("MOCK-1")
                && h.client.as_ref().unwrap().state.collect_info().output_count == 1
        },
    );
    drop((w1, w2));
}

#[test]
#[cfg(not(miri))]
fn e2e_standby_on_displace_lock_unlock_reclaim_and_ctl_reattach() {
    use std::os::unix::fs::PermissionsExt;

    use wprs_protocol::control_server::ReattachResponse;
    use wprs_protocol::control_server::ReattachState;
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::WprscInfo;

    let hook_dir = SystemdTempDir::new("standby-hook");
    let ctrl_sock = hook_dir.path().join("wprsc1-ctrl.sock");
    let hook_marker = hook_dir.path().join("displace-hook.txt");
    let hook_script = hook_dir.path().join("on-displace.sh");
    std::fs::write(
        &hook_script,
        format!(
            "#!/bin/sh\ntmp=\"{0}.tmp.$$\"\nprintf '%s\\n' \"$WPRS_CONTROL_SOCKET\" > \"$tmp\" && mv -f \"$tmp\" \"{0}\"\n",
            hook_marker.display()
        ),
    )
    .expect("write hook script");
    std::fs::set_permissions(&hook_script, std::fs::Permissions::from_mode(0o700))
        .expect("chmod hook script");

    let mut h = E2eHarness::with_standby_on_displace(
        "standby-displace",
        ClientOptions::default(),
        Some(hook_script.to_string_lossy().into_owned()),
        Some(ctrl_sock.clone()),
    );
    let _ctrl1_guard = h.client.as_ref().unwrap().start_control_socket(&ctrl_sock);

    let pixels = make_pattern_frame(128, 96, 83);
    let (win, _buf) = map_initial_toplevel(
        &mut h,
        "Standby Window",
        "org.wprs.e2e.standby",
        None,
        128,
        96,
        &pixels,
    );

    // 1. Remote client2 displaces client1 -> client1 enters standby, tears down
    //    windows, stays alive, runs `--on-displace-command`, and never ping-pongs.
    let (mut client1, mut host1, _host1_client) =
        h.displace_client_on_fresh_host(ClientOptions::default());

    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !client1.state.is_in_standby()
        || host1.toplevel_count() > 0
        || h.host.toplevel_count() != 1
        || h.host.toplevel_buffer(0).is_none()
        || !hook_marker.exists()
    {
        client1.pump();
        host1.dispatch();
        h.pump_once();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for client1 standby + hook + client2 render"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert!(!client1.state.is_transport_stopped());
    assert!(client1.state.is_in_standby());
    assert!(client1.state.collect_info().standby);
    assert_eq!(
        std::fs::read_to_string(&hook_marker).unwrap().trim(),
        ctrl_sock.to_string_lossy()
    );

    // Verify zero ping-pong over 100ms while client1 stays parked in standby.
    let observe_until = Instant::now() + Duration::from_millis(100);
    while Instant::now() < observe_until {
        client1.pump();
        host1.dispatch();
        h.pump_once();
        thread::sleep(Duration::from_millis(2));
    }
    assert!(client1.state.is_in_standby());
    assert_eq!(client1.state.reconnect_attempts(), 0);
    assert_eq!(h.host.toplevel_buffer(0).unwrap().pixels, pixels);

    // 2. Host lock -> unlock transition on client1 automatically reclaims wprsd.
    client1.state.set_session_locked(true);
    assert!(client1.state.is_in_standby());
    client1.state.set_session_locked(false);

    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while client1.state.connected_sessions() < 2
        || client1.state.is_in_standby()
        || host1.toplevel_count() != 1
        || host1.toplevel_buffer(0).is_none()
        || !h.client.as_ref().unwrap().state.is_transport_closed()
    {
        client1.pump();
        host1.dispatch();
        h.pump_once();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for unlock auto-reclaim on client1"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(host1.toplevel_buffer(0).unwrap().pixels, pixels);

    // 3. Displace client1 again with client3 and reclaim via `WprscControlRequest::Reattach`.
    let mut host3 = MockHost::new();
    let cfg3 = ReconnectConfig::new(
        TransportEndpoint::Unix(h.socket_path()),
        ClientConnectOptions::default(),
        false,
    );
    let (mut client3, _host3_client) = crate::harness::WprscNode::connect_with_reconnect_config(
        &mut host3,
        ClientOptions::default(),
        cfg3,
    )
    .expect("client3 connect");

    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while !client1.state.is_in_standby() || host1.toplevel_count() > 0 {
        client1.pump();
        host1.dispatch();
        client3.pump();
        host3.dispatch();
        h.pump_once();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for second standby"
        );
        thread::sleep(Duration::from_millis(1));
    }

    let send_ctrl_client1 = |req_json: String,
                             h: &mut E2eHarness,
                             client1: &mut crate::harness::WprscNode,
                             host1: &mut MockHost,
                             client3: &mut crate::harness::WprscNode,
                             host3: &mut MockHost|
     -> String {
        let sock = ctrl_sock.clone();
        let handle = thread::spawn(move || {
            wprs_protocol::control_server::send_request(&sock, &req_json, DEFAULT_TIMEOUT)
        });
        let deadline = Instant::now() + DEFAULT_TIMEOUT;
        while !handle.is_finished() {
            client1.pump();
            host1.dispatch();
            client3.pump();
            host3.dispatch();
            h.pump_once();
            assert!(Instant::now() < deadline, "control request timed out");
            thread::sleep(Duration::from_millis(1));
        }
        handle.join().unwrap().expect("control request failed")
    };

    let info_standby: WprscInfo = serde_json::from_str(&send_ctrl_client1(
        serde_json::to_string(&WprscControlRequest::Info {
            include_server: false,
        })
        .unwrap(),
        &mut h,
        &mut client1,
        &mut host1,
        &mut client3,
        &mut host3,
    ))
    .unwrap();
    assert!(info_standby.standby);
    assert!(!info_standby.connected);

    let reattach_resp: ReattachResponse = serde_json::from_str(&send_ctrl_client1(
        serde_json::to_string(&WprscControlRequest::Reattach { force: Some(true) }).unwrap(),
        &mut h,
        &mut client1,
        &mut host1,
        &mut client3,
        &mut host3,
    ))
    .unwrap();
    assert_eq!(reattach_resp.state, ReattachState::Reattaching);

    let deadline = Instant::now() + DEFAULT_TIMEOUT;
    while client1.state.connected_sessions() < 3
        || client1.state.is_in_standby()
        || host1.toplevel_count() != 1
        || host1.toplevel_buffer(0).is_none()
        || !client3.state.is_transport_stopped()
    {
        client1.pump();
        host1.dispatch();
        client3.pump();
        host3.dispatch();
        h.pump_once();
        assert!(
            Instant::now() < deadline,
            "Timed out waiting for ctl reattach"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(host1.toplevel_buffer(0).unwrap().pixels, pixels);

    // Calling Reattach while already connected is an idempotent no-op.
    let already_resp: ReattachResponse = serde_json::from_str(&send_ctrl_client1(
        serde_json::to_string(&WprscControlRequest::Reattach { force: None }).unwrap(),
        &mut h,
        &mut client1,
        &mut host1,
        &mut client3,
        &mut host3,
    ))
    .unwrap();
    assert_eq!(already_resp.state, ReattachState::AlreadyConnected);

    client3.close();
    client1.close();
    drop(win);
}

#[test]
#[cfg(not(miri))]
fn e2e_kwin_style_dynamic_output_hotplug_and_client_switch() {
    let mut host = MockHost::new();
    host.remove_xdg_session_manager_global();
    let (_dp2_out, dp2_global) = host.add_extra_output_at("MOCK-DP2", (1920, 0));

    let mut h = E2eHarness::with_auto_reconnect_mock_host_and_state_dir(
        "kwin-hotplug",
        ClientOptions {
            fullscreen: true,
            ..ClientOptions::default()
        },
        true,
        host,
        Duration::from_millis(20),
        None,
    );

    // 1. Nested KWin-style client sees both initial host outputs (`MOCK-1`,
    //    `MOCK-DP2`) and opens one fullscreen output window pinned to each via
    //    `xdg_toplevel.set_fullscreen(Some(&wl_output))`.
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app sees initial 2 host wl_outputs",
        |h| h.app.active_outputs().len() == 2,
    );
    let initial_outputs = h.app.active_outputs();
    let (g1, _, out1) = initial_outputs
        .iter()
        .find(|(_, name, _)| name.ends_with("_MOCK-1"))
        .cloned()
        .expect("must bind MOCK-1");
    let (g2, _, out2) = initial_outputs
        .iter()
        .find(|(_, name, _)| name.ends_with("_MOCK-DP2"))
        .cloned()
        .expect("must bind MOCK-DP2");

    let map_pinned_output =
        |h: &mut E2eHarness,
         title: &str,
         app_id: &str,
         target: &smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput,
         seed: u8| {
            let win = h.app.create_toplevel(title, app_id, None);
            win.xdg_toplevel.set_fullscreen(Some(target));
            win.surface.commit();
            let xdg_id = win.xdg_surface.id();
            h.pump_until(DEFAULT_TIMEOUT, "pinned toplevel initial configure", |h| {
                h.app
                    .state
                    .toplevel_configures
                    .iter()
                    .any(|cfg| cfg.xdg_surface_id == xdg_id)
            });
            let cfg = h
                .app
                .state
                .toplevel_configures
                .iter()
                .rev()
                .find(|cfg| cfg.xdg_surface_id == xdg_id)
                .unwrap()
                .clone();
            win.xdg_surface.ack_configure(cfg.serial);
            win.xdg_surface.set_window_geometry(0, 0, 160, 120);
            let pixels = make_pattern_frame(160, 120, seed);
            let buf = h
                .app
                .create_shm_buffer(160, 120, wl_shm::Format::Argb8888, &pixels);
            win.surface.attach(Some(&buf.wl_buffer), 0, 0);
            win.surface.damage_buffer(0, 0, 160, 120);
            win.surface.commit();
            (win, buf)
        };

    let (w1, b1) = map_pinned_output(&mut h, "KWin MOCK-1", "org.kde.kwin.1", &out1, 11);
    let (w2, b2) = map_pinned_output(&mut h, "KWin MOCK-DP2", "org.kde.kwin.2", &out2, 22);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host sees both KWin output windows pinned to MOCK-1 and MOCK-DP2",
        |h| {
            h.host.toplevel_count() == 2
                && h.host.toplevel_output_name(0).as_deref() == Some("MOCK-1")
                && h.host.toplevel_output_name(1).as_deref() == Some("MOCK-DP2")
        },
    );

    // 2. Runtime host hotplug: add a 3rd monitor (`MOCK-HDMI3`) and unplug
    //    `MOCK-DP2`; nested KWin dynamically creates a window for `MOCK-HDMI3`
    //    and tears down the `MOCK-DP2` window.
    let (_hdmi3_out, _hdmi3_global) = h.host.add_extra_output_at("MOCK-HDMI3", (3200, 0));
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app observes hotplugged MOCK-HDMI3",
        |h| {
            h.app
                .active_outputs()
                .iter()
                .any(|(_, name, _)| name.ends_with("_MOCK-HDMI3"))
        },
    );
    let (g3, _, out3) = h
        .app
        .active_outputs()
        .into_iter()
        .find(|(_, name, _)| name.ends_with("_MOCK-HDMI3"))
        .unwrap();
    let (w3, b3) = map_pinned_output(&mut h, "KWin MOCK-HDMI3", "org.kde.kwin.3", &out3, 33);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host sees 3rd KWin output pinned to MOCK-HDMI3",
        |h| {
            h.host.toplevel_count() == 3
                && h.host.toplevel_output_name(2).as_deref() == Some("MOCK-HDMI3")
        },
    );

    h.host.remove_extra_output(dp2_global);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives global_remove for unplugged MOCK-DP2",
        |h| {
            h.app.active_outputs().len() == 2
                && !h
                    .app
                    .active_outputs()
                    .iter()
                    .any(|(global_name, _, _)| *global_name == g2)
        },
    );
    w2.destroy();
    drop(b2);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host sees 2 surviving KWin outputs after MOCK-DP2 unplug",
        |h| h.host.toplevel_count() == 2,
    );

    // 3. Same-host reconnect: zero `wl_output` global churn, and both surviving
    //    KWin outputs (`MOCK-1`, `MOCK-HDMI3`) remain pinned to their exact
    //    physical monitors.
    h.app.state.registry_events.clear();
    h.disconnect_client();
    h.reconnect_client_on_same_host(ClientOptions {
        fullscreen: true,
        ..ClientOptions::default()
    });
    h.pump_until(
        DEFAULT_TIMEOUT,
        "same-host reconnect restores both pinned KWin outputs without wl_output churn",
        |h| {
            let names: Vec<Option<String>> = (0..h.host.toplevel_count())
                .map(|i| h.host.toplevel_output_name(i))
                .collect();
            h.host.toplevel_count() == 2
                && names.contains(&Some("MOCK-1".to_string()))
                && names.contains(&Some("MOCK-HDMI3".to_string()))
        },
    );
    assert!(
        !h.app.state.registry_events.iter().any(|ev| matches!(
            ev,
            AppRegistryEvent::GlobalRemove { name } if *name == g1 || *name == g3
        )),
        "same-host reconnect must not remove surviving wl_outputs: {:?}",
        h.app.state.registry_events
    );

    // 4. Client switch to a different 1-monitor laptop host (`MOCK-LAPTOP`):
    //    `MOCK-LAPTOP` is advertised BEFORE old workstation outputs are pruned
    //    on `SyncComplete`, so the nested compositor never drops to 0 outputs.
    h.app.state.registry_events.clear();
    let mut laptop_host = MockHost::new();
    laptop_host.remove_xdg_session_manager_global();
    let (_laptop_out, _laptop_global) = laptop_host.add_extra_output_at("MOCK-LAPTOP", (1920, 0));
    h.disconnect_client();
    h.reconnect_client_on_host(
        ClientOptions {
            fullscreen: true,
            ..ClientOptions::default()
        },
        laptop_host,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "switching to laptop host adds MOCK-LAPTOP and prunes stale MOCK-HDMI3",
        |h| {
            let outputs = h.app.active_outputs();
            outputs.len() == 2
                && outputs
                    .iter()
                    .any(|(_, name, _)| name.ends_with("_MOCK-LAPTOP"))
                && !outputs
                    .iter()
                    .any(|(_, name, _)| name.ends_with("_MOCK-HDMI3"))
        },
    );
    let laptop_add_idx = h
        .app
        .state
        .registry_events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                AppRegistryEvent::Global { interface, .. } if interface == "wl_output"
            )
        })
        .expect("new host wl_output global must be advertised");
    let hdmi3_remove_idx = h
        .app
        .state
        .registry_events
        .iter()
        .position(|ev| matches!(ev, AppRegistryEvent::GlobalRemove { name } if *name == g3))
        .expect("stale MOCK-HDMI3 global must be removed on SyncComplete");
    assert!(
        laptop_add_idx < hdmi3_remove_idx,
        "new client's wl_output must be advertised before stale workstation outputs are removed"
    );

    let (_, _, out_laptop) = h
        .app
        .active_outputs()
        .into_iter()
        .find(|(_, name, _)| name.ends_with("_MOCK-LAPTOP"))
        .unwrap();
    w3.destroy();
    drop(b3);
    let (w_laptop, b_laptop) = map_pinned_output(
        &mut h,
        "KWin MOCK-LAPTOP",
        "org.kde.kwin.laptop",
        &out_laptop,
        44,
    );
    h.pump_until(
        DEFAULT_TIMEOUT,
        "laptop host pins new KWin output onto MOCK-LAPTOP",
        |h| {
            (0..h.host.toplevel_count())
                .any(|i| h.host.toplevel_output_name(i).as_deref() == Some("MOCK-LAPTOP"))
        },
    );

    drop((w1, b1, w_laptop, b_laptop));
}

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn e2e_opt_in_full_av1_mode_caps_and_video_only() {
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::WprsdControlRequest;
    use wprs_protocol::control_server::WprsdInfo;

    #[derive(serde_derive::Deserialize)]
    #[serde(transparent)]
    struct ModeDe(
        #[serde(with = "wprs_protocol::serialization::framing::serde_compression_mode")]
        CompressionMode,
    );

    fn map_toplevel_with_format(
        h: &mut E2eHarness,
        title: &str,
        app_id: &str,
        width: i32,
        height: i32,
        format: wl_shm::Format,
        pixels: &[u8],
    ) -> (AppToplevel, AppShmBuffer) {
        let host_idx = h.host.toplevel_count();
        let toplevel = h.app.create_toplevel(title, app_id, None);
        let xdg_id = toplevel.xdg_surface.id();
        h.pump_until(DEFAULT_TIMEOUT, "toplevel configure", |h| {
            h.app
                .state
                .toplevel_configures
                .iter()
                .any(|cfg| cfg.xdg_surface_id == xdg_id)
        });
        let serial = h
            .app
            .state
            .toplevel_configures
            .iter()
            .find(|cfg| cfg.xdg_surface_id == xdg_id)
            .expect("configure must exist")
            .serial;
        toplevel.xdg_surface.ack_configure(serial);
        toplevel
            .xdg_surface
            .set_window_geometry(0, 0, width, height);
        let buf = h.app.create_shm_buffer(width, height, format, pixels);
        toplevel.surface.attach(Some(&buf.wl_buffer), 0, 0);
        toplevel.surface.damage_buffer(0, 0, width, height);
        toplevel.surface.commit();
        h.app.flush();
        h.pump_until(DEFAULT_TIMEOUT, "toplevel buffer on host", |h| {
            h.host.toplevel_count() > host_idx
                && h.host
                    .toplevel_buffer(host_idx)
                    .is_some_and(|snap| snap.commit_count >= 1)
        });
        (toplevel, buf)
    }

    // Part A: Start in Lossless, switch live into `CompressionMode::Video` via
    // `wprsc-ctrl.sock`, verify immediate AV1 delivery on opaque UI surfaces
    // (bypassing photo/warmup/link gates), verify translucent/tiny/cursor
    // surfaces stay on speshka, verify concurrent encoder cap enforcement and
    // teardown on destroy/mode switch, and verify default idle lossless refresh.
    {
        let options = ClientOptions {
            compression_mode: CompressionMode::Lossless,
            tile_cache_l2: TileCacheConfig::DEFAULT,
            ..ClientOptions::default()
        };
        let mut h = E2eHarness::new("full-av1-mode-live", options);
        assert!(h.server.state().peer_supports_av1());

        // Strict automatic-hybrid gates (`enabled: false`, high `enter_frames`,
        // low `max_bandwidth_bps`) plus tight concurrent encoder cap (`2`).
        // Use a generous `exit_idle_ms` while setting up windows so cold SVT-AV1
        // init never triggers idle exit prematurely; step 6 lowers it to 150ms.
        h.server
            .state_mut()
            .set_video_mode_config(VideoModeConfig {
                enabled: false,
                enter_frames: 30,
                min_photo_pct: 95,
                max_bandwidth_bps: 1_000_000,
                exit_idle_ms: 5_000,
                max_concurrent_encoders: 2,
                max_encoder_memory_mib: 32,
                max_encoder_threads: 2,
                preset: 12,
                ..VideoModeConfig::default()
            })
            .unwrap();

        let wprsd_ctrl = h.temp_dir_path().join("wprsd-ctrl.sock");
        let _wprsd_ctrl_guard = h.server.start_control_socket(&wprsd_ctrl);
        let wprsc_ctrl = h.temp_dir_path().join("wprsc-ctrl.sock");
        let _wprsc_ctrl_guard = h
            .client
            .as_ref()
            .expect("client must be connected")
            .start_control_socket(&wprsc_ctrl);

        // Switch live into opt-in full-AV1 mode via `wprsc-ctrl.sock`.
        let reply = send_control_while_pumping(
            &mut h,
            &wprsc_ctrl,
            serde_json::to_string(&WprscControlRequest::SetCompressionMode {
                mode: CompressionMode::Video,
                adaptive_hybrid: None,
            })
            .unwrap(),
        )
        .expect("set_compression_mode to Video must succeed");
        assert_eq!(
            serde_json::from_str::<ModeDe>(&reply).unwrap().0,
            CompressionMode::Video
        );
        h.pump_until(DEFAULT_TIMEOUT, "wprsd applies Video mode", |h| {
            h.server.state().compression_mode == CompressionMode::Video
        });

        let info_before: WprsdInfo = serde_json::from_str(
            &send_control_while_pumping(
                &mut h,
                &wprsd_ctrl,
                serde_json::to_string(&WprsdControlRequest::Info).unwrap(),
            )
            .expect("wprsd info must succeed"),
        )
        .unwrap();
        assert_eq!(info_before.compression_mode, CompressionMode::Video);
        assert_eq!(
            info_before.effective_compression_mode,
            CompressionMode::Video
        );
        assert_eq!(info_before.av1_encoders_active, 0);
        assert_eq!(info_before.av1_encoders_max, 2);
        assert!(!info_before.client_video_only);

        // 1. Opaque `Xrgb8888` flat desktop/UI window (0% photo content, 1 frame)
        //    must immediately encode via AV1 (slot #1).
        let (w, h_px) = (256usize, 192usize);
        let ui_frame1 = make_mixed_frame(w, h_px, 0, 1);
        let (win1, _win1_buf) = map_toplevel_with_format(
            &mut h,
            "Opaque UI Window 1",
            "org.wprs.e2e.av1.win1",
            w as i32,
            h_px as i32,
            wl_shm::Format::Xrgb8888,
            &ui_frame1,
        );
        h.pump_until(DEFAULT_TIMEOUT, "win1 AV1 frame encoded", |h| {
            let info = h.server.state().collect_info();
            info.frame_counters.video_frames_encoded >= 1 && info.av1_encoders_active == 1
        });
        let win1_decoded = h
            .host
            .toplevel_buffer(0)
            .expect("win1 host buffer must exist");
        assert!(
            rgb_psnr(&ui_frame1, &win1_decoded.pixels) >= 25.0,
            "win1 AV1 decoded output must closely match source"
        );

        // 2. Opaque `Argb8888` window (all pixels alpha = 0xFF) must also immediately
        //    encode via AV1 (slot #2).
        let win2_frame = make_mixed_frame(w, h_px, 0, 9);
        let (win2, _win2_buf) = map_toplevel_with_format(
            &mut h,
            "Opaque ARGB Window 2",
            "org.wprs.e2e.av1.win2",
            w as i32,
            h_px as i32,
            wl_shm::Format::Argb8888,
            &win2_frame,
        );
        h.pump_until(DEFAULT_TIMEOUT, "win2 mapped and encoded via AV1", |h| {
            let info = h.server.state().collect_info();
            info.frame_counters.video_frames_encoded >= 2 && info.av1_encoders_active == 2
        });
        let host_win2 = h.host.toplevel_surface(1);

        // 3. Encoder pool caps (`max_concurrent_encoders = 2`,
        //    `max_encoder_memory_mib = 32`):
        //    (a) An opaque `1344x1024` window exceeds the 32 MiB RSS cap
        //        (`~33 MiB > 32 MiB`), so it must ALWAYS fall back cleanly to
        //        lossless `speshka` regardless of wall-clock timing.
        let video_count_before_rss_overflow = h
            .server
            .state()
            .collect_info()
            .frame_counters
            .video_frames_encoded;
        let (rss_w, rss_h) = (1344usize, 1024usize);
        let mut rss_frame = vec![0u8; rss_w * rss_h * 4];
        for px in rss_frame.as_chunks_mut::<4>().0 {
            *px = [0x33, 0x66, 0x99, 0xFF];
        }
        let rss_idx = h.host.toplevel_count();
        let (win_rss, _win_rss_buf) = map_toplevel_with_format(
            &mut h,
            "RSS Overflow Window",
            "org.wprs.e2e.av1.rss_overflow",
            rss_w as i32,
            rss_h as i32,
            wl_shm::Format::Xrgb8888,
            &rss_frame,
        );
        let info_rss = h.server.state().collect_info();
        assert_eq!(info_rss.av1_encoders_active, 2);
        assert_eq!(
            info_rss.frame_counters.video_frames_encoded, video_count_before_rss_overflow,
            "RSS-overflow window must deterministically fall back to speshka"
        );
        assert_eq!(
            h.host
                .toplevel_buffer(rss_idx)
                .expect("rss overflow fallback buffer must arrive")
                .pixels,
            rss_frame
        );
        win_rss.destroy();
        h.app.flush();
        h.pump_until(DEFAULT_TIMEOUT, "win_rss destroyed", |h| {
            h.host.toplevel_count() == 2
        });

        //    (b) Mapping a 3rd `256x192` opaque window must NEVER exceed
        //        `av1_encoders_max == 2` (either falling back to lossless
        //        `speshka` within the 500ms cooldown or LRU-evicting an idle
        //        slot past cooldown).
        let video_count_before_win3 = h
            .server
            .state()
            .collect_info()
            .frame_counters
            .video_frames_encoded;
        let win3_frame = make_mixed_frame(w, h_px, 0, 17);
        let (win3, _win3_buf) = map_toplevel_with_format(
            &mut h,
            "Overflow Window 3",
            "org.wprs.e2e.av1.win3",
            w as i32,
            h_px as i32,
            wl_shm::Format::Xrgb8888,
            &win3_frame,
        );
        let info_overflow = h.server.state().collect_info();
        assert_eq!(
            info_overflow.av1_encoders_active, 2,
            "av1_encoders_active {} must stay bounded by max {}",
            info_overflow.av1_encoders_active, info_overflow.av1_encoders_max
        );
        let win3_host_pixels = &h
            .host
            .toplevel_buffer(2)
            .expect("win3 buffer must arrive")
            .pixels;
        if info_overflow.frame_counters.video_frames_encoded == video_count_before_win3 {
            assert_eq!(win3_host_pixels, &win3_frame);
        } else {
            assert!(
                rgb_psnr(&win3_frame, win3_host_pixels) >= 25.0,
                "LRU-admitted win3 AV1 output must closely match source"
            );
        }

        // 4. Translucent `Argb8888` overlay (alpha = 0x80) and tiny `48x48` window
        //    must stay on lossless speshka even with free encoder slots.
        win1.destroy();
        win3.destroy();
        h.app.flush();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "win1 and win3 destroy releases AV1 slots",
            |h| {
                h.host.toplevel_count() == 1
                    && h.server.state().collect_info().av1_encoders_active <= 1
            },
        );

        let video_before_non_av1 = h
            .server
            .state()
            .collect_info()
            .frame_counters
            .video_frames_encoded;

        let mut translucent_frame = make_pattern_frame(w, h_px, 41);
        for px in translucent_frame.as_chunks_mut::<4>().0 {
            px[3] = 0x80;
        }
        let trans_idx = h.host.toplevel_count();
        let (trans_win, _trans_buf) = map_toplevel_with_format(
            &mut h,
            "Translucent Overlay",
            "org.wprs.e2e.av1.trans",
            w as i32,
            h_px as i32,
            wl_shm::Format::Argb8888,
            &translucent_frame,
        );
        assert_eq!(
            h.host.toplevel_buffer(trans_idx).unwrap().pixels,
            translucent_frame
        );

        let mut tiny_frame = make_pattern_frame(48, 48, 53);
        for px in tiny_frame.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
        let (tiny_win, _tiny_buf) = map_toplevel_with_format(
            &mut h,
            "Tiny Window",
            "org.wprs.e2e.av1.tiny",
            48,
            48,
            wl_shm::Format::Xrgb8888,
            &tiny_frame,
        );
        let tiny_idx = h.host.toplevel_count() - 1;
        assert_eq!(h.host.toplevel_buffer(tiny_idx).unwrap().pixels, tiny_frame);

        // 5. `64x64` opaque `Xrgb8888` cursor (`Role::Cursor`) must stay on speshka.
        h.host.clear_cursor_events();
        h.host.pointer_motion(&host_win2, 10.0, 10.0);
        h.pump_until(DEFAULT_TIMEOUT, "pointer enter on win2", |h| {
            h.app.last_pointer_enter_serial().is_some()
        });
        let enter_serial = h.app.last_pointer_enter_serial().unwrap();
        let cursor_surface = h.app.create_surface();
        h.app
            .set_cursor_surface(enter_serial, Some(&cursor_surface), 8, 8);
        h.roundtrip_app();
        let cursor_pixels = make_pattern_frame(64, 64, 67);
        let cursor_buf = h
            .app
            .create_shm_buffer(64, 64, wl_shm::Format::Xrgb8888, &cursor_pixels);
        cursor_surface.attach(Some(&cursor_buf.wl_buffer), 0, 0);
        cursor_surface.damage_buffer(0, 0, 64, 64);
        cursor_surface.commit();
        h.app.flush();
        h.pump_until(DEFAULT_TIMEOUT, "cursor surface arrives on host", |h| {
            !h.host.cursor_events().is_empty()
        });

        assert_eq!(
            h.server
                .state()
                .collect_info()
                .frame_counters
                .video_frames_encoded,
            video_before_non_av1,
            "translucent, tiny (<64x64), and cursor surfaces must stay on speshka"
        );

        // 6. Default `video_only: false` preserves idle lossless speshka refresh
        //    on win2 after motion pauses past `exit_idle_ms`.
        h.server
            .state_mut()
            .set_video_mode_config(VideoModeConfig {
                enabled: false,
                enter_frames: 30,
                min_photo_pct: 95,
                max_bandwidth_bps: 1_000_000,
                exit_idle_ms: 150,
                max_concurrent_encoders: 2,
                max_encoder_threads: 2,
                preset: 12,
                ..VideoModeConfig::default()
            })
            .unwrap();
        let win2_frame_b = make_mixed_frame(w, h_px, 0, 10);
        let win2_buf_b = h.app.create_shm_buffer(
            w as i32,
            h_px as i32,
            wl_shm::Format::Argb8888,
            &win2_frame_b,
        );
        win2.surface.attach(Some(&win2_buf_b.wl_buffer), 0, 0);
        win2.surface.damage_buffer(0, 0, w as i32, h_px as i32);
        win2.surface.commit();
        h.app.flush();
        h.pump_until(DEFAULT_TIMEOUT, "win2 idle lossless refresh fires", |h| {
            h.server
                .state()
                .collect_info()
                .frame_counters
                .video_idle_lossless_refreshes
                >= 1
        });
        assert_eq!(
            h.server.state().collect_info().av1_encoders_active,
            0,
            "idle lossless refresh must release the AV1 encoder slot"
        );

        // Switch back to Lossless via `wprsd-ctrl.sock`.
        let reset_reply = send_control_while_pumping(
            &mut h,
            &wprsd_ctrl,
            serde_json::to_string(&WprsdControlRequest::SetCompressionMode {
                mode: CompressionMode::Lossless,
                adaptive_hybrid: None,
            })
            .unwrap(),
        )
        .expect("wprsd set_compression_mode back to Lossless must succeed");
        assert_eq!(
            serde_json::from_str::<ModeDe>(&reset_reply).unwrap().0,
            CompressionMode::Lossless
        );
        drop((win2, trans_win, tiny_win, cursor_surface));
    }

    // Part B: Client advertising `video_only: true` suppresses idle lossless
    // `speshka` refreshes on video-encoded surfaces while still delivering
    // immediate AV1 frames under `CompressionMode::Video`.
    {
        let options = ClientOptions {
            compression_mode: CompressionMode::Video,
            tile_cache_l2: TileCacheConfig::DEFAULT,
            ..ClientOptions::default()
        };
        let mut h = E2eHarness::with_config(
            "full-av1-video-only",
            options,
            E2eConfig {
                allow_local_shm: false,
                supported_video_codecs: vec![VideoCodec::Av1],
                video_only: true,
                dmabuf_config: DmabufConfig::off(),
            },
        );
        h.server
            .state_mut()
            .set_video_mode_config(VideoModeConfig {
                enabled: false,
                exit_idle_ms: 100,
                max_concurrent_encoders: 2,
                max_encoder_threads: 2,
                preset: 12,
                ..VideoModeConfig::default()
            })
            .unwrap();

        let info = h.server.state().collect_info();
        assert_eq!(info.compression_mode, CompressionMode::Video);
        assert!(info.peer_supports_av1);
        assert!(info.client_video_only);

        let (w, h_px) = (256usize, 192usize);
        let frame = make_mixed_frame(w, h_px, 0, 3);
        let (win, _buf) = map_toplevel_with_format(
            &mut h,
            "Video Only Window",
            "org.wprs.e2e.av1.video_only",
            w as i32,
            h_px as i32,
            wl_shm::Format::Xrgb8888,
            &frame,
        );
        h.pump_until(
            DEFAULT_TIMEOUT,
            "video_only AV1 frame encoded and acked",
            |h| {
                let info = h.server.state().collect_info();
                info.frame_counters.video_frames_encoded >= 1
                    && info.in_flight_frames == 0
                    && info.av1_encoders_active == 1
            },
        );
        let commits_after_av1 = h.host.toplevel_buffer(0).unwrap().commit_count;

        // Pump for well over `exit_idle_ms` (100ms) and verify zero idle
        // lossless speshka refreshes are ever emitted.
        let deadline = Instant::now() + Duration::from_millis(350);
        while Instant::now() < deadline {
            h.pump_once();
            std::thread::sleep(Duration::from_millis(10));
        }
        let info_idle = h.server.state().collect_info();
        assert_eq!(
            info_idle.frame_counters.video_idle_lossless_refreshes, 0,
            "video_only client must never receive idle lossless speshka refreshes"
        );
        assert_eq!(
            h.host.toplevel_buffer(0).unwrap().commit_count,
            commits_after_av1,
            "no extra speshka refresh commit may arrive on video_only client"
        );
        drop(win);
    }
}
