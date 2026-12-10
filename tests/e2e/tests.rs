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

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use smithay::backend::input::Axis;
use smithay::backend::input::AxisRelativeDirection;
use smithay::input::dnd::DndAction as SmithayDndAction;
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as HostDecoMode;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel as host_xdg_toplevel;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_shm as host_wl_shm;
use smithay::utils::Rectangle;
use smithay::wayland::compositor;
use smithay::wayland::shell::xdg::XdgPopupSurfaceData;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction as ClientDndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1::Mode as ClientDecoMode;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel as client_xdg_toplevel;
use wprs::client::ClientOptions;
use wprs::server::smithay_handlers::ClientState;

use crate::harness::DEFAULT_TIMEOUT;
use crate::harness::E2eHarness;
use crate::mock_host::MockHost;
use crate::remote_app::AppDndEvent;
use crate::remote_app::AppKeyboardEvent;
use crate::remote_app::AppPointerEvent;
use crate::remote_app::AppShmBuffer;
use crate::remote_app::AppToplevel;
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
        h.host.toplevel_count() >= 1
            && h.host
                .toplevel_buffer(0)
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
            h.host.toplevel_count() >= 1
                && h.host
                    .toplevel_buffer(0)
                    .is_some_and(|snap| snap.commit_count >= expected_commit_count)
        },
    );
    buf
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
        h.app.state.toplevel_configures[prev_cfg_count..]
            .iter()
            .any(|cfg| (cfg.width, cfg.height) == (w2, h2))
    });
    let resize_cfg = h.app.state.toplevel_configures[prev_cfg_count..]
        .iter()
        .rfind(|cfg| (cfg.width, cfg.height) == (w2, h2))
        .expect("Resize configure missing.")
        .clone();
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

    // Ack & commit `560x360` with no resize queued so `wprsc` clears
    // `in_flight_since` cleanly before Step 5 starts a fresh single-batch burst.
    let pixels_560 = make_pattern_frame(560, 360, 30);
    toplevel.xdg_surface.ack_configure(cfg_560.serial);
    toplevel.xdg_surface.set_window_geometry(0, 0, 560, 360);
    let _buf_560 = commit_toplevel_frame(
        &mut h,
        &toplevel,
        560,
        360,
        (0, 0, 560, 360),
        &pixels_560,
        3,
    );
    let host_snap3 = h
        .host
        .toplevel_buffer(0)
        .expect("Host 560x360 buffer missing.");
    assert_eq!((host_snap3.width, host_snap3.height), (560, 360));
    assert_eq!(host_snap3.pixels, pixels_560, "560x360 pixel mismatch.");

    // 5. Enqueue a fresh `Resizing` configure (`580x370`), a follow-up `Resizing`
    //    configure (`600x380`), and release (`!Resizing`, `620x400`) back-to-back
    //    so `wprsc` dispatches all three in one pass without racing the 250 ms
    //    in-flight timeout. `wprsc` must send `580x370`, coalesce and drop
    //    `600x380`, and immediately flush `620x400`.
    h.host
        .send_toplevel_configure(0, Some((580, 370)), &resizing_states);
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
        4,
        "Expected exactly [360x260, 560x360, 580x370, 620x400] after release, got: {after_release_cfgs:?}",
    );
    let cfg_580 = &after_release_cfgs[2];
    assert_eq!((cfg_580.width, cfg_580.height), (580, 370));
    assert!(
        cfg_580
            .states
            .contains(&client_xdg_toplevel::State::Resizing),
    );
    let cfg_620 = after_release_cfgs[3].clone();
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
        4,
    );
    let host_snap4 = h
        .host
        .toplevel_buffer(0)
        .expect("Host 620x400 buffer missing.");
    assert_eq!((host_snap4.width, host_snap4.height), (620, 400));
    assert_eq!(host_snap4.pixels, pixels_620, "620x400 pixel mismatch.");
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
        base_cfg_count + 4,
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

    // Establish a FIFO barrier across `RemoteApp -> wprsd -> Serializer -> wprsc -> MockHost`
    // without committing `parent`: once this bufferless sentinel toplevel reaches `MockHost`,
    // any premature commit of `child_sync` would already have been dispatched there.
    let _fence = h
        .app
        .create_toplevel("Sync Fence", "org.wprs.e2e.fence", None);
    h.pump_until(DEFAULT_TIMEOUT, "fence toplevel reaches host", |h| {
        h.host.toplevel_count() == 2
    });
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

    let z_order = h.host.toplevel_z_order(0);
    let host_sync_id = z_order
        .iter()
        .find(|id| **id != host_parent_id)
        .expect("Missing host record for child_sync.")
        .clone();
    assert_eq!(z_order, [host_parent_id.clone(), host_sync_id.clone()]);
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
    let z_order = h.host.toplevel_z_order(0);
    let host_desync_id = z_order
        .iter()
        .find(|id| **id != host_parent_id && **id != host_sync_id)
        .expect("Missing host desync id.")
        .clone();
    assert_eq!(
        z_order,
        [
            host_parent_id.clone(),
            host_sync_id.clone(),
            host_desync_id.clone(),
        ],
    );

    // Restack an existing sibling above the newer one to verify `place_above`
    // forwarding beyond Wayland's default creation order.
    child_sync.subsurface.place_above(&child_desync.surface);
    parent.surface.commit();
    h.app.flush();
    let restacked_z_order = [host_parent_id, host_desync_id.clone(), host_sync_id];
    h.pump_until(
        DEFAULT_TIMEOUT,
        "child_sync placed above child_desync on host",
        |h| h.host.toplevel_z_order(0) == restacked_z_order,
    );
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
fn e2e_subsurface_parent_destroy_reparent_inversion_and_disconnect() {
    let mut h = E2eHarness::with_default_options("subsurface-lifecycle");

    // 1. Map toplevel `p1`, toplevel `p2` (destination for reparenting), and
    // popup `pop1`, with live desync child subsurfaces on `p1` and `pop1`.
    let p1_pixels = make_pattern_frame(200, 150, 11);
    let (p1, _p1_buf) = map_initial_toplevel(
        &mut h,
        "Subsurface Parent 1",
        "org.wprs.e2e.sublifecycle.p1",
        None,
        200,
        150,
        &p1_pixels,
    );
    let host_p1_id = h.host.toplevel_surface(0).id();

    let p2_pixels = make_pattern_frame(240, 180, 21);
    let p2 = h
        .app
        .create_toplevel("Subsurface Parent 2", "org.wprs.e2e.sublifecycle.p2", None);
    let p2_xdg_id = p2.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "p2 initial configure", |h| {
        h.app
            .state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == p2_xdg_id)
    });
    let p2_cfg = h
        .app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == p2_xdg_id)
        .expect("p2 configure missing.")
        .clone();
    p2.xdg_surface.ack_configure(p2_cfg.serial);
    p2.xdg_surface.set_window_geometry(0, 0, 240, 180);
    let p2_buf = h
        .app
        .create_shm_buffer(240, 180, wl_shm::Format::Argb8888, &p2_pixels);
    p2.surface.attach(Some(&p2_buf.wl_buffer), 0, 0);
    p2.surface.damage_buffer(0, 0, 240, 180);
    p2.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "p2 initial buffer on host", |h| {
        h.host.toplevel_count() == 2
            && h.host
                .toplevel_buffer(1)
                .is_some_and(|snap| snap.commit_count >= 1)
    });
    let host_p2_id = h.host.toplevel_surface(1).id();

    let pop_placement = PopupPlacement {
        width: 100,
        height: 80,
        anchor_x: 10,
        anchor_y: 10,
        anchor_w: 20,
        anchor_h: 20,
        offset_x: 4,
        offset_y: 6,
    };
    let pop1 = h.app.create_popup(&p1.xdg_surface, pop_placement);
    let pop1_xdg_id = pop1.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "pop1 initial configure", |h| {
        h.app
            .state
            .popup_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == pop1_xdg_id)
    });
    let pop1_cfg = h
        .app
        .state
        .popup_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == pop1_xdg_id)
        .expect("pop1 configure missing.")
        .clone();
    pop1.xdg_surface.ack_configure(pop1_cfg.serial);
    let pop1_pixels = make_pattern_frame(100, 80, 12);
    let pop1_buf = h
        .app
        .create_shm_buffer(100, 80, wl_shm::Format::Argb8888, &pop1_pixels);
    pop1.surface.attach(Some(&pop1_buf.wl_buffer), 0, 0);
    pop1.surface.damage_buffer(0, 0, 100, 80);
    pop1.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "pop1 mapped on host", |h| {
        h.host.popup_count() == 1
            && h.host
                .popup_buffer(0)
                .is_some_and(|snap| snap.commit_count >= 1)
    });
    let host_pop1_id = h.host.state.popups[0].wl_surface().id();

    let tl_child = h.app.create_subsurface(&p1.surface, 8, 8, false);
    let tl_child_pixels = make_pattern_frame(40, 30, 13);
    let tl_child_buf = h
        .app
        .create_shm_buffer(40, 30, wl_shm::Format::Argb8888, &tl_child_pixels);
    tl_child.surface.attach(Some(&tl_child_buf.wl_buffer), 0, 0);
    tl_child.surface.damage_buffer(0, 0, 40, 30);
    tl_child.surface.commit();
    p1.surface.commit();

    let child = h.app.create_subsurface(&pop1.surface, 10, 12, false);
    let child_pixels1 = make_pattern_frame(64, 48, 14);
    let child_buf1 = h
        .app
        .create_shm_buffer(64, 48, wl_shm::Format::Argb8888, &child_pixels1);
    child.surface.attach(Some(&child_buf1.wl_buffer), 0, 0);
    child.surface.damage_buffer(0, 0, 64, 48);
    child.surface.commit();
    pop1.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "initial toplevel and popup subsurfaces mapped on host",
        |h| {
            let tl_ready = h.host.toplevel_z_order(0).len() == 2
                && h.host.toplevel_z_order(0).iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.buffer.is_some())
                });
            let pop_z = h
                .host
                .surface_record(&host_pop1_id)
                .map_or(&[][..], |r| r.z_order.as_slice());
            let pop_ready = pop_z.len() == 2
                && pop_z.iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.buffer.is_some())
                });
            tl_ready && pop_ready
        },
    );
    let host_child_id = h
        .host
        .surface_record(&host_pop1_id)
        .expect("pop1 record.")
        .z_order
        .iter()
        .find(|id| **id != host_pop1_id)
        .expect("child host id missing.")
        .clone();

    // 2. Withhold host `wl_callback.done` so `child` has an in-flight
    // `wl_surface.frame` (`frame_callback_completed == false`) when `pop1` is
    // destroyed.
    h.host.state.hold_frame_callbacks = true;
    let child_rec_before_step2 = h
        .host
        .surface_record(&host_child_id)
        .expect("child record.");
    let prev_child_commits = child_rec_before_step2.commit_count;
    let prev_child_frame_reqs = child_rec_before_step2.frame_callback_requests;
    let child_pixels_inflight = make_pattern_frame(64, 48, 15);
    let child_buf_inflight =
        h.app
            .create_shm_buffer(64, 48, wl_shm::Format::Argb8888, &child_pixels_inflight);
    child
        .surface
        .attach(Some(&child_buf_inflight.wl_buffer), 0, 0);
    child.surface.damage_buffer(0, 0, 64, 48);
    child.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "child in-flight frame commit reaches host",
        |h| {
            h.host
                .surface_record(&host_child_id)
                .is_some_and(|rec| rec.commit_count > prev_child_commits)
        },
    );
    let child_frame_reqs_before_detach = h
        .host
        .surface_record(&host_child_id)
        .expect("child record.")
        .frame_callback_requests;
    assert_eq!(child_frame_reqs_before_detach, prev_child_frame_reqs + 1);

    // 3. Destroy BOTH `pop1` (before `child.subsurface`) and `p1` (before
    // `tl_child.subsurface`). `wprsc` must destroy every child `wl_subsurface`
    // before the parent `wl_surface`.
    pop1.xdg_popup.destroy();
    pop1.xdg_surface.destroy();
    pop1.surface.destroy();
    p1.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "pop1 and p1 destroyed on host", |h| {
        h.host.popup_count() == 0
            && h.host.toplevel_count() == 1
            && h.host.surface_record(&host_pop1_id).is_none()
            && h.host.surface_record(&host_p1_id).is_none()
    });
    assert!(
        h.host.state.destroyed_with_live_children.is_empty(),
        "Host parents must never be destroyed while child subsurfaces are alive: {:?}",
        h.host.state.destroyed_with_live_children,
    );

    // 4. Commit a new buffer on detached (`role: None`) `child` while frame
    // callbacks remain withheld, then destroy inert `child.subsurface` and
    // reparent `child` onto `p2` WITHOUT attaching a second buffer yet.
    //
    // Because Smithay's `SubsurfaceUserData::destroyed` resets a detached host
    // subsurface's `sync` flag to `true`, `MockHost` caches the roleless
    // commit until `p2` commits after reparenting. Checking
    // `frame_callback_requests == child_frame_reqs_before_detach` proves the
    // roleless commit suppressed `wl_surface.frame` in `draw_buffer_impl`, and
    // the subsequent independent desync commit below proves
    // `detach_local_subsurface` reset `frame_callback_completed`.
    let child_pixels_detached = make_pattern_frame(64, 48, 16);
    let child_buf_detached =
        h.app
            .create_shm_buffer(64, 48, wl_shm::Format::Argb8888, &child_pixels_detached);
    child
        .surface
        .attach(Some(&child_buf_detached.wl_buffer), 0, 0);
    child.surface.damage_buffer(0, 0, 64, 48);
    child.surface.commit();
    // FIFO barrier across `RemoteApp -> wprsd -> wprsc -> MockHost` so `wprsc`
    // has definitely processed the roleless commit before reparenting.
    let roleless_fence =
        h.app
            .create_toplevel("Roleless Fence", "org.wprs.e2e.sublifecycle.fence", None);
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "roleless commit FIFO fence reaches host",
        |h| h.host.toplevel_count() == 2,
    );
    roleless_fence.destroy();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "roleless commit FIFO fence destroyed",
        |h| h.host.toplevel_count() == 1,
    );

    // 5. Destroy inert `child.subsurface`, reparent `child` onto `p2` (still
    // with `hold_frame_callbacks == true`), and commit `p2` first so `MockHost`
    // flushes the detached commit cached in step 4.
    child.subsurface.destroy();
    let child_sub2 = h
        .app
        .attach_subsurface(&child.surface, &p2.surface, 15, 25, false);
    p2.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "detached role:None commit flushes after reparent onto p2",
        |h| {
            h.host.toplevel_z_order(0).contains(&host_child_id)
                && h.host
                    .surface_record(&host_child_id)
                    .and_then(|rec| rec.buffer.as_ref())
                    .is_some_and(|snap| snap.pixels == child_pixels_detached)
        },
    );
    assert_eq!(
        h.host
            .surface_record(&host_child_id)
            .expect("detached-then-reparented child record.")
            .frame_callback_requests,
        child_frame_reqs_before_detach,
        "Roleless (role: None) commit must not request wl_surface.frame.",
    );

    // Still with `hold_frame_callbacks == true`, commit a fresh buffer on the
    // reparented desync `child` independently of `p2` and verify its pixels,
    // location, and sync mode on `MockHost`.
    let child_pixels_reparented = make_pattern_frame(64, 48, 22);
    let child_buf_reparented =
        h.app
            .create_shm_buffer(64, 48, wl_shm::Format::Argb8888, &child_pixels_reparented);
    child
        .surface
        .attach(Some(&child_buf_reparented.wl_buffer), 0, 0);
    child.surface.damage_buffer(0, 0, 64, 48);
    child.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "reparented desync child renders new frame under p2 on host",
        |h| {
            h.host
                .surface_record(&host_child_id)
                .and_then(|rec| rec.buffer.as_ref())
                .is_some_and(|snap| snap.pixels == child_pixels_reparented)
        },
    );
    let reparented_rec = h
        .host
        .surface_record(&host_child_id)
        .expect("reparented child record.");
    assert_eq!(reparented_rec.subsurface_location, Some((15, 25)));
    assert_eq!(reparented_rec.subsurface_sync, Some(false));

    // Re-enable host frame callbacks, detach `child` while `p2` stays alive
    // via `child_sub2.destroy()` + `p2.surface.commit()`, and verify `child`
    // is removed from `p2`'s `z_order` while its host `wl_surface` stays alive.
    h.host.state.hold_frame_callbacks = false;
    child_sub2.destroy();
    p2.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "p2 detaches stale child_sub2 without destroying child wl_surface",
        |h| {
            h.host.toplevel_z_order(0) == [host_p2_id.clone()]
                && h.host.surface_record(&host_child_id).is_some()
        },
    );
    child.surface.destroy();
    tl_child.subsurface.destroy();
    tl_child.surface.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "detached child destroyed on host", |h| {
        h.host.surface_record(&host_child_id).is_none()
    });

    // 6. Parent-child subsurface inversions (`p2 -> a -> b` -> `p2 -> b -> a`
    // and back to `p2 -> a -> b`) must succeed in both commit orders
    // (`Commit(former_child)` first and `Commit(former_parent)` first) without
    // triggering a spurious cycle rejection in `handle_commit`.
    let sub_a = h.app.create_subsurface(&p2.surface, 5, 5, false);
    let sub_b = h.app.create_subsurface(&sub_a.surface, 7, 7, false);
    let pixels_a1 = make_pattern_frame(48, 32, 31);
    let pixels_b1 = make_pattern_frame(32, 24, 32);
    let buf_a1 = h
        .app
        .create_shm_buffer(48, 32, wl_shm::Format::Argb8888, &pixels_a1);
    let buf_b1 = h
        .app
        .create_shm_buffer(32, 24, wl_shm::Format::Argb8888, &pixels_b1);
    sub_a.surface.attach(Some(&buf_a1.wl_buffer), 0, 0);
    sub_a.surface.damage_buffer(0, 0, 48, 32);
    sub_a.surface.commit();
    sub_b.surface.attach(Some(&buf_b1.wl_buffer), 0, 0);
    sub_b.surface.damage_buffer(0, 0, 32, 24);
    sub_b.surface.commit();
    p2.surface.commit();
    h.app.flush();

    h.pump_until(DEFAULT_TIMEOUT, "p2 -> a -> b mapped on host", |h| {
        let p2_z = h.host.toplevel_z_order(0);
        if p2_z.len() != 2 {
            return false;
        }
        let Some(host_a_id) = p2_z.iter().find(|id| **id != host_p2_id) else {
            return false;
        };
        h.host
            .surface_record(host_a_id)
            .is_some_and(|rec| rec.z_order.len() == 2)
    });
    let host_a_id = h
        .host
        .toplevel_z_order(0)
        .iter()
        .find(|id| **id != host_p2_id)
        .expect("host_a_id missing.")
        .clone();
    let host_b_id = h
        .host
        .surface_record(&host_a_id)
        .expect("host_a record.")
        .z_order
        .iter()
        .find(|id| **id != host_a_id)
        .expect("host_b_id missing.")
        .clone();

    // Invert `p2 -> a -> b` into `p2 -> b -> a` and commit ONLY former child `b`.
    sub_a.subsurface.destroy();
    sub_b.subsurface.destroy();
    let inv_b = h
        .app
        .attach_subsurface(&sub_b.surface, &p2.surface, 9, 11, false);
    let inv_a = h
        .app
        .attach_subsurface(&sub_a.surface, &sub_b.surface, 13, 15, false);
    let pixels_b2 = make_pattern_frame(32, 24, 33);
    let buf_b2 = h
        .app
        .create_shm_buffer(32, 24, wl_shm::Format::Argb8888, &pixels_b2);
    sub_b.surface.attach(Some(&buf_b2.wl_buffer), 0, 0);
    sub_b.surface.damage_buffer(0, 0, 32, 24);
    sub_b.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "inverted p2 -> b -> a committed by b before a",
        |h| {
            h.host.surface_record(&host_b_id).is_some_and(|rec| {
                rec.buffer
                    .as_ref()
                    .is_some_and(|snap| snap.pixels == pixels_b2)
                    && rec.z_order.contains(&host_a_id)
            })
        },
    );

    // Settle `p2 -> b -> a` on `wprsd` and `MockHost` by committing `a` and
    // `p2` so both surfaces' server `LockedSurfaceState` reflect the inverted
    // tree before re-inverting back to `p2 -> a -> b`.
    sub_a.surface.commit();
    p2.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "inverted p2 -> b -> a settled on host",
        |h| {
            let p2_z = h.host.toplevel_z_order(0);
            p2_z.contains(&host_b_id)
                && !p2_z.contains(&host_a_id)
                && h.host
                    .surface_record(&host_b_id)
                    .is_some_and(|rec| rec.z_order.contains(&host_a_id))
        },
    );

    // Invert `p2 -> b -> a` back to `p2 -> a -> b` and commit former parent
    // `b` BEFORE `a` and `p2` (pins `detach_stale_subsurfaces` running before
    // `surface_id`'s own role update in `handle_commit`). If `Commit(b)` hit a
    // false cycle error before `RemoteSubSurface::apply`, `Commit(a)` would
    // attach `b` via `attach_subsurfaces` with default `sync = true` instead of
    // `b`'s `desync` mode.
    inv_a.destroy();
    inv_b.destroy();
    let _inv2_a = h
        .app
        .attach_subsurface(&sub_a.surface, &p2.surface, 5, 5, false);
    let _inv2_b = h
        .app
        .attach_subsurface(&sub_b.surface, &sub_a.surface, 7, 7, false);
    sub_b.surface.commit();
    sub_a.surface.commit();
    p2.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "re-inverted p2 -> a -> b committed by former parent b first",
        |h| {
            let p2_z = h.host.toplevel_z_order(0);
            p2_z.contains(&host_a_id)
                && !p2_z.contains(&host_b_id)
                && h.host
                    .surface_record(&host_a_id)
                    .is_some_and(|rec| rec.z_order.contains(&host_b_id))
                && h.host
                    .surface_record(&host_b_id)
                    .is_some_and(|rec| !rec.z_order.contains(&host_a_id))
        },
    );
    let reinverted_b_rec = h
        .host
        .surface_record(&host_b_id)
        .expect("re-inverted host_b record.");
    assert_eq!(reinverted_b_rec.subsurface_sync, Some(false));

    // Confirm re-inverted desync `b` renders fresh pixels independently of `a`
    // and `p2`, and commits its `(7, 7)` subsurface location on host.
    let pixels_b3 = make_pattern_frame(32, 24, 34);
    let buf_b3 = h
        .app
        .create_shm_buffer(32, 24, wl_shm::Format::Argb8888, &pixels_b3);
    sub_b.surface.attach(Some(&buf_b3.wl_buffer), 0, 0);
    sub_b.surface.damage_buffer(0, 0, 32, 24);
    sub_b.surface.commit();
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "re-inverted desync b renders fresh pixels under a",
        |h| {
            h.host
                .surface_record(&host_b_id)
                .and_then(|rec| rec.buffer.as_ref())
                .is_some_and(|snap| snap.pixels == pixels_b3)
        },
    );
    assert_eq!(
        h.host
            .surface_record(&host_b_id)
            .expect("re-inverted host_b record after pixel commit.")
            .subsurface_location,
        Some((7, 7)),
    );

    // 7. Connect a second remote app owning a toplevel and a 10-deep nested
    // subsurface chain, then disconnect it abruptly: `handle_client_disconnected`
    // must detach all subsurfaces before dropping `remote_client.surfaces`.
    let (server_extra_sock, client_extra_sock) =
        UnixStream::pair().expect("UnixStream pair for extra app.");
    let writer = h.server.state().serializer.writer().into_inner();
    let mut dh = h.server.state().dh.clone();
    dh.insert_client(server_extra_sock, Arc::new(ClientState::new(writer)))
        .expect("Insert extra app into wprsd.");
    let mut extra_app = RemoteApp::from_socket(client_extra_sock, h.app.shm_dir().to_path_buf());

    let pump_with_extra =
        |h: &mut E2eHarness,
         extra: &mut RemoteApp,
         desc: &str,
         pred: &mut dyn FnMut(&E2eHarness, &RemoteApp) -> bool| {
            let deadline = Instant::now() + DEFAULT_TIMEOUT;
            loop {
                extra.pump();
                h.pump_once();
                if pred(h, extra) {
                    return;
                }
                assert!(Instant::now() < deadline, "Timed out waiting for: {desc}",);
                thread::sleep(Duration::from_millis(1));
            }
        };

    pump_with_extra(
        &mut h,
        &mut extra_app,
        "extra app globals ready",
        &mut |_, e| e.state.is_ready(),
    );
    let extra_tl = extra_app.create_toplevel(
        "Disconnecting App",
        "org.wprs.e2e.sublifecycle.disconnect",
        None,
    );
    let extra_xdg_id = extra_tl.xdg_surface.id();
    pump_with_extra(
        &mut h,
        &mut extra_app,
        "extra app toplevel configure",
        &mut |_, e| {
            e.state
                .toplevel_configures
                .iter()
                .any(|cfg| cfg.xdg_surface_id == extra_xdg_id)
        },
    );
    let extra_cfg = extra_app
        .state
        .toplevel_configures
        .iter()
        .find(|cfg| cfg.xdg_surface_id == extra_xdg_id)
        .expect("extra toplevel configure.")
        .clone();
    extra_tl.xdg_surface.ack_configure(extra_cfg.serial);
    let extra_pixels = make_pattern_frame(32, 32, 41);
    let extra_buf = extra_app.create_shm_buffer(32, 32, wl_shm::Format::Argb8888, &extra_pixels);
    extra_tl.surface.attach(Some(&extra_buf.wl_buffer), 0, 0);
    extra_tl.surface.damage_buffer(0, 0, 32, 32);

    let mut chain = Vec::new();
    let mut prev_surface = extra_tl.surface.clone();
    for _ in 0..10 {
        let sub = extra_app.create_subsurface(&prev_surface, 1, 1, true);
        prev_surface = sub.surface.clone();
        chain.push(sub);
    }
    for sub in chain.iter().rev() {
        sub.surface.commit();
    }
    extra_tl.surface.commit();
    extra_app.flush();

    pump_with_extra(
        &mut h,
        &mut extra_app,
        "extra app 10-deep subsurface chain mapped on host",
        &mut |h, _| {
            if h.host.toplevel_count() != 2 {
                return false;
            }
            let mut cur = h.host.toplevel_surface(1).id();
            for _ in 0..10 {
                let Some(rec) = h.host.surface_record(&cur) else {
                    return false;
                };
                let Some(next) = rec.z_order.iter().find(|id| **id != cur) else {
                    return false;
                };
                cur = next.clone();
            }
            true
        },
    );

    let mut host_extra_ids = Vec::with_capacity(11);
    let mut cur = h.host.toplevel_surface(1).id();
    host_extra_ids.push(cur.clone());
    for _ in 0..10 {
        let next = h
            .host
            .surface_record(&cur)
            .expect("extra chain record.")
            .z_order
            .iter()
            .find(|id| **id != cur)
            .expect("extra chain child id.")
            .clone();
        host_extra_ids.push(next.clone());
        cur = next;
    }

    // Drop the extra app client without manually destroying its surfaces.
    drop(chain);
    drop(extra_buf);
    drop(extra_tl);
    drop(extra_app);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "disconnected extra app surfaces removed from host",
        |h| {
            h.host.toplevel_count() == 1
                && host_extra_ids
                    .iter()
                    .all(|id| h.host.surface_record(id).is_none())
        },
    );
    assert!(
        h.host.state.destroyed_with_live_children.is_empty(),
        "Host parents must never be destroyed while child subsurfaces are alive: {:?}",
        h.host.state.destroyed_with_live_children,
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

    // Pointer vertical scroll axis with v120 (default Identical direction).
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
    h.roundtrip_app();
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
    assert!(
        h.app.state.pointer_events.iter().any(|ev| matches!(
            ev,
            AppPointerEvent::AxisRelativeDirection {
                axis: wl_pointer::Axis::VerticalScroll,
                direction: wl_pointer::AxisRelativeDirection::Identical,
            }
        )),
        "Expected wl_pointer.axis_relative_direction (Identical) alongside vertical scroll.",
    );

    // Pointer horizontal scroll axis with inverted relative direction (wl_pointer v9).
    h.host.pointer_axis_v120_with_direction(
        Axis::Horizontal,
        -15.0,
        -120,
        AxisRelativeDirection::Inverted,
    );
    h.pump_until(DEFAULT_TIMEOUT, "pointer horizontal axis_value120", |h| {
        h.app.state.pointer_events.iter().any(|ev| {
            matches!(
                ev,
                AppPointerEvent::AxisValue120 {
                    axis: wl_pointer::Axis::HorizontalScroll,
                    value120: -120,
                }
            )
        })
    });
    h.roundtrip_app();
    assert!(
        h.app.state.pointer_events.iter().any(|ev| matches!(
            ev,
            AppPointerEvent::Axis {
                axis: wl_pointer::Axis::HorizontalScroll,
                value,
            } if (*value + 15.0).abs() < 1e-2
        )),
        "Expected matching horizontal wl_pointer.axis event alongside axis_value120.",
    );
    assert!(
        h.app.state.pointer_events.iter().any(|ev| matches!(
            ev,
            AppPointerEvent::AxisRelativeDirection {
                axis: wl_pointer::Axis::HorizontalScroll,
                direction: wl_pointer::AxisRelativeDirection::Inverted,
            }
        )),
        "Expected wl_pointer.axis_relative_direction (Inverted) end-to-end.",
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
        &[SmithayDndAction::Copy, SmithayDndAction::Move],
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
            AppDndEvent::Enter {
                serial,
                x,
                y,
                source_actions,
                ..
            } => {
                assert!((*x - 32.0).abs() < 1e-3 && (*y - 48.0).abs() < 1e-3);
                assert_eq!(
                    *source_actions,
                    ClientDndAction::Copy | ClientDndAction::Move
                );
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

    // Renegotiate with distinct (dnd_actions, preferred_action) to confirm
    // both fields survive the proxy intact.
    h.app
        .state
        .dnd_offer
        .as_ref()
        .expect("Remote app has no active DnD offer.")
        .offer
        .set_actions(
            ClientDndAction::Copy | ClientDndAction::Move,
            ClientDndAction::Move,
        );
    h.app.flush();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "host DnD action renegotiated to preferred Move",
        |h| {
            dnd_handle.chosen_action() == SmithayDndAction::Move
                && h.app
                    .state
                    .dnd_events
                    .iter()
                    .any(|ev| matches!(ev, AppDndEvent::Action(ClientDndAction::Move)))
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

    let drop_idx = h
        .app
        .state
        .dnd_events
        .iter()
        .position(|ev| matches!(ev, AppDndEvent::Drop))
        .expect("Remote app must record AppDndEvent::Drop.");
    let leave_indices: Vec<usize> = h
        .app
        .state
        .dnd_events
        .iter()
        .enumerate()
        .filter_map(|(i, ev)| matches!(ev, AppDndEvent::Leave).then_some(i))
        .collect();
    assert_eq!(
        leave_indices.len(),
        1,
        "Expected exactly one AppDndEvent::Leave after drop, got {:?}.",
        h.app.state.dnd_events,
    );
    assert!(
        leave_indices[0] > drop_idx,
        "AppDndEvent::Leave must follow AppDndEvent::Drop: {:?}.",
        h.app.state.dnd_events,
    );
    assert!(
        !h.server
            .state()
            .seat
            .get_pointer()
            .is_some_and(|p| p.is_grabbed()),
        "wprsd pointer grab must be released after DnD drop.",
    );

    h.app.state.pointer_events.clear();
    h.host.pointer_motion(&host_surface, 100.0, 120.0);
    h.host.pointer_motion(&host_surface, 110.0, 130.0);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "normal pointer input resumes after DnD drop",
        |h| {
            h.app.state.pointer_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppPointerEvent::Motion { x, y }
                        if (*x - 110.0).abs() < 1e-3 && (*y - 130.0).abs() < 1e-3
                )
            })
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
        "wprsd observes disconnect and clears connected flag",
        |h| !h.server.state().serializer.other_end_connected(),
    );
    // Confirm the remote app connection to `wprsd` remains healthy while detached.
    h.roundtrip_app();

    // Connect a brand-new `wprsc` instance to the SAME `wprsd` socket against a
    // fresh `MockHost`.
    h.reconnect_client_on_fresh_host(ClientOptions {
        title_prefix: String::new(),
    });

    h.pump_until(
        DEFAULT_TIMEOUT,
        "toplevel + subsurface resynced to fresh host after reconnect",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.toplevel_z_order(0).len() == 2
                && h.host.toplevel_z_order(0).iter().all(|id| {
                    h.host
                        .surface_record(id)
                        .is_some_and(|rec| rec.buffer.is_some())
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
    h.pump_until(DEFAULT_TIMEOUT, "post-reconnect keyboard key", |h| {
        h.app
            .state
            .keyboard_events
            .iter()
            .filter(|ev| {
                matches!(ev, AppKeyboardEvent::Enter { surface_id, .. } if *surface_id == app_surface_id)
            })
            .count()
            >= 1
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

/// Flushes both the forward (`RemoteApp -> wprsd -> wprsc -> MockHost`) and
/// reverse (`MockHost -> wprsc -> wprsd -> RemoteApp`) pipes by creating a
/// temporary fence toplevel, delivering a sentinel host configure back to
/// `RemoteApp`, and destroying the fence.
fn bidirectional_toplevel_fence(h: &mut E2eHarness) {
    let base_count = h.host.toplevel_count();
    let fence = h
        .app
        .create_toplevel("Bidirectional Fence", "org.wprs.e2e.bidir-fence", None);
    let fence_xdg_id = fence.xdg_surface.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "bidirectional fence toplevel reaches host",
        |h| h.host.toplevel_count() == base_count + 1,
    );
    h.host
        .send_toplevel_configure(base_count, Some((123, 456)), &[]);
    h.pump_until(
        DEFAULT_TIMEOUT,
        "bidirectional fence sentinel configure reaches remote app",
        |h| {
            h.app.state.toplevel_configures.iter().any(|cfg| {
                cfg.xdg_surface_id == fence_xdg_id && cfg.width == 123 && cfg.height == 456
            })
        },
    );
    fence.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "bidirectional fence destroyed", |h| {
        h.host.toplevel_count() == base_count
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_unmap_remap_unblocks_withheld_frame_callbacks() {
    let mut h = E2eHarness::with_default_options("unmap-remap-held-frame");
    h.host.state.hold_frame_callbacks = true;

    let frame1 = make_pattern_frame(160, 120, 41);
    let (toplevel, _buf1) = map_initial_toplevel(
        &mut h,
        "Unmap Remap Held Frame",
        "org.wprs.e2e.unmap-held-frame",
        None,
        160,
        120,
        &frame1,
    );
    let host_surface_id = h.host.toplevel_surface(0).id();
    let app_xdg_id = toplevel.xdg_surface.id();
    assert_eq!(
        h.host
            .surface_record(&host_surface_id)
            .expect("Host surface record missing.")
            .frame_callback_requests,
        1,
        "Initial mapped frame should leave one host frame callback withheld.",
    );

    // Flush both pipes before snapshotting `prev_cfg_count` so the host's
    // initial configure from `map_initial_toplevel` cannot arrive after the
    // snapshot.
    bidirectional_toplevel_fence(&mut h);
    let prev_cfg_count = h
        .app
        .state
        .toplevel_configures
        .iter()
        .filter(|cfg| cfg.xdg_surface_id == app_xdg_id)
        .count();

    // Unmap while the prior host frame callback is still withheld; `clear_buffer`
    // must unblock `frame_callback_completed` and `handle_commit` must reset
    // `configured = false` so the host receives `attach(None) + commit()`
    // immediately.
    toplevel.surface.attach(None, 0, 0);
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "host buffer cleared on unmap despite withheld frame callback",
        |h| h.host.toplevel_buffer(0).is_none(),
    );

    // Bidirectional fence confirming no spurious configure was forwarded back
    // to `RemoteApp` while the toplevel is unmapped.
    bidirectional_toplevel_fence(&mut h);
    assert_eq!(
        h.app
            .state
            .toplevel_configures
            .iter()
            .filter(|cfg| cfg.xdg_surface_id == app_xdg_id)
            .count(),
        prev_cfg_count,
        "Hidden toplevel must not receive a configure before its remap commit.",
    );

    // Bufferless remap commit while host frame callbacks remain withheld must
    // deliver a fresh remap configure and allow presenting frame 2.
    toplevel.surface.commit();
    h.app.flush();

    h.pump_until(
        DEFAULT_TIMEOUT,
        "fresh remap configure on remote app",
        |h| {
            h.app
                .state
                .toplevel_configures
                .iter()
                .filter(|cfg| cfg.xdg_surface_id == app_xdg_id)
                .count()
                > prev_cfg_count
        },
    );
    let remap_cfg = h
        .app
        .state
        .toplevel_configures
        .iter()
        .rfind(|cfg| cfg.xdg_surface_id == app_xdg_id)
        .expect("Remap configure missing.")
        .clone();
    toplevel.xdg_surface.ack_configure(remap_cfg.serial);
    let frame2 = make_pattern_frame(160, 120, 82);
    let _buf2 = commit_toplevel_frame(&mut h, &toplevel, 160, 120, (0, 0, 160, 120), &frame2, 2);

    assert_eq!(
        h.host.toplevel_buffer(0).expect("Remapped buffer.").pixels,
        frame2,
    );
    assert_eq!(
        h.host
            .surface_record(&host_surface_id)
            .expect("Host surface record missing.")
            .frame_callback_requests,
        2,
        "Remapped frame should request a fresh withheld host frame callback.",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn e2e_toplevel_min_max_size_without_window_geometry() {
    let mut h = E2eHarness::with_default_options("min-max-no-geom");

    let toplevel = h
        .app
        .create_toplevel("Size Bounds Window", "org.wprs.e2e.size-bounds", None);
    let xdg_id = toplevel.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "initial configure for size bounds", |h| {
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
        .expect("Initial configure missing.")
        .clone();

    // Intentionally omit `set_window_geometry` so `window_geometry` stays `None`
    // while `set_min_size`/`set_max_size` are applied.
    toplevel.xdg_surface.ack_configure(init_cfg.serial);
    toplevel.xdg_toplevel.set_min_size(200, 120);
    toplevel.xdg_toplevel.set_max_size(640, 480);
    let frame1 = make_pattern_frame(240, 160, 51);
    let _buf1 = commit_toplevel_frame(&mut h, &toplevel, 240, 160, (0, 0, 240, 160), &frame1, 1);

    assert_eq!(h.host.toplevel_window_geometry(0), None);
    assert_eq!(h.host.toplevel_min_size(0), Some((200, 120)));
    assert_eq!(h.host.toplevel_max_size(0), Some((640, 480)));

    // Inverted max width (`max_w = 400 < min_w = 500`) must be sanitized up to
    // `min_w` while keeping unbounded height (`max_h = 0`) intact.
    toplevel.xdg_toplevel.set_min_size(500, 300);
    toplevel.xdg_toplevel.set_max_size(400, 0);
    let frame2 = make_pattern_frame(240, 160, 52);
    let _buf2 = commit_toplevel_frame(&mut h, &toplevel, 240, 160, (0, 0, 240, 160), &frame2, 2);

    assert_eq!(h.host.toplevel_window_geometry(0), None);
    assert_eq!(h.host.toplevel_min_size(0), Some((500, 300)));
    assert_eq!(h.host.toplevel_max_size(0), Some((500, 0)));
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
    bidirectional_toplevel_fence(&mut h);
    let configures_before_spurious = h.app.state.popup_configures.len();
    h.host.send_spurious_popup_configure(0, 99, 77, 150, 95);
    bidirectional_toplevel_fence(&mut h);
    assert_eq!(
        h.app.state.popup_configures.len(),
        configures_before_spurious,
        "Extra host xdg_popup.configure on non-reactive popup must be ignored cleanly.",
    );
    assert_eq!(h.host.popup_count(), 1);
    {
        let popups = h.server.state().xdg_shell_state.popup_surfaces();
        assert_eq!(popups.len(), 1);
        let server_pending_is_none = compositor::with_states(popups[0].wl_surface(), |states| {
            states
                .data_map
                .get::<XdgPopupSurfaceData>()
                .expect("Popup surface missing XdgPopupSurfaceData.")
                .lock()
                .unwrap()
                .server_pending
                .is_none()
        });
        assert!(
            server_pending_is_none,
            "Ignored non-reactive host popup configure must not leave dirty server_pending.",
        );
    }

    // Teardown via role destroy + trailing attach(NULL) + commit creates zero
    // zombie host `wl_surface` objects. Each `bidirectional_toplevel_fence`
    // below creates one host `wl_surface` for its temporary fence toplevel
    // (`expected_created += 1`), so any extra surface is a zombie.
    let mut expected_created = h.host.state.created_surfaces;

    popup.xdg_popup.destroy();
    popup.xdg_surface.destroy();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host popup destroyed", |h| {
        h.host.popup_count() == 0
    });
    popup.surface.attach(None, 0, 0);
    popup.surface.commit();
    h.app.flush();
    bidirectional_toplevel_fence(&mut h);
    expected_created += 1;
    assert_eq!(
        h.host.state.created_surfaces, expected_created,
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
    bidirectional_toplevel_fence(&mut h);
    expected_created += 1;
    assert_eq!(
        h.host.state.created_surfaces, expected_created,
        "Trailing roleless unmap commit on torn-down toplevel created a zombie host surface.",
    );
    parent_surface.destroy();
    h.app.flush();
    bidirectional_toplevel_fence(&mut h);
    expected_created += 1;
    assert_eq!(
        h.host.state.surfaces.len(),
        baseline_surfaces,
        "All host surfaces should be cleaned up after teardown.",
    );
    assert_eq!(
        h.host.state.created_surfaces, expected_created,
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
    h.pump_until(DEFAULT_TIMEOUT, "wprsd transitions to detached", |h| {
        !h.server.state().serializer.other_end_connected()
    });
    h.roundtrip_app();
    let cfg_count_before_reconnect = h.app.state.toplevel_configures.len();

    let mut fresh_host = MockHost::new();
    fresh_host.set_initial_toplevel_bounds(Some((1600, 900)));
    fresh_host.set_ignore_unmapped_window_geometry(true);
    h.reconnect_client_on_host(
        ClientOptions {
            title_prefix: String::new(),
        },
        fresh_host,
    );

    h.pump_until(
        DEFAULT_TIMEOUT,
        "resynced CSD toplevel mapped on fresh host and bounds forwarded",
        |h| {
            h.host.toplevel_count() == 1
                && h.host.toplevel_buffer(0).is_some()
                && h.app.state.toplevel_configures.len() > cfg_count_before_reconnect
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
