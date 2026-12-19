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

use super::*;

fn rect_tuple(r: X11Rectangle) -> (i16, i16, u16, u16) {
    (r.x, r.y, r.width, r.height)
}

#[test]
fn test_default_window_shape_rect_border_widths_and_saturation() {
    assert_eq!(
        rect_tuple(default_window_shape_rect(200, 120, 0)),
        (0, 0, 200, 120)
    );
    assert_eq!(
        rect_tuple(default_window_shape_rect(200, 120, 4)),
        (-4, -4, 208, 128)
    );
    assert_eq!(
        rect_tuple(default_window_shape_rect(u16::MAX, 10, u16::MAX)),
        (-i16::MAX, -i16::MAX, u16::MAX, u16::MAX)
    );
}

#[test]
fn test_should_mirror_initial_input_shape_cases() {
    let full = X11Rectangle {
        x: 0,
        y: 0,
        width: 200,
        height: 120,
    };
    assert!(!should_mirror_initial_input_shape(
        &[full],
        200,
        120,
        0,
        None
    ));

    let bordered = X11Rectangle {
        x: -2,
        y: -2,
        width: 204,
        height: 124,
    };
    assert!(!should_mirror_initial_input_shape(
        &[bordered],
        200,
        120,
        2,
        None
    ));

    // Bounding-shaped window with unset `SK::INPUT` may report either the
    // full window box or the bounding extents box as a single rectangle.
    let bounding = X11Rectangle {
        x: 20,
        y: 10,
        width: 80,
        height: 60,
    };
    assert!(!should_mirror_initial_input_shape(
        &[full],
        200,
        120,
        0,
        Some(bounding)
    ));
    assert!(!should_mirror_initial_input_shape(
        &[bounding],
        200,
        120,
        0,
        Some(bounding)
    ));

    // Empty input shape (click-through) must be mirrored.
    assert!(should_mirror_initial_input_shape(&[], 200, 120, 0, None));
    assert!(should_mirror_initial_input_shape(
        &[],
        200,
        120,
        0,
        Some(bounding)
    ));

    // Sub-rectangle or multi-rectangle input shapes must be mirrored.
    let sub = X11Rectangle {
        x: 10,
        y: 10,
        width: 50,
        height: 40,
    };
    assert!(should_mirror_initial_input_shape(&[sub], 200, 120, 0, None));
    assert!(should_mirror_initial_input_shape(
        &[sub],
        200,
        120,
        0,
        Some(bounding)
    ));
    assert!(should_mirror_initial_input_shape(
        &[
            sub,
            X11Rectangle {
                x: 80,
                y: 20,
                width: 30,
                height: 30,
            },
        ],
        200,
        120,
        0,
        None,
    ));
}

#[test]
fn test_plan_frame_input_shape_combinations() {
    assert_eq!(plan_frame_input_shape(None, 10, true, false), None);
    assert_eq!(
        plan_frame_input_shape(Some(20), 10, false, false),
        Some(FrameInputShapeAction::Reset { frame_win: 20 })
    );
    assert_eq!(
        plan_frame_input_shape(Some(20), 10, true, false),
        Some(FrameInputShapeAction::FromBounding {
            frame_win: 20,
            client_win: 10,
        })
    );
    assert_eq!(
        plan_frame_input_shape(Some(20), 10, false, true),
        Some(FrameInputShapeAction::FromInput {
            frame_win: 20,
            client_win: 10,
        })
    );
    assert_eq!(
        plan_frame_input_shape(Some(20), 10, true, true),
        Some(FrameInputShapeAction::FromBoundingAndInput {
            frame_win: 20,
            client_win: 10,
        })
    );
}

#[test]
fn test_apply_bounding_shape_mask_xrgb_argb_and_clamping() {
    // 4x2 buffer, stride 16.
    // Source XRGB8888 (A byte intentionally 0 to verify force_opaque_alpha sets 0xFF).
    let mut src = vec![0u8; 32];
    for i in 0..8 {
        src[i * 4] = 0x10 + i as u8;
        src[i * 4 + 1] = 0x20 + i as u8;
        src[i * 4 + 2] = 0x30 + i as u8;
        src[i * 4 + 3] = 0x00;
    }

    let mut dst = vec![0xAAu8; 32];
    // Include negative-origin and out-of-bounds rect to exercise clamping.
    apply_bounding_shape_mask(
        &src,
        &mut dst,
        4,
        2,
        16,
        true,
        &[
            X11Rectangle {
                x: -1,
                y: 0,
                width: 2,
                height: 1,
            },
            X11Rectangle {
                x: 2,
                y: 1,
                width: 10,
                height: 5,
            },
        ],
    );
    // Row 0: pixel (0, 0) inside (-1..1), pixels (1..4, 0) outside.
    assert_eq!(&dst[0..4], &[0x10, 0x20, 0x30, 0xFF]);
    assert_eq!(&dst[4..16], &[0u8; 12]);
    // Row 1: pixels (0..2, 1) outside, pixels (2..4, 1) inside.
    assert_eq!(&dst[16..24], &[0u8; 8]);
    assert_eq!(&dst[24..28], &[0x16, 0x26, 0x36, 0xFF]);
    assert_eq!(&dst[28..32], &[0x17, 0x27, 0x37, 0xFF]);

    // ARGB8888 source preserves translucent alpha inside shape and zeros outside.
    src[3] = 0x80;
    apply_bounding_shape_mask(
        &src,
        &mut dst,
        4,
        2,
        16,
        false,
        &[X11Rectangle {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        }],
    );
    assert_eq!(&dst[0..4], &[0x10, 0x20, 0x30, 0x80]);
    assert_eq!(&dst[4..32], &[0u8; 28]);

    // Empty bounding shape zeroes the entire surface.
    apply_bounding_shape_mask(&src, &mut dst, 4, 2, 16, true, &[]);
    assert_eq!(dst, vec![0u8; 32]);
}

#[test]
fn test_x11_shape_input_region_intersection_and_scaling() {
    assert_eq!(x11_shape_input_region(None, None, 1.0), None);

    let bnd = [X11Rectangle {
        x: 10,
        y: 20,
        width: 100,
        height: 60,
    }];
    let inp = [X11Rectangle {
        x: 50,
        y: 30,
        width: 80,
        height: 40,
    }];

    let bnd_only = x11_shape_input_region(Some(&bnd), None, 1.0).unwrap();
    assert_eq!(
        bnd_only.rects(),
        &[RegionRect {
            kind: RectangleKind::Add,
            rect: SerRectangle::new(10, 20, 100, 60),
        }]
    );

    // Intersection: x in [50, 110) => w=60, y in [30, 70) => h=40.
    let intersected = x11_shape_input_region(Some(&bnd), Some(&inp), 1.0).unwrap();
    assert_eq!(
        intersected.rects(),
        &[RegionRect {
            kind: RectangleKind::Add,
            rect: SerRectangle::new(50, 30, 60, 40),
        }]
    );

    // Scale 2 maps pixel coords to surface-local coords with outer rounding.
    let scaled = x11_shape_input_region(
        Some(&[X11Rectangle {
            x: 1,
            y: 2,
            width: 5,
            height: 6,
        }]),
        None,
        2.0,
    )
    .unwrap();
    assert_eq!(
        scaled.rects(),
        &[RegionRect {
            kind: RectangleKind::Add,
            rect: SerRectangle::new(0, 1, 3, 3),
        }]
    );

    // Empty input shape produces an explicit empty click-through Region.
    let empty = x11_shape_input_region(Some(&bnd), Some(&[]), 1.0).unwrap();
    assert!(empty.rects().is_empty());
}

#[test]
fn test_masked_retained_buffer_promotes_xrgb_to_argb() {
    let unmasked = RetainedBuffer {
        metadata: BufferMetadata {
            width: 2,
            height: 1,
            stride: 8,
            format: BufferFormat::Xrgb8888,
        },
        pixels: vec![0x11, 0x22, 0x33, 0x00, 0x44, 0x55, 0x66, 0x00],
    };
    let masked = masked_retained_buffer(
        &unmasked,
        &[X11Rectangle {
            x: 1,
            y: 0,
            width: 1,
            height: 1,
        }],
    )
    .unwrap();
    assert_eq!(masked.metadata.format, BufferFormat::Argb8888);
    assert_eq!(
        masked.pixels,
        vec![0x00, 0x00, 0x00, 0x00, 0x44, 0x55, 0x66, 0xFF]
    );
}

#[test]
fn test_shape_rect_count_intersection_and_area_caps() {
    // Empty shape stays empty (distinct from None / unshaped).
    assert!(cap_shape_rects(Vec::new()).is_empty());

    // Lists larger than MAX_SHAPE_RECTS collapse to a single bounding box.
    let many: Vec<X11Rectangle> = (0..(MAX_SHAPE_RECTS + 20) as i16)
        .map(|i| X11Rectangle {
            x: i * 2,
            y: i,
            width: 2,
            height: 2,
        })
        .collect();
    let capped = cap_shape_rects(many);
    assert_eq!(capped.len(), 1);
    assert_eq!(capped[0].x, 0);
    assert_eq!(capped[0].y, 0);

    // 20 horizontal x 20 vertical stripes produce 400 intersections (> 256),
    // which must collapse cleanly to a single bounding-box intersection.
    let horiz: Vec<X11Rectangle> = (0..20i16)
        .map(|i| X11Rectangle {
            x: 0,
            y: i * 2,
            width: 40,
            height: 1,
        })
        .collect();
    let vert: Vec<X11Rectangle> = (0..20i16)
        .map(|i| X11Rectangle {
            x: i * 2,
            y: 0,
            width: 1,
            height: 40,
        })
        .collect();
    let region = x11_shape_input_region(Some(&horiz), Some(&vert), 1.0).unwrap();
    assert_eq!(
        region,
        Region::from_rects([RegionRect {
            kind: RectangleKind::Add,
            rect: SerRectangle::new(0, 0, 39, 39),
        }])
    );

    // Many overlapping full-window rects hit the masked-area cap and still
    // produce the exact bounding-box mask.
    let overlapping = vec![
        X11Rectangle {
            x: 1,
            y: 0,
            width: 3,
            height: 2,
        };
        200
    ];
    let src = vec![0x77u8; 4 * 2 * 4];
    let mut dst = vec![0u8; 4 * 2 * 4];
    apply_bounding_shape_mask(&src, &mut dst, 4, 2, 16, true, &overlapping);
    assert_eq!(&dst[0..4], &[0, 0, 0, 0]);
    assert_eq!(&dst[4..8], &[0x77, 0x77, 0x77, 0xFF]);
}

#[test]
fn x11_shape_input_region_handles_tiny_scale_without_overflow() {
    let rects = [X11Rectangle {
        x: -10,
        y: -10,
        width: 20,
        height: 20,
    }];
    let region = x11_shape_input_region(Some(&rects), None, 1e-10).expect("active shape region");
    assert_eq!(
        region.rects(),
        &[RegionRect {
            kind: RectangleKind::Add,
            rect: SerRectangle::new(i32::MIN, i32::MIN, i32::MAX, i32::MAX),
        }]
    );
}

#[cfg(not(miri))]
mod wire_tests {
    use std::collections::HashMap;
    use std::ffi::OsStr;
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::os::unix::net::UnixListener;
    use std::path::Path;
    use std::path::PathBuf;
    use std::process::Child;
    use std::process::Command;
    use std::process::Stdio;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;
    use std::thread;
    use std::thread::JoinHandle;
    use std::time::Duration;
    use std::time::Instant;

    use calloop::EventLoop;
    use calloop::Interest;
    use calloop::Mode;
    use calloop::PostAction;
    use calloop::generic::Generic;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_popup as outer_xdg_popup;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_popup::XdgPopup as OuterXdgPopup;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_positioner as outer_xdg_positioner;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_positioner::XdgPositioner as OuterXdgPositioner;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_surface as outer_xdg_surface;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_surface::XdgSurface as OuterXdgSurface;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel as outer_xdg_toplevel;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::XdgToplevel as OuterXdgToplevel;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base as outer_xdg_wm_base;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base::XdgWmBase as OuterXdgWmBase;
    use smithay::reexports::wayland_server::Client as ServerClient;
    use smithay::reexports::wayland_server::DataInit;
    use smithay::reexports::wayland_server::Dispatch as ServerDispatch;
    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::DisplayHandle;
    use smithay::reexports::wayland_server::GlobalDispatch;
    use smithay::reexports::wayland_server::New;
    use smithay::reexports::wayland_server::Resource;
    use smithay::reexports::wayland_server::WEnum;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as OuterWlBuffer;
    use smithay::reexports::wayland_server::protocol::wl_callback::WlCallback as OuterWlCallback;
    use smithay::reexports::wayland_server::protocol::wl_compositor as outer_compositor;
    use smithay::reexports::wayland_server::protocol::wl_compositor::WlCompositor as OuterWlCompositor;
    use smithay::reexports::wayland_server::protocol::wl_data_device::WlDataDevice as OuterWlDataDevice;
    use smithay::reexports::wayland_server::protocol::wl_data_device_manager as outer_ddm;
    use smithay::reexports::wayland_server::protocol::wl_data_device_manager::WlDataDeviceManager as OuterWlDataDeviceManager;
    use smithay::reexports::wayland_server::protocol::wl_output as outer_output;
    use smithay::reexports::wayland_server::protocol::wl_output::WlOutput as OuterWlOutput;
    use smithay::reexports::wayland_server::protocol::wl_region as outer_region;
    use smithay::reexports::wayland_server::protocol::wl_region::WlRegion as OuterWlRegion;
    use smithay::reexports::wayland_server::protocol::wl_seat as outer_seat;
    use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat as OuterWlSeat;
    use smithay::reexports::wayland_server::protocol::wl_shm as outer_shm;
    use smithay::reexports::wayland_server::protocol::wl_shm::WlShm as OuterWlShm;
    use smithay::reexports::wayland_server::protocol::wl_shm_pool as outer_shm_pool;
    use smithay::reexports::wayland_server::protocol::wl_shm_pool::WlShmPool as OuterWlShmPool;
    use smithay::reexports::wayland_server::protocol::wl_subcompositor as outer_subcomp;
    use smithay::reexports::wayland_server::protocol::wl_subcompositor::WlSubcompositor as OuterWlSubcompositor;
    use smithay::reexports::wayland_server::protocol::wl_subsurface as outer_subsurface;
    use smithay::reexports::wayland_server::protocol::wl_subsurface::WlSubsurface as OuterWlSubsurface;
    use smithay::reexports::wayland_server::protocol::wl_surface as outer_surface;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as OuterWlSurface;
    use smithay::xwayland::X11Wm;
    use smithay::xwayland::XWayland;
    use smithay::xwayland::XWaylandEvent;
    use x11rb::connection::Connection;
    use x11rb::protocol::shape;
    use x11rb::protocol::shape::SK;
    use x11rb::protocol::shape::SO;
    use x11rb::protocol::xproto::AtomEnum;
    use x11rb::protocol::xproto::ClipOrdering;
    use x11rb::protocol::xproto::ColormapAlloc;
    use x11rb::protocol::xproto::ConnectionExt as _;
    use x11rb::protocol::xproto::CreateGCAux;
    use x11rb::protocol::xproto::CreateWindowAux;
    use x11rb::protocol::xproto::EventMask;
    use x11rb::protocol::xproto::ImageFormat;
    use x11rb::protocol::xproto::PropMode;
    use x11rb::protocol::xproto::Rectangle as X11Rect;
    use x11rb::protocol::xproto::VisualClass;
    use x11rb::protocol::xproto::WindowClass;
    use x11rb::rust_connection::RustConnection;
    use x11rb::wrapper::ConnectionExt as _;

    use crate::xwayland_xdg_shell::Role;
    use crate::xwayland_xdg_shell::WprsState;
    use crate::xwayland_xdg_shell::compositor::DecorationBehavior;
    use crate::xwayland_xdg_shell::reconnect::OuterReconnectConfig;

    #[derive(Debug, Clone, Eq, PartialEq)]
    enum RegionOp {
        Add(i32, i32, i32, i32),
        Subtract(i32, i32, i32, i32),
    }

    #[derive(Debug, Clone)]
    struct CapturedBuffer {
        width: i32,
        height: i32,
        stride: i32,
        format: outer_shm::Format,
        pixels: Vec<u8>,
    }

    impl CapturedBuffer {
        fn pixel_bgra(&self, x: i32, y: i32) -> Option<[u8; 4]> {
            if x < 0 || y < 0 || x >= self.width || y >= self.height {
                return None;
            }
            let off = (y as usize) * (self.stride as usize) + (x as usize) * 4;
            let px = self.pixels.get(off..off + 4)?;
            Some([px[0], px[1], px[2], px[3]])
        }
    }

    #[derive(Debug, Clone, Default)]
    struct SurfaceSnapshot {
        title: String,
        configured: bool,
        buffer: Option<CapturedBuffer>,
        input_region: Option<Vec<RegionOp>>,
        opaque_region: Option<Vec<RegionOp>>,
        commit_count: u64,
    }

    #[derive(Debug, Default)]
    struct OuterSnapshot {
        surfaces: HashMap<u32, SurfaceSnapshot>,
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("wprs-shape-{prefix}-{}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn socket_path(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    struct ChildGuard(Child);

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    struct DummyClientData;

    impl ClientData for DummyClientData {
        fn initialized(&self, _client_id: ClientId) {}
        fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
    }

    #[derive(Clone)]
    struct ShmPoolData {
        file: Arc<File>,
    }

    #[derive(Clone)]
    struct ShmBufferData {
        file: Arc<File>,
        offset: u64,
        width: i32,
        height: i32,
        stride: i32,
        format: outer_shm::Format,
    }

    struct OuterServerState {
        snapshot: Arc<Mutex<OuterSnapshot>>,
        regions: HashMap<u32, Vec<RegionOp>>,
        pending_buffers: HashMap<u32, Option<ShmBufferData>>,
        pending_input_regions: HashMap<u32, Option<Vec<RegionOp>>>,
        pending_opaque_regions: HashMap<u32, Option<Vec<RegionOp>>>,
        xdg_surfaces: HashMap<u32, OuterXdgSurface>,
        xdg_surface_to_wl_surface: HashMap<u32, u32>,
        xdg_toplevels: HashMap<u32, (u32, OuterXdgToplevel)>,
        xdg_popups: HashMap<u32, (u32, OuterXdgPopup)>,
        surfaces_with_initial_configure: HashMap<u32, bool>,
        pending_frame_callbacks: Vec<OuterWlCallback>,
        next_serial: u32,
    }

    impl OuterServerState {
        fn next_serial(&mut self) -> u32 {
            self.next_serial += 1;
            self.next_serial
        }
    }

    impl GlobalDispatch<OuterWlCompositor, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlCompositor>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterWlCompositor, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlCompositor,
            request: outer_compositor::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_compositor::Request::CreateSurface { id } => {
                    data_init.init(id, ());
                },
                outer_compositor::Request::CreateRegion { id } => {
                    let reg = data_init.init(id, ());
                    state.regions.insert(reg.id().protocol_id(), Vec::new());
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterWlRegion, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterWlRegion,
            request: outer_region::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            let rid = resource.id().protocol_id();
            match request {
                outer_region::Request::Add {
                    x,
                    y,
                    width,
                    height,
                } => {
                    state
                        .regions
                        .entry(rid)
                        .or_default()
                        .push(RegionOp::Add(x, y, width, height));
                },
                outer_region::Request::Subtract {
                    x,
                    y,
                    width,
                    height,
                } => {
                    state
                        .regions
                        .entry(rid)
                        .or_default()
                        .push(RegionOp::Subtract(x, y, width, height));
                },
                outer_region::Request::Destroy => {
                    state.regions.remove(&rid);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterWlSurface, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterWlSurface,
            request: outer_surface::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            let sid = resource.id().protocol_id();
            match request {
                outer_surface::Request::Attach { buffer, .. } => {
                    let buf_data = buffer
                        .as_ref()
                        .and_then(|b| b.data::<ShmBufferData>().cloned());
                    if let Some(buf) = buffer {
                        buf.release();
                    }
                    state.pending_buffers.insert(sid, buf_data);
                },
                outer_surface::Request::SetInputRegion { region } => {
                    let ops = region.map(|r| {
                        state
                            .regions
                            .get(&r.id().protocol_id())
                            .cloned()
                            .unwrap_or_default()
                    });
                    state.pending_input_regions.insert(sid, ops);
                },
                outer_surface::Request::SetOpaqueRegion { region } => {
                    let ops = region.map(|r| {
                        state
                            .regions
                            .get(&r.id().protocol_id())
                            .cloned()
                            .unwrap_or_default()
                    });
                    state.pending_opaque_regions.insert(sid, ops);
                },
                outer_surface::Request::Frame { callback } => {
                    let cb = data_init.init(callback, ());
                    state.pending_frame_callbacks.push(cb);
                },
                outer_surface::Request::Commit => {
                    if let Some((xdg_sid, toplevel)) =
                        state.xdg_toplevels.iter().find_map(|(_, (xid, tl))| {
                            (state.xdg_surface_to_wl_surface.get(xid) == Some(&sid))
                                .then(|| (*xid, tl.clone()))
                        })
                        && !state.surfaces_with_initial_configure.contains_key(&sid)
                    {
                        state.surfaces_with_initial_configure.insert(sid, true);
                        toplevel.configure(0, 0, Vec::new());
                        let serial = state.next_serial();
                        if let Some(xdg_surf) = state.xdg_surfaces.get(&xdg_sid) {
                            xdg_surf.configure(serial);
                        }
                        state
                            .snapshot
                            .lock()
                            .unwrap()
                            .surfaces
                            .entry(sid)
                            .or_default()
                            .configured = true;
                    }

                    if let Some((xdg_sid, popup)) =
                        state.xdg_popups.iter().find_map(|(_, (xid, pop))| {
                            (state.xdg_surface_to_wl_surface.get(xid) == Some(&sid))
                                .then(|| (*xid, pop.clone()))
                        })
                        && !state.surfaces_with_initial_configure.contains_key(&sid)
                    {
                        state.surfaces_with_initial_configure.insert(sid, true);
                        popup.configure(0, 0, 100, 100);
                        let serial = state.next_serial();
                        if let Some(xdg_surf) = state.xdg_surfaces.get(&xdg_sid) {
                            xdg_surf.configure(serial);
                        }
                        state
                            .snapshot
                            .lock()
                            .unwrap()
                            .surfaces
                            .entry(sid)
                            .or_default()
                            .configured = true;
                    }

                    let mut snap = state.snapshot.lock().unwrap();
                    let rec = snap.surfaces.entry(sid).or_default();
                    rec.commit_count += 1;

                    if let Some(input_ops) = state.pending_input_regions.remove(&sid) {
                        rec.input_region = input_ops;
                    }
                    if let Some(opaque_ops) = state.pending_opaque_regions.remove(&sid) {
                        rec.opaque_region = opaque_ops;
                    }
                    if let Some(Some(buf_data)) = state.pending_buffers.get(&sid).cloned() {
                        let byte_len =
                            (buf_data.stride.max(0) as usize) * (buf_data.height.max(0) as usize);
                        let mut pixels = vec![0u8; byte_len];
                        if byte_len > 0
                            && buf_data
                                .file
                                .read_exact_at(&mut pixels, buf_data.offset)
                                .is_ok()
                        {
                            rec.buffer = Some(CapturedBuffer {
                                width: buf_data.width,
                                height: buf_data.height,
                                stride: buf_data.stride,
                                format: buf_data.format,
                                pixels,
                            });
                        }
                    }
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterWlCallback, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlCallback,
            _request: <OuterWlCallback as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterWlShm, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlShm>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            let shm = data_init.init(resource, ());
            shm.format(outer_shm::Format::Argb8888);
            shm.format(outer_shm::Format::Xrgb8888);
        }
    }

    impl ServerDispatch<OuterWlShm, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlShm,
            request: outer_shm::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_shm::Request::CreatePool { id, fd, .. } = request {
                let file = Arc::new(File::from(fd));
                data_init.init(id, ShmPoolData { file });
            }
        }
    }

    impl ServerDispatch<OuterWlShmPool, ShmPoolData> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlShmPool,
            request: outer_shm_pool::Request,
            data: &ShmPoolData,
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_shm_pool::Request::CreateBuffer {
                id,
                offset,
                width,
                height,
                stride,
                format,
            } = request
            {
                let fmt = match format {
                    WEnum::Value(fmt) => fmt,
                    WEnum::Unknown(_) => outer_shm::Format::Argb8888,
                };
                data_init.init(
                    id,
                    ShmBufferData {
                        file: Arc::clone(&data.file),
                        offset: offset.max(0) as u64,
                        width,
                        height,
                        stride,
                        format: fmt,
                    },
                );
            }
        }
    }

    impl ServerDispatch<OuterWlBuffer, ShmBufferData> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlBuffer,
            _request: <OuterWlBuffer as Resource>::Request,
            _data: &ShmBufferData,
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterWlSubcompositor, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlSubcompositor>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterWlSubcompositor, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlSubcompositor,
            request: outer_subcomp::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_subcomp::Request::GetSubsurface { id, .. } = request {
                data_init.init(id, ());
            }
        }
    }

    impl ServerDispatch<OuterWlSubsurface, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlSubsurface,
            _request: outer_subsurface::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterXdgWmBase, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterXdgWmBase>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterXdgWmBase, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterXdgWmBase,
            request: outer_xdg_wm_base::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_xdg_wm_base::Request::CreatePositioner { id } => {
                    data_init.init(id, ());
                },
                outer_xdg_wm_base::Request::GetXdgSurface { id, surface } => {
                    let xdg_surf = data_init.init(id, ());
                    let xid = xdg_surf.id().protocol_id();
                    state
                        .xdg_surface_to_wl_surface
                        .insert(xid, surface.id().protocol_id());
                    state.xdg_surfaces.insert(xid, xdg_surf);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterXdgPositioner, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterXdgPositioner,
            _request: outer_xdg_positioner::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl ServerDispatch<OuterXdgSurface, ()> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterXdgSurface,
            request: outer_xdg_surface::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            let xid = resource.id().protocol_id();
            match request {
                outer_xdg_surface::Request::GetToplevel { id } => {
                    let wl_sid = *state.xdg_surface_to_wl_surface.get(&xid).unwrap();
                    let tl = data_init.init(id, wl_sid);
                    state.xdg_toplevels.insert(tl.id().protocol_id(), (xid, tl));
                    state
                        .snapshot
                        .lock()
                        .unwrap()
                        .surfaces
                        .entry(wl_sid)
                        .or_default();
                },
                outer_xdg_surface::Request::GetPopup { id, .. } => {
                    let wl_sid = *state.xdg_surface_to_wl_surface.get(&xid).unwrap();
                    let pop = data_init.init(id, wl_sid);
                    state.xdg_popups.insert(pop.id().protocol_id(), (xid, pop));
                    state
                        .snapshot
                        .lock()
                        .unwrap()
                        .surfaces
                        .entry(wl_sid)
                        .or_default();
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterXdgPopup, u32> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterXdgPopup,
            _request: outer_xdg_popup::Request,
            _wl_sid: &u32,
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl ServerDispatch<OuterXdgToplevel, u32> for OuterServerState {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterXdgToplevel,
            request: outer_xdg_toplevel::Request,
            &wl_sid: &u32,
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_xdg_toplevel::Request::SetTitle { title } = request {
                state
                    .snapshot
                    .lock()
                    .unwrap()
                    .surfaces
                    .entry(wl_sid)
                    .or_default()
                    .title = title;
            }
        }
    }

    impl GlobalDispatch<OuterWlDataDeviceManager, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlDataDeviceManager>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterWlDataDeviceManager, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlDataDeviceManager,
            request: outer_ddm::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_ddm::Request::GetDataDevice { id, .. } = request {
                data_init.init(id, ());
            }
        }
    }

    impl ServerDispatch<OuterWlDataDevice, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlDataDevice,
            _request: <OuterWlDataDevice as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterWlSeat, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlSeat>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            let seat = data_init.init(resource, ());
            seat.name("shape-test-seat".to_string());
            seat.capabilities(outer_seat::Capability::empty());
        }
    }

    impl ServerDispatch<OuterWlSeat, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlSeat,
            _request: outer_seat::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterWlOutput, ()> for OuterServerState {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlOutput>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            let out = data_init.init(resource, ());
            out.geometry(
                0,
                0,
                320,
                180,
                outer_output::Subpixel::Unknown,
                "Test".to_string(),
                "Monitor".to_string(),
                outer_output::Transform::Normal,
            );
            out.mode(
                outer_output::Mode::Current | outer_output::Mode::Preferred,
                1280,
                720,
                60_000,
            );
            out.scale(1);
            out.done();
        }
    }

    impl ServerDispatch<OuterWlOutput, ()> for OuterServerState {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlOutput,
            _request: outer_output::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    struct MockOuterServer {
        snapshot: Arc<Mutex<OuterSnapshot>>,
        stop: Arc<AtomicBool>,
        join: Option<JoinHandle<()>>,
        sock_path: PathBuf,
    }

    impl MockOuterServer {
        fn start(sock_path: PathBuf) -> Self {
            let _ = std::fs::remove_file(&sock_path);
            let listener = UnixListener::bind(&sock_path).unwrap();
            listener.set_nonblocking(true).unwrap();

            let snapshot = Arc::new(Mutex::new(OuterSnapshot::default()));
            let stop = Arc::new(AtomicBool::new(false));
            let snap_t = Arc::clone(&snapshot);
            let stop_t = Arc::clone(&stop);

            let join = thread::spawn(move || {
                let mut display: Display<OuterServerState> = Display::new().unwrap();
                let mut dh = display.handle();
                dh.create_global::<OuterServerState, OuterWlCompositor, _>(6, ());
                dh.create_global::<OuterServerState, OuterWlSubcompositor, _>(1, ());
                dh.create_global::<OuterServerState, OuterWlShm, _>(1, ());
                dh.create_global::<OuterServerState, OuterXdgWmBase, _>(5, ());
                dh.create_global::<OuterServerState, OuterWlDataDeviceManager, _>(3, ());
                dh.create_global::<OuterServerState, OuterWlSeat, _>(8, ());
                dh.create_global::<OuterServerState, OuterWlOutput, _>(4, ());

                let mut state = OuterServerState {
                    snapshot: snap_t,
                    regions: HashMap::new(),
                    pending_buffers: HashMap::new(),
                    pending_input_regions: HashMap::new(),
                    pending_opaque_regions: HashMap::new(),
                    xdg_surfaces: HashMap::new(),
                    xdg_surface_to_wl_surface: HashMap::new(),
                    xdg_toplevels: HashMap::new(),
                    xdg_popups: HashMap::new(),
                    surfaces_with_initial_configure: HashMap::new(),
                    pending_frame_callbacks: Vec::new(),
                    next_serial: 0,
                };

                while !stop_t.load(Ordering::Acquire) {
                    while let Ok((stream, _)) = listener.accept() {
                        let _ = dh.insert_client(stream, Arc::new(DummyClientData));
                    }
                    let _ = display.dispatch_clients(&mut state);
                    for cb in state.pending_frame_callbacks.drain(..) {
                        cb.done(1);
                    }
                    let _ = display.flush_clients();
                    thread::sleep(Duration::from_millis(5));
                }
            });

            Self {
                snapshot,
                stop,
                join: Some(join),
                sock_path,
            }
        }

        fn shutdown(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(join) = self.join.take() {
                let _ = join.join();
            }
            let _ = std::fs::remove_file(&self.sock_path);
        }
    }

    impl Drop for MockOuterServer {
        fn drop(&mut self) {
            self.shutdown();
        }
    }

    fn pump_until(
        event_loop: &mut EventLoop<'static, WprsState>,
        state: &mut WprsState,
        timeout: Duration,
        mut pred: impl FnMut(&WprsState) -> bool,
    ) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            event_loop
                .dispatch(Some(Duration::from_millis(10)), state)
                .unwrap();
            let _ = state.dh.flush_clients();
            if pred(state) {
                return true;
            }
        }
        pred(state)
    }

    fn paint_solid_24bit(xconn: &RustConnection, win: u32, w: u16, h: u16, pixel: u32) {
        let gc = xconn.generate_id().unwrap();
        xconn
            .create_gc(gc, win, &CreateGCAux::new().foreground(pixel))
            .unwrap();
        xconn
            .poly_fill_rectangle(
                win,
                gc,
                &[X11Rect {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                }],
            )
            .unwrap();
        xconn.free_gc(gc).unwrap();
        xconn.flush().unwrap();
    }

    fn find_32bit_argb_visual(xconn: &RustConnection, screen_num: usize) -> Option<u32> {
        let screen = &xconn.setup().roots[screen_num];
        for depth_info in &screen.allowed_depths {
            if depth_info.depth != 32 {
                continue;
            }
            for visual in &depth_info.visuals {
                if visual.class == VisualClass::TRUE_COLOR {
                    return Some(visual.visual_id);
                }
            }
        }
        None
    }

    fn set_window_title(xconn: &RustConnection, win: u32, title: &str) {
        xconn
            .change_property8(
                PropMode::REPLACE,
                win,
                AtomEnum::WM_NAME,
                AtomEnum::STRING,
                title.as_bytes(),
            )
            .unwrap();
    }

    #[test]
    fn test_xwayland_shape_transparency_dynamic_reshape_argb_and_resize_wire() {
        let tmp = TempDir::new("live");
        let sock_path = tmp.socket_path("outer-wayland-0");
        let mut server = MockOuterServer::start(sock_path.clone());

        let mut event_loop: EventLoop<'static, WprsState> = EventLoop::try_new().unwrap();
        let mut inner_display: Display<WprsState> = Display::new().unwrap();
        let (xwayland, xw_client) = match XWayland::spawn(
            &inner_display.handle(),
            None,
            [] as [(&OsStr, &OsStr); 0],
            [] as [&OsStr; 0],
            false,
            Stdio::null(),
            Stdio::null(),
            |_| {},
        ) {
            Ok(pair) => pair,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
            Err(err) => panic!("Failed to spawn Xwayland: {err}"),
        };

        let mut state = WprsState::new_detached_for_test(
            inner_display.handle(),
            event_loop.handle(),
            DecorationBehavior::AlwaysDisabled,
        )
        .unwrap();

        let xw_client_id = xw_client.id();
        let ready_display: Arc<Mutex<Option<u32>>> = Arc::new(Mutex::new(None));
        let ready_cb = Arc::clone(&ready_display);
        let xw_token = event_loop
            .handle()
            .insert_source(xwayland, move |event, _, data| match event {
                XWaylandEvent::Ready {
                    x11_socket,
                    display_number,
                } => {
                    let wm = X11Wm::start_wm(
                        data.event_loop_handle.clone(),
                        &data.compositor_state.dh,
                        x11_socket,
                        xw_client.clone(),
                    )
                    .expect("Failed to attach X11Wm.");
                    data.compositor_state.xwm = Some(wm);
                    data.on_xwayland_ready(display_number);
                    *ready_cb.lock().unwrap() = Some(display_number);
                },
                XWaylandEvent::Error => {
                    data.on_xwayland_error();
                },
            })
            .unwrap();

        let inner_token = event_loop
            .handle()
            .insert_source(
                Generic::new(
                    inner_display
                        .backend()
                        .poll_fd()
                        .try_clone_to_owned()
                        .unwrap(),
                    Interest::READ,
                    Mode::Level,
                ),
                move |_, _, data| {
                    inner_display.dispatch_clients(data).unwrap();
                    Ok(PostAction::Continue)
                },
            )
            .unwrap();
        state.registration_tokens.push(inner_token);

        let mut cfg = OuterReconnectConfig::for_socket_path(sock_path, false);
        cfg.initial_backoff = Duration::from_millis(20);
        cfg.max_backoff = Duration::from_millis(100);
        state.start_outer_wayland_reconnect(cfg, Some(event_loop.get_signal()));

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(8), |s| {
                ready_display.lock().unwrap().is_some()
                    && s.outer.is_some()
                    && !s.compositor_state.outputs.is_empty()
                    && s.compositor_state.x11_shape_mirror.is_some()
            }),
            "Xwayland, SHAPE mirror, and outer Wayland server did not become ready."
        );
        let display_num = ready_display.lock().unwrap().unwrap();
        let (xconn, screen_num) =
            RustConnection::connect(Some(&format!(":{display_num}"))).unwrap();
        let screen = &xconn.setup().roots[screen_num];
        let root = screen.root;
        let depth = screen.root_depth;
        let visual = screen.root_visual;

        // 1. 24-bit window shaped BEFORE `map_window`: outer buffer must arrive
        // as `Argb8888` with alpha=0 outside the shape and alpha=255 inside.
        let shaped_win = xconn.generate_id().unwrap();
        xconn
            .create_window(
                depth,
                shaped_win,
                root,
                10,
                10,
                200,
                120,
                0,
                WindowClass::INPUT_OUTPUT,
                visual,
                &CreateWindowAux::new()
                    .background_pixel(0x00FF_FFFF)
                    .event_mask(EventMask::EXPOSURE | EventMask::STRUCTURE_NOTIFY),
            )
            .unwrap();
        set_window_title(&xconn, shaped_win, "Shaped24");
        shape::rectangles(
            &xconn,
            SO::SET,
            SK::BOUNDING,
            ClipOrdering::UNSORTED,
            shaped_win,
            0,
            0,
            &[X11Rect {
                x: 40,
                y: 20,
                width: 100,
                height: 60,
            }],
        )
        .unwrap();
        xconn.map_window(shaped_win).unwrap();
        xconn.flush().unwrap();

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                server
                    .snapshot
                    .lock()
                    .unwrap()
                    .surfaces
                    .values()
                    .any(|s| s.title == "Shaped24" && s.configured)
            }),
            "Shaped24 toplevel was not configured."
        );
        paint_solid_24bit(&xconn, shaped_win, 200, 120, 0x00FF_FFFF);

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server.snapshot.lock().unwrap();
                snap.surfaces.values().any(|s| {
                    s.title == "Shaped24"
                        && s.input_region == Some(vec![RegionOp::Add(40, 20, 100, 60)])
                        && s.opaque_region.is_none()
                        && s.buffer.as_ref().is_some_and(|b| {
                            b.format == outer_shm::Format::Argb8888
                                && b.pixel_bgra(5, 5) == Some([0, 0, 0, 0])
                                && b.pixel_bgra(80, 50) == Some([255, 255, 255, 255])
                        })
                })
            }),
            "Shaped24 did not deliver Argb8888 with alpha=0 outside and alpha=255 inside: {:?}",
            server
                .snapshot
                .lock()
                .unwrap()
                .surfaces
                .values()
                .find(|s| s.title == "Shaped24")
                .map(|s| (
                    s.input_region.clone(),
                    s.opaque_region.clone(),
                    s.buffer.as_ref().map(|b| (
                        b.format,
                        b.width,
                        b.height,
                        b.pixel_bgra(5, 5),
                        b.pixel_bgra(80, 50),
                    )),
                ))
        );

        // Verify the reparented frame window mirrors the effective input shape
        // onto `SK::INPUT` while leaving `SK::BOUNDING` unclipped so dynamic
        // shape expansion + immediate draws are never clipped by a stale frame.
        let shaped_frame_win = state
            .surfaces
            .values()
            .find_map(|s| {
                s.x11_surface
                    .as_ref()
                    .filter(|x| x.window_id() == shaped_win)
                    .and_then(smithay::xwayland::X11Surface::mapped_window_id)
            })
            .expect("Shaped24 must be reparented into a frame window.");
        let frame_extents = shape::query_extents(&xconn, shaped_frame_win)
            .unwrap()
            .reply()
            .unwrap();
        assert!(!frame_extents.bounding_shaped);
        let frame_input = shape::get_rectangles(&xconn, shaped_frame_win, SK::INPUT)
            .unwrap()
            .reply()
            .unwrap();
        assert_eq!(
            frame_input
                .rectangles
                .iter()
                .copied()
                .map(super::rect_tuple)
                .collect::<Vec<_>>(),
            vec![(40, 20, 100, 60)]
        );

        // 2. Dynamically reshape `Shaped24` to `(10, 10, 50, 50)` -> `ShapeNotify`
        // updates `frame_win`, moving transparent and opaque regions.
        shape::rectangles(
            &xconn,
            SO::SET,
            SK::BOUNDING,
            ClipOrdering::UNSORTED,
            shaped_win,
            0,
            0,
            &[X11Rect {
                x: 10,
                y: 10,
                width: 50,
                height: 50,
            }],
        )
        .unwrap();
        paint_solid_24bit(&xconn, shaped_win, 200, 120, 0x0010_80F0);

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server.snapshot.lock().unwrap();
                snap.surfaces.values().any(|s| {
                    s.title == "Shaped24"
                        && s.input_region == Some(vec![RegionOp::Add(10, 10, 50, 50)])
                        && s.buffer.as_ref().is_some_and(|b| {
                            b.format == outer_shm::Format::Argb8888
                                && b.pixel_bgra(20, 20) == Some([0xF0, 0x80, 0x10, 255])
                                && b.pixel_bgra(120, 50) == Some([0, 0, 0, 0])
                        })
                })
            }),
            "Dynamic reshape did not update outer Argb8888 pixels: {:?}",
            server
                .snapshot
                .lock()
                .unwrap()
                .surfaces
                .values()
                .find(|s| s.title == "Shaped24")
                .and_then(|s| s.buffer.as_ref())
                .map(|b| (b.format, b.pixel_bgra(20, 20), b.pixel_bgra(120, 50)))
        );

        // 3. Custom `SK::INPUT` shape (click-through empty, then sub-rect, then reset).
        shape::rectangles(
            &xconn,
            SO::SET,
            SK::INPUT,
            ClipOrdering::UNSORTED,
            shaped_win,
            0,
            0,
            &[],
        )
        .unwrap();
        xconn.flush().unwrap();
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let frame_input = shape::get_rectangles(&xconn, shaped_frame_win, SK::INPUT)
                    .unwrap()
                    .reply()
                    .unwrap();
                let outer_empty = server
                    .snapshot
                    .lock()
                    .unwrap()
                    .surfaces
                    .values()
                    .any(|s| s.title == "Shaped24" && s.input_region == Some(Vec::new()));
                frame_input.rectangles.is_empty() && outer_empty
            }),
            "Empty SK::INPUT was not mirrored onto frame_win and outer wl_surface."
        );

        shape::rectangles(
            &xconn,
            SO::SET,
            SK::INPUT,
            ClipOrdering::UNSORTED,
            shaped_win,
            0,
            0,
            &[X11Rect {
                x: 15,
                y: 15,
                width: 30,
                height: 25,
            }],
        )
        .unwrap();
        xconn.flush().unwrap();
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let frame_input = shape::get_rectangles(&xconn, shaped_frame_win, SK::INPUT)
                    .unwrap()
                    .reply()
                    .unwrap();
                let outer_matched = server.snapshot.lock().unwrap().surfaces.values().any(|s| {
                    s.title == "Shaped24"
                        && s.input_region == Some(vec![RegionOp::Add(15, 15, 30, 25)])
                });
                frame_input
                    .rectangles
                    .iter()
                    .copied()
                    .map(super::rect_tuple)
                    .collect::<Vec<_>>()
                    == vec![(15, 15, 30, 25)]
                    && outer_matched
            }),
            "Sub-rect SK::INPUT was not mirrored onto frame_win and outer wl_surface."
        );

        // Clear `SK::INPUT` on `shaped_win` and verify `frame_win` and outer
        // `wl_surface` revert to the remaining `SK::BOUNDING` rect `(10, 10, 50, 50)`.
        shape::mask(&xconn, SO::SET, SK::INPUT, shaped_win, 0, 0, x11rb::NONE).unwrap();
        xconn.flush().unwrap();
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let frame_input = shape::get_rectangles(&xconn, shaped_frame_win, SK::INPUT)
                    .unwrap()
                    .reply()
                    .unwrap();
                let outer_reverted = server.snapshot.lock().unwrap().surfaces.values().any(|s| {
                    s.title == "Shaped24"
                        && s.input_region == Some(vec![RegionOp::Add(10, 10, 50, 50)])
                });
                frame_input
                    .rectangles
                    .iter()
                    .copied()
                    .map(super::rect_tuple)
                    .collect::<Vec<_>>()
                    == vec![(10, 10, 50, 50)]
                    && outer_reverted
            }),
            "Clearing SK::INPUT on shaped_win did not revert frame_win and outer input_region to SK::BOUNDING."
        );

        // Clear `SK::BOUNDING` back to default rectangular unshaped.
        shape::mask(&xconn, SO::SET, SK::BOUNDING, shaped_win, 0, 0, x11rb::NONE).unwrap();
        paint_solid_24bit(&xconn, shaped_win, 200, 120, 0x0022_4466);

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let frame_input = shape::get_rectangles(&xconn, shaped_frame_win, SK::INPUT)
                    .unwrap()
                    .reply()
                    .unwrap();
                if frame_input
                    .rectangles
                    .iter()
                    .copied()
                    .map(super::rect_tuple)
                    .collect::<Vec<_>>()
                    != vec![(0, 0, 200, 120)]
                {
                    return false;
                }
                let snap = server.snapshot.lock().unwrap();
                snap.surfaces.values().any(|s| {
                    s.title == "Shaped24"
                        && s.buffer.as_ref().is_some_and(|b| {
                            b.format == outer_shm::Format::Xrgb8888
                                && matches!(b.pixel_bgra(5, 5), Some([0x66, 0x44, 0x22, _]))
                        })
                })
            }),
            "Clearing SK::BOUNDING did not restore unshaped opaque pixels and full frame input."
        );

        // 4. 32-bit ARGB visual X11 window (no SHAPE) preserves translucent & zero alpha.
        if let Some(argb_visual) = find_32bit_argb_visual(&xconn, screen_num) {
            let cmap = xconn.generate_id().unwrap();
            xconn
                .create_colormap(ColormapAlloc::NONE, cmap, root, argb_visual)
                .unwrap();
            let argb_win = xconn.generate_id().unwrap();
            xconn
                .create_window(
                    32,
                    argb_win,
                    root,
                    20,
                    20,
                    64,
                    64,
                    0,
                    WindowClass::INPUT_OUTPUT,
                    argb_visual,
                    &CreateWindowAux::new()
                        .background_pixel(0)
                        .border_pixel(0)
                        .colormap(cmap)
                        .event_mask(EventMask::EXPOSURE | EventMask::STRUCTURE_NOTIFY),
                )
                .unwrap();
            set_window_title(&xconn, argb_win, "Argb32");
            xconn.map_window(argb_win).unwrap();
            xconn.flush().unwrap();

            assert!(
                pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                    server
                        .snapshot
                        .lock()
                        .unwrap()
                        .surfaces
                        .values()
                        .any(|s| s.title == "Argb32" && s.configured)
                }),
                "Argb32 toplevel was not configured."
            );

            // Paint left half transparent (0x0000_0000), right half 50% translucent (0x8020_4060).
            let mut img = vec![0u8; 64 * 64 * 4];
            for y in 0..64usize {
                for x in 32..64usize {
                    let off = (y * 64 + x) * 4;
                    img[off..off + 4].copy_from_slice(&[0x60, 0x40, 0x20, 0x80]);
                }
            }
            let gc = xconn.generate_id().unwrap();
            xconn.create_gc(gc, argb_win, &CreateGCAux::new()).unwrap();
            xconn
                .put_image(
                    ImageFormat::Z_PIXMAP,
                    argb_win,
                    gc,
                    64,
                    64,
                    0,
                    0,
                    0,
                    32,
                    &img,
                )
                .unwrap();
            xconn.free_gc(gc).unwrap();
            xconn.flush().unwrap();

            assert!(
                pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                    let snap = server.snapshot.lock().unwrap();
                    snap.surfaces.values().any(|s| {
                        s.title == "Argb32"
                            && s.buffer.as_ref().is_some_and(|b| {
                                b.format == outer_shm::Format::Argb8888
                                    && b.pixel_bgra(8, 8) == Some([0, 0, 0, 0])
                                    && b.pixel_bgra(48, 32) == Some([0x60, 0x40, 0x20, 0x80])
                            })
                    })
                }),
                "32-bit ARGB visual window did not preserve per-pixel alpha."
            );
        }

        // 5. Normal unshaped rectangular window must NOT get a frozen `SK::INPUT`
        // mask when resized to a larger size.
        let rect_win = xconn.generate_id().unwrap();
        xconn
            .create_window(
                depth,
                rect_win,
                root,
                30,
                30,
                120,
                80,
                0,
                WindowClass::INPUT_OUTPUT,
                visual,
                &CreateWindowAux::new()
                    .background_pixel(0x0033_6699)
                    .event_mask(EventMask::EXPOSURE | EventMask::STRUCTURE_NOTIFY),
            )
            .unwrap();
        set_window_title(&xconn, rect_win, "NormalRect");
        xconn.map_window(rect_win).unwrap();
        xconn.flush().unwrap();

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.surfaces.values().any(|surf| {
                    surf.x11_surface
                        .as_ref()
                        .is_some_and(|x| x.window_id() == rect_win)
                        && matches!(&surf.role, Some(Role::XdgToplevel(tl)) if tl.configured)
                })
            }),
            "NormalRect toplevel was not configured on WprsState."
        );
        let rect_x11 = state
            .surfaces
            .values()
            .find_map(|s| {
                s.x11_surface
                    .as_ref()
                    .filter(|x| x.window_id() == rect_win)
                    .cloned()
            })
            .expect("NormalRect X11Surface must exist.");
        let rect_frame_win = rect_x11
            .mapped_window_id()
            .expect("NormalRect must have a reparented frame_win.");
        rect_x11
            .configure(smithay::utils::Rectangle::new(
                (30, 30).into(),
                (240, 160).into(),
            ))
            .unwrap();

        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let ext = shape::query_extents(&xconn, rect_frame_win)
                    .unwrap()
                    .reply()
                    .unwrap();
                let inp = shape::get_rectangles(&xconn, rect_frame_win, SK::INPUT)
                    .unwrap()
                    .reply()
                    .unwrap();
                !ext.bounding_shaped
                    && inp
                        .rectangles
                        .iter()
                        .copied()
                        .map(super::rect_tuple)
                        .collect::<Vec<_>>()
                        == vec![(0, 0, 240, 160)]
            }),
            "NormalRect frame_win input/bounding shape did not resize cleanly to 240x160."
        );

        // 5b. Override-redirect 24-bit shaped popup (no reparenting frame) also
        // gets Argb8888 alpha masking and shaped Wayland input_region.
        let or_win = xconn.generate_id().unwrap();
        xconn
            .create_window(
                depth,
                or_win,
                root,
                40,
                40,
                100,
                100,
                0,
                WindowClass::INPUT_OUTPUT,
                visual,
                &CreateWindowAux::new()
                    .background_pixel(0x00AA_BBCC)
                    .override_redirect(1),
            )
            .unwrap();
        shape::rectangles(
            &xconn,
            SO::SET,
            SK::BOUNDING,
            ClipOrdering::UNSORTED,
            or_win,
            0,
            0,
            &[X11Rect {
                x: 20,
                y: 20,
                width: 40,
                height: 40,
            }],
        )
        .unwrap();
        xconn.map_window(or_win).unwrap();
        xconn.flush().unwrap();
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                server.snapshot.lock().unwrap().surfaces.values().any(|s| {
                    s.title.is_empty()
                        && s.configured
                        && s.input_region == Some(vec![RegionOp::Add(20, 20, 40, 40)])
                })
            }),
            "ORShaped24 popup did not configure with shaped input_region."
        );
        paint_solid_24bit(&xconn, or_win, 100, 100, 0x00AA_BBCC);
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |_| {
                let snap = server.snapshot.lock().unwrap();
                snap.surfaces.values().any(|s| {
                    s.title.is_empty()
                        && s.input_region == Some(vec![RegionOp::Add(20, 20, 40, 40)])
                        && s.buffer.as_ref().is_some_and(|b| {
                            b.format == outer_shm::Format::Argb8888
                                && b.width == 100
                                && b.height == 100
                                && b.pixel_bgra(5, 5) == Some([0, 0, 0, 0])
                                && b.pixel_bgra(30, 30) == Some([0xCC, 0xBB, 0xAA, 255])
                        })
                })
            }),
            "Override-redirect 24-bit shaped popup did not deliver Argb8888 transparency and shaped input_region."
        );

        // 6. Smoke test real `/usr/bin/xeyes` if installed: corners must be
        // transparent `alpha == 0` in `Argb8888`, eye pixels must have
        // `alpha == 255`, and `input_region` must have the non-rectangular eye
        // scanlines (>1 rectangle).
        if Path::new("/usr/bin/xeyes").exists() {
            let _xeyes = ChildGuard(
                Command::new("/usr/bin/xeyes")
                    .env("DISPLAY", format!(":{display_num}"))
                    .args(["-geometry", "200x120+10+10"])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .unwrap(),
            );
            assert!(
                pump_until(&mut event_loop, &mut state, Duration::from_secs(8), |_| {
                    let snap = server.snapshot.lock().unwrap();
                    snap.surfaces.values().any(|s| {
                        s.title == "xeyes"
                            && s.input_region.as_ref().is_some_and(|ops| ops.len() > 1)
                            && s.buffer.as_ref().is_some_and(|b| {
                                b.format == outer_shm::Format::Argb8888
                                    && b.pixel_bgra(0, 0) == Some([0, 0, 0, 0])
                                    && b.pixels.as_chunks::<4>().0.iter().any(|px| px[3] == 255)
                            })
                    })
                }),
                "Real /usr/bin/xeyes did not render Argb8888 with transparent corners, opaque eyes, and shaped input_region."
            );
        }

        // Clean unmap removes tracked entry.
        xconn.unmap_window(shaped_win).unwrap();
        xconn.destroy_window(shaped_win).unwrap();
        xconn.flush().unwrap();
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.compositor_state
                    .x11_shape_mirror
                    .as_ref()
                    .is_some_and(|m| !m.is_tracking(shaped_win))
            }),
            "Unmapped window was not removed from X11ShapeMirror."
        );

        drop(xconn);
        // Shut down Xwayland and dispatch EOF on `inner_display` so Smithay
        // releases every Xwayland `WlSurface` before `state` and `event_loop` drop.
        event_loop.handle().remove(xw_token);
        assert!(
            pump_until(&mut event_loop, &mut state, Duration::from_secs(5), |s| {
                s.dh.backend_handle()
                    .get_client_data(xw_client_id.clone())
                    .is_err()
            }),
            "Xwayland client did not disconnect during teardown."
        );
        drop(state);
        drop(event_loop);
        server.shutdown();
    }
}
