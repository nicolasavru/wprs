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

use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland::BufferFormat;

use super::*;

fn meta(width: i32, height: i32) -> BufferMetadata {
    BufferMetadata {
        width,
        height,
        stride: width * 4,
        format: BufferFormat::Xrgb8888,
    }
}

#[test]
fn test_plan_hw_video_presentation_direct_exact_and_cropped_and_hidpi() {
    let m1080 = meta(1920, 1080);
    let full = TileRect {
        x: 0,
        y: 0,
        w: 1920,
        h: 1080,
    };

    // Exact match attaches directly on parent without wp_viewporter even when rotated.
    assert_eq!(
        plan_hw_video_presentation(
            full,
            1920,
            1080,
            1920,
            1080,
            m1080,
            2,
            Transform::_90,
            ViewportState::default(),
            false,
        )
        .unwrap(),
        HwVideoPresentationMode::DirectOnParent {
            viewport_override: None,
        },
    );

    // Coded padding (1920x1088 for 1080p) uses parent wp_viewport crop.
    assert_eq!(
        plan_hw_video_presentation(
            full,
            1920,
            1088,
            1920,
            1080,
            m1080,
            1,
            Transform::Normal,
            ViewportState::default(),
            true,
        )
        .unwrap(),
        HwVideoPresentationMode::DirectOnParent {
            viewport_override: Some(ViewportOverride {
                src_w: 1920.0,
                src_h: 1080.0,
                dst_size: Size { w: 1920, h: 1080 },
            }),
        },
    );

    // 2x downscaled video at HiDPI scale=2 divides `src` by `buffer_scale` so
    // `wp_viewport.set_source` stays within `(coded / scale)` bounds.
    assert_eq!(
        plan_hw_video_presentation(
            full,
            960,
            544,
            960,
            540,
            m1080,
            2,
            Transform::Normal,
            ViewportState::default(),
            true,
        )
        .unwrap(),
        HwVideoPresentationMode::DirectOnParent {
            viewport_override: Some(ViewportOverride {
                src_w: 480.0,
                src_h: 270.0,
                dst_size: Size { w: 960, h: 540 },
            }),
        },
    );

    // Fractional scaling via parent `wp_viewport.dst` preserves logical destination.
    assert_eq!(
        plan_hw_video_presentation(
            TileRect {
                x: 0,
                y: 0,
                w: 1250,
                h: 750,
            },
            1280,
            768,
            1250,
            750,
            meta(1250, 750),
            1,
            Transform::Normal,
            ViewportState {
                src: None,
                dst: Some(Size { w: 1000, h: 600 }),
            },
            true,
        )
        .unwrap(),
        HwVideoPresentationMode::DirectOnParent {
            viewport_override: Some(ViewportOverride {
                src_w: 1250.0,
                src_h: 750.0,
                dst_size: Size { w: 1000, h: 600 },
            }),
        },
    );
}

#[test]
fn test_plan_hw_video_presentation_mixed_window_subsurface_and_errors() {
    let m1080 = meta(1920, 1080);
    let sub_rect = TileRect {
        x: 256,
        y: 128,
        w: 1280,
        h: 720,
    };

    // Mixed-window 2x downscaled + coded-padded sub-rect at HiDPI scale=2.
    assert_eq!(
        plan_hw_video_presentation(
            sub_rect,
            640,
            368,
            640,
            360,
            m1080,
            2,
            Transform::Normal,
            ViewportState::default(),
            true,
        )
        .unwrap(),
        HwVideoPresentationMode::Subsurface {
            position_logical: Point { x: 128, y: 64 },
            src_crop_px: Some((640.0, 360.0)),
            dst_size_logical: Some(Size { w: 640, h: 360 }),
        },
    );

    // Exact 1:1 sub-rect at scale=1 works even without wp_viewporter.
    assert_eq!(
        plan_hw_video_presentation(
            sub_rect,
            1280,
            720,
            1280,
            720,
            m1080,
            1,
            Transform::Normal,
            ViewportState::default(),
            false,
        )
        .unwrap(),
        HwVideoPresentationMode::Subsurface {
            position_logical: Point { x: 256, y: 128 },
            src_crop_px: None,
            dst_size_logical: None,
        },
    );

    // Missing wp_viewporter when crop/scale needed -> error.
    assert!(
        plan_hw_video_presentation(
            sub_rect,
            640,
            368,
            640,
            360,
            m1080,
            1,
            Transform::Normal,
            ViewportState::default(),
            false,
        )
        .is_err()
    );
    // Explicit parent viewport source or non-normal transform -> error.
    assert!(
        plan_hw_video_presentation(
            sub_rect,
            1280,
            720,
            1280,
            720,
            m1080,
            1,
            Transform::Normal,
            ViewportState {
                src: Some(Rectangle::new(0.0, 0.0, 100.0, 100.0)),
                dst: None,
            },
            true,
        )
        .is_err()
    );
    assert!(
        plan_hw_video_presentation(
            sub_rect,
            1280,
            720,
            1280,
            720,
            m1080,
            1,
            Transform::_90,
            ViewportState::default(),
            true,
        )
        .is_err()
    );
    // Out-of-bounds rect or encoded > coded -> error.
    assert!(
        plan_hw_video_presentation(
            TileRect {
                x: 1000,
                y: 0,
                w: 1000,
                h: 500,
            },
            1000,
            500,
            1000,
            500,
            m1080,
            1,
            Transform::Normal,
            ViewportState::default(),
            true,
        )
        .is_err()
    );
    assert!(
        plan_hw_video_presentation(
            sub_rect,
            640,
            360,
            642,
            360,
            m1080,
            1,
            Transform::Normal,
            ViewportState::default(),
            true,
        )
        .is_err()
    );
}

#[cfg(not(miri))]
mod wayland_wire_tests {
    use std::collections::HashMap;
    use std::io::Write;
    use std::os::fd::AsFd;
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use calloop::EventLoop;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
    use smithay_client_toolkit::shell::WaylandSurface;
    use wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_buffer_params_v1 as srv_params;
    use wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1 as srv_fb;
    use wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_v1 as srv_dmabuf;
    use wayland_protocols::wp::viewporter::server::wp_viewport as srv_vp;
    use wayland_protocols::wp::viewporter::server::wp_viewporter as srv_viewporter;
    use wayland_protocols::xdg::shell::server::xdg_wm_base as srv_xdg_wm_base;
    use wayland_server::Client as ServerClient;
    use wayland_server::DataInit;
    use wayland_server::Dispatch as ServerDispatch;
    use wayland_server::Display;
    use wayland_server::DisplayHandle;
    use wayland_server::GlobalDispatch;
    use wayland_server::New;
    use wayland_server::Resource;
    use wayland_server::protocol::wl_buffer::WlBuffer as ServerWlBuffer;
    use wayland_server::protocol::wl_compositor as srv_comp;
    use wayland_server::protocol::wl_data_device_manager as srv_ddm;
    use wayland_server::protocol::wl_region as srv_region;
    use wayland_server::protocol::wl_shm as srv_shm;
    use wayland_server::protocol::wl_subcompositor as srv_subcomp;
    use wayland_server::protocol::wl_subsurface as srv_subsurf;
    use wayland_server::protocol::wl_surface as srv_surf;
    use wprs_proto::serialization::ClientId;
    use wprs_proto::serialization::Event as WireEvent;
    use wprs_proto::serialization::Request as WireRequest;
    use wprs_proto::serialization::Serializer;
    use wprs_proto::serialization::wayland::WlSurfaceId;

    use super::*;
    use crate::client::ClientOptions;
    use crate::client::RemoteSurface;
    use crate::client::WprsClientState;
    use crate::video::DRM_FORMAT_NV12;
    use crate::video::vulkan_decode::ExportedDmabufPlane;
    use crate::video::vulkan_decode::ExportedDmabufPlanes;

    #[derive(Debug, Clone, PartialEq)]
    enum HostEvent {
        DmabufBound(u32),
        DmabufDestroyed,
        FeedbackDestroyed,
        ParamsAdd {
            plane_idx: u32,
            offset: u32,
            stride: u32,
            modifier: u64,
        },
        ParamsCreateImmed {
            buf_id: u32,
            width: i32,
            height: i32,
            format: u32,
        },
        SurfaceInputRegionSet {
            surface: u32,
            region_has_rects: bool,
        },
        SubsurfaceCreated {
            sub_surface: u32,
            parent: u32,
        },
        SubsurfaceSetSync(u32),
        SubsurfacePlaceAbove {
            sub_surface: u32,
            sibling: u32,
        },
        SubsurfaceSetPosition {
            sub_surface: u32,
            x: i32,
            y: i32,
        },
        ViewportSetSource {
            surface: u32,
            w: f64,
            h: f64,
        },
        ViewportSetDest {
            surface: u32,
            w: i32,
            h: i32,
        },
        SurfaceAttach {
            surface: u32,
            buf_id: Option<u32>,
        },
        SurfaceCommit(u32),
        ViewportDestroyed(u32),
        SubsurfaceDestroyed(u32),
        SurfaceDestroyed(u32),
        BufferDestroyed(u32),
    }

    struct MockHost {
        dmabuf_version: u32,
        events: Vec<HostEvent>,
        region_has_rects: HashMap<u32, bool>,
        subsurface_to_wl: HashMap<u32, u32>,
        viewport_to_wl: HashMap<u32, u32>,
        buffers: HashMap<u32, ServerWlBuffer>,
    }

    impl MockHost {
        fn new(dmabuf_version: u32) -> Self {
            Self {
                dmabuf_version,
                events: Vec::new(),
                region_has_rects: HashMap::new(),
                subsurface_to_wl: HashMap::new(),
                viewport_to_wl: HashMap::new(),
                buffers: HashMap::new(),
            }
        }
    }

    fn make_memfd_with_bytes(data: &[u8]) -> OwnedFd {
        use std::io::Seek;
        use std::io::SeekFrom;
        use std::sync::atomic::AtomicU64;

        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "wprsc_hw_video_test_{}_{id}.bin",
            std::process::id()
        ));
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        let _ = std::fs::remove_file(&path);
        f.write_all(data).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.into()
    }

    impl GlobalDispatch<srv_comp::WlCompositor, ()> for MockHost {
        fn bind(
            _: &mut Self,
            _: &DisplayHandle,
            _: &ServerClient,
            res: New<srv_comp::WlCompositor>,
            _: &(),
            init: &mut DataInit<'_, Self>,
        ) {
            init.init(res, ());
        }
    }

    impl ServerDispatch<srv_comp::WlCompositor, ()> for MockHost {
        fn request(
            state: &mut Self,
            _: &ServerClient,
            _: &srv_comp::WlCompositor,
            req: srv_comp::Request,
            _: &(),
            _: &DisplayHandle,
            init: &mut DataInit<'_, Self>,
        ) {
            match req {
                srv_comp::Request::CreateSurface { id } => {
                    init.init(id, ());
                },
                srv_comp::Request::CreateRegion { id } => {
                    let r = init.init(id, ());
                    state.region_has_rects.insert(r.id().protocol_id(), false);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<srv_region::WlRegion, ()> for MockHost {
        fn request(
            state: &mut Self,
            _: &ServerClient,
            res: &srv_region::WlRegion,
            req: srv_region::Request,
            _: &(),
            _: &DisplayHandle,
            _: &mut DataInit<'_, Self>,
        ) {
            if matches!(req, srv_region::Request::Add { .. }) {
                state.region_has_rects.insert(res.id().protocol_id(), true);
            }
        }
    }

    impl ServerDispatch<srv_surf::WlSurface, ()> for MockHost {
        fn request(
            state: &mut Self,
            _: &ServerClient,
            res: &srv_surf::WlSurface,
            req: srv_surf::Request,
            _: &(),
            _: &DisplayHandle,
            _: &mut DataInit<'_, Self>,
        ) {
            let sid = res.id().protocol_id();
            match req {
                srv_surf::Request::Attach { buffer, .. } => {
                    state.events.push(HostEvent::SurfaceAttach {
                        surface: sid,
                        buf_id: buffer.map(|b| b.id().protocol_id()),
                    });
                },
                srv_surf::Request::SetInputRegion { region } => {
                    let has_rects = region.is_none_or(|r| {
                        state
                            .region_has_rects
                            .get(&r.id().protocol_id())
                            .copied()
                            .unwrap_or(true)
                    });
                    state.events.push(HostEvent::SurfaceInputRegionSet {
                        surface: sid,
                        region_has_rects: has_rects,
                    });
                },
                srv_surf::Request::Commit => {
                    state.events.push(HostEvent::SurfaceCommit(sid));
                },
                srv_surf::Request::Destroy => {
                    state.events.push(HostEvent::SurfaceDestroyed(sid));
                },
                _ => {},
            }
        }
    }

    impl GlobalDispatch<srv_subcomp::WlSubcompositor, ()> for MockHost {
        fn bind(
            _: &mut Self,
            _: &DisplayHandle,
            _: &ServerClient,
            res: New<srv_subcomp::WlSubcompositor>,
            _: &(),
            init: &mut DataInit<'_, Self>,
        ) {
            init.init(res, ());
        }
    }

    impl ServerDispatch<srv_subcomp::WlSubcompositor, ()> for MockHost {
        fn request(
            state: &mut Self,
            _: &ServerClient,
            _: &srv_subcomp::WlSubcompositor,
            req: srv_subcomp::Request,
            _: &(),
            _: &DisplayHandle,
            init: &mut DataInit<'_, Self>,
        ) {
            if let srv_subcomp::Request::GetSubsurface {
                id,
                surface,
                parent,
            } = req
            {
                let sub = init.init(id, ());
                let sub_wl = surface.id().protocol_id();
                state
                    .subsurface_to_wl
                    .insert(sub.id().protocol_id(), sub_wl);
                state.events.push(HostEvent::SubsurfaceCreated {
                    sub_surface: sub_wl,
                    parent: parent.id().protocol_id(),
                });
            }
        }
    }

    impl ServerDispatch<srv_subsurf::WlSubsurface, ()> for MockHost {
        fn request(
            state: &mut Self,
            _: &ServerClient,
            res: &srv_subsurf::WlSubsurface,
            req: srv_subsurf::Request,
            _: &(),
            _: &DisplayHandle,
            _: &mut DataInit<'_, Self>,
        ) {
            let sub_wl = state
                .subsurface_to_wl
                .get(&res.id().protocol_id())
                .copied()
                .unwrap_or(0);
            match req {
                srv_subsurf::Request::SetSync => {
                    state.events.push(HostEvent::SubsurfaceSetSync(sub_wl));
                },
                srv_subsurf::Request::PlaceAbove { sibling } => {
                    state.events.push(HostEvent::SubsurfacePlaceAbove {
                        sub_surface: sub_wl,
                        sibling: sibling.id().protocol_id(),
                    });
                },
                srv_subsurf::Request::SetPosition { x, y } => {
                    state.events.push(HostEvent::SubsurfaceSetPosition {
                        sub_surface: sub_wl,
                        x,
                        y,
                    });
                },
                srv_subsurf::Request::Destroy => {
                    state.events.push(HostEvent::SubsurfaceDestroyed(sub_wl));
                },
                _ => {},
            }
        }
    }

    impl GlobalDispatch<srv_viewporter::WpViewporter, ()> for MockHost {
        fn bind(
            _: &mut Self,
            _: &DisplayHandle,
            _: &ServerClient,
            res: New<srv_viewporter::WpViewporter>,
            _: &(),
            init: &mut DataInit<'_, Self>,
        ) {
            init.init(res, ());
        }
    }

    impl ServerDispatch<srv_viewporter::WpViewporter, ()> for MockHost {
        fn request(
            state: &mut Self,
            _: &ServerClient,
            _: &srv_viewporter::WpViewporter,
            req: srv_viewporter::Request,
            _: &(),
            _: &DisplayHandle,
            init: &mut DataInit<'_, Self>,
        ) {
            if let srv_viewporter::Request::GetViewport { id, surface } = req {
                let vp = init.init(id, ());
                state
                    .viewport_to_wl
                    .insert(vp.id().protocol_id(), surface.id().protocol_id());
            }
        }
    }

    impl ServerDispatch<srv_vp::WpViewport, ()> for MockHost {
        fn request(
            state: &mut Self,
            _: &ServerClient,
            res: &srv_vp::WpViewport,
            req: srv_vp::Request,
            _: &(),
            _: &DisplayHandle,
            _: &mut DataInit<'_, Self>,
        ) {
            let sid = state
                .viewport_to_wl
                .get(&res.id().protocol_id())
                .copied()
                .unwrap_or(0);
            match req {
                srv_vp::Request::SetSource { width, height, .. } => {
                    state.events.push(HostEvent::ViewportSetSource {
                        surface: sid,
                        w: width,
                        h: height,
                    });
                },
                srv_vp::Request::SetDestination { width, height } => {
                    state.events.push(HostEvent::ViewportSetDest {
                        surface: sid,
                        w: width,
                        h: height,
                    });
                },
                srv_vp::Request::Destroy => {
                    state.events.push(HostEvent::ViewportDestroyed(sid));
                },
                _ => {},
            }
        }
    }

    impl GlobalDispatch<srv_shm::WlShm, ()> for MockHost {
        fn bind(
            _: &mut Self,
            _: &DisplayHandle,
            _: &ServerClient,
            res: New<srv_shm::WlShm>,
            _: &(),
            init: &mut DataInit<'_, Self>,
        ) {
            let shm = init.init(res, ());
            shm.format(srv_shm::Format::Argb8888);
            shm.format(srv_shm::Format::Xrgb8888);
        }
    }

    impl ServerDispatch<srv_shm::WlShm, ()> for MockHost {
        fn request(
            _: &mut Self,
            _: &ServerClient,
            _: &srv_shm::WlShm,
            req: srv_shm::Request,
            _: &(),
            _: &DisplayHandle,
            init: &mut DataInit<'_, Self>,
        ) {
            if let srv_shm::Request::CreatePool { id, .. } = req {
                init.init(id, ());
            }
        }
    }

    impl ServerDispatch<wayland_server::protocol::wl_shm_pool::WlShmPool, ()> for MockHost {
        fn request(
            _: &mut Self,
            _: &ServerClient,
            _: &wayland_server::protocol::wl_shm_pool::WlShmPool,
            req: wayland_server::protocol::wl_shm_pool::Request,
            _: &(),
            _: &DisplayHandle,
            init: &mut DataInit<'_, Self>,
        ) {
            if let wayland_server::protocol::wl_shm_pool::Request::CreateBuffer { id, .. } = req {
                init.init(id, ());
            }
        }
    }

    impl GlobalDispatch<srv_xdg_wm_base::XdgWmBase, ()> for MockHost {
        fn bind(
            _: &mut Self,
            _: &DisplayHandle,
            _: &ServerClient,
            res: New<srv_xdg_wm_base::XdgWmBase>,
            _: &(),
            init: &mut DataInit<'_, Self>,
        ) {
            init.init(res, ());
        }
    }

    impl ServerDispatch<srv_xdg_wm_base::XdgWmBase, ()> for MockHost {
        fn request(
            _: &mut Self,
            _: &ServerClient,
            _: &srv_xdg_wm_base::XdgWmBase,
            _: srv_xdg_wm_base::Request,
            _: &(),
            _: &DisplayHandle,
            _: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<srv_ddm::WlDataDeviceManager, ()> for MockHost {
        fn bind(
            _: &mut Self,
            _: &DisplayHandle,
            _: &ServerClient,
            res: New<srv_ddm::WlDataDeviceManager>,
            _: &(),
            init: &mut DataInit<'_, Self>,
        ) {
            init.init(res, ());
        }
    }

    impl ServerDispatch<srv_ddm::WlDataDeviceManager, ()> for MockHost {
        fn request(
            _: &mut Self,
            _: &ServerClient,
            _: &srv_ddm::WlDataDeviceManager,
            _: srv_ddm::Request,
            _: &(),
            _: &DisplayHandle,
            _: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<srv_dmabuf::ZwpLinuxDmabufV1, ()> for MockHost {
        fn bind(
            state: &mut Self,
            _: &DisplayHandle,
            _: &ServerClient,
            res: New<srv_dmabuf::ZwpLinuxDmabufV1>,
            _: &(),
            init: &mut DataInit<'_, Self>,
        ) {
            let proxy = init.init(res, ());
            state.events.push(HostEvent::DmabufBound(proxy.version()));
            if state.dmabuf_version < 4 {
                proxy.modifier(DRM_FORMAT_NV12, 0x0100_0000, 0x0000_0007);
                proxy.modifier(DRM_FORMAT_NV12, 0, 0);
            }
        }
    }

    impl ServerDispatch<srv_dmabuf::ZwpLinuxDmabufV1, ()> for MockHost {
        fn request(
            state: &mut Self,
            _: &ServerClient,
            _: &srv_dmabuf::ZwpLinuxDmabufV1,
            req: srv_dmabuf::Request,
            _: &(),
            _: &DisplayHandle,
            init: &mut DataInit<'_, Self>,
        ) {
            match req {
                srv_dmabuf::Request::GetDefaultFeedback { id } => {
                    let fb = init.init(id, ());
                    let dev = (((226u64 & 0x0FFF) << 8) | 128u64).to_ne_bytes().to_vec();
                    fb.main_device(dev.clone());
                    let mut table = Vec::new();
                    // Entry 0: AR24 linear, Entry 1: NV12 tiled, Entry 2: NV12 linear.
                    for (fourcc, modifier) in [
                        (0x3432_5241u32, 0u64),
                        (DRM_FORMAT_NV12, 0x0200_0000_0000_0003u64),
                        (DRM_FORMAT_NV12, 0u64),
                    ] {
                        table.extend_from_slice(&fourcc.to_ne_bytes());
                        table.extend_from_slice(&0u32.to_ne_bytes());
                        table.extend_from_slice(&modifier.to_ne_bytes());
                    }
                    let fd = make_memfd_with_bytes(&table);
                    fb.format_table(fd.as_fd(), table.len() as u32);
                    fb.tranche_target_device(dev);
                    fb.tranche_formats([1u16, 2u16].iter().flat_map(|v| v.to_ne_bytes()).collect());
                    fb.tranche_done();
                    fb.done();
                },
                srv_dmabuf::Request::CreateParams { params_id } => {
                    init.init(params_id, ());
                },
                srv_dmabuf::Request::Destroy => {
                    state.events.push(HostEvent::DmabufDestroyed);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<srv_fb::ZwpLinuxDmabufFeedbackV1, ()> for MockHost {
        fn request(
            state: &mut Self,
            _: &ServerClient,
            _: &srv_fb::ZwpLinuxDmabufFeedbackV1,
            req: srv_fb::Request,
            _: &(),
            _: &DisplayHandle,
            _: &mut DataInit<'_, Self>,
        ) {
            if matches!(req, srv_fb::Request::Destroy) {
                state.events.push(HostEvent::FeedbackDestroyed);
            }
        }
    }

    impl ServerDispatch<srv_params::ZwpLinuxBufferParamsV1, ()> for MockHost {
        fn request(
            state: &mut Self,
            _: &ServerClient,
            _: &srv_params::ZwpLinuxBufferParamsV1,
            req: srv_params::Request,
            _: &(),
            _: &DisplayHandle,
            init: &mut DataInit<'_, Self>,
        ) {
            match req {
                srv_params::Request::Add {
                    plane_idx,
                    offset,
                    stride,
                    modifier_hi,
                    modifier_lo,
                    ..
                } => {
                    let modifier = (u64::from(modifier_hi) << 32) | u64::from(modifier_lo);
                    state.events.push(HostEvent::ParamsAdd {
                        plane_idx,
                        offset,
                        stride,
                        modifier,
                    });
                },
                srv_params::Request::CreateImmed {
                    buffer_id,
                    width,
                    height,
                    format,
                    ..
                } => {
                    let buf = init.init(buffer_id, ());
                    let id = buf.id().protocol_id();
                    state.buffers.insert(id, buf);
                    state.events.push(HostEvent::ParamsCreateImmed {
                        buf_id: id,
                        width,
                        height,
                        format,
                    });
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<ServerWlBuffer, ()> for MockHost {
        fn request(
            state: &mut Self,
            _: &ServerClient,
            res: &ServerWlBuffer,
            req: wayland_server::protocol::wl_buffer::Request,
            _: &(),
            _: &DisplayHandle,
            _: &mut DataInit<'_, Self>,
        ) {
            if matches!(req, wayland_server::protocol::wl_buffer::Request::Destroy) {
                let id = res.id().protocol_id();
                state.buffers.remove(&id);
                state.events.push(HostEvent::BufferDestroyed(id));
            }
        }
    }

    fn setup_mock_host(
        dmabuf_version: u32,
    ) -> (
        Display<MockHost>,
        MockHost,
        Connection,
        GlobalList,
        EventQueue<WprsClientState>,
    ) {
        let mut display: Display<MockHost> = Display::new().unwrap();
        let mut dh = display.handle();
        dh.create_global::<MockHost, srv_comp::WlCompositor, _>(5, ());
        dh.create_global::<MockHost, srv_subcomp::WlSubcompositor, _>(1, ());
        dh.create_global::<MockHost, srv_viewporter::WpViewporter, _>(1, ());
        dh.create_global::<MockHost, srv_shm::WlShm, _>(1, ());
        dh.create_global::<MockHost, srv_xdg_wm_base::XdgWmBase, _>(5, ());
        dh.create_global::<MockHost, srv_ddm::WlDataDeviceManager, _>(3, ());
        dh.create_global::<MockHost, srv_dmabuf::ZwpLinuxDmabufV1, _>(dmabuf_version, ());
        let mut host = MockHost::new(dmabuf_version);
        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        let _ = dh.insert_client(server_sock, Arc::new(())).unwrap();
        let conn = Connection::from_socket(client_sock).unwrap();

        let (globals, eq) = std::thread::scope(|s| {
            let h = s.spawn(|| registry_queue_init::<WprsClientState>(&conn).unwrap());
            for _ in 0..20 {
                display.dispatch_clients(&mut host).unwrap();
                display.flush_clients().unwrap();
                if h.is_finished() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            h.join().unwrap()
        });
        (display, host, conn, globals, eq)
    }

    #[test]
    fn test_probe_host_dmabuf_caps_v4_feedback_and_v3_modifiers_destroy_proxies() {
        // v4 feedback path: parses main_device + tranche order and destroys both proxies.
        let (mut display, mut host, conn, globals, _eq) = setup_mock_host(4);
        let caps_v4 = std::thread::scope(|s| {
            let h = s.spawn(|| probe_host_dmabuf_caps(&conn, &globals));
            for _ in 0..30 {
                display.dispatch_clients(&mut host).unwrap();
                display.flush_clients().unwrap();
                if h.is_finished() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            h.join().unwrap()
        })
        .expect("v4 dmabuf probe must return caps");
        display.dispatch_clients(&mut host).unwrap();
        assert_eq!(caps_v4.main_device, Some(((226u64 & 0x0FFF) << 8) | 128));
        assert_eq!(
            caps_v4.formats,
            vec![
                LocalDmabufFormat {
                    fourcc: DRM_FORMAT_NV12,
                    modifier: 0x0200_0000_0000_0003,
                },
                LocalDmabufFormat {
                    fourcc: DRM_FORMAT_NV12,
                    modifier: 0,
                },
            ]
        );
        assert!(host.events.contains(&HostEvent::FeedbackDestroyed));
        assert!(host.events.contains(&HostEvent::DmabufDestroyed));

        // v3 modifier path: parses modifier events and destroys dmabuf proxy.
        let (mut display3, mut host3, conn3, globals3, _eq3) = setup_mock_host(3);
        let caps_v3 = std::thread::scope(|s| {
            let h = s.spawn(|| probe_host_dmabuf_caps(&conn3, &globals3));
            for _ in 0..30 {
                display3.dispatch_clients(&mut host3).unwrap();
                display3.flush_clients().unwrap();
                if h.is_finished() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            h.join().unwrap()
        })
        .expect("v3 dmabuf probe must return caps");
        display3.dispatch_clients(&mut host3).unwrap();
        assert_eq!(caps_v3.main_device, None);
        assert_eq!(
            caps_v3.formats,
            vec![
                LocalDmabufFormat {
                    fourcc: DRM_FORMAT_NV12,
                    modifier: 0x0100_0000_0000_0007,
                },
                LocalDmabufFormat {
                    fourcc: DRM_FORMAT_NV12,
                    modifier: 0,
                },
            ]
        );
        assert!(host3.events.contains(&HostEvent::DmabufDestroyed));
    }

    #[test]
    fn test_hw_video_direct_subsurface_release_and_teardown_order() {
        let (mut display, mut host, conn, globals, mut eq) = setup_mock_host(4);
        let event_loop: EventLoop<'static, WprsClientState> = EventLoop::try_new().unwrap();
        let (serializer, _rx) = Serializer::<WireEvent, WireRequest>::new_test_client();
        let mut client = WprsClientState::new(
            eq.handle(),
            globals,
            conn.clone(),
            serializer,
            event_loop.handle(),
            ClientOptions::default(),
        )
        .unwrap();

        let sync = |display: &mut Display<MockHost>,
                    host: &mut MockHost,
                    conn: &Connection,
                    eq: &mut EventQueue<WprsClientState>,
                    client: &mut WprsClientState| {
            let _ = conn.flush();
            for _ in 0..4 {
                display.dispatch_clients(host).unwrap();
                display.flush_clients().unwrap();
                let _ = eq.dispatch_pending(client);
                if let Some(guard) = conn.prepare_read() {
                    let _ = guard.read();
                }
                let _ = eq.dispatch_pending(client);
                let _ = conn.flush();
            }
        };
        sync(&mut display, &mut host, &conn, &mut eq, &mut client);

        let mut surface = RemoteSurface::new(
            ClientId(1),
            WlSurfaceId(10),
            &client.globals.compositor_state,
            client.globals.fractional_scale_manager(),
            &client.qh,
            &mut client.object_bimap,
        )
        .unwrap();
        let parent_id = surface.wl_surface().id().protocol_id();
        sync(&mut display, &mut host, &conn, &mut eq, &mut client);
        host.events.clear();

        // 1. Direct full-surface 1920x1080 in 1920x1088 coded NV12 -> parent viewport override.
        let in_use_direct = Arc::new(AtomicBool::new(true));
        let direct_frame = HwDecodedVideoFrame {
            session_id: 1,
            slot_id: 101,
            export_planes: Some(ExportedDmabufPlanes {
                width: 1920,
                height: 1088,
                fourcc: DRM_FORMAT_NV12,
                modifier: 0x0200_0000_0000_0003,
                planes: vec![
                    ExportedDmabufPlane {
                        fd: make_memfd_with_bytes(&[0u8; 16]),
                        offset: 0,
                        stride: 1920,
                    },
                    ExportedDmabufPlane {
                        fd: make_memfd_with_bytes(&[0u8; 16]),
                        offset: 1920 * 1088,
                        stride: 1920,
                    },
                ],
            }),
            in_use_by_compositor: Arc::clone(&in_use_direct),
            slot_lease: HwVideoSlotLease::new(Arc::clone(&in_use_direct)),
            coded_width: 1920,
            coded_height: 1088,
            encoded_width: 1920,
            encoded_height: 1080,
            dst_rect: TileRect {
                x: 0,
                y: 0,
                w: 1920,
                h: 1080,
            },
            metadata: meta(1920, 1080),
        };
        surface
            .hw_video
            .import_and_stage(
                direct_frame,
                client.globals.dmabuf_params_factory.as_ref(),
                &client.qh,
            )
            .unwrap();
        assert!(surface.hw_video.promote_prepared(meta(1920, 1080)).unwrap());
        let wl_parent = surface.wl_surface().clone();
        let ov = {
            let wp_vp = client
                .globals
                .wp_viewporter
                .as_ref()
                .and_then(|vp| vp.get().ok());
            surface
                .hw_video
                .prepare_presentation_for_commit(
                    &wl_parent,
                    1,
                    Transform::Normal,
                    ViewportState::default(),
                    &client.globals.compositor_state,
                    &client.globals.subcompositor,
                    wp_vp,
                    &client.qh,
                )
                .unwrap()
        };
        assert!(ov.is_some());
        surface.apply_parent_viewport_override(ov, &client.globals.wp_viewporter, &client.qh);
        surface.draw_buffer().unwrap();
        sync(&mut display, &mut host, &conn, &mut eq, &mut client);

        let direct_buf_id = host
            .events
            .iter()
            .find_map(|ev| match *ev {
                HostEvent::ParamsCreateImmed {
                    buf_id,
                    width: 1920,
                    height: 1088,
                    format: DRM_FORMAT_NV12,
                } => Some(buf_id),
                _ => None,
            })
            .expect("host must receive NV12 create_immed");
        assert!(host.events.contains(&HostEvent::ParamsAdd {
            plane_idx: 0,
            offset: 0,
            stride: 1920,
            modifier: 0x0200_0000_0000_0003,
        }));
        assert!(host.events.contains(&HostEvent::ParamsAdd {
            plane_idx: 1,
            offset: 1920 * 1088,
            stride: 1920,
            modifier: 0x0200_0000_0000_0003,
        }));
        assert!(host.events.contains(&HostEvent::ViewportSetSource {
            surface: parent_id,
            w: 1920.0,
            h: 1080.0,
        }));
        assert!(host.events.contains(&HostEvent::SurfaceAttach {
            surface: parent_id,
            buf_id: Some(direct_buf_id),
        }));
        // Host `wl_buffer.release` clears `in_use_by_compositor` lock-free.
        assert!(in_use_direct.load(Ordering::Acquire));
        host.buffers[&direct_buf_id].release();
        sync(&mut display, &mut host, &conn, &mut eq, &mut client);
        assert!(!in_use_direct.load(Ordering::Acquire));

        // 2. Mixed-window sub-rect NV12 -> creates synchronized click-through subsurface,
        //    restores parent viewport override, and retires prior session buffer after commit.
        host.events.clear();
        let in_use_sub = Arc::new(AtomicBool::new(true));
        let sub_frame = HwDecodedVideoFrame {
            session_id: 2,
            slot_id: 201,
            export_planes: Some(ExportedDmabufPlanes {
                width: 640,
                height: 368,
                fourcc: DRM_FORMAT_NV12,
                modifier: 0,
                planes: vec![
                    ExportedDmabufPlane {
                        fd: make_memfd_with_bytes(&[0u8; 16]),
                        offset: 0,
                        stride: 640,
                    },
                    ExportedDmabufPlane {
                        fd: make_memfd_with_bytes(&[0u8; 16]),
                        offset: 640 * 368,
                        stride: 640,
                    },
                ],
            }),
            in_use_by_compositor: Arc::clone(&in_use_sub),
            slot_lease: HwVideoSlotLease::new(Arc::clone(&in_use_sub)),
            coded_width: 640,
            coded_height: 368,
            encoded_width: 640,
            encoded_height: 360,
            dst_rect: TileRect {
                x: 256,
                y: 128,
                w: 1280,
                h: 720,
            },
            metadata: meta(1920, 1080),
        };
        surface
            .hw_video
            .import_and_stage(
                sub_frame,
                client.globals.dmabuf_params_factory.as_ref(),
                &client.qh,
            )
            .unwrap();
        assert!(surface.hw_video.promote_prepared(meta(1920, 1080)).unwrap());
        let ov2 = {
            let wp_vp = client
                .globals
                .wp_viewporter
                .as_ref()
                .and_then(|vp| vp.get().ok());
            surface
                .hw_video
                .prepare_presentation_for_commit(
                    &wl_parent,
                    1,
                    Transform::Normal,
                    ViewportState::default(),
                    &client.globals.compositor_state,
                    &client.globals.subcompositor,
                    wp_vp,
                    &client.qh,
                )
                .unwrap()
        };
        assert!(ov2.is_none());
        surface.apply_parent_viewport_override(ov2, &client.globals.wp_viewporter, &client.qh);
        surface.draw_buffer().unwrap();
        sync(&mut display, &mut host, &conn, &mut eq, &mut client);

        let sub_id = surface
            .hw_video
            .subsurface_wl_surface()
            .expect("sub-rect frame must create HwVideoSubsurface")
            .id()
            .protocol_id();
        // Parent viewport override was restored to unset (-1).
        assert!(host.events.contains(&HostEvent::ViewportSetSource {
            surface: parent_id,
            w: -1.0,
            h: -1.0,
        }));
        // Subsurface is click-through, synchronized, placed above parent, positioned, and cropped/scaled.
        assert!(host.events.contains(&HostEvent::SurfaceInputRegionSet {
            surface: sub_id,
            region_has_rects: false,
        }));
        assert!(host.events.contains(&HostEvent::SubsurfaceCreated {
            sub_surface: sub_id,
            parent: parent_id,
        }));
        assert!(host.events.contains(&HostEvent::SubsurfaceSetSync(sub_id)));
        assert!(host.events.contains(&HostEvent::SubsurfacePlaceAbove {
            sub_surface: sub_id,
            sibling: parent_id,
        }));
        assert!(host.events.contains(&HostEvent::SubsurfaceSetPosition {
            sub_surface: sub_id,
            x: 256,
            y: 128,
        }));
        assert!(host.events.contains(&HostEvent::ViewportSetSource {
            surface: sub_id,
            w: 640.0,
            h: 360.0,
        }));
        assert!(host.events.contains(&HostEvent::ViewportSetDest {
            surface: sub_id,
            w: 1280,
            h: 720,
        }));
        // Prior session buffer destroyed strictly AFTER parent commit.
        let parent_commit_pos = host
            .events
            .iter()
            .rposition(|e| *e == HostEvent::SurfaceCommit(parent_id))
            .unwrap();
        let old_buf_destroy_pos = host
            .events
            .iter()
            .position(|e| *e == HostEvent::BufferDestroyed(direct_buf_id))
            .unwrap();
        assert!(old_buf_destroy_pos > parent_commit_pos);

        // 3. Dropping `RemoteSurface` destroys child viewport -> child subsurface ->
        //    child wl_surface -> parent wl_surface -> cached NV12 wl_buffer strictly in order.
        host.events.clear();
        drop(surface);
        sync(&mut display, &mut host, &conn, &mut eq, &mut client);
        let idx = |target: HostEvent| {
            host.events
                .iter()
                .position(|e| *e == target)
                .unwrap_or_else(|| panic!("missing {target:?} in {:?}", host.events))
        };
        let sub_vp_del = idx(HostEvent::ViewportDestroyed(sub_id));
        let sub_role_del = idx(HostEvent::SubsurfaceDestroyed(sub_id));
        let sub_surf_del = idx(HostEvent::SurfaceDestroyed(sub_id));
        let parent_surf_del = idx(HostEvent::SurfaceDestroyed(parent_id));
        let sub_buf_del = host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::BufferDestroyed(_)))
            .expect("cached NV12 wl_buffer must be destroyed on surface drop");
        assert!(sub_vp_del < sub_role_del);
        assert!(sub_role_del < sub_surf_del);
        assert!(sub_surf_del < parent_surf_del);
        assert!(parent_surf_del < sub_buf_del);
        assert!(!in_use_sub.load(Ordering::Acquire));
    }
}
