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

use x11rb::protocol::xproto::Rectangle as X11Rectangle;

use super::*;
use crate::xwayland_xdg_shell::shape::is_empty_shape;
use crate::xwayland_xdg_shell::shape::is_trivial_full_rect_shape;

#[test]
fn dmabuf_plane_and_create_validation() {
    let m0 = validate_dmabuf_add_plane(0, 0, 0, 256).unwrap();
    assert_eq!(m0, 0b0001);
    let m1 = validate_dmabuf_add_plane(m0, 1, 1024, 128).unwrap();
    assert_eq!(m1, 0b0011);
    assert_eq!(
        validate_dmabuf_add_plane(0, 4, 0, 256),
        Err(DmabufAddError::PlaneIdx)
    );
    assert_eq!(
        validate_dmabuf_add_plane(0, u32::MAX, 0, 256),
        Err(DmabufAddError::PlaneIdx)
    );
    assert_eq!(
        validate_dmabuf_add_plane(m0, 0, 0, 256),
        Err(DmabufAddError::PlaneSet)
    );
    assert_eq!(
        validate_dmabuf_add_plane(0, 0, 0, 0),
        Err(DmabufAddError::OutOfBounds)
    );
    assert_eq!(
        validate_dmabuf_add_plane(0, 0, u32::MAX - 3, 4),
        Err(DmabufAddError::OutOfBounds)
    );
    assert_eq!(
        validate_dmabuf_create(0, 16, 16),
        Err(DmabufCreateError::Incomplete)
    );
    // Gap at plane 1 (planes 0 and 2 set).
    assert_eq!(
        validate_dmabuf_create(0b0101, 16, 16),
        Err(DmabufCreateError::Incomplete)
    );
    assert_eq!(
        validate_dmabuf_create(0b0001, 0, 16),
        Err(DmabufCreateError::InvalidDimensions)
    );
    assert_eq!(
        validate_dmabuf_create(0b0001, 16, -1),
        Err(DmabufCreateError::InvalidDimensions)
    );
    assert_eq!(validate_dmabuf_create(0b0011, 64, 32), Ok(()));
    assert_eq!(validate_dmabuf_create(0b1111, 64, 32), Ok(()));
}

#[test]
fn syncobj_commit_validation_and_point_encoding() {
    assert_eq!(hi_lo_to_u64(0, 0), 0);
    assert_eq!(u64_to_hi_lo(0), (0, 0));
    let val = 0x0123_4567_89AB_CDEFu64;
    let (hi, lo) = u64_to_hi_lo(val);
    assert_eq!(hi_lo_to_u64(hi, lo), val);

    assert_eq!(
        validate_syncobj_commit(false, true, false, None, None),
        Ok(false)
    );
    assert_eq!(
        validate_syncobj_commit(true, false, false, None, None),
        Ok(false)
    );
    assert_eq!(
        validate_syncobj_commit(true, false, false, Some((1, 0)), None),
        Err(SyncobjCommitError::NoBuffer)
    );
    assert_eq!(
        validate_syncobj_commit(true, false, false, None, Some((1, 1))),
        Err(SyncobjCommitError::NoBuffer)
    );
    assert_eq!(
        validate_syncobj_commit(true, true, false, Some((1, 0)), Some((2, 1))),
        Err(SyncobjCommitError::UnsupportedBuffer)
    );
    assert_eq!(
        validate_syncobj_commit(true, true, true, None, Some((2, 1))),
        Err(SyncobjCommitError::NoAcquirePoint)
    );
    assert_eq!(
        validate_syncobj_commit(true, true, true, Some((1, 0)), None),
        Err(SyncobjCommitError::NoReleasePoint)
    );
    assert_eq!(
        validate_syncobj_commit(true, true, true, Some((1, 5)), Some((1, 5))),
        Err(SyncobjCommitError::ConflictingPoints)
    );
    assert_eq!(
        validate_syncobj_commit(true, true, true, Some((1, 5)), Some((1, 4))),
        Err(SyncobjCommitError::ConflictingPoints)
    );
    // Point 0 is a valid initial acquire value when release > 0 on the same timeline.
    assert_eq!(
        validate_syncobj_commit(true, true, true, Some((1, 0)), Some((1, 1))),
        Ok(true)
    );
    // Different timelines allow equal or smaller numeric release points.
    assert_eq!(
        validate_syncobj_commit(true, true, true, Some((1, 9)), Some((2, 0))),
        Ok(true)
    );
}

#[test]
fn dmabuf_shape_classification_and_version_clamp() {
    assert_eq!(clamp_dmabuf_version(2), None);
    assert_eq!(clamp_dmabuf_version(3), Some(3));
    assert_eq!(clamp_dmabuf_version(4), Some(4));
    assert_eq!(clamp_dmabuf_version(5), Some(5));
    assert_eq!(clamp_dmabuf_version(6), Some(5));

    let full = [X11Rectangle {
        x: 0,
        y: 0,
        width: 100,
        height: 80,
    }];
    let partial = [X11Rectangle {
        x: 10,
        y: 10,
        width: 20,
        height: 20,
    }];
    let degenerate = [X11Rectangle {
        x: 0,
        y: 0,
        width: 0,
        height: 80,
    }];
    assert!(is_empty_shape(&[]));
    assert!(is_empty_shape(&degenerate));
    assert!(is_trivial_full_rect_shape(&full, 100, 80));
    assert!(!is_trivial_full_rect_shape(&partial, 100, 80));
    assert!(!is_trivial_full_rect_shape(&full, 0, 80));

    assert_eq!(
        classify_dmabuf_shape(None, 100, 80),
        DmabufShapeAction::Direct
    );
    assert_eq!(
        classify_dmabuf_shape(Some(&[]), 100, 80),
        DmabufShapeAction::ZeroAlpha
    );
    assert_eq!(
        classify_dmabuf_shape(Some(&degenerate), 100, 80),
        DmabufShapeAction::ZeroAlpha
    );
    assert_eq!(
        classify_dmabuf_shape(Some(&full), 100, 80),
        DmabufShapeAction::Direct
    );
    assert_eq!(
        classify_dmabuf_shape(Some(&partial), 100, 80),
        DmabufShapeAction::DirectLogOnce
    );
}

#[cfg(not(miri))]
mod wire_tests {
    use std::fs::File;
    use std::io::Write;
    use std::os::fd::AsFd;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1::TrancheFlags as HostTrancheFlags;
    use smithay::reexports::wayland_server::Resource;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::QueueHandle;
    use smithay_client_toolkit::reexports::client::WEnum;
    use smithay_client_toolkit::reexports::client::event_created_child;
    use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface;
    use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1 as ic_params;
    use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1 as ic_fb;
    use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1 as ic_dmabuf;
    use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_manager_v1 as ic_sync_mgr;
    use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1 as ic_sync_surf;
    use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_timeline_v1 as ic_sync_tl;
    use x11rb::protocol::xproto::Rectangle as X11Rectangle;

    use crate::xwayland_xdg_shell::client::Role;
    use crate::xwayland_xdg_shell::proxy_test_harness::BridgeHarness;
    use crate::xwayland_xdg_shell::proxy_test_harness::HostEvent;
    use crate::xwayland_xdg_shell::proxy_test_harness::TestHostConfig;

    static NEXT_TMP: AtomicU64 = AtomicU64::new(1);

    fn temp_fd(bytes: &[u8]) -> File {
        let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("wprs-dmabuf-test-{}-{id}", std::process::id()));
        let mut f = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        let _ = std::fs::remove_file(&path);
        if !bytes.is_empty() {
            f.write_all(bytes).unwrap();
        }
        f
    }

    #[derive(Debug, Clone, Eq, PartialEq)]
    enum InnerFbEvent {
        MainDevice(Vec<u8>),
        FormatTable(u32),
        TrancheTarget(Vec<u8>),
        TrancheFormats(Vec<u8>),
        TrancheFlags(u32),
        TrancheDone,
        Done,
    }

    #[derive(Default)]
    struct InnerState {
        globals: Vec<(u32, String, u32)>,
        compositor: Option<wl_compositor::WlCompositor>,
        shm: Option<wl_shm::WlShm>,
        dmabuf: Option<ic_dmabuf::ZwpLinuxDmabufV1>,
        syncobj: Option<ic_sync_mgr::WpLinuxDrmSyncobjManagerV1>,
        max_dmabuf_version: u32,
        bind_dmabuf: bool,
        formats: Vec<u32>,
        modifiers: Vec<(u32, u32, u32)>,
        created_buffers: Vec<WlBuffer>,
        failed_count: usize,
        released_ids: Vec<u32>,
        feedback_events: Vec<InnerFbEvent>,
    }

    impl InnerState {
        fn new(max_dmabuf_version: u32) -> Self {
            Self {
                max_dmabuf_version,
                bind_dmabuf: true,
                ..Self::default()
            }
        }

        fn global_version(&self, iface: &str) -> Option<u32> {
            self.globals
                .iter()
                .find(|(_, i, _)| i == iface)
                .map(|(_, _, v)| *v)
        }
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for InnerState {
        fn event(
            state: &mut Self,
            reg: &wl_registry::WlRegistry,
            event: wl_registry::Event,
            _: &(),
            _: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            match event {
                wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                } => {
                    state.globals.push((name, interface.clone(), version));
                    if interface == "wl_compositor" && state.compositor.is_none() {
                        state.compositor = Some(reg.bind(name, version.min(6), qh, ()));
                    } else if interface == "wl_shm" && state.shm.is_none() {
                        state.shm = Some(reg.bind(name, 1, qh, ()));
                    } else if interface == "zwp_linux_dmabuf_v1"
                        && state.bind_dmabuf
                        && state.dmabuf.is_none()
                    {
                        let v = version.min(state.max_dmabuf_version.max(3));
                        state.dmabuf = Some(reg.bind(name, v, qh, ()));
                    } else if interface == "wp_linux_drm_syncobj_manager_v1"
                        && state.syncobj.is_none()
                    {
                        state.syncobj = Some(reg.bind(name, 1, qh, ()));
                    }
                },
                wl_registry::Event::GlobalRemove { name } => {
                    state.globals.retain(|(n, _, _)| *n != name);
                },
                _ => {},
            }
        }
    }

    macro_rules! noop_cli {
        ($t:ty) => {
            impl Dispatch<$t, ()> for InnerState {
                fn event(
                    _: &mut Self,
                    _: &$t,
                    _: <$t as Proxy>::Event,
                    _: &(),
                    _: &Connection,
                    _: &QueueHandle<Self>,
                ) {
                }
            }
        };
    }

    noop_cli!(wl_compositor::WlCompositor);
    noop_cli!(wl_surface::WlSurface);
    noop_cli!(wl_shm::WlShm);
    noop_cli!(wl_shm_pool::WlShmPool);
    noop_cli!(ic_sync_mgr::WpLinuxDrmSyncobjManagerV1);
    noop_cli!(ic_sync_surf::WpLinuxDrmSyncobjSurfaceV1);
    noop_cli!(ic_sync_tl::WpLinuxDrmSyncobjTimelineV1);

    impl Dispatch<ic_dmabuf::ZwpLinuxDmabufV1, ()> for InnerState {
        fn event(
            state: &mut Self,
            _: &ic_dmabuf::ZwpLinuxDmabufV1,
            event: ic_dmabuf::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            match event {
                ic_dmabuf::Event::Format { format } => state.formats.push(format),
                ic_dmabuf::Event::Modifier {
                    format,
                    modifier_hi,
                    modifier_lo,
                } => state.modifiers.push((format, modifier_hi, modifier_lo)),
                _ => {},
            }
        }
    }

    impl Dispatch<ic_params::ZwpLinuxBufferParamsV1, ()> for InnerState {
        event_created_child!(InnerState, ic_params::ZwpLinuxBufferParamsV1, [
            ic_params::EVT_CREATED_OPCODE => (WlBuffer, ()),
        ]);

        fn event(
            state: &mut Self,
            _: &ic_params::ZwpLinuxBufferParamsV1,
            event: ic_params::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            match event {
                ic_params::Event::Created { buffer } => state.created_buffers.push(buffer),
                ic_params::Event::Failed => state.failed_count += 1,
                _ => {},
            }
        }
    }

    impl Dispatch<WlBuffer, ()> for InnerState {
        fn event(
            state: &mut Self,
            proxy: &WlBuffer,
            event: wl_buffer::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_buffer::Event::Release) {
                state.released_ids.push(proxy.id().protocol_id());
            }
        }
    }

    impl Dispatch<ic_fb::ZwpLinuxDmabufFeedbackV1, ()> for InnerState {
        fn event(
            state: &mut Self,
            _: &ic_fb::ZwpLinuxDmabufFeedbackV1,
            event: ic_fb::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            let ev = match event {
                ic_fb::Event::MainDevice { device } => InnerFbEvent::MainDevice(device),
                ic_fb::Event::FormatTable { size, .. } => InnerFbEvent::FormatTable(size),
                ic_fb::Event::TrancheTargetDevice { device } => InnerFbEvent::TrancheTarget(device),
                ic_fb::Event::TrancheFormats { indices } => InnerFbEvent::TrancheFormats(indices),
                ic_fb::Event::TrancheFlags { flags } => {
                    let bits = match flags {
                        WEnum::Value(f) => f.bits(),
                        WEnum::Unknown(r) => r,
                    };
                    InnerFbEvent::TrancheFlags(bits)
                },
                ic_fb::Event::TrancheDone => InnerFbEvent::TrancheDone,
                ic_fb::Event::Done => InnerFbEvent::Done,
                _ => return,
            };
            state.feedback_events.push(ev);
        }
    }

    fn connect(
        h: &mut BridgeHarness,
        max_dmabuf_version: u32,
    ) -> (
        Connection,
        EventQueue<InnerState>,
        InnerState,
        wl_registry::WlRegistry,
    ) {
        let sock = h.connect_inner_socket(true);
        let conn = Connection::from_socket(sock).unwrap();
        let mut queue = conn.new_event_queue::<InnerState>();
        let qh = queue.handle();
        let reg = conn.display().get_registry(&qh, ());
        let mut data = InnerState::new(max_dmabuf_version);
        h.pump(&conn, &mut queue, &mut data);
        (conn, queue, data, reg)
    }

    #[test]
    fn wire_gating_version_clamp_and_v3_modifier_replay() {
        // Without outer globals, neither inner global is advertised.
        let mut h = BridgeHarness::new(TestHostConfig::minimal());
        let (conn, mut queue, mut data, _r) = connect(&mut h, 5);
        assert_eq!(data.global_version("zwp_linux_dmabuf_v1"), None);
        assert_eq!(data.global_version("wp_linux_drm_syncobj_manager_v1"), None);

        // Reconnect with v6 outer dmabuf + syncobj + v3 format/modifier events.
        let mut cfg = TestHostConfig::minimal();
        cfg.dmabuf_version = Some(6);
        cfg.syncobj = true;
        cfg.dmabuf_v3_formats = vec![0x3432_5241];
        cfg.dmabuf_v3_modifiers = vec![(0x3432_5241, 0x0000_0001, 0x0000_0002)];
        h.reconnect_outer(cfg);
        h.pump(&conn, &mut queue, &mut data);
        // Outer v6 is clamped to inner v5 (no v6 set_sampling_device / sampling).
        assert_eq!(data.global_version("zwp_linux_dmabuf_v1"), Some(5));
        assert_eq!(
            data.global_version("wp_linux_drm_syncobj_manager_v1"),
            Some(1)
        );
        // v5 binding receives NO deprecated format/modifier events.
        assert!(data.formats.is_empty());
        assert!(data.modifiers.is_empty());

        // A second client binding v3 receives the cached format and modifier events.
        let (conn3, mut queue3, mut data3, _r3) = connect(&mut h, 3);
        assert_eq!(data3.formats, vec![0x3432_5241]);
        assert_eq!(data3.modifiers, vec![(0x3432_5241, 1, 2)]);

        // Removing outer globals disables both inner globals immediately.
        let dm_g = h.outer_host.dmabuf_global.take().unwrap();
        let sy_g = h.outer_host.syncobj_global.take().unwrap();
        h.outer_display
            .handle()
            .remove_global::<crate::xwayland_xdg_shell::proxy_test_harness::TestHostServer>(dm_g);
        h.outer_display
            .handle()
            .remove_global::<crate::xwayland_xdg_shell::proxy_test_harness::TestHostServer>(sy_g);
        h.pump(&conn, &mut queue, &mut data);
        h.pump(&conn3, &mut queue3, &mut data3);
        assert_eq!(data.global_version("zwp_linux_dmabuf_v1"), None);
        assert_eq!(data.global_version("wp_linux_drm_syncobj_manager_v1"), None);
    }

    #[test]
    fn wire_feedback_forwarding_lazy_surface_and_reconnect() {
        let mut cfg = TestHostConfig::minimal();
        cfg.dmabuf_version = Some(4);
        let mut h = BridgeHarness::new(cfg.clone());
        let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
        let qh = queue.handle();
        let comp = data.compositor.clone().unwrap();
        let dmabuf = data.dmabuf.clone().unwrap();

        // Default feedback forwards every event faithfully (filtering v6 Sampling).
        let def_fb = dmabuf.get_default_feedback(&qh, ());
        h.pump(&conn, &mut queue, &mut data);
        let host_def = h
            .outer_host
            .dmabuf_feedbacks
            .iter()
            .find(|(s, _)| s.is_none())
            .unwrap()
            .1
            .clone();
        let tbl_fd = temp_fd(&[0u8; 16]);
        host_def.main_device(vec![1, 2, 3, 4]);
        host_def.format_table(tbl_fd.as_fd(), 16);
        host_def.tranche_target_device(vec![5, 6, 7, 8]);
        host_def.tranche_formats(vec![0, 0, 1, 0]);
        host_def.tranche_flags(HostTrancheFlags::Scanout | HostTrancheFlags::Sampling);
        host_def.tranche_done();
        host_def.done();
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(
            data.feedback_events,
            vec![
                InnerFbEvent::MainDevice(vec![1, 2, 3, 4]),
                InnerFbEvent::FormatTable(16),
                InnerFbEvent::TrancheTarget(vec![5, 6, 7, 8]),
                InnerFbEvent::TrancheFormats(vec![0, 0, 1, 0]),
                InnerFbEvent::TrancheFlags(ic_fb::TrancheFlags::Scanout.bits()),
                InnerFbEvent::TrancheDone,
                InnerFbEvent::Done,
            ]
        );

        // Per-surface feedback before outer surface exists materializes lazily.
        let inner_surf = comp.create_surface(&qh, ());
        inner_surf.commit();
        let surf_fb = dmabuf.get_surface_feedback(&inner_surf, &qh, ());
        h.pump(&conn, &mut queue, &mut data);
        assert!(
            !h.outer_host
                .dmabuf_feedbacks
                .iter()
                .any(|(s, _)| s.is_some())
        );
        let comp_id = h
            .state
            .surfaces
            .keys()
            .find(|id| id.protocol_id() == inner_surf.id().protocol_id())
            .cloned()
            .unwrap();
        let outer_pid = h.attach_outer_surface_to(&comp_id, false);
        h.state.materialize_dmabuf_feedback_for_surface(&comp_id);
        h.pump(&conn, &mut queue, &mut data);
        let host_surf_fb = h
            .outer_host
            .dmabuf_feedbacks
            .iter()
            .find(|(s, _)| *s == Some(outer_pid))
            .unwrap()
            .1
            .clone();
        data.feedback_events.clear();
        host_surf_fb.main_device(vec![9, 9]);
        host_surf_fb.done();
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(
            data.feedback_events,
            vec![InnerFbEvent::MainDevice(vec![9, 9]), InnerFbEvent::Done]
        );

        // Disconnect destroys outer feedback strictly before outer wl_surface.
        h.outer_host.events.clear();
        h.disconnect_outer();
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(data.global_version("zwp_linux_dmabuf_v1"), None);
        let fb_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::DmabufFeedbackDestroy(_)))
            .unwrap();
        let surf_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::SurfaceDestroy(pid) if *pid == outer_pid))
            .unwrap();
        assert!(fb_d < surf_d);

        // Reconnect re-materializes surviving default feedback.
        h.reconnect_outer(cfg);
        h.pump(&conn, &mut queue, &mut data);
        assert!(
            h.outer_host
                .dmabuf_feedbacks
                .iter()
                .any(|(s, _)| s.is_none())
        );
        surf_fb.destroy();
        def_fb.destroy();
        inner_surf.destroy();
    }

    #[test]
    fn wire_create_create_immed_release_damage_and_mismatched_destroy() {
        let mut cfg = TestHostConfig::minimal();
        cfg.dmabuf_version = Some(4);
        let mut h = BridgeHarness::new(cfg);
        let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
        let qh = queue.handle();
        let comp = data.compositor.clone().unwrap();
        let dmabuf = data.dmabuf.clone().unwrap();
        let (surf, comp_id, outer_pid) =
            h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);
        h.state.surfaces.get_mut(&comp_id).unwrap().role = Some(Role::Cursor);

        // 1. Async `create` succeeds, attaches with damage, and does NOT release prematurely.
        let fd = temp_fd(&[]);
        let params = dmabuf.create_params(&qh, ());
        params.add(fd.as_fd(), 0, 0, 256, 0, 0);
        params.create(64, 32, 0x3432_5241, ic_params::Flags::YInvert);
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(data.created_buffers.len(), 1);
        let buf1 = data.created_buffers.pop().unwrap();
        let host_buf1 = h.outer_host.dmabuf_buffers[0].clone();
        let host_buf1_pid = host_buf1.id().protocol_id();
        params.destroy();

        h.outer_host.events.clear();
        surf.attach(Some(&buf1), 0, 0);
        surf.damage_buffer(4, 8, 16, 12);
        surf.commit();
        h.pump(&conn, &mut queue, &mut data);
        assert!(data.released_ids.is_empty());
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::SurfaceAttach {
                surface,
                buffer: Some(b),
            } if *surface == outer_pid && *b == host_buf1_pid
        )));
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::SurfaceDamageBuffer {
                surface,
                x: 4,
                y: 8,
                w: 16,
                h: 12,
            } if *surface == outer_pid
        )));

        // Bufferless commit keeps the attached DMA-BUF alive (no premature release).
        surf.commit();
        h.pump(&conn, &mut queue, &mut data);
        assert!(data.released_ids.is_empty());

        // Outer release forwards back to inner wl_buffer.
        host_buf1.release();
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(data.released_ids, vec![buf1.id().protocol_id()]);

        // 2. `create_immed` + inner destroy before outer release (mismatched destroy).
        let p2 = dmabuf.create_params(&qh, ());
        p2.add(fd.as_fd(), 0, 0, 128, 0, 0);
        let buf2 = p2.create_immed(32, 32, 0x3432_5241, ic_params::Flags::empty(), &qh, ());
        h.pump(&conn, &mut queue, &mut data);
        let host_buf2 = h.outer_host.dmabuf_buffers[1].clone();
        let host_buf2_pid = host_buf2.id().protocol_id();
        surf.attach(Some(&buf2), 0, 0);
        surf.commit();
        h.pump(&conn, &mut queue, &mut data);
        h.outer_host.events.clear();
        buf2.destroy();
        h.pump(&conn, &mut queue, &mut data);
        assert!(
            h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::BufferDestroy(id) if *id == host_buf2_pid))
        );
        // Late release after destroy is harmless.
        host_buf2.release();
        h.pump(&conn, &mut queue, &mut data);
        p2.destroy();

        // 3. Outer `create` failure forwards `failed`.
        h.outer_host.config.dmabuf_fail_create = true;
        let p3 = dmabuf.create_params(&qh, ());
        p3.add(fd.as_fd(), 0, 0, 64, 0, 0);
        p3.create(16, 16, 0x3432_5241, ic_params::Flags::empty());
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(data.failed_count, 1);
        p3.destroy();

        // 4. Outer disconnect while a DMA-BUF is in use releases inner wl_buffer.
        data.released_ids.clear();
        surf.attach(Some(&buf1), 0, 0);
        surf.commit();
        h.pump(&conn, &mut queue, &mut data);
        assert!(data.released_ids.is_empty());
        h.disconnect_outer();
        h.pump(&conn, &mut queue, &mut data);
        assert_eq!(data.released_ids, vec![buf1.id().protocol_id()]);
        buf1.destroy();
        surf.destroy();
    }

    #[test]
    fn wire_syncobj_lockstep_preconfigure_early_destroy_and_frame_pending() {
        let mut cfg = TestHostConfig::minimal();
        cfg.dmabuf_version = Some(4);
        cfg.syncobj = true;
        let mut h = BridgeHarness::new(cfg);
        let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
        let qh = queue.handle();
        let comp = data.compositor.clone().unwrap();
        let dmabuf = data.dmabuf.clone().unwrap();
        let syncobj = data.syncobj.clone().unwrap();
        let (surf, comp_id, outer_pid) =
            h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);
        // Leave `role = None` so `ready() == false` (simulating pre-configure staging).
        let sync_surf = syncobj.get_surface(&surf, &qh, ());
        let fd = temp_fd(&[]);
        let tl_acq = syncobj.import_timeline(fd.as_fd(), &qh, ());
        let tl_rel = syncobj.import_timeline(fd.as_fd(), &qh, ());
        let p = dmabuf.create_params(&qh, ());
        p.add(fd.as_fd(), 0, 0, 256, 0, 0);
        let buf = p.create_immed(64, 64, 0x3432_5241, ic_params::Flags::empty(), &qh, ());
        h.pump(&conn, &mut queue, &mut data);

        // Destroy inner timelines BEFORE commit: outer timelines stay alive via Arc.
        sync_surf.set_acquire_point(&tl_acq, 0, 0);
        sync_surf.set_release_point(&tl_rel, 1, 7);
        tl_acq.destroy();
        tl_rel.destroy();
        h.outer_host.events.clear();
        surf.attach(Some(&buf), 0, 0);
        surf.commit();
        h.pump(&conn, &mut queue, &mut data);
        // Pre-ready commit must stage without emitting attach or sync points yet.
        assert!(
            h.state.surfaces[&comp_id].pending_dmabuf.is_some(),
            "Pre-configure DMA-BUF + syncobj must be staged."
        );
        assert!(!h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::SurfaceAttach { .. }
                | HostEvent::SyncobjSetAcquire { .. }
                | HostEvent::SyncobjSetRelease { .. }
                | HostEvent::SyncobjTimelineDestroy(_)
        )));

        // Flush upon configure via `commit_buffer` -> acquire, release, attach, commit in lockstep.
        h.state.surfaces.get_mut(&comp_id).unwrap().role = Some(Role::Cursor);
        let (committed, attached_id) = {
            let cs = &h.state.outer.as_ref().unwrap().client_state;
            h.state
                .surfaces
                .get_mut(&comp_id)
                .unwrap()
                .commit_buffer(cs.syncobj_manager.as_ref(), &cs.qh)
        };
        assert!(committed);
        h.state.dmabuf_bridge.mark_in_use(attached_id.unwrap());
        h.pump(&conn, &mut queue, &mut data);
        let acq_i = h
            .outer_host
            .events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    HostEvent::SyncobjSetAcquire {
                        point_hi: 0,
                        point_lo: 0,
                        ..
                    }
                )
            })
            .unwrap();
        let rel_i = h
            .outer_host
            .events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    HostEvent::SyncobjSetRelease {
                        point_hi: 1,
                        point_lo: 7,
                        ..
                    }
                )
            })
            .unwrap();
        let att_i = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::SurfaceAttach { surface, buffer: Some(_) } if *surface == outer_pid))
            .unwrap();
        let com_i = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::SurfaceCommit(s) if *s == outer_pid))
            .unwrap();
        assert!(acq_i < att_i && rel_i < att_i && att_i < com_i);
        // Outer timelines drop only strictly after set_acquire/set_release.
        assert!(
            h.outer_host
                .events
                .iter()
                .enumerate()
                .all(|(i, e)| { !matches!(e, HostEvent::SyncobjTimelineDestroy(_)) || i > rel_i })
        );

        // Explicit-sync DMA-BUF commit is NOT coalesced away when frame_callback_pending is true.
        h.state
            .surfaces
            .get_mut(&comp_id)
            .unwrap()
            .frame_callback_pending = true;
        let tl2 = syncobj.import_timeline(fd.as_fd(), &qh, ());
        sync_surf.set_acquire_point(&tl2, 0, 2);
        sync_surf.set_release_point(&tl2, 0, 3);
        h.outer_host.events.clear();
        surf.attach(Some(&buf), 0, 0);
        surf.commit();
        h.pump(&conn, &mut queue, &mut data);
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::SyncobjSetRelease {
                point_hi: 0,
                point_lo: 3,
                ..
            }
        )));
        assert!(h.outer_host.events.iter().any(|e| matches!(
            e,
            HostEvent::SurfaceAttach {
                surface,
                buffer: Some(_),
            } if *surface == outer_pid
        )));

        // Disconnect drops outer syncobj surface strictly before outer wl_surface.
        h.outer_host.events.clear();
        h.disconnect_outer();
        h.pump(&conn, &mut queue, &mut data);
        let sy_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::SyncobjSurfaceDestroy(_)))
            .unwrap();
        let sf_d = h
            .outer_host
            .events
            .iter()
            .position(|e| matches!(e, HostEvent::SurfaceDestroy(s) if *s == outer_pid))
            .unwrap();
        assert!(sy_d < sf_d);
        tl2.destroy();
        sync_surf.destroy();
        buf.destroy();
        p.destroy();
        surf.destroy();
    }

    #[test]
    fn wire_dmabuf_and_syncobj_protocol_errors_do_not_kill_outer() {
        let mut cfg = TestHostConfig::minimal();
        cfg.dmabuf_version = Some(4);
        cfg.syncobj = true;
        let mut h = BridgeHarness::new(cfg);
        let fd = temp_fd(&[0u8; 64]);

        // 1. plane_idx >= 4.
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
            let p = data
                .dmabuf
                .as_ref()
                .unwrap()
                .create_params(&queue.handle(), ());
            p.add(fd.as_fd(), 4, 0, 16, 0, 0);
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        // 2. duplicate plane.
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
            let p = data
                .dmabuf
                .as_ref()
                .unwrap()
                .create_params(&queue.handle(), ());
            p.add(fd.as_fd(), 0, 0, 16, 0, 0);
            p.add(fd.as_fd(), 0, 0, 16, 0, 0);
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        // 3. zero stride / invalid dims / already_used.
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
            let p = data
                .dmabuf
                .as_ref()
                .unwrap()
                .create_params(&queue.handle(), ());
            p.add(fd.as_fd(), 0, 0, 0, 0, 0);
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
            let p = data
                .dmabuf
                .as_ref()
                .unwrap()
                .create_params(&queue.handle(), ());
            p.add(fd.as_fd(), 0, 0, 16, 0, 0);
            p.create(0, 16, 0x3432_5241, ic_params::Flags::empty());
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
            let p = data
                .dmabuf
                .as_ref()
                .unwrap()
                .create_params(&queue.handle(), ());
            p.add(fd.as_fd(), 0, 0, 16, 0, 0);
            p.create(4, 4, 0x3432_5241, ic_params::Flags::empty());
            p.create(4, 4, 0x3432_5241, ic_params::Flags::empty());
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        // 4. SurfaceExists.
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
            let qh = queue.handle();
            let s = data.compositor.as_ref().unwrap().create_surface(&qh, ());
            let _s1 = data.syncobj.as_ref().unwrap().get_surface(&s, &qh, ());
            let _s2 = data.syncobj.as_ref().unwrap().get_surface(&s, &qh, ());
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        // 5. NoSurface.
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
            let qh = queue.handle();
            let s = data.compositor.as_ref().unwrap().create_surface(&qh, ());
            let ss = data.syncobj.as_ref().unwrap().get_surface(&s, &qh, ());
            let tl = data
                .syncobj
                .as_ref()
                .unwrap()
                .import_timeline(fd.as_fd(), &qh, ());
            s.destroy();
            ss.set_acquire_point(&tl, 0, 1);
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        // 6. NoBuffer.
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
            let qh = queue.handle();
            let s = data.compositor.as_ref().unwrap().create_surface(&qh, ());
            let ss = data.syncobj.as_ref().unwrap().get_surface(&s, &qh, ());
            let tl = data
                .syncobj
                .as_ref()
                .unwrap()
                .import_timeline(fd.as_fd(), &qh, ());
            ss.set_acquire_point(&tl, 0, 1);
            s.commit();
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        // 7. NoAcquirePoint, NoReleasePoint, ConflictingPoints.
        for mode in 0..3 {
            let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
            let qh = queue.handle();
            let s = data.compositor.as_ref().unwrap().create_surface(&qh, ());
            let ss = data.syncobj.as_ref().unwrap().get_surface(&s, &qh, ());
            let tl = data
                .syncobj
                .as_ref()
                .unwrap()
                .import_timeline(fd.as_fd(), &qh, ());
            let p = data.dmabuf.as_ref().unwrap().create_params(&qh, ());
            p.add(fd.as_fd(), 0, 0, 16, 0, 0);
            let buf = p.create_immed(4, 4, 0x3432_5241, ic_params::Flags::empty(), &qh, ());
            match mode {
                0 => ss.set_release_point(&tl, 0, 1),
                1 => ss.set_acquire_point(&tl, 0, 1),
                _ => {
                    ss.set_acquire_point(&tl, 0, 5);
                    ss.set_release_point(&tl, 0, 5);
                },
            }
            s.attach(Some(&buf), 0, 0);
            s.commit();
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        // 8. UnsupportedBuffer on SHM commit with syncobj surface.
        {
            let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
            let qh = queue.handle();
            let s = data.compositor.as_ref().unwrap().create_surface(&qh, ());
            let ss = data.syncobj.as_ref().unwrap().get_surface(&s, &qh, ());
            let tl = data
                .syncobj
                .as_ref()
                .unwrap()
                .import_timeline(fd.as_fd(), &qh, ());
            let pool = data
                .shm
                .as_ref()
                .unwrap()
                .create_pool(fd.as_fd(), 64, &qh, ());
            let shm_buf = pool.create_buffer(0, 4, 4, 16, wl_shm::Format::Argb8888, &qh, ());
            ss.set_acquire_point(&tl, 0, 1);
            ss.set_release_point(&tl, 0, 2);
            s.attach(Some(&shm_buf), 0, 0);
            s.commit();
            h.pump(&conn, &mut queue, &mut data);
            assert!(conn.protocol_error().is_some());
        }
        assert!(h.outer_conn.protocol_error().is_none());
    }

    #[test]
    fn wire_dmabuf_shape_coexistence_without_mmap() {
        let mut cfg = TestHostConfig::minimal();
        cfg.dmabuf_version = Some(4);
        cfg.alpha_modifier = true;
        let mut h = BridgeHarness::new(cfg);
        let (conn, mut queue, mut data, _r) = connect(&mut h, 4);
        let qh = queue.handle();
        let comp = data.compositor.clone().unwrap();
        let dmabuf = data.dmabuf.clone().unwrap();
        let (surf, comp_id, _) = h.create_paired_surface(&comp, &qh, &conn, &mut queue, &mut data);
        h.state.surfaces.get_mut(&comp_id).unwrap().role = Some(Role::Cursor);

        // Zero-byte FD: any accidental CPU mmap/readback would fail.
        let fd = temp_fd(&[]);
        let p = dmabuf.create_params(&qh, ());
        p.add(fd.as_fd(), 0, 0, 256, 0, 0);
        let buf = p.create_immed(64, 64, 0x3432_5241, ic_params::Flags::empty(), &qh, ());
        surf.attach(Some(&buf), 0, 0);
        surf.commit();
        h.pump(&conn, &mut queue, &mut data);
        assert!(h.state.surfaces[&comp_id].has_dmabuf());

        // Empty bounding shape applies alpha multiplier 0.
        h.outer_host.events.clear();
        {
            let cs = &h.state.outer.as_ref().unwrap().client_state;
            let xws = h.state.surfaces.get_mut(&comp_id).unwrap();
            assert!(xws.sync_dmabuf_shape_alpha(
                Some(&[]),
                cs.alpha_modifier_manager.as_ref(),
                &cs.qh,
            ));
            xws.commit();
        }
        h.sync_outer();
        assert!(
            h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::AlphaSetMultiplier { factor: 0, .. }))
        );

        // Non-trivial partial shape attaches directly without alpha 0 and logs once.
        let partial = [X11Rectangle {
            x: 0,
            y: 0,
            width: 32,
            height: 32,
        }];
        h.outer_host.events.clear();
        {
            let cs = &h.state.outer.as_ref().unwrap().client_state;
            let xws = h.state.surfaces.get_mut(&comp_id).unwrap();
            assert!(xws.sync_dmabuf_shape_alpha(
                Some(&partial),
                cs.alpha_modifier_manager.as_ref(),
                &cs.qh,
            ));
            assert!(xws.logged_nontrivial_dmabuf_shape);
            assert!(!xws.dmabuf_force_zero_alpha);
            xws.commit();
        }
        h.sync_outer();
        assert!(
            h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, HostEvent::AlphaSurfaceDestroy(_)))
        );
        buf.destroy();
        p.destroy();
        surf.destroy();
    }
}
