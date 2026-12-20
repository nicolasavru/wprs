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

use std::fs;
use std::fs::File;
use std::fs::OpenOptions;
use std::io::Write;
use std::num::NonZeroUsize;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

#[cfg(target_os = "linux")]
use nix::sys::socket;
#[cfg(target_os = "linux")]
use nix::sys::socket::AddressFamily;
#[cfg(target_os = "linux")]
use nix::sys::socket::SockFlag;
#[cfg(target_os = "linux")]
use nix::sys::socket::SockType;
#[cfg(target_os = "linux")]
use nix::sys::stat;
#[cfg(feature = "dmabuf")]
use nix::unistd::pipe;
use smithay::backend::allocator::Format;
use smithay::backend::allocator::Modifier;
#[cfg(feature = "dmabuf")]
use smithay::backend::egl::native::EGLSurfacelessDisplay;
#[cfg(feature = "dmabuf")]
use smithay::backend::renderer::ImportMem;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay::wayland::dmabuf::DmabufFeedbackBuilder;
use wayland_client::Connection;
use wayland_client::Dispatch;
use wayland_client::QueueHandle;
use wayland_client::WEnum;
use wayland_client::backend::WaylandError;
use wayland_client::backend::protocol::ProtocolError;
use wayland_client::event_created_child;
use wayland_client::protocol::wl_buffer::WlBuffer as ClientWlBuffer;
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_registry;
use wayland_client::protocol::wl_shm;
use wayland_client::protocol::wl_shm::WlShm as ClientWlShm;
use wayland_client::protocol::wl_shm_pool::WlShmPool as ClientWlShmPool;
use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
use wayland_protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1;
use wayland_protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1;
use wayland_protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1;
use wayland_protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_manager_v1;
use wayland_protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1;
use wayland_protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_timeline_v1;
use wprs_protocol::serialization::ClientAttachInfo;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::Serializer;
#[cfg(feature = "dmabuf")]
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::LocalDmabufFormat;
use wprs_protocol::serialization::wayland::LocalDmabufHostCaps;
#[cfg(target_os = "linux")]
use wprs_protocol::serialization::wayland::LocalDmabufSurfaceFeedback;
use wprs_protocol::serialization::wayland::LocalDmabufTranche;
#[cfg(feature = "dmabuf")]
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

use super::*;
use crate::server::LockedSurfaceState;
use crate::server::smithay_handlers::ClientState;

#[test]
fn test_plan_dmabuf_read_rect() {
    let full = DmabufReadRect::full(100, 100);

    // Without matching prior CPU backing, always read back full frame.
    let small = [Rectangle::new(10, 10, 5, 5)];
    assert_eq!(plan_dmabuf_read_rect(100, 100, Some(&small), false), full);

    // Missing or empty damage falls back to full frame.
    assert_eq!(plan_dmabuf_read_rect(100, 100, None, true), full);
    assert_eq!(plan_dmabuf_read_rect(100, 100, Some(&[]), true), full);

    // Clamped bounding box strictly below 75% of area uses partial readback.
    let multi = [
        Rectangle::new(-10, 5, 30, 10),
        Rectangle::new(15, 10, 25, 20),
    ];
    assert_eq!(
        plan_dmabuf_read_rect(100, 100, Some(&multi), true),
        DmabufReadRect {
            x: 0,
            y: 5,
            w: 40,
            h: 25,
        }
    );

    // Exact 75% threshold falls back to full frame (`< 75%` is strict).
    let exact_75 = [Rectangle::new(0, 0, 75, 100)];
    assert_eq!(plan_dmabuf_read_rect(100, 100, Some(&exact_75), true), full);

    // Just under 75% (74 * 100 = 7400 < 7500) stays partial.
    let under_75 = [Rectangle::new(0, 0, 74, 100)];
    assert_eq!(
        plan_dmabuf_read_rect(100, 100, Some(&under_75), true),
        DmabufReadRect {
            x: 0,
            y: 0,
            w: 74,
            h: 100,
        }
    );

    // Completely out-of-bounds or zero-sized damage falls back conservatively
    // to full frame rather than producing an empty GL read rect.
    let oob = [
        Rectangle::new(100, 100, 10, 10),
        Rectangle::new(-20, -20, 10, 10),
        Rectangle::new(5, 5, 0, 10),
        Rectangle::new(5, 5, 10, -2),
    ];
    assert_eq!(plan_dmabuf_read_rect(100, 100, Some(&oob), true), full);

    // Saturating coordinates (`x + w` overflowing `i32::MAX`) clamp cleanly.
    let huge = [Rectangle::new(80, 90, i32::MAX, i32::MAX)];
    assert_eq!(
        plan_dmabuf_read_rect(100, 100, Some(&huge), true),
        DmabufReadRect {
            x: 80,
            y: 90,
            w: 20,
            h: 10,
        }
    );
}

#[test]
fn test_dmabuf_cpu_backing_splicing_and_reset() {
    let meta = BufferMetadata {
        width: 4,
        height: 3,
        stride: 16,
        format: BufferFormat::Argb8888,
    };

    // Reject non-tightly-packed stride and wrong byte lengths.
    let bad_stride = BufferMetadata { stride: 20, ..meta };
    assert!(DmabufCpuBacking::new_full(bad_stride, vec![0u8; 60]).is_err());
    assert!(DmabufCpuBacking::new_full(meta, vec![0u8; 44]).is_err());

    let mut initial = Vec::with_capacity(4 * 3 * 4);
    for y in 0..3u8 {
        for x in 0..4u8 {
            initial.extend_from_slice(&[x, y, 0x10, 0xFF]);
        }
    }
    let mut backing = DmabufCpuBacking::new_full(meta, initial.clone()).unwrap();
    assert!(backing.matches(meta));
    assert_eq!(backing.metadata(), meta);

    // Splice a 2x2 sub-rectangle at (1, 1) and verify exact byte layout.
    let patch_rect = DmabufReadRect {
        x: 1,
        y: 1,
        w: 2,
        h: 2,
    };
    let patch_pixels = vec![
        0xA1, 0xA2, 0xA3, 0x80, 0xB1, 0xB2, 0xB3, 0x90, // row y = 1, x = 1..3
        0xC1, 0xC2, 0xC3, 0xA0, 0xD1, 0xD2, 0xD3, 0xB0, // row y = 2, x = 1..3
    ];
    backing
        .apply_readback(meta, patch_rect, &patch_pixels, None)
        .unwrap();

    let mut expected = initial;
    expected[16 + 4..16 + 12].copy_from_slice(&[0xA1, 0xA2, 0xA3, 0x80, 0xB1, 0xB2, 0xB3, 0x90]);
    expected[32 + 4..32 + 12].copy_from_slice(&[0xC1, 0xC2, 0xC3, 0xA0, 0xD1, 0xD2, 0xD3, 0xB0]);
    assert_eq!(backing.pixels(), expected.as_slice());

    // Verify `BufferPointer::from_slice` view matches backing bytes (Miri-checked).
    let mut copied = vec![0u8; expected.len()];
    backing
        .as_buffer_pointer()
        .copy_to_nonoverlapping(&mut copied);
    assert_eq!(copied, expected);

    // Reject out-of-bounds partial rect and mismatched format partial splice.
    assert!(
        backing
            .apply_readback(
                meta,
                DmabufReadRect {
                    x: 3,
                    y: 0,
                    w: 2,
                    h: 1,
                },
                &[0u8; 8],
                None,
            )
            .is_err()
    );
    let xrgb_meta = BufferMetadata {
        format: BufferFormat::Xrgb8888,
        ..meta
    };
    assert!(
        backing
            .apply_readback(
                xrgb_meta,
                DmabufReadRect {
                    x: 0,
                    y: 0,
                    w: 1,
                    h: 1,
                },
                &[0u8; 4],
                None,
            )
            .is_err()
    );

    // Full readback cleanly resets dimensions and format.
    let resized_meta = BufferMetadata {
        width: 2,
        height: 2,
        stride: 8,
        format: BufferFormat::Xrgb8888,
    };
    let resized_pixels = vec![0x55u8; 16];
    backing
        .apply_readback(
            resized_meta,
            DmabufReadRect::full(2, 2),
            &resized_pixels,
            None,
        )
        .unwrap();
    assert_eq!(backing.metadata(), resized_meta);
    assert_eq!(backing.pixels(), resized_pixels.as_slice());
}

#[test]
fn test_gles_pixel_swizzle_and_alpha_normalization() {
    let rgba = [0x11u8, 0x22, 0x33, 0x44, 0xAA, 0xBB, 0xCC, 0x00];

    let mut bgra = rgba;
    rgba_to_bgra_in_place(&mut bgra);
    assert_eq!(bgra, [0x33, 0x22, 0x11, 0x44, 0xCC, 0xBB, 0xAA, 0x00]);

    let mut bgrx = rgba;
    rgba_to_bgrx_in_place(&mut bgrx);
    assert_eq!(bgrx, [0x33, 0x22, 0x11, 0xFF, 0xCC, 0xBB, 0xAA, 0xFF]);

    let mut forced = bgra;
    force_opaque_alpha_in_place(&mut forced);
    assert_eq!(forced, [0x33, 0x22, 0x11, 0xFF, 0xCC, 0xBB, 0xAA, 0xFF]);

    assert_eq!(
        copy_and_convert_gles_pixels(&rgba, true, BufferFormat::Argb8888),
        bgra
    );
    assert_eq!(
        copy_and_convert_gles_pixels(&rgba, true, BufferFormat::Xrgb8888),
        bgrx
    );
    assert_eq!(
        copy_and_convert_gles_pixels(&bgra, false, BufferFormat::Argb8888),
        bgra
    );
    assert_eq!(
        copy_and_convert_gles_pixels(&bgra, false, BufferFormat::Xrgb8888),
        bgrx
    );
}

#[test]
fn test_validate_dmabuf_import_params_and_target_format() {
    assert_eq!(
        target_buffer_format_for_fourcc(Fourcc::Argb8888),
        BufferFormat::Argb8888
    );
    assert_eq!(
        target_buffer_format_for_fourcc(Fourcc::Abgr8888),
        BufferFormat::Argb8888
    );
    assert_eq!(
        target_buffer_format_for_fourcc(Fourcc::Abgr2101010),
        BufferFormat::Argb8888
    );
    assert_eq!(
        target_buffer_format_for_fourcc(Fourcc::Xrgb8888),
        BufferFormat::Xrgb8888
    );
    assert_eq!(
        target_buffer_format_for_fourcc(Fourcc::Nv12),
        BufferFormat::Xrgb8888
    );

    let ok = validate_dmabuf_import_params(64, 32, 1, true, BufferFormat::Argb8888).unwrap();
    assert_eq!(
        ok,
        BufferMetadata {
            width: 64,
            height: 32,
            stride: 256,
            format: BufferFormat::Argb8888,
        }
    );

    assert!(validate_dmabuf_import_params(64, 32, 0, true, BufferFormat::Argb8888).is_err());
    assert!(validate_dmabuf_import_params(64, 32, 1, false, BufferFormat::Argb8888).is_err());
    assert!(validate_dmabuf_import_params(0, 32, 1, true, BufferFormat::Argb8888).is_err());
    assert!(validate_dmabuf_import_params(64, -1, 1, true, BufferFormat::Argb8888).is_err());
    assert!(validate_dmabuf_import_params(i32::MAX, 1, 1, true, BufferFormat::Argb8888).is_err());
    assert!(
        validate_dmabuf_import_params(32_768, 32_768, 1, true, BufferFormat::Argb8888).is_err()
    );
}

#[test]
fn test_surface_dmabuf_state_generations_and_failure() {
    let mut st = SurfaceDmabufState::default();
    let meta = BufferMetadata {
        width: 2,
        height: 2,
        stride: 8,
        format: BufferFormat::Argb8888,
    };

    st.readback_in_flight = Some(1);
    let gen0 = st.generation;
    assert!(
        st.apply_completed_readback(1, gen0, meta, DmabufReadRect::full(2, 2), &[7u8; 16], None,)
            .unwrap()
    );
    assert_eq!(st.readback_in_flight, None);
    assert!(st.has_matching_backing(meta));

    // Clear bumps generation and drops backing; stale completion is ignored.
    st.clear();
    assert!(!st.has_matching_backing(meta));
    assert!(
        !st.apply_completed_readback(2, gen0, meta, DmabufReadRect::full(2, 2), &[9u8; 16], None,)
            .unwrap()
    );
    assert!(st.cpu_backing.is_none());

    // Current-generation failure invalidates backing and marks full readback damage.
    let gen1 = st.generation;
    assert!(
        st.apply_completed_readback(3, gen1, meta, DmabufReadRect::full(2, 2), &[3u8; 16], None,)
            .unwrap()
    );
    st.readback_in_flight = Some(4);
    assert!(!st.on_readback_failed(99, gen0));
    assert!(st.has_matching_backing(meta));
    assert!(st.on_readback_failed(4, gen1));
    assert!(st.cpu_backing.is_none());
    assert_eq!(st.readback_in_flight, None);
    assert!(st.readback_damage.take_rects().is_none());
}

#[cfg(not(feature = "dmabuf"))]
#[test]
fn test_dmabuf_disabled_build_modes() {
    init_dmabuf_disabled(&DmabufConfig::off()).unwrap();
    init_dmabuf_disabled(&DmabufConfig {
        mode: DmabufMode::Auto,
        drm_render_node: None,
    })
    .unwrap();
    let err = init_dmabuf_disabled(&DmabufConfig {
        mode: DmabufMode::On,
        drm_render_node: None,
    })
    .unwrap_err();
    assert!(
        format!("{err:#}").contains("dmabuf"),
        "expected actionable feature error, got: {err:#}"
    );
}

#[cfg(feature = "dmabuf")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_sync_file_blocker_single_and_multi_fd_calloop_wake() {
    // Already-readable fd skips creating any blocker (zero overhead).
    let (r_ready, w_ready) = pipe().unwrap();
    File::from(w_ready).write_all(&[1u8]).unwrap();
    assert!(SyncFileSource::from_unsignaled(vec![r_ready]).is_none());

    // Multi-fd wake: blocker remains Pending until BOTH fds become readable.
    let (r1, w1) = pipe().unwrap();
    let (r2, w2) = pipe().unwrap();
    let (blocker, source) = SyncFileSource::from_unsignaled(vec![r1, r2]).unwrap();
    assert_eq!(blocker.state(), BlockerState::Pending);

    let mut event_loop: EventLoop<'static, ()> = EventLoop::try_new().unwrap();
    let wake_count = Arc::new(AtomicUsize::new(0));
    let wake_count_cb = Arc::clone(&wake_count);
    event_loop
        .handle()
        .insert_source(source, move |(), (), ()| {
            wake_count_cb.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
        .unwrap();

    event_loop
        .dispatch(Some(Duration::from_millis(5)), &mut ())
        .unwrap();
    assert_eq!(blocker.state(), BlockerState::Pending);
    assert_eq!(wake_count.load(Ordering::SeqCst), 0);

    // Signal fd 1 only -> still waiting on fd 2.
    let mut w1_file = File::from(w1);
    w1_file.write_all(&[1u8]).unwrap();
    event_loop
        .dispatch(Some(Duration::from_millis(20)), &mut ())
        .unwrap();
    assert_eq!(blocker.state(), BlockerState::Pending);
    assert_eq!(wake_count.load(Ordering::SeqCst), 0);

    // Signal fd 2 -> callback fires once and blocker releases.
    let mut w2_file = File::from(w2);
    w2_file.write_all(&[1u8]).unwrap();
    event_loop
        .dispatch(Some(Duration::from_millis(20)), &mut ())
        .unwrap();
    assert_eq!(blocker.state(), BlockerState::Released);
    assert_eq!(wake_count.load(Ordering::SeqCst), 1);
}

#[cfg(feature = "dmabuf")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_export_dmabuf_read_sync_file_non_dmabuf_fallback() {
    let (r, _w) = pipe().unwrap();
    let err = export_dmabuf_read_sync_file(r.as_fd()).unwrap_err();
    assert!(
        is_export_sync_file_unsupported_error(&err),
        "expected ENOTTY/EINVAL/ENOSYS/EOPNOTSUPP for non-dmabuf fd, got: {err:?}"
    );
}

struct RegistryGlobals {
    interfaces: Vec<String>,
    compositor: Option<WlCompositor>,
    shm: Option<ClientWlShm>,
    dmabuf: Option<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1>,
    dmabuf_global_name: Option<u32>,
    dmabuf_version: Option<u32>,
    syncobj: Option<wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1>,
    syncobj_global_name: Option<u32>,
    removed_globals: Vec<u32>,
    created_buffer: Option<ClientWlBuffer>,
    buffer_released_count: usize,
    import_failed: bool,
    feedback_done: bool,
}

impl Dispatch<wl_registry::WlRegistry, ()> for RegistryGlobals {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        (): &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => {
                if interface == "wl_compositor" {
                    let bound = registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ());
                    state.compositor = Some(bound);
                } else if interface == "wl_shm" {
                    let bound = registry.bind::<ClientWlShm, _, _>(name, version.min(1), qh, ());
                    state.shm = Some(bound);
                } else if interface == "zwp_linux_dmabuf_v1" {
                    let bound = registry.bind::<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1, _, _>(
                        name,
                        version.min(4),
                        qh,
                        (),
                    );
                    state.dmabuf = Some(bound);
                    state.dmabuf_global_name = Some(name);
                    state.dmabuf_version = Some(version);
                } else if interface == "wp_linux_drm_syncobj_manager_v1" {
                    let bound = registry
                        .bind::<wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        );
                    state.syncobj = Some(bound);
                    state.syncobj_global_name = Some(name);
                }
                state.interfaces.push(interface);
            },
            wl_registry::Event::GlobalRemove { name } => {
                state.removed_globals.push(name);
            },
            _ => {},
        }
    }
}

impl Dispatch<WlCompositor, ()> for RegistryGlobals {
    fn event(
        _state: &mut Self,
        _proxy: &WlCompositor,
        _event: wayland_client::protocol::wl_compositor::Event,
        (): &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ClientWlShm, ()> for RegistryGlobals {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlShm,
        _event: wl_shm::Event,
        (): &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ClientWlShmPool, ()> for RegistryGlobals {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlShmPool,
        _event: wayland_client::protocol::wl_shm_pool::Event,
        (): &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ClientWlSurface, ()> for RegistryGlobals {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlSurface,
        _event: wayland_client::protocol::wl_surface::Event,
        (): &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1, ()> for RegistryGlobals {
    fn event(
        _state: &mut Self,
        _proxy: &zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1,
        _event: zwp_linux_dmabuf_v1::Event,
        (): &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1, ()> for RegistryGlobals {
    fn event(
        state: &mut Self,
        _proxy: &zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1,
        event: zwp_linux_dmabuf_feedback_v1::Event,
        (): &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, zwp_linux_dmabuf_feedback_v1::Event::Done) {
            state.feedback_done = true;
        }
    }
}

impl Dispatch<zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1, ()> for RegistryGlobals {
    fn event(
        state: &mut Self,
        _proxy: &zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1,
        event: zwp_linux_buffer_params_v1::Event,
        (): &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_linux_buffer_params_v1::Event::Created { buffer } => {
                state.created_buffer = Some(buffer);
            },
            zwp_linux_buffer_params_v1::Event::Failed => {
                state.import_failed = true;
            },
            _ => {},
        }
    }

    event_created_child!(RegistryGlobals, zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1, [
        zwp_linux_buffer_params_v1::EVT_CREATED_OPCODE => (ClientWlBuffer, ()),
    ]);
}

impl Dispatch<wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1, ()> for RegistryGlobals {
    fn event(
        _state: &mut Self,
        _proxy: &wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1,
        _event: wp_linux_drm_syncobj_manager_v1::Event,
        (): &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1, ()> for RegistryGlobals {
    fn event(
        _state: &mut Self,
        _proxy: &wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1,
        _event: wp_linux_drm_syncobj_surface_v1::Event,
        (): &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1, ()>
    for RegistryGlobals
{
    fn event(
        _state: &mut Self,
        _proxy: &wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1,
        _event: wp_linux_drm_syncobj_timeline_v1::Event,
        (): &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ClientWlBuffer, ()> for RegistryGlobals {
    fn event(
        state: &mut Self,
        _proxy: &ClientWlBuffer,
        event: wayland_client::protocol::wl_buffer::Event,
        (): &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, wayland_client::protocol::wl_buffer::Event::Release) {
            state.buffer_released_count += 1;
        }
    }
}

fn collect_advertised_globals(
    display: &mut Display<WprsServerState>,
    server: &mut WprsServerState,
) -> (
    Connection,
    wayland_client::EventQueue<RegistryGlobals>,
    RegistryGlobals,
) {
    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    let writer = server.serializer.writer();
    display
        .handle()
        .insert_client(server_sock, Arc::new(ClientState::new(writer)))
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut queue = conn.new_event_queue::<RegistryGlobals>();
    let qh = queue.handle();
    let _registry = conn.display().get_registry(&qh, ());
    let mut client_state = RegistryGlobals {
        interfaces: Vec::new(),
        compositor: None,
        shm: None,
        dmabuf: None,
        dmabuf_global_name: None,
        dmabuf_version: None,
        syncobj: None,
        syncobj_global_name: None,
        removed_globals: Vec::new(),
        created_buffer: None,
        buffer_released_count: 0,
        import_failed: false,
        feedback_done: false,
    };
    conn.flush().unwrap();
    for _ in 0..4 {
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
        let _ = queue.dispatch_pending(&mut client_state);
        if let Some(guard) = conn.prepare_read() {
            let _ = guard.read();
        }
        let _ = queue.dispatch_pending(&mut client_state);
        conn.flush().unwrap();
    }
    (conn, queue, client_state)
}

#[cfg(feature = "dmabuf")]
struct TempSockGuard(PathBuf);

#[cfg(feature = "dmabuf")]
impl Drop for TempSockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[cfg(feature = "dmabuf")]
fn new_test_server_serializer(tag: &str) -> (Serializer<Request, Event>, TempSockGuard) {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let sock_path = std::env::temp_dir().join(format!(
        "wprs_dmabuf_test_{}_{}_{}.sock",
        tag,
        std::process::id(),
        seq
    ));
    let _ = fs::remove_file(&sock_path);
    let serializer = Serializer::new_server(&sock_path).unwrap();
    (serializer, TempSockGuard(sock_path))
}

#[cfg(feature = "dmabuf")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_dmabuf_server_startup_modes() {
    // 1. `DmabufMode::Off`: never advertises dmabuf/syncobj globals.
    {
        let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
        let mut display: Display<WprsServerState> = Display::new().unwrap();
        let (serializer, _sock_guard) = new_test_server_serializer("off");
        let mut server = WprsServerState::new_with_dmabuf(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
            DmabufConfig::off(),
        )
        .unwrap();
        assert!(!server.is_dmabuf_enabled());
        assert_eq!(server.dmabuf_render_node_path(), None);
        let (_conn, _queue, globals) = collect_advertised_globals(&mut display, &mut server);
        assert!(globals.interfaces.iter().any(|i| i == "wl_shm"));
        assert!(
            !globals
                .interfaces
                .iter()
                .any(|i| i == "zwp_linux_dmabuf_v1")
        );
        assert!(
            !globals
                .interfaces
                .iter()
                .any(|i| i == "wp_linux_drm_syncobj_manager_v1")
        );
    }

    // 2. `DmabufMode::Auto` with non-existent explicit render node never fails startup.
    {
        let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
        let mut display: Display<WprsServerState> = Display::new().unwrap();
        let (serializer, _sock_guard) = new_test_server_serializer("auto_bad_node");
        let mut server = WprsServerState::new_with_dmabuf(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
            DmabufConfig {
                mode: DmabufMode::Auto,
                drm_render_node: Some(PathBuf::from("/dev/dri/wprs_nonexistent_renderD999")),
            },
        )
        .unwrap();
        assert!(!server.is_dmabuf_enabled());
        let (_conn, _queue, globals) = collect_advertised_globals(&mut display, &mut server);
        assert!(
            !globals
                .interfaces
                .iter()
                .any(|i| i == "zwp_linux_dmabuf_v1")
        );
    }

    // 3. `DmabufMode::Auto` with default discovery succeeds on any host.
    {
        let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
        let display: Display<WprsServerState> = Display::new().unwrap();
        let (serializer, _sock_guard) = new_test_server_serializer("auto_default");
        let server = WprsServerState::new_with_dmabuf(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
            DmabufConfig {
                mode: DmabufMode::Auto,
                drm_render_node: None,
            },
        )
        .unwrap();
        if !has_any_dri_render_node() {
            assert!(!server.is_dmabuf_enabled());
        }
    }

    // 4. `DmabufMode::On` with invalid render node fails startup with actionable error.
    {
        let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
        let display: Display<WprsServerState> = Display::new().unwrap();
        let (serializer, _sock_guard) = new_test_server_serializer("on_bad_node");
        let err = WprsServerState::new_with_dmabuf(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
            DmabufConfig {
                mode: DmabufMode::On,
                drm_render_node: Some(PathBuf::from("/dev/dri/wprs_nonexistent_renderD999")),
            },
        )
        .err()
        .expect("--dmabuf=on with nonexistent render node must fail startup");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("wprs_nonexistent_renderD999") && msg.contains("--dmabuf=on"),
            "unexpected error message: {msg}"
        );
    }
}

#[cfg(feature = "dmabuf")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_dmabuf_protocol_import_validation_via_wayland() {
    let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let (serializer, _sock_guard) = new_test_server_serializer("proto_import");
    let mut server = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let advertised_format = Format {
        code: Fourcc::Argb8888,
        modifier: Modifier::Linear,
    };
    let format_set = FormatSet::from_iter([advertised_format]);
    let feedback = DmabufFeedbackBuilder::new(0, format_set.clone())
        .build()
        .unwrap();
    let _global = server
        .dmabuf_state
        .create_global_with_default_feedback::<WprsServerState>(&display.handle(), &feedback);
    server.dmabuf_supported_formats = format_set;

    let (conn, mut queue, mut client_state) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let dmabuf_global = client_state
        .dmabuf
        .clone()
        .expect("zwp_linux_dmabuf_v1 global must be advertised");
    let _fb = dmabuf_global.get_default_feedback(&qh, ());

    // Valid import (4x4 Argb8888 Linear backed by a 64-byte file).
    let tmp_path =
        std::env::temp_dir().join(format!("wprs_dmabuf_proto_test_{}.bin", std::process::id()));
    let mut tmp = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&tmp_path)
        .unwrap();
    tmp.write_all(&[0xABu8; 64]).unwrap();
    let _ = fs::remove_file(&tmp_path);

    let params_ok = dmabuf_global.create_params(&qh, ());
    params_ok.add(tmp.as_fd(), 0, 0, 16, 0, 0);
    params_ok.create(
        4,
        4,
        Fourcc::Argb8888 as u32,
        zwp_linux_buffer_params_v1::Flags::empty(),
    );

    // Rejected import: valid fourcc + 1 plane with an unadvertised modifier
    // reaches `DmabufHandler::dmabuf_imported`, fails `validate_dmabuf_import`,
    // and emits `zwp_linux_buffer_params_v1.failed`.
    let params_bad_mod = dmabuf_global.create_params(&qh, ());
    params_bad_mod.add(tmp.as_fd(), 0, 0, 16, 0x0000_0001, 0x0000_0002);
    params_bad_mod.create(
        4,
        4,
        Fourcc::Argb8888 as u32,
        zwp_linux_buffer_params_v1::Flags::empty(),
    );

    conn.flush().unwrap();
    for _ in 0..8 {
        display.dispatch_clients(&mut server).unwrap();
        display.flush_clients().unwrap();
        let _ = queue.dispatch_pending(&mut client_state);
        if let Some(guard) = conn.prepare_read() {
            let _ = guard.read();
        }
        let _ = queue.dispatch_pending(&mut client_state);
        conn.flush().unwrap();
        if client_state.feedback_done
            && client_state.created_buffer.is_some()
            && client_state.import_failed
        {
            break;
        }
    }

    assert!(
        client_state.feedback_done,
        "client should receive default dmabuf feedback done event"
    );
    assert!(
        client_state.created_buffer.is_some(),
        "valid 4x4 Argb8888 dmabuf import should emit Created"
    );
    assert!(
        client_state.import_failed,
        "unadvertised-modifier dmabuf import should emit Failed"
    );
}

#[cfg(feature = "dmabuf")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_probe_shared_library_and_libegl_no_panic() {
    let missing_name = c"libwprs_nonexistent_test_library_999.so.1";
    // SAFETY:
    // Operation: `probe_shared_library(missing_name)`.
    // Contract from `probe_shared_library`: `name` must refer to a trusted
    // shared library or a nonexistent name expected to fail resolution.
    // Evidence: `missing_name` is a synthetic test-only SONAME not installed
    // on the host, so `dlopen` returns null without executing any foreign
    // init/fini routines.
    let err = unsafe { probe_shared_library(missing_name) }
        .expect_err("probing a nonexistent shared library must return Err");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("libwprs_nonexistent_test_library_999.so.1") && msg.contains("Failed to load"),
        "expected actionable dlopen error message, got: {msg}"
    );
    assert!(
        msg.len() > "Failed to load libwprs_nonexistent_test_library_999.so.1: ".len(),
        "expected non-empty dlerror detail, got: {msg}"
    );

    match probe_libegl_available() {
        Ok(()) => {},
        Err(egl_err) => {
            let egl_msg = format!("{egl_err:#}");
            assert!(
                egl_msg.contains("libEGL"),
                "expected actionable libEGL error message, got: {egl_msg}"
            );
        },
    }
}

#[cfg(feature = "dmabuf")]
fn try_init_test_gles_renderer() -> Option<GlesRenderer> {
    probe_libegl_available().ok()?;
    if let Ok(devices) = EGLDevice::enumerate() {
        let mut ordered: Vec<EGLDevice> = devices.collect();
        // Prefer Mesa software device (llvmpipe/softpipe) for deterministic
        // headless testing, matching Smithay's own `context_activation_tests`.
        ordered.sort_by_key(|d| !d.is_software());
        for device in ordered {
            // SAFETY:
            // Operation: `EGLDisplay::new(device)` and `GlesRenderer::new(ctx)`.
            // Contract: no external non-Smithay code terminates the EGLDisplay,
            // and `ctx` is freshly created on this test thread and not active
            // on any other thread.
            // Evidence: isolated unit-test context created and owned locally.
            if let Ok(display) = unsafe { EGLDisplay::new(device) }
                && let Ok(ctx) = EGLContext::new(&display)
                && let Ok(mut renderer) = unsafe { GlesRenderer::new(ctx) }
            {
                let _ = renderer.downscale_filter(TextureFilter::Nearest);
                let _ = renderer.upscale_filter(TextureFilter::Nearest);
                return Some(renderer);
            }
        }
    }
    // SAFETY:
    // Operation: `EGLDisplay::new(EGLSurfacelessDisplay)` and `GlesRenderer::new(ctx)`.
    // Contract: no external non-Smithay code terminates the EGLDisplay, and
    // `ctx` is freshly created on this test thread and not active elsewhere.
    // Evidence: isolated unit-test context created and owned locally.
    if let Ok(display) = unsafe { EGLDisplay::new(EGLSurfacelessDisplay) }
        && let Ok(ctx) = EGLContext::new(&display)
        && let Ok(mut renderer) = unsafe { GlesRenderer::new(ctx) }
    {
        let _ = renderer.downscale_filter(TextureFilter::Nearest);
        let _ = renderer.upscale_filter(TextureFilter::Nearest);
        return Some(renderer);
    }
    None
}

#[cfg(feature = "dmabuf")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_mesa_gles_renderer_damage_cropped_readback_pixel_exactness() {
    let Some(mut renderer) = try_init_test_gles_renderer() else {
        eprintln!(
            "Skipping Mesa GlesRenderer pixel-exactness test: no EGL software/surfaceless display available on this host."
        );
        return;
    };

    // Odd dimensions (13x7) exercise row packing without power-of-two luck.
    let (w, h) = (13i32, 7i32);
    let mut src_bgra = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let b = ((x * 17 + y * 5 + 11) & 0xFF) as u8;
            let g = ((x * 9 + y * 29 + 37) & 0xFF) as u8;
            let r = ((x * 23 + y * 13 + 71) & 0xFF) as u8;
            let a = match (x, y) {
                (0, 0) => 0x00,
                (1, 0) => 0x80,
                (6, 3) => 0x40,
                _ => 0xFF,
            };
            src_bgra.extend_from_slice(&[b, g, r, a]);
        }
    }

    let tex_frame1 = renderer
        .import_memory(&src_bgra, Fourcc::Argb8888, (w, h).into(), false)
        .unwrap();

    let mut scratch = DmabufReadbackScratch::default();

    // 1. Fast path (`copy_texture`) full-frame ARGB8888 readback.
    let fast_argb = readback_gles_texture(
        &mut renderer,
        &mut scratch,
        &tex_frame1,
        Some(Fourcc::Argb8888),
        DmabufReadRect::full(w, h),
        BufferFormat::Argb8888,
    )
    .unwrap();
    assert_eq!(
        fast_argb, src_bgra,
        "copy_texture fast path ARGB8888 readback must match source BGRA pixels verbatim"
    );

    // 2. General offscreen renderbuffer path (`source_fourcc = Abgr8888` forces
    //    `render_texture_from_to` + `copy_framebuffer`), first with XRGB8888
    //    (writes opaque pixels into scratch), then with ARGB8888 containing
    //    `alpha = 0x00` and `0x80` to verify `GL_BLEND` is disabled and stale
    //    scratch pixels never bleed through.
    let offscreen_xrgb = readback_gles_texture(
        &mut renderer,
        &mut scratch,
        &tex_frame1,
        Some(Fourcc::Abgr8888),
        DmabufReadRect::full(w, h),
        BufferFormat::Xrgb8888,
    )
    .unwrap();
    let mut expected_xrgb = src_bgra.clone();
    force_opaque_alpha_in_place(&mut expected_xrgb);
    assert_eq!(
        offscreen_xrgb, expected_xrgb,
        "offscreen XRGB8888 readback must enforce 0xFF alpha"
    );

    let offscreen_argb = readback_gles_texture(
        &mut renderer,
        &mut scratch,
        &tex_frame1,
        Some(Fourcc::Abgr8888),
        DmabufReadRect::full(w, h),
        BufferFormat::Argb8888,
    )
    .unwrap();
    assert_eq!(
        offscreen_argb, src_bgra,
        "offscreen ARGB8888 readback over reused renderbuffer must preserve exact translucent/transparent pixels"
    );

    // 3. Damage-cropped sub-rect readback (5x3 at (4, 2)) spliced into
    //    `DmabufCpuBacking` via both offscreen render path and fast path.
    let meta = BufferMetadata {
        width: w,
        height: h,
        stride: w * 4,
        format: BufferFormat::Argb8888,
    };
    let mut backing = DmabufCpuBacking::new_full(meta, offscreen_argb).unwrap();

    let mut frame2_bgra = src_bgra.clone();
    let damage_rect = Rectangle::new(4, 2, 5, 3);
    for y in 2..5 {
        for x in 4..9 {
            let idx = ((y * w + x) * 4) as usize;
            frame2_bgra[idx] = 0xFE - (x as u8);
            frame2_bgra[idx + 1] = 0x10 + (y as u8) * 20;
            frame2_bgra[idx + 2] = 0x77;
            frame2_bgra[idx + 3] = 0xC0;
        }
    }
    let tex_frame2 = renderer
        .import_memory(&frame2_bgra, Fourcc::Argb8888, (w, h).into(), false)
        .unwrap();

    let planned = plan_dmabuf_read_rect(w, h, Some(&[damage_rect]), backing.matches(meta));
    assert_eq!(
        planned,
        DmabufReadRect {
            x: 4,
            y: 2,
            w: 5,
            h: 3,
        }
    );

    let cropped_pixels = readback_gles_texture(
        &mut renderer,
        &mut scratch,
        &tex_frame2,
        Some(Fourcc::Abgr8888),
        planned,
        BufferFormat::Argb8888,
    )
    .unwrap();
    backing
        .apply_readback(meta, planned, &cropped_pixels, None)
        .unwrap();
    assert_eq!(
        backing.pixels(),
        frame2_bgra.as_slice(),
        "damage-cropped offscreen readback spliced into DmabufCpuBacking must match full frame 2 pixel-for-pixel"
    );

    // Also verify fast-path damage-cropped `copy_texture` readback on the same rect.
    let mut backing_fast = DmabufCpuBacking::new_full(meta, src_bgra).unwrap();
    let cropped_fast = readback_gles_texture(
        &mut renderer,
        &mut scratch,
        &tex_frame2,
        Some(Fourcc::Argb8888),
        planned,
        BufferFormat::Argb8888,
    )
    .unwrap();
    backing_fast
        .apply_readback(meta, planned, &cropped_fast, None)
        .unwrap();
    assert_eq!(
        backing_fast.pixels(),
        frame2_bgra.as_slice(),
        "damage-cropped fast-path copy_texture readback must match full frame 2 pixel-for-pixel"
    );

    renderer.cleanup_texture_cache().unwrap();
}

#[cfg(feature = "dmabuf")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_dmabuf_readback_done_encodes_releases_buffer_and_handles_unmap() {
    let mut event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let (mut serializer, sock_guard) = new_test_server_serializer("readback_done");
    let server_reader = serializer.reader().unwrap();
    let mut server = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    // Connect an in-process wprsc serializer peer so `WprsServerState` is
    // connected and emits real `SurfaceRequestPayload::Commit` + `RawBuffer`
    // messages through the shared `encode_and_send_cpu_buffer` path.
    let mut client_serializer: Serializer<Event, Request> =
        Serializer::new_client(&sock_guard.0).unwrap();
    let client_reader = client_serializer.reader().unwrap();

    let mut connected_conn_id = None;
    let connect_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < connect_deadline {
        while let Ok((conn_id, msg)) = server_reader.try_recv() {
            if matches!(msg, RecvType::Connected(_)) {
                connected_conn_id = Some(conn_id);
            }
            server.handle_event(conn_id, msg);
        }
        if connected_conn_id.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        connected_conn_id.is_some(),
        "test wprsc serializer must connect to wprsd"
    );

    // Advertise dmabuf global so the Wayland client creates a real dmabuf WlBuffer.
    let format_set = FormatSet::from_iter([Format {
        code: Fourcc::Argb8888,
        modifier: Modifier::Linear,
    }]);
    let feedback = DmabufFeedbackBuilder::new(0, format_set.clone())
        .build()
        .unwrap();
    let _global = server
        .dmabuf_state
        .create_global_with_default_feedback::<WprsServerState>(&display.handle(), &feedback);
    server.dmabuf_supported_formats = format_set;

    let (conn, mut queue, mut client_state) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let compositor = client_state.compositor.clone().unwrap();
    let dmabuf_global = client_state.dmabuf.clone().unwrap();

    let wl_surface = compositor.create_surface(&qh, ());
    let tmp_path =
        std::env::temp_dir().join(format!("wprs_dmabuf_done_test_{}.bin", std::process::id()));
    let mut tmp = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&tmp_path)
        .unwrap();
    tmp.write_all(&[0x33u8; 64]).unwrap();
    let _ = fs::remove_file(&tmp_path);

    let params = dmabuf_global.create_params(&qh, ());
    params.add(tmp.as_fd(), 0, 0, 16, 0, 0);
    params.create(
        4,
        4,
        Fourcc::Argb8888 as u32,
        zwp_linux_buffer_params_v1::Flags::empty(),
    );
    wl_surface.commit();
    conn.flush().unwrap();

    for _ in 0..8 {
        display.dispatch_clients(&mut server).unwrap();
        display.flush_clients().unwrap();
        let _ = queue.dispatch_pending(&mut client_state);
        if let Some(guard) = conn.prepare_read() {
            let _ = guard.read();
        }
        let _ = queue.dispatch_pending(&mut client_state);
        conn.flush().unwrap();
        if client_state.created_buffer.is_some() && !server.object_map.is_empty() {
            break;
        }
    }
    let client_buf = client_state
        .created_buffer
        .clone()
        .expect("dmabuf wl_buffer must be created");
    let (&surface_id, _) = server.object_map.iter().next().unwrap();
    let (_, _, server_surface) = server
        .object_client_surface_from_id(&surface_id)
        .ok()
        .unwrap();

    // Attach dmabuf on the Wayland client so the server sees the real server
    // `WlBuffer` resource inside `SurfaceAttributes`, then simulate an in-flight
    // readback job completion.
    wl_surface.attach(Some(&client_buf), 0, 0);
    wl_surface.commit();
    conn.flush().unwrap();
    // Disconnect briefly while attaching so `commit_impl` stores `pending_dmabuf`
    // without requiring a hardware `/dev/dri/renderD*` worker thread!
    server.handle_event(connected_conn_id.unwrap(), RecvType::Disconnected);
    display.dispatch_clients(&mut server).unwrap();
    display.flush_clients().unwrap();

    // Reconnect session and extract the pending dmabuf commit to simulate
    // worker-thread readback completion.
    let re_conn = connected_conn_id.unwrap() + 1;
    let _ = server.serializer.activate_connection(re_conn);
    // Use the live active connection by re-connecting a fresh client serializer.
    drop(client_reader);
    drop(client_serializer);
    let mut client_serializer2: Serializer<Event, Request> =
        Serializer::new_client(&sock_guard.0).unwrap();
    let client_reader2 = client_serializer2.reader().unwrap();
    let mut conn2 = None;
    let reconnect_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < reconnect_deadline {
        while let Ok((cid, msg)) = server_reader.try_recv() {
            if matches!(msg, RecvType::Connected(_)) {
                conn2 = Some(cid);
                // Reconnect without triggering `sync_surface_data` hardware dispatch:
                // verify `pending_dmabuf` was stored from the disconnected commit.
                let pending = compositor::with_states(&server_surface, |surface_data| {
                    let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
                    let mut tracked = locked.0.lock().unwrap();
                    assert!(tracked.dmabuf.pending_dmabuf.is_some());
                    let pending = tracked.dmabuf.pending_dmabuf.take().unwrap();
                    let generation = tracked.dmabuf.generation;
                    tracked.dmabuf.readback_in_flight = Some(1);
                    (pending, generation)
                });
                server.handle_event(cid, msg);
                let (pending, generation) = pending;
                server.in_flight_dmabuf_readbacks.insert(
                    1,
                    InFlightDmabufReadback {
                        surface_id,
                        _release: Some(pending.release),
                        #[cfg(feature = "vulkan")]
                        weak_dmabuf: None,
                        #[cfg(feature = "vulkan")]
                        nv12_color: None,
                        #[cfg(feature = "vulkan")]
                        idle_video_refresh_finish: false,
                    },
                );
                let pixels_frame1: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(3)).collect();
                server.on_dmabuf_readback_done(DmabufReadbackDone {
                    job_id: 1,
                    surface_id,
                    generation,
                    metadata: pending.metadata,
                    payload: Ok(DmabufReadbackPayload::GlesRect {
                        rect: DmabufReadRect::full(4, 4),
                        pixels: pixels_frame1.clone(),
                    }),
                });
                server.drain_pending_encode(&mut event_loop);

                // Verify `cpu_backing` matches `pixels_frame1` and `wl_buffer.release()` fired.
                compositor::with_states(&server_surface, |surface_data| {
                    let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
                    let tracked = locked.0.lock().unwrap();
                    assert_eq!(
                        tracked.dmabuf.cpu_backing.as_ref().unwrap().pixels(),
                        pixels_frame1.as_slice()
                    );
                });
            }
        }
        if conn2.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(conn2.is_some());

    // Flush Wayland events and confirm `wl_buffer.release()` arrived at the client!
    for _ in 0..4 {
        display.flush_clients().unwrap();
        let _ = queue.dispatch_pending(&mut client_state);
        if let Some(guard) = conn.prepare_read() {
            let _ = guard.read();
        }
        let _ = queue.dispatch_pending(&mut client_state);
        if client_state.buffer_released_count > 0 {
            break;
        }
    }
    assert_eq!(
        client_state.buffer_released_count, 1,
        "wl_buffer.release() must fire immediately on on_dmabuf_readback_done"
    );

    // Verify `wprsc` received `SurfaceRequestPayload::Commit` with 4x4 buffer
    // (either `LocalShm` on same-kernel Unix sockets or `New`).
    let mut saw_frame1_commit = false;
    let frame1_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < frame1_deadline {
        while let Ok((_, req)) = client_reader2.try_recv() {
            if let RecvType::Object(Request::Surface(surf_req)) = req
                && let SurfaceRequestPayload::Commit(st) = surf_req.payload
                && (matches!(
                    st.buffer,
                    Some(BufferAssignment::New(m)) if m.width == 4 && m.height == 4
                ) || matches!(
                    st.buffer,
                    Some(BufferAssignment::LocalShm(r))
                        if r.metadata.width == 4 && r.metadata.height == 4
                ))
            {
                saw_frame1_commit = true;
            }
        }
        if saw_frame1_commit {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        saw_frame1_commit,
        "wprsc must receive SurfaceRequestPayload::Commit with 4x4 buffer from dmabuf CPU backing"
    );

    // Frame 2: disable `local_shm` to exercise the `speshka` (`ShadowBuffer` +
    // `RawBuffer`) path with a damage-cropped readback completion.
    server.session_mut().local_shm = None;
    let (generation, meta) = compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.dmabuf.readback_in_flight = Some(2);
        tracked
            .pending_damage
            .merge(vec![Rectangle::new(1, 1, 2, 2)]);
        (
            tracked.dmabuf.generation,
            tracked.dmabuf.cpu_backing.as_ref().unwrap().metadata(),
        )
    });
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 2,
        surface_id,
        generation,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::GlesRect {
            rect: DmabufReadRect {
                x: 1,
                y: 1,
                w: 2,
                h: 2,
            },
            pixels: vec![0xEEu8; 16],
        }),
    });
    server.drain_pending_encode(&mut event_loop);

    let mut saw_speshka_commit = false;
    let mut saw_raw_buffer = false;
    let frame2_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < frame2_deadline {
        while let Ok((_, req)) = client_reader2.try_recv() {
            match req {
                RecvType::Object(Request::Surface(surf_req)) => {
                    if let SurfaceRequestPayload::Commit(st) = surf_req.payload
                        && matches!(
                            st.buffer,
                            Some(BufferAssignment::New(m)) if m.width == 4 && m.height == 4
                        )
                    {
                        saw_speshka_commit = true;
                    }
                },
                RecvType::RawBuffer(_) => {
                    saw_raw_buffer = true;
                },
                _ => {},
            }
        }
        if saw_speshka_commit && saw_raw_buffer {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        saw_speshka_commit && saw_raw_buffer,
        "wprsc must receive speshka Commit + RawBuffer from damage-cropped dmabuf readback"
    );

    // Frame 3 (`vulkan` feature): clean Vulkan diff (`VulkanFrameOutcome::Unchanged`)
    // emits zero wire frames and runs zero CPU encoding while clearing `readback_in_flight`.
    #[cfg(feature = "vulkan")]
    {
        while client_reader2.try_recv().is_ok() {}
        compositor::with_states(&server_surface, |surface_data| {
            let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
            let mut tracked = locked.0.lock().unwrap();
            tracked.dmabuf.readback_in_flight = Some(3);
            assert!(!tracked.dirty);
            assert!(tracked.pending_damage.is_none());
        });
        server.on_dmabuf_readback_done(DmabufReadbackDone {
            job_id: 3,
            surface_id,
            generation,
            metadata: meta,
            payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Unchanged)),
        });
        server.drain_pending_encode(&mut event_loop);
        std::thread::sleep(Duration::from_millis(15));
        assert!(
            client_reader2.try_recv().is_err(),
            "VulkanFrameOutcome::Unchanged on an already-committed clean surface must emit zero wire frames"
        );
        compositor::with_states(&server_surface, |surface_data| {
            let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
            let tracked = locked.0.lock().unwrap();
            assert!(tracked.dmabuf.readback_in_flight.is_none());
        });
    }

    // Unmap (`attach(None)`) clears `DmabufCpuBacking` and bumps generation.
    wl_surface.attach(None, 0, 0);
    wl_surface.commit();
    conn.flush().unwrap();
    display.dispatch_clients(&mut server).unwrap();
    compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let tracked = locked.0.lock().unwrap();
        assert!(tracked.dmabuf.cpu_backing.is_none());
    });
}

#[test]
fn test_cm1_f12_gles_dmabuf_format_allowlist() {
    let allowed = [
        Fourcc::Argb8888,
        Fourcc::Xrgb8888,
        Fourcc::Abgr8888,
        Fourcc::Xbgr8888,
        Fourcc::Argb2101010,
        Fourcc::Xrgb2101010,
        Fourcc::Abgr2101010,
        Fourcc::Xbgr2101010,
    ];
    let disallowed = [
        Fourcc::Abgr16161616f,
        Fourcc::Xbgr16161616f,
        Fourcc::P010,
        Fourcc::Nv12,
        Fourcc::R8,
        Fourcc::Rg88,
        Fourcc::Yuyv,
    ];
    for code in allowed {
        assert!(
            is_gles_dmabuf_format_allowed(code),
            "expected {code:?} to be allowed in Phase 1 GLES allowlist"
        );
    }
    for code in disallowed {
        assert!(
            !is_gles_dmabuf_format_allowed(code),
            "expected {code:?} to be excluded from Phase 1 GLES allowlist"
        );
    }

    #[cfg(feature = "dmabuf")]
    {
        let mut raw = Vec::new();
        for code in allowed.into_iter().chain(disallowed) {
            raw.push(Format {
                code,
                modifier: Modifier::Linear,
            });
        }
        let filtered = filter_gles_dmabuf_formats(&FormatSet::from_iter(raw));
        let filtered_codes: Vec<Fourcc> = filtered.iter().map(|f| f.code).collect();
        for code in allowed {
            assert!(
                filtered_codes.contains(&code),
                "filtered FormatSet must retain {code:?}"
            );
        }
        for code in disallowed {
            assert!(
                !filtered_codes.contains(&code),
                "filtered FormatSet must exclude {code:?}"
            );
        }
    }
}

#[test]
fn test_cm5_fp16_gles_exclusion_vs_vulkan_inclusion_and_hdr_mode_resolution() {
    use wprs_protocol::serialization::wayland::ColorLuminances;
    use wprs_protocol::serialization::wayland::ColorPrimariesNamed;
    use wprs_protocol::serialization::wayland::ColorPrimariesSpec;
    use wprs_protocol::serialization::wayland::ColorRenderIntent;
    use wprs_protocol::serialization::wayland::ColorTransferFunctionNamed;
    use wprs_protocol::serialization::wayland::ColorTransferFunctionSpec;
    use wprs_protocol::serialization::wayland::HdrToneMapMode;
    use wprs_protocol::serialization::wayland::ParametricImageDescription;
    use wprs_protocol::serialization::wayland::SurfaceColorDescription;

    // `59.1.A`: GLES-only hosts MUST exclude FP16 even after `CM5`.
    assert!(is_fp16_rgb_fourcc(Fourcc::Abgr16161616f));
    assert!(is_fp16_rgb_fourcc(Fourcc::Xbgr16161616f));
    assert!(!is_gles_dmabuf_format_allowed(Fourcc::Abgr16161616f));
    assert!(!is_gles_dmabuf_format_allowed(Fourcc::Xbgr16161616f));

    // Untagged FP16 defaults to linear scRGB (80 nits SDR white) so apps using
    // FP16 surfaces without `wp_color_management_v1` still tone-map cleanly.
    assert_eq!(
        resolve_dmabuf_hdr_tone_map_mode(None, Fourcc::Abgr16161616f),
        HdrToneMapMode::LinearScRgb { sdr_white_nits: 80 }
    );
    // Untagged 8-bit / 10-bit stays SDR.
    assert_eq!(
        resolve_dmabuf_hdr_tone_map_mode(None, Fourcc::Argb8888),
        HdrToneMapMode::Sdr
    );
    assert_eq!(
        resolve_dmabuf_hdr_tone_map_mode(None, Fourcc::Abgr2101010),
        HdrToneMapMode::Sdr
    );

    // Explicit `windows_scrgb`, `windows_bt2100`, and parametric PQ/ExtLinear.
    let scrgb = SurfaceColorDescription {
        image_description: ParametricImageDescription::WindowsScRgb,
        render_intent: ColorRenderIntent::Perceptual,
    };
    assert_eq!(
        resolve_dmabuf_hdr_tone_map_mode(Some(&scrgb), Fourcc::Abgr16161616f),
        HdrToneMapMode::LinearScRgb { sdr_white_nits: 80 }
    );
    let bt2100 = SurfaceColorDescription {
        image_description: ParametricImageDescription::WindowsBt2100,
        render_intent: ColorRenderIntent::Perceptual,
    };
    assert_eq!(
        resolve_dmabuf_hdr_tone_map_mode(Some(&bt2100), Fourcc::Abgr2101010),
        HdrToneMapMode::PqBt2020 {
            sdr_white_nits: 203
        }
    );
    let custom_pq = SurfaceColorDescription {
        image_description: ParametricImageDescription::Parametric {
            primaries: ColorPrimariesSpec::Named(ColorPrimariesNamed::Bt2020),
            transfer_function: ColorTransferFunctionSpec::Named(
                ColorTransferFunctionNamed::St2084Pq,
            ),
            luminances: Some(ColorLuminances {
                min_lum: 50,
                max_lum: 1000,
                reference_lum: 250,
            }),
            mastering_primaries: None,
            mastering_luminance: None,
            max_cll: None,
            max_fall: None,
        },
        render_intent: ColorRenderIntent::Perceptual,
    };
    assert_eq!(
        resolve_dmabuf_hdr_tone_map_mode(Some(&custom_pq), Fourcc::Abgr2101010),
        HdrToneMapMode::PqBt2020 {
            sdr_white_nits: 250
        }
    );
    // Display-P3 SDR stays `HdrToneMapMode::Sdr` (no HDR tone compression!).
    let p3 = SurfaceColorDescription {
        image_description: ParametricImageDescription::display_p3_sdr(),
        render_intent: ColorRenderIntent::Relative,
    };
    assert_eq!(
        resolve_dmabuf_hdr_tone_map_mode(Some(&p3), Fourcc::Argb8888),
        HdrToneMapMode::Sdr
    );
}

#[test]
fn test_k4_readback_buffer_recycler_and_in_place_backing_reuse() {
    let recycler = ReadbackBufferRecycler::new();
    let t0 = Instant::now();
    assert_eq!(recycler.cached_capacity(), 0);
    assert_eq!(recycler.take().capacity(), 0);

    // Zero-capacity Vec is ignored on put.
    recycler.put(Vec::new(), t0);
    assert_eq!(recycler.cached_capacity(), 0);

    // Capacity is preserved across take/put and len is cleared.
    let mut buf = Vec::with_capacity(1024);
    buf.extend_from_slice(&[0xAAu8; 64]);
    let orig_ptr = buf.as_ptr();
    recycler.put(buf, t0);
    assert!(recycler.cached_capacity() >= 1024);

    let mut reused = recycler.take();
    assert!(reused.is_empty());
    assert!(reused.capacity() >= 1024);
    assert_eq!(reused.as_ptr(), orig_ptr);

    // `copy_and_convert_gles_pixels_into` reuses allocation on same/smaller frames.
    let src_small = [0x10u8, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x00];
    copy_and_convert_gles_pixels_into(&src_small, true, BufferFormat::Argb8888, &mut reused);
    assert_eq!(reused.as_ptr(), orig_ptr);
    assert_eq!(
        reused.as_slice(),
        &[0x30, 0x20, 0x10, 0x40, 0x70, 0x60, 0x50, 0x00]
    );
    copy_and_convert_gles_pixels_into(&src_small, true, BufferFormat::Xrgb8888, &mut reused);
    assert_eq!(reused.as_ptr(), orig_ptr);
    assert_eq!(
        reused.as_slice(),
        &[0x30, 0x20, 0x10, 0xFF, 0x70, 0x60, 0x50, 0xFF]
    );

    // Put back and verify idle timeout and clear behavior.
    recycler.put(reused, t0);
    assert!(!recycler.drop_if_idle(t0 + Duration::from_secs(5), Duration::from_secs(30)));
    assert!(recycler.cached_capacity() >= 1024);
    assert!(recycler.drop_if_idle(t0 + Duration::from_secs(30), Duration::from_secs(30)));
    assert_eq!(recycler.cached_capacity(), 0);

    recycler.put(Vec::with_capacity(256), t0);
    assert!(recycler.clear());
    assert!(!recycler.clear());

    // Steady-state full-frame `DmabufCpuBacking::apply_readback` overwrites in place
    // without reallocating or freeing the backing allocation.
    let meta = BufferMetadata {
        width: 8,
        height: 4,
        stride: 32,
        format: BufferFormat::Argb8888,
    };
    let mut backing = DmabufCpuBacking::new_full(meta, vec![0x11u8; 128]).unwrap();
    let backing_ptr = backing.pixels().as_ptr();
    let frame2 = vec![0x22u8; 128];
    backing
        .apply_readback(meta, DmabufReadRect::full(8, 4), &frame2, None)
        .unwrap();
    assert_eq!(
        backing.pixels().as_ptr(),
        backing_ptr,
        "matching-size full readback must reuse backing allocation in place"
    );
    assert_eq!(backing.pixels(), frame2.as_slice());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_k3_dmabuf_cpu_backing_dormant_compression_and_transparent_decompress() {
    // 512x512 BGRA = 1,048,576 bytes (== MIN_DORMANT_COMPRESS_BYTES).
    let (w, h) = (512i32, 512i32);
    let meta = BufferMetadata {
        width: w,
        height: h,
        stride: w * 4,
        format: BufferFormat::Argb8888,
    };
    let mut raw = vec![0u8; (w * h * 4) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * w as usize + x) * 4;
            raw[idx] = (x / 16) as u8;
            raw[idx + 1] = (y / 16) as u8;
            raw[idx + 2] = 0x40;
            raw[idx + 3] = 0xFF;
        }
    }
    let mut compressor = ShardingCompressor::new(NonZeroUsize::MIN, 1).unwrap();
    let mut backing = DmabufCpuBacking::new_full(meta, raw.clone()).unwrap();
    assert!(backing.is_dormant_compressible());
    assert!(backing.compress_dormant(&mut compressor));
    assert!(backing.is_compressed());
    let compressed_len = backing.compressed_bytes().unwrap();
    assert!(
        compressed_len * 10 < raw.len(),
        "expected >10x dormant compression on uniform desktop pattern (got {compressed_len} vs {})",
        raw.len()
    );

    // Partial readback splice lazily decompresses and preserves pixel-exact parity.
    let patch_rect = DmabufReadRect {
        x: 4,
        y: 8,
        w: 3,
        h: 2,
    };
    let patch: Vec<u8> = (0..(3 * 2 * 4) as u8)
        .map(|i| 0xA0u8.wrapping_add(i))
        .collect();
    backing
        .apply_readback(meta, patch_rect, &patch, Some(&mut compressor))
        .unwrap();
    assert!(!backing.is_compressed());
    let mut expected = raw;
    let stride = (w * 4) as usize;
    for row in 0..2usize {
        let dst_off = (8 + row) * stride + 4 * 4;
        let src_off = row * 3 * 4;
        expected[dst_off..dst_off + 12].copy_from_slice(&patch[src_off..src_off + 12]);
    }
    assert_eq!(backing.pixels(), expected.as_slice());

    // Verify detached `WprsServerState::compress_dormant_shadows` compresses
    // dormant `DmabufCpuBacking` even when `self.session.is_none()`.
    #[cfg(feature = "dmabuf")]
    {
        let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
        let mut display: Display<WprsServerState> = Display::new().unwrap();
        let (serializer, _sock_guard) = new_test_server_serializer("k3_detached");
        let mut server = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();
        let (conn, mut queue, mut client_state) =
            collect_advertised_globals(&mut display, &mut server);
        let qh = queue.handle();
        let compositor = client_state.compositor.clone().unwrap();
        let wl_surface = compositor.create_surface(&qh, ());
        wl_surface.commit();
        conn.flush().unwrap();
        for _ in 0..4 {
            display.dispatch_clients(&mut server).unwrap();
            let _ = queue.dispatch_pending(&mut client_state);
            if !server.object_map.is_empty() {
                break;
            }
        }
        let (&surface_id, _) = server.object_map.iter().next().unwrap();
        let (_, _, server_surface) = server
            .object_client_surface_from_id(&surface_id)
            .ok()
            .unwrap();
        let stale_ts = Instant::now()
            - wprs_protocol::constants::DORMANT_SHADOW_IDLE_TIMEOUT
            - Duration::from_secs(1);
        compositor::with_states(&server_surface, |surface_data| {
            let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
            let mut tracked = locked.0.lock().unwrap();
            let mut b = DmabufCpuBacking::new_full(meta, expected.clone()).unwrap();
            b.set_last_active(stale_ts);
            tracked.dmabuf.cpu_backing = Some(b);
        });
        assert!(!server.is_connected());
        let compressed_count = server.compress_dormant_shadows(Instant::now());
        assert_eq!(compressed_count, 1);
        compositor::with_states(&server_surface, |surface_data| {
            let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
            let mut tracked = locked.0.lock().unwrap();
            let b = tracked.dmabuf.cpu_backing.as_mut().unwrap();
            assert!(b.is_compressed());
            assert_eq!(b.ensure_raw(&mut compressor), expected.as_slice());
        });
    }
}

#[test]
fn test_d3_init_from_candidates_advances_past_failed_egl_node() {
    let mut probed = Vec::new();
    let chosen = init_from_candidates(
        vec!["renderD128", "renderD129", "renderD130"],
        |c| (*c).to_string(),
        |candidate| {
            probed.push(candidate);
            if candidate == "renderD128" {
                bail!("EGLDisplay::new failed on headless compute card");
            }
            Ok(format!("ok:{candidate}"))
        },
    )
    .unwrap();
    assert_eq!(chosen, "ok:renderD129");
    assert_eq!(probed, vec!["renderD128", "renderD129"]);

    let err = init_from_candidates::<_, (), _>(
        vec!["renderD128", "renderD129"],
        |c| (*c).to_string(),
        |candidate| bail!("failed on {candidate}"),
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("renderD129"));

    let empty_err = init_from_candidates(Vec::<&str>::new(), |c| (*c).to_string(), Ok).unwrap_err();
    assert!(format!("{empty_err:#}").contains("candidates"));
}

#[cfg(feature = "dmabuf")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_f2_wait_fd_readable_immediate_delayed_and_timeout() {
    // Already-readable fd returns immediately.
    let (r_now, w_now) = pipe().unwrap();
    File::from(w_now).write_all(&[1u8]).unwrap();
    wait_fd_readable(r_now.as_fd(), Duration::from_millis(50)).unwrap();

    // Delayed signal from another thread completes cleanly before timeout.
    let (r_delay, w_delay) = pipe().unwrap();
    let handle = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(15));
        let _ = File::from(w_delay).write_all(&[1u8]);
    });
    wait_fd_readable(r_delay.as_fd(), Duration::from_millis(300)).unwrap();
    handle.join().unwrap();

    // Unsignaled fd times out cleanly without hanging.
    let (r_timeout, _w_timeout) = pipe().unwrap();
    let err = wait_fd_readable(r_timeout.as_fd(), Duration::from_millis(25)).unwrap_err();
    assert!(
        format!("{err:#}").contains("Timed out"),
        "expected timeout error, got: {err:#}"
    );
}

#[test]
fn test_f4_dmabuf_fence_blocker_tracker_caps_and_cleanup() {
    let mut tracker = DmabufFenceBlockerTracker::<u32>::with_limits(2, 3);
    let c1 = ClientId(1);
    let c2 = ClientId(2);
    let c3 = ClientId(3);
    let s1 = WlSurfaceId(10);
    let s2 = WlSurfaceId(20);

    assert!(tracker.can_register(c1));
    let b1 = tracker.reserve_id();
    tracker.insert_reserved(b1, c1, s1, 100);
    let b2 = tracker.reserve_id();
    tracker.insert_reserved(b2, c1, s1, 101);

    // Client 1 reached per-client cap (2), while Client 2 can still register 1.
    assert!(!tracker.can_register(c1));
    assert!(tracker.can_register(c2));
    let b3 = tracker.reserve_id();
    tracker.insert_reserved(b3, c2, s2, 200);

    // Global cap (3) now blocks every client.
    assert!(!tracker.can_register(c2));
    assert!(!tracker.can_register(c3));
    assert_eq!(tracker.total_pending(), 3);
    assert_eq!(tracker.client_pending(c1), 2);
    assert_eq!(tracker.client_pending(c2), 1);

    // Completing one blocker frees a slot.
    assert_eq!(tracker.complete(b1), Some(100));
    assert_eq!(tracker.complete(b1), None);
    assert_eq!(tracker.total_pending(), 2);
    assert_eq!(tracker.client_pending(c1), 1);
    assert!(tracker.can_register(c1));

    // Surface destruction drains all remaining blockers on `s1`.
    let removed = tracker.take_for_surface(s1);
    assert_eq!(removed, vec![101]);
    assert_eq!(tracker.client_pending(c1), 0);
    assert_eq!(tracker.total_pending(), 1);
    assert!(tracker.take_for_surface(s1).is_empty());

    // Surface destruction on `s2` drains client 2's blocker too.
    assert_eq!(tracker.take_for_surface(s2), vec![200]);
    assert_eq!(tracker.total_pending(), 0);
}

#[cfg(feature = "dmabuf")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_f4_unsubmitted_sync_blocker_unregistered_on_surface_destroy() {
    let mut event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let (serializer, _sock_guard) = new_test_server_serializer("f4_destroy");
    let mut server = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let (conn, mut queue, mut client_state) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let compositor = client_state.compositor.clone().unwrap();
    let wl_surface = compositor.create_surface(&qh, ());
    wl_surface.commit();
    conn.flush().unwrap();
    for _ in 0..4 {
        display.dispatch_clients(&mut server).unwrap();
        let _ = queue.dispatch_pending(&mut client_state);
        if !server.object_map.is_empty() {
            break;
        }
    }
    let (&surface_id, _) = server.object_map.iter().next().unwrap();
    let (_, client, _) = server
        .object_client_surface_from_id(&surface_id)
        .ok()
        .unwrap();
    let client_id = ClientId::from_client(&client);

    // Register an unsignaled `SyncFileSource` blocker in `server.dmabuf_fence_blockers`
    // (simulating an unsubmitted syncobj acquire point), then destroy `wl_surface`
    // and verify the `calloop` registration is removed without firing.
    let (r_fd, _w_fd) = pipe().unwrap();
    let (_blocker, source) = SyncFileSource::from_unsignaled(vec![r_fd]).unwrap();
    let blocker_id = server.dmabuf_fence_blockers.reserve_id();
    let token = event_loop
        .handle()
        .insert_source(source, move |(), (), data| {
            data.dmabuf_fence_blockers.complete(blocker_id);
            Ok(())
        })
        .unwrap();
    server
        .dmabuf_fence_blockers
        .insert_reserved(blocker_id, client_id, surface_id, token);
    assert_eq!(server.dmabuf_fence_blockers.total_pending(), 1);

    wl_surface.destroy();
    conn.flush().unwrap();
    for _ in 0..4 {
        display.dispatch_clients(&mut server).unwrap();
        event_loop
            .dispatch(Some(Duration::from_millis(5)), &mut server)
            .unwrap();
        if server.dmabuf_fence_blockers.total_pending() == 0 {
            break;
        }
    }
    assert_eq!(
        server.dmabuf_fence_blockers.total_pending(),
        0,
        "destroying a surface must unregister and drop all pending fence blockers"
    );
}

#[cfg(feature = "dmabuf")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_r1_paused_dmabuf_readback_done_completes_initial_sync() {
    use wprs_protocol::serialization::SendType;

    let mut event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let (serializer, _sock_guard) = new_test_server_serializer("r1_paused_dmabuf");
    let mut server = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let (conn_id, rx) = server.serializer.connect_test_client();
    server.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));

    // Drain any initial messages from connect before setting up our deferred
    // initial-sync dmabuf readback.
    while rx.try_recv().is_ok() {}

    let (conn, mut queue, mut client_state) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let compositor = client_state.compositor.clone().unwrap();
    let wl_surface = compositor.create_surface(&qh, ());
    wl_surface.commit();
    conn.flush().unwrap();
    for _ in 0..4 {
        display.dispatch_clients(&mut server).unwrap();
        let _ = queue.dispatch_pending(&mut client_state);
        if !server.object_map.is_empty() {
            break;
        }
    }
    let (&surface_id, _) = server.object_map.iter().next().unwrap();
    let (_, _, server_surface) = server
        .object_client_surface_from_id(&surface_id)
        .ok()
        .unwrap();
    let meta = BufferMetadata {
        width: 4,
        height: 4,
        stride: 16,
        format: BufferFormat::Argb8888,
    };
    let generation = compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.has_committed = true;
        tracked.state.buffer = Some(BufferAssignment::New(meta));
        tracked.dmabuf.readback_in_flight = Some(42);
        tracked.dmabuf.generation
    });

    // Simulate `sync_surface_tree` deferring `surface_id` for initial sync and
    // then `surface_id` becoming paused before `on_dmabuf_readback_done` runs.
    {
        let session = server.session_mut();
        session.record_initial_sync_deferred(surface_id);
        session.finish_initial_sync_building();
        session.surfaces.entry(surface_id).or_default().paused = true;
    }

    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 42,
        surface_id,
        generation,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::GlesRect {
            rect: DmabufReadRect::full(4, 4),
            pixels: vec![0x5Au8; 64],
        }),
    });
    let _ = event_loop.dispatch(Some(Duration::from_millis(1)), &mut server);

    compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let tracked = locked.0.lock().unwrap();
        assert!(
            tracked.dirty,
            "paused dmabuf surface must stay dirty for resume flush"
        );
    });

    let mut saw_bufferless_commit = false;
    let mut saw_initial_sync_complete = false;
    while let Ok(req) = rx.try_recv() {
        match req {
            SendType::Object(Request::Surface(surf_req))
                if surf_req.surface.surface == surface_id =>
            {
                if let SurfaceRequestPayload::Commit(st) = surf_req.payload
                    && st.buffer.is_none()
                {
                    saw_bufferless_commit = true;
                }
            },
            SendType::Object(Request::InitialSyncComplete) => {
                saw_initial_sync_complete = true;
            },
            _ => {},
        }
    }
    assert!(
        saw_bufferless_commit,
        "paused dmabuf readback completion during initial sync must emit bufferless metadata Commit"
    );
    assert!(
        saw_initial_sync_complete,
        "paused dmabuf readback completion during initial sync must emit Request::InitialSyncComplete"
    );
}

fn pump_wayland_client(
    display: &mut Display<WprsServerState>,
    server: &mut WprsServerState,
    conn: &Connection,
    queue: &mut wayland_client::EventQueue<RegistryGlobals>,
    client_state: &mut RegistryGlobals,
) -> Option<ProtocolError> {
    let _ = conn.flush();
    for _ in 0..6 {
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
        if let Err(wayland_client::DispatchError::Backend(WaylandError::Protocol(proto_err))) =
            queue.dispatch_pending(client_state)
        {
            return Some(proto_err);
        }
        if let Some(guard) = conn.prepare_read()
            && let Err(WaylandError::Protocol(proto_err)) = guard.read()
        {
            return Some(proto_err);
        }
        if let Err(wayland_client::DispatchError::Backend(WaylandError::Protocol(proto_err))) =
            queue.dispatch_pending(client_state)
        {
            return Some(proto_err);
        }
        if let Some(proto_err) = conn.protocol_error() {
            return Some(proto_err);
        }
        let _ = conn.flush();
    }
    conn.protocol_error()
}

fn make_temp_backing_file(tag: &str, bytes: &[u8]) -> File {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "wprs_dmabuf_unit_{}_{}_{}.bin",
        tag,
        std::process::id(),
        seq
    ));
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    file.write_all(bytes).unwrap();
    let _ = fs::remove_file(&path);
    file
}

fn create_test_dmabuf_buffer(
    display: &mut Display<WprsServerState>,
    server: &mut WprsServerState,
    conn: &Connection,
    queue: &mut wayland_client::EventQueue<RegistryGlobals>,
    client_state: &mut RegistryGlobals,
    file: &File,
) -> ClientWlBuffer {
    let qh = queue.handle();
    let dmabuf = client_state.dmabuf.clone().unwrap();
    let params = dmabuf.create_params(&qh, ());
    params.add(file.as_fd(), 0, 0, 16, 0, 0);
    params.create(
        4,
        4,
        Fourcc::Argb8888 as u32,
        zwp_linux_buffer_params_v1::Flags::empty(),
    );
    client_state.created_buffer = None;
    let err = pump_wayland_client(display, server, conn, queue, client_state);
    assert!(err.is_none(), "unexpected protocol error: {err:?}");
    client_state
        .created_buffer
        .take()
        .expect("dmabuf params.create must emit Created")
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_wprs_syncobj_protocol_errors_and_lifecycle() {
    let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut server = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let format = Format {
        code: Fourcc::Argb8888,
        modifier: Modifier::Linear,
    };
    let format_set = FormatSet::from_iter([format]);
    let feedback = DmabufFeedbackBuilder::new(1, format_set.clone())
        .build()
        .unwrap();
    let _dmabuf_global = server
        .dmabuf_state
        .create_global_with_default_feedback::<WprsServerState>(&display.handle(), &feedback);
    server.dmabuf_supported_formats = format_set;
    server.local_passthrough_syncobj_state = Some(WprsSyncobjState::new_for_protocol_test::<
        WprsServerState,
    >(&display.handle(), true));

    let backing = make_temp_backing_file("syncobj_buf", &[0x55u8; 64]);

    // 1. `SurfaceExists` on duplicate `get_surface`.
    {
        let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
        let qh = queue.handle();
        let surface = st.compositor.as_ref().unwrap().create_surface(&qh, ());
        let mgr = st.syncobj.as_ref().unwrap().clone();
        let _s1 = mgr.get_surface(&surface, &qh, ());
        let _s2 = mgr.get_surface(&surface, &qh, ());
        let err = pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st)
            .expect("duplicate get_surface must raise SurfaceExists");
        assert_eq!(
            err.code,
            wp_linux_drm_syncobj_manager_v1::Error::SurfaceExists as u32
        );
    }

    // 2. Destroy + recreate `wp_linux_drm_syncobj_surface_v1` succeeds, and
    //    valid dmabuf commit with acquire < release preserves timeline_fd.
    {
        let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
        let qh = queue.handle();
        let surface = st.compositor.as_ref().unwrap().create_surface(&qh, ());
        let mgr = st.syncobj.as_ref().unwrap().clone();
        let s1 = mgr.get_surface(&surface, &qh, ());
        s1.destroy();
        let s2 = mgr.get_surface(&surface, &qh, ());
        let tl_file = make_temp_backing_file("syncobj_tl_ok", b"TL-OK");
        let expected_ino = stat::fstat(&tl_file).unwrap().st_ino;
        let timeline = mgr.import_timeline(tl_file.as_fd(), &qh, ());
        let dmabuf_buf = create_test_dmabuf_buffer(
            &mut display,
            &mut server,
            &conn,
            &mut queue,
            &mut st,
            &backing,
        );
        surface.attach(Some(&dmabuf_buf), 0, 0);
        s2.set_acquire_point(&timeline, 0, 10);
        s2.set_release_point(&timeline, 0, 20);
        surface.commit();
        let err = pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st);
        assert!(
            err.is_none(),
            "valid explicit sync commit must succeed: {err:?}"
        );
        // Find the committed server surface and verify `commit_dmabuf_buffer` moved
        // the committed `WprsSyncobjPoint`s into `tracked.dmabuf.pending_dmabuf`
        // while preserving the exact imported `timeline_fd` inode.
        let mut found_timeline_inos = None;
        for sid in server.object_map.keys() {
            if let Ok((_, _, srv_surface)) = server.object_client_surface_from_id(sid) {
                compositor::with_states(&srv_surface, |states| {
                    let locked = states.data_map.get::<LockedSurfaceState>().unwrap();
                    let tracked = locked.0.lock().unwrap();
                    if let Some(pending) = tracked.dmabuf.pending_dmabuf.as_ref()
                        && let Some(acq) = pending.acquire_point.as_ref()
                        && let Some(rel) = pending.release.release_point.as_ref()
                    {
                        assert_eq!(acq.point, 10);
                        assert_eq!(rel.point, 20);
                        found_timeline_inos = Some((
                            stat::fstat(acq.timeline.as_fd()).unwrap().st_ino,
                            stat::fstat(rel.timeline.as_fd()).unwrap().st_ino,
                        ));
                    }
                });
            }
        }
        assert_eq!(
            found_timeline_inos,
            Some((expected_ino, expected_ino)),
            "committed WprsSyncobjPoint must retain the original timeline fd"
        );
    }

    // 3. `NoBuffer`: sync point set without attaching a buffer.
    {
        let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
        let qh = queue.handle();
        let surface = st.compositor.as_ref().unwrap().create_surface(&qh, ());
        let mgr = st.syncobj.as_ref().unwrap().clone();
        let sync_surf = mgr.get_surface(&surface, &qh, ());
        let tl_file = make_temp_backing_file("syncobj_tl_nobuf", b"TL");
        let timeline = mgr.import_timeline(tl_file.as_fd(), &qh, ());
        sync_surf.set_acquire_point(&timeline, 0, 1);
        sync_surf.set_release_point(&timeline, 0, 2);
        surface.commit();
        let err = pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st)
            .expect("sync points without buffer must raise NoBuffer");
        assert_eq!(
            err.code,
            wp_linux_drm_syncobj_surface_v1::Error::NoBuffer as u32
        );
    }

    // 4. `NoAcquirePoint`: dmabuf attached with only release point set.
    {
        let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
        let qh = queue.handle();
        let surface = st.compositor.as_ref().unwrap().create_surface(&qh, ());
        let mgr = st.syncobj.as_ref().unwrap().clone();
        let sync_surf = mgr.get_surface(&surface, &qh, ());
        let tl_file = make_temp_backing_file("syncobj_tl_noacq", b"TL");
        let timeline = mgr.import_timeline(tl_file.as_fd(), &qh, ());
        let dmabuf_buf = create_test_dmabuf_buffer(
            &mut display,
            &mut server,
            &conn,
            &mut queue,
            &mut st,
            &backing,
        );
        surface.attach(Some(&dmabuf_buf), 0, 0);
        sync_surf.set_release_point(&timeline, 0, 2);
        surface.commit();
        let err = pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st)
            .expect("missing acquire point must raise NoAcquirePoint");
        assert_eq!(
            err.code,
            wp_linux_drm_syncobj_surface_v1::Error::NoAcquirePoint as u32
        );
    }

    // 5. `NoReleasePoint`: dmabuf attached with only acquire point set.
    {
        let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
        let qh = queue.handle();
        let surface = st.compositor.as_ref().unwrap().create_surface(&qh, ());
        let mgr = st.syncobj.as_ref().unwrap().clone();
        let sync_surf = mgr.get_surface(&surface, &qh, ());
        let tl_file = make_temp_backing_file("syncobj_tl_norel", b"TL");
        let timeline = mgr.import_timeline(tl_file.as_fd(), &qh, ());
        let dmabuf_buf = create_test_dmabuf_buffer(
            &mut display,
            &mut server,
            &conn,
            &mut queue,
            &mut st,
            &backing,
        );
        surface.attach(Some(&dmabuf_buf), 0, 0);
        sync_surf.set_acquire_point(&timeline, 0, 1);
        surface.commit();
        let err = pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st)
            .expect("missing release point must raise NoReleasePoint");
        assert_eq!(
            err.code,
            wp_linux_drm_syncobj_surface_v1::Error::NoReleasePoint as u32
        );
    }

    // 6. `ConflictingPoints`: same timeline with release <= acquire.
    {
        let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
        let qh = queue.handle();
        let surface = st.compositor.as_ref().unwrap().create_surface(&qh, ());
        let mgr = st.syncobj.as_ref().unwrap().clone();
        let sync_surf = mgr.get_surface(&surface, &qh, ());
        let tl_file = make_temp_backing_file("syncobj_tl_conflict", b"TL");
        let timeline = mgr.import_timeline(tl_file.as_fd(), &qh, ());
        let dmabuf_buf = create_test_dmabuf_buffer(
            &mut display,
            &mut server,
            &conn,
            &mut queue,
            &mut st,
            &backing,
        );
        surface.attach(Some(&dmabuf_buf), 0, 0);
        sync_surf.set_acquire_point(&timeline, 0, 5);
        sync_surf.set_release_point(&timeline, 0, 5);
        surface.commit();
        let err = pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st)
            .expect("release <= acquire on same timeline must raise ConflictingPoints");
        assert_eq!(
            err.code,
            wp_linux_drm_syncobj_surface_v1::Error::ConflictingPoints as u32
        );
    }

    // 7. `UnsupportedBuffer`: wl_shm buffer attached on syncobj surface.
    {
        let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
        let qh = queue.handle();
        let surface = st.compositor.as_ref().unwrap().create_surface(&qh, ());
        let mgr = st.syncobj.as_ref().unwrap().clone();
        let sync_surf = mgr.get_surface(&surface, &qh, ());
        let tl_file = make_temp_backing_file("syncobj_tl_shm", b"TL");
        let timeline = mgr.import_timeline(tl_file.as_fd(), &qh, ());
        let pool = st
            .shm
            .as_ref()
            .unwrap()
            .create_pool(backing.as_fd(), 64, &qh, ());
        let shm_buf = pool.create_buffer(0, 4, 4, 16, wl_shm::Format::Argb8888, &qh, ());
        surface.attach(Some(&shm_buf), 0, 0);
        sync_surf.set_acquire_point(&timeline, 0, 1);
        sync_surf.set_release_point(&timeline, 0, 2);
        surface.commit();
        let err = pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st)
            .expect("wl_shm buffer with explicit sync must raise UnsupportedBuffer");
        assert_eq!(
            err.code,
            wp_linux_drm_syncobj_surface_v1::Error::UnsupportedBuffer as u32
        );
    }

    // 8. `NoSurface`: calling `set_acquire_point` after `wl_surface.destroy()`.
    {
        let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
        let qh = queue.handle();
        let surface = st.compositor.as_ref().unwrap().create_surface(&qh, ());
        let mgr = st.syncobj.as_ref().unwrap().clone();
        let sync_surf = mgr.get_surface(&surface, &qh, ());
        let tl_file = make_temp_backing_file("syncobj_tl_nosurf", b"TL");
        let timeline = mgr.import_timeline(tl_file.as_fd(), &qh, ());
        surface.destroy();
        sync_surf.set_acquire_point(&timeline, 0, 1);
        let err = pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st)
            .expect("set_acquire_point after surface destroy must raise NoSurface");
        assert_eq!(
            err.code,
            wp_linux_drm_syncobj_surface_v1::Error::NoSurface as u32
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_local_dmabuf_host_caps_session_globals_update_and_teardown() {
    let make_caps = |main_device: Option<u64>, supports_explicit_sync: bool| LocalDmabufHostCaps {
        main_device,
        formats: vec![
            LocalDmabufFormat {
                fourcc: Fourcc::Argb8888 as u32,
                modifier: u64::from(Modifier::Linear),
            },
            LocalDmabufFormat {
                fourcc: Fourcc::Xrgb8888 as u32,
                modifier: u64::from(Modifier::Linear),
            },
        ],
        tranches: Vec::new(),
        supports_explicit_sync,
    };

    // 1. `DmabufMode::Off` ignores `Event::LocalDmabufHostCaps` even over a local channel.
    {
        let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
        let display: Display<WprsServerState> = Display::new().unwrap();
        let mut serializer: Serializer<Request, Event> = Serializer::new_test_server();
        let (conn1, _rx1) = serializer.connect_test_client();
        let mut server = WprsServerState::new_with_dmabuf(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
            DmabufConfig::off(),
        )
        .unwrap();
        let (srv_fd, _cli_fd) = socket::socketpair(
            AddressFamily::Unix,
            SockType::SeqPacket,
            None,
            SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
        )
        .unwrap();
        server.handle_event(
            conn1,
            RecvType::Connected(ClientAttachInfo {
                local_fd_channel: Some(srv_fd),
                ..ClientAttachInfo::default()
            }),
        );
        server.handle_event(
            conn1,
            RecvType::Object(Event::LocalDmabufHostCaps(make_caps(Some(1), true))),
        );
        assert!(!server.local_dmabuf_stats().active);
        assert!(server.local_passthrough_dmabuf_global.is_none());
        assert!(server.local_passthrough_syncobj_state.is_none());
    }

    // 2. `DmabufMode::Auto` (without hardware backend): remote attach (no local fd
    //    channel) ignores `LocalDmabufHostCaps`; local attach advertises v4 feedback,
    //    withholds syncobj when no DRM render node is accessible (so release points
    //    can never be abandoned), updates in place, and tears down cleanly on disconnect.
    {
        let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
        let mut display: Display<WprsServerState> = Display::new().unwrap();
        let serializer: Serializer<Request, Event> = Serializer::new_test_server();
        let mut server = WprsServerState::new_with_dmabuf(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
            DmabufConfig {
                mode: DmabufMode::Auto,
                drm_render_node: Some(PathBuf::from("/dev/dri/wprs_nonexistent_renderD998")),
            },
        )
        .unwrap();

        // Remote attach (no local fd channel): ignored.
        let (conn1, _rx1) = server.serializer.connect_test_client();
        server.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
        server.handle_event(
            conn1,
            RecvType::Object(Event::LocalDmabufHostCaps(make_caps(Some(1), true))),
        );
        assert!(!server.local_dmabuf_stats().active);
        assert!(server.local_passthrough_dmabuf_global.is_none());
        server.serializer.disconnect_test_client(conn1);
        server.handle_event(conn1, RecvType::Disconnected);

        // Local attach with v4 feedback on a headless node with no accessible DRM
        // render node: `zwp_linux_dmabuf_v1` is advertised while
        // `wp_linux_drm_syncobj_manager_v1` is withheld so explicit-sync release
        // points can never be stranded.
        let (conn, mut queue, mut client_state) =
            collect_advertised_globals(&mut display, &mut server);
        assert!(client_state.dmabuf.is_none());
        assert!(client_state.syncobj.is_none());

        let (srv_fd, _cli_fd) = socket::socketpair(
            AddressFamily::Unix,
            SockType::SeqPacket,
            None,
            SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
        )
        .unwrap();
        let (conn2, _rx2) = server.serializer.connect_test_client();
        server.handle_event(
            conn2,
            RecvType::Connected(ClientAttachInfo {
                local_fd_channel: Some(srv_fd),
                ..ClientAttachInfo::default()
            }),
        );
        server.handle_event(
            conn2,
            RecvType::Object(Event::LocalDmabufHostCaps(make_caps(Some(1), true))),
        );
        assert!(server.local_dmabuf_stats().active);
        assert!(server.local_passthrough_dmabuf_global.is_some());
        assert!(server.local_passthrough_syncobj_state.is_none());

        let err = pump_wayland_client(
            &mut display,
            &mut server,
            &conn,
            &mut queue,
            &mut client_state,
        );
        assert!(err.is_none());
        let dmabuf_name = client_state
            .dmabuf_global_name
            .expect("zwp_linux_dmabuf_v1 must be advertised on local attach");
        assert!(client_state.dmabuf_version.unwrap() >= 4);
        assert!(
            client_state.syncobj_global_name.is_none(),
            "wp_linux_drm_syncobj_manager_v1 must not be advertised without a DRM render node"
        );

        // Update caps in place: global name stays the same.
        server.handle_event(
            conn2,
            RecvType::Object(Event::LocalDmabufHostCaps(make_caps(Some(1), false))),
        );
        assert!(server.local_dmabuf_stats().active);
        assert!(server.local_passthrough_syncobj_state.is_none());
        let err = pump_wayland_client(
            &mut display,
            &mut server,
            &conn,
            &mut queue,
            &mut client_state,
        );
        assert!(err.is_none());
        assert_eq!(client_state.dmabuf_global_name, Some(dmabuf_name));

        // Disconnect removes session-scoped dmabuf global immediately.
        server.serializer.disconnect_test_client(conn2);
        server.handle_event(conn2, RecvType::Disconnected);
        assert!(!server.local_dmabuf_stats().active);
        assert!(server.local_passthrough_dmabuf_global.is_none());
        let err = pump_wayland_client(
            &mut display,
            &mut server,
            &conn,
            &mut queue,
            &mut client_state,
        );
        assert!(err.is_none());
        assert!(client_state.removed_globals.contains(&dmabuf_name));

        // Reconnect with v3-only host caps (`main_device: None`): advertises v3 global cleanly.
        let (srv_fd3, _cli_fd3) = socket::socketpair(
            AddressFamily::Unix,
            SockType::SeqPacket,
            None,
            SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
        )
        .unwrap();
        let (conn3, _rx3) = server.serializer.connect_test_client();
        server.handle_event(
            conn3,
            RecvType::Connected(ClientAttachInfo {
                local_fd_channel: Some(srv_fd3),
                ..ClientAttachInfo::default()
            }),
        );
        server.handle_event(
            conn3,
            RecvType::Object(Event::LocalDmabufHostCaps(make_caps(None, false))),
        );
        assert!(server.local_dmabuf_stats().active);
        let err = pump_wayland_client(
            &mut display,
            &mut server,
            &conn,
            &mut queue,
            &mut client_state,
        );
        assert!(err.is_none());
        assert_eq!(client_state.dmabuf_version, Some(3));
        server.serializer.disconnect_test_client(conn3);
        server.handle_event(conn3, RecvType::Disconnected);
        assert!(server.local_passthrough_dmabuf_global.is_none());
    }
}

#[derive(Default, Debug, Clone)]
struct CapturedSurfaceFeedback {
    main_device: u64,
    pending_target_device: u64,
    pending_scanout: bool,
    pending_tranches: Vec<(u64, bool)>,
    tranches: Vec<(u64, bool)>,
    done_count: usize,
}

impl
    Dispatch<
        zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1,
        Arc<Mutex<CapturedSurfaceFeedback>>,
    > for RegistryGlobals
{
    fn event(
        _state: &mut Self,
        _proxy: &zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1,
        event: zwp_linux_dmabuf_feedback_v1::Event,
        data: &Arc<Mutex<CapturedSurfaceFeedback>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let mut guard = data.lock().unwrap();
        match event {
            zwp_linux_dmabuf_feedback_v1::Event::MainDevice { device } => {
                if let Ok(bytes) = device.try_into() {
                    #[allow(clippy::useless_conversion)]
                    {
                        guard.main_device = u64::from(nix::libc::dev_t::from_ne_bytes(bytes));
                    }
                }
            },
            zwp_linux_dmabuf_feedback_v1::Event::TrancheTargetDevice { device } => {
                if let Ok(bytes) = device.try_into() {
                    #[allow(clippy::useless_conversion)]
                    {
                        guard.pending_target_device =
                            u64::from(nix::libc::dev_t::from_ne_bytes(bytes));
                    }
                }
            },
            zwp_linux_dmabuf_feedback_v1::Event::TrancheFlags { flags } => {
                guard.pending_scanout = matches!(
                    flags,
                    WEnum::Value(f) if f.contains(zwp_linux_dmabuf_feedback_v1::TrancheFlags::Scanout)
                );
            },
            zwp_linux_dmabuf_feedback_v1::Event::TrancheDone => {
                let entry = (guard.pending_target_device, guard.pending_scanout);
                guard.pending_tranches.push(entry);
                guard.pending_target_device = 0;
                guard.pending_scanout = false;
            },
            zwp_linux_dmabuf_feedback_v1::Event::Done => {
                guard.tranches = std::mem::take(&mut guard.pending_tranches);
                guard.done_count += 1;
            },
            _ => {},
        }
    }
}

#[cfg(feature = "dmabuf")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_u46_wake_eventfd_eight_byte_write_vs_one_byte_einval() {
    let efd = rustix::event::eventfd(
        0,
        rustix::event::EventfdFlags::CLOEXEC | rustix::event::EventfdFlags::NONBLOCK,
    )
    .unwrap();
    assert!(!is_fd_readable_now(efd.as_fd()));

    let err = rustix::io::write(efd.as_fd(), &[1u8]).unwrap_err();
    assert_eq!(err, rustix::io::Errno::INVAL);
    assert!(!is_fd_readable_now(efd.as_fd()));

    assert_eq!(wake_eventfd(efd.as_fd()).unwrap(), 8);
    assert!(is_fd_readable_now(efd.as_fd()));
}

#[cfg(target_os = "linux")]
fn create_detached_server_dmabuf(
    display: &mut Display<WprsServerState>,
    server: &mut WprsServerState,
    conn: &Connection,
    queue: &mut wayland_client::EventQueue<RegistryGlobals>,
    client_state: &mut RegistryGlobals,
    client_surface: &ClientWlSurface,
    server_surface: &WlSurface,
    backing: &File,
) -> (ClientWlBuffer, Dmabuf, WlBuffer) {
    let client_buf = create_test_dmabuf_buffer(display, server, conn, queue, client_state, backing);
    client_surface.attach(Some(&client_buf), 0, 0);
    client_surface.commit();
    assert!(pump_wayland_client(display, server, conn, queue, client_state).is_none());
    let (dmabuf, wl_buf) = compositor::with_states(server_surface, |states| {
        let locked = states.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        let pending = tracked
            .dmabuf
            .pending_dmabuf
            .take()
            .expect("detached dmabuf commit must populate pending_dmabuf");
        let (wl_buf, _) = pending.release.into_parts();
        (pending.dmabuf, wl_buf.unwrap())
    });
    (client_buf, dmabuf, wl_buf)
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_f1_local_dmabuf_server_state_release_point_lifecycle() {
    let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut server = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let format = Format {
        code: Fourcc::Argb8888,
        modifier: Modifier::Linear,
    };
    let format_set = FormatSet::from_iter([format]);
    let feedback = DmabufFeedbackBuilder::new(1, format_set.clone())
        .build()
        .unwrap();
    let _global = server
        .dmabuf_state
        .create_global_with_default_feedback::<WprsServerState>(&display.handle(), &feedback);
    server.dmabuf_supported_formats = format_set;

    let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let client_surface = st.compositor.as_ref().unwrap().create_surface(&qh, ());
    client_surface.commit();
    assert!(pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st).is_none());
    let (&surface_id, _) = server.object_map.iter().next().unwrap();
    let (_, _, server_surface) = server
        .object_client_surface_from_id(&surface_id)
        .ok()
        .unwrap();
    let backing = make_temp_backing_file("f1_buf", &[0x11u8; 64]);

    let make_sync_point = |point: u64| -> (WprsSyncobjPoint, Arc<AtomicUsize>) {
        let counter = Arc::new(AtomicUsize::new(0));
        let fd = OwnedFd::from(make_temp_backing_file("f1_tl", b"TL"));
        let tl = WprsSyncobjTimeline::new_for_test(fd, Some(Arc::clone(&counter)));
        (
            WprsSyncobjPoint {
                timeline: tl,
                point,
            },
            counter,
        )
    };

    let (srv_fd, _cli_fd) = socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
    )
    .unwrap();
    let mut state =
        LocalDmabufServerState::new(LocalFdChannel::new(srv_fd), HashSet::from([format]), true);

    // 1. Forwarded explicit sync + normal release (`release_sync_abandoned = false`) disarms point.
    let (_cb1, db1, wb1) = create_detached_server_dmabuf(
        &mut display,
        &mut server,
        &conn,
        &mut queue,
        &mut st,
        &client_surface,
        &server_surface,
        &backing,
    );
    let (acq1, _) = make_sync_point(1);
    let (rel1, rel1_cnt) = make_sync_point(2);
    let (c1, _) = state
        .prepare_commit(surface_id, &db1, 4, 4, 1, wb1, Some(acq1), Some(rel1))
        .ok()
        .unwrap();
    assert!(c1.release_sync.is_some());
    assert!(state.on_buffer_released(c1.local_buf_id, c1.commit_seq, false));
    assert_eq!(rel1_cnt.load(Ordering::Acquire), 0);

    // 2. Forwarded explicit sync + abandoned release (`release_sync_abandoned = true`) signals point.
    let (_cb2, db2, wb2) = create_detached_server_dmabuf(
        &mut display,
        &mut server,
        &conn,
        &mut queue,
        &mut st,
        &client_surface,
        &server_surface,
        &backing,
    );
    let (acq2, _) = make_sync_point(3);
    let (rel2, rel2_cnt) = make_sync_point(4);
    let (c2, _) = state
        .prepare_commit(surface_id, &db2, 4, 4, 2, wb2, Some(acq2), Some(rel2))
        .ok()
        .unwrap();
    assert!(state.on_buffer_released(c2.local_buf_id, c2.commit_seq, true));
    assert_eq!(rel2_cnt.load(Ordering::Acquire), 1);

    // 3. Host lacks explicit sync (`supports_explicit_sync = false`): `release_sync` is not
    //    forwarded, so normal `on_buffer_released(..., false)` must still signal `release_point`.
    state.update_host_caps(HashSet::from([format]), false);
    let (_cb3, db3, wb3) = create_detached_server_dmabuf(
        &mut display,
        &mut server,
        &conn,
        &mut queue,
        &mut st,
        &client_surface,
        &server_surface,
        &backing,
    );
    let (acq3, _) = make_sync_point(5);
    let (rel3, rel3_cnt) = make_sync_point(6);
    let (c3, _) = state
        .prepare_commit(surface_id, &db3, 4, 4, 3, wb3, Some(acq3), Some(rel3))
        .ok()
        .unwrap();
    assert!(c3.release_sync.is_none());
    assert!(state.on_buffer_released(c3.local_buf_id, c3.commit_seq, false));
    assert_eq!(rel3_cnt.load(Ordering::Acquire), 1);
    state.update_host_caps(HashSet::from([format]), true);

    // 4. `on_buffer_destroyed` retains armed release_point until explicit release or drop.
    let (_cb4, db4, wb4) = create_detached_server_dmabuf(
        &mut display,
        &mut server,
        &conn,
        &mut queue,
        &mut st,
        &client_surface,
        &server_surface,
        &backing,
    );
    let (acq4, _) = make_sync_point(7);
    let (rel4, rel4_cnt) = make_sync_point(8);
    let (c4, _) = state
        .prepare_commit(surface_id, &db4, 4, 4, 4, wb4, Some(acq4), Some(rel4))
        .ok()
        .unwrap();
    assert_eq!(
        state.on_buffer_destroyed(&db4.weak()),
        Some(c4.local_buf_id)
    );
    assert_eq!(rel4_cnt.load(Ordering::Acquire), 0);
    assert!(state.on_buffer_released(c4.local_buf_id, c4.commit_seq, true));
    assert_eq!(rel4_cnt.load(Ordering::Acquire), 1);

    // 5. Disconnect (`drop`) signals all remaining held release points (including destroyed ones).
    let (_cb5, db5, wb5) = create_detached_server_dmabuf(
        &mut display,
        &mut server,
        &conn,
        &mut queue,
        &mut st,
        &client_surface,
        &server_surface,
        &backing,
    );
    let (acq5, _) = make_sync_point(9);
    let (rel5, rel5_cnt) = make_sync_point(10);
    let (c5, _) = state
        .prepare_commit(surface_id, &db5, 4, 4, 5, wb5, Some(acq5), Some(rel5))
        .ok()
        .unwrap();
    assert_eq!(
        state.on_buffer_destroyed(&db5.weak()),
        Some(c5.local_buf_id)
    );
    let (_cb6, db6, wb6) = create_detached_server_dmabuf(
        &mut display,
        &mut server,
        &conn,
        &mut queue,
        &mut st,
        &client_surface,
        &server_surface,
        &backing,
    );
    let (acq6, _) = make_sync_point(11);
    let (rel6, rel6_cnt) = make_sync_point(12);
    let _ = state
        .prepare_commit(surface_id, &db6, 4, 4, 6, wb6, Some(acq6), Some(rel6))
        .ok()
        .unwrap();
    assert_eq!(rel5_cnt.load(Ordering::Acquire), 0);
    assert_eq!(rel6_cnt.load(Ordering::Acquire), 0);
    drop(state);
    assert_eq!(rel5_cnt.load(Ordering::Acquire), 1);
    assert_eq!(rel6_cnt.load(Ordering::Acquire), 1);
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_f2_try_send_local_dmabuf_commit_failure_preserves_acquire_and_release() {
    let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut server = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let format = Format {
        code: Fourcc::Argb8888,
        modifier: Modifier::Linear,
    };
    let format_set = FormatSet::from_iter([format]);
    let feedback = DmabufFeedbackBuilder::new(1, format_set.clone())
        .build()
        .unwrap();
    let _global = server
        .dmabuf_state
        .create_global_with_default_feedback::<WprsServerState>(&display.handle(), &feedback);
    server.dmabuf_supported_formats = format_set;

    let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let client_surface = st.compositor.as_ref().unwrap().create_surface(&qh, ());
    client_surface.commit();
    assert!(pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st).is_none());
    let (&surface_id, _) = server.object_map.iter().next().unwrap();
    let (_, _, server_surface) = server
        .object_client_surface_from_id(&surface_id)
        .ok()
        .unwrap();
    let backing = make_temp_backing_file("f2_buf", &[0x22u8; 64]);
    let (_cb, dmabuf, wl_buf) = create_detached_server_dmabuf(
        &mut display,
        &mut server,
        &conn,
        &mut queue,
        &mut st,
        &client_surface,
        &server_surface,
        &backing,
    );

    // Connect with a broken SOCK_SEQPACKET (peer already dropped) so sendmsg fails with EPIPE.
    let (srv_fd, cli_fd) = socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
    )
    .unwrap();
    drop(cli_fd);
    let (conn_id, _rx) = server.serializer.connect_test_client();
    server.handle_event(
        conn_id,
        RecvType::Connected(ClientAttachInfo {
            local_fd_channel: Some(srv_fd),
            ..ClientAttachInfo::default()
        }),
    );
    server.session_mut().local_dmabuf = Some(LocalDmabufServerState::new(
        server.session_ref().local_fd_channel.clone().unwrap(),
        HashSet::from([format]),
        true,
    ));

    let acq_tl = WprsSyncobjTimeline::new_for_test(
        OwnedFd::from(make_temp_backing_file("f2_acq", b"A")),
        None,
    );
    let acq_id = acq_tl.server_id();
    let acq_pt = WprsSyncobjPoint {
        timeline: acq_tl,
        point: 41,
    };
    let rel_cnt = Arc::new(AtomicUsize::new(0));
    let rel_tl = WprsSyncobjTimeline::new_for_test(
        OwnedFd::from(make_temp_backing_file("f2_rel", b"R")),
        Some(Arc::clone(&rel_cnt)),
    );
    let rel = HeldBufferRelease::new(
        wl_buf,
        Some(WprsSyncobjPoint {
            timeline: rel_tl,
            point: 42,
        }),
    );
    let meta = BufferMetadata {
        width: 4,
        height: 4,
        stride: 16,
        format: BufferFormat::Argb8888,
    };

    let (returned_rel, returned_acq) = compositor::with_states(&server_surface, |states| {
        let locked = states.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        server
            .try_send_local_dmabuf_commit(
                surface_id,
                &dmabuf,
                meta,
                rel,
                Some(acq_pt),
                &mut tracked,
            )
            .expect_err("broken fd channel must return Err with acquire/release intact")
    });
    let returned_acq = returned_acq.expect("acquire_point must be preserved for readback fallback");
    assert_eq!(returned_acq.timeline.server_id(), acq_id);
    assert_eq!(returned_acq.point, 41);
    assert_eq!(rel_cnt.load(Ordering::Acquire), 0);
    drop(returned_rel);
    assert_eq!(rel_cnt.load(Ordering::Acquire), 1);
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_f5_strict_dmabuf_import_and_unvalidated_syncobj_rejection() {
    let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut server = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let format = Format {
        code: Fourcc::Argb8888,
        modifier: Modifier::Linear,
    };
    let format_set = FormatSet::from_iter([format]);
    let feedback = DmabufFeedbackBuilder::new(1, format_set.clone())
        .build()
        .unwrap();
    let _global = server
        .dmabuf_state
        .create_global_with_default_feedback::<WprsServerState>(&display.handle(), &feedback);
    server.dmabuf_supported_formats = format_set;
    server.local_passthrough_syncobj_state = Some(WprsSyncobjState::new_for_protocol_test::<
        WprsServerState,
    >(&display.handle(), false));

    let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let valid_file = make_temp_backing_file("f5_ok", &[0xAAu8; 64]);
    let trunc_file = make_temp_backing_file("f5_trunc", &[0xAAu8; 32]);
    let (pipe_r, _pipe_w) = nix::unistd::pipe().unwrap();

    // Disallowed flags, short stride, and pipe fd reach `dmabuf_imported` and emit `Failed`.
    let mut check_failed =
        |fd: BorrowedFd<'_>, stride: u32, flags: zwp_linux_buffer_params_v1::Flags| {
            let (c, mut q, mut s) = collect_advertised_globals(&mut display, &mut server);
            let qh = q.handle();
            let params = s.dmabuf.as_ref().unwrap().create_params(&qh, ());
            params.add(fd, 0, 0, stride, 0, 0);
            params.create(4, 4, Fourcc::Argb8888 as u32, flags);
            assert!(pump_wayland_client(&mut display, &mut server, &c, &mut q, &mut s).is_none());
            assert!(s.import_failed && s.created_buffer.is_none());
        };
    check_failed(
        valid_file.as_fd(),
        16,
        zwp_linux_buffer_params_v1::Flags::Interlaced,
    );
    check_failed(
        valid_file.as_fd(),
        16,
        zwp_linux_buffer_params_v1::Flags::BottomFirst,
    );
    check_failed(
        valid_file.as_fd(),
        12,
        zwp_linux_buffer_params_v1::Flags::empty(),
    );
    check_failed(
        pipe_r.as_fd(),
        16,
        zwp_linux_buffer_params_v1::Flags::empty(),
    );

    // Truncated backing fd is rejected at the protocol layer with `OutOfBounds`
    // (before reaching `dmabuf_imported`).
    {
        let (c, mut q, mut s) = collect_advertised_globals(&mut display, &mut server);
        let qh = q.handle();
        let params = s.dmabuf.as_ref().unwrap().create_params(&qh, ());
        params.add(trunc_file.as_fd(), 0, 0, 16, 0, 0);
        params.create(
            4,
            4,
            Fourcc::Argb8888 as u32,
            zwp_linux_buffer_params_v1::Flags::empty(),
        );
        let err = pump_wayland_client(&mut display, &mut server, &c, &mut q, &mut s)
            .expect("truncated backing fd must raise OutOfBounds");
        assert_eq!(
            err.code,
            zwp_linux_buffer_params_v1::Error::OutOfBounds as u32
        );
    }

    // Valid import succeeds.
    let _ok_buf = create_test_dmabuf_buffer(
        &mut display,
        &mut server,
        &conn,
        &mut queue,
        &mut st,
        &valid_file,
    );

    // Without a DRM render node, importing an arbitrary FD raises InvalidTimeline.
    let mgr = st.syncobj.clone().unwrap();
    let _tl = mgr.import_timeline(valid_file.as_fd(), &qh, ());
    let err = pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st)
        .expect("arbitrary FD import without DRM node must raise InvalidTimeline");
    assert_eq!(
        err.code,
        wp_linux_drm_syncobj_manager_v1::Error::InvalidTimeline as u32
    );
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_cm2_per_surface_scanout_feedback_isolated_and_accepted() {
    let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut server = WprsServerState::new_with_dmabuf(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
        DmabufConfig {
            mode: DmabufMode::Auto,
            drm_render_node: Some(PathBuf::from("/dev/dri/wprs_nonexistent_renderD997")),
        },
    )
    .unwrap();

    let (srv_fd, _cli_fd) = socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
    )
    .unwrap();
    let (conn_id, _rx) = server.serializer.connect_test_client();
    server.handle_event(
        conn_id,
        RecvType::Connected(ClientAttachInfo {
            local_fd_channel: Some(srv_fd),
            ..ClientAttachInfo::default()
        }),
    );
    server.handle_event(
        conn_id,
        RecvType::Object(Event::LocalDmabufHostCaps(LocalDmabufHostCaps {
            main_device: Some(0x1001),
            formats: vec![LocalDmabufFormat {
                fourcc: Fourcc::Argb8888 as u32,
                modifier: u64::from(Modifier::Linear),
            }],
            tranches: Vec::new(),
            supports_explicit_sync: false,
        })),
    );

    let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let compositor = st.compositor.clone().unwrap();
    let dmabuf = st.dmabuf.clone().unwrap();

    let surf_a = compositor.create_surface(&qh, ());
    surf_a.commit();
    assert!(pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st).is_none());
    let id_a = *server.object_map.keys().next().unwrap();

    let surf_b = compositor.create_surface(&qh, ());
    surf_b.commit();
    assert!(pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st).is_none());
    let id_b = *server.object_map.keys().find(|&&id| id != id_a).unwrap();

    let cap_a = Arc::new(Mutex::new(CapturedSurfaceFeedback::default()));
    let cap_b = Arc::new(Mutex::new(CapturedSurfaceFeedback::default()));
    let _fb_a = dmabuf.get_surface_feedback(&surf_a, &qh, Arc::clone(&cap_a));
    let _fb_b = dmabuf.get_surface_feedback(&surf_b, &qh, Arc::clone(&cap_b));
    assert!(pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st).is_none());
    let a_done_before = cap_a.lock().unwrap().done_count;
    let b_done_before = cap_b.lock().unwrap().done_count;
    assert!(a_done_before >= 1 && b_done_before >= 1);

    // Push per-surface SCANOUT feedback with a surface-only modifier and distinct target_device
    // onto surface A only.
    let scanout_mod = 0x0100_0000_0000_0005u64;
    let scanout_dev = 0x2002u64;
    server.handle_event(
        conn_id,
        RecvType::Object(Event::LocalDmabufSurfaceFeedback(
            LocalDmabufSurfaceFeedback {
                surface_id: id_a,
                main_device: Some(0x1001),
                tranches: vec![LocalDmabufTranche {
                    target_device: scanout_dev,
                    scanout: true,
                    formats: vec![LocalDmabufFormat {
                        fourcc: Fourcc::Argb8888 as u32,
                        modifier: scanout_mod,
                    }],
                }],
            },
        )),
    );
    assert!(pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st).is_none());

    let snap_a = cap_a.lock().unwrap().clone();
    let snap_b = cap_b.lock().unwrap().clone();
    assert!(snap_a.done_count > a_done_before);
    assert_eq!(snap_b.done_count, b_done_before);
    assert!(
        snap_a.tranches.contains(&(scanout_dev, true)),
        "surface A must receive SCANOUT tranche on {scanout_dev:#x}, got {:?}",
        snap_a.tranches
    );
    assert!(!snap_b.tranches.iter().any(|(_, scanout)| *scanout));
    assert!(
        server
            .session_ref()
            .dmabuf_surface_feedback_overrides
            .contains_key(&id_a)
    );
    assert!(
        !server
            .session_ref()
            .dmabuf_surface_feedback_overrides
            .contains_key(&id_b)
    );

    // Surface A's surface-only modifier must now be accepted by `dmabuf_imported`.
    let backing = make_temp_backing_file("cm2_scanout", &[0x77u8; 64]);
    st.created_buffer = None;
    st.import_failed = false;
    let params = dmabuf.create_params(&qh, ());
    params.add(
        backing.as_fd(),
        0,
        0,
        16,
        (scanout_mod >> 32) as u32,
        scanout_mod as u32,
    );
    params.create(
        4,
        4,
        Fourcc::Argb8888 as u32,
        zwp_linux_buffer_params_v1::Flags::empty(),
    );
    assert!(pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st).is_none());
    assert!(
        st.created_buffer.is_some() && !st.import_failed,
        "surface-only SCANOUT modifier advertised via per-surface feedback must be importable"
    );

    // Removing surface A clears both override and surface-scoped format.
    server.session_mut().remove_surface(id_a);
    assert!(
        !server
            .session_ref()
            .dmabuf_surface_feedback_overrides
            .contains_key(&id_a)
    );
    st.created_buffer = None;
    st.import_failed = false;
    let params_after = dmabuf.create_params(&qh, ());
    params_after.add(
        backing.as_fd(),
        0,
        0,
        16,
        (scanout_mod >> 32) as u32,
        scanout_mod as u32,
    );
    params_after.create(
        4,
        4,
        Fourcc::Argb8888 as u32,
        zwp_linux_buffer_params_v1::Flags::empty(),
    );
    assert!(pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st).is_none());
    assert!(st.import_failed && st.created_buffer.is_none());
}

#[cfg(all(feature = "dmabuf", target_os = "linux"))]
#[test]
#[cfg_attr(miri, ignore)]
fn test_r16_chained_pending_dmabuf_prefers_local_passthrough() {
    let event_loop: EventLoop<'static, WprsServerState> = EventLoop::try_new().unwrap();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut server = WprsServerState::new_with_dmabuf(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
        DmabufConfig {
            mode: DmabufMode::Auto,
            drm_render_node: Some(PathBuf::from("/dev/dri/wprs_nonexistent_renderD996")),
        },
    )
    .unwrap();
    let format = Format {
        code: Fourcc::Argb8888,
        modifier: Modifier::Linear,
    };
    let format_set = FormatSet::from_iter([format]);
    let feedback = DmabufFeedbackBuilder::new(1, format_set.clone())
        .build()
        .unwrap();
    let _global = server
        .dmabuf_state
        .create_global_with_default_feedback::<WprsServerState>(&display.handle(), &feedback);
    server.dmabuf_supported_formats = format_set;

    let (conn, mut queue, mut st) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let client_surface = st.compositor.as_ref().unwrap().create_surface(&qh, ());
    client_surface.commit();
    assert!(pump_wayland_client(&mut display, &mut server, &conn, &mut queue, &mut st).is_none());
    let (&surface_id, _) = server.object_map.iter().next().unwrap();
    let (_, _, server_surface) = server
        .object_client_surface_from_id(&surface_id)
        .ok()
        .unwrap();
    let backing = make_temp_backing_file("r16_buf", &[0x33u8; 64]);
    let (_cb, dmabuf, wl_buf) = create_detached_server_dmabuf(
        &mut display,
        &mut server,
        &conn,
        &mut queue,
        &mut st,
        &client_surface,
        &server_surface,
        &backing,
    );

    // Connect a local-dmabuf-capable client (simulating displacement while job 7 was in flight).
    let (srv_fd, _cli_fd) = socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
    )
    .unwrap();
    let (conn_id, rx) = server.serializer.connect_test_client();
    server.handle_event(
        conn_id,
        RecvType::Connected(ClientAttachInfo {
            local_fd_channel: Some(srv_fd),
            ..ClientAttachInfo::default()
        }),
    );
    server.session_mut().local_dmabuf = Some(LocalDmabufServerState::new(
        server.session_ref().local_fd_channel.clone().unwrap(),
        HashSet::from([format]),
        false,
    ));
    while rx.try_recv().is_ok() {}

    let meta = BufferMetadata {
        width: 4,
        height: 4,
        stride: 16,
        format: BufferFormat::Argb8888,
    };
    let generation = compositor::with_states(&server_surface, |states| {
        let locked = states.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.has_committed = true;
        tracked.state.buffer = Some(BufferAssignment::New(meta));
        tracked.dmabuf.readback_in_flight = Some(7);
        tracked.dmabuf.pending_dmabuf = Some(PendingDmabufCommit {
            dmabuf,
            metadata: meta,
            acquire_point: None,
            release: HeldBufferRelease::new(wl_buf, None),
            #[cfg(feature = "vulkan")]
            nv12_color: None,
        });
        tracked.dmabuf.generation
    });

    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 7,
        surface_id,
        generation,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::GlesRect {
            rect: DmabufReadRect::full(4, 4),
            pixels: vec![0x5Au8; 64],
        }),
    });

    assert_eq!(server.local_dmabuf_stats().gles_readbacks_dispatched, 0);
    assert_eq!(server.local_dmabuf_stats().frames_sent, 1);
    let mut saw_local_dmabuf = false;
    while let Ok(item) = rx.try_recv() {
        if let wprs_protocol::serialization::SendType::Object(Request::Surface(surf_req)) = item
            && surf_req.surface.surface == surface_id
            && let SurfaceRequestPayload::Commit(commit_state) = surf_req.payload
            && matches!(commit_state.buffer, Some(BufferAssignment::LocalDmabuf(_)))
        {
            saw_local_dmabuf = true;
        }
    }
    assert!(
        saw_local_dmabuf,
        "chained pending_dmabuf must be forwarded as BufferAssignment::LocalDmabuf"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_syncobj_cached_state_drop_and_merge_signals_release_point() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use smithay::wayland::compositor::Cacheable;

    use super::WprsSyncobjCachedState;
    use super::WprsSyncobjPoint;
    use super::WprsSyncobjTimeline;

    let display: Display<WprsServerState> = Display::new().unwrap();
    let dh = display.handle();

    let (r1, _w1) = std::os::unix::net::UnixStream::pair().unwrap();
    let signals_1 = Arc::new(AtomicUsize::new(0));
    let tl1 = WprsSyncobjTimeline::new_for_test(r1.into(), Some(Arc::clone(&signals_1)));

    let (r2, _w2) = std::os::unix::net::UnixStream::pair().unwrap();
    let signals_2 = Arc::new(AtomicUsize::new(0));
    let tl2 = WprsSyncobjTimeline::new_for_test(r2.into(), Some(Arc::clone(&signals_2)));

    // Dropping an uncommitted or queued `WprsSyncobjCachedState` signals its
    // release point exactly once.
    {
        let cached = WprsSyncobjCachedState {
            acquire_point: Some(WprsSyncobjPoint {
                timeline: tl1.clone(),
                point: 1,
            }),
            release_point: Some(WprsSyncobjPoint {
                timeline: tl1.clone(),
                point: 2,
            }),
        };
        drop(cached);
    }
    assert_eq!(signals_1.load(Ordering::Acquire), 1);

    // `merge_into` signals the superseded release point once and transfers the
    // newer release point without double-signaling on drop.
    {
        let mut into = WprsSyncobjCachedState {
            acquire_point: Some(WprsSyncobjPoint {
                timeline: tl1.clone(),
                point: 3,
            }),
            release_point: Some(WprsSyncobjPoint {
                timeline: tl1,
                point: 4,
            }),
        };
        let incoming = WprsSyncobjCachedState {
            acquire_point: Some(WprsSyncobjPoint {
                timeline: tl2.clone(),
                point: 1,
            }),
            release_point: Some(WprsSyncobjPoint {
                timeline: tl2,
                point: 2,
            }),
        };
        incoming.merge_into(&mut into, &dh);
        assert_eq!(signals_1.load(Ordering::Acquire), 2);
        assert_eq!(signals_2.load(Ordering::Acquire), 0);
    }
    assert_eq!(signals_2.load(Ordering::Acquire), 1);
}

#[test]
fn test_sanitize_host_caps_and_feedback_tranche_planning() {
    let argb_lin = LocalDmabufFormat {
        fourcc: Fourcc::Argb8888 as u32,
        modifier: u64::from(Modifier::Linear),
    };
    let xrgb_lin = LocalDmabufFormat {
        fourcc: Fourcc::Xrgb8888 as u32,
        modifier: u64::from(Modifier::Linear),
    };
    let argb_inv = LocalDmabufFormat {
        fourcc: Fourcc::Argb8888 as u32,
        modifier: u64::from(Modifier::Invalid),
    };

    // Deduplicates preserving order, strips invalid fourccs, and normalizes
    // `main_device: Some(0)` to `None`.
    let raw_formats = vec![
        LocalDmabufFormat {
            fourcc: 0,
            modifier: 0,
        },
        LocalDmabufFormat {
            fourcc: 0xDEAD_BEEF,
            modifier: 0,
        },
        argb_lin,
        xrgb_lin,
        argb_lin, // duplicate
    ];
    let sanitized = sanitize_local_dmabuf_host_caps(&LocalDmabufHostCaps {
        main_device: Some(0),
        formats: raw_formats,
        tranches: Vec::new(),
        supports_explicit_sync: true,
    });
    assert_eq!(sanitized.main_device, None);
    assert!(sanitized.supports_explicit_sync);
    assert_eq!(
        sanitized.formats,
        vec![
            Format {
                code: Fourcc::Argb8888,
                modifier: Modifier::Linear,
            },
            Format {
                code: Fourcc::Xrgb8888,
                modifier: Modifier::Linear,
            },
        ]
    );

    // Tranche planning: exact intersection preferred when non-empty.
    let hw_set: HashSet<Format> = [
        Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::Linear,
        },
        Format {
            code: Fourcc::Abgr8888,
            modifier: Modifier::Linear,
        },
    ]
    .into_iter()
    .collect();
    let host_list = vec![
        Format {
            code: Fourcc::Xrgb8888,
            modifier: Modifier::Linear,
        },
        Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::Linear,
        },
    ];
    let (planned, fallback) = plan_local_dmabuf_feedback_tranches(&[], &host_list, 0x10, &hw_set);
    assert_eq!(planned.len(), 1);
    assert_eq!(planned[0].target_device, 0x10);
    assert!(!planned[0].scanout);
    assert_eq!(
        planned[0].formats,
        vec![Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::Linear,
        }]
    );
    assert_eq!(fallback.len(), 2);

    // When exact (fourcc, modifier) intersection is empty, fall back to host
    // formats whose FourCC is present in hardware_formats.
    let host_mod_only = vec![
        Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::from(argb_inv.modifier),
        },
        Format {
            code: Fourcc::Nv12,
            modifier: Modifier::Linear,
        },
    ];
    let (planned2, _) = plan_local_dmabuf_feedback_tranches(&[], &host_mod_only, 0x10, &hw_set);
    assert_eq!(planned2.len(), 1);
    assert_eq!(
        planned2[0].formats,
        vec![Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::Invalid,
        }]
    );
}

#[test]
#[cfg_attr(miri, ignore)] // 4,160 SipHash inserts exceed the 30s Miri Tree Borrows per-test cap.
fn test_sanitize_host_caps_enforces_max_format_and_tranche_caps() {
    let raw_formats: Vec<LocalDmabufFormat> = (0..(MAX_LOCAL_DMABUF_FORMATS + 64))
        .map(|i| LocalDmabufFormat {
            fourcc: Fourcc::Argb8888 as u32,
            modifier: i as u64 + 10,
        })
        .collect();
    let sanitized = sanitize_local_dmabuf_host_caps(&LocalDmabufHostCaps {
        main_device: Some(1),
        formats: raw_formats,
        tranches: Vec::new(),
        supports_explicit_sync: false,
    });
    assert_eq!(sanitized.formats.len(), MAX_LOCAL_DMABUF_FORMATS);
    assert_eq!(sanitized.tranches.len(), 1);
    assert_eq!(
        sanitized.tranches[0].formats.len(),
        MAX_LOCAL_DMABUF_FORMATS
    );

    let raw_tranches: Vec<LocalDmabufTranche> = (0..(MAX_LOCAL_DMABUF_TRANCHES + 8))
        .map(|i| LocalDmabufTranche {
            target_device: (i as u64) + 1,
            scanout: false,
            formats: vec![LocalDmabufFormat {
                fourcc: Fourcc::Argb8888 as u32,
                modifier: u64::from(Modifier::Linear),
            }],
        })
        .collect();
    let (tranches, _, _) = sanitize_local_dmabuf_tranches(&raw_tranches, Some(1));
    assert_eq!(tranches.len(), MAX_LOCAL_DMABUF_TRANCHES);
}

#[test]
fn test_cm2_multi_tranche_scanout_and_target_device_planning() {
    let dev_igpu = 0x0000_00E2_0000_0080u64;
    let dev_dgpu = 0x0000_00E2_0000_0081u64;
    let scanout_mod = 0x0100_0000_0000_0001u64;
    let dcc_mod = 0x0200_0000_0000_0009u64;

    let caps = LocalDmabufHostCaps {
        main_device: Some(dev_dgpu),
        formats: Vec::new(),
        tranches: vec![
            LocalDmabufTranche {
                target_device: dev_igpu,
                scanout: true,
                formats: vec![
                    LocalDmabufFormat {
                        fourcc: Fourcc::Abgr2101010 as u32,
                        modifier: scanout_mod,
                    },
                    LocalDmabufFormat {
                        fourcc: Fourcc::P010 as u32,
                        modifier: scanout_mod,
                    },
                ],
            },
            LocalDmabufTranche {
                target_device: dev_dgpu,
                scanout: false,
                formats: vec![LocalDmabufFormat {
                    fourcc: Fourcc::Argb8888 as u32,
                    modifier: dcc_mod,
                }],
            },
        ],
        supports_explicit_sync: true,
    };

    let sanitized = sanitize_local_dmabuf_host_caps(&caps);
    assert_eq!(sanitized.main_device, Some(dev_dgpu));
    assert_eq!(sanitized.tranches.len(), 2);
    assert_eq!(sanitized.tranches[0].target_device, dev_igpu);
    assert!(sanitized.tranches[0].scanout);
    assert_eq!(sanitized.tranches[1].target_device, dev_dgpu);
    assert!(!sanitized.tranches[1].scanout);

    let hw_set: HashSet<Format> = [
        Format {
            code: Fourcc::Abgr2101010,
            modifier: Modifier::from(scanout_mod),
        },
        Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::from(dcc_mod),
        },
        Format {
            code: Fourcc::Xrgb8888,
            modifier: Modifier::Linear,
        },
    ]
    .into_iter()
    .collect();

    let (planned, fallback) = plan_local_dmabuf_feedback_tranches(
        &sanitized.tranches,
        &sanitized.formats,
        dev_dgpu,
        &hw_set,
    );
    assert_eq!(
        planned,
        vec![
            PlannedDmabufFeedbackTranche {
                target_device: dev_igpu,
                scanout: true,
                formats: vec![Format {
                    code: Fourcc::Abgr2101010,
                    modifier: Modifier::from(scanout_mod),
                }],
            },
            PlannedDmabufFeedbackTranche {
                target_device: dev_dgpu,
                scanout: false,
                formats: vec![Format {
                    code: Fourcc::Argb8888,
                    modifier: Modifier::from(dcc_mod),
                }],
            },
        ]
    );
    assert_eq!(fallback.into_iter().collect::<HashSet<_>>(), hw_set);
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_f5_plane_fd_validation_linux() {
    use std::fs::File;

    use nix::sys::memfd;
    use nix::sys::memfd::MFdFlags;
    use nix::unistd;

    let make_memfd = |payload: &[u8]| {
        let fd = memfd::memfd_create(c"wprs-dmabuf-test", MFdFlags::MFD_CLOEXEC).unwrap();
        assert_eq!(unistd::write(&fd, payload).unwrap(), payload.len());
        fd
    };

    // Pipe (FIFO) and character device (/dev/null) are rejected.
    let (pipe_r, _pipe_w) = unistd::pipe().unwrap();
    assert!(validate_dmabuf_plane_fd(pipe_r.as_fd(), 0, 0, 16, 4, true).is_err());

    let dev_null = File::open("/dev/null").unwrap();
    assert!(validate_dmabuf_plane_fd(dev_null.as_fd(), 0, 0, 16, 4, true).is_err());

    // Non-seekable eventfd is rejected.
    let efd = smithay::reexports::rustix::event::eventfd(
        0,
        smithay::reexports::rustix::event::EventfdFlags::CLOEXEC
            | smithay::reexports::rustix::event::EventfdFlags::NONBLOCK,
    )
    .unwrap();
    assert!(validate_dmabuf_plane_fd(efd.as_fd(), 0, 0, 16, 4, true).is_err());

    // 0-byte and truncated backing files are rejected.
    let empty = memfd::memfd_create(c"wprs-empty", MFdFlags::MFD_CLOEXEC).unwrap();
    assert!(validate_dmabuf_plane_fd(empty.as_fd(), 0, 0, 16, 4, true).is_err());

    let truncated = make_memfd(&[0u8; 63]);
    assert!(validate_dmabuf_plane_fd(truncated.as_fd(), 0, 0, 16, 4, true).is_err());

    // Valid 64-byte linear backing succeeds; non-zero offset overflowing end fails.
    let valid = make_memfd(&[0u8; 64]);
    assert!(validate_dmabuf_plane_fd(valid.as_fd(), 0, 0, 16, 4, true).is_ok());
    assert!(validate_dmabuf_plane_fd(valid.as_fd(), 0, 16, 16, 4, true).is_err());
    assert!(validate_dmabuf_plane_fd(valid.as_fd(), 0, 64, 16, 4, false).is_err());
}

#[cfg(feature = "vulkan")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_68_2a_vulkan_direct_quad_passthrough_copyrect_and_shadow_readback() {
    use speshka::format::CopyRect;
    use speshka::format::TileRect;
    use wprs_protocol::serialization::SendType;

    use crate::server::FrameAckTelemetry;
    use crate::server::vulkan::VulkanDirtyFrame;
    use crate::server::vulkan::VulkanDirtyPatch;
    use crate::server::vulkan::VulkanFrameOutcome;
    use crate::server::vulkan::VulkanMotionSummary;

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let (serializer, _sock_guard) = new_test_server_serializer("68_2a");
    let mut server = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let (conn_id, rx) = server.serializer.connect_test_client();
    server.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    // Disable local_shm so frames exercise speshka's RawBuffer wire path directly.
    server.session_mut().local_shm = None;

    let (conn, mut queue, mut client_state) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let compositor = client_state.compositor.clone().unwrap();
    let wl_surface = compositor.create_surface(&qh, ());
    wl_surface.commit();
    conn.flush().unwrap();
    for _ in 0..8 {
        display.dispatch_clients(&mut server).unwrap();
        display.flush_clients().unwrap();
        let _ = queue.dispatch_pending(&mut client_state);
        if !server.object_map.is_empty() {
            break;
        }
    }
    let (&surface_id, _) = server.object_map.iter().next().unwrap();
    let (_, _, server_surface) = server
        .object_client_surface_from_id(&surface_id)
        .ok()
        .unwrap();

    let (w, h) = (512i32, 256i32);
    let meta = BufferMetadata {
        width: w,
        height: h,
        stride: w * 4,
        format: BufferFormat::Argb8888,
    };

    let drain_raw_header = || {
        while let Ok(req) = rx.try_recv() {
            if let SendType::RawBuffer(rb) = req {
                return rb.header;
            }
        }
        panic!("expected RawBuffer from wprsd");
    };

    // Frame 1: full Vulkan frame composed of 8 solid 128x128 quads (0 B staging).
    // Must populate `SyncedSurfaceBuffer.shadow`, keep `cpu_backing == None`,
    // and record `vulkan_shadow_meta == Some(meta)`.
    let generation = compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.state.buffer = Some(BufferAssignment::New(meta));
        tracked.dmabuf.readback_in_flight = Some(10);
        tracked.dmabuf.generation
    });
    let mut full_patches = Vec::new();
    for qy in 0..2u32 {
        for qx in 0..4u32 {
            full_patches.push(VulkanDirtyPatch {
                quad_x: qx,
                quad_y: qy,
                quad_w: 128,
                quad_h: 128,
                rect: DmabufReadRect {
                    x: (qx * 128) as i32,
                    y: (qy * 128) as i32,
                    w: 128,
                    h: 128,
                },
                staging_offset: 0,
                staging_len: 0,
                solid_px: Some([0x20 + qx as u8, 0x40 + qy as u8, 0x80, 0xFF]),
                all_opaque: true,
                gpu_hash: None,
                cache_hit: false,
            });
        }
    }
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 10,
        surface_id,
        generation,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Dirty(
            VulkanDirtyFrame {
                patches: full_patches,
                packed_pixels: Vec::new(),
                copy_rect: None,
                motion: VulkanMotionSummary::default(),
            },
        ))),
    });
    server.drain_pending_encode(&mut event_loop);
    let hdr1 = drain_raw_header();
    assert!(!hdr1.incremental);
    server.session_mut().frame_backpressure.ack(
        hdr1.frame_seq,
        Instant::now(),
        FrameAckTelemetry::default(),
    );
    compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let tracked = locked.0.lock().unwrap();
        assert!(
            tracked.dmabuf.cpu_backing.is_none(),
            "Vulkan path must not allocate DmabufCpuBacking"
        );
        assert_eq!(tracked.dmabuf.vulkan_shadow_meta, Some(meta));
    });

    // Frame 2: narrow 8x6 edit at (300, 140) on 512x256. Wire `tile_rects`
    // MUST stay exactly `TileRect(300, 140, 8, 6)` (NOT widened to full 512-px
    // RowBand!).
    while rx.try_recv().is_ok() {}
    compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.dmabuf.readback_in_flight = Some(11);
        assert!(tracked.pending_damage.is_none());
    });
    let edit_bytes = vec![0x99u8; 8 * 6 * 4];
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 11,
        surface_id,
        generation,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Dirty(
            VulkanDirtyFrame {
                patches: vec![VulkanDirtyPatch {
                    quad_x: 2,
                    quad_y: 1,
                    quad_w: 128,
                    quad_h: 128,
                    rect: DmabufReadRect {
                        x: 300,
                        y: 140,
                        w: 8,
                        h: 6,
                    },
                    staging_offset: 0,
                    staging_len: edit_bytes.len(),
                    solid_px: None,
                    all_opaque: true,
                    gpu_hash: None,
                    cache_hit: false,
                }],
                packed_pixels: edit_bytes,
                copy_rect: None,
                motion: VulkanMotionSummary::default(),
            },
        ))),
    });
    server.drain_pending_encode(&mut event_loop);
    let hdr2 = drain_raw_header();
    assert!(hdr2.incremental);
    server.session_mut().frame_backpressure.ack(
        hdr2.frame_seq,
        Instant::now(),
        FrameAckTelemetry::default(),
    );
    assert!(hdr2.copy_rects.is_empty());
    assert_eq!(
        hdr2.tile_rects,
        vec![TileRect {
            x: 300,
            y: 140,
            w: 8,
            h: 6,
        }]
    );

    // Frame 3: GPU CopyRect vertical scroll (`dy = -32`) + bottom 32-px solid
    // exposed strip; wire header carries exact `copy_rects` AND tight bottom
    // patches while `cpu_backing` remains `None`.
    while rx.try_recv().is_ok() {}
    compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.dmabuf.readback_in_flight = Some(12);
    });
    let scroll_cr = CopyRect {
        src_x: 0,
        src_y: 32,
        dst_x: 0,
        dst_y: 0,
        w: 512,
        h: 224,
    };
    let mut scroll_patches = Vec::new();
    for qx in 0..4u32 {
        scroll_patches.push(VulkanDirtyPatch {
            quad_x: qx,
            quad_y: 1,
            quad_w: 128,
            quad_h: 128,
            rect: DmabufReadRect {
                x: (qx * 128) as i32,
                y: 224,
                w: 128,
                h: 32,
            },
            staging_offset: 0,
            staging_len: 0,
            solid_px: Some([0x10, 0x20, 0x30, 0xFF]),
            all_opaque: true,
            gpu_hash: None,
            cache_hit: false,
        });
    }
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 12,
        surface_id,
        generation,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Dirty(
            VulkanDirtyFrame {
                patches: scroll_patches,
                packed_pixels: Vec::new(),
                copy_rect: Some(scroll_cr),
                motion: VulkanMotionSummary {
                    coherent_motion: true,
                    dx: 0,
                    dy: -32,
                    match_ratio_x1000: 1000,
                    near_match_x1000: 1000,
                },
            },
        ))),
    });
    server.drain_pending_encode(&mut event_loop);
    let hdr3 = drain_raw_header();
    assert!(hdr3.incremental);
    server.session_mut().frame_backpressure.ack(
        hdr3.frame_seq,
        Instant::now(),
        FrameAckTelemetry::default(),
    );
    assert_eq!(hdr3.copy_rects, vec![scroll_cr]);
    assert_eq!(hdr3.tile_rects.len(), 4);
    for (i, rect) in hdr3.tile_rects.iter().enumerate() {
        assert_eq!(
            *rect,
            TileRect {
                x: (i as u32) * 128,
                y: 224,
                w: 128,
                h: 32,
            }
        );
    }

    // Frame 4: reconnect / fallback full shadow readback (`VulkanShadowFull`)
    // rebuilds `SyncedSurfaceBuffer.shadow` cleanly without `DmabufCpuBacking`.
    while rx.try_recv().is_ok() {}
    server.invalidate_surface_shadow(surface_id);
    compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.dmabuf.readback_in_flight = Some(13);
        tracked.dmabuf.vulkan_shadow_desynced = true;
        tracked.pending_damage.mark_full();
    });
    let full_shadow_pixels = vec![0x77u8; (w as usize) * (h as usize) * 4];
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 13,
        surface_id,
        generation,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::VulkanShadowFull {
            pixels: full_shadow_pixels,
        }),
    });
    server.drain_pending_encode(&mut event_loop);
    let hdr4 = drain_raw_header();
    assert!(!hdr4.incremental);
    compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let tracked = locked.0.lock().unwrap();
        assert!(tracked.dmabuf.cpu_backing.is_none());
        assert!(!tracked.dmabuf.vulkan_shadow_desynced);
        assert_eq!(tracked.dmabuf.vulkan_shadow_meta, Some(meta));
    });
}

#[cfg(feature = "vulkan")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_68_6a_vulkan_tile_cache_hit_hydration_and_reset_key_rotation() {
    use wprs_protocol::serialization::SendType;
    use wprs_protocol::serialization::TileCacheConfig;

    use crate::server::FrameAckTelemetry;
    use crate::server::vulkan::VulkanDirtyFrame;
    use crate::server::vulkan::VulkanDirtyPatch;
    use crate::server::vulkan::VulkanFrameOutcome;
    use crate::server::vulkan::VulkanMotionSummary;
    use crate::server::vulkan::gpu_hash::hash_quad_chaskey12_cpu;

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let (serializer, _sock_guard) = new_test_server_serializer("68_6a");
    let mut server = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let (conn_id, rx) = server.serializer.connect_test_client();
    server.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    server.session_mut().local_shm = None;
    server.reconfigure_tile_cache(TileCacheConfig {
        l2_budget_bytes: 16 * 1024 * 1024,
        ..TileCacheConfig::default()
    });
    assert!(server.vram_tile_cache.is_enabled());
    let key_before_reset = server.vram_tile_cache.key();

    let (conn, mut queue, mut client_state) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let compositor = client_state.compositor.clone().unwrap();
    let wl_surface = compositor.create_surface(&qh, ());
    wl_surface.commit();
    conn.flush().unwrap();
    for _ in 0..8 {
        display.dispatch_clients(&mut server).unwrap();
        display.flush_clients().unwrap();
        let _ = queue.dispatch_pending(&mut client_state);
        if !server.object_map.is_empty() {
            break;
        }
    }
    let (&surface_id, _) = server.object_map.iter().next().unwrap();
    let (_, _, server_surface) = server
        .object_client_surface_from_id(&surface_id)
        .ok()
        .unwrap();

    let (w, h) = (128i32, 128i32);
    let meta = BufferMetadata {
        width: w,
        height: h,
        stride: w * 4,
        format: BufferFormat::Argb8888,
    };
    let mut tab_a = vec![0u8; (w as usize) * (h as usize) * 4];
    for y in 0..128usize {
        for x in 0..128usize {
            let off = (y * 128 + x) * 4;
            tab_a[off] = (x * 2) as u8;
            tab_a[off + 1] = (y * 2) as u8;
            tab_a[off + 2] = ((x ^ y) & 0xFF) as u8;
            tab_a[off + 3] = 0xFF;
        }
    }
    let hash_a = hash_quad_chaskey12_cpu(key_before_reset, &tab_a, 128, 128, 0, 0, true);

    let drain_raw_header = || {
        while let Ok(req) = rx.try_recv() {
            if let SendType::RawBuffer(rb) = req {
                return rb.header;
            }
        }
        panic!("expected RawBuffer from wprsd");
    };

    // Frame 1: cache-miss quad with valid GPU hash populates `vram_tile_cache`
    // and `host_quad_mirror`.
    let generation = compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.state.buffer = Some(BufferAssignment::New(meta));
        tracked.dmabuf.readback_in_flight = Some(100);
        tracked.dmabuf.generation
    });
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 100,
        surface_id,
        generation,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Dirty(
            VulkanDirtyFrame {
                patches: vec![VulkanDirtyPatch {
                    quad_x: 0,
                    quad_y: 0,
                    quad_w: 128,
                    quad_h: 128,
                    rect: DmabufReadRect::full(128, 128),
                    staging_offset: 0,
                    staging_len: tab_a.len(),
                    solid_px: None,
                    all_opaque: true,
                    gpu_hash: Some(hash_a),
                    cache_hit: false,
                }],
                packed_pixels: tab_a.clone(),
                copy_rect: None,
                motion: VulkanMotionSummary::default(),
            },
        ))),
    });
    server.drain_pending_encode(&mut event_loop);
    let hdr1 = drain_raw_header();
    server.session_mut().frame_backpressure.ack(
        hdr1.frame_seq,
        Instant::now(),
        FrameAckTelemetry::default(),
    );
    assert_eq!(server.vram_tile_cache.occupied(), 1);
    assert_eq!(server.host_quad_mirror.len(), 1);

    // Frame 2: overwrite with Tab B (solid color), then switch back to Tab A
    // with `cache_hit = true` and `0 B` `packed_pixels`!
    while rx.try_recv().is_ok() {}
    compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.dmabuf.readback_in_flight = Some(101);
    });
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 101,
        surface_id,
        generation,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Dirty(
            VulkanDirtyFrame {
                patches: vec![VulkanDirtyPatch {
                    quad_x: 0,
                    quad_y: 0,
                    quad_w: 128,
                    quad_h: 128,
                    rect: DmabufReadRect::full(128, 128),
                    staging_offset: 0,
                    staging_len: 0,
                    solid_px: Some([0x10, 0x20, 0x30, 0xFF]),
                    all_opaque: true,
                    gpu_hash: None,
                    cache_hit: false,
                }],
                packed_pixels: Vec::new(),
                copy_rect: None,
                motion: VulkanMotionSummary::default(),
            },
        ))),
    });
    server.drain_pending_encode(&mut event_loop);
    let hdr2 = drain_raw_header();
    server.session_mut().frame_backpressure.ack(
        hdr2.frame_seq,
        Instant::now(),
        FrameAckTelemetry::default(),
    );

    // Frame 3: GPU cache hit on Tab A (0 B staging!). `SyncedSurfaceBuffer.shadow`
    // must hydrate back to exact `tab_a` pixels via `host_quad_mirror`.
    while rx.try_recv().is_ok() {}
    compositor::with_states(&server_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.dmabuf.readback_in_flight = Some(102);
    });
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 102,
        surface_id,
        generation,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Dirty(
            VulkanDirtyFrame {
                patches: vec![VulkanDirtyPatch {
                    quad_x: 0,
                    quad_y: 0,
                    quad_w: 128,
                    quad_h: 128,
                    rect: DmabufReadRect::full(128, 128),
                    staging_offset: 0,
                    staging_len: 0,
                    solid_px: None,
                    all_opaque: true,
                    gpu_hash: Some(hash_a),
                    cache_hit: true,
                }],
                packed_pixels: Vec::new(),
                copy_rect: None,
                motion: VulkanMotionSummary::default(),
            },
        ))),
    });
    server.drain_pending_encode(&mut event_loop);
    let hdr3 = drain_raw_header();
    assert!(hdr3.incremental);
    let synced_pixels = server
        .session_ref()
        .surfaces
        .get(&surface_id)
        .and_then(|s| s.synced_buffer.as_ref())
        .expect("synced shadow present")
        .shadow
        .pixels();
    assert_eq!(synced_pixels, tab_a.as_slice());

    // Resetting the tile cache for peer must rotate the CSPRNG key and clear
    // both `vram_tile_cache` and `host_quad_mirror`.
    server.reset_tile_cache_for_peer();
    assert_ne!(server.vram_tile_cache.key(), key_before_reset);
    assert_eq!(server.vram_tile_cache.occupied(), 0);
    assert!(server.host_quad_mirror.is_empty());
}

#[cfg(all(feature = "vulkan", feature = "av1"))]
#[test]
#[cfg_attr(miri, ignore)]
fn test_vulkan_full_av1_mode_encodes_and_recovers_via_shadow_readback() {
    use speshka::format::TileRect;
    use wprs_protocol::args::VideoModeConfig;
    use wprs_protocol::serialization::ClientAttachInfo;
    use wprs_protocol::serialization::CompressionMode;
    use wprs_protocol::serialization::SendType;
    use wprs_protocol::serialization::TileCacheConfig;
    use wprs_protocol::serialization::VideoCodec;

    use crate::server::FrameAckTelemetry;
    use crate::server::vulkan::VulkanDirtyFrame;
    use crate::server::vulkan::VulkanDirtyPatch;
    use crate::server::vulkan::VulkanFrameOutcome;
    use crate::server::vulkan::VulkanMotionSummary;
    use crate::server::vulkan::gpu_hash::hash_quad_chaskey12_cpu;
    use crate::server::vulkan::tile_cache_mirror::CACHE_QUALITY_LOSSLESS;

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let (serializer, _sock_guard) = new_test_server_serializer("vk_full_av1");
    let mut server = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let (conn_id, rx) = server.serializer.connect_test_client();
    server.handle_event(
        conn_id,
        RecvType::Connected(ClientAttachInfo {
            supported_video_codecs: vec![VideoCodec::Av1],
            ..ClientAttachInfo::default()
        }),
    );
    server.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(
            wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
        ))),
    );
    server.session_mut().local_shm = None;
    // Keep AutoHybrid `video_mode.enabled = false` to verify `CompressionMode::Video`
    // (`VideoPolicy::FullAv1`) activates AV1 directly on Vulkan DMA-BUF surfaces.
    server
        .set_video_mode_config(VideoModeConfig {
            enabled: false,
            ..VideoModeConfig::default()
        })
        .unwrap();
    server.handle_event(
        conn_id,
        RecvType::Object(Event::SetCompressionMode(CompressionMode::Video)),
    );
    server.reconfigure_tile_cache(TileCacheConfig {
        l2_budget_bytes: 16 * 1024 * 1024,
        ..TileCacheConfig::default()
    });
    while rx.try_recv().is_ok() {}

    let (conn, mut queue, mut client_state) = collect_advertised_globals(&mut display, &mut server);
    let qh = queue.handle();
    let compositor = client_state.compositor.clone().unwrap();
    let wl_opaque = compositor.create_surface(&qh, ());
    wl_opaque.commit();
    let wl_translucent = compositor.create_surface(&qh, ());
    wl_translucent.commit();
    conn.flush().unwrap();
    for _ in 0..8 {
        display.dispatch_clients(&mut server).unwrap();
        display.flush_clients().unwrap();
        let _ = queue.dispatch_pending(&mut client_state);
        if server.object_map.len() >= 2 {
            break;
        }
    }
    let mut surface_ids: Vec<_> = server.object_map.keys().copied().collect();
    surface_ids.sort_by_key(|id| id.0);
    assert_eq!(surface_ids.len(), 2);
    let opaque_sid = surface_ids[0];
    let translucent_sid = surface_ids[1];
    let (_, _, opaque_surface) = server
        .object_client_surface_from_id(&opaque_sid)
        .ok()
        .unwrap();
    let (_, _, translucent_surface) = server
        .object_client_surface_from_id(&translucent_sid)
        .ok()
        .unwrap();

    let (w, h) = (128i32, 128i32);
    let meta = BufferMetadata {
        width: w,
        height: h,
        stride: w * 4,
        format: BufferFormat::Argb8888,
    };

    let drain_msgs = || -> Vec<SendType<Request>> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            out.push(msg);
        }
        out
    };
    let ack_video_frame = |server: &mut WprsServerState, msgs: Vec<SendType<Request>>| {
        let mut video_count = 0usize;
        let mut raw_count = 0usize;
        for msg in msgs {
            match msg {
                SendType::VideoFrame(vf) => {
                    video_count += 1;
                    let frame = vf.frame.recv().unwrap().expect("AV1 encode must succeed");
                    server.session_mut().frame_backpressure.ack(
                        frame.frame_seq,
                        Instant::now(),
                        FrameAckTelemetry::default(),
                    );
                },
                SendType::RawBuffer(_) => raw_count += 1,
                SendType::Object(_) => {},
            }
        }
        assert_eq!(video_count, 1, "expected exactly 1 AV1 VideoFrame");
        assert_eq!(raw_count, 0, "expected 0 speshka RawBuffers");
    };

    // 1. First full-coverage opaque Vulkan frame enters FullAv1 directly
    //    without allocating `DmabufCpuBacking`.
    let opaque_gen = compositor::with_states(&opaque_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.state.buffer = Some(BufferAssignment::New(meta));
        tracked.dmabuf.readback_in_flight = Some(200);
        tracked.dmabuf.generation
    });
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 200,
        surface_id: opaque_sid,
        generation: opaque_gen,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Dirty(
            VulkanDirtyFrame {
                patches: vec![VulkanDirtyPatch {
                    quad_x: 0,
                    quad_y: 0,
                    quad_w: 128,
                    quad_h: 128,
                    rect: DmabufReadRect::full(128, 128),
                    staging_offset: 0,
                    staging_len: 0,
                    solid_px: Some([0x30, 0x60, 0x90, 0xFF]),
                    all_opaque: true,
                    gpu_hash: None,
                    cache_hit: false,
                }],
                packed_pixels: Vec::new(),
                copy_rect: None,
                motion: VulkanMotionSummary::default(),
            },
        ))),
    });
    server.drain_pending_encode(&mut event_loop);
    ack_video_frame(&mut server, drain_msgs());
    assert!(server.is_surface_in_video_mode(opaque_sid));
    compositor::with_states(&opaque_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let tracked = locked.0.lock().unwrap();
        assert!(tracked.dmabuf.cpu_backing.is_none());
        assert_eq!(tracked.dmabuf.vulkan_shadow_meta, Some(meta));
    });

    // 2. Partial Vulkan patch updates `SyncedSurfaceBuffer.shadow` and encodes
    //    AV1 without re-reading VRAM.
    compositor::with_states(&opaque_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.dmabuf.readback_in_flight = Some(201);
    });
    let mut patch_bytes = vec![0u8; 16 * 16 * 4];
    for px in patch_bytes.as_chunks_mut::<4>().0 {
        *px = [0xA0, 0x80, 0x40, 0xFF];
    }
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 201,
        surface_id: opaque_sid,
        generation: opaque_gen,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Dirty(
            VulkanDirtyFrame {
                patches: vec![VulkanDirtyPatch {
                    quad_x: 0,
                    quad_y: 0,
                    quad_w: 128,
                    quad_h: 128,
                    rect: DmabufReadRect {
                        x: 16,
                        y: 16,
                        w: 16,
                        h: 16,
                    },
                    staging_offset: 0,
                    staging_len: patch_bytes.len(),
                    solid_px: None,
                    all_opaque: true,
                    gpu_hash: None,
                    cache_hit: false,
                }],
                packed_pixels: patch_bytes,
                copy_rect: None,
                motion: VulkanMotionSummary::default(),
            },
        ))),
    });
    server.drain_pending_encode(&mut event_loop);
    ack_video_frame(&mut server, drain_msgs());

    // 3. Desynced shadow with partial Vulkan patch requests shadow readback
    //    (does not emit a corrupt partial frame), and `VulkanShadowFull`
    //    recovers cleanly to AV1 with `cpu_backing == None`.
    server.invalidate_surface_shadow(opaque_sid);
    compositor::with_states(&opaque_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.dmabuf.vulkan_shadow_desynced = true;
        tracked.dmabuf.readback_in_flight = Some(202);
    });
    let mut partial_bytes = vec![0u8; 8 * 8 * 4];
    for px in partial_bytes.as_chunks_mut::<4>().0 {
        *px = [0xD0, 0xB0, 0x90, 0xFF];
    }
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 202,
        surface_id: opaque_sid,
        generation: opaque_gen,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Dirty(
            VulkanDirtyFrame {
                patches: vec![VulkanDirtyPatch {
                    quad_x: 0,
                    quad_y: 0,
                    quad_w: 128,
                    quad_h: 128,
                    rect: DmabufReadRect {
                        x: 0,
                        y: 0,
                        w: 8,
                        h: 8,
                    },
                    staging_offset: 0,
                    staging_len: partial_bytes.len(),
                    solid_px: None,
                    all_opaque: true,
                    gpu_hash: None,
                    cache_hit: false,
                }],
                packed_pixels: partial_bytes,
                copy_rect: None,
                motion: VulkanMotionSummary::default(),
            },
        ))),
    });
    server.drain_pending_encode(&mut event_loop);
    let desynced_msgs = drain_msgs();
    assert!(
        !desynced_msgs
            .iter()
            .any(|m| matches!(m, SendType::VideoFrame(_) | SendType::RawBuffer(_))),
        "desynced partial Vulkan frame must request full shadow readback instead of encoding"
    );

    compositor::with_states(&opaque_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.dmabuf.readback_in_flight = Some(203);
        tracked.pending_damage.mark_full();
    });
    let mut full_shadow = vec![0u8; (w as usize) * (h as usize) * 4];
    for px in full_shadow.as_chunks_mut::<4>().0 {
        *px = [0x55, 0x66, 0x77, 0xFF];
    }
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 203,
        surface_id: opaque_sid,
        generation: opaque_gen,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::VulkanShadowFull {
            pixels: full_shadow,
        }),
    });
    server.drain_pending_encode(&mut event_loop);
    ack_video_frame(&mut server, drain_msgs());
    compositor::with_states(&opaque_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let tracked = locked.0.lock().unwrap();
        assert!(tracked.dmabuf.cpu_backing.is_none());
        assert!(!tracked.dmabuf.vulkan_shadow_desynced);
    });

    // 4. Translucent Argb8888 Vulkan surface falls back to lossless speshka
    //    and stays on the direct Vulkan quad path for subsequent partial edits
    //    (recording tiles at `CACHE_QUALITY_LOSSLESS` in `vram_tile_cache`).
    let trans_gen = compositor::with_states(&translucent_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.state.buffer = Some(BufferAssignment::New(meta));
        tracked.dmabuf.readback_in_flight = Some(204);
        tracked.dmabuf.generation
    });
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 204,
        surface_id: translucent_sid,
        generation: trans_gen,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Dirty(
            VulkanDirtyFrame {
                patches: vec![VulkanDirtyPatch {
                    quad_x: 0,
                    quad_y: 0,
                    quad_w: 128,
                    quad_h: 128,
                    rect: DmabufReadRect::full(128, 128),
                    staging_offset: 0,
                    staging_len: 0,
                    solid_px: Some([0x20, 0x40, 0x60, 0x80]),
                    all_opaque: false,
                    gpu_hash: None,
                    cache_hit: false,
                }],
                packed_pixels: Vec::new(),
                copy_rect: None,
                motion: VulkanMotionSummary::default(),
            },
        ))),
    });
    server.drain_pending_encode(&mut event_loop);
    let trans_msgs_1 = drain_msgs();
    let raw_hdr_1 = trans_msgs_1
        .into_iter()
        .find_map(|m| match m {
            SendType::RawBuffer(rb) => Some(rb.header),
            SendType::VideoFrame(_) => panic!("translucent surface must not encode as AV1"),
            SendType::Object(_) => None,
        })
        .expect("translucent surface must fall back to speshka RawBuffer");
    server.session_mut().frame_backpressure.ack(
        raw_hdr_1.frame_seq,
        Instant::now(),
        FrameAckTelemetry::default(),
    );
    assert!(!server.is_surface_in_video_mode(translucent_sid));

    compositor::with_states(&translucent_surface, |surface_data| {
        let locked = surface_data.data_map.get::<LockedSurfaceState>().unwrap();
        let mut tracked = locked.0.lock().unwrap();
        tracked.dmabuf.readback_in_flight = Some(205);
    });
    let mut trans_edit = vec![0x80u8; 8 * 6 * 4];
    for px in trans_edit.as_chunks_mut::<4>().0 {
        *px = [0x11, 0x22, 0x33, 0x80];
    }
    let key = server.vram_tile_cache.key();
    let mut expected_quad = vec![0u8; 128 * 128 * 4];
    for px in expected_quad.as_chunks_mut::<4>().0 {
        *px = [0x20, 0x40, 0x60, 0x80];
    }
    for y in 20..26usize {
        for x in 40..48usize {
            let off = (y * 128 + x) * 4;
            expected_quad[off..off + 4].copy_from_slice(&[0x11, 0x22, 0x33, 0x80]);
        }
    }
    let trans_hash = hash_quad_chaskey12_cpu(key, &expected_quad, 128, 128, 0, 0, true);
    server.on_dmabuf_readback_done(DmabufReadbackDone {
        job_id: 205,
        surface_id: translucent_sid,
        generation: trans_gen,
        metadata: meta,
        payload: Ok(DmabufReadbackPayload::Vulkan(VulkanFrameOutcome::Dirty(
            VulkanDirtyFrame {
                patches: vec![VulkanDirtyPatch {
                    quad_x: 0,
                    quad_y: 0,
                    quad_w: 128,
                    quad_h: 128,
                    rect: DmabufReadRect {
                        x: 40,
                        y: 20,
                        w: 8,
                        h: 6,
                    },
                    staging_offset: 0,
                    staging_len: trans_edit.len(),
                    solid_px: None,
                    all_opaque: false,
                    gpu_hash: Some(trans_hash),
                    cache_hit: false,
                }],
                packed_pixels: trans_edit,
                copy_rect: None,
                motion: VulkanMotionSummary::default(),
            },
        ))),
    });
    server.drain_pending_encode(&mut event_loop);
    let trans_msgs_2 = drain_msgs();
    let raw_hdr_2 = trans_msgs_2
        .into_iter()
        .find_map(|m| match m {
            SendType::RawBuffer(rb) => Some(rb.header),
            SendType::VideoFrame(_) => panic!("translucent surface must stay on speshka"),
            SendType::Object(_) => None,
        })
        .expect("translucent partial edit must emit speshka RawBuffer");
    assert!(raw_hdr_2.incremental);
    assert_eq!(
        raw_hdr_2.tile_rects,
        vec![TileRect {
            x: 40,
            y: 20,
            w: 8,
            h: 6,
        }]
    );
    assert_eq!(server.vram_tile_cache.occupied(), 1);
    assert!(
        server
            .vram_tile_cache
            .probe(trans_hash, true, CACHE_QUALITY_LOSSLESS, 128, 128)
    );
    assert_eq!(server.host_quad_mirror.len(), 1);
}
