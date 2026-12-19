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

//! Mock Wayland host integration tests for `wprs_shadow::wayland`.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;

use wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_buffer_params_v1;
use wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1;
use wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_v1;
use wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_manager_v1;
use wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_surface_v1;
use wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_timeline_v1;
use wayland_protocols::wp::viewporter::server::wp_viewport;
use wayland_protocols::wp::viewporter::server::wp_viewporter;
use wayland_protocols::xdg::shell::server::xdg_surface;
use wayland_protocols::xdg::shell::server::xdg_toplevel;
use wayland_protocols::xdg::shell::server::xdg_wm_base;
use wayland_server::Client;
use wayland_server::DataInit;
use wayland_server::Dispatch;
use wayland_server::Display;
use wayland_server::DisplayHandle;
use wayland_server::GlobalDispatch;
use wayland_server::New;
use wayland_server::Resource;
use wayland_server::backend::ClientData;
use wayland_server::backend::ClientId;
use wayland_server::backend::DisconnectReason;
use wayland_server::backend::ObjectId;
use wayland_server::protocol::wl_buffer;
use wayland_server::protocol::wl_callback;
use wayland_server::protocol::wl_compositor;
use wayland_server::protocol::wl_keyboard;
use wayland_server::protocol::wl_pointer;
use wayland_server::protocol::wl_region;
use wayland_server::protocol::wl_seat;
use wayland_server::protocol::wl_shm;
use wayland_server::protocol::wl_shm_pool;
use wayland_server::protocol::wl_subcompositor;
use wayland_server::protocol::wl_subsurface;
use wayland_server::protocol::wl_surface;
use wayland_server::protocol::wl_touch;
use wprs_shadow::gpu::DRM_FORMAT_MOD_LINEAR;
use wprs_shadow::pipewire::DmaBufPlane;
use wprs_shadow::pipewire::FrameSyncTimeline;
use wprs_shadow::portal::PortalStream;
use wprs_shadow::spa_pod::CursorBitmap;
use wprs_shadow::spa_pod::DamageRect;
use wprs_shadow::spa_pod::MetaCursor;
use wprs_shadow::spa_pod::PixelFormat;
use wprs_shadow::syncobj::BufferLease;
use wprs_shadow::syncobj::ReleaseDisposition;
use wprs_shadow::wayland::DmabufPresentOutcome;
use wprs_shadow::wayland::WaylandEvent;
use wprs_shadow::wayland::WaylandState;

const HOST_MAIN_DEV: u64 = 0xe280;
const TILED_MODIFIER: u64 = 0x0100_0000_0000_0001;

struct TestClientData;

impl ClientData for TestClientData {
    fn initialized(&self, _client_id: ClientId) {}
    fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
}

#[derive(Default)]
struct HostLog {
    toplevel_titles: Vec<String>,
    toplevel_app_ids: Vec<String>,
    subsurface_desync_count: usize,
    subsurface_positions: Vec<(i32, i32)>,
    subsurface_commits: usize,
    subsurface_null_attaches: usize,
    subsurface_empty_input_region_set: bool,
    parent_damage_rects: Vec<(i32, i32, i32, i32)>,
    syncobj_acquire_points: Vec<u64>,
    syncobj_release_points: Vec<u64>,
    syncobj_surfaces_destroyed: usize,
    dmabuf_planes_added: usize,
    dmabuf_create_immed_count: usize,
}

enum HostCommand {
    InjectInputAndClose,
}

struct MockHostState {
    log: Arc<Mutex<HostLog>>,
    subsurface_ids: HashSet<ObjectId>,
    non_empty_regions: HashSet<ObjectId>,
    parent_surface: Option<wl_surface::WlSurface>,
    toplevel: Option<xdg_toplevel::XdgToplevel>,
    pointer: Option<wl_pointer::WlPointer>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    touch: Option<wl_touch::WlTouch>,
    next_serial: u32,
}

impl MockHostState {
    fn next_serial(&mut self) -> u32 {
        self.next_serial += 1;
        self.next_serial
    }
}

fn create_format_table_file() -> (OwnedFd, u32) {
    let mut rand = [0u8; 8];
    getrandom::fill(&mut rand).expect("getrandom");
    let id = u64::from_ne_bytes(rand);
    let path = env::temp_dir().join(format!("wprs-shadow-dmabuf-table-{id}.bin"));
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .expect("create format table file");
    let _ = std::fs::remove_file(&path);

    let mut table = Vec::new();
    for modifier in [DRM_FORMAT_MOD_LINEAR, TILED_MODIFIER] {
        table.extend_from_slice(&PixelFormat::Bgra.to_drm_fourcc().to_ne_bytes());
        table.extend_from_slice(&0u32.to_ne_bytes());
        table.extend_from_slice(&modifier.to_ne_bytes());
    }
    file.write_all(&table).expect("write format table");
    let size = table.len() as u32;
    (OwnedFd::from(file), size)
}

impl GlobalDispatch<wl_compositor::WlCompositor, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<wl_compositor::WlCompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<wl_compositor::WlCompositor, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_compositor::WlCompositor,
        request: wl_compositor::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wl_compositor::Request::CreateSurface { id } => {
                data_init.init(id, ());
            },
            wl_compositor::Request::CreateRegion { id } => {
                data_init.init(id, ());
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_region::WlRegion, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &wl_region::WlRegion,
        request: wl_region::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, wl_region::Request::Add { .. }) {
            state.non_empty_regions.insert(resource.id());
        }
    }
}

impl Dispatch<wl_surface::WlSurface, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &wl_surface::WlSurface,
        request: wl_surface::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let is_sub = state.subsurface_ids.contains(&resource.id());
        match request {
            wl_surface::Request::Attach { buffer, .. } => {
                if is_sub && buffer.is_none() {
                    state.log.lock().expect("lock").subsurface_null_attaches += 1;
                }
            },
            wl_surface::Request::DamageBuffer {
                x,
                y,
                width,
                height,
            } => {
                if !is_sub {
                    state
                        .log
                        .lock()
                        .expect("lock")
                        .parent_damage_rects
                        .push((x, y, width, height));
                }
            },
            wl_surface::Request::SetInputRegion { region } => {
                if is_sub
                    && let Some(reg) = region
                    && !state.non_empty_regions.contains(&reg.id())
                {
                    state
                        .log
                        .lock()
                        .expect("lock")
                        .subsurface_empty_input_region_set = true;
                }
            },
            wl_surface::Request::Frame { callback } => {
                let cb = data_init.init(callback, ());
                cb.done(0);
            },
            wl_surface::Request::Commit if is_sub => {
                state.log.lock().expect("lock").subsurface_commits += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_callback::WlCallback, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_callback::WlCallback,
        _request: wl_callback::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<wl_subcompositor::WlSubcompositor, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<wl_subcompositor::WlSubcompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<wl_subcompositor::WlSubcompositor, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &wl_subcompositor::WlSubcompositor,
        request: wl_subcompositor::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_subcompositor::Request::GetSubsurface { id, surface, .. } = request {
            state.subsurface_ids.insert(surface.id());
            data_init.init(id, ());
        }
    }
}

impl Dispatch<wl_subsurface::WlSubsurface, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &wl_subsurface::WlSubsurface,
        request: wl_subsurface::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wl_subsurface::Request::SetDesync => {
                state.log.lock().expect("lock").subsurface_desync_count += 1;
            },
            wl_subsurface::Request::SetPosition { x, y } => {
                state
                    .log
                    .lock()
                    .expect("lock")
                    .subsurface_positions
                    .push((x, y));
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<wl_shm::WlShm, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<wl_shm::WlShm>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let shm = data_init.init(resource, ());
        shm.format(wl_shm::Format::Argb8888);
        shm.format(wl_shm::Format::Xrgb8888);
        shm.format(wl_shm::Format::Abgr8888);
        shm.format(wl_shm::Format::Xbgr8888);
    }
}

impl Dispatch<wl_shm::WlShm, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_shm::WlShm,
        request: wl_shm::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_shm::Request::CreatePool { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl Dispatch<wl_shm_pool::WlShmPool, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_shm_pool::WlShmPool,
        request: wl_shm_pool::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_shm_pool::Request::CreateBuffer { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl Dispatch<wl_buffer::WlBuffer, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_buffer::WlBuffer,
        _request: wl_buffer::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<xdg_wm_base::XdgWmBase, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<xdg_wm_base::XdgWmBase>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &xdg_wm_base::XdgWmBase,
        request: xdg_wm_base::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let xdg_wm_base::Request::GetXdgSurface { id, surface } = request {
            state.parent_surface = Some(surface);
            data_init.init(id, ());
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &xdg_surface::XdgSurface,
        request: xdg_surface::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let xdg_surface::Request::GetToplevel { id } = request {
            let toplevel = data_init.init(id, ());
            let serial = state.next_serial();
            toplevel.configure(1280, 720, Vec::new());
            resource.configure(serial);
            state.toplevel = Some(toplevel);
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &xdg_toplevel::XdgToplevel,
        request: xdg_toplevel::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_toplevel::Request::SetTitle { title } => {
                state.log.lock().expect("lock").toplevel_titles.push(title);
            },
            xdg_toplevel::Request::SetAppId { app_id } => {
                state
                    .log
                    .lock()
                    .expect("lock")
                    .toplevel_app_ids
                    .push(app_id);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<wl_seat::WlSeat, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<wl_seat::WlSeat>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let seat = data_init.init(resource, ());
        seat.name("seat0".to_string());
        seat.capabilities(
            wl_seat::Capability::Pointer
                | wl_seat::Capability::Keyboard
                | wl_seat::Capability::Touch,
        );
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &wl_seat::WlSeat,
        request: wl_seat::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wl_seat::Request::GetPointer { id } => {
                state.pointer = Some(data_init.init(id, ()));
            },
            wl_seat::Request::GetKeyboard { id } => {
                state.keyboard = Some(data_init.init(id, ()));
            },
            wl_seat::Request::GetTouch { id } => {
                state.touch = Some(data_init.init(id, ()));
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_pointer::WlPointer,
        _request: wl_pointer::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_keyboard::WlKeyboard,
        _request: wl_keyboard::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl Dispatch<wl_touch::WlTouch, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wl_touch::WlTouch,
        _request: wl_touch::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1,
        request: zwp_linux_dmabuf_v1::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_linux_dmabuf_v1::Request::CreateParams { params_id } => {
                data_init.init(params_id, ());
            },
            zwp_linux_dmabuf_v1::Request::GetDefaultFeedback { id }
            | zwp_linux_dmabuf_v1::Request::GetSurfaceFeedback { id, .. } => {
                let fb = data_init.init(id, ());
                let (table_fd, table_size) = create_format_table_file();
                let dev_bytes = HOST_MAIN_DEV.to_ne_bytes().to_vec();
                let indices: Vec<u8> = [0u16, 1u16]
                    .into_iter()
                    .flat_map(u16::to_ne_bytes)
                    .collect();
                fb.main_device(dev_bytes.clone());
                fb.format_table(table_fd.as_fd(), table_size);
                fb.tranche_target_device(dev_bytes);
                fb.tranche_flags(zwp_linux_dmabuf_feedback_v1::TrancheFlags::empty());
                fb.tranche_formats(indices);
                fb.tranche_done();
                fb.done();
            },
            _ => {},
        }
    }
}

impl Dispatch<zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1,
        _request: zwp_linux_dmabuf_feedback_v1::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl Dispatch<zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1,
        request: zwp_linux_buffer_params_v1::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_linux_buffer_params_v1::Request::Add { .. } => {
                state.log.lock().expect("lock").dmabuf_planes_added += 1;
            },
            zwp_linux_buffer_params_v1::Request::CreateImmed { buffer_id, .. } => {
                state.log.lock().expect("lock").dmabuf_create_immed_count += 1;
                data_init.init(buffer_id, ());
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1, ()>
    for MockHostState
{
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1,
        request: wp_linux_drm_syncobj_manager_v1::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_linux_drm_syncobj_manager_v1::Request::GetSurface { id, .. } => {
                data_init.init(id, ());
            },
            wp_linux_drm_syncobj_manager_v1::Request::ImportTimeline { id, .. } => {
                data_init.init(id, ());
            },
            _ => {},
        }
    }
}

impl Dispatch<wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1,
        request: wp_linux_drm_syncobj_surface_v1::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_linux_drm_syncobj_surface_v1::Request::SetAcquirePoint {
                point_hi,
                point_lo,
                ..
            } => {
                let point = (u64::from(point_hi) << 32) | u64::from(point_lo);
                state
                    .log
                    .lock()
                    .expect("lock")
                    .syncobj_acquire_points
                    .push(point);
            },
            wp_linux_drm_syncobj_surface_v1::Request::SetReleasePoint {
                point_hi,
                point_lo,
                ..
            } => {
                let point = (u64::from(point_hi) << 32) | u64::from(point_lo);
                state
                    .log
                    .lock()
                    .expect("lock")
                    .syncobj_release_points
                    .push(point);
            },
            wp_linux_drm_syncobj_surface_v1::Request::Destroy => {
                state.log.lock().expect("lock").syncobj_surfaces_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1,
        _request: wp_linux_drm_syncobj_timeline_v1::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<wp_viewporter::WpViewporter, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _handle: &DisplayHandle,
        _client: &Client,
        resource: New<wp_viewporter::WpViewporter>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<wp_viewporter::WpViewporter, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wp_viewporter::WpViewporter,
        request: wp_viewporter::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wp_viewporter::Request::GetViewport { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl Dispatch<wp_viewport::WpViewport, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &wp_viewport::WpViewport,
        _request: wp_viewport::Request,
        _data: &(),
        _dhandle: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

struct MockWaylandServer {
    stop: Arc<AtomicBool>,
    cmd_tx: mpsc::Sender<HostCommand>,
    log: Arc<Mutex<HostLog>>,
    thread: Option<JoinHandle<()>>,
}

impl MockWaylandServer {
    fn spawn() -> (Self, UnixStream) {
        let (server_sock, client_sock) = UnixStream::pair().expect("unix socket pair");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let log = Arc::new(Mutex::new(HostLog::default()));
        let log_bg = Arc::clone(&log);
        let (cmd_tx, cmd_rx) = mpsc::channel();

        let thread = thread::spawn(move || {
            let mut display: Display<MockHostState> = Display::new().expect("display");
            let dh = display.handle();
            dh.create_global::<MockHostState, wl_compositor::WlCompositor, _>(4, ());
            dh.create_global::<MockHostState, wl_subcompositor::WlSubcompositor, _>(1, ());
            dh.create_global::<MockHostState, wl_shm::WlShm, _>(1, ());
            dh.create_global::<MockHostState, xdg_wm_base::XdgWmBase, _>(3, ());
            dh.create_global::<MockHostState, wl_seat::WlSeat, _>(7, ());
            dh.create_global::<MockHostState, zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1, _>(4, ());
            dh.create_global::<
                MockHostState,
                wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1,
                _,
            >(1, ());
            dh.create_global::<MockHostState, wp_viewporter::WpViewporter, _>(1, ());

            display
                .handle()
                .insert_client(server_sock, Arc::new(TestClientData))
                .expect("insert client");

            let mut state = MockHostState {
                log: log_bg,
                subsurface_ids: HashSet::new(),
                non_empty_regions: HashSet::new(),
                parent_surface: None,
                toplevel: None,
                pointer: None,
                keyboard: None,
                touch: None,
                next_serial: 1,
            };

            while !stop_bg.load(Ordering::Relaxed) {
                while let Ok(cmd) = cmd_rx.try_recv() {
                    match cmd {
                        HostCommand::InjectInputAndClose => {
                            let surf = state.parent_surface.clone().expect("parent surface");
                            if let Some(ptr) = state.pointer.clone() {
                                let s1 = state.next_serial();
                                ptr.enter(s1, &surf, 100.0, 200.0);
                                ptr.motion(10, 150.0, 250.0);
                                let s2 = state.next_serial();
                                ptr.button(s2, 11, 272, wl_pointer::ButtonState::Pressed);
                                ptr.axis_discrete(wl_pointer::Axis::VerticalScroll, 1);
                                ptr.frame();
                            }
                            if let Some(kbd) = state.keyboard.clone() {
                                let s1 = state.next_serial();
                                kbd.enter(s1, &surf, Vec::new());
                                let s2 = state.next_serial();
                                kbd.key(s2, 12, 30, wl_keyboard::KeyState::Pressed);
                                let s3 = state.next_serial();
                                kbd.leave(s3, &surf);
                            }
                            if let Some(touch) = state.touch.clone() {
                                let s1 = state.next_serial();
                                touch.down(s1, 13, &surf, 5, 300.0, 400.0);
                                touch.frame();
                                touch.motion(14, 5, 310.0, 410.0);
                                touch.frame();
                                let s2 = state.next_serial();
                                touch.up(s2, 15, 5);
                                touch.frame();
                            }
                            if let Some(tl) = state.toplevel.clone() {
                                tl.close();
                            }
                        },
                    }
                }
                let _ = display.dispatch_clients(&mut state);
                let _ = display.flush_clients();
                thread::sleep(Duration::from_millis(2));
            }
        });

        (
            Self {
                stop,
                cmd_tx,
                log,
                thread: Some(thread),
            },
            client_sock,
        )
    }
}

impl Drop for MockWaylandServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.thread.take() {
            let _ = join.join();
        }
    }
}

fn dummy_fd() -> OwnedFd {
    let (a, _b) = UnixStream::pair().expect("dummy fd");
    OwnedFd::from(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_wayland_host_exercises_dmabuf_syncobj_shm_cursor_subsurface_and_input() {
        let (server, client_sock) = MockWaylandServer::spawn();
        let (mut state, _conn, mut queue) =
            WaylandState::connect_socket(client_sock, false).expect("connect mock Wayland host");

        let caps = state.capabilities();
        assert_eq!(caps.dmabuf_version, Some(4));
        assert!(caps.syncobj_supported);
        assert_eq!(caps.host_main_device, Some(HOST_MAIN_DEV));
        assert_eq!(
            caps.dmabuf_modifiers_for_supported_formats(),
            vec![DRM_FORMAT_MOD_LINEAR, TILED_MODIFIER]
        );

        let stream = PortalStream {
            node_id: 77,
            object_serial: Some(7700),
            id: Some("DP-1".to_string()),
            mapping_id: Some("map-dp1".to_string()),
            position: Some((0, 0)),
            size: Some((1280, 720)),
            source_type: Some(1),
        };
        state.open_stream_window(&stream).expect("open window");
        // Receive initial xdg_surface.configure.
        queue.roundtrip(&mut state).expect("configure roundtrip");

        // 1. Zero-copy DMA-BUF with explicit syncobj timeline points.
        let lease = BufferLease {
            stream_id: 77,
            buffer_token: 1,
            generation: 1,
        };
        let dmabuf_outcome = state
            .present_dmabuf_frame(
                77,
                lease,
                PixelFormat::Bgra,
                1280,
                720,
                TILED_MODIFIER,
                Some(HOST_MAIN_DEV),
                &[DmaBufPlane {
                    fd: dummy_fd(),
                    offset: 0,
                    stride: 1280 * 4,
                }],
                &[DamageRect {
                    x: 10,
                    y: 20,
                    width: 100,
                    height: 50,
                }],
                Some(&FrameSyncTimeline {
                    acquire_fd: dummy_fd(),
                    release_fd: dummy_fd(),
                    acquire_point: 11,
                    release_point: 12,
                }),
            )
            .expect("present dmabuf");
        assert_eq!(dmabuf_outcome, DmabufPresentOutcome::Presented);

        // Explicit sync immediately emits ScheduledExternally release.
        let evs = state.drain_events();
        assert!(evs.iter().any(|e| matches!(
            e,
            WaylandEvent::ReleaseBuffer(rel)
                if rel.lease == lease && rel.disposition == ReleaseDisposition::ScheduledExternally
        )));

        // 2. Cross-GPU tiled DMA-BUF rejected cleanly.
        let cross_gpu = state
            .present_dmabuf_frame(
                77,
                BufferLease {
                    stream_id: 77,
                    buffer_token: 2,
                    generation: 1,
                },
                PixelFormat::Bgra,
                1280,
                720,
                TILED_MODIFIER,
                Some(0x9999),
                &[DmaBufPlane {
                    fd: dummy_fd(),
                    offset: 0,
                    stride: 1280 * 4,
                }],
                &[],
                None,
            )
            .expect("cross gpu check");
        assert_eq!(cross_gpu, DmabufPresentOutcome::RejectedCrossGpu);

        // 3. Subsequent SHM frame must destroy wp_linux_drm_syncobj_surface_v1 first.
        state
            .present_shm_frame(
                77,
                PixelFormat::Bgra,
                16,
                16,
                64,
                vec![0xff; 16 * 64],
                vec![DamageRect {
                    x: -5,
                    y: 2,
                    width: 10,
                    height: 4,
                }],
            )
            .expect("present shm");

        // 4. Divergent remote cursor subsurface show -> hide.
        state.update_remote_cursor(
            77,
            MetaCursor {
                id: 1,
                flags: 0,
                x: 8,
                y: 8,
                hotspot_x: 1,
                hotspot_y: 2,
                bitmap: Some(CursorBitmap::Image {
                    format: PixelFormat::Bgra,
                    width: 4,
                    height: 4,
                    stride: 16,
                    pixels: vec![0xaa; 64],
                }),
            },
            true,
        );
        assert!(state.is_cursor_subsurface_mapped(77));
        state.set_cursor_subsurface_visible(77, false);
        assert!(!state.is_cursor_subsurface_mapped(77));

        queue.roundtrip(&mut state).expect("flush presentation");

        {
            let log = server.log.lock().expect("lock");
            assert_eq!(log.toplevel_titles, vec!["wprs-shadow: DP-1"]);
            assert_eq!(log.toplevel_app_ids, vec!["org.wprs.shadow"]);
            assert_eq!(log.subsurface_desync_count, 1);
            assert!(log.subsurface_empty_input_region_set);
            assert_eq!(log.dmabuf_planes_added, 1);
            assert_eq!(log.dmabuf_create_immed_count, 1);
            assert_eq!(log.syncobj_acquire_points, vec![11]);
            assert_eq!(log.syncobj_release_points, vec![12]);
            assert_eq!(log.syncobj_surfaces_destroyed, 1);
            assert_eq!(
                log.parent_damage_rects,
                vec![(10, 20, 100, 50), (0, 2, 5, 4)]
            );
            assert!(!log.subsurface_positions.is_empty());
            assert_eq!(log.subsurface_null_attaches, 1);
        }

        // 5. Server sends pointer, keyboard, touch, and close events.
        server
            .cmd_tx
            .send(HostCommand::InjectInputAndClose)
            .expect("send inject cmd");
        // Two roundtrips guarantee the background thread processes the command and flushes events.
        thread::sleep(Duration::from_millis(10));
        queue.roundtrip(&mut state).expect("input roundtrip 1");
        queue.roundtrip(&mut state).expect("input roundtrip 2");

        let events = state.drain_events();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, WaylandEvent::PointerEnter { stream_id: 77, .. }))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, WaylandEvent::PointerMotion { stream_id: 77, .. }))
        );
        assert!(events.iter().any(|e| matches!(
            e,
            WaylandEvent::PointerButton {
                stream_id: 77,
                button: 272,
                pressed: true,
            }
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            WaylandEvent::PointerAxis { stream_id: 77, plan } if plan.discrete == Some((0, 120))
        )));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, WaylandEvent::KeyboardEnter { stream_id: 77 }))
        );
        assert!(events.iter().any(|e| matches!(
            e,
            WaylandEvent::KeyboardKey {
                evdev_key: 30,
                pressed: true,
            }
        )));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, WaylandEvent::KeyboardLeave))
        );
        assert!(events.iter().any(|e| matches!(
            e,
            WaylandEvent::TouchDown {
                stream_id: 77,
                touch_id: 5,
                ..
            }
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            WaylandEvent::TouchMotion {
                stream_id: 77,
                touch_id: 5,
                ..
            }
        )));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, WaylandEvent::TouchUp { touch_id: 5 }))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, WaylandEvent::WindowClosed { stream_id: 77 }))
        );
    }
}
