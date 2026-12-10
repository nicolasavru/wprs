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

#[cfg(not(miri))]
use std::collections::HashMap;
#[cfg(not(miri))]
use std::collections::HashSet;
#[cfg(not(miri))]
use std::num::NonZeroU32;
#[cfg(not(miri))]
use std::os::fd::OwnedFd;
#[cfg(not(miri))]
use std::os::unix::net::UnixStream;
#[cfg(not(miri))]
use std::sync::Arc;
#[cfg(not(miri))]
use std::sync::atomic::AtomicBool;
#[cfg(not(miri))]
use std::sync::atomic::Ordering;

#[cfg(not(miri))]
use sctk_adwaita::AdwaitaFrame;
#[cfg(not(miri))]
use sctk_adwaita::FrameConfig;
#[cfg(not(miri))]
use sctk_adwaita::theme::ColorTheme;
#[cfg(not(miri))]
use smithay::backend::input::InputTime;
#[cfg(not(miri))]
use smithay::backend::renderer::utils::on_commit_buffer_handler;
#[cfg(not(miri))]
use smithay::input::Seat as ServerSeat;
#[cfg(not(miri))]
use smithay::input::SeatHandler as ServerSeatHandler;
#[cfg(not(miri))]
use smithay::input::SeatState as ServerSeatState;
#[cfg(not(miri))]
use smithay::input::pointer::MotionEvent;
#[cfg(not(miri))]
use smithay::output::Mode as OutputMode;
#[cfg(not(miri))]
use smithay::output::Output as ServerOutput;
#[cfg(not(miri))]
use smithay::output::PhysicalProperties;
#[cfg(not(miri))]
use smithay::output::Scale as OutputScale;
#[cfg(not(miri))]
use smithay::output::Subpixel;
#[cfg(not(miri))]
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as ServerDecoMode;
#[cfg(not(miri))]
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::State as ServerToplevelState;
#[cfg(not(miri))]
use smithay::reexports::wayland_server::Client as ServerClient;
#[cfg(not(miri))]
use smithay::reexports::wayland_server::Display;
#[cfg(not(miri))]
use smithay::reexports::wayland_server::Resource;
#[cfg(not(miri))]
use smithay::reexports::wayland_server::backend::ClientData;
#[cfg(not(miri))]
use smithay::reexports::wayland_server::backend::ClientId;
#[cfg(not(miri))]
use smithay::reexports::wayland_server::backend::DisconnectReason;
#[cfg(not(miri))]
use smithay::reexports::wayland_server::backend::ObjectId as ServerObjectId;
#[cfg(not(miri))]
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as ServerWlBuffer;
#[cfg(not(miri))]
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat as ServerWlSeat;
#[cfg(not(miri))]
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
#[cfg(not(miri))]
use smithay::utils::Logical;
#[cfg(not(miri))]
use smithay::utils::Rectangle;
#[cfg(not(miri))]
use smithay::utils::SERIAL_COUNTER;
#[cfg(not(miri))]
use smithay::utils::Serial as ServerSerial;
#[cfg(not(miri))]
use smithay::utils::Transform as ServerTransform;
#[cfg(not(miri))]
use smithay::wayland::buffer::BufferHandler as ServerBufferHandler;
#[cfg(not(miri))]
use smithay::wayland::compositor as server_compositor;
#[cfg(not(miri))]
use smithay::wayland::compositor::BufferAssignment;
#[cfg(not(miri))]
use smithay::wayland::compositor::CompositorClientState;
#[cfg(not(miri))]
use smithay::wayland::compositor::CompositorHandler as ServerCompositorHandler;
#[cfg(not(miri))]
use smithay::wayland::compositor::CompositorState as ServerCompositorState;
#[cfg(not(miri))]
use smithay::wayland::compositor::SubsurfaceCachedState;
#[cfg(not(miri))]
use smithay::wayland::compositor::SurfaceAttributes;
#[cfg(not(miri))]
use smithay::wayland::compositor::TraversalAction;
#[cfg(not(miri))]
use smithay::wayland::output::OutputHandler as ServerOutputHandler;
#[cfg(not(miri))]
use smithay::wayland::output::OutputManagerState;
#[cfg(not(miri))]
use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
#[cfg(not(miri))]
use smithay::wayland::selection::SelectionHandler as ServerSelectionHandler;
#[cfg(not(miri))]
use smithay::wayland::selection::SelectionSource;
#[cfg(not(miri))]
use smithay::wayland::selection::SelectionTarget;
#[cfg(not(miri))]
use smithay::wayland::selection::data_device::DataDeviceHandler as ServerDataDeviceHandler;
#[cfg(not(miri))]
use smithay::wayland::selection::data_device::DataDeviceState as ServerDataDeviceState;
#[cfg(not(miri))]
use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
#[cfg(not(miri))]
use smithay::wayland::selection::primary_selection::PrimarySelectionHandler as ServerPrimarySelectionHandler;
#[cfg(not(miri))]
use smithay::wayland::selection::primary_selection::PrimarySelectionState as ServerPrimarySelectionState;
#[cfg(not(miri))]
use smithay::wayland::shell::xdg::PopupSurface;
#[cfg(not(miri))]
use smithay::wayland::shell::xdg::PositionerState;
#[cfg(not(miri))]
use smithay::wayland::shell::xdg::SurfaceCachedState as XdgSurfaceCachedState;
#[cfg(not(miri))]
use smithay::wayland::shell::xdg::ToplevelSurface;
#[cfg(not(miri))]
use smithay::wayland::shell::xdg::XdgShellHandler;
#[cfg(not(miri))]
use smithay::wayland::shell::xdg::XdgShellState;
#[cfg(not(miri))]
use smithay::wayland::shell::xdg::decoration::XdgDecorationHandler;
#[cfg(not(miri))]
use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
#[cfg(not(miri))]
use smithay::wayland::shm::ShmHandler as ServerShmHandler;
#[cfg(not(miri))]
use smithay::wayland::shm::ShmState as ServerShmState;
#[cfg(not(miri))]
use smithay::wayland::shm::with_buffer_contents;
#[cfg(not(miri))]
use smithay_client_toolkit::compositor::CompositorHandler;
#[cfg(not(miri))]
use smithay_client_toolkit::compositor::CompositorState;
#[cfg(not(miri))]
use smithay_client_toolkit::output::OutputHandler;
#[cfg(not(miri))]
use smithay_client_toolkit::output::OutputState;
#[cfg(not(miri))]
use smithay_client_toolkit::reexports::client::Dispatch;
#[cfg(not(miri))]
use smithay_client_toolkit::reexports::client::EventQueue;
#[cfg(not(miri))]
use smithay_client_toolkit::reexports::client::QueueHandle;
#[cfg(not(miri))]
use smithay_client_toolkit::reexports::client::backend::ObjectId;
#[cfg(not(miri))]
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
#[cfg(not(miri))]
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
#[cfg(not(miri))]
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as ClientTransform;
#[cfg(not(miri))]
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
#[cfg(not(miri))]
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
#[cfg(not(miri))]
use smithay_client_toolkit::reexports::csd_frame::WindowManagerCapabilities;
#[cfg(not(miri))]
use smithay_client_toolkit::reexports::csd_frame::WindowState;
#[cfg(not(miri))]
use smithay_client_toolkit::registry::ProvidesRegistryState;
#[cfg(not(miri))]
use smithay_client_toolkit::registry::RegistryState;
#[cfg(not(miri))]
use smithay_client_toolkit::registry_handlers;
#[cfg(not(miri))]
use smithay_client_toolkit::seat::Capability;
#[cfg(not(miri))]
use smithay_client_toolkit::seat::SeatHandler;
#[cfg(not(miri))]
use smithay_client_toolkit::seat::SeatState;
#[cfg(not(miri))]
use smithay_client_toolkit::seat::pointer::PointerHandler;
#[cfg(not(miri))]
use smithay_client_toolkit::shell::WaylandSurface;
#[cfg(not(miri))]
use smithay_client_toolkit::shell::xdg::XdgShell;
#[cfg(not(miri))]
use smithay_client_toolkit::shell::xdg::window::Window;
#[cfg(not(miri))]
use smithay_client_toolkit::shell::xdg::window::WindowConfigure;
#[cfg(not(miri))]
use smithay_client_toolkit::shell::xdg::window::WindowDecorations;
#[cfg(not(miri))]
use smithay_client_toolkit::shell::xdg::window::WindowHandler;
#[cfg(not(miri))]
use smithay_client_toolkit::shm::Shm;
#[cfg(not(miri))]
use smithay_client_toolkit::shm::ShmHandler;
#[cfg(not(miri))]
use smithay_client_toolkit::subcompositor::SubcompositorState;

use super::*;
#[cfg(not(miri))]
use crate::buffer_pointer::BufferPointer;

#[cfg(not(miri))]
#[derive(Default)]
struct TestClientData {
    compositor_state: CompositorClientState,
}

#[cfg(not(miri))]
impl ClientData for TestClientData {
    fn initialized(&self, _client_id: ClientId) {}
    fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
}

#[cfg(not(miri))]
#[derive(Debug, Clone)]
struct SurfaceSnapshot {
    surface: ServerWlSurface,
    parent: Option<ServerObjectId>,
    location: (i32, i32),
    buffer_scale: i32,
    height: i32,
    pool_len: usize,
    pixels: Vec<u8>,
    buffer_commits: usize,
}

#[cfg(not(miri))]
struct TestOuterHost {
    compositor_state: ServerCompositorState,
    shm_state: ServerShmState,
    xdg_shell_state: XdgShellState,
    _xdg_decoration_state: XdgDecorationState,
    seat_state: ServerSeatState<Self>,
    data_device_state: ServerDataDeviceState,
    primary_selection_state: ServerPrimarySelectionState,
    _output_manager_state: OutputManagerState,
    _output: Option<ServerOutput>,
    next_decoration_mode: ServerDecoMode,
    configure_activated: bool,
    toplevels: Vec<ToplevelSurface>,
    surfaces: HashMap<ServerObjectId, SurfaceSnapshot>,
    live_buffers: HashMap<ServerObjectId, ServerObjectId>,
    toplevel_geometries: HashMap<ServerObjectId, Rectangle<i32, Logical>>,
}

#[cfg(not(miri))]
impl TestOuterHost {
    fn new(dh: &smithay::reexports::wayland_server::DisplayHandle) -> (Self, ServerSeat<Self>) {
        let mut seat_state = ServerSeatState::new();
        let mut seat = seat_state.new_wl_seat(dh, "seat0");
        let _ = seat.add_keyboard(Default::default(), 200, 25).unwrap();
        let _ = seat.add_pointer();

        let output = ServerOutput::new(
            "TEST-1".to_owned(),
            PhysicalProperties {
                size: (300, 200).into(),
                subpixel: Subpixel::Unknown,
                make: "test".to_owned(),
                model: "test".to_owned(),
                serial_number: String::new(),
            },
        );
        let mode = OutputMode {
            size: (1920, 1080).into(),
            refresh: 60_000,
        };
        output.change_current_state(
            Some(mode),
            Some(ServerTransform::Normal),
            Some(OutputScale::Integer(1)),
            Some((0, 0).into()),
        );
        output.set_preferred(mode);
        output.create_global::<Self>(dh);

        let host = Self {
            compositor_state: ServerCompositorState::new_v6::<Self>(dh),
            shm_state: ServerShmState::new::<Self>(dh, Vec::new()),
            xdg_shell_state: XdgShellState::new::<Self>(dh),
            _xdg_decoration_state: XdgDecorationState::new::<Self>(dh),
            seat_state,
            data_device_state: ServerDataDeviceState::new::<Self>(dh),
            primary_selection_state: ServerPrimarySelectionState::new::<Self>(dh),
            _output_manager_state: OutputManagerState::new_with_xdg_output::<Self>(dh),
            _output: Some(output),
            next_decoration_mode: ServerDecoMode::ClientSide,
            configure_activated: true,
            toplevels: Vec::new(),
            surfaces: HashMap::new(),
            live_buffers: HashMap::new(),
            toplevel_geometries: HashMap::new(),
        };
        (host, seat)
    }

    fn child_snapshots(&self, parent_id: &ServerObjectId) -> Vec<&SurfaceSnapshot> {
        self.surfaces
            .values()
            .filter(|snap| snap.parent.as_ref() == Some(parent_id))
            .collect()
    }

    fn header_snapshot(&self, parent_id: &ServerObjectId) -> Option<&SurfaceSnapshot> {
        self.child_snapshots(parent_id)
            .into_iter()
            .find(|snap| snap.location.1 == -35 && (-1..=0).contains(&snap.location.0))
    }

    fn live_buffers_for_children(&self, parent_id: &ServerObjectId) -> usize {
        let child_ids: HashSet<&ServerObjectId> = self
            .surfaces
            .iter()
            .filter_map(|(id, snap)| (snap.parent.as_ref() == Some(parent_id)).then_some(id))
            .collect();
        self.live_buffers
            .values()
            .filter(|surf_id| child_ids.contains(surf_id))
            .count()
    }

    fn record_committed_tree(&mut self, root: &ServerWlSurface) {
        if server_compositor::is_sync_subsurface(root) {
            return;
        }
        let root_parent = server_compositor::get_parent(root).map(|p| p.id());
        server_compositor::with_surface_tree_upward(
            root,
            root_parent,
            |surf, _, _| TraversalAction::DoChildren(Some(surf.id())),
            |surf, states, parent| {
                let parent = parent.clone();
                let location = if parent.is_some() {
                    let mut guard = states.cached_state.get::<SubsurfaceCachedState>();
                    let loc = guard.current().location;
                    (loc.x, loc.y)
                } else {
                    (0, 0)
                };
                let mut attrs_guard = states.cached_state.get::<SurfaceAttributes>();
                let attrs = attrs_guard.current();
                let buffer_scale = attrs.buffer_scale;
                if let Some(BufferAssignment::NewBuffer(buf)) = &attrs.buffer {
                    let sid = surf.id();
                    self.live_buffers.insert(buf.id(), sid.clone());
                    let (height, pool_len, pixels) =
                        with_buffer_contents(buf, |ptr, pool_len, spec| {
                            if ptr.is_null() {
                                return (spec.height, pool_len, Vec::new());
                            }
                            let byte_len = (spec.height.max(0) as usize)
                                .saturating_mul(spec.stride.max(0) as usize);
                            let start = (spec.offset.max(0) as usize).min(pool_len);
                            let end = start.saturating_add(byte_len).min(pool_len);
                            // SAFETY: `ptr` is checked non-null above, `u8`
                            // has alignment 1, and Smithay's
                            // `shm::with_buffer_contents` provides a single
                            // SHM mapping valid for reads of `pool_len` bytes
                            // for the duration of this closure; `pool` and its
                            // derived `BufferPointer`s do not outlive the
                            // closure.
                            let pool = unsafe { BufferPointer::new(&ptr, pool_len) };
                            let (_, tail) = pool.split_at(start);
                            let (region, _) = tail.split_at(end - start);
                            let mut pixels = vec![0u8; end - start];
                            region.copy_to_nonoverlapping(&mut pixels);
                            (spec.height, pool_len, pixels)
                        })
                        .unwrap_or((0, 0, Vec::new()));
                    let entry = self.surfaces.entry(sid).or_insert_with(|| SurfaceSnapshot {
                        surface: surf.clone(),
                        parent: parent.clone(),
                        location,
                        buffer_scale,
                        height,
                        pool_len,
                        pixels: Vec::new(),
                        buffer_commits: 0,
                    });
                    entry.parent = parent;
                    entry.location = location;
                    entry.buffer_scale = buffer_scale;
                    entry.height = height;
                    entry.pool_len = pool_len;
                    entry.pixels = pixels;
                    entry.buffer_commits += 1;
                } else if let Some(entry) = self.surfaces.get_mut(&surf.id()) {
                    entry.parent = parent;
                    entry.location = location;
                    entry.buffer_scale = buffer_scale;
                }
                drop(attrs_guard);
                if let Some(geom) = states
                    .cached_state
                    .get::<XdgSurfaceCachedState>()
                    .current()
                    .geometry
                {
                    self.toplevel_geometries.insert(surf.id(), geom);
                }
            },
            |_, _, _| true,
        );
    }
}

#[cfg(not(miri))]
impl ServerCompositorHandler for TestOuterHost {
    fn compositor_state(&mut self) -> &mut ServerCompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a ServerClient) -> &'a CompositorClientState {
        &client
            .get_data::<TestClientData>()
            .unwrap()
            .compositor_state
    }

    fn commit(&mut self, surface: &ServerWlSurface) {
        self.record_committed_tree(surface);
        on_commit_buffer_handler::<Self>(surface);
        if let Some(toplevel) = self
            .toplevels
            .iter()
            .find(|tl| tl.wl_surface() == surface)
            .cloned()
            && !toplevel.is_initial_configure_sent()
        {
            let mode = self.next_decoration_mode;
            let activated = self.configure_activated;
            toplevel.with_pending_state(|state| {
                state.decoration_mode = Some(mode);
                if activated {
                    state.states.set(ServerToplevelState::Activated);
                }
            });
            toplevel.send_configure();
        }
    }
}

#[cfg(not(miri))]
impl ServerBufferHandler for TestOuterHost {
    fn buffer_destroyed(&mut self, buffer: &ServerWlBuffer) {
        self.live_buffers.remove(&buffer.id());
    }
}

#[cfg(not(miri))]
impl ServerShmHandler for TestOuterHost {
    fn shm_state(&self) -> &ServerShmState {
        &self.shm_state
    }
}

#[cfg(not(miri))]
impl XdgShellHandler for TestOuterHost {
    fn xdg_shell_state(&mut self) -> &mut XdgShellState {
        &mut self.xdg_shell_state
    }

    fn new_toplevel(&mut self, surface: ToplevelSurface) {
        self.toplevels.push(surface);
    }

    fn new_popup(&mut self, _surface: PopupSurface, _positioner: PositionerState) {}

    fn grab(&mut self, _surface: PopupSurface, _seat: ServerWlSeat, _serial: ServerSerial) {}

    fn reposition_request(
        &mut self,
        _surface: PopupSurface,
        _positioner: PositionerState,
        _token: u32,
    ) {
    }
}

#[cfg(not(miri))]
impl XdgDecorationHandler for TestOuterHost {
    fn new_decoration(&mut self, _toplevel: ToplevelSurface) {}

    fn request_mode(&mut self, toplevel: ToplevelSurface, _mode: ServerDecoMode) {
        let mode = self.next_decoration_mode;
        let activated = self.configure_activated;
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(mode);
            if activated {
                state.states.set(ServerToplevelState::Activated);
            }
        });
        if toplevel.is_initial_configure_sent() {
            toplevel.send_configure();
        }
    }

    fn unset_mode(&mut self, _toplevel: ToplevelSurface) {}

    fn decoration_destroyed(&mut self, _toplevel: ToplevelSurface) {}
}

#[cfg(not(miri))]
impl ServerSeatHandler for TestOuterHost {
    type KeyboardFocus = ServerWlSurface;
    type PointerFocus = ServerWlSurface;
    type TouchFocus = ServerWlSurface;

    fn seat_state(&mut self) -> &mut ServerSeatState<Self> {
        &mut self.seat_state
    }
}

#[cfg(not(miri))]
impl PointerConstraintsHandler for TestOuterHost {}

#[cfg(not(miri))]
impl ServerSelectionHandler for TestOuterHost {
    type SelectionUserData = ();
    fn new_selection(
        &mut self,
        _ty: SelectionTarget,
        _source: Option<SelectionSource>,
        _seat: ServerSeat<Self>,
    ) {
    }
    fn send_selection(
        &mut self,
        _ty: SelectionTarget,
        _mime_type: String,
        _fd: OwnedFd,
        _seat: ServerSeat<Self>,
        _user_data: &Self::SelectionUserData,
    ) {
    }
}

#[cfg(not(miri))]
impl ServerDataDeviceHandler for TestOuterHost {
    fn data_device_state(&mut self) -> &mut ServerDataDeviceState {
        &mut self.data_device_state
    }
}

#[cfg(not(miri))]
impl WaylandDndGrabHandler for TestOuterHost {}

#[cfg(not(miri))]
impl ServerPrimarySelectionHandler for TestOuterHost {
    fn primary_selection_state(&mut self) -> &mut ServerPrimarySelectionState {
        &mut self.primary_selection_state
    }
}

#[cfg(not(miri))]
impl ServerOutputHandler for TestOuterHost {}

#[cfg(not(miri))]
smithay::delegate_dispatch2!(TestOuterHost);

#[cfg(not(miri))]
struct DirectFrameClient {
    registry_state: RegistryState,
    output_state: OutputState,
    seat_state: SeatState,
    shm: Shm,
    pointer: Option<WlPointer>,
    last_entered_surface: Option<WlSurface>,
}

#[cfg(not(miri))]
impl OutputHandler for DirectFrameClient {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlOutput) {}
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlOutput) {}
}

#[cfg(not(miri))]
impl CompositorHandler for DirectFrameClient {
    fn scale_factor_changed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &WlSurface,
        _: i32,
    ) {
    }
    fn transform_changed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &WlSurface,
        _: ClientTransform,
    ) {
    }
    fn frame(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlSurface, _: u32) {}
    fn surface_enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &WlSurface,
        _: &WlOutput,
    ) {
    }
    fn surface_leave(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &WlSurface,
        _: &WlOutput,
    ) {
    }
}

#[cfg(not(miri))]
impl ShmHandler for DirectFrameClient {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

#[cfg(not(miri))]
impl SeatHandler for DirectFrameClient {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seat_state
    }
    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlSeat) {}
    fn new_capability(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        seat: WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Pointer && self.pointer.is_none() {
            self.pointer = Some(self.seat_state.get_pointer(qh, &seat).unwrap());
        }
    }
    fn remove_capability(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: WlSeat,
        _: Capability,
    ) {
    }
    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlSeat) {}
}

#[cfg(not(miri))]
impl PointerHandler for DirectFrameClient {
    fn pointer_frame(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &WlPointer,
        events: &[PointerEvent],
    ) {
        for event in events {
            if matches!(event.kind, PointerEventKind::Enter { .. }) {
                self.last_entered_surface = Some(event.surface.clone());
            }
        }
    }
}

#[cfg(not(miri))]
impl WindowHandler for DirectFrameClient {
    fn request_close(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &Window) {}
    fn configure(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &Window,
        _: WindowConfigure,
        _: u32,
    ) {
    }
}

#[cfg(not(miri))]
impl ProvidesRegistryState for DirectFrameClient {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers![OutputState, SeatState];
}

#[cfg(not(miri))]
impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for DirectFrameClient {
    fn event(
        _: &mut Self,
        _: &wl_callback::WlCallback,
        event: wl_callback::Event,
        done: &Arc<AtomicBool>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) {
            done.store(true, Ordering::Release);
        }
    }
}

#[cfg(not(miri))]
smithay_client_toolkit::delegate_dispatch2!(DirectFrameClient);
#[cfg(not(miri))]
smithay_client_toolkit::delegate_registry!(DirectFrameClient);

#[cfg(not(miri))]
fn direct_roundtrip(
    display: &mut Display<TestOuterHost>,
    server: &mut TestOuterHost,
    conn: &Connection,
    queue: &mut EventQueue<DirectFrameClient>,
    client: &mut DirectFrameClient,
) {
    let done = Arc::new(AtomicBool::new(false));
    let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
    conn.flush().unwrap();
    display.dispatch_clients(server).unwrap();
    display.flush_clients().unwrap();
    while !done.load(Ordering::Acquire) {
        queue.blocking_dispatch(client).unwrap();
    }
    // Flush any client `wl_buffer.destroy` replies triggered by `wl_buffer.release`.
    conn.flush().unwrap();
    display.dispatch_clients(server).unwrap();
    display.flush_clients().unwrap();
}

#[cfg(not(miri))]
#[test]
fn test_adwaita_frame_hover_leak_timestamps_title_scale_wire() {
    let mut display: Display<TestOuterHost> = Display::new().unwrap();
    let mut dh = display.handle();
    let (mut server, server_seat) = TestOuterHost::new(&dh);
    let server_pointer = server_seat.get_pointer().unwrap();

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    dh.insert_client(server_sock, Arc::new(TestClientData::default()))
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let (globals, mut queue): (_, EventQueue<DirectFrameClient>) = std::thread::scope(|s| {
        let h = s.spawn(|| registry_queue_init::<DirectFrameClient>(&conn).unwrap());
        loop {
            display.dispatch_clients(&mut server).unwrap();
            display.flush_clients().unwrap();
            if h.is_finished() {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        h.join().unwrap()
    });
    let qh = queue.handle();

    let compositor = Arc::new(CompositorState::bind(&globals, &qh).unwrap());
    let subcompositor = Arc::new(
        SubcompositorState::bind(compositor.wl_compositor().clone(), &globals, &qh).unwrap(),
    );
    let xdg_shell = XdgShell::bind(&globals, &qh).unwrap();
    let shm = Shm::bind(&globals, &qh).unwrap();
    let mut client = DirectFrameClient {
        registry_state: RegistryState::new(&globals),
        output_state: OutputState::new(&globals, &qh),
        seat_state: SeatState::new(&globals, &qh),
        shm,
        pointer: None,
        last_entered_surface: None,
    };
    direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert!(client.pointer.is_some(), "client must bind wl_pointer");

    let base_surface = compositor.create_surface(&qh);
    let window = xdg_shell.create_window(base_surface, WindowDecorations::RequestClient, &qh);
    window.commit();
    direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

    let mut frame = AdwaitaFrame::new(
        &window,
        &client.shm,
        Arc::clone(&compositor),
        Arc::clone(&subcompositor),
        qh,
        FrameConfig::new(ColorTheme::light()),
    )
    .unwrap();
    frame.update_state(WindowState::ACTIVATED);
    frame.update_wm_capabilities(WindowManagerCapabilities::all());
    frame.resize(NonZeroU32::new(320).unwrap(), NonZeroU32::new(200).unwrap());

    assert_eq!(frame.location(), (0, -35));
    assert_eq!(frame.add_borders(320, 200), (320, 235));
    assert_eq!(
        frame.subtract_borders(NonZeroU32::new(320).unwrap(), NonZeroU32::new(235).unwrap()),
        (NonZeroU32::new(320), NonZeroU32::new(200))
    );

    assert!(frame.draw(), "initial resize draw must request sync commit");
    window.wl_surface().commit();
    direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

    let root_id = server.toplevels[0].wl_surface().id();
    let child_surfaces: Vec<(ServerWlSurface, (i32, i32))> = server
        .child_snapshots(&root_id)
        .into_iter()
        .map(|snap| (snap.surface.clone(), snap.location))
        .collect();
    assert_eq!(
        child_surfaces.len(),
        5,
        "AdwaitaFrame must attach 5 subsurfaces"
    );
    assert_eq!(server.live_buffers_for_children(&root_id), 5);

    // Identify each client-side `ObjectId` by entering its server `WlSurface`.
    let mut part_ids: HashMap<&'static str, ObjectId> = HashMap::new();
    for (surf, loc) in child_surfaces {
        let role = if loc.1 == -35 && (-1..=0).contains(&loc.0) {
            "header"
        } else if loc.1 < -35 {
            "top"
        } else if loc.1 == 200 {
            "bottom"
        } else if loc.0 == 320 {
            "right"
        } else {
            "left"
        };
        client.last_entered_surface = None;
        server_pointer.motion(
            &mut server,
            Some((surf, (0.0, 0.0).into())),
            &MotionEvent {
                location: (1.0, 1.0).into(),
                serial: SERIAL_COUNTER.next_serial(),
                time: InputTime::from_millis(10),
            },
        );
        server_pointer.frame(&mut server);
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
        let entered = client
            .last_entered_surface
            .take()
            .expect("wl_pointer.enter must report client subsurface");
        part_ids.insert(role, entered.id());
    }
    server_pointer.motion(
        &mut server,
        None,
        &MotionEvent {
            location: (0.0, 0.0).into(),
            serial: SERIAL_COUNTER.next_serial(),
            time: InputTime::from_millis(20),
        },
    );
    server_pointer.frame(&mut server);
    direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert_eq!(part_ids.len(), 5, "all 5 AdwaitaFrame roles must be mapped");

    // 1. Locate a real header button regardless of host `button-layout`,
    //    verify hover highlight + hover-leave cleanup, 0 redraws on
    //    non-button leave, and zero buffer/pool leaks over 120 cycles.
    let header_id = part_ids["header"].clone();
    let button_x = [303.0_f64, 18.0_f64]
        .into_iter()
        .find(|&candidate_x| {
            let _ = frame.click_point_moved(Duration::ZERO, &header_id, candidate_x, 17.0);
            let hit = frame.is_dirty();
            let _ = frame.click_point_moved(Duration::ZERO, &header_id, -1.0, -1.0);
            frame.click_point_left();
            if frame.is_dirty() {
                frame.draw();
                direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
            }
            hit
        })
        .expect("headerbar must contain at least the close button on left or right");

    let idle_pixels = server.header_snapshot(&root_id).unwrap().pixels.clone();
    let commits_before_cycles = server.header_snapshot(&root_id).unwrap().buffer_commits;
    let mut pool_len_after_warmup = None;
    let mut peak_frame_live_buffers = 0usize;

    for cycle in 0..120usize {
        // Hover onto button -> must dirty & redraw desynced with changed pixels.
        let _ = frame.click_point_moved(
            Duration::from_millis((cycle * 20) as u64),
            &header_id,
            button_x,
            17.0,
        );
        assert!(frame.is_dirty(), "hovering button must mark frame dirty");
        assert!(!frame.draw(), "button hover redraw must be desynced");
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
        peak_frame_live_buffers =
            peak_frame_live_buffers.max(server.live_buffers_for_children(&root_id));
        if cycle == 0 {
            let hovered_pixels = &server.header_snapshot(&root_id).unwrap().pixels;
            assert_ne!(
                hovered_pixels, &idle_pixels,
                "button hover must paint hover highlight pixels"
            );
        }

        // Leave directly off hovered button using our workaround -> must dirty & restore idle.
        let _ = frame.click_point_moved(Duration::ZERO, &header_id, -1.0, -1.0);
        frame.click_point_left();
        assert!(
            frame.is_dirty(),
            "leaving hovered button must mark frame dirty to clear highlight"
        );
        assert!(!frame.draw(), "button hover-leave redraw must be desynced");
        direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
        peak_frame_live_buffers =
            peak_frame_live_buffers.max(server.live_buffers_for_children(&root_id));
        if cycle == 0 {
            let cleared_pixels = &server.header_snapshot(&root_id).unwrap().pixels;
            assert_eq!(
                cleared_pixels, &idle_pixels,
                "leaving hovered button must restore idle header pixels"
            );
        }

        // Enter non-button headerbar and leave -> must NOT dirty or redraw.
        let _ = frame.click_point_moved(Duration::ZERO, &header_id, 160.0, 17.0);
        assert!(!frame.is_dirty(), "non-button header hover must not dirty");
        let _ = frame.click_point_moved(Duration::ZERO, &header_id, -1.0, -1.0);
        frame.click_point_left();
        assert!(!frame.is_dirty(), "non-button header leave must not dirty");

        if cycle == 2 {
            pool_len_after_warmup = Some(server.header_snapshot(&root_id).unwrap().pool_len);
        }
    }

    let header_after = server.header_snapshot(&root_id).unwrap();
    assert_eq!(
        header_after.buffer_commits - commits_before_cycles,
        240,
        "120 button hover+leave cycles must emit exactly 240 redraws (0 on non-button leave)"
    );
    assert_eq!(
        server.live_buffers_for_children(&root_id),
        5,
        "live frame wl_buffer count must return to 5 after 120 hover cycles"
    );
    assert!(
        peak_frame_live_buffers <= 10,
        "live frame wl_buffer count leaked during hover cycles: peak={peak_frame_live_buffers}"
    );
    assert_eq!(
        Some(header_after.pool_len),
        pool_len_after_warmup,
        "SlotPool grew across 120 hover cycles (buffer leak)"
    );

    // 2. Real click timestamps: >= 400ms apart -> Move; < 400ms -> Maximize / UnMaximize.
    let _ = frame.click_point_moved(Duration::from_millis(900), &header_id, 160.0, 17.0);
    assert!(matches!(
        frame.on_click(Duration::from_millis(1000), FrameClick::Normal, true),
        Some(FrameAction::Move)
    ));
    assert!(matches!(
        frame.on_click(Duration::from_millis(1500), FrameClick::Normal, true),
        Some(FrameAction::Move)
    ));
    assert!(matches!(
        frame.on_click(Duration::from_millis(1700), FrameClick::Normal, true),
        Some(FrameAction::Maximize)
    ));
    frame.update_state(WindowState::ACTIVATED | WindowState::MAXIMIZED);
    assert!(matches!(
        frame.on_click(Duration::from_millis(1900), FrameClick::Normal, true),
        Some(FrameAction::UnMaximize)
    ));
    assert!(matches!(
        frame.on_click(Duration::from_millis(2500), FrameClick::Normal, true),
        Some(FrameAction::Move)
    ));
    frame.update_state(WindowState::ACTIVATED);
    frame.resize(NonZeroU32::new(320).unwrap(), NonZeroU32::new(200).unwrap());
    frame.draw();
    window.wl_surface().commit();
    direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);

    // 3. Title updates render distinct glyph pixels into the header buffer.
    let untitled_pixels = server.header_snapshot(&root_id).unwrap().pixels.clone();
    frame.set_title("Hello Adwaita");
    assert!(frame.is_dirty());
    frame.draw();
    direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let title1_pixels = server.header_snapshot(&root_id).unwrap().pixels.clone();
    assert_ne!(
        title1_pixels, untitled_pixels,
        "set_title must render text into header buffer pixels"
    );
    frame.set_title("Updated Adwaita Title");
    frame.draw();
    direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let title2_pixels = server.header_snapshot(&root_id).unwrap().pixels.clone();
    assert_ne!(
        title2_pixels, title1_pixels,
        "dynamic set_title must update header buffer pixels"
    );

    // 4. Scale factor update switches all 5 frame subsurfaces to scale 2 and 2x pixel size.
    frame.set_scaling_factor(2.0);
    assert!(frame.draw(), "scale change must request sync commit");
    window.wl_surface().commit();
    direct_roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let scaled_children = server.child_snapshots(&root_id);
    assert_eq!(scaled_children.len(), 5);
    for snap in &scaled_children {
        assert_eq!(snap.buffer_scale, 2);
    }
    assert_eq!(server.header_snapshot(&root_id).unwrap().height, 70);
    assert_eq!(server.live_buffers_for_children(&root_id), 5);
}

#[test]
fn test_motif_decoration_policy_flags_all_exclusion_and_capabilities() {
    // Default (no _MOTIF_WM_HINTS): full decorations and functions.
    let default_policy = MotifDecorationPolicy::from_hints(&MwmHints::default());
    assert_eq!(
        default_policy,
        MotifDecorationPolicy {
            wants_wm_decorations: true,
            resizable: true,
            movable: true,
            allow_minimize: true,
            allow_maximize: true,
            allow_menu: true,
            allow_close: true,
        }
    );
    assert_eq!(
        default_policy.filter_wm_capabilities(WindowManagerCapabilities::all()),
        WindowManagerCapabilities::all()
    );

    // Explicit `decorations = 0` (Chrome/Electron/Steam/GTK CSD): borderless.
    let borderless = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::empty()),
        ..MwmHints::default()
    });
    assert!(!borderless.wants_wm_decorations);
    assert!(!borderless.resizable);
    assert!(borderless.movable);
    assert!(borderless.allow_close);

    // `MWM_DECOR_ALL` alone means ALL decorations enabled.
    let decor_all = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::ALL),
        functions: Some(MwmFunctionsHint::ALL),
        ..MwmHints::default()
    });
    assert_eq!(decor_all, default_policy);

    // `MWM_DECOR_ALL` combined with every part excludes every part -> borderless.
    let all_excluded = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::ALL | ALL_MWM_DECOR_PARTS),
        ..MwmHints::default()
    });
    assert!(!all_excluded.wants_wm_decorations);
    assert!(!all_excluded.resizable);
    assert!(!all_excluded.allow_minimize);
    assert!(!all_excluded.allow_maximize);
    assert!(!all_excluded.allow_menu);

    // `MWM_DECOR_ALL | TITLE` hides titlebar (titleless), while `BORDER | RESIZEH`
    // without `TITLE` also suppresses WM titlebar decorations.
    for hints in [
        MwmHints {
            decorations: Some(MwmDecorationsHint::ALL | MwmDecorationsHint::TITLE),
            ..MwmHints::default()
        },
        MwmHints {
            decorations: Some(MwmDecorationsHint::BORDER | MwmDecorationsHint::RESIZEH),
            ..MwmHints::default()
        },
    ] {
        let policy = MotifDecorationPolicy::from_hints(&hints);
        assert!(!policy.wants_wm_decorations);
        assert!(policy.resizable);
    }

    // `MWM_DECOR_ALL | RESIZEH | MAXIMIZE`: decorated dialog that disables
    // resizing and maximizing while keeping minimize, menu, move, and close.
    let fixed_dialog = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(
            MwmDecorationsHint::ALL | MwmDecorationsHint::RESIZEH | MwmDecorationsHint::MAXIMIZE,
        ),
        ..MwmHints::default()
    });
    assert!(fixed_dialog.wants_wm_decorations);
    assert!(!fixed_dialog.resizable);
    assert!(fixed_dialog.movable);
    assert!(fixed_dialog.allow_minimize);
    assert!(!fixed_dialog.allow_maximize);
    assert!(fixed_dialog.allow_menu);
    assert!(fixed_dialog.allow_close);
    let filtered = fixed_dialog.filter_wm_capabilities(WindowManagerCapabilities::all());
    assert!(filtered.contains(WindowManagerCapabilities::MINIMIZE));
    assert!(!filtered.contains(WindowManagerCapabilities::MAXIMIZE));
    assert!(filtered.contains(WindowManagerCapabilities::WINDOW_MENU));
    assert!(filtered.contains(WindowManagerCapabilities::FULLSCREEN));
    assert!(!fixed_dialog.allows_frame_action(&FrameAction::Resize(ResizeEdge::Right)));
    assert!(!fixed_dialog.allows_frame_action(&FrameAction::Maximize));
    assert!(!fixed_dialog.allows_frame_action(&FrameAction::UnMaximize));
    assert!(fixed_dialog.allows_frame_action(&FrameAction::Minimize));
    assert!(fixed_dialog.allows_frame_action(&FrameAction::Move));
    assert!(fixed_dialog.allows_frame_action(&FrameAction::Close));

    // `MWM_FUNC_*` restrictions override decoration bits (e.g. non-movable,
    // non-closable, non-minimizable tool window).
    let locked_funcs = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::TITLE | MwmDecorationsHint::MINIMIZE),
        functions: Some(MwmFunctionsHint::ALL | MwmFunctionsHint::MOVE | MwmFunctionsHint::CLOSE),
        ..MwmHints::default()
    });
    assert!(locked_funcs.wants_wm_decorations);
    assert!(!locked_funcs.movable);
    assert!(!locked_funcs.allow_close);
    assert!(!locked_funcs.resizable);
    assert!(locked_funcs.allow_minimize);
    assert!(!locked_funcs.allow_menu);
    assert!(!locked_funcs.allows_frame_action(&FrameAction::Move));
    assert!(!locked_funcs.allows_frame_action(&FrameAction::Close));
    assert!(!locked_funcs.allows_frame_action(&FrameAction::ShowMenu(0, 0)));
    assert!(locked_funcs.allows_frame_action(&FrameAction::Minimize));
}

#[test]
fn test_should_decorate_toplevel_matrix() {
    let decorated = MotifDecorationPolicy::from_hints(&MwmHints::default());
    let borderless = MotifDecorationPolicy::from_hints(&MwmHints {
        decorations: Some(MwmDecorationsHint::empty()),
        ..MwmHints::default()
    });

    // Toplevel matrix: Auto respects both host SSD and MotifHints; explicit
    // overrides win regardless of host mode or MotifHints.
    assert!(!should_decorate_toplevel(
        DecorationBehavior::Auto,
        DecorationMode::Server,
        decorated,
    ));
    assert!(!should_decorate_toplevel(
        DecorationBehavior::Auto,
        DecorationMode::Server,
        borderless,
    ));
    assert!(should_decorate_toplevel(
        DecorationBehavior::Auto,
        DecorationMode::Client,
        decorated,
    ));
    assert!(!should_decorate_toplevel(
        DecorationBehavior::Auto,
        DecorationMode::Client,
        borderless,
    ));
    for mode in [DecorationMode::Server, DecorationMode::Client] {
        for policy in [decorated, borderless] {
            assert!(should_decorate_toplevel(
                DecorationBehavior::AlwaysEnabled,
                mode,
                policy,
            ));
            assert!(!should_decorate_toplevel(
                DecorationBehavior::AlwaysDisabled,
                mode,
                policy,
            ));
        }
    }
}
