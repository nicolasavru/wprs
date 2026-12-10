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

//! Minimal in-process Smithay mock host compositor for `tests/e2e`.

use std::collections::HashMap;
use std::mem;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Instant;

use smithay::backend::input::Axis;
use smithay::backend::input::AxisRelativeDirection;
use smithay::backend::input::AxisSource;
use smithay::backend::input::ButtonState;
use smithay::backend::input::InputTime;
use smithay::backend::input::KeyState;
use smithay::input::Seat;
use smithay::input::SeatHandler;
use smithay::input::SeatState;
use smithay::input::dnd::DnDGrab;
use smithay::input::dnd::DndAction as SmithayDndAction;
use smithay::input::dnd::DndGrabHandler;
use smithay::input::dnd::DndTarget;
use smithay::input::dnd::Source as DndSource;
use smithay::input::dnd::SourceMetadata as DndSourceMetadata;
use smithay::input::keyboard::FilterResult;
use smithay::input::keyboard::Keycode;
use smithay::input::keyboard::XkbContext;
use smithay::input::pointer::AxisFrame;
use smithay::input::pointer::ButtonEvent;
use smithay::input::pointer::CursorImageStatus;
use smithay::input::pointer::Focus;
use smithay::input::pointer::GrabStartData;
use smithay::input::pointer::MotionEvent;
use smithay::output::Mode as OutputMode;
use smithay::output::Output;
use smithay::output::PhysicalProperties;
use smithay::output::Scale as OutputScale;
use smithay::output::Subpixel;
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as XdgDecorationMode;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat;
use smithay::reexports::wayland_server::protocol::wl_shm;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::IsAlive;
use smithay::utils::Logical;
use smithay::utils::Rectangle;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::utils::Transform;
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor;
use smithay::wayland::compositor::BufferAssignment;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::SubsurfaceCachedState;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::compositor::TraversalAction;
use smithay::wayland::output::OutputHandler;
use smithay::wayland::output::OutputManagerState;
use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
use smithay::wayland::selection::SelectionHandler;
use smithay::wayland::selection::SelectionSource;
use smithay::wayland::selection::SelectionTarget;
use smithay::wayland::selection::data_device;
use smithay::wayland::selection::data_device::DataDeviceHandler;
use smithay::wayland::selection::data_device::DataDeviceState;
use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
use smithay::wayland::selection::primary_selection::PrimarySelectionHandler;
use smithay::wayland::selection::primary_selection::PrimarySelectionState;
use smithay::wayland::shell::xdg::PopupCachedState;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::PositionerState;
use smithay::wayland::shell::xdg::SurfaceCachedState;
use smithay::wayland::shell::xdg::ToplevelSurface;
use smithay::wayland::shell::xdg::XdgShellHandler;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shell::xdg::XdgToplevelSurfaceData;
use smithay::wayland::shell::xdg::decoration::XdgDecorationHandler;
use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
use smithay::wayland::shm::ShmHandler;
use smithay::wayland::shm::ShmState;
use smithay::wayland::viewporter::ViewporterState;
use wprs::compositor_utils;

use crate::pipe_io::AsyncPipeReader;
use crate::pipe_io::AsyncPipeWriter;

#[derive(Default)]
struct MockClientData {
    compositor_state: CompositorClientState,
}

impl ClientData for MockClientData {
    fn initialized(&self, _client_id: ClientId) {}
    fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
}

/// Snapshot of the latest committed `wl_shm` buffer on a mock host surface.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostBufferSnapshot {
    pub width: i32,
    pub height: i32,
    pub format: wl_shm::Format,
    /// Tightly packed visible BGRA pixels (`width * height * 4` bytes).
    pub pixels: Vec<u8>,
    pub commit_count: usize,
}

/// Per-surface committed state observed on the mock host compositor.
#[derive(Default)]
pub struct HostSurfaceRecord {
    pub buffer: Option<HostBufferSnapshot>,
    active_buffer: Option<WlBuffer>,
    pub commit_count: usize,
    pub frame_callback_requests: usize,
    pub subsurface_location: Option<(i32, i32)>,
    pub subsurface_sync: Option<bool>,
    pub z_order: Vec<ObjectId>,
    pub window_geometry: Option<Rectangle<i32, Logical>>,
    pub window_geometry_on_bufferless_commit: Option<Rectangle<i32, Logical>>,
    pub min_size: Option<(i32, i32)>,
    pub max_size: Option<(i32, i32)>,
}

#[derive(Default)]
struct MockDndSourceInner {
    accepted_mime: Option<String>,
    chosen_action: SmithayDndAction,
    dropped: bool,
    finished: bool,
    cancelled: bool,
    pending_sends: Vec<(String, OwnedFd)>,
}

/// Compositor-initiated drag-and-drop source for host-to-remote DnD tests.
struct MockDndSource {
    alive: AtomicBool,
    mime_types: Vec<String>,
    dnd_actions: Vec<SmithayDndAction>,
    inner: Arc<Mutex<MockDndSourceInner>>,
}

impl IsAlive for MockDndSource {
    fn alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }
}

impl DndSource for MockDndSource {
    fn metadata(&self) -> Option<DndSourceMetadata> {
        Some(DndSourceMetadata {
            mime_types: self.mime_types.clone(),
            dnd_actions: self.dnd_actions.iter().copied().collect(),
        })
    }

    fn accepted(&self, mime_type: Option<String>) {
        self.inner.lock().unwrap().accepted_mime = mime_type;
    }

    fn choose_action(&self, action: SmithayDndAction) {
        self.inner.lock().unwrap().chosen_action = action;
    }

    fn send(&self, mime_type: &str, fd: OwnedFd) {
        self.inner
            .lock()
            .unwrap()
            .pending_sends
            .push((mime_type.to_string(), fd));
    }

    fn drop_performed(&self) {
        self.inner.lock().unwrap().dropped = true;
    }

    fn cancel(&self) {
        self.inner.lock().unwrap().cancelled = true;
    }

    fn finished(&self) {
        self.inner.lock().unwrap().finished = true;
    }
}

/// Inspectable handle for an active host-initiated DnD drag.
pub struct MockDndHandle {
    inner: Arc<Mutex<MockDndSourceInner>>,
}

impl MockDndHandle {
    pub fn accepted_mime(&self) -> Option<String> {
        self.inner.lock().unwrap().accepted_mime.clone()
    }

    pub fn chosen_action(&self) -> SmithayDndAction {
        self.inner.lock().unwrap().chosen_action
    }

    pub fn dropped(&self) -> bool {
        self.inner.lock().unwrap().dropped
    }

    pub fn finished(&self) -> bool {
        self.inner.lock().unwrap().finished
    }
}

struct ActiveHostDnd {
    payload: Vec<u8>,
    inner: Arc<Mutex<MockDndSourceInner>>,
}

fn snapshot_shm_buffer(buffer: &WlBuffer, commit_count: usize) -> HostBufferSnapshot {
    compositor_utils::with_buffer_contents(buffer, |ptr, spec| {
        assert!(
            spec.width > 0 && spec.height > 0,
            "Committed shm buffer must have positive dimensions: {spec:?}",
        );
        let width = usize::try_from(spec.width).expect("Positive width.");
        let height = usize::try_from(spec.height).expect("Positive height.");
        let stride = usize::try_from(spec.stride).expect("Non-negative stride.");
        let row_bytes = width * 4;
        assert!(
            stride >= row_bytes,
            "Buffer stride ({stride}) smaller than row bytes ({row_bytes}).",
        );

        let mut raw = vec![0u8; ptr.len()];
        ptr.copy_to_nonoverlapping(&mut raw);

        let mut pixels = Vec::with_capacity(height * row_bytes);
        for y in 0..height {
            let row_start = y * stride;
            pixels.extend_from_slice(&raw[row_start..row_start + row_bytes]);
        }

        HostBufferSnapshot {
            width: spec.width,
            height: spec.height,
            format: spec.format,
            pixels,
            commit_count,
        }
    })
    .expect("Failed to read committed wl_shm buffer on mock host.")
}

fn collect_direct_z_order(surface: &WlSurface) -> Vec<ObjectId> {
    let mut order = Vec::new();
    compositor::with_surface_tree_upward(
        surface,
        true,
        |_s, _data, &is_root| {
            if is_root {
                TraversalAction::DoChildren(false)
            } else {
                TraversalAction::SkipChildren
            }
        },
        |s, _data, _| {
            order.push(s.id());
        },
        |_, _, _| true,
    );
    order
}

/// Inner state driven by Smithay's `Display<MockHostState>`.
pub struct MockHostState {
    dh: DisplayHandle,
    start_time: Instant,
    compositor_state: CompositorState,
    shm_state: ShmState,
    xdg_shell_state: XdgShellState,
    _xdg_decoration_state: XdgDecorationState,
    seat_state: SeatState<Self>,
    _output_manager_state: OutputManagerState,
    _default_output: (Output, GlobalId),
    data_device_state: DataDeviceState,
    primary_selection_state: PrimarySelectionState,
    _viewporter_state: ViewporterState,
    initial_toplevel_bounds: Option<(i32, i32)>,
    ignore_unmapped_window_geometry: bool,
    pub seat: Seat<Self>,

    pub created_surfaces: usize,
    pub surfaces: HashMap<ObjectId, HostSurfaceRecord>,
    pub toplevels: Vec<ToplevelSurface>,
    pub popups: Vec<PopupSurface>,
    pub requested_decoration_modes: HashMap<ObjectId, XdgDecorationMode>,
    pub popup_reposition_requests: Vec<(ObjectId, Rectangle<i32, Logical>, u32)>,
    pub destroyed_with_live_children: Vec<ObjectId>,
    pub hold_frame_callbacks: bool,
    pub client_clipboard_mimes: Option<Vec<String>>,
    pub last_dnd_drop_validated: Option<bool>,

    active_dnd: Option<ActiveHostDnd>,
    active_writers: Vec<AsyncPipeWriter>,
}

impl MockHostState {
    fn now_input_time(&self) -> InputTime {
        InputTime::from_millis(self.start_time.elapsed().as_millis() as u32)
    }

    fn snapshot_committed_tree(&mut self, root: &WlSurface) -> bool {
        let now_ms = self.start_time.elapsed().as_millis() as u32;
        let mut unmapped_root = false;
        let mut subtree = Vec::new();
        compositor::with_surface_tree_downward(
            root,
            (),
            |_, _, _| TraversalAction::DoChildren(()),
            |surface, _, _| subtree.push(surface.clone()),
            |_, _, _| true,
        );

        for surface in &subtree {
            let z_order = collect_direct_z_order(surface);
            let is_subsurface = compositor::get_parent(surface).is_some();
            let sync = is_subsurface.then(|| compositor::is_sync_subsurface(surface));
            compositor::with_states(surface, |surface_data| {
                let record = self.surfaces.entry(surface.id()).or_default();
                record.z_order = z_order;
                record.subsurface_sync = sync;

                if surface_data.cached_state.has::<SubsurfaceCachedState>() {
                    let loc = surface_data
                        .cached_state
                        .get::<SubsurfaceCachedState>()
                        .current()
                        .location;
                    record.subsurface_location = Some((loc.x, loc.y));
                }

                let mut attrs_guard = surface_data.cached_state.get::<SurfaceAttributes>();
                let attrs = attrs_guard.current();

                let was_mapped = record.active_buffer.is_some();
                match attrs.buffer.take() {
                    Some(BufferAssignment::NewBuffer(new_buf)) => {
                        record.commit_count += 1;
                        let snap = snapshot_shm_buffer(&new_buf, record.commit_count);
                        if let Some(prev) = record.active_buffer.replace(new_buf)
                            && Some(&prev) != record.active_buffer.as_ref()
                        {
                            prev.release();
                        }
                        record.buffer = Some(snap);
                    },
                    Some(BufferAssignment::Removed) => {
                        if let Some(prev) = record.active_buffer.take() {
                            prev.release();
                        }
                        let had_buffer = record.buffer.take().is_some();
                        if surface == root && had_buffer {
                            unmapped_root = true;
                        }
                    },
                    None => {},
                }

                if surface_data.cached_state.has::<SurfaceCachedState>() {
                    let mut xdg_guard = surface_data.cached_state.get::<SurfaceCachedState>();
                    if was_mapped && record.active_buffer.is_none() {
                        if let Some(geom) = xdg_guard.current().geometry
                            && Some(geom) != record.window_geometry
                        {
                            record.window_geometry_on_bufferless_commit = Some(geom);
                        }
                        xdg_guard.current().geometry = None;
                        xdg_guard.pending().geometry = None;
                    } else if record.active_buffer.is_none() {
                        if let Some(geom) = xdg_guard.current().geometry {
                            record.window_geometry_on_bufferless_commit = Some(geom);
                        }
                        if self.ignore_unmapped_window_geometry {
                            xdg_guard.current().geometry = None;
                            xdg_guard.pending().geometry = None;
                        }
                    }
                    let xdg_state = xdg_guard.current();
                    record.window_geometry = xdg_state.geometry;
                    record.min_size = Some((xdg_state.min_size.w, xdg_state.min_size.h));
                    record.max_size = Some((xdg_state.max_size.w, xdg_state.max_size.h));
                }

                record.frame_callback_requests += attrs.frame_callbacks.len();
                if self.hold_frame_callbacks {
                    attrs.frame_callbacks.clear();
                } else {
                    for callback in attrs.frame_callbacks.drain(..) {
                        callback.done(now_ms);
                    }
                }
            });
        }
        unmapped_root
    }

    fn send_initial_configure_if_needed(&mut self, surface: &WlSurface) {
        if let Some(toplevel) = self
            .toplevels
            .iter()
            .find(|tl| tl.wl_surface() == surface)
            .cloned()
            && !toplevel.is_initial_configure_sent()
        {
            let requested = self.requested_decoration_modes.get(&surface.id()).copied();
            let initial_bounds = self.initial_toplevel_bounds;
            toplevel.with_pending_state(|state| {
                if state.decoration_mode.is_none() {
                    state.decoration_mode =
                        Some(requested.unwrap_or(XdgDecorationMode::ClientSide));
                }
                if state.bounds.is_none() {
                    state.bounds = initial_bounds.map(Into::into);
                }
            });
            toplevel.send_configure();
        }

        if let Some(popup) = self
            .popups
            .iter()
            .find(|p| p.wl_surface() == surface)
            .cloned()
            && !popup.is_initial_configure_sent()
        {
            popup
                .send_configure()
                .expect("Initial popup configure should succeed.");
        }
    }

    fn poll_transfers(&mut self) {
        if let Some(active) = &self.active_dnd {
            let sends = mem::take(&mut active.inner.lock().unwrap().pending_sends);
            for (_mime, fd) in sends {
                self.active_writers
                    .push(AsyncPipeWriter::new(fd, active.payload.clone()));
            }
        }
        self.active_writers.retain_mut(|writer| !writer.poll());
    }
}

impl CompositorHandler for MockHostState {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client
            .get_data::<MockClientData>()
            .expect("Mock host client missing MockClientData.")
            .compositor_state
    }

    fn new_surface(&mut self, surface: &WlSurface) {
        self.created_surfaces += 1;
        self.surfaces.entry(surface.id()).or_default();
    }

    fn commit(&mut self, surface: &WlSurface) {
        let unmapped_root = self.snapshot_committed_tree(surface);
        // Per xdg-shell, wait for the subsequent bufferless remap commit before
        // sending the post-unmap initial configure.
        if !unmapped_root {
            self.send_initial_configure_if_needed(surface);
        }
    }

    fn destroyed(&mut self, surface: &WlSurface) {
        if !compositor::get_children(surface).is_empty() {
            self.destroyed_with_live_children.push(surface.id());
        }
        self.surfaces.remove(&surface.id());
        self.requested_decoration_modes.remove(&surface.id());
    }
}

impl BufferHandler for MockHostState {
    fn buffer_destroyed(&mut self, _buffer: &WlBuffer) {}
}

impl ShmHandler for MockHostState {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

impl XdgShellHandler for MockHostState {
    fn xdg_shell_state(&mut self) -> &mut XdgShellState {
        &mut self.xdg_shell_state
    }

    fn new_toplevel(&mut self, surface: ToplevelSurface) {
        self.toplevels.push(surface);
    }

    fn new_popup(&mut self, surface: PopupSurface, positioner: PositionerState) {
        surface.with_pending_state(|state| {
            state.geometry = positioner.get_geometry();
        });
        self.popups.push(surface);
    }

    fn grab(&mut self, _surface: PopupSurface, _seat: WlSeat, _serial: Serial) {}

    fn reposition_request(
        &mut self,
        surface: PopupSurface,
        positioner: PositionerState,
        token: u32,
    ) {
        let geometry = positioner.get_geometry();
        surface.with_pending_state(|state| {
            state.positioner = positioner;
            state.geometry = geometry;
        });
        self.popup_reposition_requests
            .push((surface.wl_surface().id(), geometry, token));
        surface.send_repositioned(token);
    }

    fn toplevel_destroyed(&mut self, surface: ToplevelSurface) {
        self.toplevels.retain(|tl| tl != &surface);
    }

    fn popup_destroyed(&mut self, surface: PopupSurface) {
        self.popups.retain(|p| p != &surface);
    }
}

impl XdgDecorationHandler for MockHostState {
    fn new_decoration(&mut self, _toplevel: ToplevelSurface) {}

    fn request_mode(&mut self, toplevel: ToplevelSurface, mode: XdgDecorationMode) {
        self.requested_decoration_modes
            .insert(toplevel.wl_surface().id(), mode);
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(mode);
        });
        if toplevel.is_initial_configure_sent() {
            toplevel.send_configure();
        }
    }

    fn unset_mode(&mut self, toplevel: ToplevelSurface) {
        self.requested_decoration_modes
            .remove(&toplevel.wl_surface().id());
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(XdgDecorationMode::ClientSide);
        });
        if toplevel.is_initial_configure_sent() {
            toplevel.send_configure();
        }
    }

    fn decoration_destroyed(&mut self, toplevel: ToplevelSurface) {
        self.requested_decoration_modes
            .remove(&toplevel.wl_surface().id());
    }
}

impl SeatHandler for MockHostState {
    type KeyboardFocus = WlSurface;
    type PointerFocus = WlSurface;
    type TouchFocus = WlSurface;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.seat_state
    }

    fn cursor_image(&mut self, _seat: &Seat<Self>, _image: CursorImageStatus) {}
}

impl PointerConstraintsHandler for MockHostState {}

impl OutputHandler for MockHostState {}

impl SelectionHandler for MockHostState {
    type SelectionUserData = Vec<u8>;

    fn new_selection(
        &mut self,
        ty: SelectionTarget,
        source: Option<SelectionSource>,
        _seat: Seat<Self>,
    ) {
        if ty == SelectionTarget::Clipboard {
            self.client_clipboard_mimes = source.map(|s| s.mime_types());
        }
    }

    fn send_selection(
        &mut self,
        ty: SelectionTarget,
        _mime_type: String,
        fd: OwnedFd,
        _seat: Seat<Self>,
        user_data: &Self::SelectionUserData,
    ) {
        if ty == SelectionTarget::Clipboard {
            self.active_writers
                .push(AsyncPipeWriter::new(fd, user_data.clone()));
        }
    }
}

impl DataDeviceHandler for MockHostState {
    fn data_device_state(&mut self) -> &mut DataDeviceState {
        &mut self.data_device_state
    }
}

impl WaylandDndGrabHandler for MockHostState {}

impl DndGrabHandler for MockHostState {
    fn dropped(
        &mut self,
        _target: Option<DndTarget<'_, Self>>,
        validated: bool,
        _seat: Seat<Self>,
        _location: smithay::utils::Point<f64, Logical>,
    ) {
        self.last_dnd_drop_validated = Some(validated);
    }
}

impl PrimarySelectionHandler for MockHostState {
    fn primary_selection_state(&mut self) -> &mut PrimarySelectionState {
        &mut self.primary_selection_state
    }
}

smithay::delegate_dispatch2!(MockHostState);

/// Minimal Smithay mock host compositor driving the host end of `wprsc`.
pub struct MockHost {
    display: Display<MockHostState>,
    pub state: MockHostState,
}

impl MockHost {
    pub fn new() -> Self {
        let display: Display<MockHostState> =
            Display::new().expect("Failed to create mock host Wayland display.");
        let dh = display.handle();

        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_wl_seat(&dh, "mock-host-seat");
        seat.add_keyboard(Default::default(), 200, 25)
            .expect("Failed to add keyboard to mock host seat.");
        seat.add_pointer();

        let output_manager_state = OutputManagerState::new_with_xdg_output::<MockHostState>(&dh);
        let output = Output::new(
            "MOCK-1".to_string(),
            PhysicalProperties {
                size: (600, 340).into(),
                subpixel: Subpixel::HorizontalRgb,
                make: "MockVendor".to_string(),
                model: "MockDisplay".to_string(),
                serial_number: String::new(),
            },
        );
        let mode = OutputMode {
            size: (1920, 1080).into(),
            refresh: 60_000,
        };
        output.change_current_state(
            Some(mode),
            Some(Transform::Normal),
            Some(OutputScale::Integer(1)),
            Some((0, 0).into()),
        );
        output.set_preferred(mode);
        let output_global = output.create_global::<MockHostState>(&dh);

        let state = MockHostState {
            dh: dh.clone(),
            start_time: Instant::now(),
            compositor_state: CompositorState::new::<MockHostState>(&dh),
            shm_state: ShmState::new::<MockHostState>(&dh, Vec::new()),
            xdg_shell_state: XdgShellState::new::<MockHostState>(&dh),
            _xdg_decoration_state: XdgDecorationState::new::<MockHostState>(&dh),
            seat_state,
            _output_manager_state: output_manager_state,
            _default_output: (output, output_global),
            data_device_state: DataDeviceState::new::<MockHostState>(&dh),
            primary_selection_state: PrimarySelectionState::new::<MockHostState>(&dh),
            _viewporter_state: ViewporterState::new::<MockHostState>(&dh),
            initial_toplevel_bounds: None,
            ignore_unmapped_window_geometry: false,
            seat,
            created_surfaces: 0,
            surfaces: HashMap::new(),
            toplevels: Vec::new(),
            popups: Vec::new(),
            requested_decoration_modes: HashMap::new(),
            popup_reposition_requests: Vec::new(),
            destroyed_with_live_children: Vec::new(),
            hold_frame_callbacks: false,
            client_clipboard_mimes: None,
            last_dnd_drop_validated: None,
            active_dnd: None,
            active_writers: Vec::new(),
        };

        Self { display, state }
    }

    pub fn insert_client(&mut self, stream: UnixStream) -> Client {
        self.display
            .handle()
            .insert_client(stream, Arc::new(MockClientData::default()))
            .expect("Failed to insert client into mock host display.")
    }

    pub fn dispatch(&mut self) {
        self.display
            .dispatch_clients(&mut self.state)
            .expect("Mock host dispatch_clients failed.");
        self.state.poll_transfers();
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn client_has_bound_seat_devices(&self) -> bool {
        // `wprsc` creates a cursor surface inside `SeatHandler::new_capability`
        // alongside binding `wl_data_device`, `wl_keyboard`, and `wl_pointer`.
        self.state.created_surfaces > 0
    }

    pub fn set_data_device_focus(&mut self, client: Option<Client>) {
        data_device::set_data_device_focus(&self.state.dh, &self.state.seat, client);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn toplevel_count(&self) -> usize {
        self.state.toplevels.len()
    }

    pub fn toplevel_surface(&self, idx: usize) -> WlSurface {
        self.state.toplevels[idx].wl_surface().clone()
    }

    pub fn toplevel_title(&self, idx: usize) -> Option<String> {
        let surface = self.state.toplevels[idx].wl_surface();
        compositor::with_states(surface, |data| {
            data.data_map
                .get::<XdgToplevelSurfaceData>()
                .expect("Toplevel missing XdgToplevelSurfaceData.")
                .lock()
                .unwrap()
                .title
                .clone()
        })
    }

    pub fn toplevel_app_id(&self, idx: usize) -> Option<String> {
        let surface = self.state.toplevels[idx].wl_surface();
        compositor::with_states(surface, |data| {
            data.data_map
                .get::<XdgToplevelSurfaceData>()
                .expect("Toplevel missing XdgToplevelSurfaceData.")
                .lock()
                .unwrap()
                .app_id
                .clone()
        })
    }

    pub fn toplevel_requested_decoration_mode(&self, idx: usize) -> Option<XdgDecorationMode> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.requested_decoration_modes.get(&id).copied()
    }

    pub fn toplevel_buffer(&self, idx: usize) -> Option<&HostBufferSnapshot> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.buffer.as_ref()
    }

    pub fn set_initial_toplevel_bounds(&mut self, bounds: Option<(i32, i32)>) {
        self.state.initial_toplevel_bounds = bounds;
    }

    pub fn set_ignore_unmapped_window_geometry(&mut self, ignore: bool) {
        self.state.ignore_unmapped_window_geometry = ignore;
    }

    pub fn toplevel_window_geometry(&self, idx: usize) -> Option<Rectangle<i32, Logical>> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.window_geometry
    }

    pub fn toplevel_window_geometry_on_bufferless_commit(
        &self,
        idx: usize,
    ) -> Option<Rectangle<i32, Logical>> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)?
            .window_geometry_on_bufferless_commit
    }

    pub fn toplevel_min_size(&self, idx: usize) -> Option<(i32, i32)> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.min_size
    }

    pub fn toplevel_max_size(&self, idx: usize) -> Option<(i32, i32)> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.max_size
    }

    pub fn toplevel_z_order(&self, idx: usize) -> &[ObjectId] {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .map_or(&[], |record| record.z_order.as_slice())
    }

    pub fn surface_record(&self, id: &ObjectId) -> Option<&HostSurfaceRecord> {
        self.state.surfaces.get(id)
    }

    pub fn send_toplevel_configure(
        &mut self,
        idx: usize,
        size: Option<(i32, i32)>,
        states: &[xdg_toplevel::State],
    ) {
        let toplevel = self.state.toplevels[idx].clone();
        toplevel.with_pending_state(|state| {
            state.size = size.map(Into::into);
            state.states = Default::default();
            for &s in states {
                state.states.set(s);
            }
        });
        toplevel.send_configure();
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn send_toplevel_configure_with_bounds(
        &mut self,
        idx: usize,
        size: Option<(i32, i32)>,
        bounds: Option<(i32, i32)>,
        states: &[xdg_toplevel::State],
    ) {
        let toplevel = self.state.toplevels[idx].clone();
        toplevel.with_pending_state(|state| {
            state.size = size.map(Into::into);
            state.bounds = bounds.map(Into::into);
            state.states = Default::default();
            for &s in states {
                state.states.set(s);
            }
        });
        toplevel.send_configure();
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn popup_count(&self) -> usize {
        self.state.popups.len()
    }

    pub fn popup_buffer(&self, idx: usize) -> Option<&HostBufferSnapshot> {
        let id = self.state.popups[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.buffer.as_ref()
    }

    pub fn popup_geometry(&self, idx: usize) -> Rectangle<i32, Logical> {
        self.state.popups[idx].with_pending_state(|state| state.geometry)
    }

    pub fn pointer_motion(&mut self, surface: &WlSurface, x: f64, y: f64) {
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let serial = SERIAL_COUNTER.next_serial();
        let time = self.state.now_input_time();
        pointer.motion(
            &mut self.state,
            Some((surface.clone(), (0.0, 0.0).into())),
            &MotionEvent {
                location: (x, y).into(),
                serial,
                time,
            },
        );
        pointer.frame(&mut self.state);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn pointer_button(&mut self, button: u32, pressed: bool) {
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let serial = SERIAL_COUNTER.next_serial();
        let time = self.state.now_input_time();
        pointer.button(
            &mut self.state,
            &ButtonEvent {
                button,
                state: if pressed {
                    ButtonState::Pressed
                } else {
                    ButtonState::Released
                },
                serial,
                time,
            },
        );
        pointer.frame(&mut self.state);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn pointer_axis_v120_with_direction(
        &mut self,
        axis: Axis,
        value: f64,
        v120: i32,
        direction: AxisRelativeDirection,
    ) {
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let time = self.state.now_input_time();
        let frame = AxisFrame::new(time)
            .source(AxisSource::Wheel)
            .relative_direction(axis, direction)
            .value(axis, value)
            .v120(axis, v120);
        pointer.axis(&mut self.state, frame);
        pointer.frame(&mut self.state);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn pointer_axis_v120(&mut self, axis: Axis, value: f64, v120: i32) {
        self.pointer_axis_v120_with_direction(axis, value, v120, AxisRelativeDirection::Identical);
    }

    pub fn keyboard_focus(&mut self, surface: Option<&WlSurface>) {
        let keyboard = self
            .state
            .seat
            .get_keyboard()
            .expect("Mock host seat missing keyboard.");
        let serial = SERIAL_COUNTER.next_serial();
        keyboard.set_focus(&mut self.state, surface.cloned(), serial);
        let client = surface.and_then(Resource::client);
        data_device::set_data_device_focus(&self.state.dh, &self.state.seat, client);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn keyboard_key(&mut self, evdev_keycode: u32, pressed: bool) {
        let keyboard = self
            .state
            .seat
            .get_keyboard()
            .expect("Mock host seat missing keyboard.");
        let serial = SERIAL_COUNTER.next_serial();
        let time = self.state.now_input_time();
        let x11_keycode = Keycode::new(evdev_keycode + 8);
        keyboard.input::<(), _>(
            &mut self.state,
            x11_keycode,
            if pressed {
                KeyState::Pressed
            } else {
                KeyState::Released
            },
            serial,
            time,
            |_, _, _| FilterResult::Forward,
        );
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn keyboard_set_modifiers(
        &mut self,
        depressed: u32,
        latched: u32,
        locked: u32,
        layout: u32,
    ) {
        let keyboard = self
            .state
            .seat
            .get_keyboard()
            .expect("Mock host seat missing keyboard.");
        keyboard.with_xkb_state(&mut self.state, |mut ctx: XkbContext<'_>| {
            ctx.set_modifier_mask(depressed, latched, locked, layout);
        });
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn client_clipboard_mime_types(&self) -> Option<&[String]> {
        self.state.client_clipboard_mimes.as_deref()
    }

    pub fn request_client_clipboard(&mut self, mime_type: &str) -> AsyncPipeReader {
        let (reader, write_fd) = AsyncPipeReader::pipe();
        data_device::request_data_device_client_selection(
            &self.state.seat,
            mime_type.to_string(),
            write_fd,
        )
        .expect("Failed to request client clipboard selection on mock host.");
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        reader
    }

    /// Simulates a host compositor emitting an extra `xdg_popup.configure`
    /// without `repositioned` for an already-mapped non-reactive popup.
    pub fn send_spurious_popup_configure(
        &mut self,
        idx: usize,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) {
        let popup = self.state.popups[idx].clone();
        popup.with_pending_state(|state| {
            state.geometry = Rectangle::new((x, y).into(), (width, height).into());
        });
        let prev_reactive = compositor::with_states(popup.wl_surface(), |states| {
            let mut cached = states.cached_state.get::<PopupCachedState>();
            let last_acked = cached
                .current()
                .last_acked
                .as_mut()
                .expect("Popup must be mapped before sending an extra configure.");
            mem::replace(&mut last_acked.state.positioner.reactive, true)
        });
        popup
            .send_configure()
            .expect("Extra host popup configure should succeed.");
        compositor::with_states(popup.wl_surface(), |states| {
            let mut cached = states.cached_state.get::<PopupCachedState>();
            if let Some(last_acked) = cached.current().last_acked.as_mut() {
                last_acked.state.positioner.reactive = prev_reactive;
            }
        });
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn set_host_clipboard(&mut self, mime_types: Vec<String>, payload: Vec<u8>) {
        data_device::set_data_device_selection(
            &self.state.dh,
            &self.state.seat,
            mime_types,
            payload,
        );
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn start_host_dnd(
        &mut self,
        mime_types: Vec<String>,
        dnd_actions: &[SmithayDndAction],
        payload: Vec<u8>,
    ) -> MockDndHandle {
        const BTN_LEFT: u32 = 0x110;
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let press_serial = SERIAL_COUNTER.next_serial();
        let time = self.state.now_input_time();
        pointer.button(
            &mut self.state,
            &ButtonEvent {
                button: BTN_LEFT,
                state: ButtonState::Pressed,
                serial: press_serial,
                time,
            },
        );
        pointer.frame(&mut self.state);

        let inner = Arc::new(Mutex::new(MockDndSourceInner::default()));
        let source = MockDndSource {
            alive: AtomicBool::new(true),
            mime_types,
            dnd_actions: dnd_actions.to_vec(),
            inner: Arc::clone(&inner),
        };
        let start_data = GrabStartData {
            focus: None,
            button: BTN_LEFT,
            location: (0.0, 0.0).into(),
        };
        let grab =
            DnDGrab::new_pointer(&self.state.dh, start_data, source, self.state.seat.clone());
        self.state.last_dnd_drop_validated = None;
        self.state.active_dnd = Some(ActiveHostDnd {
            payload,
            inner: Arc::clone(&inner),
        });
        pointer.set_grab(&mut self.state, grab, press_serial, Focus::Clear);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        MockDndHandle { inner }
    }

    pub fn dnd_drop(&mut self) {
        const BTN_LEFT: u32 = 0x110;
        self.pointer_button(BTN_LEFT, false);
    }
}
