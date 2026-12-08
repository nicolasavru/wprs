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

//! Lightweight floating Wayland touch-prompt window built on
//! `smithay-client-toolkit` (`zwlr_layer_shell_v1` overlay when advertised,
//! falling back cleanly to a fixed-size `xdg_toplevel`).

#![forbid(unsafe_code)]

use std::num::NonZeroU32;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use smithay_client_toolkit::compositor::CompositorHandler;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::delegate_dispatch2;
use smithay_client_toolkit::delegate_registry;
use smithay_client_toolkit::dispatch2::Dispatch2;
use smithay_client_toolkit::output::OutputHandler;
use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::reexports::calloop::EventLoop;
use smithay_client_toolkit::reexports::calloop::channel;
use smithay_client_toolkit::reexports::calloop::channel::Event as ChannelEvent;
use smithay_client_toolkit::reexports::calloop_wayland_source::WaylandSource;
use smithay_client_toolkit::registry::ProvidesRegistryState;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::registry_handlers;
use smithay_client_toolkit::seat::Capability;
use smithay_client_toolkit::seat::SeatHandler;
use smithay_client_toolkit::seat::SeatState;
use smithay_client_toolkit::seat::pointer::PointerEvent;
use smithay_client_toolkit::seat::pointer::PointerEventKind;
use smithay_client_toolkit::seat::pointer::PointerHandler;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::wlr_layer::Anchor;
use smithay_client_toolkit::shell::wlr_layer::KeyboardInteractivity;
use smithay_client_toolkit::shell::wlr_layer::Layer;
use smithay_client_toolkit::shell::wlr_layer::LayerShell;
use smithay_client_toolkit::shell::wlr_layer::LayerShellHandler;
use smithay_client_toolkit::shell::wlr_layer::LayerSurface;
use smithay_client_toolkit::shell::wlr_layer::LayerSurfaceConfigure;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shell::xdg::window::Window;
use smithay_client_toolkit::shell::xdg::window::WindowConfigure;
use smithay_client_toolkit::shell::xdg::window::WindowDecorations;
use smithay_client_toolkit::shell::xdg::window::WindowHandler;
use smithay_client_toolkit::shm::Shm;
use smithay_client_toolkit::shm::ShmHandler;
use smithay_client_toolkit::shm::slot::SlotPool;
use tracing::debug;
use tracing::warn;
use wayland_client::Connection;
use wayland_client::QueueHandle;
use wayland_client::WEnum;
use wayland_client::globals::registry_queue_init;
use wayland_client::protocol::wl_keyboard;
use wayland_client::protocol::wl_output;
use wayland_client::protocol::wl_pointer;
use wayland_client::protocol::wl_seat;
use wayland_client::protocol::wl_shm;
use wayland_client::protocol::wl_surface;

use crate::ctaphid::TouchPromptInfo;
use crate::font::PROMPT_HEIGHT;
use crate::font::PROMPT_WIDTH;
use crate::font::cancel_button_rect;
use crate::font::render_prompt_card;

#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;

/// Application ID / wlr-layer-shell namespace for the touch-prompt surface.
pub const PROMPT_APP_ID: &str = "fidofwd-prompt";

/// Window title used for the `xdg_toplevel` fallback path.
pub const PROMPT_TITLE: &str = "Touch security key";

/// Linux evdev keycode for `Escape` delivered in `wl_keyboard.key`.
pub const KEY_ESC: u32 = 1;

/// Linux input button code for primary/left pointer button (`BTN_LEFT`).
pub const BTN_LEFT: u32 = 0x110;

/// Sanitized data rendered in the touch-prompt card.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PromptRequest {
    /// Active CTAPHID channel ID.
    pub cid: u32,
    /// Card heading text.
    pub title: String,
    /// Optional sanitized relying party ID (`rpId`).
    pub rp_id: Option<String>,
    /// Optional sanitized secondary line.
    pub subtitle: Option<String>,
}

impl From<TouchPromptInfo> for PromptRequest {
    fn from(info: TouchPromptInfo) -> Self {
        Self {
            cid: info.cid,
            title: info.title,
            rp_id: info.rp_id,
            subtitle: info.subtitle,
        }
    }
}

/// Abstract touch-prompt presenter used by the local forwarder loop.
pub trait PromptController: Send + 'static {
    /// Displays or refreshes the prompt; `on_cancel` fires if the user cancels.
    fn show(&mut self, request: PromptRequest, on_cancel: Box<dyn FnOnce() + Send>);

    /// Immediately closes any active prompt without invoking `on_cancel`.
    fn close(&mut self);
}

/// No-op prompt controller used when `--no-prompt` is passed.
#[derive(Debug, Default)]
pub struct NoopPromptController;

impl PromptController for NoopPromptController {
    fn show(&mut self, _request: PromptRequest, _on_cancel: Box<dyn FnOnce() + Send>) {}

    fn close(&mut self) {}
}

enum PromptCommand {
    Update {
        request: PromptRequest,
        on_cancel: Box<dyn FnOnce() + Send>,
    },
    Close,
}

enum PromptSurface {
    Layer(LayerSurface),
    Xdg(Window),
}

impl PromptSurface {
    fn wl_surface(&self) -> &wl_surface::WlSurface {
        match self {
            Self::Layer(layer) => layer.wl_surface(),
            Self::Xdg(window) => window.wl_surface(),
        }
    }

    fn commit(&self) {
        match self {
            Self::Layer(layer) => layer.commit(),
            Self::Xdg(window) => window.commit(),
        }
    }
}

struct PromptKeyboardData;

struct PromptApp {
    registry_state: RegistryState,
    seat_state: SeatState,
    output_state: OutputState,
    shm: Shm,
    pool: SlotPool,
    surface: PromptSurface,
    width: u32,
    height: u32,
    scale: u32,
    configured: bool,
    cancel_hovered: bool,
    request: PromptRequest,
    on_cancel: Option<Box<dyn FnOnce() + Send>>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    pointer: Option<wl_pointer::WlPointer>,
    exit: bool,
}

impl PromptApp {
    fn trigger_cancel(&mut self) {
        if let Some(cancel) = self.on_cancel.take() {
            cancel();
        }
        self.exit = true;
    }

    fn draw(&mut self) {
        let width = self.width.max(1);
        let height = self.height.max(1);
        let scale = self.scale.max(1);
        let px_w = width.saturating_mul(scale);
        let px_h = height.saturating_mul(scale);
        let stride = (px_w as i32).saturating_mul(4);

        let (buffer, canvas) = match self.pool.create_buffer(
            px_w as i32,
            px_h as i32,
            stride,
            wl_shm::Format::Argb8888,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                warn!("Failed to allocate Wayland SHM buffer for prompt: {err}");
                return;
            },
        };

        render_prompt_card(
            canvas,
            width,
            height,
            scale,
            &self.request.title,
            self.request.rp_id.as_deref(),
            self.request.subtitle.as_deref(),
            self.cancel_hovered,
        );

        let wl_surface = self.surface.wl_surface();
        wl_surface.set_buffer_scale(scale as i32);
        wl_surface.damage_buffer(0, 0, px_w as i32, px_h as i32);
        if let Err(err) = buffer.attach_to(wl_surface) {
            warn!("Failed to attach Wayland buffer to prompt surface: {err}");
            return;
        }
        self.surface.commit();
    }
}

impl Dispatch2<wl_keyboard::WlKeyboard, PromptApp> for PromptKeyboardData {
    fn event(
        &self,
        state: &mut PromptApp,
        _proxy: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _conn: &Connection,
        _qh: &QueueHandle<PromptApp>,
    ) {
        if let wl_keyboard::Event::Key {
            key: KEY_ESC,
            state: WEnum::Value(wl_keyboard::KeyState::Pressed),
            ..
        } = event
        {
            debug!("Escape pressed in Wayland touch prompt; cancelling request.");
            state.trigger_cancel();
        }
    }
}

impl CompositorHandler for PromptApp {
    fn scale_factor_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        new_factor: i32,
    ) {
        let next_scale = new_factor.max(1) as u32;
        if next_scale != self.scale {
            self.scale = next_scale;
            if self.configured {
                self.draw();
            }
        }
    }

    fn transform_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _new_transform: wl_output::Transform,
    ) {
    }

    fn frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _time: u32,
    ) {
    }

    fn surface_enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }

    fn surface_leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _surface: &wl_surface::WlSurface,
        _output: &wl_output::WlOutput,
    ) {
    }
}

impl OutputHandler for PromptApp {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }

    fn new_output(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }

    fn update_output(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }

    fn output_destroyed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _output: wl_output::WlOutput,
    ) {
    }
}

impl ShmHandler for PromptApp {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

impl SeatHandler for PromptApp {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seat_state
    }

    fn new_seat(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _seat: wl_seat::WlSeat) {}

    fn new_capability(
        &mut self,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
        seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Keyboard && self.keyboard.is_none() {
            let kb = seat.get_keyboard(qh, PromptKeyboardData);
            self.keyboard = Some(kb);
        }
        if capability == Capability::Pointer && self.pointer.is_none() {
            match self.seat_state.get_pointer(qh, &seat) {
                Ok(pointer) => self.pointer = Some(pointer),
                Err(err) => debug!("Failed to obtain wl_pointer for prompt: {err}"),
            }
        }
    }

    fn remove_capability(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _seat: wl_seat::WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Keyboard
            && let Some(kb) = self.keyboard.take()
        {
            kb.release();
        }
        if capability == Capability::Pointer
            && let Some(pointer) = self.pointer.take()
        {
            pointer.release();
        }
    }

    fn remove_seat(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _seat: wl_seat::WlSeat) {
    }
}

impl PointerHandler for PromptApp {
    fn pointer_frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _pointer: &wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        let cancel_rect = cancel_button_rect(self.width, self.height);
        for event in events {
            if &event.surface != self.surface.wl_surface() {
                continue;
            }
            let (px, py) = event.position;
            match event.kind {
                PointerEventKind::Enter { .. } | PointerEventKind::Motion { .. } => {
                    let hovered = cancel_rect.contains(px, py);
                    if hovered != self.cancel_hovered {
                        self.cancel_hovered = hovered;
                        if self.configured {
                            self.draw();
                        }
                    }
                },
                PointerEventKind::Leave { .. } => {
                    if self.cancel_hovered {
                        self.cancel_hovered = false;
                        if self.configured {
                            self.draw();
                        }
                    }
                },
                PointerEventKind::Press {
                    button: BTN_LEFT, ..
                } => {
                    if cancel_rect.contains(px, py) {
                        debug!("Cancel button clicked in Wayland touch prompt.");
                        self.trigger_cancel();
                    }
                },
                PointerEventKind::Press { .. }
                | PointerEventKind::Release { .. }
                | PointerEventKind::Axis { .. } => {},
            }
        }
    }
}

impl LayerShellHandler for PromptApp {
    fn closed(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _layer: &LayerSurface) {
        self.trigger_cancel();
    }

    fn configure(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _layer: &LayerSurface,
        configure: LayerSurfaceConfigure,
        _serial: u32,
    ) {
        self.width = NonZeroU32::new(configure.new_size.0).map_or(PROMPT_WIDTH, NonZeroU32::get);
        self.height = NonZeroU32::new(configure.new_size.1).map_or(PROMPT_HEIGHT, NonZeroU32::get);
        self.configured = true;
        self.draw();
    }
}

impl WindowHandler for PromptApp {
    fn request_close(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _window: &Window) {
        self.trigger_cancel();
    }

    fn configure(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _window: &Window,
        configure: WindowConfigure,
        _serial: u32,
    ) {
        self.width = configure.new_size.0.map_or(PROMPT_WIDTH, NonZeroU32::get);
        self.height = configure.new_size.1.map_or(PROMPT_HEIGHT, NonZeroU32::get);
        self.configured = true;
        self.draw();
    }
}

delegate_registry!(PromptApp);

impl ProvidesRegistryState for PromptApp {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }

    registry_handlers![OutputState, SeatState];
}

delegate_dispatch2!(PromptApp);

fn run_wayland_prompt_loop(
    conn: Connection,
    request: PromptRequest,
    on_cancel: Box<dyn FnOnce() + Send>,
    cmd_rx: channel::Channel<PromptCommand>,
) -> Result<()> {
    let (globals, event_queue) =
        registry_queue_init::<PromptApp>(&conn).context("Failed to query Wayland globals.")?;
    let qh = event_queue.handle();

    let compositor =
        CompositorState::bind(&globals, &qh).context("Wayland wl_compositor not available.")?;
    let shm = Shm::bind(&globals, &qh).context("Wayland wl_shm not available.")?;
    let wl_surface = compositor.create_surface(&qh);

    let prompt_surface = match LayerShell::bind(&globals, &qh) {
        Ok(layer_shell) => {
            let layer = layer_shell.create_layer_surface(
                &qh,
                wl_surface,
                Layer::Overlay,
                Some(PROMPT_APP_ID),
                None,
            );
            // Empty anchors center the overlay on the active output per
            // wlr-layer-shell-unstable-v1.
            layer.set_anchor(Anchor::empty());
            layer.set_keyboard_interactivity(KeyboardInteractivity::OnDemand);
            layer.set_size(PROMPT_WIDTH, PROMPT_HEIGHT);
            layer.commit();
            PromptSurface::Layer(layer)
        },
        Err(_) => {
            let xdg_shell =
                XdgShell::bind(&globals, &qh).context("Wayland xdg_wm_base not available.")?;
            let window = xdg_shell.create_window(wl_surface, WindowDecorations::RequestServer, &qh);
            window.set_title(PROMPT_TITLE);
            window.set_app_id(PROMPT_APP_ID);
            window.set_min_size(Some((PROMPT_WIDTH, PROMPT_HEIGHT)));
            window.set_max_size(Some((PROMPT_WIDTH, PROMPT_HEIGHT)));
            window.commit();
            PromptSurface::Xdg(window)
        },
    };

    let pool = SlotPool::new((PROMPT_WIDTH * PROMPT_HEIGHT * 4) as usize, &shm)
        .context("Failed to allocate Wayland SHM SlotPool.")?;

    let mut event_loop: EventLoop<PromptApp> =
        EventLoop::try_new().context("Failed to create Wayland prompt calloop event loop.")?;
    let loop_handle = event_loop.handle();
    WaylandSource::new(conn.clone(), event_queue)
        .insert(loop_handle.clone())
        .map_err(|err| anyhow::anyhow!("Failed to register WaylandSource in calloop: {err}."))?;

    loop_handle
        .insert_source(cmd_rx, |event, _, state: &mut PromptApp| match event {
            ChannelEvent::Msg(PromptCommand::Update { request, on_cancel }) => {
                state.request = request;
                state.on_cancel = Some(on_cancel);
                if state.configured {
                    state.draw();
                }
            },
            ChannelEvent::Msg(PromptCommand::Close) | ChannelEvent::Closed => {
                state.on_cancel = None;
                state.exit = true;
            },
        })
        .map_err(|err| anyhow::anyhow!("Failed to register prompt command channel: {err}."))?;

    let mut app = PromptApp {
        registry_state: RegistryState::new(&globals),
        seat_state: SeatState::new(&globals, &qh),
        output_state: OutputState::new(&globals, &qh),
        shm,
        pool,
        surface: prompt_surface,
        width: PROMPT_WIDTH,
        height: PROMPT_HEIGHT,
        scale: 1,
        configured: false,
        cancel_hovered: false,
        request,
        on_cancel: Some(on_cancel),
        keyboard: None,
        pointer: None,
        exit: false,
    };

    let _ = conn.flush();
    while !app.exit {
        event_loop
            .dispatch(Some(Duration::from_secs(60)), &mut app)
            .context("Wayland prompt event loop dispatch failed.")?;
        let _ = conn.flush();
    }

    drop(app);
    let _ = conn.flush();
    Ok(())
}

type WaylandConnector = Box<dyn FnMut() -> Result<Connection> + Send>;

struct ActivePrompt {
    cmd_tx: channel::Sender<PromptCommand>,
    handle: JoinHandle<()>,
}

/// Floating Wayland touch-prompt controller backed by a dedicated `calloop`
/// thread with instantaneous programmatic close.
pub struct WaylandPromptController {
    connector: WaylandConnector,
    active: Option<ActivePrompt>,
    warned_unavailable: bool,
}

impl Default for WaylandPromptController {
    fn default() -> Self {
        Self::new()
    }
}

impl WaylandPromptController {
    /// Creates a [`WaylandPromptController`] connecting via `$WAYLAND_DISPLAY`.
    pub fn new() -> Self {
        Self::with_connector(|| {
            Connection::connect_to_env().context("Failed to connect to Wayland display.")
        })
    }

    /// Creates a [`WaylandPromptController`] using a custom connection factory
    /// (used by headless Wayland integration tests).
    pub fn with_connector<F>(connector: F) -> Self
    where
        F: FnMut() -> Result<Connection> + Send + 'static,
    {
        Self {
            connector: Box::new(connector),
            active: None,
            warned_unavailable: false,
        }
    }

    fn spawn_prompt(&mut self, request: PromptRequest, on_cancel: Box<dyn FnOnce() + Send>) {
        let conn = match (self.connector)() {
            Ok(conn) => {
                self.warned_unavailable = false;
                conn
            },
            Err(err) => {
                if !self.warned_unavailable {
                    warn!("Wayland prompt unavailable (continuing without GUI prompt): {err:#}");
                    self.warned_unavailable = true;
                } else {
                    debug!("Wayland prompt still unavailable: {err:#}");
                }
                return;
            },
        };

        let (cmd_tx, cmd_rx) = channel::channel();
        let handle = thread::spawn(move || {
            if let Err(err) = run_wayland_prompt_loop(conn, request, on_cancel, cmd_rx) {
                debug!("Wayland prompt loop exited with error: {err:#}");
            }
        });
        self.active = Some(ActivePrompt { cmd_tx, handle });
    }
}

impl PromptController for WaylandPromptController {
    fn show(&mut self, request: PromptRequest, on_cancel: Box<dyn FnOnce() + Send>) {
        if let Some(active) = &self.active {
            if !active.handle.is_finished() {
                match active
                    .cmd_tx
                    .send(PromptCommand::Update { request, on_cancel })
                {
                    Ok(()) => return,
                    Err(err) => {
                        let PromptCommand::Update { request, on_cancel } = err.0 else {
                            unreachable!("only PromptCommand::Update is sent here");
                        };
                        self.close();
                        self.spawn_prompt(request, on_cancel);
                        return;
                    },
                }
            }
            self.close();
        }
        self.spawn_prompt(request, on_cancel);
    }

    fn close(&mut self) {
        if let Some(active) = self.active.take() {
            let _ = active.cmd_tx.send(PromptCommand::Close);
            let _ = active.handle.join();
        }
    }
}

impl Drop for WaylandPromptController {
    fn drop(&mut self) {
        self.close();
    }
}
