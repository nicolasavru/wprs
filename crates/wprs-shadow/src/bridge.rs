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

//! Main `calloop` runtime wiring `xdg-desktop-portal`, PipeWire capture,
//! Wayland presentation on `wprsd`, EIS input injection, and systemd readiness.

#![forbid(unsafe_code)]

use std::os::fd::AsFd;

use anyhow::Context as _;
use anyhow::Result;
use anyhow::anyhow;
use calloop::EventLoop;
use calloop::Interest;
use calloop::Mode;
use calloop::PostAction;
use calloop::channel::Event as ChannelEvent;
use calloop::generic::Generic;
use calloop::timer::TimeoutAction;
use calloop::timer::Timer;
use smithay_client_toolkit::reexports::calloop_wayland_source::WaylandSource;
use tracing::debug;
use tracing::error;
use tracing::info;
use tracing::warn;

use crate::args::Args;
use crate::input::CursorDivergenceTracker;
use crate::input::EisClient;
use crate::input::EisPollStatus;
use crate::input::StreamMapping;
use crate::input::map_surface_to_stream_pixels;
use crate::pipewire::BufferRelease;
use crate::pipewire::CapturedFrame;
use crate::pipewire::PipeWireClient;
use crate::pipewire::PipeWireConfig;
use crate::pipewire::PipeWireEvent;
use crate::portal::PortalConfig;
use crate::portal::open_portal_session;
use crate::spa_pod::CursorBitmap;
use crate::syncobj::ReleaseDisposition;
use crate::systemd::SystemdNotifier;
use crate::systemd::TerminationSignalSource;
use crate::time::BootTime;
use crate::token::TokenStore;
use crate::token::default_token_path;
use crate::wayland::DmabufPresentOutcome;
use crate::wayland::HostCapabilities;
use crate::wayland::WaylandEvent;
use crate::wayland::WaylandState;

#[cfg(test)]
#[path = "bridge_tests.rs"]
mod tests;

/// Resolves the optional [`TokenStore`] dictated by CLI flags and desktop env.
pub fn resolve_token_store(args: &Args) -> Result<Option<TokenStore>> {
    if args.no_restore_token {
        return Ok(None);
    }
    let path = match &args.restore_token_file {
        Some(path) => path.clone(),
        None => default_token_path(args.session_desktop.as_deref())?,
    };
    Ok(Some(TokenStore::new(path)))
}

/// Builds the [`PortalConfig`] matching `args`.
pub fn build_portal_config(args: &Args) -> PortalConfig {
    PortalConfig {
        interactive: !args.no_interactive,
        enable_input: !args.no_input,
        enable_clipboard: args.clipboard,
        cursor_mode: args.cursor_mode,
        ..PortalConfig::default()
    }
}

/// Builds the [`PipeWireConfig`] from `args` and probed Wayland `caps`.
pub fn build_pipewire_config(args: &Args, caps: &HostCapabilities) -> PipeWireConfig {
    let dmabuf_modifiers = caps.dmabuf_modifiers_for_supported_formats();
    let allow_dmabuf = caps.dmabuf_version.is_some() && !dmabuf_modifiers.is_empty();
    PipeWireConfig {
        fixed_fps: args.fixed_fps,
        dmabuf_modifiers,
        allow_dmabuf,
        enable_sync_timeline: allow_dmabuf,
    }
}

struct BridgeState {
    wayland: WaylandState,
    pipewire: PipeWireClient,
    eis: Option<EisClient>,
    cursor_tracker: CursorDivergenceTracker,
    notifier: SystemdNotifier,
    should_exit: bool,
}

impl BridgeState {
    fn handle_pipewire_event(&mut self, event: PipeWireEvent) {
        match event {
            PipeWireEvent::Frame(CapturedFrame::Shm {
                stream_id,
                format,
                width,
                height,
                stride,
                pixels,
                damage,
            }) => {
                if let Err(err) = self
                    .wayland
                    .present_shm_frame(stream_id, format, width, height, stride, pixels, damage)
                {
                    warn!(stream_id, "Failed to present SHM frame: {err:#}");
                }
            },
            PipeWireEvent::Frame(CapturedFrame::DmaBuf {
                stream_id,
                lease,
                format,
                width,
                height,
                modifier,
                capture_device,
                planes,
                damage,
                sync_timeline,
            }) => {
                if !self.wayland.capabilities().syncobj_supported
                    && let Some(tl) = sync_timeline.as_ref()
                    && let Err(err) = self.pipewire.wait_acquire(
                        capture_device,
                        tl.acquire_fd.as_fd(),
                        tl.acquire_point,
                    )
                {
                    warn!(
                        stream_id,
                        "Explicit-sync acquire wait failed; dropping frame: {err:#}"
                    );
                    self.pipewire.release_buffer(BufferRelease {
                        lease,
                        disposition: ReleaseDisposition::Unused,
                        consumer_fences: Vec::new(),
                    });
                    return;
                }

                match self.wayland.present_dmabuf_frame(
                    stream_id,
                    lease,
                    format,
                    width,
                    height,
                    modifier,
                    capture_device,
                    &planes,
                    &damage,
                    sync_timeline.as_ref(),
                ) {
                    Ok(DmabufPresentOutcome::Presented) => {
                        // Drain immediate explicit-sync buffer release events.
                        self.process_wayland_events();
                    },
                    Ok(DmabufPresentOutcome::WindowNotConfigured) => {
                        self.pipewire.release_buffer(BufferRelease {
                            lease,
                            disposition: ReleaseDisposition::Unused,
                            consumer_fences: Vec::new(),
                        });
                    },
                    Ok(DmabufPresentOutcome::RejectedCrossGpu) => {
                        info!(
                            stream_id,
                            modifier = format_args!("{modifier:#x}"),
                            "Rejecting cross-GPU tiled DMA-BUF; falling back to SHM.",
                        );
                        self.pipewire.release_buffer(BufferRelease {
                            lease,
                            disposition: ReleaseDisposition::Unused,
                            consumer_fences: Vec::new(),
                        });
                        self.pipewire.fallback_stream_to_shm(stream_id);
                    },
                    Ok(DmabufPresentOutcome::Unsupported) => {
                        info!(
                            stream_id,
                            modifier = format_args!("{modifier:#x}"),
                            "Host does not support DMA-BUF format/modifier; falling back to SHM.",
                        );
                        self.pipewire.release_buffer(BufferRelease {
                            lease,
                            disposition: ReleaseDisposition::Unused,
                            consumer_fences: Vec::new(),
                        });
                        self.pipewire.fallback_stream_to_shm(stream_id);
                    },
                    Err(err) => {
                        warn!(stream_id, "Failed to present DMA-BUF frame: {err:#}");
                        self.pipewire.release_buffer(BufferRelease {
                            lease,
                            disposition: ReleaseDisposition::Unused,
                            consumer_fences: Vec::new(),
                        });
                    },
                }
            },
            PipeWireEvent::Cursor { stream_id, cursor } => {
                let remote_visible = match &cursor.bitmap {
                    Some(CursorBitmap::Hidden) => false,
                    Some(CursorBitmap::Image { .. }) => true,
                    None => self.wayland.has_visible_remote_cursor(stream_id),
                };
                let show = self.cursor_tracker.on_remote_cursor(
                    stream_id,
                    cursor.x,
                    cursor.y,
                    remote_visible,
                    BootTime::now(),
                );
                self.wayland.update_remote_cursor(stream_id, cursor, show);
            },
            PipeWireEvent::FormatChanged { stream_id, format } => {
                debug!(
                    stream_id,
                    width = format.size.width,
                    height = format.size.height,
                    pixel_format = ?format.format,
                    modifier = ?format.modifier,
                    "Negotiated PipeWire stream format.",
                );
            },
            PipeWireEvent::StreamError { stream_id, message } => {
                error!(stream_id, %message, "Closing shadowed window after PipeWire stream error.");
                self.close_stream(stream_id);
            },
            PipeWireEvent::StreamClosed { stream_id } => {
                info!(
                    stream_id,
                    "PipeWire stream closed; closing shadowed window."
                );
                self.close_stream(stream_id);
            },
            PipeWireEvent::CoreError { id, res, message } => {
                warn!(id, res, %message, "PipeWire core error received.");
            },
        }
    }

    fn close_stream(&mut self, stream_id: u32) {
        for release in self.wayland.close_stream_window(stream_id) {
            self.pipewire.release_buffer(release);
        }
        self.pipewire.remove_stream(stream_id);
        self.cursor_tracker.remove_stream(stream_id);
        if self.wayland.window_count() == 0 {
            self.should_exit = true;
        }
    }

    fn process_wayland_events(&mut self) {
        let events = self.wayland.drain_events();
        if events.is_empty() {
            return;
        }
        let now = BootTime::now();
        let now_us = now.as_micros_saturating();

        for event in events {
            match event {
                WaylandEvent::WindowClosed { stream_id } => {
                    info!(stream_id, "Shadowed monitor window closed by user.");
                    self.close_stream(stream_id);
                },
                WaylandEvent::ReleaseBuffer(release) => {
                    self.pipewire.release_buffer(release);
                },
                WaylandEvent::PointerEnter {
                    stream_id,
                    position,
                    surface_size,
                    buffer_size,
                } => {
                    let injected = self.eis.as_mut().is_some_and(|eis| {
                        eis.inject_pointer_motion_absolute(
                            stream_id,
                            position,
                            surface_size,
                            now_us,
                        )
                    });
                    let show = if injected
                        && let Some((px, py)) =
                            map_surface_to_stream_pixels(position, surface_size, buffer_size)
                    {
                        self.cursor_tracker
                            .record_injected_position(stream_id, px, py, now)
                    } else {
                        self.cursor_tracker.on_pointer_enter(stream_id, now)
                    };
                    self.wayland.set_cursor_subsurface_visible(stream_id, show);
                },
                WaylandEvent::PointerLeave { stream_id } => {
                    let show = self.cursor_tracker.on_pointer_leave(stream_id, now);
                    self.wayland.set_cursor_subsurface_visible(stream_id, show);
                },
                WaylandEvent::PointerMotion {
                    stream_id,
                    position,
                    surface_size,
                    buffer_size,
                } => {
                    let injected = self.eis.as_mut().is_some_and(|eis| {
                        eis.inject_pointer_motion_absolute(
                            stream_id,
                            position,
                            surface_size,
                            now_us,
                        )
                    });
                    if injected
                        && let Some((px, py)) =
                            map_surface_to_stream_pixels(position, surface_size, buffer_size)
                    {
                        let show = self
                            .cursor_tracker
                            .record_injected_position(stream_id, px, py, now);
                        self.wayland.set_cursor_subsurface_visible(stream_id, show);
                    }
                },
                WaylandEvent::PointerRelativeMotion { stream_id, dx, dy } => {
                    let injected = self
                        .eis
                        .as_mut()
                        .is_some_and(|eis| eis.inject_pointer_motion_relative(dx, dy, now_us));
                    if injected && let Some(sid) = stream_id {
                        let show = self.cursor_tracker.record_relative_motion(sid, now);
                        self.wayland.set_cursor_subsurface_visible(sid, show);
                    }
                },
                WaylandEvent::PointerButton {
                    stream_id: _,
                    button,
                    pressed,
                } => {
                    if let Some(eis) = self.eis.as_mut() {
                        eis.inject_pointer_button(button, pressed, now_us);
                    }
                },
                WaylandEvent::PointerAxis { stream_id: _, plan } => {
                    if let Some(eis) = self.eis.as_mut() {
                        eis.inject_pointer_scroll(plan, now_us);
                    }
                },
                WaylandEvent::KeyboardEnter { stream_id } => {
                    debug!(stream_id, "Keyboard focus entered shadowed window.");
                },
                WaylandEvent::KeyboardLeave => {
                    if let Some(eis) = self.eis.as_mut() {
                        eis.release_all_keys(now_us);
                    }
                },
                WaylandEvent::KeyboardKey { evdev_key, pressed } => {
                    if let Some(eis) = self.eis.as_mut() {
                        eis.inject_keyboard_key(evdev_key, pressed, now_us);
                    }
                },
                WaylandEvent::TouchDown {
                    stream_id,
                    touch_id,
                    position,
                    surface_size,
                } => {
                    if let Some(eis) = self.eis.as_mut() {
                        eis.inject_touch_down(stream_id, touch_id, position, surface_size, now_us);
                    }
                },
                WaylandEvent::TouchMotion {
                    stream_id,
                    touch_id,
                    position,
                    surface_size,
                } => {
                    if let Some(eis) = self.eis.as_mut() {
                        eis.inject_touch_motion(
                            stream_id,
                            touch_id,
                            position,
                            surface_size,
                            now_us,
                        );
                    }
                },
                WaylandEvent::TouchUp { touch_id } => {
                    if let Some(eis) = self.eis.as_mut() {
                        eis.inject_touch_up(touch_id, now_us);
                    }
                },
                WaylandEvent::TouchCancel => {
                    if let Some(eis) = self.eis.as_mut() {
                        eis.inject_touch_cancel_all(now_us);
                    }
                },
            }
        }
    }

    fn shutdown(&mut self) {
        self.notifier.notify_stopping();
        if let Some(eis) = self.eis.as_mut() {
            eis.shutdown(BootTime::now().as_micros_saturating());
        }
        for release in self.wayland.drain_pending_leases() {
            self.pipewire.release_buffer(release);
        }
    }
}

/// Runs the `wprs-shadow` bridge until termination or all monitor streams end.
pub fn run(args: Args) -> Result<()> {
    let notifier = SystemdNotifier::from_current_env();
    let token_store = resolve_token_store(&args)?;
    if args.reset_token
        && let Some(store) = &token_store
        && store.delete()?
    {
        info!(
            path = %store.path().display(),
            "Removed saved portal restore_token (--reset-token).",
        );
    }

    // Connect to `wprsd` first so unreachable display paths fail fast before
    // opening any interactive desktop portal prompt, and so we know host
    // DMA-BUF/syncobj capabilities prior to PipeWire negotiation.
    let (mut wayland, wayland_conn, wayland_queue) =
        WaylandState::connect(args.wayland_display.as_deref(), args.allow_cross_gpu_dmabuf)?;

    let portal_config = build_portal_config(&args);
    let mut portal_session = open_portal_session(&portal_config, token_store.as_ref())
        .map_err(|err| anyhow!("{err}"))?;

    let pipewire_fd = portal_session
        .pipewire_fd
        .take()
        .context("Portal session did not provide a PipeWire remote file descriptor.")?;
    let pw_config = build_pipewire_config(&args, wayland.capabilities());
    let (mut pipewire, pw_rx) = PipeWireClient::connect(pipewire_fd, pw_config)?;

    let mut stream_mappings = Vec::with_capacity(portal_session.streams.len());
    for (idx, stream) in portal_session.streams.iter().enumerate() {
        wayland.open_stream_window(stream)?;
        pipewire.add_stream(stream)?;
        stream_mappings.push(StreamMapping::from_portal_stream(idx, stream));
    }

    let eis = match portal_session.eis_fd.take() {
        Some(fd) => Some(EisClient::new(fd, stream_mappings)?),
        None => None,
    };

    let mut event_loop: EventLoop<BridgeState> =
        EventLoop::try_new().context("Failed to initialize calloop event loop.")?;
    let loop_handle = event_loop.handle();

    let signal_source = TerminationSignalSource::install()?;
    loop_handle
        .insert_source(signal_source, |sig, _, bridge: &mut BridgeState| {
            info!(signal = ?sig, "Received termination signal; shutting down.");
            bridge.should_exit = true;
        })
        .map_err(|err| anyhow!("Failed to register signal source in calloop: {err}."))?;

    loop_handle
        .insert_source(
            WaylandSource::new(wayland_conn, wayland_queue),
            |_, queue, bridge: &mut BridgeState| {
                let dispatched = queue.dispatch_pending(&mut bridge.wayland)?;
                bridge.process_wayland_events();
                Ok(dispatched)
            },
        )
        .map_err(|err| anyhow!("Failed to register Wayland source in calloop: {err}."))?;

    loop_handle
        .insert_source(pw_rx, |event, _, bridge: &mut BridgeState| match event {
            ChannelEvent::Msg(pw_event) => bridge.handle_pipewire_event(pw_event),
            ChannelEvent::Closed => {
                info!("PipeWire event channel closed; exiting.");
                bridge.should_exit = true;
            },
        })
        .map_err(|err| anyhow!("Failed to register PipeWire channel in calloop: {err}."))?;

    if let Some(eis_client) = &eis {
        let eis_source = Generic::new(eis_client.context().clone(), Interest::READ, Mode::Level);
        loop_handle
            .insert_source(eis_source, |_, _, bridge: &mut BridgeState| {
                let Some(client) = bridge.eis.as_mut() else {
                    return Ok(PostAction::Remove);
                };
                match client.poll_readable() {
                    EisPollStatus::Active => Ok(PostAction::Continue),
                    EisPollStatus::Disconnected(reason) => {
                        warn!("{reason} Continuing in read-only capture mode.");
                        bridge.eis = None;
                        Ok(PostAction::Remove)
                    },
                }
            })
            .map_err(|err| anyhow!("Failed to register EIS source in calloop: {err}."))?;
    }

    if let Some(interval) = notifier.watchdog_interval() {
        loop_handle
            .insert_source(
                Timer::from_duration(interval),
                move |_, _, bridge: &mut BridgeState| {
                    bridge.notifier.notify_watchdog();
                    TimeoutAction::ToDuration(interval)
                },
            )
            .map_err(|err| anyhow!("Failed to register systemd watchdog timer: {err}."))?;
    }

    let stream_count = portal_session.streams.len();
    let mut bridge = BridgeState {
        wayland,
        pipewire,
        eis,
        cursor_tracker: CursorDivergenceTracker::default(),
        notifier,
        should_exit: false,
    };

    bridge
        .notifier
        .notify_ready(&format!("Shadowing {stream_count} monitor(s)"));
    info!(
        streams = stream_count,
        input = bridge.eis.is_some(),
        clipboard = portal_session.clipboard_enabled,
        "wprs-shadow is running.",
    );

    let loop_result = loop {
        if bridge.should_exit {
            break Ok(());
        }
        if let Err(err) = event_loop.dispatch(None, &mut bridge) {
            break Err(anyhow!("Event loop dispatch failed: {err}."));
        }
    };

    // Deterministic shutdown: stop input/PipeWire before explicitly closing
    // the portal session so desktop shells do not leak red sharing indicators.
    bridge.shutdown();
    drop(bridge);
    portal_session.close();

    loop_result
}
