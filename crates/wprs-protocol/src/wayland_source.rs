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

//! Reconnectable `calloop` event source wrapping a Wayland client connection.

use std::io;

use calloop::EventSource;
use calloop::Interest;
use calloop::Mode;
use calloop::Poll;
use calloop::PostAction;
use calloop::Readiness;
use calloop::Token;
use calloop::TokenFactory;
use calloop::generic::Generic;
use wayland_client::Connection;
use wayland_client::DispatchError;
use wayland_client::EventQueue;
use wayland_client::backend::ReadEventsGuard;
use wayland_client::backend::WaylandError;

/// Event yielded by [`ReconnectableWaylandSource`].
#[derive(Debug)]
pub enum OuterWaylandEvent {
    Dispatch,
    Disconnected(String),
}

/// `calloop` [`EventSource`] driving an outer Wayland [`Connection`] /
/// [`EventQueue`] so outer compositor disconnects and protocol errors deliver
/// [`OuterWaylandEvent::Disconnected`] and remove only this source instead of
/// aborting the event loop, while dynamically toggling [`Interest::WRITE`] on
/// `WouldBlock` flushes so buffered requests drain without busy-spinning.
#[derive(Debug)]
pub struct ReconnectableWaylandSource<D> {
    queue: EventQueue<D>,
    connection_source: Generic<Connection>,
    read_guard: Option<ReadEventsGuard>,
    disconnect_token: Option<Token>,
    pending_disconnect: Option<String>,
    disconnected: bool,
    desired_write_interest: bool,
    registered_write_interest: bool,
}

impl<D> ReconnectableWaylandSource<D> {
    pub fn new(conn: Connection, queue: EventQueue<D>) -> Self {
        Self {
            queue,
            connection_source: Generic::new(conn, Interest::READ, Mode::Level),
            read_guard: None,
            disconnect_token: None,
            pending_disconnect: None,
            disconnected: false,
            desired_write_interest: false,
            registered_write_interest: false,
        }
    }

    fn flush_queue(&mut self) -> std::result::Result<(), String> {
        loop {
            match self.queue.flush() {
                Ok(()) => {
                    self.desired_write_interest = false;
                    return Ok(());
                },
                Err(WaylandError::Io(err)) if err.kind() == io::ErrorKind::Interrupted => {
                    continue;
                },
                Err(WaylandError::Io(err)) if err.kind() == io::ErrorKind::WouldBlock => {
                    self.desired_write_interest = true;
                    return Ok(());
                },
                Err(err) => {
                    return Err(err.to_string());
                },
            }
        }
    }

    fn needs_reregister(&self) -> bool {
        self.desired_write_interest != self.registered_write_interest
    }

    fn desired_interest(&self) -> Interest {
        if self.desired_write_interest {
            Interest::BOTH
        } else {
            Interest::READ
        }
    }
}

impl<D> EventSource for ReconnectableWaylandSource<D> {
    type Event = OuterWaylandEvent;
    type Metadata = EventQueue<D>;
    type Ret = std::result::Result<usize, DispatchError>;
    type Error = calloop::Error;

    const NEEDS_EXTRA_LIFECYCLE_EVENTS: bool = true;

    fn process_events<F>(
        &mut self,
        _readiness: Readiness,
        _token: Token,
        mut callback: F,
    ) -> calloop::Result<PostAction>
    where
        F: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        if self.disconnected {
            return Ok(PostAction::Remove);
        }

        if let Some(reason) = self.pending_disconnect.take() {
            self.disconnected = true;
            let _ = callback(OuterWaylandEvent::Disconnected(reason), &mut self.queue);
            return Ok(PostAction::Remove);
        }

        let mut disconnect_reason = None;
        loop {
            match callback(OuterWaylandEvent::Dispatch, &mut self.queue) {
                Ok(0) => break,
                Ok(_) => continue,
                Err(err) => {
                    disconnect_reason = Some(err.to_string());
                    break;
                },
            }
        }

        if disconnect_reason.is_none()
            && let Err(reason) = self.flush_queue()
        {
            disconnect_reason = Some(reason);
        }

        if disconnect_reason.is_none() {
            disconnect_reason = self
                .connection_source
                .get_ref()
                .backend()
                .last_error()
                .map(|err| err.to_string());
        }

        if let Some(reason) = disconnect_reason {
            self.disconnected = true;
            let _ = callback(OuterWaylandEvent::Disconnected(reason), &mut self.queue);
            return Ok(PostAction::Remove);
        }

        if self.needs_reregister() {
            Ok(PostAction::Reregister)
        } else {
            Ok(PostAction::Continue)
        }
    }

    fn register(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.disconnect_token = Some(token_factory.token());
        self.connection_source.interest = self.desired_interest();
        self.connection_source.register(poll, token_factory)?;
        self.registered_write_interest = self.desired_write_interest;
        Ok(())
    }

    fn reregister(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.disconnect_token = Some(token_factory.token());
        self.connection_source.interest = self.desired_interest();
        self.connection_source.reregister(poll, token_factory)?;
        self.registered_write_interest = self.desired_write_interest;
        Ok(())
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        self.disconnect_token = None;
        self.connection_source.unregister(poll)
    }

    fn before_sleep(&mut self) -> calloop::Result<Option<(Readiness, Token)>> {
        if self.disconnected {
            return Ok(None);
        }
        let synthetic_token = self
            .disconnect_token
            .expect("ReconnectableWaylandSource registered before before_sleep");
        if let Some(err) = self.connection_source.get_ref().backend().last_error() {
            self.pending_disconnect = Some(err.to_string());
            return Ok(Some((Readiness::EMPTY, synthetic_token)));
        }
        if let Err(reason) = self.flush_queue() {
            self.pending_disconnect = Some(reason);
            return Ok(Some((Readiness::EMPTY, synthetic_token)));
        }
        if self.needs_reregister() {
            return Ok(Some((Readiness::EMPTY, synthetic_token)));
        }
        self.read_guard = self.queue.prepare_read();
        match self.read_guard {
            Some(_) => Ok(None),
            None => Ok(Some((Readiness::EMPTY, synthetic_token))),
        }
    }

    fn before_handle_events(&mut self, events: calloop::EventIterator<'_>) {
        let guard = self.read_guard.take();
        if self.disconnected || self.pending_disconnect.is_some() {
            return;
        }
        // `calloop 0.14.5` hardcodes `Readiness::error = false` on all FDs and
        // maps `EPOLLERR|EPOLLHUP` into `readable`.
        let should_read = events.into_iter().any(|(readiness, _)| readiness.readable);
        if should_read && let Some(guard) = guard {
            match guard.read() {
                Ok(_) => {},
                Err(WaylandError::Io(err))
                    if matches!(
                        err.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                    ) => {},
                Err(err) => {
                    self.pending_disconnect = Some(err.to_string());
                },
            }
        }
    }
}
