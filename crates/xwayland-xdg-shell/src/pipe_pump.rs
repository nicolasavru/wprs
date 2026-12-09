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

//! Non-blocking `calloop` pipe-to-pipe relay pump for XWayland selection and
//! drag-and-drop transfers.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use calloop::Interest;
use calloop::LoopHandle;
use calloop::Mode;
use calloop::PostAction;
use calloop::RegistrationToken;
use calloop::generic::Generic;
use calloop::timer::TimeoutAction;
use calloop::timer::Timer;
use nix::fcntl::FcntlArg;
use nix::fcntl::OFlag;
use nix::fcntl::fcntl;
use nix::unistd;

use crate::prelude::*;

const DATA_TRANSFER_CHUNK_BYTES: usize = 64 * 1024;
const DEFAULT_MAX_TRANSFER_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_MAX_CONCURRENT_TRANSFERS: usize = 32;
const MAX_CHUNKS_PER_DISPATCH: usize = 4;

/// Resource limits enforced on every pipe relay managed by [`PipePump`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct PipePumpConfig {
    pub max_transfer_bytes: usize,
    pub idle_timeout: Duration,
    pub max_concurrent_transfers: usize,
}

impl Default for PipePumpConfig {
    fn default() -> Self {
        Self {
            max_transfer_bytes: DEFAULT_MAX_TRANSFER_BYTES,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
            max_concurrent_transfers: DEFAULT_MAX_CONCURRENT_TRANSFERS,
        }
    }
}

/// Host state exposing its owned [`PipePump`] to `calloop` callbacks without
/// interior mutability.
pub trait PipePumpHost: Sized + 'static {
    fn pipe_pump_mut(&mut self) -> &mut PipePump<Self>;
}

/// Marks `fd` non-blocking while preserving all existing open-file-description
/// flags.
pub fn set_nonblocking(fd: BorrowedFd<'_>) -> io::Result<()> {
    let raw_flags = fcntl(fd, FcntlArg::F_GETFL).map_err(io::Error::from)?;
    let flags = OFlag::from_bits_retain(raw_flags);
    if !flags.contains(OFlag::O_NONBLOCK) {
        fcntl(fd, FcntlArg::F_SETFL(flags | OFlag::O_NONBLOCK)).map_err(io::Error::from)?;
    }
    Ok(())
}

/// Creates a `CLOEXEC` pipe whose read end is marked `O_NONBLOCK` while
/// keeping the write end blocking.
pub fn create_nonblocking_read_pipe() -> io::Result<(OwnedFd, OwnedFd)> {
    let (read_fd, write_fd) = unistd::pipe2(OFlag::O_CLOEXEC).map_err(io::Error::from)?;
    set_nonblocking(read_fd.as_fd())?;
    Ok((read_fd, write_fd))
}

struct RelayEntry {
    read_file: Arc<File>,
    write_file: Arc<File>,
    read_token: Option<RegistrationToken>,
    write_token: Option<RegistrationToken>,
    timer_token: RegistrationToken,
    buf: Vec<u8>,
    write_pos: usize,
    total_bytes: usize,
    last_activity: Instant,
}

/// Manages non-blocking `calloop` direct pipe relays with bounded memory,
/// explicit byte and concurrency caps, and per-transfer idle timeouts.
pub struct PipePump<D: PipePumpHost> {
    lh: LoopHandle<'static, D>,
    config: PipePumpConfig,
    relays: HashMap<u64, RelayEntry>,
    next_relay_id: u64,
}

impl<D: PipePumpHost> fmt::Debug for PipePump<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipePump")
            .field("config", &self.config)
            .field("active_relays", &self.relays.len())
            .finish()
    }
}

impl<D: PipePumpHost> PipePump<D> {
    pub fn new(lh: LoopHandle<'static, D>) -> Self {
        Self::with_config(lh, PipePumpConfig::default())
    }

    pub fn with_config(lh: LoopHandle<'static, D>, config: PipePumpConfig) -> Self {
        Self {
            lh,
            config,
            relays: HashMap::new(),
            next_relay_id: 1,
        }
    }

    pub fn active_transfer_count(&self) -> usize {
        self.relays.len()
    }

    pub fn is_empty(&self) -> bool {
        self.relays.is_empty()
    }

    fn arm_relay_read(&self, relay_id: u64, file: &Arc<File>) -> io::Result<RegistrationToken> {
        self.lh
            .insert_source(
                Generic::new(Arc::clone(file), Interest::READ, Mode::Level),
                move |_, _, host| host.pipe_pump_mut().on_relay_readable(relay_id),
            )
            .map_err(|err| io::Error::other(err.error))
    }

    fn arm_relay_write(&self, relay_id: u64, file: &Arc<File>) -> io::Result<RegistrationToken> {
        self.lh
            .insert_source(
                Generic::new(Arc::clone(file), Interest::WRITE, Mode::Level),
                move |_, _, host| host.pipe_pump_mut().on_relay_writable(relay_id),
            )
            .map_err(|err| io::Error::other(err.error))
    }

    /// Starts a backpressured non-blocking pipe-to-pipe relay on `calloop`
    /// bounded to one chunk buffer, the configured byte cap, the concurrent
    /// transfer cap, and the configured idle timeout.
    pub fn start_relay(&mut self, read_fd: OwnedFd, write_fd: OwnedFd) {
        if self.active_transfer_count() >= self.config.max_concurrent_transfers {
            warn!(
                active = self.active_transfer_count(),
                max = self.config.max_concurrent_transfers,
                "Rejecting pipe relay: concurrent transfer limit reached."
            );
            drop(read_fd);
            drop(write_fd);
            return;
        }

        if let Err(err) = set_nonblocking(read_fd.as_fd()) {
            warn!("Failed to mark relay read pipe non-blocking: {err}");
            return;
        }
        if let Err(err) = set_nonblocking(write_fd.as_fd()) {
            warn!("Failed to mark relay write pipe non-blocking: {err}");
            return;
        }

        let relay_id = self.next_relay_id;
        self.next_relay_id = self
            .next_relay_id
            .checked_add(1)
            .expect("relay ID counter overflowed u64");

        let read_file = Arc::new(File::from(read_fd));
        let write_file = Arc::new(File::from(write_fd));

        let Ok(read_token) = self.arm_relay_read(relay_id, &read_file) else {
            warn!("Failed to register relay read pipe on event loop.");
            return;
        };
        let Ok(timer_token) = self.lh.insert_source(
            Timer::from_duration(self.config.idle_timeout),
            move |_, _, host| host.pipe_pump_mut().on_relay_timer(relay_id),
        ) else {
            self.lh.remove(read_token);
            warn!("Failed to register relay timeout timer.");
            return;
        };

        self.relays.insert(
            relay_id,
            RelayEntry {
                read_file,
                write_file,
                read_token: Some(read_token),
                write_token: None,
                timer_token,
                buf: Vec::new(),
                write_pos: 0,
                total_bytes: 0,
                last_activity: Instant::now(),
            },
        );
    }

    fn finish_relay(&mut self, relay_id: u64, remove_read: bool, remove_write: bool) {
        if let Some(removed) = self.relays.remove(&relay_id) {
            if remove_read && let Some(tok) = removed.read_token {
                self.lh.remove(tok);
            }
            if remove_write && let Some(tok) = removed.write_token {
                self.lh.remove(tok);
            }
            self.lh.remove(removed.timer_token);
        }
    }

    fn drain_relay_buf(entry: &mut RelayEntry) -> io::Result<bool> {
        let mut writer = &*entry.write_file;
        while entry.write_pos < entry.buf.len() {
            match writer.write(&entry.buf[entry.write_pos..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        ErrorKind::WriteZero,
                        "zero-byte write to relay pipe",
                    ));
                },
                Ok(n) => {
                    entry.write_pos += n;
                    entry.last_activity = Instant::now();
                },
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == ErrorKind::WouldBlock => return Ok(false),
                Err(err) => return Err(err),
            }
        }
        entry.buf.clear();
        entry.write_pos = 0;
        Ok(true)
    }

    fn on_relay_readable(&mut self, relay_id: u64) -> io::Result<PostAction> {
        let max_bytes = self.config.max_transfer_bytes;
        let mut chunks_pumped = 0usize;

        while chunks_pumped < MAX_CHUNKS_PER_DISPATCH {
            let Some(entry) = self.relays.get_mut(&relay_id) else {
                return Ok(PostAction::Remove);
            };
            let remaining = max_bytes.saturating_sub(entry.total_bytes);
            if remaining == 0 {
                let mut probe = [0u8; 1];
                match (&*entry.read_file).read(&mut probe) {
                    Ok(0) => {
                        self.finish_relay(relay_id, false, true);
                        return Ok(PostAction::Remove);
                    },
                    Ok(_) => {
                        warn!(
                            relay_id,
                            max_bytes, "Aborting pipe relay that exceeded byte cap."
                        );
                        self.finish_relay(relay_id, false, true);
                        return Ok(PostAction::Remove);
                    },
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        return Ok(PostAction::Continue);
                    },
                    Err(err) => {
                        warn!(relay_id, "Error reading relay pipe: {err}");
                        self.finish_relay(relay_id, false, true);
                        return Ok(PostAction::Remove);
                    },
                }
            }

            let target = DATA_TRANSFER_CHUNK_BYTES.min(remaining);
            entry.buf.resize(target, 0);
            match (&*entry.read_file).read(&mut entry.buf) {
                Ok(0) => {
                    self.finish_relay(relay_id, false, true);
                    return Ok(PostAction::Remove);
                },
                Ok(n) => {
                    entry.buf.truncate(n);
                    entry.write_pos = 0;
                    entry.total_bytes += n;
                    entry.last_activity = Instant::now();
                    chunks_pumped += 1;

                    match Self::drain_relay_buf(entry) {
                        Ok(true) => {},
                        Ok(false) => {
                            let write_file = Arc::clone(&entry.write_file);
                            match self.arm_relay_write(relay_id, &write_file) {
                                Ok(write_token) => {
                                    if let Some(entry) = self.relays.get_mut(&relay_id) {
                                        entry.read_token = None;
                                        entry.write_token = Some(write_token);
                                    } else {
                                        self.lh.remove(write_token);
                                    }
                                },
                                Err(err) => {
                                    warn!(
                                        relay_id,
                                        "Failed to arm relay write pipe on event loop: {err}"
                                    );
                                    self.finish_relay(relay_id, false, true);
                                },
                            }
                            return Ok(PostAction::Remove);
                        },
                        Err(err) => {
                            if matches!(
                                err.kind(),
                                ErrorKind::BrokenPipe | ErrorKind::ConnectionReset
                            ) {
                                debug!(relay_id, "Relay destination closed pipe early.");
                            } else {
                                warn!(relay_id, "Error writing relay pipe: {err}");
                            }
                            self.finish_relay(relay_id, false, true);
                            return Ok(PostAction::Remove);
                        },
                    }
                },
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == ErrorKind::WouldBlock => {
                    entry.buf.clear();
                    return Ok(PostAction::Continue);
                },
                Err(err) => {
                    warn!(relay_id, "Error reading relay pipe: {err}");
                    self.finish_relay(relay_id, false, true);
                    return Ok(PostAction::Remove);
                },
            }
        }

        Ok(PostAction::Continue)
    }

    fn on_relay_writable(&mut self, relay_id: u64) -> io::Result<PostAction> {
        let Some(entry) = self.relays.get_mut(&relay_id) else {
            return Ok(PostAction::Remove);
        };
        match Self::drain_relay_buf(entry) {
            Ok(true) => {
                let read_file = Arc::clone(&entry.read_file);
                match self.arm_relay_read(relay_id, &read_file) {
                    Ok(read_token) => {
                        if let Some(entry) = self.relays.get_mut(&relay_id) {
                            entry.write_token = None;
                            entry.read_token = Some(read_token);
                        } else {
                            self.lh.remove(read_token);
                        }
                    },
                    Err(err) => {
                        warn!(
                            relay_id,
                            "Failed to re-arm relay read pipe on event loop: {err}"
                        );
                        self.finish_relay(relay_id, true, false);
                    },
                }
                Ok(PostAction::Remove)
            },
            Ok(false) => Ok(PostAction::Continue),
            Err(err) => {
                if matches!(
                    err.kind(),
                    ErrorKind::BrokenPipe | ErrorKind::ConnectionReset
                ) {
                    debug!(relay_id, "Relay destination closed pipe early.");
                } else {
                    warn!(relay_id, "Error writing relay pipe: {err}");
                }
                self.finish_relay(relay_id, true, false);
                Ok(PostAction::Remove)
            },
        }
    }

    fn on_relay_timer(&mut self, relay_id: u64) -> TimeoutAction {
        let Some(entry) = self.relays.get(&relay_id) else {
            return TimeoutAction::Drop;
        };
        let elapsed = entry.last_activity.elapsed();
        if elapsed < self.config.idle_timeout {
            return TimeoutAction::ToDuration(self.config.idle_timeout - elapsed);
        }
        warn!(
            relay_id,
            timeout = ?self.config.idle_timeout,
            "Pipe relay timed out."
        );
        self.finish_relay(relay_id, true, true);
        TimeoutAction::Drop
    }

    /// Cancels all active relays immediately, removing every `calloop` source
    /// and closing every fd.
    pub fn cancel_all(&mut self) {
        for (_, relay) in self.relays.drain() {
            if let Some(tok) = relay.read_token {
                self.lh.remove(tok);
            }
            if let Some(tok) = relay.write_token {
                self.lh.remove(tok);
            }
            self.lh.remove(relay.timer_token);
        }
    }
}

impl<D: PipePumpHost> Drop for PipePump<D> {
    fn drop(&mut self) {
        self.cancel_all();
    }
}
