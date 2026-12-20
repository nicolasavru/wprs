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

//! Shared non-blocking `calloop` pipe pump for clipboard, primary selection,
//! drag-and-drop, and XWayland selection transfers.
//!
//! Replaces thread-per-transfer blocking pipe I/O with single-threaded
//! `O_NONBLOCK` `calloop::generic::Generic` sources guarded by an explicit
//! per-transfer byte cap, concurrent transfer limit, and idle timeout.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::fmt;
use std::fs::File;
use std::io;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
use std::mem;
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
use nix::fcntl::FdFlag;
use nix::fcntl::OFlag;
use nix::fcntl::fcntl;
use nix::unistd;

use crate::prelude::*;
use crate::serialization::wayland::DATA_TRANSFER_CHUNK_BYTES;
use crate::serialization::wayland::DataToTransfer;
use crate::serialization::wayland::TransferId;

/// Default maximum payload bytes allowed per selection or DnD transfer (64 MiB).
pub const DEFAULT_MAX_TRANSFER_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum buffered unwritten bytes queued for a slow inbound pipe
/// destination before aborting the transfer (8 MiB).
pub const DEFAULT_MAX_QUEUED_WRITE_BYTES: usize = 8 * 1024 * 1024;

/// Default idle timeout before a stalled selection or DnD pipe is aborted.
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(10);

/// Default maximum number of concurrent active transfers (readers, writers,
/// and relays combined) managed by a [`PipePump`].
pub const DEFAULT_MAX_CONCURRENT_TRANSFERS: usize = 32;

/// Maximum `DATA_TRANSFER_CHUNK_BYTES` chunks pumped per `calloop` dispatch
/// turn so large transfers cannot starve input or Wayland frame delivery.
const MAX_CHUNKS_PER_DISPATCH: usize = 4;

/// Maximum bytes written synchronously per step before yielding back to
/// `calloop`.
const MAX_WRITE_BYTES_PER_STEP: usize = MAX_CHUNKS_PER_DISPATCH * DATA_TRANSFER_CHUNK_BYTES;

/// Resource limits enforced on every transfer managed by [`PipePump`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct PipePumpConfig {
    pub max_transfer_bytes: usize,
    pub max_queued_write_bytes: usize,
    pub idle_timeout: Duration,
    pub max_concurrent_transfers: usize,
}

impl Default for PipePumpConfig {
    fn default() -> Self {
        Self {
            max_transfer_bytes: DEFAULT_MAX_TRANSFER_BYTES,
            max_queued_write_bytes: DEFAULT_MAX_QUEUED_WRITE_BYTES,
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

/// Marks `fd` close-on-exec (`FD_CLOEXEC`) while preserving all other
/// descriptor flags.
pub fn set_cloexec(fd: BorrowedFd<'_>) -> io::Result<()> {
    let raw_flags = fcntl(fd, FcntlArg::F_GETFD).map_err(io::Error::from)?;
    let flags = FdFlag::from_bits_retain(raw_flags);
    if !flags.contains(FdFlag::FD_CLOEXEC) {
        fcntl(fd, FcntlArg::F_SETFD(flags | FdFlag::FD_CLOEXEC)).map_err(io::Error::from)?;
    }
    Ok(())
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

/// Creates a `CLOEXEC` pipe portably across Linux (`pipe2(O_CLOEXEC)`) and
/// non-Linux Unix (`pipe()` followed by `fcntl(F_SETFD, FD_CLOEXEC)` on both
/// ends, closing both descriptors if `fcntl` fails).
pub fn create_cloexec_pipe() -> io::Result<(OwnedFd, OwnedFd)> {
    #[cfg(target_os = "linux")]
    {
        unistd::pipe2(OFlag::O_CLOEXEC).map_err(io::Error::from)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let (read_fd, write_fd) = unistd::pipe().map_err(io::Error::from)?;
        set_cloexec(read_fd.as_fd())?;
        set_cloexec(write_fd.as_fd())?;
        Ok((read_fd, write_fd))
    }
}

/// Creates a `CLOEXEC` pipe with both ends marked `O_NONBLOCK` (atomic
/// `pipe2(O_NONBLOCK | O_CLOEXEC)` on Linux, portable POSIX `pipe()` +
/// `fcntl` on non-Linux Unix).
pub fn create_nonblocking_pipe() -> io::Result<(OwnedFd, OwnedFd)> {
    #[cfg(target_os = "linux")]
    {
        unistd::pipe2(OFlag::O_NONBLOCK | OFlag::O_CLOEXEC).map_err(io::Error::from)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let (read_fd, write_fd) = create_cloexec_pipe()?;
        set_nonblocking(read_fd.as_fd())?;
        set_nonblocking(write_fd.as_fd())?;
        Ok((read_fd, write_fd))
    }
}

/// Creates a `CLOEXEC` pipe whose read end is marked `O_NONBLOCK` for
/// [`PipePump::start_read`] while keeping the write end blocking so external
/// Wayland clients calling blocking `write_all` do not observe unexpected
/// `EAGAIN`.
pub fn create_nonblocking_read_pipe() -> io::Result<(OwnedFd, OwnedFd)> {
    let (read_fd, write_fd) = create_cloexec_pipe()?;
    set_nonblocking(read_fd.as_fd())?;
    Ok((read_fd, write_fd))
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum ReadStep {
    Continue { made_progress: bool },
    Done,
    CapExceeded,
}

/// WAN outbound `Bulk` transfer chunk cap (`16 KiB`), bounding head-of-line
/// blocking behind clipboard/DnD transfers while keeping `DATA_TRANSFER_CHUNK_BYTES`
/// (`64 KiB`) untouched on LAN links.
pub const WAN_DATA_TRANSFER_CHUNK_BYTES: usize = 16 * 1024;

/// Outcome delivered once [`PipePump::start_read_bounded`] finishes reading a
/// complete pipe payload up to `max_bytes`.
#[derive(Debug, Eq, PartialEq)]
pub enum BoundedReadOutcome {
    /// Complete pipe payload (`<= max_bytes` bytes) read cleanly to EOF.
    Complete(Vec<u8>),
    /// Pipe payload exceeded `max_bytes`.
    CapExceeded,
    /// Pipe read timed out, failed, or was cancelled before EOF.
    Aborted,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum BoundedReadStep {
    Continue { made_progress: bool },
    Complete,
    CapExceeded,
    Aborted,
}

/// Pure-Rust bounded accumulator for non-blocking outbound pipe reads whose
/// entire payload must be inspected before forwarding (e.g., file-drop URI
/// lists).
#[derive(Debug, Default)]
pub(crate) struct BoundedReaderState {
    buf: Vec<u8>,
}

impl BoundedReaderState {
    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    pub(crate) fn step<R: Read>(
        &mut self,
        reader: &mut R,
        max_bytes: usize,
        max_bytes_per_step: usize,
    ) -> BoundedReadStep {
        let mut made_progress = false;
        let mut read_this_step = 0usize;
        let mut scratch = [0u8; 8192];

        while read_this_step < max_bytes_per_step {
            let remaining = max_bytes.saturating_sub(self.buf.len());
            if remaining == 0 {
                let mut probe = [0u8; 1];
                match reader.read(&mut probe) {
                    Ok(0) => return BoundedReadStep::Complete,
                    Ok(_) => {
                        self.buf.clear();
                        return BoundedReadStep::CapExceeded;
                    },
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        return BoundedReadStep::Continue { made_progress };
                    },
                    Err(err) => {
                        warn!("Error reading bounded data transfer pipe: {err}");
                        self.buf.clear();
                        return BoundedReadStep::Aborted;
                    },
                }
            }

            let target = scratch
                .len()
                .min(remaining)
                .min(max_bytes_per_step - read_this_step);
            match reader.read(&mut scratch[..target]) {
                Ok(0) => return BoundedReadStep::Complete,
                Ok(n) => {
                    self.buf.extend_from_slice(&scratch[..n]);
                    made_progress = true;
                    read_this_step += n;
                },
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == ErrorKind::WouldBlock => {
                    return BoundedReadStep::Continue { made_progress };
                },
                Err(err) => {
                    warn!("Error reading bounded data transfer pipe: {err}");
                    self.buf.clear();
                    return BoundedReadStep::Aborted;
                },
            }
        }

        BoundedReadStep::Continue { made_progress }
    }
}

/// Pure-Rust chunk accumulator for non-blocking outbound pipe reads.
#[derive(Debug, Default)]
pub(crate) struct ChunkReaderState {
    buf: Vec<u8>,
    filled: usize,
    total_read: usize,
}

impl ChunkReaderState {
    fn take_partial(&mut self) -> Vec<u8> {
        if self.filled == 0 {
            Vec::new()
        } else {
            let mut data = mem::take(&mut self.buf);
            data.truncate(self.filled);
            self.filled = 0;
            data
        }
    }

    pub(crate) fn step_with_chunk_bytes<R: Read>(
        &mut self,
        reader: &mut R,
        max_transfer_bytes: usize,
        max_chunks: usize,
        max_chunk_bytes: usize,
        on_chunk: &mut impl FnMut(DataToTransfer) -> bool,
    ) -> ReadStep {
        let chunk_bytes = max_chunk_bytes.clamp(1, DATA_TRANSFER_CHUNK_BYTES);
        let mut made_progress = false;
        let mut chunks_emitted = 0usize;

        while chunks_emitted < max_chunks {
            if self.filled >= chunk_bytes {
                let chunk = if self.filled == chunk_bytes && self.buf.len() == chunk_bytes {
                    self.filled = 0;
                    mem::replace(&mut self.buf, vec![0u8; chunk_bytes])
                } else {
                    let chunk = self.buf[..chunk_bytes].to_vec();
                    let leftover = self.filled - chunk_bytes;
                    if leftover > 0 {
                        self.buf.copy_within(chunk_bytes..self.filled, 0);
                    }
                    self.filled = leftover;
                    chunk
                };
                chunks_emitted += 1;
                if !on_chunk(DataToTransfer::chunk(chunk, false)) {
                    return ReadStep::Done;
                }
                continue;
            }
            let remaining = max_transfer_bytes.saturating_sub(self.total_read);
            if remaining == 0 {
                // Probe 1 byte to distinguish an exact-cap EOF from overflow.
                let mut probe = [0u8; 1];
                match reader.read(&mut probe) {
                    Ok(0) => {
                        let tail = self.take_partial();
                        _ = on_chunk(DataToTransfer::final_chunk(tail));
                        return ReadStep::Done;
                    },
                    Ok(_) => {
                        self.buf.clear();
                        self.filled = 0;
                        _ = on_chunk(DataToTransfer::empty_eof());
                        return ReadStep::CapExceeded;
                    },
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        return ReadStep::Continue { made_progress };
                    },
                    Err(err) => {
                        warn!("Error reading data transfer pipe: {err}");
                        let tail = self.take_partial();
                        _ = on_chunk(DataToTransfer::final_chunk(tail));
                        return ReadStep::Done;
                    },
                }
            }

            if self.buf.len() < chunk_bytes {
                self.buf.resize(chunk_bytes, 0);
            }
            let space = (chunk_bytes - self.filled).min(remaining);
            match reader.read(&mut self.buf[self.filled..self.filled + space]) {
                Ok(0) => {
                    let tail = self.take_partial();
                    _ = on_chunk(DataToTransfer::final_chunk(tail));
                    return ReadStep::Done;
                },
                Ok(n) => {
                    made_progress = true;
                    self.filled += n;
                    self.total_read += n;
                    if self.filled == chunk_bytes {
                        let chunk = if self.buf.len() == chunk_bytes {
                            mem::replace(&mut self.buf, vec![0u8; chunk_bytes])
                        } else {
                            self.buf[..chunk_bytes].to_vec()
                        };
                        self.filled = 0;
                        chunks_emitted += 1;
                        if !on_chunk(DataToTransfer::chunk(chunk, false)) {
                            return ReadStep::Done;
                        }
                    }
                },
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == ErrorKind::WouldBlock => {
                    return ReadStep::Continue { made_progress };
                },
                Err(err) => {
                    warn!("Error reading data transfer pipe: {err}");
                    let tail = self.take_partial();
                    _ = on_chunk(DataToTransfer::final_chunk(tail));
                    return ReadStep::Done;
                },
            }
        }

        ReadStep::Continue { made_progress }
    }

    #[cfg(test)]
    pub(crate) fn step<R: Read>(
        &mut self,
        reader: &mut R,
        max_transfer_bytes: usize,
        max_chunks: usize,
        on_chunk: &mut impl FnMut(DataToTransfer) -> bool,
    ) -> ReadStep {
        self.step_with_chunk_bytes(
            reader,
            max_transfer_bytes,
            max_chunks,
            DATA_TRANSFER_CHUNK_BYTES,
            on_chunk,
        )
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum WriteLimitError {
    TransferCapExceeded,
    QueueCapExceeded,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum DrainOutcome {
    Finished,
    DrainedWaitingForMore { made_progress: bool },
    Blocked { made_progress: bool },
}

/// Pure-Rust bounded FIFO chunk queue for non-blocking inbound pipe writes.
#[derive(Debug, Default)]
pub(crate) struct WriteQueueState {
    queue: VecDeque<Vec<u8>>,
    front_offset: usize,
    queued_bytes: usize,
    total_received: usize,
    eof_received: bool,
}

impl WriteQueueState {
    pub(crate) fn push(
        &mut self,
        chunk: DataToTransfer,
        max_transfer_bytes: usize,
        max_queued_write_bytes: usize,
    ) -> Result<(), WriteLimitError> {
        let len = chunk.data.len();
        let Some(new_total) = self.total_received.checked_add(len) else {
            return Err(WriteLimitError::TransferCapExceeded);
        };
        if new_total > max_transfer_bytes {
            return Err(WriteLimitError::TransferCapExceeded);
        }
        let Some(new_queued) = self.queued_bytes.checked_add(len) else {
            return Err(WriteLimitError::QueueCapExceeded);
        };
        if new_queued > max_queued_write_bytes {
            return Err(WriteLimitError::QueueCapExceeded);
        }
        self.total_received = new_total;
        self.eof_received |= chunk.eof;
        if !chunk.data.is_empty() {
            self.queued_bytes = new_queued;
            self.queue.push_back(chunk.data);
        }
        Ok(())
    }

    pub(crate) fn drain<W: Write>(&mut self, writer: &mut W, max_bytes: usize) -> DrainOutcome {
        let mut written_this_step = 0usize;

        while let Some(front) = self.queue.front() {
            if written_this_step >= max_bytes {
                return DrainOutcome::Blocked {
                    made_progress: written_this_step > 0,
                };
            }
            let slice = &front[self.front_offset..];
            match writer.write(slice) {
                Ok(0) => {
                    warn!("Data transfer pipe returned zero-byte write; aborting transfer.");
                    return DrainOutcome::Finished;
                },
                Ok(n) => {
                    written_this_step += n;
                    self.front_offset += n;
                    self.queued_bytes -= n;
                    if self.front_offset == front.len() {
                        self.queue.pop_front();
                        self.front_offset = 0;
                    }
                },
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == ErrorKind::WouldBlock => {
                    return DrainOutcome::Blocked {
                        made_progress: written_this_step > 0,
                    };
                },
                Err(err)
                    if matches!(
                        err.kind(),
                        ErrorKind::BrokenPipe | ErrorKind::ConnectionReset
                    ) =>
                {
                    debug!(
                        "Data transfer destination closed pipe early ({:?}).",
                        err.kind()
                    );
                    return DrainOutcome::Finished;
                },
                Err(err) => {
                    warn!("Error writing data transfer pipe: {err}");
                    return DrainOutcome::Finished;
                },
            }
        }

        if self.eof_received {
            DrainOutcome::Finished
        } else {
            DrainOutcome::DrainedWaitingForMore {
                made_progress: written_this_step > 0,
            }
        }
    }
}

enum ReaderKind {
    Stream {
        state: ChunkReaderState,
        on_chunk: Box<dyn FnMut(DataToTransfer) -> bool>,
    },
    Bounded {
        state: BoundedReaderState,
        max_bytes: usize,
        on_done: Option<Box<dyn FnOnce(BoundedReadOutcome)>>,
    },
}

struct ReaderEntry {
    kind: ReaderKind,
    fd_token: RegistrationToken,
    timer_token: RegistrationToken,
    last_activity: Instant,
}

struct WriterEntry {
    file: Arc<File>,
    queue: WriteQueueState,
    fd_token: Option<RegistrationToken>,
    timer_token: RegistrationToken,
    last_activity: Instant,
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

/// Manages non-blocking `calloop` pipe readers, writers, and direct pipe relays
/// with bounded memory, explicit byte and concurrency caps, and per-transfer
/// idle timeouts.
pub struct PipePump<D: PipePumpHost> {
    lh: LoopHandle<'static, D>,
    config: PipePumpConfig,
    max_chunk_bytes: usize,
    readers: HashMap<TransferId, ReaderEntry>,
    writers: HashMap<TransferId, WriterEntry>,
    relays: HashMap<u64, RelayEntry>,
    next_relay_id: u64,
}

impl<D: PipePumpHost> fmt::Debug for PipePump<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipePump")
            .field("config", &self.config)
            .field("active_readers", &self.readers.len())
            .field("active_writers", &self.writers.len())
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
            max_chunk_bytes: DATA_TRANSFER_CHUNK_BYTES,
            readers: HashMap::new(),
            writers: HashMap::new(),
            relays: HashMap::new(),
            next_relay_id: 1,
        }
    }

    /// Sets the outbound read chunk cap (clamped to
    /// `1..=DATA_TRANSFER_CHUNK_BYTES`), used to cap WAN `Bulk` writes to
    /// [`WAN_DATA_TRANSFER_CHUNK_BYTES`] while keeping `64 KiB` on LAN.
    pub fn set_max_chunk_bytes(&mut self, bytes: usize) {
        self.max_chunk_bytes = bytes.clamp(1, DATA_TRANSFER_CHUNK_BYTES);
    }

    pub fn active_transfer_count(&self) -> usize {
        self.readers.len() + self.writers.len() + self.relays.len()
    }

    pub fn is_empty(&self) -> bool {
        self.active_transfer_count() == 0
    }

    #[cfg(test)]
    pub(crate) fn active_reader_count(&self) -> usize {
        self.readers.len()
    }

    #[cfg(test)]
    pub(crate) fn active_writer_count(&self) -> usize {
        self.writers.len()
    }

    #[cfg(test)]
    pub(crate) fn active_relay_count(&self) -> usize {
        self.relays.len()
    }

    fn arm_writer_fd(
        &self,
        transfer_id: TransferId,
        file: &Arc<File>,
    ) -> io::Result<RegistrationToken> {
        self.lh
            .insert_source(
                Generic::new(Arc::clone(file), Interest::WRITE, Mode::Level),
                move |_, _, host| host.pipe_pump_mut().on_writer_ready(transfer_id),
            )
            .map_err(|err| io::Error::other(err.error))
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

    fn insert_reader(
        &mut self,
        transfer_id: TransferId,
        fd: OwnedFd,
        kind: ReaderKind,
    ) -> std::result::Result<(), ReaderKind> {
        if let Some(old) = self.readers.remove(&transfer_id) {
            self.lh.remove(old.fd_token);
            self.lh.remove(old.timer_token);
        }

        if self.active_transfer_count() >= self.config.max_concurrent_transfers {
            warn!(
                transfer_id = transfer_id.0,
                active = self.active_transfer_count(),
                max = self.config.max_concurrent_transfers,
                "Rejecting outbound data transfer: concurrent transfer limit reached."
            );
            drop(fd);
            return Err(kind);
        }

        if let Err(err) = set_nonblocking(fd.as_fd()) {
            warn!(
                transfer_id = transfer_id.0,
                "Failed to mark outbound data transfer pipe non-blocking: {err}"
            );
            return Err(kind);
        }

        let file = File::from(fd);
        let Ok(fd_token) = self.lh.insert_source(
            Generic::new(file, Interest::READ, Mode::Level),
            move |_, file, host| host.pipe_pump_mut().on_reader_ready(transfer_id, file),
        ) else {
            warn!(
                transfer_id = transfer_id.0,
                "Failed to register outbound data transfer pipe on event loop."
            );
            return Err(kind);
        };

        let Ok(timer_token) = self.lh.insert_source(
            Timer::from_duration(self.config.idle_timeout),
            move |_, _, host| host.pipe_pump_mut().on_reader_timer(transfer_id),
        ) else {
            self.lh.remove(fd_token);
            warn!(
                transfer_id = transfer_id.0,
                "Failed to register outbound data transfer timeout timer."
            );
            return Err(kind);
        };

        self.readers.insert(
            transfer_id,
            ReaderEntry {
                kind,
                fd_token,
                timer_token,
                last_activity: Instant::now(),
            },
        );
        Ok(())
    }

    /// Registers a non-blocking outbound pipe reader for `transfer_id`.
    ///
    /// Streams `<= DATA_TRANSFER_CHUNK_BYTES` chunks to `on_chunk` until EOF,
    /// error, byte cap, idle timeout, or `on_chunk` returning `false`. If the
    /// concurrent transfer cap is reached or setup fails, drops `fd` and emits
    /// a single `DataToTransfer::empty_eof()` immediately.
    pub fn start_read(
        &mut self,
        transfer_id: TransferId,
        fd: OwnedFd,
        on_chunk: impl FnMut(DataToTransfer) -> bool + 'static,
    ) {
        let kind = ReaderKind::Stream {
            state: ChunkReaderState::default(),
            on_chunk: Box::new(on_chunk),
        };
        if let Err(ReaderKind::Stream { mut on_chunk, .. }) =
            self.insert_reader(transfer_id, fd, kind)
        {
            _ = on_chunk(DataToTransfer::empty_eof());
        }
    }

    /// Registers a non-blocking outbound pipe reader that accumulates up to
    /// `max_bytes` and invokes `on_done` once with the complete payload, cap
    /// overflow, or abort outcome.
    pub fn start_read_bounded(
        &mut self,
        transfer_id: TransferId,
        fd: OwnedFd,
        max_bytes: usize,
        on_done: impl FnOnce(BoundedReadOutcome) + 'static,
    ) {
        let kind = ReaderKind::Bounded {
            state: BoundedReaderState::default(),
            max_bytes,
            on_done: Some(Box::new(on_done)),
        };
        if let Err(ReaderKind::Bounded {
            on_done: Some(on_done),
            ..
        }) = self.insert_reader(transfer_id, fd, kind)
        {
            on_done(BoundedReadOutcome::Aborted);
        }
    }

    fn on_reader_ready(
        &mut self,
        transfer_id: TransferId,
        mut file: &File,
    ) -> io::Result<PostAction> {
        let Some(entry) = self.readers.get_mut(&transfer_id) else {
            return Ok(PostAction::Remove);
        };
        match &mut entry.kind {
            ReaderKind::Stream { state, on_chunk } => {
                let step = state.step_with_chunk_bytes(
                    &mut file,
                    self.config.max_transfer_bytes,
                    MAX_CHUNKS_PER_DISPATCH,
                    self.max_chunk_bytes,
                    on_chunk,
                );
                match step {
                    ReadStep::Continue { made_progress } => {
                        if made_progress {
                            entry.last_activity = Instant::now();
                        }
                        Ok(PostAction::Continue)
                    },
                    ReadStep::Done => {
                        if let Some(removed) = self.readers.remove(&transfer_id) {
                            self.lh.remove(removed.timer_token);
                        }
                        Ok(PostAction::Remove)
                    },
                    ReadStep::CapExceeded => {
                        warn!(
                            transfer_id = transfer_id.0,
                            max_bytes = self.config.max_transfer_bytes,
                            "Aborting outbound data transfer that exceeded byte cap."
                        );
                        if let Some(removed) = self.readers.remove(&transfer_id) {
                            self.lh.remove(removed.timer_token);
                        }
                        Ok(PostAction::Remove)
                    },
                }
            },
            ReaderKind::Bounded {
                state, max_bytes, ..
            } => {
                let cap = *max_bytes;
                let step = state.step(&mut file, cap, MAX_WRITE_BYTES_PER_STEP);
                match step {
                    BoundedReadStep::Continue { made_progress } => {
                        if made_progress {
                            entry.last_activity = Instant::now();
                        }
                        Ok(PostAction::Continue)
                    },
                    BoundedReadStep::Complete
                    | BoundedReadStep::CapExceeded
                    | BoundedReadStep::Aborted => {
                        if let Some(removed) = self.readers.remove(&transfer_id) {
                            self.lh.remove(removed.timer_token);
                            if let ReaderKind::Bounded {
                                state,
                                on_done: Some(on_done),
                                ..
                            } = removed.kind
                            {
                                let outcome = match step {
                                    BoundedReadStep::Complete => {
                                        BoundedReadOutcome::Complete(state.into_bytes())
                                    },
                                    BoundedReadStep::CapExceeded => {
                                        warn!(
                                            transfer_id = transfer_id.0,
                                            max_bytes = cap,
                                            "Aborting bounded outbound pipe read that exceeded byte cap."
                                        );
                                        BoundedReadOutcome::CapExceeded
                                    },
                                    BoundedReadStep::Aborted => BoundedReadOutcome::Aborted,
                                    BoundedReadStep::Continue { .. } => unreachable!(),
                                };
                                on_done(outcome);
                            }
                        }
                        Ok(PostAction::Remove)
                    },
                }
            },
        }
    }

    fn on_reader_timer(&mut self, transfer_id: TransferId) -> TimeoutAction {
        let Some(entry) = self.readers.get(&transfer_id) else {
            return TimeoutAction::Drop;
        };
        let elapsed = entry.last_activity.elapsed();
        if elapsed < self.config.idle_timeout {
            return TimeoutAction::ToDuration(self.config.idle_timeout - elapsed);
        }
        if let Some(removed) = self.readers.remove(&transfer_id) {
            self.lh.remove(removed.fd_token);
            warn!(
                transfer_id = transfer_id.0,
                timeout = ?self.config.idle_timeout,
                "Outbound data transfer pipe read timed out."
            );
            match removed.kind {
                ReaderKind::Stream { mut on_chunk, .. } => {
                    _ = on_chunk(DataToTransfer::empty_eof());
                },
                ReaderKind::Bounded {
                    on_done: Some(on_done),
                    ..
                } => {
                    on_done(BoundedReadOutcome::Aborted);
                },
                ReaderKind::Bounded { on_done: None, .. } => {},
            }
        }
        TimeoutAction::Drop
    }

    /// Registers a non-blocking inbound pipe writer for `transfer_id`.
    ///
    /// The fd is armed for `Interest::WRITE` only while queued bytes are
    /// pending so idle pipes never wake `epoll`. Returns `false` (closing `fd`
    /// immediately) if the concurrent transfer cap is reached or setup fails.
    pub fn start_write(&mut self, transfer_id: TransferId, fd: OwnedFd) -> bool {
        self.cancel_write(transfer_id);

        if self.active_transfer_count() >= self.config.max_concurrent_transfers {
            warn!(
                transfer_id = transfer_id.0,
                active = self.active_transfer_count(),
                max = self.config.max_concurrent_transfers,
                "Rejecting inbound data transfer: concurrent transfer limit reached."
            );
            drop(fd);
            return false;
        }

        if let Err(err) = set_nonblocking(fd.as_fd()) {
            warn!(
                transfer_id = transfer_id.0,
                "Failed to mark inbound data transfer pipe non-blocking: {err}"
            );
            return false;
        }

        let Ok(timer_token) = self.lh.insert_source(
            Timer::from_duration(self.config.idle_timeout),
            move |_, _, host| host.pipe_pump_mut().on_writer_timer(transfer_id),
        ) else {
            warn!(
                transfer_id = transfer_id.0,
                "Failed to register inbound data transfer timeout timer."
            );
            return false;
        };

        self.writers.insert(
            transfer_id,
            WriterEntry {
                file: Arc::new(File::from(fd)),
                queue: WriteQueueState::default(),
                fd_token: None,
                timer_token,
                last_activity: Instant::now(),
            },
        );
        true
    }

    /// Refreshes the idle deadline of an active inbound pipe writer while
    /// out-of-band file-drop chunks are arriving, returning `false` if
    /// `transfer_id` is unknown or already closed.
    pub fn touch_write(&mut self, transfer_id: TransferId) -> bool {
        let Some(entry) = self.writers.get_mut(&transfer_id) else {
            return false;
        };
        entry.last_activity = Instant::now();
        true
    }

    /// Pushes a complete byte payload to `transfer_id`'s inbound pipe writer in
    /// `<= DATA_TRANSFER_CHUNK_BYTES` chunks terminated by `eof = true`.
    pub fn push_payload_eof(&mut self, transfer_id: TransferId, payload: Vec<u8>) {
        if payload.len() <= DATA_TRANSFER_CHUNK_BYTES {
            self.push_chunk(transfer_id, DataToTransfer::final_chunk(payload));
            return;
        }
        let mut iter = payload.chunks(DATA_TRANSFER_CHUNK_BYTES).peekable();
        while let Some(chunk) = iter.next() {
            let eof = iter.peek().is_none();
            self.push_chunk(transfer_id, DataToTransfer::chunk(chunk.to_vec(), eof));
        }
    }

    /// Appends a received wire chunk to `transfer_id`'s inbound pipe writer.
    ///
    /// Unknown, stale, or already-closed transfer IDs are ignored cleanly
    /// without disturbing other active transfers.
    pub fn push_chunk(&mut self, transfer_id: TransferId, chunk: DataToTransfer) {
        let chunk_len = chunk.data.len();
        let chunk_eof = chunk.eof;
        let Some(entry) = self.writers.get_mut(&transfer_id) else {
            debug!(
                transfer_id = transfer_id.0,
                len = chunk_len,
                eof = chunk_eof,
                "Dropping data chunk for unknown or closed transfer."
            );
            return;
        };

        if let Err(err) = entry.queue.push(
            chunk,
            self.config.max_transfer_bytes,
            self.config.max_queued_write_bytes,
        ) {
            warn!(
                transfer_id = transfer_id.0,
                ?err,
                "Aborting inbound data transfer that exceeded size cap."
            );
            self.cancel_write(transfer_id);
            return;
        }
        entry.last_activity = Instant::now();

        if entry.fd_token.is_some() {
            return;
        }

        // Fast path: drain synchronously when the pipe is not already queued on
        // calloop so small transfers finish in one syscall with zero `epoll_ctl`.
        let mut file_ref = &*entry.file;
        match entry.queue.drain(&mut file_ref, MAX_WRITE_BYTES_PER_STEP) {
            DrainOutcome::Finished => {
                if let Some(removed) = self.writers.remove(&transfer_id) {
                    self.lh.remove(removed.timer_token);
                }
            },
            DrainOutcome::DrainedWaitingForMore { made_progress } => {
                if made_progress {
                    entry.last_activity = Instant::now();
                }
            },
            DrainOutcome::Blocked { made_progress } => {
                if made_progress {
                    entry.last_activity = Instant::now();
                }
                let file = Arc::clone(&entry.file);
                match self.arm_writer_fd(transfer_id, &file) {
                    Ok(fd_token) => {
                        if let Some(entry) = self.writers.get_mut(&transfer_id) {
                            entry.fd_token = Some(fd_token);
                        } else {
                            self.lh.remove(fd_token);
                        }
                    },
                    Err(err) => {
                        warn!(
                            transfer_id = transfer_id.0,
                            "Failed to register inbound data transfer pipe on event loop: {err}"
                        );
                        self.cancel_write(transfer_id);
                    },
                }
            },
        }
    }

    fn on_writer_ready(&mut self, transfer_id: TransferId) -> io::Result<PostAction> {
        let Some(entry) = self.writers.get_mut(&transfer_id) else {
            return Ok(PostAction::Remove);
        };
        let mut file_ref = &*entry.file;
        match entry.queue.drain(&mut file_ref, MAX_WRITE_BYTES_PER_STEP) {
            DrainOutcome::Finished => {
                if let Some(removed) = self.writers.remove(&transfer_id) {
                    self.lh.remove(removed.timer_token);
                }
                Ok(PostAction::Remove)
            },
            DrainOutcome::DrainedWaitingForMore { made_progress } => {
                if made_progress {
                    entry.last_activity = Instant::now();
                }
                entry.fd_token = None;
                Ok(PostAction::Remove)
            },
            DrainOutcome::Blocked { made_progress } => {
                if made_progress {
                    entry.last_activity = Instant::now();
                }
                Ok(PostAction::Continue)
            },
        }
    }

    fn on_writer_timer(&mut self, transfer_id: TransferId) -> TimeoutAction {
        let Some(entry) = self.writers.get(&transfer_id) else {
            return TimeoutAction::Drop;
        };
        let elapsed = entry.last_activity.elapsed();
        if elapsed < self.config.idle_timeout {
            return TimeoutAction::ToDuration(self.config.idle_timeout - elapsed);
        }
        warn!(
            transfer_id = transfer_id.0,
            timeout = ?self.config.idle_timeout,
            "Inbound data transfer pipe write timed out."
        );
        self.cancel_write(transfer_id);
        TimeoutAction::Drop
    }

    /// Cancels a single inbound pipe writer, unregistering its `calloop`
    /// sources and closing its fd immediately.
    pub fn cancel_write(&mut self, transfer_id: TransferId) {
        if let Some(removed) = self.writers.remove(&transfer_id) {
            if let Some(fd_token) = removed.fd_token {
                self.lh.remove(fd_token);
            }
            self.lh.remove(removed.timer_token);
        }
    }

    /// Starts a backpressured non-blocking pipe-to-pipe relay on `calloop`
    /// bounded to one `DATA_TRANSFER_CHUNK_BYTES` buffer, the configured byte
    /// cap, the concurrent transfer cap, and the configured idle timeout.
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

    /// Cancels all active readers, writers, and relays immediately, removing
    /// every `calloop` source and closing every fd.
    ///
    /// When `notify_readers_eof` is `true`, each cancelled outbound reader
    /// emits `DataToTransfer::empty_eof()` before being dropped so the remote
    /// peer closes its receiving pipe promptly.
    pub fn cancel_all(&mut self, notify_readers_eof: bool) {
        for (_, reader) in self.readers.drain() {
            self.lh.remove(reader.fd_token);
            self.lh.remove(reader.timer_token);
            if notify_readers_eof {
                match reader.kind {
                    ReaderKind::Stream { mut on_chunk, .. } => {
                        _ = on_chunk(DataToTransfer::empty_eof());
                    },
                    ReaderKind::Bounded {
                        on_done: Some(on_done),
                        ..
                    } => {
                        on_done(BoundedReadOutcome::Aborted);
                    },
                    ReaderKind::Bounded { on_done: None, .. } => {},
                }
            }
        }
        for (_, writer) in self.writers.drain() {
            if let Some(fd_token) = writer.fd_token {
                self.lh.remove(fd_token);
            }
            self.lh.remove(writer.timer_token);
        }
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
        self.cancel_all(false);
    }
}

#[cfg(test)]
#[path = "pipe_pump_tests.rs"]
mod tests;
