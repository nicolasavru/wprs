// Copyright 2024 Google LLC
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

use std::backtrace::Backtrace;
use std::collections::HashMap;
use std::fs;
use std::fs::File;
use std::io;
use std::io::Write;
use std::mem;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixListener;
use std::panic;
use std::path::Path;
use std::process;
use std::sync::Mutex;
use std::thread;
use std::thread::ScopedJoinHandle;

use crossbeam_channel::Sender;
use nix::sys::stat;
use nix::sys::stat::Mode;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use tracing::Level;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::prelude::*;

use crate::prelude::*;
use crate::serialization::wayland::DATA_TRANSFER_CHUNK_BYTES;
use crate::serialization::wayland::DataToTransfer;

pub fn configure_tracing<P: AsRef<Path>>(
    stderr_log_level: Level,
    path: Option<P>,
    file_log_level: Level,
) -> Result<()> {
    let mut layers = Vec::new();

    let layer = tracing_subscriber::fmt::layer()
        .with_writer(io::stderr.with_max_level(stderr_log_level))
        // TODO(https://github.com/tokio-rs/tracing/pull/2655): uncomment
        // .with_binary_name(true, None)
        // .with_process_id(true)
        .with_thread_ids(true)
        .with_file(true)
        .with_line_number(true)
        .with_span_events(FmtSpan::NEW | FmtSpan::CLOSE);

    if let Some(path) = path {
        let log_file = File::create(path).location(loc!())?;
        let log_file_writer = Mutex::new(log_file).with_max_level(file_log_level);
        let layer = layer.map_writer(|w| w.and(log_file_writer));
        layers.push(layer.boxed());
    } else {
        layers.push(layer.boxed());
    };

    #[cfg(feature = "tracy")]
    {
        layers
            .push(tracing_tracy::TracyLayer::new(tracing_tracy::DefaultConfig::default()).boxed());
    }

    tracing_subscriber::registry().with(layers).init();
    Ok(())
}

pub fn exit_on_thread_panic() {
    let orig_hook = panic::take_hook();
    panic::set_hook(Box::new(move |panic_info| {
        let backtrace = Backtrace::capture();
        error!("panic!:\n{panic_info}\n{backtrace}");
        orig_hook(panic_info);
        process::exit(1);
    }));
}

pub fn join_unwrap<T>(handle: ScopedJoinHandle<T>) -> T {
    match handle.join() {
        Ok(t) => t,
        Err(e) => panic::resume_unwind(e),
    }
}

#[derive(Debug)]
pub struct SerialMap {
    map: HashMap<u32, u32>,
    last_serial: u32,
}

impl SerialMap {
    pub fn new() -> Self {
        Self {
            map: HashMap::with_capacity(2000),
            last_serial: 0,
        }
    }

    const PRUNE_THRESHOLD: usize = 2000;
    const PRUNE_AGE: u32 = 1000;

    #[instrument(skip(self), level = "debug")]
    fn prune(&mut self) {
        if self.map.len() > Self::PRUNE_THRESHOLD {
            self.map
                .retain(|&k, _| k > self.last_serial.saturating_sub(Self::PRUNE_AGE));
        }
    }

    pub fn insert(&mut self, client_serial: u32) -> Serial {
        self.last_serial = SERIAL_COUNTER.next_serial().into();
        _ = self.map.insert(self.last_serial, client_serial).is_none();
        self.prune();
        self.last_serial.into()
    }

    pub fn get(&self, server_serial: Serial) -> Option<u32> {
        self.map.get(&server_serial.into()).copied()
    }

    pub fn remove(&mut self, server_serial: Serial) -> Option<u32> {
        self.map.remove(&server_serial.into())
    }

    pub fn clear(&mut self) {
        self.map.clear();
    }
}

impl Default for SerialMap {
    fn default() -> Self {
        Self::new()
    }
}

pub fn bind_user_socket<P: AsRef<Path>>(sock_path: P) -> Result<UnixListener> {
    if sock_path.as_ref().try_exists().location(loc!())? {
        fs::remove_file(&sock_path).location(loc!())?;
    }

    let old_umask = stat::umask(Mode::S_IXUSR | Mode::S_IRWXG | Mode::S_IRWXO);
    let listener = UnixListener::bind(sock_path).location(loc!())?;
    stat::umask(old_umask);

    Ok(listener)
}

/// Reads `reader` in chunks of at most `DATA_TRANSFER_CHUNK_BYTES` and invokes
/// `send_chunk` for each chunk.
///
/// Small transfers (`<= DATA_TRANSFER_CHUNK_BYTES`) emit a single chunk with
/// `eof: true`. Exact multiples of `DATA_TRANSFER_CHUNK_BYTES` emit a trailing
/// empty chunk with `eof: true`. If `send_chunk` returns `false` (for example,
/// the session disconnected), reading stops immediately.
pub fn stream_read_pipe_chunks<R, F>(mut reader: R, mut send_chunk: F)
where
    R: io::Read,
    F: FnMut(DataToTransfer) -> bool,
{
    let mut buf = vec![0u8; DATA_TRANSFER_CHUNK_BYTES];
    let mut filled = 0usize;

    loop {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => {
                let data = if filled == 0 {
                    Vec::new()
                } else {
                    buf[..filled].to_vec()
                };
                _ = send_chunk(DataToTransfer::final_chunk(data));
                return;
            },
            Ok(n) => {
                filled += n;
                if filled == DATA_TRANSFER_CHUNK_BYTES {
                    let chunk = mem::replace(&mut buf, vec![0u8; DATA_TRANSFER_CHUNK_BYTES]);
                    filled = 0;
                    if !send_chunk(DataToTransfer::chunk(chunk, false)) {
                        return;
                    }
                }
            },
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                warn!("error reading data transfer pipe: {err}");
                let data = if filled == 0 {
                    Vec::new()
                } else {
                    buf[..filled].to_vec()
                };
                _ = send_chunk(DataToTransfer::final_chunk(data));
                return;
            },
        }
    }
}

fn write_transfer_chunk(file: &mut File, data: &[u8]) -> bool {
    match file.write_all(data) {
        Ok(()) => true,
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => {
            debug!("data transfer destination closed pipe early (BrokenPipe)");
            false
        },
        Err(err) => {
            warn!("error writing data transfer pipe: {err}");
            false
        },
    }
}

enum PendingPipeTransfer {
    Idle(OwnedFd),
    Streaming(Sender<Vec<u8>>),
    Closed,
}

/// Tracks inbound chunked clipboard/DnD transfers keyed by `transfer_id` and
/// streams chunks into each destination pipe in strict arrival order without
/// blocking the Wayland event loop.
#[derive(Default)]
pub struct PendingDataTransfers {
    transfers: HashMap<u64, PendingPipeTransfer>,
}

impl PendingDataTransfers {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, transfer_id: u64, fd: OwnedFd) {
        self.transfers
            .insert(transfer_id, PendingPipeTransfer::Idle(fd));
    }

    pub fn clear(&mut self) {
        self.transfers.clear();
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.transfers.is_empty()
    }

    pub fn handle_chunk(&mut self, transfer_id: u64, transfer: DataToTransfer) -> Result<()> {
        let entry = self
            .transfers
            .remove(&transfer_id)
            .with_context(loc!(), || format!("unknown data transfer id {transfer_id}"))?;

        match entry {
            PendingPipeTransfer::Idle(fd) => {
                if transfer.eof {
                    if !transfer.data.is_empty() {
                        let mut f = File::from(fd);
                        let data = transfer.data;
                        thread::spawn(move || {
                            write_transfer_chunk(&mut f, &data);
                        });
                    }
                    return Ok(());
                }

                if transfer.data.is_empty() {
                    self.transfers
                        .insert(transfer_id, PendingPipeTransfer::Idle(fd));
                    return Ok(());
                }

                let (tx, rx) = crossbeam_channel::unbounded::<Vec<u8>>();
                _ = tx.send(transfer.data);
                let mut f = File::from(fd);
                thread::spawn(move || {
                    while let Ok(chunk) = rx.recv() {
                        if !write_transfer_chunk(&mut f, &chunk) {
                            break;
                        }
                    }
                });
                self.transfers
                    .insert(transfer_id, PendingPipeTransfer::Streaming(tx));
            },
            PendingPipeTransfer::Streaming(tx) => {
                if transfer.eof {
                    if !transfer.data.is_empty() {
                        _ = tx.send(transfer.data);
                    }
                    // Dropping `tx` signals EOF to the writer thread once all
                    // previously queued chunks have been written.
                    return Ok(());
                }

                if !transfer.data.is_empty() && tx.send(transfer.data).is_err() {
                    debug!(
                        "data transfer {transfer_id} pipe closed early; discarding remaining chunks"
                    );
                    self.transfers
                        .insert(transfer_id, PendingPipeTransfer::Closed);
                } else {
                    self.transfers
                        .insert(transfer_id, PendingPipeTransfer::Streaming(tx));
                }
            },
            PendingPipeTransfer::Closed => {
                if !transfer.eof {
                    self.transfers
                        .insert(transfer_id, PendingPipeTransfer::Closed);
                }
            },
        }

        Ok(())
    }
}

// https://github.com/nvzqz/static-assertions/issues/21
// https://stackoverflow.com/questions/72582671/const-generics-how-to-ensure-that-usize-const-is-0
pub struct AssertN<const N: usize>;

impl<const N: usize> AssertN<N> {
    pub const NE_0: () = assert!(N != 0);
}

pub struct AssertN3<const N1: usize, const N2: usize, const N3: usize>;

impl<const N1: usize, const N2: usize, const N3: usize> AssertN3<N1, N2, N3> {
    pub const N1_X_N2_EQ_N3: () = assert!(N1.checked_mul(N2).unwrap() == N3);
}

#[cfg(test)]
#[path = "utils_tests.rs"]
mod tests;
