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
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::panic;
use std::path::Path;
use std::process;
use std::sync::Mutex;
use std::thread::ScopedJoinHandle;

use nix::sys::stat;
use nix::sys::stat::Mode;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use tracing::Level;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::prelude::*;

use crate::prelude::*;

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
    map: HashMap<u32, (u64, u32)>,
    next_seq: u64,
}

impl SerialMap {
    const PRUNE_THRESHOLD: usize = 2000;
    const PRUNE_AGE: u32 = 1000;

    pub fn new() -> Self {
        Self {
            map: HashMap::with_capacity(Self::PRUNE_THRESHOLD),
            next_seq: 0,
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn prune(&mut self) {
        if self.map.len() > Self::PRUNE_THRESHOLD {
            let cutoff = self.next_seq.saturating_sub(u64::from(Self::PRUNE_AGE));
            self.map.retain(|_, (seq, _)| *seq >= cutoff);
        }
    }

    fn insert_with_server_serial(&mut self, server_serial: u32, client_serial: u32) -> Serial {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.map.insert(server_serial, (seq, client_serial));
        self.prune();
        server_serial.into()
    }

    pub fn insert(&mut self, client_serial: u32) -> Serial {
        self.insert_with_server_serial(SERIAL_COUNTER.next_serial().into(), client_serial)
    }

    pub fn get(&self, server_serial: Serial) -> Option<u32> {
        self.map.get(&server_serial.into()).map(|&(_, v)| v)
    }
}

impl Default for SerialMap {
    fn default() -> Self {
        Self::new()
    }
}

pub fn bind_user_socket<P: AsRef<Path>>(sock_path: P) -> Result<UnixListener> {
    let sock_path = sock_path.as_ref();
    if sock_path.try_exists().location(loc!())? {
        fs::remove_file(sock_path).location(loc!())?;
    }

    static UMASK_LOCK: Mutex<()> = Mutex::new(());
    let listener = {
        let _guard = UMASK_LOCK.lock().expect("UMASK_LOCK mutex poisoned");
        // Mask group and other bits (0o077) while keeping S_IXUSR intact so
        // the socket is never group- or world-accessible before chmod and
        // concurrent mkdir calls in other threads keep owner search
        // permission.
        let old_umask = stat::umask(Mode::S_IRWXG | Mode::S_IRWXO);
        let listener = UnixListener::bind(sock_path);
        stat::umask(old_umask);
        listener.location(loc!())?
    };
    fs::set_permissions(sock_path, fs::Permissions::from_mode(0o600)).location(loc!())?;

    Ok(listener)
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
