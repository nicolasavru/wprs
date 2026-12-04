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

//! Non-blocking single-threaded pipe I/O helpers for clipboard and drag-and-drop
//! E2E tests.

use std::fs::File;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::OwnedFd;

use nix::fcntl::FcntlArg;
use nix::fcntl::OFlag;
use nix::fcntl::fcntl;
use nix::unistd;

fn set_nonblocking(fd: &OwnedFd) {
    fcntl(fd.as_fd(), FcntlArg::F_SETFL(OFlag::O_NONBLOCK))
        .expect("Failed to mark pipe fd non-blocking.");
}

/// Non-blocking reader end of an OS pipe that accumulates bytes across
/// single-threaded `pump_once()` iterations without blocking.
pub struct AsyncPipeReader {
    file: Option<File>,
    data: Vec<u8>,
    done: bool,
}

impl AsyncPipeReader {
    /// Creates an OS pipe whose read end is non-blocking (returned as
    /// [`AsyncPipeReader`]) and whose write end remains blocking so `wprsd` /
    /// `wprsc` `PendingDataTransfers` writer threads never observe `EAGAIN`.
    pub fn pipe() -> (Self, OwnedFd) {
        let (read_fd, write_fd) =
            unistd::pipe2(OFlag::O_CLOEXEC).expect("Failed to create pipe for data transfer.");
        set_nonblocking(&read_fd);
        (
            Self {
                file: Some(File::from(read_fd)),
                data: Vec::new(),
                done: false,
            },
            write_fd,
        )
    }

    /// Drains all currently readable bytes from the pipe, returning `true` once
    /// EOF has been reached.
    pub fn poll(&mut self) -> bool {
        if self.done {
            return true;
        }
        let Some(file) = self.file.as_mut() else {
            self.done = true;
            return true;
        };
        let mut buf = [0u8; 16 * 1024];
        loop {
            match file.read(&mut buf) {
                Ok(0) => {
                    self.file = None;
                    self.done = true;
                    return true;
                },
                Ok(n) => self.data.extend_from_slice(&buf[..n]),
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == ErrorKind::WouldBlock => return false,
                Err(err) => panic!("Unexpected error reading data transfer pipe: {err}"),
            }
        }
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }
}

/// Non-blocking writer end of an OS pipe that streams an arbitrarily large
/// payload across `pump_once()` iterations and closes on completion.
pub struct AsyncPipeWriter {
    file: Option<File>,
    data: Vec<u8>,
    offset: usize,
}

impl AsyncPipeWriter {
    pub fn new(fd: OwnedFd, data: Vec<u8>) -> Self {
        set_nonblocking(&fd);
        Self {
            file: Some(File::from(fd)),
            data,
            offset: 0,
        }
    }

    /// Writes as many remaining bytes as the kernel pipe buffer accepts,
    /// returning `true` once all bytes are written and the fd is closed.
    pub fn poll(&mut self) -> bool {
        let Some(file) = self.file.as_mut() else {
            return true;
        };
        while self.offset < self.data.len() {
            match file.write(&self.data[self.offset..]) {
                Ok(0) => panic!("Zero-byte write to data transfer pipe."),
                Ok(n) => self.offset += n,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == ErrorKind::WouldBlock => return false,
                Err(err) => panic!("Unexpected error writing data transfer pipe: {err}"),
            }
        }
        self.file = None;
        true
    }
}
