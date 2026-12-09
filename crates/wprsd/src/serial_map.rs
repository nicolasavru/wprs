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

use std::collections::HashMap;

use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use tracing::instrument;

#[derive(Debug)]
pub struct SerialMap {
    map: HashMap<u32, u32>,
    last_serial: u32,
}

impl SerialMap {
    const PRUNE_THRESHOLD: usize = 2000;
    const PRUNE_AGE: u32 = 1000;

    pub fn new() -> Self {
        Self {
            map: HashMap::with_capacity(Self::PRUNE_THRESHOLD),
            last_serial: 0,
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn prune(&mut self) {
        if self.map.len() > Self::PRUNE_THRESHOLD {
            self.map
                .retain(|&k, _| self.last_serial.wrapping_sub(k) < Self::PRUNE_AGE);
        }
    }

    fn insert_with_server_serial(&mut self, server_serial: u32, client_serial: u32) -> Serial {
        self.last_serial = server_serial;
        self.map.insert(self.last_serial, client_serial);
        self.prune();
        self.last_serial.into()
    }

    pub fn insert(&mut self, client_serial: u32) -> Serial {
        self.insert_with_server_serial(SERIAL_COUNTER.next_serial().into(), client_serial)
    }

    pub fn get(&self, server_serial: Serial) -> Option<u32> {
        self.map.get(&server_serial.into()).copied()
    }
}

impl Default for SerialMap {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(kani)]
#[path = "serial_map_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "serial_map_tests.rs"]
mod tests;
