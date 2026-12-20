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

//! Exhaustive Stateright distributed protocol model checks for `wprs`.
//!
//! Each model executes real pure-Rust state-transition cores from `wprsd`,
//! `wprsc`, `wprs-protocol`, `speshka`, and `xwayland-xdg-shell` over simulated
//! asynchronous, reordering, disconnecting channels and verifies both fatal
//! Wayland XML protocol rules (via
//! [`wprs_e2e::wayland_oracle::WaylandHostOracle`]) and session-level safety
//! and liveness properties.

mod backpressure_presentation_model;
mod multi_client_isolation_model;
mod seat_focus_model;
mod selection_dnd_model;
mod surface_lifecycle_model;
mod syncobj_lifecycle_model;
#[cfg(test)]
mod tests;
mod tile_cache_reconnect_model;
mod web_decode_ordering_model;
mod xwayland_reconnect_model;

use std::fmt::Debug;
use std::hash::Hash;
use std::time::Instant;

use stateright::Checker;
use stateright::Model;

pub(crate) fn run_bfs_model<M>(name: &str, model: M) -> usize
where
    M: Model + Send + Sync + 'static,
    M::State: Clone + Debug + Hash + PartialEq + Send + Sync + 'static,
    M::Action: Clone + Debug + PartialEq,
{
    let start = Instant::now();
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().min(4));
    let checker = model.checker().threads(threads).spawn_bfs().join();
    checker.assert_properties();
    let states = checker.unique_state_count();
    eprintln!(
        "[stateright] {name}: {states} unique states verified in {:.3}s ({threads} threads)",
        start.elapsed().as_secs_f64(),
    );
    states
}
