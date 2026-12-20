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

use crate::backpressure_presentation_model;
use crate::multi_client_isolation_model;
use crate::seat_focus_model;
use crate::selection_dnd_model;
use crate::surface_lifecycle_model;
use crate::syncobj_lifecycle_model;
use crate::tile_cache_reconnect_model;
use crate::web_decode_ordering_model;
use crate::xwayland_reconnect_model;

#[test]
fn model_1_surface_role_subsurface_popup_reconnect_and_displacement() {
    surface_lifecycle_model::run();
}

#[test]
fn model_2_seat_focus_grabs_and_input_capture_teardown() {
    seat_focus_model::run();
}

#[test]
fn model_3a_two_endpoint_selection_coordinator() {
    selection_dnd_model::run_selection();
}

#[test]
fn model_3b_one_to_one_dnd_grab_lifecycle() {
    selection_dnd_model::run_dnd();
}

#[test]
fn model_4_frame_credit_backpressure_and_presentation_pacing() {
    backpressure_presentation_model::run();
}

#[test]
fn model_5_tile_cache_wal_reconnect_and_digest_lockstep() {
    tile_cache_reconnect_model::run();
}

#[test]
fn model_6_syncobj_explicit_sync_passthrough_and_fallback_lifecycle() {
    syncobj_lifecycle_model::run();
}

#[test]
fn model_7_multi_client_isolation_serials_focus_and_selection() {
    multi_client_isolation_model::run();
}

#[test]
fn model_8_xwayland_outer_compositor_reconnect_and_teardown() {
    xwayland_reconnect_model::run();
}

#[test]
fn model_9_web_decode_ordering_pli_cooldown_and_worker_pool_isolation() {
    web_decode_ordering_model::run();
}
