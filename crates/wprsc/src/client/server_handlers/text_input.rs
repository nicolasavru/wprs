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

//! Server-to-client `zwp_text_input_v3` request handlers for `wprsc`.

use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::TextInputRequest;

use crate::client::WprsClientState;

impl WprsClientState {
    #[instrument(skip_all, level = "debug")]
    pub(super) fn handle_text_input(&mut self, request: TextInputRequest) -> Result<()> {
        match request {
            TextInputRequest::Commit {
                id,
                surface,
                commit_serial,
                action,
            } => {
                let locked = self.is_session_locked();
                if locked {
                    return Ok(());
                }
                if let Some(host_ti) = self.input.seat_objects.iter_mut().find_map(|seat_obj| {
                    seat_obj
                        .text_input
                        .as_mut()
                        .filter(|ti| ti.forwarded_surface() == Some(surface))
                }) {
                    host_ti.apply_remote_commit(id, surface, commit_serial, action, locked);
                }
            },
            TextInputRequest::Deactivate { id } => {
                for seat_obj in &mut self.input.seat_objects {
                    if let Some(host_ti) = seat_obj.text_input.as_mut()
                        && host_ti.active_remote_id() == Some(id)
                    {
                        host_ti.on_remote_deactivate(id);
                    }
                }
            },
        }
        Ok(())
    }
}
