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

//! `zwp_pointer_constraints_v1` request handlers from `wprsd`.

use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::PointerConstraintEvent;
use wprs_protocol::serialization::wayland::PointerConstraintRequest;

use crate::client::WprsClientState;
use crate::client::pointer_constraints::UpsertCreateOutcome;

impl WprsClientState {
    #[instrument(skip_all, level = "debug")]
    pub(super) fn handle_pointer_constraint(
        &mut self,
        request: PointerConstraintRequest,
    ) -> Result<()> {
        match request {
            PointerConstraintRequest::Create {
                id,
                surface,
                kind,
                lifetime,
                region,
            } => {
                match self
                    .input
                    .pointer_constraints
                    .upsert_create(id, surface, kind, lifetime, region)
                {
                    UpsertCreateOutcome::Existing { region_changed } => {
                        if !self.is_session_locked() {
                            if region_changed {
                                self.apply_host_constraint_region(id, surface)
                                    .location(loc!())?;
                            }
                            self.materialize_pointer_constraint(id).location(loc!())?;
                        }
                    },
                    UpsertCreateOutcome::Inserted { replaced } => {
                        if let Some((old_id, was_active)) = replaced {
                            self.destroy_host_constraint_proxies_and_pending(old_id);
                            if was_active {
                                self.send_pointer_constraint_event(
                                    PointerConstraintEvent::Inactive { id: old_id },
                                );
                            }
                        }
                        if !self.is_session_locked() {
                            self.materialize_pointer_constraint(id).location(loc!())?;
                        }
                    },
                }
            },
            PointerConstraintRequest::SetRegion { id, region } => {
                let Some(surface) = self.input.pointer_constraints.set_region(id, region) else {
                    return Ok(());
                };
                if !self.is_session_locked() {
                    self.apply_host_constraint_region(id, surface)
                        .location(loc!())?;
                }
            },
            PointerConstraintRequest::SetCursorPositionHint { id, x, y } => {
                let Some(surface) = self
                    .input
                    .pointer_constraints
                    .set_cursor_position_hint(id, x, y)
                else {
                    return Ok(());
                };
                if !self.is_session_locked() {
                    self.apply_host_constraint_cursor_hint(id, surface, x, y);
                }
            },
            PointerConstraintRequest::Destroy { id } => {
                let surface = self.input.pointer_constraints.get(id).map(|c| c.surface);
                let _ = self.input.pointer_constraints.destroy(id);
                self.destroy_or_defer_host_constraint_proxies(id, surface);
            },
        }
        Ok(())
    }
}
