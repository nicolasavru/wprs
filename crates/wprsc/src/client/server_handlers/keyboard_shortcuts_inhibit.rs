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

//! `zwp_keyboard_shortcuts_inhibit_v1` request handlers from `wprsd`.

use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitEvent;
use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitRequest;

use crate::client::WprsClientState;
use crate::client::keyboard_shortcuts_inhibit::SetInhibitedOutcome;

impl WprsClientState {
    #[instrument(skip_all, level = "debug")]
    pub(super) fn handle_keyboard_shortcuts_inhibit(
        &mut self,
        request: KeyboardShortcutsInhibitRequest,
    ) -> Result<()> {
        if let SetInhibitedOutcome::Desired { already_active } = self
            .keyboard_shortcuts_inhibit
            .set_inhibited(request.surface, request.inhibit)
        {
            if already_active
                && !self.is_session_locked()
                && !self.is_surface_grab_escaped(request.surface)
            {
                self.send_keyboard_shortcuts_inhibit_event(KeyboardShortcutsInhibitEvent {
                    surface: request.surface,
                    active: true,
                });
            }
            self.materialize_keyboard_shortcuts_inhibitor_for_surface(request.surface);
        }
        Ok(())
    }
}
