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

//! `ext_idle_notify_v1` subscription request handlers from `wprsd`.

use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::IdleNotifyRequest;

use crate::client::WprsClientState;

impl WprsClientState {
    #[instrument(skip_all, level = "debug")]
    pub(super) fn handle_idle_notify(&mut self, request: IdleNotifyRequest) -> Result<()> {
        let key = request.key();
        if self.idle_notify.set_active(key, request.active) {
            self.materialize_idle_notification_for_key(key);
        }
        Ok(())
    }
}
