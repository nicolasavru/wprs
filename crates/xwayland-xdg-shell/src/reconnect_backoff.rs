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

//! Deterministic exponential reconnect backoff for outer Wayland reconnection.

use std::time::Duration;

use crate::time::BootTime;

/// Default initial reconnect backoff after a retryable disconnect or startup
/// connect failure.
pub const DEFAULT_INITIAL_BACKOFF: Duration = Duration::from_millis(200);

/// Default upper bound on exponential reconnect backoff.
pub const DEFAULT_MAX_BACKOFF: Duration = Duration::from_secs(5);

/// Default minimum connected duration with outer traffic received before
/// reconnect backoff resets back to [`DEFAULT_INITIAL_BACKOFF`].
pub const DEFAULT_STABILITY_WINDOW: Duration = Duration::from_secs(5);

/// Deterministic exponential backoff state machine.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ReconnectBackoff {
    initial: Duration,
    max: Duration,
    stability_window: Duration,
    current_delay: Duration,
    attempts: u32,
    connected_since: Option<BootTime>,
    received_server_message: bool,
}

impl Default for ReconnectBackoff {
    fn default() -> Self {
        Self::new(
            DEFAULT_INITIAL_BACKOFF,
            DEFAULT_MAX_BACKOFF,
            DEFAULT_STABILITY_WINDOW,
        )
    }
}

impl ReconnectBackoff {
    /// Creates a backoff state machine with explicit `initial`, `max`, and
    /// `stability_window` durations.
    ///
    /// # Panics
    ///
    /// Panics if `initial` is zero or `max < initial`.
    pub fn new(initial: Duration, max: Duration, stability_window: Duration) -> Self {
        assert!(
            !initial.is_zero(),
            "initial reconnect backoff must be non-zero"
        );
        assert!(
            max >= initial,
            "max reconnect backoff ({max:?}) must be >= initial ({initial:?})",
        );
        Self {
            initial,
            max,
            stability_window,
            current_delay: initial,
            attempts: 0,
            connected_since: None,
            received_server_message: false,
        }
    }

    pub fn on_connected(&mut self, now: BootTime) {
        self.connected_since = Some(now);
        self.received_server_message = false;
    }

    pub fn on_server_message(&mut self, now: BootTime) {
        self.received_server_message = true;
        if self.is_session_stable(now) {
            self.current_delay = self.initial;
            self.attempts = 0;
        }
    }

    pub fn is_session_stable(&self, now: BootTime) -> bool {
        self.received_server_message
            && self
                .connected_since
                .is_some_and(|since| now.saturating_duration_since(since) >= self.stability_window)
    }

    pub fn on_disconnect_or_failure(&mut self, now: BootTime) -> Duration {
        if self.is_session_stable(now) {
            self.current_delay = self.initial;
            self.attempts = 0;
        }
        self.connected_since = None;
        self.received_server_message = false;

        let delay = self.current_delay;
        self.attempts = self.attempts.saturating_add(1);
        self.current_delay = self.current_delay.saturating_mul(2).min(self.max);
        delay
    }

    pub const fn attempts(&self) -> u32 {
        self.attempts
    }
}
