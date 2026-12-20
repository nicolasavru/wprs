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

//! Kani bounded model-checking proofs for `ReconnectBackoff` delay bounds,
//! stability-window resets, and `should_retry_disconnect` /
//! `should_preserve_windows_on_disconnect` terminal-reason invariants.

use std::time::Duration;

use wprs_protocol::serialization::DisconnectReason;
use wprs_protocol::time::BootTime;

use super::ReconnectBackoff;
use super::should_enter_standby;
use super::should_preserve_windows_on_disconnect;
use super::should_retry_disconnect;

fn any_duration() -> Duration {
    let secs: u64 = kani::any();
    let nanos: u32 = kani::any();
    kani::assume(nanos < 1_000_000_000);
    Duration::new(secs, nanos)
}

#[kani::proof]
#[kani::unwind(5)]
fn verify_reconnect_backoff_bounds_and_stability_reset() {
    let initial = any_duration();
    let max = any_duration();
    let stability_window = any_duration();
    kani::assume(!initial.is_zero() && max >= initial);

    let mut backoff = ReconnectBackoff::new(initial, max, stability_window);
    assert_eq!(backoff.next_delay(), initial);
    assert_eq!(backoff.attempts(), 0);

    // 3 symbolic reconnect cycles covering unstable disconnects (monotonic
    // doubling capped at `max`) and stable disconnects (`received_server_message`
    // + `elapsed >= stability_window` resetting delay back to `initial`).
    for _ in 0..3usize {
        let t_connect = BootTime::from_duration(any_duration());
        let t_msg = BootTime::from_duration(any_duration());
        let t_disc = BootTime::from_duration(any_duration());

        let did_connect: bool = kani::any();
        let got_msg: bool = kani::any();
        if did_connect {
            backoff.on_connected(t_connect);
            if got_msg {
                backoff.on_server_message(t_msg);
                assert!(backoff.next_delay() >= initial && backoff.next_delay() <= max);
            }
        }

        let prev_delay = backoff.next_delay();
        let was_stable = backoff.is_session_stable(t_disc);
        assert_eq!(
            was_stable,
            did_connect
                && got_msg
                && t_disc.saturating_duration_since(t_connect) >= stability_window
        );

        let delay = backoff.on_disconnect_or_failure(t_disc);
        assert!(delay >= initial && delay <= max);
        assert!(backoff.next_delay() >= initial && backoff.next_delay() <= max);
        if was_stable {
            assert_eq!(delay, initial);
            assert_eq!(backoff.attempts(), 1);
            assert_eq!(backoff.next_delay(), initial.saturating_mul(2).min(max));
        } else {
            assert_eq!(delay, prev_delay);
            assert_eq!(backoff.next_delay(), prev_delay.saturating_mul(2).min(max));
        }
    }
}

#[kani::proof]
fn verify_disconnect_retry_and_preserve_terminal_invariants() {
    let auto_reconnect: bool = kani::any();
    let server_instance_id: Option<[u8; 16]> = if kani::any() { Some(kani::any()) } else { None };

    let (reason, is_terminal) = match kani::any::<u8>() % 7 {
        0 => (DisconnectReason::LocalClose, true),
        1 => (DisconnectReason::Displaced, true),
        2 => (DisconnectReason::AlreadyConnected, true),
        3 => (
            DisconnectReason::VersionMismatch {
                client_version: String::new(),
                server_version: String::new(),
            },
            true,
        ),
        4 => (DisconnectReason::StallTimeout, false),
        5 => (DisconnectReason::PeerClosed, false),
        _ => (DisconnectReason::TransportError(String::new()), false),
    };

    let retry = should_retry_disconnect(auto_reconnect, &reason);
    let preserve =
        should_preserve_windows_on_disconnect(auto_reconnect, &reason, server_instance_id);
    let standby_enabled: bool = kani::any();
    let force: bool = kani::any();
    let standby = should_enter_standby(standby_enabled, force, &reason);

    if is_terminal {
        assert!(!retry);
        assert!(!preserve);
    } else {
        assert_eq!(retry, auto_reconnect);
        assert_eq!(preserve, auto_reconnect && server_instance_id.is_some());
        assert!(!standby);
    }
    if preserve {
        assert!(retry && server_instance_id.is_some());
    }
    if standby {
        assert!(standby_enabled);
        assert!(!retry);
        assert!(
            matches!(reason, DisconnectReason::Displaced)
                || (!force && matches!(reason, DisconnectReason::AlreadyConnected))
        );
    }
}
