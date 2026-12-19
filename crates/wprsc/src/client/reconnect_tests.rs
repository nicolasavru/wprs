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

use std::time::Duration;

use wprs_protocol::serialization::Capabilities;
use wprs_protocol::serialization::DisconnectReason;
use wprs_protocol::time::BootTime;

use crate::client::CapabilitiesLatch;
use crate::client::reconnect::DEFAULT_INITIAL_BACKOFF;
use crate::client::reconnect::DEFAULT_MAX_BACKOFF;
use crate::client::reconnect::DEFAULT_STABILITY_WINDOW;
use crate::client::reconnect::ReconnectBackoff;
use crate::client::reconnect::should_enter_standby;
use crate::client::reconnect::should_preserve_windows_on_disconnect;
use crate::client::reconnect::should_retry_disconnect;

#[test]
fn test_backoff_doubles_and_caps() {
    let t0 = BootTime::from_duration(Duration::from_secs(100));
    let mut backoff = ReconnectBackoff::default();
    assert_eq!(backoff.attempts(), 0);
    assert_eq!(backoff.next_delay(), DEFAULT_INITIAL_BACKOFF);

    let expected = [
        Duration::from_millis(200),
        Duration::from_millis(400),
        Duration::from_millis(800),
        Duration::from_millis(1600),
        Duration::from_millis(3200),
        DEFAULT_MAX_BACKOFF,
        DEFAULT_MAX_BACKOFF,
    ];
    for (idx, want) in expected.into_iter().enumerate() {
        let delay = backoff.on_disconnect_or_failure(t0 + Duration::from_secs(idx as u64));
        assert_eq!(delay, want, "attempt {}", idx + 1);
        assert_eq!(backoff.attempts(), (idx + 1) as u32);
    }
    assert_eq!(backoff.next_delay(), DEFAULT_MAX_BACKOFF);
}

#[test]
fn test_backoff_resets_only_after_stability_window_with_server_message() {
    let t0 = BootTime::from_duration(Duration::from_secs(100));
    let mut backoff = ReconnectBackoff::default();

    // Advance backoff to 800 ms.
    assert_eq!(
        backoff.on_disconnect_or_failure(t0),
        Duration::from_millis(200)
    );
    assert_eq!(
        backoff.on_disconnect_or_failure(t0 + Duration::from_millis(200)),
        Duration::from_millis(400),
    );
    assert_eq!(backoff.next_delay(), Duration::from_millis(800));

    // Short-lived connection (with server traffic, but < 5 s) must NOT reset
    // backoff, preventing tight spin if wprsd crashes right after accept.
    let t_short = t0 + Duration::from_secs(1);
    backoff.on_connected(t_short);
    backoff.on_server_message(t_short + Duration::from_millis(50));
    assert!(!backoff.is_session_stable(t_short + Duration::from_secs(4)));
    assert_eq!(
        backoff.on_disconnect_or_failure(t_short + Duration::from_secs(4)),
        Duration::from_millis(800),
    );
    assert_eq!(backoff.next_delay(), Duration::from_millis(1600));

    // Long-lived connection with ZERO server traffic (e.g. wedged handshake or
    // immediate stall timeout without any messages) must NOT reset backoff.
    let t_silent = t0 + Duration::from_secs(10);
    backoff.on_connected(t_silent);
    assert!(!backoff.is_session_stable(t_silent + Duration::from_secs(30)));
    assert_eq!(
        backoff.on_disconnect_or_failure(t_silent + Duration::from_secs(30)),
        Duration::from_millis(1600),
    );
    assert_eq!(backoff.next_delay(), Duration::from_millis(3200));

    // Stable connection (>= 5 s AND received server traffic) resets backoff on
    // subsequent disconnect back to initial 200 ms.
    let t_stable = t0 + Duration::from_secs(50);
    backoff.on_connected(t_stable);
    backoff.on_server_message(t_stable + Duration::from_millis(10));
    assert!(
        !backoff.is_session_stable(t_stable + DEFAULT_STABILITY_WINDOW - Duration::from_millis(1))
    );
    assert!(backoff.is_session_stable(t_stable + DEFAULT_STABILITY_WINDOW));
    assert_eq!(
        backoff.on_disconnect_or_failure(t_stable + DEFAULT_STABILITY_WINDOW),
        DEFAULT_INITIAL_BACKOFF,
    );
    assert_eq!(backoff.attempts(), 1);
    assert_eq!(backoff.next_delay(), Duration::from_millis(400));
}

#[test]
fn test_backoff_resets_in_place_when_server_message_arrives_after_window() {
    let t0 = BootTime::from_duration(Duration::from_secs(100));
    let mut backoff = ReconnectBackoff::new(
        Duration::from_millis(100),
        Duration::from_secs(2),
        Duration::from_secs(3),
    );
    assert_eq!(
        backoff.on_disconnect_or_failure(t0),
        Duration::from_millis(100)
    );
    assert_eq!(
        backoff.on_disconnect_or_failure(t0),
        Duration::from_millis(200)
    );
    assert_eq!(backoff.attempts(), 2);
    assert_eq!(backoff.next_delay(), Duration::from_millis(400));

    backoff.on_connected(t0 + Duration::from_secs(1));
    backoff.on_server_message(t0 + Duration::from_secs(4));
    assert_eq!(backoff.attempts(), 0);
    assert_eq!(backoff.next_delay(), Duration::from_millis(100));
}

#[test]
fn test_should_retry_disconnect_exhaustive_matrix() {
    let cases = [
        (DisconnectReason::LocalClose, false),
        (DisconnectReason::Displaced, false),
        (DisconnectReason::AlreadyConnected, false),
        (
            DisconnectReason::VersionMismatch {
                client_version: "a".to_string(),
                server_version: "b".to_string(),
            },
            false,
        ),
        (DisconnectReason::StallTimeout, true),
        (DisconnectReason::PeerClosed, true),
        (
            DisconnectReason::TransportError("connection refused".to_string()),
            true,
        ),
    ];

    for (reason, expected_when_enabled) in cases {
        assert_eq!(
            should_retry_disconnect(true, &reason),
            expected_when_enabled,
            "auto_reconnect=true for {reason:?}",
        );
        assert!(
            !should_retry_disconnect(false, &reason),
            "auto_reconnect=false must never retry {reason:?}",
        );
    }
}

#[test]
#[should_panic(expected = "initial reconnect backoff must be non-zero")]
fn test_backoff_rejects_zero_initial() {
    let _ = ReconnectBackoff::new(
        Duration::ZERO,
        Duration::from_secs(1),
        Duration::from_secs(1),
    );
}

#[test]
#[should_panic(expected = "max reconnect backoff")]
fn test_backoff_rejects_max_below_initial() {
    let _ = ReconnectBackoff::new(
        Duration::from_secs(2),
        Duration::from_secs(1),
        Duration::from_secs(5),
    );
}

#[test]
fn test_capabilities_latch_clear_allows_reconnected_session_update() {
    let latch = CapabilitiesLatch::default();
    assert_eq!(latch.get(Duration::ZERO), None);

    let caps1 = Capabilities {
        xwayland: false,
        ..Capabilities::default()
    };
    latch.set(caps1.clone()).unwrap();
    assert_eq!(latch.get(Duration::ZERO), Some(caps1));
    assert!(
        latch
            .set(Capabilities {
                xwayland: true,
                ..Capabilities::default()
            })
            .is_err()
    );

    latch.clear();
    assert_eq!(latch.get(Duration::ZERO), None);

    let caps2 = Capabilities {
        xwayland: true,
        ..Capabilities::default()
    };
    latch.set(caps2.clone()).unwrap();
    assert_eq!(latch.get(Duration::ZERO), Some(caps2));
}

#[test]
fn test_backoff_suspend_jump_resets_only_when_server_message_received() {
    let t0 = BootTime::from_duration(Duration::from_secs(500));
    let mut backoff = ReconnectBackoff::default();
    let _ = backoff.on_disconnect_or_failure(t0);
    let _ = backoff.on_disconnect_or_failure(t0 + Duration::from_secs(1));
    assert_eq!(backoff.next_delay(), Duration::from_millis(800));

    // Suspend for 1 hour without ever receiving a server message -> stays backed off.
    backoff.on_connected(t0 + Duration::from_secs(2));
    assert_eq!(
        backoff.on_disconnect_or_failure(t0 + Duration::from_secs(3602)),
        Duration::from_millis(800),
    );

    // Connect, receive server traffic, suspend for 1 hour -> fast initial 200 ms reconnect on wake.
    let t_conn = t0 + Duration::from_secs(3603);
    backoff.on_connected(t_conn);
    backoff.on_server_message(t_conn + Duration::from_millis(20));
    assert_eq!(
        backoff.on_disconnect_or_failure(t_conn + Duration::from_secs(3600)),
        DEFAULT_INITIAL_BACKOFF,
    );
}

#[test]
fn test_should_preserve_windows_on_disconnect_matrix() {
    let instance_id = Some([0xAB; 16]);
    let retryable_reasons = [
        DisconnectReason::PeerClosed,
        DisconnectReason::StallTimeout,
        DisconnectReason::TransportError("io".to_string()),
    ];
    let terminal_reasons = [
        DisconnectReason::Displaced,
        DisconnectReason::AlreadyConnected,
        DisconnectReason::VersionMismatch {
            client_version: "v1".to_string(),
            server_version: "v2".to_string(),
        },
        DisconnectReason::LocalClose,
    ];

    for reason in &retryable_reasons {
        assert!(should_preserve_windows_on_disconnect(
            true,
            reason,
            instance_id
        ));
        assert!(!should_preserve_windows_on_disconnect(
            false,
            reason,
            instance_id
        ));
        assert!(!should_preserve_windows_on_disconnect(true, reason, None));
        assert!(!should_preserve_windows_on_disconnect(false, reason, None));
    }

    for reason in &terminal_reasons {
        assert!(!should_preserve_windows_on_disconnect(
            true,
            reason,
            instance_id
        ));
        assert!(!should_preserve_windows_on_disconnect(
            false,
            reason,
            instance_id
        ));
        assert!(!should_preserve_windows_on_disconnect(true, reason, None));
        assert!(!should_preserve_windows_on_disconnect(false, reason, None));
    }
}

#[test]
fn test_should_enter_standby_exhaustive_matrix() {
    let cases = [
        (DisconnectReason::Displaced, true, true),
        (DisconnectReason::Displaced, false, true),
        (DisconnectReason::AlreadyConnected, true, false),
        (DisconnectReason::AlreadyConnected, false, true),
        (DisconnectReason::LocalClose, true, false),
        (DisconnectReason::LocalClose, false, false),
        (
            DisconnectReason::VersionMismatch {
                client_version: "v1".to_string(),
                server_version: "v2".to_string(),
            },
            true,
            false,
        ),
        (DisconnectReason::StallTimeout, true, false),
        (DisconnectReason::PeerClosed, true, false),
        (
            DisconnectReason::TransportError("io".to_string()),
            false,
            false,
        ),
    ];

    for (reason, force, expected_when_enabled) in cases {
        assert_eq!(
            should_enter_standby(true, force, &reason),
            expected_when_enabled,
            "standby_on_displace=true, force={force} for {reason:?}",
        );
        assert!(
            !should_enter_standby(false, force, &reason),
            "standby_on_displace=false must never enter standby for {reason:?}",
        );
    }
}
