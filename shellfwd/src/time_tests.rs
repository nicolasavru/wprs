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

use super::*;

#[test]
fn boottime_arithmetic_and_monotonic_now() {
    let t0 = BootTime::from_duration(Duration::from_secs(10));
    let t1 = t0 + Duration::from_secs(5);
    assert_eq!(t1.checked_duration_since(t0), Some(Duration::from_secs(5)));
    assert_eq!(t0.checked_duration_since(t1), None);
    assert_eq!(t0.saturating_duration_since(t1), Duration::ZERO);

    let a = BootTime::now();
    let b = BootTime::now();
    assert!(b >= a);
}

#[test]
fn keepalive_tracker_handles_normal_cycle_and_suspend_jump() {
    let t0 = BootTime::from_duration(Duration::from_secs(100));
    let interval = Duration::from_secs(15);
    let timeout = Duration::from_secs(10);
    let mut tracker = KeepaliveTracker::new(t0, interval, timeout);

    assert_eq!(tracker.next_deadline(), t0 + interval);
    assert_eq!(
        tracker.evaluate(t0 + Duration::from_secs(14), false),
        KeepaliveAction::None,
    );
    assert_eq!(
        tracker.evaluate(t0 + Duration::from_secs(15), false),
        KeepaliveAction::SendPing,
    );

    // Send ping and verify timeout before/after keepalive_timeout.
    let t_ping = t0 + Duration::from_secs(15);
    tracker.on_ping_sent(t_ping);
    assert_eq!(tracker.next_deadline(), t_ping + timeout);
    assert_eq!(
        tracker.evaluate(t_ping + Duration::from_secs(9), false),
        KeepaliveAction::None,
    );
    // Simulate a 1-hour S3 suspend while ping is in flight: CLOCK_BOOTTIME
    // advances by +3600s and times out immediately on wake.
    assert_eq!(
        tracker.evaluate(t_ping + Duration::from_secs(3600), true),
        KeepaliveAction::TimedOut,
    );

    // Receiving Pong clears in-flight ping and resets idle deadline.
    let t_pong = t_ping + Duration::from_secs(2);
    tracker.on_pong(t_pong);
    assert_eq!(tracker.next_deadline(), t_pong + interval);
    assert_eq!(
        tracker.evaluate(t_pong + Duration::from_secs(1), false),
        KeepaliveAction::None,
    );

    // Short sleep resume (only 1s elapsed) immediately probes with Ping.
    assert_eq!(
        tracker.evaluate(t_pong + Duration::from_secs(1), true),
        KeepaliveAction::SendPing,
    );

    // Long sleep without resume signal (+3600s BootTime jump) also triggers Ping.
    assert_eq!(
        tracker.evaluate(t_pong + Duration::from_secs(3600), false),
        KeepaliveAction::SendPing,
    );
}
