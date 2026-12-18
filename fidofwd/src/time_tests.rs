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
    let t0 = BootTime::from_duration(Duration::from_secs(100));
    let t1 = t0 + Duration::from_secs(25);
    assert_eq!(t1.as_duration(), Duration::from_secs(125));
    assert_eq!(t1.saturating_duration_since(t0), Duration::from_secs(25));
    assert_eq!(t0.saturating_duration_since(t1), Duration::ZERO);
    assert_eq!(t0.checked_duration_since(t1), None);
    assert_eq!(t1 - Duration::from_secs(25), t0);

    let a = BootTime::now();
    let b = BootTime::now();
    assert!(b >= a);
}

#[test]
fn keepalive_sends_ping_resets_on_rx_and_times_out() {
    let t0 = BootTime::from_duration(Duration::from_secs(1000));
    let mut ka = KeepaliveState::new(Duration::from_secs(15), Duration::from_secs(10), t0);

    assert_eq!(ka.poll(t0 + Duration::from_secs(14)), KeepaliveAction::Idle);
    assert_eq!(ka.next_deadline(), Some(t0 + Duration::from_secs(15)));

    // At 15s idle, sends one ping and schedules pong timeout at +10s.
    assert_eq!(
        ka.poll(t0 + Duration::from_secs(15)),
        KeepaliveAction::SendPing
    );
    assert_eq!(ka.next_deadline(), Some(t0 + Duration::from_secs(25)));

    // Does not resend before pong timeout.
    assert_eq!(ka.poll(t0 + Duration::from_secs(20)), KeepaliveAction::Idle);

    // Receiving a pong/frame clears ping and extends the next ping window.
    ka.on_rx(t0 + Duration::from_secs(20));
    assert_eq!(ka.poll(t0 + Duration::from_secs(34)), KeepaliveAction::Idle);
    assert_eq!(
        ka.poll(t0 + Duration::from_secs(35)),
        KeepaliveAction::SendPing
    );

    // Missing pong for 10s triggers timeout.
    assert_eq!(ka.poll(t0 + Duration::from_secs(44)), KeepaliveAction::Idle);
    assert_eq!(
        ka.poll(t0 + Duration::from_secs(45)),
        KeepaliveAction::TimedOut
    );
}

#[test]
fn keepalive_boottime_suspend_jump_triggers_immediate_timeout() {
    // Simulate a 1-hour S3 suspend jump while idle (before ping was ever sent).
    let t0 = BootTime::from_duration(Duration::from_secs(500));
    let mut ka = KeepaliveState::new(Duration::from_secs(15), Duration::from_secs(10), t0);
    assert_eq!(
        ka.poll(t0 + Duration::from_secs(3600)),
        KeepaliveAction::TimedOut
    );

    // Simulate a 1-hour S3 suspend jump while waiting for a pong.
    let mut ka_in_flight =
        KeepaliveState::new(Duration::from_secs(15), Duration::from_secs(10), t0);
    assert_eq!(
        ka_in_flight.poll(t0 + Duration::from_secs(15)),
        KeepaliveAction::SendPing
    );
    assert_eq!(
        ka_in_flight.poll(t0 + Duration::from_secs(3615)),
        KeepaliveAction::TimedOut
    );

    // Disabled keepalive never sends ping or times out.
    let mut disabled = KeepaliveState::new(Duration::ZERO, Duration::from_secs(10), t0);
    assert_eq!(disabled.next_deadline(), None);
    assert_eq!(
        disabled.poll(t0 + Duration::from_secs(3600)),
        KeepaliveAction::Idle
    );
}
