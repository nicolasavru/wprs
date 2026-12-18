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

fn bt(secs: u64) -> BootTime {
    BootTime::from_duration(Duration::from_secs(secs))
}

#[test]
fn boot_time_arithmetic_is_monotonic_and_saturating() {
    let mut t0 = bt(100);
    let t1 = t0 + Duration::from_secs(25);
    assert_eq!(t1.saturating_duration_since(t0), Duration::from_secs(25));
    assert_eq!(t0.saturating_duration_since(t1), Duration::ZERO);
    assert_eq!(t0.checked_duration_since(t1), None);
    assert_eq!(t1 - Duration::from_secs(25), t0);
    t0 += Duration::from_secs(25);
    assert_eq!(t0, t1);
    assert!(monotonic_now_us() > 0);
}

#[test]
fn keepalive_triggers_ping_pong_and_immediate_suspend_timeout() {
    let mut ka = KeepaliveState::new(Duration::from_secs(15), Duration::from_secs(10), bt(100));
    assert_eq!(ka.next_deadline(), Some(bt(115)));
    assert_eq!(ka.poll(bt(114)), KeepaliveAction::Idle);

    // At 15 s idle -> sends Ping, waits 10 s for Pong.
    assert_eq!(ka.poll(bt(115)), KeepaliveAction::SendPing);
    assert_eq!(ka.next_deadline(), Some(bt(125)));
    assert_eq!(ka.poll(bt(124)), KeepaliveAction::Idle);

    // Peer reply resets timers.
    ka.on_rx(bt(124));
    assert_eq!(ka.next_deadline(), Some(bt(139)));

    // Simulated 60 s S3 suspend jump across CLOCK_BOOTTIME immediately times out
    // instead of waiting another full interval + timeout after resume.
    assert_eq!(ka.poll(bt(184)), KeepaliveAction::TimedOut);
}

#[test]
fn keepalive_disabled_when_interval_or_timeout_zero() {
    let mut ka = KeepaliveState::new(Duration::ZERO, Duration::from_secs(10), bt(0));
    assert!(!ka.is_enabled());
    assert_eq!(ka.next_deadline(), None);
    assert_eq!(ka.poll(bt(10_000)), KeepaliveAction::Idle);
}
