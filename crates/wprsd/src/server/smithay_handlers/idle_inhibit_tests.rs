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

//! Pure-Rust (Miri-verified) unit tests for [`IdleInhibitRegistry`].

use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::IdleInhibitRequest;
use wprs_proto::serialization::wayland::WlSurfaceId;

use super::IdleInhibitRegistry;

fn cs(client: u64, surface: u64) -> ClientSurface {
    ClientSurface {
        client: ClientId(client),
        surface: WlSurfaceId(surface),
    }
}

#[test]
fn test_idle_inhibit_registry_refcount_transitions_and_idempotent_destroy() {
    let mut reg = IdleInhibitRegistry::new();
    let s1 = cs(1, 10);

    // 0 -> 1 emits transition.
    let (h1, became_inhibited) = reg.create(s1, true);
    assert!(became_inhibited);
    assert!(reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.surface_inhibitor_count(s1.surface), 1);
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.inhibitor_count(), 1);

    // 1 -> 2 does not emit a duplicate inhibit transition.
    let (h2, became_inhibited) = reg.create(s1, true);
    assert!(!became_inhibited);
    assert_eq!(reg.surface_inhibitor_count(s1.surface), 2);
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.inhibitor_count(), 2);

    // 2 -> 1 keeps the surface inhibited and emits no uninhibit transition.
    assert_eq!(reg.destroy(h1), None);
    assert!(reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.surface_inhibitor_count(s1.surface), 1);
    assert_eq!(reg.inhibitor_count(), 1);

    // Re-destroying `h1` (e.g., `Dispatch::destroyed` after `Request::Destroy`)
    // is strictly idempotent and must not decrement `h2`'s refcount.
    assert_eq!(reg.destroy(h1), None);
    assert!(reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.surface_inhibitor_count(s1.surface), 1);

    // 1 -> 0 emits uninhibit and cleans up surface entry.
    assert_eq!(reg.destroy(h2), Some(s1));
    assert!(!reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.inhibited_surface_count(), 0);
    assert_eq!(reg.inhibitor_count(), 0);

    // Second destroy on `h2` is idempotent.
    assert_eq!(reg.destroy(h2), None);

    // Re-inhibiting the same surface transitions 0 -> 1 again.
    let (h3, became_inhibited) = reg.create(s1, true);
    assert!(became_inhibited);
    assert_eq!(reg.surface_inhibitor_count(s1.surface), 1);
    assert_eq!(reg.destroy(h3), Some(s1));
    assert_eq!(reg.inhibited_surface_count(), 0);
}

#[test]
fn test_idle_inhibit_registry_surface_destroy_clears_all_inhibitors() {
    let mut reg = IdleInhibitRegistry::new();
    let s1 = cs(1, 20);
    let s2 = cs(2, 30);

    let (h1, _) = reg.create(s1, true);
    let (h2, _) = reg.create(s1, true);
    let (h3, _) = reg.create(s2, true);

    assert_eq!(reg.on_surface_destroyed(s1.surface), Some(s1));
    assert!(!reg.is_surface_inhibited(s1.surface));
    assert_eq!(reg.inhibited_surface_count(), 1);
    assert_eq!(reg.inhibitor_count(), 1);

    // Destroying an uninhibited or already-destroyed surface is a no-op.
    assert_eq!(reg.on_surface_destroyed(s1.surface), None);
    assert_eq!(reg.on_surface_destroyed(WlSurfaceId(999)), None);

    // Late inhibitor destructions after surface destruction are no-ops and do
    // not disturb other surfaces.
    assert_eq!(reg.destroy(h1), None);
    assert_eq!(reg.destroy(h2), None);
    assert!(reg.is_surface_inhibited(s2.surface));
    assert_eq!(reg.destroy(h3), Some(s2));
    assert_eq!(reg.inhibited_surface_count(), 0);
    assert_eq!(reg.inhibitor_count(), 0);
}

#[test]
fn test_idle_inhibit_registry_resync_prunes_dead_and_sorts_deterministically() {
    let mut reg = IdleInhibitRegistry::new();
    let s_live_high = cs(3, 50);
    let s_live_partial = cs(1, 40);
    let s_dead_inhibitors = cs(1, 10);
    let s_dead_surface = cs(2, 20);

    let _ = reg.create(s_live_high, true);
    // One dead + one live inhibitor: surface must stay inhibited with count 1.
    let _ = reg.create(s_live_partial, false);
    let _ = reg.create(s_live_partial, true);
    // All inhibitors dead: surface must be pruned.
    let _ = reg.create(s_dead_inhibitors, false);
    let _ = reg.create(s_dead_inhibitors, false);
    // Surface dead even though inhibitor reports alive: must be pruned.
    let _ = reg.create(s_dead_surface, true);

    let reqs = reg.resync_requests(|&alive| alive, |sid| sid != s_dead_surface.surface);
    assert_eq!(
        reqs,
        vec![
            IdleInhibitRequest {
                surface: s_live_partial,
                inhibit: true,
            },
            IdleInhibitRequest {
                surface: s_live_high,
                inhibit: true,
            },
        ]
    );
    assert_eq!(reg.inhibited_surface_count(), 2);
    assert_eq!(reg.inhibitor_count(), 2);
    assert_eq!(reg.surface_inhibitor_count(s_live_partial.surface), 1);
    assert_eq!(reg.surface_inhibitor_count(s_live_high.surface), 1);
    assert!(!reg.is_surface_inhibited(s_dead_inhibitors.surface));
    assert!(!reg.is_surface_inhibited(s_dead_surface.surface));
}
