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
fn test_window_state_suspended_roundtrip_and_toplevel_state_set() {
    let suspended_only = WindowState::from(CsdWindowState::SUSPENDED);
    assert!(suspended_only.is_suspended());
    let states_only: ToplevelStateSet = suspended_only.into();
    assert!(states_only.contains(State::Suspended));
    assert!(!states_only.contains(State::Activated));

    let combined = WindowState::from(
        CsdWindowState::ACTIVATED
            | CsdWindowState::MAXIMIZED
            | CsdWindowState::TILED_LEFT
            | CsdWindowState::SUSPENDED,
    );
    assert!(combined.is_suspended());

    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&combined).unwrap();
    let decoded = rkyv::from_bytes::<WindowState, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, combined);
    assert!(decoded.is_suspended());

    let state_set: ToplevelStateSet = decoded.into();
    assert!(state_set.contains(State::Activated));
    assert!(state_set.contains(State::Maximized));
    assert!(state_set.contains(State::TiledLeft));
    assert!(state_set.contains(State::Suspended));
    assert!(!state_set.contains(State::Fullscreen));
    assert!(!state_set.contains(State::Resizing));

    let active_only = WindowState::from(CsdWindowState::ACTIVATED);
    assert!(!active_only.is_suspended());
    let active_set: ToplevelStateSet = active_only.into();
    assert!(active_set.contains(State::Activated));
    assert!(!active_set.contains(State::Suspended));

    // Full `ToplevelConfigure` wire roundtrip preserving `SUSPENDED`.
    let configure = ToplevelConfigure {
        surface_id: WlSurfaceId(42),
        new_size: Size {
            w: NonZeroU32::new(640),
            h: NonZeroU32::new(480),
        },
        suggested_bounds: Some(Size { w: 1920, h: 1080 }),
        decoration_mode: DecorationMode::Server,
        state: combined,
    };
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&configure).unwrap();
    let decoded_cfg = rkyv::from_bytes::<ToplevelConfigure, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded_cfg, configure);
    assert!(decoded_cfg.state.is_suspended());
}
