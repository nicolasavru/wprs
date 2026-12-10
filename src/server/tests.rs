// Copyright 2024 Google LLC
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

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use smithay::input::dnd::DndAction;
use smithay::input::dnd::SourceMetadata;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay::utils::IsAlive;

use super::*;
use crate::serialization::RecvType;

struct DummyDndSource {
    cancelled: Arc<AtomicBool>,
}

impl IsAlive for DummyDndSource {
    fn alive(&self) -> bool {
        true
    }
}

impl SmithayDndSource for DummyDndSource {
    fn metadata(&self) -> Option<SourceMetadata> {
        None
    }

    fn accepted(&self, _mime_type: Option<String>) {}
    fn choose_action(&self, _action: DndAction) {}
    fn send(&self, _mime_type: &str, _fd: OwnedFd) {}
    fn drop_performed(&self) {}

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn finished(&self) {}
}

#[test]
fn test_client_session_remove_surface_and_state_isolation() {
    let mut session = ClientSession::new();
    let s1 = WlSurfaceId(10);
    let s2 = WlSurfaceId(20);

    session.surfaces.insert(s1, SessionSurfaceState::default());
    session.surfaces.insert(s2, SessionSurfaceState::default());
    let serial = session.serial_map.insert(42);
    session.pressed_keys.insert(30);
    session.pressed_buttons.insert(272);

    session.remove_surface(s1);
    assert!(!session.surfaces.contains_key(&s1));
    assert!(session.surfaces.contains_key(&s2));
    assert_eq!(session.serial_map.get(serial), Some(42));
    assert!(session.pressed_keys.contains(&30));
    assert!(session.pressed_buttons.contains(&272));

    let fresh = ClientSession::new();
    assert!(fresh.surfaces.is_empty());
    assert!(fresh.pressed_keys.is_empty());
    assert!(fresh.pressed_buttons.is_empty());
    assert!(fresh.dnd_source.is_none());
    assert!(fresh.selection_pipe.is_none());
    assert!(fresh.primary_selection_pipe.is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_session_lifecycle_connect_disconnect_and_reconnect_resets_state() {
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let (serializer, rx) = Serializer::new_test();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        true,
        Duration::from_millis(16),
        false,
    )
    .unwrap();

    assert!(state.session.is_none());
    assert!(!state.is_connected());

    // Connecting installs a fresh ClientSession and emits Capabilities.
    state.handle_event(RecvType::Connected);
    assert!(state.is_connected());
    assert!(matches!(
        rx.try_recv().unwrap(),
        SendType::Object(Request::Capabilities(_))
    ));

    let cancelled = Arc::new(AtomicBool::new(false));
    let serial = {
        let session = state.session_mut();
        session
            .surfaces
            .insert(WlSurfaceId(7), SessionSurfaceState::default());
        session.pressed_keys.insert(30);
        session.pressed_buttons.insert(272);
        session.dnd_source = Some(Arc::new(DummyDndSource {
            cancelled: Arc::clone(&cancelled),
        }));
        session.serial_map.insert(99)
    };

    // Reconnect tears down the previous session atomically before creating a new one.
    state.handle_event(RecvType::Connected);
    assert!(cancelled.load(Ordering::Acquire));
    assert!(state.is_connected());
    let session = state.session_mut();
    assert!(session.surfaces.is_empty());
    assert!(session.pressed_keys.is_empty());
    assert!(session.pressed_buttons.is_empty());
    assert!(session.dnd_source.is_none());
    assert_eq!(session.serial_map.get(serial), None);

    // If serializer drops connection, active_session/is_connected immediately report false.
    state.serializer.set_other_end_connected(false);
    assert!(!state.is_connected());
    state.end_session();
    assert!(state.session.is_none());
}
