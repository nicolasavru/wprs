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
use crate::serialization::wayland::TextInputCommitString;
use crate::serialization::wayland::TextInputDeleteSurrounding;
use crate::serialization::wayland::TextInputPreedit;

#[test]
fn test_registry_enter_leave_late_get_text_input_and_multi_client_routing() {
    let mut reg = TextInputRegistry::new();
    let c1 = ClientId(1);
    let c2 = ClientId(2);
    let s1 = ClientSurface {
        client: c1,
        surface: WlSurfaceId(10),
    };
    let s2 = ClientSurface {
        client: c2,
        surface: WlSurfaceId(20),
    };

    let (ti1a, entered) = reg.create(c1, "c1-a", true);
    assert_eq!(entered, None);
    let (ti2, entered) = reg.create(c2, "c2-a", true);
    assert_eq!(entered, None);

    // Locked enter is ignored.
    let locked_tr = reg.on_host_enter(s1, true);
    assert!(locked_tr.leaves.is_empty());
    assert!(locked_tr.enters.is_empty());
    assert_eq!(reg.focused_surface(), None);

    // Enter client 1's surface.
    let tr = reg.on_host_enter(s1, false);
    assert!(tr.leaves.is_empty());
    assert_eq!(tr.enters, vec!["c1-a"]);
    assert_eq!(reg.focused_surface(), Some(s1));

    // Duplicate enter for the same surface is a no-op.
    let dup = reg.on_host_enter(s1, false);
    assert!(dup.leaves.is_empty());
    assert!(dup.enters.is_empty());

    // Late `get_text_input` on focused client immediately receives `enter(s1)`,
    // whereas another client does not.
    let (ti1b, entered_b) = reg.create(c1, "c1-b", true);
    assert_eq!(entered_b, Some(s1));
    let (_, entered_dead) = reg.create(c1, "c1-dead", false);
    assert_eq!(entered_dead, None);
    let (ti2b, entered_c2) = reg.create(c2, "c2-b", true);
    assert_eq!(entered_c2, None);

    // Switching directly to client 2's surface leaves all entered client 1
    // text inputs strictly before entering all client 2 text inputs.
    let tr2 = reg.on_host_enter(s2, false);
    assert_eq!(tr2.leaves, vec![("c1-a", s1), ("c1-b", s1)]);
    assert_eq!(tr2.enters, vec!["c2-a", "c2-b"]);
    assert_eq!(reg.focused_surface(), Some(s2));

    // Stale leave for old surface is ignored.
    assert!(reg.on_host_leave(s1).is_empty());
    assert_eq!(reg.focused_surface(), Some(s2));

    // Leave for active surface clears focus for all of client 2's objects.
    assert_eq!(reg.on_host_leave(s2), vec![("c2-a", s2), ("c2-b", s2)]);
    assert_eq!(reg.focused_surface(), None);

    assert!(!reg.destroy(ti1a));
    assert!(!reg.destroy(ti1b));
    assert!(!reg.destroy(ti2));
    assert!(!reg.destroy(ti2b));
}

#[test]
fn test_registry_double_buffering_enable_reset_incremental_update_and_single_active() {
    let mut reg = TextInputRegistry::new();
    let c1 = ClientId(1);
    let s1 = ClientSurface {
        client: c1,
        surface: WlSurfaceId(100),
    };

    let (ti1, _) = reg.create(c1, "ti1", true);
    let (ti2, _) = reg.create(c1, "ti2", true);

    // Unfocused commit still increments per-object commit serial without forwarding.
    reg.enable(ti1);
    assert_eq!(reg.commit(ti1, true), None);
    assert_eq!(reg.commit_serial(ti1), Some(1));
    assert_eq!(reg.active_text_input(), None);

    let tr = reg.on_host_enter(s1, false);
    assert_eq!(tr.enters, vec!["ti1", "ti2"]);

    // `enable()` resets all previously staged pending fields per spec.
    assert!(reg.set_surrounding_text(ti1, "stale".to_string(), 5, 5));
    reg.set_text_change_cause(ti1, TextInputChangeCause::Other);
    reg.set_content_type(
        ti1,
        TextInputContentType {
            hint: 0x1,
            purpose: TextInputContentPurpose::Password,
        },
    );
    assert!(reg.set_cursor_rectangle(ti1, Rectangle::new(1, 2, 3, 4)));
    reg.enable(ti1);
    assert!(reg.set_surrounding_text(ti1, "あいう".to_string(), 3, 6));
    assert!(!reg.set_surrounding_text(ti1, "あいう".to_string(), 1, 6)); // mid-UTF-8 ignored
    assert!(!reg.set_cursor_rectangle(ti1, Rectangle::new(0, 0, -1, 10))); // negative dim ignored
    assert!(reg.set_cursor_rectangle(ti1, Rectangle::new(10, 20, 2, 18)));
    reg.set_content_type(
        ti1,
        TextInputContentType {
            hint: 0xffff,
            purpose: TextInputContentPurpose::Email,
        },
    );
    reg.set_text_change_cause(ti1, TextInputChangeCause::Other);

    let req = reg.commit(ti1, true).expect("Enable commit must forward");
    assert_eq!(
        req,
        TextInputRequest::Commit {
            id: ti1,
            surface: s1,
            commit_serial: 2,
            action: TextInputCommitAction::Enable(TextInputStateUpdate {
                surrounding_text: TextInputSurroundingText::sanitize("あいう".to_string(), 3, 6),
                text_change_cause: Some(TextInputChangeCause::Other),
                content_type: Some(TextInputContentType {
                    hint: TEXT_INPUT_CONTENT_HINT_V1_MASK,
                    purpose: TextInputContentPurpose::Email,
                }),
                cursor_rectangle: Some(Rectangle::new(10, 20, 2, 18)),
            }),
        }
    );
    assert_eq!(reg.active_text_input(), Some(ti1));
    assert_eq!(
        reg.active_cursor_rectangle_for(s1.surface),
        Some(Rectangle::new(10, 20, 2, 18))
    );
    assert_eq!(reg.active_cursor_rectangle_for(WlSurfaceId(9999)), None);

    // Incremental update without `enable()` forwards `Update` with only newly
    // staged fields (text_change_cause reset after prior commit).
    assert!(reg.set_cursor_rectangle(ti1, Rectangle::new(15, 25, 2, 18)));
    let update_req = reg.commit(ti1, true).expect("Update commit must forward");
    assert_eq!(
        reg.active_cursor_rectangle_for(s1.surface),
        Some(Rectangle::new(15, 25, 2, 18))
    );
    assert_eq!(
        update_req,
        TextInputRequest::Commit {
            id: ti1,
            surface: s1,
            commit_serial: 3,
            action: TextInputCommitAction::Update(TextInputStateUpdate {
                surrounding_text: None,
                text_change_cause: None,
                content_type: None,
                cursor_rectangle: Some(Rectangle::new(15, 25, 2, 18)),
            }),
        }
    );

    // Second text input attempting `enable` while `ti1` is active is ignored
    // per spec, while its commit counter still advances.
    reg.enable(ti2);
    assert_eq!(reg.commit(ti2, true), None);
    assert_eq!(reg.commit_serial(ti2), Some(1));
    assert_eq!(reg.active_text_input(), Some(ti1));

    // Consecutive `enable` on the SAME active text input IS allowed and resets
    // IME state for a new widget inside the same surface.
    reg.enable(ti1);
    assert_eq!(
        reg.commit(ti1, true),
        Some(TextInputRequest::Commit {
            id: ti1,
            surface: s1,
            commit_serial: 4,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        })
    );

    // Host `done` routes ONLY to active enabled `ti1` when unlocked and valid.
    let valid_done = TextInputDone {
        target_id: ti1,
        serial: 4,
        preedit: TextInputPreedit::sanitize(Some("ka".to_string()), 0, 2),
        commit_string: TextInputCommitString::sanitize(Some("か".to_string())),
        delete_surrounding: Some(TextInputDeleteSurrounding {
            before_length: 1,
            after_length: 0,
        }),
    };
    assert_eq!(reg.on_host_done(&valid_done, false), Some("ti1"));
    assert_eq!(reg.on_host_done(&valid_done, true), None);
    let wrong_target = TextInputDone {
        target_id: ti2,
        ..valid_done.clone()
    };
    assert_eq!(reg.on_host_done(&wrong_target, false), None);

    // Disabling `ti1` frees the seat so `ti2` can now enable cleanly.
    reg.disable(ti1);
    assert_eq!(
        reg.commit(ti1, true),
        Some(TextInputRequest::Commit {
            id: ti1,
            surface: s1,
            commit_serial: 5,
            action: TextInputCommitAction::Disable,
        })
    );
    assert_eq!(reg.active_text_input(), None);
    assert_eq!(reg.on_host_done(&valid_done, false), None);

    // Redundant disable on already-disabled `ti1` does not forward.
    reg.disable(ti1);
    assert_eq!(reg.commit(ti1, true), None);
    assert_eq!(reg.commit_serial(ti1), Some(6));

    reg.enable(ti2);
    assert_eq!(
        reg.commit(ti2, true),
        Some(TextInputRequest::Commit {
            id: ti2,
            surface: s1,
            commit_serial: 2,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        })
    );
    assert_eq!(reg.active_text_input(), Some(ti2));
}

#[test]
fn test_registry_teardown_surface_destroy_and_clear_focus() {
    let mut reg = TextInputRegistry::new();
    let c1 = ClientId(1);
    let s1 = ClientSurface {
        client: c1,
        surface: WlSurfaceId(50),
    };
    let s2 = ClientSurface {
        client: c1,
        surface: WlSurfaceId(51),
    };

    let (ti1, _) = reg.create(c1, "ti1", true);
    let (ti2, _) = reg.create(c1, "ti2", true);
    let _ = reg.on_host_enter(s1, false);
    reg.enable(ti1);
    assert!(reg.commit(ti1, true).is_some());

    // Destroying an unrelated surface leaves focus and active text input intact.
    let unrelated = reg.on_surface_destroyed(s2.surface);
    assert!(unrelated.leaves.is_empty());
    assert_eq!(unrelated.deactivated_id, None);
    assert_eq!(reg.focused_surface(), Some(s1));
    assert_eq!(reg.active_text_input(), Some(ti1));

    // Destroying the focused surface clears focus, leaves all entered objects,
    // and reports the active text input ID for immediate host deactivation.
    let destroyed = reg.on_surface_destroyed(s1.surface);
    assert_eq!(destroyed.leaves, vec!["ti1", "ti2"]);
    assert_eq!(destroyed.deactivated_id, Some(ti1));
    assert_eq!(reg.focused_surface(), None);
    assert_eq!(reg.active_text_input(), None);

    // Re-enter on `s2`, enable `ti2`, then destroy `ti2` -> returns `true` once
    // (idempotent on second call).
    let _ = reg.on_host_enter(s2, false);
    reg.enable(ti2);
    assert!(reg.commit(ti2, true).is_some());
    assert!(reg.destroy(ti2));
    assert!(!reg.destroy(ti2));
    assert_eq!(reg.active_text_input(), None);

    // `clear_focus` leaves remaining entered objects on disconnect/lock.
    assert_eq!(reg.clear_focus(), vec![("ti1", s2)]);
    assert_eq!(reg.focused_surface(), None);
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum WireTextInputEvent {
    Enter(u32),
    Leave(u32),
    Preedit {
        text: Option<String>,
        cursor_begin: i32,
        cursor_end: i32,
    },
    CommitString(Option<String>),
    DeleteSurrounding {
        before: u32,
        after: u32,
    },
    Done(u32),
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum WireV1TextInputEvent {
    Enter(u32),
    Leave,
    PreeditCursor(i32),
    PreeditString {
        serial: u32,
        text: String,
        commit: String,
    },
    CommitString {
        serial: u32,
        text: String,
    },
    DeleteSurrounding {
        index: i32,
        length: u32,
    },
}

#[derive(Default)]
struct TiClientData {
    compositor: Option<smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor>,
    xdg_wm_base: Option<
        smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase,
    >,
    seat: Option<smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat>,
    text_input_global: Option<(u32, u32)>,
    text_input_v1_global: Option<(u32, u32)>,
    removed_globals: Vec<u32>,
    text_input_manager: Option<
        smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_manager_v3::ZwpTextInputManagerV3,
    >,
    text_input_manager_v1: Option<
        smithay_client_toolkit::reexports::protocols::wp::text_input::zv1::client::zwp_text_input_manager_v1::ZwpTextInputManagerV1,
    >,
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
        (),
    > for TiClientData
{
    fn event(
        state: &mut Self,
        registry: &smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
        event: smithay_client_toolkit::reexports::client::protocol::wl_registry::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        match event {
            smithay_client_toolkit::reexports::client::protocol::wl_registry::Event::Global {
                name,
                interface,
                version,
            } => match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "wl_seat" => {
                    state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                },
                "zwp_text_input_manager_v3" => {
                    state.text_input_global = Some((name, version));
                    state.text_input_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "zwp_text_input_manager_v1" => {
                    state.text_input_v1_global = Some((name, version));
                    state.text_input_manager_v1 = Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            },
            smithay_client_toolkit::reexports::client::protocol::wl_registry::Event::GlobalRemove {
                name,
            } => {
                state.removed_globals.push(name);
            },
            _ => {},
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    > for TiClientData
{
    fn event(
        _state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback,
        event: smithay_client_toolkit::reexports::client::protocol::wl_callback::Event,
        done: &std::sync::Arc<std::sync::atomic::AtomicBool>,
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        if matches!(
            event,
            smithay_client_toolkit::reexports::client::protocol::wl_callback::Event::Done { .. }
        ) {
            done.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

smithay_client_toolkit::reexports::client::delegate_noop!(
    TiClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TiClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TiClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface::XdgSurface
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TiClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TiClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TiClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TiClientData: ignore smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_manager_v3::ZwpTextInputManagerV3
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TiClientData: ignore smithay_client_toolkit::reexports::protocols::wp::text_input::zv1::client::zwp_text_input_manager_v1::ZwpTextInputManagerV1
);

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::wp::text_input::zv1::client::zwp_text_input_v1::ZwpTextInputV1,
        std::sync::Arc<std::sync::Mutex<Vec<WireV1TextInputEvent>>>,
    > for TiClientData
{
    fn event(
        _state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::protocols::wp::text_input::zv1::client::zwp_text_input_v1::ZwpTextInputV1,
        event: smithay_client_toolkit::reexports::protocols::wp::text_input::zv1::client::zwp_text_input_v1::Event,
        events: &std::sync::Arc<std::sync::Mutex<Vec<WireV1TextInputEvent>>>,
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::Proxy;
        use smithay_client_toolkit::reexports::protocols::wp::text_input::zv1::client::zwp_text_input_v1;
        match event {
            zwp_text_input_v1::Event::Enter { surface } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireV1TextInputEvent::Enter(surface.id().protocol_id()));
            },
            zwp_text_input_v1::Event::Leave => {
                events.lock().unwrap().push(WireV1TextInputEvent::Leave);
            },
            zwp_text_input_v1::Event::PreeditCursor { index } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireV1TextInputEvent::PreeditCursor(index));
            },
            zwp_text_input_v1::Event::PreeditString {
                serial,
                text,
                commit,
            } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireV1TextInputEvent::PreeditString {
                        serial,
                        text,
                        commit,
                    });
            },
            zwp_text_input_v1::Event::CommitString { serial, text } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireV1TextInputEvent::CommitString { serial, text });
            },
            zwp_text_input_v1::Event::DeleteSurroundingText { index, length } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireV1TextInputEvent::DeleteSurrounding { index, length });
            },
            _ => {},
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3::ZwpTextInputV3,
        std::sync::Arc<std::sync::Mutex<Vec<WireTextInputEvent>>>,
    > for TiClientData
{
    fn event(
        _state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3::ZwpTextInputV3,
        event: smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3::Event,
        events: &std::sync::Arc<std::sync::Mutex<Vec<WireTextInputEvent>>>,
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::Proxy;
        use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3;
        match event {
            zwp_text_input_v3::Event::Enter { surface } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireTextInputEvent::Enter(surface.id().protocol_id()));
            },
            zwp_text_input_v3::Event::Leave { surface } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireTextInputEvent::Leave(surface.id().protocol_id()));
            },
            zwp_text_input_v3::Event::PreeditString {
                text,
                cursor_begin,
                cursor_end,
            } => {
                events.lock().unwrap().push(WireTextInputEvent::Preedit {
                    text,
                    cursor_begin,
                    cursor_end,
                });
            },
            zwp_text_input_v3::Event::CommitString { text } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireTextInputEvent::CommitString(text));
            },
            zwp_text_input_v3::Event::DeleteSurroundingText {
                before_length,
                after_length,
            } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireTextInputEvent::DeleteSurrounding {
                        before: before_length,
                        after: after_length,
                    });
            },
            zwp_text_input_v3::Event::Done { serial } => {
                events
                    .lock()
                    .unwrap()
                    .push(WireTextInputEvent::Done(serial));
            },
            _ => {},
        }
    }
}

struct ExtraTiClient {
    conn: smithay_client_toolkit::reexports::client::Connection,
    queue: smithay_client_toolkit::reexports::client::EventQueue<TiClientData>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<TiClientData>,
    client_data: TiClientData,
}

struct TiWireHarness {
    display: smithay::reexports::wayland_server::Display<WprsServerState>,
    _event_loop: smithay::reexports::calloop::EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: crate::serialization::PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Option<smithay_client_toolkit::reexports::client::Connection>,
    queue: Option<smithay_client_toolkit::reexports::client::EventQueue<TiClientData>>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<TiClientData>,
    client_data: TiClientData,
}

impl Drop for TiWireHarness {
    fn drop(&mut self) {
        // Drop client proxies and connection before dispatching server EOF so
        // Smithay releases `WlSurface` self-cycles in `PrivateSurfaceData`.
        drop(std::mem::take(&mut self.client_data));
        self.queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl TiWireHarness {
    fn new(connected: bool) -> Self {
        use std::os::unix::net::UnixStream;
        use std::sync::Arc;
        use std::time::Duration;

        use smithay::reexports::calloop::EventLoop;
        use smithay::reexports::wayland_server::Display;
        use smithay_client_toolkit::reexports::client::Connection;

        use crate::serialization::RecvType;
        use crate::serialization::Serializer;
        use crate::server::smithay_handlers::ClientState;

        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let serializer = Serializer::new_test_server();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            false,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();
        let (conn_id, rx) = if connected {
            let (conn_id, rx) = state.serializer.connect_test_client();
            state.handle_event(
                conn_id,
                RecvType::Connected(crate::serialization::ClientAttachInfo::default()),
            );
            state.handle_event(
                conn_id,
                crate::serialization::RecvType::Object(crate::serialization::Event::Output(
                    crate::serialization::wayland::OutputEvent::SyncComplete,
                )),
            );
            (conn_id, rx)
        } else {
            (0, crate::serialization::PriorityReceiver::empty())
        };

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(state.serializer.writer())),
            )
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let queue = conn.new_event_queue();
        let qh = queue.handle();
        let _reg = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            _event_loop: event_loop,
            state,
            rx,
            conn_id,
            conn: Some(conn),
            queue: Some(queue),
            qh,
            client_data: TiClientData::default(),
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn add_extra_client(&mut self) -> ExtraTiClient {
        use std::os::unix::net::UnixStream;
        use std::sync::Arc;

        use smithay_client_toolkit::reexports::client::Connection;

        use crate::server::smithay_handlers::ClientState;

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        self.display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(self.state.serializer.writer())),
            )
            .unwrap();
        let conn = Connection::from_socket(client_sock).unwrap();
        let queue = conn.new_event_queue();
        let qh = queue.handle();
        let _reg = conn.display().get_registry(&qh, ());
        let mut extra = ExtraTiClient {
            conn,
            queue,
            qh,
            client_data: TiClientData::default(),
        };
        self.roundtrip_extra(&mut extra);
        self.roundtrip_extra(&mut extra);
        extra
    }

    fn connect_wprsc(&mut self) {
        let (conn_id, rx) = self.state.serializer.connect_test_client();
        self.conn_id = conn_id;
        self.rx = rx;
        self.state.handle_event(
            conn_id,
            crate::serialization::RecvType::Connected(
                crate::serialization::ClientAttachInfo::default(),
            ),
        );
        self.state.handle_event(
            conn_id,
            crate::serialization::RecvType::Object(crate::serialization::Event::Output(
                crate::serialization::wayland::OutputEvent::SyncComplete,
            )),
        );
    }

    fn disconnect_wprsc(&mut self) {
        let conn_id = self.conn_id;
        self.state.serializer.disconnect_test_client(conn_id);
        self.state
            .handle_event(conn_id, crate::serialization::RecvType::Disconnected);
    }

    fn roundtrip(&mut self) {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

        let conn = self.conn.as_ref().expect("connection active");
        let queue = self.queue.as_mut().expect("event queue active");
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&self.qh, Arc::clone(&done));
        conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            queue.blocking_dispatch(&mut self.client_data).unwrap();
        }
    }

    fn roundtrip_extra(&mut self, extra: &mut ExtraTiClient) {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

        let done = Arc::new(AtomicBool::new(false));
        let _cb = extra.conn.display().sync(&extra.qh, Arc::clone(&done));
        extra.conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            extra
                .queue
                .blocking_dispatch(&mut extra.client_data)
                .unwrap();
        }
    }

    fn drain_requests(&self) -> Vec<Request> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    }
}

fn last_committed_client_surface(reqs: &[Request]) -> ClientSurface {
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    reqs.iter()
        .rev()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            }) => Some(*surface),
            _ => None,
        })
        .expect("Expected SurfaceRequestPayload::Commit.")
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_text_input_v1_enter_leave_multi_client_late_bind_double_buffer_and_done_wire() {
    use std::sync::Arc;
    use std::sync::Mutex;

    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3;

    use crate::serialization::Event;
    use crate::serialization::RecvType;
    use crate::serialization::wayland::TextInputCommitString;
    use crate::serialization::wayland::TextInputDeleteSurrounding;
    use crate::serialization::wayland::TextInputPreedit;

    let mut h = TiWireHarness::new(true);
    assert_eq!(
        h.client_data.text_input_global.map(|(_, version)| version),
        Some(1),
        "wprsd must advertise zwp_text_input_manager_v3 at version 1."
    );
    let mgr1 = h
        .client_data
        .text_input_manager
        .clone()
        .expect("Client 1 must bind zwp_text_input_manager_v3.");
    let comp1 = h.client_data.compositor.clone().unwrap();
    let wm_base1 = h.client_data.xdg_wm_base.clone().unwrap();
    let seat1 = h.client_data.seat.clone().unwrap();

    let surf1 = comp1.create_surface(&h.qh, ());
    let xdg1 = wm_base1.get_xdg_surface(&surf1, &h.qh, ());
    let _tl1 = xdg1.get_toplevel(&h.qh, ());
    let surf1_proto = surf1.id().protocol_id();
    surf1.commit();
    h.roundtrip();
    let cs1 = last_committed_client_surface(&h.drain_requests());

    let mut extra = h.add_extra_client();
    let mgr2 = extra
        .client_data
        .text_input_manager
        .clone()
        .expect("Client 2 must bind zwp_text_input_manager_v3.");
    let comp2 = extra.client_data.compositor.clone().unwrap();
    let wm_base2 = extra.client_data.xdg_wm_base.clone().unwrap();
    let seat2 = extra.client_data.seat.clone().unwrap();

    let surf2 = comp2.create_surface(&extra.qh, ());
    let xdg2 = wm_base2.get_xdg_surface(&surf2, &extra.qh, ());
    let _tl2 = xdg2.get_toplevel(&extra.qh, ());
    let surf2_proto = surf2.id().protocol_id();
    surf2.commit();
    h.roundtrip_extra(&mut extra);
    let cs2 = last_committed_client_surface(&h.drain_requests());
    assert_ne!(cs1.client, cs2.client);

    let events1_a = Arc::new(Mutex::new(Vec::new()));
    let ti1_a = mgr1.get_text_input(&seat1, &h.qh, Arc::clone(&events1_a));
    let events2 = Arc::new(Mutex::new(Vec::new()));
    let ti2 = mgr2.get_text_input(&seat2, &extra.qh, Arc::clone(&events2));
    h.roundtrip();
    h.roundtrip_extra(&mut extra);
    assert_eq!(h.state.live_text_input_count(), 2);

    // 1. Unfocused `commit()` increments per-object serial locally without
    //    emitting wire requests.
    ti1_a.enable();
    ti1_a.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Unfocused zwp_text_input_v3.commit must not emit wire requests."
    );

    // 2. Host `Enter(cs1)` sends `enter(surf1)` ONLY to Client 1; a late
    //    `get_text_input` on Client 1 immediately receives `enter(surf1)`.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Enter { surface: cs1 })),
    );
    h.roundtrip();
    h.roundtrip_extra(&mut extra);
    assert_eq!(
        *events1_a.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf1_proto)]
    );
    assert!(events2.lock().unwrap().is_empty());

    let events1_b = Arc::new(Mutex::new(Vec::new()));
    let ti1_b = mgr1.get_text_input(&seat1, &h.qh, Arc::clone(&events1_b));
    h.roundtrip();
    assert_eq!(h.state.live_text_input_count(), 3);
    assert_eq!(
        *events1_b.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf1_proto)]
    );

    // 3. Double-buffered `enable()` resets prior pending fields; subsequent
    //    setters apply atomically on `commit()` with serial = 2 (after the
    //    earlier unfocused commit #1).
    ti1_a.set_surrounding_text("stale".to_string(), 0, 5);
    ti1_a.set_cursor_rectangle(1, 2, 3, 4);
    ti1_a.enable();
    ti1_a.set_surrounding_text("café".to_string(), 5, 5);
    ti1_a.set_text_change_cause(zwp_text_input_v3::ChangeCause::Other);
    ti1_a.set_content_type(
        zwp_text_input_v3::ContentHint::Spellcheck
            | zwp_text_input_v3::ContentHint::AutoCapitalization,
        zwp_text_input_v3::ContentPurpose::Email,
    );
    ti1_a.set_cursor_rectangle(10, 20, 2, 18);
    ti1_a.commit();
    h.roundtrip();

    let id1_a = match h.drain_requests().as_slice() {
        [
            Request::TextInput(TextInputRequest::Commit {
                id,
                surface,
                commit_serial,
                action,
            }),
        ] => {
            assert_eq!(*surface, cs1);
            assert_eq!(*commit_serial, 2);
            assert_eq!(
                *action,
                TextInputCommitAction::Enable(TextInputStateUpdate {
                    surrounding_text: Some(TextInputSurroundingText {
                        text: "café".to_string(),
                        cursor: 5,
                        anchor: 5,
                    }),
                    text_change_cause: Some(TextInputChangeCause::Other),
                    content_type: Some(TextInputContentType {
                        hint: (zwp_text_input_v3::ContentHint::Spellcheck
                            | zwp_text_input_v3::ContentHint::AutoCapitalization)
                            .bits(),
                        purpose: TextInputContentPurpose::Email,
                    }),
                    cursor_rectangle: Some(Rectangle {
                        loc: (10, 20).into(),
                        size: (2, 18).into(),
                    }),
                })
            );
            *id
        },
        other => panic!("Expected Enable Commit for ti1_a, got {other:?}"),
    };

    // 4. Incremental commit without `enable()` emits `Update` (not `Enable`)
    //    with serial = 3 and ONLY the newly staged fields.
    ti1_a.set_cursor_rectangle(18, 20, 2, 18);
    ti1_a.commit();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::TextInput(TextInputRequest::Commit {
            id: id1_a,
            surface: cs1,
            commit_serial: 3,
            action: TextInputCommitAction::Update(TextInputStateUpdate {
                surrounding_text: None,
                text_change_cause: None,
                content_type: None,
                cursor_rectangle: Some(Rectangle {
                    loc: (18, 20).into(),
                    size: (2, 18).into(),
                }),
            }),
        })]
    );

    // 5. Atomic `Done` event replays `preedit_string`, `commit_string`,
    //    `delete_surrounding_text`, and `done(serial)` in exact order ONLY on
    //    `ti1_a` (not `ti1_b` or `ti2`).
    events1_a.lock().unwrap().clear();
    events1_b.lock().unwrap().clear();
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: id1_a,
            serial: 3,
            preedit: Some(TextInputPreedit {
                text: Some("漢".to_string()),
                cursor_begin: 0,
                cursor_end: 3,
            }),
            commit_string: Some(TextInputCommitString(Some("字".to_string()))),
            delete_surrounding: Some(TextInputDeleteSurrounding {
                before_length: 2,
                after_length: 1,
            }),
        }))),
    );
    h.roundtrip();
    h.roundtrip_extra(&mut extra);
    assert_eq!(
        *events1_a.lock().unwrap(),
        vec![
            WireTextInputEvent::Preedit {
                text: Some("漢".to_string()),
                cursor_begin: 0,
                cursor_end: 3,
            },
            WireTextInputEvent::CommitString(Some("字".to_string())),
            WireTextInputEvent::DeleteSurrounding {
                before: 2,
                after: 1,
            },
            WireTextInputEvent::Done(3),
        ]
    );
    assert!(events1_b.lock().unwrap().is_empty());
    assert!(events2.lock().unwrap().is_empty());

    // 6. Single-active-per-seat: enabling `ti1_b` while `ti1_a` is already
    //    enabled has no effect; after `ti1_a` disables, `ti1_b` enables cleanly
    //    and `Done` for disabled `ti1_a` is dropped.
    ti1_b.enable();
    ti1_b.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Second enable while another text-input is active on seat must be ignored."
    );

    ti1_a.disable();
    ti1_a.commit();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::TextInput(TextInputRequest::Commit {
            id: id1_a,
            surface: cs1,
            commit_serial: 4,
            action: TextInputCommitAction::Disable,
        })]
    );

    ti1_b.enable();
    ti1_b.commit();
    h.roundtrip();
    let id1_b = match h.drain_requests().as_slice() {
        [
            Request::TextInput(TextInputRequest::Commit {
                id,
                surface,
                commit_serial: 2,
                action: TextInputCommitAction::Enable(_),
            }),
        ] => {
            assert_eq!(*surface, cs1);
            assert_ne!(*id, id1_a);
            *id
        },
        other => panic!("Expected Enable Commit for ti1_b after ti1_a disabled, got {other:?}"),
    };
    events1_a.lock().unwrap().clear();
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: id1_a,
            serial: 4,
            preedit: None,
            commit_string: Some(TextInputCommitString(Some("stale".to_string()))),
            delete_surrounding: None,
        }))),
    );
    h.roundtrip();
    assert!(
        events1_a.lock().unwrap().is_empty(),
        "Done targeting disabled text-input must be dropped."
    );

    // 7. Switching focus to Client 2 (`Enter(cs2)`) sends `leave(surf1)` to
    //    BOTH Client 1 objects and `enter(surf2)` to Client 2.
    events1_a.lock().unwrap().clear();
    events1_b.lock().unwrap().clear();
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Enter { surface: cs2 })),
    );
    h.roundtrip();
    h.roundtrip_extra(&mut extra);
    assert_eq!(
        *events1_a.lock().unwrap(),
        vec![WireTextInputEvent::Leave(surf1_proto)]
    );
    assert_eq!(
        *events1_b.lock().unwrap(),
        vec![WireTextInputEvent::Leave(surf1_proto)]
    );
    assert_eq!(
        *events2.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf2_proto)]
    );

    let _ = id1_b;
    ti1_a.destroy();
    ti1_b.destroy();
    ti2.destroy();
    h.roundtrip();
    h.roundtrip_extra(&mut extra);
    assert_eq!(h.state.live_text_input_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_text_input_disconnect_destroy_and_surface_destroy_ordering_wire() {
    use std::sync::Arc;
    use std::sync::Mutex;

    use smithay_client_toolkit::reexports::client::Proxy;

    use crate::serialization::Event;
    use crate::serialization::RecvType;
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    let mut h = TiWireHarness::new(true);
    let mgr = h
        .client_data
        .text_input_manager
        .clone()
        .expect("wprsd must advertise zwp_text_input_manager_v3.");
    let comp = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    let surf = comp.create_surface(&h.qh, ());
    let xdg = wm_base.get_xdg_surface(&surf, &h.qh, ());
    let tl = xdg.get_toplevel(&h.qh, ());
    let surf_proto = surf.id().protocol_id();
    surf.commit();
    h.roundtrip();
    let cs = last_committed_client_surface(&h.drain_requests());

    let events = Arc::new(Mutex::new(Vec::new()));
    let ti = mgr.get_text_input(&seat, &h.qh, Arc::clone(&events));
    h.roundtrip();

    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Enter { surface: cs })),
    );
    h.roundtrip();
    assert_eq!(
        *events.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf_proto)]
    );

    ti.enable();
    ti.commit();
    h.roundtrip();
    let id1 = match h.drain_requests().as_slice() {
        [Request::TextInput(TextInputRequest::Commit { id, .. })] => *id,
        other => panic!("Expected Commit for ti, got {other:?}"),
    };

    // 1. `disconnect_wprsc` sends `leave`.
    events.lock().unwrap().clear();
    h.disconnect_wprsc();
    h.roundtrip();
    assert_eq!(
        *events.lock().unwrap(),
        vec![WireTextInputEvent::Leave(surf_proto)]
    );

    // 2. Reconnect, re-enter, enable, then destroy active `zwp_text_input_v3`
    //    -> emits `TextInputRequest::Deactivate { id }`.
    h.connect_wprsc();
    h.drain_requests();
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Enter { surface: cs })),
    );
    h.roundtrip();
    ti.enable();
    ti.commit();
    h.roundtrip();
    let _ = h.drain_requests();

    ti.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::TextInput(TextInputRequest::Deactivate { id: id1 })]
    );
    assert_eq!(h.state.live_text_input_count(), 0);

    // 3. Create a fresh `zwp_text_input_v3` (auto-entered on `cs`), enable it,
    //    and destroy `surf` -> sends `leave` AND emits
    //    `TextInputRequest::Deactivate` strictly BEFORE
    //    `SurfaceRequestPayload::Destroyed`.
    let events2 = Arc::new(Mutex::new(Vec::new()));
    let ti2 = mgr.get_text_input(&seat, &h.qh, Arc::clone(&events2));
    h.roundtrip();
    assert_eq!(
        *events2.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf_proto)]
    );

    ti2.enable();
    ti2.commit();
    h.roundtrip();
    let id2 = match h.drain_requests().as_slice() {
        [Request::TextInput(TextInputRequest::Commit { id, .. })] => *id,
        other => panic!("Expected Commit for ti2, got {other:?}"),
    };

    events2.lock().unwrap().clear();
    tl.destroy();
    xdg.destroy();
    surf.destroy();
    h.roundtrip();
    assert_eq!(
        *events2.lock().unwrap(),
        vec![WireTextInputEvent::Leave(surf_proto)]
    );

    let reqs = h.drain_requests();
    let deactivate_idx = reqs
        .iter()
        .position(|req| *req == Request::TextInput(TextInputRequest::Deactivate { id: id2 }))
        .expect("Focused surface destruction must emit TextInputRequest::Deactivate.");
    let surf_destroy_idx = reqs
        .iter()
        .position(|req| {
            matches!(
                req,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Destroyed,
                }) if *surface == cs
            )
        })
        .expect("Surface destruction must emit SurfaceRequestPayload::Destroyed.");
    assert!(
        deactivate_idx < surf_destroy_idx,
        "TextInputRequest::Deactivate must precede SurfaceRequestPayload::Destroyed: {reqs:?}"
    );

    ti2.destroy();
    h.roundtrip();
    assert_eq!(h.state.live_text_input_count(), 0);
}

#[test]
fn test_registry_pre_enter_enable_stash_and_v1_lifecycle() {
    let mut reg = TextInputRegistry::new();
    let c1 = ClientId(1);
    let s1 = ClientSurface {
        client: c1,
        surface: WlSurfaceId(101),
    };
    let (ti_v3, _) = reg.create(c1, "v3", true);

    // G4: `Enable + Commit` arriving while `wl_keyboard` focuses `s1` before
    // `TextInputEvent::Enter(s1)` arrives is stashed, merged with follow-up
    // pre-enter field updates, and replayed immediately on `on_host_enter(s1)`.
    reg.enable(ti_v3);
    assert!(reg.set_surrounding_text(ti_v3, "hello".to_string(), 5, 5));
    assert_eq!(reg.commit_with_kbd_focus(ti_v3, true, Some(s1)), None);
    assert!(reg.set_cursor_rectangle(ti_v3, Rectangle::new(4, 8, 2, 16)));
    assert_eq!(reg.commit_with_kbd_focus(ti_v3, true, Some(s1)), None);
    assert_eq!(reg.active_text_input(), None);

    let tr = reg.on_host_enter(s1, false);
    assert_eq!(tr.enters, vec!["v3"]);
    assert_eq!(
        tr.deferred_enable,
        Some(TextInputRequest::Commit {
            id: ti_v3,
            surface: s1,
            commit_serial: 2,
            action: TextInputCommitAction::Enable(TextInputStateUpdate {
                surrounding_text: TextInputSurroundingText::sanitize("hello".to_string(), 5, 5),
                text_change_cause: None,
                content_type: None,
                cursor_rectangle: Some(Rectangle::new(4, 8, 2, 16)),
            }),
        }),
    );
    assert_eq!(reg.active_text_input(), Some(ti_v3));

    // Disable v3 so v1 can activate on `s1`.
    reg.disable(ti_v3);
    assert!(matches!(
        reg.commit(ti_v3, true),
        Some(TextInputRequest::Commit {
            action: TextInputCommitAction::Disable,
            ..
        })
    ));

    // C5: v1 object stays unentered until `v1_activate`, echoes client-supplied
    // `commit_state(serial)`, tracks `v1_had_preedit`, and leaves cleanly.
    let ti_v1 = reg.create_v1(c1, "v1");
    assert!(reg.set_cursor_rectangle(ti_v1, Rectangle::new(1, 2, 3, 4)));
    let act = reg.v1_activate(ti_v1, s1, true);
    assert!(act.send_enter);
    assert!(matches!(
        act.request,
        Some(TextInputRequest::Commit {
            id,
            surface,
            commit_serial: 0,
            action: TextInputCommitAction::Enable(_),
        }) if id == ti_v1 && surface == s1
    ));
    let upd = reg
        .v1_commit_state(ti_v1, 42, true)
        .expect("v1 commit_state must emit Update with client serial");
    assert!(matches!(
        upd,
        TextInputRequest::Commit {
            id,
            commit_serial: 42,
            action: TextInputCommitAction::Update(_),
            ..
        } if id == ti_v1
    ));
    let done_preedit = TextInputDone {
        target_id: ti_v1,
        serial: 42,
        preedit: TextInputPreedit::sanitize(Some("漢".to_string()), 0, 3),
        commit_string: None,
        delete_surrounding: None,
    };
    assert_eq!(
        reg.on_host_done_with_v1_state(&done_preedit, false),
        Some(("v1", false))
    );
    let done_clear = TextInputDone {
        target_id: ti_v1,
        serial: 42,
        preedit: None,
        commit_string: None,
        delete_surrounding: None,
    };
    assert_eq!(
        reg.on_host_done_with_v1_state(&done_clear, false),
        Some(("v1", true))
    );
    let deact = reg.v1_deactivate(ti_v1);
    assert!(deact.send_leave);
    assert!(matches!(
        deact.request,
        Some(TextInputRequest::Commit {
            id,
            action: TextInputCommitAction::Disable,
            ..
        }) if id == ti_v1
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_keyboard_before_text_input_enter_v1_adapter_and_cap_gating_wire() {
    use std::sync::Arc;
    use std::sync::Mutex;

    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::protocols::wp::text_input::zv1::client::zwp_text_input_v1;

    use crate::serialization::Event;
    use crate::serialization::HostProtocolCaps;
    use crate::serialization::RecvType;
    use crate::serialization::wayland::KeyboardEvent;

    let mut h = TiWireHarness::new(true);
    let (v3_name, _) = h
        .client_data
        .text_input_global
        .expect("zwp_text_input_manager_v3 must be advertised initially");
    let (v1_name, _) = h
        .client_data
        .text_input_v1_global
        .expect("zwp_text_input_manager_v1 must be advertised initially");

    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();
    let mgr_v3 = h.client_data.text_input_manager.clone().unwrap();
    let mgr_v1 = h.client_data.text_input_manager_v1.clone().unwrap();

    let surf = compositor.create_surface(&h.qh, ());
    let xdg = wm_base.get_xdg_surface(&surf, &h.qh, ());
    let tl = xdg.get_toplevel(&h.qh, ());
    let surf_proto = surf.id().protocol_id();
    surf.commit();
    h.roundtrip();
    let cs = last_committed_client_surface(&h.drain_requests());

    // 1. G4 wire test: `KeyboardEvent::Enter` arrives BEFORE `TextInputEvent::Enter`;
    //    Qt6/GTK4 immediately calls `enable() + set_surrounding_text(>4000 B) + commit()`.
    //    `wprsd` stashes it and replays `Enable` with truncated UTF-8 surrounding text
    //    as soon as `TextInputEvent::Enter` catches up!
    let v3_events = Arc::new(Mutex::new(Vec::new()));
    let ti_v3 = mgr_v3.get_text_input(&seat, &h.qh, Arc::clone(&v3_events));
    h.roundtrip();

    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 1,
            surface_id: cs.surface,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    h.roundtrip();

    // 4020 bytes: strictly > `MAX_TEXT_INPUT_STRING_LEN` (4000 B) while staying
    // inside Wayland's 4096-byte wire message buffer limit.
    let overlong = format!("{}{}{}", "あ".repeat(669), "選択", "い".repeat(669));
    let sel_start = "あ".repeat(669).len() as i32;
    let sel_end = sel_start + "選択".len() as i32;
    ti_v3.enable();
    ti_v3.set_surrounding_text(overlong, sel_start, sel_end);
    ti_v3.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Pre-enter Enable must stay stashed until TextInputEvent::Enter arrives."
    );

    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Enter { surface: cs })),
    );
    h.roundtrip();
    assert_eq!(
        *v3_events.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf_proto)]
    );
    let replayed = h.drain_requests();
    match replayed.as_slice() {
        [
            Request::TextInput(TextInputRequest::Commit {
                surface,
                commit_serial: 1,
                action: TextInputCommitAction::Enable(update),
                ..
            }),
        ] => {
            assert_eq!(*surface, cs);
            let st = update
                .surrounding_text
                .as_ref()
                .expect("truncated surrounding text must be preserved");
            assert!(st.is_valid());
            assert!(st.text.len() <= MAX_TEXT_INPUT_STRING_LEN);
            assert_eq!(&st.text[st.cursor as usize..st.anchor as usize], "選択");
        },
        other => panic!("Expected replayed Enable commit on TextInputEvent::Enter, got {other:?}"),
    }

    // Disable v3 to test v1 cleanly on the same focused surface.
    ti_v3.disable();
    ti_v3.commit();
    h.roundtrip();
    let _ = h.drain_requests();

    // 2. C5 wire test: `zwp_text_input_v1` full activate -> state -> Done -> deactivate.
    let v1_events = Arc::new(Mutex::new(Vec::new()));
    let ti_v1 = mgr_v1.create_text_input(&h.qh, Arc::clone(&v1_events));
    ti_v1.activate(&seat, &surf);
    h.roundtrip();
    assert_eq!(
        *v1_events.lock().unwrap(),
        vec![WireV1TextInputEvent::Enter(surf_proto)]
    );
    let v1_id = match h.drain_requests().as_slice() {
        [
            Request::TextInput(TextInputRequest::Commit {
                id,
                surface,
                action: TextInputCommitAction::Enable(_),
                ..
            }),
        ] => {
            assert_eq!(*surface, cs);
            *id
        },
        other => panic!("Expected Enable from v1 activate, got {other:?}"),
    };

    ti_v1.set_surrounding_text("日本語abc".to_string(), 3, 9);
    ti_v1.set_content_type(
        zwp_text_input_v1::ContentHint::Multiline | zwp_text_input_v1::ContentHint::SensitiveData,
        zwp_text_input_v1::ContentPurpose::Terminal,
    );
    ti_v1.set_cursor_rectangle(10, 20, 4, 18);
    ti_v1.commit_state(77);
    h.roundtrip();
    match h.drain_requests().as_slice() {
        [
            Request::TextInput(TextInputRequest::Commit {
                id,
                commit_serial: 77,
                action: TextInputCommitAction::Update(update),
                ..
            }),
        ] => {
            assert_eq!(*id, v1_id);
            assert_eq!(
                update.surrounding_text,
                TextInputSurroundingText::sanitize("日本語abc".to_string(), 3, 9)
            );
            assert_eq!(
                update.content_type,
                Some(TextInputContentType {
                    hint: 0x280,
                    purpose: TextInputContentPurpose::Terminal,
                })
            );
            assert_eq!(update.cursor_rectangle, Some(Rectangle::new(10, 20, 4, 18)));
        },
        other => panic!("Expected Update(serial=77) from v1 commit_state, got {other:?}"),
    }

    // Host Done -> v1 preedit_cursor + preedit_string, then empty Done clears preedit,
    // then delete_surrounding + commit_string translates signed index + length.
    v1_events.lock().unwrap().clear();
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: v1_id,
            serial: 77,
            preedit: TextInputPreedit::sanitize(Some("にほん".to_string()), 3, 6),
            commit_string: None,
            delete_surrounding: None,
        }))),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: v1_id,
            serial: 77,
            preedit: None,
            commit_string: None,
            delete_surrounding: None,
        }))),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: v1_id,
            serial: 77,
            preedit: None,
            commit_string: TextInputCommitString::sanitize(Some("日本".to_string())),
            delete_surrounding: Some(TextInputDeleteSurrounding {
                before_length: 6,
                after_length: 3,
            }),
        }))),
    );
    h.roundtrip();
    assert_eq!(
        *v1_events.lock().unwrap(),
        vec![
            WireV1TextInputEvent::PreeditCursor(3),
            WireV1TextInputEvent::PreeditString {
                serial: 77,
                text: "にほん".to_string(),
                commit: String::new(),
            },
            WireV1TextInputEvent::PreeditCursor(-1),
            WireV1TextInputEvent::PreeditString {
                serial: 77,
                text: String::new(),
                commit: String::new(),
            },
            WireV1TextInputEvent::DeleteSurrounding {
                index: -6,
                length: 9,
            },
            WireV1TextInputEvent::CommitString {
                serial: 77,
                text: "日本".to_string(),
            },
        ],
    );

    v1_events.lock().unwrap().clear();
    ti_v1.deactivate(&seat);
    h.roundtrip();
    assert_eq!(
        *v1_events.lock().unwrap(),
        vec![WireV1TextInputEvent::Leave]
    );
    assert!(matches!(
        h.drain_requests().as_slice(),
        [Request::TextInput(TextInputRequest::Commit {
            id,
            action: TextInputCommitAction::Disable,
            ..
        })] if *id == v1_id
    ));

    // 3. C5 capability gating: removing `HostProtocolCaps::TEXT_INPUT_V3`
    //    withdraws BOTH `zwp_text_input_manager_v3` AND `zwp_text_input_manager_v1`,
    //    and restoring it re-advertises both.
    h.client_data.removed_globals.clear();
    h.client_data.text_input_global = None;
    h.client_data.text_input_v1_global = None;
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::HostProtocolCaps(
            HostProtocolCaps::from_bits_truncate(
                HostProtocolCaps::ALL.bits() & !HostProtocolCaps::TEXT_INPUT_V3.bits(),
            ),
        )),
    );
    h.roundtrip();
    assert!(
        h.client_data.removed_globals.contains(&v3_name),
        "Removing TEXT_INPUT_V3 must withdraw zwp_text_input_manager_v3: {:?}",
        h.client_data.removed_globals,
    );
    assert!(
        h.client_data.removed_globals.contains(&v1_name),
        "Removing TEXT_INPUT_V3 must withdraw zwp_text_input_manager_v1: {:?}",
        h.client_data.removed_globals,
    );

    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::HostProtocolCaps(HostProtocolCaps::ALL)),
    );
    h.roundtrip();
    assert!(h.client_data.text_input_global.is_some());
    assert!(h.client_data.text_input_v1_global.is_some());

    ti_v3.destroy();
    tl.destroy();
    xdg.destroy();
    surf.destroy();
    drop(ti_v1);
    h.roundtrip();
}
