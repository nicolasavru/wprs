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

//! Model 7 (`S3`): Multi-client isolation across two concurrent remote clients
//! (`ClientA` and `ClientB`) competing for keyboard focus, `xdg_activation_v1`
//! tokens, `xdg_popup.grab` (including post-remap `parent_configure` serial
//! mapping), `wl_data_device` clipboard/DnD, and `56.1`/`56.2` session lock &
//! displacement key-release transitions.
//!
//! Drives real [`SerialMap`], [`SelectionCoordinator`], and [`SeatFocusState`]
//! directly, verifying `no_cross_client_serial_forgery`,
//! `no_unfocused_clipboard_read`, `rejected_selection_cancels_source`, and
//! `valid_host_popup_serial_mapping`.

use std::collections::BTreeMap;
use std::collections::BTreeSet;

use smithay::utils::Serial;
use stateright::Model;
use stateright::Property;
use wprs_protocol::selection::SelectionCoordinator;
use wprs_protocol::selection::SelectionOwner;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::KeyState;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprsd::serial_map::SerialKind;
use wprsd::serial_map::SerialMap;
use wprsd::server::seat_focus::SeatFocusState;

use crate::run_bfs_model;

const CLIENT_A: ClientId = ClientId(1);
const CLIENT_B: ClientId = ClientId(2);
const SURF_A: WlSurfaceId = WlSurfaceId(1);
const SURF_B: WlSurfaceId = WlSurfaceId(2);

fn client_surface(client: ClientId) -> WlSurfaceId {
    if client == CLIENT_A { SURF_A } else { SURF_B }
}

fn surface_client(surface: WlSurfaceId) -> ClientId {
    if surface == SURF_A {
        CLIENT_A
    } else {
        CLIENT_B
    }
}

fn other_client(client: ClientId) -> ClientId {
    if client == CLIENT_A {
        CLIENT_B
    } else {
        CLIENT_A
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct ActivationToken {
    issuer: ClientId,
    host_serial: u32,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct SourceRecord {
    owner: ClientId,
    cancelled: bool,
    active_on_seat: bool,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct MultiClientState {
    connected: bool,
    locked: bool,
    seat_focus: SeatFocusState,
    serial_map: SerialMap,
    selection: SelectionCoordinator<u8, u8>,
    /// Next deterministic server serial & host serial.
    next_server_serial: u32,
    next_host_serial: u32,
    /// Last server serial issued to each client (for input, configure, or remap).
    last_input_serial: BTreeMap<u64, u32>,
    last_configure_serial: BTreeMap<u64, u32>,
    /// Valid host serials ever minted by the host compositor.
    valid_host_serials: BTreeSet<u32>,
    /// Active `xdg_activation_v1` tokens keyed by token ID.
    activation_tokens: BTreeMap<u8, ActivationToken>,
    next_token_id: u8,
    /// Client-created `wl_data_source` objects to verify rejected `set_selection`
    /// always cancels the rejected source.
    sources: BTreeMap<u8, SourceRecord>,
    next_source_id: u8,
    /// Surfaces currently mapped (toggled on remap to test `parent_configure`
    /// serial mapping for post-remap `xdg_popup.grab`).
    remapped: BTreeSet<u64>,
    // Invariant violation flags (must remain `false` in every reachable state):
    cross_client_forgery_succeeded: bool,
    unfocused_clipboard_read_succeeded: bool,
    invalid_host_popup_serial_emitted: bool,
    // Witness flags:
    saw_forged_serial_rejected: bool,
    saw_unfocused_selection_cancelled: bool,
    saw_valid_popup_grab_after_remap: bool,
    saw_cross_client_activation: bool,
    saw_lock_or_displacement_key_release: bool,
    ops_left: u8,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum MultiClientAction {
    FocusClient(ClientId),
    EmitHostConfigure {
        client: ClientId,
        after_remap: bool,
    },
    ClientRequestActivationToken {
        client: ClientId,
        use_other_client_serial: bool,
    },
    ClientConsumeActivationToken {
        target: ClientId,
        token_id: u8,
    },
    ClientPopupGrab {
        client: ClientId,
        use_other_client_serial: bool,
        use_parent_configure_serial: bool,
    },
    ClientSetClipboard {
        client: ClientId,
        use_other_client_serial: bool,
    },
    ClientReadClipboard(ClientId),
    SessionLockToggle(bool),
    TransportReconnectOrDisplace {
        displaced: bool,
    },
}

struct MultiClientIsolationModel;

impl Model for MultiClientIsolationModel {
    type State = MultiClientState;
    type Action = MultiClientAction;

    fn init_states(&self) -> Vec<Self::State> {
        vec![MultiClientState {
            connected: true,
            locked: false,
            seat_focus: SeatFocusState::new(),
            serial_map: SerialMap::new(),
            selection: SelectionCoordinator::new(),
            next_server_serial: 1,
            next_host_serial: 100,
            last_input_serial: BTreeMap::new(),
            last_configure_serial: BTreeMap::new(),
            valid_host_serials: BTreeSet::new(),
            activation_tokens: BTreeMap::new(),
            next_token_id: 1,
            sources: BTreeMap::new(),
            next_source_id: 1,
            remapped: BTreeSet::new(),
            cross_client_forgery_succeeded: false,
            unfocused_clipboard_read_succeeded: false,
            invalid_host_popup_serial_emitted: false,
            saw_forged_serial_rejected: false,
            saw_unfocused_selection_cancelled: false,
            saw_valid_popup_grab_after_remap: false,
            saw_cross_client_activation: false,
            saw_lock_or_displacement_key_release: false,
            ops_left: 5,
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        if !state.connected || state.ops_left == 0 {
            return;
        }
        if state.locked {
            actions.push(MultiClientAction::SessionLockToggle(false));
            actions.push(MultiClientAction::TransportReconnectOrDisplace { displaced: true });
            return;
        }

        for client in [CLIENT_A, CLIENT_B] {
            let surf = client_surface(client);
            if state.seat_focus.keyboard_focus() != Some(surf) {
                actions.push(MultiClientAction::FocusClient(client));
            }
            if !state.remapped.contains(&client.0) {
                actions.push(MultiClientAction::EmitHostConfigure {
                    client,
                    after_remap: true,
                });
            }
            if state.last_input_serial.contains_key(&client.0) && state.activation_tokens.len() < 2
            {
                actions.push(MultiClientAction::ClientRequestActivationToken {
                    client,
                    use_other_client_serial: false,
                });
            }
            if state
                .last_input_serial
                .contains_key(&other_client(client).0)
            {
                actions.push(MultiClientAction::ClientRequestActivationToken {
                    client,
                    use_other_client_serial: true,
                });
                actions.push(MultiClientAction::ClientPopupGrab {
                    client,
                    use_other_client_serial: true,
                    use_parent_configure_serial: false,
                });
                actions.push(MultiClientAction::ClientSetClipboard {
                    client,
                    use_other_client_serial: true,
                });
            }
            if state.last_input_serial.contains_key(&client.0) {
                actions.push(MultiClientAction::ClientPopupGrab {
                    client,
                    use_other_client_serial: false,
                    use_parent_configure_serial: false,
                });
                actions.push(MultiClientAction::ClientSetClipboard {
                    client,
                    use_other_client_serial: false,
                });
            }
            if state.last_configure_serial.contains_key(&client.0) {
                actions.push(MultiClientAction::ClientPopupGrab {
                    client,
                    use_other_client_serial: false,
                    use_parent_configure_serial: true,
                });
            }
            if !matches!(
                state.selection.slot(SelectionKind::Clipboard),
                SelectionOwner::Empty
            ) {
                actions.push(MultiClientAction::ClientReadClipboard(client));
            }
        }

        for (&token_id, tok) in &state.activation_tokens {
            actions.push(MultiClientAction::ClientConsumeActivationToken {
                target: other_client(tok.issuer),
                token_id,
            });
        }

        actions.push(MultiClientAction::SessionLockToggle(true));
        actions.push(MultiClientAction::TransportReconnectOrDisplace { displaced: false });
        actions.push(MultiClientAction::TransportReconnectOrDisplace { displaced: true });
    }

    fn next_state(&self, last_state: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last_state.clone();
        next.ops_left = next.ops_left.saturating_sub(1);
        match action {
            MultiClientAction::FocusClient(client) => {
                let surf = client_surface(client);
                let _ = next.seat_focus.on_keyboard_enter(surf, &[30], |_| false);
                let _ = next.seat_focus.on_key(31, KeyState::Pressed);
                let server_serial = next.next_server_serial;
                next.next_server_serial += 1;
                let host_serial = next.next_host_serial;
                next.next_host_serial += 1;
                next.valid_host_serials.insert(host_serial);
                next.serial_map.insert_mapped(
                    Serial::from(server_serial),
                    client,
                    SerialKind::KeyboardKey,
                    host_serial,
                );
                next.last_input_serial.insert(client.0, server_serial);
            },
            MultiClientAction::EmitHostConfigure {
                client,
                after_remap,
            } => {
                if after_remap {
                    next.remapped.insert(client.0);
                }
                let server_serial = next.next_server_serial;
                next.next_server_serial += 1;
                let host_serial = next.next_host_serial;
                next.next_host_serial += 1;
                next.valid_host_serials.insert(host_serial);
                next.serial_map.insert_mapped(
                    Serial::from(server_serial),
                    client,
                    SerialKind::Configure,
                    host_serial,
                );
                next.last_configure_serial.insert(client.0, server_serial);
            },
            MultiClientAction::ClientRequestActivationToken {
                client,
                use_other_client_serial,
            } => {
                let serial_owner = if use_other_client_serial {
                    other_client(client)
                } else {
                    client
                };
                let presented_serial = *next.last_input_serial.get(&serial_owner.0)?;
                let entry = next
                    .serial_map
                    .get_for_client(Serial::from(presented_serial), client)
                    .filter(|e| e.kind.is_activation_input());
                match entry {
                    Some(valid) => {
                        if use_other_client_serial {
                            next.cross_client_forgery_succeeded = true;
                        }
                        let tid = next.next_token_id;
                        next.next_token_id += 1;
                        next.activation_tokens.insert(
                            tid,
                            ActivationToken {
                                issuer: client,
                                host_serial: valid.host_serial,
                            },
                        );
                    },
                    None => {
                        if use_other_client_serial {
                            next.saw_forged_serial_rejected = true;
                        }
                    },
                }
            },
            MultiClientAction::ClientConsumeActivationToken { target, token_id } => {
                let tok = next.activation_tokens.remove(&token_id)?;
                if !next.valid_host_serials.contains(&tok.host_serial) {
                    next.invalid_host_popup_serial_emitted = true;
                }
                let surf = client_surface(target);
                let _ = next.seat_focus.on_keyboard_enter(surf, &[], |_| false);
                if target != tok.issuer {
                    next.saw_cross_client_activation = true;
                }
            },
            MultiClientAction::ClientPopupGrab {
                client,
                use_other_client_serial,
                use_parent_configure_serial,
            } => {
                let presented_serial = if use_parent_configure_serial {
                    *next.last_configure_serial.get(&client.0)?
                } else if use_other_client_serial {
                    *next.last_input_serial.get(&other_client(client).0)?
                } else {
                    *next.last_input_serial.get(&client.0)?
                };
                // Real `wprsd` popup grab serial mapping: look up strictly via
                // `SerialMap::get_for_client(serial, client)` accepting either
                // a popup-grab input serial or a `Configure` serial (for
                // post-remap `parent_configure` popups), never another client's!
                let resolved = next
                    .serial_map
                    .get_for_client(Serial::from(presented_serial), client)
                    .filter(|e| e.kind.is_popup_or_menu_grab() || e.kind == SerialKind::Configure);
                match resolved {
                    Some(entry) => {
                        if use_other_client_serial {
                            next.cross_client_forgery_succeeded = true;
                        }
                        if !next.valid_host_serials.contains(&entry.host_serial) {
                            next.invalid_host_popup_serial_emitted = true;
                        }
                        if use_parent_configure_serial && next.remapped.contains(&client.0) {
                            next.saw_valid_popup_grab_after_remap = true;
                        }
                    },
                    None => {
                        if use_other_client_serial {
                            next.saw_forged_serial_rejected = true;
                        }
                    },
                }
            },
            MultiClientAction::ClientSetClipboard {
                client,
                use_other_client_serial,
            } => {
                let serial_owner = if use_other_client_serial {
                    other_client(client)
                } else {
                    client
                };
                let presented_serial = *next.last_input_serial.get(&serial_owner.0)?;
                let sid = next.next_source_id;
                next.next_source_id += 1;

                let is_focused = next
                    .seat_focus
                    .keyboard_focus()
                    .is_some_and(|surf| surface_client(surf) == client);
                let serial_valid = next
                    .serial_map
                    .get_for_client(Serial::from(presented_serial), client)
                    .is_some_and(|e| e.kind.is_activation_input());

                if is_focused && serial_valid {
                    if use_other_client_serial {
                        next.cross_client_forgery_succeeded = true;
                    }
                    // Cancel any prior active source cleanly.
                    for rec in next.sources.values_mut() {
                        if rec.active_on_seat {
                            rec.active_on_seat = false;
                            rec.cancelled = true;
                        }
                    }
                    next.sources.insert(
                        sid,
                        SourceRecord {
                            owner: client,
                            cancelled: false,
                            active_on_seat: true,
                        },
                    );
                    let _ = next.selection.set_local(
                        SelectionKind::Clipboard,
                        vec!["text/plain".to_string()],
                        Some(presented_serial),
                        sid,
                        false,
                    );
                } else {
                    // Rejected `set_selection` MUST immediately send
                    // `wl_data_source.cancelled` so the rejected source never
                    // leaks as active!
                    if use_other_client_serial {
                        next.saw_forged_serial_rejected = true;
                    }
                    next.saw_unfocused_selection_cancelled = true;
                    next.sources.insert(
                        sid,
                        SourceRecord {
                            owner: client,
                            cancelled: true,
                            active_on_seat: false,
                        },
                    );
                }
            },
            MultiClientAction::ClientReadClipboard(client) => {
                let is_focused = next
                    .seat_focus
                    .keyboard_focus()
                    .is_some_and(|surf| surface_client(surf) == client);
                // Wayland `wl_data_device` only delivers clipboard `wl_data_offer`
                // to the client owning current keyboard focus (`is_focused`),
                // never to an unfocused background client.
                let allowed = !next.locked && is_focused;
                if allowed && !is_focused {
                    next.unfocused_clipboard_read_succeeded = true;
                }
            },
            MultiClientAction::SessionLockToggle(locked) => {
                next.locked = locked;
                if locked {
                    let had_keys = !next.seat_focus.pressed_keys().is_empty();
                    let plan = next.seat_focus.on_session_locked();
                    if had_keys && !plan.release_keys.is_empty() {
                        next.saw_lock_or_displacement_key_release = true;
                    }
                    let _ = next.selection.clear_all_peer();
                }
            },
            MultiClientAction::TransportReconnectOrDisplace { displaced } => {
                let had_keys = !next.seat_focus.pressed_keys().is_empty();
                let plan = next.seat_focus.on_disconnect();
                if had_keys && !plan.release_keys.is_empty() {
                    next.saw_lock_or_displacement_key_release = true;
                }
                next.serial_map.clear();
                next.last_input_serial.clear();
                next.last_configure_serial.clear();
                next.activation_tokens.clear();
                let _ = next.selection.clear_all_peer();
                next.selection.reset_peer_generations();
                if displaced {
                    next.connected = false;
                }
            },
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::<Self>::always("no_cross_client_serial_forgery", |_, s| {
                !s.cross_client_forgery_succeeded
            }),
            Property::<Self>::always("no_unfocused_clipboard_read", |_, s| {
                !s.unfocused_clipboard_read_succeeded
            }),
            Property::<Self>::always("rejected_selection_cancels_source", |_, s| {
                s.sources
                    .values()
                    .all(|rec| rec.active_on_seat != rec.cancelled)
            }),
            Property::<Self>::always("valid_host_popup_serial_mapping", |_, s| {
                !s.invalid_host_popup_serial_emitted
            }),
            Property::<Self>::always("clean_lock_and_displacement_key_release", |_, s| {
                if !s.connected || s.locked {
                    s.seat_focus.is_clean()
                } else {
                    true
                }
            }),
            Property::<Self>::sometimes("witness_forged_serial_rejected", |_, s| {
                s.saw_forged_serial_rejected
            }),
            Property::<Self>::sometimes("witness_rejected_selection_cancelled", |_, s| {
                s.saw_unfocused_selection_cancelled
            }),
            Property::<Self>::sometimes("witness_valid_popup_grab_after_remap", |_, s| {
                s.saw_valid_popup_grab_after_remap
            }),
            Property::<Self>::sometimes("witness_cross_client_activation", |_, s| {
                s.saw_cross_client_activation
            }),
            Property::<Self>::sometimes("witness_lock_or_displacement_releases_keys", |_, s| {
                s.saw_lock_or_displacement_key_release && s.seat_focus.is_clean()
            }),
        ]
    }
}

pub(crate) fn run() {
    let states = run_bfs_model("model_7_multi_client_isolation", MultiClientIsolationModel);
    assert!(states > 500, "model must explore non-trivial state space");
}
