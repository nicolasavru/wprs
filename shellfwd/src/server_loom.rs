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

use std::collections::VecDeque;
use std::sync::atomic::Ordering;

use loom::sync::Arc;
use loom::sync::Mutex;
use loom::sync::atomic::AtomicUsize;
use loom::thread;

use super::HANDSHAKE_MAX_BUFFER_BYTES;
use super::MAX_PENDING_HANDSHAKES;
use super::ServerConfig;
use crate::protocol::CAP_NOTIFICATIONS;
use crate::protocol::CAP_THEME;
use crate::protocol::CAP_TRAY;
use crate::protocol::Frame;
use crate::protocol::FrameDecoder;
use crate::protocol::MAGIC_HEADER;
use crate::protocol::encode_frame_vec;

fn encode_client_hello(capabilities: u32) -> Vec<u8> {
    let mut wire = Vec::from(MAGIC_HEADER.as_slice());
    wire.extend_from_slice(&encode_frame_vec(&Frame::ClientHello { capabilities }).unwrap());
    wire
}

fn encode_non_hello_frame() -> Vec<u8> {
    let mut wire = Vec::from(MAGIC_HEADER.as_slice());
    wire.extend_from_slice(&encode_frame_vec(&Frame::Ping).unwrap());
    wire
}

struct PendingSlot {
    id: u64,
    buf: Vec<u8>,
}

struct ActiveSlot {
    id: u64,
    negotiated_capabilities: u32,
}

enum ShellStepOutcome {
    InProgress,
    Rejected,
    Promoted {
        displaced: Option<u64>,
        negotiated_capabilities: u32,
    },
}

struct ShellServerState {
    config: ServerConfig,
    pending: VecDeque<PendingSlot>,
    active: Option<ActiveSlot>,
    bus_connected: bool,
    tray_connected: bool,
    closed_ids: Vec<u64>,
    evicted_pending_ids: Vec<u64>,
}

/// Models `shellfwdd`'s non-blocking `PendingHandshake` queue, bounded eviction
/// (`MAX_PENDING_HANDSHAKES`), real `MAGIC_HEADER` + `FrameDecoder` +
/// `Frame::ClientHello` capability negotiation, and `promote_pending_client`
/// displacement + bus/tray connection lockstep (`39.4.A` / `L5`).
struct ShellDisplacementModel {
    state: Mutex<ShellServerState>,
    live_active_count: AtomicUsize,
}

impl ShellDisplacementModel {
    fn new(supported_capabilities: u32) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ShellServerState {
                config: ServerConfig {
                    supported_capabilities,
                    ..ServerConfig::default()
                },
                pending: VecDeque::new(),
                active: None,
                bus_connected: false,
                tray_connected: false,
                closed_ids: Vec::new(),
                evicted_pending_ids: Vec::new(),
            }),
            live_active_count: AtomicUsize::new(0),
        })
    }

    fn accept_pending(&self, id: u64) {
        let mut s = self.state.lock().unwrap();
        if s.pending.len() >= MAX_PENDING_HANDSHAKES
            && let Some(evicted) = s.pending.pop_front()
        {
            s.evicted_pending_ids.push(evicted.id);
            s.closed_ids.push(evicted.id);
        }
        s.pending.push_back(PendingSlot {
            id,
            buf: Vec::new(),
        });
        assert!(s.pending.len() <= MAX_PENDING_HANDSHAKES);
    }

    fn feed_pending_and_step(
        &self,
        id: u64,
        chunk: &[u8],
        fail_replay_flush: bool,
    ) -> ShellStepOutcome {
        let mut s = self.state.lock().unwrap();
        let Some(pos) = s.pending.iter().position(|p| p.id == id) else {
            return ShellStepOutcome::Rejected;
        };
        s.pending[pos].buf.extend_from_slice(chunk);

        let buf = &s.pending[pos].buf;
        if buf.len() < MAGIC_HEADER.len() {
            return ShellStepOutcome::InProgress;
        }
        if &buf[..MAGIC_HEADER.len()] != MAGIC_HEADER {
            let removed = s.pending.remove(pos).unwrap();
            s.closed_ids.push(removed.id);
            return ShellStepOutcome::Rejected;
        }

        let mut decoder = FrameDecoder::with_max_buffer_bytes(HANDSHAKE_MAX_BUFFER_BYTES);
        if decoder.push_bytes(&buf[MAGIC_HEADER.len()..]).is_err() {
            let removed = s.pending.remove(pos).unwrap();
            s.closed_ids.push(removed.id);
            return ShellStepOutcome::Rejected;
        }
        match decoder.next_frame() {
            Ok(Some(Frame::ClientHello { capabilities })) => {
                let removed = s.pending.remove(pos).unwrap();
                let negotiated = capabilities & s.config.supported_capabilities;

                // Mirrors `promote_pending_client`: tear down displaced active
                // session cleanly before attaching the authenticated challenger.
                let displaced = s.active.take().map(|old| {
                    let prev = self.live_active_count.fetch_sub(1, Ordering::AcqRel);
                    assert_eq!(prev, 1, "active shellfwd count must never exceed 1");
                    s.bus_connected = false;
                    s.tray_connected = false;
                    s.closed_ids.push(old.id);
                    old.id
                });

                s.bus_connected = true;
                s.tray_connected = (negotiated & CAP_TRAY) != 0;

                if fail_replay_flush {
                    s.bus_connected = false;
                    s.tray_connected = false;
                    s.closed_ids.push(removed.id);
                    return ShellStepOutcome::Rejected;
                }

                let prev = self.live_active_count.fetch_add(1, Ordering::AcqRel);
                assert_eq!(
                    prev, 0,
                    "double-active shellfwd session detected during promotion"
                );
                s.active = Some(ActiveSlot {
                    id: removed.id,
                    negotiated_capabilities: negotiated,
                });
                ShellStepOutcome::Promoted {
                    displaced,
                    negotiated_capabilities: negotiated,
                }
            },
            Ok(Some(_)) | Err(_) => {
                let removed = s.pending.remove(pos).unwrap();
                s.closed_ids.push(removed.id);
                ShellStepOutcome::Rejected
            },
            Ok(None) => ShellStepOutcome::InProgress,
        }
    }

    fn disconnect_active(&self, expected_id: u64) {
        let mut s = self.state.lock().unwrap();
        if s.active.as_ref().is_some_and(|a| a.id == expected_id) {
            let old = s.active.take().unwrap();
            let prev = self.live_active_count.fetch_sub(1, Ordering::AcqRel);
            assert_eq!(prev, 1);
            s.bus_connected = false;
            s.tray_connected = false;
            s.closed_ids.push(old.id);
        }
    }

    fn assert_bus_lockstep(&self) {
        let s = self.state.lock().unwrap();
        match &s.active {
            Some(active) => {
                assert!(s.bus_connected, "bus must be connected while client active");
                assert_eq!(
                    s.tray_connected,
                    (active.negotiated_capabilities & CAP_TRAY) != 0,
                    "tray connection state must match active negotiated CAP_TRAY"
                );
                assert_eq!(self.live_active_count.load(Ordering::Acquire), 1);
            },
            None => {
                assert!(
                    !s.bus_connected,
                    "bus must be detached when no client active"
                );
                assert!(
                    !s.tray_connected,
                    "tray must be detached when no client active"
                );
                assert_eq!(self.live_active_count.load(Ordering::Acquire), 0);
            },
        }
    }
}

#[test]
fn loom_shellfwd_stalled_and_rejected_pending_never_displace_active_client() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let model = ShellDisplacementModel::new(CAP_NOTIFICATIONS | CAP_TRAY | CAP_THEME);
        model.accept_pending(1);
        assert!(matches!(
            model.feed_pending_and_step(
                1,
                &encode_client_hello(CAP_NOTIFICATIONS | CAP_TRAY),
                false,
            ),
            ShellStepOutcome::Promoted {
                displaced: None,
                ..
            }
        ));

        let m1 = Arc::clone(&model);
        let t1 = thread::spawn(move || {
            m1.accept_pending(2);
            assert!(matches!(
                m1.feed_pending_and_step(2, &MAGIC_HEADER[..4], false),
                ShellStepOutcome::InProgress
            ));
        });

        let m2 = Arc::clone(&model);
        let t2 = thread::spawn(move || {
            m2.accept_pending(3);
            assert!(matches!(
                m2.feed_pending_and_step(3, &encode_non_hello_frame(), false),
                ShellStepOutcome::Rejected
            ));
            m2.accept_pending(4);
            assert!(matches!(
                m2.feed_pending_and_step(4, b"BADMAGIC\x00", false),
                ShellStepOutcome::Rejected
            ));
        });

        t1.join().unwrap();
        t2.join().unwrap();

        model.assert_bus_lockstep();
        let s = model.state.lock().unwrap();
        assert_eq!(s.active.as_ref().map(|a| a.id), Some(1));
        assert!(s.bus_connected && s.tray_connected);
        assert_eq!(s.pending.len(), 1);
        assert!(s.closed_ids.contains(&3) && s.closed_ids.contains(&4));
        assert!(!s.closed_ids.contains(&1));
    });
}

#[test]
fn loom_shellfwd_pending_overflow_evicts_oldest_pending_never_active() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let model = ShellDisplacementModel::new(CAP_NOTIFICATIONS | CAP_TRAY);
        model.accept_pending(1);
        assert!(matches!(
            model.feed_pending_and_step(1, &encode_client_hello(CAP_NOTIFICATIONS), false),
            ShellStepOutcome::Promoted { .. }
        ));

        let m1 = Arc::clone(&model);
        let t1 = thread::spawn(move || {
            for id in 10..15 {
                m1.accept_pending(id);
            }
        });

        let m2 = Arc::clone(&model);
        let t2 = thread::spawn(move || {
            for id in 20..25 {
                m2.accept_pending(id);
            }
        });

        t1.join().unwrap();
        t2.join().unwrap();

        model.assert_bus_lockstep();
        {
            let s = model.state.lock().unwrap();
            assert_eq!(s.active.as_ref().map(|a| a.id), Some(1));
            assert_eq!(s.pending.len(), MAX_PENDING_HANDSHAKES);
            assert_eq!(s.evicted_pending_ids.len(), 10 - MAX_PENDING_HANDSHAKES);
        }

        // Valid replacement still promotes cleanly after stalled flood.
        model.accept_pending(99);
        assert!(matches!(
            model.feed_pending_and_step(
                99,
                &encode_client_hello(CAP_NOTIFICATIONS | CAP_TRAY),
                false,
            ),
            ShellStepOutcome::Promoted {
                displaced: Some(1),
                negotiated_capabilities,
            } if negotiated_capabilities == (CAP_NOTIFICATIONS | CAP_TRAY)
        ));
        model.assert_bus_lockstep();
    });
}

#[test]
fn loom_shellfwd_two_concurrent_valid_handshakes_resolve_to_single_active_and_bus_lockstep() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let model = ShellDisplacementModel::new(CAP_NOTIFICATIONS | CAP_TRAY | CAP_THEME);
        model.accept_pending(1);
        assert!(matches!(
            model.feed_pending_and_step(1, &encode_client_hello(CAP_NOTIFICATIONS), false),
            ShellStepOutcome::Promoted { .. }
        ));

        let hello_b = encode_client_hello(CAP_NOTIFICATIONS | CAP_TRAY);
        let hello_c = encode_client_hello(CAP_NOTIFICATIONS | CAP_THEME);

        let mb = Arc::clone(&model);
        let tb = thread::spawn(move || {
            mb.accept_pending(2);
            assert!(matches!(
                mb.feed_pending_and_step(2, &hello_b[..MAGIC_HEADER.len()], false),
                ShellStepOutcome::InProgress
            ));
            assert!(matches!(
                mb.feed_pending_and_step(2, &hello_b[MAGIC_HEADER.len()..], false),
                ShellStepOutcome::Promoted { .. }
            ));
        });

        let mc = Arc::clone(&model);
        let tc = thread::spawn(move || {
            mc.accept_pending(3);
            assert!(matches!(
                mc.feed_pending_and_step(3, &hello_c, false),
                ShellStepOutcome::Promoted { .. }
            ));
        });

        tb.join().unwrap();
        tc.join().unwrap();

        model.assert_bus_lockstep();
        let winner_id = {
            let s = model.state.lock().unwrap();
            let active = s.active.as_ref().expect("one valid client must survive");
            assert!(active.id == 2 || active.id == 3);
            let loser_id = if active.id == 2 { 3 } else { 2 };
            assert!(
                s.closed_ids.contains(&1) && s.closed_ids.contains(&loser_id),
                "initial client 1 and displaced challenger {loser_id} must both be closed"
            );
            assert!(s.pending.is_empty());
            active.id
        };

        model.disconnect_active(winner_id);
        model.assert_bus_lockstep();
        assert_eq!(model.state.lock().unwrap().closed_ids.len(), 3);
    });
}
