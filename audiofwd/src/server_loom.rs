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

use super::MAX_PENDING_CLIENTS;
use super::NegotiatedSession;
use super::ServerConfig;
use super::negotiate_session_params;
use crate::protocol::Frame;
use crate::protocol::FrameDecoder;
use crate::protocol::FrameDuration;
use crate::protocol::HELLO_FLAG_FRAME_10MS;
use crate::protocol::HELLO_FLAG_MIC_ENABLED;
use crate::protocol::MAGIC_HEADER;
use crate::protocol::encode_frame_vec;

fn encode_valid_hello(bitrate: Option<u16>, dtx: Option<bool>, flags: u16) -> Vec<u8> {
    let mut wire = Vec::from(MAGIC_HEADER.as_slice());
    let frame = encode_frame_vec(&Frame::ClientHello {
        requested_bitrate_kbps: bitrate,
        requested_dtx: dtx,
        flags,
    })
    .unwrap();
    wire.extend_from_slice(&frame);
    wire
}

struct PendingSlot {
    id: u64,
    buf: Vec<u8>,
}

struct ActiveSlot {
    id: u64,
    negotiated: NegotiatedSession,
}

enum SlotStepOutcome {
    Pending,
    Rejected,
    Promoted {
        displaced: Option<u64>,
        negotiated: NegotiatedSession,
    },
}

struct ServerSlotState {
    config: ServerConfig,
    pending: VecDeque<PendingSlot>,
    active: Option<ActiveSlot>,
    closed_ids: Vec<u64>,
    evicted_pending_ids: Vec<u64>,
    mic_shutdowns: usize,
}

/// Models `audiofwdd`'s bounded `PendingClient` table and single-active
/// `ActiveSession` displacement state machine (`35.5.A` / `L5`) using real
/// `MAGIC_HEADER` + `FrameDecoder` + `negotiate_session_params` validation.
struct AudioDisplacementModel {
    state: Mutex<ServerSlotState>,
    live_active_count: AtomicUsize,
}

impl AudioDisplacementModel {
    fn new(config: ServerConfig) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ServerSlotState {
                config,
                pending: VecDeque::new(),
                active: None,
                closed_ids: Vec::new(),
                evicted_pending_ids: Vec::new(),
                mic_shutdowns: 0,
            }),
            live_active_count: AtomicUsize::new(0),
        })
    }

    fn accept_pending(&self, id: u64) {
        let mut s = self.state.lock().unwrap();
        if s.pending.len() >= MAX_PENDING_CLIENTS
            && let Some(evicted) = s.pending.pop_front()
        {
            s.evicted_pending_ids.push(evicted.id);
            s.closed_ids.push(evicted.id);
        }
        s.pending.push_back(PendingSlot {
            id,
            buf: Vec::new(),
        });
        assert!(s.pending.len() <= MAX_PENDING_CLIENTS);
    }

    fn feed_pending_and_step(&self, id: u64, chunk: &[u8]) -> SlotStepOutcome {
        let mut s = self.state.lock().unwrap();
        let Some(pos) = s.pending.iter().position(|p| p.id == id) else {
            return SlotStepOutcome::Rejected;
        };
        s.pending[pos].buf.extend_from_slice(chunk);

        let buf = &s.pending[pos].buf;
        if buf.len() < MAGIC_HEADER.len() {
            return SlotStepOutcome::Pending;
        }
        if &buf[..MAGIC_HEADER.len()] != MAGIC_HEADER {
            let removed = s.pending.remove(pos).unwrap();
            s.closed_ids.push(removed.id);
            return SlotStepOutcome::Rejected;
        }

        let mut decoder = FrameDecoder::new();
        if decoder.push_bytes(&buf[MAGIC_HEADER.len()..]).is_err() {
            let removed = s.pending.remove(pos).unwrap();
            s.closed_ids.push(removed.id);
            return SlotStepOutcome::Rejected;
        }
        match decoder.next_frame() {
            Ok(Some(Frame::ClientHello {
                requested_bitrate_kbps,
                requested_dtx,
                flags,
            })) => match negotiate_session_params(
                &s.config,
                requested_bitrate_kbps,
                requested_dtx,
                flags,
            ) {
                Ok(negotiated) => {
                    let removed = s.pending.remove(pos).unwrap();
                    let displaced = s.active.take().map(|old| {
                        let prev = self.live_active_count.fetch_sub(1, Ordering::AcqRel);
                        assert_eq!(prev, 1, "active session count must never exceed 1");
                        if old.negotiated.mic_enabled {
                            s.mic_shutdowns += 1;
                        }
                        s.closed_ids.push(old.id);
                        old.id
                    });
                    let prev = self.live_active_count.fetch_add(1, Ordering::AcqRel);
                    assert_eq!(
                        prev, 0,
                        "double-active audio session detected during displacement"
                    );
                    s.active = Some(ActiveSlot {
                        id: removed.id,
                        negotiated,
                    });
                    SlotStepOutcome::Promoted {
                        displaced,
                        negotiated,
                    }
                },
                Err(_) => {
                    let removed = s.pending.remove(pos).unwrap();
                    s.closed_ids.push(removed.id);
                    SlotStepOutcome::Rejected
                },
            },
            Ok(Some(_)) | Err(_) => {
                let removed = s.pending.remove(pos).unwrap();
                s.closed_ids.push(removed.id);
                SlotStepOutcome::Rejected
            },
            Ok(None) => SlotStepOutcome::Pending,
        }
    }

    fn disconnect_active(&self, expected_id: u64) {
        let mut s = self.state.lock().unwrap();
        if s.active.as_ref().is_some_and(|a| a.id == expected_id) {
            let old = s.active.take().unwrap();
            let prev = self.live_active_count.fetch_sub(1, Ordering::AcqRel);
            assert_eq!(prev, 1);
            if old.negotiated.mic_enabled {
                s.mic_shutdowns += 1;
            }
            s.closed_ids.push(old.id);
        }
    }
}

#[test]
fn loom_audiofwd_stalled_and_invalid_pending_never_displace_active_session() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let model = AudioDisplacementModel::new(ServerConfig::default());
        model.accept_pending(1);
        assert!(matches!(
            model.feed_pending_and_step(1, &encode_valid_hello(Some(96), Some(true), 0)),
            SlotStepOutcome::Promoted {
                displaced: None,
                ..
            }
        ));

        // Thread 1: stalled client sending only partial magic bytes.
        let m1 = Arc::clone(&model);
        let t1 = thread::spawn(move || {
            m1.accept_pending(2);
            assert!(matches!(
                m1.feed_pending_and_step(2, &MAGIC_HEADER[..4]),
                SlotStepOutcome::Pending
            ));
        });

        // Thread 2: malformed client sending a non-ClientHello frame (`Ping`)
        // plus a bad-magic probe and out-of-range negotiated bitrate.
        let m2 = Arc::clone(&model);
        let t2 = thread::spawn(move || {
            m2.accept_pending(3);
            let mut non_hello = Vec::from(MAGIC_HEADER.as_slice());
            non_hello.extend_from_slice(&encode_frame_vec(&Frame::Ping).unwrap());
            assert!(matches!(
                m2.feed_pending_and_step(3, &non_hello),
                SlotStepOutcome::Rejected
            ));
            m2.accept_pending(4);
            assert!(matches!(
                m2.feed_pending_and_step(4, b"NOTAUDIO\x00"),
                SlotStepOutcome::Rejected
            ));
            assert!(negotiate_session_params(&ServerConfig::default(), Some(4), None, 0).is_err());
        });

        t1.join().unwrap();
        t2.join().unwrap();

        assert_eq!(model.live_active_count.load(Ordering::Acquire), 1);
        let s = model.state.lock().unwrap();
        assert_eq!(
            s.active.as_ref().map(|a| a.id),
            Some(1),
            "unauthenticated or rejected pending clients must never displace active session"
        );
        assert_eq!(s.pending.len(), 1);
        assert!(s.closed_ids.contains(&3) && s.closed_ids.contains(&4));
        assert!(!s.closed_ids.contains(&1));
    });
}

#[test]
fn loom_audiofwd_pending_burst_evicts_oldest_pending_never_active() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let model = AudioDisplacementModel::new(ServerConfig::default());
        model.accept_pending(1);
        assert!(matches!(
            model.feed_pending_and_step(1, &encode_valid_hello(None, None, 0)),
            SlotStepOutcome::Promoted { .. }
        ));

        let m1 = Arc::clone(&model);
        let t1 = thread::spawn(move || {
            for id in 10..13 {
                m1.accept_pending(id);
                let _ = m1.feed_pending_and_step(id, &MAGIC_HEADER[..3]);
            }
        });

        let m2 = Arc::clone(&model);
        let t2 = thread::spawn(move || {
            for id in 20..23 {
                m2.accept_pending(id);
            }
        });

        t1.join().unwrap();
        t2.join().unwrap();

        {
            let s = model.state.lock().unwrap();
            assert_eq!(s.active.as_ref().map(|a| a.id), Some(1));
            assert_eq!(s.pending.len(), MAX_PENDING_CLIENTS);
            assert_eq!(s.evicted_pending_ids.len(), 6 - MAX_PENDING_CLIENTS);
            assert!(!s.closed_ids.contains(&1));
        }

        // Legitimate replacement client still completes handshake after burst.
        model.accept_pending(99);
        assert!(matches!(
            model.feed_pending_and_step(
                99,
                &encode_valid_hello(Some(64), Some(false), HELLO_FLAG_FRAME_10MS),
            ),
            SlotStepOutcome::Promoted {
                displaced: Some(1),
                negotiated,
            } if negotiated.frame_duration == FrameDuration::Ms10
        ));
        assert_eq!(model.live_active_count.load(Ordering::Acquire), 1);
    });
}

#[test]
fn loom_audiofwd_two_concurrent_valid_handshakes_resolve_to_single_active() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let model = AudioDisplacementModel::new(ServerConfig::default());
        model.accept_pending(1);
        assert!(matches!(
            model.feed_pending_and_step(1, &encode_valid_hello(None, None, HELLO_FLAG_MIC_ENABLED)),
            SlotStepOutcome::Promoted { .. }
        ));

        let hello_b = encode_valid_hello(Some(96), Some(true), HELLO_FLAG_FRAME_10MS);
        let hello_c = encode_valid_hello(Some(128), Some(false), HELLO_FLAG_MIC_ENABLED);

        let mb = Arc::clone(&model);
        let tb = thread::spawn(move || {
            mb.accept_pending(2);
            assert!(matches!(
                mb.feed_pending_and_step(2, &hello_b[..MAGIC_HEADER.len()]),
                SlotStepOutcome::Pending
            ));
            assert!(matches!(
                mb.feed_pending_and_step(2, &hello_b[MAGIC_HEADER.len()..]),
                SlotStepOutcome::Promoted { .. }
            ));
        });

        let mc = Arc::clone(&model);
        let tc = thread::spawn(move || {
            mc.accept_pending(3);
            assert!(matches!(
                mc.feed_pending_and_step(3, &hello_c),
                SlotStepOutcome::Promoted { .. }
            ));
        });

        tb.join().unwrap();
        tc.join().unwrap();

        assert_eq!(
            model.live_active_count.load(Ordering::Acquire),
            1,
            "exactly one challenger must survive active"
        );
        let winner_id = {
            let s = model.state.lock().unwrap();
            let active = s.active.as_ref().expect("one valid client must be active");
            assert!(active.id == 2 || active.id == 3);
            let loser_id = if active.id == 2 { 3 } else { 2 };
            assert!(
                s.closed_ids.contains(&1) && s.closed_ids.contains(&loser_id),
                "both initial session 1 and displaced challenger {loser_id} must be closed"
            );
            assert!(s.pending.is_empty());
            active.id
        };

        model.disconnect_active(winner_id);
        assert_eq!(model.live_active_count.load(Ordering::Acquire), 0);
        let s = model.state.lock().unwrap();
        assert_eq!(s.closed_ids.len(), 3);
        assert_eq!(s.mic_shutdowns, 2);
    });
}
