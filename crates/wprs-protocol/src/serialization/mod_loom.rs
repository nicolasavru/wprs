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
use std::time::Duration;

use crossbeam_channel::RecvTimeoutError;
use loom::sync::Arc;
use loom::sync::Condvar;
use loom::sync::Mutex;
use loom::sync::atomic::AtomicBool;
use loom::sync::atomic::AtomicUsize;
use loom::thread;

use super::ConnectionSender;
use super::ConnectionSlot;
use super::DisconnectReason;
use super::LaneDoneQueue;
use super::MAX_CONCURRENT_HANDSHAKES;
use super::MULTI_STREAM_CLOSE_DISPLACED;
use super::OutboundPriority;
use super::PendingHandshakeGuard;
use super::PriorityRecv;
use super::ReadLoopExit;
use super::Request;
use super::SendType;
use super::SerializerWriter;
use super::TransportLane;
use super::classify_multi_stream_disconnect;
use super::priority_channel;
use super::send_bulk_paced_inner;
use super::wait_for_multi_stream_read_exit_with;

fn bulk_request(conn_id: u64) -> SendType<Request> {
    SendType::Object(Request::LoopbackClose {
        conn_id,
        write_eof: true,
    })
}

fn normal_request() -> SendType<Request> {
    SendType::Object(Request::InitialSyncComplete)
}

fn tagged_request(tag: u64) -> SendType<Request> {
    SendType::Object(Request::HeartbeatAck {
        seq: tag,
        uplink_congested: false,
    })
}

fn extract_tag(msg: SendType<Request>) -> u64 {
    match msg {
        SendType::Object(Request::HeartbeatAck { seq, .. }) => seq,
        other => panic!("unexpected SendType in tagged_request test: {other:?}"),
    }
}

struct LoomLaneDoneQueue {
    lanes: Mutex<VecDeque<TransportLane>>,
    cv: Condvar,
}

impl LoomLaneDoneQueue {
    fn new() -> Self {
        Self {
            lanes: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        }
    }

    fn push(&self, lane: TransportLane) {
        self.lanes.lock().unwrap().push_back(lane);
        self.cv.notify_one();
    }
}

impl LaneDoneQueue for LoomLaneDoneQueue {
    fn recv_lane(&self) -> Option<TransportLane> {
        let mut lanes = self.lanes.lock().unwrap();
        loop {
            if let Some(lane) = lanes.pop_front() {
                return Some(lane);
            }
            lanes = self.cv.wait(lanes).unwrap();
        }
    }

    fn recv_lane_timeout(
        &self,
        _timeout: Duration,
    ) -> std::result::Result<TransportLane, RecvTimeoutError> {
        let mut lanes = self.lanes.lock().unwrap();
        loop {
            if let Some(lane) = lanes.pop_front() {
                return Ok(lane);
            }
            lanes = self.cv.wait(lanes).unwrap();
        }
    }
}

#[derive(Default)]
struct MultiStreamWireState {
    primary_displaced_frame: bool,
    primary_eof: bool,
    secondary_eof: bool,
    peer_close_code: Option<u32>,
    client_closed: bool,
}

struct LoomMultiStreamWire {
    state: Mutex<MultiStreamWireState>,
    cv: Condvar,
}

impl LoomMultiStreamWire {
    fn new() -> Self {
        Self {
            state: Mutex::new(MultiStreamWireState::default()),
            cv: Condvar::new(),
        }
    }

    fn peer_close_code(&self) -> Option<u32> {
        self.state.lock().unwrap().peer_close_code
    }

    fn send_primary_displaced_and_finish(&self) {
        let mut s = self.state.lock().unwrap();
        if !s.client_closed {
            s.primary_displaced_frame = true;
        }
        s.primary_eof = true;
        self.cv.notify_all();
    }

    fn server_close_displaced(&self) {
        let mut s = self.state.lock().unwrap();
        s.peer_close_code
            .get_or_insert(MULTI_STREAM_CLOSE_DISPLACED);
        s.primary_eof = true;
        s.secondary_eof = true;
        self.cv.notify_all();
    }

    fn client_close(&self) {
        let mut s = self.state.lock().unwrap();
        s.client_closed = true;
        self.cv.notify_all();
    }

    fn read_primary(&self) -> ReadLoopExit {
        let mut s = self.state.lock().unwrap();
        loop {
            if s.primary_displaced_frame {
                return ReadLoopExit::Displaced;
            }
            if s.primary_eof || s.peer_close_code.is_some() || s.client_closed {
                return ReadLoopExit::PeerClosed;
            }
            s = self.cv.wait(s).unwrap();
        }
    }

    fn read_secondary(&self) -> ReadLoopExit {
        let mut s = self.state.lock().unwrap();
        loop {
            if s.secondary_eof || s.peer_close_code.is_some() || s.client_closed {
                return ReadLoopExit::PeerClosed;
            }
            s = self.cv.wait(s).unwrap();
        }
    }
}

#[test]
fn loom_priority_channel_send_recv_and_close_no_lost_wakeup() {
    loom::model(|| {
        let (tx, rx) = priority_channel::<u32>();

        let producer = thread::spawn(move || {
            assert!(tx.send(OutboundPriority::Bulk, 1));
            assert!(tx.send(OutboundPriority::High, 2));
            assert!(tx.send(OutboundPriority::Normal, 3));
            drop(tx);
        });

        let mut received = Vec::new();
        loop {
            match rx.recv() {
                PriorityRecv::Item(v) => received.push(v),
                PriorityRecv::Closed => break,
                PriorityRecv::Displaced => panic!("unexpected Displaced"),
            }
        }
        producer.join().unwrap();

        received.sort_unstable();
        assert_eq!(received, vec![1, 2, 3]);
    });
}

#[test]
fn loom_priority_channel_bulk_paced_drain_no_lost_wakeup() {
    loom::model(|| {
        let (tx, rx) = priority_channel::<u32>();
        let cancel = Arc::new(AtomicBool::new(false));
        assert!(send_bulk_paced_inner(&tx.inner, 1, 1, &*cancel));

        let inner = Arc::clone(&tx.inner);
        let cancel_p = Arc::clone(&cancel);
        let producer = thread::spawn(move || {
            let ok = send_bulk_paced_inner(&inner, 2, 1, &*cancel_p);
            assert!(ok, "paced bulk send must wake and succeed after drain");
            drop(tx);
        });

        assert_eq!(rx.recv(), PriorityRecv::Item(1));
        assert_eq!(rx.recv(), PriorityRecv::Item(2));
        assert_eq!(rx.recv(), PriorityRecv::Closed);
        producer.join().unwrap();
    });
}

#[test]
fn loom_priority_channel_bulk_paced_wakes_on_discard_and_reject() {
    loom::model(|| {
        let (tx, rx) = priority_channel::<u32>();
        let cancel = Arc::new(AtomicBool::new(false));
        assert!(send_bulk_paced_inner(&tx.inner, 1, 1, &*cancel));

        let inner = Arc::clone(&tx.inner);
        let cancel_p = Arc::clone(&cancel);
        let producer = thread::spawn(move || send_bulk_paced_inner(&inner, 2, 1, &*cancel_p));

        tx.discard_queued_and_reject_sends();
        assert!(
            !producer.join().unwrap(),
            "discard_queued_and_reject_sends must wake and reject paced bulk waiter"
        );
        assert_eq!(tx.inner.queued_len.load(Ordering::Acquire), 0);
        drop(tx);
        assert_eq!(rx.recv(), PriorityRecv::Closed);
    });
}

#[test]
fn loom_priority_channel_bulk_paced_wakes_on_displace() {
    loom::model(|| {
        let (tx, rx) = priority_channel::<u32>();
        let cancel = Arc::new(AtomicBool::new(false));
        assert!(send_bulk_paced_inner(&tx.inner, 1, 1, &*cancel));

        let inner = Arc::clone(&tx.inner);
        let cancel_p = Arc::clone(&cancel);
        let producer = thread::spawn(move || send_bulk_paced_inner(&inner, 2, 1, &*cancel_p));

        let consumer = thread::spawn(move || {
            loop {
                match rx.recv() {
                    PriorityRecv::Item(v) => assert!(v == 1 || v == 2),
                    PriorityRecv::Displaced => break,
                    PriorityRecv::Closed => panic!("expected Displaced before Closed"),
                }
            }
        });

        tx.mark_displaced();
        // Because consumer may drain item 1 before `mark_displaced`, producer
        // either enqueued item 2 prior to displacement or woke and returned false.
        let _sent = producer.join().unwrap();
        consumer.join().unwrap();
    });
}

#[test]
fn loom_priority_channel_bulk_paced_wakes_on_sender_drop() {
    loom::model(|| {
        let (tx, rx) = priority_channel::<u32>();
        let cancel = Arc::new(AtomicBool::new(false));
        assert!(send_bulk_paced_inner(&tx.inner, 1, 1, &*cancel));

        let inner = Arc::clone(&tx.inner);
        let cancel_p = Arc::clone(&cancel);
        let producer = thread::spawn(move || send_bulk_paced_inner(&inner, 2, 1, &*cancel_p));

        drop(tx);
        assert!(
            !producer.join().unwrap(),
            "dropping PrioritySender must wake and reject paced bulk waiter"
        );
        assert_eq!(rx.recv(), PriorityRecv::Item(1));
        assert_eq!(rx.recv(), PriorityRecv::Closed);
    });
}

#[test]
fn loom_priority_channel_bulk_paced_wakes_on_receiver_drop() {
    loom::model(|| {
        let (tx, rx) = priority_channel::<u32>();
        let cancel = Arc::new(AtomicBool::new(false));
        assert!(send_bulk_paced_inner(&tx.inner, 1, 1, &*cancel));

        let inner = Arc::clone(&tx.inner);
        let cancel_p = Arc::clone(&cancel);
        let producer = thread::spawn(move || send_bulk_paced_inner(&inner, 2, 1, &*cancel_p));

        drop(rx);
        assert!(
            !producer.join().unwrap(),
            "dropping PriorityReceiver must wake and reject paced bulk waiter"
        );
        drop(tx);
    });
}

#[test]
fn loom_priority_channel_bulk_paced_cancel_races_with_drain() {
    loom::model(|| {
        let (tx, rx) = priority_channel::<u32>();
        let cancel = Arc::new(AtomicBool::new(false));
        assert!(send_bulk_paced_inner(&tx.inner, 1, 1, &*cancel));

        let inner = Arc::clone(&tx.inner);
        let cancel_p = Arc::clone(&cancel);
        let producer = thread::spawn(move || send_bulk_paced_inner(&inner, 2, 1, &*cancel_p));

        cancel.store(true, Ordering::Release);
        assert_eq!(rx.recv(), PriorityRecv::Item(1));

        let sent = producer.join().unwrap();
        drop(tx);
        if sent {
            assert_eq!(rx.recv(), PriorityRecv::Item(2));
        }
        assert_eq!(rx.recv(), PriorityRecv::Closed);
    });
}

#[test]
fn loom_priority_channel_try_recv_races_with_displace() {
    loom::model(|| {
        let (tx, rx) = priority_channel::<u32>();

        let sender = thread::spawn(move || {
            let _ = tx.send(OutboundPriority::High, 10);
            let _ = tx.send(OutboundPriority::Normal, 20);
            tx.mark_displaced();
        });

        let mut seen = Vec::new();
        if let Some(v) = rx.try_recv_high() {
            assert_eq!(v, 10);
            seen.push(v);
        }
        if let Some(v) = rx.try_recv_if(|&x| x == 20) {
            seen.push(v);
        }
        loop {
            match rx.recv() {
                PriorityRecv::Item(v) => seen.push(v),
                PriorityRecv::Displaced => break,
                PriorityRecv::Closed => panic!("expected Displaced"),
            }
        }
        sender.join().unwrap();
        assert!(seen.len() <= 2);
    });
}

#[test]
fn loom_connection_slot_pending_activate_disconnect_no_delivery_after_teardown() {
    loom::model(|| {
        let slot = ConnectionSlot::<SendType<Request>>::new_server();
        let (tx1, rx1) = priority_channel();
        let conn1 = slot.begin_connection(ConnectionSender::Single(tx1), None);
        let writer = SerializerWriter(Arc::clone(&slot));

        let sender = thread::spawn(move || writer.send_on_connection(conn1, normal_request()));

        let slot_ctrl = Arc::clone(&slot);
        let controller = thread::spawn(move || {
            assert!(slot_ctrl.activate_connection(conn1));
            slot_ctrl.end_connection(conn1);
        });

        let mut received = 0usize;
        loop {
            match rx1.recv() {
                PriorityRecv::Item(_) => received += 1,
                PriorityRecv::Closed => break,
                PriorityRecv::Displaced => panic!("unexpected Displaced"),
            }
        }

        let sent = sender.join().unwrap();
        controller.join().unwrap();
        assert_eq!(
            received,
            usize::from(sent),
            "every accepted send must be delivered before close, and rejected sends must deliver nothing"
        );
    });
}

#[test]
fn loom_connection_slot_bulk_paced_races_with_displace_and_reconnect() {
    loom::model(|| {
        let (tx1, rx1) = priority_channel();
        let slot = ConnectionSlot::new_client(ConnectionSender::Single(tx1), None);
        let writer = SerializerWriter(Arc::clone(&slot));
        let cancel = Arc::new(AtomicBool::new(false));
        assert!(writer.send_on_connection_bulk_paced_with(1, bulk_request(1), 1, &*cancel));

        let cancel_p = Arc::clone(&cancel);
        let producer = thread::spawn(move || {
            writer.send_on_connection_bulk_paced_with(1, bulk_request(2), 1, &*cancel_p)
        });

        let (tx2, rx2) = priority_channel();
        let displaced = slot.displace_connection(1);
        let conn2 = slot.begin_connection(ConnectionSender::Single(tx2), None);
        assert!(slot.activate_connection(conn2));
        drop(displaced);

        assert!(
            !producer.join().unwrap(),
            "paced bulk send on displaced session must wake and return false"
        );
        assert!(matches!(rx1.recv(), PriorityRecv::Displaced));

        // New session must never receive stale messages from the torn-down session.
        slot.end_connection(conn2);
        assert!(matches!(rx2.recv(), PriorityRecv::Closed));
    });
}

#[test]
fn loom_connection_slot_multi_lane_displace_wakes_bulk_before_secondary_drop() {
    loom::model(|| {
        let (primary_tx, primary_rx) = priority_channel();
        let (interactive_tx, interactive_rx) = priority_channel();
        let (bulk_tx, bulk_rx) = priority_channel();
        let slot = ConnectionSlot::new_client(
            ConnectionSender::Multi {
                primary: primary_tx,
                interactive: interactive_tx,
                bulk: bulk_tx,
            },
            None,
        );
        let writer = SerializerWriter(Arc::clone(&slot));
        let cancel = Arc::new(AtomicBool::new(false));
        assert!(writer.send_on_connection_bulk_paced_with(1, bulk_request(1), 1, &*cancel));

        let cancel_p = Arc::clone(&cancel);
        let producer = thread::spawn(move || {
            writer.send_on_connection_bulk_paced_with(1, bulk_request(2), 1, &*cancel_p)
        });

        let retained = slot.displace_connection(1);
        // Paced bulk waiter must wake immediately on `discard_queued_and_reject_sends`
        // even while `retained` keeps secondary lanes open until Stream 0 finishes.
        assert!(!producer.join().unwrap());
        assert!(matches!(primary_rx.recv(), PriorityRecv::Displaced));

        drop(retained);
        assert!(matches!(interactive_rx.recv(), PriorityRecv::Closed));
        assert!(matches!(bulk_rx.recv(), PriorityRecv::Closed));
    });
}

#[test]
fn loom_connection_slot_pending_ended_before_activate_rejects_activate_and_sends() {
    loom::model(|| {
        let slot = ConnectionSlot::<SendType<Request>>::new_server();
        let (tx1, rx1) = priority_channel();
        let conn1 = slot.begin_connection(ConnectionSender::Single(tx1), None);
        let writer = SerializerWriter(Arc::clone(&slot));

        let slot_act = Arc::clone(&slot);
        let activator = thread::spawn(move || {
            let activated = slot_act.activate_connection(conn1);
            let sent = writer.send_on_connection(conn1, normal_request());
            (activated, sent)
        });

        let slot_end = Arc::clone(&slot);
        let ender = thread::spawn(move || {
            slot_end.end_connection(conn1);
        });

        let mut received = 0usize;
        loop {
            match rx1.recv() {
                PriorityRecv::Item(_) => received += 1,
                PriorityRecv::Closed => break,
                PriorityRecv::Displaced => panic!("unexpected Displaced"),
            }
        }

        let (activated, sent) = activator.join().unwrap();
        ender.join().unwrap();
        assert!(
            !slot.is_connected(),
            "ended connection must never remain active"
        );
        if !activated {
            assert!(
                !sent,
                "send must never succeed on a session that failed activation"
            );
        }
        assert_eq!(received, usize::from(sent));
    });
}

#[test]
fn loom_pending_handshake_guard_respects_limit_and_returns_to_zero() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        const LIMIT: usize = 2;
        let counter = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for _ in 0..2 {
            let counter = Arc::clone(&counter);
            handles.push(thread::spawn(move || {
                if let Some(guard) = PendingHandshakeGuard::try_acquire_with_limit(&counter, LIMIT)
                {
                    let live = counter.load(Ordering::Acquire);
                    assert!(
                        (1..=LIMIT).contains(&live),
                        "live handshake count {live} out of bounds 1..={LIMIT}"
                    );
                    drop(guard);
                    true
                } else {
                    false
                }
            }));
        }

        let main_acquired =
            if let Some(guard) = PendingHandshakeGuard::try_acquire_with_limit(&counter, LIMIT) {
                let live = counter.load(Ordering::Acquire);
                assert!(
                    (1..=LIMIT).contains(&live),
                    "live handshake count {live} out of bounds 1..={LIMIT}"
                );
                drop(guard);
                true
            } else {
                false
            };

        let total = usize::from(main_acquired)
            + handles
                .into_iter()
                .map(|h| usize::from(h.join().unwrap()))
                .sum::<usize>();
        assert_eq!(counter.load(Ordering::Acquire), 0);
        assert!(
            (LIMIT..=3).contains(&total),
            "at least {LIMIT} acquires must succeed, got {total}"
        );
    });
}

#[test]
fn loom_pending_handshake_guard_max_concurrent_boundary() {
    loom::model(|| {
        let base = MAX_CONCURRENT_HANDSHAKES - 1;
        let counter = Arc::new(AtomicUsize::new(base));

        let c1 = Arc::clone(&counter);
        let t1 = thread::spawn(move || {
            if let Some(guard) = PendingHandshakeGuard::try_acquire(&c1) {
                let live = c1.load(Ordering::Acquire);
                assert!(
                    live <= MAX_CONCURRENT_HANDSHAKES && live > base,
                    "live count {live} violated MAX_CONCURRENT_HANDSHAKES boundary"
                );
                drop(guard);
                true
            } else {
                false
            }
        });

        let main_acquired = if let Some(guard) = PendingHandshakeGuard::try_acquire(&counter) {
            let live = counter.load(Ordering::Acquire);
            assert!(
                live <= MAX_CONCURRENT_HANDSHAKES && live > base,
                "live count {live} violated MAX_CONCURRENT_HANDSHAKES boundary"
            );
            drop(guard);
            true
        } else {
            false
        };

        let total = usize::from(main_acquired) + usize::from(t1.join().unwrap());
        assert_eq!(counter.load(Ordering::Acquire), base);
        assert!(
            total == 1 || total == 2,
            "expected 1 or 2 acquires at MAX_CONCURRENT_HANDSHAKES - 1, got {total}"
        );
    });
}

// L2: Server displaces multi-lane connection `c1` (marking Primary displaced
// while retaining secondary senders until Stream 0 finishes and
// `MULTI_STREAM_CLOSE_DISPLACED` fires) racing against client Primary and
// Secondary lane readers feeding `wait_for_multi_stream_read_exit_with`.
#[test]
fn loom_multi_stream_displacement_close_order_client_observes_displaced() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let (primary_tx, primary_rx) = priority_channel();
        let (interactive_tx, interactive_rx) = priority_channel();
        let (bulk_tx, bulk_rx) = priority_channel();
        let slot = ConnectionSlot::<SendType<Request>>::new_client(
            ConnectionSender::Multi {
                primary: primary_tx,
                interactive: interactive_tx,
                bulk: bulk_tx,
            },
            None,
        );
        let wire = Arc::new(LoomMultiStreamWire::new());
        let done_queue = Arc::new(LoomLaneDoneQueue::new());

        let server_wire = Arc::clone(&wire);
        let server = thread::spawn(move || {
            let retained = slot.displace_connection(1);
            assert!(matches!(primary_rx.recv(), PriorityRecv::Displaced));
            server_wire.send_primary_displaced_and_finish();
            server_wire.server_close_displaced();
            // Secondary senders drop only after Stream 0 finishes and
            // `MULTI_STREAM_CLOSE_DISPLACED` has been published.
            drop(retained);
            assert!(matches!(interactive_rx.recv(), PriorityRecv::Closed));
            assert!(matches!(bulk_rx.recv(), PriorityRecv::Closed));
        });

        let p_wire = Arc::clone(&wire);
        let p_done = Arc::clone(&done_queue);
        let primary_reader = thread::spawn(move || {
            let exit = p_wire.read_primary();
            p_done.push(TransportLane::Primary);
            exit
        });

        let s_wire = Arc::clone(&wire);
        let s_done = Arc::clone(&done_queue);
        let secondary_reader = thread::spawn(move || {
            let exit = s_wire.read_secondary();
            s_done.push(TransportLane::Interactive);
            exit
        });

        wait_for_multi_stream_read_exit_with(
            done_queue.as_ref(),
            || wire.peer_close_code(),
            Duration::from_secs(1),
        );
        let peer_displaced = wire.peer_close_code() == Some(MULTI_STREAM_CLOSE_DISPLACED);
        wire.client_close();

        let exits = [
            primary_reader.join().unwrap(),
            secondary_reader.join().unwrap(),
        ];
        server.join().unwrap();

        let reason =
            classify_multi_stream_disconnect(peer_displaced, wire.peer_close_code(), false, &exits);
        assert_eq!(
            reason,
            DisconnectReason::Displaced,
            "client must never misclassify multi-lane displacement as a transient disconnect"
        );
    });
}

// L2: Secondary lane FIN arrives before Stream 0 delivers `Displaced` or
// `MULTI_STREAM_CLOSE_DISPLACED` is visible. `wait_for_multi_stream_read_exit_with`
// must wait for Primary or `MULTI_STREAM_CLOSE_DISPLACED` rather than closing
// early and losing the displacement signal.
#[test]
fn loom_multi_stream_secondary_fin_before_primary_displaced_waits_for_primary() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let wire = Arc::new(LoomMultiStreamWire::new());
        let done_queue = Arc::new(LoomLaneDoneQueue::new());
        // Secondary lane (`Bulk`) already exited with EOF before Stream 0 finished.
        done_queue.push(TransportLane::Bulk);

        let server_wire = Arc::clone(&wire);
        let server = thread::spawn(move || {
            server_wire.send_primary_displaced_and_finish();
            server_wire.server_close_displaced();
        });

        let p_wire = Arc::clone(&wire);
        let p_done = Arc::clone(&done_queue);
        let primary_reader = thread::spawn(move || {
            let exit = p_wire.read_primary();
            p_done.push(TransportLane::Primary);
            exit
        });

        wait_for_multi_stream_read_exit_with(
            done_queue.as_ref(),
            || wire.peer_close_code(),
            Duration::from_secs(1),
        );
        let peer_displaced = wire.peer_close_code() == Some(MULTI_STREAM_CLOSE_DISPLACED);
        wire.client_close();

        let exits = [primary_reader.join().unwrap(), ReadLoopExit::PeerClosed];
        server.join().unwrap();

        let reason =
            classify_multi_stream_disconnect(peer_displaced, wire.peer_close_code(), false, &exits);
        assert_eq!(
            reason,
            DisconnectReason::Displaced,
            "early secondary-lane FIN must not mask in-flight Primary displacement"
        );
    });
}

// L2: 3-thread race between encoder (`active_conn_id` -> `send_on_connection`),
// acceptor (`displace_connection(c1)` -> `begin_connection(c2)` ->
// `activate_connection(c2)`), and old reader (`end_connection(c1)`).
// Proves zero cross-session frame leaks and `is_connected()` monotonicity.
#[test]
fn loom_active_conn_id_send_on_connection_races_displace_and_old_end() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let slot = ConnectionSlot::<SendType<Request>>::new_server();
        let (tx1, rx1) = priority_channel();
        let c1 = slot.begin_connection(ConnectionSender::Single(tx1), None);
        assert!(
            !slot.is_connected(),
            "Pending session must not report connected"
        );
        assert!(slot.activate_connection(c1));
        assert_eq!(slot.active_conn_id(), Some(c1));

        let (tx2, rx2) = priority_channel();
        let writer = SerializerWriter(Arc::clone(&slot));

        let encoder = thread::spawn(move || {
            let mut accepted = Vec::new();
            for _ in 0..2 {
                if let Some(id) = writer.active_conn_id()
                    && writer.send_on_connection(id, tagged_request(id))
                {
                    accepted.push(id);
                }
            }
            accepted
        });

        let slot_accept = Arc::clone(&slot);
        let acceptor = thread::spawn(move || {
            let displaced = slot_accept.displace_connection(c1);
            let c2 = slot_accept.begin_connection(ConnectionSender::Single(tx2), None);
            assert!(
                !slot_accept.is_connected(),
                "Pending replacement session must not report connected before activate_connection"
            );
            assert!(slot_accept.activate_connection(c2));
            assert!(
                slot_accept.is_connected(),
                "Activated replacement session must report connected"
            );
            drop(displaced);
            c2
        });

        let slot_old = Arc::clone(&slot);
        let old_reader = thread::spawn(move || {
            slot_old.end_connection(c1);
        });

        let accepted = encoder.join().unwrap();
        let c2 = acceptor.join().unwrap();
        old_reader.join().unwrap();

        assert_ne!(c1, c2);
        assert!(
            slot.is_connected(),
            "stale end_connection(c1) must never tear down active replacement c2"
        );
        assert_eq!(slot.active_conn_id(), Some(c2));

        let mut c1_tags = Vec::new();
        while let Ok(msg) = rx1.try_recv() {
            c1_tags.push(extract_tag(msg));
        }
        assert!(
            c1_tags.iter().all(|&tag| tag == c1),
            "c1 channel received cross-session frame: {c1_tags:?}"
        );

        let mut c2_tags = Vec::new();
        while let Ok(msg) = rx2.try_recv() {
            c2_tags.push(extract_tag(msg));
        }
        assert!(
            c2_tags.iter().all(|&tag| tag == c2),
            "c2 channel received stale c1 frame: {c2_tags:?}"
        );
        let expected_c2 = accepted.iter().filter(|&&id| id == c2).count();
        assert_eq!(
            c2_tags.len(),
            expected_c2,
            "every accepted send on c2 must be delivered to c2"
        );
    });
}

// L2: Direct `begin_connection(c2)` -> `activate_connection(c2)` racing
// `active_conn_id()`/`send_on_connection` and stale `end_connection(c1)`.
#[test]
fn loom_begin_connection_pending_not_connected_until_activate_races_old_end() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let slot = ConnectionSlot::<SendType<Request>>::new_server();
        let (tx1, rx1) = priority_channel();
        let c1 = slot.begin_connection(ConnectionSender::Single(tx1), None);
        assert!(slot.activate_connection(c1));

        let (tx2, rx2) = priority_channel();
        let writer = SerializerWriter(Arc::clone(&slot));

        let encoder = thread::spawn(move || {
            if let Some(id) = writer.active_conn_id() {
                (id, writer.send_on_connection(id, tagged_request(id)))
            } else {
                (0, false)
            }
        });

        let slot_accept = Arc::clone(&slot);
        let acceptor = thread::spawn(move || {
            let c2 = slot_accept.begin_connection(ConnectionSender::Single(tx2), None);
            assert!(slot_accept.activate_connection(c2));
            c2
        });

        let slot_old = Arc::clone(&slot);
        let old_reader = thread::spawn(move || {
            slot_old.end_connection(c1);
        });

        let (sent_id, sent_ok) = encoder.join().unwrap();
        let c2 = acceptor.join().unwrap();
        old_reader.join().unwrap();

        assert!(slot.is_connected());
        assert_eq!(slot.active_conn_id(), Some(c2));

        let mut c1_tags = Vec::new();
        while let Ok(msg) = rx1.try_recv() {
            c1_tags.push(extract_tag(msg));
        }
        let mut c2_tags = Vec::new();
        while let Ok(msg) = rx2.try_recv() {
            c2_tags.push(extract_tag(msg));
        }

        assert!(c1_tags.iter().all(|&tag| tag == c1));
        assert!(c2_tags.iter().all(|&tag| tag == c2));
        if sent_ok {
            if sent_id == c1 {
                assert_eq!(c1_tags, vec![c1]);
                assert!(c2_tags.is_empty());
            } else {
                assert_eq!(sent_id, c2);
                assert_eq!(c2_tags, vec![c2]);
                assert!(c1_tags.is_empty());
            }
        } else {
            assert!(c1_tags.is_empty() && c2_tags.is_empty());
        }
    });
}
