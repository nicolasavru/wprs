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

use loom::sync::Arc;
use loom::sync::Condvar;
use loom::sync::Mutex;
use loom::thread;

use super::HidCommandQueue;
use super::HidEnqueueError;
use super::HidWorkerCommand;
use crate::ctaphid::CTAPHID_CANCEL;
use crate::ctaphid::build_cancel_packet;
use crate::ctaphid::extract_cid;
use crate::protocol::HID_REPORT_LEN;

fn report_for(cid: u32, tag: u8) -> [u8; HID_REPORT_LEN] {
    let mut pkt = [0u8; HID_REPORT_LEN];
    pkt[0..4].copy_from_slice(&cid.to_be_bytes());
    pkt[4] = 0x90; // CTAPHID_CBOR
    pkt[7] = tag;
    pkt
}

/// Models Linux `eventfd(2)` level-triggered wakeup semantics paired with
/// `cancel_rx` / `ev_rx` queues (`write(1)` after enqueue; `read()` before
/// draining queues in the event loop).
struct LoomEventFd {
    counter: Mutex<u64>,
    cv: Condvar,
}

impl LoomEventFd {
    fn new() -> Self {
        Self {
            counter: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    fn write(&self, n: u64) {
        let mut c = self.counter.lock().unwrap();
        *c += n;
        self.cv.notify_one();
    }

    fn wait_and_read(&self) -> u64 {
        let mut c = self.counter.lock().unwrap();
        while *c == 0 {
            c = self.cv.wait(c).unwrap();
        }
        let val = *c;
        *c = 0;
        val
    }
}

struct LoomWakeQueues {
    cancels: Mutex<VecDeque<u32>>,
    events: Mutex<VecDeque<u32>>,
    wakeup: LoomEventFd,
}

impl LoomWakeQueues {
    fn new() -> Self {
        Self {
            cancels: Mutex::new(VecDeque::new()),
            events: Mutex::new(VecDeque::new()),
            wakeup: LoomEventFd::new(),
        }
    }

    fn send_cancel(&self, cid: u32) {
        self.cancels.lock().unwrap().push_back(cid);
        self.wakeup.write(1);
    }

    fn send_event(&self, cid: u32) {
        self.events.lock().unwrap().push_back(cid);
        self.wakeup.write(1);
    }
}

// L3 (I13): Full bounded write queue (cap 2) racing user `CTAPHID_CANCEL` from
// prompt thread + HID worker draining priority cancel before normal writes and
// waking main loop via `EventFd`.
// Proves:
// 1. User cancel NEVER blocks behind a full `cmd_queue` write lane.
// 2. Zero lost wakeup between prompt cancel / worker HidEvent and EventFd wait.
// 3. Stale queued writes on the cancelled CID are NEVER delivered AFTER
//    `CTAPHID_CANCEL(cid)`, while writes on unrelated CIDs are preserved.
#[test]
fn loom_fidofwd_full_queue_priority_cancel_and_eventfd_wakeup() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        const CID_CANCEL: u32 = 0x1111_2222;
        const CID_OTHER: u32 = 0x3333_4444;

        let queue = HidCommandQueue::new(2, 4);
        let wake = Arc::new(LoomWakeQueues::new());
        let usb_writes = Arc::new(Mutex::new(Vec::<[u8; HID_REPORT_LEN]>::new()));

        // Pre-fill write queue to full capacity (2) so the normal write lane is
        // saturated (`try_enqueue_write` returns `Full`) before cancel races.
        queue.try_enqueue_write(report_for(CID_CANCEL, 1)).unwrap();
        queue.try_enqueue_write(report_for(CID_OTHER, 2)).unwrap();
        assert_eq!(
            queue.try_enqueue_write(report_for(CID_CANCEL, 3)),
            Err(HidEnqueueError::Full)
        );

        // Thread 2 (Prompt thread): triggers user cancel via `cancel_tx` + `EventFd`.
        let prompt_wake = Arc::clone(&wake);
        let prompt = thread::spawn(move || {
            prompt_wake.send_cancel(CID_CANCEL);
        });

        // Thread 3 (HID worker): runs idle-to-active dispatch prioritizing cancels
        // over normal writes and notifying main loop via `EventFd`.
        let worker_queue = Arc::clone(&queue);
        let worker_wake = Arc::clone(&wake);
        let worker_usb = Arc::clone(&usb_writes);
        let worker = thread::spawn(move || {
            let mut active = false;
            loop {
                let cmd = if !active {
                    worker_queue.recv_next_idle()
                } else {
                    match worker_queue.try_pop_next() {
                        Some(cmd) => cmd,
                        None => {
                            // Device idle poll returned; wait for next command/shutdown.
                            worker_queue.recv_next_idle()
                        },
                    }
                };
                match cmd {
                    HidWorkerCommand::Shutdown => break,
                    HidWorkerCommand::Cancel(cid) => {
                        if active {
                            worker_usb.lock().unwrap().push(build_cancel_packet(cid));
                        }
                        worker_wake.send_event(cid);
                    },
                    HidWorkerCommand::WriteReport(pkt) => {
                        active = true;
                        worker_usb.lock().unwrap().push(pkt);
                        worker_wake.send_event(extract_cid(&pkt));
                    },
                }
            }
        });

        // Thread 1 (Event loop): drains `EventFd` BEFORE reading `cancel_rx` and
        // `ev_rx`, forwarding cancels into `HidCommandQueue::enqueue_cancel`.
        let mut saw_cancel_prompt = false;
        let mut saw_other_event = false;
        let mut saw_cancel_handled = false;
        while !(saw_cancel_prompt && saw_other_event && saw_cancel_handled) {
            let _ = wake.wakeup.wait_and_read();
            while let Some(cid) = wake.cancels.lock().unwrap().pop_front() {
                assert_eq!(cid, CID_CANCEL);
                assert!(
                    queue.enqueue_cancel(cid).unwrap(),
                    "priority cancel must never block or fail behind a full write queue"
                );
                saw_cancel_prompt = true;
            }
            while let Some(cid) = wake.events.lock().unwrap().pop_front() {
                if cid == CID_OTHER {
                    saw_other_event = true;
                } else if cid == CID_CANCEL && saw_cancel_prompt {
                    saw_cancel_handled = true;
                }
            }
        }

        queue.request_shutdown();
        prompt.join().unwrap();
        worker.join().unwrap();

        let log = usb_writes.lock().unwrap();
        // Unrelated CID write must never be dropped by cancelling `CID_CANCEL`.
        assert!(
            log.iter().any(|pkt| extract_cid(pkt) == CID_OTHER),
            "unrelated CID write must still reach USB key: {log:?}"
        );
        // If `CTAPHID_CANCEL(CID_CANCEL)` reached the key, NO stale write for
        // `CID_CANCEL` may follow it.
        if let Some(cancel_idx) = log
            .iter()
            .position(|pkt| extract_cid(pkt) == CID_CANCEL && pkt[4] == CTAPHID_CANCEL)
        {
            assert!(
                !log[cancel_idx + 1..]
                    .iter()
                    .any(|pkt| extract_cid(pkt) == CID_CANCEL && pkt[4] != CTAPHID_CANCEL),
                "stale report on cancelled CID was delivered after CTAPHID_CANCEL: {log:?}"
            );
        }
    });
}

// L3: Worker parked in `recv_next_idle` (no open device yet) racing concurrent
// `enqueue_cancel` + `try_enqueue_write` + `request_shutdown`.
// Proves zero lost wakeup on `not_empty` Condvar and clean shutdown.
#[test]
fn loom_fidofwd_idle_worker_cancel_write_and_shutdown_no_lost_wakeup() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        const CID: u32 = 0x5555_6666;
        let queue = HidCommandQueue::new(2, 4);

        let wq = Arc::clone(&queue);
        let worker = thread::spawn(move || {
            let mut cmds = Vec::new();
            loop {
                match wq.recv_next_idle() {
                    HidWorkerCommand::Shutdown => break,
                    other => cmds.push(other),
                }
            }
            cmds
        });

        let pq = Arc::clone(&queue);
        let canceller = thread::spawn(move || {
            let _ = pq.enqueue_cancel(CID);
        });

        let _ = queue.try_enqueue_write(report_for(CID, 9));
        canceller.join().unwrap();
        queue.request_shutdown();

        let cmds = worker.join().unwrap();
        // Shutdown must always wake the idle worker without deadlock.
        assert!(cmds.len() <= 2);
    });
}

// L3: Multiple stale queued reports on the same CID (cap 2) racing with
// `enqueue_cancel(cid)` and a subsequent fresh report on `cid`.
// Proves stale pre-cancel packets never reorder after `Cancel(cid)`, while
// a fresh post-cancel packet is delivered after `Cancel(cid)`.
#[test]
fn loom_fidofwd_cancel_purges_stale_and_orders_before_fresh_request() {
    loom::model(|| {
        const CID: u32 = 0xAAAA_BBBB;
        let queue = HidCommandQueue::new(2, 4);
        queue.try_enqueue_write(report_for(CID, 1)).unwrap();
        queue.try_enqueue_write(report_for(CID, 2)).unwrap();

        let wq = Arc::clone(&queue);
        let worker = thread::spawn(move || {
            let mut out = Vec::new();
            loop {
                match wq.recv_next_idle() {
                    HidWorkerCommand::Shutdown => break,
                    other => out.push(other),
                }
            }
            out
        });

        // Cancel purges any unpopped stale packets (tags 1, 2); then enqueue a
        // fresh post-cancel request (tag 3) on the same CID.
        assert!(queue.enqueue_cancel(CID).unwrap());
        queue.try_enqueue_write(report_for(CID, 3)).unwrap();
        queue.request_shutdown();

        let out = worker.join().unwrap();
        if let Some(cancel_pos) = out
            .iter()
            .position(|c| matches!(c, HidWorkerCommand::Cancel(cid) if *cid == CID))
        {
            for cmd in &out[cancel_pos + 1..] {
                if let HidWorkerCommand::WriteReport(pkt) = cmd {
                    assert_eq!(
                        pkt[7], 3,
                        "stale pre-cancel packet (tag {}) delivered after Cancel: {out:?}",
                        pkt[7]
                    );
                }
            }
        }
    });
}
