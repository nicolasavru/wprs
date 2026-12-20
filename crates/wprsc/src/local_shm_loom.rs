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

use std::sync::atomic::Ordering;

use loom::sync::Arc;
use loom::sync::atomic::AtomicUsize;
use loom::thread;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::PriorityReceiver;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::Serializer;

use super::LocalShmBufferData;

fn drain_events(rx: &PriorityReceiver<SendType<Event>>) -> Vec<Event> {
    let mut out = Vec::new();
    while let Ok(item) = rx.try_recv() {
        if let SendType::Object(ev) = item {
            out.push(ev);
        }
    }
    out
}

#[test]
fn loom_local_shm_concurrent_drop_and_release_exact_once() {
    loom::model(|| {
        let (ser, rx) = Serializer::<Event, Request>::new_test_client();
        let data = Arc::new(LocalShmBufferData::new_for_test(7, 42, ser.writer()));
        data.activate().unwrap();

        let destroy_count = Arc::new(AtomicUsize::new(0));

        let host_data = Arc::clone(&data);
        let host_destroys = Arc::clone(&destroy_count);
        let host = thread::spawn(move || {
            host_data.handle_release(|| {
                host_destroys.fetch_add(1, Ordering::AcqRel);
            });
            drop(host_data);
        });

        data.handle_drop(|| {
            destroy_count.fetch_add(1, Ordering::AcqRel);
        });
        drop(data);

        host.join().unwrap();
        assert_eq!(
            destroy_count.load(Ordering::Acquire),
            1,
            "wl_buffer.destroy must execute exactly once"
        );
        assert_eq!(
            drain_events(&rx),
            vec![Event::LocalShmSlotReleased {
                pool_id: 7,
                slot_id: 42,
            }],
            "LocalShmSlotReleased must be sent exactly once"
        );
    });
}

#[test]
fn loom_local_shm_concurrent_drop_and_disconnect_without_release() {
    loom::model(|| {
        let (ser, rx) = Serializer::<Event, Request>::new_test_client();
        let data = Arc::new(LocalShmBufferData::new_for_test(3, 9, ser.writer()));
        data.activate().unwrap();

        let destroy_count = Arc::new(AtomicUsize::new(0));

        // Host disconnects without sending `wl_buffer.release`, dropping its
        // `ObjectData` reference concurrently with `LocalShmBuffer::drop`.
        let host_data = Arc::clone(&data);
        let host = thread::spawn(move || {
            drop(host_data);
        });

        data.handle_drop(|| {
            destroy_count.fetch_add(1, Ordering::AcqRel);
        });
        drop(data);

        host.join().unwrap();
        assert_eq!(
            destroy_count.load(Ordering::Acquire),
            0,
            "disconnected active local SHM buffer must not send synchronous wl_buffer.destroy"
        );
        assert_eq!(
            drain_events(&rx),
            vec![Event::LocalShmSlotReleased {
                pool_id: 3,
                slot_id: 9,
            }],
            "ObjectData::drop must emit LocalShmSlotReleased exactly once on disconnect"
        );
    });
}

#[test]
fn loom_local_shm_concurrent_drop_and_duplicate_release() {
    loom::model(|| {
        let (ser, rx) = Serializer::<Event, Request>::new_test_client();
        let data = Arc::new(LocalShmBufferData::new_for_test(2, 5, ser.writer()));
        data.activate().unwrap();

        let destroy_count = Arc::new(AtomicUsize::new(0));

        let host_data = Arc::clone(&data);
        let host_destroys = Arc::clone(&destroy_count);
        let host = thread::spawn(move || {
            host_data.handle_release(|| {
                host_destroys.fetch_add(1, Ordering::AcqRel);
            });
            host_data.handle_release(|| {
                host_destroys.fetch_add(1, Ordering::AcqRel);
            });
            drop(host_data);
        });

        data.handle_drop(|| {
            destroy_count.fetch_add(1, Ordering::AcqRel);
        });
        drop(data);

        host.join().unwrap();
        assert_eq!(destroy_count.load(Ordering::Acquire), 1);
        assert_eq!(
            drain_events(&rx),
            vec![Event::LocalShmSlotReleased {
                pool_id: 2,
                slot_id: 5,
            }]
        );
    });
}

#[test]
fn loom_local_shm_pending_drop_races_with_spurious_release() {
    loom::model(|| {
        let (ser, rx) = Serializer::<Event, Request>::new_test_client();
        let data = Arc::new(LocalShmBufferData::new_for_test(4, 11, ser.writer()));

        let destroy_count = Arc::new(AtomicUsize::new(0));

        let host_data = Arc::clone(&data);
        let host_destroys = Arc::clone(&destroy_count);
        let host = thread::spawn(move || {
            host_data.handle_release(|| {
                host_destroys.fetch_add(1, Ordering::AcqRel);
            });
            drop(host_data);
        });

        data.handle_drop(|| {
            destroy_count.fetch_add(1, Ordering::AcqRel);
        });
        drop(data);

        host.join().unwrap();
        assert_eq!(destroy_count.load(Ordering::Acquire), 1);
        assert_eq!(
            drain_events(&rx),
            vec![Event::LocalShmSlotReleased {
                pool_id: 4,
                slot_id: 11,
            }]
        );
    });
}

#[test]
fn loom_local_shm_release_races_with_serializer_disconnect() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let (ser, rx) = Serializer::<Event, Request>::new_test_client();
        let data = Arc::new(LocalShmBufferData::new_for_test(5, 19, ser.writer()));
        data.activate().unwrap();

        let destroy_count = Arc::new(AtomicUsize::new(0));

        let host_data = Arc::clone(&data);
        let host_destroys = Arc::clone(&destroy_count);
        let host = thread::spawn(move || {
            host_data.handle_release(|| {
                host_destroys.fetch_add(1, Ordering::AcqRel);
            });
            drop(host_data);
        });

        let disconnector = thread::spawn(move || {
            ser.disconnect_active_connection();
        });

        data.handle_drop(|| {
            destroy_count.fetch_add(1, Ordering::AcqRel);
        });
        drop(data);

        host.join().unwrap();
        disconnector.join().unwrap();
        assert_eq!(destroy_count.load(Ordering::Acquire), 1);
        let events = drain_events(&rx);
        assert!(
            events.is_empty()
                || events
                    == vec![Event::LocalShmSlotReleased {
                        pool_id: 5,
                        slot_id: 19,
                    }],
            "unexpected LocalShmSlotReleased events across disconnect race: {events:?}"
        );
    });
}
