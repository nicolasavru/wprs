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

use std::sync::atomic::AtomicUsize;

use wprs_protocol::serialization::PriorityReceiver;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::Serializer;

use super::*;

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
fn test_local_shm_buffer_data_lifecycle_state_machine() {
    // 1. Dropped while PENDING: destroys immediately and sends LocalShmSlotReleased once.
    {
        let (ser, rx) = Serializer::<Event, Request>::new_test_client();
        let data = LocalShmBufferData::new_for_test(1, 10, ser.writer());
        assert_eq!(data.state(), LocalShmBufferData::PENDING);
        let destroyed = AtomicUsize::new(0);
        data.handle_drop(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(data.state(), LocalShmBufferData::DEAD);
        assert_eq!(destroyed.load(Ordering::Relaxed), 1);
        assert_eq!(
            drain_events(&rx),
            vec![Event::LocalShmSlotReleased {
                pool_id: 1,
                slot_id: 10
            }]
        );
        drop(data);
        assert!(drain_events(&rx).is_empty());
    }

    // 2. Attached (PENDING -> ACTIVE), then released while still held, then dropped.
    {
        let (ser, rx) = Serializer::<Event, Request>::new_test_client();
        let data = LocalShmBufferData::new_for_test(1, 11, ser.writer());
        assert!(data.activate().is_ok());
        assert_eq!(data.state(), LocalShmBufferData::ACTIVE);
        assert_eq!(data.activate(), Err(ActivateBufferError::AlreadyActive));

        let destroyed = AtomicUsize::new(0);
        data.handle_release(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(data.state(), LocalShmBufferData::DEAD);
        assert_eq!(destroyed.load(Ordering::Relaxed), 1);
        assert_eq!(
            drain_events(&rx),
            vec![Event::LocalShmSlotReleased {
                pool_id: 1,
                slot_id: 11
            }]
        );

        // Subsequent drop and duplicate release are no-ops.
        data.handle_drop(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        data.handle_release(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(destroyed.load(Ordering::Relaxed), 1);
        assert!(drain_events(&rx).is_empty());
    }

    // 3. Attached (ACTIVE), dropped while ACTIVE -> DESTROY_ON_RELEASE (no destroy/release yet!),
    //    then wl_buffer.release -> DEAD (destroys & releases exactly once).
    {
        let (ser, rx) = Serializer::<Event, Request>::new_test_client();
        let data = LocalShmBufferData::new_for_test(1, 12, ser.writer());
        assert!(data.activate().is_ok());
        let destroyed = AtomicUsize::new(0);
        data.handle_drop(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(data.state(), LocalShmBufferData::DESTROY_ON_RELEASE);
        assert_eq!(destroyed.load(Ordering::Relaxed), 0);
        assert!(drain_events(&rx).is_empty());

        data.handle_release(|| {
            destroyed.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(data.state(), LocalShmBufferData::DEAD);
        assert_eq!(destroyed.load(Ordering::Relaxed), 1);
        assert_eq!(
            drain_events(&rx),
            vec![Event::LocalShmSlotReleased {
                pool_id: 1,
                slot_id: 12
            }]
        );
    }

    // 4. Dropped while DESTROY_ON_RELEASE (host disconnected without release) releases once,
    //    and a disconnected Serializer writer silently drops stale releases without
    //    affecting a newer connection's Serializer.
    {
        let (old_ser, old_rx) = Serializer::<Event, Request>::new_test_client();
        let (_new_ser, new_rx) = Serializer::<Event, Request>::new_test_client();
        let data = LocalShmBufferData::new_for_test(1, 13, old_ser.writer());
        assert!(data.activate().is_ok());
        data.handle_drop(|| {});
        assert_eq!(data.state(), LocalShmBufferData::DESTROY_ON_RELEASE);

        old_ser.disconnect_active_connection();
        drop(data);
        assert!(drain_events(&old_rx).is_empty());
        assert!(drain_events(&new_rx).is_empty());
    }
}
