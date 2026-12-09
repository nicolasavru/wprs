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

use std::sync::Arc as StdArc;
use std::sync::atomic::Ordering;

use loom::sync::Arc;
use loom::sync::Mutex;
use loom::sync::atomic::AtomicUsize;
use loom::thread;

use super::BufferData;
use super::FreeList;

fn assert_pool_fully_reclaimed(free_list: &Mutex<FreeList>, pool_len: usize) {
    let free = free_list.lock().unwrap();
    assert_eq!(free.live_slots, 0, "slot must be returned exactly once");
    assert_eq!(free.entries.len(), 1, "free list must coalesce cleanly");
    assert_eq!(free.entries[0].offset, 0);
    assert_eq!(free.entries[0].len, pool_len);
}

#[test]
fn loom_buffer_data_concurrent_drop_and_release_exact_once() {
    loom::model(|| {
        const POOL_LEN: usize = 256;
        let free_list = StdArc::new(Mutex::new(FreeList::new(POOL_LEN)));
        let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
        let data = Arc::new(BufferData::new(StdArc::downgrade(&free_list), off, 64));
        data.activate().unwrap();

        let destroy_count = Arc::new(AtomicUsize::new(0));

        // Host Wayland event-queue thread receives `wl_buffer.release` and
        // subsequently drops its `ObjectData` reference.
        let host_data = Arc::clone(&data);
        let host_destroys = Arc::clone(&destroy_count);
        let host = thread::spawn(move || {
            host_data.handle_release(|| {
                host_destroys.fetch_add(1, Ordering::AcqRel);
            });
            drop(host_data);
        });

        // Decode-worker / client thread drops `ShmBuffer` (invoking
        // `handle_drop` and then dropping its `Arc<BufferData>`).
        data.handle_drop(|| {
            destroy_count.fetch_add(1, Ordering::AcqRel);
        });
        drop(data);

        host.join().unwrap();
        assert_eq!(
            destroy_count.load(Ordering::Acquire),
            1,
            "wl_buffer.destroy must fire exactly once"
        );
        assert_pool_fully_reclaimed(&free_list, POOL_LEN);
    });
}

#[test]
fn loom_buffer_data_concurrent_drop_and_disconnect_without_release() {
    loom::model(|| {
        const POOL_LEN: usize = 256;
        let free_list = StdArc::new(Mutex::new(FreeList::new(POOL_LEN)));
        let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
        let data = Arc::new(BufferData::new(StdArc::downgrade(&free_list), off, 64));
        data.activate().unwrap();

        let destroy_count = Arc::new(AtomicUsize::new(0));

        // Host disconnects without sending `wl_buffer.release`, dropping its
        // `ObjectData` reference concurrently with `ShmBuffer::drop`.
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
            "disconnected active buffer must not send synchronous wl_buffer.destroy"
        );
        assert_pool_fully_reclaimed(&free_list, POOL_LEN);
    });
}

#[test]
fn loom_buffer_data_concurrent_drop_and_duplicate_release() {
    loom::model(|| {
        const POOL_LEN: usize = 256;
        let free_list = StdArc::new(Mutex::new(FreeList::new(POOL_LEN)));
        let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
        let data = Arc::new(BufferData::new(StdArc::downgrade(&free_list), off, 64));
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
        assert_eq!(
            destroy_count.load(Ordering::Acquire),
            1,
            "duplicate wl_buffer.release must still destroy and free exactly once"
        );
        assert_pool_fully_reclaimed(&free_list, POOL_LEN);
    });
}

#[test]
fn loom_buffer_data_reuse_then_concurrent_drop_and_release() {
    loom::model(|| {
        const POOL_LEN: usize = 256;
        let free_list = StdArc::new(Mutex::new(FreeList::new(POOL_LEN)));
        let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
        let data = Arc::new(BufferData::new(StdArc::downgrade(&free_list), off, 64));
        data.activate().unwrap();

        let destroy_count = Arc::new(AtomicUsize::new(0));

        // First cycle: compositor releases, decode worker observes `is_released()`
        // and re-activates the same buffer, then drops it concurrently with the
        // second release.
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

        if data.is_released() {
            data.activate().unwrap();
        }
        data.handle_drop(|| {
            destroy_count.fetch_add(1, Ordering::AcqRel);
        });
        drop(data);

        host.join().unwrap();
        // If `data.activate()` ran between the two releases, the second release
        // destroys it; if `data.activate()` ran after both releases, `handle_drop`
        // sees ACTIVE and defers to `BufferData::drop` on host disconnect (0
        // destroys, 1 slot free); if `is_released()` saw ACTIVE before first
        // release, `handle_drop` races with the first release (1 destroy).
        let destroys = destroy_count.load(Ordering::Acquire);
        assert!(
            destroys <= 1,
            "wl_buffer.destroy must never fire more than once (got {destroys})"
        );
        assert_pool_fully_reclaimed(&free_list, POOL_LEN);
    });
}

#[test]
fn loom_buffer_data_two_buffers_concurrent_free_into_shared_freelist() {
    loom::model(|| {
        const POOL_LEN: usize = 256;
        let free_list = StdArc::new(Mutex::new(FreeList::new(POOL_LEN)));
        let off1 = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
        let off2 = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
        let data1 = Arc::new(BufferData::new(StdArc::downgrade(&free_list), off1, 64));
        let data2 = Arc::new(BufferData::new(StdArc::downgrade(&free_list), off2, 64));
        data1.activate().unwrap();
        data2.activate().unwrap();

        let d1_host = Arc::clone(&data1);
        let d2_host = Arc::clone(&data2);
        let destroys = Arc::new(AtomicUsize::new(0));
        let host_destroys = Arc::clone(&destroys);
        let host = thread::spawn(move || {
            d1_host.handle_release(|| {
                host_destroys.fetch_add(1, Ordering::AcqRel);
            });
            d2_host.handle_release(|| {
                host_destroys.fetch_add(1, Ordering::AcqRel);
            });
            drop(d1_host);
            drop(d2_host);
        });

        data1.handle_drop(|| {
            destroys.fetch_add(1, Ordering::AcqRel);
        });
        data2.handle_drop(|| {
            destroys.fetch_add(1, Ordering::AcqRel);
        });
        drop(data1);
        drop(data2);

        host.join().unwrap();
        assert_eq!(destroys.load(Ordering::Acquire), 2);
        assert_pool_fully_reclaimed(&free_list, POOL_LEN);
    });
}
