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
use std::sync::atomic::Ordering;

use super::*;

static REMOVED_CALLS: AtomicUsize = AtomicUsize::new(0);

/// # Safety
/// No pointer preconditions; ignores `_hook` and increments an atomic counter.
unsafe extern "C" fn record_removed(_hook: *mut SpaHook) {
    REMOVED_CALLS.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn spa_hook_remove_handles_zeroed_and_linked_list() {
    let mut zeroed = SpaHook::zeroed();
    // SAFETY: `zeroed` is a live, aligned, zero-initialized `SpaHook`.
    unsafe {
        spa_hook_remove(&raw mut zeroed);
    }
    assert!(zeroed.link.next.is_null());
    assert!(zeroed.link.prev.is_null());

    // Build a 3-node intrusive doubly-linked list: head <-> hook <-> tail.
    // Perform all pointer links/checks through single stable raw pointers so
    // direct writes to stack locals do not pop raw-pointer Stacked Borrows tags.
    let mut head = SpaList {
        next: ptr::null_mut(),
        prev: ptr::null_mut(),
    };
    let mut tail = SpaList {
        next: ptr::null_mut(),
        prev: ptr::null_mut(),
    };
    let mut hook = SpaHook::zeroed();
    let head_ptr = &raw mut head;
    let tail_ptr = &raw mut tail;
    let hook_ptr = &raw mut hook;

    let before = REMOVED_CALLS.load(Ordering::SeqCst);
    // SAFETY:
    // `head_ptr`, `tail_ptr`, and `hook_ptr` are live, aligned, exclusively
    // owned stack allocations. All list links and `spa_hook_remove` operate
    // through these same pointers without creating conflicting references.
    unsafe {
        let hook_link = &raw mut (*hook_ptr).link;
        (*hook_link).prev = head_ptr;
        (*hook_link).next = tail_ptr;
        (*hook_ptr).removed = Some(record_removed);
        (*head_ptr).next = hook_link;
        (*tail_ptr).prev = hook_link;

        spa_hook_remove(hook_ptr);

        assert_eq!(REMOVED_CALLS.load(Ordering::SeqCst), before + 1);
        assert_eq!((*head_ptr).next, tail_ptr);
        assert_eq!((*tail_ptr).prev, head_ptr);
        assert!((*hook_ptr).link.next.is_null());
        assert!((*hook_ptr).link.prev.is_null());
        assert!((*hook_ptr).removed.is_none());

        // Second call must be an idempotent no-op.
        spa_hook_remove(hook_ptr);
    }
    assert_eq!(REMOVED_CALLS.load(Ordering::SeqCst), before + 1);
}

#[test]
fn pipewire_abi_constants_match_expected_values() {
    assert_eq!(PW_DIRECTION_INPUT, 0);
    assert_eq!(PW_DIRECTION_OUTPUT, 1);
    assert_eq!(PW_ID_ANY, u32::MAX);
    assert_eq!(PW_STREAM_FLAG_AUTOCONNECT, 1);
    assert_eq!(PW_STREAM_FLAG_INACTIVE, 2);
    assert_eq!(PW_STREAM_FLAG_MAP_BUFFERS, 4);
    assert_eq!(PW_STREAM_FLAG_RT_PROCESS, 16);
    assert_eq!(PW_STREAM_STATE_ERROR, -1);
    assert_eq!(PW_STREAM_STATE_UNCONNECTED, 0);
    assert_eq!(PW_STREAM_STATE_CONNECTING, 1);
    assert_eq!(PW_STREAM_STATE_PAUSED, 2);
    assert_eq!(PW_STREAM_STATE_STREAMING, 3);
}
