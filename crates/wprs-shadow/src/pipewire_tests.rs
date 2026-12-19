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

use super::*;
use crate::pipewire_abi::SpaBuffer;
use crate::pipewire_abi::SpaChunk;
use crate::pipewire_abi::SpaData;
use crate::pipewire_abi::SpaMeta;
use crate::spa_pod::SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE;

#[test]
fn select_stream_target_prefers_valid_object_serial_and_rejects_invalid_low32() {
    assert_eq!(
        select_stream_target(42, Some(99)),
        StreamTarget::ObjectSerial(99)
    );
    assert_eq!(
        select_stream_target(42, None),
        StreamTarget::LegacyNodeId(42)
    );
    assert_eq!(
        select_stream_target(42, Some(u64::from(SPA_ID_INVALID))),
        StreamTarget::LegacyNodeId(42)
    );
    // High 32 bits non-zero, low 32 bits equal to SPA_ID_INVALID -> still falls back.
    assert_eq!(
        select_stream_target(42, Some(0x0001_0000_ffff_ffff)),
        StreamTarget::LegacyNodeId(42)
    );
}

#[test]
fn drain_to_latest_requeues_superseded_and_corrupted_buffers() {
    let mut queue = VecDeque::from([(1, false), (2, true), (3, false), (4, false), (5, true)]);
    let mut requeued = Vec::new();
    let winner = drain_to_latest(
        || queue.pop_front(),
        |&(_, corrupted)| corrupted,
        |(id, _)| requeued.push(id),
    );
    assert_eq!(winner, Some((4, false)));
    assert_eq!(requeued, vec![2, 1, 3, 5]);
}

#[test]
fn frame_deduplicator_skips_only_empty_damage_matching_pts_in_same_epoch() {
    let mut dedup = FrameDeduplicator::default();
    assert!(!dedup.should_skip(1, Some(100), true, true));
    // Same epoch, empty damage, same PTS -> skip.
    assert!(dedup.should_skip(1, Some(100), true, true));
    // Non-empty damage with same PTS -> do not skip.
    assert!(!dedup.should_skip(1, Some(100), true, false));
    // No damage metadata at all -> do not skip.
    assert!(!dedup.should_skip(1, Some(100), false, true));
    // New PTS -> do not skip, then repeat skips.
    assert!(!dedup.should_skip(1, Some(200), true, true));
    assert!(dedup.should_skip(1, Some(200), true, true));
    // Format epoch change resets baseline.
    assert!(!dedup.should_skip(2, Some(200), true, true));
    dedup.reset();
    assert!(!dedup.should_skip(2, Some(200), true, true));
}

#[test]
fn synthetic_pw_buffer_corruption_and_timeline_flags_are_miri_safe() {
    let mut chunk = SpaChunk {
        offset: 0,
        size: 16,
        stride: 8,
        flags: 0,
    };
    let mut data = SpaData {
        data_type: SPA_DATA_DMA_BUF,
        flags: 0,
        fd: -1,
        mapoffset: 0,
        maxsize: 16,
        data: ptr::null_mut(),
        chunk: &raw mut chunk,
    };
    let mut timeline_bytes = [0u8; 24];
    timeline_bytes[0..4].copy_from_slice(&SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE.to_ne_bytes());
    let mut meta = SpaMeta {
        meta_type: SPA_META_SYNC_TIMELINE,
        size: 24,
        data: timeline_bytes.as_mut_ptr().cast::<c_void>(),
    };
    let mut spa_buf = SpaBuffer {
        n_metas: 1,
        n_datas: 1,
        metas: &raw mut meta,
        datas: &raw mut data,
    };
    let mut pw_buf = PwBuffer {
        buffer: &raw mut spa_buf,
        user_data: ptr::null_mut(),
        size: 0,
        requested: 0,
        time: 0,
    };

    let buf_nn = NonNull::from(&mut pw_buf);
    assert!(!buffer_is_corrupted(buf_nn));
    assert_eq!(
        read_buffer_timeline_flags(buf_nn),
        Some(SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE)
    );
    update_buffer_timeline_flags(buf_nn, 0);
    assert_eq!(read_buffer_timeline_flags(buf_nn), Some(0));

    // SAFETY:
    // `data.chunk` points to the live stack-allocated `chunk` above and no
    // reference to `chunk` exists while mutating through the same pointer tag.
    unsafe {
        (*data.chunk).flags = SPA_CHUNK_FLAG_CORRUPTED;
    }
    assert!(buffer_is_corrupted(buf_nn));
}
