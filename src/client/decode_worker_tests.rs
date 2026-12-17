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

use super::*;

fn assert_send<T: Send>() {}

#[test]
fn test_decode_worker_types_are_send() {
    assert_send::<ShmSlotPool>();
    assert_send::<RemoteBuffer>();
    assert_send::<ShardingDecompressor>();
    assert_send::<filtering::ClientTileCache>();
    assert_send::<DecodeCommand>();
    assert_send::<DecodeResult>();
}

#[test]
fn test_video_decoder_lru_eviction_touch_replace_and_client_drop() {
    let cs = |c: u64, s: u64| ClientSurface {
        client: ClientId(c),
        surface: WlSurfaceId(s),
    };
    let mut lru = VideoDecoderLru::new(MAX_RESIDENT_VIDEO_DECODERS);
    assert!(lru.is_empty());

    for s in 0..MAX_RESIDENT_VIDEO_DECODERS as u64 {
        assert_eq!(lru.insert(cs(1, s), s), 0);
    }
    assert_eq!(lru.len(), MAX_RESIDENT_VIDEO_DECODERS);

    // Touch surface 0 so surface 1 becomes the least-recently-used victim.
    assert_eq!(lru.get_mut_touch(&cs(1, 0)).copied(), Some(0));
    // Replacing an existing entry drops 1 value and must NOT evict surface 1.
    assert_eq!(lru.insert(cs(1, 2), 200), 1);
    assert_eq!(lru.get(&cs(1, 1)), Some(&1));

    // Inserting a new surface evicts surface 1 (oldest untouched), keeping 0.
    assert_eq!(lru.insert(cs(2, 99), 99), 1);
    assert_eq!(lru.len(), MAX_RESIDENT_VIDEO_DECODERS);
    assert_eq!(lru.get(&cs(1, 1)), None);
    assert_eq!(lru.get(&cs(1, 0)), Some(&0));
    assert_eq!(lru.get(&cs(2, 99)), Some(&99));

    // Dropping client 1 removes all its remaining entries and keeps client 2.
    assert_eq!(
        lru.retain_client_not(ClientId(1)),
        MAX_RESIDENT_VIDEO_DECODERS - 1
    );
    assert_eq!(lru.len(), 1);
    assert_eq!(lru.get(&cs(2, 99)), Some(&99));

    assert!(lru.remove(&cs(2, 99)));
    assert!(!lru.remove(&cs(2, 99)));
    assert!(lru.is_empty());

    assert_eq!(lru.insert(cs(3, 1), 1), 0);
    assert_eq!(lru.clear(), 1);
    assert!(lru.is_empty());
}
