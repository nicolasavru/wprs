// Copyright 2024 Google LLC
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

#[test]
fn test_frame_backpressure_credits_fifo_dedup_and_reset() {
    let mut bp = FrameBackpressure::new(3);
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);
    let s3 = WlSurfaceId(3);

    assert!(bp.has_credit());
    assert_eq!(bp.in_flight_count(), 0);

    let seq1 = bp.allocate_seq();
    let seq2 = bp.allocate_seq();
    let seq3 = bp.allocate_seq();
    assert_eq!((seq1, seq2, seq3), (1, 2, 3));
    assert!(!bp.has_credit());
    assert_eq!(bp.in_flight_count(), 3);

    // Stale/unknown ack is ignored.
    assert!(!bp.ack(999));
    assert!(!bp.has_credit());

    // Deferring deduplicates while preserving fair FIFO arrival order.
    bp.defer(s1);
    bp.defer(s2);
    bp.defer(s1);
    bp.defer(s3);
    assert_eq!(bp.deferred_len(), 3);
    assert!(bp.is_deferred(s1));
    assert!(bp.remove_deferred(s2));
    assert!(!bp.remove_deferred(s2));
    assert_eq!(bp.deferred_len(), 2);
    assert_eq!(bp.pop_deferred(), Some(s1));
    assert_eq!(bp.pop_deferred(), Some(s3));
    assert_eq!(bp.pop_deferred(), None);

    // Valid ack frees credit once; duplicate ack is ignored.
    assert!(bp.ack(seq2));
    assert!(bp.has_credit());
    assert_eq!(bp.in_flight_count(), 2);
    assert!(!bp.ack(seq2));

    // Reset clears in-flight and deferred state without reusing old seqs.
    bp.defer(s1);
    bp.reset();
    assert_eq!(bp.in_flight_count(), 0);
    assert_eq!(bp.deferred_len(), 0);
    assert!(!bp.ack(seq1));
    assert!(bp.allocate_seq() > seq3);
}

#[test]
fn test_pending_damage_merge_cap_and_full() {
    let mut damage = PendingDamage::default();
    assert_eq!(damage.take_rects(), None);

    let r1 = Rectangle::new(0, 0, 8, 8);
    let r2 = Rectangle::new(8, 8, 8, 8);
    damage.merge(vec![r1]);
    damage.merge(vec![r2]);
    assert_eq!(damage.take_rects(), Some(vec![r1, r2]));
    assert_eq!(damage.take_rects(), None);

    // Reaching `SENT_DAMAGE_LIMIT` promotes to `Full` (`None`).
    damage.merge(vec![r1; constants::SENT_DAMAGE_LIMIT]);
    assert_eq!(damage.take_rects(), None);

    // Explicit `mark_full` stays full even after further merges.
    damage.merge(vec![r1]);
    damage.mark_full();
    damage.merge(vec![r2]);
    assert_eq!(damage.take_rects(), None);
}

#[test]
fn test_server_heartbeat_state() {
    let timeout = Duration::from_secs(20);
    let t0 = Instant::now();
    let mut hb = ServerHeartbeatState::new(timeout);
    assert!(!hb.is_stalled(t0 + timeout));

    hb.on_connected(t0);
    assert!(!hb.is_stalled(t0 + timeout - Duration::from_millis(1)));
    assert!(hb.is_stalled(t0 + timeout));

    let t1 = t0 + Duration::from_secs(12);
    hb.on_activity(t1);
    assert!(!hb.is_stalled(t0 + timeout));
    assert!(hb.is_stalled(t1 + timeout));

    hb.on_disconnected();
    assert!(!hb.is_stalled(t1 + timeout + Duration::from_secs(60)));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_compress_dormant_shadows_timeout_ordering_batch_cap_and_incompressible() {
    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_server::Display;

    use crate::filtering::MIN_DORMANT_COMPRESS_BYTES;
    use crate::serialization::wayland::BufferFormat;

    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        false,
        Duration::from_millis(16),
        false,
    );

    let big_meta = BufferMetadata {
        width: 512,
        height: 512,
        stride: 512 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let tiny_meta = BufferMetadata {
        width: 64,
        height: 64,
        stride: 64 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let make_compressible = |seed: u8| {
        let mut v = vec![0u8; MIN_DORMANT_COMPRESS_BYTES];
        for (i, b) in v.iter_mut().enumerate() {
            *b = seed.wrapping_add(((i / 256) & 0xFF) as u8);
        }
        ShadowBuffer::from_pixels(v)
    };
    let make_noise = || {
        let mut v = vec![0u8; MIN_DORMANT_COMPRESS_BYTES];
        let mut prng = 0x9E37_79B9_7F4A_7C15u64;
        for chunk in v.as_chunks_mut::<8>().0 {
            prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = prng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            chunk.copy_from_slice(&z.to_le_bytes());
        }
        ShadowBuffer::from_pixels(v)
    };

    let t0 = Instant::now();
    let s_noise = WlSurfaceId(1); // oldest (t0) — incompressible
    let s_old = WlSurfaceId(2); // second oldest (t0 + 1s)
    let s_mid = WlSurfaceId(3); // third oldest (t0 + 2s)
    let s_fresh = WlSurfaceId(4); // active (t0 + 25s)
    let s_tiny = WlSurfaceId(5); // tiny (< 1 MiB, oldest)

    state.synced_buffers.insert(
        s_noise,
        SyncedSurfaceBuffer {
            metadata: big_meta,
            shadow: make_noise(),
            last_active: t0,
        },
    );
    state.synced_buffers.insert(
        s_old,
        SyncedSurfaceBuffer {
            metadata: big_meta,
            shadow: make_compressible(1),
            last_active: t0 + Duration::from_secs(1),
        },
    );
    state.synced_buffers.insert(
        s_mid,
        SyncedSurfaceBuffer {
            metadata: big_meta,
            shadow: make_compressible(2),
            last_active: t0 + Duration::from_secs(2),
        },
    );
    state.synced_buffers.insert(
        s_fresh,
        SyncedSurfaceBuffer {
            metadata: big_meta,
            shadow: make_compressible(3),
            last_active: t0 + Duration::from_secs(25),
        },
    );
    state.synced_buffers.insert(
        s_tiny,
        SyncedSurfaceBuffer {
            metadata: tiny_meta,
            shadow: ShadowBuffer::from_pixels(vec![0x42u8; 64 * 64 * 4]),
            last_active: t0,
        },
    );

    // Before idle timeout: nothing compressed.
    let t_early = t0 + constants::DORMANT_SHADOW_IDLE_TIMEOUT - Duration::from_secs(1);
    assert_eq!(state.compress_dormant_shadows(t_early), 0);

    // Tick 1 at `t0 + 35s`: oldest 2 eligible surfaces (`s_noise`, `s_old`) are
    // attempted (`MAX_DORMANT_COMPRESS_PER_TICK == 2`). `s_noise` is marked
    // incompressible and stays raw; `s_old` compresses; `s_mid` waits for tick 2;
    // `s_fresh` is not yet idle; `s_tiny` is always skipped.
    let t1 = t0 + constants::DORMANT_SHADOW_IDLE_TIMEOUT + Duration::from_secs(5);
    assert_eq!(state.compress_dormant_shadows(t1), 1);
    assert!(!state.synced_buffers[&s_noise].shadow.is_compressed());
    assert!(
        !state.synced_buffers[&s_noise]
            .shadow
            .is_dormant_compressible()
    );
    assert!(state.synced_buffers[&s_old].shadow.is_compressed());
    assert!(!state.synced_buffers[&s_mid].shadow.is_compressed());
    assert!(!state.synced_buffers[&s_fresh].shadow.is_compressed());
    assert!(!state.synced_buffers[&s_tiny].shadow.is_compressed());

    // Tick 2 at `t1`: `s_noise` is skipped (already marked incompressible),
    // so `s_mid` compresses cleanly.
    assert_eq!(state.compress_dormant_shadows(t1), 1);
    assert!(state.synced_buffers[&s_mid].shadow.is_compressed());
    assert!(!state.synced_buffers[&s_fresh].shadow.is_compressed());

    // Tick 3 at `t1`: no eligible surfaces left until `s_fresh` ages out.
    assert_eq!(state.compress_dormant_shadows(t1), 0);

    // Once `s_fresh` reaches `DORMANT_SHADOW_IDLE_TIMEOUT`, it compresses too;
    // `s_tiny` stays raw forever.
    let t2 = t0 + Duration::from_secs(25) + constants::DORMANT_SHADOW_IDLE_TIMEOUT;
    assert_eq!(state.compress_dormant_shadows(t2), 1);
    assert!(state.synced_buffers[&s_fresh].shadow.is_compressed());
    assert!(!state.synced_buffers[&s_tiny].shadow.is_compressed());
}
