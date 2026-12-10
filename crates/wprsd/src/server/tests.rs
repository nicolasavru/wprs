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
fn test_frame_backpressure_credits_and_fifo_dedup() {
    let t0 = Instant::now();
    let mut bp = FrameBackpressure::new(3);
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);
    let s3 = WlSurfaceId(3);
    let equal_prio = |_| DeferredPriority {
        is_focused_tree: false,
        damage_area_px: 1_000,
    };

    assert!(bp.has_credit(None));
    assert_eq!(bp.in_flight_count(), 0);
    assert_eq!(bp.in_flight_wire_bytes(), 0);

    let seq1 = bp.allocate_seq(s1, t0);
    let seq2 = bp.allocate_seq(s2, t0 + Duration::from_millis(5));
    let seq3 = bp.allocate_seq(s3, t0 + Duration::from_millis(10));
    assert_eq!((seq1, seq2, seq3), (1, 2, 3));
    assert!(!bp.has_credit(None));
    assert_eq!(bp.in_flight_count(), 3);
    assert_eq!(
        bp.oldest_in_flight_age(t0 + Duration::from_millis(25)),
        Some(Duration::from_millis(25))
    );

    // Stale/unknown ack is ignored.
    assert_eq!(
        bp.ack(999, t0 + Duration::from_millis(15)),
        AckOutcome::Unknown
    );
    assert!(!bp.has_credit(None));

    // Deferring deduplicates while preserving FIFO arrival order on equal priority.
    bp.defer(s1);
    bp.defer(s2);
    bp.defer(s1);
    bp.defer(s3);
    assert_eq!(bp.deferred_len(), 3);
    assert!(bp.is_deferred(s1));
    assert!(bp.remove_deferred(s2));
    assert!(!bp.remove_deferred(s2));
    assert_eq!(bp.deferred_len(), 2);
    assert_eq!(bp.pop_deferred_prioritized(equal_prio), Some(s1));
    assert_eq!(bp.pop_deferred_prioritized(equal_prio), Some(s3));
    assert_eq!(bp.pop_deferred_prioritized(equal_prio), None);

    // Ordering A: `EncodeJobDone::wire_bytes` arrives before `FrameAck`,
    // stripping Phase-B encode duration (`encode_done_at`) from delivery RTT.
    let enc2_done = t0 + Duration::from_millis(8);
    assert_eq!(bp.record_wire_bytes(seq2, 42_000, enc2_done), None);
    assert_eq!(bp.in_flight_wire_bytes(), 42_000);
    let ack2_at = t0 + Duration::from_millis(30);
    assert_eq!(
        bp.ack(seq2, ack2_at),
        AckOutcome::Acked {
            surface_id: s2,
            sample: Some(FrameDeliverySample {
                sent_at: enc2_done,
                ack_at: ack2_at,
                wire_bytes: 42_000,
                in_flight_before_ack: 3,
            }),
        }
    );
    assert!(bp.has_credit(None));
    assert_eq!(bp.in_flight_count(), 2);
    assert_eq!(bp.in_flight_wire_bytes(), 0);
    // Duplicate ack is ignored.
    assert_eq!(bp.ack(seq2, ack2_at), AckOutcome::Unknown);

    // Ordering B (fast localhost): `FrameAck` arrives before `EncodeJobDone::wire_bytes`.
    let ack1_at = t0 + Duration::from_millis(35);
    assert_eq!(
        bp.ack(seq1, ack1_at),
        AckOutcome::Acked {
            surface_id: s1,
            sample: None,
        }
    );
    assert_eq!(bp.in_flight_count(), 1);
    let enc1_done = t0 + Duration::from_millis(2);
    assert_eq!(
        bp.record_wire_bytes(seq1, 88_000, enc1_done),
        Some(FrameDeliverySample {
            sent_at: enc1_done,
            ack_at: ack1_at,
            wire_bytes: 88_000,
            in_flight_before_ack: 2,
        })
    );
    assert_eq!(bp.in_flight_wire_bytes(), 0);
    // Duplicate late wire-bytes report for already-paired seq is ignored.
    assert_eq!(bp.record_wire_bytes(seq1, 88_000, enc1_done), None);
}

#[test]
fn test_frame_backpressure_focused_first_smallest_damage_and_fifo() {
    let mut bp = FrameBackpressure::new(3);
    let bg_large = WlSurfaceId(1);
    let bg_small = WlSurfaceId(2);
    let bg_small_later = WlSurfaceId(3);
    let fg_large = WlSurfaceId(4);
    let fg_small = WlSurfaceId(5);

    for sid in [bg_large, bg_small, bg_small_later, fg_large, fg_small] {
        bp.defer(sid);
    }

    let prio = |sid: WlSurfaceId| match sid {
        s if s == bg_large => DeferredPriority {
            is_focused_tree: false,
            damage_area_px: 1920 * 1080,
        },
        s if s == bg_small => DeferredPriority {
            is_focused_tree: false,
            damage_area_px: 64 * 64,
        },
        s if s == bg_small_later => DeferredPriority {
            is_focused_tree: false,
            damage_area_px: 64 * 64,
        },
        s if s == fg_large => DeferredPriority {
            is_focused_tree: true,
            damage_area_px: 512 * 512,
        },
        s if s == fg_small => DeferredPriority {
            is_focused_tree: true,
            damage_area_px: 32 * 32,
        },
        _ => unreachable!(),
    };

    // Focused tree beats unfocused even when unfocused has smaller damage;
    // within focused tree, smaller damage wins first.
    assert_eq!(bp.pop_deferred_prioritized(prio), Some(fg_small));
    assert_eq!(bp.pop_deferred_prioritized(prio), Some(fg_large));
    // Among unfocused surfaces, smallest damage wins, tie-broken by FIFO order.
    assert_eq!(bp.pop_deferred_prioritized(prio), Some(bg_small));
    assert_eq!(bp.pop_deferred_prioritized(prio), Some(bg_small_later));
    assert_eq!(bp.pop_deferred_prioritized(prio), Some(bg_large));
    assert_eq!(bp.pop_deferred_prioritized(prio), None);
}

#[test]
fn test_frame_backpressure_starvation_prevention() {
    let mut bp = FrameBackpressure::new(3);
    let bg_a = WlSurfaceId(10);
    let bg_b = WlSurfaceId(11);
    let focused = WlSurfaceId(20);

    let prio = |sid: WlSurfaceId| {
        if sid == focused {
            DeferredPriority {
                is_focused_tree: true,
                damage_area_px: 32 * 32,
            }
        } else {
            DeferredPriority {
                is_focused_tree: false,
                damage_area_px: 1920 * 1080,
            }
        }
    };

    // Continuous focused commits skip `bg_a` up to `MAX_DEFERRED_SKIPS` times,
    // then `bg_a` is promoted ahead of `focused`.
    bp.defer(bg_a);
    for _ in 0..MAX_DEFERRED_SKIPS {
        bp.defer(focused);
        assert_eq!(bp.pop_deferred_prioritized(prio), Some(focused));
        assert!(bp.is_deferred(bg_a));
    }
    bp.defer(focused);
    assert_eq!(bp.pop_deferred_prioritized(prio), Some(bg_a));
    assert_eq!(bp.pop_deferred_prioritized(prio), Some(focused));
    assert_eq!(bp.deferred_len(), 0);

    // Two background surfaces queued together both drain in bounded FIFO order
    // under continuous focused commits.
    bp.defer(bg_a);
    bp.defer(bg_b);
    for _ in 0..MAX_DEFERRED_SKIPS {
        bp.defer(focused);
        assert_eq!(bp.pop_deferred_prioritized(prio), Some(focused));
    }
    bp.defer(focused);
    assert_eq!(bp.pop_deferred_prioritized(prio), Some(bg_a));
    assert_eq!(bp.pop_deferred_prioritized(prio), Some(bg_b));
    assert_eq!(bp.pop_deferred_prioritized(prio), Some(focused));
    assert_eq!(bp.deferred_len(), 0);
}

#[test]
fn test_frame_backpressure_wire_byte_cap_and_non_deadlock() {
    let t0 = Instant::now();
    let mut bp = FrameBackpressure::new(3);
    let sid = WlSurfaceId(1);
    let wan_budget = Some(40_000u64); // 10 Mbps * 32 ms

    // Min-1-frame invariant: empty `in_flight` ALWAYS has credit even under a
    // tiny byte budget so a single 2 MiB frame never deadlocks.
    assert!(bp.has_credit(Some(1)));
    assert!(bp.has_credit(wan_budget));

    // Dispatch a 2 MiB frame: once `wire_bytes` is recorded, a 2nd frame is
    // blocked even though `in_flight_count == 1 < max_in_flight (3)`.
    let seq1 = bp.allocate_seq(sid, t0);
    assert_eq!(
        bp.record_wire_bytes(seq1, 2_000_000, t0 + Duration::from_millis(5)),
        None
    );
    assert_eq!(bp.in_flight_count(), 1);
    assert_eq!(bp.in_flight_wire_bytes(), 2_000_000);
    assert!(!bp.has_credit(wan_budget));
    // Unconstrained (None) or 10 Gbps localhost budget still grants credit.
    assert!(bp.has_credit(None));
    assert!(bp.has_credit(Some(40_000_000)));

    // Acking the 2 MiB frame releases credit immediately.
    assert!(matches!(
        bp.ack(seq1, t0 + Duration::from_millis(200)),
        AckOutcome::Acked {
            surface_id,
            sample: Some(_),
        } if surface_id == sid
    ));
    assert_eq!(bp.in_flight_wire_bytes(), 0);
    assert!(bp.has_credit(wan_budget));

    // Small frames under the byte budget pipeline up to `max_in_flight` (3).
    let s1 = bp.allocate_seq(sid, t0 + Duration::from_millis(210));
    let _ = bp.record_wire_bytes(s1, 15_000, t0 + Duration::from_millis(211));
    assert!(bp.has_credit(wan_budget));
    let s2 = bp.allocate_seq(sid, t0 + Duration::from_millis(212));
    let _ = bp.record_wire_bytes(s2, 15_000, t0 + Duration::from_millis(213));
    assert_eq!(bp.in_flight_wire_bytes(), 30_000);
    assert!(bp.has_credit(wan_budget));
    let s3 = bp.allocate_seq(sid, t0 + Duration::from_millis(214));
    let _ = bp.record_wire_bytes(s3, 5_000, t0 + Duration::from_millis(215));
    // Still under byte budget (35_000 < 40_000), but `max_in_flight == 3` caps it.
    assert!(!bp.has_credit(wan_budget));

    // Drain small frames, then verify partial ACK stays blocked if remaining
    // frame still exceeds budget.
    for seq in [s1, s2, s3] {
        assert!(matches!(
            bp.ack(seq, t0 + Duration::from_millis(230)),
            AckOutcome::Acked {
                surface_id,
                sample: Some(_),
            } if surface_id == sid
        ));
    }
    let small = bp.allocate_seq(sid, t0 + Duration::from_millis(240));
    let _ = bp.record_wire_bytes(small, 15_000, t0 + Duration::from_millis(241));
    assert!(bp.has_credit(wan_budget));
    let big = bp.allocate_seq(sid, t0 + Duration::from_millis(242));
    let _ = bp.record_wire_bytes(big, 60_000, t0 + Duration::from_millis(243));
    assert_eq!(bp.in_flight_wire_bytes(), 75_000);
    assert!(!bp.has_credit(wan_budget));

    let _ = bp.ack(small, t0 + Duration::from_millis(260));
    assert_eq!(bp.in_flight_wire_bytes(), 60_000);
    assert!(!bp.has_credit(wan_budget));

    let _ = bp.ack(big, t0 + Duration::from_millis(320));
    assert_eq!(bp.in_flight_wire_bytes(), 0);
    assert!(bp.has_credit(wan_budget));
}

#[test]
fn test_frame_backpressure_per_surface_in_flight_tracking() {
    let t0 = Instant::now();
    let mut bp = FrameBackpressure::new(3);
    let s1 = WlSurfaceId(10);
    let s2 = WlSurfaceId(20);
    let s3 = WlSurfaceId(30);

    assert!(!bp.has_in_flight_for_surface(s1));
    assert!(!bp.has_in_flight_for_surface(s2));
    assert!(!bp.has_in_flight_for_surface(s3));

    let seq1 = bp.allocate_seq(s1, t0);
    let seq2 = bp.allocate_seq(s1, t0 + Duration::from_millis(5));
    let seq3 = bp.allocate_local_shm_seq(s2, t0 + Duration::from_millis(10));
    assert!(bp.has_in_flight_for_surface(s1));
    assert!(bp.has_in_flight_for_surface(s2));
    assert!(!bp.has_in_flight_for_surface(s3));

    // Acknowledging one of two frames for `s1` leaves `s1` in flight.
    assert_eq!(
        bp.ack(seq1, t0 + Duration::from_millis(20)),
        AckOutcome::Acked {
            surface_id: s1,
            sample: None,
        }
    );
    assert!(bp.has_in_flight_for_surface(s1));
    assert!(bp.has_in_flight_for_surface(s2));

    // Cancelling the remaining failed encode clears `s1` without affecting `s2`.
    bp.cancel_seq(seq2);
    assert!(!bp.has_in_flight_for_surface(s1));
    assert!(bp.has_in_flight_for_surface(s2));

    // Acknowledging the local-SHM frame clears `s2`.
    assert_eq!(
        bp.ack(seq3, t0 + Duration::from_millis(30)),
        AckOutcome::Acked {
            surface_id: s2,
            sample: None,
        }
    );
    assert!(!bp.has_in_flight_for_surface(s2));
    assert_eq!(
        bp.ack(seq3, t0 + Duration::from_millis(35)),
        AckOutcome::Unknown
    );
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
    assert_eq!(damage.estimated_area_px(Some((800, 600))), 800 * 600);
    assert_eq!(damage.estimated_area_px(None), u64::MAX);
    assert_eq!(damage.take_rects(), None);

    // `PendingDamage::None` uses full buffer area (or `u64::MAX` when unknown).
    assert_eq!(damage.estimated_area_px(Some((320, 240))), 320 * 240);
    assert_eq!(damage.estimated_area_px(None), u64::MAX);

    // Overlapping partial rects clamp to the full buffer area.
    damage.merge(vec![
        Rectangle::new(0, 0, 100, 100),
        Rectangle::new(0, 0, 100, 100),
    ]);
    assert_eq!(damage.estimated_area_px(Some((120, 120))), 120 * 120);
    assert_eq!(damage.estimated_area_px(Some((500, 500))), 20_000);
    assert_eq!(damage.estimated_area_px(None), 20_000);
}

#[test]
fn test_server_heartbeat_state() {
    let timeout = Duration::from_secs(20);
    let t0 = BootTime::from_duration(Duration::from_secs(100));
    let mut hb = ServerHeartbeatState::new(timeout, t0);
    assert!(!hb.is_stalled(t0 + timeout - Duration::from_millis(1)));
    assert!(hb.is_stalled(t0 + timeout));

    let t1 = t0 + Duration::from_secs(12);
    hb.on_activity(t1);
    assert!(!hb.is_stalled(t0 + timeout));
    assert!(hb.is_stalled(t1 + timeout));

    // Multi-hour suspend jump on `CLOCK_BOOTTIME` immediately marks peer stalled.
    hb.on_activity(t1);
    assert!(hb.is_stalled(t1 + Duration::from_secs(3600)));
}

#[test]
fn test_client_session_remove_surface_and_pruning() {
    use wprs_proto::serialization::wayland::BufferFormat;

    let t0 = Instant::now();
    let mut session = ClientSession::new(
        7,
        BootTime::from_duration(Duration::from_secs(10)),
        AdaptiveHybridConfig::default(),
        CompressionMode::Lossless,
        4,
        60,
        None,
        Vec::new(),
        false,
        #[cfg(feature = "av1")]
        &wprs_proto::args::VideoModeConfig::default(),
    );
    let s1 = WlSurfaceId(10);
    let s2 = WlSurfaceId(20);
    let meta = BufferMetadata {
        width: 4,
        height: 4,
        stride: 16,
        format: BufferFormat::Xrgb8888,
    };
    let make_synced = || SyncedSurfaceBuffer {
        metadata: meta,
        shadow: ShadowBuffer::from_pixels(vec![0xAA; 64]),
        last_active: t0,
        degraded_quads: DegradedQuads::default(),
    };

    for sid in [s1, s2] {
        session.set_synced_buffer(sid, make_synced());
        session.record_pointer_hint(sid, (12.0, 34.0), 3.0, -4.0);
        session.sync_tree.mark_dirty_sync(sid);
        session.mark_surface_committed(sid);
        session.sync_tree.mark_deferred_ancestor(sid);
        assert!(!session.set_surface_paused(sid, true));
        assert!(session.set_surface_paused(sid, true));
        session.frame_backpressure.defer(sid);
    }
    session.last_pointer_pos = Some((s1, (12.0, 34.0)));
    assert_eq!(session.synced_buffer_count(), 2);

    // Removing `s1` atomically clears all per-surface state, sync-tree
    // membership, deferred queue membership, and matching `last_pointer_pos`
    // without disturbing `s2`.
    let removed = session.remove_surface(s1);
    assert!(removed.was_committed);
    assert!(removed.was_deferred);
    assert!(removed.held_frame_callbacks.is_none());
    assert!(!session.surfaces.contains_key(&s1));
    assert!(!session.has_synced_buffer(s1));
    assert_eq!(session.synced_buffer_count(), 1);
    assert!(!session.has_pending_pointer_hint(s1));
    assert!(!session.sync_tree.is_dirty_sync(s1));
    assert!(!session.is_surface_committed(s1));
    assert!(!session.sync_tree.is_deferred_ancestor(s1));
    assert!(!session.is_surface_paused(s1));
    assert!(!session.frame_backpressure.is_deferred(s1));
    assert_eq!(session.last_pointer_pos, None);

    // `s2` remains completely intact.
    assert!(session.has_synced_buffer(s2));
    assert!(session.has_pending_pointer_hint(s2));
    assert!(session.sync_tree.is_dirty_sync(s2));
    assert!(session.is_surface_committed(s2));
    assert!(session.sync_tree.is_deferred_ancestor(s2));
    assert!(session.is_surface_paused(s2));
    assert!(session.frame_backpressure.is_deferred(s2));

    // Removing a non-matching surface preserves `last_pointer_pos`.
    session.last_pointer_pos = Some((s2, (5.0, 6.0)));
    let removed_again = session.remove_surface(s1);
    assert!(!removed_again.was_committed);
    assert!(!removed_again.was_deferred);
    assert_eq!(session.last_pointer_pos, Some((s2, (5.0, 6.0))));

    // Clearing every individual field prunes the empty `SessionSurfaceState`
    // entry from `session.surfaces`; `paused = true` alone keeps the entry alive.
    let (synced, hint) = session.take_buffer_encode_inputs(s2);
    assert!(synced.is_some());
    assert!(hint.is_some());
    assert_eq!(session.synced_buffer_count(), 0);
    session.sync_tree.clear_dirty_sync(s2);
    session.clear_surface_committed(s2);
    session.sync_tree.clear_deferred_ancestor(s2);
    assert!(
        session.surfaces.contains_key(&s2),
        "paused = true must prevent SessionSurfaceState from being pruned"
    );
    assert!(!session.surfaces[&s2].is_empty());
    assert!(session.set_surface_paused(s2, false));
    assert!(!session.set_surface_paused(s2, false));
    assert!(
        !session.surfaces.contains_key(&s2),
        "clearing all fields must prune the empty SessionSurfaceState entry"
    );
}

#[test]
fn test_client_session_is_surface_paused_combines_session_locked_and_surface_paused() {
    let mut session = ClientSession::new(
        9,
        BootTime::from_duration(Duration::from_secs(10)),
        AdaptiveHybridConfig::default(),
        CompressionMode::Lossless,
        4,
        60,
        None,
        Vec::new(),
        false,
        #[cfg(feature = "av1")]
        &wprs_proto::args::VideoModeConfig::default(),
    );
    let s_visible = WlSurfaceId(1);
    let s_suspended = WlSurfaceId(2);
    let s_new = WlSurfaceId(3);

    assert!(!session.session_locked);
    assert!(!session.is_surface_paused(s_visible));
    assert!(!session.is_surface_paused(s_suspended));
    assert!(!session.is_surface_paused(s_new));

    // Per-surface pause affects only the paused surface.
    assert!(!session.set_surface_paused(s_suspended, true));
    assert!(!session.is_surface_paused(s_visible));
    assert!(session.is_surface_paused(s_suspended));
    assert!(!session.is_surface_paused(s_new));

    // Session lock pauses every existing and newly created surface while
    // preserving individual per-surface `paused` flags.
    session.session_locked = true;
    assert!(session.is_surface_paused(s_visible));
    assert!(session.is_surface_paused(s_suspended));
    assert!(session.is_surface_paused(s_new));

    // Clearing a per-surface flag while locked keeps it paused until unlock.
    assert!(session.set_surface_paused(s_suspended, false));
    assert!(session.is_surface_paused(s_suspended));

    // Re-marking `s_suspended` paused and unlocking resumes only non-suspended surfaces.
    assert!(!session.set_surface_paused(s_suspended, true));
    session.session_locked = false;
    assert!(!session.is_surface_paused(s_visible));
    assert!(session.is_surface_paused(s_suspended));
    assert!(!session.is_surface_paused(s_new));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_compress_dormant_shadows_timeout_ordering_batch_cap_and_incompressible() {
    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_server::Display;
    use speshka::filtering::MIN_DORMANT_COMPRESS_BYTES;
    use wprs_proto::serialization::wayland::BufferFormat;

    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let t0 = Instant::now();
    // With no active `ClientSession`, dormant sweep is a no-op.
    assert_eq!(
        state.compress_dormant_shadows(t0 + constants::DORMANT_SHADOW_IDLE_TIMEOUT),
        0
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

    let s_noise = WlSurfaceId(1); // oldest (t0) — incompressible
    let s_old = WlSurfaceId(2); // second oldest (t0 + 1s)
    let s_mid = WlSurfaceId(3); // third oldest (t0 + 2s)
    let s_fresh = WlSurfaceId(4); // active (t0 + 25s)
    let s_tiny = WlSurfaceId(5); // tiny (< 1 MiB, oldest)

    let mut session = ClientSession::new(
        1,
        BootTime::from_duration(Duration::from_secs(10)),
        AdaptiveHybridConfig::default(),
        CompressionMode::Lossless,
        4,
        60,
        None,
        Vec::new(),
        false,
        #[cfg(feature = "av1")]
        &wprs_proto::args::VideoModeConfig::default(),
    );
    session.set_synced_buffer(
        s_noise,
        SyncedSurfaceBuffer {
            metadata: big_meta,
            shadow: make_noise(),
            last_active: t0,
            degraded_quads: DegradedQuads::default(),
        },
    );
    session.set_synced_buffer(
        s_old,
        SyncedSurfaceBuffer {
            metadata: big_meta,
            shadow: make_compressible(1),
            last_active: t0 + Duration::from_secs(1),
            degraded_quads: DegradedQuads::default(),
        },
    );
    session.set_synced_buffer(
        s_mid,
        SyncedSurfaceBuffer {
            metadata: big_meta,
            shadow: make_compressible(2),
            last_active: t0 + Duration::from_secs(2),
            degraded_quads: DegradedQuads::default(),
        },
    );
    session.set_synced_buffer(
        s_fresh,
        SyncedSurfaceBuffer {
            metadata: big_meta,
            shadow: make_compressible(3),
            last_active: t0 + Duration::from_secs(25),
            degraded_quads: DegradedQuads::default(),
        },
    );
    session.set_synced_buffer(
        s_tiny,
        SyncedSurfaceBuffer {
            metadata: tiny_meta,
            shadow: ShadowBuffer::from_pixels(vec![0x42u8; 64 * 64 * 4]),
            last_active: t0,
            degraded_quads: DegradedQuads::default(),
        },
    );
    state.session = Some(session);

    // Before idle timeout: nothing compressed.
    let t_early = t0 + constants::DORMANT_SHADOW_IDLE_TIMEOUT - Duration::from_secs(1);
    assert_eq!(state.compress_dormant_shadows(t_early), 0);

    // Tick 1 at `t0 + 35s`: oldest 2 eligible surfaces (`s_noise`, `s_old`) are
    // attempted (`MAX_DORMANT_COMPRESS_PER_TICK == 2`). `s_noise` is marked
    // incompressible and stays raw; `s_old` compresses; `s_mid` waits for tick 2;
    // `s_fresh` is not yet idle; `s_tiny` is always skipped.
    let t1 = t0 + constants::DORMANT_SHADOW_IDLE_TIMEOUT + Duration::from_secs(5);
    assert_eq!(state.compress_dormant_shadows(t1), 1);
    assert!(
        !state
            .session_ref()
            .synced_buffer(s_noise)
            .unwrap()
            .shadow
            .is_compressed()
    );
    assert!(
        !state
            .session_ref()
            .synced_buffer(s_noise)
            .unwrap()
            .shadow
            .is_dormant_compressible()
    );
    assert!(
        state
            .session_ref()
            .synced_buffer(s_old)
            .unwrap()
            .shadow
            .is_compressed()
    );
    assert!(
        !state
            .session_ref()
            .synced_buffer(s_mid)
            .unwrap()
            .shadow
            .is_compressed()
    );
    assert!(
        !state
            .session_ref()
            .synced_buffer(s_fresh)
            .unwrap()
            .shadow
            .is_compressed()
    );
    assert!(
        !state
            .session_ref()
            .synced_buffer(s_tiny)
            .unwrap()
            .shadow
            .is_compressed()
    );

    // Tick 2 at `t1`: `s_noise` is skipped (already marked incompressible),
    // so `s_mid` compresses cleanly.
    assert_eq!(state.compress_dormant_shadows(t1), 1);
    assert!(
        state
            .session_ref()
            .synced_buffer(s_mid)
            .unwrap()
            .shadow
            .is_compressed()
    );
    assert!(
        !state
            .session_ref()
            .synced_buffer(s_fresh)
            .unwrap()
            .shadow
            .is_compressed()
    );

    // Tick 3 at `t1`: no eligible surfaces left until `s_fresh` ages out.
    assert_eq!(state.compress_dormant_shadows(t1), 0);

    // Once `s_fresh` reaches `DORMANT_SHADOW_IDLE_TIMEOUT`, it compresses too;
    // `s_tiny` stays raw forever.
    let t2 = t0 + Duration::from_secs(25) + constants::DORMANT_SHADOW_IDLE_TIMEOUT;
    assert_eq!(state.compress_dormant_shadows(t2), 1);
    assert!(
        state
            .session_ref()
            .synced_buffer(s_fresh)
            .unwrap()
            .shadow
            .is_compressed()
    );
    assert!(
        !state
            .session_ref()
            .synced_buffer(s_tiny)
            .unwrap()
            .shadow
            .is_compressed()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_emits_systemd_status_on_connect_disconnect_and_stall() {
    use std::os::unix::net::UnixDatagram;

    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_server::Display;
    use wprs_proto::serialization::ClientAttachInfo;
    use wprs_proto::serialization::RecvType;
    use wprs_proto::systemd;

    let notify_path = std::env::temp_dir().join(format!(
        "wprs-server-status-{}-{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let receiver = UnixDatagram::bind(&notify_path).unwrap();
    receiver
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let recv_status = || {
        let mut buf = [0u8; 256];
        let n = receiver.recv(&mut buf).unwrap();
        String::from_utf8(buf[..n].to_vec()).unwrap()
    };

    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let (conn1, _rx1) = serializer.connect_test_client();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let notifier = SystemdNotifier::try_new(notify_path.as_os_str(), None).unwrap();
    state.set_systemd_notifier(notifier);

    // Connect emits attached status without a spurious detached message.
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    assert_eq!(
        recv_status(),
        format!("STATUS={}", systemd::STATUS_ATTACHED)
    );

    // Clean disconnect emits detached status.
    state.serializer.disconnect_test_client(conn1);
    state.handle_event(conn1, RecvType::Disconnected);
    assert_eq!(
        recv_status(),
        format!("STATUS={}", systemd::STATUS_DETACHED)
    );

    // Stall timeout also emits detached status.
    let (conn2, _rx2) = state.serializer.connect_test_client();
    state.handle_event(conn2, RecvType::Connected(ClientAttachInfo::default()));
    assert_eq!(
        recv_status(),
        format!("STATUS={}", systemd::STATUS_ATTACHED)
    );
    assert!(
        state.check_client_stall(
            BootTime::now() + constants::STALL_TIMEOUT + Duration::from_secs(1)
        )
    );
    assert_eq!(
        recv_status(),
        format!("STATUS={}", systemd::STATUS_DETACHED)
    );

    drop(receiver);
    _ = std::fs::remove_file(&notify_path);
}
