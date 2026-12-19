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

//! Zero-delay-leading-edge coalescing for outbound `Event::PointerFrame`
//! batches on `wprsc`.
//!
//! The first `Motion` or continuous `Axis` event after a quiet interval (or
//! after any barrier frame) forwards immediately with zero added latency.
//! Subsequent `Motion` events on the same surface within the active pacing
//! interval collapse to the latest position, and continuous `Axis` events merge
//! via [`AxisScroll::try_merge`]. Barrier frames (`Enter`, `Leave`, `Press`,
//! `Release`, `Axis` with `stop = true`, multi-kind/multi-surface frames, and
//! any frame on a pointer-constrained surface) flush pending state immediately
//! and pass through unmodified.

use std::time::Duration;
use std::time::Instant;

use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::wayland::AxisScroll;
use wprs_protocol::serialization::wayland::AxisSource;
use wprs_protocol::serialization::wayland::PointerEvent;
use wprs_protocol::serialization::wayland::PointerEventKind;
use wprs_protocol::serialization::wayland::WlSurfaceId;

pub(crate) const MOTION_INTERVAL_DRAGGING: Duration = Duration::from_millis(1);
pub(crate) const MOTION_INTERVAL_LAN: Duration = Duration::from_millis(2);
pub(crate) const MOTION_INTERVAL_WAN: Duration = Duration::from_millis(8);
pub(crate) const MOTION_INTERVAL_WAN_CONGESTED: Duration = Duration::from_millis(16);

pub(crate) const AXIS_INTERVAL_LAN: Duration = Duration::from_millis(4);
pub(crate) const AXIS_INTERVAL_WAN: Duration = Duration::from_millis(8);

/// Link and interaction state controlling [`PointerCoalescer`] intervals.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub(crate) struct PointerCoalesceContext {
    pub(crate) is_dragging: bool,
    pub(crate) is_wan: bool,
    pub(crate) uplink_congested: bool,
    pub(crate) pointer_constrained: bool,
}

impl PointerCoalesceContext {
    #[inline]
    pub(crate) const fn motion_interval(self) -> Duration {
        if self.is_dragging {
            MOTION_INTERVAL_DRAGGING
        } else if self.is_wan && self.uplink_congested {
            MOTION_INTERVAL_WAN_CONGESTED
        } else if self.is_wan {
            MOTION_INTERVAL_WAN
        } else {
            MOTION_INTERVAL_LAN
        }
    }

    #[inline]
    pub(crate) const fn axis_interval(self) -> Duration {
        if self.is_wan {
            AXIS_INTERVAL_WAN
        } else {
            AXIS_INTERVAL_LAN
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
enum PendingKind {
    Motion,
    Axis,
}

#[derive(Debug, Copy, Clone, PartialEq)]
struct PendingFrame {
    surface_id: WlSurfaceId,
    kind: PendingKind,
    event: PointerEvent,
    deadline: Instant,
}

/// Output of [`PointerCoalescer::push`]: frames to transmit immediately (in
/// strict arrival order) and an optional deadline for the single remaining
/// coalesced frame.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct CoalesceOutput {
    pub(crate) send_now: Vec<Vec<PointerEvent>>,
    pub(crate) flush_at: Option<Instant>,
}

/// Pure-Rust zero-delay-leading-edge coalescer for `PointerFrame` payloads.
#[derive(Debug, Default)]
pub(crate) struct PointerCoalescer {
    last_motion_send: Option<Instant>,
    last_axis_send: Option<Instant>,
    pending: Option<PendingFrame>,
}

fn single_surface_motion(events: &[PointerEvent]) -> Option<PointerEvent> {
    let first = events.first()?;
    if events.iter().all(|ev| {
        ev.surface_id == first.surface_id && matches!(ev.kind, PointerEventKind::Motion { .. })
    }) {
        events.last().copied()
    } else {
        None
    }
}

fn single_continuous_axis(
    events: &[PointerEvent],
) -> Option<(
    WlSurfaceId,
    Point<f64>,
    u32,
    AxisScroll,
    AxisScroll,
    Option<AxisSource>,
)> {
    let [
        PointerEvent {
            surface_id,
            position,
            kind:
                PointerEventKind::Axis {
                    time,
                    horizontal,
                    vertical,
                    source,
                },
        },
    ] = *events
    else {
        return None;
    };
    if horizontal.stop || vertical.stop {
        return None;
    }
    Some((surface_id, position, time, horizontal, vertical, source))
}

impl PointerCoalescer {
    fn take_pending_into(&mut self, out: &mut Vec<Vec<PointerEvent>>, now: Instant) {
        if let Some(pending) = self.pending.take() {
            match pending.kind {
                PendingKind::Motion => self.last_motion_send = Some(now),
                PendingKind::Axis => self.last_axis_send = Some(now),
            }
            out.push(vec![pending.event]);
        }
    }

    pub(crate) fn push(
        &mut self,
        events: Vec<PointerEvent>,
        ctx: PointerCoalesceContext,
        now: Instant,
    ) -> CoalesceOutput {
        let mut send_now = Vec::new();
        if events.is_empty() {
            return CoalesceOutput {
                send_now,
                flush_at: self.pending_deadline(),
            };
        }

        if !ctx.pointer_constrained {
            if let Some(ev) = single_surface_motion(&events) {
                let interval = ctx.motion_interval();
                if let Some(pending) = self.pending {
                    if pending.kind == PendingKind::Motion && pending.surface_id == ev.surface_id {
                        if self
                            .last_motion_send
                            .is_none_or(|t| now.saturating_duration_since(t) >= interval)
                        {
                            self.pending = None;
                            self.last_motion_send = Some(now);
                            send_now.push(vec![ev]);
                        } else {
                            self.pending = Some(PendingFrame {
                                surface_id: ev.surface_id,
                                kind: PendingKind::Motion,
                                event: ev,
                                deadline: pending.deadline.min(now + interval),
                            });
                        }
                        return CoalesceOutput {
                            send_now,
                            flush_at: self.pending_deadline(),
                        };
                    }
                    self.take_pending_into(&mut send_now, now);
                }

                if self
                    .last_motion_send
                    .is_none_or(|t| now.saturating_duration_since(t) >= interval)
                {
                    self.last_motion_send = Some(now);
                    send_now.push(vec![ev]);
                } else {
                    let deadline = self.last_motion_send.unwrap() + interval;
                    self.pending = Some(PendingFrame {
                        surface_id: ev.surface_id,
                        kind: PendingKind::Motion,
                        event: ev,
                        deadline,
                    });
                }
                return CoalesceOutput {
                    send_now,
                    flush_at: self.pending_deadline(),
                };
            }

            if let Some((surface_id, position, time, horizontal, vertical, source)) =
                single_continuous_axis(&events)
            {
                let interval = ctx.axis_interval();
                if let Some(pending) = self.pending {
                    if let (
                        PendingKind::Axis,
                        PointerEventKind::Axis {
                            horizontal: ph,
                            vertical: pv,
                            source: psrc,
                            ..
                        },
                    ) = (pending.kind, pending.event.kind)
                        && pending.surface_id == surface_id
                        && psrc == source
                        && let (Some(mh), Some(mv)) =
                            (ph.try_merge(horizontal), pv.try_merge(vertical))
                    {
                        let merged = PointerEvent {
                            surface_id,
                            position,
                            kind: PointerEventKind::Axis {
                                time,
                                horizontal: mh,
                                vertical: mv,
                                source,
                            },
                        };
                        if self
                            .last_axis_send
                            .is_none_or(|t| now.saturating_duration_since(t) >= interval)
                        {
                            self.pending = None;
                            self.last_axis_send = Some(now);
                            send_now.push(vec![merged]);
                        } else {
                            self.pending = Some(PendingFrame {
                                surface_id,
                                kind: PendingKind::Axis,
                                event: merged,
                                deadline: pending.deadline.min(now + interval),
                            });
                        }
                        return CoalesceOutput {
                            send_now,
                            flush_at: self.pending_deadline(),
                        };
                    }
                    self.take_pending_into(&mut send_now, now);
                }

                let ev = PointerEvent {
                    surface_id,
                    position,
                    kind: PointerEventKind::Axis {
                        time,
                        horizontal,
                        vertical,
                        source,
                    },
                };
                if self
                    .last_axis_send
                    .is_none_or(|t| now.saturating_duration_since(t) >= interval)
                {
                    self.last_axis_send = Some(now);
                    send_now.push(vec![ev]);
                } else {
                    let deadline = self.last_axis_send.unwrap() + interval;
                    self.pending = Some(PendingFrame {
                        surface_id,
                        kind: PendingKind::Axis,
                        event: ev,
                        deadline,
                    });
                }
                return CoalesceOutput {
                    send_now,
                    flush_at: self.pending_deadline(),
                };
            }
        }

        // Barrier or pointer-constrained frame: flush any queued frame first,
        // emit `events` immediately, and reset leading-edge anchors so the
        // first motion/scroll after a click, enter, or leave has zero delay.
        self.take_pending_into(&mut send_now, now);
        self.last_motion_send = None;
        self.last_axis_send = None;
        send_now.push(events);
        CoalesceOutput {
            send_now,
            flush_at: None,
        }
    }

    pub(crate) fn flush_if_due(&mut self, now: Instant) -> Option<Vec<PointerEvent>> {
        let pending = self.pending?;
        if now < pending.deadline {
            return None;
        }
        let mut out = Vec::with_capacity(1);
        self.take_pending_into(&mut out, now);
        out.pop()
    }

    pub(crate) fn flush_all(&mut self, now: Instant) -> Option<Vec<PointerEvent>> {
        let mut out = Vec::with_capacity(1);
        self.take_pending_into(&mut out, now);
        out.pop()
    }

    #[inline]
    pub(crate) fn pending_deadline(&self) -> Option<Instant> {
        self.pending.map(|p| p.deadline)
    }

    pub(crate) fn clear(&mut self) {
        self.pending = None;
        self.last_motion_send = None;
        self.last_axis_send = None;
    }

    pub(crate) fn clear_for_surface(&mut self, surface_id: WlSurfaceId) {
        if self
            .pending
            .is_some_and(|pending| pending.surface_id == surface_id)
        {
            self.pending = None;
        }
    }
}

#[cfg(test)]
#[path = "pointer_coalescer_tests.rs"]
mod tests;
