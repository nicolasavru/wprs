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

export interface InputCoalescerSink {
  emitPointerMotion(x: number, y: number): void;
  emitPointerAxis(
    x: number,
    y: number,
    dx: number,
    dy: number,
    v120X: number,
    v120Y: number,
    discrete: boolean,
  ): void;
  emitPointerRelativeMotion(
    utimeUs: number,
    dx: number,
    dy: number,
    dxUnaccel: number,
    dyUnaccel: number,
  ): void;
  onFlushed(): void;
}

interface PendingMotion {
  x: number;
  y: number;
}

interface PendingAxis {
  x: number;
  y: number;
  dx: number;
  dy: number;
  v120X: number;
  v120Y: number;
  discrete: boolean;
}

interface PendingRelativeMotion {
  utimeUs: number;
  dx: number;
  dy: number;
  dxUnaccel: number;
  dyUnaccel: number;
}

/**
 * Pending-slot additive input coalescer (`30.1.A` web):
 * - Coalesces bursty `pointer_motion` (last position), `pointer_axis` (summed
 *   deltas while `discrete` matches), and `pointer_relative_motion` (summed
 *   deltas) within a single JS event turn using `queueMicrotask` (zero `rAF`
 *   latency!).
 * - Always flushed synchronously before any non-coalescable ordering barrier
 *   (`pointer_button`, `keyboard_key`, `pointer_leave`, clipboard paste,
 *   disconnect).
 */
export class InputCoalescer {
  private readonly sink: InputCoalescerSink;
  private pendingMotion: PendingMotion | null = null;
  private pendingAxis: PendingAxis | null = null;
  private pendingRel: PendingRelativeMotion | null = null;
  private flushScheduled = false;

  constructor(sink: InputCoalescerSink) {
    this.sink = sink;
  }

  queueMotion(x: number, y: number): void {
    this.pendingMotion = { x, y };
    this.scheduleFlush();
  }

  queueAxis(
    x: number,
    y: number,
    dx: number,
    dy: number,
    v120X: number,
    v120Y: number,
    discrete: boolean,
  ): void {
    if (this.pendingAxis && this.pendingAxis.discrete !== discrete) {
      this.flush();
    }
    if (this.pendingAxis) {
      this.pendingAxis.x = x;
      this.pendingAxis.y = y;
      this.pendingAxis.dx += dx;
      this.pendingAxis.dy += dy;
      this.pendingAxis.v120X += v120X;
      this.pendingAxis.v120Y += v120Y;
    } else {
      this.pendingAxis = { x, y, dx, dy, v120X, v120Y, discrete };
    }
    this.scheduleFlush();
  }

  queueRelativeMotion(
    utimeUs: number,
    dx: number,
    dy: number,
    dxUnaccel: number,
    dyUnaccel: number,
  ): void {
    if (this.pendingRel) {
      this.pendingRel.utimeUs = utimeUs;
      this.pendingRel.dx += dx;
      this.pendingRel.dy += dy;
      this.pendingRel.dxUnaccel += dxUnaccel;
      this.pendingRel.dyUnaccel += dyUnaccel;
    } else {
      this.pendingRel = { utimeUs, dx, dy, dxUnaccel, dyUnaccel };
    }
    this.scheduleFlush();
  }

  hasPending(): boolean {
    return (
      this.pendingMotion !== null ||
      this.pendingAxis !== null ||
      this.pendingRel !== null
    );
  }

  flush(): void {
    const motion = this.pendingMotion;
    const rel = this.pendingRel;
    const axis = this.pendingAxis;
    this.pendingMotion = null;
    this.pendingRel = null;
    this.pendingAxis = null;
    if (!motion && !rel && !axis) {
      return;
    }
    if (motion) {
      this.sink.emitPointerMotion(motion.x, motion.y);
    }
    if (rel) {
      this.sink.emitPointerRelativeMotion(
        rel.utimeUs,
        rel.dx,
        rel.dy,
        rel.dxUnaccel,
        rel.dyUnaccel,
      );
    }
    if (axis) {
      this.sink.emitPointerAxis(
        axis.x,
        axis.y,
        axis.dx,
        axis.dy,
        axis.v120X,
        axis.v120Y,
        axis.discrete,
      );
    }
    this.sink.onFlushed();
  }

  reset(): void {
    this.pendingMotion = null;
    this.pendingRel = null;
    this.pendingAxis = null;
  }

  private scheduleFlush(): void {
    if (this.flushScheduled) {
      return;
    }
    this.flushScheduled = true;
    queueMicrotask(() => {
      this.flushScheduled = false;
      this.flush();
    });
  }
}
