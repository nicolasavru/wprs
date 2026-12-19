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

fn make_textured_canvas(w: usize, h: usize) -> Vec<u8> {
    let mut buf = vec![0xFFu8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let mut v = (x as u32).wrapping_mul(374_761_393) ^ (y as u32).wrapping_mul(668_265_263);
            v = (v ^ (v >> 13)).wrapping_mul(1_274_126_177);
            let l = ((v >> 24) & 0xFF) as u8;
            let i = (y * w + x) * 4;
            buf[i] = l;
            buf[i + 1] = l.wrapping_add(17);
            buf[i + 2] = l.wrapping_sub(23);
        }
    }
    buf
}

fn make_smooth_canvas(w: usize, h: usize) -> Vec<u8> {
    let mut buf = vec![0xFFu8; w * h * 4];
    for y in 0..h {
        let yf = y as f32;
        for x in 0..w {
            let l = if cfg!(miri) {
                // Smooth non-periodic 2D surface (no wraparound or aliasing on
                // small Miri canvases, zero software-float trig overhead).
                let xi = x as i32;
                let yi = y as i32;
                let dx = xi - 36;
                let dy = yi - 36;
                (30 + dx.abs() * 3 + dy.abs() * 4 + (dx * dy) / 24).clamp(0, 255) as u8
            } else {
                let xf = x as f32;
                let wave = (xf * 0.09).sin()
                    + (yf * 0.11 + 0.7).cos()
                    + 0.6 * ((xf + yf) * 0.05).sin()
                    + 0.4 * ((xf - 0.8 * yf) * 0.13).cos();
                ((wave * 40.0) + 128.0).clamp(0.0, 255.0) as u8
            };
            let i = (y * w + x) * 4;
            buf[i] = l;
            buf[i + 1] = l.saturating_add(10);
            buf[i + 2] = l.saturating_sub(10);
        }
    }
    buf
}

fn crop(src: &[u8], sw: usize, ox: usize, oy: usize, w: usize, h: usize, noise: i16) -> Vec<u8> {
    let mut out = vec![0xFFu8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let si = ((oy + y) * sw + (ox + x)) * 4;
            let di = (y * w + x) * 4;
            let delta = if (x + y) % 2 == 0 { noise } else { -noise };
            for c in 0..3 {
                out[di + c] = (i16::from(src[si + c]) + delta).clamp(0, 255) as u8;
            }
        }
    }
    out
}

fn test_dims() -> (usize, usize, usize) {
    if cfg!(miri) {
        (52, 52, 10)
    } else {
        (320, 240, 64)
    }
}

#[test]
fn test_motion_estimator_detects_vertical_scroll() {
    let (w, h, pad) = test_dims();
    let canvas = make_textured_canvas(w + pad * 2, h + pad * 2);
    let stride = w * 4;
    let f0 = crop(&canvas, w + pad * 2, pad, pad, w, h, 0);
    let probe = MotionProbeSnapshot::capture(&f0, stride, w as u32, h as u32);
    assert!(probe.patch_count() >= 4);

    // Vertical scroll up (cur(x, y - shift_y) == prev(x, y)) with ±2 LSB noise.
    let shift_y = if cfg!(miri) { 5isize } else { 37isize };
    let f1 = crop(
        &canvas,
        w + pad * 2,
        pad,
        (pad as isize + shift_y) as usize,
        w,
        h,
        2,
    );
    let m1 = estimate_coherent_translation(&probe, &f1, stride, w as u32, h as u32, None);
    assert!(
        m1.coherent_translation,
        "expected coherent vertical scroll: {m1:?}"
    );
    assert_eq!((m1.dx, m1.dy), (0, -(shift_y as i32)));
    assert!(m1.near_exact_ratio > 0.90);
}

#[test]
fn test_motion_estimator_detects_diagonal_2d_pan() {
    let (w, h, pad) = test_dims();
    let stride = w * 4;
    // Under Miri, `COARSE_2D_RANGE = 8` with `FINE_RADIUS = 1` resolves
    // `(7, 7)` directly via the `(-8, -8)` coarse probe plus 1-px refinement.
    let (sx, sy) = if cfg!(miri) {
        (7isize, 7isize)
    } else {
        (19isize, -13isize)
    };
    let smooth = make_smooth_canvas(w + pad * 2, h + pad * 2);
    let s0 = crop(&smooth, w + pad * 2, pad, pad, w, h, 0);
    let s_probe = MotionProbeSnapshot::capture(&s0, stride, w as u32, h as u32);
    assert!(s_probe.patch_count() >= 4);
    let s2 = crop(
        &smooth,
        w + pad * 2,
        (pad as isize + sx) as usize,
        (pad as isize + sy) as usize,
        w,
        h,
        1,
    );
    let m2 = estimate_coherent_translation(&s_probe, &s2, stride, w as u32, h as u32, None);
    assert!(m2.coherent_translation, "expected coherent 2D pan: {m2:?}");
    assert!((m2.dx + sx as i32).abs() <= 1 && (m2.dy + sy as i32).abs() <= 1);
}

#[test]
fn test_motion_estimator_hinted_2d_pan_and_rejects_scene_cut_and_flat() {
    let (w, h, pad) = test_dims();
    let canvas = make_textured_canvas(w + pad * 2, h + pad * 2);
    let stride = w * 4;
    let f0 = crop(&canvas, w + pad * 2, pad, pad, w, h, 0);
    let probe = MotionProbeSnapshot::capture(&f0, stride, w as u32, h as u32);
    assert!(probe.patch_count() >= 4);

    let (sx, sy) = if cfg!(miri) {
        (7isize, 7isize)
    } else {
        (19isize, -13isize)
    };
    let f2 = crop(
        &canvas,
        w + pad * 2,
        (pad as isize + sx) as usize,
        (pad as isize + sy) as usize,
        w,
        h,
        1,
    );
    let m2_hint = estimate_coherent_translation(
        &probe,
        &f2,
        stride,
        w as u32,
        h as u32,
        Some((-(sx as i32), -(sy as i32))),
    );
    assert!(
        m2_hint.coherent_translation,
        "expected coherent hinted 2D pan: {m2_hint:?}"
    );
    assert_eq!((m2_hint.dx, m2_hint.dy), (-(sx as i32), -(sy as i32)));

    // Uncorrelated frame (scene cut / random noise) is NOT coherent.
    let mut f3 = f0;
    for (idx, b) in f3.iter_mut().enumerate() {
        *b = b.wrapping_mul(131).wrapping_add((idx * 19) as u8);
    }
    let m3 = estimate_coherent_translation(&probe, &f3, stride, w as u32, h as u32, None);
    assert!(
        !m3.coherent_translation,
        "unexpected coherent match on noise: {m3:?}"
    );

    // Flat surface yields 0 active patches and never claims coherent motion.
    let flat = vec![0x80u8; h * stride];
    let flat_probe = MotionProbeSnapshot::capture(&flat, stride, w as u32, h as u32);
    assert_eq!(flat_probe.patch_count(), 0);
    assert!(
        !estimate_coherent_translation(&flat_probe, &flat, stride, w as u32, h as u32, None)
            .coherent_translation
    );
}
