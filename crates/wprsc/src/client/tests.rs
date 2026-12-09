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

use std::num::NonZeroUsize;

use super::*;

fn tr(x: u32, y: u32, w: u32, h: u32) -> TileRect {
    TileRect { x, y, w, h }
}

fn make_patterned_bytes(byte_len: usize, seed: u8, mult: u8) -> Vec<u8> {
    let base = seed.wrapping_mul(mult);
    let mut pat = [0u8; 251];
    for (i, b) in pat.iter_mut().enumerate() {
        *b = base.wrapping_add(i as u8);
    }
    let mut out = vec![0u8; byte_len];
    for chunk in out.chunks_mut(pat.len()) {
        chunk.copy_from_slice(&pat[..chunk.len()]);
    }
    out
}

/// Builds a `height x width` BGRA buffer (stride `stride`) where every row and
/// horizontal position has unique bytes using fast slice copies instead of
/// nested per-pixel loops.
fn make_unique_rows(width: usize, height: usize, stride: usize, seed: u8) -> Vec<u8> {
    let mut base_row = vec![0u8; width * 4];
    for x in 0..width {
        let off = x * 4;
        base_row[off] = ((x * 7 + seed as usize * 17) & 0xFF) as u8;
        base_row[off + 1] = ((x * 3 + seed as usize * 29 + 55) & 0xFF) as u8;
        base_row[off + 2] = ((x * 11 + seed as usize * 43 + 111) & 0xFF) as u8;
        base_row[off + 3] = 0xFF;
    }
    let mut out = vec![0u8; height * stride];
    for y in 0..height {
        let row = &mut out[y * stride..y * stride + width * 4];
        row.copy_from_slice(&base_row);
        let stamp = [
            (y & 0xFF) as u8,
            ((y >> 8) & 0xFF) as u8,
            seed.wrapping_add((y.wrapping_mul(37)) as u8),
            0xFF,
        ];
        // Stamp every 16 pixels so every 64 B horizontal slice is unique per row.
        for px in (0..width).step_by(16) {
            let off = px * 4;
            row[off] ^= stamp[0];
            row[off + 1] ^= stamp[1];
            row[off + 2] ^= stamp[2];
        }
    }
    out
}

fn patch_rect(dst: &mut [u8], src: &[u8], stride: usize, rect: TileRect) {
    let x_bytes = rect.x as usize * 4;
    let row_bytes = rect.w as usize * 4;
    for ry in 0..rect.h as usize {
        let off = (rect.y as usize + ry) * stride + x_bytes;
        dst[off..off + row_bytes].copy_from_slice(&src[off..off + row_bytes]);
    }
}

fn assert_visible_eq(got: &[u8], expected: &[u8], width: usize, height: usize, stride: usize) {
    let vis = width * 4;
    for y in 0..height {
        let off = y * stride;
        assert_eq!(
            &got[off..off + vis],
            &expected[off..off + vis],
            "visible pixel mismatch on row {y}"
        );
    }
}

fn disjoint_slot_pair(slots: &mut [Vec<u8>], src_idx: usize, dst_idx: usize) -> (&[u8], &mut [u8]) {
    assert_ne!(src_idx, dst_idx);
    if src_idx < dst_idx {
        let (left, right) = slots.split_at_mut(dst_idx);
        (&left[src_idx], &mut right[0])
    } else {
        let (left, right) = slots.split_at_mut(src_idx);
        (&right[0], &mut left[dst_idx])
    }
}

fn apply_remote_frame(
    active: &mut usize,
    back: &mut Option<(usize, Option<Vec<TileRect>>)>,
    slots: &mut Vec<Vec<u8>>,
    decomp: &mut ShardingDecompressor,
    released: &[bool],
    frame: &[u8],
    incremental_rects: Option<&[TileRect]>,
    copy_rects: &[CopyRect],
    width: usize,
    height: usize,
    stride: usize,
) -> (usize, Option<bool>) {
    let byte_len = frame.len();
    let mut bytes_copied = 0usize;
    let mut alloc_back_held = None;

    let reused_active = prepare_remote_swapchain(
        slots,
        active,
        back,
        width as u32,
        height as u32,
        incremental_rects,
        copy_rects,
        |_, &idx| released[idx],
        |slots, back_buffer_held| {
            alloc_back_held = Some(back_buffer_held);
            let idx = slots.len();
            // Poison new slots so any uncopied pixel fails verification.
            slots.push(vec![0xAAu8; byte_len]);
            Ok(idx)
        },
        |slots, &src_idx, &dst_idx, region| {
            let (src, dst) = disjoint_slot_pair(slots, src_idx, dst_idx);
            bytes_copied +=
                filtering::copy_frame_region_parallel(src, dst, byte_len, stride, region, decomp);
        },
    )
    .unwrap();

    // Simulate `apply_copy_rects_in_place` + `decompress_and_unfilter_streaming`
    // writing only `incremental_rects` (or the full frame when `None`).
    let canvas = &mut slots[*active];
    if reused_active && !copy_rects.is_empty() {
        filtering::apply_copy_rects_in_place(canvas, stride, copy_rects);
    }
    match incremental_rects {
        Some(rects) => {
            for &rect in rects {
                patch_rect(canvas, frame, stride, rect);
            }
        },
        None => canvas.copy_from_slice(frame),
    }

    (bytes_copied, alloc_back_held)
}

#[test]
fn test_copy_slot_region_multi_chunk_full_and_rect() {
    // Multi-chunk full copy + single-rect copy with padded stride.
    let width = 300usize;
    let height = 260usize;
    let stride = width * 4 + 16;
    let byte_len = height * stride;
    let src = make_patterned_bytes(byte_len, 1, 29);
    let mut slots = vec![src.clone(), vec![0xCCu8; byte_len]];
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();

    let rect = tr(16, 10, 256, 200);
    let copied = {
        let (s, d) = disjoint_slot_pair(&mut slots, 0, 1);
        filtering::copy_frame_region_parallel(
            s,
            d,
            byte_len,
            stride,
            SlotCopyRegion::Rects(&[rect]),
            &mut decomp,
        )
    };
    assert_eq!(copied, 256 * 200 * 4);
    let pad_row = vec![0xCCu8; stride];
    for y in 0..height {
        let row = &slots[1][y * stride..(y + 1) * stride];
        if (10..210).contains(&y) {
            assert_eq!(&row[..16 * 4], &pad_row[..16 * 4], "left border row {y}");
            assert_eq!(
                &row[16 * 4..272 * 4],
                &src[y * stride + 16 * 4..y * stride + 272 * 4],
                "inside rect row {y}"
            );
            assert_eq!(&row[272 * 4..], &pad_row[272 * 4..], "right+pad row {y}");
        } else {
            assert_eq!(row, pad_row.as_slice(), "outside rect row {y}");
        }
    }

    slots[1].fill(0x55);
    let full_copied = {
        let (s, d) = disjoint_slot_pair(&mut slots, 0, 1);
        filtering::copy_frame_region_parallel(
            s,
            d,
            byte_len,
            stride,
            SlotCopyRegion::Full,
            &mut decomp,
        )
    };
    assert_eq!(full_copied, byte_len);
    assert_eq!(slots[1], src);
}

#[test]
fn test_remote_buffer_swapchain_2d_rect_sync() {
    let scale = if cfg!(miri) { 1usize } else { 4usize };
    let width = 128 * scale;
    let height = 96 * scale;
    let stride = width * 4 + 16; // padded stride
    let byte_len = height * stride;
    let u = (32 * scale) as u32;

    let make_frame = |seed: u8| -> Vec<u8> { make_patterned_bytes(byte_len, seed, 37) };
    let patch = |frame: &mut [u8], seed: u8, rects: &[TileRect]| {
        let src = make_frame(seed);
        for &rect in rects {
            patch_rect(frame, &src, stride, rect);
        }
    };

    let q_left = tr(0, 0, u, u);
    let q_right_same_band = tr(2 * u, 0, u, u);
    let q_parent_left = tr(0, 0, 2 * u, 2 * u);
    let q_bottom = tr(u, 2 * u, u, u);
    let quad_bytes = (u as usize) * (u as usize) * 4;

    let mut frame = make_frame(1);
    let mut slots = vec![frame.clone()];
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut active = 0usize;
    let mut back: Option<(usize, Option<Vec<TileRect>>)> = None;

    // 1. In-place reuse keeps `back_buffer == None` (zero extra slot or copy).
    patch(&mut frame, 2, &[q_left]);
    let (copied, alloc) = apply_remote_frame(
        &mut active,
        &mut back,
        &mut slots,
        &mut decomp,
        &[true],
        &frame,
        Some(&[q_left]),
        &[],
        width,
        height,
        stride,
    );
    assert_eq!((active, slots.len(), copied, alloc), (0, 1, 0, None));
    assert_eq!(back, None);
    assert_visible_eq(&slots[active], &frame, width, height, stride);

    // 2. First miss allocates Slot B (`back_buffer_held == false`), copies
    // full Slot A -> Slot B, then applies `q_left` to Slot B. Slot A is now
    // stale at `[q_left]`.
    patch(&mut frame, 3, &[q_left]);
    let (copied, alloc) = apply_remote_frame(
        &mut active,
        &mut back,
        &mut slots,
        &mut decomp,
        &[false],
        &frame,
        Some(&[q_left]),
        &[],
        width,
        height,
        stride,
    );
    assert_eq!(
        (active, slots.len(), copied, alloc),
        (1, 2, byte_len, Some(false))
    );
    assert_eq!(back, Some((0, Some(vec![q_left]))));
    assert_visible_eq(&slots[active], &frame, width, height, stride);

    // 3. CRITICAL 2D regression test: Frame 1 modified `(0, 0, 128, 128)` on
    // active Slot B; Frame 2 swaps to Slot A and modifies `(256, 0, 128, 128)`
    // in the SAME row band (`y = 0..128`) -> must copy `(0, 0, 128, 128)`
    // from Slot B to Slot A so Slot A has bit-exact pixels at BOTH rects!
    patch(&mut frame, 4, &[q_right_same_band]);
    let (copied, alloc) = apply_remote_frame(
        &mut active,
        &mut back,
        &mut slots,
        &mut decomp,
        &[true, false],
        &frame,
        Some(&[q_right_same_band]),
        &[],
        width,
        height,
        stride,
    );
    assert_eq!(
        (active, slots.len(), copied, alloc),
        (0, 2, quad_bytes, None)
    );
    assert_eq!(back, Some((1, Some(vec![q_right_same_band]))));
    assert_visible_eq(&slots[active], &frame, width, height, stride);

    // 4. Cursor-blink alternating swap (`prev == cur`) copies 0 bytes!
    patch(&mut frame, 5, &[q_right_same_band]);
    let (copied, alloc) = apply_remote_frame(
        &mut active,
        &mut back,
        &mut slots,
        &mut decomp,
        &[false, true],
        &frame,
        Some(&[q_right_same_band]),
        &[],
        width,
        height,
        stride,
    );
    assert_eq!((active, slots.len(), copied, alloc), (1, 2, 0, None));
    assert_eq!(back, Some((0, Some(vec![q_right_same_band]))));
    assert_visible_eq(&slots[active], &frame, width, height, stride);

    // 5. In-place reuse accumulates `q_left`; subsequent swap writing
    // `q_parent_left` covers `q_left` so only `q_right_same_band` is copied!
    patch(&mut frame, 6, &[q_left]);
    let (copied, alloc) = apply_remote_frame(
        &mut active,
        &mut back,
        &mut slots,
        &mut decomp,
        &[false, true],
        &frame,
        Some(&[q_left]),
        &[],
        width,
        height,
        stride,
    );
    assert_eq!((active, slots.len(), copied, alloc), (1, 2, 0, None));
    assert_eq!(back, Some((0, Some(vec![q_right_same_band, q_left]))));
    assert_visible_eq(&slots[active], &frame, width, height, stride);

    patch(&mut frame, 7, &[q_parent_left]);
    let (copied, alloc) = apply_remote_frame(
        &mut active,
        &mut back,
        &mut slots,
        &mut decomp,
        &[true, false],
        &frame,
        Some(&[q_parent_left]),
        &[],
        width,
        height,
        stride,
    );
    assert_eq!(
        (active, slots.len(), copied, alloc),
        (0, 2, quad_bytes, None)
    );
    assert_eq!(back, Some((1, Some(vec![q_parent_left]))));
    assert_visible_eq(&slots[active], &frame, width, height, stride);

    // 6. Full-frame update (`None`) on active invalidates `back` to `None`;
    // next incremental swap copies full `old_active` without a 3rd alloc.
    frame = make_frame(8);
    let (copied, alloc) = apply_remote_frame(
        &mut active,
        &mut back,
        &mut slots,
        &mut decomp,
        &[true, false],
        &frame,
        None,
        &[],
        width,
        height,
        stride,
    );
    assert_eq!((active, slots.len(), copied, alloc), (0, 2, 0, None));
    assert_eq!(back, Some((1, None)));
    assert_visible_eq(&slots[active], &frame, width, height, stride);

    patch(&mut frame, 9, &[q_bottom]);
    let (copied, alloc) = apply_remote_frame(
        &mut active,
        &mut back,
        &mut slots,
        &mut decomp,
        &[false, true],
        &frame,
        Some(&[q_bottom]),
        &[],
        width,
        height,
        stride,
    );
    assert_eq!((active, slots.len(), copied, alloc), (1, 2, byte_len, None));
    assert_eq!(back, Some((0, Some(vec![q_bottom]))));
    assert_visible_eq(&slots[active], &frame, width, height, stride);

    // 7. Full-frame update on swap copies 0 bytes and marks `back = None`.
    frame = make_frame(10);
    let (copied, alloc) = apply_remote_frame(
        &mut active,
        &mut back,
        &mut slots,
        &mut decomp,
        &[true, false],
        &frame,
        None,
        &[],
        width,
        height,
        stride,
    );
    assert_eq!((active, slots.len(), copied, alloc), (0, 2, 0, None));
    assert_eq!(back, Some((1, None)));
    assert_visible_eq(&slots[active], &frame, width, height, stride);

    // 8. Both slots held -> triple-buffer fallback (`back_buffer_held == true`)
    // allocates a 3rd slot and copies full `old_active` on incremental.
    patch(&mut frame, 11, &[q_left]);
    let (copied, alloc) = apply_remote_frame(
        &mut active,
        &mut back,
        &mut slots,
        &mut decomp,
        &[false, false],
        &frame,
        Some(&[q_left]),
        &[],
        width,
        height,
        stride,
    );
    assert_eq!(
        (active, slots.len(), copied, alloc),
        (2, 3, byte_len, Some(true))
    );
    assert_eq!(back, Some((0, Some(vec![q_left]))));
    assert_visible_eq(&slots[active], &frame, width, height, stride);

    // 9. Both slots held on a full-frame update allocates with 0-byte copy.
    frame = make_frame(12);
    let (copied, alloc) = apply_remote_frame(
        &mut active,
        &mut back,
        &mut slots,
        &mut decomp,
        &[false, false, false],
        &frame,
        None,
        &[],
        width,
        height,
        stride,
    );
    assert_eq!((active, slots.len(), copied, alloc), (3, 4, 0, Some(true)));
    assert_eq!(back, Some((2, None)));
    assert_visible_eq(&slots[active], &frame, width, height, stride);
}

#[test]
fn test_remote_buffer_swapchain_smooth_scroll_sequence() {
    let scale = if cfg!(miri) { 1usize } else { 4usize };
    let width = 160 * scale;
    let height = 128 * scale;
    let stride = width * 4 + 16; // padded stride

    // Split-pane layout: fixed left sidebar `[0..pane_x)`, fixed top bar `[0..pane_y)`,
    // scrolling right pane `[pane_x..width) x [pane_y..height)`.
    let pane_x = 40 * scale;
    let pane_y = 12 * scale;
    let pane_w = width - pane_x;
    let pane_h = height - pane_y;
    let doc_h = pane_h + 100 * scale;

    let doc = make_unique_rows(width, doc_h, stride, 1);
    let bg_seed_1 = make_unique_rows(width, height, stride, 11);
    let bg_seed_99 = make_unique_rows(width, height, stride, 99);

    let render_frame = |scroll_y: usize, sidebar_seed: u8| -> Vec<u8> {
        let mut out = if sidebar_seed == 1 {
            bg_seed_1.clone()
        } else {
            bg_seed_99.clone()
        };
        for ry in 0..pane_h {
            let src = (scroll_y + ry) * stride + pane_x * 4;
            let dst = (pane_y + ry) * stride + pane_x * 4;
            out[dst..dst + pane_w * 4].copy_from_slice(&doc[src..src + pane_w * 4]);
        }
        out
    };

    let mut scroll_y = 30 * scale;
    let mut frame = render_frame(scroll_y, 1);
    let mut slots = vec![frame.clone()];
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut active = 0usize;
    let mut back: Option<(usize, Option<Vec<TileRect>>)> = None;

    // 10 consecutive smooth scroll frames mixing `dy < 0`, `dy > 0`, in-place reuse,
    // 2-slot ping-pong swap, triple-buffer fallback, and a sidebar edit mid-sequence.
    let steps: [(i32, [bool; 3], bool); 10] = [
        (-6, [true, true, true], false),    // in-place reuse (slot 0)
        (-12, [false, true, true], false),  // first swap allocates slot 1
        (-8, [true, false, true], false),   // ping-pong back to slot 0
        (-6, [false, true, true], false),   // ping-pong to slot 1
        (8, [true, false, true], true),     // reverse scroll + sidebar edit -> slot 0
        (12, [false, true, true], false),   // reverse scroll -> slot 1
        (-10, [false, true, true], false),  // in-place reuse on slot 1
        (8, [true, false, true], false),    // swap back to slot 0 after in-place scroll
        (-6, [false, false, true], false),  // both slots held -> triple-buffer alloc slot 2
        (-12, [false, false, true], false), // in-place reuse on slot 2
    ];

    let mut sidebar_seed = 1u8;
    for (idx, (dy, rel_mask, edit_sidebar)) in steps.into_iter().enumerate() {
        scroll_y = (scroll_y as isize - dy as isize) as usize;
        if edit_sidebar {
            sidebar_seed = 99;
        }
        frame = render_frame(scroll_y, sidebar_seed);
        let shift = dy.unsigned_abs();
        let (src_y, dst_y) = if dy < 0 {
            (pane_y as u32 + shift, pane_y as u32)
        } else {
            (pane_y as u32, pane_y as u32 + shift)
        };
        let cr = CopyRect {
            src_x: pane_x as u32,
            src_y,
            dst_x: pane_x as u32,
            dst_y,
            w: pane_w as u32,
            h: pane_h as u32 - shift,
        };
        // Newly exposed strip + optional sidebar tile.
        let exposed_y = if dy < 0 {
            pane_y as u32 + pane_h as u32 - shift
        } else {
            pane_y as u32
        };
        let mut tiles = vec![tr(pane_x as u32, exposed_y, pane_w as u32, shift)];
        if edit_sidebar {
            tiles.push(tr(0, 0, pane_x as u32, height as u32));
            tiles.push(tr(pane_x as u32, 0, pane_w as u32, pane_y as u32));
        }
        let rel = &rel_mask[..slots.len()];
        let (copied, _) = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            rel,
            &frame,
            Some(&tiles),
            &[cr],
            width,
            height,
            stride,
        );
        assert_visible_eq(&slots[active], &frame, width, height, stride);
        // Verify steady-state 2-slot ping-pong scroll (step 3) only copies
        // the scrolled pane once (not the full buffer twice!).
        if idx == 3 {
            let pane_bytes = pane_w * (pane_h - shift as usize) * 4;
            assert!(
                copied <= pane_bytes + pane_w * 32 * 4,
                "step 3 copied {copied} B, expected ~{pane_bytes} B"
            );
        }
    }
}

#[test]
fn test_reorder_children_list_deduplicates_and_never_moves_self() {
    let p = WlSurfaceId(1);
    let c1 = WlSurfaceId(2);
    let c2 = WlSurfaceId(3);
    let pos = |id, x, y| SubsurfacePosition {
        id,
        position: (x, y).into(),
    };

    let apply_moves = |stack: &mut Vec<WlSurfaceId>, moves: &[ZOrderMove]| {
        for &mv in moves {
            let (surface, sibling, above) = match mv {
                ZOrderMove::PlaceAbove { surface, sibling } => (surface, sibling, true),
                ZOrderMove::PlaceBelow { surface, sibling } => (surface, sibling, false),
            };
            assert_ne!(surface, p, "parent surface must never be moved");
            assert_ne!(surface, sibling, "cannot place surface relative to itself");
            let src = stack.iter().position(|&id| id == surface).unwrap();
            let item = stack.remove(src);
            let dst = stack.iter().position(|&id| id == sibling).unwrap();
            stack.insert(if above { dst + 1 } else { dst }, item);
        }
    };

    // `reorder_children_list` preserves canonical bottom-to-top order,
    // deduplicates duplicate/unknown IDs, never moves `p`, and emits exact
    // `PlaceAbove`/`PlaceBelow` operations matching the Wayland stack.
    let mut current = vec![pos(c1, 0, 0), pos(p, 0, 0), pos(c2, 0, 0)];
    let mut host_stack = vec![c1, p, c2];
    let moves = reorder_children_list(
        p,
        &mut current,
        &[
            pos(c1, 10, 20),
            pos(c2, 30, 40),
            pos(c2, 99, 99),
            pos(WlSurfaceId(999), 0, 0),
            pos(p, 0, 0),
        ],
    );
    apply_moves(&mut host_stack, &moves);
    assert_eq!(host_stack, vec![c1, c2, p]);
    assert_eq!(
        current,
        vec![pos(c1, 10, 20), pos(c2, 30, 40), pos(p, 0, 0)]
    );

    // Exhaustively verify all 24 x 24 transitions of `[p, c1, c2, c3]`.
    let c3 = WlSurfaceId(4);
    let mut perms: Vec<Vec<WlSurfaceId>> = Vec::new();
    let elems = [p, c1, c2, c3];
    for i in 0..4 {
        for j in 0..4 {
            if j == i {
                continue;
            }
            for k in 0..4 {
                if k == i || k == j {
                    continue;
                }
                let l = 6 - i - j - k;
                perms.push(vec![elems[i], elems[j], elems[k], elems[l]]);
            }
        }
    }
    assert_eq!(perms.len(), 24);

    let start_perms: Vec<&Vec<WlSurfaceId>> = if cfg!(miri) {
        // Cover representative parent positions against target orderings.
        perms.iter().step_by(12).collect()
    } else {
        perms.iter().collect()
    };
    let target_perms: Vec<&Vec<WlSurfaceId>> = if cfg!(miri) {
        perms.iter().step_by(2).collect()
    } else {
        perms.iter().collect()
    };
    for start in start_perms {
        for &target in &target_perms {
            let mut cur: Vec<_> = start.iter().map(|&id| pos(id, 0, 0)).collect();
            let desired: Vec<_> = target
                .iter()
                .enumerate()
                .map(|(idx, &id)| pos(id, idx as i32, idx as i32 * 2))
                .collect();
            let mut simulated_host = start.clone();
            let moves = reorder_children_list(p, &mut cur, &desired);
            apply_moves(&mut simulated_host, &moves);
            assert_eq!(&simulated_host, target, "{start:?} -> {target:?}");
            assert_eq!(cur, desired);

            // Already-matching order must emit zero moves.
            let noop_moves = reorder_children_list(p, &mut cur, &desired);
            assert!(noop_moves.is_empty(), "expected 0 moves for {target:?}");
        }
    }
}

#[test]
fn test_capabilities_latch_single_assignment() {
    let latch = CapabilitiesLatch::default();
    assert_eq!(latch.get(Duration::ZERO), None);

    let caps_true = Capabilities {
        xwayland: true,
        ..Default::default()
    };
    latch.set(caps_true.clone()).unwrap();
    assert_eq!(latch.get(Duration::ZERO), Some(caps_true.clone()));

    assert!(
        latch
            .set(Capabilities {
                xwayland: false,
                ..Default::default()
            })
            .is_err()
    );
    assert_eq!(latch.get(Duration::ZERO), Some(caps_true));
}

#[test]
fn test_client_heartbeat_state_thresholds_and_recovery() {
    let stale = Duration::from_secs(5);
    let timeout = Duration::from_secs(20);
    let t0 = BootTime::from_duration(Duration::from_secs(100));
    let mut hb = ClientHeartbeatState::new(stale, timeout, t0);

    assert!(!hb.is_input_stalled(t0));
    assert_eq!(hb.on_tick(t0), ClientHeartbeatTick::SendHeartbeat(1));
    assert!(!hb.is_input_stalled(t0 + stale - Duration::from_millis(1)));
    assert!(hb.is_input_stalled(t0 + stale));

    // Additional ticks keep the oldest unacked timestamp intact.
    assert_eq!(
        hb.on_tick(t0 + Duration::from_secs(10)),
        ClientHeartbeatTick::SendHeartbeat(2)
    );
    assert!(hb.is_input_stalled(t0 + Duration::from_secs(10)));

    // Any server activity clears stall state and resets timeout tracking.
    let t_ack = t0 + Duration::from_secs(11);
    hb.on_server_activity(t_ack);
    assert!(!hb.is_input_stalled(t_ack));

    let t1 = t0 + Duration::from_secs(15);
    assert_eq!(hb.on_tick(t1), ClientHeartbeatTick::SendHeartbeat(3));
    assert_eq!(
        hb.on_tick(t_ack + timeout - Duration::from_millis(1)),
        ClientHeartbeatTick::SendHeartbeat(4)
    );
    assert_eq!(hb.on_tick(t_ack + timeout), ClientHeartbeatTick::TimedOut);
}

#[test]
fn test_client_heartbeat_suspend_wake_detected_immediately_after_ack() {
    let stale = Duration::from_secs(5);
    let timeout = Duration::from_secs(20);
    let mut now = BootTime::from_duration(Duration::from_secs(1_000));
    let mut hb = ClientHeartbeatState::new(stale, timeout, now);

    // Healthy periodic heartbeats + acks every 5 s never false-stall or timeout.
    for step in 1..=100u64 {
        now = now + Duration::from_secs(5);
        assert!(!hb.is_input_stalled(now));
        assert_eq!(hb.on_tick(now), ClientHeartbeatTick::SendHeartbeat(step));
        now = now + Duration::from_millis(20);
        hb.on_server_activity(now);
        assert!(!hb.is_input_stalled(now));
    }

    // Laptop suspends right AFTER a HeartbeatAck (`oldest_unacked_sent_at == None`)
    // and wakes 1 hour later: input is stalled immediately before any tick, and
    // the very first tick returns `TimedOut` without waiting another 20 s.
    let wake = now + Duration::from_secs(3600);
    assert!(hb.is_input_stalled(wake));
    assert_eq!(hb.on_tick(wake), ClientHeartbeatTick::TimedOut);

    // Resetting for a new connection clears the prior suspend silence.
    hb.reset(wake);
    assert!(!hb.is_input_stalled(wake));
    assert_eq!(hb.on_tick(wake), ClientHeartbeatTick::SendHeartbeat(1));
}

#[test]
fn test_input_state_clear_cursor_for_surface_and_client() {
    use wprs_proto::serialization::wayland::ClientSurface;
    use wprs_proto::serialization::wayland::CursorShape;

    let mut input = InputState::default();
    let surface_cursor = |client, surface| CursorImage {
        serial: Some(1),
        seq: 10,
        status: CursorImageStatus::Surface {
            client_surface: ClientSurface {
                client: ClientId(client),
                surface: WlSurfaceId(surface),
            },
            hotspot: (2, 3).into(),
        },
    };

    // Named and Hidden cursors are never cleared by surface or client teardown.
    let named = CursorImage {
        serial: Some(1),
        seq: 1,
        status: CursorImageStatus::Named(CursorShape::Default),
    };
    input.current_cursor_image = Some(named);
    input.clear_cursor_for_surface(ClientId(1), WlSurfaceId(10));
    input.clear_cursor_for_client(ClientId(1));
    assert_eq!(input.current_cursor_image, Some(named));

    // Surface teardown clears only the exact `(client, surface)` match.
    let c1_s10 = surface_cursor(1, 10);
    input.current_cursor_image = Some(c1_s10);
    input.clear_cursor_for_surface(ClientId(1), WlSurfaceId(11));
    input.clear_cursor_for_surface(ClientId(2), WlSurfaceId(10));
    assert_eq!(input.current_cursor_image, Some(c1_s10));
    input.clear_cursor_for_surface(ClientId(1), WlSurfaceId(10));
    assert_eq!(input.current_cursor_image, None);

    // Client teardown clears any cursor surface for that client while leaving
    // other clients' cursor surfaces intact.
    let c2_s20 = surface_cursor(2, 20);
    input.current_cursor_image = Some(c2_s20);
    input.clear_cursor_for_client(ClientId(1));
    assert_eq!(input.current_cursor_image, Some(c2_s20));
    input.clear_cursor_for_client(ClientId(2));
    assert_eq!(input.current_cursor_image, None);
}

#[test]
fn test_drag_resize_pacer_coalesces_flushes_times_out_and_resets() {
    use std::num::NonZeroU32;

    use smithay_client_toolkit::reexports::csd_frame::WindowState as CsdWindowState;
    use smithay_client_toolkit::shell::xdg::window::DecorationMode as SctkDecorationMode;
    use smithay_client_toolkit::shell::xdg::window::WindowConfigure;
    use wprs_proto::serialization::wayland::BufferFormat;
    use wprs_proto::serialization::xdg_shell::ToplevelConfigure;

    use crate::client::xdg_shell::DragResizePacer;
    use crate::client::xdg_shell::RESIZE_IN_FLIGHT_TIMEOUT;
    use crate::proto_conv::ToplevelConfigureExt;

    let surface_id = WlSurfaceId(7);
    let make_cfg = |w: u32, h: u32, resizing: bool| -> ToplevelConfigure {
        let mut state = CsdWindowState::ACTIVATED;
        if resizing {
            state |= CsdWindowState::RESIZING;
        }
        let mut cfg = WindowConfigure::default();
        cfg.new_size = (NonZeroU32::new(w), NonZeroU32::new(h));
        cfg.decoration_mode = SctkDecorationMode::Server;
        cfg.state = state;
        ToplevelConfigure::from_sctk_configure(&surface_id, cfg)
    };
    let new_buf = |w: i32, h: i32| {
        BufferAssignment::New(BufferMetadata {
            width: w,
            height: h,
            stride: w * 4,
            format: BufferFormat::Argb8888,
        })
    };

    let t0 = Instant::now();
    let mut pacer = DragResizePacer::default();

    // 1. Initial non-resizing configure dispatches immediately without starting in-flight pacing.
    let init = make_cfg(320, 240, false);
    assert_eq!(pacer.on_configure(init, false, true, t0), Some(init));

    // 2. Rapid burst of resizing configures sends only #1 and coalesces #2..#5 to #5.
    let r1 = make_cfg(360, 260, true);
    let r2 = make_cfg(400, 280, true);
    let r3 = make_cfg(440, 300, true);
    let r4 = make_cfg(480, 320, true);
    let r5 = make_cfg(520, 340, true);
    assert_eq!(pacer.on_configure(r1, true, false, t0), Some(r1));
    assert_eq!(
        pacer.on_configure(r2, true, false, t0 + Duration::from_millis(8)),
        None,
    );
    assert_eq!(
        pacer.on_configure(r3, true, false, t0 + Duration::from_millis(16)),
        None,
    );
    assert_eq!(
        pacer.on_configure(r4, true, false, t0 + Duration::from_millis(24)),
        None,
    );
    assert_eq!(
        pacer.on_configure(r5, true, false, t0 + Duration::from_millis(32)),
        None,
    );

    // 3. Bufferless commit (`None`) leaves both in-flight and queued pending state untouched.
    assert_eq!(pacer.on_commit(None, t0 + Duration::from_millis(40)), None);

    // 4. `BufferAssignment::New` flushes the coalesced latest resize (`r5`) and marks it in flight.
    let t_flush = t0 + Duration::from_millis(50);
    let buf_r1 = new_buf(360, 260);
    assert_eq!(pacer.on_commit(Some(&buf_r1), t_flush), Some(r5));

    // Bufferless commit while `r5` is in flight (with empty pending) does not clear `in_flight`.
    assert_eq!(
        pacer.on_commit(None, t_flush + Duration::from_millis(5)),
        None,
    );
    let r5_held = make_cfg(530, 345, true);
    assert_eq!(
        pacer.on_configure(r5_held, true, false, t_flush + Duration::from_millis(10)),
        None,
    );

    // Flush `r5_held` on commit, then clear `in_flight` on the following commit when no resize is pending.
    let t_flush2 = t_flush + Duration::from_millis(20);
    let buf_r5 = new_buf(520, 340);
    assert_eq!(pacer.on_commit(Some(&buf_r5), t_flush2), Some(r5_held));
    let buf_r5_held = new_buf(530, 345);
    assert_eq!(
        pacer.on_commit(Some(&buf_r5_held), t_flush2 + Duration::from_millis(15)),
        None,
    );

    // 5. After `in_flight` clears, the next resizing configure dispatches immediately.
    let t_next = t_flush2 + Duration::from_millis(20);
    let r6 = make_cfg(560, 360, true);
    let r7 = make_cfg(600, 380, true);
    assert_eq!(pacer.on_configure(r6, true, false, t_next), Some(r6));
    assert_eq!(
        pacer.on_configure(r7, true, false, t_next + Duration::from_millis(8)),
        None,
    );

    // 6. Non-resizing configure (drag release) flushes immediately and drops the older queued resize.
    let release = make_cfg(620, 400, false);
    assert_eq!(
        pacer.on_configure(release, false, false, t_next + Duration::from_millis(16)),
        Some(release),
    );
    // A subsequent buffer commit must NOT resurrect `r7`, and a new drag starts immediately.
    assert_eq!(
        pacer.on_commit(Some(&buf_r5_held), t_next + Duration::from_millis(24)),
        None,
    );

    // 7. In-flight timeout unblocks clamped/fixed-size apps without waiting for a buffer commit.
    let t_clamp = t_next + Duration::from_millis(30);
    let c1 = make_cfg(700, 420, true);
    let c2 = make_cfg(720, 430, true);
    let c3 = make_cfg(740, 440, true);
    let c4 = make_cfg(760, 450, true);
    assert_eq!(pacer.on_configure(c1, true, false, t_clamp), Some(c1));
    assert_eq!(
        pacer.on_configure(
            c2,
            true,
            false,
            t_clamp + RESIZE_IN_FLIGHT_TIMEOUT - Duration::from_millis(1),
        ),
        None,
    );
    let t_unblock = t_clamp + RESIZE_IN_FLIGHT_TIMEOUT;
    assert_eq!(pacer.on_configure(c3, true, false, t_unblock), Some(c3));
    // Timeout clock resets on dispatch, so `c4` right before the next deadline is coalesced.
    assert_eq!(
        pacer.on_configure(
            c4,
            true,
            false,
            t_unblock + RESIZE_IN_FLIGHT_TIMEOUT - Duration::from_millis(1),
        ),
        None,
    );

    // 8. Surface unmap (`BufferAssignment::Removed`) clears both in-flight and queued state.
    assert_eq!(
        pacer.on_commit(
            Some(&BufferAssignment::Removed),
            t_unblock + Duration::from_millis(10),
        ),
        None,
    );
    assert_eq!(
        pacer.on_commit(Some(&buf_r1), t_unblock + Duration::from_millis(20)),
        None,
    );

    // 9. Initial configure with `is_resizing == true` still sends immediately and arms pacing.
    let t_remap = t_unblock + Duration::from_millis(30);
    let remap_init = make_cfg(400, 300, true);
    let remap_next = make_cfg(420, 310, true);
    assert_eq!(
        pacer.on_configure(remap_init, true, true, t_remap),
        Some(remap_init),
    );
    assert_eq!(
        pacer.on_configure(remap_next, true, false, t_remap + Duration::from_millis(5)),
        None,
    );
    assert_eq!(
        pacer.on_commit(Some(&buf_r1), t_remap + Duration::from_millis(15)),
        Some(remap_next),
    );

    // 10. `BufferAssignment::SinglePixel` acts as a rendered commit just like `New`:
    //     flushes a queued resize and clears `in_flight` when no resize is pending.
    let spb = BufferAssignment::SinglePixel(SinglePixelBuffer {
        r: 0,
        g: 0,
        b: 0,
        a: u32::MAX,
    });
    let spb_queued = make_cfg(460, 330, true);
    assert_eq!(
        pacer.on_configure(spb_queued, true, false, t_remap + Duration::from_millis(20)),
        None,
    );
    assert_eq!(
        pacer.on_commit(Some(&spb), t_remap + Duration::from_millis(30)),
        Some(spb_queued),
    );
    assert_eq!(
        pacer.on_commit(Some(&spb), t_remap + Duration::from_millis(40)),
        None,
    );
    let spb_after_clear = make_cfg(480, 350, true);
    assert_eq!(
        pacer.on_configure(
            spb_after_clear,
            true,
            false,
            t_remap + Duration::from_millis(45),
        ),
        Some(spb_after_clear),
    );
}

#[test]
fn test_single_pixel_buffer_data_lifecycle_state_machine() {
    // 1. Dropping an inactive (never-attached) buffer destroys immediately once.
    let data = SinglePixelBufferData::new();
    let mut destroys = 0usize;
    data.on_drop(|| destroys += 1);
    assert_eq!(destroys, 1);
    data.on_release(|| destroys += 1);
    data.on_drop(|| destroys += 1);
    data.destroy_now(|| destroys += 1);
    assert_eq!(destroys, 1);

    // 2. Dropping an active buffer defers destruction until `on_release`, and
    //    duplicate releases never double-destroy.
    let data = SinglePixelBufferData::new();
    let mut destroys = 0usize;
    data.mark_active();
    data.on_drop(|| destroys += 1);
    assert_eq!(destroys, 0);
    data.on_release(|| destroys += 1);
    assert_eq!(destroys, 1);
    data.on_release(|| destroys += 1);
    assert_eq!(destroys, 1);

    // 3. Reusing a buffer across release + re-attach + active re-attach keeps
    //    it alive until dropped and released.
    let data = SinglePixelBufferData::new();
    let mut destroys = 0usize;
    data.mark_active();
    data.on_release(|| destroys += 1);
    assert_eq!(destroys, 0);
    data.mark_active();
    data.mark_active();
    data.on_drop(|| destroys += 1);
    assert_eq!(destroys, 0);
    data.on_release(|| destroys += 1);
    assert_eq!(destroys, 1);

    // 4. `destroy_now` destroys an active buffer immediately once and suppresses
    //    later `on_release` and `on_drop`.
    let data = SinglePixelBufferData::new();
    let mut destroys = 0usize;
    data.mark_active();
    data.destroy_now(|| destroys += 1);
    assert_eq!(destroys, 1);
    data.on_release(|| destroys += 1);
    data.on_drop(|| destroys += 1);
    data.destroy_now(|| destroys += 1);
    assert_eq!(destroys, 1);
}

#[test]
fn test_surface_pause_tracker_suspended_withheld_combined_dedup_and_unmap() {
    let t0 = Instant::now();
    let mut tracker = SurfacePauseTracker::default();

    // 1. `Suspended` pauses and resumes instantaneously (`0 ms`) with deduplication.
    assert_eq!(tracker.on_suspended(false), None);
    assert_eq!(tracker.on_suspended(true), Some(true));
    assert_eq!(tracker.on_suspended(true), None);
    assert_eq!(tracker.on_suspended(false), Some(false));
    assert_eq!(tracker.on_suspended(false), None);

    // 2. Host `wl_surface.frame` withheld for `< threshold` does not pause;
    //    at `>= HOST_FRAME_WITHHELD_THRESHOLD` it pauses once and deduplicates.
    assert_eq!(
        tracker.check_frame_withheld(t0 + HOST_FRAME_WITHHELD_THRESHOLD),
        None
    );
    tracker.on_frame_requested(t0);
    // Repeated frame requests while unanswered preserve the earliest timestamp.
    tracker.on_frame_requested(t0 + Duration::from_millis(100));
    assert_eq!(
        tracker.check_frame_withheld(t0 + HOST_FRAME_WITHHELD_THRESHOLD - Duration::from_millis(1)),
        None
    );
    assert_eq!(
        tracker.check_frame_withheld(t0 + HOST_FRAME_WITHHELD_THRESHOLD),
        Some(true)
    );
    assert_eq!(
        tracker.check_frame_withheld(t0 + HOST_FRAME_WITHHELD_THRESHOLD + Duration::from_secs(1)),
        None
    );

    // 3. Host `wl_surface.frame` completion resumes immediately and clears the timer.
    assert_eq!(tracker.on_frame_done(), Some(false));
    assert_eq!(tracker.on_frame_done(), None);
    assert_eq!(
        tracker.check_frame_withheld(t0 + Duration::from_secs(5)),
        None
    );

    // 4. Combined `Suspended && frame_withheld` stays paused until BOTH clear.
    let t1 = t0 + Duration::from_secs(10);
    tracker.on_frame_requested(t1);
    assert_eq!(tracker.on_suspended(true), Some(true));
    // Withheld threshold crossed while already suspended emits no duplicate.
    assert_eq!(
        tracker.check_frame_withheld(t1 + HOST_FRAME_WITHHELD_THRESHOLD),
        None
    );
    // Clearing `Suspended` while `frame_withheld` is still active stays paused.
    assert_eq!(tracker.on_suspended(false), None);
    // Completing the withheld host frame now resumes immediately.
    assert_eq!(tracker.on_frame_done(), Some(false));

    // Symmetric order: `frame_withheld` clears first while `Suspended` holds pause.
    let t2 = t1 + Duration::from_secs(2);
    tracker.on_frame_requested(t2);
    assert_eq!(
        tracker.check_frame_withheld(t2 + HOST_FRAME_WITHHELD_THRESHOLD),
        Some(true)
    );
    assert_eq!(tracker.on_suspended(true), None);
    assert_eq!(tracker.on_frame_done(), None);
    assert_eq!(tracker.on_suspended(false), Some(false));

    // 5. Unmap clears pending frame wait and `frame_withheld`, resuming if not suspended.
    let t3 = t2 + Duration::from_secs(2);
    tracker.on_frame_requested(t3);
    assert_eq!(
        tracker.check_frame_withheld(t3 + HOST_FRAME_WITHHELD_THRESHOLD),
        Some(true)
    );
    assert_eq!(tracker.on_unmap(), Some(false));
    assert_eq!(tracker.on_unmap(), None);
    assert_eq!(
        tracker.check_frame_withheld(t3 + Duration::from_secs(5)),
        None
    );

    // Unmap while also `Suspended` clears the withheld frame wait without dropping `Suspended`.
    let t4 = t3 + Duration::from_secs(10);
    tracker.on_frame_requested(t4);
    assert_eq!(tracker.on_suspended(true), Some(true));
    assert_eq!(
        tracker.check_frame_withheld(t4 + HOST_FRAME_WITHHELD_THRESHOLD),
        None
    );
    assert_eq!(tracker.on_unmap(), None);
    assert_eq!(tracker.on_suspended(false), Some(false));
}

#[test]
fn test_fractional_scale_tracker_diff_skip_and_zero_guard() {
    let mut tracker = FractionalScaleTracker::default();

    // Invalid zero must be ignored both initially and after a valid scale.
    assert_eq!(tracker.on_preferred_scale(0), None);
    assert_eq!(tracker.on_preferred_scale(150), Some(150));
    assert_eq!(tracker.on_preferred_scale(150), None);
    assert_eq!(tracker.on_preferred_scale(0), None);
    // An ignored zero must not reset the previously sent value.
    assert_eq!(tracker.on_preferred_scale(150), None);

    // Transitions emit once and consecutive duplicates are skipped.
    assert_eq!(tracker.on_preferred_scale(180), Some(180));
    assert_eq!(tracker.on_preferred_scale(180), None);
    assert_eq!(tracker.on_preferred_scale(210), Some(210));
    assert_eq!(tracker.on_preferred_scale(210), None);
    assert_eq!(tracker.on_preferred_scale(120), Some(120));
    assert_eq!(tracker.on_preferred_scale(120), None);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_padded_shm_stride_swapchain_scroll_and_tile_decode() {
    use std::num::NonZeroUsize;

    use speshka::buffer_pointer::BufferPointer;
    use speshka::filtering::ClientTileCache;
    use speshka::filtering::ServerTileCache;
    use speshka::filtering::ShadowBuffer;
    use speshka::filtering::ValidatedTileStream;
    use speshka::sharding_compression::ShardingCompressor;
    use speshka::sharding_compression::ShardingDecompressor;
    use wprs_proto::serialization::framing::CompressedTileStream;
    use wprs_proto::serialization::framing::CompressionMode;
    use wprs_proto::serialization::wayland::BufferFormat;

    let w = 517usize;
    let h = 320usize;
    let wire_stride = w * 4;
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: wire_stride as i32,
        format: BufferFormat::Xrgb8888,
    };
    let local_stride = filtering::padded_shm_stride(meta) as usize;
    assert_eq!(local_stride, 2112);
    let byte_len = h * local_stride;

    let make_frame = |scroll_y: usize, salt: u8| -> Vec<u8> {
        let mut out = vec![0u8; h * wire_stride];
        for y in 0..h {
            let wy = y + scroll_y;
            for x in 0..w {
                let off = y * wire_stride + x * 4;
                out[off] = ((x.wrapping_mul(5) ^ wy.wrapping_mul(9)) as u8).wrapping_add(salt);
                out[off + 1] = ((x.wrapping_add(wy.wrapping_mul(3))) & 0xFF) as u8;
                out[off + 2] = ((wy.wrapping_mul(7)) & 0xFF) as u8;
                out[off + 3] = 0xFF;
            }
        }
        out
    };

    let f0 = make_frame(0, 0);
    let mut f1 = f0.clone();
    // Edit a small rect inside the right-edge tile.
    for y in 20..84 {
        for x in 460..w {
            let off = y * wire_stride + x * 4;
            f1[off] ^= 0x77;
            f1[off + 1] ^= 0x33;
        }
    }
    let f2 = make_frame(64, 0);
    let f3 = make_frame(128, 0);

    let mut comp = ShardingCompressor::new(NonZeroUsize::new(2).unwrap(), 1).unwrap();
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut srv = ServerTileCache::new();
    let mut cli = ClientTileCache::new();
    let mut shadow = ShadowBuffer::new();

    let encode_full = |frame: &[u8],
                       shadow: &mut ShadowBuffer,
                       srv: &mut ServerTileCache,
                       comp: &mut ShardingCompressor|
     -> Vec<u8> {
        let p = frame.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, frame.len()) };
        let mut st = None;
        filtering::filter_and_compress_full_streaming(
            bp,
            1,
            1,
            meta,
            CompressionMode::Lossless,
            Some(shadow),
            Some(srv),
            comp,
            |s| st = Some(s),
        );
        let mut wire = Vec::new();
        st.unwrap().framed_write(&mut wire).unwrap();
        wire
    };

    let encode_inc = |frame: &[u8],
                      shadow: &mut ShadowBuffer,
                      srv: &mut ServerTileCache,
                      comp: &mut ShardingCompressor|
     -> Vec<u8> {
        let p = frame.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, frame.len()) };
        let mut st = None;
        filtering::filter_and_compress_incremental_streaming(
            bp,
            1,
            1,
            meta,
            CompressionMode::Lossless,
            None,
            shadow,
            Some(srv),
            comp,
            |s| st = Some(s),
        );
        let mut wire = Vec::new();
        st.unwrap().framed_write(&mut wire).unwrap();
        wire
    };

    let mut slots: Vec<Vec<u8>> = vec![vec![0x5Au8; byte_len]];
    let mut active = 0usize;
    let mut back: Option<(usize, Option<Vec<TileRect>>)> = None;

    let mut apply_wire = |wire: &[u8], released: &[bool], expected: &[u8]| -> (usize, usize) {
        let mut rdr = wire;
        let mut parsed = None;
        CompressedTileStream::read_from_stream(&mut rdr, |s| {
            parsed = Some(s);
            Ok(())
        })
        .unwrap();
        let val = ValidatedTileStream::new(parsed.unwrap()).unwrap();
        let inc_rects = val.incremental_tile_rects().map(<[TileRect]>::to_vec);
        let copy_rects = val.copy_rects().to_vec();
        let reused_active = prepare_remote_swapchain(
            &mut slots,
            &mut active,
            &mut back,
            w as u32,
            h as u32,
            inc_rects.as_deref(),
            &copy_rects,
            |_, &idx| released[idx],
            |slots, _| {
                let idx = slots.len();
                slots.push(vec![0xAAu8; byte_len]);
                Ok(idx)
            },
            |slots, &src_idx, &dst_idx, region| {
                let (src, dst) = disjoint_slot_pair(slots, src_idx, dst_idx);
                filtering::copy_frame_region_parallel(
                    src,
                    dst,
                    byte_len,
                    local_stride,
                    region,
                    &mut decomp,
                );
            },
        )
        .unwrap();
        let canvas = &mut slots[active];
        if reused_active && !copy_rects.is_empty() {
            filtering::apply_copy_rects_in_place_parallel(
                canvas,
                local_stride,
                &copy_rects,
                &mut decomp,
            );
        }
        filtering::decompress_and_unfilter_streaming_with_stride(
            val,
            &mut decomp,
            canvas,
            local_stride,
            Some(&mut cli),
        )
        .unwrap();
        for y in 0..h {
            assert_eq!(
                &canvas[y * local_stride..y * local_stride + wire_stride],
                &expected[y * wire_stride..(y + 1) * wire_stride],
                "swapchain pixel mismatch on row {y}"
            );
        }
        (active, slots.len())
    };

    // Frame 0: full decode into slot 0.
    let w0 = encode_full(&f0, &mut shadow, &mut srv, &mut comp);
    assert_eq!(apply_wire(&w0, &[true], &f0), (0, 1));

    // Frame 1: incremental edit while slot 0 is busy -> allocates slot 1 + copies slot 0.
    let w1 = encode_inc(&f1, &mut shadow, &mut srv, &mut comp);
    assert_eq!(apply_wire(&w1, &[false], &f1), (1, 2));

    // Frame 2: scroll while slot 1 is busy and slot 0 is released -> cross-slot scroll copy.
    let w2 = encode_inc(&f2, &mut shadow, &mut srv, &mut comp);
    assert_eq!(apply_wire(&w2, &[true, false], &f2), (0, 2));

    // Frame 3: scroll while slot 0 is released -> in-place parallel scroll + dirty decode.
    let w3 = encode_inc(&f3, &mut shadow, &mut srv, &mut comp);
    assert_eq!(apply_wire(&w3, &[true, true], &f3), (0, 2));

    // Frame 4: return to f0 -> tile-cache hits blitted onto padded swapchain slot.
    let w4 = encode_inc(&f0, &mut shadow, &mut srv, &mut comp);
    assert_eq!(apply_wire(&w4, &[false, true], &f0), (1, 2));
}

#[test]
fn test_remote_buffer_swapchain_2d_copy_rects_and_multipane() {
    let div = if cfg!(miri) { 4u32 } else { 1u32 };
    let sc = |v: u32| v / div;
    let width = sc(800) as usize;
    let height = sc(512) as usize;
    let stride = width * 4 + 24; // padded stride

    let make_frame =
        |seed: usize| -> Vec<u8> { make_unique_rows(width, height, stride, seed as u8) };

    let mut frame = make_frame(1);
    let mut slots = vec![frame.clone()];
    let mut active = 0usize;
    let mut back: Option<(usize, Option<Vec<TileRect>>)> = None;
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();

    // Sequence exercising in-place reuse, cross-slot swap, and triple-buffer
    // allocation across horizontal overlap (both signs), 2D diagonal,
    // 2-pane simultaneous vertical + horizontal blits, and disjoint drag.
    let steps: Vec<(Vec<CopyRect>, Vec<TileRect>, Vec<bool>)> = vec![
        // 1. Horizontal shift left (same-row overlapping), in-place reuse on slot 0.
        (
            vec![CopyRect {
                src_x: sc(112),
                src_y: sc(48),
                dst_x: sc(32),
                dst_y: sc(48),
                w: sc(640),
                h: sc(400),
            }],
            vec![tr(sc(672), sc(48), sc(80), sc(400))],
            vec![true],
        ),
        // 2. Horizontal shift right (same-row overlapping), swap allocates slot 1.
        (
            vec![CopyRect {
                src_x: sc(32),
                src_y: sc(48),
                dst_x: sc(96),
                dst_y: sc(48),
                w: sc(656),
                h: sc(400),
            }],
            vec![tr(sc(32), sc(48), sc(64), sc(400))],
            vec![false],
        ),
        // 3. 2D diagonal pan (`dx = -48, dy = -32`), ping-pong back to slot 0.
        (
            vec![CopyRect {
                src_x: sc(80),
                src_y: sc(64),
                dst_x: sc(32),
                dst_y: sc(32),
                w: sc(680),
                h: sc(416),
            }],
            vec![
                tr(sc(712), sc(32), sc(48), sc(448)),
                tr(sc(32), sc(448), sc(680), sc(32)),
            ],
            vec![true, false],
        ),
        // 4. Simultaneous 2-pane: left pane vertical + right pane horizontal, ping-pong to slot 1.
        (
            vec![
                CopyRect {
                    src_x: sc(16),
                    src_y: sc(64),
                    dst_x: sc(16),
                    dst_y: sc(32),
                    w: sc(320),
                    h: sc(400),
                },
                CopyRect {
                    src_x: sc(416),
                    src_y: sc(32),
                    dst_x: sc(368),
                    dst_y: sc(32),
                    w: sc(320),
                    h: sc(400),
                },
            ],
            vec![
                tr(sc(16), sc(432), sc(320), sc(32)),
                tr(sc(688), sc(32), sc(48), sc(400)),
            ],
            vec![false, true],
        ),
        // 5. Same 2-pane in-place on slot 1 + disjoint floating panel drag on triple-buffer slot 2.
        (
            vec![CopyRect {
                src_x: sc(20),
                src_y: sc(20),
                dst_x: sc(420),
                dst_y: sc(220),
                w: sc(320),
                h: sc(260),
            }],
            vec![tr(sc(20), sc(20), sc(320), sc(260))],
            vec![false, false],
        ),
        // 6. Disjoint drag in-place on slot 2.
        (
            vec![CopyRect {
                src_x: sc(420),
                src_y: sc(220),
                dst_x: sc(40),
                dst_y: sc(28),
                w: sc(320),
                h: sc(260),
            }],
            vec![tr(sc(420), sc(220), sc(320), sc(260))],
            vec![false, false, true],
        ),
    ];

    for (idx, (crs, exposed_tiles, rel)) in steps.into_iter().enumerate() {
        // Compute exact reference frame by applying `crs` in place then writing fresh
        // exposed tile pixels.
        filtering::apply_copy_rects_in_place(&mut frame, stride, &crs);
        let fresh = make_unique_rows(
            width,
            height,
            stride,
            (idx as u8).wrapping_mul(37).wrapping_add(5),
        );
        for &tile in &exposed_tiles {
            patch_rect(&mut frame, &fresh, stride, tile);
        }

        apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            &rel,
            &frame,
            Some(&exposed_tiles),
            &crs,
            width,
            height,
            stride,
        );
        assert_visible_eq(&slots[active], &frame, width, height, stride);
    }
}

#[test]
fn test_remote_buffer_swapchain_skip_and_subtract_covered_copy() {
    let scale = if cfg!(miri) { 1usize } else { 4usize };
    let width = 128 * scale;
    let height = 96 * scale;
    let stride = width * 4 + 16;
    let byte_len = height * stride;
    let q = (32 * scale) as u32;
    let p = (64 * scale) as u32;

    let make_frame = |seed: u8| -> Vec<u8> { make_patterned_bytes(byte_len, seed, 41) };
    let patch = |frame: &mut [u8], seed: u8, rects: &[TileRect]| {
        let src = make_frame(seed);
        for &rect in rects {
            patch_rect(frame, &src, stride, rect);
        }
    };
    let make_grid = |step: u32| -> Vec<TileRect> {
        let mut out = Vec::new();
        let mut y = 0u32;
        while y < height as u32 {
            let th = (height as u32 - y).min(step);
            let mut x = 0u32;
            while x < width as u32 {
                let tw = (width as u32 - x).min(step);
                out.push(tr(x, y, tw, th));
                x += step;
            }
            y += step;
        }
        out
    };

    let full_256 = make_grid(p);
    let full_128 = make_grid(q);
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();

    // 1. `Allocated` 2nd slot + 100% disjoint `cur` coverage -> 0 bytes copied,
    // `back` promoted to `None`, bit-exact canvas (overwriting 0xAA poison).
    {
        let mut frame = make_frame(1);
        let mut slots = vec![frame.clone()];
        let mut active = 0usize;
        let mut back: Option<(usize, Option<Vec<TileRect>>)> = None;

        frame = make_frame(2);
        let (copied, alloc) = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            &[false],
            &frame,
            Some(&full_256),
            &[],
            width,
            height,
            stride,
        );
        assert_eq!((active, slots.len(), copied, alloc), (1, 2, 0, Some(false)));
        assert_eq!(back, Some((0, None)));
        assert_visible_eq(&slots[active], &frame, width, height, stride);

        // 2. `prev_rects == None` + 100% disjoint `cur` coverage (fine 128x128
        // split tiles) -> 0 bytes copied, bit-exact canvas.
        frame = make_frame(3);
        let (copied, alloc) = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            &[true, false],
            &frame,
            Some(&full_128),
            &[],
            width,
            height,
            stride,
        );
        assert_eq!((active, slots.len(), copied, alloc), (0, 2, 0, None));
        assert_eq!(back, Some((1, None)));
        assert_visible_eq(&slots[active], &frame, width, height, stride);

        // 3. `prev_rects == None` + partial 75% `cur` coverage -> copies only
        // the 25% uncovered complement pixels (not full `byte_len`).
        let top_75: Vec<TileRect> = full_128
            .iter()
            .copied()
            .filter(|r| r.y < p || r.x < p)
            .collect();
        patch(&mut frame, 4, &top_75);
        let expected_uncov_bytes =
            (width * height - (p as usize) * width - (q as usize) * (p as usize)) * 4;
        let (copied, alloc) = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            &[false, true],
            &frame,
            Some(&top_75),
            &[],
            width,
            height,
            stride,
        );
        assert_eq!(
            (active, slots.len(), copied, alloc),
            (1, 2, expected_uncov_bytes, None)
        );
        assert_visible_eq(&slots[active], &frame, width, height, stride);

        // 4. `prev_rects == Some(prev)` (from step 3, 10 tiles covering ~83% > 75%)
        // followed by small 1-tile edit (< 25%) upgrades to `SlotCopyRegion::Full`
        // while remaining bit-exact.
        let tiny = [tr(0, 0, q / 2, q / 2)];
        patch(&mut frame, 5, &tiny);
        let (copied, alloc) = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            &[true, false],
            &frame,
            Some(&tiny),
            &[],
            width,
            height,
            stride,
        );
        assert_eq!((active, slots.len(), copied, alloc), (0, 2, byte_len, None));
        assert_visible_eq(&slots[active], &frame, width, height, stride);

        // 5. `prev_rects == Some(prev)` + 100% `cur` coverage (with finer tiles
        // than `prev` so single-rect containment alone would miss) -> 0 bytes copied.
        let coarse = [tr(0, 0, p, p)];
        patch(&mut frame, 6, &coarse);
        let _ = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            &[false, true],
            &frame,
            Some(&coarse),
            &[],
            width,
            height,
            stride,
        );
        assert_eq!(back, Some((0, Some(coarse.to_vec()))));

        frame = make_frame(7);
        let (copied, alloc) = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            &[true, false],
            &frame,
            Some(&full_128),
            &[],
            width,
            height,
            stride,
        );
        assert_eq!((active, slots.len(), copied, alloc), (0, 2, 0, None));
        assert_eq!(back, Some((1, None)));
        assert_visible_eq(&slots[active], &frame, width, height, stride);
    }

    // 6. `Allocated` 2nd slot + partial 75% `cur` coverage copies only the 25%
    // uncovered complement and leaves zero 0xAA poison pixels.
    {
        let mut frame = make_frame(10);
        let mut slots = vec![frame.clone()];
        let mut active = 0usize;
        let mut back: Option<(usize, Option<Vec<TileRect>>)> = None;

        let mid_band: Vec<TileRect> = full_128.iter().copied().filter(|r| r.y < p).collect();
        patch(&mut frame, 11, &mid_band);
        let expected_uncov_bytes = width * (height - p as usize) * 4;
        let (copied, alloc) = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            &[false],
            &frame,
            Some(&mid_band),
            &[],
            width,
            height,
            stride,
        );
        assert_eq!(
            (active, slots.len(), copied, alloc),
            (1, 2, expected_uncov_bytes, Some(false))
        );
        assert_visible_eq(&slots[active], &frame, width, height, stride);

        // 7. `prev_rects == Some([coarse 256x256])` partially overwritten by 3 of
        // its 4 `128x128` quadrants -> copies only the single uncovered quadrant!
        let coarse = [tr(0, 0, p, p)];
        patch(&mut frame, 12, &coarse);
        let _ = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            &[true, false],
            &frame,
            Some(&coarse),
            &[],
            width,
            height,
            stride,
        );
        let three_quads = [tr(0, 0, q, q), tr(q, 0, q, q), tr(0, q, q, q)];
        patch(&mut frame, 13, &three_quads);
        let (copied, _) = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            &[false, true],
            &frame,
            Some(&three_quads),
            &[],
            width,
            height,
            stride,
        );
        assert_eq!(copied, (q as usize) * (q as usize) * 4);
        assert_visible_eq(&slots[active], &frame, width, height, stride);
    }

    // 8. `prev_rects == None` + adversarial fragmented `cur` covering >= 25%
    // that exceeds `MAX_COMPLEMENT_RECTS` falls back cleanly to `SlotCopyRegion::Full`.
    {
        let mut frame = make_frame(20);
        let mut slots = vec![frame.clone()];
        let mut active = 0usize;
        let mut back: Option<(usize, Option<Vec<TileRect>>)> = None;

        // 16x12 grid of staggered holes covering ~37% of the canvas whose
        // unaligned rows fragment past `MAX_COMPLEMENT_RECTS`.
        let mut fragmented = Vec::new();
        for ty in 0..12u32 {
            for tx in 0..16u32 {
                if cfg!(miri) {
                    let ox = 1 + (ty * 3 + tx) % 2;
                    let oy = 1 + (tx * 5 + ty) % 2;
                    fragmented.push(tr(tx * 8 + ox, ty * 8 + oy, 5, 5));
                } else {
                    let ox = 2 + ((ty * 3 + tx) % 5) * 2;
                    let oy = 2 + ((tx * 5 + ty) % 5) * 2;
                    fragmented.push(tr(tx * 32 + ox, ty * 32 + oy, 20, 20));
                }
            }
        }
        assert!(
            rects_complement_bounded(
                width as u32,
                height as u32,
                &fragmented,
                MAX_COMPLEMENT_RECTS,
            )
            .is_none(),
            "test pattern must exceed MAX_COMPLEMENT_RECTS",
        );
        patch(&mut frame, 21, &fragmented);
        let (copied, alloc) = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            &[false],
            &frame,
            Some(&fragmented),
            &[],
            width,
            height,
            stride,
        );
        assert_eq!(
            (active, slots.len(), copied, alloc),
            (1, 2, byte_len, Some(false))
        );
        assert_visible_eq(&slots[active], &frame, width, height, stride);
    }
}

#[test]
fn test_remote_buffer_swapchain_variable_dy_scroll_no_double_copy() {
    let width = 512usize;
    let height = 384usize;
    let stride = width * 4 + 16;
    let byte_len = height * stride;
    let doc_h = height + 300;
    let doc = make_unique_rows(width, doc_h, stride, 3);
    let slice_frame = |scroll_y: usize| -> Vec<u8> {
        doc[scroll_y * stride..(scroll_y + height) * stride].to_vec()
    };

    let mut scroll_y = 0usize;
    let mut slots = vec![slice_frame(scroll_y)];
    let mut active = 0usize;
    let mut back: Option<(usize, Option<Vec<TileRect>>)> = None;
    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();

    // Variable-dy 2-slot ping-pong (`dy = 6 -> 12 -> 8 -> 128`):
    // - Step 0 (`Allocated`, `prev == None`): exposed strip tiled into 4 x `128x6`
    //   tiles must subtract cleanly so ONLY the `CopyRect` is copied (0 unchanged-rect bytes).
    // - Step 1 (`dy = 12 > 6`, `prev == Some([copy_dst(0..378), ...])`): subtracting
    //   `copy_dst(0..372)` + `cur(372..384)` must copy 0 unchanged-rect bytes (no 2x viewport copy!).
    // - Step 2 (`dy = 8 < 12`) & Step 3 (`dy = 128 > 8`): same 0 unchanged-rect bytes.
    let steps: [(usize, [bool; 2]); 4] = [
        (6, [false, true]),
        (12, [true, false]),
        (8, [false, true]),
        (128, [true, false]),
    ];
    for (idx, (dy, rel_mask)) in steps.into_iter().enumerate() {
        scroll_y += dy;
        let frame = slice_frame(scroll_y);
        let cr = CopyRect {
            src_x: 0,
            src_y: dy as u32,
            dst_x: 0,
            dst_y: 0,
            w: width as u32,
            h: (height - dy) as u32,
        };
        // Tile the newly exposed bottom strip into 4 narrow tiles (no single tile
        // covers the full width, exercising multi-tile complement subtraction).
        let exposed: Vec<TileRect> = (0..4u32)
            .map(|tx| tr(tx * 128, (height - dy) as u32, 128, dy as u32))
            .collect();
        let rel = &rel_mask[..slots.len()];
        let (copied, _) = apply_remote_frame(
            &mut active,
            &mut back,
            &mut slots,
            &mut decomp,
            rel,
            &frame,
            Some(&exposed),
            &[cr],
            width,
            height,
            stride,
        );
        assert_visible_eq(&slots[active], &frame, width, height, stride);
        let expected_copy_bytes = width * (height - dy) * 4;
        assert_eq!(
            copied, expected_copy_bytes,
            "step {idx} (dy={dy}) copied {copied} B, expected exact CopyRect bytes {expected_copy_bytes} B",
        );
    }
    assert_eq!(byte_len, height * stride);
}

#[test]
fn test_toplevel_icon_size_collector() {
    let mut collector = ToplevelIconSizeCollector::default();
    collector.on_icon_size(0);
    collector.on_icon_size(-16);
    collector.on_icon_size(48);
    collector.on_icon_size(24);
    collector.on_icon_size(48);
    assert_eq!(collector.on_done(), vec![48, 24]);

    // A subsequent `done` with no preceding sizes yields an empty list.
    assert_eq!(collector.on_done(), Vec::<u32>::new());

    // Cap at `MAX_TOPLEVEL_ICON_SIZES`.
    for size in 1..=(MAX_TOPLEVEL_ICON_SIZES as i32 + 8) {
        collector.on_icon_size(size);
    }
    let capped = collector.on_done();
    assert_eq!(capped.len(), MAX_TOPLEVEL_ICON_SIZES);
    assert_eq!(capped[0], 1);
    assert_eq!(
        capped[MAX_TOPLEVEL_ICON_SIZES - 1],
        MAX_TOPLEVEL_ICON_SIZES as u32
    );
}

#[test]
fn test_format_toplevel_title_variants() {
    use crate::client::xdg_shell::GrabTitleStatus;
    use crate::client::xdg_shell::format_toplevel_title;

    assert_eq!(
        format_toplevel_title("", Some("Editor"), false, GrabTitleStatus::None),
        "Editor"
    );
    assert_eq!(
        format_toplevel_title("", Some("Editor"), true, GrabTitleStatus::None),
        "[reconnecting] Editor"
    );
    assert_eq!(
        format_toplevel_title("[remote] ", Some("Editor"), false, GrabTitleStatus::None),
        "[remote] Editor"
    );
    assert_eq!(
        format_toplevel_title("[remote] ", Some("Editor"), true, GrabTitleStatus::None),
        "[reconnecting] [remote] Editor"
    );
    assert_eq!(
        format_toplevel_title("", None, false, GrabTitleStatus::None),
        ""
    );
    assert_eq!(
        format_toplevel_title("", None, true, GrabTitleStatus::None),
        "[reconnecting] "
    );
    assert_eq!(
        format_toplevel_title("[remote] ", None, false, GrabTitleStatus::None),
        "[remote] "
    );
    assert_eq!(
        format_toplevel_title("[remote] ", None, true, GrabTitleStatus::None),
        "[reconnecting] [remote] "
    );
}
