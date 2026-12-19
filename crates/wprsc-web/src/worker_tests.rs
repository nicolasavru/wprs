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

use speshka::format::BandDictKind;
use speshka::format::BandDictMeta;
use speshka::format::BandDictOp;
use speshka::format::CompressedTile;
use speshka::format::EncodedBytes;
use speshka::format::LeafPayload;
use speshka::format::SubTile;
use speshka::format::TilePayload;
use speshka::format::TileRect;

use crate::worker::TileDecodeWorker;
use crate::worker::append_decoded_tile_entry;
use crate::worker::apply_worker_decoded_batch;
use crate::worker::encode_worker_dict_sync;
use crate::worker::pack_worker_tile_batch;
use crate::worker::parse_worker_tile_batch;

#[test]
fn pack_decode_and_apply_split_and_palette_tiles_skipping_solid() {
    let rect0 = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let rect1 = TileRect {
        x: 16,
        y: 0,
        w: 32,
        h: 32,
    };
    let rect2 = TileRect {
        x: 48,
        y: 0,
        w: 16,
        h: 16,
    };
    let tile_rects = [rect0, rect1, rect2];

    // Tile 0: Solid -> skipped from worker batch (`W2`), decoded on main thread.
    let t0 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
    };

    // Tile 1: Split tile with non-zero frame-space origin (16, 0) -> tests
    // zero-clone `write_worker_framed` relative sub-tile framing (`G9`).
    let t1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Split(vec![
            SubTile {
                rect: TileRect {
                    x: 16,
                    y: 0,
                    w: 16,
                    h: 32,
                },
                payload: LeafPayload::Solid([10, 20, 30, 0xFF]),
            },
            SubTile {
                rect: TileRect {
                    x: 32,
                    y: 0,
                    w: 16,
                    h: 32,
                },
                payload: LeafPayload::Palette {
                    has_alpha: false,
                    palette: vec![100, 110, 120, 200, 210, 220],
                    data: EncodedBytes::Uncompressed(vec![0x55; 64]),
                },
            },
        ]),
    };

    // Tile 2: Palette leaf.
    let t2 = CompressedTile {
        tile_idx: 2,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Palette {
            has_alpha: false,
            palette: vec![1, 2, 3, 4, 5, 6],
            data: EncodedBytes::Uncompressed(vec![0xFF; 32]),
        }),
    };

    let (count, packed) = pack_worker_tile_batch(&tile_rects, &[t0, t1, t2], false, false).unwrap();
    // Only tiles 1 and 2 are packed; Solid tile 0 is skipped!
    assert_eq!(count, 2);

    let jobs = parse_worker_tile_batch(&packed).unwrap();
    assert_eq!(jobs.len(), 2);
    assert_eq!(jobs[0].0, 1);
    assert_eq!(jobs[1].0, 2);

    let mut worker = TileDecodeWorker::new().unwrap();
    let mut decoded_batch = Vec::new();
    decoded_batch.extend_from_slice(&(jobs.len() as u32).to_le_bytes());
    for (tile_idx, rect, job) in jobs {
        let (got_idx, got_rect, px) = worker.decode_tile_job(job).unwrap();
        assert_eq!(got_idx, tile_idx);
        assert_eq!(got_rect, rect);
        let px_copy = px.to_vec();
        assert_eq!(px_copy.as_slice(), worker.last_pixels());
        append_decoded_tile_entry(&mut decoded_batch, got_idx, got_rect, &px_copy);
    }

    let frame_w = 64u32;
    let frame_h = 32u32;
    let stride = (frame_w * 4) as usize;
    let mut dst = vec![0u8; (frame_h as usize) * stride];
    let applied = apply_worker_decoded_batch(
        &decoded_batch,
        &tile_rects,
        &mut dst,
        stride,
        frame_w,
        frame_h,
    )
    .unwrap();
    assert_eq!(applied, 2);

    // Tile 0 (Solid) was intentionally untouched by worker batch.
    assert_eq!(&dst[0..4], &[0, 0, 0, 0]);
    // Tile 1 left half at x=16 is solid [10, 20, 30, 0xFF].
    assert_eq!(&dst[16 * 4..16 * 4 + 4], &[10, 20, 30, 0xFF]);
    // Tile 1 right half at x=32 has 1-bpp 0x55 -> bit 0 = 1 -> color 1 [200, 210, 220, 0xFF].
    assert_eq!(&dst[32 * 4..32 * 4 + 4], &[200, 210, 220, 0xFF]);
    assert_eq!(&dst[33 * 4..33 * 4 + 4], &[100, 110, 120, 0xFF]);
    // Tile 2 at x=48 has all 1s -> color 1 [4, 5, 6, 0xFF].
    assert_eq!(&dst[48 * 4..48 * 4 + 4], &[4, 5, 6, 0xFF]);
}

#[test]
fn worker_dict_sync_roundtrip_and_reset() {
    let mut worker = TileDecodeWorker::new().unwrap();
    assert_eq!(worker.active_dict_count(), 0);

    let ops = vec![BandDictOp::Define {
        dict_id: 7,
        kind: BandDictKind::RawContent,
        meta: BandDictMeta {
            dict_bg: [20, 30, 40],
            dict_pad_h: 16,
        },
        data: EncodedBytes::Uncompressed(vec![0xAB; 128]),
    }];
    let encoded = encode_worker_dict_sync(false, &ops).unwrap();
    worker.apply_dict_sync(&encoded).unwrap();
    assert_eq!(worker.active_dict_count(), 1);

    let retire = encode_worker_dict_sync(false, &[BandDictOp::Retire { dict_id: 7 }]).unwrap();
    worker.apply_dict_sync(&retire).unwrap();
    assert_eq!(worker.active_dict_count(), 0);

    worker.apply_dict_sync(&encoded).unwrap();
    assert_eq!(worker.active_dict_count(), 1);
    let reset = encode_worker_dict_sync(true, &[]).unwrap();
    worker.apply_dict_sync(&reset).unwrap();
    assert_eq!(worker.active_dict_count(), 0);
}

#[test]
fn parse_worker_tile_batch_rejects_inflated_count_without_oom() {
    let mut malformed = [0u8; 32];
    malformed[0..4].copy_from_slice(&0x7473_6f48u32.to_le_bytes());
    assert!(parse_worker_tile_batch(&malformed).is_err());

    malformed[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(parse_worker_tile_batch(&malformed).is_err());
}
