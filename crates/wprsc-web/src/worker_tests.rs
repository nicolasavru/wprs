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

use speshka::format::AlphaChannel;
use speshka::format::BufferFormat;
use speshka::format::CompressedTile;
use speshka::format::EncodedBytes;
use speshka::format::LeafPayload;
use speshka::format::TilePayload;
use speshka::format::TileRect;

use crate::worker::TileDecodeWorker;
use crate::worker::append_decoded_tile_entry;
use crate::worker::blit_decoded_tile_batch;
use crate::worker::pack_worker_tile_batch;
use crate::worker::parse_worker_tile_batch;

#[test]
fn worker_packs_decodes_and_blits_lossless_and_palette_tiles() {
    let rect0 = TileRect {
        x: 0,
        y: 0,
        w: 4,
        h: 4,
    };
    let rect1 = TileRect {
        x: 4,
        y: 0,
        w: 4,
        h: 4,
    };
    // 2-color opaque palette tile: 16 pixels -> 2 bytes (1 bpp).
    let tile0 = CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Palette {
            has_alpha: false,
            palette: vec![10, 20, 30, 40, 50, 60],
            data: EncodedBytes::Uncompressed(vec![0b1010_1010, 0b0101_0101]),
        }),
    };
    // Uncompressed AoS tile with predictor=None (0) for all 4 rows -> 1 byte predictor.
    let tile1 = CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::AosZstd {
            predictors: vec![0],
            color: EncodedBytes::Uncompressed(vec![0u8; 16 * 3]),
            alpha: AlphaChannel::Omitted,
        }),
    };

    let tile_rects = [rect0, rect1];
    let tiles = [tile0, tile1];
    let (count, packed) =
        pack_worker_tile_batch(&tile_rects, &tiles, BufferFormat::Xrgb8888).unwrap();
    assert_eq!(count, 2);

    let jobs = parse_worker_tile_batch(&packed).unwrap();
    assert_eq!(jobs.len(), 2);

    let mut worker = TileDecodeWorker::new().unwrap();
    let mut decoded_batch = Vec::new();
    decoded_batch.extend_from_slice(&(jobs.len() as u32).to_le_bytes());
    for (tile_idx, rect, job) in jobs {
        let (w, h, pixels) = worker.decode_tile_job(job).unwrap();
        assert_eq!((w, h), (rect.w, rect.h));
        assert_eq!(pixels.len(), (w * h * 4) as usize);
        append_decoded_tile_entry(&mut decoded_batch, tile_idx, rect, pixels);
    }

    let mut surface = vec![0xCCu8; 8 * 4 * 4];
    let applied =
        blit_decoded_tile_batch(&decoded_batch, &tile_rects, &mut surface, 8, 4, 32).unwrap();
    assert_eq!(applied, 2);

    // Pixel (0, 0) in rect0 had index 0 -> BGR [10, 20, 30, 0xFF].
    assert_eq!(&surface[0..4], &[10, 20, 30, 0xFF]);
    // Pixel (1, 0) in rect0 had index 1 -> BGR [40, 50, 60, 0xFF].
    assert_eq!(&surface[4..8], &[40, 50, 60, 0xFF]);
    // Pixel (4, 0) in rect1 had zero SubGreen -> BGRA [0, 0, 0, 0xFF].
    assert_eq!(&surface[16..20], &[0, 0, 0, 0xFF]);
}
