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

#![no_main]

use std::cell::RefCell;
use std::io::Cursor;
use std::num::NonZeroUsize;

use libfuzzer_sys::fuzz_target;
use speshka::filtering;
use speshka::filtering::ClientTileCache;
use speshka::filtering::ValidatedTileStream;
use speshka::sharding_compression::ShardingDecompressor;
use wprs_proto::serialization::framing::CompressedTileStream;
use wprs_proto::serialization::framing::TileCacheConfig;

/// Cap per-iteration canvas allocations so valid huge headers (e.g. 16384x16384)
/// still exercise `ValidatedTileStream::new` without exhausting libFuzzer's RSS
/// budget.
const MAX_FUZZ_CANVAS_BYTES: usize = 2 * 1024 * 1024;
const MAX_FRAMES_PER_INPUT: usize = 4;

thread_local! {
    static DECOMPRESSOR: RefCell<ShardingDecompressor> = RefCell::new(
        ShardingDecompressor::new(NonZeroUsize::MIN).expect("ShardingDecompressor::new(1)")
    );
    static CANVAS_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn make_tile_cache(mode: u8) -> Option<ClientTileCache> {
    match mode {
        0 => None,
        1 => Some(ClientTileCache::with_budgets(
            512 * 1024,
            TileCacheConfig::new(256 * 1024, 64).expect("valid L2 config"),
        )),
        2 => Some(ClientTileCache::with_budgets(
            0,
            TileCacheConfig::new(256 * 1024, 64).expect("valid L2 config"),
        )),
        _ => Some(ClientTileCache::with_budgets(
            64 * 1024,
            TileCacheConfig::new(16 * 1024, 8).expect("valid L2 config"),
        )),
    }
}

fn fuzz_frames(data: &[u8]) {
    let Some((&config, rest)) = data.split_first() else {
        return;
    };
    let mut tile_cache = make_tile_cache(config & 0x03);
    let use_padded_stride = (config & 0x04) != 0;
    let puts_only_mask = (config >> 3) & 0x0F;
    let pre_reset_before_validate = (config & 0x80) != 0;

    let mut cursor = Cursor::new(rest);
    DECOMPRESSOR.with(|decomp_cell| {
        let mut decompressor = decomp_cell.borrow_mut();
        CANVAS_SCRATCH.with(|canvas_cell| {
            let mut canvas = canvas_cell.borrow_mut();
            for frame_idx in 0..MAX_FRAMES_PER_INPUT {
                if cursor.position() as usize >= rest.len() {
                    break;
                }
                let mut captured: Option<CompressedTileStream> = None;
                let read_res = CompressedTileStream::read_from_stream(&mut cursor, |stream| {
                    captured = Some(stream);
                    Ok(())
                });
                let Some(stream) = captured else {
                    break;
                };

                if pre_reset_before_validate
                    && let Some(cfg) = stream.header.reset_tile_cache
                    && let Some(cache) = tile_cache.as_mut()
                {
                    let reset_res = cache.reset_in_band(cfg);
                    if reset_res.is_err() {
                        if read_res.is_err() {
                            break;
                        }
                        continue;
                    }
                }

                let Ok(validated) = ValidatedTileStream::new(stream) else {
                    if read_res.is_err() {
                        break;
                    }
                    continue;
                };

                let puts_only = (puts_only_mask & (1u8 << frame_idx)) != 0;
                if puts_only && let Some(cache) = tile_cache.as_mut() {
                    let res =
                        filtering::decompress_cache_puts_only(validated, &mut decompressor, cache);
                    drop(res);
                } else {
                    let metadata = validated.metadata();
                    let output_stride = if use_padded_stride {
                        filtering::padded_shm_stride(metadata) as usize
                    } else {
                        metadata.stride as usize
                    };
                    let Some(canvas_bytes) = (metadata.height as usize).checked_mul(output_stride)
                    else {
                        break;
                    };
                    if canvas_bytes <= MAX_FUZZ_CANVAS_BYTES {
                        let needed = canvas_bytes + 68;
                        if canvas.len() < needed {
                            canvas.resize(needed, 0xA5);
                        }
                        let align_off = canvas.as_ptr().align_offset(64);
                        let start = if use_padded_stride {
                            align_off
                        } else {
                            align_off + 4
                        };
                        let frame_buf = &mut canvas[start..start + canvas_bytes];
                        if !validated.copy_rects().is_empty() {
                            filtering::apply_copy_rects_in_place_parallel(
                                frame_buf,
                                output_stride,
                                validated.copy_rects(),
                                &mut decompressor,
                            );
                        }
                        let res = filtering::decompress_and_unfilter_streaming_with_stride(
                            validated,
                            &mut decompressor,
                            frame_buf,
                            output_stride,
                            tile_cache.as_mut(),
                        );
                        drop(res);
                    }
                }

                if read_res.is_err() {
                    break;
                }
            }
        });
    });
}

fuzz_target!(|data: &[u8]| {
    fuzz_frames(data);
});
