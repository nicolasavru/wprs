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

use std::hint::black_box;

use speshka::format::TILE_H;
use speshka::format::TILE_W;
use speshka::format::TilePayload;
use speshka::format::TileRect;
use wprsc_web::client::ClientInput;
use wprsc_web::client::WebClient;
use wprsc_web::client::WebClientConfig;
use wprsc_web::protocol::WireItem;
use wprsc_web::protocol::WireReader;
use wprsc_web::vram_l1::VramCmdEncoder;
use wprsc_web::vram_l1::try_encode_tile_wgsl;
use wprsc_web::worker::TileDecodeWorker;
use wprsc_web::worker::for_each_worker_decoded_tile;
use wprsc_web::worker::parse_worker_tile_batch;

/// Cap WireReader buffer in fuzzing so malformed frames cannot blow RSS while
/// still exercising full framing, chunking, and cap-enforcement paths.
const FUZZ_WIRE_MAX_BYTES: usize = 512 * 1024;

#[derive(Debug, Eq, PartialEq)]
enum ItemSummary {
    Handshake,
    Request,
    RawBufferStart(usize),
    RawBufferTileChunk(usize),
    RawBufferEnd,
    VideoFrame(usize),
    Displaced,
}

fn summarize(item: &WireItem) -> ItemSummary {
    match item {
        WireItem::Handshake(_) => ItemSummary::Handshake,
        WireItem::Request(_) => ItemSummary::Request,
        WireItem::RawBufferStart(h) => ItemSummary::RawBufferStart(h.tile_rects.len()),
        WireItem::RawBufferTileChunk(tiles) => ItemSummary::RawBufferTileChunk(tiles.len()),
        WireItem::RawBufferEnd => ItemSummary::RawBufferEnd,
        WireItem::VideoFrame(vf) => ItemSummary::VideoFrame(vf.payload.len()),
        WireItem::Displaced => ItemSummary::Displaced,
    }
}

fn drain_reader(
    reader: &mut WireReader,
    data: &[u8],
    chunk_step: usize,
) -> (Vec<ItemSummary>, bool) {
    let mut items = Vec::new();
    let mut pos = 0usize;
    let mut step = chunk_step.max(1);
    while pos < data.len() {
        let end = (pos + step).min(data.len());
        if reader.push_bytes(&data[pos..end]).is_err() {
            assert!(reader.buffered_len() <= FUZZ_WIRE_MAX_BYTES);
            return (items, true);
        }
        assert!(reader.buffered_len() <= FUZZ_WIRE_MAX_BYTES);
        pos = end;
        if chunk_step < data.len() {
            step = (step * 3) % 37 + 1;
        }
        loop {
            match reader.next_item() {
                Ok(Some(item)) => items.push(summarize(&item)),
                Ok(None) => break,
                Err(_) => return (items, true),
            }
            if items.len() >= 128 {
                return (items, false);
            }
        }
    }
    (items, false)
}

fn fuzz_wire_reader(data: &[u8]) {
    let Some((&flags, rest)) = data.split_first() else {
        return;
    };
    let object_lane = (flags & 0x01) != 0;
    let make_reader = || {
        if object_lane {
            WireReader::new_object_lane()
        } else {
            WireReader::with_max_buffer_bytes(FUZZ_WIRE_MAX_BYTES)
        }
    };
    let (Ok(mut whole), Ok(mut chunked)) = (make_reader(), make_reader()) else {
        return;
    };
    let (items_whole, err_whole) = drain_reader(&mut whole, rest, rest.len().max(1));
    let (items_chunked, err_chunked) = drain_reader(&mut chunked, rest, 1);
    if !object_lane && items_whole.len() < 128 && items_chunked.len() < 128 {
        assert_eq!(
            err_whole, err_chunked,
            "WireReader error status must be invariant across chunk splits"
        );
        // RawBufferTileChunk batching may split a frame's tiles differently
        // depending on arrival boundaries, so compare non-chunk items and total
        // tile counts.
        let flatten = |seq: &[ItemSummary]| -> (Vec<u8>, usize) {
            let mut tags = Vec::new();
            let mut tiles = 0usize;
            for item in seq {
                match item {
                    ItemSummary::Handshake => tags.push(0),
                    ItemSummary::Request => tags.push(1),
                    ItemSummary::RawBufferStart(n) => {
                        tags.push(2);
                        tags.push((*n).min(255) as u8);
                    },
                    ItemSummary::RawBufferTileChunk(n) => tiles += *n,
                    ItemSummary::RawBufferEnd => tags.push(3),
                    ItemSummary::VideoFrame(_) => tags.push(4),
                    ItemSummary::Displaced => tags.push(5),
                }
            }
            (tags, tiles)
        };
        assert_eq!(
            flatten(&items_whole),
            flatten(&items_chunked),
            "WireReader decoded stream must be invariant across chunk splits"
        );
    }
}

fn fuzz_web_client(data: &[u8]) {
    let Some((&flags, rest)) = data.split_first() else {
        return;
    };
    let cfg = WebClientConfig {
        viewport_width: 640,
        viewport_height: 480,
        tile_cache_l1_mib: 1,
        tile_cache_l2_mib: 1,
        parallel_workers: (flags & 0x01) != 0,
        multi_lane: (flags & 0x02) != 0,
        vram_l1_enabled: (flags & 0x04) != 0,
        vram_wgsl_enabled: (flags & 0x08) != 0,
        av1_supported: (flags & 0x10) != 0,
        ..WebClientConfig::default()
    };
    let Ok(mut client) = WebClient::new(cfg) else {
        return;
    };
    drop(client.start_handshake());
    drop(client.take_outbound());

    if (flags & 0x20) != 0 {
        let lane = (flags >> 6) & 0x03;
        drop(client.feed_lane_bytes(lane, rest));
    } else {
        let mut pos = 0usize;
        let mut step = 17usize;
        while pos < rest.len() {
            let end = (pos + step).min(rest.len());
            if client.feed_bytes(&rest[pos..end]).is_err() {
                break;
            }
            pos = end;
            step = (step * 3) % 61 + 1;
        }
    }

    for _ in 0..64 {
        let Some(action) = client.poll_action() else {
            break;
        };
        black_box(action);
    }
    drop(client.take_outbound());
    drop(client.take_interactive_outbound());
    drop(client.take_bulk_chunk());
}

fn fuzz_client_input_json(data: &[u8]) {
    if let Ok(input) = serde_json::from_slice::<ClientInput>(data) {
        let cfg = WebClientConfig {
            viewport_width: 640,
            viewport_height: 480,
            tile_cache_l1_mib: 1,
            tile_cache_l2_mib: 1,
            ..WebClientConfig::default()
        };
        if let Ok(mut client) = WebClient::new(cfg) {
            drop(client.push_input(input));
            drop(client.take_outbound());
            drop(client.take_interactive_outbound());
        }
    }
    if let Ok(cfg) = serde_json::from_slice::<WebClientConfig>(data) {
        let bounded = WebClientConfig {
            tile_cache_l1_mib: cfg.tile_cache_l1_mib.min(2),
            tile_cache_l2_mib: cfg.tile_cache_l2_mib.min(2),
            ..cfg
        };
        drop(WebClient::new(bounded));
    }
}

fn fuzz_worker_framing(data: &[u8]) {
    let Some((&flags, rest)) = data.split_first() else {
        return;
    };
    match flags % 4 {
        0 => {
            if let Ok(jobs) = parse_worker_tile_batch(rest)
                && let Ok(mut worker) = TileDecodeWorker::new()
            {
                for (_tile_idx, _rect, job) in jobs.into_iter().take(16) {
                    drop(worker.decode_tile_job(job));
                }
            }
        },
        1 => {
            if let Ok(mut worker) = TileDecodeWorker::new() {
                drop(worker.apply_dict_sync(rest));
                drop(worker.decode_tile_job(rest));
            }
        },
        2 => {
            let rects = [
                TileRect {
                    x: 0,
                    y: 0,
                    w: 64,
                    h: 64,
                },
                TileRect {
                    x: 64,
                    y: 0,
                    w: 64,
                    h: 64,
                },
            ];
            let mut count = 0usize;
            drop(for_each_worker_decoded_tile(
                rest,
                &rects,
                128,
                64,
                |rect, pixels| {
                    black_box((rect, pixels.len()));
                    count += 1;
                    Ok(())
                },
            ));
            black_box(count);
        },
        _ => {
            if rest.len() < 3 {
                return;
            }
            let w = (u32::from(rest[0]) % (TILE_W as u32)) + 1;
            let h = (u32::from(rest[1]) % (TILE_H as u32)) + 1;
            let has_alpha = (rest[2] & 0x01) != 0;
            let rect = TileRect { x: 0, y: 0, w, h };
            let mut cursor = &rest[3..];
            if let Ok(payload) = TilePayload::read_worker_framed(rect, has_alpha, &mut cursor)
                && let Ok(mut decomp) =
                    speshka::sharding_compression::ShardingDecompressor::new_pure_rust(
                        std::num::NonZeroUsize::MIN,
                    )
            {
                let mut cmds = VramCmdEncoder::new();
                drop(try_encode_tile_wgsl(
                    rect,
                    0,
                    0,
                    has_alpha,
                    &payload,
                    None,
                    &mut decomp,
                    &mut cmds,
                ));
                black_box(cmds.finish());
            }
        },
    }
}

pub fn fuzz(data: &[u8]) {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    match selector % 4 {
        0 => fuzz_wire_reader(rest),
        1 => fuzz_web_client(rest),
        2 => fuzz_client_input_json(rest),
        _ => fuzz_worker_framing(rest),
    }
}
