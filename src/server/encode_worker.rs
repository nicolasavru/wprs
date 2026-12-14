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

//! Dedicated off-main-thread Phase-B frame encode coordinator for `wprsd`.
//!
//! Temporarily takes exclusive ownership of `(ShardingCompressor,
//! ServerTileCache, SyncedSurfaceBuffer)` from `WprsServerState` after Phase-A
//! `wl_shm` snapshotting completes on the main thread, so heavy tile encoding
//! never stalls `wprsd`'s Wayland `calloop` thread while preserving exact wire
//! commit ordering and connection-wide `ServerTileCache` lockstep.

use std::thread;
use std::time::Instant;

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
use smithay::reexports::calloop::channel;
use smithay::reexports::calloop::channel::Channel;

use crate::filtering;
use crate::filtering::PreparedFrame;
use crate::filtering::ServerTileCache;
use crate::prelude::*;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::SyncedSurfaceBuffer;
use crate::sharding_compression::ShardingCompressor;

/// One Phase-B encode job sent from `wprsd`'s main `calloop` thread to
/// `"wprsd-encode"`.
pub(crate) struct EncodeJob {
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
    pub(crate) frame_seq: u64,
    pub(crate) header_wire_bytes: u64,
    pub(crate) tier0_mode: Option<CompressionMode>,
    pub(crate) track_lossy: bool,
    pub(crate) copy_rects: Vec<CopyRect>,
    pub(crate) clear_rects: Vec<TileRect>,
    pub(crate) compressor: ShardingCompressor,
    pub(crate) tile_cache: ServerTileCache,
    pub(crate) synced: SyncedSurfaceBuffer,
    pub(crate) prepared: PreparedFrame,
    pub(crate) tiles_tx: Sender<CompressedTile>,
    #[cfg(test)]
    pub(crate) test_hook: Option<Box<dyn FnOnce() + Send>>,
}

/// Completed Phase-B encode state returned from `"wprsd-encode"` to `wprsd`'s
/// main `calloop` thread.
pub(crate) struct EncodeJobDone {
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
    pub(crate) frame_seq: u64,
    pub(crate) wire_bytes: u64,
    pub(crate) encode_done_at: Instant,
    pub(crate) compressor: ShardingCompressor,
    pub(crate) tile_cache: ServerTileCache,
    pub(crate) synced: SyncedSurfaceBuffer,
}

#[instrument(
    skip_all,
    fields(
        surface = job.surface_id.0,
        generation = job.generation,
        frame_seq = job.frame_seq,
        tiles = job.prepared.tile_count(),
        incremental = job.prepared.is_incremental(),
    ),
    level = "debug"
)]
fn run_encode_job(mut job: EncodeJob) -> EncodeJobDone {
    #[cfg(test)]
    if let Some(hook) = job.test_hook.take() {
        hook();
    }

    let is_incremental = job.prepared.is_incremental();
    let width = job.synced.metadata.width as u32;
    let height = job.synced.metadata.height as u32;
    let stats = filtering::encode_prepared_frame_with_stats(
        job.prepared,
        &mut job.synced.shadow,
        Some(&mut job.tile_cache),
        &mut job.compressor,
        job.tiles_tx,
        job.tier0_mode,
        job.track_lossy,
    );
    let encode_done_at = Instant::now();

    if !is_incremental {
        job.synced.degraded_quads.clear();
    } else if !job.copy_rects.is_empty() {
        job.synced
            .degraded_quads
            .apply_copy_rects(width, height, &job.copy_rects);
    }
    if job.track_lossy {
        for (rect, mask) in stats.tile_lossy_masks {
            job.synced
                .degraded_quads
                .apply_tile_mask(width, height, rect, mask);
        }
    } else if !job.clear_rects.is_empty() {
        for rect in job.clear_rects {
            job.synced
                .degraded_quads
                .apply_tile_mask(width, height, rect, 0);
        }
    }

    let wire_bytes = job.header_wire_bytes.saturating_add(stats.tiles_wire_bytes);

    EncodeJobDone {
        surface_id: job.surface_id,
        generation: job.generation,
        frame_seq: job.frame_seq,
        wire_bytes,
        encode_done_at,
        compressor: job.compressor,
        tile_cache: job.tile_cache,
        synced: job.synced,
    }
}

fn encode_worker_loop(cmd_rx: Receiver<EncodeJob>, result_tx: channel::Sender<EncodeJobDone>) {
    while let Ok(job) = cmd_rx.recv() {
        let done = run_encode_job(job);
        if result_tx.send(done).is_err() {
            break;
        }
    }
}

pub(crate) struct EncodePipeline {
    cmd_tx: Option<Sender<EncodeJob>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl EncodePipeline {
    pub(crate) fn new() -> Result<(Self, Channel<EncodeJobDone>)> {
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let (result_tx, result_rx) = channel::channel();
        let worker = thread::Builder::new()
            .name("wprsd-encode".to_string())
            .spawn(move || {
                encode_worker_loop(cmd_rx, result_tx);
            })
            .context(loc!(), "failed to spawn wprsd-encode worker thread")?;

        Ok((
            Self {
                cmd_tx: Some(cmd_tx),
                worker: Some(worker),
            },
            result_rx,
        ))
    }

    pub(crate) fn enqueue(&self, job: EncodeJob) -> Result<()> {
        self.cmd_tx
            .as_ref()
            .context(loc!(), "encode worker command channel closed")?
            .send(job)
            .map_err(|_| anyhow!("wprsd-encode worker thread exited unexpectedly"))
            .location(loc!())
    }
}

impl Drop for EncodePipeline {
    fn drop(&mut self) {
        drop(self.cmd_tx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
#[path = "encode_worker_tests.rs"]
mod tests;
