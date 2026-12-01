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

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
use smithay::reexports::calloop::channel;
use smithay::reexports::calloop::channel::Channel;

use crate::filtering;
use crate::filtering::PreparedFrame;
use crate::filtering::ServerTileCache;
use crate::prelude::*;
use crate::serialization::framing::CompressedTile;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::SyncedSurfaceBuffer;
use crate::sharding_compression::ShardingCompressor;

/// One Phase-B encode job sent from `wprsd`'s main `calloop` thread to
/// `"wprsd-encode"`.
pub(crate) struct EncodeJob {
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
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
    pub(crate) compressor: ShardingCompressor,
    pub(crate) tile_cache: ServerTileCache,
    pub(crate) synced: SyncedSurfaceBuffer,
}

#[instrument(
    skip_all,
    fields(
        surface = job.surface_id.0,
        generation = job.generation,
        tiles = job.prepared.tile_count(),
        incremental = job.prepared.is_incremental(),
    ),
    level = "debug"
)]
fn run_encode_job(#[cfg_attr(not(test), allow(unused_mut))] mut job: EncodeJob) -> EncodeJobDone {
    #[cfg(test)]
    if let Some(hook) = job.test_hook.take() {
        hook();
    }

    filtering::encode_prepared_frame(
        job.prepared,
        &mut job.synced.shadow,
        Some(&mut job.tile_cache),
        &mut job.compressor,
        job.tiles_tx,
    );

    EncodeJobDone {
        surface_id: job.surface_id,
        generation: job.generation,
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
mod tests {
    use super::*;
    use crate::filtering::ShadowBuffer;

    fn assert_send<T: Send>() {}

    #[test]
    fn test_encode_worker_types_are_send() {
        assert_send::<ShadowBuffer>();
        assert_send::<SyncedSurfaceBuffer>();
        assert_send::<ServerTileCache>();
        assert_send::<ShardingCompressor>();
        assert_send::<PreparedFrame>();
        assert_send::<EncodeJob>();
        assert_send::<EncodeJobDone>();
    }
}
