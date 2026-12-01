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

//! Dedicated off-main-thread frame decode worker for `wprsc`.
//!
//! Owns the client's [`ShmSlotPool`], [`ShardingDecompressor`], and
//! [`filtering::ClientTileCache`] exclusively so slow tile arrivals or heavy
//! frame decodes never stall `wprsc`'s main Wayland `calloop` thread while
//! preserving strict wire commit order and connection-wide tile-cache lockstep.

use std::thread;

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
use smithay::reexports::calloop::channel;
use smithay::reexports::calloop::channel::Channel;

use crate::client::RemoteBuffer;
use crate::client::RemoteBufferState;
use crate::client::shm_pool::ShmSlotPool;
use crate::filtering;
use crate::filtering::ValidatedTileStream;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::framing::CompressedTileStream;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingDecompressor;

pub(crate) struct DecodedFrame {
    pub(crate) buffer: RemoteBuffer,
    pub(crate) copy_damage: Vec<Rectangle<i32>>,
    pub(crate) full_damage: bool,
}

/// Completed frame-decode outcome returned from the `"wprsc-decode"` worker to
/// `wprsc`'s main `calloop` thread.
pub struct DecodeResult {
    pub(crate) client_id: ClientId,
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) frame_seq: u64,
    pub(crate) outcome: Result<DecodedFrame>,
}

enum DecodeCommand {
    DecodeFrame {
        client_id: ClientId,
        surface_id: WlSurfaceId,
        frame_seq: u64,
        buffer_stream: CompressedTileStream,
        prev_buffer: Option<RemoteBuffer>,
    },
    ClearTileCache,
    #[cfg(test)]
    Inspect(Box<dyn FnOnce(&mut ShmSlotPool, &mut filtering::ClientTileCache) + Send>),
}

#[instrument(
    skip_all,
    fields(
        client = buffer_stream.header.client.0,
        surface = buffer_stream.header.surface.0,
        frame_seq = buffer_stream.header.frame_seq,
        tiles = buffer_stream.header.tile_rects.len(),
        incremental = buffer_stream.header.incremental,
    ),
    level = "debug"
)]
fn decode_frame(
    buffer_stream: CompressedTileStream,
    prev_buffer: Option<RemoteBuffer>,
    pool: &mut ShmSlotPool,
    decompressor: &mut ShardingDecompressor,
    tile_cache: &mut filtering::ClientTileCache,
) -> Result<DecodedFrame> {
    if let Some(cfg) = buffer_stream.header.reset_tile_cache {
        tile_cache.reset_in_band(cfg).location(loc!())?;
    }
    let validated = ValidatedTileStream::new(buffer_stream).location(loc!())?;
    let metadata = validated.metadata();
    let copy_damage: Vec<Rectangle<i32>> = validated
        .copy_rects()
        .iter()
        .map(|cr| cr.dst_damage_rect())
        .collect();

    let (mut buffer, full_damage) = match prev_buffer {
        Some(mut buffer) if buffer.metadata == metadata => {
            buffer.state = RemoteBufferState::Prepared;
            (buffer, false)
        },
        other => {
            if validated.incremental_tile_rects().is_some() || !validated.copy_rects().is_empty() {
                let prev_meta = other.as_ref().map(|b| b.metadata);
                drop(other);
                // Apply connection-wide tile cache updates (`reset` and
                // `CachePut` tiles) even when this surface cannot apply the
                // frame so other surfaces and already-pipelined frames stay in
                // exact lockstep with `wprsd`.
                filtering::decompress_cache_puts_only(validated, decompressor, tile_cache)
                    .log_and_ignore(loc!());
                bail!(
                    "received incremental tile update without a matching buffer ({prev_meta:?} -> {metadata:?})",
                );
            }
            drop(other);
            match RemoteBuffer::new(metadata, pool) {
                Ok(buffer) => (buffer, true),
                Err(err) => {
                    filtering::decompress_cache_puts_only(validated, decompressor, tile_cache)
                        .log_and_ignore(loc!());
                    return Err(err).location(loc!());
                },
            }
        },
    };

    let (canvas, canvas_stride) = match buffer.canvas(
        validated.incremental_tile_rects(),
        validated.copy_rects(),
        pool,
        decompressor,
    ) {
        Ok(canvas) => canvas,
        Err(err) => {
            filtering::decompress_cache_puts_only(validated, decompressor, tile_cache)
                .log_and_ignore(loc!());
            return Err(err).location(loc!());
        },
    };

    filtering::decompress_and_unfilter_streaming_with_stride(
        validated,
        decompressor,
        canvas,
        canvas_stride,
        Some(tile_cache),
    )
    .location(loc!())?;

    Ok(DecodedFrame {
        buffer,
        copy_damage,
        full_damage,
    })
}

fn decode_worker_loop(
    cmd_rx: Receiver<DecodeCommand>,
    result_tx: channel::Sender<DecodeResult>,
    mut pool: ShmSlotPool,
    mut decompressor: ShardingDecompressor,
    mut tile_cache: filtering::ClientTileCache,
) {
    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            DecodeCommand::DecodeFrame {
                client_id,
                surface_id,
                frame_seq,
                buffer_stream,
                prev_buffer,
            } => {
                let outcome = decode_frame(
                    buffer_stream,
                    prev_buffer,
                    &mut pool,
                    &mut decompressor,
                    &mut tile_cache,
                );
                if result_tx
                    .send(DecodeResult {
                        client_id,
                        surface_id,
                        frame_seq,
                        outcome,
                    })
                    .is_err()
                {
                    break;
                }
            },
            DecodeCommand::ClearTileCache => {
                tile_cache.clear_and_trim();
            },
            #[cfg(test)]
            DecodeCommand::Inspect(f) => {
                f(&mut pool, &mut tile_cache);
            },
        }
    }
}

pub(crate) struct DecodePipeline {
    cmd_tx: Option<Sender<DecodeCommand>>,
    result_rx: Option<Channel<DecodeResult>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl DecodePipeline {
    pub(crate) fn new(
        pool: ShmSlotPool,
        decompressor: ShardingDecompressor,
        tile_cache: filtering::ClientTileCache,
    ) -> Result<Self> {
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let (result_tx, result_rx) = channel::channel();
        let worker = thread::Builder::new()
            .name("wprsc-decode".to_string())
            .spawn(move || {
                decode_worker_loop(cmd_rx, result_tx, pool, decompressor, tile_cache);
            })
            .context(loc!(), "failed to spawn wprsc-decode worker thread")?;

        Ok(Self {
            cmd_tx: Some(cmd_tx),
            result_rx: Some(result_rx),
            worker: Some(worker),
        })
    }

    pub(crate) fn take_result_channel(&mut self) -> Option<Channel<DecodeResult>> {
        self.result_rx.take()
    }

    pub(crate) fn decode_frame(
        &self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        frame_seq: u64,
        buffer_stream: CompressedTileStream,
        prev_buffer: Option<RemoteBuffer>,
    ) -> Result<()> {
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::DecodeFrame {
                client_id,
                surface_id,
                frame_seq,
                buffer_stream,
                prev_buffer,
            })
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())
    }

    pub(crate) fn clear_tile_cache(&self) -> Result<()> {
        self.cmd_tx
            .as_ref()
            .context(loc!(), "decode worker command channel closed")?
            .send(DecodeCommand::ClearTileCache)
            .map_err(|_| anyhow!("wprsc-decode worker thread exited unexpectedly"))
            .location(loc!())
    }

    #[cfg(test)]
    pub(crate) fn recv_result_for_test(&self) -> Result<DecodeResult> {
        self.result_rx
            .as_ref()
            .context(loc!(), "decode result channel was already taken")?
            .recv()
            .map_err(|err| anyhow!("decode result channel closed: {err}"))
            .location(loc!())
    }

    #[cfg(test)]
    pub(crate) fn with_pool_for_test<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut ShmSlotPool) -> R + Send + 'static,
    ) -> R {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.cmd_tx
            .as_ref()
            .expect("decode worker command channel closed")
            .send(DecodeCommand::Inspect(Box::new(move |pool, _| {
                let _ = reply_tx.send(f(pool));
            })))
            .expect("wprsc-decode worker thread exited unexpectedly");
        reply_rx
            .recv()
            .expect("wprsc-decode inspect reply channel closed")
    }

    #[cfg(test)]
    pub(crate) fn with_tile_cache_for_test<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut filtering::ClientTileCache) -> R + Send + 'static,
    ) -> R {
        let (reply_tx, reply_rx) = crossbeam_channel::bounded(1);
        self.cmd_tx
            .as_ref()
            .expect("decode worker command channel closed")
            .send(DecodeCommand::Inspect(Box::new(move |_, tile_cache| {
                let _ = reply_tx.send(f(tile_cache));
            })))
            .expect("wprsc-decode worker thread exited unexpectedly");
        reply_rx
            .recv()
            .expect("wprsc-decode inspect reply channel closed")
    }
}

impl Drop for DecodePipeline {
    fn drop(&mut self) {
        drop(self.cmd_tx.take());
        drop(self.result_rx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}

    #[test]
    fn test_decode_worker_types_are_send() {
        assert_send::<ShmSlotPool>();
        assert_send::<RemoteBuffer>();
        assert_send::<ShardingDecompressor>();
        assert_send::<filtering::ClientTileCache>();
        assert_send::<DecodeCommand>();
        assert_send::<DecodeResult>();
    }
}
