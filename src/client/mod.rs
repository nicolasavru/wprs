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

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::time::Duration;
use std::time::Instant;

use bimap::BiMap;
use enum_as_inner::EnumAsInner;
use smithay::reexports::calloop::channel::Channel;
use smithay::reexports::wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport;
use smithay::reexports::wayland_protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::FrameCallbackData;
use smithay_client_toolkit::compositor::Surface;
use smithay_client_toolkit::data_device_manager::DataDeviceManagerState;
use smithay_client_toolkit::data_device_manager::data_offer::DragOffer;
use smithay_client_toolkit::data_device_manager::data_offer::SelectionOffer;
use smithay_client_toolkit::data_device_manager::data_source::CopyPasteSource;
use smithay_client_toolkit::data_device_manager::data_source::DragSource;
use smithay_client_toolkit::output::OutputData;
use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::primary_selection::PrimarySelectionManagerState;
use smithay_client_toolkit::primary_selection::offer::PrimarySelectionOffer;
use smithay_client_toolkit::primary_selection::selection::PrimarySelectionSource;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::ObjectId as SctkObjectId;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor::WlSubcompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::registry::SimpleGlobal;
use smithay_client_toolkit::seat::SeatState;
use smithay_client_toolkit::seat::pointer::ThemedPointer;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shell::xdg::XdgSurface;
use smithay_client_toolkit::shm::Shm;

use crate::client_utils::FrameDamage;
use crate::client_utils::MAX_COMPLEMENT_RECTS;
use crate::client_utils::SeatObject;
use crate::client_utils::SwapchainStep;
use crate::client_utils::advance_two_slot_swapchain;
use crate::client_utils::combine_rect_history;
use crate::client_utils::rect_covered_by;
use crate::client_utils::rects_complement;
use crate::client_utils::rects_complement_bounded;
use crate::client_utils::snapshot_rect_history;
use crate::client_utils::subtract_rects_bounded;
use crate::client_utils::tile_rects_in_bounds_and_disjoint;
use crate::constants;
use crate::filtering;
use crate::filtering::SlotCopyRegion;
use crate::prelude::*;
use crate::serialization::Capabilities;
use crate::serialization::ClientId;
use crate::serialization::CompressionMode;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::Serializer;
use crate::serialization::TileCacheConfig;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::DEFAULT_TILE_CACHE_L1_BYTES;
use crate::serialization::framing::TileRect;
use crate::serialization::geometry::Point;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::BufferAssignment;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::CursorImage;
use crate::serialization::wayland::Region;
use crate::serialization::wayland::SubsurfacePosition;
use crate::serialization::wayland::ViewportState;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingDecompressor;
use crate::sharding_compression::default_worker_count;
use crate::utils::PendingDataTransfers;

mod decode_worker;
pub mod server_handlers;
pub mod shm_pool;
pub mod smithay_handlers;
mod subsurface;
mod xdg_shell;

use decode_worker::DecodePipeline;
pub use decode_worker::DecodeResult;
use shm_pool::ShmBuffer;
use shm_pool::ShmSlotPool;
use smithay_handlers::SubCompositorData;
use subsurface::RemoteSubSurface;
use xdg_shell::RemoteXdgPopup;
use xdg_shell::RemoteXdgToplevel;

type ObjectBimap = BiMap<(ClientId, WlSurfaceId), SctkObjectId>;

pub struct ClientOptions {
    pub title_prefix: String,
    pub compression_mode: CompressionMode,
    pub tile_cache_l1_bytes: usize,
    pub tile_cache_l2: TileCacheConfig,
}

impl Default for ClientOptions {
    fn default() -> Self {
        Self {
            title_prefix: String::new(),
            compression_mode: CompressionMode::default(),
            tile_cache_l1_bytes: DEFAULT_TILE_CACHE_L1_BYTES,
            tile_cache_l2: TileCacheConfig::DEFAULT,
        }
    }
}

#[derive(Debug, Default)]
pub struct CapabilitiesLatch {
    state: Mutex<Option<Capabilities>>,
    ready: Condvar,
}

impl CapabilitiesLatch {
    pub fn set(&self, caps: Capabilities) -> Result<()> {
        let mut guard = self.state.lock().unwrap();
        if guard.is_some() {
            bail!("attempted to set capabilities more than once");
        }
        *guard = Some(caps);
        self.ready.notify_all();
        Ok(())
    }

    pub fn get(&self, timeout: Duration) -> Option<Capabilities> {
        let guard = self.state.lock().unwrap();
        let (guard, _) = self
            .ready
            .wait_timeout_while(guard, timeout, |caps| caps.is_none())
            .unwrap();
        guard.clone()
    }
}

pub(crate) fn find_output(output_state: &OutputState, output_id: u32) -> Option<WlOutput> {
    output_state.outputs().find(|output| {
        output
            .data::<OutputData>()
            .is_some_and(|data| data.with_output_info(|info| info.id == output_id))
    })
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum HeartbeatTickAction {
    Continue,
    TimedOut,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum ClientHeartbeatTick {
    SendHeartbeat(u64),
    TimedOut,
}

#[derive(Debug)]
pub(crate) struct ClientHeartbeatState {
    stale_input_threshold: Duration,
    stall_timeout: Duration,
    next_seq: u64,
    oldest_unacked_sent_at: Option<Instant>,
    input_stalled_logged: bool,
}

impl ClientHeartbeatState {
    pub(crate) fn new(stale_input_threshold: Duration, stall_timeout: Duration) -> Self {
        Self {
            stale_input_threshold,
            stall_timeout,
            next_seq: 1,
            oldest_unacked_sent_at: None,
            input_stalled_logged: false,
        }
    }

    pub(crate) fn on_server_activity(&mut self) {
        self.oldest_unacked_sent_at = None;
        if self.input_stalled_logged {
            info!("Link to wprsd recovered; resuming input forwarding.");
            self.input_stalled_logged = false;
        }
    }

    pub(crate) fn is_input_stalled(&mut self, now: Instant) -> bool {
        let stalled = self.oldest_unacked_sent_at.is_some_and(|sent_at| {
            now.saturating_duration_since(sent_at) >= self.stale_input_threshold
        });
        if stalled && !self.input_stalled_logged {
            warn!(
                unacked_for = ?self.oldest_unacked_sent_at.map(|t| now.saturating_duration_since(t)),
                "Link to wprsd appears stalled; suppressing new keyboard and pointer input until server responds.",
            );
            self.input_stalled_logged = true;
        }
        stalled
    }

    fn on_tick(&mut self, now: Instant) -> ClientHeartbeatTick {
        if let Some(sent_at) = self.oldest_unacked_sent_at
            && now.saturating_duration_since(sent_at) >= self.stall_timeout
        {
            return ClientHeartbeatTick::TimedOut;
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        self.oldest_unacked_sent_at.get_or_insert(now);
        ClientHeartbeatTick::SendHeartbeat(seq)
    }
}

pub struct WprsClientState {
    qh: QueueHandle<Self>,
    conn: Connection,
    pub capabilities: Arc<CapabilitiesLatch>,

    registry_state: RegistryState,
    seat_state: SeatState,
    output_state: OutputState,
    compositor_state: CompositorState,
    subcompositor: WlSubcompositor,
    shm_state: Shm,
    xdg_shell_state: XdgShell,
    wp_viewporter: Option<SimpleGlobal<WpViewporter, 1>>,

    data_device_manager_state: DataDeviceManagerState,
    primary_selection_manager_state: Option<PrimarySelectionManagerState>,

    seat_objects: Vec<SeatObject<ThemedPointer>>,
    selection_source: Option<CopyPasteSource>,
    selection_offer: Option<SelectionOffer>,
    dnd_source: Option<(u64, DragSource)>,
    dnd_source_dropped: bool,
    next_dnd_offer_id: u64,
    active_dnd_offer: Option<(u64, DragOffer)>,
    dropped_dnd_offers: HashMap<u64, DragOffer>,
    next_transfer_id: u64,
    pending_send_pipes: PendingDataTransfers,
    primary_selection_source: Option<PrimarySelectionSource>,
    primary_selection_offer: Option<PrimarySelectionOffer>,

    serializer: Serializer<Event, Request>,
    remote_display: RemoteDisplay,
    // left: remote object IDs, right: local "native" object IDs
    pub object_bimap: ObjectBimap,

    last_enter_serial: u32,
    last_implicit_grab_serial: Option<u32>,
    last_mouse_down_serial: Option<u32>,
    pressed_buttons: HashSet<u32>,
    sent_pressed_keys: HashSet<u32>,
    sent_pressed_buttons: HashSet<u32>,
    current_cursor_image: Option<CursorImage>,
    last_cursor_seq: u64,
    pub(crate) heartbeat: ClientHeartbeatState,
    timed_out: bool,

    title_prefix: String,

    decode_in_flight: bool,
    pending_ordered_requests: VecDeque<RecvType<Request>>,
    // Declared after `remote_display` and `pending_ordered_requests` so all
    // `ShmBuffer`s and queued tile channels drop before joining `"wprsc-decode"`.
    decode_pipeline: DecodePipeline,
}

impl WprsClientState {
    pub fn new(
        qh: QueueHandle<Self>,
        globals: GlobalList,
        conn: Connection,
        serializer: Serializer<Event, Request>,
        options: ClientOptions,
    ) -> Result<Self> {
        options.compression_mode.validate().location(loc!())?;
        options.tile_cache_l2.validate().location(loc!())?;
        let shm_state = Shm::bind(&globals, &qh).context(loc!(), "wl_shm is not available")?;

        // size doesn't really matter, the pool will be automatically grown as
        // necessary.
        let pool =
            ShmSlotPool::new(3840 * 2160, &shm_state).context(loc!(), "failed to create pool")?;

        let decompressor = ShardingDecompressor::new(default_worker_count()).location(loc!())?;
        let tile_cache = filtering::ClientTileCache::with_budgets(
            options.tile_cache_l1_bytes,
            options.tile_cache_l2,
        );
        let decode_pipeline =
            DecodePipeline::new(pool, decompressor, tile_cache).location(loc!())?;

        let state = Self {
            qh: qh.clone(),
            conn,
            capabilities: Arc::default(),
            registry_state: RegistryState::new(&globals),
            seat_state: SeatState::new(&globals, &qh),
            output_state: OutputState::new(&globals, &qh),
            compositor_state: CompositorState::bind(&globals, &qh)
                .context(loc!(), "wl_compositor is not available")?,
            subcompositor: globals
                .bind(&qh, 1..=1, SubCompositorData)
                .context(loc!(), "wl_subcompositor is not available")?,
            shm_state,
            xdg_shell_state: XdgShell::bind(&globals, &qh)
                .context(loc!(), "xdg shell is not available")?,
            wp_viewporter: SimpleGlobal::<WpViewporter, 1>::bind(&globals, &qh)
                .context(loc!(), "wp_viewporter is not available")
                .warn(loc!())
                .ok(),
            data_device_manager_state: DataDeviceManagerState::bind(&globals, &qh)
                .context(loc!(), "data device manager is not available")?,
            primary_selection_manager_state: PrimarySelectionManagerState::bind(&globals, &qh)
                .context(loc!(), "primary selection manager is not available")
                .warn(loc!())
                .ok(),

            seat_objects: Vec::new(),
            selection_source: None,
            selection_offer: None,
            dnd_source: None,
            dnd_source_dropped: false,
            next_dnd_offer_id: 1,
            active_dnd_offer: None,
            dropped_dnd_offers: HashMap::new(),
            next_transfer_id: 1,
            pending_send_pipes: PendingDataTransfers::new(),
            primary_selection_source: None,
            primary_selection_offer: None,

            serializer,
            remote_display: RemoteDisplay::new(),
            object_bimap: BiMap::new(),

            last_enter_serial: 0,
            last_implicit_grab_serial: None,
            last_mouse_down_serial: None,
            pressed_buttons: HashSet::new(),
            sent_pressed_keys: HashSet::new(),
            sent_pressed_buttons: HashSet::new(),
            current_cursor_image: None,
            last_cursor_seq: 0,
            heartbeat: ClientHeartbeatState::new(
                constants::STALE_INPUT_THRESHOLD,
                constants::STALL_TIMEOUT,
            ),
            timed_out: false,
            title_prefix: options.title_prefix,
            decode_in_flight: false,
            pending_ordered_requests: VecDeque::new(),
            decode_pipeline,
        };
        state
            .serializer
            .writer()
            .send(SendType::Object(Event::SetCompressionMode(
                options.compression_mode,
            )));
        state
            .serializer
            .writer()
            .send(SendType::Object(Event::SetTileCacheConfig(
                options.tile_cache_l2,
            )));
        Ok(state)
    }

    pub fn take_decode_result_channel(&mut self) -> Option<Channel<DecodeResult>> {
        self.decode_pipeline.take_result_channel()
    }

    #[cfg(test)]
    pub(crate) fn with_pool_for_test<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut ShmSlotPool) -> R + Send + 'static,
    ) -> R {
        self.decode_pipeline.with_pool_for_test(f)
    }

    #[cfg(test)]
    pub(crate) fn with_tile_cache_for_test<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut filtering::ClientTileCache) -> R + Send + 'static,
    ) -> R {
        self.decode_pipeline.with_tile_cache_for_test(f)
    }

    #[cfg(test)]
    pub(crate) fn copy_active_buffer_bytes_for_test(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) -> Option<Vec<u8>> {
        let remote_buffer = self
            .remote_display
            .clients
            .get_mut(&client_id)?
            .surfaces
            .get_mut(&surface_id)?
            .buffer
            .take()?;
        let (remote_buffer, bytes) = self.with_pool_for_test(move |pool| {
            let bytes = pool
                .raw_data(&remote_buffer.active_buffer)
                .map(<[u8]>::to_vec);
            (remote_buffer, bytes)
        });
        if let Some(client) = self.remote_display.clients.get_mut(&client_id)
            && let Some(surface) = client.surfaces.get_mut(&surface_id)
        {
            surface.buffer = Some(remote_buffer);
        }
        bytes
    }

    pub(crate) fn record_server_activity(&mut self) {
        self.heartbeat.on_server_activity();
    }

    pub(crate) fn is_input_stalled(&mut self, now: Instant) -> bool {
        self.heartbeat.is_input_stalled(now)
    }

    pub fn handle_heartbeat_tick(&mut self, now: Instant) -> HeartbeatTickAction {
        match self.heartbeat.on_tick(now) {
            ClientHeartbeatTick::SendHeartbeat(seq) => {
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::Heartbeat { seq }));
                HeartbeatTickAction::Continue
            },
            ClientHeartbeatTick::TimedOut => {
                warn!(
                    timeout = ?self.heartbeat.stall_timeout,
                    "Connection to wprsd timed out waiting for heartbeat ack; disconnecting.",
                );
                self.timed_out = true;
                self.serializer.disconnect_active_connection();
                HeartbeatTickAction::TimedOut
            },
        }
    }

    pub fn timed_out(&self) -> bool {
        self.timed_out
    }

    pub(crate) fn primary_seat(&self) -> Option<WlSeat> {
        self.seat_objects
            .last()
            .map(|seat_obj| seat_obj.seat.clone())
            .or_else(|| self.seat_state.seats().next())
    }

    pub(crate) fn allocate_transfer_id(&mut self) -> u64 {
        let id = self.next_transfer_id;
        self.next_transfer_id += 1;
        id
    }

    pub(crate) fn dnd_offer_by_id(&self, offer_id: u64) -> Option<&DragOffer> {
        if let Some((active_id, offer)) = &self.active_dnd_offer
            && *active_id == offer_id
        {
            return Some(offer);
        }
        self.dropped_dnd_offers.get(&offer_id)
    }

    pub(crate) fn take_dnd_offer_by_id(&mut self, offer_id: u64) -> Option<DragOffer> {
        if let Some((_, offer)) = self.active_dnd_offer.take_if(|(id, _)| *id == offer_id) {
            return Some(offer);
        }
        self.dropped_dnd_offers.remove(&offer_id)
    }

    pub(crate) fn dnd_offer_id_for(&self, offer: &DragOffer) -> Option<u64> {
        if let Some((active_id, active_offer)) = &self.active_dnd_offer
            && active_offer.inner() == offer.inner()
        {
            return Some(*active_id);
        }
        self.dropped_dnd_offers
            .iter()
            .find_map(|(&id, dropped)| (dropped.inner() == offer.inner()).then_some(id))
    }
}

impl Drop for WprsClientState {
    fn drop(&mut self) {
        // Shut down any active socket before `decode_pipeline` drops and joins
        // `"wprsc-decode"` so `read_loop` exits and closes any in-flight
        // `CompressedTileStream` tile channel instead of hanging shutdown.
        self.serializer.disconnect_active_connection();
    }
}

fn copy_slot_region(
    pool: &mut ShmSlotPool,
    src_buf: &ShmBuffer,
    dst_buf: &ShmBuffer,
    byte_len: usize,
    stride: usize,
    region: SlotCopyRegion<'_>,
    decompressor: &mut ShardingDecompressor,
) {
    let (src, dst) = pool
        .disjoint_buffer_slices(src_buf, dst_buf)
        .expect("swapchain buffers must be disjoint slots in the same pool with released dst");
    filtering::copy_frame_region_parallel(src, dst, byte_len, stride, region, decompressor);
}

/// Advances the 2-slot swapchain and synchronizes stale regions (and any
/// cross-slot [`CopyRect`] blits) from the previous active slot.
///
/// Callers must pass in-bounds, pairwise-disjoint `cur_rects` (guaranteed in
/// production by [`filtering::ValidatedTileStream::new`]).
///
/// Returns `Ok(true)` when `active_buffer` was reused in place and the caller
/// must apply `copy_rects` in place on the active canvas.
fn prepare_remote_swapchain<P, B>(
    pool: &mut P,
    active_buffer: &mut B,
    back_buffer: &mut Option<(B, Option<Vec<TileRect>>)>,
    width: u32,
    height: u32,
    cur_rects: Option<&[TileRect]>,
    copy_rects: &[CopyRect],
    is_released: impl FnMut(&mut P, &B) -> bool,
    alloc_buffer: impl FnOnce(&mut P, bool) -> Result<B>,
    mut copy_region: impl FnMut(&mut P, &B, &B, SlotCopyRegion<'_>),
) -> Result<bool> {
    let frame_pixels = u64::from(width) * u64::from(height);
    let cur_pixels = cur_rects.map_or(frame_pixels, |cur| {
        debug_assert!(
            tile_rects_in_bounds_and_disjoint(cur, width, height),
            "cur_rects must be in-bounds and pairwise disjoint for {width}x{height}",
        );
        cur.iter().map(|r| u64::from(r.w) * u64::from(r.h)).sum()
    });
    let cur_covers_frame = cur_pixels == frame_pixels;

    // Include every `CopyRect`'s destination rectangle in the dirty history
    // recorded on `back_buffer` so a future swap back sees every shifted pixel
    // as stale relative to `active_buffer`. Promote directly to `None` when
    // `cur_rects` covers the entire frame so no rect list is cloned.
    let copy_dsts: Vec<TileRect> = if copy_rects.is_empty() {
        Vec::new()
    } else {
        copy_rects.iter().map(|cr| cr.dst_rect()).collect()
    };
    let copy_history_buf: Vec<TileRect>;
    let cur_history: Option<&[TileRect]> = match cur_rects {
        Some(_) if cur_covers_frame => None,
        Some(tiles) if !copy_dsts.is_empty() => {
            copy_history_buf = copy_dsts
                .iter()
                .copied()
                .chain(
                    tiles
                        .iter()
                        .copied()
                        .filter(|&r| !rect_covered_by(r, &copy_dsts)),
                )
                .collect();
            Some(copy_history_buf.as_slice())
        },
        rects => rects,
    };

    let step = advance_two_slot_swapchain(
        pool,
        active_buffer,
        back_buffer,
        cur_history,
        is_released,
        combine_rect_history,
        snapshot_rect_history,
        alloc_buffer,
    )?;
    if let Some(cur) = cur_rects {
        let prev_rects = match step {
            SwapchainStep::ReusedActive => return Ok(true),
            SwapchainStep::Swapped { prev_history } => prev_history,
            SwapchainStep::Allocated => None,
        };
        if cur_covers_frame {
            return Ok(false);
        }
        let old_active = &back_buffer.as_ref().unwrap().0;
        if !copy_rects.is_empty() {
            let to_copy = match prev_rects {
                Some(prev) => {
                    let uncovered: Vec<TileRect> = prev
                        .into_iter()
                        .filter(|&r| !rect_covered_by(r, cur) && !rect_covered_by(r, &copy_dsts))
                        .collect();
                    if uncovered.is_empty() {
                        uncovered
                    } else {
                        let after_copy =
                            subtract_rects_bounded(&uncovered, &copy_dsts, MAX_COMPLEMENT_RECTS)
                                .unwrap_or(uncovered);
                        subtract_rects_bounded(&after_copy, cur, MAX_COMPLEMENT_RECTS)
                            .unwrap_or(after_copy)
                    }
                },
                None => {
                    let comp = rects_complement(width, height, &copy_dsts);
                    subtract_rects_bounded(&comp, cur, MAX_COMPLEMENT_RECTS).unwrap_or_else(|| {
                        comp.into_iter()
                            .filter(|&r| !rect_covered_by(r, cur))
                            .collect()
                    })
                },
            };
            if !to_copy.is_empty() {
                copy_region(
                    pool,
                    old_active,
                    active_buffer,
                    SlotCopyRegion::Rects(&to_copy),
                );
            }
            copy_region(
                pool,
                old_active,
                active_buffer,
                SlotCopyRegion::CopyRects(copy_rects),
            );
        } else {
            let max_rect_copy_pixels = frame_pixels - frame_pixels / 4;
            let use_full_complement = match prev_rects {
                Some(prev) => {
                    let uncovered: Vec<TileRect> = prev
                        .into_iter()
                        .filter(|&r| !rect_covered_by(r, cur))
                        .collect();
                    if uncovered.is_empty() {
                        false
                    } else {
                        let uncovered_pixels: u64 = uncovered
                            .iter()
                            .map(|r| u64::from(r.w) * u64::from(r.h))
                            .sum();
                        if uncovered_pixels > max_rect_copy_pixels {
                            true
                        } else {
                            let to_copy = if uncovered.len() <= MAX_COMPLEMENT_RECTS {
                                subtract_rects_bounded(&uncovered, cur, MAX_COMPLEMENT_RECTS)
                                    .unwrap_or(uncovered)
                            } else {
                                uncovered
                            };
                            if !to_copy.is_empty() {
                                copy_region(
                                    pool,
                                    old_active,
                                    active_buffer,
                                    SlotCopyRegion::Rects(&to_copy),
                                );
                            }
                            false
                        }
                    }
                },
                None => true,
            };
            if use_full_complement {
                // Only subtract `cur` from a full-slot copy when `cur` covers at
                // least 25% of the frame; below 25%, strided row-by-row
                // `SlotCopyRegion::Rects` is slower than flat contiguous
                // `SlotCopyRegion::Full` on single-threaded decode.
                let partial = (cur_pixels >= frame_pixels.div_ceil(4))
                    .then(|| rects_complement_bounded(width, height, cur, MAX_COMPLEMENT_RECTS))
                    .flatten();
                match partial {
                    Some(to_copy) => {
                        if !to_copy.is_empty() {
                            copy_region(
                                pool,
                                old_active,
                                active_buffer,
                                SlotCopyRegion::Rects(&to_copy),
                            );
                        }
                    },
                    None => copy_region(pool, old_active, active_buffer, SlotCopyRegion::Full),
                }
            }
        }
    }
    Ok(false)
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum RemoteBufferState {
    /// Decoded from `RawBuffer` and waiting for its matching `Commit`.
    Prepared,
    /// Promoted by `Commit` and waiting to be attached to the local `WlSurface`.
    Dirty,
    /// Attached and committed to the local `WlSurface`.
    Clean,
}

#[derive(Debug)]
pub struct RemoteBuffer {
    pub metadata: BufferMetadata,
    pub active_buffer: ShmBuffer,
    /// Previous swapchain slot and the 2D tile rects written to `active_buffer`
    /// since this slot was last current (`None` requires a full copy from
    /// `active_buffer` on next incremental reuse).
    back_buffer: Option<(ShmBuffer, Option<Vec<TileRect>>)>,
    pub state: RemoteBufferState,
}

impl RemoteBuffer {
    pub fn new(metadata: BufferMetadata, pool: &mut ShmSlotPool) -> Result<Self> {
        let local_stride = filtering::padded_shm_stride(metadata);
        let active_buffer = pool
            .create_buffer(
                metadata.width,
                metadata.height,
                local_stride,
                metadata.format.into(),
            )
            .location(loc!())?;

        Ok(Self {
            metadata,
            active_buffer,
            back_buffer: None,
            state: RemoteBufferState::Prepared,
        })
    }

    pub(crate) fn canvas<'a>(
        &mut self,
        incremental_rects: Option<&[TileRect]>,
        copy_rects: &[CopyRect],
        pool: &'a mut ShmSlotPool,
        decompressor: &mut ShardingDecompressor,
    ) -> Result<(&'a mut [u8], usize)> {
        let metadata = self.metadata;
        let local_stride = self.active_buffer.stride();
        let stride = local_stride as usize;
        let byte_len = metadata.height as usize * stride;
        let reused_active = prepare_remote_swapchain(
            pool,
            &mut self.active_buffer,
            &mut self.back_buffer,
            metadata.width as u32,
            metadata.height as u32,
            incremental_rects,
            copy_rects,
            |pool, buf| pool.is_released(buf),
            |pool, back_buffer_held| {
                debug!(
                    back_buffer_held,
                    incremental = incremental_rects.is_some(),
                    copy_rects = copy_rects.len(),
                    tiles = incremental_rects.map_or(0, <[_]>::len),
                    width = metadata.width,
                    height = metadata.height,
                    local_stride,
                    "creating new buffer",
                );
                pool.create_buffer(
                    metadata.width,
                    metadata.height,
                    local_stride,
                    metadata.format.into(),
                )
                .location(loc!())
            },
            |pool, src_buf, dst_buf, region| {
                copy_slot_region(
                    pool,
                    src_buf,
                    dst_buf,
                    byte_len,
                    stride,
                    region,
                    decompressor,
                );
            },
        )?;
        let canvas = pool.canvas(&self.active_buffer).location(loc!())?;
        if reused_active && !copy_rects.is_empty() {
            filtering::apply_copy_rects_in_place_parallel(canvas, stride, copy_rects, decompressor);
        }
        Ok((canvas, stride))
    }
}

#[derive(Debug, EnumAsInner)]
pub enum Role {
    Cursor,
    SubSurface(RemoteSubSurface),
    XdgToplevel(RemoteXdgToplevel),
    XdgPopup(RemoteXdgPopup),
}

impl WaylandSurface for RemoteSurface {
    fn wl_surface(&self) -> &WlSurface {
        match &self.role {
            None | Some(Role::Cursor) => self.local_surface.as_ref().unwrap().wl_surface(),
            Some(Role::SubSurface(remote_subsurface)) => {
                remote_subsurface.local_surface.wl_surface()
            },
            Some(Role::XdgToplevel(remote_xdg_toplevel)) => {
                remote_xdg_toplevel.local_window.wl_surface()
            },
            Some(Role::XdgPopup(remote_xdg_popup)) => remote_xdg_popup.local_popup.wl_surface(),
        }
    }
}

impl WaylandSurface for RemoteXdgToplevel {
    fn wl_surface(&self) -> &WlSurface {
        self.local_window.wl_surface()
    }
}

impl XdgSurface for RemoteXdgToplevel {
    fn xdg_surface(&self) -> &xdg_surface::XdgSurface {
        self.local_window.xdg_surface()
    }
}

impl WaylandSurface for RemoteXdgPopup {
    fn wl_surface(&self) -> &WlSurface {
        self.local_popup.wl_surface()
    }
}

impl XdgSurface for RemoteXdgPopup {
    fn xdg_surface(&self) -> &xdg_surface::XdgSurface {
        self.local_popup.xdg_surface()
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum ZOrderMove {
    PlaceAbove {
        surface: WlSurfaceId,
        sibling: WlSurfaceId,
    },
    PlaceBelow {
        surface: WlSurfaceId,
        sibling: WlSurfaceId,
    },
}

fn reorder_children_list(
    self_id: WlSurfaceId,
    z_ordered_children: &mut Vec<SubsurfacePosition>,
    new_order: &[SubsurfacePosition],
) -> Vec<ZOrderMove> {
    debug!(
        "REORDER_CHILDREN, {:?}, {:?}, {:?}",
        &self_id, &z_ordered_children, &new_order
    );

    let present_ids: HashSet<WlSurfaceId> = z_ordered_children.iter().map(|c| c.id).collect();
    let mut seen = HashSet::with_capacity(z_ordered_children.len());
    let mut target: Vec<SubsurfacePosition> = new_order
        .iter()
        .copied()
        .filter(|elem| present_ids.contains(&elem.id) && seen.insert(elem.id))
        .collect();
    // Preserve any existing entries omitted from `new_order` so `target` is
    // always a permutation of `z_ordered_children`.
    for &existing in z_ordered_children.iter() {
        if seen.insert(existing.id) {
            target.push(existing);
        }
    }

    let Some(parent_idx) = target.iter().position(|elem| elem.id == self_id) else {
        *z_ordered_children = target;
        return Vec::new();
    };

    let mut moves = Vec::new();
    if !z_ordered_children
        .iter()
        .map(|c| c.id)
        .eq(target.iter().map(|c| c.id))
    {
        // Both `z_ordered_children` and `target` are ordered bottom-to-top.
        // Sweep upward from `self_id` using `place_above`, then downward below
        // `self_id` using `place_below`, so `self_id` is never moved and every
        // direct child lands in its exact stacking position.
        for idx in (parent_idx + 1)..target.len() {
            let anchor_id = target[idx - 1].id;
            let elem = target[idx];
            let anchor_pos = z_ordered_children
                .iter()
                .position(|c| c.id == anchor_id)
                .unwrap();
            let elem_pos = z_ordered_children
                .iter()
                .position(|c| c.id == elem.id)
                .unwrap();
            if elem_pos != anchor_pos + 1 {
                let item = z_ordered_children.remove(elem_pos);
                let new_anchor_pos = z_ordered_children
                    .iter()
                    .position(|c| c.id == anchor_id)
                    .unwrap();
                z_ordered_children.insert(new_anchor_pos + 1, item);
                moves.push(ZOrderMove::PlaceAbove {
                    surface: elem.id,
                    sibling: anchor_id,
                });
            }
        }

        for idx in (0..parent_idx).rev() {
            let anchor_id = target[idx + 1].id;
            let elem = target[idx];
            let anchor_pos = z_ordered_children
                .iter()
                .position(|c| c.id == anchor_id)
                .unwrap();
            let elem_pos = z_ordered_children
                .iter()
                .position(|c| c.id == elem.id)
                .unwrap();
            if elem_pos + 1 != anchor_pos {
                let item = z_ordered_children.remove(elem_pos);
                let new_anchor_pos = z_ordered_children
                    .iter()
                    .position(|c| c.id == anchor_id)
                    .unwrap();
                z_ordered_children.insert(new_anchor_pos, item);
                moves.push(ZOrderMove::PlaceBelow {
                    surface: elem.id,
                    sibling: anchor_id,
                });
            }
        }
    }

    *z_ordered_children = target;
    moves
}

#[derive(Debug)]
pub struct RemoteSurface {
    pub client: ClientId,
    pub id: WlSurfaceId,
    pub buffer: Option<RemoteBuffer>,
    /// True while this surface's `RemoteBuffer` is checked out to the
    /// `"wprsc-decode"` worker thread for an in-flight `RawBuffer`.
    pub(crate) decoding: bool,
    // None when the surface is owned by a role object (e.g., a Window).
    pub local_surface: Option<Surface>,
    pub role: Option<Role>,
    pub opaque_region: Option<Region>,
    pub input_region: Option<Region>,
    pub z_ordered_children: Vec<SubsurfacePosition>,
    pub frame_callback_completed: bool,
    pub frame_damage: FrameDamage,
    pub pending_copy_damage: Vec<Rectangle<i32>>,
    pub pending_buffer_delta: Option<Point<i32>>,
    pub viewport: Option<WpViewport>,
    pub current_viewport_state: Option<ViewportState>,
}

impl RemoteSurface {
    pub fn new(
        client_id: ClientId,
        id: WlSurfaceId,
        compositor_state: &CompositorState,
        qh: &QueueHandle<WprsClientState>,
        object_bimap: &mut ObjectBimap,
    ) -> Result<Self> {
        let local_surface = Some(Surface::new(compositor_state, qh).location(loc!())?);

        object_bimap.insert(
            (client_id, id),
            local_surface.as_ref().location(loc!())?.wl_surface().id(),
        );

        Ok(Self {
            client: client_id,
            id,
            buffer: None,
            decoding: false,
            local_surface,
            role: None,
            opaque_region: None,
            input_region: None,
            z_ordered_children: vec![SubsurfacePosition {
                id,
                position: (0, 0).into(),
            }],
            frame_callback_completed: true,
            frame_damage: FrameDamage::Empty,
            pending_copy_damage: Vec::new(),
            pending_buffer_delta: None,
            viewport: None,
            current_viewport_state: None,
        })
    }

    fn reorder_children(&mut self, new_order: &[SubsurfacePosition]) -> Vec<ZOrderMove> {
        reorder_children_list(self.id, &mut self.z_ordered_children, new_order)
    }

    fn has_in_flight_buffer(&self) -> bool {
        self.decoding
            || matches!(
                &self.buffer,
                Some(buffer) if buffer.state == RemoteBufferState::Prepared
            )
    }

    pub(crate) fn drop_buffer(&mut self) {
        self.buffer = None;
        self.frame_damage = FrameDamage::Empty;
        self.pending_copy_damage.clear();
        self.pending_buffer_delta = None;
    }

    pub(crate) fn add_buffer_delta(&mut self, delta: Option<Point<i32>>) {
        let Some(delta) = delta else {
            return;
        };
        if delta.x == 0 && delta.y == 0 {
            return;
        }
        match &mut self.pending_buffer_delta {
            Some(pending) => {
                pending.x = pending.x.saturating_add(delta.x);
                pending.y = pending.y.saturating_add(delta.y);
            },
            None => {
                self.pending_buffer_delta = Some(delta);
            },
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn clear_buffer(&mut self) {
        let wl_surface = self.wl_surface().clone();
        self.drop_buffer();
        wl_surface.attach(None, 0, 0);
        // Unmapping a surface (`attach(NULL)`) can prevent a pending frame
        // callback on the prior frame from ever firing; unblock future commits
        // (including remap commits).
        self.frame_callback_completed = true;
    }

    #[instrument(skip(self), level = "debug")]
    pub fn apply_buffer(&mut self, new_buffer: Option<BufferAssignment>) -> Result<()> {
        match new_buffer {
            Some(BufferAssignment::New(new_metadata)) => {
                let Some(buffer) = &mut self.buffer else {
                    return Err(anyhow!(
                        "Received buffer commit with empty data. This can happen if wprsc reattaches between wprsd sending a buffer message and a commit message."
                    ));
                };
                if buffer.state != RemoteBufferState::Prepared || buffer.metadata != new_metadata {
                    bail!(
                        "Prepared buffer ({:?}, {:?}) did not match commit ({new_metadata:?})",
                        buffer.state,
                        buffer.metadata,
                    );
                }
                buffer.state = RemoteBufferState::Dirty;
            },
            Some(BufferAssignment::Removed) => {
                self.clear_buffer();
            },
            None => {
                if self.has_in_flight_buffer() {
                    bail!(
                        "received non-buffer Commit while a prepared RawBuffer was awaiting Commit"
                    );
                }
            },
        }
        Ok(())
    }

    fn draw_buffer_impl(&mut self, frame_qh: Option<&QueueHandle<WprsClientState>>) -> Result<()> {
        // Don't commit while a decoded `Prepared` buffer awaits its
        // `Request::Surface(Commit)`: a bare commit would apply surface state
        // left pending by an earlier deferred `handle_commit` on top of the
        // previously attached buffer; `apply_buffer` promotes `Prepared -> Dirty`
        // and the next draw commits both together.
        if self.has_in_flight_buffer() {
            return Ok(());
        }
        let wl_surface = &self.wl_surface().clone();
        let buffer_delta = self
            .pending_buffer_delta
            .take()
            .filter(|delta| delta.x != 0 || delta.y != 0);
        let use_surface_offset = wl_surface.version() >= 5;
        let attached = if let Some(buffer) = &mut self.buffer
            && buffer.state == RemoteBufferState::Dirty
        {
            if let Some(delta) = (!use_surface_offset).then_some(buffer_delta).flatten() {
                buffer.active_buffer.activate().context(
                    loc!(),
                    "attaching a buffer failed, this probably means we're leaking buffers",
                )?;
                wl_surface.attach(Some(buffer.active_buffer.wl_buffer()), delta.x, delta.y);
            } else {
                buffer.active_buffer.attach_to(wl_surface).context(
                    loc!(),
                    "attaching a buffer failed, this probably means we're leaking buffers",
                )?;
            }
            self.frame_damage.apply_and_clear(wl_surface);
            buffer.state = RemoteBufferState::Clean;
            true
        } else {
            false
        };
        if let Some(delta) = buffer_delta {
            if use_surface_offset {
                wl_surface.offset(delta.x, delta.y);
            } else if !attached
                && let Some(buffer) = &self.buffer
                && buffer.active_buffer.activate().is_ok()
            {
                wl_surface.attach(Some(buffer.active_buffer.wl_buffer()), delta.x, delta.y);
            }
        }
        if attached && let Some(qh) = frame_qh {
            self.frame(qh);
            self.frame_callback_completed = false;
        }
        self.commit();
        Ok(())
    }

    pub fn draw_buffer(&mut self) -> Result<()> {
        self.draw_buffer_impl(None)
    }

    pub fn draw_buffer_send_frame(&mut self, qh: &QueueHandle<WprsClientState>) -> Result<()> {
        self.draw_buffer_impl(Some(qh))
    }

    pub fn set_transformation(&mut self, scale: i32, transform: Option<Transform>) {
        self.wl_surface().set_buffer_scale(scale);
        if let Some(transform) = transform {
            self.wl_surface().set_buffer_transform(transform);
        }
    }

    pub fn set_viewport_state(
        &mut self,
        viewport_state: Option<ViewportState>,
        wp_viewporter: &Option<SimpleGlobal<WpViewporter, 1>>,
        qh: &QueueHandle<WprsClientState>,
    ) {
        let Some(wp_viewporter) = wp_viewporter else {
            return;
        };
        let Ok(wp_viewporter) = wp_viewporter.get() else {
            return;
        };

        // None still has to clear a viewport we set earlier.
        let viewport_state = viewport_state.unwrap_or(ViewportState {
            src: None,
            dst: None,
        });

        // skip if the viewport state hasn't changed
        if self.current_viewport_state == Some(viewport_state) {
            return;
        }

        // Don't create a viewport object just to unset a viewport we never set.
        if self.viewport.is_none() && viewport_state.src.is_none() && viewport_state.dst.is_none() {
            self.current_viewport_state = Some(viewport_state);
            return;
        }

        let wl_surface = self.wl_surface().clone();
        let viewport = self
            .viewport
            .get_or_insert_with(|| wp_viewporter.get_viewport(&wl_surface, qh, ()));

        // wp_viewport keeps the previous source/destination until explicitly
        // unset with the -1 sentinels.
        match viewport_state.src {
            Some(src) => viewport.set_source(src.loc.x, src.loc.y, src.size.w, src.size.h),
            None => viewport.set_source(-1.0, -1.0, -1.0, -1.0),
        }
        match viewport_state.dst {
            Some(dst) => viewport.set_destination(dst.w, dst.h),
            None => viewport.set_destination(-1, -1),
        }
        self.current_viewport_state = Some(viewport_state);
    }

    pub fn set_input_region(
        &mut self,
        region: Option<Region>,
        compositor_state: &CompositorState,
    ) -> Result<()> {
        if self.input_region == region {
            return Ok(());
        }

        self.input_region = region;

        if let Some(region) = &self.input_region {
            self.wl_surface().set_input_region(Some(
                region
                    .create_compositor_region(compositor_state)
                    .location(loc!())?
                    .wl_region(),
            ));
        } else {
            self.wl_surface().set_input_region(None);
        }
        Ok(())
    }

    pub fn set_opaque_region(
        &mut self,
        region: Option<Region>,
        compositor_state: &CompositorState,
    ) -> Result<()> {
        if self.opaque_region == region {
            return Ok(());
        }

        self.opaque_region = region;

        if let Some(region) = &self.opaque_region {
            self.wl_surface().set_opaque_region(Some(
                region
                    .create_compositor_region(compositor_state)
                    .location(loc!())?
                    .wl_region(),
            ));
        } else {
            self.wl_surface().set_opaque_region(None);
        }
        Ok(())
    }

    pub fn commit(&mut self) {
        self.wl_surface().commit();
    }

    pub fn frame(&self, qh: &QueueHandle<WprsClientState>) {
        self.wl_surface()
            .frame(qh, FrameCallbackData(self.wl_surface().clone()));
    }

    pub fn get_role(&self) -> Result<&Role> {
        self.role.as_ref().context(loc!(), "Role was None.")
    }

    pub fn get_mut_role(&mut self) -> Result<&mut Role> {
        self.role.as_mut().context(loc!(), "Role was None.")
    }

    pub fn xdg_surface(&self) -> Option<xdg_surface::XdgSurface> {
        match &self.role {
            Some(Role::XdgToplevel(toplevel)) => Some(toplevel.xdg_surface().clone()),
            Some(Role::XdgPopup(popup)) => Some(popup.xdg_surface().clone()),
            _ => None,
        }
    }

    pub fn xdg_toplevel(&self) -> Result<&RemoteXdgToplevel> {
        self.get_role()
            .location(loc!())?
            .as_xdg_toplevel()
            .context(loc!(), "Role was not XdgToplevel.")
    }

    pub fn xdg_popup(&self) -> Result<&RemoteXdgPopup> {
        self.get_role()
            .location(loc!())?
            .as_xdg_popup()
            .context(loc!(), "Role was not XdgPopup.")
    }

    pub fn xdg_popup_mut(&mut self) -> Result<&mut RemoteXdgPopup> {
        self.get_mut_role()
            .location(loc!())?
            .as_xdg_popup_mut()
            .context(loc!(), "Role was not XdgPopup.")
    }
}

impl Drop for RemoteSurface {
    fn drop(&mut self) {
        if let Some(viewport) = &self.viewport {
            viewport.destroy();
        }
    }
}

#[derive(Debug)]
pub struct RemoteClient {
    pub id: ClientId,
    pub surfaces: HashMap<WlSurfaceId, RemoteSurface>,
}

impl RemoteClient {
    pub fn new(id: ClientId) -> Self {
        Self {
            id,
            surfaces: HashMap::new(),
        }
    }

    pub fn surface(&mut self, id: &WlSurfaceId) -> Result<&mut RemoteSurface> {
        self.surfaces
            .get_mut(id)
            .with_context(loc!(), || format!("Unknown surface id: {id:?}"))
    }
}

#[derive(Debug)]
pub struct RemoteDisplay {
    pub clients: HashMap<ClientId, RemoteClient>,
}

impl RemoteDisplay {
    pub fn new() -> Self {
        Self {
            clients: HashMap::new(),
        }
    }

    pub fn client(&mut self, id: &ClientId) -> &mut RemoteClient {
        self.clients.entry(*id).or_insert(RemoteClient::new(*id))
    }
}

impl Default for RemoteDisplay {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;

    fn tr(x: u32, y: u32, w: u32, h: u32) -> TileRect {
        TileRect { x, y, w, h }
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

    fn disjoint_slot_pair(
        slots: &mut [Vec<u8>],
        src_idx: usize,
        dst_idx: usize,
    ) -> (&[u8], &mut [u8]) {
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
                bytes_copied += filtering::copy_frame_region_parallel(
                    src, dst, byte_len, stride, region, decomp,
                );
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
        let src: Vec<u8> = (0..byte_len).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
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
        for y in 0..height {
            for x in 0..width {
                let off = y * stride + x * 4;
                let inside = (16..272).contains(&x) && (10..210).contains(&y);
                let exp = if inside {
                    &src[off..off + 4]
                } else {
                    &[0xCC; 4]
                };
                assert_eq!(&slots[1][off..off + 4], exp, "px ({x},{y})");
            }
            assert_eq!(
                &slots[1][y * stride + width * 4..(y + 1) * stride],
                &[0xCC; 16],
                "stride padding touched on row {y}"
            );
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
        let width = 512usize;
        let height = 384usize;
        let stride = width * 4 + 16; // padded stride
        let byte_len = height * stride;

        let make_frame = |seed: u8| -> Vec<u8> {
            (0..byte_len)
                .map(|i| seed.wrapping_mul(37).wrapping_add((i % 251) as u8))
                .collect()
        };
        let patch = |frame: &mut [u8], seed: u8, rects: &[TileRect]| {
            let src = make_frame(seed);
            for &rect in rects {
                patch_rect(frame, &src, stride, rect);
            }
        };

        let q_left = tr(0, 0, 128, 128);
        let q_right_same_band = tr(256, 0, 128, 128);
        let q_parent_left = tr(0, 0, 256, 256);
        let q_bottom = tr(128, 256, 128, 128);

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
            (0, 2, 128 * 128 * 4, None)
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
            (0, 2, 128 * 128 * 4, None)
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
        let width = 640usize;
        let height = 512usize;
        let stride = width * 4 + 16; // padded stride
        let byte_len = height * stride;

        // Split-pane layout: fixed left sidebar `[0..160)`, fixed top bar `[0..48)`,
        // scrolling right pane `[160..640) x [48..512)`.
        let pane_x = 160usize;
        let pane_y = 48usize;
        let pane_w = width - pane_x;
        let pane_h = height - pane_y;
        let doc_h = pane_h + 400;

        let mut doc = vec![0u8; doc_h * stride];
        for y in 0..doc_h {
            for x in 0..width {
                let off = y * stride + x * 4;
                doc[off] = ((x * 7 + y * 13) & 0xFF) as u8;
                doc[off + 1] = ((x * 3 + y * 19 + 55) & 0xFF) as u8;
                doc[off + 2] = ((x * 11 + y * 5 + 111) & 0xFF) as u8;
                doc[off + 3] = 0xFF;
            }
        }

        let render_frame = |scroll_y: usize, sidebar_seed: u8| -> Vec<u8> {
            let mut out = vec![0xDDu8; byte_len];
            for y in 0..height {
                for x in 0..width {
                    let off = y * stride + x * 4;
                    out[off] = sidebar_seed.wrapping_add((x * 5 + y) as u8);
                    out[off + 1] = sidebar_seed.wrapping_mul(3).wrapping_add((y * 7) as u8);
                    out[off + 2] = (x ^ y) as u8;
                    out[off + 3] = 0xFF;
                }
            }
            for ry in 0..pane_h {
                let src = (scroll_y + ry) * stride + pane_x * 4;
                let dst = (pane_y + ry) * stride + pane_x * 4;
                out[dst..dst + pane_w * 4].copy_from_slice(&doc[src..src + pane_w * 4]);
            }
            out
        };

        let mut scroll_y = 120usize;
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

        for start in &perms {
            for target in &perms {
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

        latch.set(Capabilities { xwayland: true }).unwrap();
        assert_eq!(
            latch.get(Duration::ZERO),
            Some(Capabilities { xwayland: true })
        );

        assert!(latch.set(Capabilities { xwayland: false }).is_err());
        assert_eq!(
            latch.get(Duration::ZERO),
            Some(Capabilities { xwayland: true })
        );
    }

    #[test]
    fn test_client_heartbeat_state_thresholds_and_recovery() {
        let stale = Duration::from_secs(5);
        let timeout = Duration::from_secs(20);
        let t0 = Instant::now();
        let mut hb = ClientHeartbeatState::new(stale, timeout);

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
        hb.on_server_activity();
        assert!(!hb.is_input_stalled(t0 + Duration::from_secs(11)));

        let t1 = t0 + Duration::from_secs(15);
        assert_eq!(hb.on_tick(t1), ClientHeartbeatTick::SendHeartbeat(3));
        assert_eq!(
            hb.on_tick(t1 + timeout - Duration::from_millis(1)),
            ClientHeartbeatTick::SendHeartbeat(4)
        );
        assert_eq!(hb.on_tick(t1 + timeout), ClientHeartbeatTick::TimedOut);
    }

    #[test]
    fn test_padded_shm_stride_swapchain_scroll_and_tile_decode() {
        use std::num::NonZeroUsize;

        use crate::buffer_pointer::BufferPointer;
        use crate::filtering::ClientTileCache;
        use crate::filtering::ServerTileCache;
        use crate::filtering::ShadowBuffer;
        use crate::filtering::ValidatedTileStream;
        use crate::serialization::framing::CompressedTileStream;
        use crate::serialization::framing::CompressionMode;
        use crate::serialization::wayland::BufferFormat;
        use crate::sharding_compression::ShardingCompressor;
        use crate::sharding_compression::ShardingDecompressor;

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
                ClientId(1),
                WlSurfaceId(1),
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
                ClientId(1),
                WlSurfaceId(1),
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
        let width = 800usize;
        let height = 512usize;
        let stride = width * 4 + 24; // padded stride
        let byte_len = height * stride;

        let make_frame = |seed: usize| -> Vec<u8> {
            let mut f = vec![0u8; byte_len];
            for y in 0..height {
                for x in 0..width {
                    let off = y * stride + x * 4;
                    f[off] = ((x * 5 + y * 3 + seed * 17) & 0xFF) as u8;
                    f[off + 1] = ((x * 11 + y * 7 + seed * 29) & 0xFF) as u8;
                    f[off + 2] = ((x * 13 + y * 19 + seed * 43) & 0xFF) as u8;
                    f[off + 3] = 0xFF;
                }
            }
            f
        };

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
                    src_x: 112,
                    src_y: 48,
                    dst_x: 32,
                    dst_y: 48,
                    w: 640,
                    h: 400,
                }],
                vec![tr(672, 48, 80, 400)],
                vec![true],
            ),
            // 2. Horizontal shift right (same-row overlapping), swap allocates slot 1.
            (
                vec![CopyRect {
                    src_x: 32,
                    src_y: 48,
                    dst_x: 96,
                    dst_y: 48,
                    w: 656,
                    h: 400,
                }],
                vec![tr(32, 48, 64, 400)],
                vec![false],
            ),
            // 3. 2D diagonal pan (`dx = -48, dy = -32`), ping-pong back to slot 0.
            (
                vec![CopyRect {
                    src_x: 80,
                    src_y: 64,
                    dst_x: 32,
                    dst_y: 32,
                    w: 680,
                    h: 416,
                }],
                vec![tr(712, 32, 48, 448), tr(32, 448, 680, 32)],
                vec![true, false],
            ),
            // 4. Simultaneous 2-pane: left pane vertical + right pane horizontal, ping-pong to slot 1.
            (
                vec![
                    CopyRect {
                        src_x: 16,
                        src_y: 64,
                        dst_x: 16,
                        dst_y: 32,
                        w: 320,
                        h: 400,
                    },
                    CopyRect {
                        src_x: 416,
                        src_y: 32,
                        dst_x: 368,
                        dst_y: 32,
                        w: 320,
                        h: 400,
                    },
                ],
                vec![tr(16, 432, 320, 32), tr(688, 32, 48, 400)],
                vec![false, true],
            ),
            // 5. Same 2-pane in-place on slot 1 + disjoint floating panel drag on triple-buffer slot 2.
            (
                vec![CopyRect {
                    src_x: 20,
                    src_y: 20,
                    dst_x: 420,
                    dst_y: 220,
                    w: 320,
                    h: 260,
                }],
                vec![tr(20, 20, 320, 260)],
                vec![false, false],
            ),
            // 6. Disjoint drag in-place on slot 2.
            (
                vec![CopyRect {
                    src_x: 420,
                    src_y: 220,
                    dst_x: 40,
                    dst_y: 30,
                    w: 320,
                    h: 260,
                }],
                vec![tr(420, 220, 320, 260)],
                vec![false, false, true],
            ),
        ];

        for (idx, (crs, exposed_tiles, rel)) in steps.into_iter().enumerate() {
            // Compute exact reference frame by applying `crs` in place then writing fresh
            // exposed tile pixels.
            filtering::apply_copy_rects_in_place(&mut frame, stride, &crs);
            for &tile in &exposed_tiles {
                for y in tile.y as usize..(tile.y + tile.h) as usize {
                    for x in tile.x as usize..(tile.x + tile.w) as usize {
                        let off = y * stride + x * 4;
                        frame[off] = ((x * 7 + y * 13 + idx * 37 + 5) & 0xFF) as u8;
                        frame[off + 1] = ((x * 3 + y * 23 + idx * 53 + 9) & 0xFF) as u8;
                        frame[off + 2] = ((x * 17 + y * 11 + idx * 61 + 13) & 0xFF) as u8;
                        frame[off + 3] = 0xFF;
                    }
                }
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
        let width = 512usize;
        let height = 384usize;
        let stride = width * 4 + 16;
        let byte_len = height * stride;

        let make_frame = |seed: u8| -> Vec<u8> {
            (0..byte_len)
                .map(|i| seed.wrapping_mul(41).wrapping_add((i % 251) as u8))
                .collect()
        };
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

        let full_256 = make_grid(256);
        let full_128 = make_grid(128);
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
                .filter(|r| r.y < 256 || r.x < 256)
                .collect();
            patch(&mut frame, 4, &top_75);
            let expected_uncov_bytes = (width * height - 256 * 512 - 128 * 256) * 4;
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
            let tiny = [tr(0, 0, 64, 64)];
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
            let coarse = [tr(0, 0, 256, 256)];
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

            let mid_band: Vec<TileRect> = full_128.iter().copied().filter(|r| r.y < 256).collect();
            patch(&mut frame, 11, &mid_band);
            let expected_uncov_bytes = width * (height - 256) * 4;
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
            let coarse = [tr(0, 0, 256, 256)];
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
            let three_quads = [
                tr(0, 0, 128, 128),
                tr(128, 0, 128, 128),
                tr(0, 128, 128, 128),
            ];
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
            assert_eq!(copied, 128 * 128 * 4);
            assert_visible_eq(&slots[active], &frame, width, height, stride);
        }

        // 8. `prev_rects == None` + adversarial fragmented `cur` covering >= 25%
        // that exceeds `MAX_COMPLEMENT_RECTS` falls back cleanly to `SlotCopyRegion::Full`.
        {
            let mut frame = make_frame(20);
            let mut slots = vec![frame.clone()];
            let mut active = 0usize;
            let mut back: Option<(usize, Option<Vec<TileRect>>)> = None;

            // 16x12 grid of 32x32 cells with staggered 20x20 holes covering ~37% of
            // the canvas whose unaligned rows fragment past `MAX_COMPLEMENT_RECTS`.
            let mut fragmented = Vec::new();
            for ty in 0..12u32 {
                for tx in 0..16u32 {
                    let ox = 2 + ((ty * 3 + tx) % 5) * 2;
                    let oy = 2 + ((tx * 5 + ty) % 5) * 2;
                    fragmented.push(tr(tx * 32 + ox, ty * 32 + oy, 20, 20));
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
        let mut doc = vec![0u8; doc_h * stride];
        for y in 0..doc_h {
            for x in 0..width {
                let off = y * stride + x * 4;
                doc[off] = ((x * 3 + y * 7) & 0xFF) as u8;
                doc[off + 1] = ((x * 5 + y * 11) & 0xFF) as u8;
                doc[off + 2] = ((x ^ y) & 0xFF) as u8;
                doc[off + 3] = 0xFF;
            }
        }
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
}
