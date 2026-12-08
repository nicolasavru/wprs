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

//! Compositor, surface commit, subsurface, and buffer-encoding handlers.

use std::collections::HashMap;
use std::mem;
use std::time::Instant;

use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::protocol::wl_buffer;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_callback::WlCallback;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::Buffer as BufferCoord;
use smithay::utils::Size;
use smithay::wayland::alpha_modifier::AlphaModifierSurfaceCachedState;
use smithay::wayland::background_effect::BackgroundEffectSurfaceCachedState;
use smithay::wayland::background_effect::ExtBackgroundEffectHandler;
use smithay::wayland::compositor;
use smithay::wayland::compositor::BufferAssignment as SmithayBufferAssignment;
use smithay::wayland::compositor::Cacheable;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::Damage;
use smithay::wayland::compositor::SubsurfaceCachedState;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::compositor::TraversalAction;
use smithay::wayland::content_type::ContentTypeSurfaceCachedState;
use smithay::wayland::fractional_scale;
use smithay::wayland::fractional_scale::FractionalScaleHandler;
use smithay::wayland::single_pixel_buffer;
use smithay::wayland::viewporter;
use smithay::wayland::viewporter::ViewportCachedState;

#[cfg(feature = "av1")]
use crate::args::MIN_VIDEO_MODE_DIM;
use crate::compositor_utils;
use crate::constants;
use crate::filtering;
use crate::filtering::IncrementalSnapshotOutcome;
use crate::filtering::PreparedFrame;
use crate::local_shm::PrepareLocalShmOutcome;
use crate::local_shm::SlotReservation;
use crate::prelude::*;
#[cfg(feature = "av1")]
use crate::serialization::ClientId;
use crate::serialization::CompressionMode;
#[cfg(feature = "av1")]
use crate::serialization::PendingVideoFrame;
use crate::serialization::Request;
use crate::serialization::SendType;
#[cfg(feature = "av1")]
use crate::serialization::VideoColorSpace;
use crate::serialization::framing::RawBufferHeader;
use crate::serialization::framing::StreamingCompressedTiles;
use crate::serialization::geometry::Point;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::BufferAssignment;
#[cfg(feature = "av1")]
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::ContentType;
use crate::serialization::wayland::LocalShmBufferRef;
use crate::serialization::wayland::Role;
use crate::serialization::wayland::SinglePixelBuffer;
use crate::serialization::wayland::SubSurfaceState;
use crate::serialization::wayland::SubsurfacePosition;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::Transform;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::wayland::fractional_scale_to_f64;
use crate::serialization::wayland::normalize_alpha_multiplier;
use crate::serialization::wayland::normalize_blur_region;
use crate::server::DrainedDirtySync;
use crate::server::InFlightEncode;
use crate::server::LockedSurfaceState;
use crate::server::PendingDamage;
use crate::server::SyncedSurfaceBuffer;
use crate::server::TrackedSurfaceState;
use crate::server::WprsServerState;
use crate::server::encode_worker::EncodeJob;
use crate::server::encode_worker::EncodeJobKind;
use crate::server::fallback_fractional_scale;
use crate::server::link_estimator::DegradedQuads;
use crate::server::smithay_handlers::ClientState;
use crate::server::smithay_handlers::xdg_shell::set_xdg_surface_attributes;
use crate::server::smithay_handlers::xdg_shell::set_xdg_toplevel_attributes;
#[cfg(feature = "av1")]
use crate::video;
#[cfg(feature = "av1")]
use crate::video::VideoSnapshotStats;
#[cfg(feature = "av1")]
use crate::video::tracker::ActiveVideoDecision;

#[derive(Copy, Clone)]
pub(crate) enum ScanDamage<'a> {
    Full,
    Raw(&'a [Damage]),
    BufferRects(&'a [Rectangle<i32>]),
}

pub(crate) enum EncodeBufferOutcome {
    Sent {
        metadata: BufferMetadata,
        damage: Option<Vec<Rectangle<i32>>>,
    },
    SentLocalShm {
        local_ref: LocalShmBufferRef,
        damage: Option<Vec<Rectangle<i32>>>,
    },
    Unchanged,
    Failed(anyhow::Error),
}

impl WprsServerState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_prepared_frame(
        &mut self,
        mut header: RawBufferHeader,
        mut prepared: PreparedFrame,
        synced: SyncedSurfaceBuffer,
        tier0_mode: CompressionMode,
        tier_idx: usize,
        optimize_jpeg_coding: bool,
        content_type: ContentType,
    ) {
        prepared.set_optimize_jpeg_coding(optimize_jpeg_coding);
        let surface_id = header.surface;
        let sent_at = Instant::now();
        let (conn_id, frame_seq) = {
            let session = self.session_mut();
            #[cfg(feature = "av1")]
            if !header.incremental
                && let Some(surface_state) = session.surfaces.get_mut(&surface_id)
            {
                surface_state.video_tracker.clear_full_speshka_refresh();
            }
            (
                session.conn_id,
                session.frame_backpressure.allocate_seq(surface_id, sent_at),
            )
        };
        header.frame_seq = frame_seq;
        let cache_seq = if prepared.has_tile_cache_plan() {
            self.allocate_tile_cache_seq()
        } else {
            0
        };
        header.cache_seq = cache_seq;
        let cache_session_id = self.tile_cache_session_id;
        let header_wire_bytes = filtering::header_wire_bytes(&header);
        let is_hybrid = matches!(tier0_mode, CompressionMode::Hybrid { .. });
        let track_lossy = is_hybrid && tier_idx > 0;
        #[cfg(feature = "av1")]
        let had_copy_rects = !header.copy_rects.is_empty();
        #[cfg(not(feature = "av1"))]
        let _ = content_type;
        let needs_degraded_update = track_lossy || !synced.degraded_quads.is_empty();
        let copy_rects =
            if needs_degraded_update && header.incremental && !header.copy_rects.is_empty() {
                header.copy_rects.clone()
            } else {
                Vec::new()
            };
        let clear_rects = if !track_lossy && !synced.degraded_quads.is_empty() && header.incremental
        {
            header.tile_rects.clone()
        } else {
            Vec::new()
        };
        let tier0_opt = is_hybrid.then_some(tier0_mode);

        let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
        self.serializer
            .writer()
            .send(SendType::RawBuffer(StreamingCompressedTiles {
                header,
                tiles: tiles_rx,
            }));

        self.next_encode_generation += 1;
        let generation = self.next_encode_generation;
        let compressor = self
            .compressor
            .take()
            .expect("compressor must be owned before starting Phase B");
        let tile_cache = self
            .tile_cache
            .take()
            .expect("tile_cache must be owned before starting Phase B");
        #[cfg(test)]
        let test_hook = self.next_encode_hook.take();
        self.encode_in_flight = Some(InFlightEncode {
            conn_id,
            surface_id,
            generation,
            cache_session_id,
            cache_seq,
            discard_shadow: false,
            #[cfg(feature = "av1")]
            discard_video_encoder: false,
            clear_degraded_on_return: false,
            pending_cache_op: None,
        });
        self.encode_pipeline
            .enqueue(EncodeJob {
                surface_id,
                generation,
                frame_seq,
                compressor,
                tile_cache,
                synced,
                kind: EncodeJobKind::Tiles {
                    header_wire_bytes,
                    tier0_mode: tier0_opt,
                    track_lossy,
                    #[cfg(feature = "av1")]
                    had_copy_rects,
                    #[cfg(feature = "av1")]
                    content_type,
                    copy_rects,
                    clear_rects,
                    prepared,
                    tiles_tx,
                },
                #[cfg(test)]
                test_hook,
            })
            .expect("wprsd-encode worker must remain alive while WprsServerState exists");
    }

    #[cfg(feature = "av1")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_video_frame(
        &mut self,
        client: ClientId,
        surface_id: WlSurfaceId,
        synced: SyncedSurfaceBuffer,
        encoded_width: u32,
        encoded_height: u32,
        target_bitrate_kbps: u32,
        force_keyframe: bool,
    ) {
        let sent_at = Instant::now();
        let (conn_id, frame_seq, encoder, fps_num) = {
            let session = self.session_mut();
            let conn_id = session.conn_id;
            let frame_seq = session.frame_backpressure.allocate_seq(surface_id, sent_at);
            let encoder = session.take_video_encoder(surface_id);
            let fps_num = session.link_estimator.target_framerate_hz().max(1);
            (conn_id, frame_seq, encoder, fps_num)
        };
        let uncompressed_size = (synced.metadata.width as usize)
            .saturating_mul(synced.metadata.height as usize)
            .saturating_mul(3);

        let (video_tx, video_rx) = crossbeam_channel::bounded(1);
        self.serializer
            .writer()
            .send(SendType::VideoFrame(PendingVideoFrame {
                uncompressed_size,
                frame: video_rx,
            }));

        self.next_encode_generation += 1;
        let generation = self.next_encode_generation;
        let compressor = self
            .compressor
            .take()
            .expect("compressor must be owned before starting Phase B");
        let tile_cache = self
            .tile_cache
            .take()
            .expect("tile_cache must be owned before starting Phase B");
        let max_encoder_threads = (self.video_mode.max_encoder_threads as usize)
            .min(self.worker_count)
            .max(1);
        let cache_session_id = self.tile_cache_session_id;
        #[cfg(test)]
        let test_hook = self.next_encode_hook.take();
        self.encode_in_flight = Some(InFlightEncode {
            conn_id,
            surface_id,
            generation,
            cache_session_id,
            cache_seq: 0,
            discard_shadow: false,
            discard_video_encoder: false,
            clear_degraded_on_return: false,
            pending_cache_op: None,
        });
        self.encode_pipeline
            .enqueue(EncodeJob {
                surface_id,
                generation,
                frame_seq,
                compressor,
                tile_cache,
                synced,
                kind: EncodeJobKind::Video {
                    client,
                    color_space: VideoColorSpace::Bt709Full,
                    encoded_width,
                    encoded_height,
                    fps_num,
                    target_bitrate_kbps,
                    force_keyframe,
                    preset: self.video_mode.preset,
                    max_encoder_threads,
                    encoder,
                    video_tx,
                },
                #[cfg(test)]
                test_hook,
            })
            .expect("wprsd-encode worker must remain alive while WprsServerState exists");
    }

    fn try_encode_and_send_local_shm(
        &mut self,
        wl_buffer: &wl_buffer::WlBuffer,
        surface_state: &mut SurfaceState,
        scan_damage: ScanDamage<'_>,
    ) -> Option<EncodeBufferOutcome> {
        self.session_ref().local_shm.as_ref()?;
        let surface_id = surface_state.id;
        let buffer_scale = surface_state.buffer_scale;
        let buffer_transform = surface_state
            .buffer_transform
            .unwrap_or(Transform::Normal)
            .into();
        let viewport_state = surface_state.viewport_state;

        // Track the reservation outside `with_buffer_contents` so a `SIGBUS`
        // (`Err(BadMap)`) that discards the closure return value still rolls
        // back the slot cleanly without advancing surface history.
        let mut pending_reservation: Option<(SlotReservation, BufferMetadata)> = None;
        let copy_res = {
            let local_shm = self
                .session_mut()
                .local_shm
                .as_mut()
                .expect("checked local_shm.is_some() above");
            compositor_utils::with_buffer_contents(wl_buffer, |data, spec| -> Result<bool> {
                let app_metadata = BufferMetadata::try_from(&spec).location(loc!())?;
                let damage_rects: Option<Vec<Rectangle<i32>>> = match scan_damage {
                    ScanDamage::Full | ScanDamage::Raw([]) | ScanDamage::BufferRects([]) => None,
                    ScanDamage::Raw(raw) => Some(compositor_utils::damage_to_buffer_rects(
                        raw,
                        buffer_scale,
                        buffer_transform,
                        viewport_state.as_ref(),
                        (app_metadata.width, app_metadata.height),
                    )),
                    ScanDamage::BufferRects(rects) => Some(rects.to_vec()),
                };
                match local_shm.prepare_and_copy(
                    surface_id,
                    data,
                    app_metadata,
                    damage_rects.as_deref(),
                ) {
                    PrepareLocalShmOutcome::Ready {
                        reservation,
                        app_metadata,
                    } => {
                        pending_reservation = Some((reservation, app_metadata));
                        Ok(true)
                    },
                    PrepareLocalShmOutcome::FallbackToSpeshka => Ok(false),
                }
            })
        };

        match copy_res {
            Ok(Ok(true)) => {
                let (reservation, app_metadata) = pending_reservation
                    .take()
                    .expect("PrepareLocalShmOutcome::Ready populates pending_reservation");
                let sent_at = Instant::now();
                let (pending_resize, local_ref, damage) = {
                    let session = self.session_mut();
                    let frame_seq = session
                        .frame_backpressure
                        .allocate_local_shm_seq(surface_id, sent_at);
                    let local_shm = session
                        .local_shm
                        .as_mut()
                        .expect("local_shm active for session");
                    let pending_resize = local_shm.take_pending_resize();
                    let (local_ref, damage) = local_shm.commit_reservation(reservation, frame_seq);
                    session.clear_synced_buffer(surface_id);
                    session.clear_surface_video_state(surface_id);
                    session.clear_pending_pointer_hint(surface_id);
                    (pending_resize, local_ref, damage)
                };
                if let Some((pool_id, new_size)) = pending_resize {
                    self.serializer
                        .writer()
                        .send(SendType::Object(Request::LocalShmPoolResize {
                            pool_id,
                            new_size,
                        }));
                }
                surface_state.buffer = Some(BufferAssignment::New(app_metadata));
                Some(EncodeBufferOutcome::SentLocalShm { local_ref, damage })
            },
            Ok(Ok(false)) => None,
            Ok(Err(err)) => {
                if let Some((res, _)) = pending_reservation.take()
                    && let Some(local_shm) = self.session_mut().local_shm.as_mut()
                {
                    local_shm.rollback_reservation(res);
                }
                Some(EncodeBufferOutcome::Failed(err))
            },
            Err(err) => {
                if let Some((res, _)) = pending_reservation.take()
                    && let Some(local_shm) = self.session_mut().local_shm.as_mut()
                {
                    local_shm.rollback_reservation(res);
                }
                Some(EncodeBufferOutcome::Failed(
                    Err::<(), _>(err).location(loc!()).unwrap_err(),
                ))
            },
        }
    }

    pub(crate) fn encode_and_send_buffer(
        &mut self,
        wl_buffer: &wl_buffer::WlBuffer,
        surface_state: &mut SurfaceState,
        scan_damage: ScanDamage<'_>,
    ) -> EncodeBufferOutcome {
        enum SnapshotOutcome {
            Unchanged {
                synced: SyncedSurfaceBuffer,
                metadata: BufferMetadata,
            },
            Incremental {
                synced: SyncedSurfaceBuffer,
                metadata: BufferMetadata,
                snapshot: filtering::IncrementalSnapshot,
            },
            Full {
                synced: SyncedSurfaceBuffer,
                metadata: BufferMetadata,
                snapshot: filtering::FullSnapshot,
            },
            #[cfg(feature = "av1")]
            Video {
                synced: SyncedSurfaceBuffer,
                metadata: BufferMetadata,
                stats: VideoSnapshotStats,
            },
        }

        assert!(self.can_start_encode());

        if let Some(outcome) =
            self.try_encode_and_send_local_shm(wl_buffer, surface_state, scan_damage)
        {
            return outcome;
        }

        // Remove the existing shadow buffer before reading `wl_shm` so a
        // `BadMap` or validation failure never leaves a half-updated shadow
        // in `session.surfaces`. Consume any pending advisory pointer hint on
        // every commit so stale hints never leak to future frames.
        let encode_params = self.session_ref().link_estimator.current_encode_params();
        #[cfg(feature = "av1")]
        let link_snapshot = {
            let session = self.session_ref();
            session
                .link_estimator
                .video_link_snapshot(session.frame_backpressure.in_flight_count())
        };
        let (prev_synced, pending_hint) = self
            .session_mut()
            .take_buffer_encode_inputs(surface_state.id);
        #[cfg(feature = "av1")]
        let video_active_candidate = {
            let has_scroll_hint =
                pending_hint.is_some_and(|h| h.delta_logical.0 != 0.0 || h.delta_logical.1 != 0.0);
            let is_hybrid = matches!(self.compression_mode, CompressionMode::Hybrid { .. });
            let session = self.session_ref();
            let peer_supports_av1 = session.peer_supports_av1;
            let surface_was_video = session
                .surfaces
                .get(&surface_state.id)
                .is_some_and(|s| s.video_tracker.is_active());
            if surface_was_video
                && (!is_hybrid || !self.video_mode.enabled || !peer_supports_av1 || has_scroll_hint)
            {
                self.session_mut()
                    .drop_surface_video_encoder(surface_state.id);
                false
            } else {
                surface_was_video
            }
        };
        #[cfg(feature = "av1")]
        let force_full_speshka = self
            .session_ref()
            .surfaces
            .get(&surface_state.id)
            .is_some_and(|s| s.video_tracker.needs_full_speshka_refresh());
        #[cfg(not(feature = "av1"))]
        let force_full_speshka = false;
        #[cfg(feature = "av1")]
        let video_min_area_px = self.video_mode.min_area_px;

        let compressor = self
            .compressor
            .as_mut()
            .expect("compressor must be owned before starting Phase A");
        let tile_cache_ref = self
            .tile_cache
            .as_ref()
            .expect("tile_cache must be owned before starting Phase A");
        let compression_mode = encode_params.mode;

        // Phase A runs inside `with_buffer_contents` without mutating
        // `tile_cache`, allocating a `frame_seq`, or sending on `writer`, so
        // any `SIGBUS` (`Err(BadMap)`) fails cleanly before anything hits the
        // wire.
        let snapshot_res =
            compositor_utils::with_buffer_contents(wl_buffer, |data, spec| -> Result<_> {
                let metadata = BufferMetadata::try_from(&spec).location(loc!())?;
                #[cfg(feature = "av1")]
                {
                    let width_u32 = metadata.width as u32;
                    let height_u32 = metadata.height as u32;
                    let video_dims_ok = width_u32 >= MIN_VIDEO_MODE_DIM
                        && height_u32 >= MIN_VIDEO_MODE_DIM
                        && u64::from(width_u32).saturating_mul(u64::from(height_u32))
                            >= video_min_area_px;
                    if video_active_candidate && video_dims_ok {
                        let stride = metadata.stride as usize;
                        let byte_len = (metadata.height as usize) * stride;
                        let check_alpha = metadata.format == BufferFormat::Argb8888;
                        let (mut synced, same_meta) = match prev_synced {
                            Some(synced) if synced.metadata == metadata => (synced, true),
                            other => {
                                let shadow = other
                                    .map_or_else(filtering::ShadowBuffer::new, |old| old.shadow);
                                (
                                    SyncedSurfaceBuffer {
                                        metadata,
                                        shadow,
                                        last_active: Instant::now(),
                                        degraded_quads: DegradedQuads::default(),
                                    },
                                    false,
                                )
                            },
                        };
                        let shadow_raw = synced.shadow.ensure_raw_mut(compressor, byte_len);
                        let stats = video::snapshot_video_buffer(
                            data,
                            stride,
                            shadow_raw,
                            metadata.width as usize,
                            metadata.height as usize,
                            same_meta,
                            check_alpha,
                        );
                        return Ok(SnapshotOutcome::Video {
                            synced,
                            metadata,
                            stats,
                        });
                    }
                }

                match prev_synced {
                    Some(mut synced) if synced.metadata == metadata && !force_full_speshka => {
                        // Use partial row-bands when `< 75%` of height is
                        // damaged to avoid scanning undamaged rows, while
                        // still running full-frame incremental diffing on
                        // `>= 75%` or undamaged commits to skip unchanged
                        // `128x128` quadrants.
                        let scan_bands = match scan_damage {
                            ScanDamage::Full
                            | ScanDamage::Raw([])
                            | ScanDamage::BufferRects([]) => None,
                            ScanDamage::Raw(raw) => {
                                let damage = compositor_utils::damage_to_buffer_rects(
                                    raw,
                                    surface_state.buffer_scale,
                                    surface_state
                                        .buffer_transform
                                        .unwrap_or(Transform::Normal)
                                        .into(),
                                    surface_state.viewport_state.as_ref(),
                                    (metadata.width, metadata.height),
                                );
                                filtering::compute_partial_row_bands(
                                    &damage,
                                    metadata.width,
                                    metadata.height,
                                )
                            },
                            ScanDamage::BufferRects(rects) => filtering::compute_partial_row_bands(
                                rects,
                                metadata.width,
                                metadata.height,
                            ),
                        };
                        let frame_hints = filtering::FrameHints {
                            translation: pending_hint.and_then(|hint| {
                                compositor_utils::surface_translation_hint_to_buffer(
                                    hint.focus_logical,
                                    hint.delta_logical,
                                    surface_state.buffer_scale,
                                    surface_state
                                        .buffer_transform
                                        .unwrap_or(Transform::Normal)
                                        .into(),
                                    surface_state.viewport_state.as_ref(),
                                    (metadata.width, metadata.height),
                                )
                            }),
                        };
                        match filtering::snapshot_incremental_frame(
                            data,
                            metadata,
                            compression_mode,
                            scan_bands.as_deref(),
                            &mut synced.shadow,
                            Some(tile_cache_ref),
                            compressor,
                            frame_hints,
                        ) {
                            IncrementalSnapshotOutcome::Unchanged => {
                                Ok(SnapshotOutcome::Unchanged { synced, metadata })
                            },
                            IncrementalSnapshotOutcome::Changed(snapshot) => {
                                Ok(SnapshotOutcome::Incremental {
                                    synced,
                                    metadata,
                                    snapshot,
                                })
                            },
                        }
                    },
                    other => {
                        let mut shadow =
                            other.map_or_else(filtering::ShadowBuffer::new, |old| old.shadow);
                        let snapshot = filtering::snapshot_full_frame(
                            data,
                            metadata,
                            compression_mode,
                            &mut shadow,
                            Some(tile_cache_ref),
                            compressor,
                        );
                        Ok(SnapshotOutcome::Full {
                            synced: SyncedSurfaceBuffer {
                                metadata,
                                shadow,
                                last_active: Instant::now(),
                                degraded_quads: DegradedQuads::default(),
                            },
                            metadata,
                            snapshot,
                        })
                    },
                }
            });

        match snapshot_res {
            Ok(Ok(SnapshotOutcome::Unchanged {
                mut synced,
                metadata,
            })) => {
                surface_state.buffer = Some(BufferAssignment::New(metadata));
                if !synced.shadow.is_compressed() {
                    synced.last_active = Instant::now();
                }
                self.session_mut()
                    .set_synced_buffer(surface_state.id, synced);
                EncodeBufferOutcome::Unchanged
            },
            Ok(Ok(SnapshotOutcome::Incremental {
                mut synced,
                metadata,
                snapshot,
            })) => {
                surface_state.buffer = Some(BufferAssignment::New(metadata));
                let tile_cache = self
                    .tile_cache
                    .as_mut()
                    .expect("tile_cache must be owned before finalizing Phase A");
                let (header, prepared) = filtering::finalize_incremental_frame(
                    snapshot,
                    surface_state.client,
                    surface_state.id,
                    &mut synced.shadow,
                    Some(tile_cache),
                );
                let total_damage = header.copy_rects.len() + header.tile_rects.len();
                let damage =
                    (total_damage < constants::SENT_DAMAGE_LIMIT).then(|| {
                        let mut rects = Vec::with_capacity(total_damage);
                        rects.extend(header.copy_rects.iter().map(|cr| cr.dst_damage_rect()));
                        rects.extend(header.tile_rects.iter().map(|r| {
                            Rectangle::new(r.x as i32, r.y as i32, r.w as i32, r.h as i32)
                        }));
                        rects
                    });
                self.dispatch_prepared_frame(
                    header,
                    prepared,
                    synced,
                    encode_params.tier0_mode,
                    encode_params.tier_idx,
                    encode_params.optimize_jpeg_coding,
                    surface_state.content_type,
                );
                EncodeBufferOutcome::Sent { metadata, damage }
            },
            Ok(Ok(SnapshotOutcome::Full {
                synced,
                metadata,
                snapshot,
            })) => {
                #[cfg(feature = "av1")]
                if video_active_candidate {
                    self.session_mut()
                        .drop_surface_video_encoder(surface_state.id);
                }
                surface_state.buffer = Some(BufferAssignment::New(metadata));
                let tile_cache = self
                    .tile_cache
                    .as_mut()
                    .expect("tile_cache must be owned before finalizing Phase A");
                let (header, prepared) = filtering::finalize_full_frame(
                    snapshot,
                    surface_state.client,
                    surface_state.id,
                    Some(tile_cache),
                );
                self.dispatch_prepared_frame(
                    header,
                    prepared,
                    synced,
                    encode_params.tier0_mode,
                    encode_params.tier_idx,
                    encode_params.optimize_jpeg_coding,
                    surface_state.content_type,
                );
                EncodeBufferOutcome::Sent {
                    metadata,
                    damage: None,
                }
            },
            #[cfg(feature = "av1")]
            Ok(Ok(SnapshotOutcome::Video {
                mut synced,
                metadata,
                stats,
            })) => {
                let now = Instant::now();
                let width_u32 = metadata.width as u32;
                let height_u32 = metadata.height as u32;
                let decision = {
                    let video_cfg = &self.video_mode;
                    let surface_entry = self
                        .session
                        .as_mut()
                        .expect("active wprsc session must exist")
                        .surfaces
                        .entry(surface_state.id)
                        .or_default();
                    if !surface_entry
                        .video_tracker
                        .should_stay_active_before_snapshot(
                            video_cfg,
                            width_u32,
                            height_u32,
                            false,
                            link_snapshot,
                        )
                    {
                        ActiveVideoDecision::ExitToSpeshka
                    } else {
                        surface_entry.video_tracker.evaluate_active_snapshot(
                            video_cfg,
                            width_u32,
                            height_u32,
                            stats,
                            link_snapshot,
                            now,
                        )
                    }
                };
                match decision {
                    ActiveVideoDecision::Unchanged => {
                        surface_state.buffer = Some(BufferAssignment::New(metadata));
                        self.session_mut()
                            .set_synced_buffer(surface_state.id, synced);
                        EncodeBufferOutcome::Unchanged
                    },
                    ActiveVideoDecision::Encode {
                        encoded_width,
                        encoded_height,
                        target_bitrate_kbps,
                        force_keyframe,
                    } => {
                        surface_state.buffer = Some(BufferAssignment::New(metadata));
                        self.dispatch_video_frame(
                            surface_state.client,
                            surface_state.id,
                            synced,
                            encoded_width,
                            encoded_height,
                            target_bitrate_kbps,
                            force_keyframe,
                        );
                        EncodeBufferOutcome::Sent {
                            metadata,
                            damage: None,
                        }
                    },
                    ActiveVideoDecision::ExitToSpeshka => {
                        self.session_mut()
                            .drop_surface_video_encoder(surface_state.id);
                        surface_state.buffer = Some(BufferAssignment::New(metadata));
                        let compressor = self
                            .compressor
                            .as_mut()
                            .expect("compressor must be owned before video exit full frame");
                        let tile_cache = self
                            .tile_cache
                            .as_mut()
                            .expect("tile_cache must be owned before video exit full frame");
                        let (header, prepared) = filtering::prepare_shadow_full_frame(
                            &mut synced.shadow,
                            surface_state.client,
                            surface_state.id,
                            metadata,
                            encode_params.mode,
                            Some(tile_cache),
                            compressor,
                        );
                        self.dispatch_prepared_frame(
                            header,
                            prepared,
                            synced,
                            encode_params.tier0_mode,
                            encode_params.tier_idx,
                            encode_params.optimize_jpeg_coding,
                            surface_state.content_type,
                        );
                        EncodeBufferOutcome::Sent {
                            metadata,
                            damage: None,
                        }
                    },
                }
            },
            Ok(Err(err)) => EncodeBufferOutcome::Failed(err),
            Err(err) => EncodeBufferOutcome::Failed(anyhow!(err)),
        }
    }
}

// TODO: Drop `CommittedChildPositions` once Smithay double-buffers
// `wl_subsurface.set_position` on the parent surface's explicit commit rather
// than on the child surface's `SubsurfaceCachedState`.
#[derive(Debug, Default, Clone)]
struct CommittedChildPositions {
    positions: HashMap<WlSurfaceId, Point<i32>>,
}

impl Cacheable for CommittedChildPositions {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        self.clone()
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        *into = self;
    }
}

fn latch_subsurface_child_positions(
    _state: &mut WprsServerState,
    _dh: &DisplayHandle,
    surface: &WlSurface,
) {
    let children = compositor::get_children(surface);
    let mut positions = HashMap::with_capacity(children.len());
    for child in children {
        compositor::with_states(&child, |child_data| {
            let location = child_data
                .cached_state
                .get::<SubsurfaceCachedState>()
                .pending()
                .location;
            positions.insert(WlSurfaceId::from_surface_data(child_data), location.into());
        });
    }
    compositor::with_states(surface, |surface_data| {
        surface_data
            .cached_state
            .get::<CommittedChildPositions>()
            .pending()
            .positions = positions;
    });
}

pub(crate) fn committed_subsurface_location(
    surface_id: WlSurfaceId,
    parent: Option<&WlSurface>,
) -> Point<i32> {
    let Some(parent) = parent else {
        return (0, 0).into();
    };
    compositor::with_states(parent, |parent_data| {
        if parent_data.cached_state.has::<CommittedChildPositions>() {
            parent_data
                .cached_state
                .get::<CommittedChildPositions>()
                .current()
                .positions
                .get(&surface_id)
                .copied()
                .unwrap_or_else(|| (0, 0).into())
        } else {
            (0, 0).into()
        }
    })
}

#[instrument(ret, level = "debug")]
pub(crate) fn get_surface_z_order(surface: &WlSurface) -> Vec<SubsurfacePosition> {
    let committed_positions = compositor::with_states(surface, |surface_data| {
        if surface_data.cached_state.has::<CommittedChildPositions>() {
            surface_data
                .cached_state
                .get::<CommittedChildPositions>()
                .current()
                .positions
                .clone()
        } else {
            HashMap::new()
        }
    });
    let mut surface_order = Vec::new();
    // `with_surface_tree_upward` iterates `PrivateSurfaceData::children`
    // bottom-to-top (deepest to topmost), including `surface` itself in its
    // true stacking position relative to its direct children. Returning
    // `SkipChildren` at depth 1 skips grandchildren while still running the
    // processor on each direct child.
    compositor::with_surface_tree_upward(
        surface,
        true,
        |_s, _data, &is_root| {
            if is_root {
                TraversalAction::DoChildren(false)
            } else {
                TraversalAction::SkipChildren
            }
        },
        |_s, surface_data, &is_root| {
            let id = WlSurfaceId::from_surface_data(surface_data);
            let position = if is_root {
                (0, 0).into()
            } else {
                committed_positions
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| (0, 0).into())
            };
            surface_order.push(SubsurfacePosition { id, position });
        },
        |_, _, _| true,
    );
    surface_order
}

pub(crate) fn sync_subsurface_role(
    surface_state: &mut SurfaceState,
    is_subsurface_role: bool,
    parent_id: Option<WlSurfaceId>,
) {
    if !is_subsurface_role {
        return;
    }

    match parent_id {
        Some(parent_id) => match &mut surface_state.role {
            Some(Role::SubSurface(subsurface_state)) => {
                subsurface_state.parent = parent_id;
            },
            _ => {
                surface_state.role = Some(Role::SubSurface(SubSurfaceState {
                    parent: parent_id,
                    location: (0, 0).into(),
                    sync: true,
                }));
            },
        },
        None => {
            debug!("NO PARENT FOR SUBSURFACE {:?}", surface_state);
            surface_state.role = None;
        },
    }
}

#[instrument(skip_all, level = "debug")]
pub fn set_regions(surface_attributes: &SurfaceAttributes, surface_state: &mut SurfaceState) {
    surface_state.input_region = surface_attributes.input_region.as_ref().map(Into::into);
    surface_state.opaque_region = surface_attributes.opaque_region.as_ref().map(Into::into);
}

#[instrument(skip_all, level = "debug")]
pub fn set_transformation(
    surface_attributes: &SurfaceAttributes,
    surface_state: &mut SurfaceState,
) {
    surface_state.buffer_scale = surface_attributes.buffer_scale;
    surface_state.buffer_transform = Some(surface_attributes.buffer_transform.into());
}

pub fn set_viewport_state(viewport_state: &ViewportCachedState, surface_state: &mut SurfaceState) {
    surface_state.viewport_state = Some(viewport_state.into());
}

pub fn set_content_type(surface_data: &SurfaceData, surface_state: &mut SurfaceState) {
    surface_state.content_type = if surface_data
        .cached_state
        .has::<ContentTypeSurfaceCachedState>()
    {
        (*surface_data
            .cached_state
            .get::<ContentTypeSurfaceCachedState>()
            .current()
            .content_type())
        .into()
    } else {
        ContentType::None
    };
}

pub fn set_alpha_multiplier(surface_data: &SurfaceData, surface_state: &mut SurfaceState) {
    surface_state.alpha_multiplier = if surface_data
        .cached_state
        .has::<AlphaModifierSurfaceCachedState>()
    {
        normalize_alpha_multiplier(
            surface_data
                .cached_state
                .get::<AlphaModifierSurfaceCachedState>()
                .current()
                .multiplier(),
        )
    } else {
        None
    };
}

pub fn set_blur_region(surface_data: &SurfaceData, surface_state: &mut SurfaceState) {
    surface_state.blur_region = if surface_data
        .cached_state
        .has::<BackgroundEffectSurfaceCachedState>()
    {
        normalize_blur_region(
            surface_data
                .cached_state
                .get::<BackgroundEffectSurfaceCachedState>()
                .current()
                .blur_region
                .as_ref()
                .map(Into::into),
        )
    } else {
        None
    };
}

enum SinglePixelCommitOutcome {
    Send(BufferAssignment),
    Deferred,
    LocalOnly,
}

#[instrument(skip_all, level = "debug")]
fn commit_single_pixel_buffer(
    surface: &WlSurface,
    surface_id: WlSurfaceId,
    buffer: WlBuffer,
    spb: SinglePixelBuffer,
    tracked: &mut TrackedSurfaceState,
    surface_attributes: &mut SurfaceAttributes,
    state: &mut WprsServerState,
    connected: bool,
    is_paused: bool,
    frame_callbacks: Vec<WlCallback>,
    frame_ready_at: Instant,
) -> SinglePixelCommitOutcome {
    // Release the remote app's single-pixel `wl_buffer` immediately after
    // copying its 4x `u32` RGBA channels, and drop/release any prior `wl_shm`
    // buffer retained for resync or deferred flushes.
    tracked.set_committed_wl_buffer(None);
    buffer.release();
    surface_attributes.damage.clear();
    tracked.pending_damage = PendingDamage::None;
    tracked.state.buffer = Some(BufferAssignment::SinglePixel(spb));
    state.invalidate_surface_shadow(surface_id);

    if !connected {
        state.schedule_or_fire_frame_callbacks(
            surface.clone(),
            surface_id,
            frame_callbacks,
            frame_ready_at,
        );
        return SinglePixelCommitOutcome::LocalOnly;
    }

    if is_paused {
        let session = state.session_mut();
        session.clear_pending_pointer_hint(surface_id);
        session.frame_backpressure.remove_deferred(surface_id);
        tracked.has_committed = true;
        tracked.dirty = true;
        state.hold_frame_callbacks(surface, surface_id, frame_callbacks, frame_ready_at);
        return SinglePixelCommitOutcome::Deferred;
    }

    let released = {
        let session = state.session_mut();
        session.clear_pending_pointer_hint(surface_id);
        session.frame_backpressure.remove_deferred(surface_id);
        session.take_held_frame_callbacks(surface_id)
    };
    if let Some(held) = released {
        state.schedule_or_fire_frame_callbacks(
            held.surface,
            surface_id,
            held.callbacks,
            held.ready_at,
        );
    }
    state.schedule_or_fire_frame_callbacks(
        surface.clone(),
        surface_id,
        frame_callbacks,
        frame_ready_at,
    );
    SinglePixelCommitOutcome::Send(BufferAssignment::SinglePixel(spb))
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct CommitOutcome {
    pub sent: bool,
    pub unmapped_xdg_surface: bool,
}

#[instrument(skip(state), level = "debug")]
pub fn commit_impl(
    surface: &WlSurface,
    surface_data: &SurfaceData,
    state: &mut WprsServerState,
    sync: bool,
    parent_id: Option<WlSurfaceId>,
    subsurface_location: Point<i32>,
    surface_order: Vec<SubsurfacePosition>,
    children_dirty: bool,
) -> Result<CommitOutcome> {
    let tracked = &mut surface_data
        .data_map
        .get::<LockedSurfaceState>()
        .location(loc!())?
        .0
        .lock()
        .unwrap();
    let connected = state.is_connected();
    let surface_id = tracked.state.id;
    let was_committed = connected && state.session_ref().is_surface_committed(surface_id);
    let is_paused = connected && state.session_ref().is_surface_paused(surface_id);
    let was_dirty = tracked.dirty;
    let prev_without_buffer = connected.then(|| tracked.state.clone_without_buffer());

    sync_subsurface_role(
        &mut tracked.state,
        matches!(surface_data.role, Some("subsurface")),
        parent_id,
    );

    tracked.state.z_ordered_children = surface_order;

    let has_viewport = surface_data.cached_state.has::<ViewportCachedState>();
    let viewport_state = has_viewport.then(|| {
        *surface_data
            .cached_state
            .get::<ViewportCachedState>()
            .current()
    });

    let mut guard = surface_data.cached_state.get::<SurfaceAttributes>();
    let surface_attributes = guard.current();
    compositor_utils::cap_surface_damage(&mut surface_attributes.damage);
    let frame_callbacks = mem::take(&mut surface_attributes.frame_callbacks);
    let frame_ready_at = state.frame_callback_ready_at(Instant::now());
    let buffer_delta = surface_attributes
        .buffer_delta
        .take()
        .filter(|delta| delta.x != 0 || delta.y != 0)
        .map(Into::into);
    if connected {
        tracked.add_buffer_delta(buffer_delta);
    } else {
        tracked.pending_buffer_delta = None;
        tracked.pending_damage = PendingDamage::None;
    }

    set_regions(surface_attributes, &mut tracked.state);
    set_transformation(surface_attributes, &mut tracked.state);
    if let Some(viewport_state) = &viewport_state {
        set_viewport_state(viewport_state, &mut tracked.state);
    } else {
        tracked.state.viewport_state = None;
    }
    set_content_type(surface_data, &mut tracked.state);
    set_alpha_multiplier(surface_data, &mut tracked.state);
    set_blur_region(surface_data, &mut tracked.state);
    set_xdg_surface_attributes(surface_data, &mut tracked.state);

    match &mut tracked.state.role {
        Some(Role::Cursor(_)) => {},
        Some(Role::SubSurface(subsurface_state)) => {
            subsurface_state.sync = sync;
            subsurface_state.location = subsurface_location;
        },
        Some(Role::XdgToplevel(toplevel_state)) => {
            set_xdg_toplevel_attributes(surface_data, toplevel_state).location(loc!())?;
        },
        Some(Role::XdgPopup(_)) => {},
        None => {},
    }

    if matches!(tracked.state.role, Some(Role::XdgToplevel(_)))
        && let Some(next_icon) = tracked.pending_toplevel_icon.take()
        && tracked.toplevel_icon != next_icon
    {
        tracked.toplevel_icon = next_icon;
        if connected {
            state.session_mut().mark_toplevel_icon_dirty(surface_id);
        }
    }

    let incoming_buffer = surface_attributes.buffer.take();
    debug!("buffer assignment: {:?}", &incoming_buffer);
    let had_buffer_before = tracked.state.buffer.is_some();
    let mut damage_to_send = None;
    let mut buffer_to_send = None;

    let single_pixel = match &incoming_buffer {
        Some(SmithayBufferAssignment::NewBuffer(buffer)) => {
            single_pixel_buffer::get_single_pixel_buffer(buffer)
                .ok()
                .map(SinglePixelBuffer::from)
        },
        _ => None,
    };

    // Reject commits whose `wp_viewport` violates `bad_size` (`src_width` or
    // `src_height` non-integer with no destination size, already reported by
    // Smithay's `viewport_pre_commit_hook`) or `out_of_buffer` so `wprsd`
    // never forwards invalid viewport state that would kill `wprsc`'s host
    // Wayland connection.
    // TODO: Drop the `ensure_viewport_valid` call once Smithay's
    // `on_commit_buffer_handler` stops inserting `ViewporterSurfaceState(None)`
    // before `get_viewport` (which skips registering `viewport_pre_commit_hook`
    // / `BadSize`) and recomputes logical buffer size on bufferless
    // `set_buffer_scale`/`set_buffer_transform` commits.
    if has_viewport {
        let bad_size = viewport_state.as_ref().is_some_and(|vp| {
            vp.dst.is_none()
                && vp
                    .src
                    .is_some_and(|src| src.size.w.fract() != 0.0 || src.size.h.fract() != 0.0)
        });
        if bad_size {
            if let Some(SmithayBufferAssignment::NewBuffer(buffer)) = incoming_buffer
                && tracked.committed_wl_buffer.as_ref() != Some(&buffer)
            {
                buffer.release();
            }
            return Ok(CommitOutcome {
                sent: false,
                unmapped_xdg_surface: false,
            });
        }
        let buffer_dims = match &incoming_buffer {
            Some(SmithayBufferAssignment::NewBuffer(_)) if single_pixel.is_some() => Some((1, 1)),
            Some(SmithayBufferAssignment::NewBuffer(buffer)) => {
                compositor_utils::with_buffer_contents(buffer, |_, spec| (spec.width, spec.height))
                    .ok()
            },
            Some(SmithayBufferAssignment::Removed) => None,
            None => match tracked.state.buffer {
                Some(BufferAssignment::New(meta)) => Some((meta.width, meta.height)),
                Some(BufferAssignment::LocalShm(buf_ref)) => {
                    Some((buf_ref.metadata.width, buf_ref.metadata.height))
                },
                Some(BufferAssignment::SinglePixel(_)) => Some((1, 1)),
                Some(BufferAssignment::Removed) | None => None,
            },
        };
        if let Some((w, h)) = buffer_dims {
            let logical_size = Size::<i32, BufferCoord>::from((w, h)).to_logical(
                surface_attributes.buffer_scale,
                surface_attributes.buffer_transform.into(),
            );
            if !viewporter::ensure_viewport_valid(surface_data, logical_size) {
                if let Some(SmithayBufferAssignment::NewBuffer(buffer)) = incoming_buffer
                    && tracked.committed_wl_buffer.as_ref() != Some(&buffer)
                {
                    buffer.release();
                }
                return Ok(CommitOutcome {
                    sent: false,
                    unmapped_xdg_surface: false,
                });
            }
        }
    }

    if let (Some(SmithayBufferAssignment::NewBuffer(buffer)), Some(spb)) =
        (&incoming_buffer, single_pixel)
    {
        match commit_single_pixel_buffer(
            surface,
            surface_id,
            buffer.clone(),
            spb,
            tracked,
            surface_attributes,
            state,
            connected,
            is_paused,
            frame_callbacks,
            frame_ready_at,
        ) {
            SinglePixelCommitOutcome::Send(assignment) => {
                buffer_to_send = Some(assignment);
            },
            SinglePixelCommitOutcome::Deferred => {
                return Ok(CommitOutcome {
                    sent: false,
                    unmapped_xdg_surface: false,
                });
            },
            SinglePixelCommitOutcome::LocalOnly => {},
        }
    } else {
        match incoming_buffer {
            Some(SmithayBufferAssignment::NewBuffer(buffer)) => {
                if !connected {
                    let res = compositor_utils::with_buffer_contents(&buffer, |_, spec| {
                        tracked.state.set_buffer(&spec)
                    });
                    state.schedule_or_fire_frame_callbacks(
                        surface.clone(),
                        surface_id,
                        frame_callbacks,
                        frame_ready_at,
                    );
                    match res {
                        Ok(Ok(_)) => {
                            surface_attributes.damage.clear();
                            tracked.set_committed_wl_buffer(Some(buffer));
                        },
                        Ok(Err(err)) => {
                            if tracked.committed_wl_buffer.as_ref() != Some(&buffer) {
                                buffer.release();
                            }
                            return Err(err).location(loc!());
                        },
                        Err(err) => {
                            if tracked.committed_wl_buffer.as_ref() != Some(&buffer) {
                                buffer.release();
                            }
                            return Err(err).location(loc!());
                        },
                    }
                } else if is_paused
                    || !state.can_start_encode()
                    || state
                        .session_ref()
                        .frame_backpressure
                        .is_deferred(surface_id)
                {
                    let prev_meta = match tracked.state.buffer {
                        Some(BufferAssignment::New(meta)) => Some(meta),
                        _ => None,
                    };
                    let meta_res = compositor_utils::with_buffer_contents(&buffer, |_, spec| {
                        tracked.state.set_buffer(&spec)
                    });
                    let metadata = match meta_res {
                        Ok(Ok(metadata)) => metadata,
                        Ok(Err(err)) => {
                            if tracked.committed_wl_buffer.as_ref() != Some(&buffer) {
                                buffer.release();
                            }
                            state.schedule_or_fire_frame_callbacks(
                                surface.clone(),
                                surface_id,
                                frame_callbacks,
                                frame_ready_at,
                            );
                            return Err(err).location(loc!());
                        },
                        Err(err) => {
                            if tracked.committed_wl_buffer.as_ref() != Some(&buffer) {
                                buffer.release();
                            }
                            state.schedule_or_fire_frame_callbacks(
                                surface.clone(),
                                surface_id,
                                frame_callbacks,
                                frame_ready_at,
                            );
                            return Err(err).location(loc!());
                        },
                    };
                    if prev_meta != Some(metadata) || surface_attributes.damage.is_empty() {
                        tracked.pending_damage.mark_full();
                    } else {
                        let rects = compositor_utils::damage_to_buffer_rects(
                            &surface_attributes.damage,
                            tracked.state.buffer_scale,
                            tracked
                                .state
                                .buffer_transform
                                .unwrap_or(Transform::Normal)
                                .into(),
                            tracked.state.viewport_state.as_ref(),
                            (metadata.width, metadata.height),
                        );
                        tracked.pending_damage.merge(rects);
                    }
                    surface_attributes.damage.clear();
                    tracked.set_committed_wl_buffer(Some(buffer));
                    tracked.has_committed = true;
                    tracked.dirty = true;
                    if !is_paused {
                        state.session_mut().frame_backpressure.defer(surface_id);
                        state.notify_backpressure_defer(Instant::now());
                    }
                    state.hold_frame_callbacks(
                        surface,
                        surface_id,
                        frame_callbacks,
                        frame_ready_at,
                    );
                    return Ok(CommitOutcome {
                        sent: false,
                        unmapped_xdg_surface: false,
                    });
                } else {
                    state.schedule_or_fire_frame_callbacks(
                        surface.clone(),
                        surface_id,
                        frame_callbacks,
                        frame_ready_at,
                    );
                    let outcome = state.encode_and_send_buffer(
                        &buffer,
                        &mut tracked.state,
                        ScanDamage::Raw(&surface_attributes.damage),
                    );
                    match outcome {
                        EncodeBufferOutcome::Sent { metadata, damage } => {
                            surface_attributes.damage.clear();
                            tracked.set_committed_wl_buffer(Some(buffer));
                            damage_to_send = damage;
                            buffer_to_send = Some(BufferAssignment::New(metadata));
                        },
                        EncodeBufferOutcome::SentLocalShm { local_ref, damage } => {
                            surface_attributes.damage.clear();
                            tracked.set_committed_wl_buffer(Some(buffer));
                            damage_to_send = damage;
                            buffer_to_send = Some(BufferAssignment::LocalShm(local_ref));
                        },
                        EncodeBufferOutcome::Unchanged => {
                            surface_attributes.damage.clear();
                            tracked.set_committed_wl_buffer(Some(buffer));
                        },
                        EncodeBufferOutcome::Failed(err) => {
                            if tracked.committed_wl_buffer.as_ref() != Some(&buffer) {
                                buffer.release();
                            }
                            return Err(err).location(loc!());
                        },
                    }
                }
            },
            Some(SmithayBufferAssignment::Removed) => {
                surface_attributes.damage.clear();
                tracked.set_committed_wl_buffer(None);
                tracked.pending_damage = PendingDamage::None;
                tracked.pending_buffer_delta = None;
                tracked.state.buffer = None;
                state.invalidate_surface_shadow(surface_id);
                let released = state.session.as_mut().and_then(|session| {
                    session.clear_pending_pointer_hint(surface_id);
                    session.frame_backpressure.remove_deferred(surface_id);
                    session.take_held_frame_callbacks(surface_id)
                });
                if is_paused {
                    if let Some(held) = released {
                        state.fire_frame_callbacks(&held.surface, held.callbacks);
                    }
                    state.fire_frame_callbacks(surface, frame_callbacks);
                } else {
                    if let Some(held) = released {
                        state.schedule_or_fire_frame_callbacks(
                            held.surface,
                            surface_id,
                            held.callbacks,
                            held.ready_at,
                        );
                    }
                    state.schedule_or_fire_frame_callbacks(
                        surface.clone(),
                        surface_id,
                        frame_callbacks,
                        frame_ready_at,
                    );
                }
                buffer_to_send = Some(BufferAssignment::Removed);
            },
            // Retain `surface_attributes.damage` across bufferless commits (bounded
            // by `cap_surface_damage`) so damage posted before a subsequent
            // same-size `NewBuffer` commit is included in its incremental row-bands.
            None => {
                let defer_bufferless = connected
                    && (state
                        .session_ref()
                        .frame_backpressure
                        .is_deferred(surface_id)
                        || (is_paused && tracked.state.buffer.is_some()));
                if defer_bufferless {
                    if !surface_attributes.damage.is_empty() {
                        if let Some(BufferAssignment::New(metadata)) = tracked.state.buffer {
                            let rects = compositor_utils::damage_to_buffer_rects(
                                &surface_attributes.damage,
                                tracked.state.buffer_scale,
                                tracked
                                    .state
                                    .buffer_transform
                                    .unwrap_or(Transform::Normal)
                                    .into(),
                                tracked.state.viewport_state.as_ref(),
                                (metadata.width, metadata.height),
                            );
                            tracked.pending_damage.merge(rects);
                        } else {
                            tracked.pending_damage.mark_full();
                        }
                        surface_attributes.damage.clear();
                    }
                    tracked.has_committed = true;
                    tracked.dirty = true;
                    state.hold_frame_callbacks(
                        surface,
                        surface_id,
                        frame_callbacks,
                        frame_ready_at,
                    );
                    return Ok(CommitOutcome {
                        sent: false,
                        unmapped_xdg_surface: false,
                    });
                }
                state.schedule_or_fire_frame_callbacks(
                    surface.clone(),
                    surface_id,
                    frame_callbacks,
                    frame_ready_at,
                );
            },
        }
    }

    let unmapped_xdg_surface = had_buffer_before
        && matches!(buffer_to_send, Some(BufferAssignment::Removed))
        && matches!(
            tracked.state.role,
            Some(Role::XdgToplevel(_) | Role::XdgPopup(_))
        );
    tracked.has_committed = true;

    let Some(prev_without_buffer) = prev_without_buffer else {
        if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
            popup_state.grab_serial = None;
        }
        if unmapped_xdg_surface {
            tracked.dirty = true;
        }
        return Ok(CommitOutcome {
            sent: false,
            unmapped_xdg_surface,
        });
    };

    // Skip forwarding an uncommitted roleless surface with no attached buffer
    // and no child subsurfaces (such as an initial empty commit or a trailing
    // `attach(NULL)` + `commit()` after destroying `xdg_toplevel`/`xdg_popup`
    // and before `wl_surface.destroy()`). Local double-buffered state above has
    // already been updated so later reuse of the `wl_surface` with a role or
    // buffer still forwards its complete state.
    if !was_committed
        && tracked.state.role.is_none()
        && !tracked
            .state
            .z_ordered_children
            .iter()
            .any(|child| child.id != surface_id)
        && matches!(buffer_to_send, None | Some(BufferAssignment::Removed))
    {
        tracked.dirty = true;
        return Ok(CommitOutcome {
            sent: false,
            unmapped_xdg_surface,
        });
    }

    let mut surface_state_to_send = tracked.state.clone_without_buffer();
    surface_state_to_send.buffer = buffer_to_send;
    surface_state_to_send.buffer_delta = tracked.pending_buffer_delta.take();
    let icon_dirty = state.session_ref().is_toplevel_icon_dirty(surface_id);
    if let Some(Role::XdgToplevel(toplevel_state)) = &mut surface_state_to_send.role {
        toplevel_state.icon = tracked.pending_icon_update(was_committed, icon_dirty);
        if !was_committed {
            toplevel_state.session_binding = state
                .session_management_state
                .binding_for_wire(surface_id, true);
        }
    }
    if was_committed
        && !was_dirty
        && surface_state_to_send.buffer.is_none()
        && surface_state_to_send == prev_without_buffer
        && !children_dirty
    {
        return Ok(CommitOutcome {
            sent: false,
            unmapped_xdg_surface,
        });
    }

    surface_state_to_send.damage = damage_to_send;

    let client_surface = surface_state_to_send.client_surface();
    let surface = client_surface.surface;
    if matches!(surface_state_to_send.role, Some(Role::XdgToplevel(_))) {
        state.flush_pending_xdg_toplevel_drag_attach(surface);
    }
    state
        .serializer
        .writer()
        .send(SendType::Object(Request::Surface(SurfaceRequest {
            surface: client_surface,
            payload: SurfaceRequestPayload::Commit(surface_state_to_send),
        })));
    {
        let session = state.session_mut();
        session.mark_surface_committed(surface);
        session.clear_toplevel_icon_dirty(surface);
    }
    if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
        popup_state.grab_serial = None;
    }
    // Keep `dirty = true` after an `xdg_shell` unmap (`attach(NULL)`) so the
    // subsequent bufferless remap commit is not deduplicated away.
    tracked.dirty = unmapped_xdg_surface;
    Ok(CommitOutcome {
        sent: true,
        unmapped_xdg_surface,
    })
}

#[instrument(skip_all, level = "debug")]
pub fn commit(surface: &WlSurface, state: &mut WprsServerState) -> Result<()> {
    let surface_order = get_surface_z_order(surface);

    // TODO: https://github.com/Smithay/smithay/issues/538 - move into commit.
    let parent = compositor::get_parent(surface);
    // Smithay resets `SubsurfaceState::sync` to `true` when `wl_subsurface` is
    // destroyed while clearing `parent`; a parentless surface has no ancestor
    // to flush it.
    let sync = parent.is_some() && compositor::is_sync_subsurface(surface);
    let parent_id = parent.as_ref().map(WlSurfaceId::new);
    let surface_id = WlSurfaceId::new(surface);
    let subsurface_location = committed_subsurface_location(surface_id, parent.as_ref());
    // Smithay applies a desync root's effectively-sync descendants before the
    // root: each sync descendant sends its buffer/`Commit` and sets
    // `dirty_sync`, and the desync root drains those marks here to force
    // `Commit(root)` so `wprsc`'s `commit_sync_children` flushes them.
    let drained_dirty = if sync {
        DrainedDirtySync::empty()
    } else if let Some(session) = state.session.as_mut() {
        session.sync_tree.drain_dirty_descendants(surface)
    } else {
        DrainedDirtySync::empty()
    };
    let children_dirty = !drained_dirty.is_empty();

    let was_deferred_before = state
        .session
        .as_ref()
        .is_some_and(|session| session.frame_backpressure.is_deferred(surface_id));
    let res = state
        .insert_surface(surface)
        .location(loc!())
        .and_then(|()| {
            compositor::with_states(surface, |surface_data| {
                commit_impl(
                    surface,
                    surface_data,
                    state,
                    sync,
                    parent_id,
                    subsurface_location,
                    surface_order,
                    children_dirty,
                )
            })
            .location(loc!())
        });
    let outcome = match res {
        Ok(outcome) => outcome,
        Err(err) => {
            // Restore drained descendant marks so an errored parent commit does
            // not leave already-applied sync children unflushed.
            if let Some(session) = state.session.as_mut() {
                session.sync_tree.restore_dirty(drained_dirty);
            }
            return Err(err);
        },
    };
    if let Some(session) = state.session.as_mut() {
        session.sync_tree.record_commit(
            surface,
            surface_id,
            sync,
            outcome.sent,
            state.serializer.other_end_connected(),
            &session.frame_backpressure,
        );
    }
    if outcome.unmapped_xdg_surface {
        state.on_xdg_foreign_child_unmapped(surface_id);
        state.on_xdg_toplevel_drag_surface_unmapped(surface_id);
    }
    state.commit_pointer_constraints(surface_id);
    if was_deferred_before
        && !state
            .session
            .as_ref()
            .is_some_and(|session| session.frame_backpressure.is_deferred(surface_id))
    {
        state.flush_ready_deferred_sync_ancestors();
    }
    state.maybe_emit_initial_sync_complete();
    // When no `wprsc` is connected to supply a host configure, answer the
    // initial (or post-unmap remap) xdg-shell commit directly so applications
    // receive their initial configure instead of blocking indefinitely. Skip
    // the unmap (`attach(NULL)`) commit itself: Smithay resets
    // `initial_configure_sent` in its pre-commit hook on unmap, and the fresh
    // configure belongs on the subsequent bufferless remap commit.
    if !state.is_connected() && !outcome.unmapped_xdg_surface {
        if let Some(toplevel) = state.find_toplevel_surface_for_wl(surface)
            && !toplevel.is_initial_configure_sent()
        {
            state.clear_toplevel_pending_restore_ack(surface_id);
            state.send_detached_toplevel_configure(&toplevel);
        } else if let Some(popup) = state.find_popup_surface_for_wl(surface)
            && !popup.is_initial_configure_sent()
        {
            popup.send_configure().log_and_ignore(loc!());
        }
    }
    Ok(())
}

impl CompositorHandler for WprsServerState {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client.get_data::<ClientState>().unwrap().compositor_state
    }

    fn new_surface(&mut self, surface: &WlSurface) {
        compositor::add_pre_commit_hook::<Self, _>(surface, latch_subsurface_child_positions);
    }

    #[instrument(skip(self), level = "debug")]
    fn commit(&mut self, surface: &WlSurface) {
        commit(surface, self).log_and_ignore(loc!());
    }
}

impl ExtBackgroundEffectHandler for WprsServerState {}

impl FractionalScaleHandler for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn new_fractional_scale(&mut self, surface: WlSurface) {
        let outputs = &self.outputs;
        let session = self.active_session();
        compositor::with_states(&surface, |surface_data| {
            let surface_id = WlSurfaceId::from_surface_data(surface_data);
            let scale = session
                .and_then(|s| s.preferred_fractional_scale(surface_id))
                .and_then(|scale120| fractional_scale_to_f64(scale120.get()))
                .unwrap_or_else(|| {
                    surface_data
                        .data_map
                        .get::<LockedSurfaceState>()
                        .map_or(1.0, |locked| {
                            let tracked = locked.0.lock().unwrap();
                            fallback_fractional_scale(&tracked.state.output_ids, outputs)
                        })
                });
            fractional_scale::with_fractional_scale(surface_data, |fs| {
                fs.set_preferred_scale(scale);
            });
        });
    }
}
