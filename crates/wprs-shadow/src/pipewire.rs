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

//! Runtime-`dlopen` PipeWire video capture client.
//!
//! Runs a `pw_thread_loop` connected to the portal's PipeWire remote socket,
//! binds target streams via `PW_KEY_OBJECT_SERIAL` (when its low 32 bits are
//! not `SPA_ID_INVALID`) rather than the deprecated numeric node ID, drains the
//! stream queue to the latest non-corrupted frame, drops empty-damage
//! identical-`pts` pixel repeats while still forwarding cursor updates,
//! requests variable `0/1` framerate by default (or `--fixed-fps N/1`), never
//! paces on PipeWire `pts`, and stamps every leased DMA-BUF with a monotonic
//! `buffer_generation` incremented on `remove_buffer`.

use std::collections::HashMap;
use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_void;
use std::fs::File;
use std::num::NonZeroU32;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::fd::IntoRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
use std::ptr;
use std::ptr::NonNull;
use std::slice;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use calloop::channel;
use calloop::channel::Channel;
use calloop::channel::Sender;
use tracing::debug;
use tracing::error;
use tracing::info;
use tracing::warn;

use crate::gpu::DRM_FORMAT_MOD_INVALID;
use crate::gpu::DRM_FORMAT_MOD_LINEAR;
use crate::gpu::open_drm_render_node;
use crate::pipewire_abi::PW_DIRECTION_INPUT;
use crate::pipewire_abi::PW_ID_ANY;
use crate::pipewire_abi::PW_STREAM_FLAG_AUTOCONNECT;
use crate::pipewire_abi::PW_STREAM_FLAG_MAP_BUFFERS;
use crate::pipewire_abi::PW_STREAM_STATE_ERROR;
use crate::pipewire_abi::PW_STREAM_STATE_PAUSED;
use crate::pipewire_abi::PW_STREAM_STATE_STREAMING;
use crate::pipewire_abi::PW_STREAM_STATE_UNCONNECTED;
use crate::pipewire_abi::PW_VERSION_CORE_EVENTS;
use crate::pipewire_abi::PW_VERSION_REGISTRY;
use crate::pipewire_abi::PW_VERSION_REGISTRY_EVENTS;
use crate::pipewire_abi::PW_VERSION_STREAM_EVENTS;
use crate::pipewire_abi::PipeWireLib;
use crate::pipewire_abi::PwBuffer;
use crate::pipewire_abi::PwContext;
use crate::pipewire_abi::PwCore;
use crate::pipewire_abi::PwCoreEvents;
use crate::pipewire_abi::PwRegistryEvents;
use crate::pipewire_abi::PwStream;
use crate::pipewire_abi::PwStreamEvents;
use crate::pipewire_abi::PwThreadLoop;
use crate::pipewire_abi::SpaDict;
use crate::pipewire_abi::SpaHook;
use crate::pipewire_abi::SpaPod;
use crate::pipewire_abi::spa_hook_remove;
use crate::portal::PortalStream;
use crate::spa_pod::AlignedPod;
use crate::spa_pod::DamageRect;
use crate::spa_pod::MetaCursor;
use crate::spa_pod::PixelFormat;
use crate::spa_pod::SPA_CHUNK_FLAG_CORRUPTED;
use crate::spa_pod::SPA_DATA_DMA_BUF;
use crate::spa_pod::SPA_DATA_MEM_FD;
use crate::spa_pod::SPA_DATA_MEM_PTR;
use crate::spa_pod::SPA_DATA_SYNC_OBJ;
use crate::spa_pod::SPA_ID_INVALID;
use crate::spa_pod::SPA_META_CURSOR;
use crate::spa_pod::SPA_META_HEADER;
use crate::spa_pod::SPA_META_SYNC_TIMELINE;
use crate::spa_pod::SPA_META_VIDEO_DAMAGE;
use crate::spa_pod::SPA_PARAM_FORMAT;
use crate::spa_pod::SPA_POD_MAX_SIZE;
use crate::spa_pod::VideoFormat;
use crate::spa_pod::build_buffer_and_meta_params;
use crate::spa_pod::build_enum_format_param;
use crate::spa_pod::parse_format_modifiers;
use crate::spa_pod::parse_meta_cursor;
use crate::spa_pod::parse_meta_header;
use crate::spa_pod::parse_meta_sync_timeline;
use crate::spa_pod::parse_meta_video_damage;
use crate::spa_pod::parse_video_format;
use crate::syncobj::BufferGenerationTracker;
use crate::syncobj::BufferLease;
use crate::syncobj::ReleaseDecision;
use crate::syncobj::ReleaseDisposition;
use crate::syncobj::plan_timeline_release;
use crate::syncobj::signal_release_timeline;
use crate::syncobj::wait_acquire_timeline;

#[cfg(test)]
#[path = "pipewire_tests.rs"]
mod tests;

const MAX_DMABUF_PLANES: usize = 4;
const MAX_FRAME_DIM: u32 = 16384;
const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;
const ACQUIRE_WAIT_TIMEOUT: Duration = Duration::from_secs(2);

/// How a PipeWire stream targets a portal-provided node.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StreamTarget {
    /// Preferred: bind via `PW_KEY_TARGET_OBJECT = "<serial>"` and `target_id = PW_ID_ANY`.
    ObjectSerial(u64),
    /// Fallback when `object.serial` is absent or its low 32 bits equal `SPA_ID_INVALID`.
    LegacyNodeId(u32),
}

/// Selects [`StreamTarget::ObjectSerial`] when `object_serial` is present and
/// its low 32 bits are not `SPA_ID_INVALID` (`u32::MAX`); otherwise falls back
/// to `node_id`.
pub const fn select_stream_target(node_id: u32, object_serial: Option<u64>) -> StreamTarget {
    match object_serial {
        Some(serial) if (serial as u32) != SPA_ID_INVALID => StreamTarget::ObjectSerial(serial),
        _ => StreamTarget::LegacyNodeId(node_id),
    }
}

/// Generic `drain_to_latest` helper implementing the queue-draining invariant:
/// keeps the newest non-corrupted item returned by `dequeue`, immediately
/// passing superseded and corrupted items to `requeue`.
pub fn drain_to_latest<T>(
    mut dequeue: impl FnMut() -> Option<T>,
    mut is_corrupted: impl FnMut(&T) -> bool,
    mut requeue: impl FnMut(T),
) -> Option<T> {
    let mut latest: Option<T> = None;
    while let Some(item) = dequeue() {
        if is_corrupted(&item) {
            requeue(item);
            continue;
        }
        if let Some(prev) = latest.replace(item) {
            requeue(prev);
        }
    }
    latest
}

/// Drops empty-damage identical-`pts` pixel repeats without using `pts` for
/// frame pacing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FrameDeduplicator {
    last_pts: Option<i64>,
    last_format_epoch: u64,
}

impl FrameDeduplicator {
    /// Returns `true` when the frame's pixel payload should be skipped as a
    /// duplicate (empty `VideoDamage` metadata present AND `pts` matches the
    /// previous accepted frame under the same `format_epoch`).
    pub fn should_skip(
        &mut self,
        format_epoch: u64,
        pts: Option<i64>,
        has_damage_meta: bool,
        damage_is_empty: bool,
    ) -> bool {
        if format_epoch != self.last_format_epoch {
            self.last_format_epoch = format_epoch;
            self.last_pts = pts;
            return false;
        }
        if has_damage_meta && damage_is_empty && pts.is_some() && pts == self.last_pts {
            return true;
        }
        if pts.is_some() {
            self.last_pts = pts;
        }
        false
    }

    /// Resets deduplication state (for example on stream disconnect or renegotiation).
    pub fn reset(&mut self) {
        self.last_pts = None;
        self.last_format_epoch = self.last_format_epoch.wrapping_add(1);
    }
}

/// Single DMA-BUF plane exported by PipeWire.
#[derive(Debug)]
pub struct DmaBufPlane {
    pub fd: OwnedFd,
    pub offset: u32,
    pub stride: u32,
}

/// PipeWire 1.2+ explicit synchronization timeline pair attached to a DMA-BUF frame.
#[derive(Debug)]
pub struct FrameSyncTimeline {
    pub acquire_fd: OwnedFd,
    pub release_fd: OwnedFd,
    pub acquire_point: u64,
    pub release_point: u64,
}

/// Pixel payload of a captured PipeWire frame.
#[derive(Debug)]
pub enum CapturedFrame {
    /// Copied shared-memory frame (underlying `pw_buffer` was already requeued).
    Shm {
        stream_id: u32,
        format: PixelFormat,
        width: u32,
        height: u32,
        stride: u32,
        pixels: Vec<u8>,
        damage: Vec<DamageRect>,
    },
    /// Zero-copy DMA-BUF frame; caller must call [`PipeWireClient::release_buffer`]
    /// with `lease` when finished (or immediately after flushing an explicit
    /// release point to `wprsd`).
    DmaBuf {
        stream_id: u32,
        lease: BufferLease,
        format: PixelFormat,
        width: u32,
        height: u32,
        modifier: u64,
        capture_device: Option<u64>,
        planes: Vec<DmaBufPlane>,
        damage: Vec<DamageRect>,
        sync_timeline: Option<FrameSyncTimeline>,
    },
}

/// Events emitted from PipeWire's thread loop to the main `calloop` event loop.
#[derive(Debug)]
pub enum PipeWireEvent {
    /// A new video frame is ready for presentation.
    Frame(CapturedFrame),
    /// Cursor metadata updated on `stream_id`.
    Cursor { stream_id: u32, cursor: MetaCursor },
    /// Stream negotiated a new video format.
    FormatChanged { stream_id: u32, format: VideoFormat },
    /// Stream transitioned to `ERROR` or disconnected.
    StreamError { stream_id: u32, message: String },
    /// Stream transitioned to `UNCONNECTED` / was removed.
    StreamClosed { stream_id: u32 },
    /// PipeWire core emitted an error event.
    CoreError { id: u32, res: i32, message: String },
}

/// Configuration for [`PipeWireClient`].
#[derive(Clone, Debug, Default)]
pub struct PipeWireConfig {
    /// Optional fixed framerate override (`None` = variable `0/1`).
    pub fixed_fps: Option<NonZeroU32>,
    /// Candidate DRM modifiers advertised by `wprsd` per fourcc (empty -> SHM only).
    pub dmabuf_modifiers: Vec<u64>,
    /// Whether DMA-BUF negotiation is permitted initially.
    pub allow_dmabuf: bool,
    /// Whether to request `SPA_META_SyncTimeline` on DMA-BUF buffers.
    pub enable_sync_timeline: bool,
}

/// Request returned from the main loop to recycle a leased DMA-BUF.
#[derive(Debug)]
pub struct BufferRelease {
    pub lease: BufferLease,
    pub disposition: ReleaseDisposition,
    pub consumer_fences: Vec<OwnedFd>,
}

struct HeldPwBuffer {
    // Safety invariant: non-null pointer to a live `pw_buffer` dequeued from
    // the owning `PwStream`. Invalidated and removed whenever PipeWire invokes
    // `on_remove_buffer` for this pointer or tears down the stream.
    ptr: NonNull<PwBuffer>,
    release_syncobj_fd: Option<OwnedFd>,
    release_point: u64,
    capture_device: Option<u64>,
}

struct StreamCallbackState {
    lib: Arc<PipeWireLib>,
    stream_id: u32,
    // Safety invariant: set once right after `pw_stream_new` succeeds and cleared
    // before `pw_stream_destroy` returns (always accessed under `pw_thread_loop_lock`).
    stream: *mut PwStream,
    tx: Sender<PipeWireEvent>,
    fixed_fps: Option<NonZeroU32>,
    allow_dmabuf: bool,
    enable_sync_timeline: bool,
    dmabuf_modifiers: Vec<u64>,
    current_format: Option<VideoFormat>,
    format_epoch: u64,
    dedup: FrameDeduplicator,
    tracker: BufferGenerationTracker<HeldPwBuffer>,
    started: bool,
}

struct ManagedStream {
    // Safety invariant: heap-allocated via `Box::into_raw`, unlinked and
    // destroyed under `pw_thread_loop_lock` before reconstructing with
    // `Box::from_raw`. Stored as `NonNull` rather than `Box` so moving
    // `ManagedStream` (e.g. during `HashMap` rehash) never asserts `noalias`
    // uniqueness over pointers held by PipeWire's C listener list.
    state: NonNull<StreamCallbackState>,
    hook: NonNull<SpaHook>,
}

struct CoreCallbackState {
    tx: Sender<PipeWireEvent>,
    // Safety invariant: valid while `PipeWireClient` is alive; only signaled
    // from the thread-loop thread with the thread-loop lock held.
    thread_loop: *mut PwThreadLoop,
    lib: Arc<PipeWireLib>,
    node_serials: HashMap<u32, u64>,
    pending_sync: Option<c_int>,
    sync_done: bool,
}

/// Runtime-loaded PipeWire capture session backed by a `pw_thread_loop`.
pub struct PipeWireClient {
    lib: Arc<PipeWireLib>,
    thread_loop: *mut PwThreadLoop,
    context: *mut PwContext,
    core: *mut PwCore,
    // Safety invariant: heap-allocated via `Box::into_raw`; `core_hook` is
    // unlinked and `core` is disconnected + `thread_loop` stopped before
    // freeing `core_hook` and `core_state` in `Drop`.
    core_hook: NonNull<SpaHook>,
    core_state: NonNull<CoreCallbackState>,
    streams: HashMap<u32, ManagedStream>,
    tx: Sender<PipeWireEvent>,
    config: PipeWireConfig,
    drm_render_node: Option<File>,
}

fn cstr_from_nullable(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY:
    // Caller passes a NUL-terminated C string supplied by PipeWire for the
    // duration of the callback, and we checked `!ptr.is_null()` above.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn dup_fd_cloexec(raw: i64) -> Option<OwnedFd> {
    let raw_fd = RawFd::try_from(raw).ok()?;
    if raw_fd < 0 {
        return None;
    }
    // SAFETY:
    // `raw_fd` comes from a live `spa_data.fd` inside a dequeued `pw_buffer`
    // while holding the PipeWire thread-loop lock, so it remains open for the
    // duration of `try_clone_to_owned` (`F_DUPFD_CLOEXEC`).
    let borrowed = unsafe { BorrowedFd::borrow_raw(raw_fd) };
    borrowed.try_clone_to_owned().ok()
}

fn build_format_params(
    allow_dmabuf: bool,
    modifiers: &[u64],
    fixed_fps: Option<NonZeroU32>,
) -> Vec<AlignedPod> {
    let formats = [
        PixelFormat::Bgra,
        PixelFormat::Bgrx,
        PixelFormat::Rgba,
        PixelFormat::Rgbx,
    ];
    let mut params = Vec::new();
    if allow_dmabuf {
        let mods: Vec<u64> = if modifiers.is_empty() {
            vec![DRM_FORMAT_MOD_LINEAR, DRM_FORMAT_MOD_INVALID]
        } else {
            modifiers.to_vec()
        };
        params.push(build_enum_format_param(&formats, Some(&mods), fixed_fps));
    }
    params.push(build_enum_format_param(&formats, None, fixed_fps));
    params
}

fn pod_ptr_slice(pods: &[AlignedPod]) -> Vec<*const SpaPod> {
    pods.iter()
        .map(|pod| pod.as_words().as_ptr().cast::<SpaPod>())
        .collect()
}

fn update_stream_params(lib: &PipeWireLib, stream: *mut PwStream, pods: &[AlignedPod]) {
    let mut ptrs = pod_ptr_slice(pods);
    let n = u32::try_from(ptrs.len()).expect("param count exceeds u32::MAX");
    // SAFETY:
    // `stream` is a live `pw_stream` accessed under `pw_thread_loop_lock`.
    // Each pointer in `ptrs` points to an 8-byte-aligned `AlignedPod` kept
    // alive by `pods` for the duration of `pw_stream_update_params`.
    let rc = unsafe { (lib.pw_stream_update_params)(stream, ptrs.as_mut_ptr(), n) };
    if rc < 0 {
        warn!(rc, "pw_stream_update_params failed.");
    }
}

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with the thread-loop lock
/// held and `data` pointing to a live `StreamCallbackState`.
unsafe extern "C" fn on_stream_state_changed(
    data: *mut c_void,
    _old: c_int,
    state: c_int,
    error_msg: *const c_char,
) {
    // SAFETY: See function `# Safety` contract.
    let st = unsafe { &mut *data.cast::<StreamCallbackState>() };
    match state {
        PW_STREAM_STATE_STREAMING => {
            st.started = true;
            info!(
                stream_id = st.stream_id,
                "PipeWire stream entered STREAMING."
            );
        },
        PW_STREAM_STATE_PAUSED => {
            debug!(stream_id = st.stream_id, "PipeWire stream entered PAUSED.");
        },
        PW_STREAM_STATE_ERROR => {
            let message = cstr_from_nullable(error_msg);
            error!(stream_id = st.stream_id, %message, "PipeWire stream error.");
            let _ = st.tx.send(PipeWireEvent::StreamError {
                stream_id: st.stream_id,
                message,
            });
        },
        PW_STREAM_STATE_UNCONNECTED if st.started => {
            info!(stream_id = st.stream_id, "PipeWire stream disconnected.");
            let _ = st.tx.send(PipeWireEvent::StreamClosed {
                stream_id: st.stream_id,
            });
        },
        _ => {},
    }
}

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with the thread-loop lock
/// held, `data` pointing to a live `StreamCallbackState`, and `param` either
/// null or pointing to a valid `spa_pod` with `8 + param.size` readable bytes.
unsafe extern "C" fn on_stream_param_changed(data: *mut c_void, id: u32, param: *const SpaPod) {
    if param.is_null() || id != SPA_PARAM_FORMAT {
        return;
    }
    // SAFETY: See function `# Safety` contract.
    let st = unsafe { &mut *data.cast::<StreamCallbackState>() };
    // SAFETY: `param` is non-null and points to an initialized `SpaPod` header.
    let header = unsafe { *param };
    let body_size = header.size as usize;
    if body_size > SPA_POD_MAX_SIZE {
        warn!(
            stream_id = st.stream_id,
            body_size, "Ignoring oversized SPA format POD."
        );
        return;
    }
    let total = 8 + body_size;
    // SAFETY: PipeWire guarantees `8 + param.size` readable bytes at `param`.
    let pod_bytes = unsafe { slice::from_raw_parts(param.cast::<u8>(), total) };

    let parsed = match parse_video_format(pod_bytes) {
        Ok(fmt) => fmt,
        Err(err) => {
            warn!(
                stream_id = st.stream_id,
                "Failed to parse PipeWire format: {err:#}"
            );
            return;
        },
    };
    if parsed.size.width > MAX_FRAME_DIM || parsed.size.height > MAX_FRAME_DIM {
        warn!(
            stream_id = st.stream_id,
            width = parsed.size.width,
            height = parsed.size.height,
            "Ignoring PipeWire format exceeding maximum dimensions.",
        );
        return;
    }

    if parsed.modifier_unfixated {
        // Fixate the modifier to the first intersecting candidate (or SHM fallback).
        let candidates = parse_format_modifiers(pod_bytes).unwrap_or_default();
        let chosen = if st.dmabuf_modifiers.is_empty() {
            candidates
                .iter()
                .copied()
                .find(|m| *m != DRM_FORMAT_MOD_INVALID)
                .or_else(|| candidates.first().copied())
        } else {
            candidates
                .iter()
                .copied()
                .find(|m| *m != DRM_FORMAT_MOD_INVALID && st.dmabuf_modifiers.contains(m))
                .or_else(|| {
                    candidates
                        .iter()
                        .copied()
                        .find(|m| st.dmabuf_modifiers.contains(m))
                })
        };
        let mut params = Vec::new();
        if let Some(mod_val) = chosen {
            params.push(build_enum_format_param(
                &[parsed.format],
                Some(&[mod_val]),
                st.fixed_fps,
            ));
        }
        params.push(build_enum_format_param(
            &[parsed.format],
            None,
            st.fixed_fps,
        ));
        let lib = Arc::clone(&st.lib);
        let stream = st.stream;
        // Release `&mut StreamCallbackState` before invoking PipeWire C FFI so
        // synchronous re-entrant callbacks cannot alias `st`.
        let _ = st;
        if !stream.is_null() {
            update_stream_params(&lib, stream, &params);
        }
        return;
    }

    st.current_format = Some(parsed);
    st.format_epoch = st.format_epoch.wrapping_add(1);
    st.dedup.reset();
    let _ = st.tx.send(PipeWireEvent::FormatChanged {
        stream_id: st.stream_id,
        format: parsed,
    });

    let lib = Arc::clone(&st.lib);
    let stream = st.stream;
    let use_dmabuf = st.allow_dmabuf && parsed.modifier.is_some();
    let enable_sync_timeline = st.enable_sync_timeline;
    let _ = st;
    if !stream.is_null() {
        let params = build_buffer_and_meta_params(use_dmabuf, enable_sync_timeline);
        update_stream_params(&lib, stream, &params);
    }
}

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with the thread-loop lock
/// held and `data` pointing to a live `StreamCallbackState`.
unsafe extern "C" fn on_stream_remove_buffer(data: *mut c_void, buffer: *mut PwBuffer) {
    // SAFETY: See function `# Safety` contract.
    let st = unsafe { &mut *data.cast::<StreamCallbackState>() };
    let removed = st
        .tracker
        .on_remove_buffer(|held| held.ptr.as_ptr() == buffer);
    if !removed.is_empty() {
        debug!(
            stream_id = st.stream_id,
            dropped = removed.len(),
            generation = st.tracker.generation(),
            "Invalidated held PipeWire buffer on remove_buffer.",
        );
    }
}

fn buffer_is_corrupted(buf: NonNull<PwBuffer>) -> bool {
    // SAFETY:
    // `buf` is a freshly dequeued live `pw_buffer` on the PipeWire thread loop.
    let spa_ptr = unsafe { (*buf.as_ptr()).buffer };
    if spa_ptr.is_null() {
        return true;
    }
    // SAFETY: `spa_ptr` is non-null and initialized by PipeWire.
    let spa = unsafe { &*spa_ptr };
    if spa.n_datas == 0 || spa.datas.is_null() {
        return true;
    }
    let n_datas = (spa.n_datas as usize).min(MAX_DMABUF_PLANES + 4);
    // SAFETY: `spa.datas` points to `spa.n_datas` initialized `SpaData` items.
    let datas = unsafe { slice::from_raw_parts(spa.datas, n_datas) };
    for d in datas {
        if d.data_type == SPA_DATA_SYNC_OBJ {
            continue;
        }
        if !d.chunk.is_null() {
            // SAFETY: `d.chunk` is non-null and initialized by PipeWire.
            let chunk = unsafe { &*d.chunk };
            if (chunk.flags & SPA_CHUNK_FLAG_CORRUPTED) != 0 {
                return true;
            }
        }
    }
    if spa.n_metas > 0 && !spa.metas.is_null() {
        // SAFETY: `spa.metas` points to `spa.n_metas` initialized `SpaMeta` items.
        let metas = unsafe { slice::from_raw_parts(spa.metas, spa.n_metas as usize) };
        for meta in metas {
            if meta.meta_type == SPA_META_HEADER && !meta.data.is_null() && meta.size >= 32 {
                // SAFETY: `meta.data` holds at least `meta.size` readable bytes.
                let bytes =
                    unsafe { slice::from_raw_parts(meta.data.cast::<u8>(), meta.size as usize) };
                if parse_meta_header(bytes).is_some_and(crate::spa_pod::MetaHeader::is_corrupted) {
                    return true;
                }
            }
        }
    }
    false
}

fn requeue_buffer(lib: &PipeWireLib, stream: *mut PwStream, buf: NonNull<PwBuffer>) {
    // SAFETY:
    // `stream` and `buf` are live under `pw_thread_loop_lock`, and `buf` was
    // dequeued from `stream` and has not yet been requeued or removed.
    let rc = unsafe { (lib.pw_stream_queue_buffer)(stream, buf.as_ptr()) };
    if rc < 0 {
        warn!(rc, "pw_stream_queue_buffer failed.");
    }
}

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with the thread-loop lock
/// held and `data` pointing to a live `StreamCallbackState`.
unsafe extern "C" fn on_stream_process(data: *mut c_void) {
    let state_ptr = data.cast::<StreamCallbackState>();
    let (stream, lib, stream_id, current_format, allow_dmabuf, tx) = {
        // SAFETY: See function `# Safety` contract.
        let st = unsafe { &*state_ptr };
        if st.stream.is_null() {
            return;
        }
        (
            st.stream,
            Arc::clone(&st.lib),
            st.stream_id,
            st.current_format,
            st.allow_dmabuf,
            st.tx.clone(),
        )
    };

    let Some(latest) = drain_to_latest(
        || {
            // SAFETY: `stream` is live under `pw_thread_loop_lock`.
            let ptr = unsafe { (lib.pw_stream_dequeue_buffer)(stream) };
            NonNull::new(ptr)
        },
        |buf| buffer_is_corrupted(*buf),
        |buf| requeue_buffer(&lib, stream, buf),
    ) else {
        return;
    };

    let Some(format) = current_format else {
        requeue_buffer(&lib, stream, latest);
        return;
    };

    // SAFETY: `latest` is non-null and `buffer_is_corrupted` verified `spa_ptr != null`.
    let spa = unsafe { &*(*latest.as_ptr()).buffer };
    let metas = if spa.n_metas > 0 && !spa.metas.is_null() {
        // SAFETY: `spa.metas` holds `spa.n_metas` initialized `SpaMeta` entries.
        unsafe { slice::from_raw_parts(spa.metas, spa.n_metas as usize) }
    } else {
        &[]
    };

    let mut pts = None;
    let mut has_damage_meta = false;
    let mut damage = Vec::new();
    let mut sync_meta = None;
    for meta in metas {
        if meta.data.is_null() || meta.size == 0 || (meta.size as usize) > SPA_POD_MAX_SIZE {
            continue;
        }
        // SAFETY: `meta.data` holds `meta.size` readable bytes during `process`.
        let bytes = unsafe { slice::from_raw_parts(meta.data.cast::<u8>(), meta.size as usize) };
        match meta.meta_type {
            SPA_META_HEADER => {
                if let Some(hdr) = parse_meta_header(bytes) {
                    pts = Some(hdr.pts);
                }
            },
            SPA_META_VIDEO_DAMAGE => {
                has_damage_meta = true;
                damage = parse_meta_video_damage(bytes);
            },
            SPA_META_CURSOR => {
                if let Some(cursor) = parse_meta_cursor(bytes) {
                    let _ = tx.send(PipeWireEvent::Cursor { stream_id, cursor });
                }
            },
            SPA_META_SYNC_TIMELINE => {
                sync_meta = parse_meta_sync_timeline(bytes);
            },
            _ => {},
        }
    }

    // Cursor updates above were already dispatched; skip empty-damage
    // identical-`pts` pixel repeats.
    let should_skip = {
        // SAFETY: See function `# Safety` contract; no PipeWire FFI occurs inside this block.
        let st = unsafe { &mut *state_ptr };
        st.dedup
            .should_skip(st.format_epoch, pts, has_damage_meta, damage.is_empty())
    };
    if should_skip {
        requeue_buffer(&lib, stream, latest);
        return;
    }

    let n_datas = spa.n_datas as usize;
    // SAFETY: `buffer_is_corrupted` verified `spa.datas` is non-null for `n_datas`.
    let datas = unsafe { slice::from_raw_parts(spa.datas, n_datas) };

    let mut sync_fds = Vec::new();
    let mut dmabuf_indices = Vec::new();
    let mut shm_index = None;
    for (idx, d) in datas.iter().enumerate() {
        match d.data_type {
            SPA_DATA_SYNC_OBJ => {
                if let Some(fd) = dup_fd_cloexec(d.fd) {
                    sync_fds.push(fd);
                }
            },
            SPA_DATA_DMA_BUF => {
                if dmabuf_indices.len() < MAX_DMABUF_PLANES {
                    dmabuf_indices.push(idx);
                }
            },
            SPA_DATA_MEM_PTR | SPA_DATA_MEM_FD if shm_index.is_none() => {
                shm_index = Some(idx);
            },
            _ => {},
        }
    }

    if !dmabuf_indices.is_empty() && allow_dmabuf {
        let mut planes = Vec::with_capacity(dmabuf_indices.len());
        let mut valid = true;
        for idx in dmabuf_indices {
            let d = &datas[idx];
            let Some(fd) = dup_fd_cloexec(d.fd) else {
                valid = false;
                break;
            };
            let (offset, stride) = if !d.chunk.is_null() {
                // SAFETY: `d.chunk` is non-null and initialized by PipeWire.
                let chunk = unsafe { &*d.chunk };
                if chunk.stride <= 0 {
                    valid = false;
                    break;
                }
                (chunk.offset, chunk.stride as u32)
            } else {
                valid = false;
                break;
            };
            planes.push(DmaBufPlane { fd, offset, stride });
        }

        if valid {
            let (sync_timeline, release_syncobj_fd, release_point) = if let Some(meta) = sync_meta
                && sync_fds.len() >= 2
            {
                let mut iter = sync_fds.into_iter();
                let acq_fd = iter.next().expect("len >= 2");
                let rel_fd = iter.next().expect("len >= 2");
                let held_rel_fd = rel_fd.try_clone().ok();
                (
                    Some(FrameSyncTimeline {
                        acquire_fd: acq_fd,
                        release_fd: rel_fd,
                        acquire_point: meta.acquire_point,
                        release_point: meta.release_point,
                    }),
                    held_rel_fd,
                    meta.release_point,
                )
            } else {
                (None, None, 0)
            };

            let lease = {
                // SAFETY: See function `# Safety` contract; no PipeWire FFI inside block.
                let st = unsafe { &mut *state_ptr };
                st.tracker.hold(
                    stream_id,
                    HeldPwBuffer {
                        ptr: latest,
                        release_syncobj_fd,
                        release_point,
                        capture_device: format.device_id,
                    },
                )
            };
            let modifier = format.modifier.unwrap_or(DRM_FORMAT_MOD_INVALID);
            if tx
                .send(PipeWireEvent::Frame(CapturedFrame::DmaBuf {
                    stream_id,
                    lease,
                    format: format.format,
                    width: format.size.width,
                    height: format.size.height,
                    modifier,
                    capture_device: format.device_id,
                    planes,
                    damage,
                    sync_timeline,
                }))
                .is_err()
            {
                let decision = {
                    // SAFETY: See function `# Safety` contract; no PipeWire FFI inside block.
                    let st = unsafe { &mut *state_ptr };
                    st.tracker.release(lease)
                };
                if let ReleaseDecision::Release(held) = decision {
                    requeue_buffer(&lib, stream, held.ptr);
                }
            }
            return;
        }
        requeue_buffer(&lib, stream, latest);
        return;
    }

    if let Some(idx) = shm_index {
        let d = &datas[idx];
        if !d.data.is_null() && !d.chunk.is_null() && d.maxsize > 0 {
            // SAFETY: `d.chunk` is non-null and initialized by PipeWire.
            let chunk = unsafe { &*d.chunk };
            let maxsize = d.maxsize as usize;
            let offset = (chunk.offset as usize) % maxsize;
            let avail = (chunk.size as usize).min(maxsize - offset);
            let stride = u32::try_from(chunk.stride).ok();
            let min_stride = format
                .size
                .width
                .checked_mul(format.format.bytes_per_pixel());
            let required =
                stride.and_then(|s| (s as usize).checked_mul(format.size.height as usize));
            if let (Some(stride), Some(min_stride), Some(required)) = (stride, min_stride, required)
                && stride >= min_stride
                && required <= avail
                && required <= MAX_FRAME_BYTES
            {
                // SAFETY:
                // PipeWire grants exclusive read access to the mapped buffer
                // while dequeued (`PW_STREAM_FLAG_MAP_BUFFERS`). We checked
                // `offset + required <= maxsize`, so all `required` bytes lie
                // inside the mapping.
                let pixels = unsafe {
                    slice::from_raw_parts(d.data.cast::<u8>().add(offset), required).to_vec()
                };
                requeue_buffer(&lib, stream, latest);
                let _ = tx.send(PipeWireEvent::Frame(CapturedFrame::Shm {
                    stream_id,
                    format: format.format,
                    width: format.size.width,
                    height: format.size.height,
                    stride,
                    pixels,
                    damage,
                }));
                return;
            }
        }
    }

    requeue_buffer(&lib, stream, latest);
}

static STREAM_EVENTS: PwStreamEvents = PwStreamEvents {
    version: PW_VERSION_STREAM_EVENTS,
    destroy: None,
    state_changed: Some(on_stream_state_changed),
    control_info: None,
    io_changed: None,
    param_changed: Some(on_stream_param_changed),
    add_buffer: None,
    remove_buffer: Some(on_stream_remove_buffer),
    process: Some(on_stream_process),
    drained: None,
    command: None,
    trigger_done: None,
};

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with the thread-loop lock
/// held and `data` pointing to a live `CoreCallbackState`.
unsafe extern "C" fn on_core_done(data: *mut c_void, _id: u32, seq: c_int) {
    let signal_target = {
        // SAFETY: See function `# Safety` contract.
        let st = unsafe { &mut *data.cast::<CoreCallbackState>() };
        if st.pending_sync == Some(seq) {
            st.sync_done = true;
            Some((Arc::clone(&st.lib), st.thread_loop))
        } else {
            None
        }
    };
    if let Some((lib, thread_loop)) = signal_target {
        // SAFETY: `thread_loop` is live and locked during callbacks.
        unsafe {
            (lib.pw_thread_loop_signal)(thread_loop, false);
        }
    }
}

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with the thread-loop lock
/// held and `data` pointing to a live `CoreCallbackState`.
unsafe extern "C" fn on_core_error(
    data: *mut c_void,
    id: u32,
    _seq: c_int,
    res: c_int,
    message: *const c_char,
) {
    let msg = cstr_from_nullable(message);
    warn!(id, res, message = %msg, "PipeWire core error.");
    let signal_target = {
        // SAFETY: See function `# Safety` contract.
        let st = unsafe { &mut *data.cast::<CoreCallbackState>() };
        let _ = st.tx.send(PipeWireEvent::CoreError {
            id,
            res,
            message: msg,
        });
        if st.pending_sync.is_some() {
            st.sync_done = true;
            Some((Arc::clone(&st.lib), st.thread_loop))
        } else {
            None
        }
    };
    if let Some((lib, thread_loop)) = signal_target {
        // SAFETY: `thread_loop` is live and locked during callbacks.
        unsafe {
            (lib.pw_thread_loop_signal)(thread_loop, false);
        }
    }
}

static CORE_EVENTS: PwCoreEvents = PwCoreEvents {
    version: PW_VERSION_CORE_EVENTS,
    info: None,
    done: Some(on_core_done),
    ping: None,
    error: Some(on_core_error),
    remove_id: None,
    bound_id: None,
    add_mem: None,
    remove_mem: None,
    bound_props: None,
};

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with the thread-loop lock
/// held and `data` pointing to a live `CoreCallbackState`.
unsafe extern "C" fn on_registry_global(
    data: *mut c_void,
    id: u32,
    _permissions: u32,
    _iface_type: *const c_char,
    _version: u32,
    props: *const SpaDict,
) {
    if props.is_null() {
        return;
    }
    // SAFETY: See function `# Safety` contract.
    let st = unsafe { &mut *data.cast::<CoreCallbackState>() };
    // SAFETY: `props` is non-null and initialized by PipeWire.
    let dict = unsafe { &*props };
    if dict.n_items == 0 || dict.items.is_null() {
        return;
    }
    // SAFETY: `dict.items` holds `dict.n_items` valid `SpaDictItem` entries.
    let items = unsafe { slice::from_raw_parts(dict.items, dict.n_items as usize) };
    for item in items {
        if item.key.is_null() || item.value.is_null() {
            continue;
        }
        // SAFETY: PipeWire dict keys and values are NUL-terminated C strings.
        let key = unsafe { CStr::from_ptr(item.key) };
        if key == c"object.serial" {
            // SAFETY: See above.
            let val = unsafe { CStr::from_ptr(item.value) };
            if let Ok(text) = val.to_str()
                && let Ok(serial) = text.parse::<u64>()
            {
                st.node_serials.insert(id, serial);
            }
            break;
        }
    }
}

static REGISTRY_EVENTS: PwRegistryEvents = PwRegistryEvents {
    version: PW_VERSION_REGISTRY_EVENTS,
    global: Some(on_registry_global),
    global_remove: None,
};

fn update_buffer_timeline_flags(buf: NonNull<PwBuffer>, updated_flags: u32) {
    // SAFETY: `buf` is a live held `pw_buffer` accessed under `pw_thread_loop_lock`.
    let spa_ptr = unsafe { (*buf.as_ptr()).buffer };
    if spa_ptr.is_null() {
        return;
    }
    // SAFETY: `spa_ptr` is non-null and initialized by PipeWire.
    let spa = unsafe { &*spa_ptr };
    if spa.n_metas == 0 || spa.metas.is_null() {
        return;
    }
    // SAFETY: `spa.metas` holds `spa.n_metas` initialized `SpaMeta` entries.
    let metas = unsafe { slice::from_raw_parts(spa.metas, spa.n_metas as usize) };
    for meta in metas {
        if meta.meta_type == SPA_META_SYNC_TIMELINE && !meta.data.is_null() && meta.size >= 4 {
            // SAFETY:
            // The first 4 bytes of `struct spa_meta_sync_timeline` are
            // `uint32_t flags`. The buffer is currently dequeued and exclusively
            // owned by us under `pw_thread_loop_lock`.
            unsafe {
                ptr::write_unaligned(meta.data.cast::<u32>(), updated_flags);
            }
            break;
        }
    }
}

fn read_buffer_timeline_flags(buf: NonNull<PwBuffer>) -> Option<u32> {
    // SAFETY: `buf` is a live held `pw_buffer` accessed under `pw_thread_loop_lock`.
    let spa_ptr = unsafe { (*buf.as_ptr()).buffer };
    if spa_ptr.is_null() {
        return None;
    }
    // SAFETY: `spa_ptr` is non-null and initialized by PipeWire.
    let spa = unsafe { &*spa_ptr };
    if spa.n_metas == 0 || spa.metas.is_null() {
        return None;
    }
    // SAFETY: `spa.metas` holds `spa.n_metas` initialized `SpaMeta` entries.
    let metas = unsafe { slice::from_raw_parts(spa.metas, spa.n_metas as usize) };
    for meta in metas {
        if meta.meta_type == SPA_META_SYNC_TIMELINE && !meta.data.is_null() && meta.size >= 4 {
            // SAFETY: First 4 bytes are `uint32_t flags` inside the live metadata buffer.
            return Some(unsafe { ptr::read_unaligned(meta.data.cast::<u32>()) });
        }
    }
    None
}

impl PipeWireClient {
    /// Connects to the PipeWire remote descriptor `pipewire_fd` and returns the
    /// client alongside a `calloop` [`Channel`] of [`PipeWireEvent`]s.
    pub fn connect(
        pipewire_fd: OwnedFd,
        config: PipeWireConfig,
    ) -> Result<(Self, Channel<PipeWireEvent>)> {
        let lib = PipeWireLib::load()?;
        let (tx, rx) = channel::channel();

        // SAFETY:
        // `c"wprs-shadow-pw"` is a valid static NUL-terminated string, and
        // `props` is allowed to be null per `pw_thread_loop_new`.
        let thread_loop =
            unsafe { (lib.pw_thread_loop_new)(c"wprs-shadow-pw".as_ptr(), ptr::null()) };
        if thread_loop.is_null() {
            bail!("pw_thread_loop_new returned null.");
        }

        // SAFETY: `thread_loop` is non-null and was just created above.
        let pw_loop = unsafe { (lib.pw_thread_loop_get_loop)(thread_loop) };
        // SAFETY: `pw_loop` is owned by `thread_loop`, which outlives `context`.
        let context = unsafe { (lib.pw_context_new)(pw_loop, ptr::null_mut(), 0) };
        if context.is_null() {
            // SAFETY: `thread_loop` is live and not started.
            unsafe { (lib.pw_thread_loop_destroy)(thread_loop) };
            bail!("pw_context_new returned null.");
        }

        // `pw_context_connect_fd` takes ownership of `raw_fd` and closes it on
        // both disconnect and error (per `<pipewire/core.h>`).
        let raw_fd = pipewire_fd.into_raw_fd();
        // SAFETY: `context` is live and `raw_fd` is a valid owned socket fd.
        let core = unsafe { (lib.pw_context_connect_fd)(context, raw_fd, ptr::null_mut(), 0) };
        if core.is_null() {
            // SAFETY: Destroy in reverse creation order; `raw_fd` was already closed by PipeWire.
            unsafe {
                (lib.pw_context_destroy)(context);
                (lib.pw_thread_loop_destroy)(thread_loop);
            }
            bail!("pw_context_connect_fd failed to connect to portal PipeWire remote.");
        }

        let core_state = NonNull::from(Box::leak(Box::new(CoreCallbackState {
            tx: tx.clone(),
            thread_loop,
            lib: Arc::clone(&lib),
            node_serials: HashMap::new(),
            pending_sync: None,
            sync_done: false,
        })));
        let core_hook = NonNull::from(Box::leak(Box::new(SpaHook::zeroed())));

        // SAFETY:
        // The thread loop has not started yet, so we hold exclusive access.
        // `core_hook` and `core_state` are heap-allocated raw pointers stored
        // as `NonNull` (no `Box` `noalias` invalidation on move) and freed in
        // `Drop` only after `core_hook` is unlinked, `core` is disconnected,
        // and `thread_loop` is stopped.
        unsafe {
            (lib.pw_core_add_listener)(
                core,
                core_hook.as_ptr(),
                &raw const CORE_EVENTS,
                core_state.as_ptr().cast::<c_void>(),
            );
        }

        // SAFETY: `thread_loop` is initialized and not yet started.
        let rc = unsafe { (lib.pw_thread_loop_start)(thread_loop) };
        if rc < 0 {
            // SAFETY: Thread did not start; unlink hook, free PipeWire objects,
            // then reclaim `core_hook` and `core_state`.
            unsafe {
                spa_hook_remove(core_hook.as_ptr());
                (lib.pw_core_disconnect)(core);
                (lib.pw_context_destroy)(context);
                (lib.pw_thread_loop_destroy)(thread_loop);
                drop(Box::from_raw(core_hook.as_ptr()));
                drop(Box::from_raw(core_state.as_ptr()));
            }
            bail!("pw_thread_loop_start failed with error {rc}.");
        }

        let mut client = Self {
            lib,
            thread_loop,
            context,
            core,
            core_hook,
            core_state,
            streams: HashMap::new(),
            tx,
            config,
            drm_render_node: None,
        };
        client.populate_node_serials();
        Ok((client, rx))
    }

    /// Performs a bounded one-shot registry roundtrip to discover
    /// `object.serial` for PipeWire nodes that the portal only identified by
    /// numeric `node_id`.
    fn populate_node_serials(&mut self) {
        const REGISTRY_SYNC_TIMEOUT_SECS: c_int = 2;
        // SAFETY: `self.thread_loop` is live and not currently locked by this thread.
        unsafe {
            (self.lib.pw_thread_loop_lock)(self.thread_loop);
        }
        // SAFETY: `self.core` is live under `pw_thread_loop_lock`.
        let registry =
            unsafe { (self.lib.pw_core_get_registry)(self.core, PW_VERSION_REGISTRY, 0) };
        if !registry.is_null() {
            let mut reg_hook = SpaHook::zeroed();
            // SAFETY:
            // `registry` is live and `reg_hook` is unlinked below before leaving
            // this scope. `self.core_state` is accessed strictly through raw
            // pointers while holding `pw_thread_loop_lock` (never holding a
            // `&mut` reference across `pw_thread_loop_timed_wait`).
            unsafe {
                (self.lib.pw_registry_add_listener)(
                    registry,
                    &raw mut reg_hook,
                    &raw const REGISTRY_EVENTS,
                    self.core_state.as_ptr().cast::<c_void>(),
                );
                (*self.core_state.as_ptr()).sync_done = false;
                let seq = (self.lib.pw_core_sync)(self.core, PW_ID_ANY, 0);
                (*self.core_state.as_ptr()).pending_sync = Some(seq);
                while !(*self.core_state.as_ptr()).sync_done {
                    let wait_rc = (self.lib.pw_thread_loop_timed_wait)(
                        self.thread_loop,
                        REGISTRY_SYNC_TIMEOUT_SECS,
                    );
                    if wait_rc != 0 {
                        warn!(
                            rc = wait_rc,
                            "Timed out waiting for PipeWire registry sync; continuing with available serials.",
                        );
                        break;
                    }
                }
                (*self.core_state.as_ptr()).pending_sync = None;
                spa_hook_remove(&raw mut reg_hook);
                (self.lib.pw_registry_destroy)(registry);
            }
        }
        // SAFETY: Balances `pw_thread_loop_lock` above.
        unsafe {
            (self.lib.pw_thread_loop_unlock)(self.thread_loop);
        }
    }

    /// Adds and connects a capture stream for `portal_stream`.
    pub fn add_stream(&mut self, portal_stream: &PortalStream) -> Result<()> {
        let stream_id = portal_stream.node_id;
        if self.streams.contains_key(&stream_id) {
            return Ok(());
        }

        // SAFETY: `self.thread_loop` is live.
        unsafe {
            (self.lib.pw_thread_loop_lock)(self.thread_loop);
        }
        let res = self.add_stream_locked(portal_stream);
        // SAFETY: Balances `pw_thread_loop_lock` above.
        unsafe {
            (self.lib.pw_thread_loop_unlock)(self.thread_loop);
        }
        res
    }

    fn add_stream_locked(&mut self, portal_stream: &PortalStream) -> Result<()> {
        let stream_id = portal_stream.node_id;
        // SAFETY: `pw_thread_loop_lock` is held, giving exclusive access to `core_state`.
        let registry_serial = unsafe {
            (*self.core_state.as_ptr())
                .node_serials
                .get(&stream_id)
                .copied()
        };
        let serial = portal_stream.object_serial.or(registry_serial);
        let target = select_stream_target(stream_id, serial);

        // SAFETY: Non-variadic `pw_properties_new_string` accepts a valid C string.
        let props = unsafe { (self.lib.pw_properties_new_string)(c"".as_ptr()) };
        if props.is_null() {
            bail!("pw_properties_new_string returned null.");
        }
        // SAFETY: `props` is live and each key/value is a valid NUL-terminated C string.
        unsafe {
            (self.lib.pw_properties_set)(props, c"media.type".as_ptr(), c"Video".as_ptr());
            (self.lib.pw_properties_set)(props, c"media.category".as_ptr(), c"Capture".as_ptr());
            (self.lib.pw_properties_set)(props, c"media.role".as_ptr(), c"Screen".as_ptr());
        }

        let target_id = match target {
            StreamTarget::ObjectSerial(serial_val) => {
                let serial_c = CString::new(serial_val.to_string()).expect("digits have no NUL");
                // SAFETY: `props` is live and both C strings are NUL-terminated.
                unsafe {
                    (self.lib.pw_properties_set)(
                        props,
                        c"target.object".as_ptr(),
                        serial_c.as_ptr(),
                    );
                }
                debug!(
                    stream_id,
                    serial = serial_val,
                    "Binding PipeWire stream by object.serial."
                );
                PW_ID_ANY
            },
            StreamTarget::LegacyNodeId(node_id) => {
                debug!(
                    stream_id,
                    node_id, "Binding PipeWire stream by legacy node ID."
                );
                node_id
            },
        };

        let name = CString::new(format!("wprs-shadow-{stream_id}")).expect("digits have no NUL");
        // `pw_stream_new` takes ownership of `props` even on failure.
        // SAFETY: `self.core` is live under `pw_thread_loop_lock`; `props` transfers to PipeWire.
        let stream = unsafe { (self.lib.pw_stream_new)(self.core, name.as_ptr(), props) };
        if stream.is_null() {
            bail!("pw_stream_new failed for stream {stream_id}.");
        }

        let state = NonNull::from(Box::leak(Box::new(StreamCallbackState {
            lib: Arc::clone(&self.lib),
            stream_id,
            stream,
            tx: self.tx.clone(),
            fixed_fps: self.config.fixed_fps,
            allow_dmabuf: self.config.allow_dmabuf,
            enable_sync_timeline: self.config.enable_sync_timeline,
            dmabuf_modifiers: self.config.dmabuf_modifiers.clone(),
            current_format: None,
            format_epoch: 0,
            dedup: FrameDeduplicator::default(),
            tracker: BufferGenerationTracker::new(),
            started: false,
        })));
        let hook = NonNull::from(Box::leak(Box::new(SpaHook::zeroed())));

        // SAFETY:
        // `stream` is live under `pw_thread_loop_lock`. `hook` and `state` are
        // heap-allocated raw pointers stored as `NonNull` inside `self.streams`
        // until `hook` is unlinked and `stream` is destroyed under lock.
        unsafe {
            (self.lib.pw_stream_add_listener)(
                stream,
                hook.as_ptr(),
                &raw const STREAM_EVENTS,
                state.as_ptr().cast::<c_void>(),
            );
        }

        let format_pods = build_format_params(
            self.config.allow_dmabuf,
            &self.config.dmabuf_modifiers,
            self.config.fixed_fps,
        );
        let mut ptrs = pod_ptr_slice(&format_pods);
        let n_params = u32::try_from(ptrs.len()).expect("param count exceeds u32::MAX");
        let flags = PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS;
        // SAFETY:
        // `stream` is live under `pw_thread_loop_lock`; `ptrs` references
        // 8-byte-aligned `format_pods` kept alive for the call duration.
        let rc = unsafe {
            (self.lib.pw_stream_connect)(
                stream,
                PW_DIRECTION_INPUT,
                target_id,
                flags,
                ptrs.as_mut_ptr(),
                n_params,
            )
        };
        if rc < 0 {
            // SAFETY: Unlink hook and destroy stream under lock before reclaiming allocations.
            unsafe {
                spa_hook_remove(hook.as_ptr());
                (self.lib.pw_stream_destroy)(stream);
                drop(Box::from_raw(hook.as_ptr()));
                drop(Box::from_raw(state.as_ptr()));
            }
            bail!("pw_stream_connect failed for stream {stream_id} with error {rc}.");
        }

        self.streams
            .insert(stream_id, ManagedStream { state, hook });
        Ok(())
    }

    /// Forces `stream_id` to renegotiate to SHM-only (for example after a
    /// hybrid-GPU tiled DMA-BUF rejection).
    pub fn fallback_stream_to_shm(&mut self, stream_id: u32) {
        // SAFETY: `self.thread_loop` is live.
        unsafe {
            (self.lib.pw_thread_loop_lock)(self.thread_loop);
        }
        let target = self.streams.get(&stream_id).and_then(|managed| {
            // SAFETY: `pw_thread_loop_lock` is held, giving exclusive access to `managed.state`.
            let st = unsafe { &mut *managed.state.as_ptr() };
            if st.allow_dmabuf {
                st.allow_dmabuf = false;
                Some((st.stream, st.fixed_fps))
            } else {
                None
            }
        });
        if let Some((stream_ptr, fixed_fps)) = target {
            if !stream_ptr.is_null() {
                let pods = build_format_params(false, &[], fixed_fps);
                update_stream_params(&self.lib, stream_ptr, &pods);
            }
            info!(
                stream_id,
                "Requested PipeWire stream fallback to SHM buffers."
            );
        }
        // SAFETY: Balances lock above.
        unsafe {
            (self.lib.pw_thread_loop_unlock)(self.thread_loop);
        }
    }

    /// Waits on an explicit-sync acquire timeline point when `wprsd` does not
    /// advertise `wp_linux_drm_syncobj_manager_v1`.
    pub fn wait_acquire(
        &mut self,
        capture_device: Option<u64>,
        acquire_fd: BorrowedFd<'_>,
        acquire_point: u64,
    ) -> Result<()> {
        let drm_file = ensure_drm_render_node(&mut self.drm_render_node, capture_device)?;
        wait_acquire_timeline(
            drm_file.as_fd(),
            acquire_fd,
            acquire_point,
            ACQUIRE_WAIT_TIMEOUT,
        )
        .context("Failed waiting for PipeWire explicit-sync acquire point.")
    }

    /// Returns a leased DMA-BUF back to PipeWire if its `buffer_generation` is
    /// still current, updating `SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE` and
    /// signaling/transferring any release syncobj timeline point as planned.
    pub fn release_buffer(&mut self, release: BufferRelease) {
        let Some(managed) = self.streams.get(&release.lease.stream_id) else {
            return;
        };
        let state_ptr = managed.state;
        // SAFETY: `self.thread_loop` is live.
        unsafe {
            (self.lib.pw_thread_loop_lock)(self.thread_loop);
        }
        let (decision, stream_ptr) = {
            // SAFETY: `pw_thread_loop_lock` is held, giving exclusive access to `state_ptr`.
            let st = unsafe { &mut *state_ptr.as_ptr() };
            (st.tracker.release(release.lease), st.stream)
        };
        match decision {
            ReleaseDecision::Release(held) => {
                if let Some(flags) = read_buffer_timeline_flags(held.ptr) {
                    let plan = plan_timeline_release(flags, release.disposition);
                    let mut final_flags = flags;
                    if plan.signal_release_point {
                        if let Some(rel_fd) = held.release_syncobj_fd.as_ref() {
                            match ensure_drm_render_node(
                                &mut self.drm_render_node,
                                held.capture_device,
                            ) {
                                Ok(drm_file) => {
                                    match signal_release_timeline(
                                        drm_file.as_fd(),
                                        rel_fd.as_fd(),
                                        held.release_point,
                                        release.consumer_fences,
                                    ) {
                                        Ok(()) => {
                                            final_flags = plan.updated_flags;
                                        },
                                        Err(err) => {
                                            warn!(
                                                stream_id = release.lease.stream_id,
                                                "Failed to signal release syncobj timeline point: {err}.",
                                            );
                                        },
                                    }
                                },
                                Err(err) => {
                                    warn!(
                                        stream_id = release.lease.stream_id,
                                        "Failed to open DRM render node to signal release point: {err:#}",
                                    );
                                },
                            }
                        }
                    } else if plan.updated_flags != flags {
                        final_flags = plan.updated_flags;
                    }
                    if final_flags != flags {
                        update_buffer_timeline_flags(held.ptr, final_flags);
                    }
                }
                if !stream_ptr.is_null() {
                    requeue_buffer(&self.lib, stream_ptr, held.ptr);
                }
            },
            ReleaseDecision::StaleGeneration => {
                debug!(
                    stream_id = release.lease.stream_id,
                    generation = release.lease.generation,
                    "Ignoring stale deferred PipeWire buffer release after remove_buffer.",
                );
            },
            ReleaseDecision::NotHeld => {},
        }
        // SAFETY: Balances lock above.
        unsafe {
            (self.lib.pw_thread_loop_unlock)(self.thread_loop);
        }
    }

    /// Removes and destroys a single capture stream.
    pub fn remove_stream(&mut self, stream_id: u32) {
        // SAFETY: `self.thread_loop` is live.
        unsafe {
            (self.lib.pw_thread_loop_lock)(self.thread_loop);
        }
        if let Some(managed) = self.streams.remove(&stream_id) {
            // SAFETY: Unlink hook and destroy stream under `pw_thread_loop_lock`
            // before reclaiming the heap allocations for `hook` and `state`.
            unsafe {
                let st = &mut *managed.state.as_ptr();
                st.tracker.clear();
                let stream_ptr = st.stream;
                st.stream = ptr::null_mut();
                spa_hook_remove(managed.hook.as_ptr());
                if !stream_ptr.is_null() {
                    (self.lib.pw_stream_disconnect)(stream_ptr);
                    (self.lib.pw_stream_destroy)(stream_ptr);
                }
                drop(Box::from_raw(managed.hook.as_ptr()));
                drop(Box::from_raw(managed.state.as_ptr()));
            }
        }
        // SAFETY: Balances lock above.
        unsafe {
            (self.lib.pw_thread_loop_unlock)(self.thread_loop);
        }
    }
}

fn ensure_drm_render_node(slot: &mut Option<File>, preferred_dev: Option<u64>) -> Result<&File> {
    if slot.is_none() {
        let file = open_drm_render_node(preferred_dev)
            .context("Failed to open a DRM render node for PipeWire syncobj ioctls.")?;
        *slot = Some(file);
    }
    Ok(slot.as_ref().expect("just initialized"))
}

impl Drop for PipeWireClient {
    fn drop(&mut self) {
        // Destroy all streams and disconnect core while holding the loop lock,
        // then stop the thread loop unlocked (per `<pipewire/thread-loop.h>`),
        // and only afterwards reclaim heap-allocated callback states and hooks.
        let mut retired_streams = Vec::new();
        // SAFETY: `self.thread_loop` is live and unlocked at `Drop` entry.
        unsafe {
            (self.lib.pw_thread_loop_lock)(self.thread_loop);
            for (_, managed) in self.streams.drain() {
                let st = &mut *managed.state.as_ptr();
                st.tracker.clear();
                let stream_ptr = st.stream;
                st.stream = ptr::null_mut();
                spa_hook_remove(managed.hook.as_ptr());
                if !stream_ptr.is_null() {
                    (self.lib.pw_stream_disconnect)(stream_ptr);
                    (self.lib.pw_stream_destroy)(stream_ptr);
                }
                retired_streams.push(managed);
            }
            spa_hook_remove(self.core_hook.as_ptr());
            (self.lib.pw_core_disconnect)(self.core);
            (self.lib.pw_thread_loop_unlock)(self.thread_loop);
            (self.lib.pw_thread_loop_stop)(self.thread_loop);
            (self.lib.pw_context_destroy)(self.context);
            (self.lib.pw_thread_loop_destroy)(self.thread_loop);
            for managed in retired_streams {
                drop(Box::from_raw(managed.hook.as_ptr()));
                drop(Box::from_raw(managed.state.as_ptr()));
            }
            drop(Box::from_raw(self.core_hook.as_ptr()));
            drop(Box::from_raw(self.core_state.as_ptr()));
        }
    }
}
