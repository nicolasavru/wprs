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

//! Thin 1:1 `zwp_linux_dmabuf_v1` (v3..=5) and
//! `wp_linux_drm_syncobj_manager_v1` (v1) proxies between the outer Wayland
//! host and inner `Xwayland` clients.
//!
//! Uses raw `wayland-protocols` client/server interfaces with `OwnedFd` /
//! `BorrowedFd` forwarding and zero `unsafe` or DRM/EGL/GBM dependencies, so
//! DMA-BUF bridging compiles cleanly under `--no-default-features` and passes
//! `wl_buffer` objects to the outer compositor with zero CPU copy.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::os::fd::AsFd;
use std::sync::Arc;

use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_buffer_params_v1 as srv_params;
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1 as SrvParams;
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1 as srv_feedback;
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1 as SrvFeedback;
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_v1 as srv_dmabuf;
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1 as SrvDmabuf;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_manager_v1 as srv_sync_mgr;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1 as SrvSyncMgr;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_surface_v1 as srv_sync_surf;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1 as SrvSyncSurf;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_timeline_v1 as srv_sync_tl;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1 as SrvSyncTl;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum as SrvWEnum;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::ObjectId as CompositorObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer as srv_buffer;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as SrvWlBuffer;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum as CliWEnum;
use smithay_client_toolkit::reexports::client::backend::ObjectId as ClientObjectId;
use smithay_client_toolkit::reexports::client::event_created_child;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer as cli_buffer;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer as CliWlBuffer;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1 as cli_params;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1 as CliParams;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1 as cli_feedback;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1 as CliFeedback;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1 as cli_dmabuf;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1 as CliDmabuf;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_manager_v1 as cli_sync_mgr;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1 as CliSyncMgr;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1 as cli_sync_surf;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1 as CliSyncSurf;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_timeline_v1 as cli_sync_tl;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1 as CliSyncTl;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::shell::WaylandSurface;
use x11rb::protocol::xproto::Rectangle as X11Rectangle;

use crate::prelude::*;
use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::input_proxies::can_view_xwayland_client;
use crate::xwayland_xdg_shell::input_proxies::find_global_name;
use crate::xwayland_xdg_shell::shape::is_empty_shape;
use crate::xwayland_xdg_shell::shape::is_trivial_full_rect_shape;

const MAX_DMABUF_PLANES: u32 = 4;
const MAX_CACHED_FORMATS: usize = 256;
const MAX_CACHED_MODIFIERS: usize = 4096;

/// Combines protocol `(point_hi, point_lo)` halves into a 64-bit DRM timeline
/// point value (note that `0` is a valid initial timeline point per spec).
pub(crate) fn hi_lo_to_u64(hi: u32, lo: u32) -> u64 {
    (u64::from(hi) << 32) | u64::from(lo)
}

/// Splits a 64-bit DRM timeline point value into protocol `(point_hi, point_lo)`.
pub(crate) fn u64_to_hi_lo(value: u64) -> (u32, u32) {
    ((value >> 32) as u32, value as u32)
}

/// Validation failure returned by [`validate_dmabuf_add_plane`].
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum DmabufAddError {
    PlaneIdx,
    PlaneSet,
    OutOfBounds,
}

/// Validates a `zwp_linux_buffer_params_v1.add` request and returns the updated
/// plane bitmask.
pub(crate) fn validate_dmabuf_add_plane(
    planes_set: u8,
    plane_idx: u32,
    offset: u32,
    stride: u32,
) -> std::result::Result<u8, DmabufAddError> {
    if plane_idx >= MAX_DMABUF_PLANES {
        return Err(DmabufAddError::PlaneIdx);
    }
    let bit = 1u8 << plane_idx;
    if (planes_set & bit) != 0 {
        return Err(DmabufAddError::PlaneSet);
    }
    if stride == 0 || offset.checked_add(stride).is_none() {
        return Err(DmabufAddError::OutOfBounds);
    }
    Ok(planes_set | bit)
}

/// Validation failure returned by [`validate_dmabuf_create`].
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum DmabufCreateError {
    Incomplete,
    InvalidDimensions,
}

/// Validates a `zwp_linux_buffer_params_v1.create` or `create_immed` request.
pub(crate) fn validate_dmabuf_create(
    planes_set: u8,
    width: i32,
    height: i32,
) -> std::result::Result<(), DmabufCreateError> {
    let count = planes_set.count_ones();
    if count == 0 || planes_set != ((1u8 << count) - 1) {
        return Err(DmabufCreateError::Incomplete);
    }
    if width <= 0 || height <= 0 {
        return Err(DmabufCreateError::InvalidDimensions);
    }
    Ok(())
}

/// Protocol error returned by [`validate_syncobj_commit`].
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum SyncobjCommitError {
    NoBuffer,
    UnsupportedBuffer,
    NoAcquirePoint,
    NoReleasePoint,
    ConflictingPoints,
}

/// Validates double-buffered `wp_linux_drm_syncobj_surface_v1` state on
/// `wl_surface.commit`.
///
/// Returns `Ok(true)` when explicit acquire and release points must accompany
/// the newly attached DMA-BUF, and `Ok(false)` when no explicit sync applies.
pub(crate) fn validate_syncobj_commit(
    has_sync_surface: bool,
    has_new_buffer: bool,
    is_dmabuf_buffer: bool,
    acquire: Option<(u64, u64)>,
    release: Option<(u64, u64)>,
) -> std::result::Result<bool, SyncobjCommitError> {
    if !has_sync_surface {
        return Ok(false);
    }
    if !has_new_buffer {
        if acquire.is_some() || release.is_some() {
            return Err(SyncobjCommitError::NoBuffer);
        }
        return Ok(false);
    }
    if !is_dmabuf_buffer {
        return Err(SyncobjCommitError::UnsupportedBuffer);
    }
    let Some((acq_tl, acq_pt)) = acquire else {
        return Err(SyncobjCommitError::NoAcquirePoint);
    };
    let Some((rel_tl, rel_pt)) = release else {
        return Err(SyncobjCommitError::NoReleasePoint);
    };
    if acq_tl == rel_tl && rel_pt <= acq_pt {
        return Err(SyncobjCommitError::ConflictingPoints);
    }
    Ok(true)
}

/// How to present a proxied DMA-BUF when an X11 `SK::BOUNDING` shape is active.
///
/// Opaque or tiled DMA-BUF file descriptors are never `mmap`ed on the CPU.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum DmabufShapeAction {
    Direct,
    ZeroAlpha,
    DirectLogOnce,
}

/// Classifies the presentation action for a DMA-BUF of `(width, height)` under
/// optional X11 `SK::BOUNDING` rectangles.
pub(crate) fn classify_dmabuf_shape(
    bounding_rects: Option<&[X11Rectangle]>,
    width: i32,
    height: i32,
) -> DmabufShapeAction {
    let Some(rects) = bounding_rects else {
        return DmabufShapeAction::Direct;
    };
    if is_empty_shape(rects) {
        return DmabufShapeAction::ZeroAlpha;
    }
    if is_trivial_full_rect_shape(rects, width, height) {
        return DmabufShapeAction::Direct;
    }
    DmabufShapeAction::DirectLogOnce
}

/// Clamps an outer `zwp_linux_dmabuf_v1` global version to `3..=5` (v6 adds
/// `set_sampling_device` and `sampling` tranche flags not bridged here).
pub(crate) fn clamp_dmabuf_version(version: u32) -> Option<u32> {
    (version >= 3).then(|| version.min(5))
}

fn raw_params_flags(flags: SrvWEnum<srv_params::Flags>) -> u32 {
    match flags {
        SrvWEnum::Value(f) => f.bits(),
        SrvWEnum::Unknown(raw) => raw,
    }
}

fn post_create_error(resource: &SrvParams, err: DmabufCreateError) {
    match err {
        DmabufCreateError::Incomplete => resource.post_error(
            srv_params::Error::Incomplete,
            "DMA-BUF params must provide contiguous planes starting at index 0.",
        ),
        DmabufCreateError::InvalidDimensions => resource.post_error(
            srv_params::Error::InvalidDimensions,
            "DMA-BUF width and height must be positive.",
        ),
    }
}

// ---------------------------------------------------------------------------
// Outer Wayland proxies (zwp_linux_dmabuf_v1 + wp_linux_drm_syncobj_manager_v1)
// ---------------------------------------------------------------------------

/// RAII wrapper around an outer `wl_buffer` created via `zwp_linux_dmabuf_v1`.
#[derive(Debug)]
pub(crate) struct OuterDmabufBuffer(CliWlBuffer);

impl OuterDmabufBuffer {
    pub(crate) fn wl_buffer(&self) -> &CliWlBuffer {
        &self.0
    }
}

impl Drop for OuterDmabufBuffer {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

#[derive(Debug)]
struct OuterBufferParams(CliParams);

impl Drop for OuterBufferParams {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

#[derive(Debug)]
struct OuterDmabufFeedback(CliFeedback);

impl Drop for OuterDmabufFeedback {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Bound outer `zwp_linux_dmabuf_v1` (v3..=5) global.
#[derive(Debug)]
pub(crate) struct OuterDmabufManager {
    global_name: u32,
    manager: CliDmabuf,
}

impl OuterDmabufManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, CliDmabuf::interface().name)?;
        match globals.bind::<CliDmabuf, _, _>(qh, 3..=5, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                debug!("Outer zwp_linux_dmabuf_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<CliDmabuf, _, _>(qh, name, 3..=5, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime zwp_linux_dmabuf_v1: {err}");
                None
            },
        }
    }

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn version(&self) -> u32 {
        self.manager.version()
    }

    fn create_params(&self, qh: &QueueHandle<WprsState>) -> OuterBufferParams {
        OuterBufferParams(self.manager.create_params(qh, ()))
    }

    fn get_default_feedback(&self, qh: &QueueHandle<WprsState>) -> Option<OuterDmabufFeedback> {
        (self.manager.version() >= 4)
            .then(|| OuterDmabufFeedback(self.manager.get_default_feedback(qh, ())))
    }

    fn get_surface_feedback(
        &self,
        surface: &ClientWlSurface,
        qh: &QueueHandle<WprsState>,
    ) -> Option<OuterDmabufFeedback> {
        (self.manager.version() >= 4)
            .then(|| OuterDmabufFeedback(self.manager.get_surface_feedback(surface, qh, ())))
    }
}

impl Drop for OuterDmabufManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterDmabufManager {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == CliDmabuf::interface().name {
            data.on_outer_dmabuf_manager_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == CliDmabuf::interface().name {
            data.on_outer_dmabuf_manager_removed(name);
        }
    }
}

/// RAII wrapper around an outer `wp_linux_drm_syncobj_timeline_v1`.
#[derive(Debug)]
pub(crate) struct OuterSyncobjTimeline(CliSyncTl);

impl Drop for OuterSyncobjTimeline {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// RAII wrapper around an outer `wp_linux_drm_syncobj_surface_v1`, declared
/// ahead of `local_surface` and `role` on `XWaylandSurface`.
#[derive(Debug)]
pub(crate) struct OuterSyncobjSurface(CliSyncSurf);

impl OuterSyncobjSurface {
    pub(crate) fn set_points(&self, points: &StagedSyncobjPoints) {
        let (acq_hi, acq_lo) = u64_to_hi_lo(points.acquire_point);
        let (rel_hi, rel_lo) = u64_to_hi_lo(points.release_point);
        self.0
            .set_acquire_point(&points.acquire_timeline.0, acq_hi, acq_lo);
        self.0
            .set_release_point(&points.release_timeline.0, rel_hi, rel_lo);
    }
}

impl Drop for OuterSyncobjSurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Bound outer `wp_linux_drm_syncobj_manager_v1` (v1) global.
#[derive(Debug)]
pub(crate) struct OuterSyncobjManager {
    global_name: u32,
    manager: CliSyncMgr,
}

impl OuterSyncobjManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsState>) -> Option<Self> {
        let global_name = find_global_name(globals, CliSyncMgr::interface().name)?;
        match globals.bind::<CliSyncMgr, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                debug!("Outer wp_linux_drm_syncobj_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<CliSyncMgr, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime wp_linux_drm_syncobj_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) const fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_surface(
        &self,
        surface: &ClientWlSurface,
        qh: &QueueHandle<WprsState>,
    ) -> OuterSyncobjSurface {
        OuterSyncobjSurface(self.manager.get_surface(surface, qh, ()))
    }

    fn import_timeline(
        &self,
        fd: std::os::fd::BorrowedFd<'_>,
        qh: &QueueHandle<WprsState>,
    ) -> Arc<OuterSyncobjTimeline> {
        Arc::new(OuterSyncobjTimeline(self.manager.import_timeline(
            fd,
            qh,
            (),
        )))
    }
}

impl Drop for OuterSyncobjManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsState> for OuterSyncobjManager {
    fn new_global(
        data: &mut WprsState,
        _conn: &Connection,
        qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == CliSyncMgr::interface().name {
            data.on_outer_syncobj_manager_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsState>,
        name: u32,
        interface: &str,
    ) {
        if interface == CliSyncMgr::interface().name {
            data.on_outer_syncobj_manager_removed(name);
        }
    }
}

// ---------------------------------------------------------------------------
// Surface-attached DMA-BUF & syncobj staging records
// ---------------------------------------------------------------------------

/// Outer timeline points staged in lockstep with a [`StagedDmabuf`] so
/// `import_timeline -> set_*_point -> timeline.destroy -> commit` and
/// pre-configure commits emit valid points on the exact matching outer commit.
#[derive(Debug)]
pub(crate) struct StagedSyncobjPoints {
    pub(crate) acquire_timeline: Arc<OuterSyncobjTimeline>,
    pub(crate) acquire_point: u64,
    pub(crate) release_timeline: Arc<OuterSyncobjTimeline>,
    pub(crate) release_point: u64,
}

/// Proxied DMA-BUF buffer queued on an `XWaylandSurface` until attached on the
/// outer `wl_surface` commit.
#[derive(Debug)]
pub(crate) struct StagedDmabuf {
    pub(crate) id: u64,
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) outer: Arc<OuterDmabufBuffer>,
    pub(crate) inner: SrvWlBuffer,
    pub(crate) sync: Option<StagedSyncobjPoints>,
}

/// Metadata for the currently displayed proxied DMA-BUF on an `XWaylandSurface`.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) struct CurrentDmabuf {
    pub(crate) id: u64,
    pub(crate) width: i32,
    pub(crate) height: i32,
}

/// Outcome of validating a surface's double-buffered syncobj state on commit.
#[derive(Debug)]
pub(crate) enum SyncobjCommitLatch {
    None,
    Ready(StagedSyncobjPoints),
    StaleOuter,
    ProtocolError,
}

// ---------------------------------------------------------------------------
// User data markers & bridge state
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct DmabufGlobalData;

#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct SyncobjGlobalData;

#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct OuterDmabufBufferData;

/// Distinct user data on inner DMA-BUF `wl_buffer` resources so `commit_inner`
/// distinguishes proxied DMA-BUFs from `wl_shm` buffers without `mmap`ing them.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct ProxiedDmabufBufferData {
    pub(crate) id: u64,
    pub(crate) width: i32,
    pub(crate) height: i32,
}

impl ProxiedDmabufBufferData {
    const fn inert() -> Self {
        Self {
            id: 0,
            width: 0,
            height: 0,
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct InnerParamsData {
    handle: u64,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct InnerFeedbackData {
    handle: u64,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct InnerSyncTimelineData {
    handle: u64,
}

#[derive(Debug, Copy, Clone)]
pub(crate) struct InnerSyncSurfaceData {
    handle: u64,
}

#[derive(Debug)]
struct InnerParamsEntry {
    inner: SrvParams,
    outer: Option<OuterBufferParams>,
    planes_set: u8,
    used: bool,
    pending_dims: Option<(i32, i32)>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum FeedbackKind {
    Default,
    Surface(CompositorObjectId),
    DeadSurface,
}

#[derive(Debug)]
struct InnerFeedbackEntry {
    inner: SrvFeedback,
    kind: FeedbackKind,
    outer: Option<OuterDmabufFeedback>,
}

#[derive(Debug)]
struct DmabufBufferEntry {
    inner: SrvWlBuffer,
    outer: Option<Arc<OuterDmabufBuffer>>,
    outer_id: Option<ClientObjectId>,
    in_use_by_outer: bool,
}

/// Tracks proxied `zwp_linux_dmabuf_v1` v3 capability caches, buffer params,
/// feedback objects, and paired inner/outer `wl_buffer` resources.
#[derive(Debug, Default)]
pub(crate) struct DmabufBridge {
    next_id: u64,
    cached_formats: Vec<u32>,
    cached_modifiers: Vec<(u32, u32, u32)>,
    v3_inner_globals: Vec<SrvDmabuf>,
    params_by_handle: HashMap<u64, InnerParamsEntry>,
    outer_params_by_id: HashMap<ClientObjectId, u64>,
    feedback_by_handle: HashMap<u64, InnerFeedbackEntry>,
    outer_feedback_by_id: HashMap<ClientObjectId, u64>,
    buffers: HashMap<u64, DmabufBufferEntry>,
    outer_buffers_by_id: HashMap<ClientObjectId, u64>,
}

impl DmabufBridge {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn allocate_id(&mut self) -> u64 {
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("DmabufBridge handle counter overflowed u64");
        self.next_id
    }

    fn register_buffer(&mut self, id: u64, inner: SrvWlBuffer, outer: Arc<OuterDmabufBuffer>) {
        let outer_id = outer.0.id();
        self.outer_buffers_by_id.insert(outer_id.clone(), id);
        self.buffers.insert(
            id,
            DmabufBufferEntry {
                inner,
                outer: Some(outer),
                outer_id: Some(outer_id),
                in_use_by_outer: false,
            },
        );
    }

    pub(crate) fn lookup_outer_buffer(&self, id: u64) -> Option<Arc<OuterDmabufBuffer>> {
        if id == 0 {
            return None;
        }
        let outer = self.buffers.get(&id)?.outer.as_ref()?;
        outer.0.is_alive().then(|| Arc::clone(outer))
    }

    pub(crate) fn mark_in_use(&mut self, id: u64) {
        if let Some(entry) = self.buffers.get_mut(&id) {
            entry.in_use_by_outer = true;
        }
    }

    fn remove_buffer(&mut self, id: u64) {
        if id == 0 {
            return;
        }
        if let Some(entry) = self.buffers.remove(&id)
            && let Some(outer_id) = entry.outer_id
        {
            let _ = self.outer_buffers_by_id.remove(&outer_id);
        }
    }

    fn remove_params(&mut self, handle: u64) {
        if handle == 0 {
            return;
        }
        if let Some(entry) = self.params_by_handle.remove(&handle)
            && let Some(outer) = entry.outer
        {
            let _ = self.outer_params_by_id.remove(&outer.0.id());
        }
    }

    fn remove_feedback(&mut self, handle: u64) {
        if handle == 0 {
            return;
        }
        if let Some(entry) = self.feedback_by_handle.remove(&handle)
            && let Some(outer) = entry.outer
        {
            let _ = self.outer_feedback_by_id.remove(&outer.0.id());
        }
    }

    /// Drops outer per-surface feedback strictly before its outer `wl_surface`
    /// is destroyed (preserving the inner entry for re-materialization unless
    /// `mark_dead` is set).
    pub(crate) fn drop_outer_feedback_for_surface(
        &mut self,
        surface_id: &CompositorObjectId,
        mark_dead: bool,
    ) {
        for entry in self.feedback_by_handle.values_mut() {
            if matches!(&entry.kind, FeedbackKind::Surface(sid) if sid == surface_id) {
                if let Some(outer) = entry.outer.take() {
                    let _ = self.outer_feedback_by_id.remove(&outer.0.id());
                }
                if mark_dead {
                    entry.kind = FeedbackKind::DeadSurface;
                }
            }
        }
    }

    /// Drops every outer DMA-BUF proxy (params, feedback, buffers) and releases
    /// any inner `wl_buffer` that was still waiting on outer `release` so
    /// `Xwayland` never leaks buffers across disconnect.
    pub(crate) fn clear_all_outer(&mut self) {
        self.cached_formats.clear();
        self.cached_modifiers.clear();
        self.v3_inner_globals.retain(Resource::is_alive);
        self.outer_params_by_id.clear();
        for entry in self.params_by_handle.values_mut() {
            let _ = entry.outer.take();
            if entry.pending_dims.take().is_some() && entry.inner.is_alive() {
                entry.inner.failed();
            }
        }
        self.outer_feedback_by_id.clear();
        for entry in self.feedback_by_handle.values_mut() {
            let _ = entry.outer.take();
        }
        self.outer_buffers_by_id.clear();
        for entry in self.buffers.values_mut() {
            let _ = entry.outer.take();
            let _ = entry.outer_id.take();
            if entry.in_use_by_outer {
                entry.in_use_by_outer = false;
                if entry.inner.is_alive() {
                    entry.inner.release();
                }
            }
        }
    }
}

#[derive(Debug)]
struct PendingSyncPoint {
    timeline_handle: u64,
    outer: Option<Arc<OuterSyncobjTimeline>>,
    point: u64,
}

#[derive(Debug)]
struct InnerSyncSurfaceEntry {
    surface_id: Option<CompositorObjectId>,
    resource: SrvSyncSurf,
    pending_acquire: Option<PendingSyncPoint>,
    pending_release: Option<PendingSyncPoint>,
}

/// Tracks proxied `wp_linux_drm_syncobj_timeline_v1` handles and
/// `wp_linux_drm_syncobj_surface_v1` double-buffered points.
#[derive(Debug, Default)]
pub(crate) struct SyncobjBridge {
    next_id: u64,
    timelines: HashMap<u64, Option<Arc<OuterSyncobjTimeline>>>,
    surfaces_by_handle: HashMap<u64, InnerSyncSurfaceEntry>,
    surfaces_by_id: HashMap<CompositorObjectId, u64>,
}

impl SyncobjBridge {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn allocate_id(&mut self) -> u64 {
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("SyncobjBridge handle counter overflowed u64");
        self.next_id
    }

    pub(crate) fn on_surface_destroyed(&mut self, surface_id: &CompositorObjectId) {
        if let Some(handle) = self.surfaces_by_id.remove(surface_id)
            && let Some(entry) = self.surfaces_by_handle.get_mut(&handle)
        {
            entry.surface_id = None;
            entry.pending_acquire = None;
            entry.pending_release = None;
        }
    }

    fn remove_surface_handle(&mut self, handle: u64) -> Option<CompositorObjectId> {
        if handle == 0 {
            return None;
        }
        let entry = self.surfaces_by_handle.remove(&handle)?;
        if let Some(sid) = &entry.surface_id
            && self.surfaces_by_id.get(sid) == Some(&handle)
        {
            let _ = self.surfaces_by_id.remove(sid);
        }
        entry.surface_id
    }

    /// Latches and clears pending acquire/release points for `surface_id` on
    /// commit, posting the matching `wp_linux_drm_syncobj_surface_v1` error on
    /// invalid combinations.
    pub(crate) fn latch_commit(
        &mut self,
        surface_id: &CompositorObjectId,
        has_new_buffer: bool,
        is_dmabuf_buffer: bool,
    ) -> SyncobjCommitLatch {
        let Some(&handle) = self.surfaces_by_id.get(surface_id) else {
            return SyncobjCommitLatch::None;
        };
        let Some(entry) = self.surfaces_by_handle.get_mut(&handle) else {
            return SyncobjCommitLatch::None;
        };
        let acquire = entry.pending_acquire.take();
        let release = entry.pending_release.take();
        let acq_key = acquire.as_ref().map(|p| (p.timeline_handle, p.point));
        let rel_key = release.as_ref().map(|p| (p.timeline_handle, p.point));
        match validate_syncobj_commit(true, has_new_buffer, is_dmabuf_buffer, acq_key, rel_key) {
            Ok(false) => SyncobjCommitLatch::None,
            Ok(true) => {
                let (Some(acq), Some(rel)) = (acquire, release) else {
                    return SyncobjCommitLatch::None;
                };
                match (acq.outer, rel.outer) {
                    (Some(acquire_timeline), Some(release_timeline))
                        if acquire_timeline.0.is_alive() && release_timeline.0.is_alive() =>
                    {
                        SyncobjCommitLatch::Ready(StagedSyncobjPoints {
                            acquire_timeline,
                            acquire_point: acq.point,
                            release_timeline,
                            release_point: rel.point,
                        })
                    },
                    _ => SyncobjCommitLatch::StaleOuter,
                }
            },
            Err(err) => {
                if entry.resource.is_alive() {
                    match err {
                        SyncobjCommitError::NoBuffer => entry.resource.post_error(
                            srv_sync_surf::Error::NoBuffer,
                            "Syncobj point set without an attached buffer.",
                        ),
                        SyncobjCommitError::UnsupportedBuffer => entry.resource.post_error(
                            srv_sync_surf::Error::UnsupportedBuffer,
                            "Attached buffer does not support explicit synchronization.",
                        ),
                        SyncobjCommitError::NoAcquirePoint => entry.resource.post_error(
                            srv_sync_surf::Error::NoAcquirePoint,
                            "Buffer attached without an explicit acquire timeline point.",
                        ),
                        SyncobjCommitError::NoReleasePoint => entry.resource.post_error(
                            srv_sync_surf::Error::NoReleasePoint,
                            "Buffer attached without an explicit release timeline point.",
                        ),
                        SyncobjCommitError::ConflictingPoints => entry.resource.post_error(
                            srv_sync_surf::Error::ConflictingPoints,
                            "Release point must exceed acquire point on the same timeline.",
                        ),
                    }
                }
                SyncobjCommitLatch::ProtocolError
            },
        }
    }

    pub(crate) fn clear_all_outer(&mut self) {
        for outer in self.timelines.values_mut() {
            *outer = None;
        }
        for entry in self.surfaces_by_handle.values_mut() {
            if let Some(p) = entry.pending_acquire.as_mut() {
                p.outer = None;
            }
            if let Some(p) = entry.pending_release.as_mut() {
                p.outer = None;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// WprsState integration
// ---------------------------------------------------------------------------

impl WprsState {
    pub(crate) fn sync_dynamic_dmabuf_inner_globals(&mut self) {
        let dmabuf_ver = self
            .client_state()
            .and_then(|cs| cs.dmabuf_manager.as_ref())
            .and_then(|m| clamp_dmabuf_version(m.version()));
        let syncobj_ver = self
            .client_state()
            .is_some_and(|cs| cs.syncobj_manager.is_some())
            .then_some(1);
        let dh = self.compositor_state.dh.clone();
        if let Some(id) = self.compositor_state.dmabuf_global.sync::<SrvDmabuf, _>(
            &dh,
            dmabuf_ver,
            DmabufGlobalData,
        ) {
            self.retire_inner_global(id);
        }
        if let Some(id) = self.compositor_state.syncobj_global.sync::<SrvSyncMgr, _>(
            &dh,
            syncobj_ver,
            SyncobjGlobalData,
        ) {
            self.retire_inner_global(id);
        }
    }

    pub(crate) fn materialize_dmabuf_feedback_for_surface(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        let Some(outer) = self.outer.as_ref() else {
            return;
        };
        let Some(manager) = outer.client_state.dmabuf_manager.as_ref() else {
            return;
        };
        let Some(wl_surface) = self
            .surfaces
            .get(surface_id)
            .filter(|s| s.has_client_surface())
            .map(|s| s.wl_surface().clone())
            .filter(Proxy::is_alive)
        else {
            return;
        };
        let qh = &outer.client_state.qh;
        let handles: Vec<u64> = self
            .dmabuf_bridge
            .feedback_by_handle
            .iter()
            .filter_map(|(&h, e)| {
                (e.outer.is_none()
                    && e.inner.is_alive()
                    && matches!(&e.kind, FeedbackKind::Surface(sid) if sid == surface_id))
                .then_some(h)
            })
            .collect();
        for handle in handles {
            if let Some(fb) = manager.get_surface_feedback(&wl_surface, qh) {
                let fb_id = fb.0.id();
                if let Some(entry) = self.dmabuf_bridge.feedback_by_handle.get_mut(&handle) {
                    entry.outer = Some(fb);
                    self.dmabuf_bridge
                        .outer_feedback_by_id
                        .insert(fb_id, handle);
                }
            }
        }
    }

    pub(crate) fn materialize_all_dmabuf_feedback(&mut self) {
        let Some(outer) = self.outer.as_ref() else {
            return;
        };
        let Some(manager) = outer.client_state.dmabuf_manager.as_ref() else {
            return;
        };
        let qh = &outer.client_state.qh;
        let default_handles: Vec<u64> = self
            .dmabuf_bridge
            .feedback_by_handle
            .iter()
            .filter_map(|(&h, e)| {
                (e.outer.is_none() && e.inner.is_alive() && matches!(e.kind, FeedbackKind::Default))
                    .then_some(h)
            })
            .collect();
        for handle in default_handles {
            if let Some(fb) = manager.get_default_feedback(qh) {
                let fb_id = fb.0.id();
                if let Some(entry) = self.dmabuf_bridge.feedback_by_handle.get_mut(&handle) {
                    entry.outer = Some(fb);
                    self.dmabuf_bridge
                        .outer_feedback_by_id
                        .insert(fb_id, handle);
                }
            }
        }
        let surface_ids: Vec<CompositorObjectId> = self.surfaces.keys().cloned().collect();
        for sid in surface_ids {
            self.materialize_dmabuf_feedback_for_surface(&sid);
        }
    }

    pub(crate) fn on_compositor_surface_destroyed_dmabuf(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        self.dmabuf_bridge
            .drop_outer_feedback_for_surface(surface_id, true);
        self.syncobj_bridge.on_surface_destroyed(surface_id);
    }

    pub(crate) fn drop_outer_dmabuf_feedback_for_surface(
        &mut self,
        surface_id: &CompositorObjectId,
    ) {
        self.dmabuf_bridge
            .drop_outer_feedback_for_surface(surface_id, false);
    }

    pub(crate) fn clear_all_outer_dmabuf_and_syncobj(&mut self) {
        for xws in self.surfaces.values_mut() {
            xws.outer_syncobj_surface = None;
            xws.discard_pending_dmabuf();
            xws.current_dmabuf = None;
            xws.dmabuf_force_zero_alpha = false;
        }
        self.syncobj_bridge.clear_all_outer();
        self.dmabuf_bridge.clear_all_outer();
    }

    pub(crate) fn on_outer_dmabuf_manager_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        let Some(cs) = self.client_state_mut() else {
            return;
        };
        if cs.dmabuf_manager.is_some() {
            return;
        }
        let Some(manager) = OuterDmabufManager::bind_runtime(&cs.registry_state, qh, name) else {
            return;
        };
        cs.dmabuf_manager = Some(manager);
        self.sync_dynamic_dmabuf_inner_globals();
        self.materialize_all_dmabuf_feedback();
        if let Some(cs) = self.client_state() {
            let _ = cs.conn.flush();
        }
    }

    pub(crate) fn on_outer_dmabuf_manager_removed(&mut self, name: u32) {
        let matches = self
            .client_state()
            .and_then(|cs| cs.dmabuf_manager.as_ref())
            .is_some_and(|m| m.global_name() == name);
        if !matches {
            return;
        }
        for xws in self.surfaces.values_mut() {
            xws.outer_syncobj_surface = None;
            xws.discard_pending_dmabuf();
            xws.current_dmabuf = None;
            xws.dmabuf_force_zero_alpha = false;
        }
        self.dmabuf_bridge.clear_all_outer();
        if let Some(cs) = self.client_state_mut() {
            cs.dmabuf_manager = None;
            let _ = cs.conn.flush();
        }
        self.sync_dynamic_dmabuf_inner_globals();
    }

    pub(crate) fn on_outer_syncobj_manager_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        let Some(cs) = self.client_state_mut() else {
            return;
        };
        if cs.syncobj_manager.is_some() {
            return;
        }
        let Some(manager) = OuterSyncobjManager::bind_runtime(&cs.registry_state, qh, name) else {
            return;
        };
        cs.syncobj_manager = Some(manager);
        self.sync_dynamic_dmabuf_inner_globals();
        if let Some(cs) = self.client_state() {
            let _ = cs.conn.flush();
        }
    }

    pub(crate) fn on_outer_syncobj_manager_removed(&mut self, name: u32) {
        let matches = self
            .client_state()
            .and_then(|cs| cs.syncobj_manager.as_ref())
            .is_some_and(|m| m.global_name() == name);
        if !matches {
            return;
        }
        for xws in self.surfaces.values_mut() {
            xws.outer_syncobj_surface = None;
            if xws
                .pending_dmabuf
                .as_ref()
                .is_some_and(|staged| staged.sync.is_some())
            {
                xws.discard_pending_dmabuf();
            }
        }
        self.syncobj_bridge.clear_all_outer();
        if let Some(cs) = self.client_state_mut() {
            cs.syncobj_manager = None;
            let _ = cs.conn.flush();
        }
        self.sync_dynamic_dmabuf_inner_globals();
    }
}

// ---------------------------------------------------------------------------
// Outer client Dispatch implementations
// ---------------------------------------------------------------------------

impl ClientDispatch<CliDmabuf, ()> for WprsState {
    fn event(
        state: &mut Self,
        _proxy: &CliDmabuf,
        event: cli_dmabuf::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        state
            .dmabuf_bridge
            .v3_inner_globals
            .retain(Resource::is_alive);
        match event {
            cli_dmabuf::Event::Format { format } => {
                if !state.dmabuf_bridge.cached_formats.contains(&format)
                    && state.dmabuf_bridge.cached_formats.len() < MAX_CACHED_FORMATS
                {
                    state.dmabuf_bridge.cached_formats.push(format);
                    for global in &state.dmabuf_bridge.v3_inner_globals {
                        global.format(format);
                    }
                }
            },
            cli_dmabuf::Event::Modifier {
                format,
                modifier_hi,
                modifier_lo,
            } => {
                let entry = (format, modifier_hi, modifier_lo);
                if !state.dmabuf_bridge.cached_modifiers.contains(&entry)
                    && state.dmabuf_bridge.cached_modifiers.len() < MAX_CACHED_MODIFIERS
                {
                    state.dmabuf_bridge.cached_modifiers.push(entry);
                    for global in &state.dmabuf_bridge.v3_inner_globals {
                        global.modifier(format, modifier_hi, modifier_lo);
                    }
                }
            },
            _ => {},
        }
    }
}

impl ClientDispatch<CliParams, ()> for WprsState {
    event_created_child!(WprsState, CliParams, [
        cli_params::EVT_CREATED_OPCODE => (CliWlBuffer, OuterDmabufBufferData),
    ]);

    fn event(
        state: &mut Self,
        proxy: &CliParams,
        event: cli_params::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(&handle) = state.dmabuf_bridge.outer_params_by_id.get(&proxy.id()) else {
            if let cli_params::Event::Created { buffer } = event {
                buffer.destroy();
            }
            return;
        };
        match event {
            cli_params::Event::Created { buffer } => {
                let Some(entry) = state.dmabuf_bridge.params_by_handle.get_mut(&handle) else {
                    buffer.destroy();
                    return;
                };
                let Some((width, height)) = entry.pending_dims.take() else {
                    buffer.destroy();
                    return;
                };
                if !entry.inner.is_alive() {
                    buffer.destroy();
                    return;
                }
                let inner_params = entry.inner.clone();
                let Some(client) = inner_params.client() else {
                    buffer.destroy();
                    return;
                };
                let buf_id = state.dmabuf_bridge.allocate_id();
                let dh = state.dh.clone();
                let Ok(inner_buf) = client.create_resource::<SrvWlBuffer, _, Self>(
                    &dh,
                    1,
                    ProxiedDmabufBufferData {
                        id: buf_id,
                        width,
                        height,
                    },
                ) else {
                    buffer.destroy();
                    return;
                };
                state.dmabuf_bridge.register_buffer(
                    buf_id,
                    inner_buf.clone(),
                    Arc::new(OuterDmabufBuffer(buffer)),
                );
                inner_params.created(&inner_buf);
            },
            cli_params::Event::Failed => {
                if let Some(entry) = state.dmabuf_bridge.params_by_handle.get_mut(&handle) {
                    let _ = entry.pending_dims.take();
                    if entry.inner.is_alive() {
                        entry.inner.failed();
                    }
                }
            },
            _ => {},
        }
    }
}

impl ClientDispatch<CliFeedback, ()> for WprsState {
    fn event(
        state: &mut Self,
        proxy: &CliFeedback,
        event: cli_feedback::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(&handle) = state.dmabuf_bridge.outer_feedback_by_id.get(&proxy.id()) else {
            return;
        };
        let Some(inner) = state
            .dmabuf_bridge
            .feedback_by_handle
            .get(&handle)
            .filter(|e| e.inner.is_alive())
            .map(|e| e.inner.clone())
        else {
            return;
        };
        match event {
            cli_feedback::Event::Done => inner.done(),
            cli_feedback::Event::FormatTable { fd, size } => inner.format_table(fd.as_fd(), size),
            cli_feedback::Event::MainDevice { device } => inner.main_device(device),
            cli_feedback::Event::TrancheDone => inner.tranche_done(),
            cli_feedback::Event::TrancheTargetDevice { device } => {
                inner.tranche_target_device(device);
            },
            cli_feedback::Event::TrancheFormats { indices } => inner.tranche_formats(indices),
            cli_feedback::Event::TrancheFlags { flags } => {
                let forwarded = match flags {
                    CliWEnum::Value(f) if f.contains(cli_feedback::TrancheFlags::Scanout) => {
                        srv_feedback::TrancheFlags::Scanout
                    },
                    _ => srv_feedback::TrancheFlags::empty(),
                };
                inner.tranche_flags(forwarded);
            },
            _ => {},
        }
    }
}

impl ClientDispatch<CliWlBuffer, OuterDmabufBufferData> for WprsState {
    fn event(
        state: &mut Self,
        proxy: &CliWlBuffer,
        event: cli_buffer::Event,
        _data: &OuterDmabufBufferData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if !matches!(event, cli_buffer::Event::Release) {
            return;
        }
        let Some(&buf_id) = state.dmabuf_bridge.outer_buffers_by_id.get(&proxy.id()) else {
            return;
        };
        if let Some(entry) = state.dmabuf_bridge.buffers.get_mut(&buf_id) {
            entry.in_use_by_outer = false;
            if entry.inner.is_alive() {
                entry.inner.release();
            }
        }
    }
}

impl ClientDispatch<CliSyncMgr, ()> for WprsState {
    fn event(
        _: &mut Self,
        _: &CliSyncMgr,
        _: cli_sync_mgr::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<CliSyncSurf, ()> for WprsState {
    fn event(
        _: &mut Self,
        _: &CliSyncSurf,
        _: cli_sync_surf::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<CliSyncTl, ()> for WprsState {
    fn event(
        _: &mut Self,
        _: &CliSyncTl,
        _: cli_sync_tl::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

// ---------------------------------------------------------------------------
// Inner server GlobalDispatch & Dispatch implementations
// ---------------------------------------------------------------------------

impl GlobalDispatch<SrvDmabuf, DmabufGlobalData> for WprsState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<SrvDmabuf>,
        _global_data: &DmabufGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let bound = data_init.init(resource, DmabufGlobalData);
        // Per linux-dmabuf-v1, `format` and `modifier` are deprecated starting
        // in v4 and must only be emitted to v3 bindings.
        if bound.version() < 4 {
            for &fmt in &state.dmabuf_bridge.cached_formats {
                bound.format(fmt);
            }
            for &(fmt, mod_hi, mod_lo) in &state.dmabuf_bridge.cached_modifiers {
                bound.modifier(fmt, mod_hi, mod_lo);
            }
            state.dmabuf_bridge.v3_inner_globals.push(bound);
        }
    }

    fn can_view(client: Client, _global_data: &DmabufGlobalData) -> bool {
        can_view_xwayland_client(&client)
    }
}

impl Dispatch<SrvDmabuf, DmabufGlobalData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvDmabuf,
        request: srv_dmabuf::Request,
        _data: &DmabufGlobalData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_dmabuf::Request::CreateParams { params_id } => {
                let handle = state.dmabuf_bridge.allocate_id();
                let inner = data_init.init(params_id, InnerParamsData { handle });
                let outer = state.outer.as_ref().and_then(|o| {
                    Some(
                        o.client_state
                            .dmabuf_manager
                            .as_ref()?
                            .create_params(&o.client_state.qh),
                    )
                });
                if let Some(outer_params) = &outer {
                    state
                        .dmabuf_bridge
                        .outer_params_by_id
                        .insert(outer_params.0.id(), handle);
                }
                state.dmabuf_bridge.params_by_handle.insert(
                    handle,
                    InnerParamsEntry {
                        inner,
                        outer,
                        planes_set: 0,
                        used: false,
                        pending_dims: None,
                    },
                );
            },
            srv_dmabuf::Request::GetDefaultFeedback { id } => {
                let handle = state.dmabuf_bridge.allocate_id();
                let inner = data_init.init(id, InnerFeedbackData { handle });
                let outer = state.outer.as_ref().and_then(|o| {
                    o.client_state
                        .dmabuf_manager
                        .as_ref()?
                        .get_default_feedback(&o.client_state.qh)
                });
                if let Some(outer_fb) = &outer {
                    state
                        .dmabuf_bridge
                        .outer_feedback_by_id
                        .insert(outer_fb.0.id(), handle);
                }
                state.dmabuf_bridge.feedback_by_handle.insert(
                    handle,
                    InnerFeedbackEntry {
                        inner,
                        kind: FeedbackKind::Default,
                        outer,
                    },
                );
            },
            srv_dmabuf::Request::GetSurfaceFeedback { id, surface } => {
                let handle = state.dmabuf_bridge.allocate_id();
                let inner = data_init.init(id, InnerFeedbackData { handle });
                let kind = if surface.is_alive() {
                    FeedbackKind::Surface(surface.id())
                } else {
                    FeedbackKind::DeadSurface
                };
                state.dmabuf_bridge.feedback_by_handle.insert(
                    handle,
                    InnerFeedbackEntry {
                        inner,
                        kind: kind.clone(),
                        outer: None,
                    },
                );
                if let FeedbackKind::Surface(sid) = kind {
                    state.materialize_dmabuf_feedback_for_surface(&sid);
                }
            },
            srv_dmabuf::Request::Destroy => {
                state
                    .dmabuf_bridge
                    .v3_inner_globals
                    .retain(Resource::is_alive);
            },
            _ => {},
        }
    }
}

impl Dispatch<SrvParams, InnerParamsData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &SrvParams,
        request: srv_params::Request,
        data: &InnerParamsData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_params::Request::Destroy => {
                state.dmabuf_bridge.remove_params(data.handle);
            },
            srv_params::Request::Add {
                fd,
                plane_idx,
                offset,
                stride,
                modifier_hi,
                modifier_lo,
            } => {
                let Some(entry) = state.dmabuf_bridge.params_by_handle.get_mut(&data.handle) else {
                    return;
                };
                if entry.used {
                    resource.post_error(
                        srv_params::Error::AlreadyUsed,
                        "DMA-BUF params were already used.",
                    );
                    return;
                }
                match validate_dmabuf_add_plane(entry.planes_set, plane_idx, offset, stride) {
                    Ok(mask) => {
                        entry.planes_set = mask;
                        if let Some(outer) = &entry.outer {
                            outer.0.add(
                                fd.as_fd(),
                                plane_idx,
                                offset,
                                stride,
                                modifier_hi,
                                modifier_lo,
                            );
                        }
                    },
                    Err(DmabufAddError::PlaneIdx) => resource.post_error(
                        srv_params::Error::PlaneIdx,
                        "DMA-BUF plane index must be less than 4.",
                    ),
                    Err(DmabufAddError::PlaneSet) => resource.post_error(
                        srv_params::Error::PlaneSet,
                        "DMA-BUF plane index was already set.",
                    ),
                    Err(DmabufAddError::OutOfBounds) => resource.post_error(
                        srv_params::Error::OutOfBounds,
                        "DMA-BUF plane stride must be positive without offset overflow.",
                    ),
                }
            },
            srv_params::Request::Create {
                width,
                height,
                format,
                flags,
            } => {
                let Some(entry) = state.dmabuf_bridge.params_by_handle.get_mut(&data.handle) else {
                    return;
                };
                if entry.used {
                    resource.post_error(
                        srv_params::Error::AlreadyUsed,
                        "DMA-BUF params were already used.",
                    );
                    return;
                }
                entry.used = true;
                if let Err(err) = validate_dmabuf_create(entry.planes_set, width, height) {
                    post_create_error(resource, err);
                    return;
                }
                let Some(cli_flags) = cli_params::Flags::from_bits(raw_params_flags(flags)) else {
                    resource.failed();
                    return;
                };
                if let Some(outer) = &entry.outer {
                    entry.pending_dims = Some((width, height));
                    outer.0.create(width, height, format, cli_flags);
                } else {
                    resource.failed();
                }
            },
            srv_params::Request::CreateImmed {
                buffer_id,
                width,
                height,
                format,
                flags,
            } => {
                let Some(entry) = state.dmabuf_bridge.params_by_handle.get_mut(&data.handle) else {
                    let _ = data_init.init(buffer_id, ProxiedDmabufBufferData::inert());
                    return;
                };
                if entry.used {
                    let _ = data_init.init(buffer_id, ProxiedDmabufBufferData::inert());
                    resource.post_error(
                        srv_params::Error::AlreadyUsed,
                        "DMA-BUF params were already used.",
                    );
                    return;
                }
                entry.used = true;
                if let Err(err) = validate_dmabuf_create(entry.planes_set, width, height) {
                    let _ = data_init.init(buffer_id, ProxiedDmabufBufferData::inert());
                    post_create_error(resource, err);
                    return;
                }
                let Some(cli_flags) = cli_params::Flags::from_bits(raw_params_flags(flags)) else {
                    let _ = data_init.init(buffer_id, ProxiedDmabufBufferData::inert());
                    resource.post_error(
                        srv_params::Error::InvalidWlBuffer,
                        "Unsupported DMA-BUF buffer flags.",
                    );
                    return;
                };
                let outer_params = entry.outer.as_ref().map(|p| p.0.clone());
                let outer_qh = state.outer.as_ref().map(|o| o.client_state.qh.clone());
                if let (Some(outer_params), Some(qh)) = (outer_params, outer_qh) {
                    let buf_id = state.dmabuf_bridge.allocate_id();
                    let inner_buf = data_init.init(
                        buffer_id,
                        ProxiedDmabufBufferData {
                            id: buf_id,
                            width,
                            height,
                        },
                    );
                    let outer_buf = outer_params.create_immed(
                        width,
                        height,
                        format,
                        cli_flags,
                        &qh,
                        OuterDmabufBufferData,
                    );
                    state.dmabuf_bridge.register_buffer(
                        buf_id,
                        inner_buf,
                        Arc::new(OuterDmabufBuffer(outer_buf)),
                    );
                } else {
                    let _ = data_init.init(buffer_id, ProxiedDmabufBufferData::inert());
                    resource.failed();
                }
            },
            _ => {},
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &SrvParams,
        data: &InnerParamsData,
    ) {
        state.dmabuf_bridge.remove_params(data.handle);
    }
}

impl Dispatch<SrvFeedback, InnerFeedbackData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvFeedback,
        request: srv_feedback::Request,
        data: &InnerFeedbackData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_feedback::Request::Destroy) {
            state.dmabuf_bridge.remove_feedback(data.handle);
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &SrvFeedback,
        data: &InnerFeedbackData,
    ) {
        state.dmabuf_bridge.remove_feedback(data.handle);
    }
}

impl Dispatch<SrvWlBuffer, ProxiedDmabufBufferData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvWlBuffer,
        request: srv_buffer::Request,
        data: &ProxiedDmabufBufferData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_buffer::Request::Destroy) {
            state.dmabuf_bridge.remove_buffer(data.id);
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &SrvWlBuffer,
        data: &ProxiedDmabufBufferData,
    ) {
        state.dmabuf_bridge.remove_buffer(data.id);
    }
}

impl GlobalDispatch<SrvSyncMgr, SyncobjGlobalData> for WprsState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<SrvSyncMgr>,
        _global_data: &SyncobjGlobalData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, SyncobjGlobalData);
    }

    fn can_view(client: Client, _global_data: &SyncobjGlobalData) -> bool {
        can_view_xwayland_client(&client)
    }
}

impl Dispatch<SrvSyncMgr, SyncobjGlobalData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        manager: &SrvSyncMgr,
        request: srv_sync_mgr::Request,
        _data: &SyncobjGlobalData,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            srv_sync_mgr::Request::Destroy => {},
            srv_sync_mgr::Request::GetSurface { id, surface } => {
                if !surface.is_alive() {
                    let _ = data_init.init(id, InnerSyncSurfaceData { handle: 0 });
                    return;
                }
                let surface_id = surface.id();
                if state
                    .syncobj_bridge
                    .surfaces_by_id
                    .contains_key(&surface_id)
                {
                    manager.post_error(
                        srv_sync_mgr::Error::SurfaceExists,
                        "The wl_surface already has a syncobj surface associated.",
                    );
                    let _ = data_init.init(id, InnerSyncSurfaceData { handle: 0 });
                    return;
                }
                let handle = state.syncobj_bridge.allocate_id();
                let resource = data_init.init(id, InnerSyncSurfaceData { handle });
                state.syncobj_bridge.surfaces_by_handle.insert(
                    handle,
                    InnerSyncSurfaceEntry {
                        surface_id: Some(surface_id.clone()),
                        resource,
                        pending_acquire: None,
                        pending_release: None,
                    },
                );
                state
                    .syncobj_bridge
                    .surfaces_by_id
                    .insert(surface_id, handle);
            },
            srv_sync_mgr::Request::ImportTimeline { id, fd } => {
                let handle = state.syncobj_bridge.allocate_id();
                let _ = data_init.init(id, InnerSyncTimelineData { handle });
                let outer = state.outer.as_ref().and_then(|o| {
                    Some(
                        o.client_state
                            .syncobj_manager
                            .as_ref()?
                            .import_timeline(fd.as_fd(), &o.client_state.qh),
                    )
                });
                state.syncobj_bridge.timelines.insert(handle, outer);
            },
            _ => {},
        }
    }
}

impl Dispatch<SrvSyncTl, InnerSyncTimelineData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &SrvSyncTl,
        request: srv_sync_tl::Request,
        data: &InnerSyncTimelineData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, srv_sync_tl::Request::Destroy) {
            let _ = state.syncobj_bridge.timelines.remove(&data.handle);
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &SrvSyncTl,
        data: &InnerSyncTimelineData,
    ) {
        let _ = state.syncobj_bridge.timelines.remove(&data.handle);
    }
}

impl Dispatch<SrvSyncSurf, InnerSyncSurfaceData> for WprsState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &SrvSyncSurf,
        request: srv_sync_surf::Request,
        data: &InnerSyncSurfaceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if data.handle == 0 {
            return;
        }
        match request {
            srv_sync_surf::Request::Destroy => {
                if let Some(sid) = state.syncobj_bridge.remove_surface_handle(data.handle)
                    && let Some(xws) = state.surfaces.get_mut(&sid)
                {
                    xws.outer_syncobj_surface = None;
                }
            },
            srv_sync_surf::Request::SetAcquirePoint {
                timeline,
                point_hi,
                point_lo,
            } => {
                let Some(tl_handle) = timeline.data::<InnerSyncTimelineData>().map(|d| d.handle)
                else {
                    return;
                };
                let outer = state
                    .syncobj_bridge
                    .timelines
                    .get(&tl_handle)
                    .and_then(Option::as_ref)
                    .cloned();
                let Some(entry) = state
                    .syncobj_bridge
                    .surfaces_by_handle
                    .get_mut(&data.handle)
                else {
                    return;
                };
                if entry.surface_id.is_none() {
                    resource.post_error(
                        srv_sync_surf::Error::NoSurface,
                        "The wl_surface associated with this syncobj surface was destroyed.",
                    );
                    return;
                }
                entry.pending_acquire = Some(PendingSyncPoint {
                    timeline_handle: tl_handle,
                    outer,
                    point: hi_lo_to_u64(point_hi, point_lo),
                });
            },
            srv_sync_surf::Request::SetReleasePoint {
                timeline,
                point_hi,
                point_lo,
            } => {
                let Some(tl_handle) = timeline.data::<InnerSyncTimelineData>().map(|d| d.handle)
                else {
                    return;
                };
                let outer = state
                    .syncobj_bridge
                    .timelines
                    .get(&tl_handle)
                    .and_then(Option::as_ref)
                    .cloned();
                let Some(entry) = state
                    .syncobj_bridge
                    .surfaces_by_handle
                    .get_mut(&data.handle)
                else {
                    return;
                };
                if entry.surface_id.is_none() {
                    resource.post_error(
                        srv_sync_surf::Error::NoSurface,
                        "The wl_surface associated with this syncobj surface was destroyed.",
                    );
                    return;
                }
                entry.pending_release = Some(PendingSyncPoint {
                    timeline_handle: tl_handle,
                    outer,
                    point: hi_lo_to_u64(point_hi, point_lo),
                });
            },
            _ => {},
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        _resource: &SrvSyncSurf,
        data: &InnerSyncSurfaceData,
    ) {
        if let Some(sid) = state.syncobj_bridge.remove_surface_handle(data.handle)
            && let Some(xws) = state.surfaces.get_mut(&sid)
        {
            xws.outer_syncobj_surface = None;
        }
    }
}

#[cfg(test)]
#[path = "dmabuf_tests.rs"]
mod tests;
