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

//! Client-side zero-copy same-kernel `dmabuf` and explicit DRM syncobj
//! passthrough (`zwp_linux_dmabuf_v1` + `wp_linux_drm_syncobj_v1`).

use std::collections::HashMap;
use std::collections::HashSet;
#[cfg(target_os = "linux")]
use std::os::fd::AsFd;
use std::os::fd::OwnedFd;
use std::sync::Arc;

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
use smithay_client_toolkit::dmabuf::DmabufFeedback;
use smithay_client_toolkit::dmabuf::DmabufFormat;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::Backend;
use smithay_client_toolkit::reexports::client::backend::ObjectData;
use smithay_client_toolkit::reexports::client::backend::ObjectId;
use smithay_client_toolkit::reexports::client::backend::protocol::Message;
use smithay_client_toolkit::reexports::client::backend::protocol::same_interface;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
#[cfg(target_os = "linux")]
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1::TrancheFlags as ClientTrancheFlags;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1;
#[cfg(target_os = "linux")]
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
#[cfg(target_os = "linux")]
use wprs_protocol::local_fd::DRM_FORMAT_MOD_LINEAR;
#[cfg(target_os = "linux")]
use wprs_protocol::local_fd::LocalDmabufBufferHeader;
#[cfg(target_os = "linux")]
use wprs_protocol::local_fd::MAX_LOCAL_DMABUF_BUFFERS;
#[cfg(target_os = "linux")]
use wprs_protocol::local_fd::MAX_LOCAL_DMABUF_TIMELINES;
#[cfg(target_os = "linux")]
use wprs_protocol::local_fd::validate_dmabuf_plane_fd;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::SerializerWriter;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland::LocalDmabufFormat;
use wprs_protocol::serialization::wayland::LocalDmabufHostCaps;
use wprs_protocol::serialization::wayland::LocalDmabufSurfaceFeedback;
use wprs_protocol::serialization::wayland::LocalDmabufTranche;
use wprs_protocol::serialization::wayland::MAX_LOCAL_DMABUF_FORMATS;
use wprs_protocol::serialization::wayland::MAX_LOCAL_DMABUF_TRANCHES;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::client::WprsClientState;

fn dev_t_to_u64(dev: nix::libc::dev_t) -> u64 {
    #[cfg(target_os = "linux")]
    {
        dev
    }
    #[cfg(not(target_os = "linux"))]
    {
        u64::try_from(dev).unwrap_or(0)
    }
}

fn collect_dmabuf_feedback_tranches(
    feedback: &DmabufFeedback,
) -> (Option<u64>, Vec<LocalDmabufTranche>, Vec<LocalDmabufFormat>) {
    let table = feedback.format_table();
    let raw_dev = dev_t_to_u64(feedback.main_device());
    let main_device = (raw_dev != 0).then_some(raw_dev);
    let mut tranches = Vec::new();
    let mut formats = Vec::new();
    let mut seen_union = HashSet::new();
    let mut remaining_tranche_formats = MAX_LOCAL_DMABUF_FORMATS;

    for tranche in feedback.tranches().iter().take(MAX_LOCAL_DMABUF_TRANCHES) {
        if remaining_tranche_formats == 0 {
            break;
        }
        let scanout = matches!(
            tranche.flags,
            WEnum::Value(flags) if flags.contains(ClientTrancheFlags::Scanout)
        );
        let tranche_dev = dev_t_to_u64(tranche.device);
        let target_device = if tranche_dev != 0 {
            tranche_dev
        } else {
            raw_dev
        };
        let mut tranche_formats = Vec::new();
        let mut seen_in_tranche = HashSet::new();
        for &idx in &tranche.formats {
            if remaining_tranche_formats == 0 {
                break;
            }
            let Some(entry) = table.get(usize::from(idx)) else {
                continue;
            };
            let wire = LocalDmabufFormat {
                fourcc: entry.format,
                modifier: entry.modifier,
            };
            if wire.fourcc != 0 && seen_in_tranche.insert(wire) {
                tranche_formats.push(wire);
                remaining_tranche_formats -= 1;
                if formats.len() < MAX_LOCAL_DMABUF_FORMATS && seen_union.insert(wire) {
                    formats.push(wire);
                }
            }
        }
        if !tranche_formats.is_empty() {
            tranches.push(LocalDmabufTranche {
                target_device,
                scanout,
                formats: tranche_formats,
            });
        }
    }

    if formats.is_empty() {
        for entry in table {
            if formats.len() >= MAX_LOCAL_DMABUF_FORMATS {
                break;
            }
            let wire = LocalDmabufFormat {
                fourcc: entry.format,
                modifier: entry.modifier,
            };
            if wire.fourcc != 0 && seen_union.insert(wire) {
                formats.push(wire);
            }
        }
    }

    (main_device, tranches, formats)
}

/// Collects deduplicated, capped [`LocalDmabufHostCaps`] from a host
/// `zwp_linux_dmabuf_feedback_v1` update (v4/v5) preserving per-tranche
/// `target_device`, `SCANOUT` flags, and preference order.
pub fn host_caps_from_dmabuf_feedback(
    feedback: &DmabufFeedback,
    supports_explicit_sync: bool,
) -> LocalDmabufHostCaps {
    let (main_device, tranches, formats) = collect_dmabuf_feedback_tranches(feedback);
    LocalDmabufHostCaps {
        main_device,
        formats,
        tranches,
        supports_explicit_sync,
    }
}

/// Collects a per-surface [`LocalDmabufSurfaceFeedback`] update from a host
/// surface's `zwp_linux_dmabuf_feedback_v1` callback.
pub fn surface_feedback_from_dmabuf_feedback(
    surface_id: WlSurfaceId,
    feedback: &DmabufFeedback,
) -> LocalDmabufSurfaceFeedback {
    let (main_device, tranches, _) = collect_dmabuf_feedback_tranches(feedback);
    LocalDmabufSurfaceFeedback {
        surface_id,
        main_device,
        tranches,
    }
}

/// Collects deduplicated, capped [`LocalDmabufHostCaps`] from `(fourcc, modifier)`
/// format pairs.
pub(crate) fn host_caps_from_format_pairs(
    pairs: impl IntoIterator<Item = (u32, u64)>,
    supports_explicit_sync: bool,
) -> LocalDmabufHostCaps {
    let mut formats = Vec::new();
    let mut seen = HashSet::new();
    for (fourcc, modifier) in pairs {
        if formats.len() >= MAX_LOCAL_DMABUF_FORMATS {
            break;
        }
        let wire = LocalDmabufFormat { fourcc, modifier };
        if wire.fourcc != 0 && seen.insert(wire) {
            formats.push(wire);
        }
    }
    LocalDmabufHostCaps {
        main_device: None,
        formats,
        tranches: Vec::new(),
        supports_explicit_sync,
    }
}

/// Collects deduplicated, capped [`LocalDmabufHostCaps`] from host
/// `zwp_linux_dmabuf_v1` v3 `modifier` events.
pub fn host_caps_from_v3_modifiers(
    modifiers: &[DmabufFormat],
    supports_explicit_sync: bool,
) -> LocalDmabufHostCaps {
    host_caps_from_format_pairs(
        modifiers.iter().map(|entry| (entry.format, entry.modifier)),
        supports_explicit_sync,
    )
}

/// Lock-free `ObjectData` attached to each cached host `dmabuf` `wl_buffer`
/// imported via `zwp_linux_buffer_params_v1.create_immed`.
///
/// Mirrors [`crate::local_shm::LocalShmBufferData`]'s deadlock-free invariant:
/// `ObjectData::event` and `Drop` never acquire any mutex or call back into
/// `wayland-backend`. Unlike one-shot `LocalShmBufferData`, cached `dmabuf`
/// swapchain buffers stay alive across frames and are destroyed explicitly by
/// [`HostDmabufBuffer::drop`] on `Request::LocalDmabufDestroyBuffer`, LRU
/// eviction, disconnect, or shutdown.
#[derive(Debug)]
pub(crate) struct LocalDmabufBufferData {
    local_buf_id: u64,
    pending_commit_tx: Sender<(u64, bool)>,
    pending_commit_rx: Receiver<(u64, bool)>,
    writer: SerializerWriter<Event>,
}

impl LocalDmabufBufferData {
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn new(local_buf_id: u64, writer: SerializerWriter<Event>) -> Self {
        let (pending_commit_tx, pending_commit_rx) = crossbeam_channel::unbounded();
        Self {
            local_buf_id,
            pending_commit_tx,
            pending_commit_rx,
            writer,
        }
    }

    /// Records that `commit_seq` was attached to a host `wl_surface` so the
    /// matching `wl_buffer.release` event relays it back to `wprsd`.
    ///
    /// `release_sync_abandoned` is `true` when the original commit carried an
    /// explicit syncobj release point that could not be forwarded to the host
    /// compositor (for example, after dynamic host syncobj removal or dead
    /// timeline), instructing `wprsd` to signal the release point once the host
    /// releases the buffer.
    pub(crate) fn record_commit(&self, commit_seq: u64, release_sync_abandoned: bool) {
        let _ = self
            .pending_commit_tx
            .send((commit_seq, release_sync_abandoned));
    }

    /// Handles a host `wl_buffer.release` event by popping the oldest queued
    /// `(commit_seq, release_sync_abandoned)` and relaying
    /// [`Event::LocalDmabufBufferReleased`].
    pub(crate) fn handle_release(&self) {
        if let Ok((commit_seq, release_sync_abandoned)) = self.pending_commit_rx.try_recv() {
            self.send_released(commit_seq, release_sync_abandoned);
        } else {
            debug!(
                local_buf_id = self.local_buf_id,
                "Ignoring unexpected wl_buffer.release on uncommitted LocalDmabuf buffer.",
            );
        }
    }

    /// Directly emits [`Event::LocalDmabufBufferReleased`] for a commit that
    /// was superseded or dropped before ever being attached to a host surface.
    pub(crate) fn send_released(&self, commit_seq: u64, release_sync_abandoned: bool) {
        self.writer
            .send(SendType::Object(Event::LocalDmabufBufferReleased {
                local_buf_id: self.local_buf_id,
                commit_seq,
                release_sync_abandoned,
            }));
    }
}

impl ObjectData for LocalDmabufBufferData {
    fn event(
        self: Arc<Self>,
        _handle: &Backend,
        msg: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData>> {
        assert!(
            same_interface(msg.sender_id.interface(), wl_buffer::WlBuffer::interface()),
            "LocalDmabufBufferData received event for non-wl_buffer interface.",
        );
        assert_eq!(msg.opcode, 0, "Unexpected wl_buffer event opcode.");
        self.handle_release();
        None
    }

    fn destroyed(&self, _: ObjectId) {}
}

/// Owned host `wl_buffer` created via `zwp_linux_buffer_params_v1.create_immed`
/// and cached in [`LocalDmabufClientState`] for zero-copy frame reuse.
#[derive(Debug)]
pub(crate) struct HostDmabufBuffer {
    buffer: wl_buffer::WlBuffer,
    data: Arc<LocalDmabufBufferData>,
}

impl HostDmabufBuffer {
    pub(crate) fn wl_buffer(&self) -> &wl_buffer::WlBuffer {
        &self.buffer
    }

    pub(crate) fn data(&self) -> &Arc<LocalDmabufBufferData> {
        &self.data
    }
}

impl Drop for HostDmabufBuffer {
    fn drop(&mut self) {
        self.buffer.destroy();
    }
}

/// Marker user data for the direct `zwp_linux_dmabuf_v1` global handle used to
/// construct `zwp_linux_buffer_params_v1` with custom lock-free
/// [`LocalDmabufBufferData`] `ObjectData`.
// TODO: Use `smithay_client_toolkit::dmabuf::DmabufParams` directly once SCTK
// exposes custom `ObjectData` for `create_immed` `wl_buffer` release callbacks.
#[cfg(target_os = "linux")]
#[derive(Debug, Copy, Clone)]
pub(crate) struct HostDmabufParamsFactoryData;

/// Marker user data for `zwp_linux_buffer_params_v1` created by
/// [`HostDmabufParamsFactory`].
#[cfg(target_os = "linux")]
#[derive(Debug, Copy, Clone)]
pub(crate) enum HostDmabufParamsData {
    Local {
        local_buf_id: u64,
    },
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    HwVideo,
}

/// RAII wrapper around a bound host `zwp_linux_dmabuf_v1` proxy used to create
/// `zwp_linux_buffer_params_v1` objects for `create_immed` with custom
/// lock-free [`LocalDmabufBufferData`].
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub(crate) struct HostDmabufParamsFactory(ZwpLinuxDmabufV1);

#[cfg(target_os = "linux")]
impl HostDmabufParamsFactory {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        globals
            .bind::<ZwpLinuxDmabufV1, _, _>(qh, 3..=5, HostDmabufParamsFactoryData)
            .ok()
            .map(Self)
    }

    pub(crate) fn create_params(
        &self,
        local_buf_id: u64,
        qh: &QueueHandle<WprsClientState>,
    ) -> zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1 {
        self.0
            .create_params(qh, HostDmabufParamsData::Local { local_buf_id })
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    pub(crate) fn create_hw_video_params(
        &self,
        qh: &QueueHandle<WprsClientState>,
    ) -> zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1 {
        self.0.create_params(qh, HostDmabufParamsData::HwVideo)
    }
}

#[cfg(target_os = "linux")]
impl Drop for HostDmabufParamsFactory {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// RAII wrapper around the host `zwp_linux_dmabuf_feedback_v1` default feedback
/// proxy so `destroy()` runs strictly before `WaylandGlobals` / registry drop.
#[derive(Debug)]
pub(crate) struct HostDmabufDefaultFeedback(ZwpLinuxDmabufFeedbackV1);

impl HostDmabufDefaultFeedback {
    pub(crate) fn new(feedback: ZwpLinuxDmabufFeedbackV1) -> Self {
        Self(feedback)
    }

    pub(crate) fn proxy(&self) -> &ZwpLinuxDmabufFeedbackV1 {
        &self.0
    }
}

impl Drop for HostDmabufDefaultFeedback {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// RAII wrapper around a per-surface host `zwp_linux_dmabuf_feedback_v1` proxy
/// that sends `destroy()` strictly before the associated `wl_surface.destroy()`.
#[derive(Debug)]
pub(crate) struct HostDmabufSurfaceFeedback(ZwpLinuxDmabufFeedbackV1);

impl HostDmabufSurfaceFeedback {
    pub(crate) fn new(feedback: ZwpLinuxDmabufFeedbackV1) -> Self {
        Self(feedback)
    }

    pub(crate) fn proxy(&self) -> &ZwpLinuxDmabufFeedbackV1 {
        &self.0
    }
}

impl Drop for HostDmabufSurfaceFeedback {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Marker `wl_callback` user data used when binding a v3 `zwp_linux_dmabuf_v1`
/// host global so `wprsc` waits for all initial `modifier` events to arrive
/// before advertising [`LocalDmabufHostCaps`] to `wprsd`.
#[derive(Debug, Copy, Clone)]
pub(crate) struct DmabufV3SyncData;

/// RAII wrapper around a host `wp_linux_drm_syncobj_surface_v1` proxy that
/// sends `destroy` on drop.
///
/// Must always be dropped strictly before the associated `wl_surface` is
/// destroyed and strictly before [`HostSyncobjManager`] is dropped.
#[derive(Debug)]
pub(crate) struct HostSyncobjSurface(WpLinuxDrmSyncobjSurfaceV1);

impl HostSyncobjSurface {
    pub(crate) fn set_acquire_point(&self, timeline: &WpLinuxDrmSyncobjTimelineV1, point: u64) {
        self.0
            .set_acquire_point(timeline, (point >> 32) as u32, point as u32);
    }

    pub(crate) fn set_release_point(&self, timeline: &WpLinuxDrmSyncobjTimelineV1, point: u64) {
        self.0
            .set_release_point(timeline, (point >> 32) as u32, point as u32);
    }
}

impl Drop for HostSyncobjSurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// RAII wrapper around a host `wp_linux_drm_syncobj_timeline_v1` proxy that
/// sends `destroy` on drop.
#[derive(Debug)]
pub(crate) struct HostSyncobjTimeline(WpLinuxDrmSyncobjTimelineV1);

impl HostSyncobjTimeline {
    pub(crate) fn proxy(&self) -> &WpLinuxDrmSyncobjTimelineV1 {
        &self.0
    }
}

impl Drop for HostSyncobjTimeline {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Bound host `wp_linux_drm_syncobj_manager_v1` (v1) global with RAII
/// `destroy()` on drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostSyncobjManager {
    global_name: u32,
    manager: WpLinuxDrmSyncobjManagerV1,
}

impl HostSyncobjManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == WpLinuxDrmSyncobjManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            debug!("wp_linux_drm_syncobj_manager_v1 is not available on host compositor.");
            return None;
        };
        match globals.bind::<WpLinuxDrmSyncobjManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("Failed to bind host wp_linux_drm_syncobj_manager_v1: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<WpLinuxDrmSyncobjManagerV1, _, _>(qh, name, 1..=1, ()) {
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

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_surface(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostSyncobjSurface {
        HostSyncobjSurface(self.manager.get_surface(surface, qh, ()))
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn import_timeline(
        &self,
        fd: &OwnedFd,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostSyncobjTimeline {
        HostSyncobjTimeline(self.manager.import_timeline(fd.as_fd(), qh, ()))
    }
}

impl Drop for HostSyncobjManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostSyncobjManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == WpLinuxDrmSyncobjManagerV1::interface().name {
            data.on_syncobj_manager_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == WpLinuxDrmSyncobjManagerV1::interface().name {
            data.on_syncobj_manager_global_removed(name);
        }
    }
}

/// Pending zero-copy `dmabuf` attachment staged on a `RemoteSurface` until
/// `draw_buffer_impl` commits it to the host `wl_surface`.
///
/// Ownership of `wl_buffer.destroy()` stays strictly in
/// [`LocalDmabufClientState`]. If a staged dirty commit is dropped or
/// overwritten before ever being attached to the host `wl_surface`, `Drop`
/// immediately emits [`Event::LocalDmabufBufferReleased`] so `wprsd` never
/// leaves the remote app's `WlBuffer` pinned.
#[derive(Debug)]
pub(crate) struct LocalDmabufSurfaceBuffer {
    pub(crate) buffer: wl_buffer::WlBuffer,
    pub(crate) buffer_data: Arc<LocalDmabufBufferData>,
    pub(crate) commit_seq: u64,
    pub(crate) size: Size<i32>,
    pub(crate) acquire_sync: Option<(WpLinuxDrmSyncobjTimelineV1, u64)>,
    pub(crate) release_sync: Option<(WpLinuxDrmSyncobjTimelineV1, u64)>,
    /// `true` when the originating `LocalDmabufCommit` carried an explicit
    /// `release_sync` point that the remote app is waiting on.
    pub(crate) had_release_sync: bool,
    pub(crate) dirty: bool,
}

impl LocalDmabufSurfaceBuffer {
    /// Disarms `Drop` without sending `LocalDmabufBufferReleased` (used on
    /// disconnect where `wprsd` already released every held buffer and signaled
    /// every held explicit-sync release point).
    pub(crate) fn disarm_for_disconnect(&mut self) {
        self.dirty = false;
    }
}

impl Drop for LocalDmabufSurfaceBuffer {
    fn drop(&mut self) {
        if self.dirty {
            self.dirty = false;
            self.buffer_data
                .send_released(self.commit_seq, self.had_release_sync);
        }
    }
}

#[derive(Debug)]
struct CachedHostBuffer {
    buf: HostDmabufBuffer,
    last_used: u64,
}

#[derive(Debug)]
struct CachedHostTimeline {
    timeline: HostSyncobjTimeline,
    last_used: u64,
}

/// Client-side cache of host `dmabuf` `wl_buffer` and
/// `wp_linux_drm_syncobj_timeline_v1` objects imported over the shared
/// `SOCK_SEQPACKET` `SCM_RIGHTS` descriptor side-channel.
#[derive(Debug, Default)]
pub(crate) struct LocalDmabufClientState {
    clock: u64,
    buffers: HashMap<u64, CachedHostBuffer>,
    timelines: HashMap<u64, CachedHostTimeline>,
}

impl LocalDmabufClientState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Destroys all cached host `wl_buffer` and `wp_linux_drm_syncobj_timeline_v1`
    /// proxies cleanly.
    pub(crate) fn clear(&mut self) {
        self.buffers.clear();
        self.timelines.clear();
    }

    /// Destroys only cached host `wp_linux_drm_syncobj_timeline_v1` proxies
    /// (e.g. if the host removes `wp_linux_drm_syncobj_manager_v1`).
    pub(crate) fn clear_timelines(&mut self) {
        self.timelines.clear();
    }

    pub(crate) fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    pub(crate) fn timeline_count(&self) -> usize {
        self.timelines.len()
    }

    /// Imports a `dmabuf` received over the `SOCK_SEQPACKET` side-channel into
    /// the host compositor via `zwp_linux_buffer_params_v1.create_immed`.
    #[cfg(target_os = "linux")]
    pub(crate) fn import_buffer(
        &mut self,
        header: LocalDmabufBufferHeader,
        plane_fds: Vec<OwnedFd>,
        dmabuf_factory: Option<&HostDmabufParamsFactory>,
        format_advertised: bool,
        qh: &QueueHandle<WprsClientState>,
        writer: SerializerWriter<Event>,
    ) {
        if let Err(err) = header.validate() {
            warn!(?err, "Rejecting invalid local dmabuf side-channel header.");
            return;
        }
        let Some(validated_flags) = zwp_linux_buffer_params_v1::Flags::from_bits(header.flags)
        else {
            warn!(
                local_buf_id = header.local_buf_id,
                flags = header.flags,
                "Rejecting local dmabuf side-channel header with unknown flags."
            );
            return;
        };
        if !format_advertised {
            warn!(
                local_buf_id = header.local_buf_id,
                fourcc = header.fourcc,
                modifier = header.modifier,
                "Rejecting local dmabuf import for unadvertised host format/modifier."
            );
            return;
        }
        let num_planes = header.num_planes as usize;
        if plane_fds.len() != num_planes {
            warn!(
                local_buf_id = header.local_buf_id,
                got = plane_fds.len(),
                expected = num_planes,
                "Rejecting local dmabuf side-channel message with mismatched plane fd count.",
            );
            return;
        }
        #[cfg(target_os = "linux")]
        {
            let is_linear = header.modifier == DRM_FORMAT_MOD_LINEAR;
            let height_u32 = header.height as u32;
            for (idx, fd) in plane_fds.iter().enumerate() {
                if let Err(err) = validate_dmabuf_plane_fd(
                    fd.as_fd(),
                    idx,
                    header.offsets[idx],
                    header.strides[idx],
                    height_u32,
                    is_linear,
                ) {
                    warn!(
                        local_buf_id = header.local_buf_id,
                        plane = idx,
                        ?err,
                        "Rejecting local dmabuf import with invalid plane fd."
                    );
                    return;
                }
            }
        }
        let Some(factory) = dmabuf_factory else {
            warn!(
                local_buf_id = header.local_buf_id,
                "Ignoring local dmabuf import: host zwp_linux_dmabuf_v1 unavailable.",
            );
            return;
        };
        let raw_params = factory.create_params(header.local_buf_id, qh);
        let modifier_hi = (header.modifier >> 32) as u32;
        let modifier_lo = header.modifier as u32;
        for (idx, fd) in plane_fds.iter().enumerate() {
            raw_params.add(
                fd.as_fd(),
                idx as u32,
                header.offsets[idx],
                header.strides[idx],
                modifier_hi,
                modifier_lo,
            );
        }
        let data = Arc::new(LocalDmabufBufferData::new(header.local_buf_id, writer));
        let buffer: wl_buffer::WlBuffer = match raw_params.send_constructor(
            zwp_linux_buffer_params_v1::Request::CreateImmed {
                width: header.width,
                height: header.height,
                format: header.fourcc,
                flags: WEnum::Value(validated_flags),
            },
            Arc::clone(&data) as Arc<dyn ObjectData>,
        ) {
            Ok(buffer) => buffer,
            Err(err) => {
                raw_params.destroy();
                warn!(
                    local_buf_id = header.local_buf_id,
                    ?err,
                    "Failed issuing zwp_linux_buffer_params_v1.create_immed on host compositor.",
                );
                return;
            },
        };
        raw_params.destroy();

        if !self.buffers.contains_key(&header.local_buf_id)
            && self.buffers.len() >= MAX_LOCAL_DMABUF_BUFFERS
            && let Some(victim_id) = self
                .buffers
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(&id, _)| id)
        {
            self.buffers.remove(&victim_id);
        }
        self.clock = self.clock.wrapping_add(1);
        self.buffers.insert(
            header.local_buf_id,
            CachedHostBuffer {
                buf: HostDmabufBuffer { buffer, data },
                last_used: self.clock,
            },
        );
    }

    /// Imports a DRM syncobj timeline fd received over the `SOCK_SEQPACKET`
    /// side-channel into the host compositor.
    #[cfg(target_os = "linux")]
    pub(crate) fn import_timeline(
        &mut self,
        timeline_id: u64,
        fd: OwnedFd,
        syncobj_manager: Option<&HostSyncobjManager>,
        qh: &QueueHandle<WprsClientState>,
    ) {
        if timeline_id == 0 {
            warn!("Rejecting local dmabuf timeline import with timeline_id 0.");
            return;
        }
        let Some(manager) = syncobj_manager else {
            debug!(
                timeline_id,
                "Ignoring local dmabuf timeline import: host wp_linux_drm_syncobj_manager_v1 unavailable.",
            );
            return;
        };
        let timeline = manager.import_timeline(&fd, qh);
        if !self.timelines.contains_key(&timeline_id)
            && self.timelines.len() >= MAX_LOCAL_DMABUF_TIMELINES
            && let Some(victim_id) = self
                .timelines
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(&id, _)| id)
        {
            self.timelines.remove(&victim_id);
        }
        self.clock = self.clock.wrapping_add(1);
        self.timelines.insert(
            timeline_id,
            CachedHostTimeline {
                timeline,
                last_used: self.clock,
            },
        );
    }

    /// Looks up a cached host `dmabuf` buffer, refreshing its LRU timestamp.
    pub(crate) fn get_buffer(
        &mut self,
        local_buf_id: u64,
    ) -> Option<(wl_buffer::WlBuffer, Arc<LocalDmabufBufferData>)> {
        let entry = self.buffers.get_mut(&local_buf_id)?;
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        Some((entry.buf.wl_buffer().clone(), Arc::clone(entry.buf.data())))
    }

    /// Looks up a cached host syncobj timeline proxy, refreshing its LRU
    /// timestamp.
    pub(crate) fn get_timeline(&mut self, timeline_id: u64) -> Option<WpLinuxDrmSyncobjTimelineV1> {
        let entry = self.timelines.get_mut(&timeline_id)?;
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        Some(entry.timeline.proxy().clone())
    }

    /// Destroys a cached host `wl_buffer` on `Request::LocalDmabufDestroyBuffer`.
    pub(crate) fn destroy_buffer(&mut self, local_buf_id: u64) {
        self.buffers.remove(&local_buf_id);
    }

    /// Destroys a cached host syncobj timeline on
    /// `Request::LocalDmabufDestroyTimeline`.
    pub(crate) fn destroy_timeline(&mut self, timeline_id: u64) {
        self.timelines.remove(&timeline_id);
    }
}

#[cfg(test)]
#[path = "local_dmabuf_tests.rs"]
mod tests;
