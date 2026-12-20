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

//! Client-side same-kernel `SCM_RIGHTS` `wl_shm` passthrough pool and lock-free
//! `wl_buffer.release` relay.

use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
use std::os::fd::OwnedFd;
use std::sync::Arc;
#[cfg(not(loom))]
use std::sync::atomic::AtomicU8;
use std::sync::atomic::Ordering;

#[cfg(loom)]
use loom::sync::atomic::AtomicU8;
#[cfg(target_os = "linux")]
use nix::errno::Errno;
#[cfg(target_os = "linux")]
use nix::fcntl::FcntlArg;
#[cfg(target_os = "linux")]
use nix::fcntl::SealFlag;
#[cfg(target_os = "linux")]
use nix::fcntl::fcntl;
#[cfg(target_os = "linux")]
use nix::libc;
#[cfg(target_os = "linux")]
use nix::sys::stat;
#[cfg(target_os = "linux")]
use nix::sys::stat::SFlag;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::Backend;
use smithay_client_toolkit::reexports::client::backend::ObjectData;
use smithay_client_toolkit::reexports::client::backend::ObjectId;
use smithay_client_toolkit::reexports::client::backend::protocol::Message;
use smithay_client_toolkit::reexports::client::backend::protocol::same_interface;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
#[cfg(target_os = "linux")]
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_shm::Format as SctkShmFormat;
use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::shm::Shm;
#[cfg(target_os = "linux")]
use wprs_protocol::local_fd::MAX_CLIENT_LOCAL_POOLS;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::SerializerWriter;
use wprs_protocol::serialization::wayland::LocalShmBufferRef;

use crate::client::shm_pool::ActivateBufferError;
use crate::proto_conv::IntoSctk;

const BYTES_PER_PIXEL: usize = 4;

#[cfg(target_os = "linux")]
#[derive(Debug)]
struct LocalShmPoolObjectData;

#[cfg(target_os = "linux")]
impl ObjectData for LocalShmPoolObjectData {
    fn event(
        self: Arc<Self>,
        _: &Backend,
        _: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData + 'static>> {
        unreachable!("wl_shm_pool has no events")
    }

    fn destroyed(&self, _: ObjectId) {}
}

/// Guard owning an imported host `wl_shm_pool`, sending `wl_shm_pool.destroy()`
/// when removed from [`LocalShmClientState`].
///
/// Per the Wayland `wl_shm_pool.destroy` contract, existing `wl_buffer`s
/// created from the pool remain valid until they are themselves destroyed on
/// `wl_buffer.release`. Keeping `LocalShmPoolGuard` owned exclusively by
/// [`LocalShmClientState`] (never by [`LocalShmBufferData`]) ensures
/// `wl_shm_pool.destroy()` never runs from inside `ObjectData::drop` while
/// `wayland-backend`'s non-reentrant `ProtocolState` mutex is held.
#[derive(Debug)]
struct LocalShmPoolGuard(wl_shm_pool::WlShmPool);

impl Drop for LocalShmPoolGuard {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Atomic release/destroy state machine attached as Wayland [`ObjectData`] to
/// each host `wl_buffer` backed by a same-kernel `memfd` slot.
#[derive(Debug)]
pub(crate) struct LocalShmBufferData {
    pool_id: u32,
    slot_id: u32,
    writer: SerializerWriter<Event>,
    state: AtomicU8,
}

impl LocalShmBufferData {
    /// Created on commit, not yet attached to a host `wl_surface`.
    pub(crate) const PENDING: u8 = 0;

    /// Attached to a host `wl_surface`; waiting for `wl_buffer.release`.
    pub(crate) const ACTIVE: u8 = 1;

    /// Dropped while `ACTIVE`; waiting for `wl_buffer.release` before sending
    /// `wl_buffer.destroy` and `Event::LocalShmSlotReleased`.
    pub(crate) const DESTROY_ON_RELEASE: u8 = 2;

    /// Terminal: `wl_buffer.destroy` (when live) and `LocalShmSlotReleased`
    /// have been sent exactly once.
    pub(crate) const DEAD: u8 = 3;

    fn new(pool_id: u32, slot_id: u32, writer: SerializerWriter<Event>) -> Self {
        Self {
            pool_id,
            slot_id,
            writer,
            state: AtomicU8::new(Self::PENDING),
        }
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(
        pool_id: u32,
        slot_id: u32,
        writer: SerializerWriter<Event>,
    ) -> Self {
        Self::new(pool_id, slot_id, writer)
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn state(&self) -> u8 {
        self.state.load(Ordering::Acquire)
    }

    fn send_slot_released(&self) {
        self.writer
            .send(SendType::Object(Event::LocalShmSlotReleased {
                pool_id: self.pool_id,
                slot_id: self.slot_id,
            }));
    }

    fn disarm_without_release(&self) {
        self.state.store(Self::DEAD, Ordering::Release);
    }

    pub(crate) fn activate(&self) -> std::result::Result<(), ActivateBufferError> {
        match self.state.compare_exchange(
            Self::PENDING,
            Self::ACTIVE,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(()),
            Err(_) => Err(ActivateBufferError::AlreadyActive),
        }
    }

    pub(crate) fn handle_drop(&self, send_destroy: impl FnOnce()) {
        loop {
            match self.state.load(Ordering::Acquire) {
                Self::PENDING => {
                    if self
                        .state
                        .compare_exchange(
                            Self::PENDING,
                            Self::DEAD,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        send_destroy();
                        self.send_slot_released();
                        return;
                    }
                },
                Self::ACTIVE => {
                    if self
                        .state
                        .compare_exchange(
                            Self::ACTIVE,
                            Self::DESTROY_ON_RELEASE,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        return;
                    }
                },
                Self::DEAD => return,
                Self::DESTROY_ON_RELEASE => {
                    unreachable!("LocalShmBuffer::drop cannot run twice")
                },
                other => unreachable!("invalid LocalShmBufferData state {other} on drop"),
            }
        }
    }

    pub(crate) fn handle_release(&self, send_destroy: impl FnOnce()) {
        loop {
            match self.state.load(Ordering::Acquire) {
                Self::ACTIVE => {
                    if self
                        .state
                        .compare_exchange(
                            Self::ACTIVE,
                            Self::DEAD,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        send_destroy();
                        self.send_slot_released();
                        return;
                    }
                },
                Self::DESTROY_ON_RELEASE => {
                    if self
                        .state
                        .compare_exchange(
                            Self::DESTROY_ON_RELEASE,
                            Self::DEAD,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        send_destroy();
                        self.send_slot_released();
                        return;
                    }
                },
                Self::PENDING => {
                    debug!(
                        pool_id = self.pool_id,
                        slot_id = self.slot_id,
                        "Ignoring unexpected wl_buffer.release on unattached LocalShmBuffer.",
                    );
                    return;
                },
                Self::DEAD => return,
                other => unreachable!("invalid LocalShmBufferData state {other} on release"),
            }
        }
    }
}

impl ObjectData for LocalShmBufferData {
    fn event(
        self: Arc<Self>,
        handle: &Backend,
        msg: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData>> {
        assert!(
            same_interface(msg.sender_id.interface(), wl_buffer::WlBuffer::interface()),
            "LocalShmBufferData received event for non-wl_buffer interface.",
        );
        assert_eq!(msg.opcode, 0, "Unexpected wl_buffer event opcode.");

        self.handle_release(|| {
            // `wl_buffer.destroy` shares opcode 0 and empty args with `wl_buffer.release`.
            if let Err(err) = handle.send_request(msg.map_fd(|fd| fd.as_raw_fd()), None, None) {
                debug!("deferred local SHM wl_buffer.destroy failed: {err:?}");
            }
        });
        None
    }

    fn destroyed(&self, _: ObjectId) {}
}

impl Drop for LocalShmBufferData {
    fn drop(&mut self) {
        #[cfg(not(loom))]
        let should_release = {
            let state = self.state.get_mut();
            if *state != Self::DEAD {
                *state = Self::DEAD;
                true
            } else {
                false
            }
        };
        #[cfg(loom)]
        let should_release = self.state.with_mut(|state| {
            if *state != Self::DEAD {
                *state = Self::DEAD;
                true
            } else {
                false
            }
        });
        if should_release {
            self.send_slot_released();
        }
    }
}

/// Owned host `wl_buffer` backed by a same-kernel `memfd` slot imported over
/// the `SOCK_SEQPACKET` side-channel.
#[derive(Debug)]
pub(crate) struct LocalShmBuffer {
    buffer: wl_buffer::WlBuffer,
    data: Arc<LocalShmBufferData>,
}

impl LocalShmBuffer {
    pub(crate) fn attach_to(
        &self,
        surface: &wl_surface::WlSurface,
    ) -> std::result::Result<(), ActivateBufferError> {
        self.attach_to_with_offset(surface, 0, 0)
    }

    pub(crate) fn attach_to_with_offset(
        &self,
        surface: &wl_surface::WlSurface,
        dx: i32,
        dy: i32,
    ) -> std::result::Result<(), ActivateBufferError> {
        self.data.activate()?;
        surface.attach(Some(&self.buffer), dx, dy);
        Ok(())
    }
}

impl Drop for LocalShmBuffer {
    fn drop(&mut self) {
        self.data.handle_drop(|| self.buffer.destroy());
    }
}

#[derive(Debug)]
struct ImportedLocalShmPool {
    guard: LocalShmPoolGuard,
    size: u32,
}

/// Client-side state for importing `F_SEAL_SHRINK`-sealed `memfd` descriptors
/// into host `wl_shm_pool` objects on `wprsc` without mapping pixel memory.
#[derive(Debug, Default)]
pub(crate) struct LocalShmClientState {
    pools: HashMap<u32, ImportedLocalShmPool>,
}

impl LocalShmClientState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn clear(&mut self) {
        self.pools.clear();
    }

    pub(crate) fn pool_count(&self) -> usize {
        self.pools.len()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn import_pool(
        &mut self,
        pool_id: u32,
        initial_size: u32,
        fd: OwnedFd,
        shm_state: &Shm,
    ) {
        if self.pools.len() >= MAX_CLIENT_LOCAL_POOLS {
            warn!(
                pool_id,
                limit = MAX_CLIENT_LOCAL_POOLS,
                "Rejecting local SHM pool fd: client pool limit reached.",
            );
            return;
        }
        if self.pools.contains_key(&pool_id) {
            warn!(pool_id, "Ignoring duplicate local SHM pool fd.");
            return;
        }
        let Ok(st) = stat::fstat(&fd) else {
            warn!(pool_id, "Rejecting local SHM pool fd: fstat failed.");
            return;
        };
        if !SFlag::from_bits_truncate(st.st_mode).contains(SFlag::S_IFREG) {
            warn!(
                pool_id,
                st_mode = st.st_mode,
                "Rejecting local SHM pool fd: descriptor is not a regular file or memfd.",
            );
            return;
        }
        match fcntl(&fd, FcntlArg::F_GET_SEALS) {
            Ok(raw_seals) => {
                let seals = SealFlag::from_bits_retain(raw_seals);
                if !seals.contains(SealFlag::F_SEAL_SHRINK)
                    && !seals.contains(SealFlag::F_SEAL_SEAL)
                {
                    warn!(
                        pool_id,
                        "Rejecting local SHM pool fd: sealable memfd missing F_SEAL_SHRINK seal.",
                    );
                    return;
                }
            },
            Err(Errno::EINVAL) => {
                debug!(
                    pool_id,
                    "Importing unsealed anonymous-file fallback local SHM pool fd.",
                );
            },
            Err(err) => {
                warn!(
                    pool_id,
                    "Rejecting local SHM pool fd: F_GET_SEALS failed: {err}",
                );
                return;
            },
        }
        if st.st_size < libc::off_t::from(initial_size) {
            warn!(
                pool_id,
                st_size = st.st_size,
                initial_size,
                "Rejecting local SHM pool fd: file smaller than declared initial_size.",
            );
            return;
        }
        let Ok(size_i32) = i32::try_from(initial_size) else {
            warn!(
                pool_id,
                initial_size, "Rejecting local SHM pool fd: initial_size exceeds i32::MAX.",
            );
            return;
        };
        match shm_state.wl_shm().send_constructor(
            wl_shm::Request::CreatePool {
                fd: fd.as_fd(),
                size: size_i32,
            },
            Arc::new(LocalShmPoolObjectData),
        ) {
            Ok(pool) => {
                self.pools.insert(
                    pool_id,
                    ImportedLocalShmPool {
                        guard: LocalShmPoolGuard(pool),
                        size: initial_size,
                    },
                );
            },
            Err(err) => {
                warn!(pool_id, "Failed creating host wl_shm_pool: {err:?}");
            },
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn import_pool(
        &mut self,
        _pool_id: u32,
        _initial_size: u32,
        _fd: OwnedFd,
        _shm_state: &Shm,
    ) {
    }

    pub(crate) fn handle_pool_resize(&mut self, pool_id: u32, new_size: u32) -> Result<()> {
        let Some(pool) = self.pools.get_mut(&pool_id) else {
            bail!("LocalShmPoolResize referenced unknown pool_id {pool_id}.");
        };
        if new_size <= pool.size || new_size > i32::MAX as u32 {
            bail!(
                "Invalid LocalShmPoolResize new_size {new_size} for pool {pool_id} (current {}).",
                pool.size,
            );
        }
        pool.guard.0.resize(new_size as i32);
        pool.size = new_size;
        Ok(())
    }

    pub(crate) fn create_buffer(
        &mut self,
        buf_ref: LocalShmBufferRef,
        writer: SerializerWriter<Event>,
    ) -> Result<LocalShmBuffer> {
        let Some(pool) = self.pools.get(&buf_ref.pool_id) else {
            bail!(
                "LocalShm commit referenced unknown pool_id {}.",
                buf_ref.pool_id
            );
        };
        let meta = buf_ref.metadata;
        let width = usize::try_from(meta.width)
            .ok()
            .filter(|&w| w > 0)
            .with_context(loc!(), || format!("Invalid LocalShm width {}.", meta.width))?;
        let height = usize::try_from(meta.height)
            .ok()
            .filter(|&h| h > 0)
            .with_context(loc!(), || {
                format!("Invalid LocalShm height {}.", meta.height)
            })?;
        let stride = usize::try_from(meta.stride)
            .ok()
            .filter(|&s| {
                width
                    .checked_mul(BYTES_PER_PIXEL)
                    .is_some_and(|min| s >= min)
            })
            .with_context(loc!(), || {
                format!(
                    "Invalid LocalShm stride {} for width {}.",
                    meta.stride, meta.width
                )
            })?;
        let byte_len = height
            .checked_mul(stride)
            .context(loc!(), "LocalShm buffer byte length overflow.")?;
        let offset = usize::try_from(buf_ref.offset).location(loc!())?;
        let offset_i32 = i32::try_from(buf_ref.offset).with_context(loc!(), || {
            format!("LocalShm offset {} exceeds i32::MAX.", buf_ref.offset)
        })?;
        let end = offset
            .checked_add(byte_len)
            .context(loc!(), "LocalShm buffer end overflow.")?;
        if end > pool.size as usize {
            bail!(
                "LocalShm buffer range {offset}..{end} exceeds pool {} size {}.",
                buf_ref.pool_id,
                pool.size,
            );
        }

        let wl_format: SctkShmFormat = meta.format.into_sctk();
        let data = Arc::new(LocalShmBufferData::new(
            buf_ref.pool_id,
            buf_ref.slot_id,
            writer,
        ));
        let buffer = match pool.guard.0.send_constructor(
            wl_shm_pool::Request::CreateBuffer {
                offset: offset_i32,
                width: meta.width,
                height: meta.height,
                stride: meta.stride,
                format: WEnum::Value(wl_format),
            },
            Arc::clone(&data) as Arc<dyn ObjectData>,
        ) {
            Ok(buf) => buf,
            Err(err) => {
                data.disarm_without_release();
                return Err(err).location(loc!());
            },
        };
        Ok(LocalShmBuffer { buffer, data })
    }
}

#[cfg(test)]
#[cfg(not(loom))]
#[path = "local_shm_tests.rs"]
mod tests;

#[cfg(test)]
#[cfg(loom)]
#[path = "local_shm_loom.rs"]
mod loom_tests;
