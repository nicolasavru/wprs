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

//! `xdg_toplevel_icon_v1` global, manager, and icon request handlers for `wprsd`.

// `wprsd` implements raw `wayland_protocols` dispatch for `xdg_toplevel_icon_v1`
// directly (rather than delegating to Smithay's `xdg_toplevel_icon` helper) so
// it can snapshot `wl_shm` icon pixels, enforce icon bounds, and forward live
// host preferred-size updates across reconnects.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Mutex;

use smithay::reexports::wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_manager_v1;
use smithay::reexports::wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1;
use smithay::reexports::wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_v1;
use smithay::reexports::wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_v1::XdgToplevelIconV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::wayland::compositor;
use smithay::wayland::shm::BufferAccessError;

use crate::compositor_utils;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::DEFAULT_TOPLEVEL_ICON_SIZES;
use wprs_protocol::serialization::wayland::MAX_TOPLEVEL_ICON_BUFFERS;
use wprs_protocol::serialization::wayland::MAX_TOPLEVEL_ICON_DIM;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::ToplevelIcon;
use wprs_protocol::serialization::wayland::ToplevelIconBuffer;
use wprs_protocol::serialization::wayland::sanitize_toplevel_icon_sizes;
use crate::server::LockedSurfaceState;
use crate::server::WprsServerState;
use crate::proto_conv::TryFromSmithay;

struct BuiltIconBuffer {
    buffer_id: ObjectId,
    data: ToplevelIconBuffer,
}

#[derive(Default)]
struct XdgToplevelIconInner {
    immutable: bool,
    name: Option<String>,
    buffers: Vec<BuiltIconBuffer>,
}

/// Per-resource user data for an `xdg_toplevel_icon_v1` instance.
#[derive(Default)]
pub struct XdgToplevelIconData {
    inner: Mutex<XdgToplevelIconInner>,
}

/// Server-side `xdg_toplevel_icon_manager_v1` global and active `wl_buffer`
/// watch registry for `no_buffer` protocol error enforcement.
pub struct XdgToplevelIconManagerState {
    _global: GlobalId,
    host_icon_sizes: Option<Vec<u32>>,
    active_buffers: HashMap<ObjectId, Vec<XdgToplevelIconV1>>,
}

impl XdgToplevelIconManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, XdgToplevelIconManagerV1, _>(1, ());
        Self {
            _global: global,
            host_icon_sizes: None,
            active_buffers: HashMap::new(),
        }
    }

    pub fn set_host_icon_sizes(&mut self, sizes: Vec<u32>) {
        self.host_icon_sizes = Some(sanitize_toplevel_icon_sizes(sizes));
    }

    pub fn clear_host_icon_sizes(&mut self) {
        self.host_icon_sizes = None;
    }

    pub fn host_icon_sizes(&self) -> Option<&[u32]> {
        self.host_icon_sizes.as_deref()
    }

    fn register_buffer(&mut self, buffer_id: ObjectId, icon: XdgToplevelIconV1) {
        let icons = self.active_buffers.entry(buffer_id).or_default();
        if !icons.contains(&icon) {
            icons.push(icon);
        }
    }

    fn unregister_buffer(&mut self, buffer_id: &ObjectId, icon: &XdgToplevelIconV1) {
        if let Entry::Occupied(mut entry) = self.active_buffers.entry(buffer_id.clone()) {
            entry.get_mut().retain(|candidate| candidate != icon);
            if entry.get().is_empty() {
                entry.remove();
            }
        }
    }

    /// Posts `xdg_toplevel_icon_v1::Error::NoBuffer` to every live icon that
    /// still references `buffer`.
    pub(crate) fn on_buffer_destroyed(&mut self, buffer: &WlBuffer) {
        let Some(icons) = self.active_buffers.remove(&buffer.id()) else {
            return;
        };
        for icon in icons {
            if icon.is_alive() {
                icon.post_error(
                    xdg_toplevel_icon_v1::Error::NoBuffer,
                    "The provided buffer was destroyed before the toplevel icon.",
                );
            }
        }
    }
}

enum IconBufferReadError {
    InvalidBuffer(&'static str),
    Oversized(u32),
}

fn snapshot_icon_shm_buffer(
    buffer: &WlBuffer,
    scale: u32,
) -> Result<Result<ToplevelIconBuffer, IconBufferReadError>, BufferAccessError> {
    compositor_utils::with_buffer_contents(buffer, |ptr, spec| {
        if spec.width <= 0 || spec.height <= 0 || spec.width != spec.height {
            return Err(IconBufferReadError::InvalidBuffer(
                "Icon wl_buffer must be a positive square.",
            ));
        }
        let Ok(format) = BufferFormat::try_from_smithay(spec.format) else {
            return Err(IconBufferReadError::InvalidBuffer(
                "Icon wl_buffer format must be Argb8888 or Xrgb8888.",
            ));
        };
        let Ok(metadata) = BufferMetadata::try_from_smithay(&spec) else {
            return Err(IconBufferReadError::InvalidBuffer(
                "Icon wl_buffer has invalid wl_shm metadata.",
            ));
        };
        let size = metadata.width as u32;
        if !size.is_multiple_of(scale) {
            return Err(IconBufferReadError::InvalidBuffer(
                "Icon wl_buffer size must be divisible by scale.",
            ));
        }
        if size > MAX_TOPLEVEL_ICON_DIM {
            return Err(IconBufferReadError::Oversized(size));
        }

        let width = size as usize;
        let stride = metadata.stride as usize;
        let row_bytes = width * 4;
        let mut packed = vec![0u8; width * row_bytes];
        if stride == row_bytes {
            ptr.copy_to_nonoverlapping(&mut packed);
        } else {
            let mut remaining = ptr;
            for row in packed.chunks_exact_mut(row_bytes) {
                let (row_ptr, rest) = remaining.split_at(row_bytes);
                row_ptr.copy_to_nonoverlapping(row);
                let (_, next) = rest.split_at(stride - row_bytes);
                remaining = next;
            }
        }

        Ok(ToplevelIconBuffer {
            size,
            scale,
            format,
            data: packed,
        })
    })
}

impl GlobalDispatch<XdgToplevelIconManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgToplevelIconManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let manager = data_init.init(resource, ());
        let sizes = state
            .host_toplevel_icon_sizes()
            .unwrap_or(&DEFAULT_TOPLEVEL_ICON_SIZES);
        for &size in sizes {
            if let Ok(size) = i32::try_from(size) {
                manager.icon_size(size);
            }
        }
        manager.done();
    }
}

impl Dispatch<XdgToplevelIconManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &XdgToplevelIconManagerV1,
        request: xdg_toplevel_icon_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_toplevel_icon_manager_v1::Request::CreateIcon { id } => {
                data_init.init(id, XdgToplevelIconData::default());
            },
            xdg_toplevel_icon_manager_v1::Request::SetIcon { toplevel, icon } => {
                let resolved_icon = match icon {
                    Some(icon_res) => {
                        let icon_data = icon_res
                            .data::<XdgToplevelIconData>()
                            .expect("XdgToplevelIconV1 missing XdgToplevelIconData");
                        let mut inner = icon_data.inner.lock().unwrap();
                        inner.immutable = true;
                        let snapshot = ToplevelIcon {
                            name: inner.name.clone(),
                            buffers: inner.buffers.iter().map(|b| b.data.clone()).collect(),
                        };
                        (!snapshot.is_empty()).then_some(snapshot)
                    },
                    None => None,
                };

                let Some(toplevel_surface) = state.xdg_shell_state.get_toplevel(&toplevel) else {
                    return;
                };
                compositor::with_states(toplevel_surface.wl_surface(), |surface_data| {
                    let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>()
                    else {
                        return;
                    };
                    let mut tracked = locked_state.0.lock().unwrap();
                    if matches!(tracked.state.role, Some(Role::XdgToplevel(_))) {
                        tracked.pending_toplevel_icon = Some(resolved_icon);
                    }
                });
            },
            xdg_toplevel_icon_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<XdgToplevelIconV1, XdgToplevelIconData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgToplevelIconV1,
        request: xdg_toplevel_icon_v1::Request,
        data: &XdgToplevelIconData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_toplevel_icon_v1::Request::SetName { icon_name } => {
                let mut inner = data.inner.lock().unwrap();
                if inner.immutable {
                    resource.post_error(
                        xdg_toplevel_icon_v1::Error::Immutable,
                        "Cannot call set_name after the icon has been assigned to a toplevel.",
                    );
                    return;
                }
                inner.name = Some(icon_name);
            },
            xdg_toplevel_icon_v1::Request::AddBuffer { buffer, scale } => {
                if data.inner.lock().unwrap().immutable {
                    resource.post_error(
                        xdg_toplevel_icon_v1::Error::Immutable,
                        "Cannot call add_buffer after the icon has been assigned to a toplevel.",
                    );
                    return;
                }
                let Some(scale_u32) = u32::try_from(scale).ok().filter(|&s| s > 0) else {
                    resource.post_error(
                        xdg_toplevel_icon_v1::Error::InvalidBuffer,
                        "Icon buffer scale must be a positive integer.",
                    );
                    return;
                };

                let icon_buffer = match snapshot_icon_shm_buffer(&buffer, scale_u32) {
                    Ok(Ok(buf)) => buf,
                    Ok(Err(IconBufferReadError::InvalidBuffer(msg))) => {
                        resource.post_error(xdg_toplevel_icon_v1::Error::InvalidBuffer, msg);
                        return;
                    },
                    Ok(Err(IconBufferReadError::Oversized(size))) => {
                        warn!(
                            size,
                            limit = MAX_TOPLEVEL_ICON_DIM,
                            "Ignoring oversized toplevel icon buffer.",
                        );
                        return;
                    },
                    Err(BufferAccessError::NotManaged) => {
                        resource.post_error(
                            xdg_toplevel_icon_v1::Error::InvalidBuffer,
                            "Icon wl_buffer must be backed by wl_shm.",
                        );
                        return;
                    },
                    Err(
                        err @ (BufferAccessError::BadMap
                        | BufferAccessError::NotReadable
                        | BufferAccessError::NotWritable),
                    ) => {
                        warn!(
                            ?err,
                            "Skipping unreadable wl_shm buffer in xdg_toplevel_icon_v1.add_buffer.",
                        );
                        return;
                    },
                };

                let buffer_id = buffer.id();
                let (replaced_to_unregister, registered) = {
                    let mut inner = data.inner.lock().unwrap();
                    if let Some(existing) = inner.buffers.iter_mut().find(|entry| {
                        entry.data.size == icon_buffer.size && entry.data.scale == icon_buffer.scale
                    }) {
                        let old_id = std::mem::replace(&mut existing.buffer_id, buffer_id.clone());
                        existing.data = icon_buffer;
                        let still_used =
                            inner.buffers.iter().any(|entry| entry.buffer_id == old_id);
                        ((!still_used).then_some(old_id), true)
                    } else if inner.buffers.len() >= MAX_TOPLEVEL_ICON_BUFFERS {
                        warn!(
                            size = icon_buffer.size,
                            scale = icon_buffer.scale,
                            limit = MAX_TOPLEVEL_ICON_BUFFERS,
                            "Toplevel icon buffer count reached limit; ignoring extra buffer.",
                        );
                        (None, false)
                    } else {
                        inner.buffers.push(BuiltIconBuffer {
                            buffer_id: buffer_id.clone(),
                            data: icon_buffer,
                        });
                        (None, true)
                    }
                };

                if let Some(old_id) = replaced_to_unregister {
                    state
                        .toplevel_icon_manager_state
                        .unregister_buffer(&old_id, resource);
                }
                if registered {
                    state
                        .toplevel_icon_manager_state
                        .register_buffer(buffer_id, resource.clone());
                }
            },
            xdg_toplevel_icon_v1::Request::Destroy => {},
            _ => {},
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn destroyed(
        state: &mut Self,
        _client: BackendClientId,
        resource: &XdgToplevelIconV1,
        data: &XdgToplevelIconData,
    ) {
        let buffer_ids: Vec<ObjectId> = data
            .inner
            .lock()
            .unwrap()
            .buffers
            .iter()
            .map(|entry| entry.buffer_id.clone())
            .collect();
        for buffer_id in &buffer_ids {
            state
                .toplevel_icon_manager_state
                .unregister_buffer(buffer_id, resource);
        }
    }
}

#[cfg(test)]
#[path = "toplevel_icon_tests.rs"]
mod tests;
