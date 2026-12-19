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

//! Minimal runtime-`dlopen` bindings for `libpipewire-0.3.so.0`.
//!
//! Loading PipeWire at runtime via [`libloading`] keeps `wprs-shadow` free of
//! compile-time `libpipewire-0.3-dev` / `pkg-config` requirements. Every symbol
//! name below is exported directly by `libpipewire-0.3.so.0` (verified with
//! `nm -D`); `spa_pod_*` helpers are `static inline` in C headers and live in
//! [`crate::spa_pod`].
//!
//! # Safety Invariant for [`PipeWireLib`]
//!
//! Every resolved function pointer inside `PipeWireLib` points into the shared
//! object owned by its `_library: Library` field (or an already-loaded
//! singleton instance retained until `PipeWireLib` drops). Because callers are
//! only given `&PipeWireLib` or `Arc<PipeWireLib>`, `_library` outlives every
//! call and every active `pw_thread_loop` / `pw_context` / `pw_core` /
//! `pw_stream` created from it.

use std::ffi::CStr;
use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_void;
use std::mem::offset_of;
use std::ptr;
use std::sync::Arc;
use std::sync::Once;
use std::sync::OnceLock;

use anyhow::Context;
use anyhow::Result;
use libloading::Library;

#[cfg(test)]
#[path = "pipewire_abi_tests.rs"]
mod tests;

/// SONAME of the PipeWire 0.3 client library loaded at runtime.
pub const LIBPIPEWIRE_SONAME: &str = "libpipewire-0.3.so.0";

/// `PW_ID_ANY` from `<pipewire/core.h>`.
pub const PW_ID_ANY: u32 = u32::MAX;

/// `PW_VERSION_REGISTRY` from `<pipewire/core.h>`.
pub const PW_VERSION_REGISTRY: u32 = 3;

/// `PW_VERSION_REGISTRY_EVENTS` from `<pipewire/core.h>`.
pub const PW_VERSION_REGISTRY_EVENTS: u32 = 0;

/// `PW_VERSION_CORE_EVENTS` from `<pipewire/core.h>`.
pub const PW_VERSION_CORE_EVENTS: u32 = 1;

/// `PW_VERSION_STREAM_EVENTS` from `<pipewire/stream.h>`.
pub const PW_VERSION_STREAM_EVENTS: u32 = 2;

/// `PW_DIRECTION_INPUT` (`SPA_DIRECTION_INPUT`).
pub const PW_DIRECTION_INPUT: u32 = 0;

/// `PW_STREAM_FLAG_*` bits from `<pipewire/stream.h>`.
pub const PW_STREAM_FLAG_AUTOCONNECT: u32 = 1 << 0;
pub const PW_STREAM_FLAG_MAP_BUFFERS: u32 = 1 << 2;

/// `enum pw_stream_state` values from `<pipewire/stream.h>`.
pub const PW_STREAM_STATE_ERROR: c_int = -1;
pub const PW_STREAM_STATE_UNCONNECTED: c_int = 0;
pub const PW_STREAM_STATE_CONNECTING: c_int = 1;
pub const PW_STREAM_STATE_PAUSED: c_int = 2;
pub const PW_STREAM_STATE_STREAMING: c_int = 3;

/// Opaque `struct pw_thread_loop`.
#[repr(C)]
pub struct PwThreadLoop {
    _private: [u8; 0],
}

/// Opaque `struct pw_loop`.
#[repr(C)]
pub struct PwLoop {
    _private: [u8; 0],
}

/// Opaque `struct pw_context`.
#[repr(C)]
pub struct PwContext {
    _private: [u8; 0],
}

/// Opaque `struct pw_core`.
#[repr(C)]
pub struct PwCore {
    _private: [u8; 0],
}

/// Opaque `struct pw_registry`.
#[repr(C)]
pub struct PwRegistry {
    _private: [u8; 0],
}

/// Opaque `struct pw_properties`.
#[repr(C)]
pub struct PwProperties {
    _private: [u8; 0],
}

/// Opaque `struct pw_stream`.
#[repr(C)]
pub struct PwStream {
    _private: [u8; 0],
}

/// Opaque `struct pw_core_info`.
#[repr(C)]
pub struct PwCoreInfo {
    _private: [u8; 0],
}

/// Opaque `struct pw_stream_control`.
#[repr(C)]
pub struct PwStreamControl {
    _private: [u8; 0],
}

/// `struct spa_pod` header from `<spa/pod/pod.h>`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SpaPod {
    pub size: u32,
    pub pod_type: u32,
}

/// `struct spa_list` from `<spa/utils/list.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpaList {
    pub next: *mut Self,
    pub prev: *mut Self,
}

/// `struct spa_callbacks` from `<spa/utils/hook.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpaCallbacks {
    pub funcs: *const c_void,
    pub data: *mut c_void,
}

/// `struct spa_hook` from `<spa/utils/hook.h>`.
#[repr(C)]
pub struct SpaHook {
    pub link: SpaList,
    pub cb: SpaCallbacks,
    pub removed: Option<unsafe extern "C" fn(hook: *mut Self)>,
    pub priv_: *mut c_void,
}

impl SpaHook {
    /// Returns a zero-initialized, unlinked `spa_hook`.
    pub const fn zeroed() -> Self {
        Self {
            link: SpaList {
                next: ptr::null_mut(),
                prev: ptr::null_mut(),
            },
            cb: SpaCallbacks {
                funcs: ptr::null(),
                data: ptr::null_mut(),
            },
            removed: None,
            priv_: ptr::null_mut(),
        }
    }
}

/// `struct spa_dict_item` from `<spa/utils/dict.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpaDictItem {
    pub key: *const c_char,
    pub value: *const c_char,
}

/// `struct spa_dict` from `<spa/utils/dict.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpaDict {
    pub flags: u32,
    pub n_items: u32,
    pub items: *const SpaDictItem,
}

/// `struct spa_meta` from `<spa/buffer/meta.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpaMeta {
    pub meta_type: u32,
    pub size: u32,
    pub data: *mut c_void,
}

/// `struct spa_chunk` from `<spa/buffer/buffer.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpaChunk {
    pub offset: u32,
    pub size: u32,
    pub stride: i32,
    pub flags: i32,
}

/// `struct spa_data` from `<spa/buffer/buffer.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpaData {
    pub data_type: u32,
    pub flags: u32,
    pub fd: i64,
    pub mapoffset: u32,
    pub maxsize: u32,
    pub data: *mut c_void,
    pub chunk: *mut SpaChunk,
}

/// `struct spa_buffer` from `<spa/buffer/buffer.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpaBuffer {
    pub n_metas: u32,
    pub n_datas: u32,
    pub metas: *mut SpaMeta,
    pub datas: *mut SpaData,
}

/// `struct pw_buffer` from `<pipewire/stream.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PwBuffer {
    pub buffer: *mut SpaBuffer,
    pub user_data: *mut c_void,
    pub size: u64,
    pub requested: u64,
    pub time: u64,
}

/// `struct pw_core_events` from `<pipewire/core.h>`.
#[repr(C)]
pub struct PwCoreEvents {
    pub version: u32,
    pub info: Option<unsafe extern "C" fn(data: *mut c_void, info: *const PwCoreInfo)>,
    pub done: Option<unsafe extern "C" fn(data: *mut c_void, id: u32, seq: c_int)>,
    pub ping: Option<unsafe extern "C" fn(data: *mut c_void, id: u32, seq: c_int)>,
    pub error: Option<
        unsafe extern "C" fn(
            data: *mut c_void,
            id: u32,
            seq: c_int,
            res: c_int,
            message: *const c_char,
        ),
    >,
    pub remove_id: Option<unsafe extern "C" fn(data: *mut c_void, id: u32)>,
    pub bound_id: Option<unsafe extern "C" fn(data: *mut c_void, id: u32, global_id: u32)>,
    pub add_mem: Option<
        unsafe extern "C" fn(data: *mut c_void, id: u32, mem_type: u32, fd: c_int, flags: u32),
    >,
    pub remove_mem: Option<unsafe extern "C" fn(data: *mut c_void, id: u32)>,
    pub bound_props: Option<
        unsafe extern "C" fn(data: *mut c_void, id: u32, global_id: u32, props: *const SpaDict),
    >,
}

/// `struct pw_registry_events` from `<pipewire/core.h>`.
#[repr(C)]
pub struct PwRegistryEvents {
    pub version: u32,
    pub global: Option<
        unsafe extern "C" fn(
            data: *mut c_void,
            id: u32,
            permissions: u32,
            iface_type: *const c_char,
            version: u32,
            props: *const SpaDict,
        ),
    >,
    pub global_remove: Option<unsafe extern "C" fn(data: *mut c_void, id: u32)>,
}

/// `struct pw_stream_events` from `<pipewire/stream.h>`.
#[repr(C)]
pub struct PwStreamEvents {
    pub version: u32,
    pub destroy: Option<unsafe extern "C" fn(data: *mut c_void)>,
    pub state_changed: Option<
        unsafe extern "C" fn(data: *mut c_void, old: c_int, state: c_int, error: *const c_char),
    >,
    pub control_info:
        Option<unsafe extern "C" fn(data: *mut c_void, id: u32, control: *const PwStreamControl)>,
    pub io_changed:
        Option<unsafe extern "C" fn(data: *mut c_void, id: u32, area: *mut c_void, size: u32)>,
    pub param_changed:
        Option<unsafe extern "C" fn(data: *mut c_void, id: u32, param: *const SpaPod)>,
    pub add_buffer: Option<unsafe extern "C" fn(data: *mut c_void, buffer: *mut PwBuffer)>,
    pub remove_buffer: Option<unsafe extern "C" fn(data: *mut c_void, buffer: *mut PwBuffer)>,
    pub process: Option<unsafe extern "C" fn(data: *mut c_void)>,
    pub drained: Option<unsafe extern "C" fn(data: *mut c_void)>,
    pub command: Option<unsafe extern "C" fn(data: *mut c_void, command: *const SpaPod)>,
    pub trigger_done: Option<unsafe extern "C" fn(data: *mut c_void)>,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<SpaPod>() == 8);
    assert!(size_of::<SpaHook>() == 48);
    assert!(size_of::<SpaMeta>() == 16);
    assert!(size_of::<SpaChunk>() == 16);
    assert!(size_of::<SpaData>() == 40);
    assert!(offset_of!(SpaData, fd) == 8);
    assert!(offset_of!(SpaData, mapoffset) == 16);
    assert!(offset_of!(SpaData, maxsize) == 20);
    assert!(offset_of!(SpaData, data) == 24);
    assert!(offset_of!(SpaData, chunk) == 32);
    assert!(size_of::<SpaBuffer>() == 24);
    assert!(size_of::<PwBuffer>() == 40);
    assert!(size_of::<PwCoreEvents>() == 80);
    assert!(offset_of!(PwCoreEvents, error) == 32);
    assert!(offset_of!(PwCoreEvents, bound_id) == 48);
    assert!(size_of::<PwStreamEvents>() == 96);
    assert!(offset_of!(PwStreamEvents, process) == 64);
    assert!(offset_of!(PwStreamEvents, trigger_done) == 88);
};

/// Unlinks `hook` from its intrusive `spa_list` (equivalent to `spa_hook_remove`).
///
/// # Safety
///
/// The caller must ensure `hook` is non-null, properly aligned, and either
/// currently linked in a live `spa_hook_list` with `link.next` and `link.prev`
/// valid (with exclusive access, such as holding `pw_thread_loop_lock`), or
/// zeroed (`link.next` or `link.prev` null, in which case this is a no-op).
pub unsafe fn spa_hook_remove(hook: *mut SpaHook) {
    // SAFETY:
    // By precondition, `hook` is non-null, aligned, and exclusively accessible.
    unsafe {
        let next = (*hook).link.next;
        let prev = (*hook).link.prev;
        if !next.is_null() && !prev.is_null() {
            (*prev).next = next;
            (*next).prev = prev;
        }
        if let Some(removed) = (*hook).removed {
            removed(hook);
        }
        (*hook).link.next = ptr::null_mut();
        (*hook).link.prev = ptr::null_mut();
        (*hook).removed = None;
    }
}

/// Runtime-loaded PipeWire 0.3 C function table.
pub struct PipeWireLib {
    // Safety invariant: dropped last (or kept alive inside the process-wide
    // `OnceLock<Arc<PipeWireLib>>`), so every resolved function pointer below
    // remains mapped for the entire lifetime of `self`.
    _library: Library,
    pub pw_init: unsafe extern "C" fn(argc: *mut c_int, argv: *mut *mut *mut c_char),
    pub pw_get_library_version: unsafe extern "C" fn() -> *const c_char,
    pub pw_thread_loop_new:
        unsafe extern "C" fn(name: *const c_char, props: *const SpaDict) -> *mut PwThreadLoop,
    pub pw_thread_loop_destroy: unsafe extern "C" fn(loop_: *mut PwThreadLoop),
    pub pw_thread_loop_get_loop: unsafe extern "C" fn(loop_: *mut PwThreadLoop) -> *mut PwLoop,
    pub pw_thread_loop_start: unsafe extern "C" fn(loop_: *mut PwThreadLoop) -> c_int,
    pub pw_thread_loop_stop: unsafe extern "C" fn(loop_: *mut PwThreadLoop),
    pub pw_thread_loop_lock: unsafe extern "C" fn(loop_: *mut PwThreadLoop),
    pub pw_thread_loop_unlock: unsafe extern "C" fn(loop_: *mut PwThreadLoop),
    pub pw_thread_loop_signal: unsafe extern "C" fn(loop_: *mut PwThreadLoop, wait: bool),
    pub pw_thread_loop_wait: unsafe extern "C" fn(loop_: *mut PwThreadLoop),
    pub pw_thread_loop_timed_wait:
        unsafe extern "C" fn(loop_: *mut PwThreadLoop, wait_max_sec: c_int) -> c_int,
    pub pw_context_new: unsafe extern "C" fn(
        main_loop: *mut PwLoop,
        props: *mut PwProperties,
        user_data_size: usize,
    ) -> *mut PwContext,
    pub pw_context_destroy: unsafe extern "C" fn(context: *mut PwContext),
    pub pw_context_connect_fd: unsafe extern "C" fn(
        context: *mut PwContext,
        fd: c_int,
        props: *mut PwProperties,
        user_data_size: usize,
    ) -> *mut PwCore,
    pub pw_core_disconnect: unsafe extern "C" fn(core: *mut PwCore) -> c_int,
    pub pw_core_add_listener: unsafe extern "C" fn(
        core: *mut PwCore,
        listener: *mut SpaHook,
        events: *const PwCoreEvents,
        data: *mut c_void,
    ) -> c_int,
    pub pw_core_sync: unsafe extern "C" fn(core: *mut PwCore, id: u32, seq: c_int) -> c_int,
    pub pw_core_get_registry: unsafe extern "C" fn(
        core: *mut PwCore,
        version: u32,
        user_data_size: usize,
    ) -> *mut PwRegistry,
    pub pw_registry_add_listener: unsafe extern "C" fn(
        registry: *mut PwRegistry,
        listener: *mut SpaHook,
        events: *const PwRegistryEvents,
        data: *mut c_void,
    ) -> c_int,
    pub pw_registry_destroy: unsafe extern "C" fn(registry: *mut PwRegistry),
    pub pw_properties_new_string: unsafe extern "C" fn(args: *const c_char) -> *mut PwProperties,
    pub pw_properties_set: unsafe extern "C" fn(
        props: *mut PwProperties,
        key: *const c_char,
        value: *const c_char,
    ) -> c_int,
    pub pw_properties_free: unsafe extern "C" fn(props: *mut PwProperties),
    pub pw_stream_new: unsafe extern "C" fn(
        core: *mut PwCore,
        name: *const c_char,
        props: *mut PwProperties,
    ) -> *mut PwStream,
    pub pw_stream_destroy: unsafe extern "C" fn(stream: *mut PwStream),
    pub pw_stream_add_listener: unsafe extern "C" fn(
        stream: *mut PwStream,
        listener: *mut SpaHook,
        events: *const PwStreamEvents,
        data: *mut c_void,
    ),
    pub pw_stream_connect: unsafe extern "C" fn(
        stream: *mut PwStream,
        direction: u32,
        target_id: u32,
        flags: u32,
        params: *mut *const SpaPod,
        n_params: u32,
    ) -> c_int,
    pub pw_stream_disconnect: unsafe extern "C" fn(stream: *mut PwStream) -> c_int,
    pub pw_stream_update_params: unsafe extern "C" fn(
        stream: *mut PwStream,
        params: *mut *const SpaPod,
        n_params: u32,
    ) -> c_int,
    pub pw_stream_dequeue_buffer: unsafe extern "C" fn(stream: *mut PwStream) -> *mut PwBuffer,
    pub pw_stream_queue_buffer:
        unsafe extern "C" fn(stream: *mut PwStream, buffer: *mut PwBuffer) -> c_int,
}

// SAFETY:
// `PipeWireLib` holds only an immutable `libloading::Library` handle and plain
// `extern "C"` function pointers (`Copy`, thread-safe to read across threads).
// Thread safety of calling each PipeWire object API is enforced by
// `pw_thread_loop_lock` in `crate::pipewire`.
unsafe impl Send for PipeWireLib {}
// SAFETY: See `Send` above.
unsafe impl Sync for PipeWireLib {}

/// Resolves symbol `name` as function pointer type `T` from `library`.
///
/// # Safety
///
/// The caller must ensure `name` refers to an exported symbol in `library`
/// whose C ABI signature matches `T`, and that the returned function pointer is
/// never called after `library` is unloaded.
unsafe fn load_sym<T: Copy>(library: &Library, name: &CStr) -> Result<T> {
    // SAFETY:
    // By precondition, `name` matches `T` in `library`, and the caller keeps
    // `library` alive for every invocation of the returned pointer.
    let sym = unsafe { library.get::<T>(name.to_bytes_with_nul()) }
        .with_context(|| format!("Missing PipeWire symbol {name:?} in {LIBPIPEWIRE_SONAME}."))?;
    Ok(*sym)
}

impl PipeWireLib {
    /// Loads `libpipewire-0.3.so.0` and resolves all required symbols.
    ///
    /// Caches the loaded library in a process-wide [`OnceLock`] and invokes
    /// `pw_init(NULL, NULL)` once (PipeWire's `pw_deinit` is intentionally not
    /// called at drop time so process-wide SPA support modules are never torn
    /// down while another library or thread holds a reference).
    pub fn load() -> Result<Arc<Self>> {
        static INSTANCE: OnceLock<Arc<PipeWireLib>> = OnceLock::new();
        static INIT_ONCE: Once = Once::new();

        if let Some(lib) = INSTANCE.get() {
            return Ok(Arc::clone(lib));
        }

        // SAFETY:
        // Loading the system `libpipewire-0.3.so.0` runs its standard ELF
        // constructors; no symbol is invoked until resolved with its verified
        // C ABI signature below.
        let library = unsafe { Library::new(LIBPIPEWIRE_SONAME) }.with_context(|| {
            format!(
                "Failed to load {LIBPIPEWIRE_SONAME}. Install libpipewire-0.3 to use wprs-shadow.",
            )
        })?;

        // SAFETY:
        // Each symbol name and signature was verified directly against
        // PipeWire 0.3 headers (`pipewire/{pipewire,thread-loop,context,core,properties,stream}.h`)
        // and `nm -D /usr/lib/x86_64-linux-gnu/libpipewire-0.3.so.0`. `library`
        // is moved into `Self._library` so it outlives all copied fn pointers.
        let loaded = unsafe {
            Self {
                pw_init: load_sym(&library, c"pw_init")?,
                pw_get_library_version: load_sym(&library, c"pw_get_library_version")?,
                pw_thread_loop_new: load_sym(&library, c"pw_thread_loop_new")?,
                pw_thread_loop_destroy: load_sym(&library, c"pw_thread_loop_destroy")?,
                pw_thread_loop_get_loop: load_sym(&library, c"pw_thread_loop_get_loop")?,
                pw_thread_loop_start: load_sym(&library, c"pw_thread_loop_start")?,
                pw_thread_loop_stop: load_sym(&library, c"pw_thread_loop_stop")?,
                pw_thread_loop_lock: load_sym(&library, c"pw_thread_loop_lock")?,
                pw_thread_loop_unlock: load_sym(&library, c"pw_thread_loop_unlock")?,
                pw_thread_loop_signal: load_sym(&library, c"pw_thread_loop_signal")?,
                pw_thread_loop_wait: load_sym(&library, c"pw_thread_loop_wait")?,
                pw_thread_loop_timed_wait: load_sym(&library, c"pw_thread_loop_timed_wait")?,
                pw_context_new: load_sym(&library, c"pw_context_new")?,
                pw_context_destroy: load_sym(&library, c"pw_context_destroy")?,
                pw_context_connect_fd: load_sym(&library, c"pw_context_connect_fd")?,
                pw_core_disconnect: load_sym(&library, c"pw_core_disconnect")?,
                pw_core_add_listener: load_sym(&library, c"pw_core_add_listener")?,
                pw_core_sync: load_sym(&library, c"pw_core_sync")?,
                pw_core_get_registry: load_sym(&library, c"pw_core_get_registry")?,
                pw_registry_add_listener: load_sym(&library, c"pw_registry_add_listener")?,
                pw_registry_destroy: load_sym(&library, c"pw_registry_destroy")?,
                pw_properties_new_string: load_sym(&library, c"pw_properties_new_string")?,
                pw_properties_set: load_sym(&library, c"pw_properties_set")?,
                pw_properties_free: load_sym(&library, c"pw_properties_free")?,
                pw_stream_new: load_sym(&library, c"pw_stream_new")?,
                pw_stream_destroy: load_sym(&library, c"pw_stream_destroy")?,
                pw_stream_add_listener: load_sym(&library, c"pw_stream_add_listener")?,
                pw_stream_connect: load_sym(&library, c"pw_stream_connect")?,
                pw_stream_disconnect: load_sym(&library, c"pw_stream_disconnect")?,
                pw_stream_update_params: load_sym(&library, c"pw_stream_update_params")?,
                pw_stream_dequeue_buffer: load_sym(&library, c"pw_stream_dequeue_buffer")?,
                pw_stream_queue_buffer: load_sym(&library, c"pw_stream_queue_buffer")?,
                _library: library,
            }
        };

        let arc = INSTANCE.get_or_init(|| Arc::new(loaded));
        INIT_ONCE.call_once(|| {
            // SAFETY:
            // `pw_init` accepts `(NULL, NULL)` and is synchronized via `INIT_ONCE`.
            unsafe {
                (arc.pw_init)(ptr::null_mut(), ptr::null_mut());
            }
        });
        Ok(Arc::clone(arc))
    }

    /// Returns the runtime PipeWire library version string.
    pub fn library_version(&self) -> String {
        // SAFETY:
        // `pw_get_library_version` returns a static NUL-terminated version string
        // (or null on unexpected failure, handled below).
        let ptr = unsafe { (self.pw_get_library_version)() };
        if ptr.is_null() {
            return String::new();
        }
        // SAFETY:
        // `ptr` is non-null and points to a static NUL-terminated string inside
        // `self._library`, which remains mapped while `&self` is borrowed.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}
