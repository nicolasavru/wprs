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

//! C ABI bindings for the WLCS (`wlcs/{display_server,pointer,touch}.h`) server
//! integration interface.

use std::ffi::CStr;
use std::ffi::c_char;
use std::ffi::c_int;
use std::os::fd::BorrowedFd;
use std::panic;
use std::panic::AssertUnwindSafe;
use std::ptr;

use tracing::error;

use crate::server::ClientSocketKey;
use crate::server::PointerHandle;
use crate::server::TouchHandle;
use crate::server::WlcsServer;

#[repr(C)]
pub struct WlDisplay {
    _private: [u8; 0],
}

#[repr(C)]
pub struct WlSurface {
    _private: [u8; 0],
}

#[repr(C)]
pub struct WlProxy {
    _private: [u8; 0],
}

#[repr(C)]
pub struct WlEventLoop {
    _private: [u8; 0],
}

#[link(name = "wayland-client")]
unsafe extern "C" {
    fn wl_display_get_fd(display: *mut WlDisplay) -> c_int;
    fn wl_display_roundtrip(display: *mut WlDisplay) -> c_int;
    fn wl_proxy_get_id(proxy: *mut WlProxy) -> u32;
}

#[repr(C)]
pub struct WlcsExtensionDescriptor {
    pub name: *const c_char,
    pub version: u32,
}

// SAFETY: Every `WlcsExtensionDescriptor` constructed in this module stores a
// pointer to a `'static` immutable C string literal (`CStr::as_ptr`) and a
// plain `u32`, with no interior mutability.
unsafe impl Sync for WlcsExtensionDescriptor {}

#[repr(C)]
pub struct WlcsIntegrationDescriptor {
    pub version: u32,
    pub num_extensions: usize,
    pub supported_extensions: *const WlcsExtensionDescriptor,
}

// SAFETY: `INTEGRATION_DESCRIPTOR` points to the `'static` immutable
// `SUPPORTED_EXTENSIONS` slice and contains no interior mutability.
unsafe impl Sync for WlcsIntegrationDescriptor {}

#[repr(C)]
pub struct WlcsPointer {
    pub version: u32,
    pub move_absolute: unsafe extern "C" fn(pointer: *mut Self, x: i32, y: i32),
    pub move_relative: unsafe extern "C" fn(pointer: *mut Self, dx: i32, dy: i32),
    pub button_up: unsafe extern "C" fn(pointer: *mut Self, button: c_int),
    pub button_down: unsafe extern "C" fn(pointer: *mut Self, button: c_int),
    pub destroy: unsafe extern "C" fn(pointer: *mut Self),
}

#[repr(C)]
pub struct WlcsTouch {
    pub version: u32,
    pub touch_down: unsafe extern "C" fn(touch: *mut Self, x: i32, y: i32),
    pub touch_move: unsafe extern "C" fn(touch: *mut Self, x: i32, y: i32),
    pub touch_up: unsafe extern "C" fn(touch: *mut Self),
    pub destroy: unsafe extern "C" fn(touch: *mut Self),
}

#[repr(C)]
pub struct WlcsDisplayServer {
    pub version: u32,
    pub start: unsafe extern "C" fn(server: *mut Self),
    pub stop: unsafe extern "C" fn(server: *mut Self),
    pub create_client_socket: unsafe extern "C" fn(server: *mut Self) -> c_int,
    pub position_window_absolute: unsafe extern "C" fn(
        server: *mut Self,
        client: *mut WlDisplay,
        surface: *mut WlSurface,
        x: c_int,
        y: c_int,
    ),
    pub create_pointer: unsafe extern "C" fn(server: *mut Self) -> *mut WlcsPointer,
    pub create_touch: unsafe extern "C" fn(server: *mut Self) -> *mut WlcsTouch,
    pub get_descriptor:
        unsafe extern "C" fn(server: *const Self) -> *const WlcsIntegrationDescriptor,
    pub start_on_this_thread:
        Option<unsafe extern "C" fn(server: *mut Self, wlcs_event_dispatcher: *mut WlEventLoop)>,
}

#[repr(C)]
pub struct WlcsServerIntegration {
    pub version: u32,
    pub create_server:
        unsafe extern "C" fn(argc: c_int, argv: *const *const c_char) -> *mut WlcsDisplayServer,
    pub destroy_server: unsafe extern "C" fn(server: *mut WlcsDisplayServer),
}

#[repr(C)]
struct ServerObject {
    vtable: WlcsDisplayServer,
    inner: WlcsServer,
}

#[repr(C)]
struct PointerObject {
    vtable: WlcsPointer,
    inner: PointerHandle,
}

#[repr(C)]
struct TouchObject {
    vtable: WlcsTouch,
    inner: TouchHandle,
}

const fn ext(name: &'static CStr, version: u32) -> WlcsExtensionDescriptor {
    WlcsExtensionDescriptor {
        name: name.as_ptr(),
        version,
    }
}

/// Wayland globals and maximum versions advertised by `wprsd` in a `WlcsHost`
/// session (host-gated globals not advertised by `WlcsHost` —
/// `wp_pointer_warp_v1`, `ext_background_effect_manager_v1`,
/// `xdg_system_bell_v1`, `xdg_toplevel_drag_manager_v1`,
/// `zwp_text_input_manager_v3`, and `wp_color_management_v1` — are retired by
/// `WprsServerState::apply_host_protocol_caps` during startup and intentionally
/// omitted here).
static SUPPORTED_EXTENSIONS: &[WlcsExtensionDescriptor] = &[
    ext(c"wl_compositor", 6),
    ext(c"wl_subcompositor", 1),
    ext(c"wl_shm", 2),
    ext(c"wl_data_device_manager", 3),
    ext(c"wl_seat", 10),
    ext(c"wl_output", 4),
    ext(c"xdg_wm_base", 7),
    ext(c"zxdg_output_manager_v1", 3),
    ext(c"zxdg_decoration_manager_v1", 2),
    ext(c"org_kde_kwin_server_decoration_manager", 1),
    ext(c"wp_viewporter", 1),
    ext(c"wp_fractional_scale_manager_v1", 1),
    ext(c"wp_single_pixel_buffer_manager_v1", 1),
    ext(c"wp_cursor_shape_manager_v1", 2),
    ext(c"zwp_primary_selection_device_manager_v1", 1),
    ext(c"zwp_relative_pointer_manager_v1", 1),
    ext(c"zwp_pointer_constraints_v1", 1),
    ext(c"zwp_pointer_gestures_v1", 3),
    ext(c"xdg_activation_v1", 1),
    ext(c"wp_content_type_manager_v1", 1),
    ext(c"wp_alpha_modifier_v1", 1),
    ext(c"wp_presentation", 2),
    ext(c"wp_fifo_manager_v1", 1),
    ext(c"wp_commit_timing_manager_v1", 1),
    ext(c"wp_tearing_control_manager_v1", 1),
    ext(c"wp_color_representation_manager_v1", 1),
    ext(c"zwp_idle_inhibit_manager_v1", 1),
    ext(c"ext_idle_notifier_v1", 2),
    ext(c"zwp_keyboard_shortcuts_inhibit_manager_v1", 1),
    ext(c"zwp_tablet_manager_v2", 2),
    ext(c"zwp_xwayland_keyboard_grab_manager_v1", 1),
    ext(c"xdg_toplevel_icon_manager_v1", 1),
    ext(c"xdg_toplevel_tag_manager_v1", 1),
    ext(c"xdg_wm_dialog_v1", 1),
    ext(c"xdg_session_manager_v1", 1),
    ext(c"xx_session_manager_v1", 1),
    ext(c"zxdg_exporter_v2", 1),
    ext(c"zxdg_importer_v2", 1),
    ext(c"ext_data_control_manager_v1", 1),
    ext(c"zwlr_data_control_manager_v1", 2),
    ext(c"wl_fixes", 1),
];

static INTEGRATION_DESCRIPTOR: WlcsIntegrationDescriptor = WlcsIntegrationDescriptor {
    version: 1,
    num_extensions: SUPPORTED_EXTENSIONS.len(),
    supported_extensions: SUPPORTED_EXTENSIONS.as_ptr(),
};

#[inline]
fn wl_fixed_to_f64(fixed: i32) -> f64 {
    f64::from(fixed) / 256.0
}

fn catch_ffi<R>(op: &'static str, fallback: R, f: impl FnOnce() -> R) -> R {
    match panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(value) => value,
        Err(_) => {
            error!(op, "WLCS FFI callback panicked.");
            fallback
        },
    }
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsPointer` pointer previously
/// returned by [`server_create_pointer`] that has not been destroyed and is not
/// concurrently accessed on another thread for the duration of this call.
unsafe extern "C" fn pointer_move_absolute(pointer: *mut WlcsPointer, x: i32, y: i32) {
    catch_ffi("pointer_move_absolute", (), || {
        if pointer.is_null() {
            return;
        }
        // SAFETY: `pointer` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `PointerObject` allocated via `Box::into_raw`, with exclusive access
        // for the duration of this call.
        let obj = unsafe { &mut *pointer.cast::<PointerObject>() };
        obj.inner
            .move_absolute(wl_fixed_to_f64(x), wl_fixed_to_f64(y));
    });
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsPointer` pointer previously
/// returned by [`server_create_pointer`] that has not been destroyed and is not
/// concurrently accessed on another thread for the duration of this call.
unsafe extern "C" fn pointer_move_relative(pointer: *mut WlcsPointer, dx: i32, dy: i32) {
    catch_ffi("pointer_move_relative", (), || {
        if pointer.is_null() {
            return;
        }
        // SAFETY: `pointer` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `PointerObject` allocated via `Box::into_raw`, with exclusive access
        // for the duration of this call.
        let obj = unsafe { &mut *pointer.cast::<PointerObject>() };
        obj.inner
            .move_relative(wl_fixed_to_f64(dx), wl_fixed_to_f64(dy));
    });
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsPointer` pointer previously
/// returned by [`server_create_pointer`] that has not been destroyed and is not
/// concurrently accessed on another thread for the duration of this call.
unsafe extern "C" fn pointer_button_up(pointer: *mut WlcsPointer, button: c_int) {
    catch_ffi("pointer_button_up", (), || {
        if pointer.is_null() {
            return;
        }
        // SAFETY: `pointer` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `PointerObject` allocated via `Box::into_raw`, with exclusive access
        // for the duration of this call.
        let obj = unsafe { &mut *pointer.cast::<PointerObject>() };
        obj.inner.button_up(button);
    });
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsPointer` pointer previously
/// returned by [`server_create_pointer`] that has not been destroyed and is not
/// concurrently accessed on another thread for the duration of this call.
unsafe extern "C" fn pointer_button_down(pointer: *mut WlcsPointer, button: c_int) {
    catch_ffi("pointer_button_down", (), || {
        if pointer.is_null() {
            return;
        }
        // SAFETY: `pointer` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `PointerObject` allocated via `Box::into_raw`, with exclusive access
        // for the duration of this call.
        let obj = unsafe { &mut *pointer.cast::<PointerObject>() };
        obj.inner.button_down(button);
    });
}

/// # Safety
///
/// The caller must pass either null or a `WlcsPointer` pointer previously
/// returned by [`server_create_pointer`] that has not yet been destroyed. After
/// this call returns, the pointer is invalidated and must never be used again.
unsafe extern "C" fn pointer_destroy(pointer: *mut WlcsPointer) {
    catch_ffi("pointer_destroy", (), || {
        if pointer.is_null() {
            return;
        }
        // SAFETY: `pointer` was checked non-null; by `# Safety` precondition it
        // was created by `Box::into_raw(Box::new(PointerObject { ... })).cast()`
        // (with `vtable` at offset 0 of `#[repr(C)] PointerObject`), has not
        // been freed, and ownership transfers exclusively to this `Box::from_raw`.
        let obj = unsafe { Box::from_raw(pointer.cast::<PointerObject>()) };
        obj.inner.destroy();
    });
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsTouch` pointer previously
/// returned by [`server_create_touch`] that has not been destroyed and is not
/// concurrently accessed on another thread for the duration of this call.
unsafe extern "C" fn touch_down(touch: *mut WlcsTouch, x: i32, y: i32) {
    catch_ffi("touch_down", (), || {
        if touch.is_null() {
            return;
        }
        // SAFETY: `touch` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `TouchObject` allocated via `Box::into_raw`, with exclusive access
        // for the duration of this call.
        let obj = unsafe { &mut *touch.cast::<TouchObject>() };
        // TODO: Switch back to `wl_fixed_to_f64` once upstream WLCS passes
        // `wl_fixed_t` (24.8 fixed-point) rather than raw integer pixels to
        // `WlcsTouch::touch_down` and `WlcsTouch::touch_move`.
        obj.inner.touch_down(f64::from(x), f64::from(y));
    });
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsTouch` pointer previously
/// returned by [`server_create_touch`] that has not been destroyed and is not
/// concurrently accessed on another thread for the duration of this call.
unsafe extern "C" fn touch_move(touch: *mut WlcsTouch, x: i32, y: i32) {
    catch_ffi("touch_move", (), || {
        if touch.is_null() {
            return;
        }
        // SAFETY: `touch` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `TouchObject` allocated via `Box::into_raw`, with exclusive access
        // for the duration of this call.
        let obj = unsafe { &mut *touch.cast::<TouchObject>() };
        // TODO: Switch back to `wl_fixed_to_f64` once upstream WLCS passes
        // `wl_fixed_t` (24.8 fixed-point) rather than raw integer pixels to
        // `WlcsTouch::touch_down` and `WlcsTouch::touch_move`.
        obj.inner.touch_move(f64::from(x), f64::from(y));
    });
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsTouch` pointer previously
/// returned by [`server_create_touch`] that has not been destroyed and is not
/// concurrently accessed on another thread for the duration of this call.
unsafe extern "C" fn touch_up(touch: *mut WlcsTouch) {
    catch_ffi("touch_up", (), || {
        if touch.is_null() {
            return;
        }
        // SAFETY: `touch` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `TouchObject` allocated via `Box::into_raw`, with exclusive access
        // for the duration of this call.
        let obj = unsafe { &mut *touch.cast::<TouchObject>() };
        obj.inner.touch_up();
    });
}

/// # Safety
///
/// The caller must pass either null or a `WlcsTouch` pointer previously
/// returned by [`server_create_touch`] that has not yet been destroyed. After
/// this call returns, the pointer is invalidated and must never be used again.
unsafe extern "C" fn touch_destroy(touch: *mut WlcsTouch) {
    catch_ffi("touch_destroy", (), || {
        if touch.is_null() {
            return;
        }
        // SAFETY: `touch` was checked non-null; by `# Safety` precondition it
        // was created by `Box::into_raw(Box::new(TouchObject { ... })).cast()`
        // (with `vtable` at offset 0 of `#[repr(C)] TouchObject`), has not been
        // freed, and ownership transfers exclusively to this `Box::from_raw`.
        let obj = unsafe { Box::from_raw(touch.cast::<TouchObject>()) };
        obj.inner.destroy();
    });
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsDisplayServer` pointer
/// previously returned by [`integration_create_server`] that has not been
/// destroyed and is not concurrently accessed on another thread for the
/// duration of this call.
unsafe extern "C" fn server_start(server: *mut WlcsDisplayServer) {
    catch_ffi("server_start", (), || {
        if server.is_null() {
            return;
        }
        // SAFETY: `server` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `ServerObject` allocated via `Box::into_raw`, with exclusive access
        // for the duration of this call.
        let obj = unsafe { &mut *server.cast::<ServerObject>() };
        obj.inner.start();
    });
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsDisplayServer` pointer
/// previously returned by [`integration_create_server`] that has not been
/// destroyed and is not concurrently accessed on another thread for the
/// duration of this call.
unsafe extern "C" fn server_stop(server: *mut WlcsDisplayServer) {
    catch_ffi("server_stop", (), || {
        if server.is_null() {
            return;
        }
        // SAFETY: `server` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `ServerObject` allocated via `Box::into_raw`, with exclusive access
        // for the duration of this call.
        let obj = unsafe { &mut *server.cast::<ServerObject>() };
        obj.inner.stop();
    });
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsDisplayServer` pointer
/// previously returned by [`integration_create_server`] that has not been
/// destroyed and is not concurrently mutated on another thread for the
/// duration of this call.
unsafe extern "C" fn server_create_client_socket(server: *mut WlcsDisplayServer) -> c_int {
    catch_ffi("server_create_client_socket", -1, || {
        if server.is_null() {
            return -1;
        }
        // SAFETY: `server` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `ServerObject` allocated via `Box::into_raw`, with no concurrent
        // mutation for the duration of this call.
        let obj = unsafe { &*server.cast::<ServerObject>() };
        obj.inner.create_client_socket().unwrap_or(-1)
    })
}

/// # Safety
///
/// The caller must pass:
/// - `server`: null or a live `WlcsDisplayServer` pointer previously returned
///   by [`integration_create_server`] with no concurrent mutation for this call.
/// - `client`: null or a live `libwayland-client` `wl_display*` valid for
///   `wl_display_roundtrip` and `wl_display_get_fd` for this call.
/// - `surface`: null or a live `libwayland-client` `wl_surface*` owned by
///   `client`, valid for `wl_proxy_get_id` for this call.
unsafe extern "C" fn server_position_window_absolute(
    server: *mut WlcsDisplayServer,
    client: *mut WlDisplay,
    surface: *mut WlSurface,
    x: c_int,
    y: c_int,
) {
    catch_ffi("server_position_window_absolute", (), || {
        if server.is_null() || client.is_null() || surface.is_null() {
            return;
        }
        // SAFETY: `client` was checked non-null and by `# Safety` precondition
        // is a live `libwayland-client` `wl_display*`; the background server
        // thread is running so `wl_display_roundtrip` completes without
        // deadlocking.
        let roundtrip_rc = unsafe { wl_display_roundtrip(client) };
        if roundtrip_rc < 0 {
            error!(
                roundtrip_rc,
                "wl_display_roundtrip failed in position_window_absolute."
            );
            return;
        }
        // SAFETY: `client` is a live `wl_display*` per `# Safety` precondition.
        let client_fd = unsafe { wl_display_get_fd(client) };
        if client_fd < 0 {
            return;
        }
        // SAFETY: `client_fd >= 0` was just returned by `wl_display_get_fd` on
        // the live `client` display, so the fd remains open for the duration of
        // this `fstat` call.
        let borrowed_fd = unsafe { BorrowedFd::borrow_raw(client_fd) };
        let Some(key) = ClientSocketKey::from_fd(borrowed_fd) else {
            return;
        };
        // SAFETY: `surface` was checked non-null and by `# Safety` precondition
        // is a live `wl_surface*` (`wl_proxy*` in `libwayland-client`).
        let surface_proto_id = unsafe { wl_proxy_get_id(surface.cast::<WlProxy>()) };

        // SAFETY: `server` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `ServerObject` allocated via `Box::into_raw`, with no concurrent
        // mutation for the duration of this call.
        let obj = unsafe { &*server.cast::<ServerObject>() };
        obj.inner
            .position_window_absolute(key, surface_proto_id, x, y);
    });
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsDisplayServer` pointer
/// previously returned by [`integration_create_server`] that has not been
/// destroyed and is not concurrently mutated on another thread for the
/// duration of this call.
///
/// If non-null is returned, ownership of the allocated `WlcsPointer` transfers
/// to the caller, who must eventually free it with its `destroy` callback.
unsafe extern "C" fn server_create_pointer(server: *mut WlcsDisplayServer) -> *mut WlcsPointer {
    catch_ffi("server_create_pointer", ptr::null_mut(), || {
        if server.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `server` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `ServerObject` allocated via `Box::into_raw`, with no concurrent
        // mutation for the duration of this call.
        let obj = unsafe { &*server.cast::<ServerObject>() };
        let Some(handle) = obj.inner.create_pointer() else {
            return ptr::null_mut();
        };
        let boxed = Box::new(PointerObject {
            vtable: WlcsPointer {
                version: 1,
                move_absolute: pointer_move_absolute,
                move_relative: pointer_move_relative,
                button_up: pointer_button_up,
                button_down: pointer_button_down,
                destroy: pointer_destroy,
            },
            inner: handle,
        });
        Box::into_raw(boxed).cast::<WlcsPointer>()
    })
}

/// # Safety
///
/// The caller must pass either null or a live `WlcsDisplayServer` pointer
/// previously returned by [`integration_create_server`] that has not been
/// destroyed and is not concurrently mutated on another thread for the
/// duration of this call.
///
/// If non-null is returned, ownership of the allocated `WlcsTouch` transfers
/// to the caller, who must eventually free it with its `destroy` callback.
unsafe extern "C" fn server_create_touch(server: *mut WlcsDisplayServer) -> *mut WlcsTouch {
    catch_ffi("server_create_touch", ptr::null_mut(), || {
        if server.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `server` was checked non-null; by `# Safety` precondition it
        // points to the offset-0 `vtable` field of a live `#[repr(C)]`
        // `ServerObject` allocated via `Box::into_raw`, with no concurrent
        // mutation for the duration of this call.
        let obj = unsafe { &*server.cast::<ServerObject>() };
        let Some(handle) = obj.inner.create_touch() else {
            return ptr::null_mut();
        };
        let boxed = Box::new(TouchObject {
            vtable: WlcsTouch {
                version: 1,
                touch_down,
                touch_move,
                touch_up,
                destroy: touch_destroy,
            },
            inner: handle,
        });
        Box::into_raw(boxed).cast::<WlcsTouch>()
    })
}

/// # Safety
///
/// The returned pointer refers to a `'static` immutable
/// `WlcsIntegrationDescriptor` valid for the entire lifetime of the loaded
/// module.
unsafe extern "C" fn server_get_descriptor(
    _server: *const WlcsDisplayServer,
) -> *const WlcsIntegrationDescriptor {
    ptr::from_ref(&INTEGRATION_DESCRIPTOR)
}

/// # Safety
///
/// `argc` and `argv` are currently ignored. If non-null is returned, ownership
/// of the allocated `WlcsDisplayServer` transfers to the caller, who must
/// eventually release it via [`integration_destroy_server`].
unsafe extern "C" fn integration_create_server(
    _argc: c_int,
    _argv: *const *const c_char,
) -> *mut WlcsDisplayServer {
    catch_ffi("integration_create_server", ptr::null_mut(), || {
        let boxed = Box::new(ServerObject {
            vtable: WlcsDisplayServer {
                version: 3,
                start: server_start,
                stop: server_stop,
                create_client_socket: server_create_client_socket,
                position_window_absolute: server_position_window_absolute,
                create_pointer: server_create_pointer,
                create_touch: server_create_touch,
                get_descriptor: server_get_descriptor,
                start_on_this_thread: None,
            },
            inner: WlcsServer::new(),
        });
        Box::into_raw(boxed).cast::<WlcsDisplayServer>()
    })
}

/// # Safety
///
/// The caller must pass either null or a `WlcsDisplayServer` pointer previously
/// returned by [`integration_create_server`] that has not yet been destroyed.
/// After this call returns, the pointer is invalidated and must never be used
/// again.
unsafe extern "C" fn integration_destroy_server(server: *mut WlcsDisplayServer) {
    catch_ffi("integration_destroy_server", (), || {
        if server.is_null() {
            return;
        }
        // SAFETY: `server` was checked non-null; by `# Safety` precondition it
        // was created by `Box::into_raw(Box::new(ServerObject { ... })).cast()`
        // (with `vtable` at offset 0 of `#[repr(C)] ServerObject`), has not
        // been freed, and ownership transfers exclusively to this `Box::from_raw`.
        let mut obj = unsafe { Box::from_raw(server.cast::<ServerObject>()) };
        obj.inner.stop();
    });
}

// SAFETY: `wlcs_server_integration` is the required C ABI entry point loaded
// via `dlsym` by the `wlcs` runner (see `wlcs/display_server.h`), and its
// `#[repr(C)]` layout matches `struct WlcsServerIntegration` version 1.
#[unsafe(no_mangle)]
pub static wlcs_server_integration: WlcsServerIntegration = WlcsServerIntegration {
    version: 1,
    create_server: integration_create_server,
    destroy_server: integration_destroy_server,
};
