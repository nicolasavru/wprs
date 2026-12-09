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

//! Raw C-ABI (`extern "C"`) exports for zero-dependency WebAssembly
//! instantiation (`WebAssembly.instantiateStreaming`).
//!
//! # Shared Foreign Caller Contract
//!
//! All exported `unsafe extern "C" fn` entry points in this module obey the
//! following ABI invariants on the foreign host side (JavaScript/WASM):
//! - Byte slices passed as `(ptr, len)` must either have `len == 0` (in which
//!   case `ptr` is never dereferenced) or satisfy `ptr != null`, `len <=
//!   isize::MAX`, and point to `len` readable initialized bytes within one live
//!   allocation for the duration of the call.
//! - Opaque handles (`*mut WebClientHandle` / `*mut TileDecodeWorkerHandle`)
//!   passed to mutating or destroying functions must either be null (rejected
//!   safely) or originate from the matching `*_new` constructor, remain live,
//!   and have no concurrent or overlapping accesses for the duration of the
//!   call. After `*_destroy`, the handle must never be used again.
//! - Returned read-only pointers into internal buffers remain valid only until
//!   the next mutating call on the same handle (or `*_destroy`).

use std::alloc::Layout;
use std::alloc::alloc;
use std::alloc::dealloc;
use std::ptr;
use std::slice;

use crate::client::WebClient;
use crate::client::WebClientConfig;
use crate::worker::TileDecodeWorker;

/// Alignment used by [`wprsc_web_alloc`] and [`wprsc_web_free`] so linear
/// memory buffers can be accessed as aligned typed arrays (`Uint32Array`, etc.).
const ABI_ALLOC_ALIGN: usize = 16;

/// Opaque FFI handle wrapping a [`WebClient`] and its last-returned buffers.
pub struct WebClientHandle {
    client: WebClient,
    last_outbound: Vec<u8>,
    last_action_json: Vec<u8>,
    last_error: String,
}

/// Opaque FFI handle wrapping a [`TileDecodeWorker`] for browser Web Workers.
pub struct TileDecodeWorkerHandle {
    worker: TileDecodeWorker,
    last_output_len: usize,
    last_error: String,
}

#[inline]
const fn combine_u64(lo: u32, hi: u32) -> u64 {
    ((hi as u64) << 32) | (lo as u64)
}

/// Converts a foreign `(ptr, len)` byte buffer into `&[u8]`.
///
/// # Safety
///
/// If `len > 0`, the caller must guarantee `ptr` is non-null, valid for reads
/// of `len` initialized bytes within a single live allocation, `len <=
/// isize::MAX as usize`, and the memory is not mutated for `'a`.
unsafe fn foreign_bytes<'a>(ptr: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() || len > isize::MAX as usize {
        return None;
    }
    // SAFETY:
    // Operation: `slice::from_raw_parts(ptr, len)`.
    // Evidence:
    // - `len > 0`, `ptr` was checked non-null above, and `u8` has alignment 1.
    // - `len <= isize::MAX as usize` was checked above.
    // - By this function's `# Safety` contract, `ptr` points to `len`
    //   initialized bytes in a single live allocation that is not mutated for `'a`.
    Some(unsafe { slice::from_raw_parts(ptr, len) })
}

/// Allocates `len` bytes aligned to 16 bytes in linear memory for host-to-WASM
/// transfers. Returns null if `len == 0` or allocation fails.
// SAFETY: Symbol name `wprsc_web_alloc` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(len, ABI_ALLOC_ALIGN) else {
        return ptr::null_mut();
    };
    // SAFETY:
    // Operation: `std::alloc::alloc(layout)`.
    // Evidence: `len > 0` guarantees non-zero layout size, and
    // `Layout::from_size_align` succeeded with power-of-two `ABI_ALLOC_ALIGN`.
    // Postcondition: returned non-null pointer owns a live allocation of
    // `layout` that must be freed via `wprsc_web_free(ptr, len)`.
    unsafe { alloc(layout) }
}

/// Frees a buffer previously allocated by [`wprsc_web_alloc`] with the same
/// `len`.
///
/// # Safety
///
/// If `ptr` is non-null and `len > 0`, `ptr` must have been returned by
/// `wprsc_web_alloc(len)` and must not be freed more than once or accessed
/// after this call.
// SAFETY: Symbol name `wprsc_web_free` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let Ok(layout) = Layout::from_size_align(len, ABI_ALLOC_ALIGN) else {
        return;
    };
    // SAFETY:
    // Operation: `std::alloc::dealloc(ptr, layout)`.
    // Evidence: `ptr` is non-null, `len > 0`, and by `# Safety` precondition
    // `ptr` was allocated by `wprsc_web_alloc(len)` with the exact same
    // `Layout::from_size_align(len, ABI_ALLOC_ALIGN)` and has not been freed.
    // Postcondition: ownership is consumed and the allocation is deallocated.
    unsafe { dealloc(ptr, layout) };
}

/// Constructs a new [`WebClientHandle`] from a JSON-encoded [`WebClientConfig`]
/// (or defaults when `config_len == 0`). Returns null on invalid config or init
/// failure.
///
/// # Safety
///
/// `(config_ptr, config_len)` must satisfy the module's foreign byte-slice
/// contract.
// SAFETY: Symbol name `wprsc_web_new` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_new(
    config_ptr: *const u8,
    config_len: usize,
) -> *mut WebClientHandle {
    // SAFETY: Caller upholds the foreign byte-slice contract for `(config_ptr, config_len)`.
    let Some(raw) = (unsafe { foreign_bytes(config_ptr, config_len) }) else {
        return ptr::null_mut();
    };
    let config: WebClientConfig = if raw.is_empty() {
        WebClientConfig::default()
    } else {
        match serde_json::from_slice(raw) {
            Ok(cfg) => cfg,
            Err(_) => return ptr::null_mut(),
        }
    };
    let Ok(client) = WebClient::new(config) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(WebClientHandle {
        client,
        last_outbound: Vec::new(),
        last_action_json: Vec::new(),
        last_error: String::new(),
    }))
}

/// Destroys a [`WebClientHandle`] allocated by [`wprsc_web_new`].
///
/// # Safety
///
/// `handle` must be null or a live, uniquely owned pointer returned by
/// [`wprsc_web_new`] that has not previously been destroyed.
// SAFETY: Symbol name `wprsc_web_destroy` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_destroy(handle: *mut WebClientHandle) {
    if handle.is_null() {
        return;
    }
    // SAFETY:
    // Operation: `Box::from_raw(handle)`.
    // Evidence: `handle` is non-null, and by `# Safety` precondition it was
    // created by `Box::into_raw` in `wprsc_web_new` and is uniquely owned.
    // Postcondition: the `WebClientHandle` is dropped and deallocated.
    drop(unsafe { Box::from_raw(handle) });
}

/// Returns a pointer to the UTF-8 error message from the last failed call on
/// `handle`.
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_last_error_ptr` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_last_error_ptr(handle: *const WebClientHandle) -> *const u8 {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return ptr::null();
    };
    h.last_error.as_ptr()
}

/// Returns the UTF-8 byte length of the last error message on `handle`.
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_last_error_len` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_last_error_len(handle: *const WebClientHandle) -> usize {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    h.last_error.len()
}

/// Queues the initial `wprs-proto` client handshake. Returns `0` on success or
/// `-1` on error.
///
/// # Safety
///
/// `handle` must be null or a valid, exclusively accessed [`WebClientHandle`].
// SAFETY: Symbol name `wprsc_web_start_handshake` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_start_handshake(handle: *mut WebClientHandle) -> i32 {
    // SAFETY: Caller guarantees `handle` is null or a live uniquely accessed handle.
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    h.last_error.clear();
    match h.client.start_handshake() {
        Ok(()) => 0,
        Err(err) => {
            h.last_error = format!("{err:#}");
            -1
        },
    }
}

/// Feeds inbound WebSocket binary bytes into the incremental protocol parser.
/// Returns `0` on success or `-1` on protocol/decode error.
///
/// # Safety
///
/// `handle` must be null or a valid, exclusively accessed [`WebClientHandle`],
/// and `(ptr, len)` must satisfy the foreign byte-slice contract.
// SAFETY: Symbol name `wprsc_web_feed_bytes` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_feed_bytes(
    handle: *mut WebClientHandle,
    ptr: *const u8,
    len: usize,
) -> i32 {
    // SAFETY: Caller guarantees `handle` is null or a live uniquely accessed handle.
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    // SAFETY: Caller upholds the foreign byte-slice contract for `(ptr, len)`.
    let Some(bytes) = (unsafe { foreign_bytes(ptr, len) }) else {
        h.last_error = "Invalid foreign byte buffer.".to_string();
        return -1;
    };
    h.last_error.clear();
    match h.client.feed_bytes(bytes) {
        Ok(()) => 0,
        Err(err) => {
            h.last_error = format!("{err:#}");
            -1
        },
    }
}

/// Drains queued outbound wire bytes into `handle`'s staging buffer and returns
/// their byte length (read pointer via [`wprsc_web_outbound_ptr`]).
///
/// # Safety
///
/// `handle` must be null or a valid, exclusively accessed [`WebClientHandle`].
// SAFETY: Symbol name `wprsc_web_take_outbound` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_take_outbound(handle: *mut WebClientHandle) -> usize {
    // SAFETY: Caller guarantees `handle` is null or a live uniquely accessed handle.
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    h.last_outbound = h.client.take_outbound();
    h.last_outbound.len()
}

/// Returns the pointer to the outbound byte slice staged by
/// [`wprsc_web_take_outbound`].
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_outbound_ptr` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_outbound_ptr(handle: *const WebClientHandle) -> *const u8 {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return ptr::null();
    };
    h.last_outbound.as_ptr()
}

/// Pops the next queued [`crate::client::ClientAction`] serialized as JSON into
/// `handle`'s staging buffer and returns its byte length (`0` when empty).
///
/// # Safety
///
/// `handle` must be null or a valid, exclusively accessed [`WebClientHandle`].
// SAFETY: Symbol name `wprsc_web_poll_action` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_poll_action(handle: *mut WebClientHandle) -> usize {
    // SAFETY: Caller guarantees `handle` is null or a live uniquely accessed handle.
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return 0;
    };
    h.last_action_json.clear();
    let Some(action) = h.client.poll_action() else {
        return 0;
    };
    match serde_json::to_vec(&action) {
        Ok(json) => {
            h.last_action_json = json;
            h.last_action_json.len()
        },
        Err(err) => {
            h.last_error = format!("Action serialization failed: {err}");
            0
        },
    }
}

/// Returns the pointer to the JSON action staged by [`wprsc_web_poll_action`].
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_action_ptr` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_action_ptr(handle: *const WebClientHandle) -> *const u8 {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return ptr::null();
    };
    h.last_action_json.as_ptr()
}

/// Pushes a JSON-encoded [`crate::client::ClientInput`] event from the browser.
/// Returns `0` on success or `-1` on error.
///
/// # Safety
///
/// `handle` must be null or a valid, exclusively accessed [`WebClientHandle`],
/// and `(ptr, len)` must satisfy the foreign byte-slice contract.
// SAFETY: Symbol name `wprsc_web_push_input` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_push_input(
    handle: *mut WebClientHandle,
    ptr: *const u8,
    len: usize,
) -> i32 {
    // SAFETY: Caller guarantees `handle` is null or a live uniquely accessed handle.
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    // SAFETY: Caller upholds the foreign byte-slice contract for `(ptr, len)`.
    let Some(raw) = (unsafe { foreign_bytes(ptr, len) }) else {
        h.last_error = "Invalid input buffer.".to_string();
        return -1;
    };
    h.last_error.clear();
    let input = match serde_json::from_slice(raw) {
        Ok(val) => val,
        Err(err) => {
            h.last_error = format!("Invalid ClientInput JSON: {err}");
            return -1;
        },
    };
    match h.client.push_input(input) {
        Ok(()) => 0,
        Err(err) => {
            h.last_error = format!("{err:#}");
            -1
        },
    }
}

/// Returns a zero-copy pointer to a surface's tightly packed BGRA8 pixel
/// buffer (or null if unmapped).
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_surface_pixels_ptr` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_surface_pixels_ptr(
    handle: *const WebClientHandle,
    client_id_lo: u32,
    client_id_hi: u32,
    surface_id_lo: u32,
    surface_id_hi: u32,
) -> *const u8 {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return ptr::null();
    };
    let cid = combine_u64(client_id_lo, client_id_hi);
    let sid = combine_u64(surface_id_lo, surface_id_hi);
    h.client
        .surface_pixels(cid, sid)
        .map_or(ptr::null(), <[u8]>::as_ptr)
}

/// Returns the byte length of a surface's tightly packed BGRA8 pixel buffer.
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_surface_pixels_len` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_surface_pixels_len(
    handle: *const WebClientHandle,
    client_id_lo: u32,
    client_id_hi: u32,
    surface_id_lo: u32,
    surface_id_hi: u32,
) -> usize {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    let cid = combine_u64(client_id_lo, client_id_hi);
    let sid = combine_u64(surface_id_lo, surface_id_hi);
    h.client.surface_pixels(cid, sid).map_or(0, <[u8]>::len)
}

/// Returns a zero-copy pointer to the active custom cursor surface's BGRA8
/// pixel buffer.
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_cursor_pixels_ptr` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_cursor_pixels_ptr(handle: *const WebClientHandle) -> *const u8 {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return ptr::null();
    };
    h.client.cursor_pixels().map_or(ptr::null(), <[u8]>::as_ptr)
}

/// Returns the byte length of the active custom cursor surface's BGRA8 pixels.
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_cursor_pixels_len` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_cursor_pixels_len(handle: *const WebClientHandle) -> usize {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    h.client.cursor_pixels().map_or(0, <[u8]>::len)
}

/// Returns a zero-copy pointer to a retained `VideoFrame` AV1 OBU payload.
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_video_payload_ptr` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_video_payload_ptr(
    handle: *const WebClientHandle,
    payload_id_lo: u32,
    payload_id_hi: u32,
) -> *const u8 {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return ptr::null();
    };
    let pid = combine_u64(payload_id_lo, payload_id_hi);
    h.client
        .video_payload(pid)
        .map_or(ptr::null(), <[u8]>::as_ptr)
}

/// Returns the byte length of a retained `VideoFrame` AV1 OBU payload.
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_video_payload_len` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_video_payload_len(
    handle: *const WebClientHandle,
    payload_id_lo: u32,
    payload_id_hi: u32,
) -> usize {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    let pid = combine_u64(payload_id_lo, payload_id_hi);
    h.client.video_payload(pid).map_or(0, <[u8]>::len)
}

/// Releases a retained `VideoFrame` payload after the browser consumes it.
///
/// # Safety
///
/// `handle` must be null or a valid, exclusively accessed [`WebClientHandle`].
// SAFETY: Symbol name `wprsc_web_release_video_payload` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_release_video_payload(
    handle: *mut WebClientHandle,
    payload_id_lo: u32,
    payload_id_hi: u32,
) {
    // SAFETY: Caller guarantees `handle` is null or a live uniquely accessed handle.
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return;
    };
    h.client
        .release_video_payload(combine_u64(payload_id_lo, payload_id_hi));
}

/// Returns a pointer to the most recently received remote clipboard payload.
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_clipboard_data_ptr` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_clipboard_data_ptr(handle: *const WebClientHandle) -> *const u8 {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return ptr::null();
    };
    h.client.latest_clipboard_bytes().as_ptr()
}

/// Returns the byte length of the most recently received remote clipboard
/// payload.
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_clipboard_data_len` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_clipboard_data_len(handle: *const WebClientHandle) -> usize {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    h.client.latest_clipboard_bytes().len()
}

/// Publishes browser clipboard bytes (`mime_ptr`/`mime_len` UTF-8 MIME type and
/// `data_ptr`/`data_len` payload) to `wprsd`. Returns `1` if offered, `0` if
/// deduplicated/ignored, or `-1` on error.
///
/// # Safety
///
/// `handle` must be null or a valid, exclusively accessed [`WebClientHandle`],
/// and both `(mime_ptr, mime_len)` and `(data_ptr, data_len)` must satisfy the
/// foreign byte-slice contract.
// SAFETY: Symbol name `wprsc_web_publish_clipboard` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_publish_clipboard(
    handle: *mut WebClientHandle,
    mime_ptr: *const u8,
    mime_len: usize,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    // SAFETY: Caller guarantees `handle` is null or a live uniquely accessed handle.
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    // SAFETY: Caller upholds the foreign byte-slice contract for `(mime_ptr, mime_len)`.
    let Some(mime_bytes) = (unsafe { foreign_bytes(mime_ptr, mime_len) }) else {
        h.last_error = "Invalid clipboard MIME buffer.".to_string();
        return -1;
    };
    // SAFETY: Caller upholds the foreign byte-slice contract for `(data_ptr, data_len)`.
    let Some(data_bytes) = (unsafe { foreign_bytes(data_ptr, data_len) }) else {
        h.last_error = "Invalid clipboard data buffer.".to_string();
        return -1;
    };
    let Ok(mime) = std::str::from_utf8(mime_bytes) else {
        h.last_error = "Clipboard MIME type is not valid UTF-8.".to_string();
        return -1;
    };
    h.last_error.clear();
    match h.client.publish_clipboard(mime, data_bytes.to_vec()) {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(err) => {
            h.last_error = format!("{err:#}");
            -1
        },
    }
}

/// Returns a pointer to the packed binary worker tile-job batch for the active
/// parallel decode frame.
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_parallel_jobs_ptr` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_parallel_jobs_ptr(handle: *const WebClientHandle) -> *const u8 {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return ptr::null();
    };
    h.client
        .pending_parallel_jobs()
        .map_or(ptr::null(), <[u8]>::as_ptr)
}

/// Returns the byte length of the packed binary worker tile-job batch.
///
/// # Safety
///
/// `handle` must be null or a valid live [`WebClientHandle`] pointer with no
/// concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_parallel_jobs_len` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_parallel_jobs_len(handle: *const WebClientHandle) -> usize {
    // SAFETY: Caller guarantees `handle` is null or a valid live handle without concurrent mutation.
    let Some(h) = (unsafe { handle.as_ref() }) else {
        return 0;
    };
    h.client.pending_parallel_jobs().map_or(0, <[u8]>::len)
}

/// Finalizes a pending parallel Web Worker decode frame with the packed decoded
/// tile batch. Returns `0` on success or `-1` on error.
///
/// # Safety
///
/// `handle` must be null or a valid, exclusively accessed [`WebClientHandle`],
/// and `(decoded_ptr, decoded_len)` must satisfy the foreign byte-slice
/// contract.
// SAFETY: Symbol name `wprsc_web_finish_parallel_frame` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_finish_parallel_frame(
    handle: *mut WebClientHandle,
    job_id_lo: u32,
    job_id_hi: u32,
    decoded_ptr: *const u8,
    decoded_len: usize,
) -> i32 {
    // SAFETY: Caller guarantees `handle` is null or a live uniquely accessed handle.
    let Some(h) = (unsafe { handle.as_mut() }) else {
        return -1;
    };
    // SAFETY: Caller upholds the foreign byte-slice contract for `(decoded_ptr, decoded_len)`.
    let Some(decoded) = (unsafe { foreign_bytes(decoded_ptr, decoded_len) }) else {
        h.last_error = "Invalid decoded parallel batch buffer.".to_string();
        return -1;
    };
    h.last_error.clear();
    let job_id = combine_u64(job_id_lo, job_id_hi);
    match h.client.finish_parallel_frame(job_id, decoded) {
        Ok(()) => 0,
        Err(err) => {
            h.last_error = format!("{err:#}");
            -1
        },
    }
}

/// Creates a reusable pure-Rust single-tile decoder for a browser Web Worker.
// SAFETY: Symbol name `wprsc_web_worker_new` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_worker_new() -> *mut TileDecodeWorkerHandle {
    let Ok(worker) = TileDecodeWorker::new() else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(TileDecodeWorkerHandle {
        worker,
        last_output_len: 0,
        last_error: String::new(),
    }))
}

/// Destroys a [`TileDecodeWorkerHandle`] created by [`wprsc_web_worker_new`].
///
/// # Safety
///
/// `worker` must be null or a live, uniquely owned pointer returned by
/// [`wprsc_web_worker_new`] that has not previously been destroyed.
// SAFETY: Symbol name `wprsc_web_worker_destroy` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_worker_destroy(worker: *mut TileDecodeWorkerHandle) {
    if worker.is_null() {
        return;
    }
    // SAFETY:
    // Operation: `Box::from_raw(worker)`.
    // Evidence: `worker` is non-null, and by `# Safety` precondition it was
    // created by `Box::into_raw` in `wprsc_web_worker_new` and is uniquely owned.
    // Postcondition: the `TileDecodeWorkerHandle` is dropped and deallocated.
    drop(unsafe { Box::from_raw(worker) });
}

/// Decodes one binary worker tile job into `worker`'s internal BGRA buffer.
/// Returns the decoded byte length (`>= 0`) on success or `-1` on error.
///
/// # Safety
///
/// `worker` must be null or a valid, exclusively accessed
/// [`TileDecodeWorkerHandle`], and `(job_ptr, job_len)` must satisfy the
/// foreign byte-slice contract.
// SAFETY: Symbol name `wprsc_web_worker_decode_tile` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_worker_decode_tile(
    worker: *mut TileDecodeWorkerHandle,
    job_ptr: *const u8,
    job_len: usize,
) -> i32 {
    // SAFETY: Caller guarantees `worker` is null or a live uniquely accessed handle.
    let Some(w) = (unsafe { worker.as_mut() }) else {
        return -1;
    };
    // SAFETY: Caller upholds the foreign byte-slice contract for `(job_ptr, job_len)`.
    let Some(job) = (unsafe { foreign_bytes(job_ptr, job_len) }) else {
        w.last_error = "Invalid worker job buffer.".to_string();
        return -1;
    };
    w.last_error.clear();
    match w.worker.decode_tile_job(job) {
        Ok((_, _, pixels)) => {
            w.last_output_len = pixels.len();
            i32::try_from(pixels.len()).unwrap_or(-1)
        },
        Err(err) => {
            w.last_output_len = 0;
            w.last_error = format!("{err:#}");
            -1
        },
    }
}

/// Returns a pointer to the worker's last decoded BGRA pixel buffer.
///
/// # Safety
///
/// `worker` must be null or a valid live [`TileDecodeWorkerHandle`] pointer
/// with no concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_worker_output_ptr` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_worker_output_ptr(
    worker: *const TileDecodeWorkerHandle,
) -> *const u8 {
    // SAFETY: Caller guarantees `worker` is null or a valid live handle without concurrent mutation.
    let Some(w) = (unsafe { worker.as_ref() }) else {
        return ptr::null();
    };
    if w.last_output_len == 0 {
        return ptr::null();
    }
    w.worker.output_pixels().as_ptr()
}

/// Returns a pointer to the worker's last UTF-8 error message.
///
/// # Safety
///
/// `worker` must be null or a valid live [`TileDecodeWorkerHandle`] pointer
/// with no concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_worker_last_error_ptr` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_worker_last_error_ptr(
    worker: *const TileDecodeWorkerHandle,
) -> *const u8 {
    // SAFETY: Caller guarantees `worker` is null or a valid live handle without concurrent mutation.
    let Some(w) = (unsafe { worker.as_ref() }) else {
        return ptr::null();
    };
    w.last_error.as_ptr()
}

/// Returns the byte length of the worker's last UTF-8 error message.
///
/// # Safety
///
/// `worker` must be null or a valid live [`TileDecodeWorkerHandle`] pointer
/// with no concurrent mutable access.
// SAFETY: Symbol name `wprsc_web_worker_last_error_len` is unique across the linked WASM module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_worker_last_error_len(
    worker: *const TileDecodeWorkerHandle,
) -> usize {
    // SAFETY: Caller guarantees `worker` is null or a valid live handle without concurrent mutation.
    let Some(w) = (unsafe { worker.as_ref() }) else {
        return 0;
    };
    w.last_error.len()
}

#[cfg(test)]
#[path = "ffi_tests.rs"]
mod tests;
