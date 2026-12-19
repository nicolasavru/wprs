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

//! Raw C-ABI exports for zero-`wasm-bindgen` browser instantiation, backed by
//! a safe monotonic `u32` handle table (`U54`) and strict slice-boundary
//! safety contracts (`U53`).
//!
//! All `*_ptr` getters return `ptr::null()` when empty (`len == 0`). Returned
//! linear-memory views remain valid only until the next mutating FFI call on
//! the same handle or any WASM allocation call that can trigger `memory.grow`
//! (detaching JavaScript `ArrayBuffer` views).

use std::alloc::Layout;
use std::alloc::alloc;
use std::alloc::dealloc;
use std::collections::BTreeMap;
use std::ptr;
use std::slice;
use std::sync::Mutex;
use std::sync::PoisonError;

use crate::client::ClientInput;
use crate::client::WebClient;
use crate::client::WebClientConfig;
use crate::worker::TileDecodeWorker;

const ALLOC_ALIGN: usize = 16;

/// Opaque non-zero client handle (`0` denotes an invalid or freed handle).
pub type ClientHandle = u32;

/// Opaque non-zero worker handle (`0` denotes an invalid or freed handle).
pub type WorkerHandle = u32;

const fn assert_send<T: Send>() {}
const _: () = {
    assert_send::<WebClient>();
    assert_send::<TileDecodeWorker>();
};

struct HandleTable<T> {
    next_id: u32,
    entries: BTreeMap<u32, Box<T>>,
}

impl<T> HandleTable<T> {
    const fn new() -> Self {
        Self {
            next_id: 1,
            entries: BTreeMap::new(),
        }
    }

    fn insert(&mut self, value: T) -> u32 {
        // Reserve `0` as the invalid sentinel and avoid wrap collision.
        loop {
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            if self.next_id == 0 {
                self.next_id = 1;
            }
            if id != 0 && !self.entries.contains_key(&id) {
                self.entries.insert(id, Box::new(value));
                return id;
            }
        }
    }

    #[inline]
    fn get(&self, id: u32) -> Option<&T> {
        (id != 0)
            .then(|| self.entries.get(&id).map(Box::as_ref))
            .flatten()
    }

    #[inline]
    fn get_mut(&mut self, id: u32) -> Option<&mut T> {
        (id != 0)
            .then(|| self.entries.get_mut(&id).map(Box::as_mut))
            .flatten()
    }

    fn remove(&mut self, id: u32) -> Option<Box<T>> {
        (id != 0).then(|| self.entries.remove(&id)).flatten()
    }
}

/// FFI wrapper holding a [`WebClient`] plus single-slot linear-memory staging
/// buffers for zero-copy JS `Uint8Array` views.
struct FfiClient {
    inner: WebClient,
    last_outbound: Vec<u8>,
    last_interactive_outbound: Vec<u8>,
    last_bulk_chunk: Vec<u8>,
    last_action_json: Vec<u8>,
    last_error: Vec<u8>,
}

impl FfiClient {
    fn new(inner: WebClient) -> Self {
        Self {
            inner,
            last_outbound: Vec::new(),
            last_interactive_outbound: Vec::new(),
            last_bulk_chunk: Vec::new(),
            last_action_json: Vec::new(),
            last_error: Vec::new(),
        }
    }

    fn record_error(&mut self, err: impl std::fmt::Display) -> i32 {
        self.last_error = format!("{err:#}").into_bytes();
        -1
    }
}

/// FFI wrapper holding a [`TileDecodeWorker`] plus its last decoded metadata
/// for zero-copy JS reads directly out of `inner.last_pixels()`.
struct FfiWorker {
    inner: TileDecodeWorker,
    last_tile_idx: u32,
    last_rect: [u32; 4],
    last_error: Vec<u8>,
}

impl FfiWorker {
    fn new(inner: TileDecodeWorker) -> Self {
        Self {
            inner,
            last_tile_idx: 0,
            last_rect: [0; 4],
            last_error: Vec::new(),
        }
    }

    fn record_error(&mut self, err: impl std::fmt::Display) -> i32 {
        self.last_error = format!("{err:#}").into_bytes();
        -1
    }
}

static CLIENTS: Mutex<HandleTable<FfiClient>> = Mutex::new(HandleTable::new());
static WORKERS: Mutex<HandleTable<FfiWorker>> = Mutex::new(HandleTable::new());

fn with_client<R>(handle: ClientHandle, default: R, f: impl FnOnce(&FfiClient) -> R) -> R {
    let guard = CLIENTS.lock().unwrap_or_else(PoisonError::into_inner);
    match guard.get(handle) {
        Some(client) => f(client),
        None => default,
    }
}

fn with_client_mut<R>(handle: ClientHandle, default: R, f: impl FnOnce(&mut FfiClient) -> R) -> R {
    let mut guard = CLIENTS.lock().unwrap_or_else(PoisonError::into_inner);
    match guard.get_mut(handle) {
        Some(client) => f(client),
        None => default,
    }
}

fn with_worker<R>(handle: WorkerHandle, default: R, f: impl FnOnce(&FfiWorker) -> R) -> R {
    let guard = WORKERS.lock().unwrap_or_else(PoisonError::into_inner);
    match guard.get(handle) {
        Some(worker) => f(worker),
        None => default,
    }
}

fn with_worker_mut<R>(handle: WorkerHandle, default: R, f: impl FnOnce(&mut FfiWorker) -> R) -> R {
    let mut guard = WORKERS.lock().unwrap_or_else(PoisonError::into_inner);
    match guard.get_mut(handle) {
        Some(worker) => f(worker),
        None => default,
    }
}

#[inline]
fn non_empty_ptr(slice: &[u8]) -> *const u8 {
    if slice.is_empty() {
        ptr::null()
    } else {
        slice.as_ptr()
    }
}

/// Validates a caller-supplied `(ptr, len)` byte slice.
///
/// # Safety
/// If `len > 0`, `ptr` must be non-null and valid for reads of `len`
/// initialized bytes for the duration of the FFI call, not mutated by any
/// other thread or alias, and disjoint from all internal WASM client buffers.
#[inline]
unsafe fn read_slice<'a>(ptr: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller upholds non-null validity, initialization, immutability,
    // and disjointness for `len` bytes (`u8` alignment is 1).
    Some(unsafe { slice::from_raw_parts(ptr, len) })
}

/// Allocates `size` 16-byte-aligned **uninitialized** bytes in linear memory
/// so JavaScript can copy input payloads into WASM.
///
/// Callers MUST initialize all bytes they intend to pass to any read FFI
/// function before calling it, and MUST re-read `wasm.memory.buffer` after
/// calling `wprsc_web_alloc` because linear memory growth detaches existing JS
/// `TypedArray` views. Returns null when `size == 0` or allocation fails.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(size, ALLOC_ALIGN) else {
        return ptr::null_mut();
    };
    // SAFETY: `size > 0` and `ALLOC_ALIGN` is a non-zero power of two.
    unsafe { alloc(layout) }
}

/// Frees a buffer previously allocated with [`wprsc_web_alloc`].
///
/// # Safety
/// `ptr` must either be null (when `size == 0`) or have been returned by
/// [`wprsc_web_alloc`] with the exact same `size` and not yet freed.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_dealloc(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(size, ALLOC_ALIGN) {
        // SAFETY: Caller guarantees `ptr` came from `wprsc_web_alloc(size)`
        // with matching `ALLOC_ALIGN` and has not been freed.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Creates a new [`WebClient`] configured from a UTF-8 JSON [`WebClientConfig`]
/// (or defaults when `cfg_len == 0`). Returns a non-zero handle or `0` on error.
///
/// # Safety
/// If `cfg_len > 0`, `cfg_ptr` must be valid for reads of `cfg_len` initialized
/// bytes, not concurrently mutated, and disjoint from internal WASM buffers.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_client_new(cfg_ptr: *const u8, cfg_len: usize) -> ClientHandle {
    // SAFETY: Forwarded from function precondition.
    let Some(bytes) = (unsafe { read_slice(cfg_ptr, cfg_len) }) else {
        return 0;
    };
    let config: WebClientConfig = if bytes.is_empty() {
        WebClientConfig::default()
    } else {
        match serde_json::from_slice(bytes) {
            Ok(c) => c,
            Err(_) => return 0,
        }
    };
    let Ok(inner) = WebClient::new(config) else {
        return 0;
    };
    CLIENTS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(FfiClient::new(inner))
}

/// Resets an existing client for an in-tab reconnect while preserving its warm
/// S3-FIFO `ClientTileCache` and session token (`9d` / `R7`).
///
/// # Safety
/// If `cfg_len > 0`, `cfg_ptr` must be valid for reads of `cfg_len` initialized
/// bytes, not concurrently mutated, and disjoint from internal WASM buffers.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_reset_for_reconnect(
    handle: ClientHandle,
    cfg_ptr: *const u8,
    cfg_len: usize,
) -> i32 {
    // SAFETY: Forwarded from function precondition.
    let Some(bytes) = (unsafe { read_slice(cfg_ptr, cfg_len) }) else {
        return -1;
    };
    let config: WebClientConfig = if bytes.is_empty() {
        WebClientConfig::default()
    } else {
        match serde_json::from_slice(bytes) {
            Ok(c) => c,
            Err(err) => {
                return with_client_mut(handle, -1, |c| c.record_error(err));
            },
        }
    };
    with_client_mut(handle, -1, |c| {
        c.last_outbound.clear();
        c.last_bulk_chunk.clear();
        c.last_action_json.clear();
        c.last_error.clear();
        match c.inner.reset_for_reconnect(config) {
            Ok(()) => 0,
            Err(err) => c.record_error(err),
        }
    })
}

/// Frees a client handle returned by [`wprsc_web_client_new`]. Invalid or
/// already-freed handles are safely ignored.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_client_free(handle: ClientHandle) {
    CLIENTS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(handle);
}

/// Queues the initial binary `ClientHandshake` onto the outbound buffer.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_start_handshake(handle: ClientHandle) -> i32 {
    with_client_mut(handle, -1, |c| match c.inner.start_handshake() {
        Ok(()) => 0,
        Err(err) => c.record_error(err),
    })
}

/// Feeds incoming transport bytes into the client wire reader.
///
/// # Safety
/// If `len > 0`, `ptr` must be valid for reads of `len` initialized bytes, not
/// concurrently mutated, and disjoint from internal WASM client buffers.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_feed_bytes(
    handle: ClientHandle,
    ptr: *const u8,
    len: usize,
) -> i32 {
    // SAFETY: Forwarded from function precondition.
    let Some(bytes) = (unsafe { read_slice(ptr, len) }) else {
        return -1;
    };
    with_client_mut(handle, -1, |c| match c.inner.feed_bytes(bytes) {
        Ok(()) => 0,
        Err(err) => c.record_error(err),
    })
}

/// Feeds incoming wire bytes for a WebTransport transport lane
/// (`0 = Primary`, `1 = Interactive`, `2 = Bulk`).
///
/// # Safety
/// If `len > 0`, `ptr` must be valid for reads of `len` initialized bytes, not
/// concurrently mutated, and disjoint from internal WASM client buffers.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_feed_lane_bytes(
    handle: ClientHandle,
    lane: u32,
    ptr: *const u8,
    len: usize,
) -> i32 {
    // SAFETY: Forwarded from function precondition.
    let Some(bytes) = (unsafe { read_slice(ptr, len) }) else {
        return -1;
    };
    let Ok(lane_u8) = u8::try_from(lane) else {
        return with_client_mut(handle, -1, |c| c.record_error("Invalid transport lane."));
    };
    with_client_mut(handle, -1, |c| {
        match c.inner.feed_lane_bytes(lane_u8, bytes) {
            Ok(()) => 0,
            Err(err) => c.record_error(err),
        }
    })
}

/// Pushes a UTF-8 JSON low-frequency [`ClientInput`] control message.
///
/// # Safety
/// If `len > 0`, `ptr` must be valid for reads of `len` initialized bytes, not
/// concurrently mutated, and disjoint from internal WASM client buffers.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_push_input_json(
    handle: ClientHandle,
    ptr: *const u8,
    len: usize,
) -> i32 {
    // SAFETY: Forwarded from function precondition.
    let Some(bytes) = (unsafe { read_slice(ptr, len) }) else {
        return -1;
    };
    let input: ClientInput = match serde_json::from_slice(bytes) {
        Ok(i) => i,
        Err(err) => {
            return with_client_mut(handle, -1, |c| c.record_error(err));
        },
    };
    with_client_mut(handle, -1, |c| match c.inner.push_input(input) {
        Ok(()) => 0,
        Err(err) => c.record_error(err),
    })
}

// Direct numeric high-frequency input exports (`G6`, zero JSON overhead).

// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_pointer_motion(handle: ClientHandle, x: f64, y: f64) -> i32 {
    with_client_mut(handle, -1, |c| match c.inner.pointer_motion(x, y) {
        Ok(()) => 0,
        Err(err) => c.record_error(err),
    })
}

// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_pointer_button(
    handle: ClientHandle,
    x: f64,
    y: f64,
    button: u32,
    pressed: u32,
) -> i32 {
    with_client_mut(handle, -1, |c| {
        match c.inner.pointer_button(x, y, button, pressed != 0) {
            Ok(()) => 0,
            Err(err) => c.record_error(err),
        }
    })
}

// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_pointer_axis(
    handle: ClientHandle,
    x: f64,
    y: f64,
    dx: f64,
    dy: f64,
    v120_x: i32,
    v120_y: i32,
    discrete: u32,
    stop_x: u32,
    stop_y: u32,
) -> i32 {
    with_client_mut(handle, -1, |c| {
        match c.inner.pointer_axis(
            x,
            y,
            dx,
            dy,
            v120_x,
            v120_y,
            discrete != 0,
            stop_x != 0,
            stop_y != 0,
        ) {
            Ok(()) => 0,
            Err(err) => c.record_error(err),
        }
    })
}

// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_pointer_relative_motion(
    handle: ClientHandle,
    utime_us_lo: u32,
    utime_us_hi: u32,
    dx: f64,
    dy: f64,
    dx_unaccel: f64,
    dy_unaccel: f64,
) -> i32 {
    let utime_us = u64::from(utime_us_lo) | (u64::from(utime_us_hi) << 32);
    with_client_mut(handle, -1, |c| {
        match c
            .inner
            .pointer_relative_motion(utime_us, dx, dy, dx_unaccel, dy_unaccel)
        {
            Ok(()) => 0,
            Err(err) => c.record_error(err),
        }
    })
}

// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_pointer_leave(handle: ClientHandle) -> i32 {
    with_client_mut(handle, -1, |c| match c.inner.pointer_leave() {
        Ok(()) => 0,
        Err(err) => c.record_error(err),
    })
}

// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_keyboard_key(
    handle: ClientHandle,
    evdev_code: u32,
    pressed: u32,
) -> i32 {
    with_client_mut(handle, -1, |c| {
        match c.inner.keyboard_key(evdev_code, pressed != 0) {
            Ok(()) => 0,
            Err(err) => c.record_error(err),
        }
    })
}

// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_keyboard_modifiers(
    handle: ClientHandle,
    depressed: u32,
    latched: u32,
    locked: u32,
    group: u32,
) -> i32 {
    with_client_mut(handle, -1, |c| {
        match c
            .inner
            .keyboard_modifiers(depressed, latched, locked, group)
        {
            Ok(()) => 0,
            Err(err) => c.record_error(err),
        }
    })
}

// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_frame_ack(handle: ClientHandle, seq_lo: u32, seq_hi: u32) -> i32 {
    let seq = u64::from(seq_lo) | (u64::from(seq_hi) << 32);
    with_client_mut(handle, -1, |c| match c.inner.frame_ack(seq) {
        Ok(()) => 0,
        Err(err) => c.record_error(err),
    })
}

// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_heartbeat(handle: ClientHandle, seq_lo: u32, seq_hi: u32) -> i32 {
    let seq = u64::from(seq_lo) | (u64::from(seq_hi) << 32);
    with_client_mut(handle, -1, |c| match c.inner.heartbeat(seq) {
        Ok(()) => 0,
        Err(err) => c.record_error(err),
    })
}

/// Publishes local browser clipboard content (`mime_ptr/mime_len` UTF-8 +
/// `data_ptr/data_len` bytes). Returns `1` if offered, `0` if echo-suppressed,
/// or `-1` on error.
///
/// # Safety
/// Both `(mime_ptr, mime_len)` and `(data_ptr, data_len)` must be valid for
/// reads of their respective initialized lengths, not concurrently mutated,
/// and disjoint from internal WASM client buffers.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_publish_clipboard(
    handle: ClientHandle,
    mime_ptr: *const u8,
    mime_len: usize,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    // SAFETY: Forwarded from function preconditions.
    let Some(mime_bytes) = (unsafe { read_slice(mime_ptr, mime_len) }) else {
        return -1;
    };
    let Ok(mime) = std::str::from_utf8(mime_bytes) else {
        return with_client_mut(handle, -1, |c| {
            c.record_error("Clipboard MIME type is not valid UTF-8.")
        });
    };
    // SAFETY: Forwarded from function preconditions.
    let Some(data_bytes) = (unsafe { read_slice(data_ptr, data_len) }) else {
        return -1;
    };
    let data = data_bytes.to_vec();
    with_client_mut(handle, -1, |c| {
        match c.inner.publish_clipboard(mime, data) {
            Ok(true) => 1,
            Ok(false) => 0,
            Err(err) => c.record_error(err),
        }
    })
}

/// Publishes multiple simultaneous MIME entries packed in binary format:
/// `[count: u32 LE]` followed by `count` entries of
/// `[mime_len: u32 LE][mime_utf8][data_len: u32 LE][data_bytes]`.
/// Returns `1` if offered, `0` if echo-suppressed, or `-1` on error.
///
/// # Safety
/// If `len > 0`, `ptr` must be valid for reads of `len` initialized bytes, not
/// concurrently mutated, and disjoint from internal WASM client buffers.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_publish_clipboard_multi(
    handle: ClientHandle,
    ptr: *const u8,
    len: usize,
) -> i32 {
    // SAFETY: Forwarded from function precondition.
    let Some(buf) = (unsafe { read_slice(ptr, len) }) else {
        return -1;
    };
    if buf.len() < 4 {
        return with_client_mut(handle, -1, |c| {
            c.record_error("Truncated multi-MIME clipboard header.")
        });
    }
    let count = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if count > 16 {
        return with_client_mut(handle, -1, |c| {
            c.record_error("Multi-MIME clipboard entry count exceeds 16.")
        });
    }
    let mut pos = 4usize;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        if buf.len() - pos < 4 {
            return with_client_mut(handle, -1, |c| {
                c.record_error("Truncated multi-MIME clipboard MIME length.")
            });
        }
        let mime_len =
            u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        pos += 4;
        if buf.len() - pos < mime_len + 4 {
            return with_client_mut(handle, -1, |c| {
                c.record_error("Truncated multi-MIME clipboard entry.")
            });
        }
        let Ok(mime) = std::str::from_utf8(&buf[pos..pos + mime_len]) else {
            return with_client_mut(handle, -1, |c| {
                c.record_error("Clipboard MIME type is not valid UTF-8.")
            });
        };
        pos += mime_len;
        let data_len =
            u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        pos += 4;
        if buf.len() - pos < data_len {
            return with_client_mut(handle, -1, |c| {
                c.record_error("Truncated multi-MIME clipboard payload.")
            });
        }
        entries.push((mime.to_string(), buf[pos..pos + data_len].to_vec()));
        pos += data_len;
    }
    with_client_mut(handle, -1, |c| {
        match c.inner.publish_clipboard_entries(entries) {
            Ok(true) => 1,
            Ok(false) => 0,
            Err(err) => c.record_error(err),
        }
    })
}

/// Drains queued interactive/primary outbound wire bytes into the staging
/// buffer and returns their byte length (`0` when empty).
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_take_outbound(handle: ClientHandle) -> usize {
    with_client_mut(handle, 0, |c| {
        c.last_outbound = c.inner.take_outbound();
        c.last_outbound.len()
    })
}

/// Returns a read-only pointer to the bytes staged by [`wprsc_web_take_outbound`],
/// or null when empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_outbound_ptr(handle: ClientHandle) -> *const u8 {
    with_client(handle, ptr::null(), |c| non_empty_ptr(&c.last_outbound))
}

/// Moves queued interactive-lane outbound wire bytes (WebTransport `Interactive`
/// lane) into the staging buffer and returns their byte length (`0` when empty).
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_take_interactive_outbound(handle: ClientHandle) -> usize {
    with_client_mut(handle, 0, |c| {
        c.last_interactive_outbound = c.inner.take_interactive_outbound();
        c.last_interactive_outbound.len()
    })
}

/// Returns a read-only pointer to the bytes staged by
/// [`wprsc_web_take_interactive_outbound`], or null when empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_interactive_outbound_ptr(handle: ClientHandle) -> *const u8 {
    with_client(handle, ptr::null(), |c| {
        non_empty_ptr(&c.last_interactive_outbound)
    })
}

/// Pops the next paced bulk outbound chunk (e.g., 16 KiB clipboard chunk) into
/// the staging buffer and returns its byte length (`0` when empty).
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_take_bulk_chunk(handle: ClientHandle) -> usize {
    with_client_mut(handle, 0, |c| {
        c.last_bulk_chunk = c.inner.take_bulk_chunk();
        c.last_bulk_chunk.len()
    })
}

/// Returns a read-only pointer to the bytes staged by
/// [`wprsc_web_take_bulk_chunk`], or null when empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_bulk_chunk_ptr(handle: ClientHandle) -> *const u8 {
    with_client(handle, ptr::null(), |c| non_empty_ptr(&c.last_bulk_chunk))
}

/// Returns `1` when at least one paced bulk chunk is queued, else `0`.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_has_bulk_outbound(handle: ClientHandle) -> u32 {
    with_client(handle, 0, |c| u32::from(c.inner.has_bulk_outbound()))
}

/// Pops the next queued `ClientAction`, serializes it to UTF-8 JSON in the
/// staging buffer, and returns its byte length (`0` when queue is empty).
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_poll_action(handle: ClientHandle) -> usize {
    with_client_mut(handle, 0, |c| {
        let Some(action) = c.inner.poll_action() else {
            c.last_action_json.clear();
            return 0;
        };
        match serde_json::to_vec(&action) {
            Ok(json) => {
                let len = json.len();
                c.last_action_json = json;
                len
            },
            Err(err) => {
                c.record_error(err);
                c.last_action_json.clear();
                0
            },
        }
    })
}

/// Returns a read-only pointer to the JSON staged by [`wprsc_web_poll_action`],
/// or null when empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_action_ptr(handle: ClientHandle) -> *const u8 {
    with_client(handle, ptr::null(), |c| non_empty_ptr(&c.last_action_json))
}

/// Returns the byte length of the last recorded error message (`0` if none).
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_last_error_len(handle: ClientHandle) -> usize {
    with_client(handle, 0, |c| c.last_error.len())
}

/// Returns a read-only pointer to the last recorded UTF-8 error message, or
/// null when empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_last_error_ptr(handle: ClientHandle) -> *const u8 {
    with_client(handle, ptr::null(), |c| non_empty_ptr(&c.last_error))
}

/// Returns a read-only pointer to a surface's tight BGRA8888 pixel buffer, or
/// null if unmapped or empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_surface_pixels_ptr(
    handle: ClientHandle,
    client_lo: u32,
    client_hi: u32,
    surface_lo: u32,
    surface_hi: u32,
) -> *const u8 {
    let cid = u64::from(client_lo) | (u64::from(client_hi) << 32);
    let sid = u64::from(surface_lo) | (u64::from(surface_hi) << 32);
    with_client(handle, ptr::null(), |c| {
        c.inner
            .surface_pixels(cid, sid)
            .map_or(ptr::null(), non_empty_ptr)
    })
}

/// Returns the byte length of a surface's tight BGRA8888 pixel buffer.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_surface_pixels_len(
    handle: ClientHandle,
    client_lo: u32,
    client_hi: u32,
    surface_lo: u32,
    surface_hi: u32,
) -> usize {
    let cid = u64::from(client_lo) | (u64::from(client_hi) << 32);
    let sid = u64::from(surface_lo) | (u64::from(surface_hi) << 32);
    with_client(handle, 0, |c| {
        c.inner.surface_pixels(cid, sid).map_or(0, <[u8]>::len)
    })
}

/// Returns a read-only pointer to the binary WebGPU VRAM command stream staged
/// by the most recent `VramFrameReady` action, or null when empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_vram_cmds_ptr(handle: ClientHandle) -> *const u8 {
    with_client(handle, ptr::null(), |c| {
        non_empty_ptr(c.inner.last_vram_cmds())
    })
}

/// Returns the byte length of the binary WebGPU VRAM command stream staged by
/// the most recent `VramFrameReady` action (`0` when empty).
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_vram_cmds_len(handle: ClientHandle) -> usize {
    with_client(handle, 0, |c| c.inner.last_vram_cmds().len())
}

/// Returns a read-only pointer to a queued `VideoFrame` AV1 OBU payload, or
/// null when missing or empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_video_payload_ptr(
    handle: ClientHandle,
    payload_id_lo: u32,
    payload_id_hi: u32,
) -> *const u8 {
    let id = u64::from(payload_id_lo) | (u64::from(payload_id_hi) << 32);
    with_client(handle, ptr::null(), |c| {
        c.inner.video_payload(id).map_or(ptr::null(), non_empty_ptr)
    })
}

/// Returns the byte length of a queued `VideoFrame` AV1 OBU payload.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_video_payload_len(
    handle: ClientHandle,
    payload_id_lo: u32,
    payload_id_hi: u32,
) -> usize {
    let id = u64::from(payload_id_lo) | (u64::from(payload_id_hi) << 32);
    with_client(handle, 0, |c| {
        c.inner.video_payload(id).map_or(0, <[u8]>::len)
    })
}

/// Releases a queued `VideoFrame` payload after passing it to WebCodecs.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_release_video_payload(
    handle: ClientHandle,
    payload_id_lo: u32,
    payload_id_hi: u32,
) {
    let id = u64::from(payload_id_lo) | (u64::from(payload_id_hi) << 32);
    with_client_mut(handle, (), |c| c.inner.release_video_payload(id));
}

/// Returns a pointer to the latest received remote clipboard bytes, or null
/// when empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_clipboard_ptr(handle: ClientHandle) -> *const u8 {
    with_client(handle, ptr::null(), |c| {
        non_empty_ptr(c.inner.latest_clipboard_bytes())
    })
}

/// Returns the byte length of the latest received remote clipboard payload.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_clipboard_len(handle: ClientHandle) -> usize {
    with_client(handle, 0, |c| c.inner.latest_clipboard_bytes().len())
}

/// Returns a pointer to the active custom cursor surface's tight BGRA pixels,
/// or null when empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_cursor_pixels_ptr(handle: ClientHandle) -> *const u8 {
    with_client(handle, ptr::null(), |c| {
        c.inner.cursor_pixels().map_or(ptr::null(), non_empty_ptr)
    })
}

/// Returns the byte length of the active custom cursor surface pixels.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_cursor_pixels_len(handle: ClientHandle) -> usize {
    with_client(handle, 0, |c| {
        c.inner.cursor_pixels().map_or(0, <[u8]>::len)
    })
}

/// Returns a pointer to an encoded worker `BandDictOp` sync batch for
/// `SyncWorkerDicts`, or null when absent/empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_worker_dict_sync_ptr(
    handle: ClientHandle,
    sync_id_lo: u32,
    sync_id_hi: u32,
) -> *const u8 {
    let id = u64::from(sync_id_lo) | (u64::from(sync_id_hi) << 32);
    with_client(handle, ptr::null(), |c| {
        c.inner
            .worker_dict_sync(id)
            .map_or(ptr::null(), non_empty_ptr)
    })
}

/// Returns the byte length of an encoded worker `BandDictOp` sync batch.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_worker_dict_sync_len(
    handle: ClientHandle,
    sync_id_lo: u32,
    sync_id_hi: u32,
) -> usize {
    let id = u64::from(sync_id_lo) | (u64::from(sync_id_hi) << 32);
    with_client(handle, 0, |c| {
        c.inner.worker_dict_sync(id).map_or(0, <[u8]>::len)
    })
}

/// Releases an encoded worker `BandDictOp` sync batch after copying it for
/// broadcast to Web Workers.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_release_worker_dict_sync(
    handle: ClientHandle,
    sync_id_lo: u32,
    sync_id_hi: u32,
) {
    let id = u64::from(sync_id_lo) | (u64::from(sync_id_hi) << 32);
    with_client_mut(handle, (), |c| c.inner.release_worker_dict_sync(id));
}

/// Returns a pointer to the packed binary worker tile-job batch for a pending
/// `DecodeTileChunk` action (`chunk_id`), or null when absent/empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_chunk_jobs_ptr(handle: ClientHandle, chunk_id: u32) -> *const u8 {
    with_client(handle, ptr::null(), |c| {
        c.inner
            .pending_chunk_jobs(chunk_id)
            .map_or(ptr::null(), non_empty_ptr)
    })
}

/// Returns the byte length of the packed worker tile-job batch for `chunk_id`.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_chunk_jobs_len(handle: ClientHandle, chunk_id: u32) -> usize {
    with_client(handle, 0, |c| {
        c.inner.pending_chunk_jobs(chunk_id).map_or(0, <[u8]>::len)
    })
}

/// Completes a pending streaming worker tile chunk (`27.1`).
///
/// # Safety
/// If `len > 0`, `ptr` must be valid for reads of `len` initialized bytes, not
/// concurrently mutated, and disjoint from internal WASM client buffers.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_finish_tile_chunk(
    handle: ClientHandle,
    frame_id_lo: u32,
    frame_id_hi: u32,
    chunk_id: u32,
    ptr: *const u8,
    len: usize,
) -> i32 {
    let frame_id = u64::from(frame_id_lo) | (u64::from(frame_id_hi) << 32);
    // SAFETY: Forwarded from function precondition.
    let Some(bytes) = (unsafe { read_slice(ptr, len) }) else {
        return -1;
    };
    with_client_mut(handle, -1, |c| {
        match c.inner.finish_tile_chunk(frame_id, chunk_id, bytes) {
            Ok(()) => 0,
            Err(err) => c.record_error(err),
        }
    })
}

/// Decodes a pending streaming tile chunk inline on the main thread if Web
/// Workers crashed or timed out, keeping S3-FIFO state coherent.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_fallback_tile_chunk(
    handle: ClientHandle,
    frame_id_lo: u32,
    frame_id_hi: u32,
    chunk_id: u32,
) -> i32 {
    let frame_id = u64::from(frame_id_lo) | (u64::from(frame_id_hi) << 32);
    with_client_mut(handle, -1, |c| {
        match c.inner.fallback_tile_chunk(frame_id, chunk_id) {
            Ok(()) => 0,
            Err(err) => c.record_error(err),
        }
    })
}

/// Creates a reusable [`TileDecodeWorker`] for a browser Web Worker thread.
/// Returns a non-zero handle or `0` on error.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_worker_new() -> WorkerHandle {
    let Ok(inner) = TileDecodeWorker::new() else {
        return 0;
    };
    WORKERS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(FfiWorker::new(inner))
}

/// Frees a [`TileDecodeWorker`] handle. Invalid or already-freed handles are
/// safely ignored.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_worker_free(handle: WorkerHandle) {
    WORKERS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(handle);
}

/// Applies an encoded `BandDictOp` sync message to a worker's replicated
/// dictionary table.
///
/// # Safety
/// If `len > 0`, `ptr` must be valid for reads of `len` initialized bytes, not
/// concurrently mutated, and disjoint from internal WASM worker buffers.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_worker_apply_dict_sync(
    handle: WorkerHandle,
    ptr: *const u8,
    len: usize,
) -> i32 {
    // SAFETY: Forwarded from function precondition.
    let Some(bytes) = (unsafe { read_slice(ptr, len) }) else {
        return -1;
    };
    with_worker_mut(handle, -1, |w| match w.inner.apply_dict_sync(bytes) {
        Ok(()) => 0,
        Err(err) => w.record_error(err),
    })
}

/// Decodes a single packed tile job inside a Web Worker. Returns decoded BGRA
/// byte length (`>= 0`) on success or `-1` on error.
///
/// # Safety
/// If `len > 0`, `ptr` must be valid for reads of `len` initialized bytes, not
/// concurrently mutated, and disjoint from internal WASM worker buffers.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wprsc_web_worker_decode_tile(
    handle: WorkerHandle,
    ptr: *const u8,
    len: usize,
) -> i32 {
    // SAFETY: Forwarded from function precondition.
    let Some(job) = (unsafe { read_slice(ptr, len) }) else {
        return -1;
    };
    with_worker_mut(handle, -1, |w| match w.inner.decode_tile_job(job) {
        Ok((tile_idx, rect, pixels)) => {
            let len = pixels.len();
            w.last_tile_idx = tile_idx;
            w.last_rect = [rect.x, rect.y, rect.w, rect.h];
            len as i32
        },
        Err(err) => w.record_error(err),
    })
}

/// Returns a pointer to the BGRA pixel buffer produced by the last
/// [`wprsc_web_worker_decode_tile`] call, or null when empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_worker_result_ptr(handle: WorkerHandle) -> *const u8 {
    with_worker(handle, ptr::null(), |w| {
        non_empty_ptr(w.inner.last_pixels())
    })
}

/// Returns the `tile_idx` of the last decoded tile.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_worker_result_tile_idx(handle: WorkerHandle) -> u32 {
    with_worker(handle, 0, |w| w.last_tile_idx)
}

/// Returns `rect.{x, y, w, h}` (`field` in `0..4`) of the last decoded tile.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_worker_result_rect(handle: WorkerHandle, field: u32) -> u32 {
    with_worker(handle, 0, |w| {
        w.last_rect.get(field as usize).copied().unwrap_or(0)
    })
}

/// Returns the byte length of the worker's last error message (`0` if none).
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_worker_last_error_len(handle: WorkerHandle) -> usize {
    with_worker(handle, 0, |w| w.last_error.len())
}

/// Returns a pointer to the worker's last error message, or null when empty.
// SAFETY: No other symbol in the final linked artifact shares this name.
#[unsafe(no_mangle)]
pub extern "C" fn wprsc_web_worker_last_error_ptr(handle: WorkerHandle) -> *const u8 {
    with_worker(handle, ptr::null(), |w| non_empty_ptr(&w.last_error))
}

#[cfg(test)]
#[path = "ffi_tests.rs"]
mod tests;
