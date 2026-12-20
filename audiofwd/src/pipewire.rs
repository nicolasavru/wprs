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

//! In-process runtime-`dlopen` PipeWire 0.3 audio capture and playback backend,
//! bounded PCM ring buffer, and `--backend auto|pipewire|pulse` static dispatch
//! selection.
//!
//! Uses [`crate::pipewire_abi::PipeWireLib`] (`dlopen("libpipewire-0.3.so.0")`)
//! so `audiofwd` has zero build-time `libpipewire-dev` / `pkg-config`
//! dependencies and falls back cleanly to [`crate::pulse`] when PipeWire is
//! unavailable under `--backend auto`.

use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_void;
use std::fmt;
use std::io;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::ptr;
use std::ptr::NonNull;
use std::slice;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use clap::ValueEnum;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::client::MicInputFactory;
use crate::client::PulseCliMicInputFactory;
use crate::codec::AudioEncoderFactory;
use crate::codec::ChannelLayout;
use crate::codec::OpusAudioDecoder;
use crate::codec::OpusAudioEncoder;
use crate::codec::OpusAudioEncoderFactory;
use crate::codec::pcm_i16_to_s16le_bytes;
use crate::codec::s16le_bytes_to_pcm_i16;
#[cfg(target_os = "macos")]
use crate::coreaudio::CoreAudioCapture;
#[cfg(target_os = "macos")]
use crate::coreaudio::CoreAudioMicInputFactory;
#[cfg(target_os = "macos")]
use crate::coreaudio::CoreAudioPlayback;
use crate::pipewire_abi::PW_DIRECTION_INPUT;
use crate::pipewire_abi::PW_DIRECTION_OUTPUT;
use crate::pipewire_abi::PW_ID_ANY;
use crate::pipewire_abi::PW_STREAM_FLAG_AUTOCONNECT;
use crate::pipewire_abi::PW_STREAM_FLAG_MAP_BUFFERS;
use crate::pipewire_abi::PW_STREAM_STATE_ERROR;
use crate::pipewire_abi::PW_STREAM_STATE_PAUSED;
use crate::pipewire_abi::PW_STREAM_STATE_STREAMING;
use crate::pipewire_abi::PW_STREAM_STATE_UNCONNECTED;
use crate::pipewire_abi::PW_VERSION_CORE_EVENTS;
use crate::pipewire_abi::PW_VERSION_STREAM_EVENTS;
use crate::pipewire_abi::PipeWireLib;
use crate::pipewire_abi::PwBuffer;
use crate::pipewire_abi::PwContext;
use crate::pipewire_abi::PwCore;
use crate::pipewire_abi::PwCoreEvents;
use crate::pipewire_abi::PwProperties;
use crate::pipewire_abi::PwStream;
use crate::pipewire_abi::PwStreamEvents;
use crate::pipewire_abi::PwThreadLoop;
use crate::pipewire_abi::SpaHook;
use crate::pipewire_abi::SpaPod;
use crate::pipewire_abi::spa_hook_remove;
use crate::protocol::FrameDuration;
use crate::protocol::SAMPLE_RATE;
use crate::protocol::sanitize_error_message;
use crate::pulse::AudioCapture;
use crate::pulse::AudioCaptureFactory;
use crate::pulse::AudioPlayback;
use crate::pulse::CaptureRead;
use crate::pulse::DEFAULT_SINK_DESCRIPTION;
use crate::pulse::PulseCliCapture;
use crate::pulse::PulseCliCaptureFactory;
use crate::pulse::PulseCliPlayback;
use crate::pulse::ensure_persistent_null_sink;
use crate::pulse::ensure_persistent_virtual_mic;
use crate::pulse::mic_backing_sink_name;
use crate::pulse::validate_pulse_description;
use crate::pulse::validate_pulse_device;
use crate::pulse::validate_pulse_identifier;
use crate::server::MicOutputFactory;
use crate::server::PulseCliMicOutputFactory;
use crate::spa_pod::SPA_CHUNK_FLAG_CORRUPTED;
use crate::spa_pod::build_audio_enum_format_param;
use crate::systemd::WakeupFd;

#[cfg(test)]
#[path = "pipewire_tests.rs"]
mod tests;

/// Maximum queued playback frames in [`PipeWirePlayback`]'s ring buffer (`3`
/// frames = `30 ms` at `10 ms` or `60 ms` at `20 ms`), ensuring OS audio
/// buffers never accumulate multi-second lag.
pub const MAX_PLAYBACK_RING_FRAMES: usize = 3;

/// Maximum queued capture frames in [`PipeWireCapture`]'s ring buffer (`4`
/// frames = `40 ms` at `10 ms` or `80 ms` at `20 ms`).
pub const MAX_CAPTURE_RING_FRAMES: usize = 4;

const PW_ID_CORE: u32 = 0;
const CONNECT_SYNC_TIMEOUT_SECS: c_int = 2;

/// Requested audio backend mode (`--backend auto|pipewire|pulse|coreaudio`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Default, ValueEnum)]
pub enum AudioBackend {
    /// Automatically select the native platform backend: CoreAudio on macOS,
    /// or PipeWire (falling back to PulseAudio CLI) on Linux.
    #[default]
    Auto,
    /// Require the in-process PipeWire backend and fail loudly if unavailable.
    #[value(name = "pipewire")]
    PipeWire,
    /// Use the PulseAudio CLI (`parec`/`pacat`) backend directly.
    Pulse,
    /// Require the native macOS CoreAudio backend (`AudioToolbox` `AudioQueue`).
    #[value(name = "coreaudio")]
    CoreAudio,
}

impl fmt::Display for AudioBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::PipeWire => f.write_str("pipewire"),
            Self::Pulse => f.write_str("pulse"),
            Self::CoreAudio => f.write_str("coreaudio"),
        }
    }
}

impl FromStr for AudioBackend {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "pipewire" => Ok(Self::PipeWire),
            "pulse" => Ok(Self::Pulse),
            "coreaudio" => Ok(Self::CoreAudio),
            other => Err(format!(
                "Invalid audio backend {other:?}: expected 'auto', 'pipewire', 'pulse', or 'coreaudio'.",
            )),
        }
    }
}

/// Concrete audio backend resolved from [`AudioBackend`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum ResolvedBackend {
    PipeWire,
    Pulse,
    CoreAudio,
}

/// Pure testable backend selector parameterized by target OS (`is_macos`) and
/// PipeWire prober `probe`.
pub fn resolve_backend_for_os<F>(
    mode: AudioBackend,
    is_macos: bool,
    probe: F,
) -> Result<ResolvedBackend>
where
    F: FnOnce() -> Result<String>,
{
    match mode {
        AudioBackend::CoreAudio => {
            if !is_macos {
                bail!("CoreAudio backend (--backend coreaudio) is only supported on macOS.");
            }
            info!("Using native macOS CoreAudio backend.");
            Ok(ResolvedBackend::CoreAudio)
        },
        AudioBackend::Pulse => Ok(ResolvedBackend::Pulse),
        AudioBackend::PipeWire => {
            let version = probe().context(
                "PipeWire backend requested (--backend pipewire) but PipeWire is unavailable.",
            )?;
            info!(
                version = %version,
                "Using in-process PipeWire audio backend.",
            );
            Ok(ResolvedBackend::PipeWire)
        },
        AudioBackend::Auto if is_macos => {
            info!("Using native macOS CoreAudio backend.");
            Ok(ResolvedBackend::CoreAudio)
        },
        AudioBackend::Auto => match probe() {
            Ok(version) => {
                info!(
                    version = %version,
                    "Using in-process PipeWire audio backend.",
                );
                Ok(ResolvedBackend::PipeWire)
            },
            Err(err) => {
                info!(
                    reason = %err,
                    "PipeWire unavailable; falling back to PulseAudio CLI backend.",
                );
                Ok(ResolvedBackend::Pulse)
            },
        },
    }
}

/// Pure testable Linux backend selector delegating PipeWire probing to `probe`.
pub fn resolve_backend_with<F>(mode: AudioBackend, probe: F) -> Result<ResolvedBackend>
where
    F: FnOnce() -> Result<String>,
{
    resolve_backend_for_os(mode, false, probe)
}

/// Resolves `--backend auto|pipewire|pulse|coreaudio` for the current platform.
pub fn resolve_backend(mode: AudioBackend) -> Result<ResolvedBackend> {
    resolve_backend_for_os(mode, cfg!(target_os = "macos"), probe_pipewire)
}

/// Bounded circular `i16` PCM ring buffer that preserves channel alignment and
/// drops the oldest samples on overflow so audio latency stays strictly capped.
#[derive(Debug)]
pub struct PcmRingBuffer {
    buf: Vec<i16>,
    head: usize,
    len: usize,
    channels: usize,
    dropped_samples: u64,
}

impl PcmRingBuffer {
    /// Creates a preallocated ring buffer holding up to `capacity_samples`
    /// interleaved `i16` samples (`capacity_samples` must be a non-zero
    /// multiple of `channels`).
    pub fn new(capacity_samples: usize, channels: usize) -> Self {
        assert!(
            channels > 0 && capacity_samples > 0 && capacity_samples.is_multiple_of(channels),
            "Invalid PcmRingBuffer capacity {capacity_samples} for {channels} channels.",
        );
        Self {
            buf: vec![0i16; capacity_samples],
            head: 0,
            len: 0,
            channels,
            dropped_samples: 0,
        }
    }

    /// Returns the total sample capacity.
    pub const fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Returns the number of queued samples currently available to read.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no samples are queued.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the cumulative number of samples dropped due to ring overflow.
    pub const fn dropped_samples(&self) -> u64 {
        self.dropped_samples
    }

    /// Clears all queued samples without releasing capacity.
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Pushes `samples` (whose length must be a multiple of `channels`),
    /// dropping the oldest queued samples if needed to stay within capacity.
    /// Returns the number of samples dropped during this call.
    pub fn push_drop_oldest(&mut self, samples: &[i16]) -> usize {
        assert!(
            samples.len().is_multiple_of(self.channels),
            "PcmRingBuffer push length {} is not a multiple of {} channels.",
            samples.len(),
            self.channels,
        );
        if samples.is_empty() {
            return 0;
        }
        let cap = self.buf.len();
        if samples.len() >= cap {
            let keep_from = samples.len() - cap;
            let dropped = self.len + keep_from;
            self.buf.copy_from_slice(&samples[keep_from..]);
            self.head = 0;
            self.len = cap;
            self.dropped_samples = self.dropped_samples.saturating_add(dropped as u64);
            return dropped;
        }

        let overflow = (self.len + samples.len()).saturating_sub(cap);
        if overflow > 0 {
            self.head = (self.head + overflow) % cap;
            self.len -= overflow;
            self.dropped_samples = self.dropped_samples.saturating_add(overflow as u64);
        }

        let tail = (self.head + self.len) % cap;
        let first = (cap - tail).min(samples.len());
        self.buf[tail..tail + first].copy_from_slice(&samples[..first]);
        let rest = samples.len() - first;
        if rest > 0 {
            self.buf[..rest].copy_from_slice(&samples[first..]);
        }
        self.len += samples.len();
        overflow
    }

    /// Pops exactly `out.len()` samples if available, returning `true`, or
    /// leaves `out` untouched and returns `false`.
    pub fn pop_exact(&mut self, out: &mut [i16]) -> bool {
        if self.len < out.len() {
            return false;
        }
        if out.is_empty() {
            return true;
        }
        let cap = self.buf.len();
        let first = (cap - self.head).min(out.len());
        out[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
        let rest = out.len() - first;
        if rest > 0 {
            out[first..].copy_from_slice(&self.buf[..rest]);
        }
        self.head = (self.head + out.len()) % cap;
        self.len -= out.len();
        true
    }

    /// Pops up to `out.len()` samples into `out`, zero-filling any underrun
    /// remainder with digital silence. Returns the number of real samples
    /// popped.
    pub fn pop_or_silence(&mut self, out: &mut [i16]) -> usize {
        let to_read = self.len.min(out.len());
        if to_read > 0 {
            let popped = self.pop_exact(&mut out[..to_read]);
            assert!(popped, "to_read <= self.len must pop cleanly");
        }
        if to_read < out.len() {
            out[to_read..].fill(0);
        }
        to_read
    }
}

/// Builds the PipeWire stream property key/value list for capture or playback.
pub fn build_stream_properties(
    is_capture: bool,
    layout: ChannelLayout,
    frame_duration: FrameDuration,
    target_object: Option<&str>,
    capture_sink: bool,
) -> Vec<(&'static str, String)> {
    let category = if is_capture { "Capture" } else { "Playback" };
    let role = match layout {
        ChannelLayout::Mono => "Communication",
        ChannelLayout::Stereo => "Music",
    };
    let mut props = vec![
        ("media.type", "Audio".to_string()),
        ("media.category", category.to_string()),
        ("media.role", role.to_string()),
        ("application.name", "audiofwd".to_string()),
        // Keep virtual/forwarded audio streams at lowest WirePlumber session
        // priority so routing rules never hijack hardware defaults.
        ("priority.session", "0".to_string()),
        (
            "node.latency",
            format!("{}/{SAMPLE_RATE}", frame_duration.samples_per_ch()),
        ),
    ];
    if is_capture && capture_sink {
        props.push(("stream.capture.sink", "true".to_string()));
    }
    if is_capture && !capture_sink && layout == ChannelLayout::Mono {
        props.push(("filter.want", "echo-cancel".to_string()));
    }
    if let Some(target) = target_object {
        props.push(("target.object", target.to_string()));
    }
    props
}

/// Converts a nullable PipeWire C string into a sanitized Rust `String`.
///
/// # Safety
///
/// If `ptr` is non-null, it must point to a valid NUL-terminated C string that
/// remains readable and unmutated for the duration of this call.
unsafe fn cstr_from_nullable(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY:
    // By precondition, `ptr` is non-null and points to a valid NUL-terminated
    // C string for the duration of this call.
    let raw = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
    sanitize_error_message(&raw)
}

fn create_pw_properties(
    lib: &PipeWireLib,
    pairs: &[(&'static str, String)],
) -> Result<*mut PwProperties> {
    let mut c_pairs = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        let key_c = CString::new(*k)
            .with_context(|| format!("PipeWire property key {k:?} contains NUL."))?;
        let val_c = CString::new(v.as_str())
            .with_context(|| format!("PipeWire property {k:?} value contains NUL."))?;
        c_pairs.push((key_c, val_c));
    }

    // SAFETY:
    // `pw_properties_new_string` is non-variadic and accepts a valid static
    // NUL-terminated string.
    let props = unsafe { (lib.pw_properties_new_string)(c"".as_ptr()) };
    if props.is_null() {
        bail!("pw_properties_new_string returned null.");
    }
    for (k, v) in &c_pairs {
        // SAFETY:
        // `props` is non-null and uniquely owned here; `k` and `v` are valid
        // NUL-terminated `CString`s.
        unsafe {
            (lib.pw_properties_set)(props, k.as_ptr(), v.as_ptr());
        }
    }
    Ok(props)
}

/// Copies available `s16le` PCM samples from a dequeued capture `PwBuffer` into
/// `ring` using `scratch` (avoiding per-callback allocations after warm-up).
///
/// # Safety
///
/// The caller must ensure `buf` points to a live, exclusively accessible
/// `PwBuffer` dequeued from a PipeWire capture stream (or a synthetic buffer
/// with matching valid `SpaBuffer`, `SpaData`, `SpaChunk`, and data pointers
/// covering `maxsize` readable bytes).
pub(crate) unsafe fn ingest_capture_pw_buffer(
    buf: NonNull<PwBuffer>,
    layout: ChannelLayout,
    ring: &mut PcmRingBuffer,
    scratch: &mut Vec<i16>,
) -> usize {
    // SAFETY: By precondition, `buf` is a valid, exclusively accessible `PwBuffer`.
    let spa_ptr = unsafe { (*buf.as_ptr()).buffer };
    if spa_ptr.is_null() {
        return 0;
    }
    // SAFETY: `spa_ptr` is non-null and initialized per precondition.
    let spa = unsafe { &*spa_ptr };
    if spa.n_datas == 0 || spa.datas.is_null() {
        return 0;
    }
    // SAFETY: `spa.datas` points to at least `spa.n_datas >= 1` `SpaData` items.
    let data = unsafe { &*spa.datas };
    if data.data.is_null() || data.chunk.is_null() || data.maxsize == 0 {
        return 0;
    }
    // SAFETY: `data.chunk` is non-null and initialized per precondition.
    let chunk = unsafe { &*data.chunk };
    if (chunk.flags & SPA_CHUNK_FLAG_CORRUPTED) != 0 {
        return 0;
    }

    let stride = usize::from(layout.channels()) * 2;
    let maxsize = data.maxsize as usize;
    if maxsize > isize::MAX as usize {
        return 0;
    }
    let offset = (chunk.offset as usize) % maxsize;
    let avail = (chunk.size as usize).min(maxsize - offset);
    let aligned_bytes = avail - (avail % stride);
    if aligned_bytes == 0 {
        return 0;
    }

    // SAFETY:
    // `data.data` maps `maxsize` readable bytes while the buffer is dequeued,
    // and `offset + aligned_bytes <= maxsize`.
    let raw_bytes =
        unsafe { slice::from_raw_parts(data.data.cast::<u8>().add(offset), aligned_bytes) };
    let sample_count = aligned_bytes / 2;
    scratch.resize(sample_count, 0);
    s16le_bytes_to_pcm_i16(raw_bytes, scratch);
    ring.push_drop_oldest(scratch);
    sample_count
}

/// Fills a dequeued playback `PwBuffer` with `s16le` PCM samples popped from
/// `ring` (zero-filling any underrun tail), honoring `PwBuffer::requested`.
/// Returns the number of real (non-silence) samples written.
///
/// # Safety
///
/// The caller must ensure `buf` points to a live, exclusively accessible
/// `PwBuffer` dequeued from a PipeWire playback stream (or a synthetic buffer
/// with valid writable `SpaBuffer`, `SpaData`, `SpaChunk`, and `data` covering
/// `maxsize` writable bytes).
pub(crate) unsafe fn fill_playback_pw_buffer(
    buf: NonNull<PwBuffer>,
    layout: ChannelLayout,
    ring: &mut PcmRingBuffer,
    scratch: &mut Vec<i16>,
) -> usize {
    // SAFETY: By precondition, `buf` is a valid, exclusively accessible `PwBuffer`.
    let pw_buf = unsafe { &*buf.as_ptr() };
    let spa_ptr = pw_buf.buffer;
    if spa_ptr.is_null() {
        return 0;
    }
    // SAFETY: `spa_ptr` is non-null and initialized per precondition.
    let spa = unsafe { &*spa_ptr };
    if spa.n_datas == 0 || spa.datas.is_null() {
        return 0;
    }
    // SAFETY: `spa.datas` points to at least `spa.n_datas >= 1` `SpaData` items.
    let data = unsafe { &*spa.datas };
    if data.data.is_null() || data.chunk.is_null() || data.maxsize == 0 {
        return 0;
    }

    let channels = usize::from(layout.channels());
    let stride = channels * 2;
    let maxsize = data.maxsize as usize;
    if maxsize > isize::MAX as usize {
        return 0;
    }
    let max_frames = maxsize / stride;
    if max_frames == 0 {
        // SAFETY: `data.chunk` is non-null and exclusively writable per precondition.
        let chunk = unsafe { &mut *data.chunk };
        chunk.offset = 0;
        chunk.stride = stride as i32;
        chunk.size = 0;
        chunk.flags = 0;
        return 0;
    }

    let requested_frames = usize::try_from(pw_buf.requested).unwrap_or(max_frames);
    let n_frames = if requested_frames > 0 {
        requested_frames.min(max_frames)
    } else {
        max_frames
    };
    let n_samples = n_frames * channels;
    let n_bytes = n_frames * stride;

    scratch.resize(n_samples, 0);
    let real_samples = ring.pop_or_silence(scratch);

    // SAFETY:
    // `data.data` maps `maxsize` writable bytes while the buffer is dequeued,
    // and `n_bytes = n_frames * stride <= max_frames * stride <= maxsize`.
    let dst_bytes = unsafe { slice::from_raw_parts_mut(data.data.cast::<u8>(), n_bytes) };
    pcm_i16_to_s16le_bytes(scratch, dst_bytes);

    // SAFETY: `data.chunk` is non-null and exclusively writable per precondition.
    let chunk = unsafe { &mut *data.chunk };
    chunk.offset = 0;
    chunk.stride = stride as i32;
    chunk.size = n_bytes as u32;
    chunk.flags = 0;
    real_samples
}

#[derive(Debug)]
struct StreamErrorState {
    closed: bool,
    error: Option<String>,
}

struct CoreCallbackState {
    lib: Arc<PipeWireLib>,
    // Safety invariant: valid while owning `PipeWireStreamSession` is alive;
    // only signaled on the PipeWire thread-loop thread under lock.
    thread_loop: *mut PwThreadLoop,
    pending_sync: Option<c_int>,
    sync_done: bool,
    core_error: Option<String>,
    stream_status: Option<Arc<Mutex<StreamErrorState>>>,
    wake_fd: Option<Arc<WakeupFd>>,
}

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with `pw_thread_loop_lock`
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
/// Called by PipeWire on the `pw_thread_loop` thread with `pw_thread_loop_lock`
/// held and `data` pointing to a live `CoreCallbackState`.
unsafe extern "C" fn on_core_error(
    data: *mut c_void,
    id: u32,
    _seq: c_int,
    res: c_int,
    message: *const c_char,
) {
    // SAFETY:
    // PipeWire supplies a NUL-terminated `message` string (or null) valid for
    // the duration of this callback.
    let msg = unsafe { cstr_from_nullable(message) };
    warn!(id, res, message = %msg, "PipeWire core error.");
    let signal_target = {
        // SAFETY: See function `# Safety` contract.
        let st = unsafe { &mut *data.cast::<CoreCallbackState>() };
        let formatted = if msg.is_empty() {
            format!("PipeWire core error {res} on object {id}.")
        } else {
            format!("PipeWire core error {res}: {msg}")
        };
        if id == PW_ID_CORE {
            st.core_error = Some(formatted.clone());
            if let Some(status) = &st.stream_status {
                let mut guard = status.lock().expect("stream status mutex poisoned");
                guard.closed = true;
                if guard.error.is_none() {
                    guard.error = Some(formatted);
                }
            }
            if let Some(wake) = &st.wake_fd {
                wake.wake();
            }
        }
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

struct AttachedStream<S> {
    stream: *mut PwStream,
    // Safety invariant: heap-allocated via `Box::into_raw`; unlinked and
    // `stream` destroyed under `pw_thread_loop_lock`, then reclaimed only after
    // `pw_thread_loop_stop` joins the PipeWire thread.
    hook: NonNull<SpaHook>,
    state: NonNull<S>,
}

struct PipeWireStreamSession<S> {
    lib: Arc<PipeWireLib>,
    // Safety invariant: `thread_loop`, `context`, and `core` are live PipeWire
    // objects owned exclusively by this struct until `Drop` tears them down in
    // reverse order. `core_hook` and `core_state` are `Box::into_raw` pointers
    // stored as `NonNull` (no `Box` `noalias` UB on moves) and reclaimed only
    // after `pw_thread_loop_stop` joins the background loop thread.
    thread_loop: *mut PwThreadLoop,
    context: *mut PwContext,
    core: *mut PwCore,
    core_hook: NonNull<SpaHook>,
    core_state: NonNull<CoreCallbackState>,
    stream: Option<AttachedStream<S>>,
}

// SAFETY:
// `pw_thread_loop` synchronization uses an internal mutex designed to be locked,
// unlocked, stopped, and destroyed from any owning thread outside the loop
// thread. All owned `NonNull` states contain only `Send` data (plus raw handles
// owned exclusively by this session), and exclusive ownership moves with `self`.
unsafe impl<S: Send> Send for PipeWireStreamSession<S> {}

impl<S> PipeWireStreamSession<S> {
    fn connect(
        lib: Arc<PipeWireLib>,
        loop_name: &str,
        stream_status: Option<Arc<Mutex<StreamErrorState>>>,
        wake_fd: Option<Arc<WakeupFd>>,
    ) -> Result<Self> {
        let loop_name_c = CString::new(loop_name)
            .with_context(|| format!("Invalid PipeWire thread-loop name {loop_name:?}."))?;

        // SAFETY:
        // `loop_name_c` is a valid NUL-terminated C string and `props` may be
        // null per `pw_thread_loop_new`.
        let thread_loop = unsafe { (lib.pw_thread_loop_new)(loop_name_c.as_ptr(), ptr::null()) };
        if thread_loop.is_null() {
            bail!("pw_thread_loop_new returned null.");
        }

        // SAFETY: `thread_loop` is non-null and initialized immediately above.
        let pw_loop = unsafe { (lib.pw_thread_loop_get_loop)(thread_loop) };
        if pw_loop.is_null() {
            // SAFETY: `thread_loop` is live and not started.
            unsafe { (lib.pw_thread_loop_destroy)(thread_loop) };
            bail!("pw_thread_loop_get_loop returned null.");
        }
        // SAFETY: `pw_loop` is non-null and owned by `thread_loop`, which outlives `context`.
        let context = unsafe { (lib.pw_context_new)(pw_loop, ptr::null_mut(), 0) };
        if context.is_null() {
            // SAFETY: `thread_loop` is live and not started.
            unsafe { (lib.pw_thread_loop_destroy)(thread_loop) };
            bail!("pw_context_new returned null.");
        }

        // SAFETY: `context` is live and null `props` uses default PipeWire daemon socket.
        let core = unsafe { (lib.pw_context_connect)(context, ptr::null_mut(), 0) };
        if core.is_null() {
            // SAFETY: Destroy in reverse order; `thread_loop` was never started.
            unsafe {
                (lib.pw_context_destroy)(context);
                (lib.pw_thread_loop_destroy)(thread_loop);
            }
            bail!("pw_context_connect failed to connect to PipeWire daemon.");
        }

        let core_state = NonNull::from(Box::leak(Box::new(CoreCallbackState {
            lib: Arc::clone(&lib),
            thread_loop,
            pending_sync: None,
            sync_done: false,
            core_error: None,
            stream_status,
            wake_fd,
        })));
        let core_hook = NonNull::from(Box::leak(Box::new(SpaHook::zeroed())));

        // SAFETY:
        // Thread loop has not started yet, so we have exclusive access.
        // `core_hook` and `core_state` are `Box::into_raw` allocations stored
        // as `NonNull` and reclaimed only after unlinking and stopping the loop.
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
            // SAFETY: Thread did not start; unlink hook, tear down PipeWire
            // objects, then reclaim `core_hook` and `core_state`.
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

        let session = Self {
            lib,
            thread_loop,
            context,
            core,
            core_hook,
            core_state,
            stream: None,
        };
        session.verify_sync()?;
        Ok(session)
    }

    fn verify_sync(&self) -> Result<()> {
        // SAFETY: `self.thread_loop` is live and unlocked on entry.
        unsafe {
            (self.lib.pw_thread_loop_lock)(self.thread_loop);
        }
        let sync_res = (|| -> Result<()> {
            // SAFETY:
            // `pw_thread_loop_lock` is held, granting exclusive access to
            // `self.core` and `self.core_state`. Raw pointer field accesses
            // avoid holding a `&mut` reference across `pw_thread_loop_timed_wait`.
            unsafe {
                (*self.core_state.as_ptr()).sync_done = false;
                let seq = (self.lib.pw_core_sync)(self.core, PW_ID_CORE, 0);
                if seq < 0 {
                    bail!("pw_core_sync failed with error {seq}.");
                }
                (*self.core_state.as_ptr()).pending_sync = Some(seq);
                while !(*self.core_state.as_ptr()).sync_done {
                    let wait_rc = (self.lib.pw_thread_loop_timed_wait)(
                        self.thread_loop,
                        CONNECT_SYNC_TIMEOUT_SECS,
                    );
                    if wait_rc != 0 {
                        (*self.core_state.as_ptr()).pending_sync = None;
                        bail!("Timed out waiting for PipeWire core sync (rc={wait_rc}).",);
                    }
                }
                (*self.core_state.as_ptr()).pending_sync = None;
                if let Some(err) = (*self.core_state.as_ptr()).core_error.clone() {
                    bail!("{err}");
                }
            }
            Ok(())
        })();
        // SAFETY: Balances `pw_thread_loop_lock` above.
        unsafe {
            (self.lib.pw_thread_loop_unlock)(self.thread_loop);
        }
        sync_res
    }

    fn attach_stream(
        &mut self,
        stream_name: &str,
        props_pairs: &[(&'static str, String)],
        direction: u32,
        layout: ChannelLayout,
        events: &'static PwStreamEvents,
        make_state: impl FnOnce(*mut PwStream) -> S,
    ) -> Result<()> {
        assert!(
            self.stream.is_none(),
            "PipeWireStreamSession::attach_stream may only be called once per session",
        );
        let name_c = CString::new(stream_name)
            .with_context(|| format!("Invalid PipeWire stream name {stream_name:?}."))?;
        let format_pod = build_audio_enum_format_param(layout, SAMPLE_RATE);

        // SAFETY: `self.thread_loop` is live and unlocked on entry.
        unsafe {
            (self.lib.pw_thread_loop_lock)(self.thread_loop);
        }
        let attach_res = (|| -> Result<()> {
            let props = create_pw_properties(&self.lib, props_pairs)?;
            // `pw_stream_new` consumes `props` even on failure.
            // SAFETY: `self.core` is live under lock; `name_c` is NUL-terminated.
            let stream = unsafe { (self.lib.pw_stream_new)(self.core, name_c.as_ptr(), props) };
            if stream.is_null() {
                bail!("pw_stream_new failed for stream {stream_name:?}.");
            }

            let state = NonNull::from(Box::leak(Box::new(make_state(stream))));
            let hook = NonNull::from(Box::leak(Box::new(SpaHook::zeroed())));

            // SAFETY:
            // `stream` is live under `pw_thread_loop_lock`; `hook` and `state`
            // are `Box::into_raw` allocations stored in `self.stream` and freed
            // only after unlinking, destroying `stream`, and stopping the loop.
            unsafe {
                (self.lib.pw_stream_add_listener)(
                    stream,
                    hook.as_ptr(),
                    ptr::from_ref(events),
                    state.as_ptr().cast::<c_void>(),
                );
            }

            let mut param_ptrs: [*const SpaPod; 1] =
                [format_pod.as_words().as_ptr().cast::<SpaPod>()];
            let flags = PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS;
            // SAFETY:
            // `stream` is live under lock; `param_ptrs[0]` points to the
            // 8-byte-aligned `format_pod` kept alive for the call duration.
            let rc = unsafe {
                (self.lib.pw_stream_connect)(
                    stream,
                    direction,
                    PW_ID_ANY,
                    flags,
                    param_ptrs.as_mut_ptr(),
                    1,
                )
            };
            if rc < 0 {
                // SAFETY: Unlink and destroy under lock before reclaiming boxes.
                unsafe {
                    spa_hook_remove(hook.as_ptr());
                    (self.lib.pw_stream_destroy)(stream);
                    drop(Box::from_raw(hook.as_ptr()));
                    drop(Box::from_raw(state.as_ptr()));
                }
                bail!("pw_stream_connect failed for {stream_name:?} with error {rc}.");
            }

            self.stream = Some(AttachedStream {
                stream,
                hook,
                state,
            });
            Ok(())
        })();
        // SAFETY: Balances `pw_thread_loop_lock` above.
        unsafe {
            (self.lib.pw_thread_loop_unlock)(self.thread_loop);
        }
        attach_res
    }

    fn flush_stream(&self, drain: bool) {
        let Some(attached) = &self.stream else {
            return;
        };
        // SAFETY: `self.thread_loop` is live and unlocked on entry.
        unsafe {
            (self.lib.pw_thread_loop_lock)(self.thread_loop);
            let _ = (self.lib.pw_stream_flush)(attached.stream, drain);
            (self.lib.pw_thread_loop_unlock)(self.thread_loop);
        }
    }
}

impl<S> Drop for PipeWireStreamSession<S> {
    fn drop(&mut self) {
        // SAFETY:
        // Tear down stream and core under `pw_thread_loop_lock`, unlock, stop
        // the thread loop unlocked (joining the background thread), destroy
        // context and thread loop, and only afterwards reclaim heap-allocated
        // hooks and callback states so no callback can race with deallocation.
        unsafe {
            (self.lib.pw_thread_loop_lock)(self.thread_loop);
            let retired = self.stream.take();
            if let Some(attached) = &retired {
                spa_hook_remove(attached.hook.as_ptr());
                (self.lib.pw_stream_disconnect)(attached.stream);
                (self.lib.pw_stream_destroy)(attached.stream);
            }
            spa_hook_remove(self.core_hook.as_ptr());
            (self.lib.pw_core_disconnect)(self.core);
            (self.lib.pw_thread_loop_unlock)(self.thread_loop);
            (self.lib.pw_thread_loop_stop)(self.thread_loop);
            (self.lib.pw_context_destroy)(self.context);
            (self.lib.pw_thread_loop_destroy)(self.thread_loop);
            if let Some(attached) = retired {
                drop(Box::from_raw(attached.hook.as_ptr()));
                drop(Box::from_raw(attached.state.as_ptr()));
            }
            drop(Box::from_raw(self.core_hook.as_ptr()));
            drop(Box::from_raw(self.core_state.as_ptr()));
        }
    }
}

/// Probes whether `libpipewire-0.3.so.0` loads and a live PipeWire daemon
/// responds to a bounded `pw_core_sync` roundtrip, returning the library
/// version string on success.
pub fn probe_pipewire() -> Result<String> {
    let lib = PipeWireLib::load()?;
    let version = lib.library_version();
    let session =
        PipeWireStreamSession::<()>::connect(Arc::clone(&lib), "audiofwd-probe", None, None)?;
    drop(session);
    Ok(version)
}

struct CaptureShared {
    ring: PcmRingBuffer,
    frame_samples: usize,
    wake_fd: Arc<WakeupFd>,
}

struct CaptureCallbackState {
    lib: Arc<PipeWireLib>,
    stream: *mut PwStream,
    layout: ChannelLayout,
    shared: Arc<Mutex<CaptureShared>>,
    status: Arc<Mutex<StreamErrorState>>,
    started: AtomicBool,
    scratch: Mutex<Vec<i16>>,
}

// SAFETY:
// `CaptureCallbackState` holds `Send`/`Sync` primitives plus `stream`, which is
// only touched by PipeWire's thread-loop callbacks under `pw_thread_loop_lock`
// while the owning `PipeWireStreamSession` keeps the stream alive.
unsafe impl Send for CaptureCallbackState {}

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with `pw_thread_loop_lock`
/// held and `data` pointing to a live `CaptureCallbackState`.
unsafe extern "C" fn on_capture_state_changed(
    data: *mut c_void,
    _old: c_int,
    state: c_int,
    error_msg: *const c_char,
) {
    // SAFETY: See function `# Safety` contract.
    let st = unsafe { &*data.cast::<CaptureCallbackState>() };
    match state {
        PW_STREAM_STATE_STREAMING => {
            st.started.store(true, Ordering::Release);
            debug!("PipeWire capture stream entered STREAMING.");
        },
        PW_STREAM_STATE_PAUSED => {
            debug!("PipeWire capture stream entered PAUSED.");
        },
        PW_STREAM_STATE_ERROR => {
            // SAFETY:
            // PipeWire supplies a NUL-terminated `error_msg` string (or null)
            // valid for the duration of this callback.
            let msg = unsafe { cstr_from_nullable(error_msg) };
            warn!(message = %msg, "PipeWire capture stream entered ERROR.");
            let mut status = st.status.lock().expect("capture status mutex poisoned");
            status.closed = true;
            status.error = Some(if msg.is_empty() {
                "PipeWire capture stream failed.".to_string()
            } else {
                format!("PipeWire capture stream failed: {msg}")
            });
            drop(status);
            let shared = st.shared.lock().expect("capture ring mutex poisoned");
            shared.wake_fd.wake();
        },
        PW_STREAM_STATE_UNCONNECTED if st.started.load(Ordering::Acquire) => {
            debug!("PipeWire capture stream disconnected.");
            let mut status = st.status.lock().expect("capture status mutex poisoned");
            status.closed = true;
            drop(status);
            let shared = st.shared.lock().expect("capture ring mutex poisoned");
            shared.wake_fd.wake();
        },
        _ => {},
    }
}

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with `pw_thread_loop_lock`
/// held and `data` pointing to a live `CaptureCallbackState`.
unsafe extern "C" fn on_capture_process(data: *mut c_void) {
    // SAFETY: See function `# Safety` contract.
    let st = unsafe { &*data.cast::<CaptureCallbackState>() };
    if st.stream.is_null() {
        return;
    }

    let mut scratch = st.scratch.lock().expect("capture scratch mutex poisoned");
    loop {
        // SAFETY: `st.stream` is live under `pw_thread_loop_lock`.
        let raw_buf = unsafe { (st.lib.pw_stream_dequeue_buffer)(st.stream) };
        let Some(buf) = NonNull::new(raw_buf) else {
            break;
        };
        {
            let mut shared = st.shared.lock().expect("capture ring mutex poisoned");
            // SAFETY:
            // `buf` was freshly dequeued from `st.stream` under lock and is not
            // requeued until after `ingest_capture_pw_buffer` returns.
            let ingested =
                unsafe { ingest_capture_pw_buffer(buf, st.layout, &mut shared.ring, &mut scratch) };
            if ingested > 0 && shared.ring.len() >= shared.frame_samples {
                shared.wake_fd.wake();
            }
        }
        // SAFETY: `st.stream` and `buf` remain live under lock; requeue once.
        let rc = unsafe { (st.lib.pw_stream_queue_buffer)(st.stream, buf.as_ptr()) };
        if rc < 0 {
            warn!(rc, "pw_stream_queue_buffer failed on capture stream.");
        }
    }
}

static CAPTURE_STREAM_EVENTS: PwStreamEvents = PwStreamEvents {
    version: PW_VERSION_STREAM_EVENTS,
    destroy: None,
    state_changed: Some(on_capture_state_changed),
    control_info: None,
    io_changed: None,
    param_changed: None,
    add_buffer: None,
    remove_buffer: None,
    process: Some(on_capture_process),
    drained: None,
    command: None,
    trigger_done: None,
};

/// In-process PipeWire 0.3 audio capture stream implementing [`AudioCapture`]
/// via a bounded PCM ring buffer and non-blocking `eventfd` wakeup for
/// `poll(2)`.
pub struct PipeWireCapture {
    layout: ChannelLayout,
    frame_samples: usize,
    wake_fd: Arc<WakeupFd>,
    shared: Arc<Mutex<CaptureShared>>,
    status: Arc<Mutex<StreamErrorState>>,
    _session: PipeWireStreamSession<CaptureCallbackState>,
}

impl fmt::Debug for PipeWireCapture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipeWireCapture")
            .field("layout", &self.layout)
            .field("frame_samples", &self.frame_samples)
            .finish_non_exhaustive()
    }
}

impl PipeWireCapture {
    fn open_internal(
        target_object: Option<&str>,
        capture_sink: bool,
        layout: ChannelLayout,
        frame_duration: FrameDuration,
        stream_name: &str,
    ) -> Result<Self> {
        let lib = PipeWireLib::load()?;
        let wake_fd =
            Arc::new(WakeupFd::new().context("Failed to create wakeup fd for PipeWire capture.")?);
        let frame_samples = layout.frame_samples(frame_duration);
        let ring = PcmRingBuffer::new(
            frame_samples * MAX_CAPTURE_RING_FRAMES,
            usize::from(layout.channels()),
        );
        let shared = Arc::new(Mutex::new(CaptureShared {
            ring,
            frame_samples,
            wake_fd: Arc::clone(&wake_fd),
        }));
        let status = Arc::new(Mutex::new(StreamErrorState {
            closed: false,
            error: None,
        }));

        let mut session = PipeWireStreamSession::connect(
            Arc::clone(&lib),
            stream_name,
            Some(Arc::clone(&status)),
            Some(Arc::clone(&wake_fd)),
        )?;
        let props =
            build_stream_properties(true, layout, frame_duration, target_object, capture_sink);
        let cb_lib = Arc::clone(&lib);
        let cb_shared = Arc::clone(&shared);
        let cb_status = Arc::clone(&status);
        session.attach_stream(
            stream_name,
            &props,
            PW_DIRECTION_INPUT,
            layout,
            &CAPTURE_STREAM_EVENTS,
            move |stream| CaptureCallbackState {
                lib: cb_lib,
                stream,
                layout,
                shared: cb_shared,
                status: cb_status,
                started: AtomicBool::new(false),
                scratch: Mutex::new(Vec::with_capacity(frame_samples)),
            },
        )?;

        Ok(Self {
            layout,
            frame_samples,
            wake_fd,
            shared,
            status,
            _session: session,
        })
    }

    /// Opens an in-process PipeWire capture stream from `device` (or the
    /// default PipeWire source when `None`).
    pub fn open_source(
        device: Option<&str>,
        layout: ChannelLayout,
        frame_duration: FrameDuration,
        stream_name: &str,
    ) -> Result<Self> {
        if let Some(dev) = device {
            validate_pulse_device(dev)?;
        }
        Self::open_internal(device, false, layout, frame_duration, stream_name)
    }

    /// Opens an in-process PipeWire sink-monitor capture stream (`stream.capture.sink = true`)
    /// targeting `sink_name`.
    pub fn open_monitor(sink_name: &str, frame_duration: FrameDuration) -> Result<Self> {
        validate_pulse_identifier(sink_name, "sink_name")?;
        Self::open_internal(
            Some(sink_name),
            true,
            ChannelLayout::Stereo,
            frame_duration,
            "audiofwd-capture",
        )
    }
}

impl AudioCapture for PipeWireCapture {
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.wake_fd.as_fd()
    }

    fn try_read_frame(&mut self, out: &mut [i16]) -> io::Result<CaptureRead> {
        if out.len() != self.frame_samples {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Capture buffer length {} does not match expected {} samples.",
                    out.len(),
                    self.frame_samples,
                ),
            ));
        }

        let mut shared = self.shared.lock().expect("capture ring mutex poisoned");
        if shared.ring.pop_exact(out) {
            if shared.ring.len() < self.frame_samples {
                let status = self.status.lock().expect("capture status mutex poisoned");
                if !status.closed {
                    shared.wake_fd.drain();
                }
            }
            return Ok(CaptureRead::Frame);
        }

        let mut status = self.status.lock().expect("capture status mutex poisoned");
        if let Some(err_msg) = status.error.take() {
            shared.wake_fd.drain();
            return Err(io::Error::other(err_msg));
        }
        if status.closed {
            shared.wake_fd.drain();
            return Ok(CaptureRead::Eof);
        }
        shared.wake_fd.drain();
        Ok(CaptureRead::WouldBlock)
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum PipeWireCaptureTarget {
    Monitor {
        sink_name: String,
        sink_description: String,
        set_default_sink: bool,
        ensure_sink_on_open: bool,
    },
    Source {
        device: Option<String>,
        layout: ChannelLayout,
        stream_name: &'static str,
    },
}

/// [`AudioCaptureFactory`] opening in-process [`PipeWireCapture`] streams for
/// either a persistent null-sink monitor or a local capture source.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PipeWireCaptureFactory {
    target: PipeWireCaptureTarget,
}

impl PipeWireCaptureFactory {
    /// Creates a factory capturing stereo PCM from `sink_name`'s monitor ports
    /// without managing sink creation (`--no-create-sink` mode).
    pub fn try_new_monitor(sink_name: impl Into<String>) -> Result<Self> {
        let sink_name = sink_name.into();
        validate_pulse_identifier(&sink_name, "sink_name")?;
        Ok(Self {
            target: PipeWireCaptureTarget::Monitor {
                sink_name,
                sink_description: DEFAULT_SINK_DESCRIPTION.to_string(),
                set_default_sink: false,
                ensure_sink_on_open: false,
            },
        })
    }

    /// Creates a monitor capture factory that re-verifies / recreates the
    /// persistent null sink on attach before opening [`PipeWireCapture`].
    pub fn with_ensure_sink(
        sink_name: impl Into<String>,
        sink_description: impl Into<String>,
        set_default_sink: bool,
    ) -> Result<Self> {
        let sink_name = sink_name.into();
        let sink_description = sink_description.into();
        validate_pulse_identifier(&sink_name, "sink_name")?;
        validate_pulse_description(&sink_description)?;
        Ok(Self {
            target: PipeWireCaptureTarget::Monitor {
                sink_name,
                sink_description,
                set_default_sink,
                ensure_sink_on_open: true,
            },
        })
    }

    /// Creates a factory capturing from an optional PipeWire source `device`
    /// (default system source when `None`) in `layout`.
    pub fn try_new_source(device: Option<String>, layout: ChannelLayout) -> Result<Self> {
        if let Some(dev) = &device {
            validate_pulse_device(dev)?;
        }
        let stream_name = match layout {
            ChannelLayout::Stereo => "audiofwd-capture",
            ChannelLayout::Mono => "audiofwd-mic-capture",
        };
        Ok(Self {
            target: PipeWireCaptureTarget::Source {
                device,
                layout,
                stream_name,
            },
        })
    }
}

impl AudioCaptureFactory for PipeWireCaptureFactory {
    type Capture = PipeWireCapture;

    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture> {
        match &self.target {
            PipeWireCaptureTarget::Monitor {
                sink_name,
                sink_description,
                set_default_sink,
                ensure_sink_on_open,
            } => {
                if *ensure_sink_on_open {
                    ensure_persistent_null_sink(sink_name, sink_description, *set_default_sink)?;
                }
                PipeWireCapture::open_monitor(sink_name, frame_duration)
            },
            PipeWireCaptureTarget::Source {
                device,
                layout,
                stream_name,
            } => PipeWireCapture::open_source(
                device.as_deref(),
                *layout,
                frame_duration,
                stream_name,
            ),
        }
    }
}

struct PlaybackCallbackState {
    lib: Arc<PipeWireLib>,
    stream: *mut PwStream,
    layout: ChannelLayout,
    ring: Arc<Mutex<PcmRingBuffer>>,
    status: Arc<Mutex<StreamErrorState>>,
    started: AtomicBool,
    scratch: Mutex<Vec<i16>>,
}

// SAFETY:
// `PlaybackCallbackState` holds `Send`/`Sync` primitives plus `stream`, which
// is only touched by PipeWire's thread-loop callbacks under
// `pw_thread_loop_lock` while the owning `PipeWireStreamSession` stays alive.
unsafe impl Send for PlaybackCallbackState {}

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with `pw_thread_loop_lock`
/// held and `data` pointing to a live `PlaybackCallbackState`.
unsafe extern "C" fn on_playback_state_changed(
    data: *mut c_void,
    _old: c_int,
    state: c_int,
    error_msg: *const c_char,
) {
    // SAFETY: See function `# Safety` contract.
    let st = unsafe { &*data.cast::<PlaybackCallbackState>() };
    match state {
        PW_STREAM_STATE_STREAMING => {
            st.started.store(true, Ordering::Release);
            debug!("PipeWire playback stream entered STREAMING.");
        },
        PW_STREAM_STATE_PAUSED => {
            debug!("PipeWire playback stream entered PAUSED.");
        },
        PW_STREAM_STATE_ERROR => {
            // SAFETY:
            // PipeWire supplies a NUL-terminated `error_msg` string (or null)
            // valid for the duration of this callback.
            let msg = unsafe { cstr_from_nullable(error_msg) };
            warn!(message = %msg, "PipeWire playback stream entered ERROR.");
            let mut status = st.status.lock().expect("playback status mutex poisoned");
            status.closed = true;
            status.error = Some(if msg.is_empty() {
                "PipeWire playback stream failed.".to_string()
            } else {
                format!("PipeWire playback stream failed: {msg}")
            });
        },
        PW_STREAM_STATE_UNCONNECTED if st.started.load(Ordering::Acquire) => {
            debug!("PipeWire playback stream disconnected.");
            let mut status = st.status.lock().expect("playback status mutex poisoned");
            status.closed = true;
        },
        _ => {},
    }
}

/// # Safety
///
/// Called by PipeWire on the `pw_thread_loop` thread with `pw_thread_loop_lock`
/// held and `data` pointing to a live `PlaybackCallbackState`.
unsafe extern "C" fn on_playback_process(data: *mut c_void) {
    // SAFETY: See function `# Safety` contract.
    let st = unsafe { &*data.cast::<PlaybackCallbackState>() };
    if st.stream.is_null() {
        return;
    }
    // SAFETY: `st.stream` is live under `pw_thread_loop_lock`.
    let raw_buf = unsafe { (st.lib.pw_stream_dequeue_buffer)(st.stream) };
    let Some(buf) = NonNull::new(raw_buf) else {
        return;
    };

    {
        let mut ring = st.ring.lock().expect("playback ring mutex poisoned");
        let mut scratch = st.scratch.lock().expect("playback scratch mutex poisoned");
        // SAFETY:
        // `buf` was freshly dequeued from `st.stream` under lock and is not
        // requeued until after `fill_playback_pw_buffer` returns.
        unsafe {
            fill_playback_pw_buffer(buf, st.layout, &mut ring, &mut scratch);
        }
    }

    // SAFETY: `st.stream` and `buf` remain live under lock; requeue once.
    let rc = unsafe { (st.lib.pw_stream_queue_buffer)(st.stream, buf.as_ptr()) };
    if rc < 0 {
        warn!(rc, "pw_stream_queue_buffer failed on playback stream.");
    }
}

static PLAYBACK_STREAM_EVENTS: PwStreamEvents = PwStreamEvents {
    version: PW_VERSION_STREAM_EVENTS,
    destroy: None,
    state_changed: Some(on_playback_state_changed),
    control_info: None,
    io_changed: None,
    param_changed: None,
    add_buffer: None,
    remove_buffer: None,
    process: Some(on_playback_process),
    drained: None,
    command: None,
    trigger_done: None,
};

struct ActivePipeWirePlayback {
    ring: Arc<Mutex<PcmRingBuffer>>,
    status: Arc<Mutex<StreamErrorState>>,
    session: PipeWireStreamSession<PlaybackCallbackState>,
}

/// Callback-driven in-process PipeWire 0.3 playback sink implementing
/// [`AudioPlayback`] with lazy start, bounded `<= 3`-frame queued latency, and
/// clean idle pause teardown during extended DTX silence.
pub struct PipeWirePlayback {
    layout: ChannelLayout,
    device: Option<String>,
    stream_name: String,
    frame_duration: FrameDuration,
    active: Option<ActivePipeWirePlayback>,
}

impl fmt::Debug for PipeWirePlayback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipeWirePlayback")
            .field("layout", &self.layout)
            .field("device", &self.device)
            .field("stream_name", &self.stream_name)
            .field("frame_duration", &self.frame_duration)
            .field("active", &self.active.is_some())
            .finish()
    }
}

impl PipeWirePlayback {
    /// Creates a lazy PipeWire playback sink targeting `device` (or the default
    /// output sink when `None`) in `layout`.
    pub fn try_new(device: Option<String>, layout: ChannelLayout) -> Result<Self> {
        if let Some(dev) = &device {
            validate_pulse_device(dev)?;
        }
        let stream_name = match layout {
            ChannelLayout::Stereo => "audiofwd-playback",
            ChannelLayout::Mono => "audiofwd-mic-playback",
        };
        Ok(Self {
            layout,
            device,
            stream_name: stream_name.to_string(),
            frame_duration: FrameDuration::Ms20,
            active: None,
        })
    }

    fn ensure_started(&mut self) -> Result<&mut ActivePipeWirePlayback> {
        if let Some(active) = &self.active {
            let mut status = active
                .status
                .lock()
                .expect("playback status mutex poisoned");
            if let Some(err_msg) = status.error.take() {
                drop(status);
                self.active = None;
                bail!("{err_msg}");
            }
            if status.closed {
                drop(status);
                self.active = None;
                bail!("PipeWire playback stream disconnected.");
            }
        }
        if self.active.is_none() {
            let lib = PipeWireLib::load()?;
            let frame_samples = self.layout.frame_samples(self.frame_duration);
            let ring = Arc::new(Mutex::new(PcmRingBuffer::new(
                frame_samples * MAX_PLAYBACK_RING_FRAMES,
                usize::from(self.layout.channels()),
            )));
            let status = Arc::new(Mutex::new(StreamErrorState {
                closed: false,
                error: None,
            }));
            let mut session = PipeWireStreamSession::connect(
                Arc::clone(&lib),
                &self.stream_name,
                Some(Arc::clone(&status)),
                None,
            )?;
            let props = build_stream_properties(
                false,
                self.layout,
                self.frame_duration,
                self.device.as_deref(),
                false,
            );
            let cb_lib = Arc::clone(&lib);
            let cb_ring = Arc::clone(&ring);
            let cb_status = Arc::clone(&status);
            let layout = self.layout;
            session.attach_stream(
                &self.stream_name,
                &props,
                PW_DIRECTION_OUTPUT,
                layout,
                &PLAYBACK_STREAM_EVENTS,
                move |stream| PlaybackCallbackState {
                    lib: cb_lib,
                    stream,
                    layout,
                    ring: cb_ring,
                    status: cb_status,
                    started: AtomicBool::new(false),
                    scratch: Mutex::new(Vec::with_capacity(frame_samples)),
                },
            )?;
            debug!(
                stream = %self.stream_name,
                frame_ms = self.frame_duration.duration_ms(),
                "Started in-process PipeWire playback stream.",
            );
            self.active = Some(ActivePipeWirePlayback {
                ring,
                status,
                session,
            });
        }
        Ok(self.active.as_mut().expect("active initialized above"))
    }
}

impl AudioPlayback for PipeWirePlayback {
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn configure_frame_duration(&mut self, frame_duration: FrameDuration) {
        if self.frame_duration == frame_duration {
            return;
        }
        if let Some(active) = self.active.take() {
            active.session.flush_stream(false);
        }
        self.frame_duration = frame_duration;
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        let expected_samples = self.layout.frame_samples(self.frame_duration);
        if pcm.len() != expected_samples {
            bail!(
                "Playback {:?} PCM length {} does not match expected {expected_samples} samples.",
                self.layout,
                pcm.len(),
            );
        }
        let active = self.ensure_started()?;
        let dropped = {
            let mut ring = active.ring.lock().expect("playback ring mutex poisoned");
            ring.push_drop_oldest(pcm)
        };
        if dropped > 0 {
            debug!(
                stream = %self.stream_name,
                dropped_samples = dropped,
                "PipeWire playback ring buffer at latency cap; dropped oldest samples.",
            );
        }
        Ok(())
    }

    fn pause_idle(&mut self) -> Result<()> {
        if let Some(active) = self.active.take() {
            debug!(
                stream = %self.stream_name,
                "Pausing in-process PipeWire playback stream on extended silence.",
            );
            active
                .ring
                .lock()
                .expect("playback ring mutex poisoned")
                .clear();
            active.session.flush_stream(false);
        }
        Ok(())
    }

    fn is_active(&self) -> bool {
        self.active.is_some()
    }
}

/// Production [`MicOutputFactory`] using [`PipeWirePlayback`] to write decoded
/// mono reverse-microphone audio into the persistent virtual mic backing sink.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PipeWireMicOutputFactory {
    source_name: String,
    description: String,
    backing_sink_name: String,
    set_default_source: bool,
    create_source: bool,
    preferred_default_sink: Option<String>,
}

impl PipeWireMicOutputFactory {
    /// Validates identifiers and creates a lazy PipeWire virtual mic output
    /// factory.
    pub fn try_new(
        source_name: impl Into<String>,
        description: impl Into<String>,
        set_default_source: bool,
        create_source: bool,
        preferred_default_sink: Option<String>,
    ) -> Result<Self> {
        let source_name = source_name.into();
        let description = description.into();
        let backing_sink_name = mic_backing_sink_name(&source_name)?;
        validate_pulse_description(&description)?;
        if let Some(pref) = &preferred_default_sink {
            validate_pulse_identifier(pref, "preferred_default_sink")?;
            if pref == &backing_sink_name {
                bail!(
                    "Preferred default sink {pref:?} collides with virtual mic backing sink {backing_sink_name:?}.",
                );
            }
        }
        Ok(Self {
            source_name,
            description,
            backing_sink_name,
            set_default_source,
            create_source,
            preferred_default_sink,
        })
    }
}

impl MicOutputFactory for PipeWireMicOutputFactory {
    type Decoder = OpusAudioDecoder;
    type Playback = PipeWirePlayback;

    fn open_mic_output(
        &self,
        frame_duration: FrameDuration,
    ) -> Result<(Self::Decoder, Self::Playback)> {
        if self.create_source {
            ensure_persistent_virtual_mic(
                &self.source_name,
                &self.description,
                &self.backing_sink_name,
                self.set_default_source,
                self.preferred_default_sink.as_deref(),
            )?;
        }
        let decoder = OpusAudioDecoder::try_new(ChannelLayout::Mono)?;
        let mut playback =
            PipeWirePlayback::try_new(Some(self.backing_sink_name.clone()), ChannelLayout::Mono)?;
        playback.configure_frame_duration(frame_duration);
        Ok((decoder, playback))
    }
}

/// Production [`MicInputFactory`] opening mono [`PipeWireCapture`] streams with
/// `media.role=Communication` and `filter.want=echo-cancel`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PipeWireMicInputFactory {
    capture: PipeWireCaptureFactory,
    encoder: OpusAudioEncoderFactory,
}

impl PipeWireMicInputFactory {
    /// Validates optional `device` and creates a lazy PipeWire mono mic factory.
    pub fn try_new(device: Option<String>) -> Result<Self> {
        let capture = PipeWireCaptureFactory::try_new_source(device, ChannelLayout::Mono)?;
        Ok(Self {
            capture,
            encoder: OpusAudioEncoderFactory::new(ChannelLayout::Mono),
        })
    }
}

impl MicInputFactory for PipeWireMicInputFactory {
    type Capture = PipeWireCapture;
    type Encoder = OpusAudioEncoder;

    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture> {
        self.capture.open_capture(frame_duration)
    }

    fn create_encoder(
        &self,
        bitrate_kbps: u16,
        dtx_enabled: bool,
        frame_duration: FrameDuration,
    ) -> Result<Self::Encoder> {
        self.encoder
            .create_encoder(bitrate_kbps, dtx_enabled, frame_duration)
    }
}

/// Static-dispatch [`AudioCapture`] wrapper unifying PipeWire, PulseAudio CLI,
/// and macOS CoreAudio backends without heap-allocated trait objects.
#[derive(Debug)]
pub enum AudioCaptureStream {
    PipeWire(PipeWireCapture),
    Pulse(PulseCliCapture),
    #[cfg(target_os = "macos")]
    CoreAudio(CoreAudioCapture),
}

impl AudioCapture for AudioCaptureStream {
    fn layout(&self) -> ChannelLayout {
        match self {
            Self::PipeWire(c) => c.layout(),
            Self::Pulse(c) => c.layout(),
            #[cfg(target_os = "macos")]
            Self::CoreAudio(c) => c.layout(),
        }
    }

    fn poll_fd(&self) -> BorrowedFd<'_> {
        match self {
            Self::PipeWire(c) => c.poll_fd(),
            Self::Pulse(c) => c.poll_fd(),
            #[cfg(target_os = "macos")]
            Self::CoreAudio(c) => c.poll_fd(),
        }
    }

    fn try_read_frame(&mut self, out: &mut [i16]) -> io::Result<CaptureRead> {
        match self {
            Self::PipeWire(c) => c.try_read_frame(out),
            Self::Pulse(c) => c.try_read_frame(out),
            #[cfg(target_os = "macos")]
            Self::CoreAudio(c) => c.try_read_frame(out),
        }
    }
}

/// Static-dispatch [`AudioCaptureFactory`] selecting PipeWire or PulseAudio CLI.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum SelectedCaptureFactory {
    PipeWire(PipeWireCaptureFactory),
    Pulse(PulseCliCaptureFactory),
}

impl AudioCaptureFactory for SelectedCaptureFactory {
    type Capture = AudioCaptureStream;

    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture> {
        match self {
            Self::PipeWire(f) => f
                .open_capture(frame_duration)
                .map(AudioCaptureStream::PipeWire),
            Self::Pulse(f) => f
                .open_capture(frame_duration)
                .map(AudioCaptureStream::Pulse),
        }
    }
}

/// Static-dispatch [`AudioPlayback`] wrapper unifying PipeWire, PulseAudio CLI,
/// and macOS CoreAudio playback sinks.
#[derive(Debug)]
pub enum AudioPlaybackSink {
    PipeWire(PipeWirePlayback),
    Pulse(PulseCliPlayback),
    #[cfg(target_os = "macos")]
    CoreAudio(CoreAudioPlayback),
}

impl AudioPlayback for AudioPlaybackSink {
    fn layout(&self) -> ChannelLayout {
        match self {
            Self::PipeWire(p) => p.layout(),
            Self::Pulse(p) => p.layout(),
            #[cfg(target_os = "macos")]
            Self::CoreAudio(p) => p.layout(),
        }
    }

    fn configure_frame_duration(&mut self, frame_duration: FrameDuration) {
        match self {
            Self::PipeWire(p) => p.configure_frame_duration(frame_duration),
            Self::Pulse(p) => p.configure_frame_duration(frame_duration),
            #[cfg(target_os = "macos")]
            Self::CoreAudio(p) => p.configure_frame_duration(frame_duration),
        }
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        match self {
            Self::PipeWire(p) => p.write_frame(pcm),
            Self::Pulse(p) => p.write_frame(pcm),
            #[cfg(target_os = "macos")]
            Self::CoreAudio(p) => p.write_frame(pcm),
        }
    }

    fn pause_idle(&mut self) -> Result<()> {
        match self {
            Self::PipeWire(p) => p.pause_idle(),
            Self::Pulse(p) => p.pause_idle(),
            #[cfg(target_os = "macos")]
            Self::CoreAudio(p) => p.pause_idle(),
        }
    }

    fn is_active(&self) -> bool {
        match self {
            Self::PipeWire(p) => p.is_active(),
            Self::Pulse(p) => p.is_active(),
            #[cfg(target_os = "macos")]
            Self::CoreAudio(p) => p.is_active(),
        }
    }

    fn estimated_output_latency_us(&self) -> Option<u32> {
        match self {
            Self::PipeWire(p) => p.estimated_output_latency_us(),
            Self::Pulse(p) => p.estimated_output_latency_us(),
            #[cfg(target_os = "macos")]
            Self::CoreAudio(p) => p.estimated_output_latency_us(),
        }
    }
}

/// Static-dispatch [`MicOutputFactory`] selecting PipeWire or PulseAudio CLI.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum SelectedMicOutputFactory {
    PipeWire(PipeWireMicOutputFactory),
    Pulse(PulseCliMicOutputFactory),
}

impl MicOutputFactory for SelectedMicOutputFactory {
    type Decoder = OpusAudioDecoder;
    type Playback = AudioPlaybackSink;

    fn open_mic_output(
        &self,
        frame_duration: FrameDuration,
    ) -> Result<(Self::Decoder, Self::Playback)> {
        match self {
            Self::PipeWire(f) => f
                .open_mic_output(frame_duration)
                .map(|(d, p)| (d, AudioPlaybackSink::PipeWire(p))),
            Self::Pulse(f) => f
                .open_mic_output(frame_duration)
                .map(|(d, p)| (d, AudioPlaybackSink::Pulse(p))),
        }
    }
}

/// Static-dispatch [`MicInputFactory`] selecting PipeWire, PulseAudio CLI, or
/// macOS CoreAudio.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum SelectedMicInputFactory {
    PipeWire(PipeWireMicInputFactory),
    Pulse(PulseCliMicInputFactory),
    #[cfg(target_os = "macos")]
    CoreAudio(CoreAudioMicInputFactory),
}

impl MicInputFactory for SelectedMicInputFactory {
    type Capture = AudioCaptureStream;
    type Encoder = OpusAudioEncoder;

    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture> {
        match self {
            Self::PipeWire(f) => f
                .open_capture(frame_duration)
                .map(AudioCaptureStream::PipeWire),
            Self::Pulse(f) => f
                .open_capture(frame_duration)
                .map(AudioCaptureStream::Pulse),
            #[cfg(target_os = "macos")]
            Self::CoreAudio(f) => f
                .open_capture(frame_duration)
                .map(AudioCaptureStream::CoreAudio),
        }
    }

    fn create_encoder(
        &self,
        bitrate_kbps: u16,
        dtx_enabled: bool,
        frame_duration: FrameDuration,
    ) -> Result<Self::Encoder> {
        match self {
            Self::PipeWire(f) => f.create_encoder(bitrate_kbps, dtx_enabled, frame_duration),
            Self::Pulse(f) => f.create_encoder(bitrate_kbps, dtx_enabled, frame_duration),
            #[cfg(target_os = "macos")]
            Self::CoreAudio(f) => f.create_encoder(bitrate_kbps, dtx_enabled, frame_duration),
        }
    }
}
