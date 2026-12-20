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

//! Native macOS CoreAudio (`AudioToolbox.framework` `AudioQueue` +
//! `CoreAudio.framework` HAL latency queries) playback and opt-in microphone
//! capture backend for `audiofwd`.
//!
//! Format descriptors, PCM `i16`/`f32` conversion, latency math, and ring-buffer
//! callback state transitions live in platform-neutral Rust so they compile and
//! run under Linux unit tests and Miri; only the `AudioToolbox` / `CoreAudio` /
//! `CoreFoundation` framework FFI calls are gated on `target_os = "macos"`.

use std::ffi::c_void;
#[cfg(target_os = "macos")]
use std::fmt;
#[cfg(target_os = "macos")]
use std::io;
use std::mem::offset_of;
use std::mem::size_of;
#[cfg(target_os = "macos")]
use std::os::fd::AsFd;
#[cfg(target_os = "macos")]
use std::os::fd::BorrowedFd;
#[cfg(target_os = "macos")]
use std::ptr;
#[cfg(target_os = "macos")]
use std::slice;
#[cfg(target_os = "macos")]
use std::sync::Arc;
#[cfg(target_os = "macos")]
use std::sync::Mutex;
#[cfg(target_os = "macos")]
use std::sync::atomic::AtomicBool;
#[cfg(target_os = "macos")]
use std::sync::atomic::AtomicU64;
#[cfg(target_os = "macos")]
use std::sync::atomic::Ordering;

use anyhow::Result;
use anyhow::bail;
#[cfg(target_os = "macos")]
use tracing::debug;
#[cfg(target_os = "macos")]
use tracing::warn;

#[cfg(target_os = "macos")]
use crate::client::MicInputFactory;
#[cfg(target_os = "macos")]
use crate::codec::AudioEncoderFactory;
use crate::codec::ChannelLayout;
#[cfg(target_os = "macos")]
use crate::codec::OpusAudioEncoder;
#[cfg(target_os = "macos")]
use crate::codec::OpusAudioEncoderFactory;
use crate::codec::pcm_i16_to_s16le_bytes;
use crate::codec::s16le_bytes_to_pcm_i16;
#[cfg(target_os = "macos")]
use crate::pipewire::MAX_CAPTURE_RING_FRAMES;
#[cfg(target_os = "macos")]
use crate::pipewire::MAX_PLAYBACK_RING_FRAMES;
use crate::pipewire::PcmRingBuffer;
use crate::protocol::FrameDuration;
#[cfg(any(target_os = "macos", test))]
use crate::protocol::SAMPLE_RATE;
#[cfg(target_os = "macos")]
use crate::pulse::AudioCapture;
#[cfg(target_os = "macos")]
use crate::pulse::AudioPlayback;
#[cfg(target_os = "macos")]
use crate::pulse::CaptureRead;
#[cfg(target_os = "macos")]
use crate::systemd::WakeupFd;

#[cfg(test)]
#[path = "coreaudio_tests.rs"]
mod tests;

/// Maximum CoreAudio device UID length accepted via `--device` / `--mic-device`.
pub const MAX_COREAUDIO_DEVICE_UID_LEN: usize = 256;

/// Number of `AudioQueue` buffers kept in flight per stream (`3` buffers =
/// `30 ms` at `10 ms` frames or `60 ms` at `20 ms` frames).
pub const AUDIO_QUEUE_BUFFER_COUNT: usize = 3;

/// Apple CoreAudio `OSStatus` status code (`0` = `noErr`).
pub type OSStatus = i32;

/// `noErr` success code returned by CoreAudio / AudioToolbox calls.
pub const OS_STATUS_OK: OSStatus = 0;

/// `kAudioFormatUnsupportedDataFormatError` (`'fmt?'` = `1718449215`).
pub const K_AUDIO_FORMAT_UNSUPPORTED_DATA_FORMAT_ERROR: OSStatus =
    u32::from_be_bytes(*b"fmt?") as OSStatus;

/// `kAudioFormatLinearPCM` (`'lpcm'`).
pub const K_AUDIO_FORMAT_LINEAR_PCM: u32 = u32::from_be_bytes(*b"lpcm");

/// `kAudioFormatFlagIsFloat`.
pub const K_AUDIO_FORMAT_FLAG_IS_FLOAT: u32 = 1 << 0;

/// `kAudioFormatFlagIsSignedInteger`.
pub const K_AUDIO_FORMAT_FLAG_IS_SIGNED_INTEGER: u32 = 1 << 2;

/// `kAudioFormatFlagIsPacked`.
pub const K_AUDIO_FORMAT_FLAG_IS_PACKED: u32 = 1 << 3;

/// `kAudioQueueProperty_CurrentDevice` (`'aqcd'`).
pub const K_AUDIO_QUEUE_PROPERTY_CURRENT_DEVICE: u32 = u32::from_be_bytes(*b"aqcd");

/// `kAudioObjectSystemObject` (`1`).
pub const K_AUDIO_OBJECT_SYSTEM_OBJECT: u32 = 1;

/// `kAudioObjectUnknown` (`0`).
pub const K_AUDIO_OBJECT_UNKNOWN: u32 = 0;

/// `kAudioObjectPropertyScopeGlobal` (`'glob'`).
pub const K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL: u32 = u32::from_be_bytes(*b"glob");

/// `kAudioObjectPropertyScopeOutput` (`'outp'`).
pub const K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT: u32 = u32::from_be_bytes(*b"outp");

/// `kAudioObjectPropertyElementMain` (`0`).
pub const K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN: u32 = 0;

/// `kAudioHardwarePropertyDefaultOutputDevice` (`'dOut'`).
pub const K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE: u32 = u32::from_be_bytes(*b"dOut");

/// `kAudioHardwarePropertyTranslateUIDToDevice` (`'uidd'`).
pub const K_AUDIO_HARDWARE_PROPERTY_TRANSLATE_UID_TO_DEVICE: u32 = u32::from_be_bytes(*b"uidd");

/// `kAudioDevicePropertyLatency` (`'ltnc'`).
pub const K_AUDIO_DEVICE_PROPERTY_LATENCY: u32 = u32::from_be_bytes(*b"ltnc");

/// `kAudioDevicePropertySafetyOffset` (`'saft'`).
pub const K_AUDIO_DEVICE_PROPERTY_SAFETY_OFFSET: u32 = u32::from_be_bytes(*b"saft");

/// `kAudioDevicePropertyBufferFrameSize` (`'fsiz'`).
pub const K_AUDIO_DEVICE_PROPERTY_BUFFER_FRAME_SIZE: u32 = u32::from_be_bytes(*b"fsiz");

/// `kAudioDevicePropertyNominalSampleRate` (`'nsrt'`).
pub const K_AUDIO_DEVICE_PROPERTY_NOMINAL_SAMPLE_RATE: u32 = u32::from_be_bytes(*b"nsrt");

/// `kAudioDevicePropertyStreams` (`'stm#'`).
pub const K_AUDIO_DEVICE_PROPERTY_STREAMS: u32 = u32::from_be_bytes(*b"stm#");

/// `kAudioStreamPropertyLatency` (`'ltnc'`).
pub const K_AUDIO_STREAM_PROPERTY_LATENCY: u32 = u32::from_be_bytes(*b"ltnc");

/// `kCFStringEncodingUTF8` (`0x0800_0100`).
#[cfg(target_os = "macos")]
const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

/// C ABI `AudioStreamBasicDescription` from `<CoreAudioTypes/CoreAudioBaseTypes.h>`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct AudioStreamBasicDescription {
    pub m_sample_rate: f64,
    pub m_format_id: u32,
    pub m_format_flags: u32,
    pub m_bytes_per_packet: u32,
    pub m_frames_per_packet: u32,
    pub m_bytes_per_frame: u32,
    pub m_channels_per_frame: u32,
    pub m_bits_per_channel: u32,
    pub m_reserved: u32,
}

const _: () = {
    assert!(size_of::<AudioStreamBasicDescription>() == 40);
    assert!(offset_of!(AudioStreamBasicDescription, m_sample_rate) == 0);
    assert!(offset_of!(AudioStreamBasicDescription, m_format_id) == 8);
    assert!(offset_of!(AudioStreamBasicDescription, m_format_flags) == 12);
    assert!(offset_of!(AudioStreamBasicDescription, m_bytes_per_packet) == 16);
    assert!(offset_of!(AudioStreamBasicDescription, m_frames_per_packet) == 20);
    assert!(offset_of!(AudioStreamBasicDescription, m_bytes_per_frame) == 24);
    assert!(offset_of!(AudioStreamBasicDescription, m_channels_per_frame) == 28);
    assert!(offset_of!(AudioStreamBasicDescription, m_bits_per_channel) == 32);
    assert!(offset_of!(AudioStreamBasicDescription, m_reserved) == 36);
};

/// C ABI `AudioStreamPacketDescription` from `<CoreAudioTypes/CoreAudioBaseTypes.h>`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub struct AudioStreamPacketDescription {
    pub m_start_offset: i64,
    pub m_variable_frames_in_packet: u32,
    pub m_data_byte_size: u32,
}

const _: () = {
    assert!(size_of::<AudioStreamPacketDescription>() == 16);
};

/// C ABI `SMPTETime` from `<CoreAudioTypes/CoreAudioBaseTypes.h>`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub struct SmpteTime {
    pub m_subframes: i16,
    pub m_subframe_divisor: i16,
    pub m_counter: u32,
    pub m_type: u32,
    pub m_flags: u32,
    pub m_hours: i16,
    pub m_minutes: i16,
    pub m_seconds: i16,
    pub m_frames: i16,
}

const _: () = {
    assert!(size_of::<SmpteTime>() == 24);
};

/// C ABI `AudioTimeStamp` from `<CoreAudioTypes/CoreAudioBaseTypes.h>`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq)]
pub struct AudioTimeStamp {
    pub m_sample_time: f64,
    pub m_host_time: u64,
    pub m_rate_scalar: f64,
    pub m_word_clock_time: u64,
    pub m_smpte_time: SmpteTime,
    pub m_flags: u32,
    pub m_reserved: u32,
}

const _: () = {
    assert!(size_of::<AudioTimeStamp>() == 64);
    assert!(offset_of!(AudioTimeStamp, m_smpte_time) == 32);
    assert!(offset_of!(AudioTimeStamp, m_flags) == 56);
};

/// C ABI `AudioQueueBuffer` from `<AudioToolbox/AudioQueue.h>`.
#[repr(C)]
#[derive(Debug)]
pub struct AudioQueueBuffer {
    pub m_audio_data_bytes_capacity: u32,
    pub m_audio_data: *mut c_void,
    pub m_audio_data_byte_size: u32,
    pub m_user_data: *mut c_void,
    pub m_packet_description_capacity: u32,
    pub m_packet_descriptions: *mut AudioStreamPacketDescription,
    pub m_packet_description_count: u32,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<AudioQueueBuffer>() == 56);
    assert!(offset_of!(AudioQueueBuffer, m_audio_data_bytes_capacity) == 0);
    assert!(offset_of!(AudioQueueBuffer, m_audio_data) == 8);
    assert!(offset_of!(AudioQueueBuffer, m_audio_data_byte_size) == 16);
    assert!(offset_of!(AudioQueueBuffer, m_user_data) == 24);
    assert!(offset_of!(AudioQueueBuffer, m_packet_description_capacity) == 32);
    assert!(offset_of!(AudioQueueBuffer, m_packet_descriptions) == 40);
    assert!(offset_of!(AudioQueueBuffer, m_packet_description_count) == 48);
};

/// C ABI `AudioObjectPropertyAddress` from `<CoreAudio/AudioHardwareBase.h>`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct AudioObjectPropertyAddress {
    pub m_selector: u32,
    pub m_scope: u32,
    pub m_element: u32,
}

const _: () = {
    assert!(size_of::<AudioObjectPropertyAddress>() == 12);
};

/// Linear PCM sample encoding negotiated with CoreAudio `AudioQueue`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Default)]
pub enum CoreAudioSampleFormat {
    /// 16-bit signed little-endian packed interleaved linear PCM (`i16`).
    #[default]
    S16,
    /// 32-bit native-endian IEEE 754 float packed interleaved linear PCM (`f32`).
    F32,
}

impl CoreAudioSampleFormat {
    /// Returns the number of bytes per single channel sample.
    #[inline]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::S16 => 2,
            Self::F32 => 4,
        }
    }

    /// Builds the matching `AudioStreamBasicDescription` for `sample_rate` and
    /// interleaved `layout`.
    pub fn asbd(self, sample_rate: u32, layout: ChannelLayout) -> AudioStreamBasicDescription {
        let channels = u32::from(layout.channels());
        let bytes_per_sample = self.bytes_per_sample() as u32;
        let bytes_per_frame = channels * bytes_per_sample;
        let (flags, bits_per_channel) = match self {
            Self::S16 => (
                K_AUDIO_FORMAT_FLAG_IS_SIGNED_INTEGER | K_AUDIO_FORMAT_FLAG_IS_PACKED,
                16,
            ),
            Self::F32 => (
                K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
                32,
            ),
        };
        AudioStreamBasicDescription {
            m_sample_rate: f64::from(sample_rate),
            m_format_id: K_AUDIO_FORMAT_LINEAR_PCM,
            m_format_flags: flags,
            m_bytes_per_packet: bytes_per_frame,
            m_frames_per_packet: 1,
            m_bytes_per_frame: bytes_per_frame,
            m_channels_per_frame: channels,
            m_bits_per_channel: bits_per_channel,
            m_reserved: 0,
        }
    }
}

/// Validates an optional CoreAudio device UID passed via `--device` or
/// `--mic-device` (non-empty, `<= 256` bytes, no NUL or ASCII control chars).
pub fn validate_coreaudio_device_uid(uid: &str) -> Result<()> {
    if uid.is_empty() || uid.len() > MAX_COREAUDIO_DEVICE_UID_LEN {
        bail!(
            "Invalid CoreAudio device UID {uid:?}: length must be 1..={MAX_COREAUDIO_DEVICE_UID_LEN} bytes.",
        );
    }
    if uid.bytes().any(|b| b < 0x20 || b == 0x7F) {
        bail!("Invalid CoreAudio device UID {uid:?}: control characters are not allowed.");
    }
    Ok(())
}

/// Formats an Apple `OSStatus` code with its 4-character FourCC representation
/// when all four big-endian bytes are printable ASCII.
pub fn format_os_status(status: OSStatus) -> String {
    let bytes = (status as u32).to_be_bytes();
    if bytes.iter().all(|&b| (0x20..=0x7E).contains(&b)) {
        let fourcc = std::str::from_utf8(&bytes).expect("ASCII bytes are valid UTF-8");
        format!("{status} ('{fourcc}')")
    } else {
        status.to_string()
    }
}

/// Converts interleaved `i16` PCM samples to native-endian `f32` bytes in
/// `[-1.0, 1.0]` (`out_bytes.len()` must be `samples.len() * 4`).
pub fn pcm_i16_to_f32_bytes(samples: &[i16], out_bytes: &mut [u8]) {
    assert_eq!(
        out_bytes.len(),
        samples.len() * 4,
        "f32 output byte buffer length mismatch",
    );
    const INV_SCALE: f32 = 1.0 / 32768.0;
    let (chunks, _) = out_bytes.as_chunks_mut::<4>();
    for (&sample, dst) in samples.iter().zip(chunks) {
        let f = (f32::from(sample) * INV_SCALE).clamp(-1.0, 1.0);
        *dst = f.to_ne_bytes();
    }
}

/// Converts native-endian `f32` PCM bytes (`in_bytes.len() == out.len() * 4`)
/// to saturated `i16` samples, mapping non-finite (`NaN`/`inf`) values safely.
pub fn pcm_f32_bytes_to_i16(in_bytes: &[u8], out: &mut [i16]) {
    assert_eq!(
        in_bytes.len(),
        out.len() * 4,
        "f32 input byte buffer length mismatch",
    );
    let (chunks, _) = in_bytes.as_chunks::<4>();
    for (&arr, dst) in chunks.iter().zip(out.iter_mut()) {
        let f = f32::from_ne_bytes(arr);
        *dst = if f.is_nan() {
            0
        } else {
            let scaled = (f.clamp(-1.0, 1.0) * 32768.0).round();
            scaled.clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
        };
    }
}

/// Computes the total CoreAudio playback output latency in microseconds by
/// summing hardware HAL latency (device + stream + safety offset + IO buffer
/// frames at the device's nominal sample rate), in-flight `AudioQueue` buffer
/// latency, and samples currently queued in the backend [`PcmRingBuffer`].
pub fn compute_coreaudio_output_latency_us(
    hal_total_frames: u32,
    hal_sample_rate_hz: f64,
    in_flight_aq_buffers: usize,
    buffer_duration_us: u32,
    ring_queued_samples: usize,
    channels: u8,
    stream_sample_rate_hz: u32,
) -> u32 {
    let hal_us =
        if hal_total_frames > 0 && hal_sample_rate_hz.is_finite() && hal_sample_rate_hz > 0.0 {
            ((f64::from(hal_total_frames) * 1_000_000.0) / hal_sample_rate_hz)
                .round()
                .clamp(0.0, f64::from(u32::MAX)) as u64
        } else {
            0
        };
    let aq_us = (in_flight_aq_buffers as u64).saturating_mul(u64::from(buffer_duration_us));
    let ch = usize::from(channels.max(1));
    let ring_frames = (ring_queued_samples / ch) as u64;
    let sr = u64::from(stream_sample_rate_hz.max(1));
    let ring_us = ring_frames.saturating_mul(1_000_000).saturating_add(sr / 2) / sr;
    hal_us
        .saturating_add(aq_us)
        .saturating_add(ring_us)
        .min(u64::from(u32::MAX)) as u32
}

/// Pure-Rust CoreAudio playback callback buffer filler.
///
/// Pops up to `target_samples` from `ring`, zero-fills any trailing underrun
/// samples so the realtime audio callback never blocks, and encodes into
/// `out_bytes` according to `format`. Returns `(bytes_written, had_underrun)`.
pub fn fill_output_buffer_bytes(
    ring: &mut PcmRingBuffer,
    layout: ChannelLayout,
    format: CoreAudioSampleFormat,
    out_bytes: &mut [u8],
    scratch: &mut Vec<i16>,
) -> (usize, bool) {
    let channels = usize::from(layout.channels());
    let frame_bytes = channels * format.bytes_per_sample();
    let aligned_bytes = (out_bytes.len() / frame_bytes) * frame_bytes;
    let total_samples = aligned_bytes / format.bytes_per_sample();
    if total_samples == 0 {
        return (0, false);
    }

    scratch.clear();
    scratch.resize(total_samples, 0);
    let available_samples = (ring.len() / channels) * channels;
    let to_pop = available_samples.min(total_samples);
    if to_pop > 0 {
        let popped = ring.pop_exact(&mut scratch[..to_pop]);
        assert!(
            popped,
            "PcmRingBuffer::pop_exact failed for verified available_samples"
        );
    }
    let underrun = to_pop < total_samples;

    let dst = &mut out_bytes[..aligned_bytes];
    match format {
        CoreAudioSampleFormat::S16 => pcm_i16_to_s16le_bytes(scratch, dst),
        CoreAudioSampleFormat::F32 => pcm_i16_to_f32_bytes(scratch, dst),
    }
    (aligned_bytes, underrun)
}

/// Shared state protected by a mutex between CoreAudio's capture callback
/// thread and `CoreAudioCapture::try_read_frame`.
#[derive(Debug)]
pub struct CoreAudioCaptureShared {
    pub ring: PcmRingBuffer,
    pub frame_samples: usize,
    pub closed: bool,
    pub error: Option<String>,
}

/// Pure-Rust CoreAudio input callback buffer ingester.
///
/// Decodes `in_bytes` (`S16` or `F32`) into `scratch`, pushes whole frames into
/// `shared.ring` (dropping oldest samples on overflow), and returns
/// `(ingested_samples, should_wake)` where `should_wake` is `true` when at
/// least one complete `frame_samples` frame is queued for the poll loop.
pub fn ingest_input_buffer_bytes(
    shared: &mut CoreAudioCaptureShared,
    layout: ChannelLayout,
    format: CoreAudioSampleFormat,
    in_bytes: &[u8],
    scratch: &mut Vec<i16>,
) -> (usize, bool) {
    let channels = usize::from(layout.channels());
    let frame_bytes = channels * format.bytes_per_sample();
    let aligned_bytes = (in_bytes.len() / frame_bytes) * frame_bytes;
    let sample_count = aligned_bytes / format.bytes_per_sample();
    if sample_count == 0 {
        return (0, false);
    }

    scratch.clear();
    scratch.resize(sample_count, 0);
    let src = &in_bytes[..aligned_bytes];
    match format {
        CoreAudioSampleFormat::S16 => s16le_bytes_to_pcm_i16(src, scratch),
        CoreAudioSampleFormat::F32 => pcm_f32_bytes_to_i16(src, scratch),
    }
    let _ = shared.ring.push_drop_oldest(scratch);
    let should_wake = shared.ring.len() >= shared.frame_samples;
    (sample_count, should_wake)
}

/// Computes the `AudioQueue` buffer byte size for one negotiated frame.
#[inline]
pub const fn audio_queue_buffer_bytes(
    layout: ChannelLayout,
    frame_duration: FrameDuration,
    format: CoreAudioSampleFormat,
) -> usize {
    layout.frame_samples(frame_duration) * format.bytes_per_sample()
}

// --- macOS CoreAudio / AudioToolbox / CoreFoundation live backend ---

/// Opaque `AudioQueueRef` target type (`struct OpaqueAudioQueue`).
#[cfg(target_os = "macos")]
enum OpaqueAudioQueue {}

/// Opaque `CFStringRef` target type (`struct __CFString`).
#[cfg(target_os = "macos")]
enum OpaqueCfString {}

/// Opaque `CFRunLoopRef` target type (`struct __CFRunLoop`).
#[cfg(target_os = "macos")]
enum OpaqueCfRunLoop {}

#[cfg(target_os = "macos")]
type AudioQueueRef = *mut OpaqueAudioQueue;
#[cfg(target_os = "macos")]
type AudioQueueBufferRef = *mut AudioQueueBuffer;
#[cfg(target_os = "macos")]
type CfStringRef = *const OpaqueCfString;
#[cfg(target_os = "macos")]
type CfRunLoopRef = *mut OpaqueCfRunLoop;
#[cfg(target_os = "macos")]
type AudioObjectId = u32;

#[cfg(target_os = "macos")]
type AudioQueueOutputCallback = unsafe extern "C" fn(
    in_user_data: *mut c_void,
    in_aq: AudioQueueRef,
    in_buffer: AudioQueueBufferRef,
);

#[cfg(target_os = "macos")]
type AudioQueueInputCallback = unsafe extern "C" fn(
    in_user_data: *mut c_void,
    in_aq: AudioQueueRef,
    in_buffer: AudioQueueBufferRef,
    in_start_time: *const AudioTimeStamp,
    in_number_packet_descriptions: u32,
    in_packet_descs: *const AudioStreamPacketDescription,
);

#[cfg(target_os = "macos")]
#[link(name = "AudioToolbox", kind = "framework")]
// SAFETY: Signatures match Apple's `<AudioToolbox/AudioQueue.h>` C ABI on
// macOS (`aarch64-apple-darwin` and `x86_64-apple-darwin`).
unsafe extern "C" {
    fn AudioQueueNewOutput(
        in_format: *const AudioStreamBasicDescription,
        in_callback_proc: AudioQueueOutputCallback,
        in_user_data: *mut c_void,
        in_callback_run_loop: CfRunLoopRef,
        in_callback_run_loop_mode: CfStringRef,
        in_flags: u32,
        out_aq: *mut AudioQueueRef,
    ) -> OSStatus;

    fn AudioQueueNewInput(
        in_format: *const AudioStreamBasicDescription,
        in_callback_proc: AudioQueueInputCallback,
        in_user_data: *mut c_void,
        in_callback_run_loop: CfRunLoopRef,
        in_callback_run_loop_mode: CfStringRef,
        in_flags: u32,
        out_aq: *mut AudioQueueRef,
    ) -> OSStatus;

    fn AudioQueueAllocateBuffer(
        in_aq: AudioQueueRef,
        in_buffer_byte_size: u32,
        out_buffer: *mut AudioQueueBufferRef,
    ) -> OSStatus;

    fn AudioQueueEnqueueBuffer(
        in_aq: AudioQueueRef,
        in_buffer: AudioQueueBufferRef,
        in_num_packet_descs: u32,
        in_packet_descs: *const AudioStreamPacketDescription,
    ) -> OSStatus;

    fn AudioQueueStart(in_aq: AudioQueueRef, in_start_time: *const AudioTimeStamp) -> OSStatus;

    fn AudioQueueStop(in_aq: AudioQueueRef, in_immediate: u8) -> OSStatus;

    fn AudioQueueDispose(in_aq: AudioQueueRef, in_immediate: u8) -> OSStatus;

    fn AudioQueueSetProperty(
        in_aq: AudioQueueRef,
        in_id: u32,
        in_data: *const c_void,
        in_data_size: u32,
    ) -> OSStatus;
}

#[cfg(target_os = "macos")]
#[link(name = "CoreAudio", kind = "framework")]
// SAFETY: Signatures match Apple's `<CoreAudio/AudioHardware.h>` C ABI on
// macOS.
unsafe extern "C" {
    fn AudioObjectGetPropertyDataSize(
        in_object_id: AudioObjectId,
        in_address: *const AudioObjectPropertyAddress,
        in_qualifier_data_size: u32,
        in_qualifier_data: *const c_void,
        out_data_size: *mut u32,
    ) -> OSStatus;

    fn AudioObjectGetPropertyData(
        in_object_id: AudioObjectId,
        in_address: *const AudioObjectPropertyAddress,
        in_qualifier_data_size: u32,
        in_qualifier_data: *const c_void,
        io_data_size: *mut u32,
        out_data: *mut c_void,
    ) -> OSStatus;
}

#[cfg(target_os = "macos")]
#[link(name = "CoreFoundation", kind = "framework")]
// SAFETY: Signatures match Apple's `<CoreFoundation/CFString.h>` and
// `<CoreFoundation/CFBase.h>` C ABI on macOS.
unsafe extern "C" {
    fn CFStringCreateWithBytes(
        alloc: *const c_void,
        bytes: *const u8,
        num_bytes: isize,
        encoding: u32,
        is_external_representation: u8,
    ) -> CfStringRef;

    fn CFRelease(cf: *const c_void);
}

#[cfg(target_os = "macos")]
/// RAII wrapper releasing an owned `CFStringRef` on drop.
struct CfStringGuard(CfStringRef);

#[cfg(target_os = "macos")]
impl CfStringGuard {
    fn from_str(s: &str) -> Result<Self> {
        let len = isize::try_from(s.len())
            .map_err(|_| anyhow::anyhow!("CoreAudio device UID length overflow."))?;
        // SAFETY:
        // Operation: `CFStringCreateWithBytes(NULL, s.as_ptr(), len, kCFStringEncodingUTF8, 0)`.
        // Contract: `bytes` must point to `len` valid UTF-8 bytes for the
        // duration of the call; `alloc == NULL` uses the default allocator.
        // Evidence: `s` is a valid Rust `&str`, `len == s.len()`, and the
        // returned owned `CFStringRef` (if non-null) is released in `Drop`.
        let cf = unsafe {
            CFStringCreateWithBytes(ptr::null(), s.as_ptr(), len, K_CF_STRING_ENCODING_UTF8, 0)
        };
        if cf.is_null() {
            bail!("CFStringCreateWithBytes failed for CoreAudio device UID.");
        }
        Ok(Self(cf))
    }

    fn as_ptr(&self) -> CfStringRef {
        self.0
    }
}

#[cfg(target_os = "macos")]
impl Drop for CfStringGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a non-null owned `CFStringRef` created by
        // `CFStringCreateWithBytes` and released exactly once here.
        unsafe {
            CFRelease(self.0.cast::<c_void>());
        }
    }
}

#[cfg(target_os = "macos")]
fn set_queue_current_device(queue: AudioQueueRef, device_uid: &str) -> Result<()> {
    let cf_uid = CfStringGuard::from_str(device_uid)?;
    let cf_ref: CfStringRef = cf_uid.as_ptr();
    // SAFETY:
    // Operation: `AudioQueueSetProperty(queue, kAudioQueueProperty_CurrentDevice, &cf_ref, sizeof(CFStringRef))`.
    // Contract: `queue` is a valid live `AudioQueueRef`, and `in_data` points
    // to a live `CFStringRef` of `size_of::<CfStringRef>()` bytes.
    // Evidence: `cf_ref` lives on the stack and `cf_uid` retains ownership
    // across the synchronous `AudioQueueSetProperty` call.
    let status = unsafe {
        AudioQueueSetProperty(
            queue,
            K_AUDIO_QUEUE_PROPERTY_CURRENT_DEVICE,
            (&raw const cf_ref).cast::<c_void>(),
            size_of::<CfStringRef>() as u32,
        )
    };
    if status != OS_STATUS_OK {
        bail!(
            "CoreAudio failed to select device UID {device_uid:?}: OSStatus {}.",
            format_os_status(status),
        );
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn get_audio_object_u32(object_id: AudioObjectId, selector: u32, scope: u32) -> Option<u32> {
    let addr = AudioObjectPropertyAddress {
        m_selector: selector,
        m_scope: scope,
        m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
    };
    let mut val: u32 = 0;
    let mut size = size_of::<u32>() as u32;
    // SAFETY:
    // Operation: `AudioObjectGetPropertyData` reading a `u32` property.
    // Contract: `in_address` points to a valid `AudioObjectPropertyAddress`,
    // `io_data_size` holds `size_of::<u32>()`, and `out_data` points to an
    // initialized writable `u32`.
    let status = unsafe {
        AudioObjectGetPropertyData(
            object_id,
            &raw const addr,
            0,
            ptr::null(),
            &raw mut size,
            (&raw mut val).cast::<c_void>(),
        )
    };
    (status == OS_STATUS_OK && size == size_of::<u32>() as u32).then_some(val)
}

#[cfg(target_os = "macos")]
fn get_audio_object_f64(object_id: AudioObjectId, selector: u32, scope: u32) -> Option<f64> {
    let addr = AudioObjectPropertyAddress {
        m_selector: selector,
        m_scope: scope,
        m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
    };
    let mut val: f64 = 0.0;
    let mut size = size_of::<f64>() as u32;
    // SAFETY:
    // Operation: `AudioObjectGetPropertyData` reading an `f64` property.
    // Contract: `in_address`, `io_data_size`, and `out_data` point to live
    // aligned stack values sized to `size_of::<f64>()`.
    let status = unsafe {
        AudioObjectGetPropertyData(
            object_id,
            &raw const addr,
            0,
            ptr::null(),
            &raw mut size,
            (&raw mut val).cast::<c_void>(),
        )
    };
    (status == OS_STATUS_OK && size == size_of::<f64>() as u32).then_some(val)
}

#[cfg(target_os = "macos")]
fn resolve_output_device_id(device_uid: Option<&str>) -> Option<AudioObjectId> {
    if let Some(uid) = device_uid {
        let cf_uid = CfStringGuard::from_str(uid).ok()?;
        let cf_ref: CfStringRef = cf_uid.as_ptr();
        let addr = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_HARDWARE_PROPERTY_TRANSLATE_UID_TO_DEVICE,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        let mut dev_id: AudioObjectId = K_AUDIO_OBJECT_UNKNOWN;
        let mut size = size_of::<AudioObjectId>() as u32;
        // SAFETY:
        // Operation: `AudioObjectGetPropertyData` translating a `CFStringRef`
        // qualifier into an `AudioObjectId`.
        // Contract: `in_qualifier_data` points to a live `CFStringRef` of
        // `size_of::<CfStringRef>()` bytes and `out_data` points to a live
        // writable `AudioObjectId`.
        let status = unsafe {
            AudioObjectGetPropertyData(
                K_AUDIO_OBJECT_SYSTEM_OBJECT,
                &raw const addr,
                size_of::<CfStringRef>() as u32,
                (&raw const cf_ref).cast::<c_void>(),
                &raw mut size,
                (&raw mut dev_id).cast::<c_void>(),
            )
        };
        if status == OS_STATUS_OK && dev_id != K_AUDIO_OBJECT_UNKNOWN {
            return Some(dev_id);
        }
    }
    get_audio_object_u32(
        K_AUDIO_OBJECT_SYSTEM_OBJECT,
        K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
    )
    .filter(|&id| id != K_AUDIO_OBJECT_UNKNOWN)
}

#[cfg(target_os = "macos")]
fn query_first_output_stream_latency_frames(device_id: AudioObjectId) -> u32 {
    let addr = AudioObjectPropertyAddress {
        m_selector: K_AUDIO_DEVICE_PROPERTY_STREAMS,
        m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
        m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
    };
    let mut size: u32 = 0;
    // SAFETY:
    // Operation: `AudioObjectGetPropertyDataSize` querying the byte size of
    // the output stream ID array on `device_id`.
    // Contract: `in_address` and `out_data_size` point to live aligned stack
    // values.
    let status = unsafe {
        AudioObjectGetPropertyDataSize(device_id, &raw const addr, 0, ptr::null(), &raw mut size)
    };
    let count = (size as usize) / size_of::<AudioObjectId>();
    if status != OS_STATUS_OK || count == 0 {
        return 0;
    }
    let mut streams = vec![K_AUDIO_OBJECT_UNKNOWN; count];
    let mut out_size = (streams.len() * size_of::<AudioObjectId>()) as u32;
    // SAFETY:
    // Operation: `AudioObjectGetPropertyData` populating `streams`.
    // Contract: `out_data` points to `out_size` writable bytes backed by
    // `streams`.
    let status = unsafe {
        AudioObjectGetPropertyData(
            device_id,
            &raw const addr,
            0,
            ptr::null(),
            &raw mut out_size,
            streams.as_mut_ptr().cast::<c_void>(),
        )
    };
    if status != OS_STATUS_OK || out_size < size_of::<AudioObjectId>() as u32 {
        return 0;
    }
    let stream_id = streams[0];
    if stream_id == K_AUDIO_OBJECT_UNKNOWN {
        return 0;
    }
    get_audio_object_u32(
        stream_id,
        K_AUDIO_STREAM_PROPERTY_LATENCY,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
    )
    .unwrap_or(0)
}

#[cfg(target_os = "macos")]
fn query_hal_output_latency_frames_and_rate(device_uid: Option<&str>) -> (u32, f64) {
    let Some(dev_id) = resolve_output_device_id(device_uid) else {
        return (0, f64::from(SAMPLE_RATE));
    };
    let sample_rate = get_audio_object_f64(
        dev_id,
        K_AUDIO_DEVICE_PROPERTY_NOMINAL_SAMPLE_RATE,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
    )
    .filter(|rate| rate.is_finite() && *rate > 0.0)
    .unwrap_or_else(|| f64::from(SAMPLE_RATE));
    let dev_latency = get_audio_object_u32(
        dev_id,
        K_AUDIO_DEVICE_PROPERTY_LATENCY,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
    )
    .unwrap_or(0);
    let safety_offset = get_audio_object_u32(
        dev_id,
        K_AUDIO_DEVICE_PROPERTY_SAFETY_OFFSET,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
    )
    .unwrap_or(0);
    let io_buffer_frames = get_audio_object_u32(
        dev_id,
        K_AUDIO_DEVICE_PROPERTY_BUFFER_FRAME_SIZE,
        K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
    )
    .unwrap_or(0);
    let stream_latency = query_first_output_stream_latency_frames(dev_id);
    let total_frames = dev_latency
        .saturating_add(stream_latency)
        .saturating_add(safety_offset)
        .saturating_add(io_buffer_frames);
    (total_frames, sample_rate)
}

#[cfg(target_os = "macos")]
struct PlaybackCallbackState {
    layout: ChannelLayout,
    format: CoreAudioSampleFormat,
    ring: Mutex<PcmRingBuffer>,
    scratch: Mutex<Vec<i16>>,
    stopping: AtomicBool,
    underruns: AtomicU64,
}

/// # Safety
///
/// Called by AudioToolbox's internal playback thread while the owning
/// `AudioQueueRef` is alive (strictly before `AudioQueueStop(1)` /
/// `AudioQueueDispose(1)` completes). `in_user_data` must be the raw pointer
/// produced by `Arc::into_raw` for `PlaybackCallbackState`, and `in_buffer`
/// must be a valid buffer allocated by `in_aq`.
#[cfg(target_os = "macos")]
unsafe extern "C" fn coreaudio_output_callback(
    in_user_data: *mut c_void,
    in_aq: AudioQueueRef,
    in_buffer: AudioQueueBufferRef,
) {
    if in_user_data.is_null() || in_aq.is_null() || in_buffer.is_null() {
        return;
    }
    // SAFETY: `in_user_data` points to the live `Arc<PlaybackCallbackState>`
    // kept alive until after synchronous `AudioQueueStop(1)` +
    // `AudioQueueDispose(1)` in `ActiveCoreAudioPlayback::drop`.
    let st = unsafe { &*in_user_data.cast::<PlaybackCallbackState>() };
    if st.stopping.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: `in_buffer` is a valid `AudioQueueBuffer` handed to this
    // callback exclusively by AudioToolbox until re-enqueued below.
    let buf = unsafe { &mut *in_buffer };
    if buf.m_audio_data.is_null() || buf.m_audio_data_bytes_capacity == 0 {
        return;
    }
    let cap = buf.m_audio_data_bytes_capacity as usize;
    // SAFETY: `buf.m_audio_data` points to `cap` writable bytes owned by
    // AudioToolbox for the duration of this callback until
    // `AudioQueueEnqueueBuffer`.
    let out_bytes = unsafe { slice::from_raw_parts_mut(buf.m_audio_data.cast::<u8>(), cap) };

    let (written, underrun) = {
        let mut ring = st
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = st
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        fill_output_buffer_bytes(&mut ring, st.layout, st.format, out_bytes, &mut scratch)
    };
    if underrun {
        st.underruns.fetch_add(1, Ordering::Relaxed);
    }
    buf.m_audio_data_byte_size = written as u32;

    if st.stopping.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: `in_aq` and `in_buffer` are live and `m_audio_data_byte_size`
    // was populated with `written <= m_audio_data_bytes_capacity`.
    let status = unsafe { AudioQueueEnqueueBuffer(in_aq, in_buffer, 0, ptr::null()) };
    if status != OS_STATUS_OK && !st.stopping.load(Ordering::Acquire) {
        warn!(
            status = %format_os_status(status),
            "AudioQueueEnqueueBuffer failed in CoreAudio playback callback.",
        );
    }
}

#[cfg(target_os = "macos")]
struct ActiveCoreAudioPlayback {
    queue: AudioQueueRef,
    state: Arc<PlaybackCallbackState>,
    // Raw pointer copy handed to `AudioQueueNewOutput`, reclaimed via
    // `Arc::from_raw` strictly AFTER `AudioQueueStop(1)` and
    // `AudioQueueDispose(1)` finish in `Drop`.
    callback_state_raw: *const PlaybackCallbackState,
    frame_duration: FrameDuration,
}

// SAFETY:
// Operation: `impl Send for ActiveCoreAudioPlayback`.
// Contract: Transferring ownership to another thread is safe when all
// operations on `queue` and `callback_state_raw` are serialized by `&mut`.
// Evidence: `AudioQueueRef` is a thread-safe CoreAudio handle (its callbacks
// run on AudioToolbox's internal thread with no caller run-loop affinity),
// `Arc<PlaybackCallbackState>` is `Send + Sync`, and `callback_state_raw` is
// only dereferenced on teardown after `AudioQueueDispose`.
#[cfg(target_os = "macos")]
unsafe impl Send for ActiveCoreAudioPlayback {}

#[cfg(target_os = "macos")]
impl ActiveCoreAudioPlayback {
    fn start(
        device_uid: Option<&str>,
        layout: ChannelLayout,
        frame_duration: FrameDuration,
        initial_pcm: &[i16],
    ) -> Result<Self> {
        let mut last_err = None;
        for format in [CoreAudioSampleFormat::S16, CoreAudioSampleFormat::F32] {
            match Self::try_start_with_format(
                device_uid,
                layout,
                frame_duration,
                format,
                initial_pcm,
            ) {
                Ok(active) => return Ok(active),
                Err((status, err)) => {
                    if status == K_AUDIO_FORMAT_UNSUPPORTED_DATA_FORMAT_ERROR
                        && format == CoreAudioSampleFormat::S16
                    {
                        debug!("CoreAudio AudioQueue rejected S16 playback; retrying with F32.");
                        last_err = Some(err);
                        continue;
                    }
                    return Err(err);
                },
            }
        }
        Err(last_err
            .unwrap_or_else(|| anyhow::anyhow!("Failed to open CoreAudio playback stream.")))
    }

    fn try_start_with_format(
        device_uid: Option<&str>,
        layout: ChannelLayout,
        frame_duration: FrameDuration,
        format: CoreAudioSampleFormat,
        initial_pcm: &[i16],
    ) -> std::result::Result<Self, (OSStatus, anyhow::Error)> {
        let frame_samples = layout.frame_samples(frame_duration);
        let mut ring = PcmRingBuffer::new(
            frame_samples * MAX_PLAYBACK_RING_FRAMES,
            usize::from(layout.channels()),
        );
        let _ = ring.push_drop_oldest(initial_pcm);
        let state = Arc::new(PlaybackCallbackState {
            layout,
            format,
            ring: Mutex::new(ring),
            scratch: Mutex::new(Vec::with_capacity(frame_samples)),
            stopping: AtomicBool::new(false),
            underruns: AtomicU64::new(0),
        });
        let callback_state_raw = Arc::into_raw(Arc::clone(&state));
        let asbd = format.asbd(SAMPLE_RATE, layout);
        let mut queue: AudioQueueRef = ptr::null_mut();

        // SAFETY:
        // Operation: `AudioQueueNewOutput(&asbd, callback, callback_state_raw, NULL, NULL, 0, &mut queue)`.
        // Contract: `asbd` is a valid `AudioStreamBasicDescription`,
        // `callback_state_raw` stays alive until after `AudioQueueDispose`,
        // and `NULL` run loop instructs AudioToolbox to dispatch callbacks on
        // its own internal thread.
        let status = unsafe {
            AudioQueueNewOutput(
                &raw const asbd,
                coreaudio_output_callback,
                callback_state_raw.cast_mut().cast::<c_void>(),
                ptr::null_mut(),
                ptr::null(),
                0,
                &raw mut queue,
            )
        };
        if status != OS_STATUS_OK || queue.is_null() {
            // SAFETY: `AudioQueueNewOutput` failed so no callback can run;
            // reclaim the `Arc` reference created by `Arc::into_raw` above.
            unsafe {
                drop(Arc::from_raw(callback_state_raw));
            }
            return Err((
                status,
                anyhow::anyhow!(
                    "AudioQueueNewOutput ({format:?}) failed: OSStatus {}.",
                    format_os_status(status),
                ),
            ));
        }

        // Construct the RAII guard immediately so any subsequent setup error
        // stops, disposes, and reclaims `callback_state_raw` cleanly.
        let active = Self {
            queue,
            state,
            callback_state_raw,
            frame_duration,
        };

        if let Some(uid) = device_uid
            && let Err(err) = set_queue_current_device(active.queue, uid)
        {
            return Err((0, err));
        }

        let buffer_bytes = audio_queue_buffer_bytes(layout, frame_duration, format) as u32;
        for _ in 0..AUDIO_QUEUE_BUFFER_COUNT {
            let mut buf_ref: AudioQueueBufferRef = ptr::null_mut();
            // SAFETY: `active.queue` is a live `AudioQueueRef` and `buf_ref`
            // is a writable stack slot.
            let alloc_status =
                unsafe { AudioQueueAllocateBuffer(active.queue, buffer_bytes, &raw mut buf_ref) };
            if alloc_status != OS_STATUS_OK || buf_ref.is_null() {
                return Err((
                    alloc_status,
                    anyhow::anyhow!(
                        "AudioQueueAllocateBuffer ({buffer_bytes} B) failed: OSStatus {}.",
                        format_os_status(alloc_status),
                    ),
                ));
            }
            // Pre-fill each initial buffer (buffer 0 receives `initial_pcm`,
            // remaining buffers are zero-primed cleanly) before starting.
            // SAFETY: `buf_ref` was just allocated by `active.queue` with
            // capacity `buffer_bytes` and is not yet enqueued.
            unsafe {
                let buf = &mut *buf_ref;
                let cap = buf.m_audio_data_bytes_capacity as usize;
                let out_bytes = slice::from_raw_parts_mut(buf.m_audio_data.cast::<u8>(), cap);
                let mut ring = active
                    .state
                    .ring
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let mut scratch = active
                    .state
                    .scratch
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let (written, _) =
                    fill_output_buffer_bytes(&mut ring, layout, format, out_bytes, &mut scratch);
                buf.m_audio_data_byte_size = written as u32;
            }
            // SAFETY: `active.queue` and `buf_ref` are live and initialized.
            let enq_status =
                unsafe { AudioQueueEnqueueBuffer(active.queue, buf_ref, 0, ptr::null()) };
            if enq_status != OS_STATUS_OK {
                return Err((
                    enq_status,
                    anyhow::anyhow!(
                        "AudioQueueEnqueueBuffer (priming) failed: OSStatus {}.",
                        format_os_status(enq_status),
                    ),
                ));
            }
        }

        // SAFETY: `active.queue` has `AUDIO_QUEUE_BUFFER_COUNT` primed
        // buffers; `in_start_time == NULL` starts playback immediately.
        let start_status = unsafe { AudioQueueStart(active.queue, ptr::null()) };
        if start_status != OS_STATUS_OK {
            return Err((
                start_status,
                anyhow::anyhow!(
                    "AudioQueueStart (playback) failed: OSStatus {}.",
                    format_os_status(start_status),
                ),
            ));
        }
        debug!(
            ?layout,
            ?format,
            frame_ms = frame_duration.duration_ms(),
            "Started native macOS CoreAudio playback stream.",
        );
        Ok(active)
    }
}

#[cfg(target_os = "macos")]
impl Drop for ActiveCoreAudioPlayback {
    fn drop(&mut self) {
        self.state.stopping.store(true, Ordering::Release);
        // SAFETY:
        // Operation: `AudioQueueStop(self.queue, 1)` followed by
        // `AudioQueueDispose(self.queue, 1)`, then
        // `Arc::from_raw(self.callback_state_raw)`.
        // Contract: Synchronous immediate stop + dispose guarantees all
        // AudioToolbox playback callbacks have exited and no future callback
        // can dereference `self.callback_state_raw`.
        // Evidence: `self.queue` and `self.callback_state_raw` were created
        // together in `try_start_with_format` and are released exactly once
        // here in `Drop`.
        unsafe {
            let stop_status = AudioQueueStop(self.queue, 1);
            if stop_status != OS_STATUS_OK {
                debug!(
                    status = %format_os_status(stop_status),
                    "AudioQueueStop (playback) returned non-zero status on drop.",
                );
            }
            let dispose_status = AudioQueueDispose(self.queue, 1);
            if dispose_status != OS_STATUS_OK {
                warn!(
                    status = %format_os_status(dispose_status),
                    "AudioQueueDispose (playback) returned non-zero status on drop.",
                );
            }
            drop(Arc::from_raw(self.callback_state_raw));
        }
    }
}

/// Native macOS CoreAudio playback sink implementing [`AudioPlayback`]
/// with live HAL + AudioQueue + ring latency reporting for AV lip-sync.
#[cfg(target_os = "macos")]
pub struct CoreAudioPlayback {
    device_uid: Option<String>,
    layout: ChannelLayout,
    frame_duration: FrameDuration,
    active: Option<ActiveCoreAudioPlayback>,
}

#[cfg(target_os = "macos")]
impl fmt::Debug for CoreAudioPlayback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoreAudioPlayback")
            .field("device_uid", &self.device_uid)
            .field("layout", &self.layout)
            .field("frame_duration", &self.frame_duration)
            .field("active", &self.active.is_some())
            .finish()
    }
}

#[cfg(target_os = "macos")]
impl CoreAudioPlayback {
    /// Validates optional `device_uid` and creates a lazy CoreAudio playback
    /// sink (the `AudioQueue` opens on the first `write_frame`).
    pub fn try_new(device_uid: Option<String>, layout: ChannelLayout) -> Result<Self> {
        if let Some(uid) = &device_uid {
            validate_coreaudio_device_uid(uid)?;
        }
        Ok(Self {
            device_uid,
            layout,
            frame_duration: FrameDuration::Ms20,
            active: None,
        })
    }
}

#[cfg(target_os = "macos")]
impl AudioPlayback for CoreAudioPlayback {
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn configure_frame_duration(&mut self, frame_duration: FrameDuration) {
        if self.frame_duration == frame_duration {
            return;
        }
        self.active = None;
        self.frame_duration = frame_duration;
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        let expected_samples = self.layout.frame_samples(self.frame_duration);
        if pcm.len() != expected_samples {
            bail!(
                "CoreAudio playback {:?} PCM length {} does not match expected {expected_samples} samples.",
                self.layout,
                pcm.len(),
            );
        }
        if let Some(active) = &self.active {
            let dropped = {
                let mut ring = active
                    .state
                    .ring
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                ring.push_drop_oldest(pcm)
            };
            if dropped > 0 {
                debug!(
                    dropped_samples = dropped,
                    "CoreAudio playback ring buffer at latency cap; dropped oldest samples.",
                );
            }
            return Ok(());
        }
        let active = ActiveCoreAudioPlayback::start(
            self.device_uid.as_deref(),
            self.layout,
            self.frame_duration,
            pcm,
        )?;
        self.active = Some(active);
        Ok(())
    }

    fn pause_idle(&mut self) -> Result<()> {
        if let Some(active) = self.active.take() {
            debug!("Pausing native macOS CoreAudio playback stream on extended silence.");
            drop(active);
        }
        Ok(())
    }

    fn is_active(&self) -> bool {
        self.active.is_some()
    }

    fn estimated_output_latency_us(&self) -> Option<u32> {
        let (hal_frames, hal_rate) =
            query_hal_output_latency_frames_and_rate(self.device_uid.as_deref());
        let (in_flight_buffers, buffer_duration_us, ring_samples) = match &self.active {
            Some(active) => {
                let ring_len = active
                    .state
                    .ring
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .len();
                (
                    AUDIO_QUEUE_BUFFER_COUNT.saturating_sub(1),
                    active.frame_duration.duration_ms().saturating_mul(1000),
                    ring_len,
                )
            },
            None => (
                AUDIO_QUEUE_BUFFER_COUNT.saturating_sub(1),
                self.frame_duration.duration_ms().saturating_mul(1000),
                0,
            ),
        };
        Some(compute_coreaudio_output_latency_us(
            hal_frames,
            hal_rate,
            in_flight_buffers,
            buffer_duration_us,
            ring_samples,
            self.layout.channels(),
            SAMPLE_RATE,
        ))
    }
}

#[cfg(target_os = "macos")]
struct CaptureCallbackState {
    layout: ChannelLayout,
    format: CoreAudioSampleFormat,
    shared: Arc<Mutex<CoreAudioCaptureShared>>,
    wake_fd: Arc<WakeupFd>,
    scratch: Mutex<Vec<i16>>,
    stopping: AtomicBool,
}

/// # Safety
///
/// Called by AudioToolbox's internal input thread while the owning
/// `AudioQueueRef` is alive (strictly before `AudioQueueStop(1)` /
/// `AudioQueueDispose(1)` completes). `in_user_data` must be the raw pointer
/// produced by `Arc::into_raw` for `CaptureCallbackState`, and `in_buffer`
/// must be a valid buffer allocated by `in_aq`.
#[cfg(target_os = "macos")]
unsafe extern "C" fn coreaudio_input_callback(
    in_user_data: *mut c_void,
    in_aq: AudioQueueRef,
    in_buffer: AudioQueueBufferRef,
    _in_start_time: *const AudioTimeStamp,
    _in_number_packet_descriptions: u32,
    _in_packet_descs: *const AudioStreamPacketDescription,
) {
    if in_user_data.is_null() || in_aq.is_null() || in_buffer.is_null() {
        return;
    }
    // SAFETY: `in_user_data` points to the live `Arc<CaptureCallbackState>`
    // kept alive until after synchronous `AudioQueueStop(1)` +
    // `AudioQueueDispose(1)` in `CoreAudioCapture::drop`.
    let st = unsafe { &*in_user_data.cast::<CaptureCallbackState>() };
    if st.stopping.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: `in_buffer` is a valid `AudioQueueBuffer` handed to this
    // callback exclusively by AudioToolbox until re-enqueued below.
    let buf = unsafe { &*in_buffer };
    let byte_len =
        (buf.m_audio_data_byte_size as usize).min(buf.m_audio_data_bytes_capacity as usize);
    if !buf.m_audio_data.is_null() && byte_len > 0 {
        // SAFETY: `buf.m_audio_data` points to `byte_len` initialized bytes
        // written by AudioToolbox for this callback.
        let in_bytes = unsafe { slice::from_raw_parts(buf.m_audio_data.cast::<u8>(), byte_len) };
        let should_wake = {
            let mut shared = st
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut scratch = st
                .scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (_, wake) = ingest_input_buffer_bytes(
                &mut shared,
                st.layout,
                st.format,
                in_bytes,
                &mut scratch,
            );
            wake
        };
        if should_wake {
            st.wake_fd.wake();
        }
    }

    if st.stopping.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: `in_aq` and `in_buffer` are live; return buffer for next capture.
    let status = unsafe { AudioQueueEnqueueBuffer(in_aq, in_buffer, 0, ptr::null()) };
    if status != OS_STATUS_OK && !st.stopping.load(Ordering::Acquire) {
        let msg = format!(
            "CoreAudio capture re-enqueue failed: OSStatus {}.",
            format_os_status(status),
        );
        warn!("{msg}");
        let mut shared = st
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        shared.closed = true;
        if shared.error.is_none() {
            shared.error = Some(msg);
        }
        drop(shared);
        st.wake_fd.wake();
    }
}

/// Native macOS CoreAudio microphone capture stream implementing
/// [`AudioCapture`] over a bounded ring buffer and non-blocking [`WakeupFd`].
#[cfg(target_os = "macos")]
pub struct CoreAudioCapture {
    layout: ChannelLayout,
    frame_samples: usize,
    queue: AudioQueueRef,
    state: Arc<CaptureCallbackState>,
    callback_state_raw: *const CaptureCallbackState,
}

// SAFETY:
// Operation: `impl Send for CoreAudioCapture`.
// Contract: Transferring ownership across threads is safe when operations on
// `queue` and `callback_state_raw` are serialized by `&mut`.
// Evidence: `AudioQueueRef` callbacks run on AudioToolbox's internal thread
// with no caller run-loop affinity, `Arc<CaptureCallbackState>` is
// `Send + Sync`, and `callback_state_raw` is only reclaimed after synchronous
// `AudioQueueDispose` in `Drop`.
#[cfg(target_os = "macos")]
unsafe impl Send for CoreAudioCapture {}

#[cfg(target_os = "macos")]
impl fmt::Debug for CoreAudioCapture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoreAudioCapture")
            .field("layout", &self.layout)
            .field("frame_samples", &self.frame_samples)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "macos")]
impl CoreAudioCapture {
    /// Opens and starts a live CoreAudio input stream (48 kHz mono for
    /// `--mic`), falling back from `S16` to `F32` if required by the driver.
    pub fn open(
        device_uid: Option<&str>,
        layout: ChannelLayout,
        frame_duration: FrameDuration,
    ) -> Result<Self> {
        if let Some(uid) = device_uid {
            validate_coreaudio_device_uid(uid)?;
        }
        let mut last_err = None;
        for format in [CoreAudioSampleFormat::S16, CoreAudioSampleFormat::F32] {
            match Self::try_open_with_format(device_uid, layout, frame_duration, format) {
                Ok(cap) => return Ok(cap),
                Err((status, err)) => {
                    if status == K_AUDIO_FORMAT_UNSUPPORTED_DATA_FORMAT_ERROR
                        && format == CoreAudioSampleFormat::S16
                    {
                        debug!("CoreAudio AudioQueue rejected S16 capture; retrying with F32.");
                        last_err = Some(err);
                        continue;
                    }
                    return Err(err);
                },
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("Failed to open CoreAudio capture stream.")))
    }

    fn try_open_with_format(
        device_uid: Option<&str>,
        layout: ChannelLayout,
        frame_duration: FrameDuration,
        format: CoreAudioSampleFormat,
    ) -> std::result::Result<Self, (OSStatus, anyhow::Error)> {
        let wake_fd = Arc::new(WakeupFd::new().map_err(|err| {
            (
                0,
                anyhow::Error::new(err)
                    .context("Failed to create wakeup pipe for CoreAudio capture."),
            )
        })?);
        let frame_samples = layout.frame_samples(frame_duration);
        let shared = Arc::new(Mutex::new(CoreAudioCaptureShared {
            ring: PcmRingBuffer::new(
                frame_samples * MAX_CAPTURE_RING_FRAMES,
                usize::from(layout.channels()),
            ),
            frame_samples,
            closed: false,
            error: None,
        }));
        let state = Arc::new(CaptureCallbackState {
            layout,
            format,
            shared,
            wake_fd,
            scratch: Mutex::new(Vec::with_capacity(frame_samples)),
            stopping: AtomicBool::new(false),
        });
        let callback_state_raw = Arc::into_raw(Arc::clone(&state));
        let asbd = format.asbd(SAMPLE_RATE, layout);
        let mut queue: AudioQueueRef = ptr::null_mut();

        // SAFETY:
        // Operation: `AudioQueueNewInput(&asbd, callback, callback_state_raw, NULL, NULL, 0, &mut queue)`.
        // Contract: `asbd` is valid, `callback_state_raw` stays alive until
        // after `AudioQueueDispose`, and `NULL` run loop instructs
        // AudioToolbox to invoke callbacks on its own internal thread.
        let status = unsafe {
            AudioQueueNewInput(
                &raw const asbd,
                coreaudio_input_callback,
                callback_state_raw.cast_mut().cast::<c_void>(),
                ptr::null_mut(),
                ptr::null(),
                0,
                &raw mut queue,
            )
        };
        if status != OS_STATUS_OK || queue.is_null() {
            // SAFETY: `AudioQueueNewInput` failed so no callback can run;
            // reclaim the `Arc` reference from `Arc::into_raw`.
            unsafe {
                drop(Arc::from_raw(callback_state_raw));
            }
            return Err((
                status,
                anyhow::anyhow!(
                    "AudioQueueNewInput ({format:?}) failed: OSStatus {}.",
                    format_os_status(status),
                ),
            ));
        }

        let capture = Self {
            layout,
            frame_samples,
            queue,
            state,
            callback_state_raw,
        };

        if let Some(uid) = device_uid
            && let Err(err) = set_queue_current_device(capture.queue, uid)
        {
            return Err((0, err));
        }

        let buffer_bytes = audio_queue_buffer_bytes(layout, frame_duration, format) as u32;
        for _ in 0..AUDIO_QUEUE_BUFFER_COUNT {
            let mut buf_ref: AudioQueueBufferRef = ptr::null_mut();
            // SAFETY: `capture.queue` is a live `AudioQueueRef`.
            let alloc_status =
                unsafe { AudioQueueAllocateBuffer(capture.queue, buffer_bytes, &raw mut buf_ref) };
            if alloc_status != OS_STATUS_OK || buf_ref.is_null() {
                return Err((
                    alloc_status,
                    anyhow::anyhow!(
                        "AudioQueueAllocateBuffer (capture {buffer_bytes} B) failed: OSStatus {}.",
                        format_os_status(alloc_status),
                    ),
                ));
            }
            // SAFETY: `capture.queue` and `buf_ref` are live; enqueue empty
            // buffer for AudioToolbox to fill.
            let enq_status =
                unsafe { AudioQueueEnqueueBuffer(capture.queue, buf_ref, 0, ptr::null()) };
            if enq_status != OS_STATUS_OK {
                return Err((
                    enq_status,
                    anyhow::anyhow!(
                        "AudioQueueEnqueueBuffer (capture priming) failed: OSStatus {}.",
                        format_os_status(enq_status),
                    ),
                ));
            }
        }

        // SAFETY: `capture.queue` has `AUDIO_QUEUE_BUFFER_COUNT` queued input
        // buffers; `in_start_time == NULL` starts capture immediately.
        let start_status = unsafe { AudioQueueStart(capture.queue, ptr::null()) };
        if start_status != OS_STATUS_OK {
            return Err((
                start_status,
                anyhow::anyhow!(
                    "AudioQueueStart (capture) failed: OSStatus {}.",
                    format_os_status(start_status),
                ),
            ));
        }
        debug!(
            ?layout,
            ?format,
            frame_ms = frame_duration.duration_ms(),
            "Started native macOS CoreAudio capture stream.",
        );
        Ok(capture)
    }
}

#[cfg(target_os = "macos")]
impl AudioCapture for CoreAudioCapture {
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.state.wake_fd.as_fd()
    }

    fn try_read_frame(&mut self, out: &mut [i16]) -> io::Result<CaptureRead> {
        if out.len() != self.frame_samples {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "CoreAudio capture buffer length {} does not match expected {} samples.",
                    out.len(),
                    self.frame_samples,
                ),
            ));
        }
        let mut shared = self
            .state
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if shared.ring.pop_exact(out) {
            if shared.ring.len() < self.frame_samples && !shared.closed {
                self.state.wake_fd.drain();
            }
            return Ok(CaptureRead::Frame);
        }
        // Drain while holding `shared` so a concurrent callback cannot push a
        // full frame and wake between checking the ring and draining.
        self.state.wake_fd.drain();
        if shared.closed {
            if let Some(err) = shared.error.take() {
                return Err(io::Error::other(err));
            }
            return Ok(CaptureRead::Eof);
        }
        Ok(CaptureRead::WouldBlock)
    }
}

#[cfg(target_os = "macos")]
impl Drop for CoreAudioCapture {
    fn drop(&mut self) {
        self.state.stopping.store(true, Ordering::Release);
        // SAFETY:
        // Operation: `AudioQueueStop(self.queue, 1)`,
        // `AudioQueueDispose(self.queue, 1)`, and
        // `Arc::from_raw(self.callback_state_raw)`.
        // Contract: Synchronous immediate stop + dispose guarantees all
        // AudioToolbox input callbacks have finished before reclaiming the
        // `Arc<CaptureCallbackState>` pointer.
        unsafe {
            let stop_status = AudioQueueStop(self.queue, 1);
            if stop_status != OS_STATUS_OK {
                debug!(
                    status = %format_os_status(stop_status),
                    "AudioQueueStop (capture) returned non-zero status on drop.",
                );
            }
            let dispose_status = AudioQueueDispose(self.queue, 1);
            if dispose_status != OS_STATUS_OK {
                warn!(
                    status = %format_os_status(dispose_status),
                    "AudioQueueDispose (capture) returned non-zero status on drop.",
                );
            }
            drop(Arc::from_raw(self.callback_state_raw));
        }
    }
}

/// Production macOS [`MicInputFactory`] opening 48 kHz mono
/// [`CoreAudioCapture`] streams paired with mono VoIP [`OpusAudioEncoder`].
#[cfg(target_os = "macos")]
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct CoreAudioMicInputFactory {
    device_uid: Option<String>,
    encoder: OpusAudioEncoderFactory,
}

#[cfg(target_os = "macos")]
impl CoreAudioMicInputFactory {
    /// Validates optional `device_uid` and constructs a lazy CoreAudio mono
    /// microphone input factory.
    pub fn try_new(device_uid: Option<String>) -> Result<Self> {
        if let Some(uid) = &device_uid {
            validate_coreaudio_device_uid(uid)?;
        }
        Ok(Self {
            device_uid,
            encoder: OpusAudioEncoderFactory::new(ChannelLayout::Mono),
        })
    }
}

#[cfg(target_os = "macos")]
impl MicInputFactory for CoreAudioMicInputFactory {
    type Capture = CoreAudioCapture;
    type Encoder = OpusAudioEncoder;

    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture> {
        CoreAudioCapture::open(
            self.device_uid.as_deref(),
            ChannelLayout::Mono,
            frame_duration,
        )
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
