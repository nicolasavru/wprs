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

use std::ffi::c_void;

use anyhow::anyhow;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;

use super::*;
use crate::pipewire_abi::SpaBuffer;
use crate::pipewire_abi::SpaChunk;
use crate::pipewire_abi::SpaData;

#[test]
fn pcm_ring_buffer_caps_latency_and_drops_oldest_aligned() {
    // 3 stereo frames of 4 samples each = 12 samples capacity.
    let mut ring = PcmRingBuffer::new(12, 2);
    assert!(ring.is_empty());
    assert_eq!(ring.capacity(), 12);

    assert_eq!(ring.push_drop_oldest(&[1, 2, 3, 4]), 0);
    assert_eq!(ring.push_drop_oldest(&[5, 6, 7, 8]), 0);
    assert_eq!(ring.push_drop_oldest(&[9, 10, 11, 12]), 0);
    assert_eq!(ring.len(), 12);
    assert_eq!(ring.dropped_samples(), 0);

    // Pushing a 4th frame drops the oldest frame [1, 2, 3, 4].
    assert_eq!(ring.push_drop_oldest(&[13, 14, 15, 16]), 4);
    assert_eq!(ring.len(), 12);
    assert_eq!(ring.dropped_samples(), 4);

    let mut out = [0i16; 4];
    assert!(ring.pop_exact(&mut out));
    assert_eq!(out, [5, 6, 7, 8]);

    // Pushing a burst larger than capacity keeps the newest capacity samples.
    let burst: Vec<i16> = (100..116).collect();
    let dropped = ring.push_drop_oldest(&burst);
    assert_eq!(dropped, 8 + 4);
    assert_eq!(ring.len(), 12);

    let mut tail = [0i16; 16];
    let popped = ring.pop_or_silence(&mut tail);
    assert_eq!(popped, 12);
    assert_eq!(&tail[..12], &burst[4..]);
    assert_eq!(&tail[12..], &[0, 0, 0, 0]);
    assert!(ring.is_empty());
    assert!(!ring.pop_exact(&mut out));
}

#[test]
fn backend_selection_respects_auto_pipewire_and_pulse_modes() {
    assert_eq!(
        resolve_backend_with(AudioBackend::Auto, || Ok("1.2.0".to_string())).unwrap(),
        ResolvedBackend::PipeWire,
    );
    assert_eq!(
        resolve_backend_with(AudioBackend::Auto, || Err(anyhow!("no daemon"))).unwrap(),
        ResolvedBackend::Pulse,
    );
    assert_eq!(
        resolve_backend_with(AudioBackend::PipeWire, || Ok("1.2.0".to_string())).unwrap(),
        ResolvedBackend::PipeWire,
    );
    assert!(resolve_backend_with(AudioBackend::PipeWire, || Err(anyhow!("no daemon"))).is_err());

    let mut probed = false;
    let res = resolve_backend_with(AudioBackend::Pulse, || {
        probed = true;
        Ok("1.2.0".to_string())
    })
    .unwrap();
    assert_eq!(res, ResolvedBackend::Pulse);
    assert!(!probed, "--backend pulse must not probe PipeWire");

    assert!(resolve_backend_with(AudioBackend::CoreAudio, || Ok("1.2.0".to_string())).is_err());
    assert_eq!(
        resolve_backend_for_os(AudioBackend::Auto, true, || Err(anyhow!("unused"))).unwrap(),
        ResolvedBackend::CoreAudio,
    );
    assert_eq!(
        resolve_backend_for_os(AudioBackend::CoreAudio, true, || Err(anyhow!("unused"))).unwrap(),
        ResolvedBackend::CoreAudio,
    );
    assert_eq!(
        "coreaudio".parse::<AudioBackend>().unwrap(),
        AudioBackend::CoreAudio,
    );

    assert_eq!("auto".parse::<AudioBackend>().unwrap(), AudioBackend::Auto);
    assert_eq!(
        "pipewire".parse::<AudioBackend>().unwrap(),
        AudioBackend::PipeWire
    );
    assert_eq!(
        "pulse".parse::<AudioBackend>().unwrap(),
        AudioBackend::Pulse
    );
    assert!("alsa".parse::<AudioBackend>().is_err());
}

#[test]
fn stream_properties_include_priority_latency_role_and_sink_capture() {
    let monitor_props = build_stream_properties(
        true,
        ChannelLayout::Stereo,
        FrameDuration::Ms10,
        Some("audiofwd_sink"),
        true,
    );
    assert!(monitor_props.contains(&("media.type", "Audio".to_string())));
    assert!(monitor_props.contains(&("media.category", "Capture".to_string())));
    assert!(monitor_props.contains(&("media.role", "Music".to_string())));
    assert!(monitor_props.contains(&("priority.session", "0".to_string())));
    assert!(monitor_props.contains(&("node.latency", "480/48000".to_string())));
    assert!(monitor_props.contains(&("stream.capture.sink", "true".to_string())));
    assert!(monitor_props.contains(&("target.object", "audiofwd_sink".to_string())));

    let mic_props = build_stream_properties(
        true,
        ChannelLayout::Mono,
        FrameDuration::Ms20,
        Some("alsa_input.usb"),
        false,
    );
    assert!(mic_props.contains(&("media.role", "Communication".to_string())));
    assert!(mic_props.contains(&("node.latency", "960/48000".to_string())));
    assert!(mic_props.contains(&("filter.want", "echo-cancel".to_string())));
    assert!(mic_props.contains(&("target.object", "alsa_input.usb".to_string())));
    assert!(!mic_props.iter().any(|(k, _)| *k == "stream.capture.sink"));

    let playback_props = build_stream_properties(
        false,
        ChannelLayout::Stereo,
        FrameDuration::Ms20,
        None,
        false,
    );
    assert!(playback_props.contains(&("media.category", "Playback".to_string())));
    assert!(playback_props.contains(&("media.role", "Music".to_string())));
    assert!(playback_props.contains(&("priority.session", "0".to_string())));
    assert!(!playback_props.iter().any(|(k, _)| *k == "target.object"));
}

#[test]
fn synthetic_capture_pw_buffer_ingestion_is_miri_safe() {
    let mut ring = PcmRingBuffer::new(16, 2);
    let mut scratch = Vec::new();

    // Prepare 16-byte backing buffer with stereo PCM starting at offset 4,
    // plus 2 trailing odd bytes that must be truncated to stereo stride (4).
    let samples = [100i16, -200, 300, -400];
    let mut raw = [0u8; 16];
    pcm_i16_to_s16le_bytes(&samples, &mut raw[4..12]);
    raw[12] = 0xAA;
    raw[13] = 0xBB;

    let mut chunk = SpaChunk {
        offset: 4,
        size: 10, // 8 valid stereo bytes + 2 partial stride bytes
        stride: 4,
        flags: 0,
    };
    let mut data = SpaData {
        data_type: 1,
        flags: 0,
        fd: -1,
        mapoffset: 0,
        maxsize: raw.len() as u32,
        data: raw.as_mut_ptr().cast::<c_void>(),
        chunk: &raw mut chunk,
    };
    let mut spa_buf = SpaBuffer {
        n_metas: 0,
        n_datas: 1,
        metas: ptr::null_mut(),
        datas: &raw mut data,
    };
    let mut pw_buf = PwBuffer {
        buffer: &raw mut spa_buf,
        user_data: ptr::null_mut(),
        size: 0,
        requested: 0,
        time: 0,
    };

    let buf_nn = NonNull::from(&mut pw_buf);
    // SAFETY:
    // `buf_nn` points to live stack-allocated `PwBuffer`/`SpaBuffer`/`SpaData`/
    // `SpaChunk` and `raw` backing bytes with exclusive access for this call.
    let ingested =
        unsafe { ingest_capture_pw_buffer(buf_nn, ChannelLayout::Stereo, &mut ring, &mut scratch) };
    assert_eq!(ingested, 4);
    let mut out = [0i16; 4];
    assert!(ring.pop_exact(&mut out));
    assert_eq!(out, samples);

    // Corrupted chunk flag must be ignored without writing to ring.
    // SAFETY: `data.chunk` points to the live stack-allocated `chunk`.
    unsafe {
        (*data.chunk).flags = SPA_CHUNK_FLAG_CORRUPTED;
    }
    // SAFETY: Same live synthetic `PwBuffer` as above.
    let corrupted =
        unsafe { ingest_capture_pw_buffer(buf_nn, ChannelLayout::Stereo, &mut ring, &mut scratch) };
    assert_eq!(corrupted, 0);
    assert!(ring.is_empty());
}

#[test]
fn synthetic_playback_pw_buffer_fill_honors_requested_and_zero_fills_underrun() {
    let mut ring = PcmRingBuffer::new(16, 2);
    let mut scratch = Vec::new();
    ring.push_drop_oldest(&[10, -20, 30, -40]);

    // 24-byte buffer holds up to 6 stereo frames, but `requested = 3` stereo frames (12 bytes).
    let mut raw = [0xFFu8; 24];
    let mut chunk = SpaChunk {
        offset: 99,
        size: 99,
        stride: 0,
        flags: 7,
    };
    let mut data = SpaData {
        data_type: 1,
        flags: 0,
        fd: -1,
        mapoffset: 0,
        maxsize: raw.len() as u32,
        data: raw.as_mut_ptr().cast::<c_void>(),
        chunk: &raw mut chunk,
    };
    let mut spa_buf = SpaBuffer {
        n_metas: 0,
        n_datas: 1,
        metas: ptr::null_mut(),
        datas: &raw mut data,
    };
    let mut pw_buf = PwBuffer {
        buffer: &raw mut spa_buf,
        user_data: ptr::null_mut(),
        size: 0,
        requested: 3,
        time: 0,
    };

    let buf_nn = NonNull::from(&mut pw_buf);
    // SAFETY:
    // `buf_nn` points to live writable synthetic `PwBuffer` and backing slice
    // `raw` with exclusive access for this call.
    let real_samples =
        unsafe { fill_playback_pw_buffer(buf_nn, ChannelLayout::Stereo, &mut ring, &mut scratch) };
    assert_eq!(real_samples, 4);
    assert_eq!(chunk.offset, 0);
    assert_eq!(chunk.stride, 4);
    assert_eq!(chunk.size, 12);
    assert_eq!(chunk.flags, 0);

    let mut decoded = [0i16; 6];
    s16le_bytes_to_pcm_i16(&raw[..12], &mut decoded);
    assert_eq!(decoded, [10, -20, 30, -40, 0, 0]);
    // Bytes past `n_bytes` were untouched.
    assert!(raw[12..].iter().all(|&b| b == 0xFF));
}

#[test]
#[cfg_attr(miri, ignore)]
fn capture_eventfd_wakes_poll_when_full_frame_arrives() {
    let wake_fd = Arc::new(WakeupFd::new().unwrap());
    let mut ring = PcmRingBuffer::new(16, 2);
    let frame_samples = 4usize;

    // Not readable initially.
    let mut fds = [PollFd::new(wake_fd.as_fd(), PollFlags::POLLIN)];
    assert_eq!(nix::poll::poll(&mut fds, PollTimeout::ZERO).unwrap(), 0);

    // Partial frame (< 4 samples) does not wake.
    ring.push_drop_oldest(&[1, 2]);
    if ring.len() >= frame_samples {
        wake_fd.wake();
    }
    let mut fds = [PollFd::new(wake_fd.as_fd(), PollFlags::POLLIN)];
    assert_eq!(nix::poll::poll(&mut fds, PollTimeout::ZERO).unwrap(), 0);

    // Completing frame wakes poll immediately.
    ring.push_drop_oldest(&[3, 4]);
    if ring.len() >= frame_samples {
        wake_fd.wake();
    }
    let mut fds = [PollFd::new(wake_fd.as_fd(), PollFlags::POLLIN)];
    assert_eq!(nix::poll::poll(&mut fds, PollTimeout::ZERO).unwrap(), 1);
    let mut out = [0i16; 4];
    assert!(ring.pop_exact(&mut out));
    assert_eq!(out, [1, 2, 3, 4]);
    wake_fd.drain();
    let mut fds = [PollFd::new(wake_fd.as_fd(), PollFlags::POLLIN)];
    assert_eq!(nix::poll::poll(&mut fds, PollTimeout::ZERO).unwrap(), 0);
}
