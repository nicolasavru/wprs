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

//! Safe Rust wrapper around the vendored `SVT-AV1` low-delay RTC CBR encoder
//! (`src/svt_av1_shim.c`) with SIMD `BGRA -> I420` conversion via `yuv`.

use std::ffi::CStr;
use std::ffi::c_char;
use std::ffi::c_int;
use std::ptr;
use std::ptr::NonNull;
use std::slice;
use std::sync::Mutex;

use yuv::BufferStoreMut;
use yuv::YuvConversionMode;
use yuv::YuvPlanarImageMut;
use yuv::YuvRange;
use yuv::YuvStandardMatrix;

use crate::args::MAX_SVT_AV1_RTC_PRESET;
use crate::args::MAX_VIDEO_BITRATE_KBPS;
use crate::args::MIN_SVT_AV1_RTC_PRESET;
use crate::args::MIN_VIDEO_BITRATE_KBPS;
use crate::prelude::*;
use crate::serialization::VideoColorSpace;

#[repr(C)]
struct WprsSvtAv1Encoder {
    _private: [u8; 0],
}

// SAFETY: Signatures match the C functions compiled from `src/svt_av1_shim.c`
// by `build.rs`.
unsafe extern "C" {
    fn wprs_svt_av1_encoder_new(
        width: u32,
        height: u32,
        fps_num: u32,
        fps_den: u32,
        target_bitrate_bps: u32,
        preset: i8,
        level_of_parallelism: u32,
        full_range: c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut WprsSvtAv1Encoder;

    fn wprs_svt_av1_encode(
        enc: *mut WprsSvtAv1Encoder,
        y: *const u8,
        y_stride: u32,
        u: *const u8,
        u_stride: u32,
        v: *const u8,
        v_stride: u32,
        pts: i64,
        force_keyframe: c_int,
        new_target_bitrate_bps: u32,
        out_data: *mut *const u8,
        out_len: *mut usize,
        out_is_keyframe: *mut c_int,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;

    fn wprs_svt_av1_encoder_free(enc: *mut WprsSvtAv1Encoder);
}

/// Serializes SVT-AV1 encoder init and teardown across threads because
/// `svt_av1_enc_init_handle` initializes library-wide CPU dispatch and logging
/// state without an internal lock.
static SVT_AV1_LIFECYCLE_LOCK: Mutex<()> = Mutex::new(());

fn format_shim_error(err_buf: &[u8]) -> String {
    CStr::from_bytes_until_nul(err_buf)
        .map_or_else(|_| String::from_utf8_lossy(err_buf), CStr::to_string_lossy)
        .into_owned()
}

/// Maps a target encoder thread budget to SVT-AV1's `level_of_parallelism`
/// (`1..=6`), where `1` runs the single-thread cooperative kernel (`0` extra
/// threads), `2` fits 2–4 core hosts without oversubscribing `enc_dec`
/// workers, and `3..=4` scale cleanly on 6–16 core hosts.
#[inline]
pub const fn map_threads_to_svt_lp(max_threads: usize) -> u32 {
    match max_threads {
        0 | 1 => 1,
        2..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        17..=32 => 5,
        _ => 6,
    }
}

/// Configuration for creating a per-surface [`Av1Encoder`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct Av1EncoderConfig {
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub target_bitrate_kbps: u32,
    pub preset: i8,
    pub max_threads: usize,
    pub color_space: VideoColorSpace,
}

/// One AV1 temporal unit emitted by [`Av1Encoder::encode_bgra`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct EncodedAv1Packet {
    pub data: Vec<u8>,
    pub is_keyframe: bool,
}

/// Stateful per-surface low-delay RTC CBR `SVT-AV1` encoder owning reusable
/// planar `I420` conversion buffers.
pub struct Av1Encoder {
    raw: NonNull<WprsSvtAv1Encoder>,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    preset: i8,
    max_threads: usize,
    color_space: VideoColorSpace,
    current_bitrate_kbps: u32,
    pts: i64,
    y_plane: Vec<u8>,
    u_plane: Vec<u8>,
    v_plane: Vec<u8>,
    /// Reusable packed-row scratch used when encoding a tight bottom-right
    /// sub-rect slice whose byte length is `< height * stride`.
    pack_scratch: Vec<u8>,
}

// SAFETY: `Av1Encoder` holds exclusive ownership of `self.raw` (no aliasing
// pointers exist outside `Av1Encoder`), all encoding operations require
// `&mut self`, and global SVT-AV1 handle init/deinit is serialized through
// `SVT_AV1_LIFECYCLE_LOCK`.
unsafe impl Send for Av1Encoder {}

impl Av1Encoder {
    /// Initializes a new low-delay RTC CBR `SVT-AV1` encoder for `config`.
    pub fn new(config: Av1EncoderConfig) -> Result<Self> {
        if !(MIN_SVT_AV1_RTC_PRESET..=MAX_SVT_AV1_RTC_PRESET).contains(&config.preset) {
            bail!(
                "Invalid SVT-AV1 RTC preset {}: expected {MIN_SVT_AV1_RTC_PRESET}..={MAX_SVT_AV1_RTC_PRESET}.",
                config.preset
            );
        }
        let bitrate_kbps = config
            .target_bitrate_kbps
            .clamp(MIN_VIDEO_BITRATE_KBPS, MAX_VIDEO_BITRATE_KBPS);
        let bitrate_bps = bitrate_kbps.saturating_mul(1_000);
        let lp = map_threads_to_svt_lp(config.max_threads);
        let full_range = match config.color_space {
            VideoColorSpace::Bt709Limited => 0,
            VideoColorSpace::Bt709Full => 1,
        };

        let mut err_buf = [0u8; 256];
        let raw_ptr = {
            let _guard = SVT_AV1_LIFECYCLE_LOCK.lock().unwrap();
            // SAFETY: `err_buf` is a valid writable buffer of length 256
            // (`c_char` has size 1 and align 1) and `SVT_AV1_LIFECYCLE_LOCK`
            // serializes global SVT-AV1 init/deinit.
            unsafe {
                wprs_svt_av1_encoder_new(
                    config.width,
                    config.height,
                    config.fps_num,
                    config.fps_den,
                    bitrate_bps,
                    config.preset,
                    lp,
                    full_range,
                    err_buf.as_mut_ptr().cast::<c_char>(),
                    err_buf.len(),
                )
            }
        };

        let Some(raw) = NonNull::new(raw_ptr) else {
            bail!(
                "SVT-AV1 encoder init failed: {}",
                format_shim_error(&err_buf)
            );
        };

        let y_len = (config.width as usize) * (config.height as usize);
        let chroma_w = (config.width as usize).div_ceil(2);
        let chroma_h = (config.height as usize).div_ceil(2);
        let uv_len = chroma_w * chroma_h;

        Ok(Self {
            raw,
            width: config.width,
            height: config.height,
            fps_num: config.fps_num,
            fps_den: config.fps_den,
            preset: config.preset,
            max_threads: config.max_threads,
            color_space: config.color_space,
            current_bitrate_kbps: bitrate_kbps,
            pts: 0,
            y_plane: vec![0u8; y_len],
            u_plane: vec![0u8; uv_len],
            v_plane: vec![0u8; uv_len],
            pack_scratch: Vec::new(),
        })
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub fn preset(&self) -> i8 {
        self.preset
    }

    #[inline]
    pub fn max_threads(&self) -> usize {
        self.max_threads
    }

    #[inline]
    pub fn color_space(&self) -> VideoColorSpace {
        self.color_space
    }

    #[inline]
    pub fn fps(&self) -> (u32, u32) {
        (self.fps_num, self.fps_den)
    }

    #[inline]
    pub fn current_bitrate_kbps(&self) -> u32 {
        self.current_bitrate_kbps
    }

    /// Returns whether this encoder instance already matches the requested
    /// geometry and static codec configuration.
    #[inline]
    pub fn matches_config(&self, config: &Av1EncoderConfig) -> bool {
        self.width == config.width
            && self.height == config.height
            && self.preset == config.preset
            && self.max_threads == config.max_threads
            && self.color_space == config.color_space
    }

    /// Converts a BGRA frame into BT.709 `I420` and encodes one low-delay AV1
    /// temporal unit, updating CBR target bitrate in-band via
    /// `RATE_CHANGE_EVENT` when `target_bitrate_kbps` changed.
    #[instrument(
        skip_all,
        fields(
            width = self.width,
            height = self.height,
            bitrate_kbps = target_bitrate_kbps,
            force_keyframe,
        ),
        level = "debug"
    )]
    pub fn encode_bgra(
        &mut self,
        bgra: &[u8],
        bgra_stride: usize,
        force_keyframe: bool,
        target_bitrate_kbps: u32,
    ) -> Result<EncodedAv1Packet> {
        let row_bytes = (self.width as usize)
            .checked_mul(4)
            .context(loc!(), "BGRA row_bytes overflow")?;
        if bgra_stride < row_bytes {
            bail!("BGRA stride {bgra_stride} is smaller than width * 4 ({row_bytes}).");
        }
        let min_bgra_len = (self.height as usize - 1)
            .checked_mul(bgra_stride)
            .and_then(|rows| rows.checked_add(row_bytes))
            .context(loc!(), "BGRA buffer length overflow")?;
        if bgra.len() < min_bgra_len {
            bail!(
                "BGRA buffer length {} is smaller than required {min_bgra_len}.",
                bgra.len()
            );
        }

        let chroma_w = self.width.div_ceil(2);
        let range = match self.color_space {
            VideoColorSpace::Bt709Limited => YuvRange::Limited,
            VideoColorSpace::Bt709Full => YuvRange::Full,
        };
        let mut planar = YuvPlanarImageMut {
            y_plane: BufferStoreMut::Borrowed(&mut self.y_plane),
            y_stride: self.width,
            u_plane: BufferStoreMut::Borrowed(&mut self.u_plane),
            u_stride: chroma_w,
            v_plane: BufferStoreMut::Borrowed(&mut self.v_plane),
            v_stride: chroma_w,
            width: self.width,
            height: self.height,
        };
        let (conv_src, conv_stride): (&[u8], usize) = if (self.height as usize)
            .checked_mul(bgra_stride)
            .is_some_and(|full_len| bgra.len() >= full_len)
        {
            (bgra, bgra_stride)
        } else {
            // `yuv::bgra_to_yuv420` chunks by `rgba_stride * 2` via `chunks_exact`,
            // which drops the last 2 rows when a tight bottom-right sub-rect slice
            // ends at `(height - 1) * stride + row_bytes`. Pack into contiguous rows.
            let packed_len = (self.height as usize)
                .checked_mul(row_bytes)
                .context(loc!(), "BGRA packed buffer length overflow")?;
            if self.pack_scratch.len() != packed_len {
                self.pack_scratch.resize(packed_len, 0);
            }
            for y in 0..self.height as usize {
                let src_off = y * bgra_stride;
                let dst_off = y * row_bytes;
                self.pack_scratch[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&bgra[src_off..src_off + row_bytes]);
            }
            (&self.pack_scratch, row_bytes)
        };
        let conv_stride_u32 =
            u32::try_from(conv_stride).context(loc!(), "BGRA stride exceeds u32")?;
        yuv::bgra_to_yuv420(
            &mut planar,
            conv_src,
            conv_stride_u32,
            range,
            YuvStandardMatrix::Bt709,
            YuvConversionMode::Balanced,
        )
        .map_err(|err| anyhow!("BGRA -> I420 conversion failed: {err}"))
        .location(loc!())?;

        let clamped_kbps =
            target_bitrate_kbps.clamp(MIN_VIDEO_BITRATE_KBPS, MAX_VIDEO_BITRATE_KBPS);
        let new_bitrate_bps = if clamped_kbps != self.current_bitrate_kbps {
            clamped_kbps.saturating_mul(1_000)
        } else {
            0
        };

        let pts = self.pts;
        self.pts = self.pts.saturating_add(1);

        let mut out_ptr: *const u8 = ptr::null();
        let mut out_len: usize = 0;
        let mut out_is_keyframe: c_int = 0;
        let mut err_buf = [0u8; 256];

        // SAFETY: `self.raw` is a live encoder created by `wprs_svt_av1_encoder_new`;
        // `y_plane`, `u_plane`, and `v_plane` have exact `width * height` and
        // `ceil(width/2) * ceil(height/2)` lengths matching the encoder's configured
        // dimensions; `out_*` and `err_buf` (`c_char` has size 1, align 1) are
        // valid stack destinations.
        let rc = unsafe {
            wprs_svt_av1_encode(
                self.raw.as_ptr(),
                self.y_plane.as_ptr(),
                self.width,
                self.u_plane.as_ptr(),
                chroma_w,
                self.v_plane.as_ptr(),
                chroma_w,
                pts,
                c_int::from(force_keyframe),
                new_bitrate_bps,
                &mut out_ptr,
                &mut out_len,
                &mut out_is_keyframe,
                err_buf.as_mut_ptr().cast::<c_char>(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            bail!("SVT-AV1 encode failed: {}", format_shim_error(&err_buf));
        }
        if out_ptr.is_null() || out_len == 0 || out_len > isize::MAX as usize {
            bail!("SVT-AV1 returned an invalid bitstream packet length ({out_len}).");
        }
        self.current_bitrate_kbps = clamped_kbps;

        // SAFETY: On success (`rc == 0`), `wprs_svt_av1_encode` sets `out_ptr` to
        // `enc->out_buf` (non-null, checked above) initialized with `out_len`
        // bytes (`0 < out_len <= isize::MAX`, checked above) that remain valid
        // until the next `encode` or `free` call on `self.raw`. We copy immediately.
        let data = unsafe { slice::from_raw_parts(out_ptr, out_len) }.to_vec();
        Ok(EncodedAv1Packet {
            data,
            is_keyframe: out_is_keyframe != 0,
        })
    }
}

impl Drop for Av1Encoder {
    fn drop(&mut self) {
        let _guard = SVT_AV1_LIFECYCLE_LOCK.lock().unwrap();
        // SAFETY: `self.raw` was returned by `wprs_svt_av1_encoder_new`, is never
        // freed elsewhere, and `SVT_AV1_LIFECYCLE_LOCK` serializes global teardown.
        unsafe {
            wprs_svt_av1_encoder_free(self.raw.as_ptr());
        }
    }
}
