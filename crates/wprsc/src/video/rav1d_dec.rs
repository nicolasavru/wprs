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

//! Safe Rust AV1 decoder backed by `rav1d` (`glycin-ng-rav1d` safe `rust_api`)
//! with zero-copy `I420 -> BGRA` BT.709 color conversion via `yuv` and
//! bilinear upscaling for downscaled video streams.

use rav1d::Rav1dError;
use rav1d::rust_api::Decoder;
use rav1d::rust_api::Picture;
use rav1d::rust_api::PixelLayout;
use rav1d::rust_api::PlanarImageComponent;
use rav1d::rust_api::Settings;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::VideoColorSpace;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_HEIGHT;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_PIXELS;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_WIDTH;
use yuv::YuvPlanarImage;
use yuv::YuvRange;
use yuv::YuvStandardMatrix;

use crate::video::bilinear_upscale_bgra;

/// Maximum internal send/get retry iterations per submitted AV1 temporal unit.
const MAX_DECODE_PUMP_STEPS: usize = 16;

/// Pixel area threshold (`1280 * 720`) below which `rav1d` stays
/// single-threaded (matching `choose_svt_tile_columns`'s single-tile output
/// and avoiding idle worker synchronization).
const RAV1D_SINGLE_THREAD_AREA_PX: u64 = 1280 * 720;

/// Selects the `rav1d` thread count (`1..=8`) matching SVT-AV1's tile-column
/// layout under `max_frame_delay = 1`: `1` below 720p (1 tile), up to `4` for
/// 720p–1440p (4 tile columns), and up to `8` at `width >= 2560` (8 tile
/// columns).
#[inline]
pub const fn choose_rav1d_threads(width: u32, height: u32, max_workers: usize) -> u32 {
    let cap = if (width as u64).saturating_mul(height as u64) < RAV1D_SINGLE_THREAD_AREA_PX {
        1
    } else if width >= 2560 {
        8
    } else {
        4
    };
    let clamped = if max_workers < cap { max_workers } else { cap };
    if clamped < 1 { 1 } else { clamped as u32 }
}

/// Maximum per-axis coded-extent alignment padding (`64 px`, covering 64x64
/// AV1 superblock alignment) accepted above wire `encoded_{width,height}`
/// dimensions so hardware Vulkan Video AV1 bitstreams padded to driver coded
/// alignment decode zero-copy without extra cropping copies.
const MAX_AV1_CODED_PADDING_PX: u32 = 64;

/// Validates decoded AV1 coded dimensions against wire `encoded_{width,height}`
/// dimensions, allowing `0..=64 px` of alignment padding on each axis within
/// protocol frame bounds.
pub(crate) fn validate_av1_coded_dimensions(
    pic_w: u32,
    pic_h: u32,
    expected_encoded_w: u32,
    expected_encoded_h: u32,
) -> Result<()> {
    let max_w = expected_encoded_w
        .saturating_add(MAX_AV1_CODED_PADDING_PX)
        .min(MAX_VIDEO_ENCODED_WIDTH);
    let max_h = expected_encoded_h
        .saturating_add(MAX_AV1_CODED_PADDING_PX)
        .min(MAX_VIDEO_ENCODED_HEIGHT);
    if expected_encoded_w == 0
        || expected_encoded_h == 0
        || pic_w < expected_encoded_w
        || pic_h < expected_encoded_h
        || pic_w > max_w
        || pic_h > max_h
        || u64::from(pic_w) * u64::from(pic_h) > MAX_VIDEO_ENCODED_PIXELS
    {
        bail!(
            "Decoded AV1 dimensions {pic_w}x{pic_h} are incompatible with header {expected_encoded_w}x{expected_encoded_h} (allowed padding <= {MAX_AV1_CODED_PADDING_PX}px)."
        );
    }
    Ok(())
}

/// Stateful per-surface low-latency AV1 decoder (`max_frame_delay = 1`).
pub struct Av1Decoder {
    decoder: Decoder,
    n_threads: u32,
    needs_reset: bool,
    upscale_scratch: Vec<u8>,
}

/// Validated 8-bit `I420` picture returned by
/// [`Av1Decoder::decode_picture_checked`], ready to be converted into BGRA
/// once the destination swapchain slot is acquired.
pub struct DecodedAv1Picture {
    pic: Picture,
    encoded_w: u32,
    encoded_h: u32,
    color_space: VideoColorSpace,
}

impl Av1Decoder {
    fn create_decoder(n_threads: u32) -> Result<Decoder> {
        let mut settings = Settings::new();
        settings.set_logging(false);
        settings.set_n_threads(n_threads);
        settings.set_max_frame_delay(1);
        settings.set_apply_grain(false);
        settings.set_frame_size_limit(MAX_VIDEO_ENCODED_PIXELS as u32);
        Decoder::with_settings(&settings)
            .map_err(|err| anyhow!("rav1d decoder initialization failed: {err:?}"))
            .location(loc!())
    }

    /// Creates a low-latency `rav1d` decoder with `max_frame_delay = 1` and
    /// bounded frame pixel count.
    pub fn new(n_threads: u32) -> Result<Self> {
        let n_threads = n_threads.clamp(1, 8);
        let decoder = Self::create_decoder(n_threads).location(loc!())?;
        Ok(Self {
            decoder,
            n_threads,
            needs_reset: false,
            upscale_scratch: Vec::new(),
        })
    }

    fn decode_picture(&mut self, payload: Vec<u8>) -> Result<Picture> {
        if self.needs_reset {
            self.decoder = Self::create_decoder(self.n_threads).location(loc!())?;
            self.needs_reset = false;
        }

        let mut send_res = self
            .decoder
            .send_data(payload.into_boxed_slice(), None, None, None);

        let mut picture: Option<Picture> = None;
        for _ in 0..MAX_DECODE_PUMP_STEPS {
            match send_res {
                Ok(()) => match self.decoder.get_picture() {
                    Ok(pic) => {
                        picture = Some(pic);
                        break;
                    },
                    Err(Rav1dError::TryAgain) => {
                        bail!("rav1d produced no output frame for submitted AV1 temporal unit.");
                    },
                    Err(err) => {
                        bail!("rav1d get_picture failed: {err:?}");
                    },
                },
                Err(Rav1dError::TryAgain) => {
                    match self.decoder.get_picture() {
                        Ok(pic) => {
                            picture = Some(pic);
                        },
                        Err(Rav1dError::TryAgain) => {},
                        Err(err) => {
                            // `send_res` is still `TryAgain`, so `rav1d` retains
                            // `pending_data`; reset before any subsequent `send_data`.
                            self.needs_reset = true;
                            bail!("rav1d get_picture failed while draining pending data: {err:?}");
                        },
                    }
                    send_res = self.decoder.send_pending_data();
                },
                Err(err) => {
                    self.decoder.flush();
                    bail!("rav1d send_data failed: {err:?}");
                },
            }
        }

        if let Err(err) = send_res {
            // `rav1d::Decoder::flush()` does not clear `pending_data`, and a
            // subsequent `send_data` would panic if `pending_data` remains set.
            self.needs_reset = true;
            bail!("rav1d did not consume pending AV1 payload within pump limit: {err:?}");
        }

        // Drain any trailing decoded picture if the last send_pending_data
        // succeeded after an earlier buffered picture was retrieved.
        if let Ok(newer) = self.decoder.get_picture() {
            picture = Some(newer);
        }

        picture.context(loc!(), "rav1d did not yield a decoded picture")
    }

    /// Decodes and validates one AV1 temporal unit without touching any
    /// destination BGRA buffer, so callers can keep their previous swapchain
    /// slot untouched on bitstream/decode errors.
    pub fn decode_picture_checked(
        &mut self,
        payload: Vec<u8>,
        expected_encoded_w: u32,
        expected_encoded_h: u32,
        color_space: VideoColorSpace,
    ) -> Result<DecodedAv1Picture> {
        if payload.is_empty() {
            bail!("Empty AV1 frame payload.");
        }
        let pic = self.decode_picture(payload).location(loc!())?;
        validate_av1_coded_dimensions(
            pic.width(),
            pic.height(),
            expected_encoded_w,
            expected_encoded_h,
        )
        .location(loc!())?;
        if pic.bit_depth() != 8 || pic.pixel_layout() != PixelLayout::I420 {
            bail!(
                "Unsupported AV1 picture format: bit_depth={}, layout={:?} (expected 8-bit I420).",
                pic.bit_depth(),
                pic.pixel_layout()
            );
        }
        Ok(DecodedAv1Picture {
            pic,
            encoded_w: expected_encoded_w,
            encoded_h: expected_encoded_h,
            color_space,
        })
    }

    /// Converts a validated [`DecodedAv1Picture`] into a strided BGRA
    /// destination buffer (`alpha = 0xFF`), directly converting
    /// native-resolution frames or bilinearly upscaling when dimensions differ.
    pub fn write_bgra(
        &mut self,
        decoded: DecodedAv1Picture,
        dst_bgra: &mut [u8],
        dst_stride: usize,
        display_w: u32,
        display_h: u32,
    ) -> Result<()> {
        let DecodedAv1Picture {
            pic,
            encoded_w: expected_encoded_w,
            encoded_h: expected_encoded_h,
            color_space,
        } = decoded;
        if display_w == 0 || display_h == 0 {
            bail!("Invalid destination dimensions: {display_w}x{display_h}.");
        }
        let dst_row_bytes = (display_w as usize)
            .checked_mul(4)
            .context(loc!(), "Destination BGRA row_bytes overflow")?;
        if dst_stride < dst_row_bytes {
            bail!("Destination BGRA stride {dst_stride} < display_w * 4 ({dst_row_bytes}).");
        }
        let min_dst_len = (display_h as usize - 1)
            .checked_mul(dst_stride)
            .and_then(|rows| rows.checked_add(dst_row_bytes))
            .context(loc!(), "Destination BGRA slice length overflow")?;
        if dst_bgra.len() < min_dst_len {
            bail!(
                "Destination BGRA slice length {} < required {min_dst_len}.",
                dst_bgra.len()
            );
        }
        let dst_stride_u32 =
            u32::try_from(dst_stride).context(loc!(), "Destination BGRA stride exceeds u32")?;

        let planar = YuvPlanarImage {
            y_plane: pic.plane(PlanarImageComponent::Y),
            y_stride: pic.stride(PlanarImageComponent::Y),
            u_plane: pic.plane(PlanarImageComponent::U),
            u_stride: pic.stride(PlanarImageComponent::U),
            v_plane: pic.plane(PlanarImageComponent::V),
            v_stride: pic.stride(PlanarImageComponent::V),
            width: expected_encoded_w,
            height: expected_encoded_h,
        };
        let range = match color_space {
            VideoColorSpace::Bt709Limited => YuvRange::Limited,
            VideoColorSpace::Bt709Full => YuvRange::Full,
        };

        if expected_encoded_w == display_w && expected_encoded_h == display_h {
            yuv::yuv420_to_bgra(
                &planar,
                dst_bgra,
                dst_stride_u32,
                range,
                YuvStandardMatrix::Bt709,
            )
            .map_err(|err| anyhow!("I420 -> BGRA conversion failed: {err}"))
            .location(loc!())?;
        } else {
            let enc_stride = (expected_encoded_w as usize) * 4;
            let scratch_len = enc_stride * (expected_encoded_h as usize);
            self.upscale_scratch.resize(scratch_len, 0);
            yuv::yuv420_to_bgra(
                &planar,
                &mut self.upscale_scratch,
                enc_stride as u32,
                range,
                YuvStandardMatrix::Bt709,
            )
            .map_err(|err| anyhow!("I420 -> BGRA scratch conversion failed: {err}"))
            .location(loc!())?;
            bilinear_upscale_bgra(
                &self.upscale_scratch,
                enc_stride,
                expected_encoded_w,
                expected_encoded_h,
                dst_bgra,
                dst_stride,
                display_w,
                display_h,
            );
        }
        Ok(())
    }

    /// Decodes one AV1 temporal unit into a strided BGRA destination buffer
    /// (`alpha = 0xFF`), directly converting native-resolution frames or
    /// bilinearly upscaling when `(expected_encoded_w, expected_encoded_h) != (display_w, display_h)`.
    #[instrument(
        skip_all,
        fields(
            encoded_w = expected_encoded_w,
            encoded_h = expected_encoded_h,
            display_w,
            display_h,
            payload_len = payload.len(),
        ),
        level = "debug"
    )]
    #[allow(clippy::too_many_arguments)]
    pub fn decode_to_bgra(
        &mut self,
        payload: Vec<u8>,
        expected_encoded_w: u32,
        expected_encoded_h: u32,
        color_space: VideoColorSpace,
        dst_bgra: &mut [u8],
        dst_stride: usize,
        display_w: u32,
        display_h: u32,
    ) -> Result<()> {
        let decoded = self.decode_picture_checked(
            payload,
            expected_encoded_w,
            expected_encoded_h,
            color_space,
        )?;
        self.write_bgra(decoded, dst_bgra, dst_stride, display_w, display_h)
    }
}
