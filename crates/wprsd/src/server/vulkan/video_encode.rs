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

//! Per-surface Vulkan Video hardware encode sessions (`VK_KHR_video_encode_av1`,
//! `VK_KHR_video_encode_h265`, and `VK_KHR_video_encode_h264`) plus pure-Rust
//! DPB ring, alignment, rate-control, and bitstream-header helpers.

use std::ffi::c_void;
use std::ptr;
use std::slice;

use ash::vk;
use ash::vk::native;
use wprs_proto::args::MAX_VIDEO_BITRATE_KBPS;
use wprs_proto::args::MIN_VIDEO_BITRATE_KBPS;
use wprs_proto::prelude::*;
use wprs_proto::serialization::VideoCodec;
use wprs_proto::serialization::VideoColorSpace;
use wprs_proto::serialization::framing::MAX_VIDEO_ENCODED_HEIGHT;
use wprs_proto::serialization::framing::MAX_VIDEO_ENCODED_PIXELS;
use wprs_proto::serialization::framing::MAX_VIDEO_ENCODED_WIDTH;
use wprs_proto::serialization::framing::MAX_VIDEO_FRAME_PAYLOAD_BYTES;

use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_DOWNSCALE_2X;
use crate::server::vulkan::abi::BGRA_TO_NV12_FLAG_FULL_RANGE;
use crate::server::vulkan::abi::BgraToNv12PushConstants;
use crate::server::vulkan::context::VideoEncodeCodecCaps;
use crate::server::vulkan::context::VulkanComputeContext;
use crate::server::vulkan::video_encode_av1_abi::STD_VIDEO_AV1_NUM_REF_FRAMES;
use crate::server::vulkan::video_encode_av1_abi::STD_VIDEO_AV1_PRIMARY_REF_NONE;
use crate::server::vulkan::video_encode_av1_abi::STD_VIDEO_AV1_REFS_PER_FRAME;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1OperatingPointInfo;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1OperatingPointInfoFlags;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1PictureInfo;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1PictureInfoFlags;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1ReferenceInfo;
use crate::server::vulkan::video_encode_av1_abi::StdVideoEncodeAV1ReferenceInfoFlags;
use crate::server::vulkan::video_encode_av1_abi::VIDEO_ENCODE_AV1_RATE_CONTROL_REGULAR_GOP_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME_KHR;
use crate::server::vulkan::video_encode_av1_abi::VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
use crate::server::vulkan::video_encode_av1_abi::VideoEncodeAv1PredictionModeKhr;
use crate::server::vulkan::video_encode_av1_abi::VideoEncodeAv1RateControlGroupKhr;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1DpbSlotInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1PictureInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1ProfileInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1RateControlInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1RateControlLayerInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1SessionCreateInfoKHR;
use crate::server::vulkan::video_encode_av1_abi::VkVideoEncodeAV1SessionParametersCreateInfoKHR;
use crate::video::tracker::VideoRect;

/// Bounded GPU wait timeout for one hardware video frame encode (`5s`).
const VIDEO_ENCODE_FENCE_TIMEOUT_NS: u64 = 5_000_000_000;

/// Minimum host-visible bitstream output buffer allocation (`4 MiB`).
const MIN_BITSTREAM_BUFFER_BYTES: u64 = 4 * 1024 * 1024;

/// Low-delay CBR/VBR virtual buffer duration (`500 ms`, initial fill `250 ms`).
const RATE_CONTROL_VBV_MS: u32 = 500;
const RATE_CONTROL_INITIAL_VBV_MS: u32 = 250;

/// Default periodic keyframe interval for low-delay IPPP streaming (`240` frames).
pub(crate) const LOW_DELAY_GOP_FRAME_COUNT: u32 = 240;

/// Safe zero-initializer for bindgen `StdVideo*Flags` bitfield structs whose
/// generated `ash::vk::native` definitions omit `Default`.
trait ZeroBitfieldFlags: Sized {
    fn zero() -> Self;
}

macro_rules! impl_zero_bitfield_flags {
    ($($ty:ty => $len:literal),+ $(,)?) => {
        $(
            impl ZeroBitfieldFlags for $ty {
                #[inline]
                fn zero() -> Self {
                    Self {
                        _bitfield_align_1: [],
                        _bitfield_1: native::__BindgenBitfieldUnit::new([0u8; $len]),
                    }
                }
            }
        )+
    };
}

macro_rules! impl_zero_bitfield_flags_padded {
    ($($ty:ty => ($len:literal, $pad:expr)),+ $(,)?) => {
        $(
            impl ZeroBitfieldFlags for $ty {
                #[inline]
                fn zero() -> Self {
                    Self {
                        _bitfield_align_1: [],
                        _bitfield_1: native::__BindgenBitfieldUnit::new([0u8; $len]),
                        __bindgen_padding_0: $pad,
                    }
                }
            }
        )+
    };
}

impl_zero_bitfield_flags!(
    native::StdVideoAV1ColorConfigFlags => 4,
    native::StdVideoAV1TimingInfoFlags => 4,
    native::StdVideoAV1SequenceHeaderFlags => 4,
    native::StdVideoAV1TileInfoFlags => 4,
    native::StdVideoAV1QuantizationFlags => 4,
    native::StdVideoAV1LoopFilterFlags => 4,
    native::StdVideoEncodeH264PictureInfoFlags => 4,
    native::StdVideoEncodeH264ReferenceListsInfoFlags => 4,
    native::StdVideoEncodeH264SliceHeaderFlags => 4,
    native::StdVideoEncodeH264ReferenceInfoFlags => 4,
    native::StdVideoH265SpsFlags => 4,
    native::StdVideoH265PpsFlags => 4,
    native::StdVideoEncodeH265PictureInfoFlags => 4,
    native::StdVideoEncodeH265ReferenceListsInfoFlags => 4,
    native::StdVideoEncodeH265SliceSegmentHeaderFlags => 4,
    native::StdVideoEncodeH265ReferenceInfoFlags => 4,
);

impl_zero_bitfield_flags_padded!(
    native::StdVideoH264SpsVuiFlags => (2, 0u16),
    native::StdVideoH264SpsFlags => (2, 0u16),
    native::StdVideoH264PpsFlags => (1, [0u8; 3]),
    native::StdVideoH265ProfileTierLevelFlags => (1, [0u8; 3]),
    native::StdVideoH265SpsVuiFlags => (3, 0u8),
    native::StdVideoH265VpsFlags => (1, [0u8; 3]),
    native::StdVideoH265ShortTermRefPicSetFlags => (1, [0u8; 3]),
);

#[inline]
fn round_up_u32(val: u32, align: u32) -> Option<u32> {
    let align = align.max(1);
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

#[inline]
fn round_up_u64(val: u64, align: u64) -> u64 {
    let align = align.max(1);
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

/// Aligns `(width, height)` up to the codec driver's
/// `picture_access_granularity` (at least 2x2 for 4:2:0 NV12) and validates
/// both GPU coded-extent limits and wire protocol frame bounds.
pub(crate) fn align_coded_extent(
    width: u32,
    height: u32,
    caps: &VideoEncodeCodecCaps,
) -> Result<(u32, u32)> {
    if width == 0 || height == 0 {
        bail!("Invalid video frame dimensions {width}x{height}.");
    }
    let gran_w = caps.picture_access_granularity.width.max(2);
    let gran_h = caps.picture_access_granularity.height.max(2);
    let coded_w = round_up_u32(width, gran_w)
        .context(loc!(), "Overflow aligning coded video width.")?
        .max(caps.min_coded_extent.width);
    let coded_h = round_up_u32(height, gran_h)
        .context(loc!(), "Overflow aligning coded video height.")?
        .max(caps.min_coded_extent.height);
    let coded_w = round_up_u32(coded_w, 2).context(loc!(), "Overflow rounding width to even.")?;
    let coded_h = round_up_u32(coded_h, 2).context(loc!(), "Overflow rounding height to even.")?;

    if coded_w > caps.max_coded_extent.width || coded_h > caps.max_coded_extent.height {
        bail!(
            "Aligned coded extent {coded_w}x{coded_h} exceeds GPU {:?} maximum {}x{}.",
            caps.codec,
            caps.max_coded_extent.width,
            caps.max_coded_extent.height
        );
    }
    let pixels = u64::from(coded_w).saturating_mul(u64::from(coded_h));
    if coded_w > MAX_VIDEO_ENCODED_WIDTH
        || coded_h > MAX_VIDEO_ENCODED_HEIGHT
        || pixels > MAX_VIDEO_ENCODED_PIXELS
    {
        bail!("Aligned coded extent {coded_w}x{coded_h} exceeds protocol video frame limits.");
    }
    Ok((coded_w, coded_h))
}

/// Planned DPB slot assignment and frame counters for one low-delay IPPP frame.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct DpbFramePlan {
    pub(crate) is_idr: bool,
    pub(crate) setup_slot: usize,
    pub(crate) ref_slot: Option<usize>,
    pub(crate) frame_num: u32,
    pub(crate) poc: i32,
    pub(crate) order_hint: u8,
    pub(crate) idr_pic_id: u16,
    pub(crate) needs_session_reset: bool,
    pub(crate) prev_is_idr: bool,
    pub(crate) prev_frame_num: u32,
    pub(crate) prev_poc: i32,
    pub(crate) prev_order_hint: u8,
    pub(crate) slot_order_hints: [u8; 2],
}

/// 2-slot ring DPB state machine for zero-B-frame low-delay IPPP hardware
/// encoding (1 active reference, deterministic keyframe reset on startup,
/// periodic GOP boundary, resize, codec switch, or explicit `force_keyframe`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct DpbRingState {
    active_slot: usize,
    ref_slot: Option<usize>,
    frame_num: u32,
    poc: i32,
    order_hint: u8,
    next_idr_pic_id: u16,
    needs_reset: bool,
    needs_idr: bool,
    prev_is_idr: bool,
    prev_frame_num: u32,
    prev_poc: i32,
    prev_order_hint: u8,
    slot_order_hints: [u8; 2],
}

impl Default for DpbRingState {
    fn default() -> Self {
        Self {
            active_slot: 0,
            ref_slot: None,
            frame_num: 0,
            poc: 0,
            order_hint: 0,
            next_idr_pic_id: 0,
            needs_reset: true,
            needs_idr: true,
            prev_is_idr: true,
            prev_frame_num: 0,
            prev_poc: 0,
            prev_order_hint: 0,
            slot_order_hints: [0; 2],
        }
    }
}

impl DpbRingState {
    /// Resets the DPB state (used on resize, codec switch, or recovery).
    pub(crate) fn reset(&mut self) {
        self.active_slot = 0;
        self.ref_slot = None;
        self.frame_num = 0;
        self.poc = 0;
        self.order_hint = 0;
        self.needs_reset = true;
        self.needs_idr = true;
        self.prev_is_idr = true;
        self.prev_frame_num = 0;
        self.prev_poc = 0;
        self.prev_order_hint = 0;
        self.slot_order_hints = [0; 2];
    }

    /// Computes slot indices and counters for the next frame without mutating
    /// state until [`Self::commit_frame`] succeeds.
    ///
    /// Periodic keyframes trigger at [`LOW_DELAY_GOP_FRAME_COUNT`] (`240 < 256`),
    /// matching the declared `REGULAR_GOP` period and keeping `frame_num`,
    /// H.264 `POC_TYPE_2` (`poc == 2 * frame_num`), H.265 `pic_order_cnt_lsb`,
    /// and AV1 `order_hint` free of wraparound within every GOP.
    pub(crate) fn plan_frame(&self, force_keyframe: bool) -> DpbFramePlan {
        let is_idr = self.needs_idr
            || force_keyframe
            || self.ref_slot.is_none()
            || self.frame_num >= LOW_DELAY_GOP_FRAME_COUNT;
        if is_idr {
            DpbFramePlan {
                is_idr: true,
                setup_slot: 0,
                ref_slot: None,
                frame_num: 0,
                poc: 0,
                order_hint: 0,
                idr_pic_id: self.next_idr_pic_id,
                needs_session_reset: self.needs_reset,
                prev_is_idr: true,
                prev_frame_num: 0,
                prev_poc: 0,
                prev_order_hint: 0,
                slot_order_hints: [0; 2],
            }
        } else {
            DpbFramePlan {
                is_idr: false,
                setup_slot: self.active_slot,
                ref_slot: self.ref_slot,
                frame_num: self.frame_num,
                poc: self.poc,
                order_hint: self.order_hint,
                idr_pic_id: self.next_idr_pic_id,
                needs_session_reset: self.needs_reset,
                prev_is_idr: self.prev_is_idr,
                prev_frame_num: self.prev_frame_num,
                prev_poc: self.prev_poc,
                prev_order_hint: self.prev_order_hint,
                slot_order_hints: self.slot_order_hints,
            }
        }
    }

    /// Advances the 2-slot DPB ring after `plan` finishes encoding cleanly.
    pub(crate) fn commit_frame(&mut self, plan: DpbFramePlan) {
        self.needs_reset = false;
        self.needs_idr = false;
        self.ref_slot = Some(plan.setup_slot);
        self.active_slot = 1 - plan.setup_slot;
        self.prev_is_idr = plan.is_idr;
        self.prev_frame_num = plan.frame_num;
        self.prev_poc = plan.poc;
        self.prev_order_hint = plan.order_hint;
        if plan.is_idr {
            // AV1 keyframes set `refresh_frame_flags = 0xFF`, refreshing all slots.
            self.slot_order_hints = [plan.order_hint; 2];
            self.next_idr_pic_id = self.next_idr_pic_id.wrapping_add(1) & 0x7FFF;
        } else {
            self.slot_order_hints[plan.setup_slot & 1] = plan.order_hint;
        }
        self.frame_num = plan.frame_num.saturating_add(1);
        self.poc = plan.poc.saturating_add(2);
        self.order_hint = plan.order_hint.wrapping_add(1);
    }
}

/// Builds AV1 `(ref_order_hint, ref_frame_idx)` arrays for `StdVideoEncodeAV1PictureInfo`
/// from `plan`, keeping all 7 reference-name slots mapped to `plan.ref_slot` on
/// single-reference inter frames and tracking per-slot order hints.
pub(crate) fn build_av1_ref_arrays(
    plan: DpbFramePlan,
) -> (
    [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    [i8; STD_VIDEO_AV1_REFS_PER_FRAME],
) {
    let mut ref_order_hint = [0u8; STD_VIDEO_AV1_NUM_REF_FRAMES];
    let mut ref_frame_idx = [0i8; STD_VIDEO_AV1_REFS_PER_FRAME];
    if let Some(ref_slot) = plan.ref_slot {
        ref_order_hint[0] = plan.slot_order_hints[0];
        ref_order_hint[1] = plan.slot_order_hints[1];
        ref_frame_idx.fill(ref_slot as i8);
    }
    (ref_order_hint, ref_frame_idx)
}

/// Builds an inline HEVC short-term reference picture set (`StdVideoH265ShortTermRefPicSet`)
/// referencing the single preceding frame (`plan.prev_poc`) for low-delay P-frames.
pub(crate) fn build_h265_short_term_ref_pic_set(
    plan: DpbFramePlan,
) -> native::StdVideoH265ShortTermRefPicSet {
    let delta_poc_minus1 = plan
        .poc
        .saturating_sub(plan.prev_poc)
        .saturating_sub(1)
        .clamp(0, i32::from(u16::MAX)) as u16;
    let mut delta_poc_s0_minus1 = [0u16; 16];
    delta_poc_s0_minus1[0] = delta_poc_minus1;
    native::StdVideoH265ShortTermRefPicSet {
        flags: native::StdVideoH265ShortTermRefPicSetFlags::zero(),
        delta_idx_minus1: 0,
        use_delta_flag: 0,
        abs_delta_rps_minus1: 0,
        used_by_curr_pic_flag: 0,
        used_by_curr_pic_s0_flag: 1,
        used_by_curr_pic_s1_flag: 0,
        reserved1: 0,
        reserved2: 0,
        reserved3: 0,
        num_negative_pics: 1,
        num_positive_pics: 0,
        delta_poc_s0_minus1,
        delta_poc_s1_minus1: [0u16; 16],
    }
}

/// Computed Vulkan Video rate-control parameters derived from driver
/// capabilities and ABR target bitrate.
#[derive(Copy, Clone, Eq, PartialEq)]
pub(crate) struct RateControlPlan {
    pub(crate) mode: vk::VideoEncodeRateControlModeFlagsKHR,
    pub(crate) average_bitrate_bps: u64,
    pub(crate) max_bitrate_bps: u64,
    pub(crate) virtual_buffer_size_ms: u32,
    pub(crate) initial_virtual_buffer_size_ms: u32,
    pub(crate) frame_rate_numerator: u32,
    pub(crate) frame_rate_denominator: u32,
}

impl std::fmt::Debug for RateControlPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RateControlPlan")
            .field("mode", &self.mode.as_raw())
            .field("average_bitrate_bps", &self.average_bitrate_bps)
            .field("max_bitrate_bps", &self.max_bitrate_bps)
            .field("virtual_buffer_size_ms", &self.virtual_buffer_size_ms)
            .field(
                "initial_virtual_buffer_size_ms",
                &self.initial_virtual_buffer_size_ms,
            )
            .field("frame_rate_numerator", &self.frame_rate_numerator)
            .field("frame_rate_denominator", &self.frame_rate_denominator)
            .finish()
    }
}

impl RateControlPlan {
    /// Chooses CBR > VBR > DISABLED based on `supported_modes` and clamps
    /// `target_bitrate_kbps` to protocol bounds.
    pub(crate) fn compute(
        supported_modes: vk::VideoEncodeRateControlModeFlagsKHR,
        target_bitrate_kbps: u32,
        framerate_hz: u32,
    ) -> Self {
        let clamped_kbps =
            target_bitrate_kbps.clamp(MIN_VIDEO_BITRATE_KBPS, MAX_VIDEO_BITRATE_KBPS);
        let avg_bps = u64::from(clamped_kbps).saturating_mul(1_000);
        let fps = framerate_hz.clamp(1, 240);

        let (mode, max_bps) =
            if supported_modes.contains(vk::VideoEncodeRateControlModeFlagsKHR::CBR) {
                (vk::VideoEncodeRateControlModeFlagsKHR::CBR, avg_bps)
            } else if supported_modes.contains(vk::VideoEncodeRateControlModeFlagsKHR::VBR) {
                let peak = avg_bps
                    .saturating_mul(3)
                    .saturating_div(2)
                    .min(u64::from(MAX_VIDEO_BITRATE_KBPS) * 1_000);
                (vk::VideoEncodeRateControlModeFlagsKHR::VBR, peak)
            } else {
                (vk::VideoEncodeRateControlModeFlagsKHR::DISABLED, avg_bps)
            };

        Self {
            mode,
            average_bitrate_bps: avg_bps,
            max_bitrate_bps: max_bps,
            virtual_buffer_size_ms: RATE_CONTROL_VBV_MS,
            initial_virtual_buffer_size_ms: RATE_CONTROL_INITIAL_VBV_MS,
            frame_rate_numerator: fps,
            frame_rate_denominator: 1,
        }
    }

    /// Returns `true` when this plan differs enough from `prev` to warrant a
    /// dynamic `vkCmdControlVideoCodingKHR` rate-control update.
    pub(crate) fn should_reconfigure(&self, prev: Option<&Self>) -> bool {
        let Some(prev) = prev else {
            return true;
        };
        if self.mode != prev.mode || self.frame_rate_numerator != prev.frame_rate_numerator {
            return true;
        }
        let threshold = (prev.average_bitrate_bps / 20).max(50_000);
        self.average_bitrate_bps.abs_diff(prev.average_bitrate_bps) >= threshold
    }
}

fn av1_obu_type_at(bytes: &[u8]) -> Option<(u8, usize)> {
    let header = *bytes.first()?;
    let obu_type = (header >> 3) & 0x0F;
    let has_extension = (header & 0x04) != 0;
    let has_size = (header & 0x02) != 0;
    let mut pos = 1usize + usize::from(has_extension);
    if pos > bytes.len() {
        return None;
    }
    if has_size {
        let mut payload_size = 0usize;
        let mut shift = 0u32;
        loop {
            let b = *bytes.get(pos)?;
            pos += 1;
            payload_size |= ((b & 0x7F) as usize) << shift;
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
            if shift >= 56 {
                return None;
            }
        }
        pos = pos.checked_add(payload_size)?;
        if pos > bytes.len() {
            return None;
        }
    } else {
        pos = bytes.len();
    }
    Some((obu_type, pos))
}

fn av1_starts_with_sequence_header(bitstream: &[u8]) -> bool {
    const OBU_SEQUENCE_HEADER: u8 = 1;
    const OBU_TEMPORAL_DELIMITER: u8 = 2;

    let Some((first_type, next_offset)) = av1_obu_type_at(bitstream) else {
        return false;
    };
    if first_type == OBU_SEQUENCE_HEADER {
        return true;
    }
    if first_type == OBU_TEMPORAL_DELIMITER
        && let Some((second_type, _)) = av1_obu_type_at(&bitstream[next_offset..])
    {
        return second_type == OBU_SEQUENCE_HEADER;
    }
    false
}

fn annexb_leading_nal_header(bitstream: &[u8]) -> Option<u8> {
    if bitstream.len() >= 4 && bitstream[0] == 0 && bitstream[1] == 0 && bitstream[2] == 1 {
        return Some(bitstream[3]);
    }
    if bitstream.len() >= 5
        && bitstream[0] == 0
        && bitstream[1] == 0
        && bitstream[2] == 0
        && bitstream[3] == 1
    {
        return Some(bitstream[4]);
    }
    None
}

/// Returns whether `raw_bitstream` already begins with an encoded codec
/// parameter header (AV1 Sequence Header OBU, H.264 SPS NAL, or H.265 VPS/SPS
/// NAL).
pub(crate) fn has_leading_sequence_header(codec: VideoCodec, raw_bitstream: &[u8]) -> bool {
    match codec {
        VideoCodec::Av1 => av1_starts_with_sequence_header(raw_bitstream),
        VideoCodec::H264 => {
            annexb_leading_nal_header(raw_bitstream).is_some_and(|hdr| (hdr & 0x1F) == 7)
        },
        VideoCodec::H265 => annexb_leading_nal_header(raw_bitstream)
            .is_some_and(|hdr| matches!((hdr >> 1) & 0x3F, 32 | 33)),
    }
}

/// Assembles the wire payload for an encoded hardware frame, prepending
/// `session_headers` (fetched via `vkGetEncodedVideoSessionParametersKHR`) on
/// keyframes when the driver did not already embed them in `raw_bitstream`.
pub(crate) fn assemble_encoded_frame(
    codec: VideoCodec,
    is_keyframe: bool,
    session_headers: &[u8],
    raw_bitstream: &[u8],
) -> Result<Vec<u8>> {
    if raw_bitstream.is_empty() {
        bail!("Hardware {codec:?} encoder produced an empty bitstream.");
    }
    let prepend = is_keyframe
        && !session_headers.is_empty()
        && !has_leading_sequence_header(codec, raw_bitstream);
    let total_len = if prepend {
        session_headers
            .len()
            .checked_add(raw_bitstream.len())
            .context(loc!(), "Encoded video frame length overflowed.")?
    } else {
        raw_bitstream.len()
    };
    if total_len > MAX_VIDEO_FRAME_PAYLOAD_BYTES {
        bail!(
            "Hardware {codec:?} bitstream size {total_len} exceeds wire limit {MAX_VIDEO_FRAME_PAYLOAD_BYTES}."
        );
    }
    let mut out = Vec::with_capacity(total_len);
    if prepend {
        out.extend_from_slice(session_headers);
    }
    out.extend_from_slice(raw_bitstream);
    Ok(out)
}

#[inline]
fn bits_needed_for_dim(dim: u32) -> u8 {
    let max_val = dim.saturating_sub(1).max(1);
    (32 - max_val.leading_zeros()).clamp(1, 16) as u8
}

/// Owned AV1 sequence header bundle (`StdVideoAV1SequenceHeader` + referenced
/// color config and timing info).
pub(crate) struct Av1SequenceHeaderBundle {
    pub(crate) color_config: native::StdVideoAV1ColorConfig,
    pub(crate) timing_info: native::StdVideoAV1TimingInfo,
    pub(crate) operating_point: StdVideoEncodeAV1OperatingPointInfo,
    pub(crate) seq_flags: native::StdVideoAV1SequenceHeaderFlags,
    pub(crate) frame_width_bits_minus_1: u8,
    pub(crate) frame_height_bits_minus_1: u8,
    pub(crate) max_frame_width_minus_1: u16,
    pub(crate) max_frame_height_minus_1: u16,
}

impl Av1SequenceHeaderBundle {
    pub(crate) fn build(
        display_w: u32,
        display_h: u32,
        color_space: VideoColorSpace,
        framerate_hz: u32,
        max_level: native::StdVideoAV1Level,
    ) -> Self {
        let mut color_flags = native::StdVideoAV1ColorConfigFlags::zero();
        color_flags.set_color_description_present_flag(1);
        color_flags.set_color_range(u32::from(matches!(color_space, VideoColorSpace::Bt709Full)));

        let color_config = native::StdVideoAV1ColorConfig {
            flags: color_flags,
            BitDepth: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            reserved1: 0,
            color_primaries: native::StdVideoAV1ColorPrimaries_STD_VIDEO_AV1_COLOR_PRIMARIES_BT_709,
            transfer_characteristics:
                native::StdVideoAV1TransferCharacteristics_STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_BT_709,
            matrix_coefficients:
                native::StdVideoAV1MatrixCoefficients_STD_VIDEO_AV1_MATRIX_COEFFICIENTS_BT_709,
            chroma_sample_position:
                native::StdVideoAV1ChromaSamplePosition_STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_UNKNOWN,
        };

        let mut timing_flags = native::StdVideoAV1TimingInfoFlags::zero();
        timing_flags.set_equal_picture_interval(1);
        let timing_info = native::StdVideoAV1TimingInfo {
            flags: timing_flags,
            num_units_in_display_tick: 1,
            time_scale: framerate_hz.clamp(1, 240),
            num_ticks_per_picture_minus_1: 0,
        };

        let mut seq_flags = native::StdVideoAV1SequenceHeaderFlags::zero();
        seq_flags.set_enable_order_hint(1);
        seq_flags.set_timing_info_present_flag(1);

        let operating_point = StdVideoEncodeAV1OperatingPointInfo {
            flags: StdVideoEncodeAV1OperatingPointInfoFlags(
                StdVideoEncodeAV1OperatingPointInfoFlags::LOW_DELAY_MODE_FLAG,
            ),
            operating_point_idc: 0,
            seq_level_idx: (max_level.min(u32::from(u8::MAX))) as u8,
            seq_tier: 0,
            decoder_buffer_delay: 0,
            encoder_buffer_delay: 0,
            initial_display_delay_minus_1: 0,
        };

        Self {
            color_config,
            timing_info,
            operating_point,
            seq_flags,
            frame_width_bits_minus_1: bits_needed_for_dim(display_w).saturating_sub(1),
            frame_height_bits_minus_1: bits_needed_for_dim(display_h).saturating_sub(1),
            max_frame_width_minus_1: (display_w.saturating_sub(1).min(u32::from(u16::MAX))) as u16,
            max_frame_height_minus_1: (display_h.saturating_sub(1).min(u32::from(u16::MAX))) as u16,
        }
    }

    pub(crate) fn sequence_header(&self) -> native::StdVideoAV1SequenceHeader {
        native::StdVideoAV1SequenceHeader {
            flags: self.seq_flags,
            seq_profile: native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN,
            frame_width_bits_minus_1: self.frame_width_bits_minus_1,
            frame_height_bits_minus_1: self.frame_height_bits_minus_1,
            max_frame_width_minus_1: self.max_frame_width_minus_1,
            max_frame_height_minus_1: self.max_frame_height_minus_1,
            delta_frame_id_length_minus_2: 0,
            additional_frame_id_length_minus_1: 0,
            order_hint_bits_minus_1: 7,
            seq_force_integer_mv: 2,
            seq_force_screen_content_tools: 2,
            reserved1: [0; 5],
            pColorConfig: &raw const self.color_config,
            pTimingInfo: &raw const self.timing_info,
        }
    }
}

/// Owned H.264 SPS + VUI + PPS bundle for `VkVideoSessionParametersKHR`.
pub(crate) struct H264ParamsBundle {
    pub(crate) vui: native::StdVideoH264SequenceParameterSetVui,
    pub(crate) sps_flags: native::StdVideoH264SpsFlags,
    pub(crate) level_idc: native::StdVideoH264LevelIdc,
    pub(crate) pic_width_in_mbs_minus1: u32,
    pub(crate) pic_height_in_map_units_minus1: u32,
    pub(crate) crop_right: u32,
    pub(crate) crop_bottom: u32,
    pub(crate) pps: native::StdVideoH264PictureParameterSet,
}

impl H264ParamsBundle {
    pub(crate) fn build(
        display_w: u32,
        display_h: u32,
        coded_w: u32,
        coded_h: u32,
        color_space: VideoColorSpace,
        framerate_hz: u32,
        level_idc: native::StdVideoH264LevelIdc,
    ) -> Self {
        let mb_w = coded_w.div_ceil(16);
        let mb_h = coded_h.div_ceil(16);
        let pad_w = mb_w.saturating_mul(16).saturating_sub(display_w);
        let pad_h = mb_h.saturating_mul(16).saturating_sub(display_h);
        // For 4:2:0 progressive frames, H.264 crop units are 2 luma samples.
        let crop_right = pad_w / 2;
        let crop_bottom = pad_h / 2;

        let mut vui_flags = native::StdVideoH264SpsVuiFlags::zero();
        vui_flags.set_video_signal_type_present_flag(1);
        vui_flags.set_video_full_range_flag(u32::from(matches!(
            color_space,
            VideoColorSpace::Bt709Full
        )));
        vui_flags.set_color_description_present_flag(1);
        vui_flags.set_timing_info_present_flag(1);
        vui_flags.set_bitstream_restriction_flag(1);

        let vui = native::StdVideoH264SequenceParameterSetVui {
            flags: vui_flags,
            aspect_ratio_idc:
                native::StdVideoH264AspectRatioIdc_STD_VIDEO_H264_ASPECT_RATIO_IDC_UNSPECIFIED,
            sar_width: 0,
            sar_height: 0,
            video_format: 5,             // Unspecified
            colour_primaries: 1,         // BT.709
            transfer_characteristics: 1, // BT.709
            matrix_coefficients: 1,      // BT.709
            num_units_in_tick: 1,
            time_scale: framerate_hz.clamp(1, 240).saturating_mul(2),
            max_num_reorder_frames: 0,
            max_dec_frame_buffering: 2,
            chroma_sample_loc_type_top_field: 0,
            chroma_sample_loc_type_bottom_field: 0,
            reserved1: 0,
            pHrdParameters: ptr::null(),
        };

        let mut sps_flags = native::StdVideoH264SpsFlags::zero();
        sps_flags.set_frame_mbs_only_flag(1);
        sps_flags.set_direct_8x8_inference_flag(1);
        sps_flags.set_vui_parameters_present_flag(1);
        if crop_right > 0 || crop_bottom > 0 {
            sps_flags.set_frame_cropping_flag(1);
        }

        let mut pps_flags = native::StdVideoH264PpsFlags::zero();
        pps_flags.set_entropy_coding_mode_flag(1);
        pps_flags.set_deblocking_filter_control_present_flag(1);

        let pps = native::StdVideoH264PictureParameterSet {
            flags: pps_flags,
            seq_parameter_set_id: 0,
            pic_parameter_set_id: 0,
            num_ref_idx_l0_default_active_minus1: 0,
            num_ref_idx_l1_default_active_minus1: 0,
            weighted_bipred_idc:
                native::StdVideoH264WeightedBipredIdc_STD_VIDEO_H264_WEIGHTED_BIPRED_IDC_DEFAULT,
            pic_init_qp_minus26: 0,
            pic_init_qs_minus26: 0,
            chroma_qp_index_offset: 0,
            second_chroma_qp_index_offset: 0,
            pScalingLists: ptr::null(),
        };

        Self {
            vui,
            sps_flags,
            level_idc,
            pic_width_in_mbs_minus1: mb_w.saturating_sub(1),
            pic_height_in_map_units_minus1: mb_h.saturating_sub(1),
            crop_right,
            crop_bottom,
            pps,
        }
    }

    pub(crate) fn sps(&self) -> native::StdVideoH264SequenceParameterSet {
        native::StdVideoH264SequenceParameterSet {
            flags: self.sps_flags,
            profile_idc: native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN,
            level_idc: self.level_idc,
            chroma_format_idc:
                native::StdVideoH264ChromaFormatIdc_STD_VIDEO_H264_CHROMA_FORMAT_IDC_420,
            seq_parameter_set_id: 0,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            log2_max_frame_num_minus4: 4,
            pic_order_cnt_type: native::StdVideoH264PocType_STD_VIDEO_H264_POC_TYPE_2,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            max_num_ref_frames: 1,
            reserved1: 0,
            pic_width_in_mbs_minus1: self.pic_width_in_mbs_minus1,
            pic_height_in_map_units_minus1: self.pic_height_in_map_units_minus1,
            frame_crop_left_offset: 0,
            frame_crop_right_offset: self.crop_right,
            frame_crop_top_offset: 0,
            frame_crop_bottom_offset: self.crop_bottom,
            reserved2: 0,
            pOffsetForRefFrame: ptr::null(),
            pScalingLists: ptr::null(),
            pSequenceParameterSetVui: &raw const self.vui,
        }
    }
}

/// Owned H.265 VPS + SPS + VUI + PPS bundle for `VkVideoSessionParametersKHR`.
pub(crate) struct H265ParamsBundle {
    pub(crate) ptl: native::StdVideoH265ProfileTierLevel,
    pub(crate) dpb_mgr: native::StdVideoH265DecPicBufMgr,
    pub(crate) vui: native::StdVideoH265SequenceParameterSetVui,
    pub(crate) vps_flags: native::StdVideoH265VpsFlags,
    pub(crate) sps_flags: native::StdVideoH265SpsFlags,
    pub(crate) coded_w: u32,
    pub(crate) coded_h: u32,
    pub(crate) conf_right: u32,
    pub(crate) conf_bottom: u32,
    pub(crate) framerate_hz: u32,
    pub(crate) pps: native::StdVideoH265PictureParameterSet,
}

impl H265ParamsBundle {
    pub(crate) fn build(
        display_w: u32,
        display_h: u32,
        coded_w: u32,
        coded_h: u32,
        color_space: VideoColorSpace,
        framerate_hz: u32,
        level_idc: native::StdVideoH265LevelIdc,
    ) -> Self {
        let mut ptl_flags = native::StdVideoH265ProfileTierLevelFlags::zero();
        ptl_flags.set_general_progressive_source_flag(1);
        ptl_flags.set_general_frame_only_constraint_flag(1);
        let ptl = native::StdVideoH265ProfileTierLevel {
            flags: ptl_flags,
            general_profile_idc: native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN,
            general_level_idc: level_idc,
        };

        let mut dpb_mgr = native::StdVideoH265DecPicBufMgr {
            max_latency_increase_plus1: [0; 7],
            max_dec_pic_buffering_minus1: [0; 7],
            max_num_reorder_pics: [0; 7],
        };
        dpb_mgr.max_dec_pic_buffering_minus1[0] = 1;

        let fps = framerate_hz.clamp(1, 240);
        let mut vui_flags = native::StdVideoH265SpsVuiFlags::zero();
        vui_flags.set_video_signal_type_present_flag(1);
        vui_flags.set_video_full_range_flag(u32::from(matches!(
            color_space,
            VideoColorSpace::Bt709Full
        )));
        vui_flags.set_colour_description_present_flag(1);
        vui_flags.set_vui_timing_info_present_flag(1);

        let vui = native::StdVideoH265SequenceParameterSetVui {
            flags: vui_flags,
            aspect_ratio_idc:
                native::StdVideoH265AspectRatioIdc_STD_VIDEO_H265_ASPECT_RATIO_IDC_UNSPECIFIED,
            sar_width: 0,
            sar_height: 0,
            video_format: 5,
            colour_primaries: 1,
            transfer_characteristics: 1,
            matrix_coeffs: 1,
            chroma_sample_loc_type_top_field: 0,
            chroma_sample_loc_type_bottom_field: 0,
            reserved1: 0,
            reserved2: 0,
            def_disp_win_left_offset: 0,
            def_disp_win_right_offset: 0,
            def_disp_win_top_offset: 0,
            def_disp_win_bottom_offset: 0,
            vui_num_units_in_tick: 1,
            vui_time_scale: fps,
            vui_num_ticks_poc_diff_one_minus1: 0,
            min_spatial_segmentation_idc: 0,
            reserved3: 0,
            max_bytes_per_pic_denom: 0,
            max_bits_per_min_cu_denom: 0,
            log2_max_mv_length_horizontal: 15,
            log2_max_mv_length_vertical: 15,
            pHrdParameters: ptr::null(),
        };

        let mut vps_flags = native::StdVideoH265VpsFlags::zero();
        vps_flags.set_vps_temporal_id_nesting_flag(1);
        vps_flags.set_vps_sub_layer_ordering_info_present_flag(1);
        vps_flags.set_vps_timing_info_present_flag(1);

        let conf_right = coded_w.saturating_sub(display_w) / 2;
        let conf_bottom = coded_h.saturating_sub(display_h) / 2;

        let mut sps_flags = native::StdVideoH265SpsFlags::zero();
        sps_flags.set_sps_temporal_id_nesting_flag(1);
        sps_flags.set_sps_sub_layer_ordering_info_present_flag(1);
        sps_flags.set_vui_parameters_present_flag(1);
        if conf_right > 0 || conf_bottom > 0 {
            sps_flags.set_conformance_window_flag(1);
        }

        let pps = native::StdVideoH265PictureParameterSet {
            flags: native::StdVideoH265PpsFlags::zero(),
            pps_pic_parameter_set_id: 0,
            pps_seq_parameter_set_id: 0,
            sps_video_parameter_set_id: 0,
            num_extra_slice_header_bits: 0,
            num_ref_idx_l0_default_active_minus1: 0,
            num_ref_idx_l1_default_active_minus1: 0,
            init_qp_minus26: 0,
            diff_cu_qp_delta_depth: 0,
            pps_cb_qp_offset: 0,
            pps_cr_qp_offset: 0,
            pps_beta_offset_div2: 0,
            pps_tc_offset_div2: 0,
            log2_parallel_merge_level_minus2: 0,
            log2_max_transform_skip_block_size_minus2: 0,
            diff_cu_chroma_qp_offset_depth: 0,
            chroma_qp_offset_list_len_minus1: 0,
            cb_qp_offset_list: [0; 6],
            cr_qp_offset_list: [0; 6],
            log2_sao_offset_scale_luma: 0,
            log2_sao_offset_scale_chroma: 0,
            pps_act_y_qp_offset_plus5: 0,
            pps_act_cb_qp_offset_plus5: 0,
            pps_act_cr_qp_offset_plus3: 0,
            pps_num_palette_predictor_initializers: 0,
            luma_bit_depth_entry_minus8: 0,
            chroma_bit_depth_entry_minus8: 0,
            num_tile_columns_minus1: 0,
            num_tile_rows_minus1: 0,
            reserved1: 0,
            reserved2: 0,
            column_width_minus1: [0; 19],
            row_height_minus1: [0; 21],
            reserved3: 0,
            pScalingLists: ptr::null(),
            pPredictorPaletteEntries: ptr::null(),
        };

        Self {
            ptl,
            dpb_mgr,
            vui,
            vps_flags,
            sps_flags,
            coded_w,
            coded_h,
            conf_right,
            conf_bottom,
            framerate_hz: fps,
            pps,
        }
    }

    pub(crate) fn vps(&self) -> native::StdVideoH265VideoParameterSet {
        native::StdVideoH265VideoParameterSet {
            flags: self.vps_flags,
            vps_video_parameter_set_id: 0,
            vps_max_sub_layers_minus1: 0,
            reserved1: 0,
            reserved2: 0,
            vps_num_units_in_tick: 1,
            vps_time_scale: self.framerate_hz,
            vps_num_ticks_poc_diff_one_minus1: 0,
            reserved3: 0,
            pDecPicBufMgr: &raw const self.dpb_mgr,
            pHrdParameters: ptr::null(),
            pProfileTierLevel: &raw const self.ptl,
        }
    }

    pub(crate) fn sps(&self) -> native::StdVideoH265SequenceParameterSet {
        native::StdVideoH265SequenceParameterSet {
            flags: self.sps_flags,
            chroma_format_idc:
                native::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_420,
            pic_width_in_luma_samples: self.coded_w,
            pic_height_in_luma_samples: self.coded_h,
            sps_video_parameter_set_id: 0,
            sps_max_sub_layers_minus1: 0,
            sps_seq_parameter_set_id: 0,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            log2_max_pic_order_cnt_lsb_minus4: 6,
            log2_min_luma_coding_block_size_minus3: 0,
            log2_diff_max_min_luma_coding_block_size: 2,
            log2_min_luma_transform_block_size_minus2: 0,
            log2_diff_max_min_luma_transform_block_size: 3,
            max_transform_hierarchy_depth_inter: 0,
            max_transform_hierarchy_depth_intra: 0,
            num_short_term_ref_pic_sets: 0,
            num_long_term_ref_pics_sps: 0,
            pcm_sample_bit_depth_luma_minus1: 0,
            pcm_sample_bit_depth_chroma_minus1: 0,
            log2_min_pcm_luma_coding_block_size_minus3: 0,
            log2_diff_max_min_pcm_luma_coding_block_size: 0,
            reserved1: 0,
            reserved2: 0,
            palette_max_size: 0,
            delta_palette_max_predictor_size: 0,
            motion_vector_resolution_control_idc: 0,
            sps_num_palette_predictor_initializers_minus1: 0,
            conf_win_left_offset: 0,
            conf_win_right_offset: self.conf_right,
            conf_win_top_offset: 0,
            conf_win_bottom_offset: self.conf_bottom,
            pProfileTierLevel: &raw const self.ptl,
            pDecPicBufMgr: &raw const self.dpb_mgr,
            pScalingLists: ptr::null(),
            pShortTermRefPicSet: ptr::null(),
            pLongTermRefPicsSps: ptr::null(),
            pSequenceParameterSetVui: &raw const self.vui,
            pPredictorPaletteEntries: ptr::null(),
        }
    }
}

/// Configuration key for a per-surface [`VulkanVideoEncoderSession`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct VideoEncoderSessionKey {
    pub(crate) codec: VideoCodec,
    pub(crate) encoded_width: u32,
    pub(crate) encoded_height: u32,
    pub(crate) color_space: VideoColorSpace,
}

/// Per-frame encode parameters passed to [`VulkanVideoEncoderSession::encode_from_shadow`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct VideoEncodeFrameParams {
    pub(crate) src_rect: VideoRect,
    pub(crate) downscale_2x: bool,
    pub(crate) target_bitrate_kbps: u32,
    pub(crate) framerate_hz: u32,
    pub(crate) force_keyframe: bool,
}

/// Compute pipeline resources for `bgra_to_nv12.spv` shared across all surfaces
/// on a [`VulkanComputeContext`].
pub(crate) struct BgraToNv12Pipeline {
    pub(crate) descriptor_set_layout: vk::DescriptorSetLayout,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
}

impl BgraToNv12Pipeline {
    pub(crate) fn new(device: &ash::Device, spv_words: &[u32]) -> Result<Self> {
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let ds_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `device` is live and `bindings` stays live across the call.
        let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&ds_info, None) }
            .context(
                loc!(),
                "Failed to create bgra_to_nv12 descriptor set layout.",
            )?;

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<BgraToNv12PushConstants>() as u32)];
        let set_layouts = [descriptor_set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_range);
        // SAFETY: `descriptor_set_layout` belongs to `device`.
        let pipeline_layout = match unsafe { device.create_pipeline_layout(&pl_info, None) } {
            Ok(layout) => layout,
            Err(err) => {
                // SAFETY: `descriptor_set_layout` has no dependent pipelines.
                unsafe { device.destroy_descriptor_set_layout(descriptor_set_layout, None) };
                return Err(anyhow!(
                    "Failed to create bgra_to_nv12 pipeline layout: {err}"
                ));
            },
        };

        let shader_info = vk::ShaderModuleCreateInfo::default().code(spv_words);
        // SAFETY: `spv_words` is valid SPIR-V 1.5 bytecode aligned to `u32`.
        let module = match unsafe { device.create_shader_module(&shader_info, None) } {
            Ok(m) => m,
            Err(err) => {
                // SAFETY: destroys initialized layout handles in reverse order.
                unsafe {
                    device.destroy_pipeline_layout(pipeline_layout, None);
                    device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                }
                return Err(anyhow!(
                    "Failed to create bgra_to_nv12 shader module: {err}"
                ));
            },
        };

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let cp_info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout)];
        // SAFETY: `module` and `pipeline_layout` belong to `device` and stay live.
        let pipeline = match unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None)
        } {
            Ok(mut pipes) => {
                // SAFETY: shader module is no longer needed once pipeline is built.
                unsafe { device.destroy_shader_module(module, None) };
                pipes.remove(0)
            },
            Err((_, err)) => {
                // SAFETY: destroys initialized handles in reverse order.
                unsafe {
                    device.destroy_shader_module(module, None);
                    device.destroy_pipeline_layout(pipeline_layout, None);
                    device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                }
                return Err(anyhow!(
                    "Failed to create bgra_to_nv12 compute pipeline: {err}"
                ));
            },
        };

        Ok(Self {
            descriptor_set_layout,
            pipeline_layout,
            pipeline,
        })
    }

    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: caller ensures device is idle before destroying pipelines.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
        }
    }
}

struct StoragePlaneImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

impl StoragePlaneImage {
    fn destroy(&self, device: &ash::Device) {
        // SAFETY: caller ensures device is idle and handles are destroyed once.
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

enum Nv12ComputeTarget {
    /// Direct per-plane `R8_UNORM` (`PLANE_0`) + `R8G8_UNORM` (`PLANE_1`)
    /// storage views on the `VIDEO_ENCODE_SRC_KHR` NV12 image.
    DirectViews {
        y_view: vk::ImageView,
        uv_view: vk::ImageView,
    },
    /// Dedicated single-plane `R8_UNORM` and `R8G8_UNORM` VRAM storage images
    /// copied to `PLANE_0` / `PLANE_1` of the `VIDEO_ENCODE_SRC_KHR` NV12 image
    /// via `vkCmdCopyImage`.
    CopyStaging {
        y: StoragePlaneImage,
        uv: StoragePlaneImage,
    },
}

fn find_memory_type_index(
    memory_types: &[vk::MemoryType],
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for (idx, mem_type) in memory_types.iter().enumerate() {
        if (type_bits & (1u32 << idx)) != 0 && mem_type.property_flags.contains(required) {
            return Some(idx as u32);
        }
    }
    None
}

fn allocate_bound_image(
    ctx: &VulkanComputeContext,
    image_info: &vk::ImageCreateInfo<'_>,
) -> Result<(vk::Image, vk::DeviceMemory)> {
    // SAFETY: `ctx.device` is live and `image_info` stays live for the call.
    let image = unsafe { ctx.device.create_image(image_info, None) }
        .context(loc!(), "Failed to create Vulkan Video image.")?;
    // SAFETY: `image` was created from `ctx.device`.
    let reqs = unsafe { ctx.device.get_image_memory_requirements(image) };
    let mem_idx = find_memory_type_index(
        ctx.memory_types(),
        reqs.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .or_else(|| {
        find_memory_type_index(
            ctx.memory_types(),
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::empty(),
        )
    })
    .context(loc!(), "No compatible Vulkan memory type for video image.")?;
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(mem_idx);
    // SAFETY: `mem_idx` satisfies `reqs.memory_type_bits`.
    let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
        Ok(m) => m,
        Err(err) => {
            // SAFETY: `image` is unbound and belongs to `ctx.device`.
            unsafe { ctx.device.destroy_image(image, None) };
            return Err(anyhow!(
                "Failed to allocate Vulkan Video image memory: {err}"
            ));
        },
    };
    // SAFETY: `memory` satisfies `reqs` and offset 0 is aligned.
    if let Err(err) = unsafe { ctx.device.bind_image_memory(image, memory, 0) } {
        // SAFETY: destroys `image` and `memory` cleanly on bind error.
        unsafe {
            ctx.device.destroy_image(image, None);
            ctx.device.free_memory(memory, None);
        }
        return Err(anyhow!("Failed to bind Vulkan Video image memory: {err}"));
    }
    Ok((image, memory))
}

fn create_storage_plane_image(
    ctx: &VulkanComputeContext,
    format: vk::Format,
    width: u32,
    height: u32,
) -> Result<StoragePlaneImage> {
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let (image, memory) = allocate_bound_image(ctx, &image_info)?;
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: `image` is bound and `view_info` format matches `image`.
    let view = match unsafe { ctx.device.create_image_view(&view_info, None) } {
        Ok(v) => v,
        Err(err) => {
            // SAFETY: destroys initialized `image` and `memory`.
            unsafe {
                ctx.device.destroy_image(image, None);
                ctx.device.free_memory(memory, None);
            }
            return Err(anyhow!("Failed to create NV12 staging plane view: {err}"));
        },
    };
    Ok(StoragePlaneImage {
        image,
        memory,
        view,
    })
}

/// Per-surface Vulkan Video hardware encoder session owning a
/// `VkVideoSessionKHR`, `VkVideoSessionParametersKHR`, 2-layer DPB image,
/// NV12 input image, host-mapped bitstream output buffer, feedback query pool,
/// timeline semaphore, and command buffers.
///
/// Drop-order invariant: [`Self::destroy`] MUST be called before
/// [`VulkanComputeContext`] is dropped.
pub(crate) struct VulkanVideoEncoderSession {
    pub(crate) key: VideoEncoderSessionKey,
    pub(crate) coded_width: u32,
    pub(crate) coded_height: u32,
    video_session: vk::VideoSessionKHR,
    session_memories: Vec<vk::DeviceMemory>,
    session_parameters: vk::VideoSessionParametersKHR,
    encoded_headers: Vec<u8>,
    dpb_image: vk::Image,
    dpb_memory: vk::DeviceMemory,
    dpb_view: vk::ImageView,
    src_nv12_image: vk::Image,
    src_nv12_memory: vk::DeviceMemory,
    src_nv12_color_view: vk::ImageView,
    compute_target: Nv12ComputeTarget,
    bitstream_buffer: vk::Buffer,
    bitstream_memory: vk::DeviceMemory,
    bitstream_mapped: *mut u8,
    bitstream_size: usize,
    query_pool: vk::QueryPool,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    compute_cmd_pool: vk::CommandPool,
    compute_cmd_buf: vk::CommandBuffer,
    video_cmd_pool: vk::CommandPool,
    video_cmd_buf: vk::CommandBuffer,
    timeline_sem: vk::Semaphore,
    timeline_val: u64,
    encode_fence: vk::Fence,
    dpb_state: DpbRingState,
    last_rate_control: Option<RateControlPlan>,
    dpb_initialized: bool,
    pub(crate) poisoned: bool,
    destroyed: bool,
}

impl VulkanVideoEncoderSession {
    /// Creates a new hardware Vulkan Video encode session for `key` on `ctx`.
    pub(crate) fn new(
        ctx: &VulkanComputeContext,
        bgra_to_nv12: &BgraToNv12Pipeline,
        key: VideoEncoderSessionKey,
        framerate_hz: u32,
    ) -> Result<Self> {
        let video = ctx.video_encode.as_ref().context(
            loc!(),
            "Vulkan Video encode is not available on this device.",
        )?;
        let caps = video.caps_for(key.codec).with_context(loc!(), || {
            format!(
                "Vulkan Video codec {:?} is not supported on this GPU.",
                key.codec
            )
        })?;
        let (coded_width, coded_height) =
            align_coded_extent(key.encoded_width, key.encoded_height, caps)?;

        let usage_info = vk::VideoEncodeUsageInfoKHR::default()
            .video_usage_hints(
                vk::VideoEncodeUsageFlagsKHR::STREAMING
                    | vk::VideoEncodeUsageFlagsKHR::CONFERENCING,
            )
            .video_content_hints(vk::VideoEncodeContentFlagsKHR::RENDERED)
            .tuning_mode(vk::VideoEncodeTuningModeKHR::LOW_LATENCY);
        let mut av1_profile = VkVideoEncodeAV1ProfileInfoKHR {
            stdProfile: native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN,
            pNext: (&raw const usage_info).cast::<c_void>(),
            ..VkVideoEncodeAV1ProfileInfoKHR::default()
        };
        let mut h264_profile = vk::VideoEncodeH264ProfileInfoKHR::default()
            .std_profile_idc(native::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN);
        h264_profile.p_next = (&raw const usage_info).cast::<c_void>();
        let mut h265_profile = vk::VideoEncodeH265ProfileInfoKHR::default()
            .std_profile_idc(native::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN);
        h265_profile.p_next = (&raw const usage_info).cast::<c_void>();

        let mut profile_info = vk::VideoProfileInfoKHR::default()
            .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
            .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
            .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8);
        match key.codec {
            VideoCodec::Av1 => {
                profile_info.video_codec_operation = VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
                profile_info.p_next = (&raw mut av1_profile).cast::<c_void>();
            },
            VideoCodec::H264 => {
                profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::ENCODE_H264;
                profile_info.p_next = (&raw mut h264_profile).cast::<c_void>();
            },
            VideoCodec::H265 => {
                profile_info.video_codec_operation = vk::VideoCodecOperationFlagsKHR::ENCODE_H265;
                profile_info.p_next = (&raw mut h265_profile).cast::<c_void>();
            },
        }

        // 1. Create `VkVideoSessionKHR` + bind all required memory allocations.
        let mut av1_session_ci = VkVideoEncodeAV1SessionCreateInfoKHR {
            useMaxLevel: vk::TRUE,
            maxLevel: caps.av1_max_level,
            ..VkVideoEncodeAV1SessionCreateInfoKHR::default()
        };
        let mut h264_session_ci = vk::VideoEncodeH264SessionCreateInfoKHR::default()
            .use_max_level_idc(true)
            .max_level_idc(caps.h264_max_level);
        let mut h265_session_ci = vk::VideoEncodeH265SessionCreateInfoKHR::default()
            .use_max_level_idc(true)
            .max_level_idc(caps.h265_max_level);

        let mut session_ci = vk::VideoSessionCreateInfoKHR::default()
            .queue_family_index(video.video_queue_family)
            .video_profile(&profile_info)
            .picture_format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .max_coded_extent(vk::Extent2D {
                width: coded_width,
                height: coded_height,
            })
            .reference_picture_format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .max_dpb_slots(2)
            .max_active_reference_pictures(1)
            .std_header_version(&caps.std_header_version);
        match key.codec {
            VideoCodec::Av1 => {
                session_ci.p_next = (&raw mut av1_session_ci).cast::<c_void>();
            },
            VideoCodec::H264 => {
                session_ci.p_next = (&raw mut h264_session_ci).cast::<c_void>();
            },
            VideoCodec::H265 => {
                session_ci.p_next = (&raw mut h265_session_ci).cast::<c_void>();
            },
        }

        let mut video_session = vk::VideoSessionKHR::null();
        // SAFETY: `ctx.device` has `VK_KHR_video_queue` + codec extension enabled
        // and all pointers inside `session_ci` remain live across the call.
        let res = unsafe {
            (video.video_queue_ext.fp().create_video_session_khr)(
                ctx.device.handle(),
                &session_ci,
                ptr::null(),
                &mut video_session,
            )
        };
        if res != vk::Result::SUCCESS || video_session == vk::VideoSessionKHR::null() {
            bail!(
                "vkCreateVideoSessionKHR failed for {:?}: {res:?}.",
                key.codec
            );
        }

        let mut session_memories = Vec::new();
        let bind_res: Result<()> = (|| {
            let mut req_count = 0u32;
            // SAFETY: `video_session` belongs to `ctx.device`.
            let res = unsafe {
                (video
                    .video_queue_ext
                    .fp()
                    .get_video_session_memory_requirements_khr)(
                    ctx.device.handle(),
                    video_session,
                    &mut req_count,
                    ptr::null_mut(),
                )
            };
            if res != vk::Result::SUCCESS {
                bail!("vkGetVideoSessionMemoryRequirementsKHR count failed: {res:?}.");
            }
            if req_count == 0 {
                return Ok(());
            }
            let mut reqs =
                vec![vk::VideoSessionMemoryRequirementsKHR::default(); req_count as usize];
            // SAFETY: `reqs` has `req_count` valid elements.
            let res = unsafe {
                (video
                    .video_queue_ext
                    .fp()
                    .get_video_session_memory_requirements_khr)(
                    ctx.device.handle(),
                    video_session,
                    &mut req_count,
                    reqs.as_mut_ptr(),
                )
            };
            if res != vk::Result::SUCCESS {
                bail!("vkGetVideoSessionMemoryRequirementsKHR query failed: {res:?}.");
            }
            let mut bind_infos = Vec::with_capacity(reqs.len());
            for req in &reqs {
                let mem_idx = find_memory_type_index(
                    ctx.memory_types(),
                    req.memory_requirements.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )
                .or_else(|| {
                    find_memory_type_index(
                        ctx.memory_types(),
                        req.memory_requirements.memory_type_bits,
                        vk::MemoryPropertyFlags::empty(),
                    )
                })
                .context(loc!(), "No compatible memory type for VkVideoSessionKHR.")?;
                let alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.memory_requirements.size)
                    .memory_type_index(mem_idx);
                // SAFETY: `mem_idx` satisfies `req.memory_requirements.memory_type_bits`.
                let mem = unsafe { ctx.device.allocate_memory(&alloc, None) }
                    .context(loc!(), "Failed to allocate VkVideoSessionKHR memory.")?;
                session_memories.push(mem);
                bind_infos.push(
                    vk::BindVideoSessionMemoryInfoKHR::default()
                        .memory_bind_index(req.memory_bind_index)
                        .memory(mem)
                        .memory_offset(0)
                        .memory_size(req.memory_requirements.size),
                );
            }
            // SAFETY: every `bind_infos` entry matches `req.memory_bind_index`
            // and points to a newly allocated `vk::DeviceMemory` of `req.size`.
            let res = unsafe {
                (video.video_queue_ext.fp().bind_video_session_memory_khr)(
                    ctx.device.handle(),
                    video_session,
                    bind_infos.len() as u32,
                    bind_infos.as_ptr(),
                )
            };
            if res != vk::Result::SUCCESS {
                bail!("vkBindVideoSessionMemoryKHR failed: {res:?}.");
            }
            Ok(())
        })();
        if let Err(err) = bind_res {
            // SAFETY: destroys `video_session` and any allocated memories.
            unsafe {
                (video.video_queue_ext.fp().destroy_video_session_khr)(
                    ctx.device.handle(),
                    video_session,
                    ptr::null(),
                );
                for mem in session_memories {
                    ctx.device.free_memory(mem, None);
                }
            }
            return Err(err);
        }

        // 2. Create `VkVideoSessionParametersKHR` and read back encoded headers.
        let params_and_headers: Result<(vk::VideoSessionParametersKHR, Vec<u8>)> = (|| {
            let mut session_parameters = vk::VideoSessionParametersKHR::null();
            match key.codec {
                VideoCodec::Av1 => {
                    let bundle = Av1SequenceHeaderBundle::build(
                        key.encoded_width,
                        key.encoded_height,
                        key.color_space,
                        framerate_hz,
                        caps.av1_max_level,
                    );
                    let seq_hdr = bundle.sequence_header();
                    let av1_params = VkVideoEncodeAV1SessionParametersCreateInfoKHR {
                        pStdSequenceHeader: &raw const seq_hdr,
                        stdOperatingPointCount: 1,
                        pStdOperatingPoints: &raw const bundle.operating_point,
                        ..VkVideoEncodeAV1SessionParametersCreateInfoKHR::default()
                    };
                    let mut params_ci = vk::VideoSessionParametersCreateInfoKHR::default()
                        .video_session(video_session);
                    params_ci.p_next = (&raw const av1_params).cast::<c_void>();
                    // SAFETY: all referenced structs live across this synchronous call.
                    let res = unsafe {
                        (video
                            .video_queue_ext
                            .fp()
                            .create_video_session_parameters_khr)(
                            ctx.device.handle(),
                            &params_ci,
                            ptr::null(),
                            &mut session_parameters,
                        )
                    };
                    if res != vk::Result::SUCCESS {
                        bail!("vkCreateVideoSessionParametersKHR (AV1) failed: {res:?}.");
                    }
                },
                VideoCodec::H264 => {
                    let bundle = H264ParamsBundle::build(
                        key.encoded_width,
                        key.encoded_height,
                        coded_width,
                        coded_height,
                        key.color_space,
                        framerate_hz,
                        caps.h264_max_level,
                    );
                    let sps = [bundle.sps()];
                    let pps = [bundle.pps];
                    let add_info = vk::VideoEncodeH264SessionParametersAddInfoKHR::default()
                        .std_sp_ss(&sps)
                        .std_pp_ss(&pps);
                    let mut h264_params =
                        vk::VideoEncodeH264SessionParametersCreateInfoKHR::default()
                            .max_std_sps_count(1)
                            .max_std_pps_count(1)
                            .parameters_add_info(&add_info);
                    let params_ci = vk::VideoSessionParametersCreateInfoKHR::default()
                        .video_session(video_session)
                        .push_next(&mut h264_params);
                    // SAFETY: all referenced structs live across this synchronous call.
                    let res = unsafe {
                        (video
                            .video_queue_ext
                            .fp()
                            .create_video_session_parameters_khr)(
                            ctx.device.handle(),
                            &params_ci,
                            ptr::null(),
                            &mut session_parameters,
                        )
                    };
                    if res != vk::Result::SUCCESS {
                        bail!("vkCreateVideoSessionParametersKHR (H.264) failed: {res:?}.");
                    }
                },
                VideoCodec::H265 => {
                    let bundle = H265ParamsBundle::build(
                        key.encoded_width,
                        key.encoded_height,
                        coded_width,
                        coded_height,
                        key.color_space,
                        framerate_hz,
                        caps.h265_max_level,
                    );
                    let vps = [bundle.vps()];
                    let sps = [bundle.sps()];
                    let pps = [bundle.pps];
                    let add_info = vk::VideoEncodeH265SessionParametersAddInfoKHR::default()
                        .std_vp_ss(&vps)
                        .std_sp_ss(&sps)
                        .std_pp_ss(&pps);
                    let mut h265_params =
                        vk::VideoEncodeH265SessionParametersCreateInfoKHR::default()
                            .max_std_vps_count(1)
                            .max_std_sps_count(1)
                            .max_std_pps_count(1)
                            .parameters_add_info(&add_info);
                    let params_ci = vk::VideoSessionParametersCreateInfoKHR::default()
                        .video_session(video_session)
                        .push_next(&mut h265_params);
                    // SAFETY: all referenced structs live across this synchronous call.
                    let res = unsafe {
                        (video
                            .video_queue_ext
                            .fp()
                            .create_video_session_parameters_khr)(
                            ctx.device.handle(),
                            &params_ci,
                            ptr::null(),
                            &mut session_parameters,
                        )
                    };
                    if res != vk::Result::SUCCESS {
                        bail!("vkCreateVideoSessionParametersKHR (H.265) failed: {res:?}.");
                    }
                },
            }

            let headers = Self::fetch_encoded_headers(ctx, video, key.codec, session_parameters)
                .unwrap_or_default();
            Ok((session_parameters, headers))
        })();
        let (session_parameters, encoded_headers) = match params_and_headers {
            Ok(pair) => pair,
            Err(err) => {
                // SAFETY: destroys `video_session` and its bound memory.
                unsafe {
                    (video.video_queue_ext.fp().destroy_video_session_khr)(
                        ctx.device.handle(),
                        video_session,
                        ptr::null(),
                    );
                    for mem in session_memories {
                        ctx.device.free_memory(mem, None);
                    }
                }
                return Err(err);
            },
        };

        // 3. Allocate 2-layer DPB image, NV12 input image, bitstream buffer,
        //    query pool, descriptor set, command pools, timeline semaphore, and fence.
        let mut session = Self {
            key,
            coded_width,
            coded_height,
            video_session,
            session_memories,
            session_parameters,
            encoded_headers,
            dpb_image: vk::Image::null(),
            dpb_memory: vk::DeviceMemory::null(),
            dpb_view: vk::ImageView::null(),
            src_nv12_image: vk::Image::null(),
            src_nv12_memory: vk::DeviceMemory::null(),
            src_nv12_color_view: vk::ImageView::null(),
            compute_target: Nv12ComputeTarget::DirectViews {
                y_view: vk::ImageView::null(),
                uv_view: vk::ImageView::null(),
            },
            bitstream_buffer: vk::Buffer::null(),
            bitstream_memory: vk::DeviceMemory::null(),
            bitstream_mapped: ptr::null_mut(),
            bitstream_size: 0,
            query_pool: vk::QueryPool::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            descriptor_set: vk::DescriptorSet::null(),
            compute_cmd_pool: vk::CommandPool::null(),
            compute_cmd_buf: vk::CommandBuffer::null(),
            video_cmd_pool: vk::CommandPool::null(),
            video_cmd_buf: vk::CommandBuffer::null(),
            timeline_sem: vk::Semaphore::null(),
            timeline_val: 0,
            encode_fence: vk::Fence::null(),
            dpb_state: DpbRingState::default(),
            last_rate_control: None,
            dpb_initialized: false,
            poisoned: false,
            destroyed: false,
        };

        if let Err(err) = session.init_resources(ctx, bgra_to_nv12, caps, &profile_info) {
            session.destroy(ctx);
            return Err(err);
        }
        Ok(session)
    }

    fn fetch_encoded_headers(
        ctx: &VulkanComputeContext,
        video: &crate::server::vulkan::context::VideoEncodeContext,
        codec: VideoCodec,
        session_parameters: vk::VideoSessionParametersKHR,
    ) -> Result<Vec<u8>> {
        let mut h264_get = vk::VideoEncodeH264SessionParametersGetInfoKHR::default()
            .write_std_sps(true)
            .write_std_pps(true)
            .std_sps_id(0)
            .std_pps_id(0);
        let mut h265_get = vk::VideoEncodeH265SessionParametersGetInfoKHR::default()
            .write_std_vps(true)
            .write_std_sps(true)
            .write_std_pps(true)
            .std_vps_id(0)
            .std_sps_id(0)
            .std_pps_id(0);
        let mut get_info = vk::VideoEncodeSessionParametersGetInfoKHR::default()
            .video_session_parameters(session_parameters);
        match codec {
            VideoCodec::Av1 => {},
            VideoCodec::H264 => {
                get_info.p_next = (&raw mut h264_get).cast::<c_void>();
            },
            VideoCodec::H265 => {
                get_info.p_next = (&raw mut h265_get).cast::<c_void>();
            },
        }
        let mut data_size = 0usize;
        // SAFETY: `session_parameters` belongs to `ctx.device` and NULL `p_data`
        // queries required byte length.
        let res = unsafe {
            (video
                .video_encode_ext
                .fp()
                .get_encoded_video_session_parameters_khr)(
                ctx.device.handle(),
                &get_info,
                ptr::null_mut(),
                &mut data_size,
                ptr::null_mut(),
            )
        };
        if res != vk::Result::SUCCESS || data_size == 0 || data_size > 64 * 1024 {
            return Ok(Vec::new());
        }
        let mut buf = vec![0u8; data_size];
        // SAFETY: `buf` has `data_size` writable bytes.
        let res = unsafe {
            (video
                .video_encode_ext
                .fp()
                .get_encoded_video_session_parameters_khr)(
                ctx.device.handle(),
                &get_info,
                ptr::null_mut(),
                &mut data_size,
                buf.as_mut_ptr().cast::<c_void>(),
            )
        };
        if res != vk::Result::SUCCESS {
            bail!("vkGetEncodedVideoSessionParametersKHR failed: {res:?}.");
        }
        buf.truncate(data_size);
        Ok(buf)
    }

    fn init_resources(
        &mut self,
        ctx: &VulkanComputeContext,
        bgra_to_nv12: &BgraToNv12Pipeline,
        caps: &VideoEncodeCodecCaps,
        profile_info: &vk::VideoProfileInfoKHR<'_>,
    ) -> Result<()> {
        let video = ctx
            .video_encode
            .as_ref()
            .expect("checked video_encode above");
        let profiles = [*profile_info];
        let mut profile_list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);

        // 2-layer DPB image (`VIDEO_ENCODE_DPB_KHR`).
        let dpb_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .extent(vk::Extent3D {
                width: self.coded_width,
                height: self.coded_height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(2)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut profile_list);
        let (dpb_image, dpb_memory) = allocate_bound_image(ctx, &dpb_ci)?;
        self.dpb_image = dpb_image;
        self.dpb_memory = dpb_memory;

        let dpb_view_ci = vk::ImageViewCreateInfo::default()
            .image(dpb_image)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 2,
            });
        // SAFETY: `dpb_image` is bound and has 2 array layers.
        self.dpb_view = unsafe { ctx.device.create_image_view(&dpb_view_ci, None) }
            .context(loc!(), "Failed to create DPB array image view.")?;

        // NV12 input image (`VIDEO_ENCODE_SRC_KHR`).
        let mut src_profile_list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
        let (src_flags, src_usage) = if caps.nv12_supports_storage {
            (
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE,
                vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR | vk::ImageUsageFlags::STORAGE,
            )
        } else {
            (
                vk::ImageCreateFlags::empty(),
                vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR | vk::ImageUsageFlags::TRANSFER_DST,
            )
        };
        let src_ci = vk::ImageCreateInfo::default()
            .flags(src_flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .extent(vk::Extent3D {
                width: self.coded_width,
                height: self.coded_height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(src_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut src_profile_list);
        let (src_img, src_mem) = allocate_bound_image(ctx, &src_ci)?;
        self.src_nv12_image = src_img;
        self.src_nv12_memory = src_mem;

        let mut color_view_usage = vk::ImageViewUsageCreateInfo::default()
            .usage(vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR);
        let src_color_view_ci = vk::ImageViewCreateInfo::default()
            .image(src_img)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::G8_B8R8_2PLANE_420_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .push_next(&mut color_view_usage);
        // SAFETY: `src_img` is bound and has `VIDEO_ENCODE_SRC_KHR` usage.
        self.src_nv12_color_view =
            unsafe { ctx.device.create_image_view(&src_color_view_ci, None) }.context(
                loc!(),
                "Failed to create NV12 video encode source image view.",
            )?;

        self.compute_target = if caps.nv12_supports_storage {
            let mut storage_usage =
                vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
            let y_ci = vk::ImageViewCreateInfo::default()
                .image(src_img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::PLANE_0,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .push_next(&mut storage_usage);
            // SAFETY: `src_img` was created with `MUTABLE_FORMAT | EXTENDED_USAGE | STORAGE`.
            let y_view = unsafe { ctx.device.create_image_view(&y_ci, None) }
                .context(loc!(), "Failed to create direct NV12 Y plane storage view.")?;
            let mut uv_storage_usage =
                vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
            let uv_ci = vk::ImageViewCreateInfo::default()
                .image(src_img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::PLANE_1,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .push_next(&mut uv_storage_usage);
            // SAFETY: `src_img` was created with `MUTABLE_FORMAT | EXTENDED_USAGE | STORAGE`.
            let uv_view = match unsafe { ctx.device.create_image_view(&uv_ci, None) } {
                Ok(v) => v,
                Err(err) => {
                    // SAFETY: destroys `y_view` before returning error.
                    unsafe { ctx.device.destroy_image_view(y_view, None) };
                    return Err(anyhow!(
                        "Failed to create direct NV12 UV plane storage view: {err}"
                    ));
                },
            };
            Nv12ComputeTarget::DirectViews { y_view, uv_view }
        } else {
            let y = create_storage_plane_image(
                ctx,
                vk::Format::R8_UNORM,
                self.coded_width,
                self.coded_height,
            )?;
            let uv = match create_storage_plane_image(
                ctx,
                vk::Format::R8G8_UNORM,
                self.coded_width / 2,
                self.coded_height / 2,
            ) {
                Ok(img) => img,
                Err(err) => {
                    y.destroy(&ctx.device);
                    return Err(err);
                },
            };
            Nv12ComputeTarget::CopyStaging { y, uv }
        };

        // Host-mapped bitstream output buffer (`VIDEO_ENCODE_DST_KHR`).
        let raw_bitstream_size = u64::from(self.coded_width)
            .saturating_mul(u64::from(self.coded_height))
            .saturating_mul(2)
            .clamp(
                MIN_BITSTREAM_BUFFER_BYTES,
                MAX_VIDEO_FRAME_PAYLOAD_BYTES as u64,
            );
        let aligned_bitstream_size = round_up_u64(
            raw_bitstream_size,
            caps.min_bitstream_buffer_size_alignment
                .max(caps.min_bitstream_buffer_offset_alignment)
                .max(4096),
        );
        let mut buf_profile_list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
        let buf_ci = vk::BufferCreateInfo::default()
            .size(aligned_bitstream_size)
            .usage(vk::BufferUsageFlags::VIDEO_ENCODE_DST_KHR)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut buf_profile_list);
        // SAFETY: `ctx.device` is live and `buf_profile_list` stays live.
        self.bitstream_buffer = unsafe { ctx.device.create_buffer(&buf_ci, None) }
            .context(loc!(), "Failed to create video bitstream output buffer.")?;
        // SAFETY: `bitstream_buffer` belongs to `ctx.device`.
        let buf_reqs = unsafe {
            ctx.device
                .get_buffer_memory_requirements(self.bitstream_buffer)
        };
        let host_mem_idx = find_memory_type_index(
            ctx.memory_types(),
            buf_reqs.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .context(
            loc!(),
            "No host-coherent memory type for bitstream output buffer.",
        )?;
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(buf_reqs.size)
            .memory_type_index(host_mem_idx);
        // SAFETY: `host_mem_idx` satisfies `buf_reqs.memory_type_bits`.
        self.bitstream_memory = unsafe { ctx.device.allocate_memory(&alloc_ci, None) }
            .context(loc!(), "Failed to allocate video bitstream memory.")?;
        // SAFETY: `bitstream_memory` satisfies `buf_reqs`.
        unsafe {
            ctx.device
                .bind_buffer_memory(self.bitstream_buffer, self.bitstream_memory, 0)
        }
        .context(loc!(), "Failed to bind video bitstream buffer memory.")?;
        // SAFETY: `bitstream_memory` is `HOST_VISIBLE | HOST_COHERENT` and unmapped.
        let mapped = unsafe {
            ctx.device.map_memory(
                self.bitstream_memory,
                0,
                aligned_bitstream_size,
                vk::MemoryMapFlags::empty(),
            )
        }
        .context(loc!(), "Failed to map video bitstream buffer.")?;
        if mapped.is_null() {
            bail!("Vulkan map_memory returned a null pointer for video bitstream buffer.");
        }
        self.bitstream_mapped = mapped.cast::<u8>();
        self.bitstream_size = aligned_bitstream_size as usize;

        // `VIDEO_ENCODE_FEEDBACK_KHR` query pool for exact `(offset, bytes_written, status)`.
        let mut feedback_ci = vk::QueryPoolVideoEncodeFeedbackCreateInfoKHR::default()
            .encode_feedback_flags(
                vk::VideoEncodeFeedbackFlagsKHR::BITSTREAM_BUFFER_OFFSET
                    | vk::VideoEncodeFeedbackFlagsKHR::BITSTREAM_BYTES_WRITTEN,
            );
        let mut qp_profile = *profile_info;
        feedback_ci.p_next = (&raw mut qp_profile).cast::<c_void>();
        let qp_ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::VIDEO_ENCODE_FEEDBACK_KHR)
            .query_count(1)
            .push_next(&mut feedback_ci);
        // SAFETY: `qp_ci`, `feedback_ci`, and `qp_profile` stay live across the call.
        self.query_pool = unsafe { ctx.device.create_query_pool(&qp_ci, None) }
            .context(loc!(), "Failed to create video encode feedback query pool.")?;

        // Descriptor pool & set for `bgra_to_nv12.spv`.
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(3)];
        let dp_ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: `ctx.device` is live.
        self.descriptor_pool = unsafe { ctx.device.create_descriptor_pool(&dp_ci, None) }
            .context(loc!(), "Failed to create bgra_to_nv12 descriptor pool.")?;
        let layouts = [bgra_to_nv12.descriptor_set_layout];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&layouts);
        // SAFETY: `descriptor_pool` has capacity for 1 set of 3 `STORAGE_IMAGE`s.
        self.descriptor_set = unsafe { ctx.device.allocate_descriptor_sets(&ds_alloc) }
            .context(loc!(), "Failed to allocate bgra_to_nv12 descriptor set.")?[0];

        // Command pools & command buffers (compute + video encode queues).
        let compute_pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(ctx.compute_queue_family);
        // SAFETY: `ctx.compute_queue_family` is a valid queue family on `ctx.device`.
        self.compute_cmd_pool = unsafe { ctx.device.create_command_pool(&compute_pool_ci, None) }
            .context(loc!(), "Failed to create video compute command pool.")?;
        let cb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.compute_cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `compute_cmd_pool` belongs to `ctx.device`.
        self.compute_cmd_buf = unsafe { ctx.device.allocate_command_buffers(&cb_alloc) }
            .context(loc!(), "Failed to allocate video compute command buffer.")?[0];

        let video_pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(video.video_queue_family);
        // SAFETY: `video.video_queue_family` is a valid queue family on `ctx.device`.
        self.video_cmd_pool = unsafe { ctx.device.create_command_pool(&video_pool_ci, None) }
            .context(loc!(), "Failed to create video encode command pool.")?;
        let vcb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.video_cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `video_cmd_pool` belongs to `ctx.device`.
        self.video_cmd_buf = unsafe { ctx.device.allocate_command_buffers(&vcb_alloc) }
            .context(loc!(), "Failed to allocate video encode command buffer.")?[0];

        // Vulkan 1.2 timeline semaphore for compute -> video queue handoff + host fence.
        let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_ci = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
        // SAFETY: Vulkan 1.2 `timeline_semaphore` feature is enabled on `ctx.device`.
        self.timeline_sem = unsafe { ctx.device.create_semaphore(&sem_ci, None) }
            .context(loc!(), "Failed to create video timeline semaphore.")?;

        let fence_ci = vk::FenceCreateInfo::default();
        // SAFETY: `ctx.device` is live.
        self.encode_fence = unsafe { ctx.device.create_fence(&fence_ci, None) }
            .context(loc!(), "Failed to create video encode fence.")?;

        Ok(())
    }

    /// Converts `params.src_rect` directly from Phase 1's VRAM shadow image
    /// (`shadow_r32ui_view`) to NV12 via `bgra_to_nv12.spv`, submits the
    /// hardware video encode command buffer synchronized via a Vulkan 1.2
    /// timeline semaphore, and returns `(encoded_bitstream, is_keyframe)`.
    pub(crate) fn encode_from_shadow(
        &mut self,
        ctx: &VulkanComputeContext,
        bgra_to_nv12: &BgraToNv12Pipeline,
        shadow_r32ui_view: vk::ImageView,
        params: VideoEncodeFrameParams,
    ) -> Result<(Vec<u8>, bool)> {
        let video = ctx
            .video_encode
            .as_ref()
            .context(loc!(), "Vulkan Video encode context unavailable.")?;
        let caps = video
            .caps_for(self.key.codec)
            .context(loc!(), "Codec capabilities unavailable.")?;

        let plan = self.dpb_state.plan_frame(params.force_keyframe);
        let rc_plan = RateControlPlan::compute(
            caps.rate_control_modes,
            params.target_bitrate_kbps,
            params.framerate_hz,
        );
        let update_rc =
            plan.needs_session_reset || rc_plan.should_reconfigure(self.last_rate_control.as_ref());

        // 1. Update `bgra_to_nv12.spv` descriptor set with this surface's VRAM shadow view.
        let (y_view, uv_view) = match &self.compute_target {
            Nv12ComputeTarget::DirectViews { y_view, uv_view } => (*y_view, *uv_view),
            Nv12ComputeTarget::CopyStaging { y, uv } => (y.view, uv.view),
        };
        let src_img_info = [vk::DescriptorImageInfo::default()
            .image_view(shadow_r32ui_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let y_img_info = [vk::DescriptorImageInfo::default()
            .image_view(y_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let uv_img_info = [vk::DescriptorImageInfo::default()
            .image_view(uv_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&src_img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&y_img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&uv_img_info),
        ];
        // SAFETY: `descriptor_set` is not in flight (previous frame waited on `encode_fence`)
        // and all image views belong to `ctx.device`.
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };

        let mut flags = 0u32;
        if self.key.color_space == VideoColorSpace::Bt709Full {
            flags |= BGRA_TO_NV12_FLAG_FULL_RANGE;
        }
        if params.downscale_2x {
            flags |= BGRA_TO_NV12_FLAG_DOWNSCALE_2X;
        }
        let push = BgraToNv12PushConstants {
            src_x: params.src_rect.x,
            src_y: params.src_rect.y,
            src_w: params.src_rect.width,
            src_h: params.src_rect.height,
            dst_w: self.key.encoded_width,
            dst_h: self.key.encoded_height,
            coded_w: self.coded_width,
            coded_h: self.coded_height,
            flags,
        };
        let cross_family = ctx.compute_queue_family != video.video_queue_family;

        // 2. Record & submit compute CB: `bgra_to_nv12.spv` (+ optional staging copy)
        //    + release barrier to `VIDEO_ENCODE_SRC_KHR`, signaling timeline semaphore.
        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `compute_cmd_buf` is idle and created from a resettable pool.
        unsafe {
            ctx.device
                .reset_command_buffer(self.compute_cmd_buf, vk::CommandBufferResetFlags::empty())
                .context(loc!(), "Failed to reset video compute command buffer.")?;
            ctx.device
                .begin_command_buffer(self.compute_cmd_buf, &begin_ci)
                .context(loc!(), "Failed to begin video compute command buffer.")?;
        }

        let color_subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        match &self.compute_target {
            Nv12ComputeTarget::DirectViews { .. } => {
                let to_general = [vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.src_nv12_image)
                    .subresource_range(color_subresource)];
                // SAFETY: `compute_cmd_buf` is recording.
                unsafe {
                    ctx.device.cmd_pipeline_barrier(
                        self.compute_cmd_buf,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_general,
                    );
                }
            },
            Nv12ComputeTarget::CopyStaging { y, uv } => {
                let to_general = [
                    vk::ImageMemoryBarrier::default()
                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(y.image)
                        .subresource_range(color_subresource),
                    vk::ImageMemoryBarrier::default()
                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(uv.image)
                        .subresource_range(color_subresource),
                ];
                // SAFETY: `compute_cmd_buf` is recording.
                unsafe {
                    ctx.device.cmd_pipeline_barrier(
                        self.compute_cmd_buf,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_general,
                    );
                }
            },
        }

        let groups_x = (self.coded_width / 2).div_ceil(16);
        let groups_y = (self.coded_height / 2).div_ceil(16);
        // SAFETY: `bgra_to_nv12.pipeline`, `descriptor_set`, and push constants match ABI.
        unsafe {
            ctx.device.cmd_bind_pipeline(
                self.compute_cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                bgra_to_nv12.pipeline,
            );
            ctx.device.cmd_bind_descriptor_sets(
                self.compute_cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                bgra_to_nv12.pipeline_layout,
                0,
                &[self.descriptor_set],
                &[],
            );
            ctx.device.cmd_push_constants(
                self.compute_cmd_buf,
                bgra_to_nv12.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            ctx.device
                .cmd_dispatch(self.compute_cmd_buf, groups_x, groups_y, 1);
        }

        let (src_stage, src_access, old_layout) = match &self.compute_target {
            Nv12ComputeTarget::DirectViews { .. } => (
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::ImageLayout::GENERAL,
            ),
            Nv12ComputeTarget::CopyStaging { y, uv } => {
                let prep_copy = [
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(y.image)
                        .subresource_range(color_subresource),
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(uv.image)
                        .subresource_range(color_subresource),
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(self.src_nv12_image)
                        .subresource_range(color_subresource),
                ];
                let copy_y = [vk::ImageCopy::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::PLANE_0,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .extent(vk::Extent3D {
                        width: self.coded_width,
                        height: self.coded_height,
                        depth: 1,
                    })];
                let copy_uv = [vk::ImageCopy::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::PLANE_1,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .extent(vk::Extent3D {
                        width: self.coded_width / 2,
                        height: self.coded_height / 2,
                        depth: 1,
                    })];
                // SAFETY: staging plane extents match `PLANE_0` and `PLANE_1` of `src_nv12_image`.
                unsafe {
                    ctx.device.cmd_pipeline_barrier(
                        self.compute_cmd_buf,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &prep_copy,
                    );
                    ctx.device.cmd_copy_image(
                        self.compute_cmd_buf,
                        y.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        self.src_nv12_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &copy_y,
                    );
                    ctx.device.cmd_copy_image(
                        self.compute_cmd_buf,
                        uv.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        self.src_nv12_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &copy_uv,
                    );
                }
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                )
            },
        };

        let (release_src_q, release_dst_q) = if cross_family {
            (ctx.compute_queue_family, video.video_queue_family)
        } else {
            (vk::QUEUE_FAMILY_IGNORED, vk::QUEUE_FAMILY_IGNORED)
        };
        let to_video_src = [vk::ImageMemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(if cross_family {
                vk::AccessFlags::empty()
            } else {
                vk::AccessFlags::MEMORY_READ
            })
            .old_layout(old_layout)
            .new_layout(vk::ImageLayout::VIDEO_ENCODE_SRC_KHR)
            .src_queue_family_index(release_src_q)
            .dst_queue_family_index(release_dst_q)
            .image(self.src_nv12_image)
            .subresource_range(color_subresource)];
        // SAFETY: `compute_cmd_buf` is recording; ends recording cleanly after barrier.
        unsafe {
            ctx.device.cmd_pipeline_barrier(
                self.compute_cmd_buf,
                src_stage,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_video_src,
            );
            ctx.device
                .end_command_buffer(self.compute_cmd_buf)
                .context(loc!(), "Failed to end video compute command buffer.")?;
        }

        self.timeline_val = self
            .timeline_val
            .checked_add(1)
            .expect("timeline semaphore counter overflow");
        let signal_val = self.timeline_val;
        let signal_vals = [signal_val];
        let mut timeline_submit =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_vals);
        let compute_cbs = [self.compute_cmd_buf];
        let signal_sems = [self.timeline_sem];
        let compute_submit = [vk::SubmitInfo::default()
            .command_buffers(&compute_cbs)
            .signal_semaphores(&signal_sems)
            .push_next(&mut timeline_submit)];
        // SAFETY: `compute_cmd_buf` is executable and `timeline_sem` is a live timeline semaphore.
        if let Err(err) = unsafe {
            ctx.device
                .queue_submit(ctx.compute_queue, &compute_submit, vk::Fence::null())
        } {
            if err == vk::Result::ERROR_DEVICE_LOST {
                self.poisoned = true;
            }
            return Err(anyhow!(
                "Failed to submit bgra_to_nv12 compute command buffer: {err}"
            ));
        }

        // 3. Record & submit video encode CB on `video.video_queue`, waiting on `timeline_sem`.
        // SAFETY: `video_cmd_buf` and `encode_fence` are idle.
        unsafe {
            ctx.device
                .reset_fences(&[self.encode_fence])
                .context(loc!(), "Failed to reset video encode fence.")?;
            ctx.device
                .reset_command_buffer(self.video_cmd_buf, vk::CommandBufferResetFlags::empty())
                .context(loc!(), "Failed to reset video encode command buffer.")?;
            ctx.device
                .begin_command_buffer(self.video_cmd_buf, &begin_ci)
                .context(loc!(), "Failed to begin video encode command buffer.")?;
        }

        let mut pre_barriers = Vec::with_capacity(2);
        if cross_family {
            pre_barriers.push(
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ)
                    .old_layout(old_layout)
                    .new_layout(vk::ImageLayout::VIDEO_ENCODE_SRC_KHR)
                    .src_queue_family_index(ctx.compute_queue_family)
                    .dst_queue_family_index(video.video_queue_family)
                    .image(self.src_nv12_image)
                    .subresource_range(color_subresource),
            );
        }
        if !self.dpb_initialized {
            pre_barriers.push(
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::VIDEO_ENCODE_DPB_KHR)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.dpb_image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 2,
                    }),
            );
        }
        if !pre_barriers.is_empty() {
            // SAFETY: `video_cmd_buf` is recording.
            unsafe {
                ctx.device.cmd_pipeline_barrier(
                    self.video_cmd_buf,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &pre_barriers,
                );
            }
        }

        // SAFETY: `query_pool` has 1 query and is not in flight.
        unsafe {
            ctx.device
                .cmd_reset_query_pool(self.video_cmd_buf, self.query_pool, 0, 1);
        }

        self.record_video_encode_commands(ctx, video, plan, rc_plan, update_rc);

        // SAFETY: `video_cmd_buf` is recording.
        unsafe {
            ctx.device
                .end_command_buffer(self.video_cmd_buf)
                .context(loc!(), "Failed to end video encode command buffer.")?;
        }

        let wait_vals = [signal_val];
        let mut video_timeline =
            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_vals);
        let wait_sems = [self.timeline_sem];
        let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let video_cbs = [self.video_cmd_buf];
        let video_submit = [vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&video_cbs)
            .push_next(&mut video_timeline)];
        // SAFETY: `video_cmd_buf` is executable, `timeline_sem` was signaled by compute,
        // and `encode_fence` is unsignaled.
        if let Err(err) = unsafe {
            ctx.device
                .queue_submit(video.video_queue, &video_submit, self.encode_fence)
        } {
            if err == vk::Result::ERROR_DEVICE_LOST {
                self.poisoned = true;
            }
            return Err(anyhow!(
                "Failed to submit Vulkan Video encode command buffer: {err}"
            ));
        }
        // SAFETY: `encode_fence` was submitted on `video.video_queue` above.
        if let Err(err) = unsafe {
            ctx.device
                .wait_for_fences(&[self.encode_fence], true, VIDEO_ENCODE_FENCE_TIMEOUT_NS)
        } {
            self.poisoned = true;
            return Err(anyhow!(
                "Timed out or failed waiting for Vulkan Video encode fence: {err}"
            ));
        }

        // 4. Read query feedback `(offset, bytes_written, status)` and copy bitstream.
        let mut query_results = [0u32; 3];
        // SAFETY: `query_pool` was created with `BITSTREAM_BUFFER_OFFSET |
        // BITSTREAM_BYTES_WRITTEN` (2 words) + `WITH_STATUS_KHR` (1 word) = 3 `u32`s.
        unsafe {
            ctx.device
                .get_query_pool_results(
                    self.query_pool,
                    0,
                    &mut query_results,
                    vk::QueryResultFlags::WAIT | vk::QueryResultFlags::WITH_STATUS_KHR,
                )
                .context(loc!(), "Failed to read Vulkan Video encode feedback query.")?;
        }
        let bitstream_offset = query_results[0] as usize;
        let bytes_written = query_results[1] as usize;
        let status = vk::QueryResultStatusKHR::from_raw(query_results[2] as i32);
        if status != vk::QueryResultStatusKHR::COMPLETE {
            self.dpb_state.reset();
            bail!(
                "Vulkan Video encode query reported non-complete status {} (offset={bitstream_offset}, bytes={bytes_written}).",
                status.as_raw()
            );
        }
        let end = bitstream_offset
            .checked_add(bytes_written)
            .context(loc!(), "Bitstream offset + bytes_written overflowed.")?;
        if end > self.bitstream_size {
            bail!(
                "Vulkan Video encode wrote out-of-bounds range {bitstream_offset}..{end} (buffer size {}).",
                self.bitstream_size
            );
        }

        // SAFETY: `encode_fence` signaled and `bitstream_memory` is `HOST_COHERENT`
        // and mapped for `self.bitstream_size` bytes (`end <= self.bitstream_size`).
        let raw_bitstream = unsafe {
            slice::from_raw_parts(self.bitstream_mapped.add(bitstream_offset), bytes_written)
        };
        let payload = assemble_encoded_frame(
            self.key.codec,
            plan.is_idr,
            &self.encoded_headers,
            raw_bitstream,
        )?;

        self.dpb_initialized = true;
        self.dpb_state.commit_frame(plan);
        if update_rc {
            self.last_rate_control = Some(rc_plan);
        }
        Ok((payload, plan.is_idr))
    }

    fn record_video_encode_commands(
        &self,
        ctx: &VulkanComputeContext,
        video: &crate::server::vulkan::context::VideoEncodeContext,
        plan: DpbFramePlan,
        rc_plan: RateControlPlan,
        update_rc: bool,
    ) {
        let coded_extent = vk::Extent2D {
            width: self.coded_width,
            height: self.coded_height,
        };
        let src_pic = vk::VideoPictureResourceInfoKHR::default()
            .coded_offset(vk::Offset2D { x: 0, y: 0 })
            .coded_extent(coded_extent)
            .base_array_layer(0)
            .image_view_binding(self.src_nv12_color_view);
        let setup_pic = vk::VideoPictureResourceInfoKHR::default()
            .coded_offset(vk::Offset2D { x: 0, y: 0 })
            .coded_extent(coded_extent)
            .base_array_layer(plan.setup_slot as u32)
            .image_view_binding(self.dpb_view);

        // Reference slots declared in `vkCmdBeginVideoCodingKHR`.
        let mut begin_slots = Vec::with_capacity(2);
        begin_slots.push(
            vk::VideoReferenceSlotInfoKHR::default()
                .slot_index(-1)
                .picture_resource(&setup_pic),
        );
        let ref_pic = plan.ref_slot.map(|slot| {
            vk::VideoPictureResourceInfoKHR::default()
                .coded_offset(vk::Offset2D { x: 0, y: 0 })
                .coded_extent(coded_extent)
                .base_array_layer(slot as u32)
                .image_view_binding(self.dpb_view)
        });
        if let (Some(slot), Some(pic)) = (plan.ref_slot, ref_pic.as_ref()) {
            begin_slots.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(slot as i32)
                    .picture_resource(pic),
            );
        }

        let begin_coding = vk::VideoBeginCodingInfoKHR::default()
            .video_session(self.video_session)
            .video_session_parameters(self.session_parameters)
            .reference_slots(&begin_slots);
        // SAFETY: `video_cmd_buf` is recording and all referenced structs stay live.
        unsafe {
            (video.video_queue_ext.fp().cmd_begin_video_coding_khr)(
                self.video_cmd_buf,
                &begin_coding,
            );
        }

        if plan.needs_session_reset || update_rc {
            let mut control_flags = vk::VideoCodingControlFlagsKHR::empty();
            if plan.needs_session_reset {
                control_flags |= vk::VideoCodingControlFlagsKHR::RESET;
            }
            if update_rc {
                control_flags |= vk::VideoCodingControlFlagsKHR::ENCODE_RATE_CONTROL;
            }

            let mut av1_rc_layer = VkVideoEncodeAV1RateControlLayerInfoKHR::default();
            let mut h264_rc_layer = vk::VideoEncodeH264RateControlLayerInfoKHR::default();
            let mut h265_rc_layer = vk::VideoEncodeH265RateControlLayerInfoKHR::default();

            let mut rc_layer = vk::VideoEncodeRateControlLayerInfoKHR::default()
                .average_bitrate(rc_plan.average_bitrate_bps)
                .max_bitrate(rc_plan.max_bitrate_bps)
                .frame_rate_numerator(rc_plan.frame_rate_numerator)
                .frame_rate_denominator(rc_plan.frame_rate_denominator);
            match self.key.codec {
                VideoCodec::Av1 => {
                    rc_layer.p_next = (&raw mut av1_rc_layer).cast::<c_void>();
                },
                VideoCodec::H264 => {
                    rc_layer.p_next = (&raw mut h264_rc_layer).cast::<c_void>();
                },
                VideoCodec::H265 => {
                    rc_layer.p_next = (&raw mut h265_rc_layer).cast::<c_void>();
                },
            }
            let rc_layers = [rc_layer];

            let mut av1_rc = VkVideoEncodeAV1RateControlInfoKHR {
                flags: VIDEO_ENCODE_AV1_RATE_CONTROL_REGULAR_GOP_BIT_KHR,
                gopFrameCount: LOW_DELAY_GOP_FRAME_COUNT,
                keyFramePeriod: LOW_DELAY_GOP_FRAME_COUNT,
                consecutiveBipredictiveFrameCount: 0,
                temporalLayerCount: 1,
                ..VkVideoEncodeAV1RateControlInfoKHR::default()
            };
            let mut h264_rc = vk::VideoEncodeH264RateControlInfoKHR::default()
                .flags(vk::VideoEncodeH264RateControlFlagsKHR::REGULAR_GOP)
                .gop_frame_count(LOW_DELAY_GOP_FRAME_COUNT)
                .idr_period(LOW_DELAY_GOP_FRAME_COUNT)
                .consecutive_b_frame_count(0)
                .temporal_layer_count(1);
            let mut h265_rc = vk::VideoEncodeH265RateControlInfoKHR::default()
                .flags(vk::VideoEncodeH265RateControlFlagsKHR::REGULAR_GOP)
                .gop_frame_count(LOW_DELAY_GOP_FRAME_COUNT)
                .idr_period(LOW_DELAY_GOP_FRAME_COUNT)
                .consecutive_b_frame_count(0)
                .sub_layer_count(1);

            let mut rc_info = vk::VideoEncodeRateControlInfoKHR::default()
                .rate_control_mode(rc_plan.mode)
                .layers(&rc_layers)
                .virtual_buffer_size_in_ms(rc_plan.virtual_buffer_size_ms)
                .initial_virtual_buffer_size_in_ms(rc_plan.initial_virtual_buffer_size_ms);
            match self.key.codec {
                VideoCodec::Av1 => {
                    rc_info.p_next = (&raw mut av1_rc).cast::<c_void>();
                },
                VideoCodec::H264 => {
                    rc_info.p_next = (&raw mut h264_rc).cast::<c_void>();
                },
                VideoCodec::H265 => {
                    rc_info.p_next = (&raw mut h265_rc).cast::<c_void>();
                },
            }

            let mut control_info = vk::VideoCodingControlInfoKHR::default().flags(control_flags);
            if update_rc {
                control_info.p_next = (&raw mut rc_info).cast::<c_void>();
            }
            // SAFETY: inside active video coding scope; `control_info` and chained
            // rate-control structs remain live for this call.
            unsafe {
                (video.video_queue_ext.fp().cmd_control_video_coding_khr)(
                    self.video_cmd_buf,
                    &control_info,
                );
            }
        }

        // SAFETY: `query_pool` was reset above and is outside any previous query.
        unsafe {
            ctx.device.cmd_begin_query(
                self.video_cmd_buf,
                self.query_pool,
                0,
                vk::QueryControlFlags::empty(),
            );
        }

        match self.key.codec {
            VideoCodec::Av1 => {
                self.record_encode_av1(video, plan, &src_pic, &setup_pic, ref_pic.as_ref());
            },
            VideoCodec::H264 => {
                self.record_encode_h264(video, plan, &src_pic, &setup_pic, ref_pic.as_ref());
            },
            VideoCodec::H265 => {
                self.record_encode_h265(video, plan, &src_pic, &setup_pic, ref_pic.as_ref());
            },
        }

        // SAFETY: ends the query begun immediately before `vkCmdEncodeVideoKHR`.
        unsafe {
            ctx.device
                .cmd_end_query(self.video_cmd_buf, self.query_pool, 0);
        }

        let end_coding = vk::VideoEndCodingInfoKHR::default();
        // SAFETY: matches `vkCmdBeginVideoCodingKHR` above.
        unsafe {
            (video.video_queue_ext.fp().cmd_end_video_coding_khr)(self.video_cmd_buf, &end_coding);
        }
    }

    fn record_encode_av1(
        &self,
        video: &crate::server::vulkan::context::VideoEncodeContext,
        plan: DpbFramePlan,
        src_pic: &vk::VideoPictureResourceInfoKHR<'_>,
        setup_pic: &vk::VideoPictureResourceInfoKHR<'_>,
        ref_pic: Option<&vk::VideoPictureResourceInfoKHR<'_>>,
    ) {
        let frame_type = if plan.is_idr {
            native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_KEY
        } else {
            native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_INTER
        };
        let mut tile_flags = native::StdVideoAV1TileInfoFlags::zero();
        tile_flags.set_uniform_tile_spacing_flag(1);
        let tile_info = native::StdVideoAV1TileInfo {
            flags: tile_flags,
            TileCols: 1,
            TileRows: 1,
            context_update_tile_id: 0,
            tile_size_bytes_minus_1: 0,
            reserved1: [0; 7],
            pMiColStarts: ptr::null(),
            pMiRowStarts: ptr::null(),
            pWidthInSbsMinus1: ptr::null(),
            pHeightInSbsMinus1: ptr::null(),
        };
        let quant = native::StdVideoAV1Quantization {
            flags: native::StdVideoAV1QuantizationFlags::zero(),
            base_q_idx: 128,
            DeltaQYDc: 0,
            DeltaQUDc: 0,
            DeltaQUAc: 0,
            DeltaQVDc: 0,
            DeltaQVAc: 0,
            qm_y: 0,
            qm_u: 0,
            qm_v: 0,
        };
        let loop_filter = native::StdVideoAV1LoopFilter {
            flags: native::StdVideoAV1LoopFilterFlags::zero(),
            loop_filter_level: [0; 4],
            loop_filter_sharpness: 0,
            update_ref_delta: 0,
            loop_filter_ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            update_mode_delta: 0,
            loop_filter_mode_deltas: [0; 2],
        };

        let mut pic_flags = StdVideoEncodeAV1PictureInfoFlags::SHOW_FRAME;
        if plan.is_idr {
            pic_flags |= StdVideoEncodeAV1PictureInfoFlags::ERROR_RESILIENT_MODE;
        }
        let (ref_order_hint, ref_frame_idx) = build_av1_ref_arrays(plan);
        let std_pic = StdVideoEncodeAV1PictureInfo {
            flags: StdVideoEncodeAV1PictureInfoFlags(pic_flags),
            frame_type,
            order_hint: plan.order_hint,
            primary_ref_frame: if plan.is_idr {
                STD_VIDEO_AV1_PRIMARY_REF_NONE
            } else {
                0
            },
            refresh_frame_flags: if plan.is_idr {
                0xFF
            } else {
                1u8 << (plan.setup_slot & 7)
            },
            render_width_minus_1: (self
                .key
                .encoded_width
                .saturating_sub(1)
                .min(u32::from(u16::MAX))) as u16,
            render_height_minus_1: (self
                .key
                .encoded_height
                .saturating_sub(1)
                .min(u32::from(u16::MAX))) as u16,
            interpolation_filter:
                native::StdVideoAV1InterpolationFilter_STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP,
            TxMode: native::StdVideoAV1TxMode_STD_VIDEO_AV1_TX_MODE_SELECT,
            ref_order_hint,
            ref_frame_idx,
            pTileInfo: &raw const tile_info,
            pQuantization: &raw const quant,
            pLoopFilter: &raw const loop_filter,
            ..StdVideoEncodeAV1PictureInfo::default()
        };

        let mut ref_name_slots = [-1i32; VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME_KHR];
        if let Some(ref_slot) = plan.ref_slot {
            ref_name_slots[0] = ref_slot as i32;
        }
        let av1_pic_info = VkVideoEncodeAV1PictureInfoKHR {
            predictionMode: if plan.is_idr {
                VideoEncodeAv1PredictionModeKhr::INTRA_ONLY
            } else {
                VideoEncodeAv1PredictionModeKhr::SINGLE_REFERENCE
            },
            rateControlGroup: if plan.is_idr {
                VideoEncodeAv1RateControlGroupKhr::INTRA
            } else {
                VideoEncodeAv1RateControlGroupKhr::PREDICTIVE
            },
            constantQIndex: 128,
            pStdPictureInfo: &raw const std_pic,
            referenceNameSlotIndices: ref_name_slots,
            primaryReferenceCdfOnly: vk::FALSE,
            generateObuExtensionHeader: vk::FALSE,
            ..VkVideoEncodeAV1PictureInfoKHR::default()
        };

        let setup_ref_info = StdVideoEncodeAV1ReferenceInfo {
            flags: StdVideoEncodeAV1ReferenceInfoFlags::default(),
            RefFrameId: plan.frame_num,
            frame_type,
            OrderHint: plan.order_hint,
            ..StdVideoEncodeAV1ReferenceInfo::default()
        };
        let setup_dpb_info = VkVideoEncodeAV1DpbSlotInfoKHR {
            pStdReferenceInfo: &raw const setup_ref_info,
            ..VkVideoEncodeAV1DpbSlotInfoKHR::default()
        };
        let mut setup_slot = vk::VideoReferenceSlotInfoKHR::default()
            .slot_index(plan.setup_slot as i32)
            .picture_resource(setup_pic);
        setup_slot.p_next = (&raw const setup_dpb_info).cast::<c_void>();

        let ref_std_info = StdVideoEncodeAV1ReferenceInfo {
            flags: StdVideoEncodeAV1ReferenceInfoFlags::default(),
            RefFrameId: plan.prev_frame_num,
            frame_type: if plan.prev_is_idr {
                native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_KEY
            } else {
                native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_INTER
            },
            OrderHint: plan.prev_order_hint,
            ..StdVideoEncodeAV1ReferenceInfo::default()
        };
        let ref_dpb_info = VkVideoEncodeAV1DpbSlotInfoKHR {
            pStdReferenceInfo: &raw const ref_std_info,
            ..VkVideoEncodeAV1DpbSlotInfoKHR::default()
        };
        let mut ref_slots = Vec::with_capacity(1);
        if let (Some(slot), Some(pic)) = (plan.ref_slot, ref_pic) {
            let mut rs = vk::VideoReferenceSlotInfoKHR::default()
                .slot_index(slot as i32)
                .picture_resource(pic);
            rs.p_next = (&raw const ref_dpb_info).cast::<c_void>();
            ref_slots.push(rs);
        }

        let mut encode_info = vk::VideoEncodeInfoKHR::default()
            .dst_buffer(self.bitstream_buffer)
            .dst_buffer_offset(0)
            .dst_buffer_range(self.bitstream_size as u64)
            .src_picture_resource(*src_pic)
            .setup_reference_slot(&setup_slot)
            .reference_slots(&ref_slots);
        encode_info.p_next = (&raw const av1_pic_info).cast::<c_void>();
        // SAFETY: active video coding scope with all chained AV1 encode structs live.
        unsafe {
            (video.video_encode_ext.fp().cmd_encode_video_khr)(self.video_cmd_buf, &encode_info);
        }
    }

    fn record_encode_h264(
        &self,
        video: &crate::server::vulkan::context::VideoEncodeContext,
        plan: DpbFramePlan,
        src_pic: &vk::VideoPictureResourceInfoKHR<'_>,
        setup_pic: &vk::VideoPictureResourceInfoKHR<'_>,
        ref_pic: Option<&vk::VideoPictureResourceInfoKHR<'_>>,
    ) {
        let mut pic_flags = native::StdVideoEncodeH264PictureInfoFlags::zero();
        pic_flags.set_is_reference(1);
        if plan.is_idr {
            pic_flags.set_IdrPicFlag(1);
        }
        let mut ref_lists = native::StdVideoEncodeH264ReferenceListsInfo {
            flags: native::StdVideoEncodeH264ReferenceListsInfoFlags::zero(),
            num_ref_idx_l0_active_minus1: 0,
            num_ref_idx_l1_active_minus1: 0,
            RefPicList0: [0xFF; 32],
            RefPicList1: [0xFF; 32],
            refList0ModOpCount: 0,
            refList1ModOpCount: 0,
            refPicMarkingOpCount: 0,
            reserved1: [0; 7],
            pRefList0ModOperations: ptr::null(),
            pRefList1ModOperations: ptr::null(),
            pRefPicMarkingOperations: ptr::null(),
        };
        if let Some(ref_slot) = plan.ref_slot {
            ref_lists.RefPicList0[0] = ref_slot as u8;
        }
        let std_pic = native::StdVideoEncodeH264PictureInfo {
            flags: pic_flags,
            seq_parameter_set_id: 0,
            pic_parameter_set_id: 0,
            idr_pic_id: plan.idr_pic_id,
            primary_pic_type: if plan.is_idr {
                native::StdVideoH264PictureType_STD_VIDEO_H264_PICTURE_TYPE_IDR
            } else {
                native::StdVideoH264PictureType_STD_VIDEO_H264_PICTURE_TYPE_P
            },
            frame_num: plan.frame_num,
            PicOrderCnt: plan.poc,
            temporal_id: 0,
            reserved1: [0; 3],
            pRefLists: if plan.is_idr {
                ptr::null()
            } else {
                &raw const ref_lists
            },
        };
        let slice_header = native::StdVideoEncodeH264SliceHeader {
            flags: native::StdVideoEncodeH264SliceHeaderFlags::zero(),
            first_mb_in_slice: 0,
            slice_type: if plan.is_idr {
                native::StdVideoH264SliceType_STD_VIDEO_H264_SLICE_TYPE_I
            } else {
                native::StdVideoH264SliceType_STD_VIDEO_H264_SLICE_TYPE_P
            },
            slice_alpha_c0_offset_div2: 0,
            slice_beta_offset_div2: 0,
            slice_qp_delta: 0,
            reserved1: 0,
            cabac_init_idc: native::StdVideoH264CabacInitIdc_STD_VIDEO_H264_CABAC_INIT_IDC_0,
            disable_deblocking_filter_idc:
                native::StdVideoH264DisableDeblockingFilterIdc_STD_VIDEO_H264_DISABLE_DEBLOCKING_FILTER_IDC_ENABLED,
            pWeightTable: ptr::null(),
        };
        let nalu_slices = [vk::VideoEncodeH264NaluSliceInfoKHR::default()
            .constant_qp(26)
            .std_slice_header(&slice_header)];
        let mut h264_pic = vk::VideoEncodeH264PictureInfoKHR::default()
            .nalu_slice_entries(&nalu_slices)
            .std_picture_info(&std_pic);

        let setup_ref_info = native::StdVideoEncodeH264ReferenceInfo {
            flags: native::StdVideoEncodeH264ReferenceInfoFlags::zero(),
            primary_pic_type: std_pic.primary_pic_type,
            FrameNum: plan.frame_num,
            PicOrderCnt: plan.poc,
            long_term_pic_num: 0,
            long_term_frame_idx: 0,
            temporal_id: 0,
        };
        let mut setup_dpb =
            vk::VideoEncodeH264DpbSlotInfoKHR::default().std_reference_info(&setup_ref_info);
        let setup_slot = vk::VideoReferenceSlotInfoKHR::default()
            .slot_index(plan.setup_slot as i32)
            .picture_resource(setup_pic)
            .push_next(&mut setup_dpb);

        let ref_std_info = native::StdVideoEncodeH264ReferenceInfo {
            flags: native::StdVideoEncodeH264ReferenceInfoFlags::zero(),
            primary_pic_type: if plan.prev_is_idr {
                native::StdVideoH264PictureType_STD_VIDEO_H264_PICTURE_TYPE_IDR
            } else {
                native::StdVideoH264PictureType_STD_VIDEO_H264_PICTURE_TYPE_P
            },
            FrameNum: plan.prev_frame_num,
            PicOrderCnt: plan.prev_poc,
            long_term_pic_num: 0,
            long_term_frame_idx: 0,
            temporal_id: 0,
        };
        let mut ref_dpb =
            vk::VideoEncodeH264DpbSlotInfoKHR::default().std_reference_info(&ref_std_info);
        let mut ref_slots = Vec::with_capacity(1);
        if let (Some(slot), Some(pic)) = (plan.ref_slot, ref_pic) {
            ref_slots.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(slot as i32)
                    .picture_resource(pic)
                    .push_next(&mut ref_dpb),
            );
        }

        let encode_info = vk::VideoEncodeInfoKHR::default()
            .dst_buffer(self.bitstream_buffer)
            .dst_buffer_offset(0)
            .dst_buffer_range(self.bitstream_size as u64)
            .src_picture_resource(*src_pic)
            .setup_reference_slot(&setup_slot)
            .reference_slots(&ref_slots)
            .push_next(&mut h264_pic);
        // SAFETY: active video coding scope with all chained H.264 encode structs live.
        unsafe {
            (video.video_encode_ext.fp().cmd_encode_video_khr)(self.video_cmd_buf, &encode_info);
        }
    }

    fn record_encode_h265(
        &self,
        video: &crate::server::vulkan::context::VideoEncodeContext,
        plan: DpbFramePlan,
        src_pic: &vk::VideoPictureResourceInfoKHR<'_>,
        setup_pic: &vk::VideoPictureResourceInfoKHR<'_>,
        ref_pic: Option<&vk::VideoPictureResourceInfoKHR<'_>>,
    ) {
        let mut pic_flags = native::StdVideoEncodeH265PictureInfoFlags::zero();
        pic_flags.set_is_reference(1);
        pic_flags.set_pic_output_flag(1);
        if plan.is_idr {
            pic_flags.set_IrapPicFlag(1);
        }
        let mut ref_lists = native::StdVideoEncodeH265ReferenceListsInfo {
            flags: native::StdVideoEncodeH265ReferenceListsInfoFlags::zero(),
            num_ref_idx_l0_active_minus1: 0,
            num_ref_idx_l1_active_minus1: 0,
            RefPicList0: [0xFF; 15],
            RefPicList1: [0xFF; 15],
            list_entry_l0: [0; 15],
            list_entry_l1: [0; 15],
        };
        if let Some(ref_slot) = plan.ref_slot {
            ref_lists.RefPicList0[0] = ref_slot as u8;
        }
        let short_term_ref_pic_set = build_h265_short_term_ref_pic_set(plan);
        let std_pic = native::StdVideoEncodeH265PictureInfo {
            flags: pic_flags,
            pic_type: if plan.is_idr {
                native::StdVideoH265PictureType_STD_VIDEO_H265_PICTURE_TYPE_IDR
            } else {
                native::StdVideoH265PictureType_STD_VIDEO_H265_PICTURE_TYPE_P
            },
            sps_video_parameter_set_id: 0,
            pps_seq_parameter_set_id: 0,
            pps_pic_parameter_set_id: 0,
            short_term_ref_pic_set_idx: 0,
            PicOrderCntVal: plan.poc,
            TemporalId: 0,
            reserved1: [0; 7],
            pRefLists: if plan.is_idr {
                ptr::null()
            } else {
                &raw const ref_lists
            },
            pShortTermRefPicSet: if plan.is_idr {
                ptr::null()
            } else {
                &raw const short_term_ref_pic_set
            },
            pLongTermRefPics: ptr::null(),
        };
        let mut slice_flags = native::StdVideoEncodeH265SliceSegmentHeaderFlags::zero();
        slice_flags.set_first_slice_segment_in_pic_flag(1);
        let slice_header = native::StdVideoEncodeH265SliceSegmentHeader {
            flags: slice_flags,
            slice_type: if plan.is_idr {
                native::StdVideoH265SliceType_STD_VIDEO_H265_SLICE_TYPE_I
            } else {
                native::StdVideoH265SliceType_STD_VIDEO_H265_SLICE_TYPE_P
            },
            slice_segment_address: 0,
            collocated_ref_idx: 0,
            MaxNumMergeCand: 5,
            slice_cb_qp_offset: 0,
            slice_cr_qp_offset: 0,
            slice_beta_offset_div2: 0,
            slice_tc_offset_div2: 0,
            slice_act_y_qp_offset: 0,
            slice_act_cb_qp_offset: 0,
            slice_act_cr_qp_offset: 0,
            slice_qp_delta: 0,
            reserved1: 0,
            pWeightTable: ptr::null(),
        };
        let nalu_slices = [vk::VideoEncodeH265NaluSliceSegmentInfoKHR::default()
            .constant_qp(26)
            .std_slice_segment_header(&slice_header)];
        let mut h265_pic = vk::VideoEncodeH265PictureInfoKHR::default()
            .nalu_slice_segment_entries(&nalu_slices)
            .std_picture_info(&std_pic);

        let setup_ref_info = native::StdVideoEncodeH265ReferenceInfo {
            flags: native::StdVideoEncodeH265ReferenceInfoFlags::zero(),
            pic_type: std_pic.pic_type,
            PicOrderCntVal: plan.poc,
            TemporalId: 0,
        };
        let mut setup_dpb =
            vk::VideoEncodeH265DpbSlotInfoKHR::default().std_reference_info(&setup_ref_info);
        let setup_slot = vk::VideoReferenceSlotInfoKHR::default()
            .slot_index(plan.setup_slot as i32)
            .picture_resource(setup_pic)
            .push_next(&mut setup_dpb);

        let ref_std_info = native::StdVideoEncodeH265ReferenceInfo {
            flags: native::StdVideoEncodeH265ReferenceInfoFlags::zero(),
            pic_type: if plan.prev_is_idr {
                native::StdVideoH265PictureType_STD_VIDEO_H265_PICTURE_TYPE_IDR
            } else {
                native::StdVideoH265PictureType_STD_VIDEO_H265_PICTURE_TYPE_P
            },
            PicOrderCntVal: plan.prev_poc,
            TemporalId: 0,
        };
        let mut ref_dpb =
            vk::VideoEncodeH265DpbSlotInfoKHR::default().std_reference_info(&ref_std_info);
        let mut ref_slots = Vec::with_capacity(1);
        if let (Some(slot), Some(pic)) = (plan.ref_slot, ref_pic) {
            ref_slots.push(
                vk::VideoReferenceSlotInfoKHR::default()
                    .slot_index(slot as i32)
                    .picture_resource(pic)
                    .push_next(&mut ref_dpb),
            );
        }

        let encode_info = vk::VideoEncodeInfoKHR::default()
            .dst_buffer(self.bitstream_buffer)
            .dst_buffer_offset(0)
            .dst_buffer_range(self.bitstream_size as u64)
            .src_picture_resource(*src_pic)
            .setup_reference_slot(&setup_slot)
            .reference_slots(&ref_slots)
            .push_next(&mut h265_pic);
        // SAFETY: active video coding scope with all chained H.265 encode structs live.
        unsafe {
            (video.video_encode_ext.fp().cmd_encode_video_khr)(self.video_cmd_buf, &encode_info);
        }
    }

    /// Destroys all Vulkan handles owned by this session in strict reverse
    /// dependency order before `ctx`'s `VkDevice` is destroyed.
    pub(crate) fn destroy(&mut self, ctx: &VulkanComputeContext) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        // SAFETY:
        // Operation: `device_wait_idle` followed by destruction of every
        // non-null Vulkan handle owned by `self` in reverse dependency order.
        // Contract: `ctx.device` is still live; `destroyed` flag prevents any
        // double-destruction if called both on error cleanup and teardown.
        unsafe {
            let _ = ctx.device.device_wait_idle();
            if self.encode_fence != vk::Fence::null() {
                ctx.device.destroy_fence(self.encode_fence, None);
            }
            if self.timeline_sem != vk::Semaphore::null() {
                ctx.device.destroy_semaphore(self.timeline_sem, None);
            }
            if self.video_cmd_pool != vk::CommandPool::null() {
                ctx.device.destroy_command_pool(self.video_cmd_pool, None);
            }
            if self.compute_cmd_pool != vk::CommandPool::null() {
                ctx.device.destroy_command_pool(self.compute_cmd_pool, None);
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                ctx.device
                    .destroy_descriptor_pool(self.descriptor_pool, None);
            }
            if self.query_pool != vk::QueryPool::null() {
                ctx.device.destroy_query_pool(self.query_pool, None);
            }
            if !self.bitstream_mapped.is_null() && self.bitstream_memory != vk::DeviceMemory::null()
            {
                ctx.device.unmap_memory(self.bitstream_memory);
                self.bitstream_mapped = ptr::null_mut();
            }
            if self.bitstream_buffer != vk::Buffer::null() {
                ctx.device.destroy_buffer(self.bitstream_buffer, None);
            }
            if self.bitstream_memory != vk::DeviceMemory::null() {
                ctx.device.free_memory(self.bitstream_memory, None);
            }
            match &self.compute_target {
                Nv12ComputeTarget::DirectViews { y_view, uv_view } => {
                    if *uv_view != vk::ImageView::null() {
                        ctx.device.destroy_image_view(*uv_view, None);
                    }
                    if *y_view != vk::ImageView::null() {
                        ctx.device.destroy_image_view(*y_view, None);
                    }
                },
                Nv12ComputeTarget::CopyStaging { y, uv } => {
                    uv.destroy(&ctx.device);
                    y.destroy(&ctx.device);
                },
            }
            if self.src_nv12_color_view != vk::ImageView::null() {
                ctx.device
                    .destroy_image_view(self.src_nv12_color_view, None);
            }
            if self.src_nv12_image != vk::Image::null() {
                ctx.device.destroy_image(self.src_nv12_image, None);
            }
            if self.src_nv12_memory != vk::DeviceMemory::null() {
                ctx.device.free_memory(self.src_nv12_memory, None);
            }
            if self.dpb_view != vk::ImageView::null() {
                ctx.device.destroy_image_view(self.dpb_view, None);
            }
            if self.dpb_image != vk::Image::null() {
                ctx.device.destroy_image(self.dpb_image, None);
            }
            if self.dpb_memory != vk::DeviceMemory::null() {
                ctx.device.free_memory(self.dpb_memory, None);
            }
            if let Some(video) = &ctx.video_encode {
                if self.session_parameters != vk::VideoSessionParametersKHR::null() {
                    (video
                        .video_queue_ext
                        .fp()
                        .destroy_video_session_parameters_khr)(
                        ctx.device.handle(),
                        self.session_parameters,
                        ptr::null(),
                    );
                }
                if self.video_session != vk::VideoSessionKHR::null() {
                    (video.video_queue_ext.fp().destroy_video_session_khr)(
                        ctx.device.handle(),
                        self.video_session,
                        ptr::null(),
                    );
                }
            }
            for mem in self.session_memories.drain(..) {
                ctx.device.free_memory(mem, None);
            }
        }
    }
}
