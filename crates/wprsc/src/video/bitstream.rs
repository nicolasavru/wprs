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

//! Pure-Rust, zero-panic AV1 OBU, H.264 Annex-B, and H.265 Annex-B header
//! parsers producing `ash::vk::native::StdVideo*` parameter/picture descriptors
//! and byte-exact tile/slice offset tables for `VK_KHR_video_decode_*`.

use std::ptr;

use ash::vk::native;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::VideoCodec;

/// Verified 128x128 8-bit 4:2:0 Main-profile single-IDR AV1 OBU used by
/// `VulkanVideoDecodeContext::try_new` startup decode self-testing (`SM2`).
pub const PROBE_IDR_128X128_AV1: &[u8] = &[
    0x12, 0x00, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x03, 0x37, 0xFF, 0xE2, 0x57, 0xC8, 0x02, 0x32, 0x18,
    0x10, 0x00, 0x8D, 0xA0, 0x81, 0xC7, 0x0C, 0x30, 0x40, 0x00, 0x80, 0x00, 0x92, 0xBF, 0x84, 0xC6,
    0xA0, 0x73, 0xFD, 0xC3, 0x62, 0x2B, 0x35, 0x80,
];

/// Verified 128x128 8-bit 4:2:0 Main-profile single-IDR H.264 Annex-B access
/// unit (SPS + PPS + IDR slice) used by startup decode self-testing (`SM2`).
pub const PROBE_IDR_128X128_H264: &[u8] = &[
    0x00, 0x00, 0x00, 0x01, 0x67, 0x4D, 0x40, 0x1E, 0xDA, 0x08, 0x11, 0xB0, 0x11, 0x00, 0x00, 0x03,
    0x00, 0x01, 0x00, 0x00, 0x03, 0x00, 0x3C, 0x0F, 0x16, 0x2E, 0xA0, 0x00, 0x00, 0x00, 0x01, 0x68,
    0xEF, 0x02, 0x92, 0xC8, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x3F, 0xFE, 0x7B, 0xEC, 0xAD, 0x00,
    0xB0, 0x01, 0x0E, 0x55, 0xEC, 0x9C, 0x05, 0x3D, 0x1C, 0xB3, 0x9E, 0x7D, 0x2F, 0x25, 0x02, 0xBD,
    0x78, 0x86, 0x86, 0xB0, 0x01, 0xDE, 0x17, 0x4D, 0xEF, 0xB3,
];

/// Verified 128x128 8-bit 4:2:0 Main-profile single-IDR H.265 Annex-B access
/// unit (VPS + SPS + PPS + IDR slice) used by startup decode self-testing (`SM2`).
pub const PROBE_IDR_128X128_H265: &[u8] = &[
    0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0C, 0x01, 0xFF, 0xFF, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00,
    0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x1E, 0xBA, 0x02, 0x40, 0x00, 0x00, 0x00, 0x01,
    0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03,
    0x00, 0x1E, 0xA0, 0x10, 0x20, 0x20, 0x59, 0x6E, 0xA4, 0x93, 0x2B, 0xC0, 0x5A, 0x02, 0x00, 0x00,
    0x03, 0x00, 0x02, 0x00, 0x00, 0x03, 0x00, 0x3C, 0x10, 0x00, 0x00, 0x00, 0x01, 0x44, 0x01, 0xC1,
    0x71, 0xA1, 0x12, 0x00, 0x00, 0x01, 0x28, 0x01, 0xAF, 0x1D, 0x80, 0xF7, 0xE1, 0x66, 0xF8, 0xC7,
    0xEC, 0xC0, 0x7A, 0x9D, 0x6B, 0xAF, 0xAC, 0xD6, 0x1B, 0x5E, 0x3C, 0x18, 0xF0,
];

const MAX_OBUS_PER_FRAME: usize = 256;
const MAX_TILES_PER_FRAME: usize = 64 * 64;
const MAX_NALUS_PER_FRAME: usize = 256;

/// Safe zero-initializer for bindgen `StdVideo*Flags` structs that omit `Default`.
pub(crate) trait ZeroBitfieldFlags: Sized {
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
    native::StdVideoAV1FilmGrainFlags => 4,
    native::StdVideoDecodeAV1PictureInfoFlags => 4,
    native::StdVideoDecodeAV1ReferenceInfoFlags => 4,
    native::StdVideoH265SpsFlags => 4,
    native::StdVideoH265PpsFlags => 4,
);

impl_zero_bitfield_flags_padded!(
    native::StdVideoH264SpsVuiFlags => (2, 0u16),
    native::StdVideoH264SpsFlags => (2, 0u16),
    native::StdVideoH264PpsFlags => (1, [0u8; 3]),
    native::StdVideoDecodeH264PictureInfoFlags => (1, [0u8; 3]),
    native::StdVideoDecodeH264ReferenceInfoFlags => (1, [0u8; 3]),
    native::StdVideoH265ProfileTierLevelFlags => (1, [0u8; 3]),
    native::StdVideoH265SpsVuiFlags => (3, 0u8),
    native::StdVideoH265VpsFlags => (1, [0u8; 3]),
    native::StdVideoH265ShortTermRefPicSetFlags => (1, [0u8; 3]),
    native::StdVideoDecodeH265PictureInfoFlags => (1, [0u8; 3]),
    native::StdVideoDecodeH265ReferenceInfoFlags => (1, [0u8; 3]),
);

/// Bounds-checked MSB-first bit reader for AV1 OBUs and H.264/H.265 RBSPs.
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    pub fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    #[inline]
    pub fn byte_pos(&self) -> usize {
        self.bit_pos / 8
    }

    #[inline]
    pub fn bits_remaining(&self) -> usize {
        self.data
            .len()
            .saturating_mul(8)
            .saturating_sub(self.bit_pos)
    }

    /// Returns `true` when RBSP syntax elements remain before the final
    /// `rbsp_stop_one_bit` (`1` followed only by `0` padding bits), per H.264
    /// §7.2 `more_rbsp_data()` (`V4`).
    pub fn more_rbsp_data(&self) -> bool {
        let total_bits = self.data.len().saturating_mul(8);
        if self.bit_pos >= total_bits {
            return false;
        }
        let Some(last_nz_byte) = self.data.iter().rposition(|&b| b != 0) else {
            return false;
        };
        let trailing_zeros = self.data[last_nz_byte].trailing_zeros() as usize;
        let stop_bit_pos = last_nz_byte * 8 + (7 - trailing_zeros);
        self.bit_pos < stop_bit_pos
    }

    #[inline]
    pub(crate) fn byte_align(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos = self.bit_pos.saturating_add(8 - rem);
        }
    }

    #[inline]
    pub(crate) fn read_bit(&mut self) -> Result<u8> {
        if self.bits_remaining() == 0 {
            bail!("Unexpected end of bitstream while reading bit.");
        }
        let byte = self.data[self.bit_pos >> 3];
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok((byte >> shift) & 1)
    }

    #[inline]
    pub(crate) fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_bit()? != 0)
    }

    pub(crate) fn read_bits(&mut self, n: u8) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            bail!("Cannot read {n} bits into u32.");
        }
        if self.bits_remaining() < usize::from(n) {
            bail!(
                "Unexpected end of bitstream reading {n} bits ({} remaining).",
                self.bits_remaining()
            );
        }
        let mut val = 0u32;
        for _ in 0..n {
            val = (val << 1) | u32::from(self.read_bit()?);
        }
        Ok(val)
    }

    pub(crate) fn skip_bits(&mut self, n: usize) -> Result<()> {
        if self.bits_remaining() < n {
            bail!(
                "Unexpected end of bitstream skipping {n} bits ({} remaining).",
                self.bits_remaining()
            );
        }
        self.bit_pos += n;
        Ok(())
    }

    /// AV1 `uvlc()` (spec §4.10.3).
    pub(crate) fn read_uvlc(&mut self) -> Result<u32> {
        let mut leading_zeros = 0u32;
        loop {
            if self.read_bool()? {
                break;
            }
            leading_zeros += 1;
            if leading_zeros >= 32 {
                return Ok(u32::MAX);
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let val = self.read_bits(leading_zeros as u8)?;
        Ok(val.saturating_add((1u32 << leading_zeros) - 1))
    }

    /// AV1 non-symmetric unsigned `ns(n)` (spec §4.10.7).
    pub(crate) fn read_ns(&mut self, n: u32) -> Result<u32> {
        if n <= 1 {
            return Ok(0);
        }
        let w = 32 - n.leading_zeros();
        let m = (1u32 << w) - n;
        let v = self.read_bits((w - 1) as u8)?;
        if v < m {
            return Ok(v);
        }
        let extra = self.read_bits(1)?;
        Ok((v << 1) - m + extra)
    }

    /// AV1 signed `su(n)` (spec §4.10.6).
    pub(crate) fn read_su(&mut self, n: u8) -> Result<i32> {
        if n == 0 || n > 32 {
            bail!("Invalid AV1 su({n}) width.");
        }
        let raw = self.read_bits(n)?;
        let sign_mask = 1u32 << (n - 1);
        if (raw & sign_mask) != 0 {
            Ok((raw as i32) - ((sign_mask << 1) as i32))
        } else {
            Ok(raw as i32)
        }
    }

    /// AV1 `decode_signed_subexp_with_ref` helper for global motion parameters.
    fn read_subexp(&mut self, num_syms: u32) -> Result<u32> {
        let mut i = 0u32;
        let mut mk = 0u32;
        const K: u32 = 3;
        loop {
            let b2 = if i > 0 { K + i - 1 } else { K };
            let a = 1u32 << b2;
            if num_syms <= mk.saturating_add(3 * a) {
                return Ok(self.read_ns(num_syms.saturating_sub(mk))? + mk);
            }
            if self.read_bool()? {
                i += 1;
                mk = mk.saturating_add(a);
            } else {
                return Ok(self.read_bits(b2 as u8)? + mk);
            }
        }
    }

    fn read_unsigned_subexp_with_ref(&mut self, mx: i32, r: i32) -> Result<i32> {
        let v = self.read_subexp(mx as u32)? as i32;
        if (r << 1) <= mx {
            Ok(inverse_recenter(r, v))
        } else {
            Ok(mx - 1 - inverse_recenter(mx - 1 - r, v))
        }
    }

    pub(crate) fn read_signed_subexp_with_ref(
        &mut self,
        low: i32,
        high: i32,
        r: i32,
    ) -> Result<i32> {
        let x = self.read_unsigned_subexp_with_ref(high - low, r - low)?;
        Ok(x + low)
    }

    /// H.264 / H.265 unsigned Exp-Golomb `ue(v)`.
    pub(crate) fn read_ue(&mut self) -> Result<u32> {
        let mut zeros = 0u8;
        while !self.read_bool()? {
            zeros += 1;
            if zeros >= 32 {
                bail!("Exp-Golomb ue(v) exceeded 31 leading zeros.");
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        let suffix = self.read_bits(zeros)?;
        Ok(((1u32 << zeros) - 1).saturating_add(suffix))
    }

    /// H.264 / H.265 signed Exp-Golomb `se(v)`.
    pub(crate) fn read_se(&mut self) -> Result<i32> {
        let code_num = self.read_ue()?;
        if code_num == 0 {
            Ok(0)
        } else if (code_num & 1) != 0 {
            Ok(((code_num + 1) >> 1) as i32)
        } else {
            Ok(-((code_num >> 1) as i32))
        }
    }
}

#[inline]
fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if (v & 1) != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

#[inline]
fn tile_log2(blk_size: u32, target: u32) -> u32 {
    let mut k = 0u32;
    while (blk_size << k) < target {
        k += 1;
        if k >= 16 {
            break;
        }
    }
    k
}

/// Reads an AV1 unsigned LEB128 integer (up to 8 bytes) starting at `offset`.
pub fn read_leb128(buf: &[u8], offset: usize) -> Result<(usize, usize)> {
    let mut value = 0u64;
    for i in 0..8 {
        let byte = *buf
            .get(offset + i)
            .context(loc!(), "Truncated AV1 OBU LEB128 size.")?;
        value |= u64::from(byte & 0x7F) << (i * 7);
        if (byte & 0x80) == 0 {
            let len = usize::try_from(value).context(loc!(), "AV1 LEB128 size overflow.")?;
            return Ok((len, i + 1));
        }
    }
    bail!("Malformed AV1 LEB128 exceeded 8 bytes.");
}

// ===========================================================================
// AV1 OBU Parser (`OBU_SEQUENCE_HEADER`, `OBU_FRAME_HEADER`, `OBU_FRAME`,
// `OBU_TILE_GROUP`)
// ===========================================================================

const OBU_SEQUENCE_HEADER: u8 = 1;
const OBU_TEMPORAL_DELIMITER: u8 = 2;
const OBU_FRAME_HEADER: u8 = 3;
const OBU_TILE_GROUP: u8 = 4;
const OBU_FRAME: u8 = 6;
const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;

const AV1_SELECT_SCREEN_CONTENT_TOOLS: u8 = 2;
const AV1_SELECT_INTEGER_MV: u8 = 2;
const AV1_PRIMARY_REF_NONE: u8 = 7;

/// Owned parsed AV1 sequence header capable of producing a valid
/// `native::StdVideoAV1SequenceHeader` borrowing from `self`.
#[derive(Clone)]
pub struct ParsedAv1SeqHeader {
    pub(crate) raw_bytes: Vec<u8>,
    pub(crate) seq_flags: native::StdVideoAV1SequenceHeaderFlags,
    pub(crate) seq_profile: native::StdVideoAV1Profile,
    pub(crate) frame_width_bits_minus_1: u8,
    pub(crate) frame_height_bits_minus_1: u8,
    pub(crate) max_frame_width_minus_1: u16,
    pub(crate) max_frame_height_minus_1: u16,
    pub(crate) delta_frame_id_length_minus_2: u8,
    pub(crate) additional_frame_id_length_minus_1: u8,
    pub(crate) order_hint_bits_minus_1: u8,
    pub(crate) seq_force_integer_mv: u8,
    pub(crate) seq_force_screen_content_tools: u8,
    pub(crate) color_config: native::StdVideoAV1ColorConfig,
    pub(crate) timing_info: native::StdVideoAV1TimingInfo,
    pub(crate) timing_info_present: bool,
    pub(crate) decoder_model_info_present: bool,
    pub(crate) buffer_removal_time_length_minus_1: u8,
    pub(crate) frame_presentation_time_length_minus_1: u8,
    pub(crate) operating_points_cnt_minus_1: u8,
    pub(crate) decoder_model_present_for_op: [bool; 32],
    pub(crate) enable_order_hint: bool,
    pub(crate) enable_superres: bool,
    pub(crate) enable_cdef: bool,
    pub(crate) enable_restoration: bool,
    pub(crate) enable_warped_motion: bool,
    pub(crate) enable_ref_frame_mvs: bool,
    pub(crate) use_128x128_superblock: bool,
    pub(crate) frame_id_numbers_present: bool,
    pub(crate) reduced_still_picture_header: bool,
    pub(crate) film_grain_params_present: bool,
    pub(crate) num_planes: u8,
}

impl ParsedAv1SeqHeader {
    /// Builds `native::StdVideoAV1SequenceHeader` borrowing `color_config` and
    /// `timing_info` from `self`.
    pub(crate) fn as_std_sequence_header(&self) -> native::StdVideoAV1SequenceHeader {
        native::StdVideoAV1SequenceHeader {
            flags: self.seq_flags,
            seq_profile: self.seq_profile,
            frame_width_bits_minus_1: self.frame_width_bits_minus_1,
            frame_height_bits_minus_1: self.frame_height_bits_minus_1,
            max_frame_width_minus_1: self.max_frame_width_minus_1,
            max_frame_height_minus_1: self.max_frame_height_minus_1,
            delta_frame_id_length_minus_2: self.delta_frame_id_length_minus_2,
            additional_frame_id_length_minus_1: self.additional_frame_id_length_minus_1,
            order_hint_bits_minus_1: self.order_hint_bits_minus_1,
            seq_force_integer_mv: self.seq_force_integer_mv,
            seq_force_screen_content_tools: self.seq_force_screen_content_tools,
            reserved1: [0; 5],
            pColorConfig: ptr::from_ref(&self.color_config),
            pTimingInfo: if self.timing_info_present {
                ptr::from_ref(&self.timing_info)
            } else {
                ptr::null()
            },
        }
    }

    #[inline]
    pub(crate) fn order_hint_bits(&self) -> u8 {
        if self.enable_order_hint {
            self.order_hint_bits_minus_1 + 1
        } else {
            0
        }
    }

    #[inline]
    pub fn max_width(&self) -> u32 {
        u32::from(self.max_frame_width_minus_1) + 1
    }

    #[inline]
    pub fn max_height(&self) -> u32 {
        u32::from(self.max_frame_height_minus_1) + 1
    }
}

/// Persistent AV1 virtual reference-slot metadata needed while parsing
/// subsequent inter-frame headers (spec §7.20).
#[derive(Clone, Debug)]
pub struct Av1RefSlotMeta {
    pub valid: bool,
    pub order_hint: u8,
    pub width: u32,
    pub height: u32,
    pub loop_filter_ref_deltas: [i8; 8],
    pub loop_filter_mode_deltas: [i8; 2],
    pub segmentation: native::StdVideoAV1Segmentation,
    pub gm_params: [[i32; 6]; 8],
}

impl Default for Av1RefSlotMeta {
    fn default() -> Self {
        Self {
            valid: false,
            order_hint: 0,
            width: 0,
            height: 0,
            loop_filter_ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            loop_filter_mode_deltas: [0; 2],
            segmentation: native::StdVideoAV1Segmentation {
                FeatureEnabled: [0; 8],
                FeatureData: [[0; 8]; 8],
            },
            gm_params: default_av1_gm_params(),
        }
    }
}

#[inline]
fn default_av1_gm_params() -> [[i32; 6]; 8] {
    let mut p = [[0i32; 6]; 8];
    for row in &mut p {
        row[2] = 1 << 16;
        row[5] = 1 << 16;
    }
    p
}

/// 8-slot AV1 logical reference-frame state tracked across frames.
#[derive(Clone, Default)]
pub struct Av1ParseContext {
    pub seq_header: Option<ParsedAv1SeqHeader>,
    pub ref_slots: [Av1RefSlotMeta; 8],
}

impl Av1ParseContext {
    pub fn reset(&mut self) {
        self.seq_header = None;
        self.ref_slots = std::array::from_fn(|_| Av1RefSlotMeta::default());
    }

    pub fn commit_frame(&mut self, frame: &ParsedAv1Frame) {
        if let Some(seq) = &frame.new_seq_header {
            self.seq_header = Some(seq.clone());
        }
        if frame.refresh_frame_flags == 0 {
            return;
        }
        let snapshot = Av1RefSlotMeta {
            valid: true,
            order_hint: frame.order_hint,
            width: frame.frame_width,
            height: frame.frame_height,
            loop_filter_ref_deltas: frame.loop_filter.loop_filter_ref_deltas,
            loop_filter_mode_deltas: frame.loop_filter.loop_filter_mode_deltas,
            segmentation: frame.segmentation,
            gm_params: frame.global_motion.gm_params,
        };
        for (slot, dst) in self.ref_slots.iter_mut().enumerate() {
            if (frame.refresh_frame_flags & (1u8 << slot)) != 0 {
                *dst = snapshot.clone();
            }
        }
    }
}

/// Owned parsed AV1 frame ready for `vkCmdDecodeVideoKHR`.
pub struct ParsedAv1Frame {
    pub new_seq_header: Option<ParsedAv1SeqHeader>,
    pub frame_header_offset: u32,
    pub frame_width: u32,
    pub frame_height: u32,
    pub flags: native::StdVideoDecodeAV1PictureInfoFlags,
    pub frame_type: native::StdVideoAV1FrameType,
    pub is_keyframe: bool,
    pub current_frame_id: u32,
    pub order_hint: u8,
    pub primary_ref_frame: u8,
    pub refresh_frame_flags: u8,
    pub interpolation_filter: native::StdVideoAV1InterpolationFilter,
    pub tx_mode: native::StdVideoAV1TxMode,
    pub delta_q_res: u8,
    pub delta_lf_res: u8,
    pub skip_mode_frame: [u8; 2],
    pub coded_denom: u8,
    pub ref_frame_sign_bias: u8,
    pub ref_order_hint: [u8; 8],
    pub ref_frame_idx: [u8; 7],
    pub expected_frame_id: [u32; 8],
    pub tile_flags: native::StdVideoAV1TileInfoFlags,
    pub tile_cols: u8,
    pub tile_rows: u8,
    pub context_update_tile_id: u16,
    pub tile_size_bytes_minus_1: u8,
    pub mi_col_starts: Vec<u16>,
    pub mi_row_starts: Vec<u16>,
    pub width_in_sbs_minus_1: Vec<u16>,
    pub height_in_sbs_minus_1: Vec<u16>,
    pub quantization: native::StdVideoAV1Quantization,
    pub segmentation: native::StdVideoAV1Segmentation,
    pub loop_filter: native::StdVideoAV1LoopFilter,
    pub cdef: native::StdVideoAV1CDEF,
    pub loop_restoration: native::StdVideoAV1LoopRestoration,
    pub global_motion: native::StdVideoAV1GlobalMotion,
    pub film_grain: native::StdVideoAV1FilmGrain,
    pub tile_offsets: Vec<u32>,
    pub tile_sizes: Vec<u32>,
    pub disable_frame_end_update_cdf: bool,
    pub segmentation_enabled: bool,
}

impl ParsedAv1Frame {
    pub(crate) fn build_std_tile_info(&self) -> native::StdVideoAV1TileInfo {
        native::StdVideoAV1TileInfo {
            flags: self.tile_flags,
            TileCols: self.tile_cols,
            TileRows: self.tile_rows,
            context_update_tile_id: self.context_update_tile_id,
            tile_size_bytes_minus_1: self.tile_size_bytes_minus_1,
            reserved1: [0; 7],
            pMiColStarts: self.mi_col_starts.as_ptr(),
            pMiRowStarts: self.mi_row_starts.as_ptr(),
            pWidthInSbsMinus1: self.width_in_sbs_minus_1.as_ptr(),
            pHeightInSbsMinus1: self.height_in_sbs_minus_1.as_ptr(),
        }
    }

    /// Builds `native::StdVideoDecodeAV1PictureInfo` borrowing `tile_info` and
    /// sub-structs from `self`.
    pub(crate) fn build_std_picture_info(
        &self,
        tile_info: &native::StdVideoAV1TileInfo,
    ) -> native::StdVideoDecodeAV1PictureInfo {
        native::StdVideoDecodeAV1PictureInfo {
            flags: self.flags,
            frame_type: self.frame_type,
            current_frame_id: self.current_frame_id,
            OrderHint: self.order_hint,
            primary_ref_frame: self.primary_ref_frame,
            refresh_frame_flags: self.refresh_frame_flags,
            reserved1: 0,
            interpolation_filter: self.interpolation_filter,
            TxMode: self.tx_mode,
            delta_q_res: self.delta_q_res,
            delta_lf_res: self.delta_lf_res,
            SkipModeFrame: self.skip_mode_frame,
            coded_denom: self.coded_denom,
            reserved2: [0; 3],
            OrderHints: self.ref_order_hint,
            expectedFrameId: self.expected_frame_id,
            pTileInfo: ptr::from_ref(tile_info),
            pQuantization: ptr::from_ref(&self.quantization),
            pSegmentation: ptr::from_ref(&self.segmentation),
            pLoopFilter: ptr::from_ref(&self.loop_filter),
            pCDEF: ptr::from_ref(&self.cdef),
            pLoopRestoration: ptr::from_ref(&self.loop_restoration),
            pGlobalMotion: ptr::from_ref(&self.global_motion),
            pFilmGrain: ptr::from_ref(&self.film_grain),
        }
    }
}

fn parse_av1_sequence_header(obu_payload: &[u8]) -> Result<ParsedAv1SeqHeader> {
    let mut br = BitReader::new(obu_payload);
    let seq_profile_raw = br.read_bits(3)?;
    let still_picture = br.read_bool()?;
    let reduced_still_picture_header = br.read_bool()?;

    let mut timing_info = native::StdVideoAV1TimingInfo {
        flags: native::StdVideoAV1TimingInfoFlags::zero(),
        num_units_in_display_tick: 0,
        time_scale: 0,
        num_ticks_per_picture_minus_1: 0,
    };
    let mut timing_info_present = false;
    let mut decoder_model_info_present = false;
    let mut buffer_delay_length_minus_1 = 0u8;
    let mut buffer_removal_time_length_minus_1 = 0u8;
    let mut frame_presentation_time_length_minus_1 = 0u8;
    let mut initial_display_delay_present = false;
    let mut operating_points_cnt_minus_1 = 0u8;
    let mut decoder_model_present_for_op = [false; 32];

    if reduced_still_picture_header {
        let _seq_level_idx_0 = br.read_bits(5)?;
    } else {
        timing_info_present = br.read_bool()?;
        if timing_info_present {
            timing_info.num_units_in_display_tick = br.read_bits(32)?;
            timing_info.time_scale = br.read_bits(32)?;
            let equal_picture_interval = br.read_bool()?;
            timing_info
                .flags
                .set_equal_picture_interval(u32::from(equal_picture_interval));
            if equal_picture_interval {
                timing_info.num_ticks_per_picture_minus_1 = br.read_uvlc()?;
            }
            decoder_model_info_present = br.read_bool()?;
            if decoder_model_info_present {
                buffer_delay_length_minus_1 = br.read_bits(5)? as u8;
                let _num_units_in_decoding_tick = br.read_bits(32)?;
                buffer_removal_time_length_minus_1 = br.read_bits(5)? as u8;
                frame_presentation_time_length_minus_1 = br.read_bits(5)? as u8;
            }
        }
        initial_display_delay_present = br.read_bool()?;
        operating_points_cnt_minus_1 = br.read_bits(5)? as u8;
        for present_slot in decoder_model_present_for_op
            .iter_mut()
            .take(usize::from(operating_points_cnt_minus_1) + 1)
        {
            let _idc = br.read_bits(12)?;
            let seq_level_idx = br.read_bits(5)?;
            if seq_level_idx > 7 {
                let _seq_tier = br.read_bits(1)?;
            }
            if decoder_model_info_present {
                let present = br.read_bool()?;
                *present_slot = present;
                if present {
                    let n = usize::from(buffer_delay_length_minus_1) + 1;
                    br.skip_bits(n * 2 + 1)?;
                }
            }
            if initial_display_delay_present && br.read_bool()? {
                let _initial_display_delay_minus_1 = br.read_bits(4)?;
            }
        }
    }

    let frame_width_bits_minus_1 = br.read_bits(4)? as u8;
    let frame_height_bits_minus_1 = br.read_bits(4)? as u8;
    let max_frame_width_minus_1 = br.read_bits(frame_width_bits_minus_1 + 1)? as u16;
    let max_frame_height_minus_1 = br.read_bits(frame_height_bits_minus_1 + 1)? as u16;

    let mut frame_id_numbers_present = false;
    let mut delta_frame_id_length_minus_2 = 0u8;
    let mut additional_frame_id_length_minus_1 = 0u8;
    if !reduced_still_picture_header {
        frame_id_numbers_present = br.read_bool()?;
    }
    if frame_id_numbers_present {
        delta_frame_id_length_minus_2 = br.read_bits(4)? as u8;
        additional_frame_id_length_minus_1 = br.read_bits(3)? as u8;
    }

    let use_128x128_superblock = br.read_bool()?;
    let enable_filter_intra = br.read_bool()?;
    let enable_intra_edge_filter = br.read_bool()?;

    let mut enable_interintra_compound = false;
    let mut enable_masked_compound = false;
    let mut enable_warped_motion = false;
    let mut enable_dual_filter = false;
    let mut enable_order_hint = false;
    let mut enable_jnt_comp = false;
    let mut enable_ref_frame_mvs = false;
    let mut seq_force_screen_content_tools = AV1_SELECT_SCREEN_CONTENT_TOOLS;
    let mut seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
    let mut order_hint_bits_minus_1 = 0u8;

    if !reduced_still_picture_header {
        enable_interintra_compound = br.read_bool()?;
        enable_masked_compound = br.read_bool()?;
        enable_warped_motion = br.read_bool()?;
        enable_dual_filter = br.read_bool()?;
        enable_order_hint = br.read_bool()?;
        if enable_order_hint {
            enable_jnt_comp = br.read_bool()?;
            enable_ref_frame_mvs = br.read_bool()?;
        }
        let seq_choose_screen_content_tools = br.read_bool()?;
        seq_force_screen_content_tools = if seq_choose_screen_content_tools {
            AV1_SELECT_SCREEN_CONTENT_TOOLS
        } else {
            br.read_bit()?
        };
        if seq_force_screen_content_tools > 0 {
            let seq_choose_integer_mv = br.read_bool()?;
            if !seq_choose_integer_mv {
                seq_force_integer_mv = br.read_bit()?;
            }
        } else {
            seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
        }
        if enable_order_hint {
            order_hint_bits_minus_1 = br.read_bits(3)? as u8;
        }
    }

    let enable_superres = br.read_bool()?;
    let enable_cdef = br.read_bool()?;
    let enable_restoration = br.read_bool()?;

    // Color config (spec §5.5.2).
    let high_bitdepth = br.read_bool()?;
    let bit_depth = if seq_profile_raw == 2 && high_bitdepth {
        if br.read_bool()? { 12 } else { 10 }
    } else if high_bitdepth {
        10
    } else {
        8
    };
    let mono_chrome = if seq_profile_raw == 1 {
        false
    } else {
        br.read_bool()?
    };
    let num_planes = if mono_chrome { 1 } else { 3 };
    let color_description_present_flag = br.read_bool()?;
    let (color_primaries, transfer_characteristics, matrix_coefficients) =
        if color_description_present_flag {
            (br.read_bits(8)?, br.read_bits(8)?, br.read_bits(8)?)
        } else {
            (2, 2, 2) // UNSPECIFIED
        };
    let (color_range, subsampling_x, subsampling_y, chroma_sample_position) = if mono_chrome {
        (br.read_bool()?, 1u8, 1u8, 0u32)
    } else if color_primaries == 1 && transfer_characteristics == 13 && matrix_coefficients == 0 {
        (true, 0u8, 0u8, 0u32)
    } else {
        let cr = br.read_bool()?;
        let (sx, sy) = match seq_profile_raw {
            0 => (1u8, 1u8),
            1 => (0u8, 0u8),
            _ if bit_depth == 12 => {
                let sx = br.read_bit()?;
                let sy = if sx != 0 { br.read_bit()? } else { 0 };
                (sx, sy)
            },
            _ => (1u8, 0u8),
        };
        let csp = if sx != 0 && sy != 0 {
            br.read_bits(2)?
        } else {
            0
        };
        (cr, sx, sy, csp)
    };
    let separate_uv_delta_q = if mono_chrome { false } else { br.read_bool()? };
    let film_grain_params_present = br.read_bool()?;

    let mut cc_flags = native::StdVideoAV1ColorConfigFlags::zero();
    cc_flags.set_mono_chrome(u32::from(mono_chrome));
    cc_flags.set_color_range(u32::from(color_range));
    cc_flags.set_separate_uv_delta_q(u32::from(separate_uv_delta_q));
    cc_flags.set_color_description_present_flag(u32::from(color_description_present_flag));
    let color_config = native::StdVideoAV1ColorConfig {
        flags: cc_flags,
        BitDepth: bit_depth,
        subsampling_x,
        subsampling_y,
        reserved1: 0,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        chroma_sample_position,
    };

    let mut seq_flags = native::StdVideoAV1SequenceHeaderFlags::zero();
    seq_flags.set_still_picture(u32::from(still_picture));
    seq_flags.set_reduced_still_picture_header(u32::from(reduced_still_picture_header));
    seq_flags.set_use_128x128_superblock(u32::from(use_128x128_superblock));
    seq_flags.set_enable_filter_intra(u32::from(enable_filter_intra));
    seq_flags.set_enable_intra_edge_filter(u32::from(enable_intra_edge_filter));
    seq_flags.set_enable_interintra_compound(u32::from(enable_interintra_compound));
    seq_flags.set_enable_masked_compound(u32::from(enable_masked_compound));
    seq_flags.set_enable_warped_motion(u32::from(enable_warped_motion));
    seq_flags.set_enable_dual_filter(u32::from(enable_dual_filter));
    seq_flags.set_enable_order_hint(u32::from(enable_order_hint));
    seq_flags.set_enable_jnt_comp(u32::from(enable_jnt_comp));
    seq_flags.set_enable_ref_frame_mvs(u32::from(enable_ref_frame_mvs));
    seq_flags.set_frame_id_numbers_present_flag(u32::from(frame_id_numbers_present));
    seq_flags.set_enable_superres(u32::from(enable_superres));
    seq_flags.set_enable_cdef(u32::from(enable_cdef));
    seq_flags.set_enable_restoration(u32::from(enable_restoration));
    seq_flags.set_film_grain_params_present(u32::from(film_grain_params_present));
    seq_flags.set_timing_info_present_flag(u32::from(timing_info_present));
    seq_flags.set_initial_display_delay_present_flag(u32::from(initial_display_delay_present));

    Ok(ParsedAv1SeqHeader {
        raw_bytes: obu_payload.to_vec(),
        seq_flags,
        seq_profile: seq_profile_raw,
        frame_width_bits_minus_1,
        frame_height_bits_minus_1,
        max_frame_width_minus_1,
        max_frame_height_minus_1,
        delta_frame_id_length_minus_2,
        additional_frame_id_length_minus_1,
        order_hint_bits_minus_1,
        seq_force_integer_mv,
        seq_force_screen_content_tools,
        color_config,
        timing_info,
        timing_info_present,
        decoder_model_info_present,
        buffer_removal_time_length_minus_1,
        frame_presentation_time_length_minus_1,
        operating_points_cnt_minus_1,
        decoder_model_present_for_op,
        enable_order_hint,
        enable_superres,
        enable_cdef,
        enable_restoration,
        enable_warped_motion,
        enable_ref_frame_mvs,
        use_128x128_superblock,
        frame_id_numbers_present,
        reduced_still_picture_header,
        film_grain_params_present,
        num_planes,
    })
}

fn read_av1_delta_q(br: &mut BitReader<'_>) -> Result<i8> {
    if br.read_bool()? {
        Ok(br.read_su(7)? as i8)
    } else {
        Ok(0)
    }
}

fn av1_get_relative_dist(a: u8, b: u8, enable_order_hint: bool, order_hint_bits: u8) -> i32 {
    if !enable_order_hint || order_hint_bits == 0 {
        return 0;
    }
    let mut diff = i32::from(a) - i32::from(b);
    let m = 1i32 << (order_hint_bits - 1);
    diff = (diff & (m - 1)) - (diff & m);
    diff
}

/// Derives all 7 AV1 inter reference slot indices (`LAST..=ALTREF`) from
/// `last_frame_idx` and `gold_frame_idx` per AV1 §7.8 `set_frame_refs()` (`V5`).
pub fn av1_set_frame_refs(
    order_hint: u8,
    order_hint_bits: u8,
    ref_order_hint: &[u8; 8],
    last_idx: u8,
    gold_idx: u8,
) -> [u8; 7] {
    const UNSET: u8 = u8::MAX;
    let last_idx = last_idx & 7;
    let gold_idx = gold_idx & 7;
    let mut ref_frame_idx = [UNSET; 7];
    ref_frame_idx[0] = last_idx; // LAST_FRAME
    ref_frame_idx[3] = gold_idx; // GOLDEN_FRAME

    let mut used = [false; 8];
    used[usize::from(last_idx)] = true;
    used[usize::from(gold_idx)] = true;

    let cur_frame_hint = if order_hint_bits > 0 {
        1i32 << (order_hint_bits - 1)
    } else {
        0
    };
    let mut shifted = [0i32; 8];
    for i in 0..8 {
        shifted[i] = cur_frame_hint
            + av1_get_relative_dist(
                ref_order_hint[i],
                order_hint,
                order_hint_bits > 0,
                order_hint_bits,
            );
    }

    let find_latest_backward = |used: &[bool; 8]| -> Option<u8> {
        let mut best: Option<(u8, i32)> = None;
        for (i, &hint) in shifted.iter().enumerate() {
            if !used[i] && hint >= cur_frame_hint && best.is_none_or(|(_, bh)| hint >= bh) {
                best = Some((i as u8, hint));
            }
        }
        best.map(|(idx, _)| idx)
    };
    let find_earliest_backward = |used: &[bool; 8]| -> Option<u8> {
        let mut best: Option<(u8, i32)> = None;
        for (i, &hint) in shifted.iter().enumerate() {
            if !used[i] && hint >= cur_frame_hint && best.is_none_or(|(_, bh)| hint < bh) {
                best = Some((i as u8, hint));
            }
        }
        best.map(|(idx, _)| idx)
    };
    let find_latest_forward = |used: &[bool; 8]| -> Option<u8> {
        let mut best: Option<(u8, i32)> = None;
        for (i, &hint) in shifted.iter().enumerate() {
            if !used[i] && hint < cur_frame_hint && best.is_none_or(|(_, bh)| hint >= bh) {
                best = Some((i as u8, hint));
            }
        }
        best.map(|(idx, _)| idx)
    };

    if let Some(altref) = find_latest_backward(&used) {
        ref_frame_idx[6] = altref; // ALTREF_FRAME
        used[usize::from(altref)] = true;
    }
    if let Some(bwdref) = find_earliest_backward(&used) {
        ref_frame_idx[4] = bwdref; // BWDREF_FRAME
        used[usize::from(bwdref)] = true;
    }
    if let Some(altref2) = find_earliest_backward(&used) {
        ref_frame_idx[5] = altref2; // ALTREF2_FRAME
        used[usize::from(altref2)] = true;
    }

    // AV1 §7.8 `Ref_Frame_List = [LAST2, LAST3, BWDREF, ALTREF2, ALTREF]`.
    for &slot_pos in &[1usize, 2, 4, 5, 6] {
        if ref_frame_idx[slot_pos] == UNSET
            && let Some(fwd) = find_latest_forward(&used)
        {
            ref_frame_idx[slot_pos] = fwd;
            used[usize::from(fwd)] = true;
        }
    }

    // Fill any remaining unset slots with the earliest shifted order hint.
    let mut earliest = 0u8;
    let mut earliest_hint = shifted[0];
    for (i, &hint) in shifted.iter().enumerate().skip(1) {
        if hint < earliest_hint {
            earliest_hint = hint;
            earliest = i as u8;
        }
    }
    for slot in &mut ref_frame_idx {
        if *slot == UNSET {
            *slot = earliest;
        }
    }
    ref_frame_idx
}

fn parse_av1_tile_group_into(
    payload: &[u8],
    tg_offset: usize,
    tg_len: usize,
    tile_cols: u8,
    tile_rows: u8,
    tile_size_bytes_minus_1: u8,
    tile_offsets: &mut Vec<u32>,
    tile_sizes: &mut Vec<u32>,
) -> Result<()> {
    let tg_slice = payload
        .get(tg_offset..tg_offset.saturating_add(tg_len))
        .context(loc!(), "AV1 tile group out of bounds.")?;
    let num_tiles = usize::from(tile_cols) * usize::from(tile_rows);
    if num_tiles == 0 || num_tiles > MAX_TILES_PER_FRAME {
        bail!("Invalid AV1 tile grid {tile_cols}x{tile_rows}.");
    }
    let mut br = BitReader::new(tg_slice);
    let tile_start_and_end_present = if num_tiles > 1 {
        br.read_bool()?
    } else {
        false
    };
    let (tg_start, tg_end) = if num_tiles == 1 || !tile_start_and_end_present {
        (0usize, num_tiles - 1)
    } else {
        let tile_bits =
            (tile_log2(1, u32::from(tile_cols)) + tile_log2(1, u32::from(tile_rows))) as u8;
        let start = br.read_bits(tile_bits)? as usize;
        let end = br.read_bits(tile_bits)? as usize;
        if start > end || end >= num_tiles {
            bail!("Invalid AV1 tile group range {start}..={end} (num_tiles={num_tiles}).");
        }
        (start, end)
    };
    br.byte_align();
    let mut cursor = br.byte_pos();
    let size_bytes = usize::from(tile_size_bytes_minus_1) + 1;
    for tile_idx in tg_start..=tg_end {
        let is_last = tile_idx == tg_end;
        let tile_size = if is_last {
            tg_slice
                .len()
                .checked_sub(cursor)
                .context(loc!(), "Truncated last AV1 tile in tile group.")?
        } else {
            let hdr = tg_slice
                .get(cursor..cursor + size_bytes)
                .context(loc!(), "Truncated AV1 tile_size_minus_1 field.")?;
            cursor += size_bytes;
            let mut v = 0u32;
            for (i, &b) in hdr.iter().enumerate() {
                v |= u32::from(b) << (i * 8);
            }
            (v as usize) + 1
        };
        if cursor.saturating_add(tile_size) > tg_slice.len() {
            bail!("AV1 tile {tile_idx} size {tile_size} exceeds tile group length.");
        }
        let abs_offset =
            u32::try_from(tg_offset + cursor).context(loc!(), "AV1 tile offset exceeds u32.")?;
        let sz_u32 = u32::try_from(tile_size).context(loc!(), "AV1 tile size exceeds u32.")?;
        tile_offsets.push(abs_offset);
        tile_sizes.push(sz_u32);
        cursor += tile_size;
    }
    Ok(())
}

/// Parses an AV1 access unit (`payload` from [`wprs_protocol::serialization::VideoFrame`])
/// into a [`ParsedAv1Frame`] containing exact `StdVideoDecodeAV1PictureInfo`
/// fields and tile byte offsets/sizes relative to `payload`.
pub fn parse_av1_access_unit(payload: &[u8], ctx: &Av1ParseContext) -> Result<ParsedAv1Frame> {
    if payload.is_empty() {
        bail!("Empty AV1 bitstream payload.");
    }
    let mut pos = 0usize;
    let mut obu_count = 0usize;
    let mut new_seq: Option<ParsedAv1SeqHeader> = None;
    let mut frame_opt: Option<ParsedAv1Frame> = None;

    while pos < payload.len() {
        obu_count += 1;
        if obu_count > MAX_OBUS_PER_FRAME {
            bail!("AV1 frame exceeded {MAX_OBUS_PER_FRAME} OBUs.");
        }
        let obu_start = pos;
        let header = payload[pos];
        pos += 1;
        if (header & 0x80) != 0 {
            bail!("Invalid AV1 OBU forbidden bit set at offset {obu_start}.");
        }
        let obu_type = (header >> 3) & 0x0F;
        let has_extension = (header & 0x04) != 0;
        let has_size = (header & 0x02) != 0;
        if has_extension {
            if pos >= payload.len() {
                bail!("Truncated AV1 OBU extension header.");
            }
            pos += 1;
        }
        let obu_size = if has_size {
            let (sz, consumed) = read_leb128(payload, pos)?;
            pos += consumed;
            sz
        } else {
            payload.len().saturating_sub(pos)
        };
        let obu_end = pos
            .checked_add(obu_size)
            .filter(|&end| end <= payload.len())
            .context(loc!(), "AV1 OBU size exceeds payload bounds.")?;
        let obu_payload = &payload[pos..obu_end];

        match obu_type {
            OBU_TEMPORAL_DELIMITER | OBU_REDUNDANT_FRAME_HEADER => {},
            OBU_SEQUENCE_HEADER => {
                new_seq = Some(parse_av1_sequence_header(obu_payload)?);
            },
            OBU_FRAME_HEADER | OBU_FRAME => {
                let seq = new_seq
                    .as_ref()
                    .or(ctx.seq_header.as_ref())
                    .context(loc!(), "AV1 frame header arrived before sequence header.")?;
                let (mut parsed, consumed_bytes) = parse_av1_frame_header(
                    obu_payload,
                    u32::try_from(pos).context(loc!(), "AV1 frame header offset exceeds u32.")?,
                    seq,
                    &ctx.ref_slots,
                )?;
                if obu_type == OBU_FRAME {
                    let tg_offset = pos + consumed_bytes;
                    let tg_len = obu_end.saturating_sub(tg_offset);
                    parse_av1_tile_group_into(
                        payload,
                        tg_offset,
                        tg_len,
                        parsed.tile_cols,
                        parsed.tile_rows,
                        parsed.tile_size_bytes_minus_1,
                        &mut parsed.tile_offsets,
                        &mut parsed.tile_sizes,
                    )?;
                }
                frame_opt = Some(parsed);
            },
            OBU_TILE_GROUP => {
                let frame = frame_opt
                    .as_mut()
                    .context(loc!(), "AV1 OBU_TILE_GROUP arrived before frame header.")?;
                parse_av1_tile_group_into(
                    payload,
                    pos,
                    obu_size,
                    frame.tile_cols,
                    frame.tile_rows,
                    frame.tile_size_bytes_minus_1,
                    &mut frame.tile_offsets,
                    &mut frame.tile_sizes,
                )?;
            },
            _ => {},
        }
        pos = obu_end;
    }

    let mut frame = frame_opt.context(loc!(), "AV1 access unit contained no frame OBU.")?;
    if frame.tile_offsets.is_empty() {
        bail!("AV1 access unit contained no tile group data.");
    }
    frame.new_seq_header = new_seq;
    Ok(frame)
}

fn parse_av1_frame_header(
    obu_payload: &[u8],
    frame_header_offset: u32,
    seq: &ParsedAv1SeqHeader,
    ref_slots: &[Av1RefSlotMeta; 8],
) -> Result<(ParsedAv1Frame, usize)> {
    let mut br = BitReader::new(obu_payload);
    let mut flags = native::StdVideoDecodeAV1PictureInfoFlags::zero();

    let id_len = if seq.frame_id_numbers_present {
        seq.additional_frame_id_length_minus_1 + seq.delta_frame_id_length_minus_2 + 3
    } else {
        0
    };
    let all_frames = 0xFFu8;

    let frame_type: native::StdVideoAV1FrameType;
    let show_frame: bool;
    let mut showable_frame = false;
    let error_resilient_mode: bool;
    let mut disable_cdf_update = false;
    let allow_screen_content_tools: u8;
    let mut force_integer_mv: u8;
    let mut current_frame_id = 0u32;
    let mut frame_size_override_flag = false;
    let mut order_hint = 0u8;
    let mut primary_ref_frame = AV1_PRIMARY_REF_NONE;
    let refresh_frame_flags: u8;
    let mut buffer_removal_time_present = false;
    let mut ref_order_hint = [0u8; 8];
    let mut ref_frame_idx = [0u8; 7];
    let mut expected_frame_id = [0u32; 8];
    let mut frame_refs_short_signaling = false;
    let mut allow_high_precision_mv = false;
    let mut is_filter_switchable = false;
    let mut interpolation_filter =
        native::StdVideoAV1InterpolationFilter_STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP;
    let mut is_motion_mode_switchable = false;
    let mut use_ref_frame_mvs = false;
    let mut disable_frame_end_update_cdf = false;
    let mut allow_intrabc = false;

    if seq.reduced_still_picture_header {
        frame_type = native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_KEY;
        show_frame = true;
        error_resilient_mode = true;
        allow_screen_content_tools =
            if seq.seq_force_screen_content_tools == AV1_SELECT_SCREEN_CONTENT_TOOLS {
                1
            } else {
                seq.seq_force_screen_content_tools
            };
        force_integer_mv = 1;
        refresh_frame_flags = all_frames;
    } else {
        let show_existing_frame = br.read_bool()?;
        if show_existing_frame {
            bail!("AV1 show_existing_frame is unsupported on low-delay hardware decode path.");
        }
        frame_type = br.read_bits(2)?;
        let frame_is_intra = frame_type
            == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_KEY
            || frame_type == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY;
        show_frame = br.read_bool()?;
        if show_frame
            && seq.decoder_model_info_present
            && seq.timing_info.flags.equal_picture_interval() == 0
        {
            let _frame_presentation_time =
                br.read_bits(seq.frame_presentation_time_length_minus_1 + 1)?;
        }
        if show_frame {
            showable_frame =
                frame_type != native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_KEY;
        } else {
            showable_frame = br.read_bool()?;
        }
        if frame_type == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_SWITCH
            || (frame_type == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_KEY
                && show_frame)
        {
            error_resilient_mode = true;
        } else {
            error_resilient_mode = br.read_bool()?;
        }
        disable_cdf_update = br.read_bool()?;
        allow_screen_content_tools =
            if seq.seq_force_screen_content_tools == AV1_SELECT_SCREEN_CONTENT_TOOLS {
                br.read_bit()?
            } else {
                seq.seq_force_screen_content_tools
            };
        force_integer_mv = if allow_screen_content_tools != 0 {
            if seq.seq_force_integer_mv == AV1_SELECT_INTEGER_MV {
                br.read_bit()?
            } else {
                seq.seq_force_integer_mv
            }
        } else {
            0
        };
        if frame_is_intra {
            force_integer_mv = 1;
        }
        if seq.frame_id_numbers_present {
            current_frame_id = br.read_bits(id_len)?;
        }
        frame_size_override_flag =
            if frame_type == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_SWITCH {
                true
            } else if seq.reduced_still_picture_header {
                false
            } else {
                br.read_bool()?
            };
        if seq.enable_order_hint {
            order_hint = br.read_bits(seq.order_hint_bits())? as u8;
        }
        if !frame_is_intra && !error_resilient_mode {
            primary_ref_frame = br.read_bits(3)? as u8;
        }
        if seq.decoder_model_info_present {
            buffer_removal_time_present = br.read_bool()?;
            if buffer_removal_time_present {
                for op in 0..=usize::from(seq.operating_points_cnt_minus_1) {
                    if seq.decoder_model_present_for_op[op] {
                        let _brt = br.read_bits(seq.buffer_removal_time_length_minus_1 + 1)?;
                    }
                }
            }
        }
        refresh_frame_flags = if frame_type
            == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_SWITCH
            || (frame_type == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_KEY
                && show_frame)
        {
            all_frames
        } else {
            br.read_bits(8)? as u8
        };
        if (!frame_is_intra || refresh_frame_flags != all_frames)
            && error_resilient_mode
            && seq.enable_order_hint
        {
            for slot in &mut ref_order_hint {
                *slot = br.read_bits(seq.order_hint_bits())? as u8;
            }
        } else {
            for (i, slot) in ref_slots.iter().enumerate() {
                ref_order_hint[i] = slot.order_hint;
            }
        }
    }

    let frame_is_intra = frame_type == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_KEY
        || frame_type == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY;

    let use_superres: bool;
    let coded_denom: u8;
    let render_and_frame_size_different: bool;
    let (frame_width, frame_height) = if frame_is_intra {
        let (w, h, sr, cd) = parse_av1_frame_size(&mut br, seq, frame_size_override_flag)?;
        use_superres = sr;
        coded_denom = cd;
        render_and_frame_size_different = parse_av1_render_size(&mut br)?;
        if allow_screen_content_tools != 0 && !use_superres {
            allow_intrabc = br.read_bool()?;
        }
        (w, h)
    } else {
        if seq.enable_order_hint {
            frame_refs_short_signaling = br.read_bool()?;
            if frame_refs_short_signaling {
                let last_idx = br.read_bits(3)? as u8;
                let gold_idx = br.read_bits(3)? as u8;
                ref_frame_idx = av1_set_frame_refs(
                    order_hint,
                    seq.order_hint_bits(),
                    &ref_order_hint,
                    last_idx,
                    gold_idx,
                );
            }
        }
        for i in 0..7 {
            if !frame_refs_short_signaling {
                ref_frame_idx[i] = br.read_bits(3)? as u8;
            }
            if seq.frame_id_numbers_present {
                let delta_len = seq.delta_frame_id_length_minus_2 + 2;
                let delta_minus_1 = br.read_bits(delta_len)?;
                let delta = delta_minus_1 + 1;
                let id_mod = 1u32 << id_len;
                expected_frame_id[i] = (current_frame_id + id_mod - delta) % id_mod;
            }
        }
        let (w, h, sr, cd) = if frame_size_override_flag && !error_resilient_mode {
            let mut found = None;
            for i in 0..7 {
                if br.read_bool()? {
                    let s = &ref_slots[usize::from(ref_frame_idx[i])];
                    if s.valid && s.width > 0 && s.height > 0 {
                        found = Some((s.width, s.height));
                    } else {
                        found = Some((seq.max_width(), seq.max_height()));
                    }
                    break;
                }
            }
            if let Some((rw, rh)) = found {
                let (sr, cd) = parse_av1_superres(&mut br, seq)?;
                (rw, rh, sr, cd)
            } else {
                parse_av1_frame_size(&mut br, seq, frame_size_override_flag)?
            }
        } else {
            parse_av1_frame_size(&mut br, seq, frame_size_override_flag)?
        };
        use_superres = sr;
        coded_denom = cd;
        render_and_frame_size_different = parse_av1_render_size(&mut br)?;

        if force_integer_mv == 0 {
            allow_high_precision_mv = br.read_bool()?;
        }
        is_filter_switchable = br.read_bool()?;
        interpolation_filter = if is_filter_switchable {
            native::StdVideoAV1InterpolationFilter_STD_VIDEO_AV1_INTERPOLATION_FILTER_SWITCHABLE
        } else {
            br.read_bits(2)?
        };
        is_motion_mode_switchable = br.read_bool()?;
        if !error_resilient_mode && seq.enable_ref_frame_mvs {
            use_ref_frame_mvs = br.read_bool()?;
        }
        (w, h)
    };

    if !seq.reduced_still_picture_header && !disable_cdf_update {
        disable_frame_end_update_cdf = br.read_bool()?;
    }

    // Tile info (spec §5.9.15).
    let (
        tile_flags,
        tile_cols,
        tile_rows,
        context_update_tile_id,
        tile_size_bytes_minus_1,
        mi_col_starts,
        mi_row_starts,
        width_in_sbs_minus_1,
        height_in_sbs_minus_1,
    ) = parse_av1_tile_info(&mut br, seq, frame_width, frame_height)?;

    // Quantization params (spec §5.9.12).
    let quantization = parse_av1_quantization(&mut br, seq)?;

    // Segmentation params (spec §5.9.14).
    let (
        segmentation,
        segmentation_enabled,
        segmentation_update_map,
        segmentation_temporal_update,
        segmentation_update_data,
    ) = parse_av1_segmentation(&mut br, primary_ref_frame, &ref_frame_idx, ref_slots)?;

    // Delta Q / Delta LF params (spec §5.9.17 - §5.9.18).
    let mut delta_q_present = false;
    let mut delta_q_res = 0u8;
    if quantization.base_q_idx > 0 {
        delta_q_present = br.read_bool()?;
    }
    if delta_q_present {
        delta_q_res = br.read_bits(2)? as u8;
    }
    let mut delta_lf_present = false;
    let mut delta_lf_res = 0u8;
    let mut delta_lf_multi = false;
    if delta_q_present {
        if !allow_intrabc {
            delta_lf_present = br.read_bool()?;
        }
        if delta_lf_present {
            delta_lf_res = br.read_bits(2)? as u8;
            delta_lf_multi = br.read_bool()?;
        }
    }

    let coded_lossless = is_av1_coded_lossless(&quantization, &segmentation, segmentation_enabled);
    let all_lossless = coded_lossless && !use_superres;

    // Loop filter params (spec §5.9.11).
    let loop_filter = parse_av1_loop_filter(
        &mut br,
        seq,
        coded_lossless,
        allow_intrabc,
        primary_ref_frame,
        &ref_frame_idx,
        ref_slots,
    )?;

    // CDEF params (spec §5.9.19).
    let cdef = parse_av1_cdef(&mut br, seq, coded_lossless, allow_intrabc)?;

    // Loop restoration params (spec §5.9.20).
    let (loop_restoration, uses_lr, uses_chroma_lr) =
        parse_av1_loop_restoration(&mut br, seq, all_lossless, allow_intrabc)?;

    // TX mode (spec §5.9.21).
    let tx_mode = if coded_lossless {
        native::StdVideoAV1TxMode_STD_VIDEO_AV1_TX_MODE_ONLY_4X4
    } else if br.read_bool()? {
        native::StdVideoAV1TxMode_STD_VIDEO_AV1_TX_MODE_SELECT
    } else {
        native::StdVideoAV1TxMode_STD_VIDEO_AV1_TX_MODE_LARGEST
    };

    // Frame reference mode (spec §5.9.23).
    let reference_select = if frame_is_intra {
        false
    } else {
        br.read_bool()?
    };

    // Skip mode params (spec §5.9.22).
    let mut skip_mode_present = false;
    let mut skip_mode_frame = [0u8; 2];
    if !frame_is_intra && reference_select && seq.enable_order_hint {
        let mut forward_idx: i32 = -1;
        let mut backward_idx: i32 = -1;
        let mut forward_hint: i32 = 0;
        let mut backward_hint: i32 = 0;
        let oh_bits = seq.order_hint_bits();
        for i in 0..7 {
            let ref_hint = ref_order_hint[usize::from(ref_frame_idx[i])];
            let dist = av1_get_relative_dist(ref_hint, order_hint, true, oh_bits);
            if dist < 0 {
                if forward_idx < 0
                    || av1_get_relative_dist(ref_hint, forward_hint as u8, true, oh_bits) > 0
                {
                    forward_idx = i as i32;
                    forward_hint = i32::from(ref_hint);
                }
            } else if dist > 0
                && (backward_idx < 0
                    || av1_get_relative_dist(ref_hint, backward_hint as u8, true, oh_bits) < 0)
            {
                backward_idx = i as i32;
                backward_hint = i32::from(ref_hint);
            }
        }
        let skip_mode_allowed = if forward_idx < 0 {
            false
        } else if backward_idx >= 0 {
            let f = (forward_idx + 1) as u8;
            let b = (backward_idx + 1) as u8;
            skip_mode_frame = [f.min(b), f.max(b)];
            true
        } else {
            let mut second_forward_idx: i32 = -1;
            let mut second_forward_hint: i32 = 0;
            for i in 0..7 {
                let ref_hint = ref_order_hint[usize::from(ref_frame_idx[i])];
                if av1_get_relative_dist(ref_hint, forward_hint as u8, true, oh_bits) < 0
                    && (second_forward_idx < 0
                        || av1_get_relative_dist(
                            ref_hint,
                            second_forward_hint as u8,
                            true,
                            oh_bits,
                        ) > 0)
                {
                    second_forward_idx = i as i32;
                    second_forward_hint = i32::from(ref_hint);
                }
            }
            if second_forward_idx < 0 {
                false
            } else {
                let f = (forward_idx + 1) as u8;
                let s = (second_forward_idx + 1) as u8;
                skip_mode_frame = [f.min(s), f.max(s)];
                true
            }
        };
        if skip_mode_allowed {
            skip_mode_present = br.read_bool()?;
        }
    }

    let allow_warped_motion =
        if !frame_is_intra && !error_resilient_mode && seq.enable_warped_motion {
            br.read_bool()?
        } else {
            false
        };
    let reduced_tx_set = br.read_bool()?;

    // Global motion params (spec §5.9.24).
    let global_motion = parse_av1_global_motion(
        &mut br,
        frame_is_intra,
        allow_high_precision_mv,
        primary_ref_frame,
        &ref_frame_idx,
        ref_slots,
    )?;

    // Film grain params (spec §5.9.30).
    let (film_grain, apply_grain) =
        parse_av1_film_grain(&mut br, seq, show_frame || showable_frame)?;

    br.byte_align();
    let consumed_bytes = br.byte_pos().min(obu_payload.len());

    flags.set_error_resilient_mode(u32::from(error_resilient_mode));
    flags.set_disable_cdf_update(u32::from(disable_cdf_update));
    flags.set_use_superres(u32::from(use_superres));
    flags.set_render_and_frame_size_different(u32::from(render_and_frame_size_different));
    flags.set_allow_screen_content_tools(u32::from(allow_screen_content_tools != 0));
    flags.set_is_filter_switchable(u32::from(is_filter_switchable));
    flags.set_force_integer_mv(u32::from(force_integer_mv != 0));
    flags.set_frame_size_override_flag(u32::from(frame_size_override_flag));
    flags.set_buffer_removal_time_present_flag(u32::from(buffer_removal_time_present));
    flags.set_allow_intrabc(u32::from(allow_intrabc));
    flags.set_frame_refs_short_signaling(u32::from(frame_refs_short_signaling));
    flags.set_allow_high_precision_mv(u32::from(allow_high_precision_mv));
    flags.set_is_motion_mode_switchable(u32::from(is_motion_mode_switchable));
    flags.set_use_ref_frame_mvs(u32::from(use_ref_frame_mvs));
    flags.set_disable_frame_end_update_cdf(u32::from(disable_frame_end_update_cdf));
    flags.set_allow_warped_motion(u32::from(allow_warped_motion));
    flags.set_reduced_tx_set(u32::from(reduced_tx_set));
    flags.set_reference_select(u32::from(reference_select));
    flags.set_skip_mode_present(u32::from(skip_mode_present));
    flags.set_delta_q_present(u32::from(delta_q_present));
    flags.set_delta_lf_present(u32::from(delta_lf_present));
    flags.set_delta_lf_multi(u32::from(delta_lf_multi));
    flags.set_segmentation_enabled(u32::from(segmentation_enabled));
    flags.set_segmentation_update_map(u32::from(segmentation_update_map));
    flags.set_segmentation_temporal_update(u32::from(segmentation_temporal_update));
    flags.set_segmentation_update_data(u32::from(segmentation_update_data));
    flags.set_UsesLr(u32::from(uses_lr));
    flags.set_usesChromaLr(u32::from(uses_chroma_lr));
    flags.set_apply_grain(u32::from(apply_grain));

    let ref_frame_sign_bias = if frame_is_intra || !seq.enable_order_hint {
        0u8
    } else {
        let oh_bits = seq.order_hint_bits();
        let mut mask = 0u8;
        for (i, &slot) in ref_frame_idx.iter().enumerate() {
            let ref_hint = ref_order_hint[usize::from(slot & 7)];
            if av1_get_relative_dist(ref_hint, order_hint, true, oh_bits) > 0 {
                // AV1 reference names: LAST_FRAME = 1 ..= ALTREF_FRAME = 7.
                mask |= 1u8 << (i + 1);
            }
        }
        mask
    };

    Ok((
        ParsedAv1Frame {
            new_seq_header: None,
            frame_header_offset,
            frame_width,
            frame_height,
            flags,
            frame_type,
            is_keyframe: frame_type == native::StdVideoAV1FrameType_STD_VIDEO_AV1_FRAME_TYPE_KEY,
            current_frame_id,
            order_hint,
            primary_ref_frame,
            refresh_frame_flags,
            interpolation_filter,
            tx_mode,
            delta_q_res,
            delta_lf_res,
            skip_mode_frame,
            coded_denom,
            ref_frame_sign_bias,
            ref_order_hint,
            ref_frame_idx,
            expected_frame_id,
            tile_flags,
            tile_cols,
            tile_rows,
            context_update_tile_id,
            tile_size_bytes_minus_1,
            mi_col_starts,
            mi_row_starts,
            width_in_sbs_minus_1,
            height_in_sbs_minus_1,
            quantization,
            segmentation,
            loop_filter,
            cdef,
            loop_restoration,
            global_motion,
            film_grain,
            tile_offsets: Vec::new(),
            tile_sizes: Vec::new(),
            disable_frame_end_update_cdf,
            segmentation_enabled,
        },
        consumed_bytes,
    ))
}

fn parse_av1_superres(br: &mut BitReader<'_>, seq: &ParsedAv1SeqHeader) -> Result<(bool, u8)> {
    if !seq.enable_superres {
        return Ok((false, 0));
    }
    let use_sr = br.read_bool()?;
    let denom = if use_sr { br.read_bits(3)? as u8 } else { 0 };
    Ok((use_sr, denom))
}

fn parse_av1_frame_size(
    br: &mut BitReader<'_>,
    seq: &ParsedAv1SeqHeader,
    frame_size_override_flag: bool,
) -> Result<(u32, u32, bool, u8)> {
    let (w, h) = if frame_size_override_flag {
        let w = br.read_bits(seq.frame_width_bits_minus_1 + 1)? + 1;
        let h = br.read_bits(seq.frame_height_bits_minus_1 + 1)? + 1;
        (w, h)
    } else {
        (seq.max_width(), seq.max_height())
    };
    let (sr, cd) = parse_av1_superres(br, seq)?;
    Ok((w, h, sr, cd))
}

fn parse_av1_render_size(br: &mut BitReader<'_>) -> Result<bool> {
    let diff = br.read_bool()?;
    if diff {
        let _rw = br.read_bits(16)?;
        let _rh = br.read_bits(16)?;
    }
    Ok(diff)
}

#[allow(clippy::type_complexity)]
fn parse_av1_tile_info(
    br: &mut BitReader<'_>,
    seq: &ParsedAv1SeqHeader,
    frame_width: u32,
    frame_height: u32,
) -> Result<(
    native::StdVideoAV1TileInfoFlags,
    u8,
    u8,
    u16,
    u8,
    Vec<u16>,
    Vec<u16>,
    Vec<u16>,
    Vec<u16>,
)> {
    let mi_cols = 2 * frame_width.div_ceil(8);
    let mi_rows = 2 * frame_height.div_ceil(8);
    let sb_shift = if seq.use_128x128_superblock {
        5u32
    } else {
        4u32
    };
    let sb_cols = if seq.use_128x128_superblock {
        mi_cols.div_ceil(32)
    } else {
        mi_cols.div_ceil(16)
    };
    let sb_rows = if seq.use_128x128_superblock {
        mi_rows.div_ceil(32)
    } else {
        mi_rows.div_ceil(16)
    };
    let sb_size = if seq.use_128x128_superblock {
        128u32
    } else {
        64u32
    };
    let max_tile_width_sb = 4096 / sb_size;
    let max_tile_area_sb = (4096 * 2304) / (sb_size * sb_size);
    let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(64));
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(64));
    let min_log2_tiles = min_log2_tile_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));

    let uniform = br.read_bool()?;
    let mut tile_flags = native::StdVideoAV1TileInfoFlags::zero();
    tile_flags.set_uniform_tile_spacing_flag(u32::from(uniform));

    let mut mi_col_starts = Vec::new();
    let mut mi_row_starts = Vec::new();
    let mut width_in_sbs_minus_1 = Vec::new();
    let mut height_in_sbs_minus_1 = Vec::new();

    let (tile_cols, tile_rows, tile_cols_log2, tile_rows_log2) = if uniform {
        let mut cols_log2 = min_log2_tile_cols;
        while cols_log2 < max_log2_tile_cols && br.read_bool()? {
            cols_log2 += 1;
        }
        let tile_width_sb = sb_cols.div_ceil(1u32 << cols_log2);
        let mut cols = 0u32;
        let mut start = 0u32;
        while start < sb_cols {
            let next = (start + tile_width_sb).min(sb_cols);
            mi_col_starts.push((start << sb_shift) as u16);
            width_in_sbs_minus_1.push((next - start - 1) as u16);
            start = next;
            cols += 1;
        }
        mi_col_starts.push(mi_cols as u16);

        let min_log2_tile_rows = min_log2_tiles.saturating_sub(cols_log2);
        let mut rows_log2 = min_log2_tile_rows;
        while rows_log2 < max_log2_tile_rows && br.read_bool()? {
            rows_log2 += 1;
        }
        let tile_height_sb = sb_rows.div_ceil(1u32 << rows_log2);
        let mut rows = 0u32;
        let mut rstart = 0u32;
        while rstart < sb_rows {
            let next = (rstart + tile_height_sb).min(sb_rows);
            mi_row_starts.push((rstart << sb_shift) as u16);
            height_in_sbs_minus_1.push((next - rstart - 1) as u16);
            rstart = next;
            rows += 1;
        }
        mi_row_starts.push(mi_rows as u16);
        (cols, rows, cols_log2, rows_log2)
    } else {
        let mut widest_tile_sb = 0u32;
        let mut start = 0u32;
        let mut cols = 0u32;
        while start < sb_cols {
            if cols >= 64 {
                bail!("AV1 non-uniform tile cols exceeded 64.");
            }
            mi_col_starts.push((start << sb_shift) as u16);
            let max_w = (sb_cols - start).min(max_tile_width_sb);
            let w_minus_1 = br.read_ns(max_w)?;
            let w = w_minus_1 + 1;
            width_in_sbs_minus_1.push(w_minus_1 as u16);
            widest_tile_sb = widest_tile_sb.max(w);
            start += w;
            cols += 1;
        }
        mi_col_starts.push(mi_cols as u16);
        let cols_log2 = tile_log2(1, cols);
        let max_tile_height_sb = if min_log2_tiles > 0 {
            let max_area = (sb_rows * sb_cols) >> (min_log2_tiles + 1);
            (max_area / widest_tile_sb.max(1)).max(1)
        } else {
            max_tile_area_sb / widest_tile_sb.max(1)
        };
        let mut rstart = 0u32;
        let mut rows = 0u32;
        while rstart < sb_rows {
            if rows >= 64 {
                bail!("AV1 non-uniform tile rows exceeded 64.");
            }
            mi_row_starts.push((rstart << sb_shift) as u16);
            let max_h = (sb_rows - rstart).min(max_tile_height_sb.max(1));
            let h_minus_1 = br.read_ns(max_h)?;
            let h = h_minus_1 + 1;
            height_in_sbs_minus_1.push(h_minus_1 as u16);
            rstart += h;
            rows += 1;
        }
        mi_row_starts.push(mi_rows as u16);
        let rows_log2 = tile_log2(1, rows);
        (cols, rows, cols_log2, rows_log2)
    };

    let (context_update_tile_id, tile_size_bytes_minus_1) =
        if tile_cols_log2 > 0 || tile_rows_log2 > 0 {
            let ctx_id = br.read_bits((tile_cols_log2 + tile_rows_log2) as u8)? as u16;
            let sz_bytes = br.read_bits(2)? as u8;
            (ctx_id, sz_bytes)
        } else {
            (0, 0)
        };

    Ok((
        tile_flags,
        tile_cols as u8,
        tile_rows as u8,
        context_update_tile_id,
        tile_size_bytes_minus_1,
        mi_col_starts,
        mi_row_starts,
        width_in_sbs_minus_1,
        height_in_sbs_minus_1,
    ))
}

fn parse_av1_quantization(
    br: &mut BitReader<'_>,
    seq: &ParsedAv1SeqHeader,
) -> Result<native::StdVideoAV1Quantization> {
    let base_q_idx = br.read_bits(8)? as u8;
    let delta_q_y_dc = read_av1_delta_q(br)?;
    let mut diff_uv_delta = false;
    let (delta_q_u_dc, delta_q_u_ac, delta_q_v_dc, delta_q_v_ac) = if seq.num_planes > 1 {
        if seq.color_config.flags.separate_uv_delta_q() != 0 {
            diff_uv_delta = br.read_bool()?;
        }
        let u_dc = read_av1_delta_q(br)?;
        let u_ac = read_av1_delta_q(br)?;
        let (v_dc, v_ac) = if diff_uv_delta {
            (read_av1_delta_q(br)?, read_av1_delta_q(br)?)
        } else {
            (u_dc, u_ac)
        };
        (u_dc, u_ac, v_dc, v_ac)
    } else {
        (0, 0, 0, 0)
    };
    let using_qmatrix = br.read_bool()?;
    let (qm_y, qm_u, qm_v) = if using_qmatrix {
        let qy = br.read_bits(4)? as u8;
        let qu = br.read_bits(4)? as u8;
        let qv = if seq.color_config.flags.separate_uv_delta_q() == 0 {
            qu
        } else {
            br.read_bits(4)? as u8
        };
        (qy, qu, qv)
    } else {
        (0, 0, 0)
    };

    let mut q_flags = native::StdVideoAV1QuantizationFlags::zero();
    q_flags.set_using_qmatrix(u32::from(using_qmatrix));
    q_flags.set_diff_uv_delta(u32::from(diff_uv_delta));
    Ok(native::StdVideoAV1Quantization {
        flags: q_flags,
        base_q_idx,
        DeltaQYDc: delta_q_y_dc,
        DeltaQUDc: delta_q_u_dc,
        DeltaQUAc: delta_q_u_ac,
        DeltaQVDc: delta_q_v_dc,
        DeltaQVAc: delta_q_v_ac,
        qm_y,
        qm_u,
        qm_v,
    })
}

fn parse_av1_segmentation(
    br: &mut BitReader<'_>,
    primary_ref_frame: u8,
    ref_frame_idx: &[u8; 7],
    ref_slots: &[Av1RefSlotMeta; 8],
) -> Result<(native::StdVideoAV1Segmentation, bool, bool, bool, bool)> {
    const FEATURE_BITS: [u8; 8] = [8, 6, 6, 6, 6, 3, 0, 0];
    const FEATURE_SIGNED: [bool; 8] = [true, true, true, true, true, false, false, false];
    const FEATURE_MAX: [i16; 8] = [255, 63, 63, 63, 63, 7, 0, 0];

    let mut seg = native::StdVideoAV1Segmentation {
        FeatureEnabled: [0; 8],
        FeatureData: [[0; 8]; 8],
    };
    let enabled = br.read_bool()?;
    if !enabled {
        return Ok((seg, false, false, false, false));
    }
    let (update_map, temporal_update, update_data) = if primary_ref_frame == AV1_PRIMARY_REF_NONE {
        (true, false, true)
    } else {
        let um = br.read_bool()?;
        let tu = if um { br.read_bool()? } else { false };
        let ud = br.read_bool()?;
        (um, tu, ud)
    };
    if update_data {
        for i in 0..8 {
            for j in 0..8 {
                if br.read_bool()? {
                    seg.FeatureEnabled[i] |= 1u8 << j;
                    let bits = FEATURE_BITS[j];
                    let val = if bits == 0 {
                        0i16
                    } else if FEATURE_SIGNED[j] {
                        let v = br.read_su(bits + 1)? as i16;
                        v.clamp(-FEATURE_MAX[j], FEATURE_MAX[j])
                    } else {
                        (br.read_bits(bits)? as i16).clamp(0, FEATURE_MAX[j])
                    };
                    seg.FeatureData[i][j] = val;
                }
            }
        }
    } else if primary_ref_frame < 7 {
        let prev_slot = usize::from(ref_frame_idx[usize::from(primary_ref_frame)]);
        if ref_slots[prev_slot].valid {
            seg = ref_slots[prev_slot].segmentation;
        }
    }
    Ok((seg, enabled, update_map, temporal_update, update_data))
}

fn is_av1_coded_lossless(
    q: &native::StdVideoAV1Quantization,
    seg: &native::StdVideoAV1Segmentation,
    seg_enabled: bool,
) -> bool {
    let mut all_lossless = true;
    for i in 0..8 {
        let qindex = if seg_enabled && (seg.FeatureEnabled[i] & 1) != 0 {
            (i32::from(q.base_q_idx) + i32::from(seg.FeatureData[i][0])).clamp(0, 255)
        } else {
            i32::from(q.base_q_idx)
        };
        let lossless = qindex == 0
            && q.DeltaQYDc == 0
            && q.DeltaQUDc == 0
            && q.DeltaQUAc == 0
            && q.DeltaQVDc == 0
            && q.DeltaQVAc == 0;
        if !lossless {
            all_lossless = false;
        }
    }
    all_lossless
}

fn parse_av1_loop_filter(
    br: &mut BitReader<'_>,
    seq: &ParsedAv1SeqHeader,
    coded_lossless: bool,
    allow_intrabc: bool,
    primary_ref_frame: u8,
    ref_frame_idx: &[u8; 7],
    ref_slots: &[Av1RefSlotMeta; 8],
) -> Result<native::StdVideoAV1LoopFilter> {
    let mut ref_deltas = [1i8, 0, 0, 0, -1, 0, -1, -1];
    let mut mode_deltas = [0i8; 2];
    if primary_ref_frame < 7 {
        let prev_slot = usize::from(ref_frame_idx[usize::from(primary_ref_frame)]);
        if ref_slots[prev_slot].valid {
            ref_deltas = ref_slots[prev_slot].loop_filter_ref_deltas;
            mode_deltas = ref_slots[prev_slot].loop_filter_mode_deltas;
        }
    }
    let mut lf = native::StdVideoAV1LoopFilter {
        flags: native::StdVideoAV1LoopFilterFlags::zero(),
        loop_filter_level: [0; 4],
        loop_filter_sharpness: 0,
        update_ref_delta: 0,
        loop_filter_ref_deltas: ref_deltas,
        update_mode_delta: 0,
        loop_filter_mode_deltas: mode_deltas,
    };
    if coded_lossless || allow_intrabc {
        return Ok(lf);
    }
    lf.loop_filter_level[0] = br.read_bits(6)? as u8;
    lf.loop_filter_level[1] = br.read_bits(6)? as u8;
    if seq.num_planes > 1 && (lf.loop_filter_level[0] != 0 || lf.loop_filter_level[1] != 0) {
        lf.loop_filter_level[2] = br.read_bits(6)? as u8;
        lf.loop_filter_level[3] = br.read_bits(6)? as u8;
    }
    lf.loop_filter_sharpness = br.read_bits(3)? as u8;
    let delta_enabled = br.read_bool()?;
    lf.flags
        .set_loop_filter_delta_enabled(u32::from(delta_enabled));
    if delta_enabled {
        let delta_update = br.read_bool()?;
        lf.flags
            .set_loop_filter_delta_update(u32::from(delta_update));
        if delta_update {
            for i in 0..8 {
                if br.read_bool()? {
                    lf.update_ref_delta |= 1u8 << i;
                    lf.loop_filter_ref_deltas[i] = br.read_su(7)? as i8;
                }
            }
            for i in 0..2 {
                if br.read_bool()? {
                    lf.update_mode_delta |= 1u8 << i;
                    lf.loop_filter_mode_deltas[i] = br.read_su(7)? as i8;
                }
            }
        }
    }
    Ok(lf)
}

fn parse_av1_cdef(
    br: &mut BitReader<'_>,
    seq: &ParsedAv1SeqHeader,
    coded_lossless: bool,
    allow_intrabc: bool,
) -> Result<native::StdVideoAV1CDEF> {
    let mut cdef = native::StdVideoAV1CDEF {
        cdef_damping_minus_3: 0,
        cdef_bits: 0,
        cdef_y_pri_strength: [0; 8],
        cdef_y_sec_strength: [0; 8],
        cdef_uv_pri_strength: [0; 8],
        cdef_uv_sec_strength: [0; 8],
    };
    if coded_lossless || allow_intrabc || !seq.enable_cdef {
        return Ok(cdef);
    }
    cdef.cdef_damping_minus_3 = br.read_bits(2)? as u8;
    cdef.cdef_bits = br.read_bits(2)? as u8;
    let count = 1usize << cdef.cdef_bits;
    for i in 0..count {
        cdef.cdef_y_pri_strength[i] = br.read_bits(4)? as u8;
        cdef.cdef_y_sec_strength[i] = br.read_bits(2)? as u8;
        if seq.num_planes > 1 {
            cdef.cdef_uv_pri_strength[i] = br.read_bits(4)? as u8;
            cdef.cdef_uv_sec_strength[i] = br.read_bits(2)? as u8;
        }
    }
    Ok(cdef)
}

fn parse_av1_loop_restoration(
    br: &mut BitReader<'_>,
    seq: &ParsedAv1SeqHeader,
    all_lossless: bool,
    allow_intrabc: bool,
) -> Result<(native::StdVideoAV1LoopRestoration, bool, bool)> {
    const REMAP_LR_TYPE: [native::StdVideoAV1FrameRestorationType; 4] = [
        native::StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE,
        native::StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SWITCHABLE,
        native::StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER,
        native::StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ,
    ];
    let mut lr = native::StdVideoAV1LoopRestoration {
        FrameRestorationType:
            [native::StdVideoAV1FrameRestorationType_STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE; 3],
        LoopRestorationSize: [0; 3],
    };
    if all_lossless || allow_intrabc || !seq.enable_restoration {
        return Ok((lr, false, false));
    }
    let mut uses_lr = false;
    let mut uses_chroma_lr = false;
    for (i, dst) in lr
        .FrameRestorationType
        .iter_mut()
        .enumerate()
        .take(usize::from(seq.num_planes))
    {
        let lr_type = br.read_bits(2)? as usize;
        *dst = REMAP_LR_TYPE[lr_type];
        if lr_type != 0 {
            uses_lr = true;
            if i > 0 {
                uses_chroma_lr = true;
            }
        }
    }
    if uses_lr {
        let mut lr_unit_shift = if seq.use_128x128_superblock {
            let s = br.read_bits(1)?;
            s + 1
        } else {
            let s = br.read_bits(1)?;
            if s != 0 { s + br.read_bits(1)? } else { 0 }
        };
        let y_size = 1u16 << (6 + lr_unit_shift);
        lr.LoopRestorationSize[0] = y_size;
        let lr_uv_shift = if seq.color_config.subsampling_x != 0
            && seq.color_config.subsampling_y != 0
            && uses_chroma_lr
        {
            br.read_bits(1)?
        } else {
            0
        };
        lr_unit_shift = lr_unit_shift.saturating_sub(lr_uv_shift);
        let uv_size = 1u16 << (6 + lr_unit_shift);
        lr.LoopRestorationSize[1] = uv_size;
        lr.LoopRestorationSize[2] = uv_size;
    }
    Ok((lr, uses_lr, uses_chroma_lr))
}

pub fn parse_av1_global_motion(
    br: &mut BitReader<'_>,
    frame_is_intra: bool,
    allow_high_precision_mv: bool,
    primary_ref_frame: u8,
    ref_frame_idx: &[u8; 7],
    ref_slots: &[Av1RefSlotMeta; 8],
) -> Result<native::StdVideoAV1GlobalMotion> {
    let mut gm = native::StdVideoAV1GlobalMotion {
        GmType: [0; 8],
        gm_params: default_av1_gm_params(),
    };
    if frame_is_intra {
        return Ok(gm);
    }
    let prev_params = if primary_ref_frame < 7 {
        let prev_slot = usize::from(ref_frame_idx[usize::from(primary_ref_frame)] & 7);
        if ref_slots[prev_slot].valid {
            ref_slots[prev_slot].gm_params
        } else {
            default_av1_gm_params()
        }
    } else {
        default_av1_gm_params()
    };

    const WARPEDMODEL_PREC_BITS: i32 = 16;
    const GM_ABS_ALPHA_BITS: i32 = 12;
    const GM_ALPHA_PREC_BITS: i32 = 15;
    const GM_ABS_TRANS_ONLY_BITS: i32 = 9;
    const GM_TRANS_ONLY_PREC_BITS: i32 = 3;
    const GM_ABS_TRANS_BITS: i32 = 12;
    const GM_TRANS_PREC_BITS: i32 = 6;

    for (r, prev_row) in prev_params.iter().enumerate().skip(1) {
        // AV1 §5.9.24 `global_motion_params`:
        // 0 => IDENTITY, 11 => ROTZOOM, 101 => TRANSLATION, 100 => AFFINE (`V5`).
        let gm_type = if !br.read_bool()? {
            0u8 // IDENTITY
        } else if br.read_bool()? {
            2u8 // ROTZOOM
        } else if br.read_bool()? {
            1u8 // TRANSLATION
        } else {
            3u8 // AFFINE
        };
        gm.GmType[r] = gm_type;
        if gm_type == 0 {
            continue;
        }
        let read_gm_param = |br: &mut BitReader<'_>,
                             prev: i32,
                             idx: usize,
                             prec_bits: i32,
                             abs_bits: i32|
         -> Result<i32> {
            let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
            let round = if (idx % 3) == 2 {
                1 << WARPEDMODEL_PREC_BITS
            } else {
                0
            };
            let sub = if (idx % 3) == 2 { 1 << prec_bits } else { 0 };
            let mx = 1 << abs_bits;
            let r_val = (prev >> prec_diff) - sub;
            let v = br.read_signed_subexp_with_ref(-mx, mx + 1, r_val)?;
            Ok((v << prec_diff) + round)
        };

        if gm_type == 1 {
            let trans_bits = GM_ABS_TRANS_ONLY_BITS - i32::from(!allow_high_precision_mv);
            let trans_prec = GM_TRANS_ONLY_PREC_BITS - i32::from(!allow_high_precision_mv);
            gm.gm_params[r][0] = read_gm_param(br, prev_row[0], 0, trans_prec, trans_bits)?;
            gm.gm_params[r][1] = read_gm_param(br, prev_row[1], 1, trans_prec, trans_bits)?;
        } else {
            gm.gm_params[r][2] =
                read_gm_param(br, prev_row[2], 2, GM_ALPHA_PREC_BITS, GM_ABS_ALPHA_BITS)?;
            gm.gm_params[r][3] =
                read_gm_param(br, prev_row[3], 3, GM_ALPHA_PREC_BITS, GM_ABS_ALPHA_BITS)?;
            if gm_type == 3 {
                gm.gm_params[r][4] =
                    read_gm_param(br, prev_row[4], 4, GM_ALPHA_PREC_BITS, GM_ABS_ALPHA_BITS)?;
                gm.gm_params[r][5] =
                    read_gm_param(br, prev_row[5], 5, GM_ALPHA_PREC_BITS, GM_ABS_ALPHA_BITS)?;
            } else {
                gm.gm_params[r][4] = -gm.gm_params[r][3];
                gm.gm_params[r][5] = gm.gm_params[r][2];
            }
            gm.gm_params[r][0] =
                read_gm_param(br, prev_row[0], 0, GM_TRANS_PREC_BITS, GM_ABS_TRANS_BITS)?;
            gm.gm_params[r][1] =
                read_gm_param(br, prev_row[1], 1, GM_TRANS_PREC_BITS, GM_ABS_TRANS_BITS)?;
        }
    }
    Ok(gm)
}

fn parse_av1_film_grain(
    br: &mut BitReader<'_>,
    seq: &ParsedAv1SeqHeader,
    show_or_showable: bool,
) -> Result<(native::StdVideoAV1FilmGrain, bool)> {
    let fg = native::StdVideoAV1FilmGrain {
        flags: native::StdVideoAV1FilmGrainFlags::zero(),
        grain_scaling_minus_8: 0,
        ar_coeff_lag: 0,
        ar_coeff_shift_minus_6: 0,
        grain_scale_shift: 0,
        grain_seed: 0,
        film_grain_params_ref_idx: 0,
        num_y_points: 0,
        point_y_value: [0; 14],
        point_y_scaling: [0; 14],
        num_cb_points: 0,
        point_cb_value: [0; 10],
        point_cb_scaling: [0; 10],
        num_cr_points: 0,
        point_cr_value: [0; 10],
        point_cr_scaling: [0; 10],
        ar_coeffs_y_plus_128: [0; 24],
        ar_coeffs_cb_plus_128: [0; 25],
        ar_coeffs_cr_plus_128: [0; 25],
        cb_mult: 0,
        cb_luma_mult: 0,
        cb_offset: 0,
        cr_mult: 0,
        cr_luma_mult: 0,
        cr_offset: 0,
    };
    if !seq.film_grain_params_present || !show_or_showable {
        return Ok((fg, false));
    }
    let apply_grain = br.read_bool()?;
    if apply_grain {
        bail!("AV1 film grain synthesis is unsupported on hardware video decode path.");
    }
    Ok((fg, false))
}

// ===========================================================================
// Annex-B Start Code Splitting + RBSP Unescaping (H.264 & H.265)
// ===========================================================================

/// A single Annex-B NAL unit sliced from `payload`, preserving its start-code
/// byte offset in the original bitstream buffer (`annex_b_offset`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct AnnexBNalu<'a> {
    pub annex_b_offset: usize,
    pub nalu_bytes: &'a [u8],
}

/// Splits an Annex-B byte stream (`00 00 01` or `00 00 00 01` start codes) into
/// individual NAL units with exact byte offsets in `payload`.
pub fn split_annex_b_nalus(payload: &[u8]) -> Result<Vec<AnnexBNalu<'_>>> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + 3 <= payload.len() {
        if payload[i] == 0 && payload[i + 1] == 0 {
            if payload[i + 2] == 1 {
                starts.push((i, i + 3));
                i += 3;
                continue;
            }
            if i + 4 <= payload.len() && payload[i + 2] == 0 && payload[i + 3] == 1 {
                starts.push((i, i + 4));
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    if starts.len() > MAX_NALUS_PER_FRAME {
        bail!("Annex-B frame exceeded {MAX_NALUS_PER_FRAME} NAL units.");
    }
    let mut out = Vec::with_capacity(starts.len());
    for (idx, &(sc_off, data_off)) in starts.iter().enumerate() {
        let end = starts
            .get(idx + 1)
            .map_or(payload.len(), |&(next_sc, _)| next_sc);
        if data_off < end {
            out.push(AnnexBNalu {
                annex_b_offset: sc_off,
                nalu_bytes: &payload[data_off..end],
            });
        }
    }
    Ok(out)
}

/// Removes `00 00 03` emulation-prevention bytes from a NAL payload into RBSP.
pub fn unescape_rbsp(nal_body: &[u8]) -> Vec<u8> {
    let mut rbsp = Vec::with_capacity(nal_body.len());
    let mut zeros = 0u32;
    for &b in nal_body {
        if zeros >= 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        rbsp.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    rbsp
}

// ===========================================================================
// H.264 Annex-B Parser (SPS / PPS / Slice Header)
// ===========================================================================

/// Owned H.264 SPS producing `native::StdVideoH264SequenceParameterSet`.
#[derive(Clone)]
pub struct ParsedH264Sps {
    pub raw_bytes: Vec<u8>,
    pub flags: native::StdVideoH264SpsFlags,
    pub profile_idc: native::StdVideoH264ProfileIdc,
    pub level_idc: native::StdVideoH264LevelIdc,
    pub chroma_format_idc: native::StdVideoH264ChromaFormatIdc,
    pub seq_parameter_set_id: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub log2_max_frame_num_minus4: u8,
    pub pic_order_cnt_type: native::StdVideoH264PocType,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub max_num_ref_frames: u8,
    pub pic_width_in_mbs_minus1: u32,
    pub pic_height_in_map_units_minus1: u32,
    pub frame_crop_left_offset: u32,
    pub frame_crop_right_offset: u32,
    pub frame_crop_top_offset: u32,
    pub frame_crop_bottom_offset: u32,
}

impl ParsedH264Sps {
    pub(crate) fn as_std_sps(&self) -> native::StdVideoH264SequenceParameterSet {
        native::StdVideoH264SequenceParameterSet {
            flags: self.flags,
            profile_idc: self.profile_idc,
            level_idc: self.level_idc,
            chroma_format_idc: self.chroma_format_idc,
            seq_parameter_set_id: self.seq_parameter_set_id,
            bit_depth_luma_minus8: self.bit_depth_luma_minus8,
            bit_depth_chroma_minus8: self.bit_depth_chroma_minus8,
            log2_max_frame_num_minus4: self.log2_max_frame_num_minus4,
            pic_order_cnt_type: self.pic_order_cnt_type,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            log2_max_pic_order_cnt_lsb_minus4: self.log2_max_pic_order_cnt_lsb_minus4,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            max_num_ref_frames: self.max_num_ref_frames,
            reserved1: 0,
            pic_width_in_mbs_minus1: self.pic_width_in_mbs_minus1,
            pic_height_in_map_units_minus1: self.pic_height_in_map_units_minus1,
            frame_crop_left_offset: self.frame_crop_left_offset,
            frame_crop_right_offset: self.frame_crop_right_offset,
            frame_crop_top_offset: self.frame_crop_top_offset,
            frame_crop_bottom_offset: self.frame_crop_bottom_offset,
            reserved2: 0,
            pOffsetForRefFrame: ptr::null(),
            pScalingLists: ptr::null(),
            pSequenceParameterSetVui: ptr::null(),
        }
    }

    pub fn coded_extent(&self) -> (u32, u32) {
        (
            (self.pic_width_in_mbs_minus1 + 1) * 16,
            (self.pic_height_in_map_units_minus1 + 1) * 16,
        )
    }
}

/// Owned H.264 PPS producing `native::StdVideoH264PictureParameterSet`.
#[derive(Clone)]
pub struct ParsedH264Pps {
    pub raw_bytes: Vec<u8>,
    pub pps: native::StdVideoH264PictureParameterSet,
}

/// Unwraps H.264 §8.2.1.1 (POC type 0) and H.265 §8.3.1 `PicOrderCntMsb` +
/// `PicOrderCntVal` from `(prev_msb, prev_lsb, cur_lsb)` across `2^k`
/// wraparound boundaries (`k = log2_max_poc_lsb_minus4 + 4`, `4..=16`).
///
/// Returns `None` when `log2_max_poc_lsb_minus4 > 12`.
pub(crate) fn unwrap_poc_lsb_msb(
    log2_max_poc_lsb_minus4: u8,
    prev_msb: i32,
    prev_lsb: u32,
    cur_lsb: u32,
    is_idr: bool,
) -> Option<(i32, i32)> {
    if log2_max_poc_lsb_minus4 > 12 {
        return None;
    }
    if is_idr {
        return Some((0, cur_lsb as i32));
    }
    let poc_bits = log2_max_poc_lsb_minus4 + 4;
    let max_poc_lsb = 1i64 << poc_bits;
    let prev_msb_i64 = i64::from(prev_msb);
    let prev_lsb_i64 = i64::from(prev_lsb);
    let cur_lsb_i64 = i64::from(cur_lsb);
    let msb = if cur_lsb_i64 < prev_lsb_i64 && (prev_lsb_i64 - cur_lsb_i64) >= (max_poc_lsb / 2) {
        prev_msb_i64.wrapping_add(max_poc_lsb)
    } else if cur_lsb_i64 > prev_lsb_i64 && (cur_lsb_i64 - prev_lsb_i64) > (max_poc_lsb / 2) {
        prev_msb_i64.wrapping_sub(max_poc_lsb)
    } else {
        prev_msb_i64
    };
    Some((msb as i32, msb.wrapping_add(cur_lsb_i64) as i32))
}

/// Unwraps H.264 §8.2.1.3 (POC type 2) `(FrameNumOffset, PicOrderCnt)` across
/// `1 << (log2_max_frame_num_minus4 + 4)` `frame_num` wraparound boundaries.
///
/// Returns `None` when `log2_max_frame_num_minus4 > 12`.
pub(crate) fn unwrap_h264_poc_type2(
    log2_max_frame_num_minus4: u8,
    has_prev_frame: bool,
    prev_frame_num: u16,
    prev_frame_num_offset: i32,
    frame_num: u16,
    is_idr: bool,
    is_reference: bool,
) -> Option<(i32, i32)> {
    if log2_max_frame_num_minus4 > 12 {
        return None;
    }
    let frame_num_bits = log2_max_frame_num_minus4 + 4;
    let max_frame_num = 1i32 << frame_num_bits;
    let frame_num_offset = if is_idr {
        0
    } else if has_prev_frame && frame_num < prev_frame_num {
        prev_frame_num_offset.wrapping_add(max_frame_num)
    } else {
        prev_frame_num_offset
    };
    let poc = if is_idr {
        0
    } else {
        let base = frame_num_offset
            .wrapping_add(i32::from(frame_num))
            .wrapping_mul(2);
        if is_reference {
            base
        } else {
            base.wrapping_sub(1)
        }
    };
    Some((frame_num_offset, poc))
}

#[derive(Clone, Default)]
pub struct H264ParseContext {
    pub sps: Option<ParsedH264Sps>,
    pub pps: Option<ParsedH264Pps>,
    /// H.264 §8.2.1.1 previous reference `PicOrderCntMsb` (POC type 0).
    pub prev_pic_order_cnt_msb: i32,
    /// H.264 §8.2.1.1 previous reference `pic_order_cnt_lsb` (POC type 0).
    pub prev_pic_order_cnt_lsb: u32,
    /// H.264 §8.2.1.3 previous `frame_num` (POC type 2).
    pub prev_frame_num: u16,
    /// H.264 §8.2.1.3 previous `FrameNumOffset` (POC type 2).
    pub prev_frame_num_offset: i32,
    pub has_prev_frame: bool,
}

impl H264ParseContext {
    pub fn reset(&mut self) {
        self.sps = None;
        self.pps = None;
        self.prev_pic_order_cnt_msb = 0;
        self.prev_pic_order_cnt_lsb = 0;
        self.prev_frame_num = 0;
        self.prev_frame_num_offset = 0;
        self.has_prev_frame = false;
    }

    /// Commits POC / `FrameNumOffset` unwrapping state after decoding `frame` (`V2`).
    pub fn commit_frame(&mut self, frame: &ParsedH264Frame) {
        if let Some(sps) = &frame.new_sps {
            self.sps = Some(sps.clone());
        }
        if let Some(pps) = &frame.new_pps {
            self.pps = Some(pps.clone());
        }
        if frame.is_idr {
            self.prev_pic_order_cnt_msb = 0;
            self.prev_pic_order_cnt_lsb = 0;
            self.prev_frame_num = 0;
            self.prev_frame_num_offset = 0;
            self.has_prev_frame = true;
        } else {
            if frame.is_reference {
                self.prev_pic_order_cnt_msb = frame.poc_msb;
                self.prev_pic_order_cnt_lsb = frame.poc_lsb;
            }
            self.prev_frame_num = frame.frame_num;
            self.prev_frame_num_offset = frame.frame_num_offset;
            self.has_prev_frame = true;
        }
    }
}

pub struct ParsedH264Frame {
    pub new_sps: Option<ParsedH264Sps>,
    pub new_pps: Option<ParsedH264Pps>,
    pub std_pic_info: native::StdVideoDecodeH264PictureInfo,
    pub is_idr: bool,
    pub is_reference: bool,
    pub frame_num: u16,
    pub frame_num_offset: i32,
    pub poc_msb: i32,
    pub poc_lsb: u32,
    pub poc: i32,
    pub slice_offsets: Vec<u32>,
}

fn h264_level_from_raw(raw: u32) -> native::StdVideoH264LevelIdc {
    match raw {
        10 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_0,
        11 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_1,
        12 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_2,
        13 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_3,
        20 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_2_0,
        21 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_2_1,
        22 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_2_2,
        30 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_3_0,
        31 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_3_1,
        32 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_3_2,
        40 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_4_0,
        41 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_4_1,
        42 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_4_2,
        50 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_0,
        51 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_1,
        52 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_2,
        60 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_6_0,
        61 => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_6_1,
        _ => native::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_6_2,
    }
}

pub fn parse_h264_sps(nal_body: &[u8]) -> Result<ParsedH264Sps> {
    let rbsp = unescape_rbsp(nal_body);
    let mut br = BitReader::new(&rbsp);
    let profile_idc = br.read_bits(8)?;
    let mut flags = native::StdVideoH264SpsFlags::zero();
    flags.set_constraint_set0_flag(br.read_bits(1)?);
    flags.set_constraint_set1_flag(br.read_bits(1)?);
    flags.set_constraint_set2_flag(br.read_bits(1)?);
    flags.set_constraint_set3_flag(br.read_bits(1)?);
    flags.set_constraint_set4_flag(br.read_bits(1)?);
    flags.set_constraint_set5_flag(br.read_bits(1)?);
    let _reserved = br.read_bits(2)?;
    let level_idc = h264_level_from_raw(br.read_bits(8)?);
    let seq_parameter_set_id = br.read_ue()? as u8;

    let mut chroma_format_idc =
        native::StdVideoH264ChromaFormatIdc_STD_VIDEO_H264_CHROMA_FORMAT_IDC_420;
    let mut bit_depth_luma_minus8 = 0u8;
    let mut bit_depth_chroma_minus8 = 0u8;
    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134
    ) {
        chroma_format_idc = br.read_ue()?;
        if chroma_format_idc == 3 {
            flags.set_separate_colour_plane_flag(br.read_bits(1)?);
        }
        bit_depth_luma_minus8 = br.read_ue()? as u8;
        bit_depth_chroma_minus8 = br.read_ue()? as u8;
        flags.set_qpprime_y_zero_transform_bypass_flag(br.read_bits(1)?);
        let seq_scaling = br.read_bool()?;
        if seq_scaling {
            bail!("H.264 custom SPS scaling lists are unsupported.");
        }
    }

    let log2_max_frame_num_minus4 = br.read_ue()?.min(12) as u8;
    let pic_order_cnt_type = br.read_ue()?;
    let mut log2_max_pic_order_cnt_lsb_minus4 = 0u8;
    if pic_order_cnt_type == 0 {
        log2_max_pic_order_cnt_lsb_minus4 = br.read_ue()?.min(12) as u8;
    } else if pic_order_cnt_type == 1 {
        flags.set_delta_pic_order_always_zero_flag(br.read_bits(1)?);
        let _offset_non_ref = br.read_se()?;
        let _offset_top_bot = br.read_se()?;
        let cycle_len = br.read_ue()?.min(255);
        for _ in 0..cycle_len {
            let _ = br.read_se()?;
        }
    }
    let max_num_ref_frames = br.read_ue()?.min(16) as u8;
    flags.set_gaps_in_frame_num_value_allowed_flag(br.read_bits(1)?);
    let pic_width_in_mbs_minus1 = br.read_ue()?;
    let pic_height_in_map_units_minus1 = br.read_ue()?;
    if pic_width_in_mbs_minus1
        .checked_add(1)
        .and_then(|v| v.checked_mul(16))
        .is_none()
        || pic_height_in_map_units_minus1
            .checked_add(1)
            .and_then(|v| v.checked_mul(16))
            .is_none()
    {
        bail!(
            "H.264 SPS coded dimensions overflow u32 ({pic_width_in_mbs_minus1}, {pic_height_in_map_units_minus1})."
        );
    }
    let frame_mbs_only = br.read_bool()?;
    flags.set_frame_mbs_only_flag(u32::from(frame_mbs_only));
    if !frame_mbs_only {
        flags.set_mb_adaptive_frame_field_flag(br.read_bits(1)?);
    }
    flags.set_direct_8x8_inference_flag(br.read_bits(1)?);
    let frame_cropping = br.read_bool()?;
    flags.set_frame_cropping_flag(u32::from(frame_cropping));
    let (crop_l, crop_r, crop_t, crop_b) = if frame_cropping {
        (br.read_ue()?, br.read_ue()?, br.read_ue()?, br.read_ue()?)
    } else {
        (0, 0, 0, 0)
    };

    Ok(ParsedH264Sps {
        raw_bytes: nal_body.to_vec(),
        flags,
        profile_idc,
        level_idc,
        chroma_format_idc,
        seq_parameter_set_id,
        bit_depth_luma_minus8,
        bit_depth_chroma_minus8,
        log2_max_frame_num_minus4,
        pic_order_cnt_type,
        log2_max_pic_order_cnt_lsb_minus4,
        max_num_ref_frames,
        pic_width_in_mbs_minus1,
        pic_height_in_map_units_minus1,
        frame_crop_left_offset: crop_l,
        frame_crop_right_offset: crop_r,
        frame_crop_top_offset: crop_t,
        frame_crop_bottom_offset: crop_b,
    })
}

pub fn parse_h264_pps(nal_body: &[u8]) -> Result<ParsedH264Pps> {
    let rbsp = unescape_rbsp(nal_body);
    let mut br = BitReader::new(&rbsp);
    let pic_parameter_set_id = br.read_ue()? as u8;
    let seq_parameter_set_id = br.read_ue()? as u8;
    let mut flags = native::StdVideoH264PpsFlags::zero();
    flags.set_entropy_coding_mode_flag(br.read_bits(1)?);
    flags.set_bottom_field_pic_order_in_frame_present_flag(br.read_bits(1)?);
    let num_slice_groups_minus1 = br.read_ue()?;
    if num_slice_groups_minus1 != 0 {
        bail!("H.264 FMO (num_slice_groups_minus1 > 0) is unsupported.");
    }
    let num_ref_idx_l0_default_active_minus1 = br.read_ue()?.min(31) as u8;
    let num_ref_idx_l1_default_active_minus1 = br.read_ue()?.min(31) as u8;
    flags.set_weighted_pred_flag(br.read_bits(1)?);
    let weighted_bipred_idc = br.read_bits(2)?;
    let pic_init_qp_minus26 = br.read_se()? as i8;
    let pic_init_qs_minus26 = br.read_se()? as i8;
    let chroma_qp_index_offset = br.read_se()? as i8;
    flags.set_deblocking_filter_control_present_flag(br.read_bits(1)?);
    flags.set_constrained_intra_pred_flag(br.read_bits(1)?);
    flags.set_redundant_pic_cnt_present_flag(br.read_bits(1)?);
    let mut second_chroma_qp_index_offset = chroma_qp_index_offset;
    if br.more_rbsp_data() {
        flags.set_transform_8x8_mode_flag(br.read_bits(1)?);
        let pic_scaling = br.read_bool()?;
        if pic_scaling {
            bail!("H.264 custom PPS scaling lists are unsupported.");
        }
        second_chroma_qp_index_offset = br.read_se()? as i8;
    }

    Ok(ParsedH264Pps {
        raw_bytes: nal_body.to_vec(),
        pps: native::StdVideoH264PictureParameterSet {
            flags,
            seq_parameter_set_id,
            pic_parameter_set_id,
            num_ref_idx_l0_default_active_minus1,
            num_ref_idx_l1_default_active_minus1,
            weighted_bipred_idc,
            pic_init_qp_minus26,
            pic_init_qs_minus26,
            chroma_qp_index_offset,
            second_chroma_qp_index_offset,
            pScalingLists: ptr::null(),
        },
    })
}

/// Parses an H.264 Annex-B access unit into SPS/PPS updates, picture info, and
/// slice byte offsets relative to `payload`.
pub fn parse_h264_access_unit(payload: &[u8], ctx: &H264ParseContext) -> Result<ParsedH264Frame> {
    let nalus = split_annex_b_nalus(payload)?;
    let mut new_sps = None;
    let mut new_pps = None;
    let mut slice_offsets = Vec::new();
    let mut first_slice: Option<(bool, bool, bool, u8, u16, u16, i32, i32, u32, i32)> = None;

    for nalu in nalus {
        let hdr = *nalu
            .nalu_bytes
            .first()
            .context(loc!(), "Empty H.264 NAL unit.")?;
        let nal_ref_idc = (hdr >> 5) & 0x03;
        let nal_type = hdr & 0x1F;
        let body = &nalu.nalu_bytes[1..];
        match nal_type {
            7 => {
                new_sps = Some(parse_h264_sps(body)?);
            },
            8 => {
                new_pps = Some(parse_h264_pps(body)?);
            },
            1 | 5 => {
                slice_offsets.push(
                    u32::try_from(nalu.annex_b_offset)
                        .context(loc!(), "H.264 slice offset exceeds u32.")?,
                );
                if first_slice.is_none() {
                    let sps = new_sps
                        .as_ref()
                        .or(ctx.sps.as_ref())
                        .context(loc!(), "H.264 slice arrived before SPS.")?;
                    let rbsp = unescape_rbsp(body);
                    let mut br = BitReader::new(&rbsp);
                    let _first_mb = br.read_ue()?;
                    let slice_type = br.read_ue()? % 5;
                    let is_intra = slice_type == 2 || slice_type == 4;
                    let pps_id = br.read_ue()? as u8;
                    if sps.log2_max_frame_num_minus4 > 12 {
                        bail!("Invalid H.264 log2_max_frame_num_minus4.");
                    }
                    let frame_num_bits = sps.log2_max_frame_num_minus4 + 4;
                    let frame_num = br.read_bits(frame_num_bits)? as u16;
                    if sps.flags.frame_mbs_only_flag() == 0 {
                        let field_pic_flag = br.read_bool()?;
                        if field_pic_flag {
                            let _bottom_field_flag = br.read_bool()?;
                        }
                    }
                    let is_idr = nal_type == 5;
                    let is_reference = nal_ref_idc != 0;
                    let idr_pic_id = if is_idr { br.read_ue()? as u16 } else { 0 };
                    let mut frame_num_offset = 0i32;
                    let mut poc_msb = 0i32;
                    let mut poc_lsb = 0u32;
                    let poc = if sps.pic_order_cnt_type == 0 {
                        if sps.log2_max_pic_order_cnt_lsb_minus4 > 12 {
                            bail!("Invalid H.264 log2_max_pic_order_cnt_lsb_minus4.");
                        }
                        let poc_bits = sps.log2_max_pic_order_cnt_lsb_minus4 + 4;
                        poc_lsb = br.read_bits(poc_bits)?;
                        let (msb, unwrapped_poc) = unwrap_poc_lsb_msb(
                            sps.log2_max_pic_order_cnt_lsb_minus4,
                            ctx.prev_pic_order_cnt_msb,
                            ctx.prev_pic_order_cnt_lsb,
                            poc_lsb,
                            is_idr,
                        )
                        .expect("validated log2_max_pic_order_cnt_lsb_minus4 <= 12");
                        poc_msb = msb;
                        unwrapped_poc
                    } else if sps.pic_order_cnt_type == 2 {
                        let (offset, unwrapped_poc) = unwrap_h264_poc_type2(
                            sps.log2_max_frame_num_minus4,
                            ctx.has_prev_frame,
                            ctx.prev_frame_num,
                            ctx.prev_frame_num_offset,
                            frame_num,
                            is_idr,
                            is_reference,
                        )
                        .expect("validated log2_max_frame_num_minus4 <= 12");
                        frame_num_offset = offset;
                        unwrapped_poc
                    } else {
                        0
                    };
                    first_slice = Some((
                        is_idr,
                        is_reference,
                        is_intra,
                        pps_id,
                        frame_num,
                        idr_pic_id,
                        frame_num_offset,
                        poc_msb,
                        poc_lsb,
                        poc,
                    ));
                }
            },
            _ => {},
        }
    }

    let (
        is_idr,
        is_reference,
        is_intra,
        pps_id,
        frame_num,
        idr_pic_id,
        frame_num_offset,
        poc_msb,
        poc_lsb,
        poc,
    ) = first_slice.context(loc!(), "H.264 access unit contained no VCL slice NAL unit.")?;
    let sps = new_sps
        .as_ref()
        .or(ctx.sps.as_ref())
        .context(loc!(), "H.264 SPS missing.")?;
    let mut pic_flags = native::StdVideoDecodeH264PictureInfoFlags::zero();
    pic_flags.set_IdrPicFlag(u32::from(is_idr));
    pic_flags.set_is_reference(u32::from(is_reference));
    pic_flags.set_is_intra(u32::from(is_intra));
    let std_pic_info = native::StdVideoDecodeH264PictureInfo {
        flags: pic_flags,
        seq_parameter_set_id: sps.seq_parameter_set_id,
        pic_parameter_set_id: pps_id,
        reserved1: 0,
        reserved2: 0,
        frame_num,
        idr_pic_id,
        PicOrderCnt: [poc, poc],
    };

    Ok(ParsedH264Frame {
        new_sps,
        new_pps,
        std_pic_info,
        is_idr,
        is_reference,
        frame_num,
        frame_num_offset,
        poc_msb,
        poc_lsb,
        poc,
        slice_offsets,
    })
}

// ===========================================================================
// H.265 Annex-B Parser (VPS / SPS / PPS / Slice Segment Header)
// ===========================================================================

#[derive(Clone)]
pub struct ParsedH265Vps {
    pub(crate) raw_bytes: Vec<u8>,
    pub(crate) flags: native::StdVideoH265VpsFlags,
    pub(crate) vps_id: u8,
    pub(crate) max_sub_layers_minus1: u8,
    pub(crate) ptl: native::StdVideoH265ProfileTierLevel,
    pub(crate) dpb_mgr: native::StdVideoH265DecPicBufMgr,
}

impl ParsedH265Vps {
    pub(crate) fn as_std_vps(&self) -> native::StdVideoH265VideoParameterSet {
        native::StdVideoH265VideoParameterSet {
            flags: self.flags,
            vps_video_parameter_set_id: self.vps_id,
            vps_max_sub_layers_minus1: self.max_sub_layers_minus1,
            reserved1: 0,
            reserved2: 0,
            vps_num_units_in_tick: 0,
            vps_time_scale: 0,
            vps_num_ticks_poc_diff_one_minus1: 0,
            reserved3: 0,
            pDecPicBufMgr: ptr::from_ref(&self.dpb_mgr),
            pHrdParameters: ptr::null(),
            pProfileTierLevel: ptr::from_ref(&self.ptl),
        }
    }
}

#[derive(Clone)]
pub struct ParsedH265Sps {
    pub raw_bytes: Vec<u8>,
    pub flags: native::StdVideoH265SpsFlags,
    pub chroma_format_idc: native::StdVideoH265ChromaFormatIdc,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub(crate) sps_video_parameter_set_id: u8,
    pub(crate) sps_max_sub_layers_minus1: u8,
    pub(crate) sps_seq_parameter_set_id: u8,
    pub(crate) bit_depth_luma_minus8: u8,
    pub(crate) bit_depth_chroma_minus8: u8,
    pub(crate) log2_max_pic_order_cnt_lsb_minus4: u8,
    pub(crate) log2_min_luma_coding_block_size_minus3: u8,
    pub(crate) log2_diff_max_min_luma_coding_block_size: u8,
    pub(crate) log2_min_luma_transform_block_size_minus2: u8,
    pub(crate) log2_diff_max_min_luma_transform_block_size: u8,
    pub(crate) max_transform_hierarchy_depth_inter: u8,
    pub(crate) max_transform_hierarchy_depth_intra: u8,
    pub(crate) conf_win_left_offset: u32,
    pub(crate) conf_win_right_offset: u32,
    pub(crate) conf_win_top_offset: u32,
    pub(crate) conf_win_bottom_offset: u32,
    pub(crate) ptl: native::StdVideoH265ProfileTierLevel,
    pub(crate) dpb_mgr: native::StdVideoH265DecPicBufMgr,
    pub(crate) short_term_rps: Vec<native::StdVideoH265ShortTermRefPicSet>,
}

impl ParsedH265Sps {
    pub(crate) fn as_std_sps(&self) -> native::StdVideoH265SequenceParameterSet {
        native::StdVideoH265SequenceParameterSet {
            flags: self.flags,
            chroma_format_idc: self.chroma_format_idc,
            pic_width_in_luma_samples: self.pic_width_in_luma_samples,
            pic_height_in_luma_samples: self.pic_height_in_luma_samples,
            sps_video_parameter_set_id: self.sps_video_parameter_set_id,
            sps_max_sub_layers_minus1: self.sps_max_sub_layers_minus1,
            sps_seq_parameter_set_id: self.sps_seq_parameter_set_id,
            bit_depth_luma_minus8: self.bit_depth_luma_minus8,
            bit_depth_chroma_minus8: self.bit_depth_chroma_minus8,
            log2_max_pic_order_cnt_lsb_minus4: self.log2_max_pic_order_cnt_lsb_minus4,
            log2_min_luma_coding_block_size_minus3: self.log2_min_luma_coding_block_size_minus3,
            log2_diff_max_min_luma_coding_block_size: self.log2_diff_max_min_luma_coding_block_size,
            log2_min_luma_transform_block_size_minus2: self
                .log2_min_luma_transform_block_size_minus2,
            log2_diff_max_min_luma_transform_block_size: self
                .log2_diff_max_min_luma_transform_block_size,
            max_transform_hierarchy_depth_inter: self.max_transform_hierarchy_depth_inter,
            max_transform_hierarchy_depth_intra: self.max_transform_hierarchy_depth_intra,
            num_short_term_ref_pic_sets: self.short_term_rps.len() as u8,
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
            conf_win_left_offset: self.conf_win_left_offset,
            conf_win_right_offset: self.conf_win_right_offset,
            conf_win_top_offset: self.conf_win_top_offset,
            conf_win_bottom_offset: self.conf_win_bottom_offset,
            pProfileTierLevel: ptr::from_ref(&self.ptl),
            pDecPicBufMgr: ptr::from_ref(&self.dpb_mgr),
            pScalingLists: ptr::null(),
            pShortTermRefPicSet: if self.short_term_rps.is_empty() {
                ptr::null()
            } else {
                self.short_term_rps.as_ptr()
            },
            pLongTermRefPicsSps: ptr::null(),
            pSequenceParameterSetVui: ptr::null(),
            pPredictorPaletteEntries: ptr::null(),
        }
    }
}

#[derive(Clone)]
pub struct ParsedH265Pps {
    pub raw_bytes: Vec<u8>,
    pub pps: native::StdVideoH265PictureParameterSet,
    pub num_extra_slice_header_bits: u8,
    pub output_flag_present: bool,
}

#[derive(Clone, Default)]
pub struct H265ParseContext {
    pub vps: Option<ParsedH265Vps>,
    pub sps: Option<ParsedH265Sps>,
    pub pps: Option<ParsedH265Pps>,
    /// HEVC §8.3.1 `prevPicOrderCntMsb` from the last TemporalId 0 non-RASL/RADL/SLNR picture.
    pub prev_tid0_pic_order_cnt_msb: i32,
    /// HEVC §8.3.1 `prevPicOrderCntLsb` from the last TemporalId 0 non-RASL/RADL/SLNR picture.
    pub prev_tid0_pic_order_cnt_lsb: u32,
    pub has_prev_tid0: bool,
}

impl H265ParseContext {
    pub fn reset(&mut self) {
        self.vps = None;
        self.sps = None;
        self.pps = None;
        self.prev_tid0_pic_order_cnt_msb = 0;
        self.prev_tid0_pic_order_cnt_lsb = 0;
        self.has_prev_tid0 = false;
    }

    /// Commits HEVC §8.3.1 POC MSB/LSB unwrapping state after decoding `frame` (`V2`).
    pub fn commit_frame(&mut self, frame: &ParsedH265Frame) {
        if let Some(vps) = &frame.new_vps {
            self.vps = Some(vps.clone());
        }
        if let Some(sps) = &frame.new_sps {
            self.sps = Some(sps.clone());
        }
        if let Some(pps) = &frame.new_pps {
            self.pps = Some(pps.clone());
        }
        if frame.is_idr {
            self.prev_tid0_pic_order_cnt_msb = 0;
            self.prev_tid0_pic_order_cnt_lsb = 0;
            self.has_prev_tid0 = true;
        } else if frame.updates_tid0_poc {
            self.prev_tid0_pic_order_cnt_msb = frame.poc_msb;
            self.prev_tid0_pic_order_cnt_lsb = frame.poc_lsb;
            self.has_prev_tid0 = true;
        }
    }
}

pub struct ParsedH265Frame {
    pub new_vps: Option<ParsedH265Vps>,
    pub new_sps: Option<ParsedH265Sps>,
    pub new_pps: Option<ParsedH265Pps>,
    pub std_pic_info: native::StdVideoDecodeH265PictureInfo,
    pub is_idr: bool,
    pub is_reference: bool,
    pub updates_tid0_poc: bool,
    pub poc_msb: i32,
    pub poc_lsb: u32,
    pub poc: i32,
    /// Active `RefPicSetStCurrBefore` POCs decoded from the slice's short-term RPS (`V3`).
    pub rps_curr_before_pocs: Vec<i32>,
    /// Active `RefPicSetStCurrAfter` POCs decoded from the slice's short-term RPS (`V3`).
    pub rps_curr_after_pocs: Vec<i32>,
    /// Active `RefPicSetStFoll` POCs decoded from the slice's short-term RPS (`V3`).
    pub rps_foll_pocs: Vec<i32>,
    /// `true` when `rps_*_pocs` came from an explicit non-inter-predicted short-term RPS.
    pub has_explicit_rps: bool,
    pub slice_segment_offsets: Vec<u32>,
}

fn h265_level_from_raw(raw: u32) -> native::StdVideoH265LevelIdc {
    match raw {
        30 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_1_0,
        60 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_0,
        63 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_2_1,
        90 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_0,
        93 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_1,
        120 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_0,
        123 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1,
        150 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_0,
        153 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1,
        156 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_2,
        180 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_0,
        183 => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_1,
        _ => native::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2,
    }
}

fn parse_h265_ptl(
    br: &mut BitReader<'_>,
    max_sub_layers_minus1: u8,
) -> Result<native::StdVideoH265ProfileTierLevel> {
    let _profile_space = br.read_bits(2)?;
    let tier = br.read_bits(1)?;
    let profile_idc = br.read_bits(5)?;
    let _compat_flags = br.read_bits(32)?;
    let progressive = br.read_bits(1)?;
    let interlaced = br.read_bits(1)?;
    let non_packed = br.read_bits(1)?;
    let frame_only = br.read_bits(1)?;
    br.skip_bits(44)?;
    let level_idc = h265_level_from_raw(br.read_bits(8)?);

    let sub = usize::from(max_sub_layers_minus1);
    let mut sub_profile = [false; 8];
    let mut sub_level = [false; 8];
    for i in 0..sub {
        sub_profile[i] = br.read_bool()?;
        sub_level[i] = br.read_bool()?;
    }
    if sub > 0 {
        for _ in sub..8 {
            br.skip_bits(2)?;
        }
    }
    for i in 0..sub {
        if sub_profile[i] {
            br.skip_bits(88)?;
        }
        if sub_level[i] {
            br.skip_bits(8)?;
        }
    }
    let mut flags = native::StdVideoH265ProfileTierLevelFlags::zero();
    flags.set_general_tier_flag(tier);
    flags.set_general_progressive_source_flag(progressive);
    flags.set_general_interlaced_source_flag(interlaced);
    flags.set_general_non_packed_constraint_flag(non_packed);
    flags.set_general_frame_only_constraint_flag(frame_only);
    Ok(native::StdVideoH265ProfileTierLevel {
        flags,
        general_profile_idc: profile_idc,
        general_level_idc: level_idc,
    })
}

fn parse_h265_short_term_rps(
    br: &mut BitReader<'_>,
    st_rps_idx: usize,
    num_short_term_rps: usize,
) -> Result<native::StdVideoH265ShortTermRefPicSet> {
    let mut rps = native::StdVideoH265ShortTermRefPicSet {
        flags: native::StdVideoH265ShortTermRefPicSetFlags::zero(),
        delta_idx_minus1: 0,
        use_delta_flag: 0,
        abs_delta_rps_minus1: 0,
        used_by_curr_pic_flag: 0,
        used_by_curr_pic_s0_flag: 0,
        used_by_curr_pic_s1_flag: 0,
        reserved1: 0,
        reserved2: 0,
        reserved3: 0,
        num_negative_pics: 0,
        num_positive_pics: 0,
        delta_poc_s0_minus1: [0; 16],
        delta_poc_s1_minus1: [0; 16],
    };
    let inter_pred = if st_rps_idx != 0 {
        br.read_bool()?
    } else {
        false
    };
    if inter_pred {
        if st_rps_idx == num_short_term_rps {
            rps.delta_idx_minus1 = br.read_ue()?;
        }
        rps.flags.set_inter_ref_pic_set_prediction_flag(1);
        rps.flags.set_delta_rps_sign(br.read_bits(1)?);
        rps.abs_delta_rps_minus1 = br.read_ue()? as u16;
        // Minimal conservative handling; inline explicit RPS is used for low-delay IPPP.
        return Ok(rps);
    }
    let num_neg = br.read_ue()?.min(16) as u8;
    let num_pos = br.read_ue()?.min(16) as u8;
    rps.num_negative_pics = num_neg;
    rps.num_positive_pics = num_pos;
    for i in 0..usize::from(num_neg) {
        rps.delta_poc_s0_minus1[i] = br.read_ue()? as u16;
        if br.read_bool()? {
            rps.used_by_curr_pic_s0_flag |= 1u16 << i;
        }
    }
    for i in 0..usize::from(num_pos) {
        rps.delta_poc_s1_minus1[i] = br.read_ue()? as u16;
        if br.read_bool()? {
            rps.used_by_curr_pic_s1_flag |= 1u16 << i;
        }
    }
    Ok(rps)
}

pub fn parse_h265_vps(nal_body: &[u8]) -> Result<ParsedH265Vps> {
    let rbsp = unescape_rbsp(nal_body);
    let mut br = BitReader::new(&rbsp);
    let vps_id = br.read_bits(4)? as u8;
    let _base_internal = br.read_bits(2)?;
    let _max_layers_minus1 = br.read_bits(6)?;
    let max_sub_layers_minus1 = br.read_bits(3)?.min(6) as u8;
    let temporal_nesting = br.read_bits(1)?;
    let _reserved = br.read_bits(16)?;
    let ptl = parse_h265_ptl(&mut br, max_sub_layers_minus1)?;
    let sub_layer_ordering = br.read_bool()?;
    let mut dpb_mgr = native::StdVideoH265DecPicBufMgr {
        max_latency_increase_plus1: [0; 7],
        max_dec_pic_buffering_minus1: [0; 7],
        max_num_reorder_pics: [0; 7],
    };
    let start = if sub_layer_ordering {
        0
    } else {
        usize::from(max_sub_layers_minus1)
    };
    for i in start..=usize::from(max_sub_layers_minus1) {
        dpb_mgr.max_dec_pic_buffering_minus1[i] = br.read_ue()? as u8;
        dpb_mgr.max_num_reorder_pics[i] = br.read_ue()? as u8;
        dpb_mgr.max_latency_increase_plus1[i] = br.read_ue()?;
    }
    let mut flags = native::StdVideoH265VpsFlags::zero();
    flags.set_vps_temporal_id_nesting_flag(temporal_nesting);
    flags.set_vps_sub_layer_ordering_info_present_flag(u32::from(sub_layer_ordering));
    Ok(ParsedH265Vps {
        raw_bytes: nal_body.to_vec(),
        flags,
        vps_id,
        max_sub_layers_minus1,
        ptl,
        dpb_mgr,
    })
}

pub fn parse_h265_sps(nal_body: &[u8]) -> Result<ParsedH265Sps> {
    let rbsp = unescape_rbsp(nal_body);
    let mut br = BitReader::new(&rbsp);
    let sps_video_parameter_set_id = br.read_bits(4)? as u8;
    let sps_max_sub_layers_minus1 = br.read_bits(3)?.min(6) as u8;
    let temporal_nesting = br.read_bits(1)?;
    let ptl = parse_h265_ptl(&mut br, sps_max_sub_layers_minus1)?;
    let sps_seq_parameter_set_id = br.read_ue()? as u8;
    let chroma_format_idc = br.read_ue()?;
    let mut flags = native::StdVideoH265SpsFlags::zero();
    flags.set_sps_temporal_id_nesting_flag(temporal_nesting);
    if chroma_format_idc == 3 {
        flags.set_separate_colour_plane_flag(br.read_bits(1)?);
    }
    let pic_width_in_luma_samples = br.read_ue()?;
    let pic_height_in_luma_samples = br.read_ue()?;
    if pic_width_in_luma_samples == 0 || pic_height_in_luma_samples == 0 {
        bail!(
            "H.265 SPS picture dimensions must be non-zero ({pic_width_in_luma_samples}x{pic_height_in_luma_samples})."
        );
    }
    let conf_win = br.read_bool()?;
    flags.set_conformance_window_flag(u32::from(conf_win));
    let (conf_l, conf_r, conf_t, conf_b) = if conf_win {
        (br.read_ue()?, br.read_ue()?, br.read_ue()?, br.read_ue()?)
    } else {
        (0, 0, 0, 0)
    };
    let bit_depth_luma_minus8 = br.read_ue()? as u8;
    let bit_depth_chroma_minus8 = br.read_ue()? as u8;
    let log2_max_pic_order_cnt_lsb_minus4 = br.read_ue()?.min(12) as u8;
    let sub_layer_ordering = br.read_bool()?;
    flags.set_sps_sub_layer_ordering_info_present_flag(u32::from(sub_layer_ordering));
    let mut dpb_mgr = native::StdVideoH265DecPicBufMgr {
        max_latency_increase_plus1: [0; 7],
        max_dec_pic_buffering_minus1: [0; 7],
        max_num_reorder_pics: [0; 7],
    };
    let start = if sub_layer_ordering {
        0
    } else {
        usize::from(sps_max_sub_layers_minus1)
    };
    for i in start..=usize::from(sps_max_sub_layers_minus1) {
        dpb_mgr.max_dec_pic_buffering_minus1[i] = br.read_ue()? as u8;
        dpb_mgr.max_num_reorder_pics[i] = br.read_ue()? as u8;
        dpb_mgr.max_latency_increase_plus1[i] = br.read_ue()?;
    }
    let log2_min_luma_coding_block_size_minus3 = br.read_ue()? as u8;
    let log2_diff_max_min_luma_coding_block_size = br.read_ue()? as u8;
    let log2_min_luma_transform_block_size_minus2 = br.read_ue()? as u8;
    let log2_diff_max_min_luma_transform_block_size = br.read_ue()? as u8;
    let max_transform_hierarchy_depth_inter = br.read_ue()? as u8;
    let max_transform_hierarchy_depth_intra = br.read_ue()? as u8;
    let scaling_list_enabled = br.read_bool()?;
    flags.set_scaling_list_enabled_flag(u32::from(scaling_list_enabled));
    if scaling_list_enabled && br.read_bool()? {
        bail!("H.265 custom SPS scaling list data is unsupported.");
    }
    flags.set_amp_enabled_flag(br.read_bits(1)?);
    flags.set_sample_adaptive_offset_enabled_flag(br.read_bits(1)?);
    let pcm_enabled = br.read_bool()?;
    flags.set_pcm_enabled_flag(u32::from(pcm_enabled));
    if pcm_enabled {
        let _ = br.read_bits(4)?;
        let _ = br.read_bits(4)?;
        let _ = br.read_ue()?;
        let _ = br.read_ue()?;
        flags.set_pcm_loop_filter_disabled_flag(br.read_bits(1)?);
    }
    let num_st_rps = br.read_ue()?.min(64) as usize;
    let mut short_term_rps = Vec::with_capacity(num_st_rps);
    for idx in 0..num_st_rps {
        short_term_rps.push(parse_h265_short_term_rps(&mut br, idx, num_st_rps)?);
    }
    let lt_present = br.read_bool()?;
    flags.set_long_term_ref_pics_present_flag(u32::from(lt_present));
    if lt_present {
        let num_lt = br.read_ue()?.min(32);
        let poc_bits = usize::from(log2_max_pic_order_cnt_lsb_minus4) + 4;
        for _ in 0..num_lt {
            br.skip_bits(poc_bits + 1)?;
        }
    }
    flags.set_sps_temporal_mvp_enabled_flag(br.read_bits(1)?);
    flags.set_strong_intra_smoothing_enabled_flag(br.read_bits(1)?);

    Ok(ParsedH265Sps {
        raw_bytes: nal_body.to_vec(),
        flags,
        chroma_format_idc,
        pic_width_in_luma_samples,
        pic_height_in_luma_samples,
        sps_video_parameter_set_id,
        sps_max_sub_layers_minus1,
        sps_seq_parameter_set_id,
        bit_depth_luma_minus8,
        bit_depth_chroma_minus8,
        log2_max_pic_order_cnt_lsb_minus4,
        log2_min_luma_coding_block_size_minus3,
        log2_diff_max_min_luma_coding_block_size,
        log2_min_luma_transform_block_size_minus2,
        log2_diff_max_min_luma_transform_block_size,
        max_transform_hierarchy_depth_inter,
        max_transform_hierarchy_depth_intra,
        conf_win_left_offset: conf_l,
        conf_win_right_offset: conf_r,
        conf_win_top_offset: conf_t,
        conf_win_bottom_offset: conf_b,
        ptl,
        dpb_mgr,
        short_term_rps,
    })
}

pub fn parse_h265_pps(nal_body: &[u8]) -> Result<ParsedH265Pps> {
    let rbsp = unescape_rbsp(nal_body);
    let mut br = BitReader::new(&rbsp);
    let pps_id = br.read_ue()? as u8;
    let sps_id = br.read_ue()? as u8;
    let mut flags = native::StdVideoH265PpsFlags::zero();
    let dependent_slice_segments_enabled = br.read_bool()?;
    flags.set_dependent_slice_segments_enabled_flag(u32::from(dependent_slice_segments_enabled));
    let output_flag_present = br.read_bool()?;
    flags.set_output_flag_present_flag(u32::from(output_flag_present));
    let num_extra_slice_header_bits = br.read_bits(3)? as u8;
    flags.set_sign_data_hiding_enabled_flag(br.read_bits(1)?);
    flags.set_cabac_init_present_flag(br.read_bits(1)?);
    let num_ref_idx_l0_default_active_minus1 = br.read_ue()?.min(14) as u8;
    let num_ref_idx_l1_default_active_minus1 = br.read_ue()?.min(14) as u8;
    let init_qp_minus26 = br.read_se()? as i8;
    flags.set_constrained_intra_pred_flag(br.read_bits(1)?);
    flags.set_transform_skip_enabled_flag(br.read_bits(1)?);
    let cu_qp_delta_enabled = br.read_bool()?;
    flags.set_cu_qp_delta_enabled_flag(u32::from(cu_qp_delta_enabled));
    let diff_cu_qp_delta_depth = if cu_qp_delta_enabled {
        br.read_ue()? as u8
    } else {
        0
    };
    let pps_cb_qp_offset = br.read_se()? as i8;
    let pps_cr_qp_offset = br.read_se()? as i8;
    flags.set_pps_slice_chroma_qp_offsets_present_flag(br.read_bits(1)?);
    flags.set_weighted_pred_flag(br.read_bits(1)?);
    flags.set_weighted_bipred_flag(br.read_bits(1)?);
    flags.set_transquant_bypass_enabled_flag(br.read_bits(1)?);
    let tiles_enabled = br.read_bool()?;
    flags.set_tiles_enabled_flag(u32::from(tiles_enabled));
    flags.set_entropy_coding_sync_enabled_flag(br.read_bits(1)?);
    let mut num_tile_columns_minus1 = 0u8;
    let mut num_tile_rows_minus1 = 0u8;
    let mut column_width_minus1 = [0u16; 19];
    let mut row_height_minus1 = [0u16; 21];
    if tiles_enabled {
        num_tile_columns_minus1 = br.read_ue()?.min(18) as u8;
        num_tile_rows_minus1 = br.read_ue()?.min(20) as u8;
        let uniform = br.read_bool()?;
        flags.set_uniform_spacing_flag(u32::from(uniform));
        if !uniform {
            for col in column_width_minus1
                .iter_mut()
                .take(usize::from(num_tile_columns_minus1))
            {
                *col = br.read_ue()? as u16;
            }
            for row in row_height_minus1
                .iter_mut()
                .take(usize::from(num_tile_rows_minus1))
            {
                *row = br.read_ue()? as u16;
            }
        }
        flags.set_loop_filter_across_tiles_enabled_flag(br.read_bits(1)?);
    }
    flags.set_pps_loop_filter_across_slices_enabled_flag(br.read_bits(1)?);
    let deblocking_control = br.read_bool()?;
    flags.set_deblocking_filter_control_present_flag(u32::from(deblocking_control));
    let mut pps_beta_offset_div2 = 0i8;
    let mut pps_tc_offset_div2 = 0i8;
    if deblocking_control {
        flags.set_deblocking_filter_override_enabled_flag(br.read_bits(1)?);
        let disabled = br.read_bool()?;
        flags.set_pps_deblocking_filter_disabled_flag(u32::from(disabled));
        if !disabled {
            pps_beta_offset_div2 = br.read_se()? as i8;
            pps_tc_offset_div2 = br.read_se()? as i8;
        }
    }
    let pps_scaling_list = br.read_bool()?;
    flags.set_pps_scaling_list_data_present_flag(u32::from(pps_scaling_list));
    if pps_scaling_list {
        bail!("H.265 custom PPS scaling list data is unsupported.");
    }
    flags.set_lists_modification_present_flag(br.read_bits(1)?);
    let log2_parallel_merge_level_minus2 = br.read_ue()?.min(4) as u8;
    flags.set_slice_segment_header_extension_present_flag(br.read_bits(1)?);

    Ok(ParsedH265Pps {
        raw_bytes: nal_body.to_vec(),
        pps: native::StdVideoH265PictureParameterSet {
            flags,
            pps_pic_parameter_set_id: pps_id,
            pps_seq_parameter_set_id: sps_id,
            sps_video_parameter_set_id: 0,
            num_extra_slice_header_bits,
            num_ref_idx_l0_default_active_minus1,
            num_ref_idx_l1_default_active_minus1,
            init_qp_minus26,
            diff_cu_qp_delta_depth,
            pps_cb_qp_offset,
            pps_cr_qp_offset,
            pps_beta_offset_div2,
            pps_tc_offset_div2,
            log2_parallel_merge_level_minus2,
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
            num_tile_columns_minus1,
            num_tile_rows_minus1,
            reserved1: 0,
            reserved2: 0,
            column_width_minus1,
            row_height_minus1,
            reserved3: 0,
            pScalingLists: ptr::null(),
            pPredictorPaletteEntries: ptr::null(),
        },
        num_extra_slice_header_bits,
        output_flag_present,
    })
}

/// Parses an H.265 Annex-B access unit into VPS/SPS/PPS updates, picture info,
/// and slice segment byte offsets relative to `payload`.
pub fn parse_h265_access_unit(payload: &[u8], ctx: &H265ParseContext) -> Result<ParsedH265Frame> {
    let nalus = split_annex_b_nalus(payload)?;
    let mut new_vps = None;
    let mut new_sps = None;
    let mut new_pps = None;
    struct H265FirstSliceInfo {
        is_idr: bool,
        is_irap: bool,
        is_reference: bool,
        updates_tid0_poc: bool,
        st_rps_sps_flag: bool,
        pps_id: u8,
        poc_msb: i32,
        poc_lsb: u32,
        poc: i32,
        st_rps_bits: u16,
        rps_curr_before_pocs: Vec<i32>,
        rps_curr_after_pocs: Vec<i32>,
        rps_foll_pocs: Vec<i32>,
        has_explicit_rps: bool,
    }

    let mut slice_segment_offsets = Vec::new();
    let mut first_slice: Option<H265FirstSliceInfo> = None;

    for nalu in nalus {
        if nalu.nalu_bytes.len() < 2 {
            bail!("Truncated H.265 2-byte NAL unit header.");
        }
        let nal_type = (nalu.nalu_bytes[0] >> 1) & 0x3F;
        let temporal_id = (nalu.nalu_bytes[1] & 0x07).saturating_sub(1);
        let body = &nalu.nalu_bytes[2..];
        match nal_type {
            32 => new_vps = Some(parse_h265_vps(body)?),
            33 => new_sps = Some(parse_h265_sps(body)?),
            34 => new_pps = Some(parse_h265_pps(body)?),
            0..=21 => {
                slice_segment_offsets.push(
                    u32::try_from(nalu.annex_b_offset)
                        .context(loc!(), "H.265 slice offset exceeds u32.")?,
                );
                if first_slice.is_none() {
                    let sps = new_sps
                        .as_ref()
                        .or(ctx.sps.as_ref())
                        .context(loc!(), "H.265 slice arrived before SPS.")?;
                    let pps = new_pps
                        .as_ref()
                        .or(ctx.pps.as_ref())
                        .context(loc!(), "H.265 slice arrived before PPS.")?;
                    let rbsp = unescape_rbsp(body);
                    let mut br = BitReader::new(&rbsp);
                    let first_slice_seg = br.read_bool()?;
                    if !first_slice_seg {
                        continue;
                    }
                    let is_irap = (16..=21).contains(&nal_type);
                    let is_idr = nal_type == 19 || nal_type == 20;
                    if is_irap {
                        let _no_output_of_prior = br.read_bool()?;
                    }
                    let pps_id = br.read_ue()? as u8;
                    br.skip_bits(usize::from(pps.num_extra_slice_header_bits))?;
                    let _slice_type = br.read_ue()?;
                    if pps.output_flag_present {
                        let _pic_output = br.read_bool()?;
                    }
                    if sps.flags.separate_colour_plane_flag() != 0 {
                        let _ = br.read_bits(2)?;
                    }
                    let mut poc_msb = 0i32;
                    let mut poc_lsb = 0u32;
                    let mut poc = 0i32;
                    let mut st_rps_sps_flag = false;
                    let mut st_rps_bits = 0u16;
                    let mut rps_curr_before_pocs = Vec::new();
                    let mut rps_curr_after_pocs = Vec::new();
                    let mut rps_foll_pocs = Vec::new();
                    let mut has_explicit_rps = false;
                    if !is_idr {
                        if sps.log2_max_pic_order_cnt_lsb_minus4 > 12 {
                            bail!("Invalid H.265 log2_max_pic_order_cnt_lsb_minus4.");
                        }
                        let poc_bits = sps.log2_max_pic_order_cnt_lsb_minus4 + 4;
                        poc_lsb = br.read_bits(poc_bits)?;
                        let (prev_msb, prev_lsb) = if ctx.has_prev_tid0 {
                            (
                                ctx.prev_tid0_pic_order_cnt_msb,
                                ctx.prev_tid0_pic_order_cnt_lsb,
                            )
                        } else {
                            (0, 0)
                        };
                        (poc_msb, poc) = unwrap_poc_lsb_msb(
                            sps.log2_max_pic_order_cnt_lsb_minus4,
                            prev_msb,
                            prev_lsb,
                            poc_lsb,
                            false,
                        )
                        .expect("validated log2_max_pic_order_cnt_lsb_minus4 <= 12");

                        let bit_start = br.bit_pos();
                        st_rps_sps_flag = br.read_bool()?;
                        let decoded_rps = if !st_rps_sps_flag {
                            let rps = parse_h265_short_term_rps(
                                &mut br,
                                sps.short_term_rps.len(),
                                sps.short_term_rps.len(),
                            )?;
                            st_rps_bits = (br.bit_pos() - bit_start - 1) as u16;
                            Some(rps)
                        } else {
                            let st_rps_idx = if sps.short_term_rps.len() > 1 {
                                let idx_bits = (32
                                    - (sps.short_term_rps.len() as u32 - 1).leading_zeros())
                                    as u8;
                                br.read_bits(idx_bits)? as usize
                            } else {
                                0
                            };
                            sps.short_term_rps.get(st_rps_idx).copied()
                        };
                        if let Some(rps) = decoded_rps
                            && rps.flags.inter_ref_pic_set_prediction_flag() == 0
                        {
                            has_explicit_rps = true;
                            let mut prev_delta = 0i32;
                            for i in 0..usize::from(rps.num_negative_pics).min(16) {
                                prev_delta = prev_delta
                                    .wrapping_sub(i32::from(rps.delta_poc_s0_minus1[i]) + 1);
                                let ref_poc = poc.wrapping_add(prev_delta);
                                if (rps.used_by_curr_pic_s0_flag & (1u16 << i)) != 0 {
                                    rps_curr_before_pocs.push(ref_poc);
                                } else {
                                    rps_foll_pocs.push(ref_poc);
                                }
                            }
                            let mut prev_delta = 0i32;
                            for i in 0..usize::from(rps.num_positive_pics).min(16) {
                                prev_delta = prev_delta
                                    .wrapping_add(i32::from(rps.delta_poc_s1_minus1[i]) + 1);
                                let ref_poc = poc.wrapping_add(prev_delta);
                                if (rps.used_by_curr_pic_s1_flag & (1u16 << i)) != 0 {
                                    rps_curr_after_pocs.push(ref_poc);
                                } else {
                                    rps_foll_pocs.push(ref_poc);
                                }
                            }
                        }
                    }
                    // Reference NAL types in HEVC: odd types below 16 (TRAIL_R=1,
                    // TSA_R=3, STSA_R=5, RADL_R=7, RASL_R=9) plus all IRAP (16..=21).
                    let is_reference = is_irap || (nal_type & 1) == 1;
                    // Per HEVC §8.3.1, only TemporalId 0 pictures that are not
                    // RASL/RADL/SLNR update `prevPicOrderCnt{Msb,Lsb}`.
                    let updates_tid0_poc =
                        temporal_id == 0 && !matches!(nal_type, 0 | 2 | 4 | 6 | 7 | 8 | 9);
                    first_slice = Some(H265FirstSliceInfo {
                        is_idr,
                        is_irap,
                        is_reference,
                        updates_tid0_poc,
                        st_rps_sps_flag,
                        pps_id,
                        poc_msb,
                        poc_lsb,
                        poc,
                        st_rps_bits,
                        rps_curr_before_pocs,
                        rps_curr_after_pocs,
                        rps_foll_pocs,
                        has_explicit_rps,
                    });
                }
            },
            _ => {},
        }
    }

    let first =
        first_slice.context(loc!(), "H.265 access unit contained no VCL slice NAL unit.")?;
    let sps = new_sps
        .as_ref()
        .or(ctx.sps.as_ref())
        .context(loc!(), "H.265 SPS missing.")?;
    let mut pic_flags = native::StdVideoDecodeH265PictureInfoFlags::zero();
    pic_flags.set_IrapPicFlag(u32::from(first.is_irap));
    pic_flags.set_IdrPicFlag(u32::from(first.is_idr));
    pic_flags.set_IsReference(u32::from(first.is_reference));
    pic_flags.set_short_term_ref_pic_set_sps_flag(u32::from(first.st_rps_sps_flag));

    let std_pic_info = native::StdVideoDecodeH265PictureInfo {
        flags: pic_flags,
        sps_video_parameter_set_id: sps.sps_video_parameter_set_id,
        pps_seq_parameter_set_id: sps.sps_seq_parameter_set_id,
        pps_pic_parameter_set_id: first.pps_id,
        NumDeltaPocsOfRefRpsIdx: 0,
        PicOrderCntVal: first.poc,
        NumBitsForSTRefPicSetInSlice: first.st_rps_bits,
        reserved: 0,
        RefPicSetStCurrBefore: [0xFF; 8],
        RefPicSetStCurrAfter: [0xFF; 8],
        RefPicSetLtCurr: [0xFF; 8],
    };

    Ok(ParsedH265Frame {
        new_vps,
        new_sps,
        new_pps,
        std_pic_info,
        is_idr: first.is_idr,
        is_reference: first.is_reference,
        updates_tid0_poc: first.updates_tid0_poc,
        poc_msb: first.poc_msb,
        poc_lsb: first.poc_lsb,
        poc: first.poc,
        rps_curr_before_pocs: first.rps_curr_before_pocs,
        rps_curr_after_pocs: first.rps_curr_after_pocs,
        rps_foll_pocs: first.rps_foll_pocs,
        has_explicit_rps: first.has_explicit_rps,
        slice_segment_offsets,
    })
}

/// Peeks the coded picture dimensions advertised by a keyframe's sequence
/// parameter header (AV1 `OBU_SEQUENCE_HEADER` `max_width/max_height`, H.264
/// SPS `coded_extent`, or H.265 SPS `pic_{width,height}_in_luma_samples`) so
/// `VulkanVideoDecoderSession` sizes `max_coded_extent` / DPB / exported NV12
/// slots to cover server-side encoder alignment padding (`SM1`).
pub fn peek_bitstream_coded_extent(codec: VideoCodec, payload: &[u8]) -> Option<(u32, u32)> {
    match codec {
        VideoCodec::Av1 => {
            let mut pos = 0usize;
            let mut count = 0usize;
            while pos < payload.len() && count < MAX_OBUS_PER_FRAME {
                count += 1;
                let hdr = payload[pos];
                if (hdr & 0x80) != 0 {
                    return None;
                }
                let obu_type = (hdr >> 3) & 0x0F;
                let has_ext = (hdr & 0x04) != 0;
                let has_size = (hdr & 0x02) != 0;
                pos += 1;
                if has_ext {
                    if pos >= payload.len() {
                        return None;
                    }
                    pos += 1;
                }
                let obu_len = if has_size {
                    let (len, consumed) = read_leb128(payload, pos).ok()?;
                    pos = pos.checked_add(consumed)?;
                    len
                } else {
                    payload.len().saturating_sub(pos)
                };
                let end = pos.checked_add(obu_len)?;
                if end > payload.len() {
                    return None;
                }
                if obu_type == 1 {
                    let seq = parse_av1_sequence_header(&payload[pos..end]).ok()?;
                    return Some((seq.max_width(), seq.max_height()));
                }
                pos = end;
            }
            None
        },
        VideoCodec::H264 => {
            let nalus = split_annex_b_nalus(payload).ok()?;
            for nalu in nalus {
                let &hdr = nalu.nalu_bytes.first()?;
                if (hdr & 0x1F) == 7 {
                    let sps = parse_h264_sps(&nalu.nalu_bytes[1..]).ok()?;
                    return Some(sps.coded_extent());
                }
            }
            None
        },
        VideoCodec::H265 => {
            let nalus = split_annex_b_nalus(payload).ok()?;
            for nalu in nalus {
                if nalu.nalu_bytes.len() < 2 {
                    return None;
                }
                let nal_type = (nalu.nalu_bytes[0] >> 1) & 0x3F;
                if nal_type == 33 {
                    let sps = parse_h265_sps(&nalu.nalu_bytes[2..]).ok()?;
                    return Some((
                        sps.pic_width_in_luma_samples,
                        sps.pic_height_in_luma_samples,
                    ));
                }
            }
            None
        },
    }
}

#[cfg(kani)]
#[path = "bitstream_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "bitstream_tests.rs"]
mod tests;
