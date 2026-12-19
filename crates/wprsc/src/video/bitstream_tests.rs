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

use ash::vk::native;

use super::*;
use crate::video::tests::TEST_AV1_64X64_SOLID_GREEN_OBU;

/// Minimal MSB-first bit writer for constructing bit-exact AV1/H.264/H.265 test
/// payloads.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits_in_cur: u8,
}

impl BitWriter {
    fn push_bit(&mut self, bit: bool) {
        self.cur = (self.cur << 1) | u8::from(bit);
        self.bits_in_cur += 1;
        if self.bits_in_cur == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits_in_cur = 0;
        }
    }

    fn push_bits(&mut self, val: u32, n: u8) {
        for shift in (0..n).rev() {
            self.push_bit(((val >> shift) & 1) != 0);
        }
    }

    fn push_ue(&mut self, val: u32) {
        let code_num = val + 1;
        let bits = 32 - code_num.leading_zeros();
        for _ in 0..(bits - 1) {
            self.push_bit(false);
        }
        self.push_bits(code_num, bits as u8);
    }

    fn push_se(&mut self, val: i32) {
        let code_num = if val <= 0 {
            ((-val) as u32) * 2
        } else {
            (val as u32) * 2 - 1
        };
        self.push_ue(code_num);
    }

    fn finish_rbsp(mut self) -> Vec<u8> {
        self.push_bit(true); // rbsp_stop_one_bit
        if self.bits_in_cur > 0 {
            self.bytes.push(self.cur << (8 - self.bits_in_cur));
        }
        self.bytes
    }

    fn finish_zero_padded(mut self) -> Vec<u8> {
        if self.bits_in_cur > 0 {
            self.bytes.push(self.cur << (8 - self.bits_in_cur));
        }
        self.bytes
    }
}

fn rbsp_to_ebsp(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + 8);
    let mut zeros = 0u32;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

fn push_annex_b_nalu(out: &mut Vec<u8>, start_code_3: bool, header: &[u8], rbsp: &[u8]) {
    if start_code_3 {
        out.extend_from_slice(&[0x00, 0x00, 0x01]);
    } else {
        out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
    }
    out.extend_from_slice(header);
    out.extend_from_slice(&rbsp_to_ebsp(rbsp));
}

fn push_obu(out: &mut Vec<u8>, obu_type: u8, payload: &[u8]) {
    let hdr = (obu_type << 3) | 0x02; // has_size_field = 1
    out.push(hdr);
    let mut rem = payload.len();
    loop {
        let mut byte = (rem & 0x7F) as u8;
        rem >>= 7;
        if rem > 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if rem == 0 {
            break;
        }
    }
    out.extend_from_slice(payload);
}

#[test]
fn test_bit_reader_primitives_and_truncation_safety() {
    let mut w = BitWriter::default();
    w.push_bits(0b10110, 5);
    w.push_ue(0);
    w.push_ue(13);
    w.push_se(0);
    w.push_se(5);
    w.push_se(-4);
    let bytes = w.finish_zero_padded();

    let mut r = BitReader::new(&bytes);
    assert_eq!(r.read_bits(5).unwrap(), 0b10110);
    assert_eq!(r.read_ue().unwrap(), 0);
    assert_eq!(r.read_ue().unwrap(), 13);
    assert_eq!(r.read_se().unwrap(), 0);
    assert_eq!(r.read_se().unwrap(), 5);
    assert_eq!(r.read_se().unwrap(), -4);
    assert!(r.read_bits(64).is_err());

    let mut empty = BitReader::new(&[]);
    assert!(empty.read_bit().is_err());
    assert!(empty.read_ue().is_err());
    assert!(empty.read_uvlc().is_err());
}

#[test]
fn test_parse_real_av1_64x64_keyframe_and_inter_frame_multi_tile() {
    let mut ctx = Av1ParseContext::default();
    let kf = parse_av1_access_unit(TEST_AV1_64X64_SOLID_GREEN_OBU, &ctx).unwrap();
    let seq = kf
        .new_seq_header
        .as_ref()
        .expect("real SVT-AV1 keyframe must carry OBU_SEQUENCE_HEADER");
    assert_eq!(
        seq.seq_profile,
        native::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN
    );
    assert_eq!(seq.max_width(), 64);
    assert_eq!(seq.max_height(), 64);
    assert_eq!(seq.color_config.BitDepth, 8);
    assert_eq!(seq.num_planes, 3);
    assert!(kf.is_keyframe);
    assert_eq!(kf.frame_width, 64);
    assert_eq!(kf.frame_height, 64);
    assert_eq!(kf.refresh_frame_flags, 0xFF);
    assert_eq!(kf.tile_offsets.len(), 1);
    assert_eq!(kf.tile_sizes.len(), 1);
    assert!(
        (kf.tile_offsets[0] as usize) + (kf.tile_sizes[0] as usize)
            <= TEST_AV1_64X64_SOLID_GREEN_OBU.len()
    );
    let std_seq = seq.as_std_sequence_header();
    assert_eq!(std_seq.max_frame_width_minus_1, 63);
    assert_eq!(std_seq.max_frame_height_minus_1, 63);
    ctx.commit_frame(&kf);

    // Construct a minimal AV1 INTER frame (OBU_FRAME_HEADER + separate
    // OBU_TILE_GROUP) referencing slot 0 using the committed sequence header.
    let mut fh = BitWriter::default();
    fh.push_bit(false); // show_existing_frame = 0
    fh.push_bits(1, 2); // frame_type = INTER_FRAME (1)
    fh.push_bit(true); // show_frame = 1
    fh.push_bit(false); // error_resilient_mode = 0
    fh.push_bit(false); // disable_cdf_update = 0
    if seq.seq_force_screen_content_tools == 2 {
        fh.push_bit(false); // allow_screen_content_tools = 0
    } else if seq.seq_force_screen_content_tools != 0 && seq.seq_force_integer_mv == 2 {
        fh.push_bit(false); // force_integer_mv = 0
    }
    fh.push_bit(false); // frame_size_override_flag = 0
    if seq.enable_order_hint {
        fh.push_bits(1, seq.order_hint_bits()); // order_hint = 1
    }
    fh.push_bits(0, 3); // primary_ref_frame = 0
    fh.push_bits(0b0000_0010, 8); // refresh_frame_flags = slot 1
    if seq.enable_order_hint {
        fh.push_bit(false); // frame_refs_short_signaling = 0
    }
    for _ in 0..7 {
        fh.push_bits(0, 3); // ref_frame_idx[i] = 0
    }
    if seq.enable_superres {
        fh.push_bit(false); // use_superres = 0
    }
    fh.push_bit(false); // render_and_frame_size_different = 0
    fh.push_bit(false); // allow_high_precision_mv = 0
    fh.push_bit(true); // is_filter_switchable = 1
    fh.push_bit(false); // is_motion_mode_switchable = 0
    if seq.enable_ref_frame_mvs {
        fh.push_bit(false); // use_ref_frame_mvs = 0
    }
    fh.push_bit(false); // disable_frame_end_update_cdf = 0
    // tile_info (64x64 -> 1x1 sb_cols/sb_rows):
    fh.push_bit(true); // uniform_tile_spacing_flag = 1
    // quantization_params:
    fh.push_bits(40, 8); // base_q_idx = 40
    fh.push_bit(false); // diff_uv_delta_y_dc = 0
    fh.push_bit(false); // diff_uv_delta = 0
    fh.push_bit(false); // delta_u_dc = 0
    fh.push_bit(false); // delta_u_ac = 0
    fh.push_bit(false); // using_qmatrix = 0
    // segmentation_params:
    fh.push_bit(false); // segmentation_enabled = 0
    // delta_q_params (base_q_idx > 0):
    fh.push_bit(false); // delta_q_present = 0
    // loop_filter_params:
    fh.push_bits(0, 6); // level[0] = 0
    fh.push_bits(0, 6); // level[1] = 0
    fh.push_bits(0, 3); // sharpness = 0
    fh.push_bit(false); // loop_filter_delta_enabled = 0
    // cdef_params:
    if seq.enable_cdef {
        fh.push_bits(0, 2); // cdef_damping_minus_3
        fh.push_bits(0, 2); // cdef_bits = 0 (1 strength)
        fh.push_bits(0, 6); // y_pri/sec
        fh.push_bits(0, 6); // uv_pri/sec
    }
    // lr_params:
    if seq.enable_restoration {
        fh.push_bits(0, 2); // lr_type[0] = NONE
        fh.push_bits(0, 2); // lr_type[1] = NONE
        fh.push_bits(0, 2); // lr_type[2] = NONE
    }
    // tx_mode:
    fh.push_bit(false); // tx_mode_select = 0
    // reference_select:
    fh.push_bit(false); // reference_select = 0
    // skip_mode_params:
    // allow_warped_motion:
    if seq.enable_warped_motion {
        fh.push_bit(false);
    }
    // reduced_tx_set:
    fh.push_bit(false);
    // global_motion_params (7 inter refs, all is_global = 0):
    for _ in 0..7 {
        fh.push_bit(false);
    }
    // film_grain_params:
    if seq.film_grain_params_present {
        fh.push_bit(false);
    }
    let fh_bytes = fh.finish_zero_padded();

    let mut inter_au = Vec::new();
    push_obu(&mut inter_au, 3, &fh_bytes); // OBU_FRAME_HEADER
    let tile_payload = [0xAA, 0xBB, 0xCC, 0xDD];
    push_obu(&mut inter_au, 4, &tile_payload); // OBU_TILE_GROUP

    let pf = parse_av1_access_unit(&inter_au, &ctx).unwrap();
    assert!(!pf.is_keyframe);
    assert_eq!(pf.refresh_frame_flags, 0b0000_0010);
    assert_eq!(pf.ref_frame_idx, [0; 7]);
    assert_eq!(pf.tile_offsets.len(), 1);
    assert_eq!(pf.tile_sizes, vec![tile_payload.len() as u32]);
    let off = pf.tile_offsets[0] as usize;
    assert_eq!(&inter_au[off..off + tile_payload.len()], &tile_payload);
}

#[test]
fn test_parse_av1_rejects_malformed_and_truncated_inputs() {
    let ctx = Av1ParseContext::default();
    // Empty input.
    assert!(parse_av1_access_unit(&[], &ctx).is_err());
    // Forbidden bit set (`0x80`).
    assert!(parse_av1_access_unit(&[0x80, 0x00], &ctx).is_err());
    // Truncated LEB128 size.
    assert!(parse_av1_access_unit(&[0x0A, 0x80], &ctx).is_err());
    // OBU size exceeds payload bounds.
    assert!(parse_av1_access_unit(&[0x0A, 0x7F, 0x01], &ctx).is_err());
    // Truncated real keyframe at every prefix length must error cleanly, never panic.
    for cut in 0..TEST_AV1_64X64_SOLID_GREEN_OBU.len() {
        let _ = parse_av1_access_unit(&TEST_AV1_64X64_SOLID_GREEN_OBU[..cut], &ctx);
    }
    // Excessive OBU count.
    let mut many_obus = Vec::new();
    for _ in 0..=MAX_OBUS_PER_FRAME {
        push_obu(&mut many_obus, 2, &[]); // OBU_TD
    }
    assert!(parse_av1_access_unit(&many_obus, &ctx).is_err());
}

fn build_h264_sps_rbsp(width_mbs: u32, height_mbs: u32) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.push_bits(77, 8); // profile_idc = Main (77)
    w.push_bits(0, 8); // constraint flags
    w.push_bits(40, 8); // level_idc = 4.0
    w.push_ue(0); // seq_parameter_set_id = 0
    w.push_ue(0); // log2_max_frame_num_minus4 = 0 (max_frame_num = 16)
    w.push_ue(2); // pic_order_cnt_type = 2
    w.push_ue(1); // max_num_ref_frames = 1
    w.push_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.push_ue(width_mbs - 1);
    w.push_ue(height_mbs - 1);
    w.push_bit(true); // frame_mbs_only_flag = 1
    w.push_bit(true); // direct_8x8_inference_flag = 1
    w.push_bit(false); // frame_cropping_flag = 0
    w.push_bit(false); // vui_parameters_present_flag = 0
    w.finish_rbsp()
}

fn build_h264_pps_rbsp() -> Vec<u8> {
    let mut w = BitWriter::default();
    w.push_ue(0); // pps_id = 0
    w.push_ue(0); // sps_id = 0
    w.push_bit(true); // entropy_coding_mode_flag (CABAC)
    w.push_bit(false); // bottom_field_pic_order_in_frame_present_flag
    w.push_ue(0); // num_slice_groups_minus1 = 0
    w.push_ue(0); // num_ref_idx_l0_default_active_minus1 = 0
    w.push_ue(0); // num_ref_idx_l1_default_active_minus1 = 0
    w.push_bit(false); // weighted_pred_flag = 0
    w.push_bits(0, 2); // weighted_bipred_idc = 0
    w.push_se(0); // pic_init_qp_minus26 = 0
    w.push_se(0); // pic_init_qs_minus26 = 0
    w.push_se(0); // chroma_qp_index_offset = 0
    w.push_bit(true); // deblocking_filter_control_present_flag
    w.push_bit(false); // constrained_intra_pred_flag
    w.push_bit(false); // redundant_pic_cnt_present_flag
    w.finish_rbsp()
}

fn build_h264_slice_rbsp(is_idr: bool, frame_num: u32, idr_pic_id: u32) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.push_ue(0); // first_mb_in_slice = 0
    w.push_ue(if is_idr { 7 } else { 5 }); // I or P slice
    w.push_ue(0); // pps_id = 0
    w.push_bits(frame_num, 4); // frame_num (log2_max_frame_num_minus4 = 0 -> 4 bits)
    if is_idr {
        w.push_ue(idr_pic_id);
    }
    w.finish_rbsp()
}

#[test]
fn test_parse_h264_annex_b_idr_and_p_frame_with_emulation_prevention() {
    let mut ctx = H264ParseContext::default();
    let sps = build_h264_sps_rbsp(8, 6); // 128x96
    let pps = build_h264_pps_rbsp();
    let idr_slice = build_h264_slice_rbsp(true, 0, 0);

    let mut au1 = Vec::new();
    push_annex_b_nalu(&mut au1, false, &[0x67], &sps); // SPS
    push_annex_b_nalu(&mut au1, true, &[0x68], &pps); // PPS (3-byte start code)
    let idr_offset = au1.len() as u32;
    push_annex_b_nalu(&mut au1, false, &[0x65], &idr_slice); // IDR slice

    let f1 = parse_h264_access_unit(&au1, &ctx).unwrap();
    let parsed_sps = f1.new_sps.as_ref().expect("IDR must expose SPS");
    assert_eq!(parsed_sps.coded_extent(), (128, 96));
    assert!(f1.new_pps.is_some());
    assert!(f1.is_idr);
    assert!(f1.is_reference);
    assert_eq!(f1.frame_num, 0);
    assert_eq!(f1.poc, 0);
    assert_eq!(f1.slice_offsets, vec![idr_offset]);

    ctx.sps = f1.new_sps;
    ctx.pps = f1.new_pps;

    // P-frame slice referencing cached SPS/PPS with emulation prevention bytes (`00 00 03 00`).
    let mut p_slice = build_h264_slice_rbsp(false, 1, 0);
    p_slice.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
    let mut au2 = Vec::new();
    push_annex_b_nalu(&mut au2, true, &[0x41], &p_slice); // Coded slice non-IDR ref
    let f2 = parse_h264_access_unit(&au2, &ctx).unwrap();
    assert!(!f2.is_idr);
    assert!(f2.is_reference);
    assert_eq!(f2.frame_num, 1);
    assert_eq!(f2.poc, 2);
    assert_eq!(f2.slice_offsets, vec![0]);

    // Missing SPS/PPS on empty context must fail cleanly.
    assert!(parse_h264_access_unit(&au2, &H264ParseContext::default()).is_err());
    assert!(parse_h264_access_unit(&[], &ctx).is_err());
    assert!(parse_h264_access_unit(&[0x00, 0x00, 0x01], &ctx).is_err());
}

fn push_h265_ptl(w: &mut BitWriter) {
    w.push_bits(0, 2); // general_profile_space
    w.push_bit(false); // general_tier_flag
    w.push_bits(1, 5); // general_profile_idc = Main (1)
    w.push_bits(1 << 30, 32); // profile_compatibility_flags
    w.push_bit(true); // progressive_source_flag
    w.push_bit(false); // interlaced_source_flag
    w.push_bit(true); // non_packed_constraint_flag
    w.push_bit(true); // frame_only_constraint_flag
    w.push_bits(0, 32); // reserved_zero_44bits hi
    w.push_bits(0, 12); // reserved_zero_44bits lo
    w.push_bits(120, 8); // general_level_idc = 4.0 (120)
}

fn build_h265_vps_rbsp() -> Vec<u8> {
    let mut w = BitWriter::default();
    w.push_bits(0, 4); // vps_id = 0
    w.push_bit(true); // base_layer_internal
    w.push_bit(true); // base_layer_available
    w.push_bits(0, 6); // max_layers_minus1 = 0
    w.push_bits(0, 3); // max_sub_layers_minus1 = 0
    w.push_bit(true); // temporal_id_nesting_flag
    w.push_bits(0xFFFF, 16); // reserved_0xffff
    push_h265_ptl(&mut w);
    w.push_bit(false); // sub_layer_ordering_info_present_flag = 0
    w.push_ue(1); // max_dec_pic_buffering_minus1 = 1
    w.push_ue(0); // max_num_reorder_pics = 0
    w.push_ue(0); // max_latency_increase_plus1 = 0
    w.push_bits(0, 6); // max_layer_id
    w.push_ue(0); // num_layer_sets_minus1
    w.push_bit(false); // timing_info_present_flag
    w.finish_rbsp()
}

fn build_h265_sps_rbsp(width: u32, height: u32) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.push_bits(0, 4); // sps_video_parameter_set_id = 0
    w.push_bits(0, 3); // sps_max_sub_layers_minus1 = 0
    w.push_bit(true); // sps_temporal_id_nesting_flag
    push_h265_ptl(&mut w);
    w.push_ue(0); // sps_seq_parameter_set_id = 0
    w.push_ue(1); // chroma_format_idc = 4:2:0
    w.push_ue(width);
    w.push_ue(height);
    w.push_bit(false); // conformance_window_flag = 0
    w.push_ue(0); // bit_depth_luma_minus8 = 0
    w.push_ue(0); // bit_depth_chroma_minus8 = 0
    w.push_ue(6); // log2_max_pic_order_cnt_lsb_minus4 = 6 (10 bits)
    w.push_bit(false); // sub_layer_ordering_info_present_flag = 0
    w.push_ue(1); // max_dec_pic_buffering_minus1 = 1
    w.push_ue(0); // max_num_reorder_pics = 0
    w.push_ue(0); // max_latency_increase_plus1 = 0
    w.push_ue(0); // log2_min_luma_coding_block_size_minus3 = 0
    w.push_ue(3); // log2_diff_max_min_luma_coding_block_size = 3
    w.push_ue(0); // log2_min_luma_transform_block_size_minus2 = 0
    w.push_ue(3); // log2_diff_max_min_luma_transform_block_size = 3
    w.push_ue(0); // max_transform_hierarchy_depth_inter = 0
    w.push_ue(0); // max_transform_hierarchy_depth_intra = 0
    w.push_bit(false); // scaling_list_enabled_flag
    w.push_bit(false); // amp_enabled_flag
    w.push_bit(false); // sample_adaptive_offset_enabled_flag
    w.push_bit(false); // pcm_enabled_flag
    w.push_ue(0); // num_short_term_ref_pic_sets = 0
    w.push_bit(false); // long_term_ref_pics_present_flag
    w.push_bit(false); // sps_temporal_mvp_enabled_flag
    w.push_bit(false); // strong_intra_smoothing_enabled_flag
    w.push_bit(false); // vui_parameters_present_flag
    w.finish_rbsp()
}

fn build_h265_pps_rbsp() -> Vec<u8> {
    let mut w = BitWriter::default();
    w.push_ue(0); // pps_id = 0
    w.push_ue(0); // sps_id = 0
    w.push_bit(false); // dependent_slice_segments_enabled_flag
    w.push_bit(false); // output_flag_present_flag
    w.push_bits(0, 3); // num_extra_slice_header_bits = 0
    w.push_bit(false); // sign_data_hiding_enabled_flag
    w.push_bit(false); // cabac_init_present_flag
    w.push_ue(0); // num_ref_idx_l0_default_active_minus1
    w.push_ue(0); // num_ref_idx_l1_default_active_minus1
    w.push_se(0); // init_qp_minus26
    w.push_bit(false); // constrained_intra_pred_flag
    w.push_bit(false); // transform_skip_enabled_flag
    w.push_bit(false); // cu_qp_delta_enabled_flag
    w.push_se(0); // cb_qp_offset
    w.push_se(0); // cr_qp_offset
    w.push_bit(false); // pps_slice_chroma_qp_offsets_present_flag
    w.push_bit(false); // weighted_pred_flag
    w.push_bit(false); // weighted_bipred_flag
    w.push_bit(false); // transquant_bypass_enabled_flag
    w.push_bit(false); // tiles_enabled_flag
    w.push_bit(false); // entropy_coding_sync_enabled_flag
    w.push_bit(true); // pps_loop_filter_across_slices_enabled_flag
    w.push_bit(false); // deblocking_filter_control_present_flag
    w.push_bit(false); // pps_scaling_list_data_present_flag
    w.push_bit(false); // lists_modification_present_flag
    w.push_ue(0); // log2_parallel_merge_level_minus2
    w.push_bit(false); // slice_segment_header_extension_present_flag
    w.finish_rbsp()
}

fn h265_nalu_header(nal_type: u8) -> [u8; 2] {
    [(nal_type << 1) & 0x7E, 0x01] // layer_id=0, temporal_id_plus1=1
}

#[test]
fn test_parse_h265_annex_b_vps_sps_pps_idr_and_trail_p_slice() {
    let mut ctx = H265ParseContext::default();
    let vps = build_h265_vps_rbsp();
    let sps = build_h265_sps_rbsp(128, 96);
    let pps = build_h265_pps_rbsp();

    // IDR_W_RADL (nal_type = 19) slice header.
    let mut idr_w = BitWriter::default();
    idr_w.push_bit(true); // first_slice_segment_in_pic_flag = 1
    idr_w.push_bit(false); // no_output_of_prior_pics_flag = 0
    idr_w.push_ue(0); // slice_pic_parameter_set_id = 0
    idr_w.push_ue(2); // slice_type = I (2)
    let idr_rbsp = idr_w.finish_rbsp();

    let mut au1 = Vec::new();
    push_annex_b_nalu(&mut au1, false, &h265_nalu_header(32), &vps); // VPS
    push_annex_b_nalu(&mut au1, false, &h265_nalu_header(33), &sps); // SPS
    push_annex_b_nalu(&mut au1, true, &h265_nalu_header(34), &pps); // PPS
    let idr_off = au1.len() as u32;
    push_annex_b_nalu(&mut au1, false, &h265_nalu_header(19), &idr_rbsp); // IDR_W_RADL

    let f1 = parse_h265_access_unit(&au1, &ctx).unwrap();
    assert!(f1.new_vps.is_some());
    let parsed_sps = f1.new_sps.as_ref().expect("IDR must expose SPS");
    assert_eq!(parsed_sps.pic_width_in_luma_samples, 128);
    assert_eq!(parsed_sps.pic_height_in_luma_samples, 96);
    assert!(f1.new_pps.is_some());
    assert!(f1.is_idr);
    assert!(f1.is_reference);
    assert_eq!(f1.poc, 0);
    assert_eq!(f1.slice_segment_offsets, vec![idr_off]);

    ctx.vps = f1.new_vps;
    ctx.sps = f1.new_sps;
    ctx.pps = f1.new_pps;

    // TRAIL_R (nal_type = 1) P-slice with poc_lsb = 3 (10 bits) and an inline
    // short-term reference picture set (`st_rps_sps_flag = 0`, 1 negative delta = 1).
    let mut p_w = BitWriter::default();
    p_w.push_bit(true); // first_slice_segment_in_pic_flag = 1
    p_w.push_ue(0); // slice_pic_parameter_set_id = 0
    p_w.push_ue(1); // slice_type = P (1)
    p_w.push_bits(3, 10); // slice_pic_order_cnt_lsb = 3
    p_w.push_bit(false); // short_term_ref_pic_set_sps_flag = 0 (inline RPS)
    p_w.push_ue(1); // num_negative_pics = 1
    p_w.push_ue(0); // num_positive_pics = 0
    p_w.push_ue(0); // delta_poc_s0_minus1[0] = 0 (-> delta = -1)
    p_w.push_bit(true); // used_by_curr_pic_s0_flag[0] = 1
    let p_rbsp = p_w.finish_rbsp();

    let mut au2 = Vec::new();
    push_annex_b_nalu(&mut au2, false, &h265_nalu_header(1), &p_rbsp);
    let f2 = parse_h265_access_unit(&au2, &ctx).unwrap();
    assert!(!f2.is_idr);
    assert!(f2.is_reference);
    assert_eq!(f2.poc, 3);
    assert_eq!(f2.std_pic_info.flags.short_term_ref_pic_set_sps_flag(), 0);
    assert!(f2.std_pic_info.NumBitsForSTRefPicSetInSlice > 0);
    assert_eq!(f2.slice_segment_offsets, vec![0]);

    // Missing SPS/PPS or empty input must fail cleanly.
    assert!(parse_h265_access_unit(&au2, &H265ParseContext::default()).is_err());
    assert!(parse_h265_access_unit(&[], &ctx).is_err());
}

#[test]
fn test_parse_embedded_probe_idrs_and_peek_coded_extent() {
    assert_eq!(
        peek_bitstream_coded_extent(VideoCodec::Av1, PROBE_IDR_128X128_AV1),
        Some((128, 128))
    );
    assert_eq!(
        peek_bitstream_coded_extent(VideoCodec::H264, PROBE_IDR_128X128_H264),
        Some((128, 128))
    );
    assert_eq!(
        peek_bitstream_coded_extent(VideoCodec::H265, PROBE_IDR_128X128_H265),
        Some((128, 128))
    );
    assert_eq!(peek_bitstream_coded_extent(VideoCodec::Av1, &[]), None);

    let av1 = parse_av1_access_unit(PROBE_IDR_128X128_AV1, &Av1ParseContext::default()).unwrap();
    assert!(av1.is_keyframe);
    assert_eq!((av1.frame_width, av1.frame_height), (128, 128));
    assert!(!av1.tile_offsets.is_empty());

    let h264 =
        parse_h264_access_unit(PROBE_IDR_128X128_H264, &H264ParseContext::default()).unwrap();
    assert!(h264.is_idr);
    assert!(h264.new_sps.is_some());
    assert!(h264.new_pps.is_some());
    assert_eq!(h264.new_sps.as_ref().unwrap().coded_extent(), (128, 128));
    assert!(!h264.slice_offsets.is_empty());

    let h265 =
        parse_h265_access_unit(PROBE_IDR_128X128_H265, &H265ParseContext::default()).unwrap();
    assert!(h265.is_idr);
    assert!(h265.new_vps.is_some());
    assert!(h265.new_sps.is_some());
    assert!(h265.new_pps.is_some());
    assert_eq!(
        (
            h265.new_sps.as_ref().unwrap().pic_width_in_luma_samples,
            h265.new_sps.as_ref().unwrap().pic_height_in_luma_samples
        ),
        (128, 128)
    );
    assert!(!h265.slice_segment_offsets.is_empty());
}

#[test]
fn test_h264_more_rbsp_data_parses_high_profile_pps_tail_at_tight_bit_offsets() {
    // Build a High-profile PPS whose `redundant_pic_cnt_present_flag` ends with
    // fewer than 8 bits left before `rbsp_stop_one_bit`, carrying
    // `transform_8x8_mode_flag = 1`, `pic_scaling_matrix_present_flag = 0`,
    // `second_chroma_qp_index_offset = -2`.
    let mut w = BitWriter::default();
    w.push_ue(0); // pps_id = 0
    w.push_ue(0); // sps_id = 0
    w.push_bit(true); // entropy_coding_mode_flag
    w.push_bit(false); // bottom_field_pic_order_in_frame_present_flag
    w.push_ue(0); // num_slice_groups_minus1
    w.push_ue(0); // num_ref_idx_l0_default_active_minus1
    w.push_ue(0); // num_ref_idx_l1_default_active_minus1
    w.push_bit(false); // weighted_pred_flag
    w.push_bits(0, 2); // weighted_bipred_idc
    w.push_se(0); // pic_init_qp_minus26
    w.push_se(0); // pic_init_qs_minus26
    w.push_se(0); // chroma_qp_index_offset
    w.push_bit(true); // deblocking_filter_control_present_flag
    w.push_bit(false); // constrained_intra_pred_flag
    w.push_bit(false); // redundant_pic_cnt_present_flag
    // High-profile PPS extension tail (`more_rbsp_data() == true`):
    w.push_bit(true); // transform_8x8_mode_flag = 1
    w.push_bit(false); // pic_scaling_matrix_present_flag = 0
    w.push_se(-2); // second_chroma_qp_index_offset = -2
    let pps_rbsp = w.finish_rbsp();

    let parsed = parse_h264_pps(&pps_rbsp).unwrap();
    assert_eq!(parsed.pps.flags.transform_8x8_mode_flag(), 1);
    assert_eq!(parsed.pps.second_chroma_qp_index_offset, -2);

    // Without tail, `more_rbsp_data()` must return false and copy
    // `second_chroma_qp_index_offset = chroma_qp_index_offset`.
    let baseline = parse_h264_pps(&build_h264_pps_rbsp()).unwrap();
    assert_eq!(baseline.pps.flags.transform_8x8_mode_flag(), 0);
    assert_eq!(baseline.pps.second_chroma_qp_index_offset, 0);
}

#[test]
fn test_h264_poc_type2_frame_num_wrap_and_poc_type0_msb_unwrap() {
    // POC type 2: `log2_max_frame_num_minus4 = 0` -> `MaxFrameNum = 16`.
    // Frame 15 -> frame 0 (non-IDR wrap) must advance `FrameNumOffset` by 16
    // so POC moves monotonically from 30 -> 32 instead of collapsing to 0.
    let mut ctx = H264ParseContext::default();
    let sps = build_h264_sps_rbsp(8, 6);
    let pps = build_h264_pps_rbsp();
    let mut idr_au = Vec::new();
    push_annex_b_nalu(&mut idr_au, false, &[0x67], &sps);
    push_annex_b_nalu(&mut idr_au, false, &[0x68], &pps);
    push_annex_b_nalu(
        &mut idr_au,
        false,
        &[0x65],
        &build_h264_slice_rbsp(true, 0, 0),
    );
    let f0 = parse_h264_access_unit(&idr_au, &ctx).unwrap();
    assert_eq!(f0.poc, 0);
    ctx.commit_frame(&f0);

    for step in 1u32..=20 {
        let fnum = step % 16;
        let mut au = Vec::new();
        push_annex_b_nalu(
            &mut au,
            false,
            &[0x41],
            &build_h264_slice_rbsp(false, fnum, 0),
        );
        let pf = parse_h264_access_unit(&au, &ctx).unwrap();
        assert_eq!(pf.frame_num, fnum as u16);
        assert_eq!(pf.poc, (step * 2) as i32);
        ctx.commit_frame(&pf);
    }

    // POC type 0: `log2_max_pic_order_cnt_lsb_minus4 = 0` -> `MaxPicOrderCntLsb = 16`.
    let mut sps0 = BitWriter::default();
    sps0.push_bits(100, 8); // High profile
    sps0.push_bits(0, 8);
    sps0.push_bits(40, 8);
    sps0.push_ue(0); // sps_id
    sps0.push_ue(1); // chroma_format_idc = 4:2:0
    sps0.push_ue(0); // bit_depth_luma_minus8
    sps0.push_ue(0); // bit_depth_chroma_minus8
    sps0.push_bit(false); // qpprime_y_zero_transform_bypass_flag
    sps0.push_bit(false); // seq_scaling_matrix_present_flag
    sps0.push_ue(0); // log2_max_frame_num_minus4 = 0 (4 bits)
    sps0.push_ue(0); // pic_order_cnt_type = 0
    sps0.push_ue(0); // log2_max_pic_order_cnt_lsb_minus4 = 0 (Max = 16)
    sps0.push_ue(2); // max_num_ref_frames = 2
    sps0.push_bit(false);
    sps0.push_ue(7);
    sps0.push_ue(5);
    sps0.push_bit(true);
    sps0.push_bit(true);
    sps0.push_bit(false);
    sps0.push_bit(false);
    let sps0_rbsp = sps0.finish_rbsp();

    let build_poc0_slice = |is_idr: bool, frame_num: u32, poc_lsb: u32| -> Vec<u8> {
        let mut w = BitWriter::default();
        w.push_ue(0);
        w.push_ue(if is_idr { 7 } else { 5 });
        w.push_ue(0);
        w.push_bits(frame_num & 0xF, 4);
        if is_idr {
            w.push_ue(0); // idr_pic_id
        }
        w.push_bits(poc_lsb & 0xF, 4);
        w.finish_rbsp()
    };

    let mut ctx0 = H264ParseContext::default();
    let mut au_idr0 = Vec::new();
    push_annex_b_nalu(&mut au_idr0, false, &[0x67], &sps0_rbsp);
    push_annex_b_nalu(&mut au_idr0, false, &[0x68], &pps);
    push_annex_b_nalu(&mut au_idr0, false, &[0x65], &build_poc0_slice(true, 0, 0));
    let p0 = parse_h264_access_unit(&au_idr0, &ctx0).unwrap();
    assert_eq!(p0.poc, 0);
    ctx0.commit_frame(&p0);

    // Advance by 2 each frame across the 16-value LSB wrap (`14 -> 0 -> 2`).
    for step in 1u32..=12 {
        let expected_poc = (step * 2) as i32;
        let mut au = Vec::new();
        push_annex_b_nalu(
            &mut au,
            false,
            &[0x41],
            &build_poc0_slice(false, step, (step * 2) & 0xF),
        );
        let pf = parse_h264_access_unit(&au, &ctx0).unwrap();
        assert_eq!(pf.poc, expected_poc);
        ctx0.commit_frame(&pf);
    }
}

#[test]
fn test_h265_poc_msb_unwrap_pps_tail_and_inline_rps_extraction() {
    // Verify PPS tail flags (`V7`): `weighted_bipred_flag = 1`,
    // `lists_modification_present_flag = 1`, `log2_parallel_merge_level_minus2 = 1`,
    // `slice_segment_header_extension_present_flag = 1`.
    let mut pw = BitWriter::default();
    pw.push_ue(0); // pps_id
    pw.push_ue(0); // sps_id
    pw.push_bit(false); // dependent_slice_segments_enabled_flag
    pw.push_bit(false); // output_flag_present_flag
    pw.push_bits(0, 3); // num_extra_slice_header_bits
    pw.push_bit(false); // sign_data_hiding_enabled_flag
    pw.push_bit(false); // cabac_init_present_flag
    pw.push_ue(0);
    pw.push_ue(0);
    pw.push_se(0);
    pw.push_bit(false);
    pw.push_bit(false);
    pw.push_bit(false);
    pw.push_se(0);
    pw.push_se(0);
    pw.push_bit(false);
    pw.push_bit(false); // weighted_pred_flag
    pw.push_bit(true); // weighted_bipred_flag
    pw.push_bit(false); // transquant_bypass_enabled_flag
    pw.push_bit(false); // tiles_enabled_flag
    pw.push_bit(false); // entropy_coding_sync_enabled_flag
    pw.push_bit(true); // pps_loop_filter_across_slices_enabled_flag
    pw.push_bit(false); // deblocking_filter_control_present_flag
    pw.push_bit(false); // pps_scaling_list_data_present_flag
    pw.push_bit(true); // lists_modification_present_flag
    pw.push_ue(1); // log2_parallel_merge_level_minus2
    pw.push_bit(true); // slice_segment_header_extension_present_flag
    let pps = parse_h265_pps(&pw.finish_rbsp()).unwrap();
    assert_eq!(pps.pps.flags.weighted_bipred_flag(), 1);
    assert_eq!(pps.pps.flags.lists_modification_present_flag(), 1);
    assert_eq!(pps.pps.log2_parallel_merge_level_minus2, 1);
    assert_eq!(
        pps.pps.flags.slice_segment_header_extension_present_flag(),
        1
    );

    // Verify H.265 POC MSB wrap across `MaxPicOrderCntLsb = 1024` (`V2`) and
    // explicit short-term RPS POC extraction (`V3`).
    let mut ctx = H265ParseContext::default();
    let vps = build_h265_vps_rbsp();
    let sps = build_h265_sps_rbsp(128, 96);
    let pps_rbsp = build_h265_pps_rbsp();
    let mut idr_w = BitWriter::default();
    idr_w.push_bit(true);
    idr_w.push_bit(false);
    idr_w.push_ue(0);
    idr_w.push_ue(2);
    let mut au_idr = Vec::new();
    push_annex_b_nalu(&mut au_idr, false, &h265_nalu_header(32), &vps);
    push_annex_b_nalu(&mut au_idr, false, &h265_nalu_header(33), &sps);
    push_annex_b_nalu(&mut au_idr, false, &h265_nalu_header(34), &pps_rbsp);
    push_annex_b_nalu(
        &mut au_idr,
        false,
        &h265_nalu_header(19),
        &idr_w.finish_rbsp(),
    );
    let f_idr = parse_h265_access_unit(&au_idr, &ctx).unwrap();
    ctx.commit_frame(&f_idr);

    // Step close to 1024 (`0 -> 400 -> 800 -> 1020 -> 1025 (lsb=1)`).
    for (poc_lsb, expected_poc, neg_delta) in [
        (400u32, 400i32, 400u32),
        (800, 800, 400),
        (1020, 1020, 220),
        (1, 1025, 5),
    ] {
        let mut p_w = BitWriter::default();
        p_w.push_bit(true);
        p_w.push_ue(0);
        p_w.push_ue(1);
        p_w.push_bits(poc_lsb, 10);
        p_w.push_bit(false); // inline RPS
        p_w.push_ue(1); // num_negative_pics = 1
        p_w.push_ue(0); // num_positive_pics = 0
        p_w.push_ue(neg_delta - 1);
        p_w.push_bit(true); // used_by_curr_pic_s0_flag[0] = 1
        let mut au = Vec::new();
        push_annex_b_nalu(&mut au, false, &h265_nalu_header(1), &p_w.finish_rbsp());
        let pf = parse_h265_access_unit(&au, &ctx).unwrap();
        assert_eq!(pf.poc, expected_poc);
        assert!(pf.has_explicit_rps);
        assert_eq!(
            pf.rps_curr_before_pocs,
            vec![expected_poc - neg_delta as i32]
        );
        ctx.commit_frame(&pf);
    }
}

#[test]
fn test_av1_global_motion_bit_tree_and_short_signaling_ref_mapping() {
    // AV1 §5.9.24 bit tree: 0 => IDENTITY(0), 11 => ROTZOOM(2),
    // 101 => TRANSLATION(1), 100 => AFFINE(3).
    // Feed 7 refs: [IDENTITY, TRANSLATION(0,0), IDENTITY, IDENTITY, IDENTITY, IDENTITY, IDENTITY].
    let mut w = BitWriter::default();
    w.push_bit(false); // ref 1 (LAST): IDENTITY
    // ref 2 (LAST2): TRANSLATION (`101`) with `allow_high_precision_mv = false`:
    // trans_bits = 8 -> mx = 256, range [-256, 257), ref = 0 -> subexp diff=0 is `0` + 4 zero bits!
    // Use unsigned subexp encoding of 0: `read_ns` after `i=0` (`mk=0`, `a=16`, bit=0 -> 4 bits = 0).
    w.push_bits(0b101, 3);
    w.push_bit(false); // param 0: subexp selector 0 -> 4-bit literal 0
    w.push_bits(0, 4);
    w.push_bit(false); // param 1: subexp selector 0 -> 4-bit literal 0
    w.push_bits(0, 4);
    for _ in 0..5 {
        w.push_bit(false); // refs 3..7: IDENTITY
    }
    let bytes = w.finish_zero_padded();
    let mut br = BitReader::new(&bytes);
    let slots: [Av1RefSlotMeta; 8] = std::array::from_fn(|_| Av1RefSlotMeta::default());
    let gm = parse_av1_global_motion(&mut br, false, false, 7, &[0; 7], &slots).unwrap();
    assert_eq!(gm.GmType[1], 0); // IDENTITY
    assert_eq!(gm.GmType[2], 1); // TRANSLATION
    assert_eq!(gm.gm_params[2][0], 0);
    assert_eq!(gm.gm_params[2][1], 0);
    assert_eq!(gm.GmType[3], 0);

    // AV1 §7.8 `av1_set_frame_refs`: 4 past refs (order hints 1, 2, 3, 4) and
    // 1 future ref (order hint 7) for current order_hint = 5 with 8-bit order hints.
    let mut ref_order_hint = [0u8; 8];
    ref_order_hint[0] = 1;
    ref_order_hint[1] = 2;
    ref_order_hint[2] = 3;
    ref_order_hint[3] = 4;
    ref_order_hint[4] = 7; // future relative to 5
    let mapped = av1_set_frame_refs(5, 8, &ref_order_hint, 3, 4);
    assert_eq!(mapped[0], 3); // LAST = last_frame_idx (slot 3, oh=4)
    assert_eq!(mapped[3], 4); // GOLDEN = gold_frame_idx (slot 4, oh=7)
    // Future ref (slot 4, oh=7) has positive relative dist > 0.
    assert!(av1_get_relative_dist(7, 5, true, 8) > 0);
    assert!(av1_get_relative_dist(4, 5, true, 8) < 0);
}

#[test]
fn test_sps_rejects_zero_h265_dimensions_and_overflowing_h264_mb_extent() {
    // Regression from `bitstream_parse` fuzzing: H.265 SPS with
    // `pic_width_in_luma_samples == 0` or `pic_height_in_luma_samples == 0`
    // must be rejected instead of returning `(0, 0)`.
    let fuzz_h265_zero_dim: &[u8] = &[
        0x00, 0x00, 0x79, 0x00, 0x40, 0x0a, 0x01, 0x01, 0xff, 0x0c, 0xff, 0x01, 0x60, 0x00, 0x00,
        0x03, 0x00, 0x00, 0x00, 0x00, 0x01, 0x67, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00,
        0x1e, 0xba, 0x02, 0x40, 0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00,
        0x03, 0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0xaf, 0x1d, 0x80, 0xf7, 0xe1,
        0x66, 0xf8, 0xc7, 0xec, 0xc0, 0x7a, 0x52, 0x9d, 0x6b, 0xaf, 0xac, 0xd6, 0x1b, 0x5e, 0x3c,
        0x18, 0xf0,
    ];
    assert_eq!(
        peek_bitstream_coded_extent(VideoCodec::H265, fuzz_h265_zero_dim),
        None
    );
    assert!(parse_h265_access_unit(fuzz_h265_zero_dim, &H265ParseContext::default()).is_err());

    // H.264 SPS whose `pic_width_in_mbs_minus1` would overflow `(v + 1) * 16`.
    let mut sps = BitWriter::default();
    sps.push_bits(66, 8); // Baseline profile
    sps.push_bits(0, 8); // constraints
    sps.push_bits(40, 8); // level
    sps.push_ue(0); // sps_id
    sps.push_ue(0); // log2_max_frame_num_minus4
    sps.push_ue(2); // pic_order_cnt_type
    sps.push_ue(1); // max_num_ref_frames
    sps.push_bit(false); // gaps_in_frame_num_value_allowed_flag
    sps.push_ue(0x1000_0000); // overflows (v + 1) * 16 in u32
    sps.push_ue(7); // pic_height_in_map_units_minus1
    sps.push_bit(true); // frame_mbs_only_flag
    sps.push_bit(true); // direct_8x8_inference_flag
    sps.push_bit(false); // frame_cropping_flag
    let sps_rbsp = sps.finish_rbsp();
    assert!(parse_h264_sps(&sps_rbsp).is_err());
}
