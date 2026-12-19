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

//! Fuzz harness for `wprsc`'s pure-Rust AV1 OBU, H.264 Annex-B, and H.265
//! Annex-B bitstream parsers, `peek_bitstream_coded_extent`, and DPB slot
//! trackers (`F1`).

use wprs_protocol::serialization::VideoCodec;
use wprsc::video::bitstream::Av1ParseContext;
use wprsc::video::bitstream::Av1RefSlotMeta;
use wprsc::video::bitstream::BitReader;
use wprsc::video::bitstream::H264ParseContext;
use wprsc::video::bitstream::H265ParseContext;
use wprsc::video::bitstream::ParsedAv1Frame;
use wprsc::video::bitstream::av1_set_frame_refs;
use wprsc::video::bitstream::parse_av1_access_unit;
use wprsc::video::bitstream::parse_av1_global_motion;
use wprsc::video::bitstream::parse_h264_access_unit;
use wprsc::video::bitstream::parse_h264_pps;
use wprsc::video::bitstream::parse_h264_sps;
use wprsc::video::bitstream::parse_h265_access_unit;
use wprsc::video::bitstream::parse_h265_pps;
use wprsc::video::bitstream::parse_h265_sps;
use wprsc::video::bitstream::parse_h265_vps;
use wprsc::video::bitstream::peek_bitstream_coded_extent;
use wprsc::video::bitstream::read_leb128;
use wprsc::video::bitstream::split_annex_b_nalus;
use wprsc::video::bitstream::unescape_rbsp;
use wprsc::video::vulkan_decode::Av1DpbSlotTracker;
use wprsc::video::vulkan_decode::Av1PhysicalSlotInfo;
use wprsc::video::vulkan_decode::H26xDpbSlotTracker;
use wprsc::video::vulkan_decode::H26xPhysicalSlotInfo;
use wprsc::video::vulkan_decode::populate_h265_ref_pic_sets;

const MAX_SEQUENCE_FRAMES: usize = 8;

fn take_length_prefixed_frames(mut rest: &[u8]) -> Vec<&[u8]> {
    let mut frames = Vec::new();
    while rest.len() >= 2 && frames.len() < MAX_SEQUENCE_FRAMES {
        let len = usize::from(u16::from_le_bytes([rest[0], rest[1]]));
        rest = &rest[2..];
        if len > rest.len() {
            frames.push(rest);
            break;
        }
        frames.push(&rest[..len]);
        rest = &rest[len..];
    }
    if frames.is_empty() && !rest.is_empty() {
        frames.push(rest);
    }
    frames
}

fn check_av1_frame_invariants(au: &[u8], frame: &ParsedAv1Frame) {
    assert!(
        frame.frame_width > 0 && frame.frame_height > 0,
        "parsed AV1 frame must have non-zero dimensions"
    );
    assert!(
        usize::try_from(frame.frame_header_offset).is_ok_and(|off| off <= au.len()),
        "AV1 frame_header_offset out of bounds"
    );
    assert_eq!(
        frame.tile_offsets.len(),
        frame.tile_sizes.len(),
        "AV1 tile_offsets and tile_sizes length mismatch"
    );
    for (&off, &sz) in frame.tile_offsets.iter().zip(frame.tile_sizes.iter()) {
        let end = u64::from(off) + u64::from(sz);
        assert!(
            end <= au.len() as u64,
            "AV1 tile ({off}..+{sz}) exceeds access unit length {}",
            au.len()
        );
    }
}

fn fuzz_av1_single(body: &[u8]) {
    let _ = read_leb128(body, 0);
    if let Some((w, h)) = peek_bitstream_coded_extent(VideoCodec::Av1, body) {
        assert!(w > 0 && h > 0);
    }
    let ctx = Av1ParseContext::default();
    if let Ok(frame) = parse_av1_access_unit(body, &ctx) {
        check_av1_frame_invariants(body, &frame);
    }
}

fn fuzz_av1_sequence(body: &[u8]) {
    let Some((&slot_cfg, rest)) = body.split_first() else {
        return;
    };
    let num_dpb_slots = usize::from(slot_cfg % 8) + 2;
    let mut ctx = Av1ParseContext::default();
    let mut dpb = Av1DpbSlotTracker::new(num_dpb_slots);

    for au in take_length_prefixed_frames(rest) {
        let _ = peek_bitstream_coded_extent(VideoCodec::Av1, au);
        let Ok(frame) = parse_av1_access_unit(au, &ctx) else {
            continue;
        };
        check_av1_frame_invariants(au, &frame);

        let is_intra = frame.is_keyframe || frame.frame_type == 2;
        let ref_slots = dpb.reference_name_slot_indices(is_intra, &frame.ref_frame_idx);
        let mut used_refs = Vec::new();
        for slot in ref_slots {
            if slot >= 0 {
                let s = slot as usize;
                assert!(s < num_dpb_slots);
                if !used_refs.contains(&s) {
                    used_refs.push(s);
                }
            }
        }
        if let Some(setup_slot) =
            dpb.pick_setup_slot(frame.refresh_frame_flags, frame.is_keyframe, &used_refs)
        {
            assert!(setup_slot < num_dpb_slots);
            if !frame.is_keyframe {
                assert!(
                    !used_refs.contains(&setup_slot),
                    "AV1 setup_slot {setup_slot} collided with active reference slot"
                );
            }
            let info = Av1PhysicalSlotInfo {
                frame_type: frame.frame_type as u8,
                ref_frame_sign_bias: frame.ref_frame_sign_bias,
                order_hint: frame.order_hint,
                saved_order_hints: frame.ref_order_hint,
                disable_frame_end_update_cdf: frame.disable_frame_end_update_cdf,
                segmentation_enabled: frame.segmentation_enabled,
            };
            dpb.commit(setup_slot, frame.refresh_frame_flags, info);
        } else {
            dpb.reset();
        }
        ctx.commit_frame(&frame);
    }
}

fn fuzz_h264_single(body: &[u8]) {
    if let Some((w, h)) = peek_bitstream_coded_extent(VideoCodec::H264, body) {
        assert!(w > 0 && h > 0);
    }
    if let Ok(nalus) = split_annex_b_nalus(body) {
        for nalu in &nalus {
            assert!(nalu.annex_b_offset < body.len());
            let _ = unescape_rbsp(nalu.nalu_bytes);
            if let Some((&hdr, payload)) = nalu.nalu_bytes.split_first() {
                match hdr & 0x1F {
                    7 => {
                        if let Ok(sps) = parse_h264_sps(payload) {
                            let (w, h) = sps.coded_extent();
                            assert!(w > 0 && h > 0);
                        }
                    },
                    8 => {
                        let _ = parse_h264_pps(payload);
                    },
                    _ => {},
                }
            }
        }
    }
    let _ = parse_h264_sps(body);
    let _ = parse_h264_pps(body);
    let ctx = H264ParseContext::default();
    if let Ok(frame) = parse_h264_access_unit(body, &ctx) {
        for &off in &frame.slice_offsets {
            assert!((off as usize) < body.len());
        }
    }
}

fn fuzz_h264_sequence(body: &[u8]) {
    let Some((&slot_cfg, rest)) = body.split_first() else {
        return;
    };
    let num_dpb_slots = usize::from(slot_cfg % 8) + 2;
    let mut ctx = H264ParseContext::default();
    let mut dpb = H26xDpbSlotTracker::new(num_dpb_slots);

    for au in take_length_prefixed_frames(rest) {
        let Ok(frame) = parse_h264_access_unit(au, &ctx) else {
            continue;
        };
        for &off in &frame.slice_offsets {
            assert!((off as usize) < au.len());
        }
        let active = dpb.active_slots();
        let protected: Vec<usize> = active.iter().map(|&(slot, _)| slot).collect();
        let setup_slot = dpb.pick_setup_slot(frame.is_idr, &protected);
        assert!(setup_slot < num_dpb_slots);
        dpb.commit(
            setup_slot,
            frame.is_idr,
            frame.is_reference,
            H26xPhysicalSlotInfo {
                frame_num: frame.frame_num,
                poc: frame.poc,
            },
        );
        let max_refs = ctx
            .sps
            .as_ref()
            .or(frame.new_sps.as_ref())
            .map_or(1, |s| usize::from(s.max_num_ref_frames).max(1));
        dpb.evict_to_max_refs(max_refs, setup_slot);
        ctx.commit_frame(&frame);
    }
}

fn fuzz_h265_single(body: &[u8]) {
    if let Some((w, h)) = peek_bitstream_coded_extent(VideoCodec::H265, body) {
        assert!(w > 0 && h > 0);
    }
    if let Ok(nalus) = split_annex_b_nalus(body) {
        for nalu in &nalus {
            assert!(nalu.annex_b_offset < body.len());
            let _ = unescape_rbsp(nalu.nalu_bytes);
            if nalu.nalu_bytes.len() >= 2 {
                let nal_type = (nalu.nalu_bytes[0] >> 1) & 0x3F;
                let payload = &nalu.nalu_bytes[2..];
                match nal_type {
                    32 => {
                        let _ = parse_h265_vps(payload);
                    },
                    33 => {
                        let _ = parse_h265_sps(payload);
                    },
                    34 => {
                        let _ = parse_h265_pps(payload);
                    },
                    _ => {},
                }
            }
        }
    }
    let _ = parse_h265_vps(body);
    let _ = parse_h265_sps(body);
    let _ = parse_h265_pps(body);
    let ctx = H265ParseContext::default();
    if let Ok(frame) = parse_h265_access_unit(body, &ctx) {
        for &off in &frame.slice_segment_offsets {
            assert!((off as usize) < body.len());
        }
    }
}

fn fuzz_h265_sequence(body: &[u8]) {
    let Some((&slot_cfg, rest)) = body.split_first() else {
        return;
    };
    let num_dpb_slots = usize::from(slot_cfg % 8) + 2;
    let mut ctx = H265ParseContext::default();
    let mut dpb = H26xDpbSlotTracker::new(num_dpb_slots);

    for au in take_length_prefixed_frames(rest) {
        let Ok(mut frame) = parse_h265_access_unit(au, &ctx) else {
            continue;
        };
        for &off in &frame.slice_segment_offsets {
            assert!((off as usize) < au.len());
        }
        if frame.has_explicit_rps {
            let mut allowed = Vec::with_capacity(
                frame.rps_curr_before_pocs.len()
                    + frame.rps_curr_after_pocs.len()
                    + frame.rps_foll_pocs.len(),
            );
            allowed.extend_from_slice(&frame.rps_curr_before_pocs);
            allowed.extend_from_slice(&frame.rps_curr_after_pocs);
            allowed.extend_from_slice(&frame.rps_foll_pocs);
            dpb.retain_only_pocs(&allowed);
        }
        let active = dpb.active_slots();
        let protected: Vec<usize> = active.iter().map(|&(slot, _)| slot).collect();
        let setup_slot = dpb.pick_setup_slot(frame.is_idr, &protected);
        assert!(setup_slot < num_dpb_slots);
        populate_h265_ref_pic_sets(
            frame.poc,
            &active,
            frame
                .has_explicit_rps
                .then_some(frame.rps_curr_before_pocs.as_slice()),
            frame
                .has_explicit_rps
                .then_some(frame.rps_curr_after_pocs.as_slice()),
            &mut frame.std_pic_info,
        );
        dpb.commit(
            setup_slot,
            frame.is_idr,
            frame.is_reference,
            H26xPhysicalSlotInfo {
                frame_num: 0,
                poc: frame.poc,
            },
        );
        ctx.commit_frame(&frame);
    }
}

fn fuzz_av1_gm_and_refs(body: &[u8]) {
    if body.len() < 18 {
        let br = BitReader::new(body);
        let _ = br.more_rbsp_data();
        return;
    }
    let flags = body[0];
    let frame_is_intra = (flags & 1) != 0;
    let allow_high_precision_mv = (flags & 2) != 0;
    let primary_ref_frame = body[1] % 8;
    let order_hint = body[2];
    let order_hint_bits = body[3] % 9;
    let last_frame_idx = body[4] & 7;
    let gold_frame_idx = body[5] & 7;

    let mut ref_order_hint = [0u8; 8];
    ref_order_hint.copy_from_slice(&body[6..14]);
    let mapped = av1_set_frame_refs(
        order_hint,
        order_hint_bits,
        &ref_order_hint,
        last_frame_idx,
        gold_frame_idx,
    );
    for slot in mapped {
        assert!(slot < 8, "av1_set_frame_refs returned invalid slot {slot}");
    }

    let slots: [Av1RefSlotMeta; 8] = std::array::from_fn(|i| Av1RefSlotMeta {
        valid: (flags & (1u8 << ((i % 4) + 4))) != 0,
        order_hint: ref_order_hint[i],
        ..Av1RefSlotMeta::default()
    });
    let mut br = BitReader::new(&body[14..]);
    let _ = br.more_rbsp_data();
    let _ = parse_av1_global_motion(
        &mut br,
        frame_is_intra,
        allow_high_precision_mv,
        primary_ref_frame,
        &mapped,
        &slots,
    );
}

fn fuzz_peek_and_primitives(body: &[u8]) {
    for codec in [VideoCodec::Av1, VideoCodec::H264, VideoCodec::H265] {
        if let Some((w, h)) = peek_bitstream_coded_extent(codec, body) {
            assert!(w > 0 && h > 0);
        }
    }
    if let Ok(nalus) = split_annex_b_nalus(body) {
        for nalu in nalus {
            assert!(nalu.annex_b_offset < body.len());
            let _ = unescape_rbsp(nalu.nalu_bytes);
        }
    }
    let _ = unescape_rbsp(body);
    let _ = read_leb128(body, 0);
    let br = BitReader::new(body);
    let _ = br.more_rbsp_data();
}

pub fn fuzz(data: &[u8]) {
    let Some((&selector, body)) = data.split_first() else {
        return;
    };
    match selector % 8 {
        0 => fuzz_av1_single(body),
        1 => fuzz_av1_sequence(body),
        2 => fuzz_h264_single(body),
        3 => fuzz_h264_sequence(body),
        4 => fuzz_h265_single(body),
        5 => fuzz_h265_sequence(body),
        6 => fuzz_av1_gm_and_refs(body),
        _ => fuzz_peek_and_primitives(body),
    }
}
