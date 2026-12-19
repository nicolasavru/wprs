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

use std::num::NonZeroU32;

use super::*;

#[test]
fn enum_format_roundtrip_variable_and_fixed_fps() {
    let pod = build_enum_format_param(
        &[PixelFormat::Bgra, PixelFormat::Bgrx],
        Some(&[DRM_FORMAT_MOD_LINEAR, 0x0100_0000_0000_0001]),
        None,
    );
    let bytes = pod.to_bytes();
    assert_eq!(bytes.len() % SPA_POD_ALIGN, 0);

    let parsed = parse_video_format(&bytes).expect("parse variable-fps enum format");
    assert_eq!(parsed.format, PixelFormat::Bgra);
    assert_eq!(
        parsed.size,
        SpaRectangle {
            width: 1920,
            height: 1080
        }
    );
    assert_eq!(parsed.framerate, SpaFraction { num: 0, denom: 1 });
    assert_eq!(
        parsed.max_framerate,
        Some(SpaFraction { num: 60, denom: 1 })
    );
    assert_eq!(parsed.modifier, Some(DRM_FORMAT_MOD_LINEAR));
    assert!(parsed.modifier_unfixated);

    let mods = parse_format_modifiers(&bytes).expect("parse modifiers");
    assert_eq!(mods, vec![DRM_FORMAT_MOD_LINEAR, 0x0100_0000_0000_0001]);

    let fixed_pod = build_enum_format_param(
        &[PixelFormat::Rgba],
        Some(&[DRM_FORMAT_MOD_LINEAR]),
        NonZeroU32::new(60),
    );
    let fixed_parsed = parse_video_format(&fixed_pod.to_bytes()).expect("parse fixed-fps format");
    assert_eq!(fixed_parsed.format, PixelFormat::Rgba);
    assert_eq!(fixed_parsed.framerate, SpaFraction { num: 60, denom: 1 });
    assert_eq!(fixed_parsed.max_framerate, None);
    assert_eq!(fixed_parsed.modifier, Some(DRM_FORMAT_MOD_LINEAR));
    assert!(!fixed_parsed.modifier_unfixated);
}

#[test]
fn parses_scalar_format_with_device_id() {
    let dev_id: u64 = 0x0000_0000_0000_e280;
    let pod = PodBuilder::build_object(SPA_TYPE_OBJECT_FORMAT, SPA_PARAM_FORMAT, |b| {
        b.prop_id(SPA_FORMAT_MEDIA_TYPE, 0, SPA_MEDIA_TYPE_VIDEO);
        b.prop_id(SPA_FORMAT_MEDIA_SUBTYPE, 0, SPA_MEDIA_SUBTYPE_RAW);
        b.prop_id(SPA_FORMAT_VIDEO_FORMAT, 0, SPA_VIDEO_FORMAT_BGRX);
        b.prop_rectangle(
            SPA_FORMAT_VIDEO_SIZE,
            0,
            SpaRectangle {
                width: 2560,
                height: 1440,
            },
        );
        b.prop_fraction(
            SPA_FORMAT_VIDEO_FRAMERATE,
            0,
            SpaFraction { num: 120, denom: 1 },
        );
        b.prop_long(SPA_FORMAT_VIDEO_MODIFIER, 0, 0x0200_0000_0000_0001);
        b.prop_bytes(SPA_FORMAT_VIDEO_DEVICE_ID, 0, &dev_id.to_ne_bytes());
    });

    let fmt = parse_video_format(&pod.to_bytes()).expect("parse scalar format");
    assert_eq!(fmt.format, PixelFormat::Bgrx);
    assert_eq!(
        fmt.size,
        SpaRectangle {
            width: 2560,
            height: 1440
        }
    );
    assert_eq!(fmt.framerate, SpaFraction { num: 120, denom: 1 });
    assert_eq!(fmt.modifier, Some(0x0200_0000_0000_0001));
    assert_eq!(fmt.device_id, Some(dev_id));
    assert!(!fmt.modifier_unfixated);
}

#[test]
fn rejects_truncated_and_malformed_format_pods() {
    assert!(parse_video_format(&[]).is_err());
    assert!(parse_video_format(&[0u8; 4]).is_err());

    // Valid object header but wrong object type.
    let bad_obj = PodBuilder::build_object(SPA_TYPE_OBJECT_PARAM_META, SPA_PARAM_META, |b| {
        b.prop_id(SPA_PARAM_META_TYPE, 0, SPA_META_HEADER);
    });
    assert!(parse_video_format(&bad_obj.to_bytes()).is_err());

    // Truncated body.
    let valid = build_enum_format_param(&[PixelFormat::Bgra], None, None).to_bytes();
    assert!(parse_video_format(&valid[..valid.len() - 4]).is_err());
}

#[test]
fn build_buffer_and_meta_params_includes_sync_timeline_when_enabled() {
    let dmabuf_sync = build_buffer_and_meta_params(true, true);
    // 2 buffer params + 4 meta params (header, damage, cursor, sync timeline).
    assert_eq!(dmabuf_sync.len(), 6);
    for pod in &dmabuf_sync {
        assert!(!pod.as_words().is_empty());
    }

    let shm_only = build_buffer_and_meta_params(false, true);
    // 1 buffer param + 3 meta params (no sync timeline for SHM).
    assert_eq!(shm_only.len(), 4);
}

#[test]
fn parses_meta_header_damage_and_sync_timeline() {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(&SPA_META_HEADER_FLAG_CORRUPTED.to_ne_bytes());
    hdr.extend_from_slice(&0u32.to_ne_bytes());
    hdr.extend_from_slice(&123_456i64.to_ne_bytes());
    hdr.extend_from_slice(&(-10i64).to_ne_bytes());
    hdr.extend_from_slice(&99u64.to_ne_bytes());
    let parsed_hdr = parse_meta_header(&hdr).expect("header parses");
    assert!(parsed_hdr.is_corrupted());
    assert_eq!(parsed_hdr.pts, 123_456);
    assert_eq!(parsed_hdr.dts_offset, -10);
    assert_eq!(parsed_hdr.seq, 99);
    assert_eq!(parse_meta_header(&hdr[..16]), None);

    // Two valid regions followed by zero-sized terminator and trailing garbage.
    let mut dmg = Vec::new();
    for (x, y, w, h) in [
        (10i32, 20i32, 100u32, 50u32),
        (0, 0, 32, 32),
        (5, 5, 0, 10),
        (1, 1, 9, 9),
    ] {
        dmg.extend_from_slice(&x.to_ne_bytes());
        dmg.extend_from_slice(&y.to_ne_bytes());
        dmg.extend_from_slice(&w.to_ne_bytes());
        dmg.extend_from_slice(&h.to_ne_bytes());
    }
    assert_eq!(
        parse_meta_video_damage(&dmg),
        vec![
            DamageRect {
                x: 10,
                y: 20,
                width: 100,
                height: 50
            },
            DamageRect {
                x: 0,
                y: 0,
                width: 32,
                height: 32
            },
        ]
    );

    let mut tl = Vec::new();
    tl.extend_from_slice(&SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE.to_ne_bytes());
    tl.extend_from_slice(&0u32.to_ne_bytes());
    tl.extend_from_slice(&7u64.to_ne_bytes());
    tl.extend_from_slice(&8u64.to_ne_bytes());
    let parsed_tl = parse_meta_sync_timeline(&tl).expect("timeline parses");
    assert_eq!(parsed_tl.flags, SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE);
    assert_eq!(parsed_tl.acquire_point, 7);
    assert_eq!(parsed_tl.release_point, 8);
    assert_eq!(parse_meta_sync_timeline(&tl[..8]), None);
}

#[test]
fn parses_meta_cursor_position_bitmap_hidden_and_rejects_corrupt_offsets() {
    // id == 0 means no cursor update.
    assert_eq!(parse_meta_cursor(&[0u8; SIZEOF_SPA_META_CURSOR]), None);

    // Position-only update (`bitmap_offset == 0`).
    let mut pos_only = Vec::new();
    pos_only.extend_from_slice(&1u32.to_ne_bytes()); // id
    pos_only.extend_from_slice(&0u32.to_ne_bytes()); // flags
    pos_only.extend_from_slice(&320i32.to_ne_bytes()); // x
    pos_only.extend_from_slice(&240i32.to_ne_bytes()); // y
    pos_only.extend_from_slice(&4i32.to_ne_bytes()); // hotspot_x
    pos_only.extend_from_slice(&6i32.to_ne_bytes()); // hotspot_y
    pos_only.extend_from_slice(&0u32.to_ne_bytes()); // bitmap_offset
    let cur = parse_meta_cursor(&pos_only).expect("position-only cursor");
    assert_eq!(cur.x, 320);
    assert_eq!(cur.y, 240);
    assert_eq!(cur.bitmap, None);

    // Inline 2x2 BGRA cursor bitmap.
    let mut with_bmp = Vec::new();
    with_bmp.extend_from_slice(&2u32.to_ne_bytes());
    with_bmp.extend_from_slice(&0u32.to_ne_bytes());
    with_bmp.extend_from_slice(&100i32.to_ne_bytes());
    with_bmp.extend_from_slice(&200i32.to_ne_bytes());
    with_bmp.extend_from_slice(&1i32.to_ne_bytes());
    with_bmp.extend_from_slice(&2i32.to_ne_bytes());
    with_bmp.extend_from_slice(&(SIZEOF_SPA_META_CURSOR as u32).to_ne_bytes());
    // spa_meta_bitmap
    with_bmp.extend_from_slice(&SPA_VIDEO_FORMAT_BGRA.to_ne_bytes());
    with_bmp.extend_from_slice(&2u32.to_ne_bytes()); // width
    with_bmp.extend_from_slice(&2u32.to_ne_bytes()); // height
    with_bmp.extend_from_slice(&8i32.to_ne_bytes()); // stride
    with_bmp.extend_from_slice(&(SIZEOF_SPA_META_BITMAP as u32).to_ne_bytes()); // data_offset
    let pixels = vec![0xaa; 16];
    with_bmp.extend_from_slice(&pixels);
    let parsed = parse_meta_cursor(&with_bmp).expect("cursor with bitmap");
    assert_eq!(
        parsed.bitmap,
        Some(CursorBitmap::Image {
            format: PixelFormat::Bgra,
            width: 2,
            height: 2,
            stride: 8,
            pixels,
        })
    );

    // Explicit hidden cursor (`data_offset == 0`).
    let mut hidden = with_bmp[..SIZEOF_SPA_META_CURSOR + SIZEOF_SPA_META_BITMAP].to_vec();
    hidden[SIZEOF_SPA_META_CURSOR + 16..SIZEOF_SPA_META_CURSOR + 20]
        .copy_from_slice(&0u32.to_ne_bytes());
    let parsed_hidden = parse_meta_cursor(&hidden).expect("hidden cursor");
    assert_eq!(parsed_hidden.bitmap, Some(CursorBitmap::Hidden));

    // Reject self-overlapping bitmap_offset < SIZEOF_SPA_META_CURSOR.
    let mut bad_offset = with_bmp.clone();
    bad_offset[24..28].copy_from_slice(&4u32.to_ne_bytes());
    assert_eq!(parse_meta_cursor(&bad_offset), None);

    // Reject truncated pixel payload.
    assert_eq!(parse_meta_cursor(&with_bmp[..with_bmp.len() - 1]), None);
}
