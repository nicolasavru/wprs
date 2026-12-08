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

use std::collections::HashSet;
use std::str::FromStr;

use super::*;
use crate::serialization::wayland::SinglePixelBuffer;

#[test]
fn test_rgba8_hex_parsing_and_display() {
    let cases = [
        ("#f0a", Rgba8::rgb(0xff, 0x00, 0xaa), "#ff00aa"),
        ("#F0A", Rgba8::rgb(0xff, 0x00, 0xaa), "#ff00aa"),
        ("#0f8c", Rgba8::new(0x00, 0xff, 0x88, 0xcc), "#00ff88cc"),
        ("#123456", Rgba8::rgb(0x12, 0x34, 0x56), "#123456"),
        ("#AbCdEf", Rgba8::rgb(0xab, 0xcd, 0xef), "#abcdef"),
        ("#12345678", Rgba8::new(0x12, 0x34, 0x56, 0x78), "#12345678"),
        ("#123456ff", Rgba8::rgb(0x12, 0x34, 0x56), "#123456"),
        ("#00000000", Rgba8::new(0x00, 0x00, 0x00, 0x00), "#00000000"),
        ("#fff", Rgba8::rgb(0xff, 0xff, 0xff), "#ffffff"),
        ("#ffff", Rgba8::rgb(0xff, 0xff, 0xff), "#ffffff"),
    ];
    for (input, expected, canonical) in cases {
        let parsed = Rgba8::from_str(input).unwrap();
        assert_eq!(parsed, expected, "input={input:?}");
        assert_eq!(parsed.to_string(), canonical, "input={input:?}");
        assert_eq!(Rgba8::from_str(&parsed.to_string()).unwrap(), expected);
    }

    for invalid in [
        "",
        "#",
        "#1",
        "#12",
        "#12345",
        "#1234567",
        "#123456789",
        "123456",
        "ff00aa",
        "#ggg",
        "#12345g",
        "#+12345",
        " #123456",
        "#123456 ",
        "#12 456",
        "#12345\u{00e9}",
    ] {
        assert!(
            Rgba8::from_str(invalid).is_err(),
            "expected error for {invalid:?}"
        );
    }
}

#[test]
fn test_rgba8_premultiplied_invariants() {
    // Opaque color stays exact in both BGRA8 and RGBA32.
    let opaque = Rgba8::rgb(0x1e, 0x88, 0xe5);
    assert_eq!(opaque.to_premultiplied_bgra8(), [0xe5, 0x88, 0x1e, 0xff]);
    assert_eq!(
        opaque.to_single_pixel_rgba32(),
        [0x1e1e_1e1e, 0x8888_8888, 0xe5e5_e5e5, u32::MAX]
    );

    // Fully transparent color zeroes all color channels.
    let clear = Rgba8::new(0xff, 0x80, 0x40, 0x00);
    assert_eq!(clear.to_premultiplied_bgra8(), [0, 0, 0, 0]);
    assert_eq!(clear.to_single_pixel_rgba32(), [0, 0, 0, 0]);

    // Half-alpha rounding and exact agreement with `SinglePixelBuffer::to_bgra8`.
    let half = Rgba8::new(0xff, 0x80, 0x00, 0x80);
    let bgra = half.to_premultiplied_bgra8();
    assert_eq!(bgra, [0x00, 0x40, 0x80, 0x80]);
    let [r32, g32, b32, a32] = half.to_single_pixel_rgba32();
    assert!(r32 <= a32 && g32 <= a32 && b32 <= a32);
    let (spb_bgra, _) = SinglePixelBuffer {
        r: r32,
        g: g32,
        b: b32,
        a: a32,
    }
    .to_bgra8();
    assert_eq!(spb_bgra, bgra);

    // Sweep representative channel/alpha grid (all 256x256 outside Miri, dense
    // boundary + strided sweep under Miri so it stays fast).
    let step: u8 = if cfg!(miri) { 17 } else { 1 };
    let mut a = 0u16;
    while a <= 255 {
        let a8 = a as u8;
        let mut c = 0u16;
        while c <= 255 {
            let c8 = c as u8;
            let rgba = Rgba8::new(c8, 255 - c8, c8 / 2, a8);
            let bgra8 = rgba.to_premultiplied_bgra8();
            assert_eq!(bgra8[3], a8);
            assert!(bgra8[0] <= a8 && bgra8[1] <= a8 && bgra8[2] <= a8);

            let [r32, g32, b32, a32] = rgba.to_single_pixel_rgba32();
            assert_eq!(a32, (a8 as u32) * 0x0101_0101);
            assert!(r32 <= a32 && g32 <= a32 && b32 <= a32);

            let (roundtrip_bgra, _) = SinglePixelBuffer {
                r: r32,
                g: g32,
                b: b32,
                a: a32,
            }
            .to_bgra8();
            assert_eq!(
                roundtrip_bgra, bgra8,
                "BGRA8 and SinglePixelBuffer rounding must match for {rgba:?}"
            );
            c += u16::from(step);
        }
        a += u16::from(step);
    }
}

#[test]
fn test_host_color_palette_and_deterministic_derivation() {
    // All 16 palette colors must be unique, opaque, and perceptually separated.
    let unique: HashSet<Rgba8> = HOST_COLOR_PALETTE.into_iter().collect();
    assert_eq!(unique.len(), 16);
    for (i, a) in HOST_COLOR_PALETTE.iter().enumerate() {
        assert_eq!(a.a, 255);
        for b in &HOST_COLOR_PALETTE[i + 1..] {
            let dr = i32::from(a.r) - i32::from(b.r);
            let dg = i32::from(a.g) - i32::from(b.g);
            let db = i32::from(a.b) - i32::from(b.b);
            let dist_sq = dr * dr + dg * dg + db * db;
            assert!(
                dist_sq >= 45 * 45,
                "palette colors {a} and {b} are too close (dist_sq={dist_sq})"
            );
        }
    }

    // Deterministic output and preference order:
    // remote_host_id > title_prefix > server_instance_id > palette[0].
    let host_a = [0x11; 16];
    let host_b = [0x22; 16];
    let inst_a = [0xaa; 16];
    let inst_b = [0xbb; 16];

    let color_a = derive_host_color(host_a, inst_a, "[a] ");
    assert_eq!(color_a, derive_host_color(host_a, inst_b, "[other] "));
    assert!(HOST_COLOR_PALETTE.contains(&color_a));

    // Distinct remote_host_ids spread across the palette.
    let mut seen = HashSet::new();
    for k in 1u8..=64 {
        let mut id = [0u8; 16];
        id[0] = k;
        id[15] = k.wrapping_mul(37);
        seen.insert(derive_host_color(id, [0; 16], ""));
    }
    assert!(
        seen.len() >= 12,
        "expected good palette spread across 64 distinct hosts, got only {} colors",
        seen.len()
    );
    assert_ne!(
        derive_host_color(host_a, [0; 16], ""),
        derive_host_color(host_b, [0; 16], "")
    );

    // Fallback to title_prefix when remote_host_id is all zeros.
    let from_prefix = derive_host_color([0; 16], inst_a, "[workstation-a] ");
    assert_eq!(
        from_prefix,
        derive_host_color([0; 16], inst_b, "[workstation-a] ")
    );
    assert!(HOST_COLOR_PALETTE.contains(&from_prefix));

    // Fallback to server_instance_id when remote_host_id is zero and title_prefix is empty.
    let from_inst = derive_host_color([0; 16], inst_a, "");
    assert!(HOST_COLOR_PALETTE.contains(&from_inst));

    // Fallback to palette[0] when all inputs are zero/empty.
    assert_eq!(
        derive_host_color([0; 16], [0; 16], ""),
        HOST_COLOR_PALETTE[0]
    );
}

#[test]
fn test_border_color_and_width_parsing_and_ron() {
    assert_eq!(BorderColor::default(), BorderColor::Off);
    assert!(!BorderColor::Off.is_enabled());
    assert!(BorderColor::Auto.is_enabled());
    assert!(BorderColor::Fixed(Rgba8::rgb(1, 2, 3)).is_enabled());

    assert_eq!(BorderColor::from_str("off").unwrap(), BorderColor::Off);
    assert_eq!(BorderColor::from_str("OFF").unwrap(), BorderColor::Off);
    assert_eq!(BorderColor::from_str("auto").unwrap(), BorderColor::Auto);
    assert_eq!(BorderColor::from_str("Auto").unwrap(), BorderColor::Auto);
    assert_eq!(
        BorderColor::from_str("#3a7").unwrap(),
        BorderColor::Fixed(Rgba8::rgb(0x33, 0xaa, 0x77))
    );
    assert_eq!(
        BorderColor::from_str("#12345680").unwrap(),
        BorderColor::Fixed(Rgba8::new(0x12, 0x34, 0x56, 0x80))
    );

    for bad in ["", "none", "true", "red", "ff0000", "#12345", "auto "] {
        assert!(
            BorderColor::from_str(bad).is_err(),
            "expected error for {bad:?}"
        );
    }

    for color in [
        BorderColor::Off,
        BorderColor::Auto,
        BorderColor::Fixed(Rgba8::rgb(0x12, 0x34, 0x56)),
        BorderColor::Fixed(Rgba8::new(0x12, 0x34, 0x56, 0x80)),
    ] {
        let ron_str = ron::to_string(&color).unwrap();
        assert_eq!(ron::from_str::<BorderColor>(&ron_str).unwrap(), color);
    }
    assert!(ron::from_str::<BorderColor>("\"red\"").is_err());
    assert!(ron::from_str::<BorderColor>("\"123456\"").is_err());

    assert_eq!(BorderColor::Off.resolve([1; 16], [2; 16], "[a] "), None);
    assert_eq!(
        BorderColor::Auto.resolve([1; 16], [2; 16], "[a] "),
        Some(derive_host_color([1; 16], [2; 16], "[a] "))
    );
    let fixed = Rgba8::new(0xaa, 0xbb, 0xcc, 0xdd);
    assert_eq!(
        BorderColor::Fixed(fixed).resolve([1; 16], [2; 16], "[a] "),
        Some(fixed)
    );

    // BorderWidth bounds: 1..=64, default 2.
    assert_eq!(BorderWidth::default(), BorderWidth::DEFAULT);
    assert_eq!(BorderWidth::default().get(), 2);
    assert_eq!(BorderWidth::from_str("1").unwrap().get(), 1);
    assert_eq!(BorderWidth::from_str("64").unwrap().get(), 64);
    assert_eq!(BorderWidth::new(4).unwrap().to_string(), "4");
    for bad in ["0", "65", "999", "-1", "abc", ""] {
        assert!(
            BorderWidth::from_str(bad).is_err(),
            "expected error for {bad:?}"
        );
    }
    let ron_w = ron::to_string(&BorderWidth::new(6).unwrap()).unwrap();
    assert_eq!(ron_w, "6");
    assert_eq!(
        ron::from_str::<BorderWidth>(&ron_w).unwrap(),
        BorderWidth::new(6).unwrap()
    );
    assert!(ron::from_str::<BorderWidth>("0").is_err());
    assert!(ron::from_str::<BorderWidth>("65").is_err());
}
