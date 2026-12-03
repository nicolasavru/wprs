// Copyright 2024 Google LLC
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

use super::*;

#[test]
fn test_compression_cli_and_ron_parsing() {
    // CompressionKind Display / FromStr / RON
    assert_eq!(CompressionKind::default(), CompressionKind::Lossless);
    for (s, expected) in [
        ("lossless", CompressionKind::Lossless),
        ("hybrid", CompressionKind::Hybrid),
    ] {
        assert_eq!(CompressionKind::from_str(s).unwrap(), expected);
        assert_eq!(expected.to_string(), s);
    }
    for bad in ["", "Lossless", "jpeg", "lossy"] {
        assert!(CompressionKind::from_str(bad).is_err());
    }

    // JpegQuality bounds (`1..=100`), CLI parser, and RON roundtrip / rejection
    assert_eq!(JpegQuality::default().get(), DEFAULT_JPEG_QUALITY);
    assert_eq!(JpegQuality::from_str("1").unwrap().get(), 1);
    assert_eq!(JpegQuality::from_str("90").unwrap().get(), 90);
    assert_eq!(JpegQuality::from_str("100").unwrap().get(), 100);
    assert_eq!(JpegQuality::new(85).unwrap().to_string(), "85");
    for bad in ["0", "101", "255", "-1", "abc"] {
        assert!(JpegQuality::from_str(bad).is_err());
    }
    let ron_q = ron::to_string(&JpegQuality::new(85).unwrap()).unwrap();
    assert_eq!(ron_q, "85");
    assert_eq!(
        ron::from_str::<JpegQuality>(&ron_q).unwrap(),
        JpegQuality::new(85).unwrap()
    );
    assert!(ron::from_str::<JpegQuality>("0").is_err());
    assert!(ron::from_str::<JpegQuality>("101").is_err());

    // bpaf parsers accept valid flags and reject out-of-range / invalid values
    let empty: &[&str] = &[];
    let mode_opts = compression_mode().to_options();
    assert_eq!(mode_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        mode_opts
            .run_inner(&["--compression-mode", "hybrid"][..])
            .unwrap(),
        Some(CompressionKind::Hybrid)
    );
    assert!(
        mode_opts
            .run_inner(&["--compression-mode", "turbo"][..])
            .is_err()
    );

    let qual_opts = jpeg_quality().to_options();
    assert_eq!(qual_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        qual_opts.run_inner(&["--jpeg-quality", "85"][..]).unwrap(),
        Some(JpegQuality::new(85).unwrap())
    );
    assert!(qual_opts.run_inner(&["--jpeg-quality", "0"][..]).is_err());
    assert!(qual_opts.run_inner(&["--jpeg-quality", "101"][..]).is_err());

    let sub_opts = jpeg_subsamp().to_options();
    assert_eq!(sub_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        sub_opts.run_inner(&["--jpeg-subsamp", "420"][..]).unwrap(),
        Some(JpegSubsamp::Sub420)
    );
    assert!(sub_opts.run_inner(&["--jpeg-subsamp", "411"][..]).is_err());
}

#[test]
fn test_xwayland_backend_cli_and_ron_parsing() {
    assert_eq!(
        XwaylandBackend::default(),
        XwaylandBackend::XwaylandXdgShell
    );
    for (s, expected, enabled, binary) in [
        ("disabled", XwaylandBackend::Disabled, false, None),
        (
            "xwayland-xdg-shell",
            XwaylandBackend::XwaylandXdgShell,
            true,
            Some("xwayland-xdg-shell"),
        ),
        (
            "xwayland-satellite",
            XwaylandBackend::XwaylandSatellite,
            true,
            Some("xwayland-satellite"),
        ),
    ] {
        assert_eq!(XwaylandBackend::from_str(s).unwrap(), expected);
        assert_eq!(expected.to_string(), s);
        assert_eq!(expected.is_enabled(), enabled);
        assert_eq!(expected.default_binary(), binary);

        let serialized = ron::to_string(&expected).unwrap();
        assert_eq!(
            ron::from_str::<XwaylandBackend>(&serialized).unwrap(),
            expected
        );
    }
    for bad in ["", "none", "true", "false", "XwaylandSatellite", "xwayland"] {
        assert!(XwaylandBackend::from_str(bad).is_err());
    }

    let empty: &[&str] = &[];
    let xw_opts = xwayland().to_options();
    assert_eq!(xw_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        xw_opts.run_inner(&["--xwayland", "disabled"][..]).unwrap(),
        Some(XwaylandBackend::Disabled)
    );
    assert_eq!(
        xw_opts
            .run_inner(&["--xwayland", "xwayland-xdg-shell"][..])
            .unwrap(),
        Some(XwaylandBackend::XwaylandXdgShell)
    );
    assert_eq!(
        xw_opts
            .run_inner(&["--xwayland", "xwayland-satellite"][..])
            .unwrap(),
        Some(XwaylandBackend::XwaylandSatellite)
    );
    assert!(xw_opts.run_inner(&["--xwayland", "none"][..]).is_err());
}

#[test]
fn test_tile_cache_cli_and_ron_parsing() {
    assert_eq!(TileCacheL1MiB::default().get(), DEFAULT_TILE_CACHE_L1_MIB);
    assert_eq!(
        TileCacheL1MiB::default().bytes(),
        DEFAULT_TILE_CACHE_L1_MIB as usize * 1024 * 1024
    );
    assert_eq!(TileCacheL2MiB::default().get(), DEFAULT_TILE_CACHE_L2_MIB);
    assert_eq!(
        TileCacheL2MiB::default().bytes(),
        DEFAULT_TILE_CACHE_L2_MIB as usize * 1024 * 1024
    );

    assert_eq!(TileCacheL1MiB::from_str("0").unwrap().bytes(), 0);
    assert_eq!(
        TileCacheL1MiB::from_str("4096").unwrap().to_string(),
        "4096"
    );
    assert!(TileCacheL1MiB::from_str("4097").is_err());
    assert!(TileCacheL1MiB::from_str("-1").is_err());

    assert_eq!(TileCacheL2MiB::from_str("0").unwrap().bytes(), 0);
    assert_eq!(
        TileCacheL2MiB::from_str("1024").unwrap().to_string(),
        "1024"
    );
    assert!(TileCacheL2MiB::from_str("1025").is_err());
    assert!(TileCacheL2MiB::from_str("abc").is_err());

    let ron_l1 = ron::to_string(&TileCacheL1MiB::new(128).unwrap()).unwrap();
    assert_eq!(ron_l1, "128");
    assert_eq!(
        ron::from_str::<TileCacheL1MiB>(&ron_l1).unwrap(),
        TileCacheL1MiB::new(128).unwrap()
    );
    assert!(ron::from_str::<TileCacheL1MiB>("4097").is_err());
    assert!(ron::from_str::<TileCacheL2MiB>("1025").is_err());

    let empty: &[&str] = &[];
    let l1_opts = tile_cache_l1_mib().to_options();
    assert_eq!(l1_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        l1_opts
            .run_inner(&["--tile-cache-l1-mib", "0"][..])
            .unwrap(),
        Some(TileCacheL1MiB::new(0).unwrap())
    );
    assert!(
        l1_opts
            .run_inner(&["--tile-cache-l1-mib", "4097"][..])
            .is_err()
    );

    let l2_opts = tile_cache_l2_mib().to_options();
    assert_eq!(l2_opts.run_inner(empty).unwrap(), None);
    assert_eq!(
        l2_opts
            .run_inner(&["--tile-cache-l2-mib", "512"][..])
            .unwrap(),
        Some(TileCacheL2MiB::new(512).unwrap())
    );
    assert!(
        l2_opts
            .run_inner(&["--tile-cache-l2-mib", "1025"][..])
            .is_err()
    );
}
