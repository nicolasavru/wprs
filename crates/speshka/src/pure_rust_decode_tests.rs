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

#[cfg(all(feature = "encode", feature = "jpeg", not(miri)))]
use crate::format::JpegQuality;
#[cfg(all(feature = "encode", feature = "jpeg", not(miri)))]
use crate::pure_rust_decode::PureRustJpegDecompressor;
use crate::pure_rust_decode::ValidatedJpegHeaders;
use crate::pure_rust_decode::validate_abbreviated_jpeg_headers;

/// Builds a minimal syntactically valid abbreviated baseline JPEG header + SOS
/// + `entropy` bytes for unit-testing header/entropy validation without FFI.
fn build_synthetic_jpeg(
    w: u16,
    h: u16,
    samp: [u8; 3],
    ss: u8,
    se: u8,
    ah_al: u8,
    include_dht: bool,
    entropy_and_trailer: &[u8],
) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    if include_dht {
        // Minimal DHT marker (header scan checks presence before zune-jpeg).
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x04, 0x00, 0x00]);
    }
    // SOF0: len = 17 (6 + 3*3 + 2 = 17 = 0x0011)
    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 8]);
    out.extend_from_slice(&h.to_be_bytes());
    out.extend_from_slice(&w.to_be_bytes());
    out.push(3);
    out.extend_from_slice(&[1, samp[0], 0]);
    out.extend_from_slice(&[2, samp[1], 1]);
    out.extend_from_slice(&[3, samp[2], 1]);
    // SOS: len = 12 (1 + 3*2 + 3 + 2 = 12 = 0x000C)
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x11, 3, 0x11, ss, se, ah_al,
    ]);
    out.extend_from_slice(entropy_and_trailer);
    out
}

#[test]
fn validate_jpeg_headers_accepts_444_422_420_and_tracks_dht_dqt() {
    for samp in [[0x11, 0x11, 0x11], [0x21, 0x11, 0x11], [0x22, 0x11, 0x11]] {
        let jpeg = build_synthetic_jpeg(
            16,
            16,
            samp,
            0,
            63,
            0,
            false,
            &[0x12, 0xFF, 0x00, 0xFF, 0xD9],
        );
        let hdr = validate_abbreviated_jpeg_headers(&jpeg, 16, 16).unwrap();
        assert_eq!(
            hdr,
            ValidatedJpegHeaders {
                has_dqt: false,
                has_dht: false,
            }
        );
    }

    let with_dht = build_synthetic_jpeg(16, 16, [0x11, 0x11, 0x11], 0, 63, 0, true, &[0xFF, 0xD9]);
    let hdr = validate_abbreviated_jpeg_headers(&with_dht, 16, 16).unwrap();
    assert!(hdr.has_dht);
    assert!(!hdr.has_dqt);
}

#[test]
fn validate_jpeg_headers_rejects_bad_subsampling_scan_params_and_corrupt_eoi() {
    // Unsupported 4:1:1 / 4:4:0 / chroma subsampling > 1x1.
    for bad_samp in [[0x41, 0x11, 0x11], [0x12, 0x11, 0x11], [0x22, 0x22, 0x11]] {
        let jpeg = build_synthetic_jpeg(16, 16, bad_samp, 0, 63, 0, false, &[0xFF, 0xD9]);
        assert!(validate_abbreviated_jpeg_headers(&jpeg, 16, 16).is_err());
    }
    // Non-baseline Ss/Se/Ah/Al.
    for (ss, se, ah_al) in [(1, 63, 0), (0, 62, 0), (0, 63, 1), (0, 63, 0x10)] {
        let jpeg = build_synthetic_jpeg(
            16,
            16,
            [0x11, 0x11, 0x11],
            ss,
            se,
            ah_al,
            false,
            &[0xFF, 0xD9],
        );
        assert!(validate_abbreviated_jpeg_headers(&jpeg, 16, 16).is_err());
    }
    // Missing EOI.
    let missing_eoi =
        build_synthetic_jpeg(16, 16, [0x11, 0x11, 0x11], 0, 63, 0, false, &[0x12, 0x34]);
    assert!(validate_abbreviated_jpeg_headers(&missing_eoi, 16, 16).is_err());

    // Early EOI followed by trailing bytes.
    let early_eoi = build_synthetic_jpeg(
        16,
        16,
        [0x11, 0x11, 0x11],
        0,
        63,
        0,
        false,
        &[0x12, 0xFF, 0xD9, 0x00],
    );
    assert!(validate_abbreviated_jpeg_headers(&early_eoi, 16, 16).is_err());

    // Mid-scan second SOS (would cause zune-jpeg to return Ok(()) with stale scratch pixels).
    let mid_scan_sos = build_synthetic_jpeg(
        16,
        16,
        [0x11, 0x11, 0x11],
        0,
        63,
        0,
        false,
        &[0x12, 0xFF, 0xDA, 0x00, 0x02, 0xFF, 0xD9],
    );
    assert!(validate_abbreviated_jpeg_headers(&mid_scan_sos, 16, 16).is_err());
}

#[cfg(all(feature = "encode", feature = "jpeg", not(miri)))]
#[test]
fn pure_rust_jpeg_matches_turbojpeg_across_subsampling_optimize_coding_and_stride() {
    use std::num::NonZeroUsize;
    use std::sync::Mutex;

    use crate::format::JpegSubsamp;
    use crate::sharding_compression::DecompressorWorkerState;
    use crate::sharding_compression::JpegQuantMode;
    use crate::sharding_compression::ShardingCompressor;

    let (w, h) = (32usize, 24usize);
    let mut src_bgra = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            src_bgra[off] = ((x * 7 + y * 3) & 0xFF) as u8; // B
            src_bgra[off + 1] = ((x * 2 + y * 9 + 40) & 0xFF) as u8; // G
            src_bgra[off + 2] = ((255 - x * 6 + y) & 0xFF) as u8; // R
            src_bgra[off + 3] = 0xFF; // A
        }
    }

    let mut comp = ShardingCompressor::new(NonZeroUsize::MIN, 1).unwrap();
    let mut native_state = DecompressorWorkerState::new(0).unwrap();
    let mut pure_dec = PureRustJpegDecompressor::new();
    let quality = JpegQuality::new(90).unwrap();

    for subsamp in [
        JpegSubsamp::Sub444,
        JpegSubsamp::Sub422,
        JpegSubsamp::Sub420,
    ] {
        for optimize_coding in [false, true] {
            let jpeg_slot = Mutex::new(Vec::new());
            comp.pool.execute(1, |state| {
                // SAFETY: `src_bgra` holds `h` initialized rows of `w * 4` bytes.
                let encoded = unsafe {
                    state
                        .compress_jpeg_strided_raw(
                            src_bgra.as_ptr(),
                            w,
                            w * 4,
                            h,
                            quality,
                            subsamp,
                            optimize_coding,
                            JpegQuantMode::ZeroBias,
                        )
                        .unwrap()
                };
                *jpeg_slot.lock().unwrap() = encoded;
            });
            let jpeg_bytes = jpeg_slot.into_inner().unwrap();

            // Verify `has_dht` detection skips redundant Annex K prepend on `optimize_coding`.
            let hdr = validate_abbreviated_jpeg_headers(&jpeg_bytes, w, h).unwrap();
            assert_eq!(hdr.has_dht, optimize_coding);

            // Decode with native libjpeg-turbo.
            let mut native_out = vec![0u8; w * h * 4];
            // SAFETY: `native_out` has `h` writable rows of `w * 4` bytes.
            unsafe {
                native_state
                    .decompress_jpeg_into_raw(
                        &jpeg_bytes,
                        quality,
                        w,
                        h,
                        native_out.as_mut_ptr(),
                        w * 4,
                    )
                    .unwrap();
            }

            // Direct tightly packed slice decode (must skip `scratch_rgba`).
            let mut pure_slice_out = vec![0u8; w * h * 4];
            pure_dec
                .decompress_bgra_into_slice(&jpeg_bytes, quality, w, h, &mut pure_slice_out)
                .unwrap();

            // Strided decode with canary padding.
            let pitch = w * 4 + 16;
            let mut pure_strided_out = vec![0xA5u8; h * pitch];
            // SAFETY: `pure_strided_out` has `h` writable rows at stride `pitch`.
            unsafe {
                pure_dec
                    .decompress_bgrx_into(
                        &jpeg_bytes,
                        quality,
                        w,
                        h,
                        pure_strided_out.as_mut_ptr(),
                        pitch,
                    )
                    .unwrap();
            }

            let mut max_diff = 0u8;
            for y in 0..h {
                for x in 0..w {
                    let tight_off = (y * w + x) * 4;
                    let stride_off = y * pitch + x * 4;
                    // Slice decode and strided decode must be 100% bit-exact.
                    assert_eq!(
                        &pure_slice_out[tight_off..tight_off + 4],
                        &pure_strided_out[stride_off..stride_off + 4],
                        "slice vs strided mismatch at ({x},{y}) {subsamp:?} opt={optimize_coding}"
                    );
                    assert_eq!(pure_slice_out[tight_off + 3], 0xFF);
                    for c in 0..3 {
                        let d = pure_slice_out[tight_off + c].abs_diff(native_out[tight_off + c]);
                        max_diff = max_diff.max(d);
                    }
                }
                // Stride padding bytes must remain untouched.
                assert!(
                    pure_strided_out[y * pitch + w * 4..(y + 1) * pitch]
                        .iter()
                        .all(|&b| b == 0xA5)
                );
            }
            // IDCT/YCbCr fixed-point rounding between libjpeg-turbo and zune-jpeg
            // differs by at most ~2 LSBs (catches any R<->B swap bug immediately,
            // which would produce diffs > 100!).
            assert!(
                max_diff <= 4,
                "pure-Rust JPEG diverged from libjpeg-turbo by {max_diff} ({subsamp:?} opt={optimize_coding})"
            );
        }
    }
}
