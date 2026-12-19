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

use super::*;

#[test]
#[cfg_attr(miri, ignore)]
fn test_zstd_codec_roundtrip_default_and_aligned_custom_mem() {
    let payload: Vec<u8> = (0..16_384usize)
        .map(|i| ((i * 7) ^ (i >> 3)) as u8)
        .collect();
    let mut comp_default = ObjectCompressorBackend::new(1).unwrap();
    let mut comp_aligned =
        ObjectCompressorBackend::new_with_custom_mem(1, aligned_custom_mem()).unwrap();
    let mut decomp_default = ObjectDecompressorBackend::new().unwrap();
    let mut decomp_aligned =
        ObjectDecompressorBackend::new_with_custom_mem(aligned_custom_mem()).unwrap();

    let mut wire_default = Vec::new();
    let mut wire_aligned = Vec::new();
    let n_def = comp_default.compress(&payload, &mut wire_default).unwrap();
    let n_aln = comp_aligned.compress(&payload, &mut wire_aligned).unwrap();
    assert_eq!(n_def, wire_default.len());
    assert_eq!(n_aln, wire_aligned.len());
    assert!(wire_aligned.len() < payload.len());
    assert_eq!(
        decomp_aligned.frame_content_size(&wire_default),
        Some(payload.len() as u64)
    );
    assert_eq!(
        decomp_default.frame_content_size(&wire_aligned),
        Some(payload.len() as u64)
    );

    let mut out = vec![0u8; payload.len()];
    decomp_aligned
        .decompress_exact(&wire_default, &mut out)
        .unwrap();
    assert_eq!(out, payload);

    out.fill(0);
    decomp_default
        .decompress_exact(&wire_aligned, &mut out)
        .unwrap();
    assert_eq!(out, payload);

    // Mismatched output buffer length must be rejected.
    let mut short = vec![0u8; payload.len() - 1];
    assert!(
        decomp_aligned
            .decompress_exact(&wire_aligned, &mut short)
            .is_err()
    );
    let mut long = vec![0u8; payload.len() + 1];
    assert!(
        decomp_aligned
            .decompress_exact(&wire_aligned, &mut long)
            .is_err()
    );
}
