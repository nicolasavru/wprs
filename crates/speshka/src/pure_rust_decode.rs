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

//! Pure-Rust abbreviated perceptual-DQT JPEG tile decoder (`zune-jpeg`) for
//! `wasm32-unknown-unknown` and zero-libjpeg builds.

use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use crate::format::JpegQuality;
use crate::prelude::*;
use crate::sharding_compression::compute_jpegli_yc135_tables;

/// JPEG zigzag scan index -> natural 8x8 row-major DCT index (ITU-T T.81 Fig. A.6).
#[rustfmt::skip]
const ZIGZAG_TO_NATURAL: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Pre-encoded ITU-T T.81 Clause K.3 standard 8-bit Huffman tables (DC0, DC1,
/// AC0, AC1) in a single `FF C4` DHT marker segment, matching `jpeg_dqt_shim.c`
/// byte-for-byte.
///
/// Length = `2 + (1 + 16 + 12) + (1 + 16 + 12) + (1 + 16 + 162) + (1 + 16 + 162)`
///        = `418` (`0x01A2`).
#[rustfmt::skip]
const ANNEX_K_DHT_SEGMENT: [u8; 420] = [
    0xFF, 0xC4, 0x01, 0xA2,
    // DC table 0 (`Tc = 0, Th = 0`)
    0x00,
    0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    // DC table 1 (`Tc = 0, Th = 1`)
    0x01,
    0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    // AC table 0 (`Tc = 1, Th = 0`)
    0x10,
    0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d,
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06,
    0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
    0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72,
    0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45,
    0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75,
    0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3,
    0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9,
    0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4,
    0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    // AC table 1 (`Tc = 1, Th = 1`)
    0x11,
    0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77,
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41,
    0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1,
    0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44,
    0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74,
    0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a,
    0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
    0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7,
    0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4,
    0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
];

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct ValidatedJpegHeaders {
    pub(crate) has_dqt: bool,
    pub(crate) has_dht: bool,
}

fn build_dqt_segment(quality: JpegQuality) -> [u8; 134] {
    let (y_table, c_table) = compute_jpegli_yc135_tables(quality);
    let mut seg = [0u8; 134];
    seg[0] = 0xFF;
    seg[1] = 0xDB;
    // Length = 2 + (1 + 64) + (1 + 64) = 132 (0x0084)
    seg[2] = 0x00;
    seg[3] = 0x84;
    seg[4] = 0x00; // Pq = 0 (8-bit), Tq = 0 (Y)
    for (zz, &nat) in ZIGZAG_TO_NATURAL.iter().enumerate() {
        seg[5 + zz] = y_table[nat] as u8;
    }
    seg[69] = 0x01; // Pq = 0 (8-bit), Tq = 1 (Cb/Cr)
    for (zz, &nat) in ZIGZAG_TO_NATURAL.iter().enumerate() {
        seg[70 + zz] = c_table[nat] as u8;
    }
    seg
}

/// Scans the post-`SOS` entropy-coded byte stream, enforcing that every `0xFF`
/// sequence is either byte-stuffing (`0xFF 0x00`), a restart marker
/// (`0xFF 0xD0..=0xD7`), or a terminating `EOI` (`0xFF 0xD9`) at the exact end
/// of `data`. Rejects missing `EOI`, early `EOI` with trailing bytes, and
/// unexpected mid-scan markers (such as a second `SOS` that causes `zune-jpeg`
/// to return `Ok(())` without overwriting the remaining destination rows).
fn validate_entropy_segment_to_eoi(data: &[u8], start: usize) -> Result<()> {
    let mut pos = start;
    while pos < data.len() {
        let Some(rel_ff) = data[pos..].iter().position(|&b| b == 0xFF) else {
            bail!("JPEG entropy stream missing trailing EOI marker");
        };
        pos += rel_ff;
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            bail!("truncated JPEG marker in entropy stream");
        }
        let marker = data[pos];
        pos += 1;
        match marker {
            // Stuffed literal 0xFF byte or restart marker RST0..=RST7.
            0x00 | 0xD0..=0xD7 => continue,
            0xD9 => {
                if pos != data.len() {
                    bail!(
                        "unexpected trailing {} bytes after JPEG EOI marker",
                        data.len() - pos
                    );
                }
                return Ok(());
            },
            _ => {
                bail!("unexpected JPEG marker 0x{marker:02x} inside single-scan entropy stream");
            },
        }
    }
    bail!("JPEG entropy stream missing trailing EOI marker")
}

/// Validates that `data` is an abbreviated or full single-scan 8-bit baseline
/// 3-component YCbCr JPEG matching `expected_w x expected_h`, using `4:4:4`,
/// `4:2:2`, or `4:2:0` subsampling and table indices in `0..=1`, with baseline
/// scan parameters (`Ss=0, Se=63, Ah=0, Al=0`) and a clean entropy segment
/// ending in `EOI` (`FF D9`).
pub(crate) fn validate_abbreviated_jpeg_headers(
    data: &[u8],
    expected_w: usize,
    expected_h: usize,
) -> Result<ValidatedJpegHeaders> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        bail!("JPEG payload does not start with SOI marker");
    }
    let mut pos = 2usize;
    let mut saw_sof0 = false;
    let mut has_dqt = false;
    let mut has_dht = false;

    while pos < data.len() {
        if data[pos] != 0xFF {
            bail!("expected JPEG marker prefix 0xFF at offset {pos}");
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            bail!("truncated JPEG marker at end of stream");
        }
        let marker = data[pos];
        pos += 1;

        if marker == 0x00 || marker == 0xD9 {
            bail!("unexpected JPEG marker 0x{marker:02x} before SOS");
        }
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if pos + 2 > data.len() {
            bail!("truncated JPEG marker 0x{marker:02x} length");
        }
        let seg_len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
        if seg_len < 2 || pos + seg_len > data.len() {
            bail!("invalid JPEG marker 0x{marker:02x} segment length {seg_len}");
        }
        let payload = &data[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => has_dqt = true,
            0xC4 => has_dht = true,
            0xC0 => {
                if saw_sof0 {
                    bail!("duplicate SOF0 marker in JPEG tile");
                }
                if payload.len() < 6 {
                    bail!("truncated JPEG SOF0 header");
                }
                let precision = payload[0];
                let height = usize::from(u16::from_be_bytes([payload[1], payload[2]]));
                let width = usize::from(u16::from_be_bytes([payload[3], payload[4]]));
                let components = payload[5];
                if width != expected_w || height != expected_h {
                    bail!(
                        "JPEG dimensions {width}x{height} do not match tile rect {expected_w}x{expected_h}"
                    );
                }
                if precision != 8 || components != 3 {
                    bail!(
                        "unsupported JPEG coding mode (expected 8-bit single-scan baseline YCbCr)"
                    );
                }
                if payload.len() != 6 + 3 * 3 {
                    bail!("invalid JPEG SOF0 component table length");
                }
                for ci in 0..3 {
                    let quant_tbl_no = payload[6 + ci * 3 + 2];
                    if quant_tbl_no > 1 {
                        bail!("unsupported JPEG table index");
                    }
                }
                let y_samp = payload[6 + 1];
                let cb_samp = payload[6 + 3 + 1];
                let cr_samp = payload[6 + 6 + 1];
                let y_samp_ok = matches!(y_samp, 0x11 | 0x21 | 0x22);
                if !y_samp_ok || cb_samp != 0x11 || cr_samp != 0x11 {
                    bail!("unsupported JPEG chroma subsampling (expected 4:4:4, 4:2:2, or 4:2:0)");
                }
                saw_sof0 = true;
            },
            0xC1..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                bail!("unsupported JPEG coding mode (expected 8-bit single-scan baseline YCbCr)");
            },
            0xDA => {
                if !saw_sof0 {
                    bail!("JPEG SOS marker encountered before SOF0");
                }
                if payload.len() != 1 + 3 * 2 + 3 || payload[0] != 3 {
                    bail!(
                        "unsupported JPEG coding mode (expected 8-bit single-scan baseline YCbCr)"
                    );
                }
                for ci in 0..3 {
                    let huff = payload[1 + ci * 2 + 1];
                    let dc_tbl = huff >> 4;
                    let ac_tbl = huff & 0x0F;
                    if dc_tbl > 1 || ac_tbl > 1 {
                        bail!("unsupported JPEG table index");
                    }
                }
                let ss = payload[7];
                let se = payload[8];
                let ah_al = payload[9];
                if ss != 0 || se != 63 || ah_al != 0 {
                    bail!(
                        "unsupported JPEG coding mode (expected 8-bit single-scan baseline YCbCr)"
                    );
                }
                validate_entropy_segment_to_eoi(data, pos)?;
                return Ok(ValidatedJpegHeaders { has_dqt, has_dht });
            },
            _ => {},
        }
    }

    bail!("JPEG payload missing SOS marker")
}

/// Converts tightly packed `[R, G, B, A]` pixels in `buf` to `[B, G, R, A]`
/// in place.
#[inline]
fn swap_rgba_to_bgra_in_place(buf: &mut [u8]) {
    let (pixels, tail) = buf.as_chunks_mut::<4>();
    assert!(tail.is_empty());
    for px in pixels {
        px.swap(0, 2);
    }
}

/// Copies `row_bytes` (`w * 4`) from tightly packed `RGBA` `src_row` into
/// uninitialized or strided `BGRA` `dst_row`, fusing the R<->B channel swap
/// into the copy pass.
///
/// # Safety
/// `dst_row` must be writable for `src_row.len()` bytes (`src_row.len() % 4 == 0`)
/// and strictly non-overlapping with `src_row`.
#[inline]
unsafe fn copy_rgba_row_to_bgra_raw(src_row: &[u8], dst_row: *mut u8) {
    let (pixels, tail) = src_row.as_chunks::<4>();
    assert!(tail.is_empty());
    for (i, &[r, g, b, a]) in pixels.iter().enumerate() {
        let bgra = [b, g, r, a];
        // SAFETY: `i * 4 + 4 <= src_row.len()`, and caller guarantees `dst_row`
        // is writable for `src_row.len()` bytes and non-overlapping with `src_row`.
        unsafe {
            dst_row.add(i * 4).cast::<[u8; 4]>().write_unaligned(bgra);
        }
    }
}

/// Pure-Rust abbreviated JPEG tile decoder powered by `zune-jpeg`, injecting
/// deterministic `jpegli-YC135` DQT tables (when omitted) and static Annex K
/// DHT tables (when omitted, avoiding duplicate Huffman table construction on
/// `optimize_coding` tiles) and decoding via `ColorSpace::RGBA` (enabling
/// `zune-jpeg`'s AVX2/NEON SIMD color conversion on native targets) with fused
/// RGBA->BGRA conversion.
pub(crate) struct PureRustJpegDecompressor {
    cached_quality: Option<JpegQuality>,
    dqt_segment: [u8; 134],
    reassembled: Vec<u8>,
    scratch_rgba: Vec<u8>,
}

impl PureRustJpegDecompressor {
    pub(crate) fn new() -> Self {
        Self {
            cached_quality: None,
            dqt_segment: [0u8; 134],
            reassembled: Vec::new(),
            scratch_rgba: Vec::new(),
        }
    }

    fn prepare_stream(&mut self, data: &[u8], quality: JpegQuality, headers: ValidatedJpegHeaders) {
        if !headers.has_dqt && self.cached_quality != Some(quality) {
            self.dqt_segment = build_dqt_segment(quality);
            self.cached_quality = Some(quality);
        }
        let dqt_len = if headers.has_dqt {
            0
        } else {
            self.dqt_segment.len()
        };
        let dht_len = if headers.has_dht {
            0
        } else {
            ANNEX_K_DHT_SEGMENT.len()
        };
        self.reassembled.clear();
        self.reassembled.reserve(dqt_len + dht_len + data.len());
        self.reassembled.extend_from_slice(&[0xFF, 0xD8]);
        if !headers.has_dqt {
            self.reassembled.extend_from_slice(&self.dqt_segment);
        }
        if !headers.has_dht {
            self.reassembled.extend_from_slice(&ANNEX_K_DHT_SEGMENT);
        }
        self.reassembled.extend_from_slice(&data[2..]);
    }

    /// Decodes an abbreviated JPEG tile as `RGBA` (`byte 3 == 0xFF`) directly
    /// into `out[..expected_w * expected_h * 4]` with zero intermediate bounce
    /// buffer.
    fn decode_rgba_into_slice(
        &mut self,
        data: &[u8],
        quality: JpegQuality,
        expected_w: usize,
        expected_h: usize,
        out: &mut [u8],
    ) -> Result<usize> {
        if data.is_empty() {
            bail!("empty JPEG payload");
        }
        let expected_bytes = expected_w
            .checked_mul(expected_h)
            .and_then(|px| px.checked_mul(4))
            .context(loc!(), "JPEG decode byte size overflow")?;
        if expected_w == 0 || expected_h == 0 || out.len() < expected_bytes {
            bail!(
                "invalid JPEG decode buffer: got {} bytes, need {expected_bytes} for {expected_w}x{expected_h}",
                out.len()
            );
        }

        let headers =
            validate_abbreviated_jpeg_headers(data, expected_w, expected_h).location(loc!())?;
        self.prepare_stream(data, quality, headers);

        let options = DecoderOptions::default()
            .jpeg_set_out_colorspace(ColorSpace::RGBA)
            .set_max_width(expected_w)
            .set_max_height(expected_h)
            .set_strict_mode(true);
        #[cfg(miri)]
        let options = options.set_use_unsafe(false);

        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(&self.reassembled), options);
        decoder
            .decode_headers()
            .map_err(|err| anyhow!("zune-jpeg header error: {err}"))?;
        if decoder.output_buffer_size() != Some(expected_bytes) {
            bail!(
                "JPEG output size {:?} does not match tile rect {expected_w}x{expected_h} ({expected_bytes} bytes)",
                decoder.output_buffer_size()
            );
        }
        if decoder.input_colorspace() != Some(ColorSpace::YCbCr) {
            bail!("unsupported JPEG coding mode (expected 8-bit single-scan baseline YCbCr)");
        }
        decoder
            .decode_into(&mut out[..expected_bytes])
            .map_err(|err| anyhow!("zune-jpeg decode error: {err}"))?;
        Ok(expected_bytes)
    }

    /// Decodes an abbreviated JPEG tile directly into an initialized tightly
    /// packed `BGRA` destination slice (`pitch == expected_w * 4`, byte 3
    /// guaranteed `0xFF`), skipping `self.scratch_rgba` completely.
    pub(crate) fn decompress_bgra_into_slice(
        &mut self,
        data: &[u8],
        quality: JpegQuality,
        expected_w: usize,
        expected_h: usize,
        out: &mut [u8],
    ) -> Result<()> {
        let expected_bytes = self
            .decode_rgba_into_slice(data, quality, expected_w, expected_h, out)
            .location(loc!())?;
        swap_rgba_to_bgra_in_place(&mut out[..expected_bytes]);
        Ok(())
    }

    /// Decodes an abbreviated JPEG tile into a strided raw `BGRA` destination
    /// buffer (guaranteeing byte 3 is `0xFF` for every decoded pixel).
    ///
    /// # Safety
    /// `dst` must be writable (may be uninitialized) for `expected_h` rows of
    /// `expected_w * 4` bytes separated by `pitch >= expected_w * 4` bytes,
    /// with no concurrent reads or writes within
    /// `[row * pitch .. row * pitch + expected_w * 4)`.
    pub(crate) unsafe fn decompress_bgrx_into(
        &mut self,
        data: &[u8],
        quality: JpegQuality,
        expected_w: usize,
        expected_h: usize,
        dst: *mut u8,
        pitch: usize,
    ) -> Result<()> {
        let row_bytes = expected_w
            .checked_mul(4)
            .context(loc!(), "JPEG row byte length overflow")?;
        if expected_w == 0 || expected_h == 0 || pitch < row_bytes {
            bail!("invalid JPEG decode geometry {expected_w}x{expected_h} pitch={pitch}");
        }
        let byte_len = row_bytes
            .checked_mul(expected_h)
            .context(loc!(), "JPEG buffer size overflow")?;
        if self.scratch_rgba.len() < byte_len {
            self.scratch_rgba.resize(byte_len, 0);
        }
        let mut scratch = std::mem::take(&mut self.scratch_rgba);
        let res = self.decode_rgba_into_slice(data, quality, expected_w, expected_h, &mut scratch);
        self.scratch_rgba = scratch;
        res?;

        for row in 0..expected_h {
            let src_row = &self.scratch_rgba[row * row_bytes..(row + 1) * row_bytes];
            // SAFETY:
            // Operation: `dst.add(row * pitch)` and `copy_rgba_row_to_bgra_raw`.
            // Evidence:
            // - By this function's `# Safety` precondition, `dst` is writable
            //   for `expected_h` rows of `row_bytes == expected_w * 4` bytes at
            //   stride `pitch >= row_bytes` with no concurrent access.
            // - `self.scratch_rgba` is exclusively owned by `&mut self` (so
            //   strictly non-overlapping with `dst`) and has length `>= byte_len`.
            // - `row < expected_h`, so `(row + 1) * row_bytes <= byte_len`.
            unsafe {
                copy_rgba_row_to_bgra_raw(src_row, dst.add(row * pitch));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "pure_rust_decode_tests.rs"]
mod tests;
