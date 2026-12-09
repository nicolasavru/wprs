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

//! Native (`libzstd`) and pure-Rust (`ruzstd` + RFC 8878 raw-block framing)
//! Zstd backends for [`crate::serialization::framing::ObjectCompressor`] and
//! [`crate::serialization::framing::ObjectDecompressor`].

#[cfg(feature = "pure-rust-zstd")]
use std::io::Read;

#[cfg(feature = "pure-rust-zstd")]
use ruzstd::decoding::BlockDecodingStrategy;
#[cfg(feature = "pure-rust-zstd")]
use ruzstd::decoding::FrameDecoder;
#[cfg(feature = "pure-rust-zstd")]
use speshka::format::MAX_OBJECT_UNCOMPRESSED_BYTES;
#[cfg(not(target_arch = "wasm32"))]
use zstd::bulk::Compressor;
#[cfg(not(target_arch = "wasm32"))]
use zstd::bulk::Decompressor;
#[cfg(not(target_arch = "wasm32"))]
use zstd::zstd_safe;

use crate::prelude::*;

#[cfg(any(feature = "pure-rust-zstd", target_arch = "wasm32"))]
const ZSTD_MAGIC: u32 = 0xFD2F_B528;

/// Maximum Zstd raw block size per RFC 8878 §3.1.1.2.1 (128 KiB).
#[cfg(any(feature = "pure-rust-zstd", target_arch = "wasm32"))]
const ZSTD_MAX_RAW_BLOCK_BYTES: usize = 128 * 1024;

/// Parses an RFC 8878 Zstd frame header without allocating, returning
/// `Ok(Some(content_size))` when `Frame_Content_Size` is present, `Ok(None)`
/// when omitted, or `Err` on malformed/truncated headers.
#[cfg(feature = "pure-rust-zstd")]
pub(crate) fn parse_zstd_frame_content_size(src: &[u8]) -> Result<Option<u64>> {
    if src.len() < 5 {
        bail!("zstd frame header truncated: {} bytes", src.len());
    }
    let magic = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    if magic != ZSTD_MAGIC {
        bail!("invalid zstd magic: 0x{magic:08x}");
    }
    let desc = src[4];
    if ((desc >> 3) & 1) != 0 {
        bail!("invalid zstd frame descriptor: reserved bit set");
    }
    let single_segment = ((desc >> 5) & 1) != 0;
    let fcs_flag = desc >> 6;
    let dict_id_len: usize = match desc & 0x03 {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 4,
        _ => unreachable!(),
    };
    let fcs_len: usize = match (fcs_flag, single_segment) {
        (0, false) => 0,
        (0, true) => 1,
        (1, _) => 2,
        (2, _) => 4,
        (3, _) => 8,
        _ => unreachable!(),
    };

    let fcs_offset = 5 + usize::from(!single_segment) + dict_id_len;
    let header_end = fcs_offset + fcs_len;
    if header_end > src.len() {
        bail!(
            "zstd frame header truncated: need {header_end} bytes, got {}",
            src.len()
        );
    }
    let fcs_bytes = &src[fcs_offset..header_end];
    let size = match fcs_len {
        0 => return Ok(None),
        1 => u64::from(fcs_bytes[0]),
        2 => u64::from(u16::from_le_bytes([fcs_bytes[0], fcs_bytes[1]])) + 256,
        4 => u64::from(u32::from_le_bytes([
            fcs_bytes[0],
            fcs_bytes[1],
            fcs_bytes[2],
            fcs_bytes[3],
        ])),
        8 => u64::from_le_bytes([
            fcs_bytes[0],
            fcs_bytes[1],
            fcs_bytes[2],
            fcs_bytes[3],
            fcs_bytes[4],
            fcs_bytes[5],
            fcs_bytes[6],
            fcs_bytes[7],
        ]),
        _ => unreachable!(),
    };
    Ok(Some(size))
}

/// Encodes `src` as a spec-compliant RFC 8878 single-frame raw-block Zstd frame
/// (`Single_Segment_Flag = 1`, exact `Frame_Content_Size`, `<= 128 KiB`
/// `Raw_Block` chunks) into `dst`, returning the encoded byte length.
#[cfg(any(feature = "pure-rust-zstd", target_arch = "wasm32"))]
pub(crate) fn encode_raw_block_zstd_frame(src: &[u8], dst: &mut Vec<u8>) -> usize {
    let len = src.len();
    let fcs_len = if len <= 255 {
        1
    } else if len <= 65_791 {
        2
    } else if u32::try_from(len).is_ok() {
        4
    } else {
        8
    };
    let n_blocks = len.div_ceil(ZSTD_MAX_RAW_BLOCK_BYTES).max(1);
    let total_len = 4 + 1 + fcs_len + n_blocks * 3 + len;

    dst.clear();
    dst.reserve(total_len);
    dst.extend_from_slice(&ZSTD_MAGIC.to_le_bytes());

    let fcs_flag: u8 = match fcs_len {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        _ => unreachable!(),
    };
    // `Single_Segment_Flag = 1` (bit 5), `Content_Checksum_Flag = 0`,
    // `Dictionary_ID_Flag = 0`, `Reserved = 0`.
    let desc = (fcs_flag << 6) | (1 << 5);
    dst.push(desc);

    match fcs_len {
        1 => dst.push(len as u8),
        2 => dst.extend_from_slice(&((len - 256) as u16).to_le_bytes()),
        4 => dst.extend_from_slice(&(len as u32).to_le_bytes()),
        8 => dst.extend_from_slice(&(len as u64).to_le_bytes()),
        _ => unreachable!(),
    }

    if src.is_empty() {
        // Single empty `Raw_Block` (`Block_Type = 0`) with `Last_Block = 1`.
        dst.extend_from_slice(&[0x01, 0x00, 0x00]);
    } else {
        let mut offset = 0usize;
        for chunk in src.chunks(ZSTD_MAX_RAW_BLOCK_BYTES) {
            offset += chunk.len();
            let is_last = offset == len;
            // `Block_Header` (24-bit LE): bit 0 = Last_Block, bits 2..1 = 0 (Raw),
            // bits 23..3 = Block_Size.
            let hdr: u32 = ((chunk.len() as u32) << 3) | u32::from(is_last);
            dst.extend_from_slice(&hdr.to_le_bytes()[..3]);
            dst.extend_from_slice(chunk);
        }
    }

    assert_eq!(dst.len(), total_len);
    dst.len()
}

#[cfg(feature = "pure-rust-zstd")]
fn drain_frame_decoder(dec: &mut FrameDecoder, dst: &mut [u8], total: &mut usize) -> Result<()> {
    while dec.can_collect() > 0 {
        if *total == dst.len() {
            bail!("decompressed object exceeds expected length {}", dst.len());
        }
        let n = dec
            .read(&mut dst[*total..])
            .map_err(|err| anyhow!("ruzstd read error: {err}"))?;
        if n == 0 {
            bail!("ruzstd stalled with {} readable bytes", dec.can_collect());
        }
        *total += n;
    }
    Ok(())
}

#[cfg(feature = "pure-rust-zstd")]
fn decompress_single_frame_pure_rust(
    dec: &mut FrameDecoder,
    src: &[u8],
    dst: &mut [u8],
) -> Result<()> {
    let mut cursor = src;
    dec.reset(&mut cursor)
        .map_err(|err| anyhow!("ruzstd frame header error: {err}"))?;
    let mut total = 0usize;
    while !dec.is_finished() {
        dec.decode_blocks(&mut cursor, BlockDecodingStrategy::UptoBytes(64 * 1024))
            .map_err(|err| anyhow!("ruzstd decode error: {err}"))?;
        drain_frame_decoder(dec, dst, &mut total)?;
    }
    drain_frame_decoder(dec, dst, &mut total)?;
    if !cursor.is_empty() {
        bail!(
            "unexpected trailing {} bytes after zstd object frame",
            cursor.len()
        );
    }
    if total != dst.len() {
        bail!("decompressed object len {total} != expected {}", dst.len());
    }
    Ok(())
}

pub(crate) enum ObjectCompressorBackend {
    #[cfg(not(target_arch = "wasm32"))]
    Native(Compressor<'static>),
    #[cfg(any(feature = "pure-rust-zstd", target_arch = "wasm32"))]
    PureRust,
}

impl ObjectCompressorBackend {
    pub(crate) fn new(
        #[cfg_attr(target_arch = "wasm32", allow(unused_variables))] compression_level: i32,
    ) -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(Self::Native(
                Compressor::new(compression_level).location(loc!())?,
            ))
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(Self::PureRust)
        }
    }

    #[cfg(feature = "pure-rust-zstd")]
    pub(crate) fn new_pure_rust() -> Self {
        Self::PureRust
    }

    pub(crate) fn compress(&mut self, data: &[u8], scratch: &mut Vec<u8>) -> Result<usize> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Native(compressor) => {
                let bound = zstd_safe::compress_bound(data.len());
                scratch.clear();
                scratch.reserve(bound);
                compressor
                    .compress_to_buffer(data, scratch)
                    .location(loc!())
            },
            #[cfg(any(feature = "pure-rust-zstd", target_arch = "wasm32"))]
            Self::PureRust => Ok(encode_raw_block_zstd_frame(data, scratch)),
        }
    }
}

pub(crate) enum ObjectDecompressorBackend {
    #[cfg(not(target_arch = "wasm32"))]
    Native(Decompressor<'static>),
    #[cfg(feature = "pure-rust-zstd")]
    PureRust(Box<FrameDecoder>),
    #[cfg(all(target_arch = "wasm32", not(feature = "pure-rust-zstd")))]
    Unsupported,
}

impl ObjectDecompressorBackend {
    pub(crate) fn new() -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(Self::Native(Decompressor::new().location(loc!())?))
        }
        #[cfg(all(target_arch = "wasm32", feature = "pure-rust-zstd"))]
        {
            Ok(Self::new_pure_rust())
        }
        #[cfg(all(target_arch = "wasm32", not(feature = "pure-rust-zstd")))]
        {
            Ok(Self::Unsupported)
        }
    }

    #[cfg(feature = "pure-rust-zstd")]
    pub(crate) fn new_pure_rust() -> Self {
        let mut dec = FrameDecoder::new();
        dec.set_max_window_size(MAX_OBJECT_UNCOMPRESSED_BYTES as u64);
        Self::PureRust(Box::new(dec))
    }

    pub(crate) fn frame_content_size(&self, compressed: &[u8]) -> Option<u64> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Native(_) => zstd_safe::get_frame_content_size(compressed).ok().flatten(),
            #[cfg(feature = "pure-rust-zstd")]
            Self::PureRust(_) => parse_zstd_frame_content_size(compressed).ok().flatten(),
            #[cfg(all(target_arch = "wasm32", not(feature = "pure-rust-zstd")))]
            Self::Unsupported => None,
        }
    }

    pub(crate) fn decompress_exact(&mut self, compressed: &[u8], out: &mut [u8]) -> Result<()> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Native(decompressor) => {
                let written = decompressor
                    .decompress_to_buffer(compressed, out)
                    .location(loc!())?;
                if written != out.len() {
                    bail!(
                        "decompressed object len {written} != expected {}",
                        out.len()
                    );
                }
                Ok(())
            },
            #[cfg(feature = "pure-rust-zstd")]
            Self::PureRust(decoder) => decompress_single_frame_pure_rust(decoder, compressed, out),
            #[cfg(all(target_arch = "wasm32", not(feature = "pure-rust-zstd")))]
            Self::Unsupported => {
                bail!("zstd decompression on wasm32 requires the `pure-rust-zstd` feature")
            },
        }
    }
}
